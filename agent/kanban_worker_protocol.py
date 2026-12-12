"""Fork-owned Kanban worker protocol, composed per run type (t_0ebfc6c9).

Replaces upstream's ``agent.prompt_builder.KANBAN_GUIDANCE`` for the dispatcher-owned worker. The
upstream constant stays untouched so syncs merge cleanly; only ``agent_init`` and ``system_prompt``
read this module instead.

One owner per rule: this text holds the decision rules (when to block, how to finish, who to
hand work to); the kanban tool descriptions (``tools/kanban_tools_slim.py``) say what each tool
does and what its arguments mean. Sections that only one run type needs are added for that run:
the reviewer verdicts for a run claimed from the review column, the children rule for a card that
has children, the worktree recipe for a worktree workspace, Orchestrator mode for a decomposition
card. The result is computed once at agent init, so it is session-static (prompt cache safe).
"""

from __future__ import annotations

import functools
import logging
import re
import sqlite3
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_CORE = (
    "# Kanban task execution protocol\n"
    "You own ONE task on the shared board `~/.hermes/kanban.db`: `$HERMES_KANBAN_TASK`, workspace "
    "`$HERMES_KANBAN_WORKSPACE`. Do every board operation with the `kanban_*` tools, never by shelling "
    "out to `hermes kanban <verb>`.\n"
    "\n"
    "- **Card.** Your first message is the card (body, completion contract, parent handoffs, prior "
    "attempts, comments, child ids): treat it as ground truth, and read the parents' handoffs before "
    "re-deriving anything. Re-read it with `kanban_show()` only after a context compaction, when it shows "
    "`… [truncated, N chars omitted]`, `_(N earlier comments omitted)_` or a `(+N more)` children marker, "
    "or to see events and run history.\n"
    "- **Workspace.** `cd $HERMES_KANBAN_WORKSPACE` before any file operation; change files outside it "
    "only when the task asks.\n"
    "- **Long runs.** Call `kanban_heartbeat` every few minutes during long subprocesses, and at least "
    "hourly on a run that may pass 1 hour: the dispatcher reclaims a task running past "
    "`kanban.dispatch_stale_timeout_seconds` (default 4 hours) with no heartbeat in the last hour, and "
    "this run's progress is lost. Background work ends with your run: minutes after it ends every process "
    "you started is stopped (`persist_on_release`, `nohup`, `setsid` included). Work that must outlive it: "
    "`systemd-run --user --unit=hermes-<task id>-<name> --collect <cmd>`, named as `unit <name>` in your "
    "block reason.\n"
    "- **Stuck.** A human decision you cannot infer (missing credentials, a UX choice, a paywalled "
    "source) → `kanban_block` and stop; don't guess, the unblock respawns you with context. Do not call "
    "`clarify`: you run headless, so it times out and the task sits silently in `running`. Instead "
    "`kanban_comment` the context, then `kanban_block` so the task surfaces on the board as needing "
    "input. Need a peer's output first → comment on their card what you need, then block naming that "
    "card; don't busy-wait.\n"
    "- **Comments** are the only channel between workers; a peer reads the whole thread at its next "
    "spawn or unblock. Post a finding on the card it belongs to and cite card ids (`t_...`). A done or "
    "archived card never spawns again: hand it work with `kanban_create`, not a comment.\n"
    "- **Follow-up work: create it, don't do it.** `kanban_create` with the right specialist profile as "
    "assignee (never yourself) and `parents=[your-task-id]`; no scope creep. `delegate_task` is for "
    "short reasoning subtasks inside your run, never a substitute for a board task.\n"
    "- **Hotspots.** A file your change keeps colliding on with sibling branches, or that other cards' "
    "recent comments name: don't silently add to it; `kanban_comment` your card with "
    "`hotspot: <path> — <one-line reason>` and repeat the flag in your completion metadata.\n"
    "- **Finish.** Never complete a task you didn't finish: block it. Put the handoff (`summary`, "
    "`metadata`) on the lifecycle call, written for the downstream workers who see it, not as a "
    "changelog; never secrets, tokens or raw PII."
)

_FINISH_IMPLEMENTER = (
    " Work done → `kanban_complete`; it needs review before it is final → `kanban_request_review` "
    "(never a block for `review-required`)."
)

_CHILDREN = (
    "\n- **Children.** Your card has children: inspect them with `kanban_show(task_id=...)` before "
    "finishing. A pre-created review, QA or release child depends on your task → `kanban_complete`: your "
    "implementation phase is done and completion releases the children. Never also request review on "
    "this card or sticky-block it for `review-required`: either strands or duplicates the downstream "
    "lane."
)

_WORKTREE = (
    "\n- **Worktree.** No `.git` in the workspace: run `git worktree add <path> "
    "${HERMES_KANBAN_BRANCH:-wt/$HERMES_KANBAN_TASK}` from the main repo, then cd there. A "
    "project-linked task's workspace is a fresh `<repo>/.worktrees/<task-id>` on the deterministic branch "
    "`<project-slug>/<task-id>`; run `git worktree add` from the main repo two levels up."
)

_REVIEW = (
    "\n\n## Review run\n"
    "This run was claimed from the review column: you review the implementer's handoff, you don't "
    "redo the work. Re-run its claims yourself. Criteria met → `kanban_complete` (approval); correctable "
    "defects → `kanban_comment` the findings, then `kanban_request_changes`; `kanban_block` only for a "
    "human decision or an external prerequisite. Never `kanban_request_review` this card."
)

_ORCHESTRATOR = (
    "\n\n## Orchestrator mode\n"
    "If your task is a decomposition task (e.g. a planner given a high-level goal): fan out with "
    "`kanban_create`, one child per specialist, each with an explicit `assignee` and `parents=[...]` for "
    "dependencies, then `kanban_complete` your task with a summary of the decomposition. Do NOT execute "
    "the work yourself: you route.\n"
    "\n"
    "**Decision ownership.** Design decisions are yours, not the workers': settle naming schemes, "
    "schemas, file formats and API shapes before fanning out. Never let two subtree cards decide the same "
    "question: decide it and write the decision into BOTH card bodies. Every child body must carry the "
    "decisions it depends on; workers cannot see sibling context."
)

# A decomposition card: the orchestrator skill, a planner/orchestrator profile, or a title that says
# so. A false positive costs ~200 tokens and the section is conditional ("If your task is ..."); a
# false negative loses Decision ownership, so the match leans wide.
_DECOMPOSITION_TITLE = re.compile(r"(?i)^\s*(orchestrate|decompose|plan)\b|\(orchestrator\)|\bdecompos(e|ition)\b")
_DECOMPOSITION_ASSIGNEE = re.compile(r"(?i)planner|orchestrator")


@dataclass(frozen=True)
class RunShape:
    review: bool = False
    children: bool = False
    worktree: bool = False
    orchestrator: bool = False


# Composition when the task cannot be read: every conditional section except the review run (whose
# verdict verbs would mislead an implementer; review runs also preload sdlc-review).
_UNKNOWN_SHAPE = RunShape(children=True, worktree=True, orchestrator=True)


def compose(shape: RunShape) -> str:
    parts = [_CORE]
    if not shape.review:
        parts.append(_FINISH_IMPLEMENTER)
        if shape.children:
            parts.append(_CHILDREN)
    if shape.worktree:
        parts.append(_WORKTREE)
    if shape.review:
        parts.append(_REVIEW)
    if shape.orchestrator:
        parts.append(_ORCHESTRATOR)
    return "".join(parts)


def is_decomposition(title: Optional[str], skills, assignee: Optional[str]) -> bool:
    return ("kanban-orchestrator" in (skills or ())
            or bool(_DECOMPOSITION_TITLE.search(title or ""))
            or bool(_DECOMPOSITION_ASSIGNEE.search(assignee or "")))


def run_shape(task_id: str) -> RunShape:
    """Read the owned task's run type from the board this worker is pinned to (HERMES_KANBAN_DB)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing

    with connect_closing() as conn:
        task = kb.get_task(conn, task_id)
        if task is None:
            raise LookupError(f"kanban task {task_id} not found in {kb.kanban_db_path()}")
        # Same claim-source test as the dispatcher's review lane (gateway/session_kanban.py).
        review = (task.current_run_id is not None
                  and kb._retry_status_for_run(conn, task.id, task.current_run_id) == "review")
        children = bool(kb.child_ids(conn, task.id))
    return RunShape(review=review, children=children, worktree=task.workspace_kind == "worktree",
                    orchestrator=is_decomposition(task.title, task.skills, task.assignee))


def worker_guidance(task_id: str) -> str:
    """The protocol for the dispatcher-owned worker of ``task_id``.

    An unreadable task logs the exact error and falls back to the widest implementer composition:
    the guidance is advisory text, so the worker keeps every rule it might need instead of dying at
    agent init over a prompt section.
    """
    try:
        shape = run_shape(task_id)
    except (sqlite3.Error, OSError, LookupError) as exc:
        logger.warning("kanban worker protocol: cannot read run type of %s (%s: %s); using the full "
                       "implementer protocol", task_id, type(exc).__name__, exc)
        shape = _UNKNOWN_SHAPE
    return compose(shape)


# Identity slot of a lean worker prompt (kanban.worker_prompt: lean): the two SOUL rules a worker
# needs (act-vs-ask, privacy) plus the plain-summary rule the context eval's flips asked for, then
# SOUL.md's own Voice section (LEAN_WORKER_SOUL_SECTION), read at prompt build so it never drifts from
# SOUL.md: without it lean summaries scored 1.56 voice against full's 1.81; with it 1.84 (intake t_5f7e4221).
LEAN_WORKER_PREAMBLE = (
    "You are Cosum, MB's agent, working one Kanban task headless. Before anything irreversible or "
    "external-facing (messages to others, purchases, public posts, deletions), block the card and ask; "
    "private things stay private.\n"
    "Write handoff summaries in plain words a teammate can read: what was done and what is needed next. "
    "Keep card ids, file paths and command output out of the summary prose unless the card's report "
    "format asks for them; put them in metadata."
)
LEAN_WORKER_SOUL_SECTION = "voice"


def lean_worker_identity(context_length: Optional[int], home) -> str:
    """The lean identity slot: ``LEAN_WORKER_PREAMBLE`` plus, when SOUL.md under *home* has it, the
    ``LEAN_WORKER_SOUL_SECTION`` section verbatim (chat-only markers removed)."""
    from agent.prompt_builder import soul_section

    section = soul_section(LEAN_WORKER_SOUL_SECTION, context_length, home_override=home)
    return f"{LEAN_WORKER_PREAMBLE}\n\n{section}" if section else LEAN_WORKER_PREAMBLE


_WORKER_PROMPT_FORMS = ("lean", "full")


def worker_prompt_form(config) -> str:
    """``kanban.worker_prompt``: absent → the DEFAULT_CONFIG form; an unknown value → a warning plus
    that default (same contract as ``tools.tool_search._worker_listing_from``)."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    default = DEFAULT_CONFIG["kanban"]["worker_prompt"]
    kanban_cfg = config.get("kanban") if isinstance(config, dict) else None
    if not isinstance(kanban_cfg, dict) or "worker_prompt" not in kanban_cfg:
        return default
    raw = kanban_cfg.get("worker_prompt")
    form = str(raw).strip().lower()
    if form not in _WORKER_PROMPT_FORMS:
        logger.warning("kanban.worker_prompt is %r, expected one of %s - using %r.",
                       raw, "/".join(_WORKER_PROMPT_FORMS), default)
        return default
    return form


@functools.cache
def _lean_for_task(task_id: str) -> bool:
    from hermes_cli.config import load_config_readonly

    return worker_prompt_form(load_config_readonly() or {}) == "lean"


def lean_worker_prompt() -> bool:
    """Whether this execution is a dispatcher-owned worker with the lean prompt (no skills index,
    ``lean_worker_identity`` instead of SOUL.md). Read once per task per process, so a config edit
    mid-run cannot change the prompt on a rebuild (prompt cache)."""
    from agent.delegation_context import owned_kanban_task

    task_id = owned_kanban_task()
    return bool(task_id) and _lean_for_task(task_id)


def guidance_for(tool_names) -> str:
    """The protocol for this agent: only the dispatcher-owned worker that loaded the kanban tools.
    Profiles may expose kanban_show interactively, and children/cron runs inherit the env var,
    without owning a task."""
    from agent.delegation_context import owned_kanban_task

    task_id = owned_kanban_task()
    return worker_guidance(task_id) if task_id and "kanban_show" in tool_names else ""
