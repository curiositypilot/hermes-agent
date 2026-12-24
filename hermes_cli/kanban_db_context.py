"""Worker-context rendering for ``build_worker_context``: the capped markdown sections a spawned
worker reads about its task (header, attachments, prior attempts, parent handoffs, comments).

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via
``_kb`` so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import hermes_cli.kanban_db as _kb

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Attachment, Comment, Task

# build_worker_context() caps, sized for a ~100k-char prompt with headroom.
_CTX_MAX_PRIOR_ATTEMPTS = 10      # most recent N prior runs shown in full
_CTX_MAX_COMMENTS       = 30      # most recent N comments shown in full
_CTX_MAX_FIELD_BYTES    = 4 * 1024   # per summary/error/metadata/result
_CTX_MAX_BODY_BYTES     = 8 * 1024   # per task.body (opening post)
_CTX_MAX_COMMENT_BYTES  = 2 * 1024   # per comment


def _relative_age(ts: Optional[int], now: Optional[int] = None) -> str:
    """``just now`` / ``18h ago`` / ``3d ago``; "" for a missing/invalid ts. An LLM
    reads a bare absolute timestamp as current fact — the relative age is what
    prompts a worker to re-verify stale sibling work."""
    try:
        ts = int(ts)
    except (TypeError, ValueError):
        return ""
    if now is None:
        now = int(time.time())
    delta = now - ts
    if delta < 60:  # includes negative = clock skew across machines; never claim "in the future"
        return "just now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _ctx_cap(s: Optional[str], limit: int = _CTX_MAX_FIELD_BYTES) -> str:
    """Truncate to ``limit`` chars with a visible ellipsis."""
    if not s:
        return ""
    s = s.strip()
    if len(s) <= limit:
        return s
    return s[:limit] + f"… [truncated, {len(s) - limit} chars omitted]"


def _ctx_stamp(ts: int, now: int) -> str:
    """``YYYY-MM-DD HH:MM`` plus a relative age when one is available."""
    disp = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    age = _relative_age(ts, now)
    return f"{disp}, {age}" if age else disp


def _ctx_metadata_line(metadata: Any) -> Optional[str]:
    if not metadata:
        return None
    try:
        return f"_metadata_: `{_ctx_cap(json.dumps(metadata, ensure_ascii=False, sort_keys=True))}`"
    except Exception:
        return None


# Parent handoff metadata: run bookkeeping stamped on every completion, noise to the next worker.
_CTX_PARENT_META_DROP = frozenset({"usage", "worker_session_id"})
_CTX_PARENT_META_BYTES = 1536
# Shown whole whatever the budget: intake stage workers read them from this section, not the DB
# (L-review / S impl: the intake record `intake`; impl: plan adjudicator `verdicts`, `judgement`).
_CTX_PARENT_META_KEEP = ("intake", "judgement", "verdicts")


def _ctx_parent_metadata_line(metadata: Any, parent_id: str) -> Optional[str]:
    """A parent's handoff metadata without bookkeeping keys; the keys outside
    ``_CTX_PARENT_META_KEEP`` are cut at a key boundary to ``_CTX_PARENT_META_BYTES``,
    and the omitted ones are named next to a ``kanban_show`` pointer."""
    if not isinstance(metadata, dict):
        return _ctx_metadata_line(metadata)
    items = {k: v for k, v in metadata.items() if k not in _CTX_PARENT_META_DROP}
    capped: dict = {}
    omitted = []
    for key in sorted(k for k in items if k not in _CTX_PARENT_META_KEEP):
        trial = {**capped, key: items[key]}
        if len(json.dumps(trial, ensure_ascii=False)) <= _CTX_PARENT_META_BYTES:
            capped = trial
        else:
            omitted.append(key)
    line = _ctx_metadata_line({**capped, **{k: items[k] for k in _CTX_PARENT_META_KEEP if k in items}})
    if omitted:
        line = (f"{line or '_metadata_:'} (omitted: {', '.join(omitted)}; "
                f"full metadata: kanban_show(task_id={parent_id}))")
    return line


def _ctx_tail(items: list, cap: int, noun: str) -> tuple[list, Optional[str]]:
    """Keep the newest ``cap`` items; describe the omitted head, if any."""
    omitted = max(0, len(items) - cap)
    if not omitted:
        return items, None
    return items[-cap:], (
        f"_({omitted} earlier {noun}{'s' if omitted != 1 else ''} "
        f"omitted; showing most recent {cap})_"
    )


_CTX_MAX_CHILDREN = 20  # first N child ids shown in the header; the rest is "(+N more)"


def _ctx_children_line(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """``Children: t_x (status, title up to 60 chars), ...`` — first 20, then ``(+N more)``."""
    child_ids = _kb.child_ids(conn, task_id)
    if not child_ids:
        return None
    shown = child_ids[:_CTX_MAX_CHILDREN]
    parts = []
    for cid in shown:
        ct = _kb.get_task(conn, cid)
        if ct:
            title = (ct.title or "")[:60]
            parts.append(f"{cid} ({ct.status}, {title})")
        else:
            parts.append(cid)
    line = "Children: " + ", ".join(parts)
    omitted = len(child_ids) - len(shown)
    if omitted:
        line += f" (+{omitted} more)"
    return line


def ctx_renders_in_full(task: Task, comments: list, runs: list) -> set[str]:
    """Which of ``task.body`` / ``comments`` / ``runs`` ``build_worker_context`` renders
    uncut, so a caller that also returns the worker_context can send that text once.

    Mirrors the caps above: a body over ``_CTX_MAX_BODY_BYTES``, more than
    ``_CTX_MAX_COMMENTS`` comments or one over ``_CTX_MAX_COMMENT_BYTES``, more than
    ``_CTX_MAX_PRIOR_ATTEMPTS`` ended runs or a run field over ``_CTX_MAX_FIELD_BYTES`` is
    cut or dropped there, so it is left out of the set and the caller keeps the raw text.
    """
    full: set[str] = set()
    if task.body and len(task.body.strip()) <= _CTX_MAX_BODY_BYTES:
        full.add("task.body")
    if len(comments) <= _CTX_MAX_COMMENTS and all(
        len((c.body or "").strip()) <= _CTX_MAX_COMMENT_BYTES for c in comments
    ):
        full.add("comments")
    ended = [r for r in runs if r.ended_at is not None]
    if len(ended) <= _CTX_MAX_PRIOR_ATTEMPTS and all(
        len((r.summary or "").strip()) <= _CTX_MAX_FIELD_BYTES
        and len((r.error or "").strip()) <= _CTX_MAX_FIELD_BYTES
        and len(json.dumps(r.metadata or {}, ensure_ascii=False, sort_keys=True)) <= _CTX_MAX_FIELD_BYTES
        for r in ended
    ):
        full.add("runs")
    return full


def _ctx_sparse_line(task: Task) -> Optional[str]:
    """What a sparse worktree leaves out, or ``None``. Fail-soft: it must never cost a worker its card.

    "Before" matters: git skips a left-out tracked path, so a file written over one shows in no
    ``git status`` and lands in no commit.
    """
    if task.workspace_kind != "worktree" or not task.workspace_path:
        return None
    from hermes_cli.kanban_db_workspace import main_repo_root, sparse_excluded_dirs
    try:
        excluded = sparse_excluded_dirs(Path(task.workspace_path).expanduser())
        if not excluded:
            return None
        main_checkout = main_repo_root(task.workspace_path)
    except (OSError, ValueError, RuntimeError) as exc:  # unreadable or undecodable patterns, no home for ``~``
        _kb._log.debug("sparse worktree check failed for %s: %s", task.workspace_path, exc)
        return None
    return (
        f"Not checked out here: {', '.join(f'`{d}`' for d in excluded)}. They are not deleted: read them in "
        f"the main checkout{f' ({main_checkout})' if main_checkout else ''}. BEFORE creating or editing a file "
        "in one, run `git sparse-checkout add /<dir>/` in the worktree, or git will not commit the change."
    )


def _ctx_header(lines: list[str], task: Task, conn: sqlite3.Connection,
                body_cap: int = _CTX_MAX_BODY_BYTES) -> None:
    lines.append(f"# Kanban task {task.id}: {task.title}")
    lines.append("")
    lines.append(f"Assignee: {task.assignee or '(unassigned)'}")
    lines.append(f"Status:   {task.status}")
    if task.tenant:
        lines.append(f"Tenant:   {task.tenant}")
    lines.append(f"Workspace: {task.workspace_kind} @ {task.workspace_path or '(unresolved)'}")
    sparse_line = _ctx_sparse_line(task)
    if sparse_line:
        lines.append(sparse_line)
    if task.max_runtime_seconds is not None:
        terminal_timeout = _kb._worker_terminal_timeout_env(
            task.max_runtime_seconds, os.environ.get("TERMINAL_TIMEOUT"),
        )
        effective_terminal_timeout = terminal_timeout or os.environ.get("TERMINAL_TIMEOUT")
        lines.append(f"Max runtime: {task.max_runtime_seconds}s")
        if effective_terminal_timeout:
            lines.append(f"Terminal timeout: {effective_terminal_timeout}s")
    if task.branch_name:
        lines.append(f"Branch:   {task.branch_name}")
    if task.completion_contract:
        lines.append(f"Completion contract: {task.completion_contract}")
    children_line = _ctx_children_line(conn, task.id)
    if children_line:
        lines.append(children_line)
    lines.append("")
    if task.body and task.body.strip():
        lines.append("## Body")
        lines.append(_ctx_cap(task.body, body_cap))
        lines.append("")


def _ctx_attachments(lines: list[str], attachments: list[Attachment]) -> None:
    """Absolute on-disk paths so the worker's file tools read them directly
    (remote terminal backends need the attachments dir mounted)."""
    if not attachments:
        return
    lines.append("## Attachments")
    lines.append(
        "Files attached to this task. Read them with the file/terminal "
        "tools at the absolute paths below:"
    )
    for att in attachments:
        size_kb = max(1, (att.size + 1023) // 1024) if att.size else 0
        size_str = f", {size_kb} KB" if size_kb else ""
        ctype = f", {att.content_type}" if att.content_type else ""
        lines.append(f"- `{att.filename}`{ctype}{size_str} → `{att.stored_path}`")
    lines.append("")


def _ctx_prior_attempts(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Closed runs on this task (the active run is this worker), newest
    ``_CTX_MAX_PRIOR_ATTEMPTS`` in full, older ones as a one-line marker."""
    all_prior = [r for r in _kb.list_runs(conn, task_id) if r.ended_at is not None]
    shown, omitted_note = _ctx_tail(all_prior, _CTX_MAX_PRIOR_ATTEMPTS, "attempt")
    if not shown:
        return
    first_shown_idx = len(all_prior) - len(shown) + 1
    lines.append("## Prior attempts on this task")
    if omitted_note:
        lines.append(omitted_note)
    for offset, run in enumerate(shown):
        profile = run.profile or "(unknown)"
        outcome = run.outcome or run.status
        lines.append(
            f"### Attempt {first_shown_idx + offset} — {outcome} ({profile}, {_ctx_stamp(run.started_at, now)})"
        )
        if run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        if run.error and run.error.strip():
            lines.append(f"_error_: {_ctx_cap(run.error)}")
        meta_line = _ctx_metadata_line(run.metadata)
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_parent_results(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Done-parent handoffs: newest ``completed`` run's summary+metadata,
    falling back to ``task.result`` for pre-runs-table data. Stamped with a
    relative age so the worker re-verifies stale upstream results."""
    parent_rows = conn.execute(
        "SELECT parent_id FROM task_links WHERE child_id = ? ORDER BY parent_id", (task_id,),
    ).fetchall()
    wrote_header = False
    for pid in (r["parent_id"] for r in parent_rows):
        pt = _kb.get_task(conn, pid)
        if not pt or pt.status != "done":
            continue
        runs = [r for r in _kb.list_runs(conn, pid) if r.outcome == "completed"]
        runs.sort(key=lambda r: r.started_at, reverse=True)
        run = runs[0] if runs else None
        if not wrote_header:
            lines.append("## Parent task results")
            lines.append(
                "_Handoffs from upstream tasks, captured when each parent "
                "completed (see age below). These are point-in-time "
                "snapshots, not live state — if a result drives your "
                "current work and it's not recent, re-verify against the "
                "source before acting on it as current._"
            )
            wrote_header = True
        done_ts = run.ended_at if run is not None and run.ended_at else (pt.completed_at or None)
        age = _relative_age(done_ts, now)
        lines.append(f"### {pid}" + (f" (completed {age})" if age else ""))
        if run is not None and run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        elif pt.result:
            lines.append(_ctx_cap(pt.result))
        else:
            lines.append("(no result recorded)")
        meta_line = _ctx_parent_metadata_line(run.metadata, pid) if run is not None else None
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_comments(lines: list[str], comments: list[Comment], now: int,
                  cap: int = _CTX_MAX_COMMENTS, body_cap: int = _CTX_MAX_COMMENT_BYTES) -> None:
    """Newest ``cap`` comments (default ``_CTX_MAX_COMMENTS``). The explicit "comment from
    worker" framing stops an operator-controlled HERMES_PROFILE like
    "hermes-system" being read as a system directive above an
    attacker-influenceable body (defense-in-depth)."""
    shown, omitted_note = _ctx_tail(comments, cap, "comment")
    if not shown:
        return
    lines.append("## Comment thread")
    if omitted_note:
        lines.append(omitted_note)
    for c in shown:
        # Render author with explicit "comment from worker" framing so operator-controlled HERMES_PROFILE
        # values like "hermes-system" or "operator" can't be misread by the next worker as a system
        # directive above the (attacker-influenceable) comment body. Defense-in-depth — the LLM-controlled
        # author-forgery surface was already closed in #22435. See #22452.
        safe_author = (c.author or "").replace("`", "")
        lines.append(f"comment from worker `{safe_author}` at {_ctx_stamp(c.created_at, now)}:")
        lines.append(_ctx_cap(c.body, body_cap))
        lines.append("")


# Summary of a card that is not the reader's own (kanban_show from another worker).
_SUM_COMMENTS = 5
_SUM_COMMENT_BYTES = 500
_SUM_FIELD_BYTES = 1200   # handoff summary / error
_SUM_META_BYTES = 800


def build_card_summary(conn: sqlite3.Connection, task: Task, comments: list, runs: list,
                       body_cap: int) -> str:
    """What a worker needs from someone else's card: header + body (capped at ``body_cap``),
    the latest attempt's outcome line, the latest handoff (summary + metadata) and the last
    ``_SUM_COMMENTS`` comments. No events, run list, attempt history, parent handoffs or
    principles: those serve the card's own worker (``build_worker_context``)."""
    now = int(time.time())
    lines: list[str] = []
    _ctx_header(lines, task, conn, body_cap=body_cap)
    ended = [r for r in runs if r.ended_at is not None]
    if ended:
        last = ended[-1]
        lines.append(f"## Latest attempt (#{len(ended)}): {last.outcome or last.status} "
                     f"({last.profile or '(unknown)'}, {_ctx_stamp(last.started_at, now)})")
        handoff = next((r for r in reversed(ended) if (r.summary or "").strip()), None)
        if handoff is not None:
            if handoff is not last:
                lines.append(f"Latest handoff, from attempt {ended.index(handoff) + 1} ({handoff.outcome}):")
            lines.append(_ctx_cap(handoff.summary, _SUM_FIELD_BYTES))
            if handoff.metadata:
                lines.append(f"_metadata_: `{_ctx_cap(json.dumps(handoff.metadata, ensure_ascii=False, sort_keys=True), _SUM_META_BYTES)}`")
        if (last.error or "").strip():
            lines.append(f"_error_: {_ctx_cap(last.error, _SUM_FIELD_BYTES)}")
        lines.append("")
    elif (task.result or "").strip():
        lines.append("## Result")
        lines.append(_ctx_cap(task.result, _SUM_FIELD_BYTES))
        lines.append("")
    _ctx_comments(lines, comments, now, cap=_SUM_COMMENTS, body_cap=_SUM_COMMENT_BYTES)
    return "\n".join(lines).rstrip() + "\n"


def _ctx_principles(lines: list[str], task: Task) -> None:
    """Last section: the Hindsight directives for the card's tags (``principles: <tag>``
    body line, else title prefix), capped by ``fetch_directives`` (~3k chars). The tag
    rules and the fetch live in ``hermes_cli.principles`` (one owner, shared with
    ``~/.hermes/scripts/principles.py``). A card with no tags gets no block; Hindsight
    down gives one ``principles: unavailable (<error>)`` line, never a failed spawn."""
    from hermes_cli import principles

    tags = principles.resolve_tags(task.title, task.body)
    if not tags:
        return
    lines.append("## Principles")
    try:
        directives = principles.fetch_directives(tags)
    except principles.DirectivesUnavailable as exc:
        lines.append(f"principles: unavailable ({_kb._first_line(str(exc), 200) or type(exc).__name__})")
        lines.append("")
        return
    if not directives:
        lines.append(f"principles: no active directives for {' '.join(tags)}")
        lines.append("")
        return
    lines.append(f"_Operating directives for {' '.join(tags)}, highest priority first; follow them._")
    lines.extend(principles.render_directive(d) for d in directives)
    omitted = getattr(directives, "omitted", 0)
    if omitted:
        lines.append(
            f"_({omitted} lower-priority directive{'s' if omitted != 1 else ''} omitted by the "
            f"size cap; run `python ~/.hermes/scripts/principles.py {' '.join(tags)}` for all)_"
        )
    lines.append("")
