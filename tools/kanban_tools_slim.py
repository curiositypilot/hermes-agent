"""Fork-owned kanban tool description text (t_0ebfc6c9).

``tools/kanban_tools_schemas.py`` keeps upstream's schemas (names, types, enums, required) and its
long prose; registration sends ``slim(schema)`` instead, which swaps only description strings. So
upstream text edits merge without conflicts and upstream shape changes still flow through.

One owner per rule: a description says what the tool does, what its arguments mean and one "use
when"; the decision rules (when to block, which lifecycle call finishes which card) live in the
worker protocol, ``agent/kanban_worker_protocol.py``.
"""

from __future__ import annotations

import copy

# Every kanban schema carries these two parameters; the task_id text keeps the #91431 contract
# (the env default exists for dispatcher-spawned workers only).
_BOARD = ("Board slug; omit for the active board (HERMES_KANBAN_DB, else HERMES_KANBAN_BOARD, else the "
          "current board).")
_TASK_ID = ("Omit for your own task (HERMES_KANBAN_TASK, dispatcher-spawned workers only); other callers "
            "have no default and must pass one (kanban_list finds ids).")

_ARTIFACTS = ("Absolute paths of deliverable files (existing regular files ≤25 MB, not scratch), copied into "
              "the task's attachments and uploaded to the subscriber's chat; a missing, directory or "
              "oversize path refuses the call.")

# tool name -> (description, {param: description}). Only the tools a worker loads up front.
TEXT: dict[str, tuple[str, dict[str, str]]] = {
    "kanban_show": (
        "Read a task's state (your own, or another card via `task_id`). Your own card returns a "
        "pre-formatted `worker_context`; another card returns a capped `card` summary. A bare call "
        "outside a worker returns a pointer to `kanban_list`.",
        {"raw": "Return the full payload (body, comments, runs, heartbeat events) instead of the "
                "`worker_context` or `card` rendering."},
    ),
    "kanban_complete": (
        "Mark the task done with a structured handoff. At least one of `summary` or `result` is required.",
        {
            "summary": "1-3 sentence handoff, shown in Run History and to downstream workers.",
            "metadata": "Machine-readable facts (changed_files, tests_run, decisions, findings).",
            "result": "Legacy one-line result; prefer `summary`.",
            "created_cards": "Ids your `kanban_create` calls returned this run; each is verified and a "
                             "phantom id refuses the call. Omit if you created none.",
            "artifacts": _ARTIFACTS + " Paths in metadata are not uploaded.",
        },
    ),
    "kanban_block": (
        "Stop work and route the task by why you're stuck (`kind`). A task re-blocked for the same reason "
        "after unblocks is escalated to triage. Use for genuine blockers only.",
        {
            "reason": "What you need or what stopped you, in one or two sentences; shown to the human on "
                      "the board.",
            "kind": "'dependency': waits in todo and resumes when an open parent finishes (no open parent: "
                    "recorded as needs_input). 'needs_input': a human decision. 'capability': a hard wall "
                    "(no access, missing credentials). 'transient': a flaky failure that may clear.",
        },
    ),
    "kanban_request_review": (
        "Move a finished, self-verified task to the review column and notify the subscriber. Not a "
        "block: review cycles never count toward unblock-loop escalation.",
        {
            "summary": "What was done and how it was verified, in one or two sentences, for the reviewer.",
            "metadata": "Handoff facts for the reviewer (changed_files, tests_run, commit, decisions).",
            "artifacts": _ARTIFACTS,
        },
    ),
    "kanban_request_changes": (
        "Reviewer verdict: send the task back to its implementer with required changes. Closes the review "
        "run, reapplies parent gating and requeues it without block-loop accounting. Only valid on a run "
        "claimed from the review column.",
        {},
    ),
    "kanban_heartbeat": (
        "Record that a long run is still alive, with an optional progress note. Changes no task state.",
        {},
    ),
    "kanban_comment": (
        "Append a durable comment to any task's thread (questions, findings, rationale). A file others "
        "should download goes through kanban_attach, not a link here.",
        {"task_id": "Target task, yours or another's (threads are per task)."},
    ),
}


def slim(schema: dict) -> dict:
    """``schema`` with the fork's description text. A parameter named here but missing upstream
    raises KeyError: a renamed argument must be re-described, not silently keep stale text."""
    out = copy.deepcopy(schema)
    props = out.get("parameters", {}).get("properties", {})
    if "board" in props:
        props["board"]["description"] = _BOARD
    if "HERMES_KANBAN_TASK" in props.get("task_id", {}).get("description", ""):
        props["task_id"]["description"] = _TASK_ID
    description, params = TEXT.get(out["name"], (None, {}))
    if description:
        out["description"] = description
    for name, text in params.items():
        props[name]["description"] = text
    return out
