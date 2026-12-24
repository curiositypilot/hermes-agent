"""Tool schemas for tools.kanban_tools (model-facing; strings are byte-frozen)."""
from __future__ import annotations

from typing import Any

from hermes_cli.kanban_workflow import ARCHIVED, DEFAULT_WORKFLOW

_DESC_TASK_ID_DEFAULT = (
    "Task id. If omitted, defaults to HERMES_KANBAN_TASK from the env. That "
    "default only exists for a dispatcher-spawned worker; any other caller has "
    "no default and must pass an explicit task_id (use kanban_list to discover ids)."
)

_DESC_TASK_ID_SHOW = (
    "Defaults to HERMES_KANBAN_TASK, your own task, for dispatcher-spawned workers "
    "only; any other caller has no default and must pass an id (find ids with kanban_list)."
)

_DESC_BOARD = (
    "Omit to use the active board (HERMES_KANBAN_DB env, else HERMES_KANBAN_BOARD "
    "env, else the 'current' symlink under the kanban home, else 'default'); pass "
    "a slug only to override it for this one call."
)


def _prop(type_: str, description: str) -> dict[str, str]:
    return {"type": type_, "description": description}


def _board_schema_prop() -> dict[str, str]:
    """Schema fragment for the optional ``board`` parameter (one place to tweak)."""
    return _prop("string", _DESC_BOARD)


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Build a tool schema; every kanban tool takes an optional trailing ``board``."""
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {**properties, "board": _board_schema_prop()},
            "required": required,
        },
    }


KANBAN_SHOW_SCHEMA = _schema(
    "kanban_show",
    (
        "Read a task's state. The card is already in your first message; call this "
        "to re-read after a compaction, to inspect another card, or with `raw: true` "
        "for the full payload (body, comments, runs, heartbeat events). The response "
        "includes a pre-formatted `worker_context` string. Outside a dispatcher-spawned "
        "worker there is no default task: a bare call returns a pointer to `kanban_list`."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_SHOW),
        "raw": _prop("boolean", "Return the full payload unchanged (body, comments, runs, heartbeat events). Default false: omits what worker_context already renders."),
    },
    [],
)

KANBAN_LIST_SCHEMA = _schema(
    "kanban_list",
    (
        "List Kanban task summaries so an orchestrator can discover work to route. Supports the same core filters as the CLI: assignee, "
        "status, tenant, include_archived, and limit. Returns compact rows "
        "with ids, title, status, assignee, priority, parent/child ids, and "
        "counts. Bounded to 50 rows by default, 200 max, with truncation "
        "metadata. Also recomputes ready tasks before listing, matching the "
        "CLI. Orchestrator-only — dispatcher-spawned task workers never see "
        "this tool."
    ),
    {
        "assignee": _prop("string", "Optional assignee/profile filter."),
        "status": {
            "type": "string",
            "enum": [*DEFAULT_WORKFLOW.keys(), ARCHIVED],
            "description": "Optional task status filter.",
        },
        "tenant": _prop("string", "Optional tenant/project namespace filter."),
        "include_archived": _prop("boolean", "Include archived tasks. Defaults to false."),
        "limit": _prop("integer", "Optional maximum rows to return (default 50, max 200)."),
    },
    [],
)

KANBAN_COMPLETE_SCHEMA = _schema(
    "kanban_complete",
    (
        "Mark your current task done with a structured handoff for others. Prefer ``summary`` for a "
        "human-readable 1-3 sentence description of what you did; put "
        "machine-readable facts in ``metadata`` (changed_files, "
        "tests_run, decisions, findings, etc). At least one of "
        "``summary`` or ``result`` is required. If you created new "
        "tasks via ``kanban_create`` during this run, list their ids "
        "in ``created_cards`` — the kernel verifies them so phantom "
        "references are caught before they leak into downstream "
        "automation. If you produced deliverable files (charts, PDFs, "
        "spreadsheets, generated images), list their absolute paths "
        "in ``artifacts`` — the gateway notifier will upload them as "
        "native attachments to the human who subscribed to the task, "
        "so the deliverable lands in their chat alongside the summary "
        "instead of being a path they have to fetch by hand."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "summary": _prop("string", (
                "Human-readable handoff, 1-3 sentences. Appears in "
                "Run History on the dashboard and in downstream "
                "workers' context."
        )),
        "metadata": _prop("object", (
                "Free-form dict of structured facts about this "
                "attempt — {\"changed_files\": [...], \"tests_run\": 12, "
                "\"findings\": [...]}. Surfaced to downstream "
                "workers alongside ``summary``."
        )),
        "result": _prop("string", (
                "Short result log line (legacy field, maps to "
                "task.result). Use ``summary`` instead when "
                "possible; this exists for compatibility with "
                "callers that still set --result on the CLI."
        )),
        "created_cards": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional structured manifest of task ids you "
                "created via ``kanban_create`` during this run. "
                "The kernel verifies each id exists and was "
                "created by this worker's profile; any phantom "
                "id blocks the completion with an error listing "
                "what went wrong (auditable in the task's events). "
                "Only list ids you got back from a successful "
                "``kanban_create`` call — do not invent or "
                "remember ids from prose. Omit the field if you "
                "did not create any cards."
            ),
        },
        "artifacts": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional list of absolute paths to deliverable "
                "files you produced during this run — generated "
                "charts, PDFs, spreadsheets, images, archives. "
                "Examples: [\"~/.hermes/cache/scratch/q3-revenue.png\", "
                "\"~/.hermes/cache/scratch/report.pdf\"]. The gateway notifier "
                "uploads each path as a native attachment to the "
                "subscribed chat (images embed inline, everything "
                "else uploads as a file) so the deliverable "
                "lands with the completion notification. Skip "
                "intermediate scratch files and references that "
                "are not the deliverable. Every declared path must be "
                "an existing regular file ≤25 MB. It is copied into the "
                "task's durable attachments, wherever it lives. A missing, "
                "directory or oversize path refuses the call. "
                "Paths in metadata are not uploaded."
            ),
        },
    },
    [],
)

KANBAN_BLOCK_SCHEMA = _schema(
    "kanban_block",
    (
        "Stop work on this task and route it according to WHY you're stuck. "
        "Set ``kind`` to say which: 'dependency' (waiting on another task — "
        "goes to todo and auto-resumes when that task finishes, no human "
        "needed), 'needs_input' (you need a human decision/answer), "
        "'capability' (a hard wall: no access, missing credentials, an action "
        "no agent can do), or 'transient' (a flaky failure that may clear). "
        "``reason`` is shown to the human on the board. If a task keeps "
        "getting unblocked and re-blocked for the same reason, it is "
        "auto-escalated to triage. Use for genuine blockers only — don't "
        "block on things you can resolve yourself."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "reason": _prop("string", (
                "What you need answered or what stopped you, in one or "
                "two sentences. Don't paste the whole conversation; the "
                "human has the board and can ask follow-ups via comments."
        )),
        "kind": {
            "type": "string",
            "enum": ["dependency", "needs_input", "capability", "transient"],
            "description": (
                "Why you're blocked. 'dependency' waits in todo and "
                "resumes automatically when an incomplete parent finishes; "
                "if no parent is open it is recorded as needs_input instead. "
                "The others surface to a human. Omit only if none apply."
            ),
        },
    },
    ["reason"],
)

KANBAN_SCHEDULE_SCHEMA = _schema(
    "kanban_schedule",
    (
        "Park your task as 'scheduled' while it waits for a time or a systemd unit. This ends the current run and makes the "
        "task non-dispatchable. With ``until`` the dispatcher wakes it on that date: ``then='start'`` "
        "returns it to ready (todo while a parent is open) so a worker resumes it, ``then='ask'`` "
        "(the default) lands it blocked for a human. A worker must pass ``until`` (with "
        "``then='start'`` to resume itself): an undated park is refused for workers, so wait for a "
        "human with kanban_block instead. To wait for another card, use kanban_link and then "
        "kanban_block(kind='dependency'), not a clock time."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "reason": _prop("string", (
            "Optional reason recorded on the completed run and scheduled event."
        )),
        "until": _prop("string", (
            "Wake time: YYYY-MM-DD (local midnight) or YYYY-MM-DDTHH:MM (local time). "
            "Required for workers. With ``wait_unit`` it is the fallback."
        )),
        "wait_unit": _prop("string", (
            "Running systemd user unit to wait for (e.g. a restart job started with systemd-run "
            "--user): the task resumes when the unit ends, or at ``until`` if that comes first. "
            "Implies ``then='start'``. The unit ending does not mean it succeeded: check its result."
        )),
        "then": {
            "type": "string",
            "enum": ["start", "ask"],
            "description": (
                "What happens at ``until``: 'start' resumes the work, 'ask' hands it to a "
                "human. 'start' requires ``until``. Default 'ask'."
            ),
        },
    },
    [],
)


KANBAN_REQUEST_REVIEW_SCHEMA = _schema(
    "kanban_request_review",
    (
        "Hand a finished, self-verified task to a human or reviewer before it is done. Moves the task to the 'review' "
        "column and notifies the subscriber. Unlike ``kanban_block`` this is "
        "NOT a blocker — it never counts toward unblock-loop detection, so a "
        "task can cycle through review across follow-ups without ever being "
        "falsely escalated to triage. Use this instead of blocking with a "
        "free-form 'review-required:' reason."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "summary": _prop("string", (
                "What was implemented and how it was verified, in one or "
                "two sentences — shown to the reviewer. Don't paste "
                "the whole diff; the reviewer has the board and the PR."
        )),
        "reviewer": _prop("string", (
                "Optional reviewer profile. When provided, the task is "
                "reassigned to that profile before review dispatch."
        )),
        "metadata": {
            "type": "object",
            "description": (
                "Optional structured handoff facts for the reviewer, such "
                "as changed_files, tests_run, commit, or decisions."
            ),
            "additionalProperties": True,
        },
        "artifacts": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional list of absolute paths to deliverable "
                "files this handoff names — generated charts, "
                "PDFs, spreadsheets, images, archives. Examples: "
                "['~/.hermes/cache/scratch/q3-revenue.png', '~/.hermes/cache/scratch/report.pdf']. "
                "The gateway notifier uploads them as native "
                "attachments to the subscribed chat. Every declared "
                "path must be an existing regular file ≤25 MB. It is "
                "copied into the task's durable attachments, wherever "
                "it lives. A missing, directory or oversize path "
                "refuses the call."
            ),
        },
    },
    ["summary"],
)

KANBAN_REQUEST_CHANGES_SCHEMA = _schema(
    "kanban_request_changes",
    (
        "Reviewer verdict: send the task back to its implementer with required changes. This closes the review "
        "run, reapplies parent dependency gating, and requeues the task without "
        "using block-loop accounting. Only use from a task claimed from the "
        "review column; use kanban_block only for a genuine external blocker."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "reason": _prop("string", (
                "Specific, actionable changes the implementer must make "
                "before requesting another review."
        )),
    },
    ["reason"],
)

KANBAN_HEARTBEAT_SCHEMA = _schema(
    "kanban_heartbeat",
    (
        "Signal you're still alive during a long operation (training, encoding, crawls). Call every few minutes so "
        "humans see liveness separately from PID checks. Pure side "
        "effect — no work changes."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "note": _prop("string", (
                "Optional short note describing current progress. "
                "Shown in the event log."
        )),
    },
    [],
)

KANBAN_COMMENT_SCHEMA = _schema(
    "kanban_comment",
    (
        "Append a comment to a task's thread. Use for durable notes "
        "that should outlive this run (questions for the next worker, "
        "partial findings, rationale). Ephemeral reasoning doesn't "
        "belong here — use your normal response instead. A file others "
        "should download goes through kanban_attach or kanban_attach_url, "
        "not a link here."
    ),
    {
        "task_id": _prop("string", (
                "Task id. Required (may be your own task or "
                "another's — comment threads are per-task). Outside a "
                "dispatcher-spawned worker there is no default; use "
                "kanban_list to discover ids."
        )),
        "body": _prop("string", "Markdown-supported comment body."),
    },
    ["task_id", "body"],
)

KANBAN_ATTACH_SCHEMA = _schema(
    "kanban_attach",
    (
        "Attach a file to a task by passing its bytes inline (base64). "
        "Use for genuine file artifacts the next worker or a human should "
        "be able to download — generated reports, images, exports. The "
        "file is stored as a real attachment (not a comment link) under "
        "the task's attachments dir, capped at 25 MB. Prefer "
        "kanban_attach_url when you only have a URL. A worker can attach "
        "only to its own task."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "filename": _prop("string", (
                "File name to store it under (e.g. 'report.pdf'). "
                "Directory components are stripped; only the leaf is kept."
        )),
        "content_base64": {
            "type": "string",
            "description": "The file contents, base64-encoded. Max 25 MB decoded.",
        },
        "content_type": _prop("string", "Optional MIME type (e.g. 'application/pdf')."),
    },
    ["filename", "content_base64"],
)

KANBAN_ATTACH_URL_SCHEMA = _schema(
    "kanban_attach_url",
    (
        "Attach a file to a task by URL (Hermes downloads it server-side, max 25 MB). Use when "
        "you have a link rather than the bytes. Only http/https URLs are "
        "accepted."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
        "url": _prop("string", "http(s) URL to fetch and store."),
        "filename": _prop("string", (
                "Optional name to store it under. Defaults to the URL "
                "path's leaf component."
        )),
        "content_type": _prop("string", (
                "Optional MIME type override. Defaults to the "
                "Content-Type the server returns."
        )),
    },
    ["url"],
)

KANBAN_ATTACHMENTS_SCHEMA = _schema(
    "kanban_attachments",
    (
        "List a task's attached files, with the absolute on-disk path you can read. "
        "Rows carry id, filename, content_type, size and uploader."
    ),
    {
        "task_id": _prop("string", _DESC_TASK_ID_DEFAULT),
    },
    [],
)

KANBAN_CREATE_SCHEMA = _schema(
    "kanban_create",
    (
        "Create a kanban task, optionally as a child of the current one. "
        "Pass the current task id in ``parents``. Orchestrators fan out "
        "with it: child tasks with specific assignees, linked into a "
        "pipeline, then complete your own task. The dispatcher picks new "
        "tasks up on its next tick and spawns the assigned profiles."
    ),
    {
        "title": _prop("string", "Short task title (required)."),
        "assignee": _prop("string", (
                "Profile name that executes this task (e.g. 'researcher-a', "
                "'reviewer'). Required: a task without one is never dispatched. "
                "An unknown profile is silently never dispatched (the card sits "
                "in 'ready' forever): take the name from hermes profile list, "
                "or ask the user."
        )),
        "body": _prop("string", (
                "Opening post: full spec, acceptance criteria, links. "
                "The assigned worker reads it as context."
        )),
        "parents": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Parent task ids. The task waits in 'todo' until every "
                "parent is 'done', then auto-promotes to 'ready' (fan-in: "
                "list all researcher ids on a synthesizer task)."
            ),
        },
        "tenant": _prop("string", (
                "Optional namespace for multi-project isolation. "
                "Defaults to HERMES_TENANT env if set."
        )),
        "data_class": _prop("string", (
            "Data policy class for this task. Omit to resolve from the tenant default, then kanban.data_policies.default."
        )),
        "priority": _prop("integer", (
                "Priority on the 0–3 scale; higher is picked sooner among "
                "ready tasks sharing an assignee. Omit to inherit the maximum "
                "parent priority, or one below the creator task for a worker "
                "follow-up without parents (floor 0); otherwise defaults to 0."
        )),
        "workspace_kind": {
            "type": "string",
            "enum": ["scratch", "dir", "worktree"],
            "description": (
                "'scratch' (fresh tmp dir, default), 'dir' (shared "
                "directory, needs absolute workspace_path), 'worktree' "
                "(git worktree)."
            ),
        },
        "workspace_path": _prop("string", (
                "Absolute path for 'dir' or 'worktree'; relative paths "
                "are rejected at dispatch."
        )),
        "allow_shared": _prop("boolean", (
                "Keep a 'dir' workspace on a git repo as a shared checkout "
                "instead of converting it to a git worktree (the default). "
                "Only when the task must run in that checkout itself."
        )),
        "project": _prop("string", (
                "Optional project id or slug. The task then becomes a git "
                "worktree under the project's primary repo on a "
                "deterministic branch (project slug + task id)."
        )),
        "triage": _prop("boolean", (
                "If true the task lands in 'triage' instead of 'todo', "
                "for a specifier profile to flesh out the body first."
        )),
        "idempotency_key": _prop("string", (
                "If a non-archived task with this key exists, return its "
                "id instead of creating a duplicate (retry-safe automation)."
        )),
        "max_runtime_seconds": _prop("integer", (
                "Runtime cap: past it the dispatcher SIGTERMs the worker "
                "and re-queues the task with outcome='timed_out'."
        )),
        "initial_status": {
            "type": "string",
            "enum": ["running", "blocked"],
            "description": (
                "Initial card status. 'blocked' for tasks needing "
                "immediate human ops (R3 gate); default 'running' keeps "
                "the usual dispatch path."
            ),
        },
        "skills": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Skill names to force-load into the worker (the kanban "
                "lifecycle is injected already), e.g. ['translation'] or "
                "['github-code-review']. Must be installed on the "
                "assignee's profile; an uninstalled name is refused at create."
            ),
        },
        "goal_mode": _prop("boolean", (
                "Run the worker in a goal loop: after each turn an "
                "auxiliary judge checks the response against the card's "
                "title/body and the worker keeps going in the same session "
                "until the judge agrees it is done or the turn budget runs "
                "out (which blocks the task for review). For open-ended "
                "cards one shot rarely finishes. Default false."
        )),
        "completion_contract": _prop("string", (
            "Declare at creation: local-only, test:<command> (the command must exit 0 in the task workspace "
            "before complete/review; a dir/worktree workspace defaults to the repo's own test command when one "
            "resolves), OWNER/REPO for PR publication, or an exact GitHub PR URL. "
            "PR tasks cannot complete until repository-required exact-head CI passes. On publication pass metadata.published_pr."
        )),
        "goal_max_turns": _prop("integer", (
                "Turn budget for goal_mode workers before the task is "
                "blocked for review. Ignored unless goal_mode is true; "
                "defaults to the goal-engine default (20)."
        )),
        "model": _prop("string", (
                "Pin the worker to this model instead of the assignee "
                "profile's. Use the exact name the provider expects."
        )),
        "provider": _prop("string", (
                "Provider of 'model' (e.g. 'openrouter', 'anthropic', "
                "'nous'). Required whenever the model is not from the "
                "assignee profile's provider: a bare model name resolves "
                "against the profile's provider and fails otherwise. "
                "Requires 'model'."
        )),
        "complexity": {
            "type": "string",
            "enum": ["S", "M", "L", "XL"],
            "description": (
                "Size label for model routing: 'S' (small, localized "
                "change), 'M' (multi-file), 'L' (broad or ambiguous), "
                "'XL' (research or architecture, not implementation). "
                "When the board has tier routing enabled and no 'model' "
                "is pinned, the dispatcher picks the worker model for "
                "this tier and skips rate-limited providers. Set it on "
                "every child card you create; omit only when unsure."),
        },
    },
    ["title", "assignee"],
)

KANBAN_UNBLOCK_SCHEMA = _schema(
    "kanban_unblock",
    (
        "Unblock a Kanban task. It moves to ready when all parents are done, "
        "or todo while any parent remains open. Orchestrator-only — only "
        "profiles with the kanban toolset can unblock routed work; "
        "dispatcher-spawned task workers never see this tool."
    ),
    {
        "task_id": _prop("string", "Blocked task id to move to ready or parent-gated todo."),
    },
    ["task_id"],
)

KANBAN_LINK_SCHEMA = _schema(
    "kanban_link",
    (
        "Add a parent→child dependency edge after both tasks already "
        "exist. The child won't promote to 'ready' until all parents "
        "are 'done'. Cycles and self-links are rejected. A running child "
        "is rejected unless the active owning worker is linking its own "
        "card for a dependency handoff."
    ),
    {
        "parent_id": {"type": "string", "description": "Parent task id."},
        "child_id":  {"type": "string", "description": "Child task id."},
    },
    ["parent_id", "child_id"],
)
