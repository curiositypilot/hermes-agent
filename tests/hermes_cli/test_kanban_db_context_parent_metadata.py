"""Parent handoff metadata in the worker context: bookkeeping keys dropped, the rest capped
at a key boundary with a ``kanban_show`` pointer, summaries and stored data untouched."""
from __future__ import annotations

import json
import re

import pytest


@pytest.fixture
def db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    yield kb, conn
    conn.close()


def _child_of_done_parent(kb, conn, summary: str, metadata: dict) -> tuple[str, str]:
    parent = kb.create_task(conn, title="parent", assignee="w")
    claimed = kb.claim_task(conn, parent)
    assert kb.complete_task(conn, parent, summary=summary, metadata=metadata,
                            expected_run_id=claimed.current_run_id)
    return parent, kb.create_task(conn, title="child", assignee="w", parents=[parent])


def _metadata_line(ctx: str) -> str:
    return next(line for line in ctx.splitlines() if line.startswith("_metadata_: "))


def _rendered_json(line: str) -> dict:
    m = re.fullmatch(r"_metadata_: `(.*)`", line)
    assert m, line
    return json.loads(m.group(1))


USAGE = {"usage": {"api_calls": 71, "cached_tokens": 6061577, "model": "m",
                   "session_ids": ["local-" + "a" * 64]},
         "worker_session_id": "local-" + "a" * 64}


def test_bookkeeping_keys_dropped_from_render_but_stored(db):
    kb, conn = db
    parent, child = _child_of_done_parent(
        kb, conn, "HANDOFF-SUMMARY", {"changed_files": ["a.py"], **USAGE})
    ctx = kb.build_worker_context(conn, child)
    line = _metadata_line(ctx)
    assert _rendered_json(line) == {"changed_files": ["a.py"]}
    assert "kanban_show" not in line
    assert "HANDOFF-SUMMARY" in ctx
    stored = next(r.metadata for r in kb.list_runs(conn, parent) if r.outcome == "completed")
    assert stored["usage"] == USAGE["usage"]
    assert stored["worker_session_id"] == USAGE["worker_session_id"]


def test_only_bookkeeping_keys_renders_no_metadata_line(db):
    kb, conn = db
    _, child = _child_of_done_parent(kb, conn, "S", dict(USAGE))
    assert "_metadata_" not in kb.build_worker_context(conn, child)


def test_large_metadata_cut_at_key_boundary_with_pointer_summary_whole(db):
    kb, conn = db
    summary = "S" * 3000  # under the summary cap: must survive in full
    meta = {f"k{i:02d}": "v" * 300 for i in range(10)}
    parent, child = _child_of_done_parent(kb, conn, summary, meta)
    ctx = kb.build_worker_context(conn, child)
    assert summary in ctx
    line = _metadata_line(ctx)
    head, _, tail = line.partition("` (omitted: ")
    shown = _rendered_json(head + "`")
    assert len(json.dumps(shown)) <= 1536
    assert all(shown[k] == meta[k] for k in shown)  # whole values, never cut mid-JSON
    omitted = sorted(set(meta) - set(shown))
    assert omitted
    assert tail == f"{', '.join(omitted)}; full metadata: kanban_show(task_id={parent}))"


def test_intake_record_kept_whole_over_the_cap(db):
    """Intake L-review / S impl workers read the intake record from this section."""
    kb, conn = db
    intake = {"observed": "o" * 2000, "scope": "x.py", "evidence": "e"}
    _, child = _child_of_done_parent(kb, conn, "S", {"intake": intake, "stage": "intake", **USAGE})
    shown = _rendered_json(_metadata_line(kb.build_worker_context(conn, child)))
    assert shown == {"intake": intake, "stage": "intake"}
