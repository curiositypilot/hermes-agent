"""Live operator-note injection into a running kanban worker.

``tools.kanban_tools.inject_new_comments_from_env`` polls the worker's task
for comments added *after* the run started and folds them into the live turn
via the agent's OUT-OF-BAND steer channel — so a user can talk to a running
task without the block→comment→unblock dance or a restart.

Verifies: no-op off a worker, watermark seeding (history isn't re-injected),
new comments steer, comments this worker wrote are skipped while same-profile
comments from other writers are delivered, and notes stop once the
worker's own run has ended (its handoff gave the card to the next owner).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
import tools.kanban_tools as kt


class FakeAgent:
    def __init__(self):
        self.steers: list[str] = []

    def steer(self, text: str) -> bool:
        self.steers.append(text)
        return True


@pytest.fixture
def worker_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants
        hermes_constants._cached_default_hermes_root = None  # type: ignore[attr-defined]
    except Exception:
        pass
    kb._INITIALIZED_PATHS.clear()
    # Reset module-level poll state so tests don't leak into each other.
    kt._comment_watermark.clear()
    kt._own_comment_ids.clear()
    kt._comment_poll_last_attempt = 0.0
    return home


def _unthrottle():
    """Bypass the inter-poll rate limit for deterministic tests."""
    kt._comment_poll_last_attempt = 0.0


def test_noop_without_worker_env(worker_home, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    agent = FakeAgent()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def test_seed_then_inject_new_comment(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="live task")
        kb.add_comment(conn, tid, author="desktop", body="pre-existing note")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = FakeAgent()

    # First poll seeds the watermark past the existing thread — no injection.
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="actually use the v2 API")
    finally:
        conn.close()

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is True
    assert len(agent.steers) == 1
    assert "v2 API" in agent.steers[0]

    # Watermark advanced — a re-poll with no new comments injects nothing.
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert len(agent.steers) == 1


def test_skips_own_authored_comments(worker_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="echo guard")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    agent = FakeAgent()

    _unthrottle()
    kt.inject_new_comments_from_env(agent)  # seed

    kt._handle_comment({"task_id": tid, "body": "i did a thing"})

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def test_same_profile_comment_from_another_writer_is_injected(worker_home, monkeypatch):
    """Incident t_acc5c920: the orchestrator (profile ``default``) posted a guard on a
    running ``default`` worker's card; the author-name filter dropped it while the later
    postflight comment got through. Both must reach the worker, guard first."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="replay t_acc5c920")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "default")
    agent = FakeAgent()

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False  # seed

    guard = ("guard from the parent card: never edit hermes-agent core; "
             "file an intake instead")
    _comment(tid, "default", guard)
    _comment(tid, "postflight_gate", "postflight: pass=20 warn=1 fail=0")

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is True
    assert len(agent.steers) == 1
    note = agent.steers[0]
    assert "never edit hermes-agent core" in note and "postflight: pass=20" in note
    assert note.index("never edit hermes-agent core") < note.index("postflight: pass=20")


def test_delegated_child_in_worker_process_neither_receives_nor_consumes_notes(worker_home, monkeypatch):
    """A delegate_task child inherits the worker's ``HERMES_KANBAN_TASK``; operator notes
    address the worker, so the child must not be steered by them and must not advance the
    shared watermark (which would make the worker miss them) (#112817)."""
    from agent.delegation_context import delegated_child_context

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="live task")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")

    worker = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(worker) is False  # seed

    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author="desktop", body="operator note for the worker")
    finally:
        conn.close()

    child = FakeAgent()
    with delegated_child_context():
        _unthrottle()
        assert kt.inject_new_comments_from_env(child) is False
    assert child.steers == []

    _unthrottle()
    assert kt.inject_new_comments_from_env(worker) is True
    assert "operator note" in worker.steers[0]


def test_skips_own_authored_comments_without_env_profile(worker_home, monkeypatch):
    """Own comments are skipped even when ``HERMES_PROFILE`` is absent: the skip keys
    on the comment ids this process wrote, not on a resolved profile name, so a
    worker's own notes can never steer its live turn as fake operator messages."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="identity echo guard")
    finally:
        conn.close()

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.delenv("HERMES_PROFILE_NAME", raising=False)
    agent = FakeAgent()

    _unthrottle()
    kt.inject_new_comments_from_env(agent)  # seed

    kt._handle_comment({"task_id": tid, "body": "note to self"})

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def _claimed_worker(monkeypatch, title: str) -> tuple[str, int]:
    """A claimed task (open run) with this process scoped to it as the worker."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title=title)
        task = kb.claim_task(conn, tid)
        assert task is not None and task.current_run_id
        run_id = int(task.current_run_id)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_PROFILE", "worker-bot")
    return tid, run_id


def _comment(tid: str, author: str, body: str) -> None:
    conn = kbc.connect()
    try:
        kb.add_comment(conn, tid, author=author, body=body)
    finally:
        conn.close()


def test_no_injection_after_own_run_ended(worker_home, monkeypatch):
    """After the worker's handoff ends its run, a postflight receipt addressed to the
    reviewer must not be steered into the still-alive worker as an operator note."""
    tid, run_id = _claimed_worker(monkeypatch, "handed off")
    agent = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False  # seed

    conn = kbc.connect()
    try:
        assert kb.request_review(conn, tid, summary="implemented", expected_run_id=run_id)
        ended = kb.get_run(conn, run_id)
        assert ended is not None and ended.ended_at is not None
    finally:
        conn.close()
    _comment(tid, "postflight_gate", "postflight: pass=25 warn=3 fail=2")

    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    _comment(tid, "desktop", "a later note")
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []


def test_injection_while_own_run_open(worker_home, monkeypatch):
    """An open run (e.g. a refused handoff) still receives the postflight receipt."""
    tid, _run_id = _claimed_worker(monkeypatch, "still mine")
    agent = FakeAgent()
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is False  # seed

    _comment(tid, "postflight_gate", "postflight: fail=2 broad-except")
    _unthrottle()
    assert kt.inject_new_comments_from_env(agent) is True
    assert "broad-except" in agent.steers[0]
