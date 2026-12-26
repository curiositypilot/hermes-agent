"""``kanban_create`` from a sandboxed worker: a card that would run outside the sandbox is held for
MB (blocked, unassigned); every other card, and every unsandboxed caller, is unchanged."""

from __future__ import annotations

import json

import pytest

CONFIG = """\
kanban:
  sandbox: bwrap
  sandbox_tenants: [boxed, boxed-two]
  sandbox_exempt_skills: [host-skill]
"""


def _skill(home, name):
    d = home / "skills" / "test" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test {name}.\n---\n\n# {name}\n", encoding="utf-8")


@pytest.fixture
def home(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(CONFIG, encoding="utf-8")
    for name in ("host-skill", "plain-skill"):
        _skill(home, name)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="worker-test", assignee="test-worker", tenant="boxed")
        kb.claim_task(conn, tid)
        run_id = kb._current_run_id(conn, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_TENANT", "boxed")
    monkeypatch.setenv("HERMES_SANDBOX", "bwrap")
    return home


def _create(**extra):
    import tools.kanban_tools
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools.registry import registry

    out = json.loads(registry.dispatch("kanban_create", {
        "title": "child", "assignee": "default", "body": "do it", **extra}))
    assert out.get("ok"), out
    with kbc.connect_closing() as conn:
        return out, kb.get_task(conn, out["task_id"])


@pytest.mark.parametrize("extra, reason", [
    ({"tenant": "open"}, "tenant open is not sandboxed"),
    ({"skills": ["host-skill"]}, "skill host-skill is exempt"),
    ({"tenant": "boxed-two", "skills": ["plain-skill", "host-skill"]}, "skill host-skill is exempt"),
    ({"tenant": "open", "triage": True}, "tenant open is not sandboxed"),
])
def test_card_that_leaves_the_sandbox_is_held(home, extra, reason):
    out, task = _create(**extra)
    assert (task.status, task.assignee) == ("blocked", None)
    assert reason in out["held"] and reason in task.body
    assert task.body.startswith("Ask: ") and task.body.endswith("do it")
    assert "assign `default`" in task.body


def test_held_card_is_not_promoted_by_the_dispatcher(home):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    _, task = _create(tenant="open")
    with kbc.connect_closing() as conn:
        kb.recompute_ready(conn)
        assert kb.get_task(conn, task.id).status == "blocked"


@pytest.mark.parametrize("extra", [{}, {"tenant": "boxed"}, {"tenant": "boxed-two"}, {"skills": ["plain-skill"]}])
def test_card_that_stays_sandboxed_is_unchanged(home, extra):
    out, task = _create(**extra)
    assert (task.status, task.assignee, task.body) == ("ready", "default", "do it")
    assert "held" not in out


@pytest.mark.parametrize("extra", [{"tenant": "open"}, {"skills": ["host-skill"]}])
def test_unsandboxed_caller_is_unchanged(home, monkeypatch, extra):
    monkeypatch.delenv("HERMES_SANDBOX")
    out, task = _create(**extra)
    assert (task.status, task.assignee, task.body) == ("ready", "default", "do it")
    assert "held" not in out


def test_unreadable_config_holds(home):
    (home / "config.yaml").write_text("kanban: [unclosed\n", encoding="utf-8")
    out, task = _create()
    assert task.status == "blocked" and "could not be read" in out["held"]


def _logged_errors(caplog):
    return [r.exc_info[0] for r in caplog.records if r.name == "hermes_cli.kanban_sandbox" and r.exc_info]


def test_undecodable_config_holds_and_logs_the_exact_error(home, caplog):
    (home / "config.yaml").write_bytes(CONFIG.encode() + b"# \xff\n")
    out, task = _create()
    assert (task.status, task.assignee) == ("blocked", None) and "UnicodeDecodeError" in out["held"]
    assert _logged_errors(caplog) == [UnicodeDecodeError]


def test_wrong_shape_config_is_a_reason_and_logs_the_exact_error(home, caplog):
    """Direct: with this config ``kanban_create`` itself refuses the card later on."""
    from hermes_cli.kanban_sandbox import host_run_reason
    (home / "config.yaml").write_text("kanban: [a]\n", encoding="utf-8")
    assert "could not be read (AttributeError)" in host_run_reason("boxed", None)
    assert _logged_errors(caplog) == [AttributeError]


def test_profile_worker_is_judged_by_the_root_config(home, monkeypatch):
    profile = home / "profiles" / "side"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("kanban:\n  sandbox: 'off'\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert _create()[1].status == "ready"
    assert _create(tenant="open")[1].status == "blocked"


def test_reused_idempotency_key_reports_the_existing_card(home, monkeypatch):
    monkeypatch.delenv("HERMES_SANDBOX")
    first, _ = _create(tenant="open", idempotency_key="k")
    monkeypatch.setenv("HERMES_SANDBOX", "bwrap")
    again, task = _create(tenant="open", idempotency_key="k")
    assert again["task_id"] == first["task_id"] and task.status == "ready" and "held" not in again
