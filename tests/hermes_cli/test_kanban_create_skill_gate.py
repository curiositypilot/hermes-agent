"""``create_task`` refuses a skill pin the assignee's profile cannot load (t_fd88ada1).

Before this gate a dead pin was stored as-is and the worker crashed twice with
``kanban_skills_unavailable`` at spawn, then gave up. The check uses the worker's own
resolver (``skill_view``) under the assignee's home, so it must agree with spawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_skills as kbs


def _seed_skill(home: Path, name: str) -> None:
    skill_dir = home / "skills" / "test" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Test skill {name}.\n---\n\n# {name}\n\nBody.\n",
        encoding="utf-8",
    )


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    _seed_skill(home, "good-skill")
    kb.init_db()
    return home


def _count() -> int:
    with kbc.connect_closing() as conn:
        return len(kb.list_tasks(conn))


def _create(**kwargs) -> str:
    with kbc.connect_closing() as conn:
        return kb.create_task(conn, title="skill gate probe", **kwargs)


def _skills_of(task_id: str):
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
    assert task is not None
    return task.skills


def test_installed_skill_pin_is_stored(kanban_home):
    task_id = _create(assignee="default", skills=["good-skill"])
    assert _skills_of(task_id) == ["good-skill"]


def test_uninstalled_skill_pin_is_refused(kanban_home):
    before = _count()
    with pytest.raises(ValueError, match=r"not installed.*no-such-skill-xyz"):
        _create(assignee="default", skills=["no-such-skill-xyz"])
    assert _count() == before


def test_mixed_pin_names_only_the_missing_one(kanban_home):
    with pytest.raises(ValueError) as excinfo:
        _create(assignee="default", skills=["good-skill", "no-such-skill-xyz"])
    message = str(excinfo.value)
    assert "no-such-skill-xyz" in message
    assert "good-skill" not in message


def test_disabled_skill_is_refused(kanban_home):
    (kanban_home / "config.yaml").write_text("skills:\n  disabled:\n    - good-skill\n", encoding="utf-8")
    with pytest.raises(ValueError, match="good-skill"):
        _create(assignee="default", skills=["good-skill"])


def test_no_assignee_skips_check(kanban_home):
    task_id = _create(assignee=None, skills=["no-such-skill-xyz"])
    assert _skills_of(task_id) == ["no-such-skill-xyz"]


def test_no_skills_skips_check(kanban_home, monkeypatch):
    from tools import skills_tool

    def _never(*_a, **_kw):
        raise AssertionError("skill resolver called for a card without skill pins")

    monkeypatch.setattr(skills_tool, "skill_view", _never)
    assert _create(assignee="default", skills=None)
    assert _create(assignee="default", skills=[])
    assert kbs.missing_task_skills(None, "default") == []


def test_profile_scoped_resolution(kanban_home):
    from hermes_cli import profiles

    worker_home = profiles.create_profile("worker", no_alias=True, no_skills=True)
    with pytest.raises(ValueError, match=r"'worker'.*good-skill"):
        _create(assignee="worker", skills=["good-skill"])
    _seed_skill(Path(worker_home), "good-skill")
    task_id = _create(assignee="worker", skills=["good-skill"])
    assert _skills_of(task_id) == ["good-skill"]


def test_kanban_create_tool_reports_refusal(kanban_home):
    from tools import kanban_tools as kt

    before = _count()
    result = json.loads(kt._handle_create(
        {"title": "tool probe", "assignee": "default", "skills": ["no-such-skill-xyz"]},
    ))
    assert "not installed" in json.dumps(result)
    assert not result.get("ok")
    assert _count() == before
