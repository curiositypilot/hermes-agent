"""kanban.worker_prompt: a dispatcher-owned worker's lean prompt (no SOUL.md, no skills index,
a two-line preamble) and the "full" opt-out. Intake t_f075a398 (context-eval trims 1-3)."""

import json
import logging
from types import SimpleNamespace

import pytest

from agent import kanban_worker_protocol as kwp
from agent import prompt_builder
from agent.system_prompt import build_system_prompt
from hermes_cli.config_defaults import DEFAULT_CONFIG

SOUL_HEADING = "# SOUL.md"
PREAMBLE_FIRST_LINE = kwp.LEAN_WORKER_PREAMBLE.splitlines()[0]
WORKER_BLOCKS = ("# Kanban task execution protocol", "# Finishing the job", "# Parallel tool calls",
                 "## Mid-turn user steering")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A temp HERMES_HOME with a SOUL.md and one skill, plus a clean per-process lean memo."""
    hermes_home = tmp_path / "home"
    skill = hermes_home / "skills" / "devops" / "demo-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo-skill\ndescription: a demo skill\n---\n", encoding="utf-8")
    (hermes_home / "SOUL.md").write_text(f"{SOUL_HEADING}\n\nBe kind.\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.chdir(tmp_path)
    kwp._lean_for_task.cache_clear()
    prompt_builder.clear_skills_system_prompt_cache(clear_snapshot=True)
    yield hermes_home
    kwp._lean_for_task.cache_clear()
    prompt_builder.clear_skills_system_prompt_cache(clear_snapshot=True)


def _set_worker_prompt(home, value):
    config = {"kanban": {"worker_prompt": value}} if value is not None else {}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON is valid YAML


def _agent(platform, worker):
    return SimpleNamespace(
        load_soul_identity=True, skip_context_files=False,
        valid_tool_names={"skill_view", "skills_list", "terminal", *({"kanban_show"} if worker else ())},
        _task_completion_guidance=True, _parallel_tool_call_guidance=True, _tool_use_enforcement=False,
        _environment_probe=False, _kanban_worker_guidance=None, _memory_store=None, _memory_manager=None,
        model="", provider="", platform=platform, pass_session_id=False, session_id="",
        _emit_status=lambda *_a, **_k: None,
    )


def _worker_prompt(home, monkeypatch, value):
    _set_worker_prompt(home, value)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_lean_worker")
    # No board in the temp home: the protocol falls back to the widest implementer composition.
    return build_system_prompt(_agent("kanban", worker=True))


@pytest.mark.parametrize("value", [None, "lean"])
def test_lean_worker_prompt_drops_soul_and_skills_index(home, monkeypatch, value):
    prompt = _worker_prompt(home, monkeypatch, value)

    assert PREAMBLE_FIRST_LINE in prompt
    assert SOUL_HEADING not in prompt
    assert "<available_skills>" not in prompt
    for block in WORKER_BLOCKS:
        assert block in prompt


def test_full_worker_prompt_keeps_soul_and_skills_index(home, monkeypatch):
    prompt = _worker_prompt(home, monkeypatch, "full")

    assert SOUL_HEADING in prompt
    assert "<available_skills>" in prompt and "demo-skill" in prompt
    assert PREAMBLE_FIRST_LINE not in prompt


@pytest.mark.parametrize("platform", ["cli", "telegram", "cron"])
def test_non_worker_prompt_ignores_the_flag(home, monkeypatch, platform):
    prompts = []
    for value in ("lean", "full"):
        _set_worker_prompt(home, value)
        kwp._lean_for_task.cache_clear()
        prompts.append(build_system_prompt(_agent(platform, worker=False)))

    assert prompts[0] == prompts[1]
    assert SOUL_HEADING in prompts[0] and PREAMBLE_FIRST_LINE not in prompts[0]


def test_unknown_value_warns_and_uses_the_default(home, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="agent.kanban_worker_protocol"):
        prompt = _worker_prompt(home, monkeypatch, "bogus")

    assert [r for r in caplog.records if "kanban.worker_prompt" in r.getMessage()]
    kwp._lean_for_task.cache_clear()
    assert prompt == _worker_prompt(home, monkeypatch, DEFAULT_CONFIG["kanban"]["worker_prompt"])


def test_choice_is_fixed_for_the_process(home, monkeypatch):
    """A config edit mid-run must not change a rebuilt worker prompt (prompt cache)."""
    first = _worker_prompt(home, monkeypatch, "lean")
    _set_worker_prompt(home, "full")

    assert build_system_prompt(_agent("kanban", worker=True)) == first
