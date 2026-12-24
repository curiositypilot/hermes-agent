"""The terminal tool's own timeout, not the executor's generic deadline, ends a foreground call."""
import json

import pytest
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall


def _run(name, args):
    from agent.tool_executor import execute_tool_calls_sequential
    from run_agent import AIAgent

    agent = AIAgent(model="test-model", provider="openai", api_key="unused-test-key",
                    base_url="http://127.0.0.1:9/v1", enabled_toolsets=["terminal"], quiet_mode=True,
                    skip_context_files=True, skip_memory=True, save_trajectories=False)
    call = ChatCompletionMessageToolCall.model_validate({
        "id": "deadline-call", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}})
    messages = []
    execute_tool_calls_sequential(
        agent, ChatCompletionMessage(role="assistant", content=None, tool_calls=[call]),
        messages, "terminal-deadline", finalize=False)
    return messages[-1]["content"]


@pytest.fixture(autouse=True)
def short_generic_deadline(monkeypatch):
    from agent import tool_executor

    monkeypatch.setattr(tool_executor, "_resolve_sequential_tool_timeout", lambda: 1.0)
    monkeypatch.setenv("TERMINAL_ENV", "local")


@pytest.mark.platforms("linux")
def test_foreground_command_outlives_the_generic_deadline():
    result = json.loads(_run("terminal", {"command": "echo first; sleep 3; echo last", "timeout": 20}))
    assert result["exit_code"] == 0 and "last" in result["output"]


@pytest.mark.platforms("linux")
def test_own_timeout_returns_partial_output():
    result = json.loads(_run("terminal", {"command": "echo first; sleep 30", "timeout": 3}))
    assert result["exit_code"] == 124 and "first" in result["output"]


@pytest.mark.platforms("linux")
def test_default_timeout_is_honoured(monkeypatch):
    monkeypatch.setenv("TERMINAL_TIMEOUT", "20")
    result = json.loads(_run("terminal", {"command": "sleep 3; echo last"}))
    assert result["exit_code"] == 0 and "last" in result["output"]


def test_raised_foreground_cap_keeps_a_floor(monkeypatch):
    """A card with max_runtime raises the cap, so 900 s stays in the foreground there."""
    from tools import terminal_tool
    from tools.registry import registry

    assert registry.get_deadline_floor("terminal", {"command": "x", "timeout": 600}) == 600
    assert registry.get_deadline_floor("terminal", {"command": "x", "timeout": 900}) is None
    assert registry.get_deadline_floor("terminal", {"command": "x", "timeout": 600, "background": True}) is None
    monkeypatch.setattr(terminal_tool, "FOREGROUND_MAX_TIMEOUT", 3570)
    assert registry.get_deadline_floor("terminal", {"command": "x", "timeout": 900}) == 900
