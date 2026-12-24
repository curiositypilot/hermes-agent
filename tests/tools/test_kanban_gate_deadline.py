"""The hand-off tools run the card's ``test:`` contract inside the call, so their executor
deadline must outlast the gate; a shorter one reports a timeout while the gate runs on and
moves (or refuses) the card behind the worker's back."""
from __future__ import annotations

import json

import pytest
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

from agent.tool_dispatch_helpers import _extend_tool_timeout
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_test_gate
from hermes_cli.kanban_db_connect import connect
from tests.waiting import wait_until
from tools import kanban_tools

GENERIC_DEADLINE = 420.0
GATED_TOOLS = ("kanban_complete", "kanban_request_review")
# Seconds from call to gate result, recorded on real cards whose worker read a false timeout.
RECORDED_CALLS = (430, 438, 449, 550, 577, 584, 698, 2778, 2782)


@pytest.mark.parametrize("name", GATED_TOOLS)
def test_gated_tools_outlast_the_test_gate(name):
    assert _extend_tool_timeout(name, GENERIC_DEADLINE) > kanban_test_gate.TIMEOUT_SECONDS
    assert _extend_tool_timeout(name, None) is None  # a disabled deadline stays disabled


def test_other_kanban_tools_keep_the_generic_deadline():
    others = [name for name, *_ in kanban_tools._TOOLS if name not in GATED_TOOLS]
    assert others
    assert {name: _extend_tool_timeout(name, GENERIC_DEADLINE) for name in others} == dict.fromkeys(
        others, GENERIC_DEADLINE)


@pytest.mark.parametrize("name", GATED_TOOLS)
def test_recorded_calls_fit_the_budget(name):
    budget = _extend_tool_timeout(name, GENERIC_DEADLINE)
    assert [s for s in RECORDED_CALLS if not GENERIC_DEADLINE < s < budget] == []


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """A claimed card and the worker agent that owns it, under a 1 s generic deadline."""
    from hermes_cli.config import atomic_config_write, get_config_path
    from run_agent import AIAgent

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    atomic_config_write(get_config_path(), {"timeouts": {"tools": {"sequential_call": 1}}})
    kb.init_db()
    repo = tmp_path / "repo"
    repo.mkdir()
    with connect() as conn:
        def start(contract):
            tid = kb.create_task(conn, title="gated", assignee="default", workspace_kind="dir",
                                 workspace_path=str(repo), completion_contract=contract)
            monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
            monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(kb.claim_task(conn, tid).current_run_id))
            agent = AIAgent(model="test-model", provider="openai", api_key="unused-test-key",
                            base_url="http://127.0.0.1:9/v1", enabled_toolsets=["kanban"],
                            quiet_mode=True, skip_context_files=True, skip_memory=True,
                            save_trajectories=False)
            return tid, agent

        yield conn, start


def _call(conn, tid, agent, name):
    from agent.tool_executor import execute_tool_calls_sequential

    call = ChatCompletionMessageToolCall.model_validate({
        "id": "gate-call", "type": "function",
        "function": {"name": name, "arguments": json.dumps({"summary": "handed off"})}})
    messages = []
    execute_tool_calls_sequential(
        agent, ChatCompletionMessage(role="assistant", content=None, tool_calls=[call]),
        messages, "gate-deadline", finalize=False)
    # An abandoned call keeps its gate running; let it end before the temp board goes away.
    wait_until(lambda: conn.execute(
        "SELECT 1 FROM task_events WHERE task_id=? AND kind='test_gate'", (tid,)).fetchone(),
        timeout=30, what="the test gate finished")
    return messages[-1]["content"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("name, status", [("kanban_complete", "done"), ("kanban_request_review", "review")])
def test_slow_gate_result_reaches_the_worker(worker, name, status):
    conn, start = worker

    tid, agent = start("test:sleep 3")
    result = _call(conn, tid, agent, name)
    assert "timed out" not in result
    assert json.loads(result)["ok"] is True, result
    assert kb.get_task(conn, tid).status == status

    tid, agent = start("test:sleep 3; echo failing-assert; false")
    result = _call(conn, tid, agent, name)
    assert "failing-assert" in result and "timed out" not in result
    assert kb.get_task(conn, tid).status == "running"
