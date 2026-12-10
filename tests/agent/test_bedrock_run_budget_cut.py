"""--run-budget on the Bedrock Converse stream (#127773): a stream opened before the deadline stops
at its first event after it, comes back marked ``_run_budget_spent`` with ``finish_reason=length``
and carries no half-finished toolUse; a stream opened after the deadline (the grace call) and a
stream whose ``messageStop`` already arrived are left complete."""
import time
from types import SimpleNamespace
from unittest.mock import patch

from agent import chat_completion_helpers as cch
from tests.agent.test_bedrock_interrupt_post_worker import _FakeAgent

_TICK = 0.1
_TEXT_EVENTS = 30


def _text(char="x"):
    return {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": char}}}


def _stop_events():
    return [{"contentBlockStop": {"contentBlockIndex": 0}}, {"messageStop": {"stopReason": "end_turn"}}]


class _ProviderStream:
    """A boto3 EventStream stand-in: yields ``events``, sleeping ``delay`` before each one whose
    index is in ``slow`` (default: every event)."""

    def __init__(self, events, slow=None, delay=_TICK):
        self.events, self.slow, self.delay, self.closed, self.delivered = events, slow, delay, False, 0

    def __iter__(self):
        for i, event in enumerate(self.events):
            if self.slow is None or i in self.slow:
                time.sleep(self.delay)  # health: allow HX013 -- the run deadline must pass mid-stream
            self.delivered += 1
            yield event

    def close(self):
        self.closed = True


def _agent(budget_seconds=None, seconds_left=None):
    agent = _FakeAgent()
    agent.run_budget_seconds = budget_seconds
    agent._run_budget_started_at = (time.time() - budget_seconds + seconds_left) if budget_seconds else None
    return agent


def _call(agent, provider_stream):
    fake_client = SimpleNamespace(converse_stream=lambda **kw: {"stream": provider_stream})
    with patch("agent.bedrock_adapter._get_bedrock_runtime_client", return_value=fake_client), \
         patch("agent.bedrock_adapter.normalize_converse_response", side_effect=lambda r: r), \
         patch("agent.bedrock_adapter.is_stale_connection_error", return_value=False), \
         patch("agent.bedrock_adapter.is_streaming_access_denied_error", return_value=False), \
         patch("agent.bedrock_adapter.invalidate_runtime_client", lambda *a, **k: None):
        started = time.time()
        response = cch.interruptible_streaming_api_call(
            agent, {"__bedrock_region__": "us-east-1", "__bedrock_converse__": True})
        return response, time.time() - started


def _full_text_stream():
    return _ProviderStream([_text() for _ in range(_TEXT_EVENTS)] + _stop_events())


def test_bedrock_stream_cut_at_run_budget():
    provider = _full_text_stream()
    response, elapsed = _call(_agent(budget_seconds=10, seconds_left=0.5), provider)

    assert elapsed < 2
    assert getattr(response, "_run_budget_spent", False) is True
    choice = response.choices[0]
    assert choice.finish_reason == "length"
    assert 0 < len(choice.message.content) < _TEXT_EVENTS
    assert provider.closed is True


def test_bedrock_stream_no_budget_runs_to_end():
    provider = _full_text_stream()
    response, _ = _call(_agent(), provider)

    assert provider.delivered == len(provider.events)
    assert response.choices[0].finish_reason == "stop"
    assert response.choices[0].message.content == "x" * _TEXT_EVENTS
    assert not hasattr(response, "_run_budget_spent")


def test_bedrock_grace_call_not_cut():
    provider = _ProviderStream([_text() for _ in range(5)] + _stop_events())
    response, _ = _call(_agent(budget_seconds=10, seconds_left=-1), provider)

    assert provider.delivered == len(provider.events)
    assert response.choices[0].finish_reason == "stop"
    assert response.choices[0].message.content == "xxxxx"
    assert not hasattr(response, "_run_budget_spent")


def test_bedrock_cut_drops_partial_tool_use():
    tool_start = {"contentBlockStart": {"contentBlockIndex": 1,
        "start": {"toolUse": {"toolUseId": "tu_1", "name": "terminal"}}}}
    tool_delta = {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"command": "l'}}}}
    more_input = {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": "s"}}}}
    events = [_text("a"), {"contentBlockStop": {"contentBlockIndex": 0}}, tool_start, tool_delta] \
        + [more_input] * 20 + [{"contentBlockStop": {"contentBlockIndex": 1}},
                               {"messageStop": {"stopReason": "tool_use"}}]
    # The first four events arrive at once (before the deadline); the input deltas trickle past it.
    provider = _ProviderStream(events, slow=set(range(4, len(events))))
    response, _ = _call(_agent(budget_seconds=10, seconds_left=0.5), provider)

    message = response.choices[0].message
    assert getattr(response, "_run_budget_spent", False) is True
    assert response.choices[0].finish_reason == "length"
    assert message.tool_calls is None
    assert not any("toolUse" in block for block in message.bedrock_content_blocks or ())
    assert message.content == "a"


def test_bedrock_cut_after_message_stop_is_complete():
    events = [_text() for _ in range(3)] + _stop_events() + [
        {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 3}}}]
    # Everything up to messageStop arrives at once; the trailing metadata lands past the deadline.
    provider = _ProviderStream(events, slow={len(events) - 1}, delay=0.8)
    response, _ = _call(_agent(budget_seconds=10, seconds_left=0.4), provider)

    assert response.choices[0].finish_reason == "stop"
    assert response.choices[0].message.content == "xxx"
    assert not hasattr(response, "_run_budget_spent")
