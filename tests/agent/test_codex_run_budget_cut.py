"""A Codex Responses stream stops at the --run-budget deadline (#127773, Codex leg).

``run_codex_stream`` only watched interrupts and supersession, and its stale/TTFB watchdogs fire on
silence. A Codex stream that kept sending events past the deadline ran to its end, and a transport
drop after the deadline reopened the stream. Past the deadline the live stream now stops with its
text kept, and no new physical attempt starts; a stream opened after the deadline is the run's one
grace call and is not cut.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from agent.codex_runtime import run_codex_stream
from agent.turn_response_check import _derive_finish_reason


def _delta(text):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def _message_added():
    return SimpleNamespace(type="response.output_item.added",
                           item=SimpleNamespace(type="message", role="assistant", phase=None, id="m1"))


def _completed():
    return SimpleNamespace(type="response.completed",
                           response=SimpleNamespace(id="resp_1", status="completed", usage=None, output=[],
                                                    incomplete_details=None, error=None))


class _Client:
    """Fake OpenAI client: each ``responses.create`` call takes the next scripted event source."""

    def __init__(self, *sources):
        self.sources, self.creates = list(sources), 0
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.creates += 1
        return self.sources[min(self.creates, len(self.sources)) - 1]()


def _paced_text(steps, stop):
    """``steps`` distinct sentences 20 ms apart, then the terminal frame."""
    def source():
        yield _message_added()
        step = 0
        while step < steps and not stop.is_set():
            yield _delta(f"Step {step} is drafted. ")
            step += 1
            stop.wait(0.02)
        yield _completed()
    return source


def _agent(*, budget=None, started_ago=0.0):
    agent = SimpleNamespace(
        _interrupt_requested=False, show_commentary=False, interim_assistant_callback=None,
        _claim_stream_writer=lambda: 1, _stream_writer_is_current=lambda _token: True,
        _fire_stream_delta=lambda _text: None, _fire_reasoning_delta=lambda _text: None,
        _touch_activity=lambda _message: None, _client_log_context=lambda: "test-context",
    )
    if budget is not None:
        agent.run_budget_seconds, agent._run_budget_started_at = budget, time.time() - started_ago
    return agent


@pytest.fixture()
def stop():
    event = threading.Event()
    yield event
    event.set()


def test_live_stream_stops_at_the_deadline_and_keeps_its_text(stop):
    # Warm the lazy imports first: a stream that opens after the deadline is the uncut grace call.
    run_codex_stream(_agent(), {"model": "gpt-5.6-terra"}, client=_Client(_paced_text(1, stop)))
    agent = _agent(budget=10.0, started_ago=9.5)  # deadline 0.5 s ahead

    began = time.monotonic()
    final = run_codex_stream(agent, {"model": "gpt-5.6-terra"}, client=_Client(_paced_text(500, stop)))

    assert time.monotonic() - began < 5.0  # the uncut stream runs 10 s
    assert final._run_budget_spent is True
    assert final.output_text.startswith("Step 0 is drafted. ")
    assert [item.type for item in final.output][:1] == ["message"]
    assert final.output[0].content[0].text == final.output_text


def test_without_a_budget_the_same_stream_runs_to_its_terminal_frame(stop):
    final = run_codex_stream(_agent(), {"model": "gpt-5.6-terra"}, client=_Client(_paced_text(40, stop)))

    assert final.status == "completed"
    assert not getattr(final, "_run_budget_spent", False)
    assert final.output_text.count("is drafted.") == 40


def test_a_stream_opened_after_the_deadline_is_the_grace_call_and_finishes(stop):
    agent = _agent(budget=10.0, started_ago=60.0)

    final = run_codex_stream(agent, {"model": "gpt-5.6-terra"}, client=_Client(_paced_text(10, stop)))

    assert final.status == "completed"
    assert not getattr(final, "_run_budget_spent", False)
    assert final.output_text.count("is drafted.") == 10


def test_a_drop_after_the_deadline_is_not_reopened():
    def dropped():
        yield _message_added()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    agent = _agent(budget=10.0, started_ago=60.0)
    client = _Client(dropped, _paced_text(1, threading.Event()))

    with pytest.raises(httpx.RemoteProtocolError):
        run_codex_stream(agent, {"model": "gpt-5.6-terra"}, client=client)
    assert client.creates == 1


def test_a_drop_before_the_deadline_is_still_reopened():
    def dropped():
        yield _message_added()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    client = _Client(dropped, _paced_text(1, threading.Event()))

    final = run_codex_stream(_agent(budget=300.0), {"model": "gpt-5.6-terra"}, client=client)

    assert client.creates == 2
    assert final.status == "completed"


def test_a_cut_codex_response_routes_to_the_length_path():
    agent = SimpleNamespace(api_mode="codex_responses")
    cut = SimpleNamespace(status=None, incomplete_details=None, output=[], _run_budget_spent=True)
    capped = SimpleNamespace(status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                             output=[])
    agent._get_transport = lambda: SimpleNamespace(normalize_response=lambda r: SimpleNamespace(tool_calls=None))

    assert _derive_finish_reason(agent, cut, []) == "length"
    assert _derive_finish_reason(agent, capped, []) == "incomplete"
