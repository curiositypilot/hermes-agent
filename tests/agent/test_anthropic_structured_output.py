"""Structured-output translation for Anthropic auxiliary calls."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import auxiliary_client as ac
from agent.auxiliary_error_shapes import AuxSchemaEnforcementError


def _capture_anthropic_kwargs(
    extra_body: dict | None, *, model: str = "claude-sonnet-4-6",
    async_call: bool = False, top_level_kwargs: dict | None = None,
) -> dict:
    from agent.auxiliary_client import (
        _AnthropicCompletionsAdapter,
        _AsyncAnthropicCompletionsAdapter,
    )

    captured = {}
    sync_adapter = _AnthropicCompletionsAdapter(
        MagicMock(name="anthropic_client"), model, is_oauth=False,
    )
    adapter = (
        _AsyncAnthropicCompletionsAdapter(sync_adapter)
        if async_call
        else sync_adapter
    )

    def _fake_create(_client, api_kwargs, **_kwargs):
        captured.update(api_kwargs)
        return SimpleNamespace()

    normalized = SimpleNamespace(
        content="ok",
        tool_calls=None,
        reasoning=None,
        finish_reason="stop",
    )
    call_kwargs = dict(top_level_kwargs or {})
    if extra_body is not None:
        call_kwargs["extra_body"] = extra_body
    with patch(
        "agent.anthropic_adapter.create_anthropic_message",
        side_effect=_fake_create,
    ), patch("agent.transports.get_transport") as mock_get_transport:
        mock_get_transport.return_value.normalize_response.return_value = normalized
        call = adapter.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=64,
            **call_kwargs,
        )
        if async_call:
            asyncio.run(call)

    return captured


def _assert_no_raw_response_format(api_kwargs: dict) -> None:
    assert "response_format" not in api_kwargs
    assert "response_format" not in api_kwargs.get("extra_body", {})


def test_json_schema_response_format_uses_native_output_config():
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }
    api_kwargs = _capture_anthropic_kwargs({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "thread_title",
                "schema": schema,
                "strict": False,
            },
        },
    })

    assert api_kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": schema,
    }
    _assert_no_raw_response_format(api_kwargs)


def test_json_object_response_format_uses_permissive_object_schema():
    api_kwargs = _capture_anthropic_kwargs({
        "response_format": {"type": "json_object"},
    })

    assert api_kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }
    _assert_no_raw_response_format(api_kwargs)


def test_response_format_merges_with_adaptive_thinking_effort():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    api_kwargs = _capture_anthropic_kwargs({
        "reasoning": {"enabled": True, "effort": "high"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"schema": schema},
        },
    })

    assert api_kwargs["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert api_kwargs["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
    }
    _assert_no_raw_response_format(api_kwargs)


def test_unrelated_extra_body_keys_still_pass_through():
    api_kwargs = _capture_anthropic_kwargs({
        "response_format": {"type": "json_object"},
        "metadata": {"user_id": "thread-autotitle"},
        "vendor_option": True,
    })

    assert api_kwargs["extra_body"] == {
        "metadata": {"user_id": "thread-autotitle"},
        "vendor_option": True,
    }
    _assert_no_raw_response_format(api_kwargs)


def test_async_anthropic_adapter_uses_the_same_translation():
    schema = {"type": "object"}
    api_kwargs = _capture_anthropic_kwargs(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": schema},
            },
        },
        async_call=True,
    )

    assert api_kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": schema,
    }
    _assert_no_raw_response_format(api_kwargs)


def test_top_level_response_format_kwarg_is_translated_not_dropped():
    """#85626 review, point 2: the top-level kwarg shape must also translate.

    ``client.chat.completions.create(..., response_format=...)`` is the
    OpenAI SDK's documented call shape. The adapter builds the Messages body
    from a fixed allow-list of kwargs, so before this an unrecognized
    top-level kwarg was dropped on the floor: the request succeeded, but the
    schema contract silently became prompt compliance. Pin-test pattern from
    PR #85626 (Matt McClean), adapted from strip to translate semantics.
    """
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }
    api_kwargs = _capture_anthropic_kwargs(
        None,
        top_level_kwargs={
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "session_title", "schema": schema},
            },
        },
    )

    assert api_kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": schema,
    }
    _assert_no_raw_response_format(api_kwargs)


def test_extra_body_response_format_wins_over_top_level_kwarg():
    """When both shapes are present, extra_body wins.

    Every in-tree caller uses the extra_body shape. The top-level kwarg is
    the compatibility path, so it must not override an explicit extra_body
    value when a caller somehow sends both.
    """
    eb_schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    top_schema = {"type": "object", "properties": {"b": {"type": "string"}}}
    api_kwargs = _capture_anthropic_kwargs(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": eb_schema},
            },
        },
        top_level_kwargs={
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": top_schema},
            },
        },
    )

    assert api_kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": eb_schema,
    }
    _assert_no_raw_response_format(api_kwargs)


_MODEL = "claude-sonnet-5-6"
_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "session_title", "schema": {"type": "object"}},
}


def _message(stop_reason: str, text: str, *, tokens: tuple[int, int] = (10, 5)) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


def _failed(tokens: tuple[int, int] = (10, 5)) -> SimpleNamespace:
    return _message("schema_enforcement_failed", '{"title":"partial"}', tokens=tokens)


class _Wire:
    """Stands in for ``create_anthropic_message``: replays ``responses``, records each request, and
    drops a key in place the way the real boundary sanitizer does."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests: list[dict] = []

    def __call__(self, _client, api_kwargs, **_kwargs):
        self.requests.append(dict(api_kwargs))
        api_kwargs.pop("output_config", None)
        return self._responses.pop(0)


def _create(wire: _Wire, *, async_call: bool):
    adapter = ac._AnthropicCompletionsAdapter(MagicMock(name="anthropic_client"), _MODEL)
    kwargs = dict(model=_MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=64,
                  extra_body={"response_format": _RESPONSE_FORMAT})
    with patch("agent.anthropic_adapter.create_anthropic_message", side_effect=wire):
        if async_call:
            return asyncio.run(ac._AsyncAnthropicCompletionsAdapter(adapter).create(**kwargs))
        return adapter.create(**kwargs)


@pytest.mark.parametrize("async_call", [False, True])
def test_schema_failure_is_resent_once_and_the_second_answer_returned(async_call):
    wire = _Wire(_failed((10, 5)), _message("end_turn", '{"title":"Good"}', tokens=(11, 7)))

    response = _create(wire, async_call=async_call)

    assert len(wire.requests) == 2
    assert wire.requests[0] == wire.requests[1]
    assert "format" in wire.requests[1]["output_config"]
    assert response.choices[0].message.content == '{"title":"Good"}'
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (21, 12, 33)


@pytest.mark.parametrize("async_call", [False, True])
def test_schema_failure_twice_stops_after_two_sends_without_content(async_call):
    wire = _Wire(_failed(), _failed())

    response = _create(wire, async_call=async_call)

    assert len(wire.requests) == 2
    assert response.choices[0].finish_reason == "schema_enforcement_failed"
    assert response.choices[0].message.content is None


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "refusal"])
def test_other_stop_reasons_are_not_resent(stop_reason, async_call):
    wire = _Wire(_message(stop_reason, "{}"))

    _create(wire, async_call=async_call)

    assert len(wire.requests) == 1


@pytest.mark.parametrize("async_call", [False, True])
def test_response_without_stop_reason_is_not_resent(async_call):
    wire = _Wire(SimpleNamespace())
    normalized = SimpleNamespace(content="ok", tool_calls=None, reasoning=None, finish_reason="stop")

    with patch("agent.transports.get_transport") as get_transport:
        get_transport.return_value.normalize_response.return_value = normalized
        response = _create(wire, async_call=async_call)

    assert len(wire.requests) == 1
    assert response.usage is None


@pytest.mark.parametrize("async_call", [False, True])
def test_unmet_schema_reaches_the_caller_without_fallback_or_quarantine(async_call):
    """One bad schema must not cost another provider's call or hide the anthropic provider."""
    wire = _Wire(_failed((10, 5)), _failed((11, 7)))
    sync_client = ac.AnthropicAuxiliaryClient(MagicMock(), _MODEL, "key", "https://api.anthropic.com")
    client = ac.AsyncAnthropicAuxiliaryClient(sync_client) if async_call else sync_client
    fallback = MagicMock(name="fallback_client")
    call_kwargs = dict(task="title_generation", messages=[{"role": "user", "content": "hi"}], max_tokens=64,
                       extra_body={"response_format": _RESPONSE_FORMAT})
    ac._reset_aux_unhealthy_cache()
    with patch("agent.anthropic_adapter.create_anthropic_message", side_effect=wire), \
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("auto", None, None, None, None)), \
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, _MODEL)), \
            patch("agent.auxiliary_client._try_configured_fallback_chain",
                  return_value=(fallback, "modelB", "custom")) as chain, \
            patch("agent.aux_accounting.record_aux_usage") as record:
        with pytest.raises(AuxSchemaEnforcementError, match=f"title_generation.*{_MODEL}"):
            if async_call:
                asyncio.run(ac.async_call_llm(**call_kwargs))
            else:
                ac.call_llm(**call_kwargs)

    assert len(wire.requests) == 2
    record.assert_called_once()
    usage = record.call_args.args[0].usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (21, 12)
    chain.assert_not_called()
    fallback.chat.completions.create.assert_not_called()
    assert not ac._aux_unhealthy_until
