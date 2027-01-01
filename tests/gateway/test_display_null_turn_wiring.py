"""A profile config with `display: null` must not crash turn wiring.

`user_config.get("display", {})` returns None when the key is present but null
(bare `display:` in YAML), so the chained `.get("memory_notifications")` raised
AttributeError on every real gateway turn (#105674). Oneshot turns bypass
`_wire_turn_agent_callbacks`, which masked the regression during smoke tests.
"""

from __future__ import annotations

import types

import pytest

from gateway.run_turn_runner import TurnRunner


def _wire(user_config, platform="telegram", *, ctx_attrs=None, stream_delta_cb=None, interim_cb=None, **runner_attrs):
    """Run `_wire_turn_agent_callbacks` over minimal fakes; return the agent."""
    agent = types.SimpleNamespace()
    ctx = types.SimpleNamespace(
        progress_callback=None,
        native_tool_start_callback=None,
        voice_ack_callback=None,
        _voice_ack_guild=[None],
        voice_turn=False,
        _native_slack_task_cards=False,
        native_tool_complete_callback=None,
        _step_callback_sync=None,
        _hooks_ref=types.SimpleNamespace(loaded_hooks=[]),
        _status_callback_sync=None,
        _event_callback_sync=None,
        _status_adapter=None,
        session_key="",
        user_config=user_config,
        source=types.SimpleNamespace(platform=platform),
        mute_notification_reply=False,
        _thinking_enabled=False,
        agent_holder=[None],
        tools_holder=[None],
        process_task_id=None,
        process_baseline=None,
        process_home="",
        run_generation=0,
    )
    vars(ctx).update(ctx_attrs or {})
    holder = types.SimpleNamespace(
        _ctx=ctx,
        _approval_owner=None,
        _runner=types.SimpleNamespace(
            _service_tier=None,
            _consume_pending_turn_sidecar_notes=lambda key: [],
            _reply_will_be_spoken=lambda source, message_type: False,
            **runner_attrs,
        ),
        _make_bg_review_callbacks=lambda: (lambda message: None, lambda: None),
        _merge_turn_request_overrides=TurnRunner._merge_turn_request_overrides,
        _clarify_callback_sync=lambda *a, **k: None,
        _notice_callback_sync=lambda *a, **k: None,
        _attach_session_title_callback=lambda agent, ctx: None,
    )
    TurnRunner._wire_turn_agent_callbacks(holder, agent, {}, None, stream_delta_cb, interim_cb, False)
    return agent


@pytest.mark.parametrize("user_config", [{"display": None}, {}])
def test_null_or_missing_display_falls_back_to_on(user_config):
    agent = _wire(user_config)
    assert agent.memory_notifications == "on"


def test_memory_notifications_setting_still_applies():
    agent = _wire({"display": {"memory_notifications": "verbose"}})
    assert agent.memory_notifications == "verbose"


_BUZZ_OFF = {"display": {"memory_notifications": "on", "platforms": {"buzz": {"memory_notifications": "off"}}}}


def test_per_platform_memory_notifications_override_wins():
    assert _wire(_BUZZ_OFF, platform="buzz").memory_notifications == "off"


def test_other_platform_keeps_the_global_memory_notifications():
    assert _wire(_BUZZ_OFF, platform="telegram").memory_notifications == "on"


def test_per_platform_bool_false_reads_as_off():
    cfg = {"display": {"platforms": {"buzz": {"memory_notifications": False}}}}
    assert _wire(cfg, platform="buzz").memory_notifications == "off"


def test_null_display_with_platform_reads_as_on():
    assert _wire({"display": None}, platform="buzz").memory_notifications == "on"


def test_platform_block_without_the_key_falls_back_to_global():
    cfg = {"display": {"memory_notifications": "verbose", "platforms": {"buzz": {"tool_progress": "off"}}}}
    assert _wire(cfg, platform="buzz").memory_notifications == "verbose"


def test_platform_enum_resolves_its_config_key():
    from gateway.config import Platform

    cfg = {"display": {"memory_notifications": "on", "platforms": {"telegram": {"memory_notifications": "off"}}}}
    assert _wire(cfg, platform=Platform.TELEGRAM).memory_notifications == "off"
