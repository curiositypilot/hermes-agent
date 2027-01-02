"""Tests for per-channel model and system prompt overrides (Fixes #1955)."""

from unittest.mock import patch

from gateway.config import (
    ChannelOverride,
    GatewayConfig,
    Platform,
    PlatformConfig,
)
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class TestResolveSessionAgentRuntimePriority:
    """Model/runtime priority: session /model → channel_overrides → global."""

    def test_channel_override_beats_global(self):
        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {}
        runner.config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(
                            model="channel/model",
                            provider="openrouter",
                        ),
                    },
                ),
            },
        )
        source = SessionSource(
            platform=Platform.DISCORD,
            chat_id="chan_1",
            user_id="u1",
        )
        with patch("gateway.run._resolve_gateway_model", return_value="global/model"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "anthropic",
                 "api_key": "k",
                 "base_url": "https://api.anthropic.com",
                 "api_mode": "chat_completions",
             }), \
             patch(
                 "gateway.run._resolve_runtime_agent_kwargs_for_provider",
                 return_value={
                     "provider": "openrouter",
                     "api_key": "k2",
                     "base_url": "https://openrouter.ai/api/v1",
                     "api_mode": "chat_completions",
                 },
             ):
            model, runtime = runner._resolve_session_agent_runtime(
                source=source,
                user_config={"model": {"default": "global/model"}},
            )
        assert model == "channel/model"
        assert runtime["provider"] == "openrouter"


def test_data_class_round_trips_through_platform_config():
    cfg = PlatformConfig.from_dict({"enabled": True, "channel_overrides": {
        "1720": {"model": "m", "data_class": "local-only"}, "4003": {"system_prompt": "p"}}})

    assert cfg.channel_overrides["1720"].data_class == "local-only"
    assert cfg.channel_overrides["4003"].data_class is None
    round_tripped = PlatformConfig.from_dict(cfg.to_dict()).channel_overrides
    assert round_tripped["1720"].data_class == "local-only"
    assert "data_class" not in round_tripped["4003"].to_dict()


def test_fallback_providers_round_trip_through_platform_config():
    chain = [{"provider": "openai-codex", "model": "gpt-6.1-terra"}]
    cfg = PlatformConfig.from_dict({"enabled": True, "channel_overrides": {"c1": {"model": "m", "fallback_providers": chain}}})

    assert cfg.channel_overrides["c1"].fallback_providers == chain
    assert PlatformConfig.from_dict(cfg.to_dict()).channel_overrides["c1"].fallback_providers == chain
