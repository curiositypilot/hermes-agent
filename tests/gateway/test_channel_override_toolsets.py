"""Per-channel toolset resolution through channel_overrides.

An explicit ``enabled_toolsets`` list replaces the platform list for that chat,
including ``[]`` (no tools). Omitting the key inherits the platform list. Adapter
route policy wins. An unreadable value is no tools, not the platform list.
Topic 1720 is the local-only case: terminal only, no MCP, and a known plugin
toolset that is not on the list stays off.
"""

import pytest

from gateway.config import ChannelOverride, GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.tools_config import _get_platform_tools


BASE_CONFIG = {"platform_toolsets": {"bluebubbles": ["web", "vision"]}}
MCP_CONFIG = {**BASE_CONFIG, "mcp_servers": {"probe": {"command": "true", "enabled": True}}}
GROUP = "-1003882011045"


@pytest.fixture
def xai_credentials(monkeypatch):
    monkeypatch.setattr("tools.toolsets._xai_credentials_present", lambda: True)


class _Adapter:
    def __init__(self, override=None):
        self.override = override

    def toolsets_for_source(self, source):
        return self.override


def _runner(channel_overrides=None, adapter_override=None, platform="bluebubbles"):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig.from_dict({
        "platforms": {
            platform: {
                "enabled": True,
                "channel_overrides": channel_overrides or {},
            }
        }
    })
    adapter = _Adapter(adapter_override)
    runner._delivery_adapter_for = lambda source: adapter
    return runner


def _source(chat_id="chat-1", *, thread_id=None, parent_chat_id=None, platform=Platform.BLUEBUBBLES):
    return SessionSource(
        platform=platform,
        chat_id=chat_id,
        thread_id=thread_id,
        parent_chat_id=parent_chat_id,
    )


def _resolve(runner, source=None, config=None, platform_key="bluebubbles"):
    return GatewayRunner._resolve_enabled_toolsets_for_source(
        runner, config or BASE_CONFIG, source or _source(), platform_key
    )


class TestChannelOverrideToolsetConfig:
    def test_absent_empty_and_nonempty_are_distinct_and_round_trip(self):
        absent = ChannelOverride.from_dict({"model": "example/model"})
        null = ChannelOverride.from_dict({"enabled_toolsets": None})
        empty = ChannelOverride.from_dict({"enabled_toolsets": []})
        populated = ChannelOverride.from_dict({"enabled_toolsets": [" web ", "", "file"]})

        assert absent.enabled_toolsets is None
        assert "enabled_toolsets" not in absent.to_dict()
        assert null.enabled_toolsets is None
        assert empty.enabled_toolsets == []
        assert empty.to_dict()["enabled_toolsets"] == []
        assert populated.enabled_toolsets == ["web", "file"]
        # A list saved as text, and a bare numeric name YAML read as an int.
        assert ChannelOverride.from_dict({"enabled_toolsets": "[terminal, no_mcp]"}).enabled_toolsets == ["terminal", "no_mcp"]
        assert ChannelOverride.from_dict({"enabled_toolsets": [12306]}).enabled_toolsets == ["12306"]

    def test_enabled_toolsets_round_trips_with_data_class_and_fallback_providers(self):
        raw = {
            "enabled_toolsets": "terminal, no_mcp",
            "data_class": "local-only",
            "fallback_providers": [],
            "provider": "custom:local-qwen4",
        }
        parsed = ChannelOverride.from_dict(raw)
        again = ChannelOverride.from_dict(parsed.to_dict())

        assert parsed.enabled_toolsets == ["terminal", "no_mcp"]
        assert parsed.data_class == "local-only"
        assert parsed.fallback_providers == []
        assert again.enabled_toolsets == parsed.enabled_toolsets
        assert again.data_class == parsed.data_class
        assert again.fallback_providers == parsed.fallback_providers


class TestChannelOverrideToolsetResolution:
    def test_channel_override_replaces_platform_defaults(self):
        runner = _runner({"chat-1": {"enabled_toolsets": ["terminal", "file", "no_mcp"]}})

        result = _resolve(runner)

        assert "terminal" in result and "file" in result
        assert "web" not in result and "vision" not in result
        assert "no_mcp" not in result

    def test_explicit_empty_override_exposes_no_tools(self):
        runner = _runner({"chat-1": {"enabled_toolsets": []}})

        assert _resolve(runner) == []

    def test_absent_override_uses_platform_defaults(self):
        runner = _runner({"chat-1": {"system_prompt": "Channel prompt"}})

        assert _resolve(runner) == sorted(_get_platform_tools(BASE_CONFIG, "bluebubbles"))

    def test_parent_channel_override_is_inherited(self):
        runner = _runner({"parent": {"enabled_toolsets": ["file"]}})

        assert _resolve(runner, _source("thread", parent_chat_id="parent")) == ["file"]

    def test_adapter_route_policy_wins_over_channel_override(self):
        runner = _runner(
            {"chat-1": {"enabled_toolsets": ["terminal"]}},
            adapter_override=["web"],
        )

        result = _resolve(runner)
        assert "web" in result
        assert "terminal" not in result

    def test_global_disabled_toolsets_still_win(self):
        runner = _runner({"chat-1": {"enabled_toolsets": ["terminal", "file"]}})
        config = {
            "platform_toolsets": BASE_CONFIG["platform_toolsets"],
            "agent": {"disabled_toolsets": ["terminal"]},
        }

        result = _resolve(runner, config=config)

        assert "terminal" not in result
        assert "file" in result

    def test_platform_restricted_toolset_is_filtered(self):
        override = ["file", "discord_admin"]
        runner = _runner({"chat-1": {"enabled_toolsets": override}})
        expected = sorted(_get_platform_tools(
            {"platform_toolsets": {"bluebubbles": override}}, "bluebubbles"
        ))

        assert _resolve(runner) == expected
        assert "discord_admin" not in expected

    def test_resolution_does_not_mutate_user_config(self):
        config = {"platform_toolsets": {"bluebubbles": ["web"]}}
        runner = _runner({"chat-1": {"enabled_toolsets": ["file"]}})

        _resolve(runner, config=config)

        assert config == {"platform_toolsets": {"bluebubbles": ["web"]}}

    def test_resolved_toolsets_participate_in_agent_cache_signature(self):
        common = ("example/model", {"provider": "test"})
        broad = GatewayRunner._agent_config_signature(*common, ["web", "file"], "")
        narrow = GatewayRunner._agent_config_signature(*common, ["file"], "")

        assert broad != narrow

    @pytest.mark.parametrize("value", [
        {"a": 1}, 5, True, [{"a": 1}], [None], ["terminal", None], [["terminal"]], "[terminal", "[{a: 1}]"])
    def test_unreadable_enabled_toolsets_on_local_only_exposes_no_tools(self, xai_credentials, value):
        raw = {"data_class": "local-only", "enabled_toolsets": value}
        assert ChannelOverride.from_dict(raw).enabled_toolsets == []

        runner = _runner({"chat-1": raw})

        assert _resolve(runner, config=MCP_CONFIG) == []

    @pytest.mark.parametrize("names", [[], ["no_mcp"]])
    def test_a_list_naming_no_toolset_exposes_no_tools(self, xai_credentials, names):
        assert _resolve(_runner({"chat-1": {"enabled_toolsets": names}}), config=MCP_CONFIG) == []

    def test_x_search_needs_its_name_on_the_channel_list(self, xai_credentials):
        """A bundle on the list turns x_search on for a platform with xAI credentials, never for a channel."""
        bundle = ["hermes-bluebubbles", "no_mcp"]
        assert "x_search" in _get_platform_tools({"platform_toolsets": {"bluebubbles": bundle}}, "bluebubbles")
        assert "x_search" not in _resolve(_runner({"chat-1": {"enabled_toolsets": bundle}}))
        assert _resolve(_runner({"chat-1": {"enabled_toolsets": ["x_search", "no_mcp"]}})) == ["x_search"]

    def test_topic_1720_is_terminal_only_and_siblings_keep_the_platform_list(self, monkeypatch):
        # Plugin keys are read inside tools.toolsets, not via the hermes_cli re-export.
        monkeypatch.setattr(
            "tools.toolsets._plugin_toolset_view", lambda: ({"camofox"}, {}))
        user_config = {
            "platform_toolsets": {"telegram": ["web", "file", "terminal", "camofox"]},
            "known_plugin_toolsets": {"telegram": ["camofox"]},
            "mcp_servers": {"probe": {"command": "true", "enabled": True}},
        }
        runner = _runner({
            "1720": {
                "provider": "custom:local-qwen4",
                "data_class": "local-only",
                "fallback_providers": [],
                "enabled_toolsets": ["terminal", "no_mcp"],
            },
            "4003": {"system_prompt": "You are a visual analysis specialist."},
        }, platform="telegram")

        def resolve(thread_id):
            source = _source(
                GROUP, thread_id=thread_id, platform=Platform.TELEGRAM)
            return _resolve(runner, source, user_config, "telegram")

        platform = sorted(_get_platform_tools(user_config, "telegram"))
        assert "probe" in platform and "camofox" in platform
        assert platform != ["terminal"]
        assert resolve("1720") == ["terminal"]
        assert resolve("4003") == platform
        assert resolve("17") == platform

    def test_channel_list_does_not_gain_an_unnamed_default_on_plugin(self, monkeypatch):
        monkeypatch.setattr(
            "tools.toolsets._plugin_toolset_view", lambda: ({"camofox"}, {}))
        user_config = {
            "platform_toolsets": {"matrix": ["web", "terminal", "browser"]},
            "mcp_servers": {"probe": {"command": "true", "enabled": True}},
        }
        runner = _runner({
            "room": {
                "data_class": "local-only",
                "enabled_toolsets": ["terminal", "no_mcp"],
            }
        }, platform="matrix")

        locked = _resolve(
            runner, _source("room", platform=Platform.MATRIX), user_config, "matrix")
        sibling = _resolve(
            runner, _source("other", platform=Platform.MATRIX), user_config, "matrix")

        assert locked == ["terminal"]
        assert "camofox" in sibling and "probe" in sibling
        assert sibling != ["terminal"]
