"""Gateway provider-override credential resolution keys off the override's MODEL (#112600).

Channel overrides, persisted ``/model`` switches and API-server provider refreshes all resolve
credentials through ``gateway.run._resolve_runtime_agent_kwargs_for_provider``; without the model
the ladder keys off config's ``default`` and a ``*-free`` default decides the api_mode/base_url
for a Go-only model ("Model ... is not supported")."""

import json
import time

import pytest


@pytest.fixture()
def _zen_free_default_home(monkeypatch, tmp_path):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  default: mimo-v2.5-free\n  provider: opencode\n  base_url: https://opencode.ai/zen/v1\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-test-go")


def test_provider_override_runtime_uses_the_override_model(_zen_free_default_home):
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider

    runtime = _resolve_runtime_agent_kwargs_for_provider("opencode-go", target_model="mimo-v2.5")
    assert runtime["provider"] == "opencode-go"
    assert runtime["base_url"] == "https://opencode.ai/zen/go/v1"


def test_fallback_chain_runtime_uses_the_entry_model(_zen_free_default_home, monkeypatch):
    """The gateway's AuthError fallback goes through the shared ``resolve_runtime_with_fallback``
    walker (no gateway-private loop) and keeps the entry's own model."""
    import gateway.run as gateway_run
    import hermes_cli.runtime_provider as rp
    from hermes_cli.auth import AuthError

    real_resolve = rp.resolve_runtime_provider

    def primary_auth_fails(**kw):
        if kw.get("requested") is None:  # the primary, resolved from config.yaml
            raise AuthError("primary quota exhausted (429)")
        return real_resolve(**kw)

    monkeypatch.setattr(rp, "resolve_runtime_provider", primary_auth_fails)
    monkeypatch.setattr(gateway_run, "_load_gateway_config",
                        lambda: {"fallback_model": [{"provider": "opencode-go", "model": "mimo-v2.5"}]})
    fb = gateway_run._resolve_runtime_agent_kwargs()
    assert fb["model"] == "mimo-v2.5"
    assert fb["provider"] == "opencode-go"
    assert fb["base_url"] == "https://opencode.ai/zen/go/v1"


_OPUS, _SONNET = "claude-opus-5-6", "claude-sonnet-5-6"


@pytest.fixture()
def _anthropic_row_cooled_for(monkeypatch, tmp_path):
    """One Anthropic login, config default opus, with a cooldown on the given models only."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(f"model:\n  default: {_OPUS}\n  provider: anthropic\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run._hermes_home", home)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no-claude"))
    for name in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def cool(*models):
        now = time.time()
        (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {"anthropic": [{
            "id": "row0", "label": "l0", "auth_type": "oauth", "priority": 0, "source": "manual:hermes_pkce",
            "access_token": "tok-0", "refresh_token": "ref-0", "last_status": "ok", "request_count": 0,
            "base_url": "https://api.anthropic.com", "expires_at_ms": int((now + 6 * 3600) * 1000),
            "model_cooldowns": {model: now + 3000 for model in models}}]}}))
    return cool


def _chat(channel_model=None, override=None):
    from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {"s": override} if override else {}
    channels = {"c": ChannelOverride(model=channel_model)} if channel_model else {}
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, channel_overrides=channels)})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", user_id="u")
    return runner._resolve_session_agent_runtime(source=source, session_key="s")


@pytest.mark.parametrize("cooled, channel_model, sent", [
    (_SONNET, None, _OPUS),
    (_OPUS, _SONNET, _SONNET),
])
def test_chat_is_not_blocked_by_another_models_cooldown(_anthropic_row_cooled_for, cooled, channel_model, sent):
    _anthropic_row_cooled_for(cooled)
    model, runtime = _chat(channel_model)
    assert (model, runtime["provider"], runtime["api_key"]) == (sent, "anthropic", "tok-0")


@pytest.mark.parametrize("cooled, channel_model", [
    ((_OPUS,), None),
    ((_SONNET,), _SONNET),
    ((_OPUS, _SONNET), None),
])
def test_chat_is_still_blocked_by_its_own_models_cooldown(_anthropic_row_cooled_for, cooled, channel_model):
    _anthropic_row_cooled_for(*cooled)
    with pytest.raises(RuntimeError):
        _chat(channel_model)


@pytest.mark.parametrize("cooled, attached", [(_OPUS, True), (_SONNET, False)])
def test_session_pick_gets_its_pool_unless_its_own_model_cools(_anthropic_row_cooled_for, cooled, attached):
    _anthropic_row_cooled_for(cooled)
    model, runtime = _chat(override={
        "model": _SONNET, "provider": "anthropic", "api_key": "tok-0",
        "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages"})
    assert model == _SONNET
    assert (runtime["credential_pool"] is not None) is attached


_WALLED_PRIMARY = (
    "model:\n  default: claude-opus-5-6\n  provider: anthropic\n"
    "custom_providers:\n"
    "  - {name: local, base_url: 'http://127.0.0.1:9/v1', api_key: x, model: qwen}\n"
    "  - {name: other, base_url: 'http://127.0.0.1:8/v1', api_key: y, model: glm}\n")
_CHAIN = "fallback_providers:\n  - {provider: 'custom:other', model: glm}\n"
_LOCAL_URL, _OTHER_URL = "http://127.0.0.1:9/v1", "http://127.0.0.1:8/v1"


@pytest.fixture()
def _route_with_primary_down(_anthropic_row_cooled_for, tmp_path):
    """Resolve one chat's route while the default provider refuses: ``(model, base_url, notice)``."""
    from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    _anthropic_row_cooled_for(_OPUS, _SONNET)

    def route(channel=None, pick=None, chain=True):
        (tmp_path / "hermes" / "config.yaml").write_text(_WALLED_PRIMARY + (_CHAIN if chain else ""))
        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {"s": pick} if pick else {}
        runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
            enabled=True, channel_overrides={"c": ChannelOverride(**channel)} if channel else {})})
        model, runtime = runner._resolve_session_agent_runtime(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="c", user_id="u"), session_key="s")
        return model, runtime["base_url"], runner._pre_agent_fallback_notice
    return route


@pytest.mark.parametrize("named", [{"channel": {"model": _SONNET}}, {"pick": {"model": _SONNET}}])
def test_fallback_entry_model_outranks_a_model_named_without_a_provider(_route_with_primary_down, named):
    model, url, notice = _route_with_primary_down(**named)
    assert (model, url) == ("glm", _OTHER_URL)
    assert f"anthropic/{_SONNET}" in notice and "custom:other/glm" in notice


@pytest.mark.parametrize("chain", [True, False])
def test_channel_with_its_own_provider_ignores_the_default_providers_outage(_route_with_primary_down, chain):
    channel = {"model": "qwen", "provider": "custom:local"}
    assert _route_with_primary_down(channel, chain=chain) == ("qwen", _LOCAL_URL, None)


def test_channel_whose_own_provider_is_down_is_still_refused(_route_with_primary_down):
    with pytest.raises(RuntimeError):
        _route_with_primary_down({"model": _SONNET, "provider": "anthropic"})


def test_session_pick_keeps_its_endpoint_on_a_channel_with_its_own_provider(_route_with_primary_down):
    channel = {"model": "qwen", "provider": "custom:local"}
    assert _route_with_primary_down(channel, {"model": "glm", "provider": "custom:other"}) == ("glm", _OTHER_URL, None)
    # A pick whose provider is down runs the channel's route, and the notice says so.
    model, url, notice = _route_with_primary_down(channel, {"model": _SONNET, "provider": "anthropic"})
    assert (model, url) == ("qwen", _LOCAL_URL) and notice.endswith("using custom/qwen for this response.")
