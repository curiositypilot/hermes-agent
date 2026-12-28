"""``/model --once`` with a provider (and ``/moa``) runs on the provider it names while the session's own
provider has no usable login. The turn used to resolve the session's route first and fail on it, or keep the
notice of a fallback it did not run on.

Drives ``TurnRunner.run_sync`` with the real route resolution and ``switch_model``; only the default
provider's credentials are stubbed (it is down), and config is a real file in the test home."""
import json
from types import SimpleNamespace

import pytest

from gateway import run as gateway_run
from gateway.run_turn_runner import TurnRunner
from gateway.session import Platform, SessionSource
from gateway.session_cli_turn import cli_turn_scope
from gateway.turn_context import TurnContext
from hermes_cli import runtime_provider
from hermes_cli.auth import AuthError
from hermes_constants import get_hermes_home
from hermes_state_runtime import RuntimeStoreError
from tests.gateway.test_pre_agent_fallback_notice import _RecordingAgent, _runner_with_real_runtime_resolution

NAMED_URL, BACKUP_URL = "http://127.0.0.1:9/v1", "http://127.0.0.1:8/v1"
DEFAULT_DOWN = "the default login is limited"
CHAIN = [{"provider": "custom:backup", "model": "backup-model"}]


@pytest.fixture
def run_once(monkeypatch):
    """``run_once(override, chain=..., refusal=...)`` -> ``(turn result, agent or None, runner)``."""
    real_resolver = runtime_provider.resolve_runtime_provider

    def default_provider_is_down(**kwargs):
        if kwargs.get("requested") in (None, "anthropic"):
            raise AuthError(DEFAULT_DOWN)
        return real_resolver(**kwargs)

    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", default_provider_is_down)
    monkeypatch.setattr(gateway_run, "_hermes_home", get_hermes_home())  # else the import-time home

    def run(override, *, chain=(), refusal=None):
        config = {"model": {"provider": "anthropic", "default": "default-model"},
                  "custom_providers": [{"name": "named", "base_url": NAMED_URL, "model": "named-model"},
                                       {"name": "backup", "base_url": BACKUP_URL, "model": "backup-model"}],
                  "fallback_providers": list(chain)}
        (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        runner = _runner_with_real_runtime_resolution()
        if refusal is not None:
            runner._resolve_session_agent_runtime = lambda **_kw: (_ for _ in ()).throw(refusal)
        ctx = TurnContext(
            source=SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u"),
            message="hi", history=[], session_id="sid", session_key="test-session-key", user_config=config,
            AIAgent=_RecordingAgent, resolve_display_setting=lambda *_a: False, _run_still_current=lambda: True,
            _hooks_ref=SimpleNamespace(loaded_hooks=False))
        ctx.inbound_message_id = "adm"
        monkeypatch.setattr(_RecordingAgent, "built_kwargs", {})
        with cli_turn_scope("adm", {"model_override": override}):
            result = TurnRunner(runner, ctx).run_sync()
        return result, (ctx.agent_holder[0] if _RecordingAgent.built_kwargs else None), runner

    return run


def _notice(agent):
    return getattr(agent, "_pending_fallback_notice", None)


@pytest.mark.parametrize("chain", [(), CHAIN], ids=["no-fallback", "working-fallback"])
@pytest.mark.parametrize("override,base_url", [
    ({"model": "named-model", "provider": "custom:named"}, NAMED_URL),
    ({"model": "default", "provider": "moa"}, "moa://local"),
], ids=["once", "moa"])
def test_once_with_its_own_provider_ignores_the_default_providers_outage(run_once, override, base_url, chain):
    result, agent, runner = run_once(override, chain=chain)

    assert result["final_response"] == "ok", result
    built = _RecordingAgent.built_kwargs
    assert (built["provider"], built["model"], built["base_url"]) == (
        override["provider"], override["model"], base_url)
    assert _notice(agent) is None
    # Not left behind for the session's next turn either.
    assert runner._pre_agent_fallback_notice is None


def test_once_without_a_provider_still_needs_the_session_route(run_once):
    result, agent, _runner = run_once({"model": "other-model"})

    assert result["failed"] and agent is None
    assert DEFAULT_DOWN in result["error"]


def test_once_without_a_provider_keeps_the_fallback_notice(run_once):
    result, agent, _runner = run_once({"model": "other-model"}, chain=CHAIN)

    assert result["final_response"] == "ok", result
    assert _RecordingAgent.built_kwargs["base_url"] == BACKUP_URL
    assert "custom:backup/backup-model" in _notice(agent)


@pytest.mark.parametrize("chain", [(), CHAIN], ids=["no-fallback", "working-fallback"])
@pytest.mark.parametrize("provider,own_error", [
    ("anthropic", "Anthropic is not connected"), ("custom:missing", "custom:missing"),
], ids=["also-down", "unknown"])
def test_once_naming_an_unusable_provider_is_refused_with_its_own_error(run_once, provider, own_error, chain):
    result, agent, _runner = run_once({"model": "other-model", "provider": provider}, chain=chain)

    assert result["failed"] and agent is None
    assert own_error in result["error"]


def test_a_launch_policy_refusal_still_refuses_a_turn_that_names_its_provider(run_once):
    result, agent, _runner = run_once({"model": "named-model", "provider": "custom:named"},
                                      refusal=RuntimeStoreError("launch_credentials_unavailable"))

    assert result["failed"] and agent is None
    assert "launch_credentials_unavailable" in result["error"]
