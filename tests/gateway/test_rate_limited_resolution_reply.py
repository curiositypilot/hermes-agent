"""A turn whose own provider is rate-limited is told to wait, never to sign in again.

The API server resolves the provider a request names directly, so the quota ``AuthError`` reaches the
reply as the exception itself. A session route wraps it in a ``RuntimeError``."""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from hermes_cli.auth import AuthError
from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE


def _limited(**fields):
    return AuthError("Provider quota exhausted (429); retry after 7200s.", provider="anthropic",
                     code=CODEX_RATE_LIMITED_CODE, **fields)


def _failed_turn(monkeypatch, exc, *, wrapped):
    """``TurnRunner.run_sync`` with credential resolution raising ``exc``."""
    import gateway.run as gateway_run
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.turn_context import TurnContext

    def _resolve(**_kwargs):
        if not wrapped:
            raise exc
        try:
            raise exc
        except AuthError as cause:
            raise RuntimeError(str(cause)) from cause

    monkeypatch.setattr(gateway_run, "_current_max_iterations", lambda: 30)
    runner = SimpleNamespace(_resolve_session_agent_runtime=_resolve, _ephemeral_system_prompt="",
                             _get_system_prompt_for_channel=lambda *a, **k: "")
    ctx = TurnContext(source=SessionSource(platform=Platform.API_SERVER, chat_id="c", user_id="u"),
                      session_key="k", user_config={}, message="hi")
    result = TurnRunner(runner, ctx).run_sync()
    assert result["failed"] is True and result["api_calls"] == 0
    return result


@pytest.mark.parametrize("wrapped", [False, True])
def test_limited_provider_names_the_limit_and_stays_retryable(monkeypatch, wrapped):
    result = _failed_turn(monkeypatch, _limited(), wrapped=wrapped)
    assert "/login" not in result["final_response"] and "resets in ~2h" in result["final_response"]
    assert (result["failure_reason"], result["failure_retryable"]) == ("rate_limit", True)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("exc", [
    AuthError("No usable credentials found.", provider="anthropic"),
    AuthError("Unknown provider 'custom:nope'.", code="invalid_provider"),
    _limited(relogin_required=True),
], ids=["no-login", "unknown-provider", "dead-login"])
def test_a_failure_that_waiting_cannot_fix_keeps_the_sign_in_reply(monkeypatch, exc, wrapped):
    result = _failed_turn(monkeypatch, exc, wrapped=wrapped)
    assert "/login" in result["final_response"]
    assert (result["failure_reason"], result["failure_retryable"]) == ("auth_permanent", False)
