"""Every Anthropic login cooling for the requested model is a cooldown, not a missing login (#128510)."""
import json
import time

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "fakehome"))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [
        {"id": seat, "label": seat, "auth_type": "api_key", "priority": i, "source": "manual",
         "access_token": f"sk-ant-api03-synthetic-test-key-000{i}",
         "model_cooldowns": {"claude-opus-4-6": time.time() + 3 * 86400}}
        for i, seat in enumerate(("seat1", "seat2"))]}}))
    return root


def test_all_logins_cooling_for_the_model_name_the_cooldown(home):
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    with pytest.raises(AuthError) as excinfo:
        resolve_runtime_provider(requested="anthropic", target_model="claude-opus-4-6")
    message = str(excinfo.value)
    assert "rate-limited for claude-opus-4-6 until" in message
    assert "No Anthropic credentials found" not in message
    # Control: the same logins still serve another Claude model.
    assert resolve_runtime_provider(requested="anthropic", target_model="claude-sonnet-4-5")["provider"] == "anthropic"


WALL = {"last_status": "exhausted", "last_error_code": 429, "last_error_reset_at": time.time() + 3000}
MODEL_WALL = {"model_cooldowns": {"claude-opus-4-6": time.time() + 3000}}
DEAD = {"last_status": "dead", "last_error_code": 401}
UNPAID = {"last_status": "exhausted", "last_error_code": 402, "last_error_reset_at": time.time() + 3000}


@pytest.mark.parametrize("first, second, exit_code, wording", [
    (DEAD, DEAD, 78, "new sign-in"),
    (DEAD, MODEL_WALL, 75, "rate-limited for claude-opus-4-6 until"),
    (WALL, MODEL_WALL, 75, "rate-limited for claude-opus-4-6 until"),
    (UNPAID, MODEL_WALL, 1, "No Anthropic credentials found"),
    (DEAD, UNPAID, 1, "No Anthropic credentials found"),
])
def test_worker_exit_tells_a_dead_login_from_a_limited_one(home, first, second, exit_code, wording):
    """Waiting fixes a limit and a sign-in fixes a dead login, so a Kanban worker must not exit 1 for either."""
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code

    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [
        {"id": f"seat{i}", "label": f"seat{i}", "auth_type": "oauth", "priority": i, "source": "manual:hermes_pkce",
         "access_token": f"tok-{i}", "refresh_token": f"ref-{i}", "expires_at_ms": int((time.time() + 7200) * 1000),
         "last_status_at": time.time(), **state}
        for i, state in enumerate((first, second))]}}))

    with pytest.raises(AuthError) as excinfo:
        resolve_runtime_provider(requested="anthropic", target_model="claude-opus-4-6")
    assert wording in str(excinfo.value)
    assert turn_exit_code(None, kanban_worker=True, **credential_failure_flags(excinfo.value)) == exit_code
