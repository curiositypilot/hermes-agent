"""A benched Anthropic pool row must not become a keyless client.

``resolve_anthropic_token(model=...) or ""`` built the SDK client anyway. The SDK
then raised "Could not resolve authentication method", which the worker counted
as a terminal auth failure. A model cooldown is a rate limit, not a missing login.
"""

import json
import time
from types import SimpleNamespace

import pytest

OPUS = "claude-opus-4-6"
# Short on purpose: the postflight secret scan treats sk- plus 20 characters as a key.
OAUTH_TOKEN = "sk-ant-oat01-fix"
EXPLICIT_KEY = "sk-ant-api03-fix"
RATE_LIMITED = f"rate-limited for {OPUS}"
NO_CREDENTIALS = "No Anthropic credentials found"


@pytest.fixture
def benched_opus_home(tmp_path, monkeypatch):
    """One OAuth row, cooled for opus only. No env keys, no external login dir."""
    root = tmp_path / "hermes-home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no-claude"))
    for name in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    now = time.time()
    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"anthropic": [{
            "id": "oat1",
            "label": "subscription",
            "priority": 0,
            "last_status": "ok",
            "auth_type": "oauth",
            "source": "manual:hermes_pkce",
            "access_token": OAUTH_TOKEN,
            "refresh_token": "refresh-fixture",
            "expires_at_ms": int((now + 6 * 3600) * 1000),
            "model_cooldowns": {OPUS: now + 3000},
        }]},
    }))
    return root


def test_bench_auth_error_is_rate_limited_exit_75(benched_opus_home):
    """t_846f38f4: a per-model bench requeues the card (75), it is not a counted crash (1)."""
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
    from hermes_cli.runtime_provider import _anthropic_token_or_raise
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code

    with pytest.raises(AuthError, match=RATE_LIMITED) as benched:
        _anthropic_token_or_raise(model=OPUS)
    assert is_rate_limited_auth_error(benched.value)
    flags = credential_failure_flags(benched.value)
    assert turn_exit_code(None, kanban_worker=True, **flags) == KANBAN_RATE_LIMIT_EXIT_CODE

    (benched_opus_home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {}, "credential_pool": {"anthropic": []},
    }))
    with pytest.raises(AuthError, match=NO_CREDENTIALS) as empty:
        _anthropic_token_or_raise(model=OPUS)
    assert not is_rate_limited_auth_error(empty.value)
    assert turn_exit_code(None, kanban_worker=True, **credential_failure_flags(empty.value)) == 1


DEAD_LOGIN = "^Anthropic login expired or was revoked"
_DEAD = {"last_status": "dead", "last_error_code": 401, "last_error_reason": "authentication_error", "model_cooldowns": {}}
