"""Kanban data classes constrain primary and fallback provider selection."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.provider_policy import (
    PolicyUnavailable,
    ProviderDenied,
    assert_provider_allowed,
    provider_permitted,
    resolve_data_class,
)


_POLICY_CONFIG = """
kanban:
  data_policies:
    default: internal
    tenant_defaults:
      work: confidential
    classes:
      internal:
        providers: any
        fallback: true
        auxiliary: any
      confidential:
        providers: [anthropic, openai-codex]
        fallback: false
        auxiliary: same_provider_or_fail
"""


@pytest.fixture
def policy_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(_POLICY_CONFIG, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_DATA_CLASS", raising=False)
    return home


def test_resolve_data_class_explicit_tenant_default_and_global_default(policy_home):
    assert resolve_data_class({"data_class": "confidential", "tenant": "other"}) == "confidential"
    assert resolve_data_class({"data_class": None, "tenant": "work"}) == "confidential"
    assert resolve_data_class({"data_class": None, "tenant": "other"}) == "internal"


def test_unknown_data_class_fails_closed(policy_home):
    with pytest.raises(ProviderDenied, match="unknown data class"):
        resolve_data_class({"data_class": "secret-ish", "tenant": "work"})


def test_provider_allowlist_and_any_policy(policy_home):
    assert assert_provider_allowed("anthropic", "confidential") is None
    assert assert_provider_allowed("openrouter", "internal") is None
    with pytest.raises(ProviderDenied, match="antigravity"):
        assert_provider_allowed("antigravity", "confidential")

    assert provider_permitted("anthropic", "confidential") is True
    assert provider_permitted("Anthropic", "confidential") is True
    assert provider_permitted("openai-codex", "confidential") is True
    assert provider_permitted("openrouter", "internal") is True
    assert provider_permitted("antigravity", "confidential") is False
    assert provider_permitted("anthropic-proxy", "confidential") is False
    assert provider_permitted("", "confidential") is False
    assert provider_permitted(None, "confidential") is False
    assert provider_permitted("anthropic", "unknown_class") is False


def test_config_read_failure_raises_policy_unavailable(policy_home, monkeypatch):
    import hermes_cli.config as config_mod

    def _boom():
        raise ModuleNotFoundError("No module named 'ruamel'")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    with pytest.raises(PolicyUnavailable) as caught:
        assert_provider_allowed("anthropic", "internal")
    assert isinstance(caught.value, ProviderDenied)
    message = str(caught.value)
    assert "could not read data-class policy" in message
    assert "ModuleNotFoundError" in message
    assert "ruamel" in message
    assert provider_permitted("anthropic", "internal") is False


def test_malformed_policy_raises_policy_unavailable(policy_home):
    (policy_home / "config.yaml").write_text("kanban:\n  data_policies: [a]\n", encoding="utf-8")
    with pytest.raises(PolicyUnavailable):
        assert_provider_allowed("anthropic", "internal")


def test_policy_denials_are_not_policy_unavailable(policy_home):
    for provider, data_class in (("anthropic", "no-such-class"), ("antigravity", "confidential")):
        with pytest.raises(ProviderDenied) as caught:
            assert_provider_allowed(provider, data_class)
        assert not isinstance(caught.value, PolicyUnavailable)


def test_confidential_task_never_activates_antigravity_fallback(policy_home, monkeypatch):
    from agent.agent_init import _init_fallback_chain
    from agent.chat_completion_helpers import try_activate_fallback

    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    agent = SimpleNamespace(
        provider="anthropic", model="claude-sonnet", api_key="test-key",
        _credential_pool=None, quiet_mode=True, _fallback_activated=False,
    )
    _init_fallback_chain(agent, [{"provider": "antigravity", "model": "gemini-3.8-flash"}])

    assert agent._fallback_chain == []
    assert try_activate_fallback(agent) is False
    assert agent.provider == "anthropic"


def test_confidential_policy_disallows_otherwise_allowlisted_fallback(policy_home, monkeypatch):
    from agent.agent_init import _init_fallback_chain

    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    agent = SimpleNamespace(
        provider="anthropic", model="claude-sonnet", api_key="test-key",
        _credential_pool=None, quiet_mode=True, _fallback_activated=False,
    )
    _init_fallback_chain(agent, [{"provider": "openai-codex", "model": "gpt-5.4"}])

    assert agent._fallback_chain == []


def test_try_activate_fallback_rechecks_data_class_at_runtime(policy_home, monkeypatch):
    from agent.chat_completion_helpers import try_activate_fallback

    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    monkeypatch.setattr("agent.fallback_cooldown._fallback_chain_exhausted", lambda *_args: False)
    agent = SimpleNamespace(
        provider="anthropic", model="claude-sonnet", _credential_pool=None,
        _fallback_chain=[{"provider": "openai-codex", "model": "gpt-5.4"}],
        _fallback_index=0, _fallback_activated=False, _unavailable_fallback_keys=None,
    )

    assert try_activate_fallback(agent) is False
    assert agent.provider == "anthropic"


def test_primary_provider_denial_raises(policy_home, monkeypatch):
    from agent.agent_init import _init_fallback_chain

    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    agent = SimpleNamespace(
        provider="antigravity", model="gemini", api_key="test-key",
        _credential_pool=None, quiet_mode=True, _fallback_activated=False,
    )
    with pytest.raises(ProviderDenied, match="antigravity"):
        _init_fallback_chain(agent, [])


def test_provider_refusal_is_recorded_on_kanban_task(policy_home, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_KANBAN_DB", str(policy_home / "kanban.db"))
    kb.init_db()
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="confidential card", data_class="confidential")

    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    with pytest.raises(ProviderDenied):
        assert_provider_allowed("antigravity", "confidential")

    with kbc.connect_closing() as conn:
        denials = [event for event in kb.list_events(conn, task_id) if event.kind == "provider_denied"]
    assert denials
    assert denials[-1].payload["provider"] == "antigravity"
    assert denials[-1].payload["data_class"] == "confidential"


def test_unreadable_config_refuses_every_class(policy_home, monkeypatch):
    """A config.yaml that never parsed yields bare defaults, which say nothing about the user's policy."""
    (policy_home / "config.yaml").write_text("kanban: [unclosed\n", encoding="utf-8")
    for data_class in ("internal", "confidential"):
        with pytest.raises(PolicyUnavailable):
            assert_provider_allowed("anthropic", data_class)


def test_config_broken_after_a_good_read_refuses_the_restricted_class(policy_home):
    """The loader then serves its last good copy: fine for ``internal``, not for an allowlist."""
    assert_provider_allowed("anthropic", "confidential")
    (policy_home / "config.yaml").write_text("kanban: [unclosed, and now longer\n", encoding="utf-8")
    with pytest.raises(PolicyUnavailable):
        assert_provider_allowed("anthropic", "confidential")


@pytest.mark.parametrize("policies", ["{classes: [x]}", "{classes: {confidential: [x]}}", "{classes: {confidential: {providers: 7}}}",
                                      "{classes: {confidential: {providers: anthropic}}}"])
def test_malformed_class_refuses(policy_home, policies):
    (policy_home / "config.yaml").write_text(f"kanban: {{data_policies: {policies}}}\n", encoding="utf-8")
    with pytest.raises(ProviderDenied):
        assert_provider_allowed("antigravity", "confidential")


@pytest.mark.parametrize("provider, base_url, refused", [
    ("anthropic", "https://api.anthropic.com", False),
    ("openrouter", "https://openrouter.ai/api/v1", True),
    ("anthropic", "https://openrouter.ai/api/v1", True),  # an allowed name on another vendor's endpoint
])
def test_main_request_is_refused_after_a_live_switch(policy_home, monkeypatch, provider, base_url, refused):
    """``/model`` swaps a live agent without rebuilding it, so the class is checked per request."""
    from agent import chat_completion_helpers as helpers

    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    built = []
    monkeypatch.setattr(helpers, "_build_api_kwargs_for_mode", lambda *_a: built.append(1) or {})
    agent = SimpleNamespace(provider=provider, base_url=base_url, session_id="s")
    if refused:
        with pytest.raises(ProviderDenied):
            helpers.build_api_kwargs(agent, [])
    else:
        helpers.build_api_kwargs(agent, [])
    assert built == ([] if refused else [1])
