"""Regression test for #17929: AIAgent.__init__ should try fallback_model
when primary provider credentials are exhausted."""
import pytest
from unittest.mock import patch, MagicMock
from providers.base import ProviderProfile
from run_agent import AIAgent


def _make_tool_defs():
    return [{"type": "function", "function": {"name": "web_search",
             "description": "search", "parameters": {"type": "object", "properties": {}}}}]


def _mock_client(api_key="fb-key-1234567890", base_url="https://fb.example.com/v1"):
    c = MagicMock()
    c.api_key = api_key
    c.base_url = base_url
    c._default_headers = None
    return c


def test_init_tries_fallback_when_primary_returns_none():
    """When resolve_provider_client returns None for primary but succeeds for
    a fallback entry, __init__ should NOT raise RuntimeError."""
    fb = _mock_client()

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "tencent-token-plan":
            return fb, "kimi2.5"
        return None, None  # primary exhausted

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="alibaba-coding-plan",
            model="qwen3.6-plus",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "tencent-token-plan", "model": "kimi2.5"}],
        )
        assert agent.provider == "tencent-token-plan"
        assert agent.model == "kimi2.5"
        assert agent._fallback_activated is True


def test_init_raises_when_no_fallback_configured():
    """When primary returns None and no fallback is set, should raise."""
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(None, None)), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        with pytest.raises(RuntimeError, match="no API key was found"):
            AIAgent(
                provider="alibaba-coding-plan",
                model="qwen3.6-plus",
                api_key=None,
                base_url=None,
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                fallback_model=None,
            )


def test_init_tries_fallback_when_openrouter_pool_exhausted():
    """Regression: an exhausted ``openrouter`` pool (single credential entry
    in 429-cooldown) must still reach fallback_providers at init.

    Before the fix, the init-time fallback block was nested inside the
    ``_explicit not in {auto, openrouter, custom}`` guard, so the default
    openrouter setup skipped the chain entirely and raised the misleading
    "No LLM provider configured" RuntimeError (2026-08-23 outage).
    """
    fb = _mock_client(api_key="local-key-1234567890",
                      base_url="http://127.0.0.1:11434/v1")

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "custom" and explicit_base_url:
            return fb, "qwen3.5:4b"
        return None, None  # openrouter pool exhausted

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="openrouter",
            model="z-ai/glm-5.2:free",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[
                {"provider": "openrouter", "model": "poolside/laguna-s-2.1:free"},
                {"provider": "custom", "model": "qwen3.5:4b",
                 "base_url": "http://127.0.0.1:11434/v1"},
            ],
        )
        assert agent.provider == "custom"
        assert agent.model == "qwen3.5:4b"
        assert agent._fallback_activated is True


class _PerModelWireProfile(ProviderProfile):
    """A relay whose Responses-default profile serves ``gpt-5-mini`` on Chat Completions."""

    def api_mode_for_model(self, model, *, api_key=None):
        return "chat_completions" if model == "gpt-5-mini" else None


_RELAY = _PerModelWireProfile(name="acme-relay", base_url="https://api.acme-relay.test",
                              api_mode="codex_responses")


def test_init_fallback_recomputes_api_mode_for_per_model_profile_exception():
    """#46527: Nous primary (api_mode=codex_responses, no creds) -> a fallback whose profile
    serves gpt-5-mini on chat completions must end up with api_mode=chat_completions,
    not codex_responses.

    The fallback profile's ``api_mode_for_model`` names gpt-5-mini as an exception that uses
    Chat Completions, not the Responses API. Before the fix, ``agent.api_mode`` stayed
    ``"codex_responses"`` after the init-time fallback activated, so every request
    for the fallback model went out via the Responses API and silently returned no
    reasoning/thinking content.
    """
    import providers

    fb_client = _mock_client(base_url="https://api.acme-relay.test")
    real_get_profile = providers.get_provider_profile

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "acme-relay":
            return fb_client, "gpt-5-mini"
        return None, None  # primary (nous) has no usable credentials

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("providers.get_provider_profile",
               side_effect=lambda name: _RELAY if name == "acme-relay" else real_get_profile(name)), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="nous",
            model="gpt-5.4-mini",
            api_mode="codex_responses",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "acme-relay", "model": "gpt-5-mini"}],
        )

        assert agent.provider == "acme-relay"
        assert agent.model == "gpt-5-mini"
        assert agent._fallback_activated is True
        assert agent.api_mode == "chat_completions"


def test_init_fallback_keeps_codex_responses_for_openai_codex():
    """#46527: Nous primary (api_mode=codex_responses, no creds) -> openai-codex
    fallback must keep api_mode=codex_responses (openai-codex always uses the
    Responses API)."""
    fb_client = _mock_client(base_url="https://chatgpt.com/backend-api/codex")

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "openai-codex":
            return fb_client, "gpt-5.4-mini"
        return None, None

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="nous",
            model="gpt-5.4-mini",
            api_mode="codex_responses",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "openai-codex", "model": "gpt-5.4-mini"}],
        )

        assert agent.provider == "openai-codex"
        assert agent.model == "gpt-5.4-mini"
        assert agent._fallback_activated is True
        assert agent.api_mode == "codex_responses"


@pytest.mark.parametrize(("entry_mode", "expected"), [(None, "codex_responses"), ("chat_completions", "chat_completions")])
def test_init_fallback_xai_oauth_api_mode_matches_per_turn(entry_mode, expected):
    """An init-time xai-oauth fallback lands on Responses like a Grok primary (#54671), while an
    entry's explicit ``api_mode`` still wins, as it does on the per-turn path."""
    fb_client = _mock_client(base_url="https://api.x.ai/v1")
    entry = {"provider": "xai-oauth", "model": "grok-4.5", **({"api_mode": entry_mode} if entry_mode else {})}

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        return (fb_client, "grok-4.5") if provider == "xai-oauth" else (None, None)

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent = AIAgent(provider="nous", model="gpt-5.4-mini", api_key=None, base_url=None, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, fallback_model=[entry])

    assert (agent.provider, agent._fallback_activated) == ("xai-oauth", True)
    assert agent.api_mode == expected


@pytest.mark.parametrize("rung, model, base_url, native_client", [
    ("anthropic", "claude-sonnet-4-5", "https://api.anthropic.com", True),
    ("openrouter", "anthropic/claude-sonnet-4.5", "https://openrouter.ai/api/v1", False),
])
def test_init_fallback_rung_owns_its_client_pool_and_prompt_caching(
        tmp_path, monkeypatch, rung, model, base_url, native_client):
    """#150445, end to end with the real router and client builders (no request is sent).

    A signed-out Codex primary falls back to a keyed Claude rung: the rung's own client and
    endpoint are bound, the Codex pool the caller passed must not stay bound (401/429 recovery
    would rotate the dead primary's accounts), and caching is decided for the rung. On main the
    Anthropic rung crashed in the runtime snapshot; both rungs started with caching off.
    """
    from agent.credential_pool import CredentialPool
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    key = f"sk-{rung}-test-key-0123456789abcdef"

    with patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(
            provider="openai-codex", model="gpt-5.4", api_key=None, base_url=None,
            credential_pool=CredentialPool("openai-codex", []),
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": rung, "model": model, "api_key": key}],
        )

    assert (agent.provider, agent._fallback_activated) == (rung, True)
    assert (agent._anthropic_client is not None, agent.client is None) == (native_client, native_client)
    assert str(agent.base_url).rstrip("/") == base_url
    assert str(agent._primary_runtime["base_url"]).rstrip("/") == base_url
    assert getattr(agent._credential_pool, "provider", None) != "openai-codex"
    assert (agent._use_prompt_caching, agent._use_native_cache_layout) == (True, native_client)
    assert agent._primary_runtime["use_prompt_caching"] is True
    if native_client:
        assert agent._primary_runtime["anthropic_api_key"] == key


@pytest.mark.parametrize("rung, model, env_var", [
    ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
    ("openrouter", "anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
])
def test_init_fallback_rung_keeps_its_explicit_key_and_own_timeout(tmp_path, monkeypatch, rung, model, env_var):
    """The rung's client takes the rung's configured timeout, not the dead primary's, and a pool
    that does not hold the rung's explicit key is not bound: the next turn's restore would
    otherwise reselect from it and swap the configured key for the env-seeded one."""
    from agent import anthropic_adapter
    from agent.agent_runtime_helpers import restore_primary_runtime
    from agent.credential_pool import CredentialPool
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "providers:\n  openai-codex:\n    request_timeout_seconds: 7\n"
        f"  {rung}:\n    request_timeout_seconds: 300\n", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, f"sk-{rung}-pool-key-" + "0" * 24)
    explicit = f"sk-{rung}-explicit-key-" + "1" * 24

    with patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch.object(anthropic_adapter, "build_anthropic_client",
                      wraps=anthropic_adapter.build_anthropic_client) as build:
        agent = AIAgent(
            provider="openai-codex", model="gpt-5.4", api_key=None, base_url=None,
            credential_pool=CredentialPool("openai-codex", []),
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": rung, "model": model, "api_key": explicit}],
        )
        timeout = build.call_args.kwargs["timeout"] if agent._anthropic_client is not None \
            else agent._client_kwargs["timeout"]
        assert timeout == 300
        assert agent._credential_pool is None
        assert restore_primary_runtime(agent) is True
    assert (agent.provider, agent.api_key) == (rung, explicit)


@pytest.mark.parametrize("key, kept, remedy", [
    ("sk-pooled-" + "2" * 24, True, None),
    ("sk-explicit-" + "3" * 24, False, "hermes auth add anthropic --type api-key"),
    (lambda: "sk-minted-" + "4" * 24, False, "per-request token"),
])
def test_bind_init_fallback_runtime_keeps_only_a_pool_that_holds_the_key(caplog, key, kept, remedy):
    """A pool holding the rung's key as one of its entries stays bound and rotates; otherwise (an
    explicit key outside it, a per-request token callable) it is left unbound so restore cannot
    swap the credential."""
    from types import SimpleNamespace
    from agent.agent_init_fallback import bind_init_fallback_runtime
    from agent.credential_pool import CredentialPool, PooledCredential
    pool = CredentialPool("anthropic", [PooledCredential(
        provider="anthropic", id="row-1", label="row-1", auth_type="api_key", priority=0,
        source="manual", access_token="sk-pooled-" + "2" * 24)])
    agent = SimpleNamespace(provider="anthropic", model="claude-sonnet-4-5", base_url="https://api.anthropic.com",
                            api_key=key, _credential_pool=pool, _credential_pool_entry_id=None,
                            _anthropic_prompt_cache_policy=lambda: (True, True))
    with caplog.at_level("WARNING", logger="run_agent"):
        bind_init_fallback_runtime(agent)
    assert (agent._credential_pool is pool) is kept
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert [m for m in warnings if remedy and remedy in m] if remedy else not warnings


# --- init-time walk uses the per-turn chain filters; native clients (intake t_085de9c7) ---------

def _anthropic_client(api_key="sk-ant-api03-test-key-1234567890"):
    """What resolve_provider_client hands back for an ``anthropic`` entry: key + base_url."""
    from types import SimpleNamespace
    return SimpleNamespace(api_key=api_key, base_url="https://api.anthropic.com", _default_headers=None)


def _build(fake_resolve, chain, provider="openrouter", model="z-ai/glm-5.3-flash", **kw):
    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        return AIAgent(provider=provider, model=model, api_key=None, base_url=None, quiet_mode=True,
                       skip_context_files=True, skip_memory=True, fallback_model=chain, **kw)


def test_init_fallback_to_anthropic_builds_anthropic_client():
    """Incident 2026-11-15 (runs 9812..9862): landing on anthropic used to leave the agent on the
    OpenAI-wire branch with no ``_anthropic_api_key``, and the primary snapshot raised."""
    def fake_resolve(provider, model=None, **_):
        return (_anthropic_client(), "claude-sonnet-5-5") if provider == "anthropic" else (None, None)

    agent = _build(fake_resolve, [{"provider": "anthropic", "model": "claude-sonnet-5-5"}])
    assert (agent.provider, agent.model) == ("anthropic", "claude-sonnet-5-5")
    assert agent.api_mode == "anthropic_messages"
    assert agent._anthropic_client is not None and agent.client is None
    assert agent._primary_runtime["anthropic_api_key"] == "sk-ant-api03-test-key-1234567890"
    assert agent._fallback_activated is True


def test_init_fallback_skips_anthropic_entry_without_token(monkeypatch):
    """An anthropic entry with no token is refused by the real resolver and the walk moves on."""
    from agent.auxiliary_client import resolve_provider_client as real_resolve
    fb = _mock_client()
    seen = []
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", lambda **_: None)

    def fake_resolve(provider, model=None, **kw):
        if provider == "anthropic":
            seen.append(real_resolve(provider, model=model, **kw)[0])
            return seen[-1], model
        return (fb, "kimi2.5") if provider == "tencent-token-plan" else (None, None)

    agent = _build(fake_resolve, [{"provider": "anthropic", "model": "claude-sonnet-5-5"},
                                  {"provider": "tencent-token-plan", "model": "kimi2.5"}])
    assert seen == [None]
    assert (agent.provider, agent.model) == ("tencent-token-plan", "kimi2.5")
    assert agent.api_mode == "chat_completions"
    assert agent.client is not None and agent._fallback_activated is True


def test_init_fallback_native_install_bug_propagates():
    """A programming error installing the native client must raise, not fall through to the next entry."""
    def fake_resolve(provider, model=None, **_):
        if provider == "anthropic":
            return _anthropic_client(), "claude-sonnet-5-5"
        if provider == "tencent-token-plan":
            return _mock_client(), "kimi2.5"
        return None, None

    chain = [{"provider": "anthropic", "model": "claude-sonnet-5-5"},
             {"provider": "tencent-token-plan", "model": "kimi2.5"}]
    with patch("agent.client_lifecycle._swap_fallback_clients", side_effect=AttributeError("half-built")):
        with pytest.raises(AttributeError, match="half-built"):
            _build(fake_resolve, chain)


def test_init_fallback_resolver_runtime_error_is_refused():
    """A resolver RuntimeError refuses that entry; the next one still wins."""
    fb = _mock_client()

    def fake_resolve(provider, model=None, **_):
        if provider == "anthropic":
            raise RuntimeError("resolver broke")
        if provider == "tencent-token-plan":
            return fb, "kimi2.5"
        return None, None

    chain = [{"provider": "anthropic", "model": "claude-sonnet-5-5"},
             {"provider": "tencent-token-plan", "model": "kimi2.5"}]
    agent = _build(fake_resolve, chain)
    assert agent.provider == "tencent-token-plan"


def test_init_fallback_resolver_bug_propagates():
    """An AttributeError from the resolver is a bug: it must not be swallowed as a refusal."""
    def fake_resolve(provider, model=None, **_):
        if provider == "anthropic":
            raise AttributeError("half-built resolver")
        if provider == "tencent-token-plan":
            return _mock_client(), "kimi2.5"
        return None, None

    chain = [{"provider": "anthropic", "model": "claude-sonnet-5-5"},
             {"provider": "tencent-token-plan", "model": "kimi2.5"}]
    with pytest.raises(AttributeError, match="half-built resolver"):
        _build(fake_resolve, chain)


def test_init_fallback_skips_chat_only_entry_for_kanban():
    """A ``chat_only`` (pay-per-use) entry stays out of unattended work at init too."""
    fb = _mock_client()
    seen = []

    def fake_resolve(provider, model=None, **_):
        seen.append(provider)
        if provider in ("paid-relay", "tencent-token-plan"):
            return fb, model
        return None, None

    chain = [{"provider": "paid-relay", "model": "big-model", "chat_only": True},
             {"provider": "tencent-token-plan", "model": "kimi2.5"}]
    agent = _build(fake_resolve, chain, platform="cron")
    assert "paid-relay" not in seen
    assert agent.provider == "tencent-token-plan"

    seen.clear()
    chat = _build(fake_resolve, chain, platform="cli")  # interactive chat keeps the last resort
    assert chat.provider == "paid-relay"


def test_init_fallback_refused_by_data_class(monkeypatch):
    """A class with ``fallback: false`` never switches models, at init included."""
    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    seen = []

    def fake_resolve(provider, model=None, **_):
        seen.append(provider)
        return (_anthropic_client(), model) if provider == "anthropic" else (None, None)

    with pytest.raises(RuntimeError, match="openai-codex"):
        _build(fake_resolve, [{"provider": "anthropic", "model": "claude-sonnet-5-5"}],
               provider="openai-codex", model="gpt-5.4-mini")
    assert seen == ["openai-codex"]


_OPENROUTER_NO_FALLBACK = (
    "Provider 'openrouter' has no API key. Set OPENROUTER_API_KEY and retry. "
    "This route cannot fall back to another provider."
)


def _clear_fallback_suppressors(monkeypatch):
    monkeypatch.delenv("HERMES_NO_FALLBACK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_PINNED", raising=False)
    monkeypatch.delenv("HERMES_DATA_CLASS", raising=False)


def test_init_openrouter_no_fallback_names_missing_key(monkeypatch):
    """``--no-fallback`` with a chain present names the missing openrouter key."""
    monkeypatch.setenv("HERMES_NO_FALLBACK", "1")
    monkeypatch.delenv("HERMES_KANBAN_PINNED", raising=False)
    seen = []

    def fake_resolve(provider, model=None, **_):
        seen.append(provider)
        return None, None

    with pytest.raises(RuntimeError) as exc:
        _build(fake_resolve, [{"provider": "anthropic", "model": "claude-sonnet-5-5"}])
    assert str(exc.value) == _OPENROUTER_NO_FALLBACK
    assert "No LLM provider configured" not in str(exc.value)
    assert seen == ["openrouter"]


def test_init_openrouter_fallback_false_names_missing_key(monkeypatch):
    """A class that allows openrouter and sets ``fallback: false`` names the missing key.

    Stock ``confidential`` denies openrouter as primary, which is a different error.
    """
    import os
    from pathlib import Path

    _clear_fallback_suppressors(monkeypatch)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setenv("HERMES_DATA_CLASS", "or_locked")
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(
        "kanban:\n"
        "  data_policies:\n"
        "    classes:\n"
        "      or_locked:\n"
        "        providers: [openrouter]\n"
        "        fallback: false\n",
        encoding="utf-8",
    )
    seen = []

    def fake_resolve(provider, model=None, **_):
        seen.append(provider)
        return None, None

    with pytest.raises(RuntimeError) as exc:
        _build(fake_resolve, [{"provider": "anthropic", "model": "claude-sonnet-5-5"}])
    assert str(exc.value) == _OPENROUTER_NO_FALLBACK
    assert "No LLM provider configured" not in str(exc.value)
    assert seen == ["openrouter"]


def test_init_openrouter_no_chain_keeps_generic_sentence(monkeypatch):
    """Unpinned openrouter with no chain still gets the generic first-run sentence."""
    _clear_fallback_suppressors(monkeypatch)
    with pytest.raises(RuntimeError, match="No LLM provider configured") as exc:
        _build(lambda provider, model=None, **_: (None, None), None)
    assert "This route cannot fall back" not in str(exc.value)


# --- a benched native Anthropic primary walks the init chain (intake t_c772c3dc) ---------------
# A managed worker builds its agent key-less when route resolution landed on a fallback
# (``worker_route`` returns {}, #139155). The anthropic_messages branch raised AuthError before
# the chain was ever consulted, so every Kanban start died during a bench.

from tests.agent import test_anthropic_keyless_client_guard as _keyless_guard

EXPLICIT_KEY, OPUS, RATE_LIMITED = _keyless_guard.EXPLICIT_KEY, _keyless_guard.OPUS, _keyless_guard.RATE_LIMITED
benched_opus_home = _keyless_guard.benched_opus_home  # the shared pytest fixture

SONNET = "claude-sonnet-4-6"
OR_ENTRY = {"provider": "openrouter", "model": "x-model"}


def _benched_agent(chain, seen, api_key=None):
    """A real AIAgent on the benched OPUS primary. Only openrouter is stubbed; anthropic entries
    go through the real resolver against the fixture's auth store."""
    from agent import auxiliary_client
    real = auxiliary_client.resolve_provider_client

    def resolve(provider, model=None, **kw):
        seen.append(provider)
        if provider == "openrouter":
            return _mock_client(base_url="https://openrouter.ai/api/v1"), model
        return real(provider, model=model, **kw)

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=resolve), \
         patch("model_tools.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("model_tools.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        return AIAgent(provider="anthropic", model=OPUS, api_mode="anthropic_messages", api_key=api_key,
                       base_url="https://api.anthropic.com", quiet_mode=True, skip_context_files=True,
                       skip_memory=True, fallback_model=chain)


def test_benched_anthropic_primary_walks_init_fallback(benched_opus_home):
    agent = _benched_agent([OR_ENTRY], [])
    assert (agent.provider, agent.model) == ("openrouter", "x-model")
    assert agent.api_mode == "chat_completions"
    assert agent._anthropic_client is None and agent.client is not None
    assert agent._fallback_activated is True


def test_benched_anthropic_primary_skips_benched_anthropic_entry(benched_opus_home):
    seen = []
    agent = _benched_agent([{"provider": "anthropic", "model": OPUS}, OR_ENTRY], seen)
    assert seen[:2] == ["anthropic", "openrouter"]
    assert agent.provider == "openrouter" and agent._anthropic_client is None


def test_benched_anthropic_primary_falls_back_to_anthropic_model(benched_opus_home):
    seen = []
    agent = _benched_agent([{"provider": "anthropic", "model": SONNET}, OR_ENTRY], seen)
    assert "openrouter" not in seen
    assert (agent.provider, agent.model, agent.api_mode) == ("anthropic", SONNET, "anthropic_messages")
    assert agent._anthropic_client is not None and agent.client is None


def test_benched_anthropic_primary_no_chain_raises(benched_opus_home):
    from hermes_cli.auth import AuthError
    with pytest.raises(AuthError, match=RATE_LIMITED):
        _benched_agent([], [])


def test_benched_anthropic_primary_pinned_raises(benched_opus_home, monkeypatch):
    """A pinned Kanban route keeps its exit-75 requeue: the chain is never walked."""
    from hermes_cli.auth import AuthError
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_x")
    monkeypatch.setenv("HERMES_KANBAN_PINNED", "1")
    monkeypatch.setenv("HERMES_DATA_CLASS", "internal")  # dispatcher-resolved class for the worker
    seen = []
    with pytest.raises(AuthError, match=RATE_LIMITED):
        _benched_agent([OR_ENTRY], seen)
    assert seen == []


def test_benched_anthropic_primary_with_explicit_key_does_not_walk(benched_opus_home):
    pytest.importorskip("anthropic")
    seen = []
    agent = _benched_agent([OR_ENTRY], seen, api_key=EXPLICIT_KEY)
    assert seen == []
    assert (agent.provider, agent.model) == ("anthropic", OPUS)
    assert agent._anthropic_client is not None and not agent._fallback_activated
