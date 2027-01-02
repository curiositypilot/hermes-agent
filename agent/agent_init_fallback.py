"""Init-time fallback chain: entry normalization, chain setup, and the fallback's api_mode."""

from __future__ import annotations

import logging
import os
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NoReturn, Optional

logger = logging.getLogger("run_agent")


def _fallback_entries(fallback_model) -> list[dict[str, Any]]:
    """Normalize legacy single-dict ``fallback_model`` / list ``fallback_providers``."""
    if isinstance(fallback_model, dict):
        fallback_model = [fallback_model]
    if not isinstance(fallback_model, list):
        return []
    return [
        f for f in fallback_model if isinstance(f, dict) and f.get("provider") and f.get("model")
    ]


def _kanban_pinned_route() -> bool:
    """True for the dispatcher-owned worker of a card whose route is pinned (``HERMES_KANBAN_PINNED=1``,
    set from ``kanban_json`` by the managed worker's ``gateway/session_kanban.bind_worker_context``).

    A pinned route keeps its chain empty even when the worker's own primary has no credential: falling
    back to the author's vendor is the failure this exists to prevent, so the worker fails on its route."""
    from agent.delegation_context import owned_kanban_task
    return bool(owned_kanban_task()) and os.environ.get("HERMES_KANBAN_PINNED") == "1"  # health: allow HX002 -- per-run stamp from the dispatcher to its worker (like HERMES_KANBAN_TASK), not a setting


def allowed_fallback_entries(agent, fallback_model) -> list[dict[str, Any]]:
    """The entries this agent may fall back to: the one filter for the init-time walk (primary has no
    credential) and the per-turn chain, so neither reaches an entry the other refuses.

    A pinned Kanban route is an explicit model choice: walking the global chain would silently answer on
    another vendor (a critic pinned away from the author's vendor). ``owned_kanban_task()`` is "" inside
    in-process delegate children, so their own chains are untouched; same-provider pool rotation is not
    the chain and still applies. ``--no-fallback`` empties it the same way; otherwise the data-class
    rules and the ``chat_only`` filter decide per entry.
    """
    from agent.provider_policy import (
        ProviderDenied, assert_fallback_allowed, assert_provider_allowed, current_data_class)
    from hermes_cli.fallback_config import drop_chat_only_entries, fallback_disabled
    entries = _fallback_entries(fallback_model)
    # Read by ``raise_init_provider_unresolved``: the chain is empty by policy, not by configuration.
    agent._init_fallback_suppressed = _kanban_pinned_route() or fallback_disabled()
    if entries and agent._init_fallback_suppressed:
        logger.info("fallback disabled (%s): %d entries dropped",
                    "pinned Kanban route" if _kanban_pinned_route() else "--no-fallback", len(entries))
        return []
    data_class, allowed = current_data_class(), []
    offered = drop_chat_only_entries(entries, platform=getattr(agent, "platform", None))
    for entry in offered:
        try:  # the asserting form: each refusal is recorded on the card
            assert_provider_allowed(entry["provider"], data_class, phase="fallback")
            assert_fallback_allowed(entry["provider"], data_class)
        except ProviderDenied:
            continue
        allowed.append(entry)
    agent._init_fallback_suppressed |= bool(offered) and not allowed
    return allowed


def _init_fallback_chain(agent, fallback_model):
    # Stable pool-entry identity: OAuth refreshes can replace the token before a failed
    # request is recovered, so the key value alone can't attribute the failure.
    from agent.agent_runtime_helpers import sync_credential_pool_entry_id
    from agent.provider_policy import assert_provider_allowed, current_data_class
    from hermes_cli.fallback_config import fallback_disabled
    sync_credential_pool_entry_id(agent)
    agent._data_class = current_data_class()
    assert_provider_allowed(agent.provider, agent._data_class, phase="main")
    # Two flags: both keep the chain empty for the agent's life (``apply_fallback_chain_to_agent``), but the
    # 429 fast-fail that requeues a card (``turn_api_error``) keys on the Kanban pin only.
    agent._kanban_pinned_route = _kanban_pinned_route()
    agent._fallback_disabled = agent._kanban_pinned_route or fallback_disabled()

    # Ordered backups tried when the primary is exhausted (legacy single-dict or list).
    agent._fallback_chain = allowed_fallback_entries(agent, fallback_model)
    agent._fallback_index = 0
    agent._fallback_activated = getattr(agent, "_fallback_activated", False)
    # Legacy attribute kept for backward compat (tests, external callers)
    agent._fallback_model = agent._fallback_chain[0] if agent._fallback_chain else None
    chain = agent._fallback_chain
    if chain and not agent.quiet_mode:
        labels = [f"{f['model']} ({f['provider']})" for f in chain]
        if len(chain) == 1:
            print(f"🔄 Fallback model: {labels[0]}")
        else:
            print(f"🔄 Fallback chain ({len(chain)} providers): " + " → ".join(labels))


@dataclass(frozen=True)
class InitFallbackPick:
    """The init-time chain walk's result. ``client`` is the routed client of the rung the agent
    now carries (provider, model and api_mode already switched); ``None`` with ``bound`` set means
    a MoA rung bound its facade, and with neither set no rung resolved (``refused`` names why)."""

    client: Any = None
    bound: bool = False
    refused: tuple[tuple[str, str], ...] = ()
    index: int = -1  # the picked rung's position in the walked entries


def walk_init_fallback_chain(agent, entries: list[dict[str, Any]], *,
                             primary: Optional[tuple[Any, Any]] = None) -> InitFallbackPick:
    """Put ``agent`` on the first rung of ``entries`` (the caller's ``allowed_fallback_entries``) whose
    credentials resolve (the primary had none, or could not build its client). ``primary`` is the
    ``(provider, model)`` the user chose, for the notice; default the agent's current route."""
    from agent.auxiliary_client import resolve_provider_client
    from hermes_cli.fallback_config import pre_agent_fallback_notice
    primary_provider, primary_model = primary or (agent.provider, agent.model)
    refused = []
    for index, fb in enumerate(entries):
        fb_provider = str(fb["provider"])
        try:
            from hermes_cli.fallback_config import resolve_entry_api_key
            fb_client, fb_model = resolve_provider_client(
                fb["provider"], model=fb["model"], raw_codex=True,
                explicit_base_url=fb.get("base_url"), explicit_api_key=resolve_entry_api_key(fb),
            )
        except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as fb_exc:
            # Fork: the resolver's refusal types (AuthError and ProviderDenied included). Anything else,
            # notably AttributeError, is a bug and propagates.
            logger.debug("Init-time fallback entry %s failed: %s", fb_provider, fb_exc, exc_info=True)
            # A bare exception (``KeyError()``) stringifies empty; name its type instead.
            refused.append((fb_provider, str(fb_exc) or type(fb_exc).__name__))
            continue
        if fb_client is None:
            # The router returns None when no credentials are usable for the entry — a skip
            # that leaves no trace otherwise, hiding key-less fallback entries from the log.
            logger.debug("Init-time fallback entry %s resolved no usable credentials", fb_provider)
            refused.append((fb_provider, "no usable credentials"))
            continue
        agent._fallback_activated = True
        # Shown at turn start ("⚠️ Provider fallback: X unavailable; using Y"): the user must see which provider
        # answers. The gateway and TUI replace it with their own when they switched before building the agent.
        agent._pending_fallback_notice = pre_agent_fallback_notice(primary_provider, primary_model, fb_provider, fb["model"])
        if fb_provider.strip().lower() == "moa":
            # The chokepoint handed back the preset's aggregator client, which only proves the
            # preset resolves and its aggregator has credentials. A MoA entry means the preset
            # itself (same as ``provider: moa`` in config), so bind the facade, not the aggregator.
            from agent.moa_loop import bind_moa_runtime
            bind_moa_runtime(agent, fb["model"])
            return InitFallbackPick(bound=True, index=index)
        agent.provider = agent.requested_provider = fb["provider"]
        agent.model = fb_model or fb["model"]
        recompute_init_fallback_api_mode(agent, fb_client, fb)
        return InitFallbackPick(client=fb_client, index=index)
    return InitFallbackPick(refused=tuple(refused))


def native_init_key(agent, api_key, base_url):
    """The key an anthropic_messages client is built with. Only native Anthropic falls back to the stored login:
    other providers must use their own key or Anthropic credentials leak to third-party endpoints (#1739).

    Fork: a missing native key is a login or a model bench, so it raises that AuthError; a key-less client
    would fail as a terminal auth error. An Azure Foundry host keeps its empty key (#154242)."""
    if api_key or agent.provider != "anthropic":
        return api_key or ""
    from agent.anthropic_credentials import native_anthropic_fallback_token
    from hermes_cli.runtime_provider import _anthropic_token_or_raise
    from utils import base_url_host_matches
    token = native_anthropic_fallback_token(base_url, model=getattr(agent, "model", None))
    if token or base_url_host_matches(str(base_url or ""), "azure.com"):
        return token
    return _anthropic_token_or_raise(model=agent.model)


def init_anthropic_or_fallback(agent, api_key, fallback_model, *, build: Callable[[], None],
                               fall_back: Callable[[Any, Any, Exception], bool]) -> None:
    """Fork: a key-less native Anthropic primary whose token is missing or benched walks the init-time
    chain, as a key-less OpenAI-wire primary does (a managed worker whose route resolved to a fallback is
    built exactly so). With no usable rung the original AuthError stands (rate-limit text, exit-75 requeue)."""
    from hermes_cli.auth_constants import AuthError
    try:
        build()
    except AuthError as exc:
        if agent.provider != "anthropic" or api_key or not fall_back(agent, fallback_model, exc):
            raise


def raise_init_provider_unresolved(agent, refused) -> NoReturn:
    """No usable credentials for the primary and no usable fallback rung (``refused`` names why):
    raise the diagnostic for the case (exhausted pool, missing key for an explicit provider, none set)."""
    _explicit = (agent.provider or "").strip().lower()
    _refused_entries = refused
    # A burned credential pool (#119533) is otherwise indistinguishable from missing config,
    # so name it even when no fallback entries are configured.
    _pool_exhausted = False
    _pool = None
    if _explicit and _explicit != "auto":
        with suppress(Exception):
            from agent.credential_pool import load_pool
            _pool = load_pool(_explicit)
            _pool_exhausted = _pool.has_credentials() and not _pool.has_available(model=agent.model)
    if _refused_entries or _pool_exhausted:
        # Neutral wording: the explicit-provider branch below raises the provider-specific
        # missing-credentials message, not the generic "No LLM provider configured" one.
        logger.warning(
            "Init-time provider resolution failed: primary %r unresolvable (%s); fallback entries refused: %s",
            agent.provider,
            "credential pool exhausted" if _pool_exhausted else "no usable credentials",
            "; ".join(f"{_p} ({_r})" for _p, _r in _refused_entries) or "none configured",
        )
    # A fully-exhausted pool is a billing/quota failure, NOT a config problem: name it for EVERY
    # explicit provider. ``openrouter`` / ``custom`` have no provider-specific missing-credentials
    # branch, so a burned override pool there fell through to the generic "No LLM provider
    # configured" setup message even though the config default was fine (#94785). Prefer a billing
    # verdict (402 / classifier "billing") and fall back to the existing cooldown wording (which
    # names the 429 reset time, #56810); raise before the missing-credentials branch so a genuine
    # 402 is never described as a missing key or a transient rate limit.
    if _pool_exhausted:
        from agent.auxiliary_unavailable import (
            ProviderCredentialsExhaustedError,
            pool_billing_message,
            pool_cooldown_message,
        )
        _exhausted_message = (
            pool_billing_message(_explicit, model=agent.model, pool=_pool)
            or pool_cooldown_message(_explicit)
        )
        if _exhausted_message:
            raise ProviderCredentialsExhaustedError(_exhausted_message, provider=_explicit)
    if _explicit and _explicit not in {"auto", "openrouter", "custom"}:
        # Explicit non-OpenRouter provider with no creds and no usable fallback: fail fast.
        from agent.auxiliary_unavailable import ProviderNotConfiguredError, missing_provider_credentials_message
        raise ProviderNotConfiguredError(missing_provider_credentials_message(_explicit))
    if _explicit == "openrouter" and not _pool_exhausted and agent._init_fallback_suppressed:
        from agent.auxiliary_unavailable import ProviderNotConfiguredError
        raise ProviderNotConfiguredError(
            "Provider 'openrouter' has no API key. Set OPENROUTER_API_KEY and retry. "
            "This route cannot fall back to another provider.")
    from agent.auxiliary_unavailable import ProviderNotConfiguredError, no_provider_message_for_profile
    raise ProviderNotConfiguredError(no_provider_message_for_profile() or (
        "No LLM provider configured. Run `hermes model` to "
        "select a provider, or run `hermes setup` for first-time "
        "configuration."))


def bind_init_fallback_runtime(agent) -> None:
    """Route state an init-time fallback owes its rung once the client is built, as the per-turn
    switch (``route_binding.bind_route_entry``) does: the credential pool follows the rung, so
    401/429 recovery never rotates the unreachable primary's accounts, and prompt caching is
    decided for the rung, not the primary ``_init_prompt_cache_config`` saw (a Claude rung behind
    a Codex primary otherwise runs uncached). ``_cache_disabled`` still wins. The pool stays bound
    only when it holds the rung's key, so it rotates among its own entries; otherwise (an explicit
    ``api_key`` / ``key_env`` outside it, a per-request token callable) the next turn's restore
    would reselect from it and swap the rung's credential for an unrelated static one.
    """
    from agent.chat_completion_helpers import _rebind_fallback_credential_pool
    from agent.credential_auth_recovery import _entry_for
    _rebind_fallback_credential_pool(agent, agent.provider, agent.model)
    pool, key = getattr(agent, "_credential_pool", None), getattr(agent, "api_key", None)
    static_key = isinstance(key, str) and bool(key)
    if pool is not None and not (static_key and _entry_for(pool, None, key) is not None):
        pool_provider = getattr(pool, "provider", None) or agent.provider
        if static_key:
            from agent.turn_failure_copy import auth_add_command
            logger.warning(
                "Fallback %s/%s: its key is not in the %s credential pool, so that pool is not used for "
                "rotation. Run `%s` with this key, or remove the fallback entry's own api_key / key_env "
                "to use the pool's keys.",
                agent.provider, agent.model, pool_provider, auth_add_command(pool_provider, auth_type="api-key"))
        else:
            logger.warning(
                "Fallback %s/%s does not use a static key (e.g. it mints a per-request token), so the %s "
                "credential pool is not used for rotation.", agent.provider, agent.model, pool_provider)
        agent._credential_pool = agent._credential_pool_entry_id = None
    agent._use_prompt_caching, agent._use_native_cache_layout = agent._anthropic_prompt_cache_policy()


def recompute_init_fallback_api_mode(agent, fb_client, fb: dict) -> None:
    """Give an init-time fallback its own api_mode instead of the unreachable primary's.

    A Nous primary configured with ``api_mode: codex_responses`` otherwise leaves a fallback whose
    profile serves that model on chat completions (``api_mode_for_model``) on the Responses API,
    which silently drops reasoning content (#46527).
    The per-turn path (``route_binding.bind_route_entry``) keeps an entry's explicit ``api_mode``
    and otherwise recomputes via ``_fallback_api_mode_resolved``; this keeps init in agreement, and
    runs before the ``_primary_runtime`` snapshot so ``restore_primary_runtime`` replays the mode.
    A detection failure keeps the primary's mode and never blocks the fallback itself.
    """
    from agent.chat_completion_helpers import _fallback_api_mode_hint, _fallback_api_mode_resolved
    try:
        explicit, hinted = _fallback_api_mode_hint(fb, agent.provider, str(fb.get("base_url") or "").strip() or None)
        agent.api_mode = hinted if explicit else _fallback_api_mode_resolved(
            agent, agent.provider, agent.model, str(getattr(fb_client, "base_url", "") or ""))
    except Exception:
        logger.debug("Init-time fallback api_mode detection failed for %s", agent.provider, exc_info=True)
        return
    if hasattr(agent, "_transport_cache"):
        agent._transport_cache.clear()
