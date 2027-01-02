"""Helpers for reading the effective fallback provider chain from config."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from agent.delegation_context import is_delegated_child_process_context

logger = logging.getLogger(__name__)

# The retry loop's longest Retry-After wait: a candidate benched for less still gets its chance.
_BENCH_SKIP_FLOOR_S = 600

# Fingerprints (sha256 of the dropped-entry descriptions) of configs already warned
# about. ``get_fallback_chain`` runs on per-turn hot paths (gateway, TUI, cron, aux client),
# so warning per call would spam once per turn; warn once per distinct set of rejections,
# and again when that set changes.
_WARNED_DROPPED_FINGERPRINTS: set[str] = set()


def _normalized_base_url(value: Any) -> str:
    return value.strip().rstrip("/") if isinstance(value, str) else ""


def _normalize_provider_id(value: str) -> str:
    """Collapse provider aliases to the canonical id (lazy to avoid import cycles).

    ``opencode-zen`` is the legacy pre-rename id of ``opencode``; ``zen`` is a
    short alias. Without normalization, two fallback entries naming the same
    backend under different ids are kept as separate slots, shifting the chain
    and letting an alias slip past the same-backend skip (#85235).
    """
    try:
        from hermes_cli.providers import normalize_provider
    except Exception:  # pragma: no cover - import resilience
        # Silent degradation: alias collapse is disabled and we fall back to a
        # bare lowercase. Log so a future import cycle/refactor can't regress
        # the dedup invisibly.
        logger.warning(
            "fallback provider alias collapse degraded to lowercase: "
            "could not import hermes_cli.providers.normalize_provider",
            exc_info=True,
        )
        return value.lower()
    return normalize_provider(value)


def resolve_entry_api_key(entry: dict[str, Any] | None) -> str | None:
    """API key for one fallback entry: inline ``api_key``, else ``key_env``.

    Mirrors the custom-provider convention (``api_key_env`` accepted as alias); None when neither
    yields a value so ``resolve_runtime_provider`` falls through to standard credential resolution.
    ``key_env`` goes through ``agent.secret_scope.get_secret``, not raw ``os.getenv``: in a
    multiplexed gateway a bare env read ignores the active profile's scope and can return another
    profile's credential.
    """
    if not isinstance(entry, dict):
        return None
    if inline := str(entry.get("api_key") or "").strip():
        return inline
    if key_env := str(entry.get("key_env") or entry.get("api_key_env") or "").strip():
        from agent.secret_scope import get_secret
        return (get_secret(key_env) or "").strip() or None
    return None


def fallback_entry_runtime_kwargs(entry: dict[str, Any]) -> dict[str, Any]:
    """``resolve_runtime_provider`` kwargs for one fallback entry: its provider pin, model, ``base_url``
    and :func:`resolve_entry_api_key`. The one shape every resolution-time walker (CLI, gateway, TUI,
    cron) and ``hermes fallback check`` resolve an entry with, so a readiness verdict is the switch's."""
    kwargs: dict[str, Any] = {
        "requested": str(entry.get("provider") or "").strip(), "target_model": str(entry.get("model") or "").strip()}
    if entry.get("base_url"):
        kwargs["explicit_base_url"] = entry["base_url"]
    if entry_key := resolve_entry_api_key(entry):
        kwargs["explicit_api_key"] = entry_key
    return kwargs


def benched_pool_until(provider: str, model: str, pool: Any = None) -> float | None:
    """Epoch at which *provider*'s credential pool reopens for *model* when every credential sits
    in a cooldown longer than the retry loop's longest wait (``math.inf`` when no reopen time is
    known); None when the candidate is usable or has no pool credentials.

    The one "candidate is benched" rule for every fallback walker: the in-loop ladder
    (``agent.chat_completion_helpers._candidate_pool_exhausted``, #89401) and the resolve-time
    walkers (``skip_benched_entry``). *pool* is reused only when it belongs to *provider*.
    """
    provider = (provider or "").strip().lower()
    if pool is None or (getattr(pool, "provider", "") or "").strip().lower() != provider:
        try:
            from agent.credential_pool import load_pool
            pool = load_pool(provider)
        except Exception:  # an unreadable pool must not drop the candidate: treat it as usable
            logger.debug("benched check: could not load the %s pool", provider, exc_info=True)
            return None
    if pool is None or not pool.has_credentials() or pool.has_available(model=model):
        return None
    until = pool.next_available_at(model=model)
    if until is None:
        return math.inf
    return until if until - time.time() > _BENCH_SKIP_FLOOR_S else None


def skip_benched_entry(entry: dict[str, Any], provider: str, model: str) -> bool:
    """True (logged) when a resolve-time fallback entry's credential pool is benched.

    Without this check a benched OAuth pool still resolves through the singleton-token rung
    (``runtime_provider._ladder_rungs``) and the run spends a call on the account that just
    refused it. An entry carrying its own key does not use the pool and is never skipped.
    """
    if resolve_entry_api_key(entry):
        return False
    until = benched_pool_until(provider, model)
    if until is None:
        return False
    ends = "an unknown time" if math.isinf(until) else (
        datetime.fromtimestamp(until, UTC).strftime("%Y-%m-%d %H:%M:%SZ"))
    logger.info("Fallback skip: %s/%s credential pool is benched until %s", provider, model, ends)
    return True


def effective_runtime_provider(
    entry: dict[str, Any] | None, runtime: dict[str, Any] | None
) -> str:
    """Provider identity to persist/display for a resolved fallback entry.

    ``resolve_runtime_provider`` returns the bare billing class ``"custom"``
    for every named ``providers:`` / ``custom_providers:`` entry; the entry's
    configured id only survives in ``requested_provider``. Fallback resolvers
    that persist ``runtime["provider"]`` as the agent identity therefore label
    sessions/billing rows ``custom`` instead of the configured provider name —
    while the manual ``/model`` switch path correctly persists the named id
    (#98739). Same class as the delegation fix in ``agent/subagents/spawn.py``.

    Returns the entry's requested identity when the resolved provider is the
    bare ``custom`` class; a genuinely ad-hoc endpoint (requested provider IS
    ``custom``) keeps the bare class unchanged.
    """
    runtime = runtime or {}
    resolved = str(runtime.get("provider") or "").strip()
    if resolved.lower() != "custom":
        return resolved
    requested = str(
        runtime.get("requested_provider")
        or (entry or {}).get("provider")
        or ""
    ).strip()
    if requested and requested.lower() != "custom":
        return requested
    return resolved


def pre_agent_fallback_notice(
    primary_provider: Any, primary_model: Any, fallback_provider: Any, fallback_model: Any
) -> str:
    """User-visible one-shot line for a provider switch made during credential resolution, before
    any AIAgent exists (#74349). Shared by the messaging gateway, the TUI/Desktop gateway and cron
    so the three pre-agent fallback paths cannot drift in wording."""
    primary_desc = "/".join(str(p).strip() for p in (primary_provider, primary_model) if p) or "primary"
    fallback_desc = "/".join(str(p).strip() for p in (fallback_provider, fallback_model) if p) or "fallback"
    return f"⚠️ Provider fallback: {primary_desc} unavailable; using {fallback_desc} for this response."



def _is_blank(entry: Any) -> bool:
    return entry is None or entry == {} or (isinstance(entry, str) and not entry.strip())


def _fallback_candidates(key: str, raw: Any) -> list[tuple[str, Any]]:
    """Declared entries before normalization, each with its config location (``key[i]``): a lone
    dict is one entry, a list is many, and any other scalar is one (unusable) declared entry.
    ``None``, ``{}`` and a blank string declare nothing, matching how ``hermes config`` reads an
    unconfigured fallback."""
    if not isinstance(raw, list):
        return [] if _is_blank(raw) else [(key, raw)]
    return [(f"{key}[{index}]", entry) for index, entry in enumerate(raw) if not _is_blank(entry)]


def _dropped_description(where: str, entry: Any) -> str | None:
    """Why the entry at ``where`` is dropped, or ``None`` when it is usable. Names the location,
    the rejected field and the reason, never the entry's values: a dropped entry can still carry
    an inline credential in any shape (an unquoted numeric ``api_key`` included)."""
    if not isinstance(entry, dict):
        kind = "a string" if isinstance(entry, str) else f"a {type(entry).__name__}"
        return f"{where}: {kind}, not a {{provider, model}} mapping"
    missing = [
        key for key in ("provider", "model") if not str(entry.get(key) or "").strip()
    ]
    if not missing:
        return None
    return f"{where}: missing {' and '.join(repr(key) for key in missing)}"


def describe_dropped_fallback_entries(config: dict[str, Any] | None) -> list[str]:
    """Declared fallback entries (both config keys) that normalization drops, each named by
    location and reason (no entry values). Empty when nothing is declared or everything declared
    is usable. Used by the CLI to distinguish 'nothing declared' from 'declared but 0 usable'."""
    config = config or {}
    return [
        description
        for key in ("fallback_providers", "fallback_model")
        for where, entry in _fallback_candidates(key, config.get(key))
        if (description := _dropped_description(where, entry)) is not None
    ]


def _warn_dropped_once(dropped: list[str]) -> None:
    """Warn about dropped entries once per profile home per distinct set of rejections (see
    ``_WARNED_DROPPED_FINGERPRINTS``): one process serving several profiles warns each of them.
    The descriptions carry no entry values, so neither the log nor the set holds a credential."""
    from hermes_constants import hermes_home_key

    fingerprint = hashlib.sha256("\n".join([hermes_home_key(), *dropped]).encode()).hexdigest()
    if fingerprint in _WARNED_DROPPED_FINGERPRINTS:
        return
    _WARNED_DROPPED_FINGERPRINTS.add(fingerprint)
    noun = "entry" if len(dropped) == 1 else "entries"
    logger.warning(
        "Ignoring %d unusable fallback %s declared in config: %s. Each entry must be a "
        "mapping with non-empty 'provider' and 'model' keys; a string entry must be a "
        "{provider, model} mapping.",
        len(dropped), noun, "; ".join(dropped),
    )


def _iter_fallback_entries(key: str, raw: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    dropped: list[str] = []
    for where, entry in _fallback_candidates(key, raw):
        if (description := _dropped_description(where, entry)) is not None:
            dropped.append(description)
            continue
        provider = str(entry.get("provider") or "").strip()
        model = str(entry.get("model") or "").strip()
        normalized = {**entry, "provider": provider, "model": model}
        base_url = _normalized_base_url(entry.get("base_url"))
        if base_url:
            normalized["base_url"] = base_url
        entries.append(normalized)
    if dropped:
        _warn_dropped_once(dropped)
    return entries


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    return (
        _normalize_provider_id(str(entry.get("provider") or "").strip()),
        str(entry.get("model") or "").strip().lower(),
        _normalized_base_url(entry.get("base_url")).lower(),
    )


_NON_CHAT_PLATFORMS = frozenset({"cron", "subagent"})

# A gateway session created with ``no_fallback`` (``hermes chat --no-fallback`` riding session.create):
# the shared gateway's env never carries the client's HERMES_NO_FALLBACK, so the turn's policy scope
# binds this instead (``gateway.session_policy.policy_scope``).
_SESSION_NO_FALLBACK: ContextVar[bool] = ContextVar("session_no_fallback", default=False)


@contextmanager
def session_no_fallback_scope(enabled: bool):
    """Bind ``fallback_disabled()`` for this context (one gateway session's turn), reset on exit."""
    token = _SESSION_NO_FALLBACK.set(bool(enabled))
    try:
        yield
    finally:
        _SESSION_NO_FALLBACK.reset(token)


def fallback_disabled() -> bool:
    """True when this run is ``--no-fallback``: the process has ``HERMES_NO_FALLBACK=1``, or the
    gateway session executing in this context was created with ``no_fallback``. The operator
    pinned a route and wants a failure, not an answer from another model.

    The single reader of the switch. ``get_fallback_chain`` deliberately ignores it: the
    ``hermes fallback`` edit commands persist through that function and would write an empty chain.
    """
    if _SESSION_NO_FALLBACK.get():
        return True
    return os.environ.get("HERMES_NO_FALLBACK") == "1"  # health: allow HX002 -- per-run bridge of the --no-fallback CLI flag (like HERMES_IGNORE_USER_CONFIG), not a config setting; relaunched/child processes inherit it


def is_background_context(platform: str | None = None) -> bool:
    """True for unattended work: cron runs, delegated children, Kanban workers (and anything they spawn).

    ``HERMES_KANBAN_TASK`` is inherited by a worker's subprocesses on purpose: a child of a worker is
    still worker work. A chat surface (cli/desktop/telegram ...) with none of these markers is chat.
    """
    return (
        (platform or "").strip().lower() in _NON_CHAT_PLATFORMS
        or bool((os.environ.get("HERMES_KANBAN_TASK") or "").strip())
        or is_delegated_child_process_context()
    )


def drop_chat_only_entries(chain: list[dict[str, Any]] | None, *, platform: str | None = None,
                           background: bool | None = None) -> list[dict[str, Any]]:
    """Remove ``chat_only: true`` entries outside interactive chat.

    A ``chat_only`` entry (e.g. a pay-per-use last resort) keeps chat alive when every subscription is
    exhausted, while unattended work stops and waits for a subscription to come back instead of
    burning metered credit. ``background`` overrides detection for callers that already know.
    """
    entries = list(chain or [])
    if not (is_background_context(platform) if background is None else background):
        return entries
    return [e for e in entries if not (isinstance(e, dict) and e.get("chat_only") is True)]


def get_fallback_chain(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return the effective fallback chain merged across old and new config keys.

    ``fallback_providers`` remains the primary source of truth and keeps its order. Legacy
    ``fallback_model`` entries are appended afterwards unless they target the same
    provider/model/base_url route as an earlier entry; a repeat of a route is kept only when it and
    every earlier one name different accounts. The returned list always contains fresh dict copies.
    """
    config = config or {}
    chain: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key in ("fallback_providers", "fallback_model"):
        for entry in _iter_fallback_entries(key, config.get(key)):
            same_route = seen.setdefault(_entry_identity(entry), [])
            if all(_different_accounts(entry, earlier) for earlier in same_route):
                same_route.append(entry)
                chain.append(entry)
    return chain


def resolution_fallback_chain(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The entries of ``config`` a resolution-time walk may use now: none under ``--no-fallback``,
    no ``chat_only`` ones in unattended work."""
    return [] if fallback_disabled() else drop_chat_only_entries(get_fallback_chain(config))


def _different_accounts(entry: dict[str, Any], earlier: dict[str, Any]) -> bool:
    from agent.backend_identity import different_accounts, entry_credential
    return different_accounts(entry_credential(entry), entry_credential(earlier))


def _data_class_permitted(chain: list[dict[str, Any]], data_class: str | None) -> list[dict[str, Any]]:
    """``chain`` without the entries the agent's data class refuses. Side-effect free, unlike the init
    filter (``allowed_fallback_entries``): this runs every turn and must not log a denial on the card each time."""
    if not chain or not data_class:
        return chain
    from agent.provider_policy import ProviderDenied, fallback_permits
    try:
        return [e for e in chain if fallback_permits(str(e.get("provider") or ""), data_class)]
    except ProviderDenied:  # the policy cannot be read: refuse, as init does
        return []


def apply_fallback_chain_to_agent(agent: Any, chain: list | None) -> None:
    """Keep a cached agent's fallback chain aligned with current config.

    Skips the rewrite while a cooldown holds the agent on an activated fallback provider
    (``restore_primary_runtime`` owns that lifecycle); otherwise replaces the chain so
    mid-uptime ``fallback_providers`` edits apply without a restart.

    When primary is active (or cooldown expired), replace the chain so mid-uptime ``fallback_providers``
    edits take effect without requiring a gateway restart (#60955).

    Lives here, not on ``GatewayRunner``: the classic CLI calls it on every turn, and importing
    ``gateway.run`` for it cost the first Enter of every chat ~100 ms.
    """
    # A pinned Kanban route or a ``--no-fallback`` run keeps the empty chain ``_init_fallback_chain``
    # gave it: re-arming the configured one would let it answer on another vendor.
    if agent is None or getattr(agent, "_fallback_disabled", False):
        return
    new_chain = _data_class_permitted(
        drop_chat_only_entries(chain, platform=getattr(agent, "platform", None)), getattr(agent, "_data_class", None))
    if getattr(agent, "_fallback_activated", False):
        # Lazy: the CLI imports this module at startup, and the owner pulls in the error classifier.
        from agent.fallback_cooldown import is_rate_limit_cooldown_active
        if is_rate_limit_cooldown_active(agent):
            return
    old_chain = list(getattr(agent, "_fallback_chain", []) or [])
    agent._fallback_chain = new_chain
    agent._fallback_model = new_chain[0] if new_chain else None
    if not getattr(agent, "_fallback_activated", False):
        agent._fallback_index = 0
    # A config edit means the user changed something — drop the session-scoped unavailability
    # memo so re-configured entries (e.g. credentials added mid-uptime) get retried. Only on real
    # content change, so the per-message no-op refresh keeps the memo's rate-limiting benefit.
    # See #60955.
    if new_chain != old_chain:
        unavailable = getattr(agent, "_unavailable_fallback_keys", None)
        if unavailable:
            unavailable.clear()


def scoped_fallback_chain(
    inherited: list[dict[str, Any]] | None, declared: Any, *, pinned: bool, owner: str, unattended: bool = True,
) -> list[dict[str, Any]] | None:
    """Fallback chain for a route owner that can pin its own primary (delegated child, cron job) or
    declare its own chain (a gateway chat's ``channel_overrides`` entry).

    A pinned owner (explicit provider, endpoint or model) never borrows the *inherited* chain: the
    operator chose that route, and a chain entry is a different provider and usually a different
    model. Predictability beats liveness for an explicit pin. An unpinned owner inherits the chain
    when *declared* is absent/None. An explicit ``[]`` disables fallback either way; any other
    *declared* value is the owner's own chain, normalized by :func:`get_fallback_chain` (malformed
    entries are dropped; nothing usable left falls back to the pinned/inherited default).

    ``chat_only`` entries never reach an *unattended* owner's chain. A gateway chat passes False: its
    agent drops them itself when the run is a background one.
    """
    def usable(chain: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return (drop_chat_only_entries(chain, background=True) if unattended else chain) or None

    default = None if pinned else usable(inherited)
    if declared is None:
        return default
    if declared == []:
        return None
    normalized = get_fallback_chain({"fallback_providers": declared})
    if not normalized:
        logger.warning("%s fallback_providers has no usable routes; using the %s default",
                       owner, "pinned" if pinned else "inherited")
        return default
    return usable(normalized)
