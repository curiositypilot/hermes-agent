"""Complexity-tier model routing for Kanban workers.

A task labelled ``S``/``M``/``L`` (``tasks.complexity``) with no pinned model
gets its worker model from the ``kanban.routing.tiers`` list for that label.
The dispatcher walks the list in order and takes the first candidate whose
provider is currently usable, so a quota wall on one provider moves the next
card to the next model instead of parking it behind a fixed cooldown.

"Usable" is judged from two read-only signals, both already written by the
normal runtime:

* the assignee profile's credential pool (``auth.json``): a provider whose
  every credential is ``exhausted`` (429 / quota) or benched for this model is
  skipped until its reset;
* the board's own history: a candidate whose worker exited ``rate_limited``
  (EX_TEMPFAIL) within ``cooldown_seconds`` is skipped. The dispatcher records
  the chosen model on every routed run (``routed`` event, ``run_id`` scoped),
  which is what makes this lookup possible.

Escalation looks for capacity elsewhere, so a walk never escalates onto a
provider it already found unavailable at a lower tier (a bigger model on the
same exhausted subscription only spends that quota faster); candidates within
one tier are still tried (XL Fable -> XL Opus). The rule is keyed on provider and
assumes one usable credential per provider (``TierCandidate`` carries none), the
same assumption as the board cooldown and ``payg_providers``. Quota-gate skips are
not recorded: provider-wide verdicts already gate the higher tiers in the same
walk, and a ``match``-window verdict is a separate pool.

Nothing here writes to ``auth.json`` or refreshes tokens; routing never costs
an API call. A provider with no pool entries (key inline in config, local
proxy) is treated as available — the worker's own error handling still
applies.

Precedence: ``model_override`` (pinned) > tier routing > the profile's own
model. The routed model is applied to the in-memory task at spawn time only;
it is never persisted on the card, so every retry routes afresh.

Review lane: ``kanban.routing.review`` is an ordered candidate list for the
reviewer run (sdlc-review), walked the same way. When set it wins over the
card's pin and reasoning: those were chosen for the implementer, and a
reviewer on a different model than the implementer catches different defects.
Unset, review runs keep the card pin / profile model.

Quota gate (``kanban.routing.quota_gate``): a provider whose live headroom
(``data/quota/headroom.json``, written by the quota-snapshot cron) is below a
level only takes cards whose gate priority meets that level's ``min_priority``
(``LEVEL_GATE``: < 10% needs P2, < 3% needs P3). Gate priority is the max of
the card's stored priority and its not-done, not-archived descendants (the
walk passes through a done or archived node to its children). Stored priority
is not raised. A gated candidate is skipped
like an unavailable one, so the card moves to a provider with headroom; when
every candidate is gated (or rate-limited with at least one gate skip) the card
is held as ``quota_held`` — no failure counted, ``on_exhausted: profile`` does
not override it, and pay-as-you-go providers are not used as a fallthrough for
it. Unknown headroom (no/stale/unreadable file, provider missing, a failed fetch
with no reading kept, or a kept reading older than ``max_age_seconds``) leaves
the gate open: the snapshot keeps the last reading under its own ``fetched_at``
and readers decide with age (design § 4.1).

Quota mode (``data/quota/mode.json``, written by ``scripts/quota_mode.py`` after
every quota snapshot; design: workspace/projects/ai-factory/quota-system-redesign.md
§ 4): while the file is fresh (``max_age_seconds``) and names a mode, it is the
whole gate for ``anthropic``: one ``min_priority`` (closed 4, critical 3, tight
2, normal/open 0) replaces that provider's level gate. ``open`` is spend-down:
every tier and the review lane try Opus (then any other Anthropic model) first,
and the dispatcher wakes cards parked in ``scheduled`` for quota (reason
mentions quota, wake date no later than a day after the reset). Missing, stale
or ``unknown`` mode falls back to the level gate. Off with the gate
(``quota_gate.enabled: false``); ``hermes kanban route`` prints it either way.

The 5 h session window stays out of the mode (it paces the week). Two gate
rules protect it, because MB's chats share the Anthropic account (t_ca1570d0):

* in-flight cap (``quota_gate.max_in_flight``, default ``{anthropic: 4}``):
  running cards whose current run was routed to a provider, plus this tick's
  spawns (``RoutingContext.note_spawn``), may not exceed its cap. A capped
  candidate is skipped like a gated one; all capped = ``quota_held`` with no
  ``retry_at`` (re-evaluated next tick). Needs no reading, so it bounds the
  burn between the 10-min snapshots;
* session floor (``quota_gate.session_floor``, default 0.30): while the
  snapshot is fresh and Anthropic's session window has less headroom, Anthropic
  cards need P3 on top of the mode (the higher requirement wins). No session
  window in the snapshot (the usage API omits it at times) = no requirement:
  the floor is inert and only the cap applies.

Named profile (``kanban.routing.active_profile``, unset = the live ``tiers``/``review``):
``pro`` swaps both for the built-in ``PRO_TIERS``/``PRO_REVIEW``, sized for a Claude Pro
plan: Sonnet first, Opus for L and as the fallback, never Fable (Pro does not include
it). ``kanban.routing.profiles.pro`` overrides single lanes. ``scripts/grok_pace.py``
paces Grok by editing the live tiers, which this profile does not read, so the profile
reads the pace verdict (``data/quota/grok_pace.json``) itself. Every other key applies
unchanged.

Maintenance cap (``pro`` only, ``PRO_MAINTENANCE``; override
``kanban.routing.profiles.pro.maintenance``): at most ``weekly_cards`` distinct cards of the
system ``tenants`` start on Claude per Claude week. Past that a new one takes a non-Claude
candidate of its tiers, or is ``quota_held`` until the reset. Exempt: gate priority P3+,
cards already started this week and the review lane. Independent of ``quota_gate.enabled``
and of the quota mode.

Upkeep hold (``kanban.routing.upkeep_hold``, off by default; intake t_1559d4b3): while priority 2+
work is queued (``_QUEUED_PRIORITY_SQL``), a priority 0-1 card nobody has begun waits as
``upkeep_held``, at most ``max_wait_hours`` per card. Never held: the review lane, a card priority 2+
work depends on, a card that has run or whose direct parent has, and cards of ``exempt_creators``.
Urgent upkeep (security, breakage) is recognised by priority 2+ alone.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, Optional
from datetime import UTC

from hermes_cli.kanban_provider_outage import PROBE_MAX_SECONDS, Outage, provider_key, provider_outages

logger = logging.getLogger(__name__)

TIER_ORDER = ("S", "M", "L", "XL")
# The aux estimator labels S/M/L only; XL (research/architecture) is hand-labelled.
ESTIMATOR_TIERS = ("S", "M", "L")
DEFAULT_COOLDOWN_SECONDS = 900
VALID_UNLABELED = ("profile", *TIER_ORDER)
VALID_ON_EXHAUSTED = ("wait", "profile")
PINNED_UNAVAILABLE_NOTE = "pinned candidate unavailable"


# --- Config ---------------------------------------------------------------


@dataclass(frozen=True)
class TierCandidate:
    model: str
    provider: Optional[str] = None
    reasoning: Optional[str] = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}" if self.provider else self.model

    def as_dict(self) -> dict[str, Any]:
        return {"model": self.model, "provider": self.provider, "reasoning": self.reasoning}


DEFAULT_QUOTA_MAX_AGE_SECONDS = 1800
# Level gate for every provider without a quota mode (and anthropic when mode.json is not fresh):
# ``((below headroom, min_priority), ...)``. Nothing pacing-shaped has ever been useful on the
# non-Anthropic daily/monthly windows (design § 4.3), so this is a constant, not config.
LEVEL_GATE: tuple[tuple[float, int], ...] = ((0.10, 2), (0.03, 3))
DEFAULT_MAX_IN_FLIGHT: tuple[tuple[str, int], ...] = (("anthropic", 4),)
DEFAULT_SESSION_FLOOR = 0.30
SESSION_FLOOR_PRIORITY = 3


@dataclass(frozen=True)
class QuotaGateConfig:
    enabled: bool = False
    headroom_file: str = ""
    """``""`` = ``<HERMES_HOME>/data/quota/headroom.json``."""
    max_age_seconds: int = DEFAULT_QUOTA_MAX_AGE_SECONDS
    payg_providers: tuple[str, ...] = ("openrouter",)
    mode_file: str = ""
    """``""`` = ``<HERMES_HOME>/data/quota/mode.json`` (quota mode, see module doc)."""
    max_in_flight: tuple[tuple[str, int], ...] = DEFAULT_MAX_IN_FLIGHT
    """``(provider, cap)`` pairs; empty = no in-flight cap (module doc)."""
    session_floor: float = DEFAULT_SESSION_FLOOR
    """Anthropic session headroom below which cards need P3; 0 = off."""

    def in_flight_cap(self, provider: str) -> int:
        return dict(self.max_in_flight).get(provider, 0)


_GROK_MEDIUM = TierCandidate("grok-4.7", "xai-oauth", "medium")
_SONNET_MEDIUM = TierCandidate("claude-sonnet-5-6", "anthropic", "medium")
_OPUS_HIGH = TierCandidate("claude-opus-5-6", "anthropic", "high")
# Built-in ``pro`` profile (module doc). S keeps Grok first: Sonnet there would spend Pro on
# work Grok already does.
PRO_TIERS: dict[str, tuple[TierCandidate, ...]] = {
    "S": (_GROK_MEDIUM, _SONNET_MEDIUM, _OPUS_HIGH),
    "M": (_SONNET_MEDIUM, _OPUS_HIGH, _GROK_MEDIUM),
    "L": (_OPUS_HIGH, _GROK_MEDIUM),
    "XL": (_SONNET_MEDIUM, _OPUS_HIGH, _GROK_MEDIUM),
}
PRO_REVIEW: tuple[TierCandidate, ...] = (_SONNET_MEDIUM, _OPUS_HIGH, _GROK_MEDIUM)


@dataclass(frozen=True)
class MaintenanceCap:
    """Weekly cap on system-maintenance cards started on Claude (module doc)."""
    weekly_cards: int
    tenants: frozenset[str]


# 40 is about a quiet week's load (47 cards in the week to 2026-12-19).
PRO_MAINTENANCE = MaintenanceCap(40, frozenset({
    "ai-factory", "hermes-infra", "hermes-agent", "knowledge-architecture", "home-server", "operational-security",
}))
MAINTENANCE_PRIORITY = 3
_WEEK_SECONDS = 7 * 86400


@dataclass(frozen=True)
class UpkeepHoldConfig:
    """Hold on new low-priority cards while priority 2+ work is queued (module doc)."""
    enabled: bool = False
    max_wait_hours: float = 48
    """Safety valve: a card waits at most this long, even if a queued card never starts."""
    exempt_creators: frozenset[str] = frozenset({"user", "auto-decomposer"})
    """``created_by`` values of cards the user filed himself."""


UPKEEP_PRIORITY = 2
# Constant on purpose: ids or counts here would write a new hold row whenever the queue changes.
UPKEEP_NOTE = "upkeep waits while priority 2+ work is queued"


@dataclass
class RoutingConfig:
    enabled: bool = False
    tiers: dict[str, tuple[TierCandidate, ...]] = field(default_factory=dict)
    review: tuple[TierCandidate, ...] = ()
    unlabeled: str = "profile"
    escalate: bool = True
    on_exhausted: str = "wait"
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS
    auto_label: bool = False
    auto_label_per_tick: int = 3
    quota_gate: QuotaGateConfig = field(default_factory=QuotaGateConfig)
    maintenance: Optional[MaintenanceCap] = None
    """Set only under the ``pro`` profile; None = no cap."""
    upkeep_hold: UpkeepHoldConfig = field(default_factory=UpkeepHoldConfig)


def _parse_max_in_flight(raw: Any) -> tuple[tuple[str, int], ...]:
    """``{provider: cap}``; ``{}`` or a non-mapping (null, 0) = off. A cap that is
    not a positive int drops that provider."""
    if not isinstance(raw, dict):
        if raw not in (None, 0, False, ""):
            logger.warning("kanban.routing.quota_gate.max_in_flight=%r is not a mapping; in-flight cap off", raw)
        return ()
    caps: dict[str, int] = {}
    for name, value in raw.items():
        try:
            cap = int(value)
        except (TypeError, ValueError):
            logger.warning("kanban.routing.quota_gate.max_in_flight.%s=%r is not an int; ignored", name, value)
            continue
        if cap > 0 and not isinstance(value, bool):
            caps[str(name).strip().lower()] = cap
    return tuple(sorted(caps.items()))


def _parse_session_floor(raw: Any) -> float:
    try:
        floor = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SESSION_FLOOR
    return floor if math.isfinite(floor) and 0.0 <= floor <= 1.0 else DEFAULT_SESSION_FLOOR


def _parse_quota_gate(raw: Any) -> QuotaGateConfig:
    if not isinstance(raw, dict):
        return QuotaGateConfig()
    try:
        max_age = int(raw.get("max_age_seconds", DEFAULT_QUOTA_MAX_AGE_SECONDS))
    except (TypeError, ValueError):
        max_age = DEFAULT_QUOTA_MAX_AGE_SECONDS
    payg = raw.get("payg_providers", ["openrouter"])
    payg_list = payg if isinstance(payg, list) else [payg] if payg else []
    for retired in ("bands", "reserve"):
        if raw.get(retired):
            logger.warning("kanban.routing.quota_gate.%s is retired (quota mode + fixed level gate); ignored",
                           retired)
    return QuotaGateConfig(
        enabled=bool(raw.get("enabled", False)),
        headroom_file=str(raw.get("headroom_file") or "").strip(),
        max_age_seconds=max_age if max_age > 0 else DEFAULT_QUOTA_MAX_AGE_SECONDS,
        payg_providers=tuple(str(p).strip().lower() for p in payg_list if str(p).strip()),
        mode_file=str(raw.get("mode_file") or "").strip(),
        max_in_flight=_parse_max_in_flight(raw.get("max_in_flight", dict(DEFAULT_MAX_IN_FLIGHT))),
        session_floor=_parse_session_floor(raw.get("session_floor", DEFAULT_SESSION_FLOOR)),
    )


def _parse_upkeep_hold(raw: Any) -> UpkeepHoldConfig:
    """``kanban.routing.upkeep_hold``; a malformed key warns and keeps its default."""
    default, where = UpkeepHoldConfig(), "kanban.routing.upkeep_hold"
    if raw is None:
        return default
    if not isinstance(raw, dict):
        logger.warning("%s=%r is not a mapping; upkeep hold off", where, raw)
        return default
    enabled = raw.get("enabled", default.enabled)
    if not isinstance(enabled, bool):
        logger.warning("%s.enabled=%r is not true or false; using %s", where, enabled, default.enabled)
        enabled = default.enabled
    hours = raw.get("max_wait_hours", default.max_wait_hours)
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not 0 < hours < math.inf:
        logger.warning("%s.max_wait_hours=%r is not a number > 0; using %s", where, hours, default.max_wait_hours)
        hours = default.max_wait_hours
    creators = default.exempt_creators
    if "exempt_creators" in raw:
        names = raw["exempt_creators"]
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            creators = frozenset(n.strip() for n in names if n.strip())
        else:
            logger.warning("%s.exempt_creators=%r is not a list of strings; using the default", where, names)
    return UpkeepHoldConfig(enabled, hours, creators)


def _parse_candidate(raw: Any, where: str) -> Optional[TierCandidate]:
    """One candidate mapping; ``where`` is its config path under kanban.routing (``tiers.S``, ``review``)."""
    if not isinstance(raw, dict):
        logger.warning("kanban.routing.%s: ignoring non-mapping entry %r", where, raw)
        return None
    model = str(raw.get("model") or "").strip()
    if not model:
        logger.warning("kanban.routing.%s: ignoring entry without a model: %r", where, raw)
        return None
    provider = str(raw.get("provider") or "").strip() or None
    reasoning = None
    if raw.get("reasoning") not in (None, ""):
        from hermes_cli.kanban_db import normalize_reasoning_effort
        try:
            reasoning = normalize_reasoning_effort(str(raw["reasoning"]))
        except ValueError as exc:
            logger.warning("kanban.routing.%s: %s (ignored for %s)", where, exc, model)
    return TierCandidate(model=model, provider=provider, reasoning=reasoning)


def _parse_candidates(entries: Any, where: str) -> tuple[TierCandidate, ...]:
    if entries in (None, ""):
        return ()
    parsed = [_parse_candidate(e, where) for e in (entries if isinstance(entries, list) else [entries])]
    return tuple(c for c in parsed if c is not None)


def _parse_tiers(raw_tiers: Any, where: str) -> dict[str, tuple[TierCandidate, ...]]:
    tiers: dict[str, tuple[TierCandidate, ...]] = {}
    for key, entries in (raw_tiers.items() if isinstance(raw_tiers, dict) else ()):
        tier = str(key).strip().upper()
        if tier not in TIER_ORDER:
            logger.warning("kanban.routing.%s: unknown tier %r (expected %s)", where, key, ", ".join(TIER_ORDER))
            continue
        tiers[tier] = _parse_candidates(entries, f"{where}.{tier}")
    return tiers


def _active_profile(raw: dict) -> str:
    """``pro`` or ``default``; an unknown name warns and stays on the live lists (a typo must not switch)."""
    name = str(raw.get("active_profile") or "default").strip().lower() or "default"
    if name not in ("default", "pro"):
        logger.warning("kanban.routing.active_profile=%r unknown (expected default or pro); using the live tiers",
                       raw.get("active_profile"))
        return "default"
    return name


def _grok_over_pace(pace_file: Optional[str]) -> bool:
    """The Grok pace verdict; a missing or unreadable file means not over pace."""
    if pace_file is None:
        from hermes_constants import get_hermes_home
        pace_file = str(get_hermes_home() / "data" / "quota" / "grok_pace.json")
    try:
        with open(pace_file, encoding="utf-8-sig") as fh:
            pace = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(pace, dict) and pace.get("over_pace") is True


def _pro_override(raw: dict) -> dict:
    profiles = raw.get("profiles")
    override = profiles.get("pro") if isinstance(profiles, dict) else None
    return override if isinstance(override, dict) else {}


def _pro_maintenance(raw: dict) -> Optional[MaintenanceCap]:
    """The ``pro`` maintenance cap; ``weekly_cards: 0`` = None. A malformed key keeps its built-in value."""
    override = _pro_override(raw).get("maintenance", {})
    where = "kanban.routing.profiles.pro.maintenance"
    if not isinstance(override, dict):
        logger.warning("%s=%r is not a mapping; using the built-in cap", where, override)
        return PRO_MAINTENANCE
    cards = override.get("weekly_cards", PRO_MAINTENANCE.weekly_cards)
    if isinstance(cards, bool) or not isinstance(cards, int) or cards < 0:
        logger.warning("%s.weekly_cards=%r is not a whole number >= 0; using %d", where, cards,
                       PRO_MAINTENANCE.weekly_cards)
        cards = PRO_MAINTENANCE.weekly_cards
    tenants = PRO_MAINTENANCE.tenants
    if "tenants" in override:
        names = override["tenants"]
        if isinstance(names, list) and all(isinstance(t, str) for t in names):
            tenants = frozenset(t.strip() for t in names if t.strip())
        else:
            logger.warning("%s.tenants=%r is not a list of strings; using the built-in list", where, names)
    return MaintenanceCap(cards, tenants) if cards else None


def _pro_profile(raw: dict, pace_file: Optional[str]) -> tuple[dict[str, tuple[TierCandidate, ...]],
                                                               tuple[TierCandidate, ...]]:
    """``(tiers, review)`` of the ``pro`` profile: built-in lanes, config overrides, no Fable, Grok pace."""
    override = _pro_override(raw)
    lanes = _parse_tiers(override.get("tiers"), "profiles.pro.tiers")
    lanes["review"] = _parse_candidates(override.get("review"), "profiles.pro.review")
    over_pace = _grok_over_pace(pace_file)

    def _lane(name: str, builtin: tuple[TierCandidate, ...]) -> tuple[TierCandidate, ...]:
        kept = []
        for cand in lanes.get(name, ()):
            if "fable" in cand.model.lower():
                logger.warning("kanban.routing.profiles.pro %s: dropped %s (Pro does not include Fable)",
                               name, cand.label)
            else:
                kept.append(cand)
        if not over_pace:
            return tuple(kept) or builtin
        # An override left empty (Fable or paced-out Grok only) must not fall through to the profile model.
        return (tuple(c for c in kept if c.provider != "xai-oauth")
                or tuple(c for c in builtin if c.provider != "xai-oauth"))

    return {tier: _lane(tier, PRO_TIERS[tier]) for tier in TIER_ORDER}, _lane("review", PRO_REVIEW)


def load_routing_config(kanban_cfg: Optional[dict] = None, *, pace_file: Optional[str] = None) -> RoutingConfig:
    """Parse ``kanban.routing``; any malformed piece degrades to disabled/defaults, never raises.

    ``pace_file`` (default ``<HERMES_HOME>/data/quota/grok_pace.json``) is read only under the ``pro`` profile."""
    if kanban_cfg is None:
        try:
            from hermes_cli.config import load_config_readonly
            kanban_cfg = (load_config_readonly() or {}).get("kanban") or {}
        except Exception:
            logger.warning("kanban routing: config unreadable, routing is off for this read", exc_info=True)
            kanban_cfg = {}
    raw = kanban_cfg.get("routing") if isinstance(kanban_cfg, dict) else None
    if not isinstance(raw, dict):
        return RoutingConfig()
    maintenance = None
    if _active_profile(raw) == "pro":
        tiers, review = _pro_profile(raw, pace_file)
        maintenance = _pro_maintenance(raw)
    else:
        tiers, review = _parse_tiers(raw.get("tiers"), "tiers"), _parse_candidates(raw.get("review"), "review")
    unlabeled = str(raw.get("unlabeled") or "profile").strip()
    unlabeled = unlabeled.upper() if unlabeled.upper() in TIER_ORDER else unlabeled.lower()
    if unlabeled not in VALID_UNLABELED:
        logger.warning("kanban.routing.unlabeled=%r invalid; using 'profile'", raw.get("unlabeled"))
        unlabeled = "profile"
    on_exhausted = str(raw.get("on_exhausted") or "wait").strip().lower()
    if on_exhausted not in VALID_ON_EXHAUSTED:
        logger.warning("kanban.routing.on_exhausted=%r invalid; using 'wait'", raw.get("on_exhausted"))
        on_exhausted = "wait"

    def _int(key: str, default: int, minimum: int) -> int:
        try:
            value = int(raw.get(key, default))
        except (TypeError, ValueError):
            return default
        return value if value >= minimum else default

    return RoutingConfig(
        enabled=bool(raw.get("enabled", False)),
        tiers=tiers,
        review=review,
        unlabeled=unlabeled,
        escalate=bool(raw.get("escalate", True)),
        on_exhausted=on_exhausted,
        cooldown_seconds=_int("cooldown_seconds", DEFAULT_COOLDOWN_SECONDS, 0),
        auto_label=bool(raw.get("auto_label", False)),
        auto_label_per_tick=_int("auto_label_per_tick", 3, 1),
        quota_gate=_parse_quota_gate(raw.get("quota_gate")),
        maintenance=maintenance,
        upkeep_hold=_parse_upkeep_hold(raw.get("upkeep_hold")),
    )


# --- Availability -----------------------------------------------------------


@dataclass
class Availability:
    available: bool
    reason: str
    until: Optional[float] = None


def _custom_pool_keys(provider: str) -> list[str]:
    """Pool keys a named ``providers:`` entry may live under (profile config view)."""
    try:
        from hermes_cli.config import load_config_readonly
        from agent.credential_pool import custom_provider_pool_key_candidates
        providers = (load_config_readonly() or {}).get("providers") or {}
        entry = providers.get(provider) if isinstance(providers, dict) else None
        if not isinstance(entry, dict):
            return []
        base_url = entry.get("api") or entry.get("base_url") or ""
        return list(custom_provider_pool_key_candidates(base_url, provider))
    except Exception:
        logger.warning("kanban routing: custom pool keys of %s unreadable", provider, exc_info=True)
        return []


def _env_row_unset(payload: dict) -> bool:
    """A raw on-disk ``api_key`` row seeded from ``env:<VAR>`` with no key on disk and ``VAR`` unset.
    Other token-less rows (borrowed, singleton) get their key when the pool loads."""
    source = str(payload.get("source") or "")
    if payload.get("auth_type") != "api_key" or payload.get("access_token") or not source.startswith("env:"):
        return False
    from agent.credential_pool import get_env_prefer_dotenv
    from agent.secret_scope import UnscopedSecretError
    try:
        return not get_env_prefer_dotenv(source[len("env:"):])
    except UnscopedSecretError:  # no profile scope to answer from: keep counting the row
        return False


def pool_availability(provider: Optional[str], model: Optional[str], *, now: Optional[float] = None) -> Availability:
    """Read-only credential-pool check under the CURRENT home scope.

    Mirrors ``CredentialPool._available_entries`` without its side effects
    (no persistence, no token refresh, no env seeding): DEAD rows never count,
    ``exhausted`` rows count again once their reset / TTL passes, and a
    per-model bench blocks only that model. An env-sourced ``api_key`` row whose
    variable is unset holds no key the pool could lease, so it is not capacity.
    """
    if not provider:
        return Availability(True, "no provider pinned (not checked)")
    now = time.time() if now is None else now
    try:
        from hermes_cli.auth import read_credential_pool
        from agent.credential_pool import (
            STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential, _exhausted_until,
        )
        from agent.credential_pool_model_cooldowns import model_cooldown_until
    except ImportError as exc:  # pragma: no cover - import guard
        return Availability(True, f"pool check unavailable ({type(exc).__name__})")
    key = provider.strip().lower()
    raw_entries: list = []
    for candidate in (key, *_custom_pool_keys(provider)):
        try:
            raw_entries = [e for e in read_credential_pool(candidate) if isinstance(e, dict)]
        except Exception:
            logger.warning("kanban routing: credential pool %s unreadable", candidate, exc_info=True)
            raw_entries = []
        if raw_entries:
            key = candidate
            break
    if not raw_entries:
        return Availability(True, "no pool entries (not checked)")
    usable = [e for e in raw_entries if not _env_row_unset(e)]
    if not usable:
        return Availability(False, "no usable credentials (env key unset)")
    entries = []
    for payload in usable:
        try:
            entries.append(PooledCredential.from_dict(key, payload))
        except (AttributeError, KeyError, TypeError, ValueError):  # a malformed row is not capacity
            continue
    live = [e for e in entries if e.last_status != STATUS_DEAD]
    if not live:
        return Availability(False, "all credentials dead (re-auth needed)")
    sole = len(live) <= 1
    waits: list[float] = []
    for entry in live:
        bench = model_cooldown_until(entry, model)
        if bench is not None:
            waits.append(bench)
            continue
        if entry.last_status == STATUS_EXHAUSTED:
            until = _exhausted_until(entry, sole_credential=sole)
            if until is not None and now < until:
                waits.append(until)
                continue
        return Availability(True, "pool ok")
    return Availability(False, "credential pool exhausted", until=min(waits) if waits else None)


def _profile_model(profile_home: Optional[str]) -> Optional[TierCandidate]:
    """The assignee profile's own ``model.default``/``model.provider`` (best effort)."""
    try:
        from hermes_cli.config import load_config_readonly
        with _pool_scope(profile_home):
            model_cfg = (load_config_readonly() or {}).get("model") or {}
        if not isinstance(model_cfg, dict):
            return None
        model = str(model_cfg.get("default") or "").strip()
        provider = str(model_cfg.get("provider") or "").strip() or None
        return TierCandidate(model=model, provider=provider) if model else None
    except Exception:
        logger.warning("kanban routing: model of profile %s unreadable", profile_home, exc_info=True)
        return None


@contextlib.contextmanager
def _pool_scope(profile_home: Optional[str]):
    """Whole runtime scope of the profile whose config or pool is read.

    The dispatch tick runs detached from any turn, so under multiplexing an ``env:`` row's key
    read (``_env_row_unset``) raises ``UnscopedSecretError`` and the token-less row stays counted.
    """
    from hermes_cli.kanban_db_dispatch import _worker_profile_scope
    from hermes_constants import get_hermes_home

    with _worker_profile_scope(profile_home or str(get_hermes_home())):
        yield


def resolve_profile_home(assignee: Optional[str]) -> Optional[str]:
    if not assignee:
        return None
    try:
        from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
        return resolve_profile_env(normalize_profile_name(assignee))
    except Exception:
        logger.debug("kanban routing: no profile home for assignee %s", assignee, exc_info=True)
        return None


# --- Decision ---------------------------------------------------------------


@dataclass
class RouteDecision:
    source: str
    """``pinned`` (card has model_override) | ``tier`` | ``review`` (review-lane
    candidate) | ``profile`` (unlabeled or fallback) | ``exhausted`` (every
    candidate unavailable; card held) | ``quota_held`` (nothing usable and the
    quota gate refused at least one candidate; card held) | ``upkeep_held`` (new
    low-priority card waiting behind queued priority 2+ work; no model was chosen)."""
    lane: str = "ready"
    requested_tier: Optional[str] = None
    tier: Optional[str] = None
    candidate: Optional[TierCandidate] = None
    skipped: list[dict] = field(default_factory=list)
    retry_at: Optional[float] = None
    note: Optional[str] = None

    @property
    def applies_model(self) -> bool:
        return self.source in ("tier", "review") and self.candidate is not None

    def label(self) -> str:
        if self.source == "quota_held":
            return f"quota held — {self.note}" if self.note else "quota held"
        if self.source == "upkeep_held":
            return f"upkeep held — {self.note}"
        if self.source == "review" and self.candidate:
            return f"review -> {self.candidate.label}"
        if self.source == "exhausted" and (self.note or "").endswith(CLASS_HELD_SUFFIX):
            return f"{'review' if self.lane == 'review' else 'profile default'}: {self.note}"
        if self.source == "exhausted" and self.lane == "review":
            return "review: no candidate available"
        if self.source == "tier" and self.candidate:
            esc = f" (escalated from {self.requested_tier})" if self.tier != self.requested_tier else ""
            return f"tier {self.tier}{esc} -> {self.candidate.label}"
        if self.source == "exhausted" and self.note == PINNED_UNAVAILABLE_NOTE and self.candidate:
            reason = self.skipped[-1].get("reason") if self.skipped else None
            return f"pinned {self.candidate.label}: unavailable ({reason or 'unknown'})"
        if self.source == "exhausted":
            return f"tier {self.requested_tier}: no candidate available"
        if self.source == "pinned":
            return f"pinned -> {self.candidate.label if self.candidate else '?'}"
        base = f"profile default{f' ({self.candidate.label})' if self.candidate else ''}"
        return f"{base}{f' — {self.note}' if self.note else ''}"

    def event_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"source": self.source}
        if self.lane != "ready":
            payload["lane"] = self.lane
        if self.requested_tier:
            payload["requested_tier"] = self.requested_tier
        if self.tier:
            payload["tier"] = self.tier
        if self.candidate:
            payload.update({k: v for k, v in self.candidate.as_dict().items() if v})
        if self.skipped:
            payload["skipped"] = self.skipped
        if self.note:
            payload["note"] = self.note
        return payload


def _tier_walk(requested: str, escalate: bool) -> tuple[str, ...]:
    start = TIER_ORDER.index(requested)
    return TIER_ORDER[start:] if escalate else (requested,)


# --- Quota gate ---------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _hhmm(epoch: Optional[float]) -> str:
    return time.strftime("%H:%M UTC", time.gmtime(epoch)) if epoch else "?"


def _parse_iso_epoch(raw: Any) -> Optional[float]:
    if not raw:
        return None
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(str(raw).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except (TypeError, ValueError):
        return None


@dataclass
class QuotaSnapshot:
    """What the headroom file says this tick. ``providers`` holds only known
    headroom; anything else (missing, no binding, a reading older than
    ``max_age_seconds``) is unknown = gate open, listed in ``unknown`` with the reason.
    One exception: ``old_sessions`` keeps an old reading's session window, which can
    still hold the session floor (``RoutingContext.session_window``)."""
    path: str
    status: str
    """``ok`` | ``disabled`` | ``missing`` | ``unreadable`` | ``stale``."""
    age_seconds: Optional[float] = None
    providers: dict[str, tuple[float, Optional[float]]] = field(default_factory=dict)
    """provider -> ``(headroom 0..1, resets_at epoch or None)``."""
    unknown: dict[str, str] = field(default_factory=dict)
    windows: dict[str, list[QuotaWindow]] = field(default_factory=dict)
    """provider -> its windows that carry a ``match`` (per-model gating); only for
    providers in ``providers``. Absent = every model is gated on the binding."""
    sessions: dict[str, QuotaWindow] = field(default_factory=dict)
    """provider -> its ``session`` (5 h) window, only for providers in ``providers``.
    Kept apart from ``windows`` so the level gate never reads it (session floor only)."""
    old_sessions: dict[str, QuotaWindow] = field(default_factory=dict)
    """provider -> the session window of a reading past ``max_age_seconds`` (file or
    kept reading); such a provider is never in ``sessions``."""


class QuotaWindow(NamedTuple):
    """One headroom-file window a model can be gated on. ``match`` is a tuple of
    lower-cased model-id prefixes, or ``"*"`` (every model no prefix claims)."""
    name: str
    match: tuple[str, ...] | str
    headroom: float
    resets_at: Optional[float]


def _parse_match(raw: Any) -> tuple[str, ...] | str | None:
    """A window's ``match``: ``"*"`` or a non-empty list of non-empty strings; None = malformed."""
    if raw == "*":
        return "*"
    if not isinstance(raw, list) or not raw:
        return None
    if not all(isinstance(p, str) and p.strip() for p in raw):
        return None
    return tuple(p.strip().lower() for p in raw)


def _match_windows(entry: dict) -> list[QuotaWindow]:
    """The ``match`` windows of one headroom-file entry. Any malformed one (bad
    ``match``, no numeric headroom, a second ``"*"``) drops them all, so every
    model falls back to the binding: a broken file must never open the gate."""
    out: list[QuotaWindow] = []
    raw = entry.get("windows")
    for w in raw if isinstance(raw, list) else ():
        if not isinstance(w, dict) or "match" not in w:
            continue
        match = _parse_match(w.get("match"))
        raw_headroom = w.get("headroom")
        # bool is an int subclass: JSON ``true`` would read as headroom 1.0 and open the gate
        if match is None or isinstance(raw_headroom, bool) or not isinstance(raw_headroom, (int, float)):
            return []
        headroom = float(raw_headroom)
        if not math.isfinite(headroom):
            return []
        out.append(QuotaWindow(str(w.get("name") or "?"), match, headroom, _parse_iso_epoch(w.get("resets_at"))))
    if sum(1 for w in out if w.match == "*") > 1:
        return []
    return out


def _session_window(entry: dict) -> Optional[QuotaWindow]:
    """The entry's ``session`` window (``match`` ``()``: it never gates a model by
    prefix), or None when absent or its headroom is not a finite number."""
    raw = entry.get("windows")
    for w in raw if isinstance(raw, list) else ():
        if not isinstance(w, dict) or w.get("name") != "session":
            continue
        headroom = w.get("headroom")
        if isinstance(headroom, bool) or not isinstance(headroom, (int, float)) or not math.isfinite(headroom):
            return None
        return QuotaWindow("session", (), float(headroom), _parse_iso_epoch(w.get("resets_at")))
    return None


def _keep_old_session(snap: QuotaSnapshot, name: str, entry: Any) -> None:
    session = _session_window(entry) if isinstance(entry, dict) else None
    if session is not None:
        snap.old_sessions[name.strip().lower()] = session


def _window_for(windows: list[QuotaWindow], model: str) -> Optional[QuotaWindow]:
    """The window gating ``model``: the first window, in file order, with a prefix
    the id starts with (case-insensitive), else the ``"*"`` window, else None
    (binding). File order is the producer's (scripts/quota_snapshot.py's pool rule
    is first-match too), so a narrower pool must be written before a broader one."""
    mid = model.strip().lower()
    for w in windows:
        if w.match != "*" and any(mid.startswith(prefix) for prefix in w.match):
            return w
    return next((w for w in windows if w.match == "*"), None)


def default_headroom_path() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home() / "data" / "quota" / "headroom.json")


def read_headroom(gate: QuotaGateConfig, *, now: Optional[float] = None) -> QuotaSnapshot:
    """Read the quota-snapshot file. Never raises, never touches the network.
    A failed fetch keeps the last reading under its own ``fetched_at``; it counts
    until it is ``max_age_seconds`` old (readers decide with age, design § 4.1).
    Past that age, of the file or of the reading, only the session window is kept,
    in ``old_sessions``."""
    import os
    now = time.time() if now is None else now
    path = os.path.expanduser(gate.headroom_file) if gate.headroom_file else default_headroom_path()
    if not gate.enabled:
        return QuotaSnapshot(path, "disabled")
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return QuotaSnapshot(path, "missing")
    except (OSError, ValueError):
        return QuotaSnapshot(path, "unreadable")
    if not isinstance(data, dict) or not isinstance(data.get("providers"), dict):
        return QuotaSnapshot(path, "unreadable")
    try:
        age = now - float(data["written_at_epoch"])
    except (TypeError, KeyError, ValueError):
        return QuotaSnapshot(path, "unreadable")
    if age > gate.max_age_seconds:
        snap = QuotaSnapshot(path, "stale", age_seconds=age)
        for name, entry in data["providers"].items():
            _keep_old_session(snap, str(name), entry)
        return snap
    snap = QuotaSnapshot(path, "ok", age_seconds=age)
    for name, entry in data["providers"].items():
        name = str(name)
        if not isinstance(entry, dict):
            snap.unknown[name] = "no binding window"
            continue
        binding = entry.get("binding")
        if not isinstance(binding, dict):
            snap.unknown[name] = "fetch failed (ok: false)" if not entry.get("ok") else "no binding window"
            continue
        try:
            headroom = float(binding["headroom"])
        except (TypeError, KeyError, ValueError):
            snap.unknown[name] = "no binding window"
            continue
        fetched = _parse_iso_epoch(entry.get("fetched_at"))
        if not entry.get("ok") and fetched is not None and now - fetched > gate.max_age_seconds:
            snap.unknown[name] = f"last reading {int((now - fetched) // 60)} min old ({entry.get('error')})"
            _keep_old_session(snap, name, entry)
            continue
        snap.providers[name.strip().lower()] = (headroom, _parse_iso_epoch(binding.get("resets_at")))
        windows = _match_windows(entry)
        if windows:
            snap.windows[name.strip().lower()] = windows
        session = _session_window(entry)
        if session is not None:
            snap.sessions[name.strip().lower()] = session
    return snap


MODE_PROVIDER = "anthropic"
QUOTA_MODES = ("closed", "critical", "tight", "normal", "open")
_MODE_MIN_PRIORITY = {"closed": 4, "critical": 3, "tight": 2, "normal": 0, "open": 0}


@dataclass
class QuotaMode:
    """What ``mode.json`` says this tick (Anthropic only). ``active`` = fresh and a
    known mode: then it replaces the level gate for ``anthropic``."""
    path: str
    status: str
    """``ok`` | ``missing`` | ``unreadable`` | ``stale``."""
    mode: Optional[str] = None
    """A ``QUOTA_MODES`` name, ``unknown`` (no fresh reading) or None."""
    min_priority: int = 0
    reason: str = ""
    since: Optional[str] = None
    resets_at: Optional[float] = None
    age_seconds: Optional[float] = None

    @property
    def active(self) -> bool:
        return self.status == "ok" and self.mode in QUOTA_MODES

    @property
    def spend_down(self) -> bool:
        return self.active and self.mode == "open"

    def describe(self) -> str:
        age = f", {int(self.age_seconds // 60)} min old" if self.age_seconds is not None else ""
        if self.status != "ok":
            return f"{self.status} ({self.path}{age}) -> anthropic falls back to the level gate"
        if not self.active:
            return f"{self.mode or '?'}{age} -> anthropic falls back to the level gate — {self.reason}"
        return f"anthropic {self.mode}: cards need P{self.min_priority} (since {self.since}{age}) — {self.reason}"


def default_mode_path() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home() / "data" / "quota" / "mode.json")


def read_mode(gate: QuotaGateConfig, *, now: Optional[float] = None) -> QuotaMode:
    """Read ``mode.json``. Never raises, never touches the network; ignores ``enabled``
    (callers decide whether it gates)."""
    import os
    now = time.time() if now is None else now
    path = os.path.expanduser(gate.mode_file) if gate.mode_file else default_mode_path()
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return QuotaMode(path, "missing")
    except (OSError, ValueError):
        return QuotaMode(path, "unreadable")
    if not isinstance(data, dict):
        return QuotaMode(path, "unreadable")
    try:
        age = now - float(data["written_at_epoch"])
    except (TypeError, KeyError, ValueError):
        return QuotaMode(path, "unreadable")
    mode = str(data.get("mode") or "").strip().lower() or None
    return QuotaMode(path, "stale" if age > gate.max_age_seconds else "ok", mode=mode,
                     min_priority=_MODE_MIN_PRIORITY.get(mode or "", 0), reason=str(data.get("reason") or ""),
                     since=data.get("since"), resets_at=_parse_iso_epoch(data.get("resets_at")), age_seconds=age)


def _spend_down_key(cand: TierCandidate) -> tuple[bool, bool]:
    """Opus first, then any other Anthropic model, then the rest (stable)."""
    anthropic = (cand.provider or "").strip().lower() == MODE_PROVIDER
    return (not anthropic, not (anthropic and "opus" in cand.model.lower()))


def required_priority(headroom: float, levels: tuple[tuple[float, int], ...] = LEVEL_GATE) -> tuple[int, Optional[float]]:
    """``(min priority, the level threshold that set it)``; ``(0, None)`` when no level matches."""
    matched = [(below, prio) for below, prio in levels if headroom < below]
    if not matched:
        return 0, None
    required = max(prio for _below, prio in matched)
    return required, min(below for below, prio in matched if prio == required)


INFLIGHT_NOTE_PREFIX = "in-flight cap "


def is_queue_hold(payload: dict) -> bool:
    """Whether a ``routing_held`` *payload* is plain queueing: a candidate is at its in-flight cap,
    so the hold clears when a run ends. One capped candidate is enough, as in ``_quota_held``.
    Reads the note, not a payload field, so hold rows already on a board classify too."""
    return payload.get("reason") == "quota_hold" and any(
        part.startswith(INFLIGHT_NOTE_PREFIX) for part in str(payload.get("note") or "").split("; "))


@dataclass
class QuotaVerdict:
    """One provider refused by the gate for one card. ``kind`` names what set the
    requirement: ``level`` (``headroom`` = binding-window headroom, ``below`` =
    the ``LEVEL_GATE`` threshold), ``mode`` (the Anthropic quota mode), ``session``
    (``headroom`` = session headroom, ``below`` = ``session_floor``), ``inflight``
    (``cap`` = ``(running, cap)``) or ``maintenance`` (``cap`` = ``(started, weekly limit)``)."""
    provider: str
    headroom: float
    below: float
    required: int
    resets_at: Optional[float] = None
    kind: str = "level"
    mode: Optional[str] = None
    window: Optional[str] = None
    """The headroom-file window that gated the model; None = the binding."""
    cap: Optional[tuple[int, int]] = None

    def describe(self) -> str:
        if self.kind == "mode":
            return f"{self.provider} quota mode {self.mode} needs P{self.required}"
        if self.kind == "inflight" and self.cap:
            return f"{INFLIGHT_NOTE_PREFIX}{self.provider} {self.cap[0]}/{self.cap[1]}"
        if self.kind == "maintenance" and self.cap:
            # Exempt cards push the count past the limit. Showing that would change the note, and
            # so write a new hold event on every held card, each time one of them starts.
            return (f"{self.provider} system-maintenance cap {min(self.cap)}/{self.cap[1]} this week "
                    f"needs P{self.required}")
        if self.kind == "session":
            return (f"{self.provider} session {_pct(self.headroom)} left < {_pct(self.below)} floor, "
                    f"resets {_hhmm(self.resets_at)}, needs P{self.required}")
        pool = f" {self.window}" if self.window else ""
        return f"{self.provider}{pool} headroom {_pct(self.headroom)} < {_pct(self.below)} needs P{self.required}"


@dataclass
class GateRequirement:
    """The level gate evaluated for one provider (route printer + verdict)."""
    provider: str
    headroom: float
    resets_at: Optional[float]
    required: int
    below: Optional[float]
    window: Optional[str] = None
    """The window it was read from; None = the binding."""

    def verdict(self, priority: int) -> Optional[QuotaVerdict]:
        if priority >= self.required or self.required <= 0:
            return None
        return QuotaVerdict(self.provider, self.headroom, self.below if self.below is not None else 0.0,
                            self.required, self.resets_at, window=self.window)


def gate_requirement(snap: QuotaSnapshot, provider: str, model: Optional[str] = None) -> Optional[GateRequirement]:
    """Level requirement for ``provider`` (for ``model`` when given), or None when
    its headroom is unknown. With a model and ``match`` windows, the model's own
    window gates it (``_window_for``); otherwise the binding, as before."""
    key = provider.strip().lower()
    known = snap.providers.get(key)
    if known is None:
        return None
    window = _window_for(snap.windows.get(key, []), model) if model else None
    if window is not None:
        required, below = required_priority(window.headroom)
        return GateRequirement(key, window.headroom, window.resets_at, required, below, window.name)
    headroom, resets_at = known
    required, below = required_priority(headroom)
    return GateRequirement(key, headroom, resets_at, required, below)


# ``provider_fallback`` reasons that arm the board cooldown: quota walls only.
# overloaded / timeout / server_error are transient; cooldown_seconds is sized for walls.
_COOLDOWN_FALLBACK_REASONS = frozenset({"rate_limit", "upstream_rate_limit", "billing"})


@dataclass
class _Walk:
    chosen: Optional[tuple[Optional[str], TierCandidate]] = None
    skipped: list[dict] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)
    gated: list[QuotaVerdict] = field(default_factory=list)


CLASS_HELD_SUFFIX = ": no permitted candidate"


@dataclass(frozen=True)
class _ClassCheck:
    """The card's data class and allowlist, both read under the assignee's home:
    the worker enforces the class there at init, so the router must agree."""
    data_class: Optional[str]
    """None = unresolved (every candidate is refused)."""
    allowed: list[str] | str = "any"

    @classmethod
    def for_task(cls, task: Any, profile_home: Optional[str]) -> _ClassCheck:
        from agent.provider_policy import ProviderDenied, allowed_providers, resolve_data_class
        try:
            with _pool_scope(profile_home):
                data_class = resolve_data_class(task)
                return cls(data_class, allowed_providers(data_class))
        except (ProviderDenied, KeyError, TypeError, ValueError, OSError):
            return cls(None)

    def refusal(self, provider: Optional[str]) -> Optional[str]:
        """Skip reason for ``provider``, or None when it is permitted."""
        if self.data_class is None:
            return "data class unresolved"
        from agent.provider_policy import provider_in_allowlist
        if provider_in_allowlist(provider, self.allowed):
            return None
        return f"data class {self.data_class}: provider not in allowlist"

    @property
    def held_note(self) -> str:
        return f"data class {self.data_class or 'unresolved'}{CLASS_HELD_SUFFIX}"


def _coerce_priority(raw: Any) -> int:
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


def _task_priority(task: Any) -> int:
    return _coerce_priority(getattr(task, "priority", 0))


GATE_VIA_SHOWN = 8


def format_gate_via(ids: list[str]) -> str:
    """``via`` ids comma-joined, no spaces: the first 8, then ``,+N`` for the rest."""
    extra = len(ids) - GATE_VIA_SHOWN
    return ",".join(ids[:GATE_VIA_SHOWN]) + (f",+{extra}" if extra > 0 else "")


# Descendants of one card. UNION (not UNION ALL) ends a cycle. The walk goes
# through done/archived nodes; only their own rows are dropped from the max.
# A link to a missing task row is dropped by the join.
_DESCENDANT_SQL = """
WITH RECURSIVE gate_descendants(id) AS (
    SELECT child_id FROM task_links WHERE parent_id = ?
    UNION
    SELECT l.child_id
    FROM task_links l
    JOIN gate_descendants d ON d.id = l.parent_id
)
SELECT t.id AS id, t.priority AS priority
FROM gate_descendants d
JOIN tasks t ON t.id = d.id
WHERE COALESCE(t.status, '') NOT IN ('done', 'archived')
"""

# The routed payload of each running card's current run (latest ``routed`` event).
_IN_FLIGHT_SQL = """
SELECT (SELECT e.payload FROM task_events e
        WHERE e.run_id = t.current_run_id AND e.kind = 'routed' ORDER BY e.id DESC LIMIT 1)
FROM tasks t
WHERE t.status = 'running' AND t.current_run_id IS NOT NULL
"""

# ``routed`` events of system-tenant cards since the week start, in every lane and card status.
_MAINTENANCE_SQL = """
SELECT e.task_id, e.payload, e.created_at
FROM task_events e JOIN tasks t ON t.id = e.task_id
WHERE e.kind = 'routed' AND e.created_at >= ? AND t.tenant IN ({})
"""

# Queued priority 2+ cards: ready or in review, or ``todo`` with every open ancestor moving. A card
# behind a blocked or scheduled ancestor waits on a person or a date, so it does not count; nor does
# one whose open ancestors are all ``todo`` (nothing is moving it).
_QUEUED_PRIORITY_SQL = f"""
WITH RECURSIVE up(card, id) AS (
    SELECT l.child_id, l.parent_id FROM task_links l JOIN tasks t ON t.id = l.child_id
    WHERE t.priority >= {UPKEEP_PRIORITY} AND t.status = 'todo' AND t.assignee IS NOT NULL
    UNION
    SELECT up.card, l.parent_id FROM up JOIN task_links l ON l.child_id = up.id
)
SELECT up.card FROM up JOIN tasks a ON a.id = up.id
WHERE a.status NOT IN ('done', 'archived')
GROUP BY up.card
HAVING SUM(a.status NOT IN ('todo', 'ready', 'review', 'running')) = 0 AND SUM(a.status <> 'todo') > 0
UNION
SELECT id FROM tasks
WHERE priority >= {UPKEEP_PRIORITY} AND status IN ('ready', 'review') AND assignee IS NOT NULL
"""

_PARENT_BEGUN_SQL = """
SELECT 1 FROM task_links l JOIN tasks p ON p.id = l.parent_id
WHERE l.child_id = ? AND p.started_at IS NOT NULL LIMIT 1
"""

_FIRST_UPKEEP_HOLD_SQL = """
SELECT json_extract(payload, '$.retry_at') FROM task_events
WHERE task_id = ? AND kind = 'routing_held' AND json_extract(payload, '$.reason') = 'upkeep_hold'
ORDER BY id LIMIT 1
"""


class RoutingContext:
    """Per-tick routing state: config, board rate-limit history, memoised checks."""

    def __init__(self, conn: sqlite3.Connection, cfg: RoutingConfig, *, now: Optional[float] = None) -> None:
        self.conn = conn
        self.cfg = cfg
        self.now = time.time() if now is None else now
        self._recent: Optional[dict[tuple[str, str], tuple[int, str]]] = None
        self._memo: dict[tuple[Optional[str], Optional[str], str], Availability] = {}
        self._quota: Optional[QuotaSnapshot] = None
        self._mode: Optional[QuotaMode] = None
        self._gate_priorities: dict[tuple[str, int], tuple[int, int, list[str]]] = {}
        self._in_flight: Optional[dict[str, int]] = None
        self._outages: Optional[dict[str, Outage]] = None
        self._maintenance_started: Optional[dict[str, float]] = None
        self._queued_priority: Optional[list[str]] = None

    def quota_mode(self) -> QuotaMode:
        """``mode.json``, read once per context (per dispatcher tick)."""
        if self._mode is None:
            self._mode = read_mode(self.cfg.quota_gate, now=self.now)
        return self._mode

    def spend_down(self) -> bool:
        """Anthropic quota mode ``open`` with the gate on: Opus first, wake quota parks."""
        return self.cfg.quota_gate.enabled and self.quota_mode().spend_down

    def quota(self) -> QuotaSnapshot:
        """The headroom file, read once per context (per dispatcher tick)."""
        if self._quota is None:
            self._quota = read_headroom(self.cfg.quota_gate, now=self.now)
        return self._quota

    def gate_priority(self, task: Any) -> tuple[int, int, list[str]]:
        """``(own, effective, via)`` for the quota gate.

        ``own`` is the card's stored priority and is never written back.
        ``effective`` is the max of ``own`` and the priority of the card's
        descendants that are not done or archived. ``via`` is the sorted ids of
        the descendants at ``effective`` when ``effective > own``, else ``[]``.
        One query per card per context.
        """
        own = _task_priority(task)
        task_id = getattr(task, "id", None)
        if not isinstance(task_id, str):
            return own, own, []
        cached = self._gate_priorities.get((task_id, own))
        if cached is not None:
            return cached
        try:
            rows = self.conn.execute(_DESCENDANT_SQL, (task_id,)).fetchall()
        except sqlite3.Error:
            logger.debug("quota gate descendant walk failed for %s", task_id, exc_info=True)
            rows = []
        found = [(row[0], _coerce_priority(row[1])) for row in rows if row[0] != task_id]
        top = max((p for _, p in found), default=own)
        result = (own, top, sorted(i for i, p in found if p == top)) if top > own else (own, own, [])
        self._gate_priorities[(task_id, own)] = result
        return result

    def in_flight(self) -> dict[str, int]:
        """provider -> running cards whose current run was routed to it (one board
        query per context) plus the spawns noted since (``note_spawn``)."""
        if self._in_flight is None:
            counts: dict[str, int] = {}
            try:
                rows = self.conn.execute(_IN_FLIGHT_SQL).fetchall()
            except sqlite3.Error:
                logger.debug("in-flight count failed; cap open this tick", exc_info=True)
                rows = []
            for row in rows:
                try:
                    payload = json.loads(row[0] or "{}")
                except (TypeError, ValueError):
                    continue
                provider = str(payload.get("provider") or "").strip().lower() if isinstance(payload, dict) else ""
                if provider:
                    counts[provider] = counts.get(provider, 0) + 1
            self._in_flight = counts
        return self._in_flight

    def note_spawn(self, provider: Optional[str], task_id: Optional[str] = None) -> None:
        """Count a spawn routed to ``provider`` made this tick (every spawning lane)."""
        key = (provider or "").strip().lower()
        if key == MODE_PROVIDER and task_id:
            self._note_maintenance_start(task_id)
        if key:
            counts = self.in_flight()
            counts[key] = counts.get(key, 0) + 1
            outage = self.outages().get(key)
            if outage is not None and outage.holds(task_id):  # the test card: hold the rest of the tick
                self.outages()[key] = replace(outage, probe_started=int(self.now))

    def outages(self) -> dict[str, Outage]:
        """Providers refusing the whole board, computed once per context."""
        if self._outages is None:
            self._outages = provider_outages(self.conn, self.now)
        return self._outages

    def outage_refusal(self, provider: Optional[str], task_id: Optional[str] = None) -> Optional[Availability]:
        """Refusal of a provider in outage, or None (no outage, or its test card is due).
        Without ``holds_all`` only a card the outage stranded is refused: a fallback still
        serves the others. Never memoised: ``note_spawn`` changes the answer within a tick."""
        outage = self.outages().get(provider_key(provider))
        if outage is None or not (outage.holds_all or task_id in outage.cards):
            return None
        if self.now < outage.next_probe:
            return Availability(False, outage.describe(), until=outage.next_probe)
        if outage.probe_started is None:
            return None
        # Fixed per test card: a drifting ``until`` would write a new hold event every tick.
        return Availability(False, f"{outage.describe()}; test card running",
                            until=outage.probe_started + PROBE_MAX_SECONDS)

    def inflight_verdict(self, provider: Optional[str]) -> Optional[QuotaVerdict]:
        """Refusal of ``provider`` while its in-flight count is at ``max_in_flight``."""
        gate = self.cfg.quota_gate
        key = (provider or "").strip().lower()
        cap = gate.in_flight_cap(key) if gate.enabled and key else 0
        running = self.in_flight().get(key, 0) if cap else 0
        if not cap or running < cap:
            return None
        return QuotaVerdict(key, 0.0, 0.0, 0, kind="inflight", window="in-flight", cap=(running, cap))

    def _claude_week(self) -> tuple[float, Optional[float]]:
        """``(start, reset)`` of the Claude week from ``mode.json`` (a stale file is fine, its date
        still holds); no reset ahead = a rolling 7 days, reset None."""
        reset = self.quota_mode().resets_at
        if reset is not None and reset > self.now:
            return reset - _WEEK_SECONDS, reset
        return self.now - _WEEK_SECONDS, None

    def maintenance_started(self) -> dict[str, float]:
        """System card -> its first start on Claude this week (one board query per context)
        plus the spawns noted since (``note_spawn``). Empty without a cap."""
        if self._maintenance_started is None:
            started: dict[str, float] = {}
            cap = self.cfg.maintenance
            rows: list = []
            if cap is not None:
                sql = _MAINTENANCE_SQL.format(",".join("?" * len(cap.tenants)))
                try:
                    rows = self.conn.execute(sql, (self._claude_week()[0], *sorted(cap.tenants))).fetchall()
                except sqlite3.Error:
                    logger.debug("maintenance count failed; cap open this tick", exc_info=True)
            for task_id, raw, at in rows:
                try:
                    payload = json.loads(raw or "{}")
                except (TypeError, ValueError):
                    continue
                provider = payload.get("provider") if isinstance(payload, dict) else None
                if str(provider or "").strip().lower() == MODE_PROVIDER:
                    started[task_id] = min(at, started.get(task_id, at))
            self._maintenance_started = started
        return self._maintenance_started

    def _note_maintenance_start(self, task_id: str) -> None:
        cap = self.cfg.maintenance
        if cap is None:
            return
        try:
            row = self.conn.execute("SELECT tenant FROM tasks WHERE id = ?", (task_id,)).fetchone()
        except sqlite3.Error:
            logger.debug("maintenance tenant lookup failed for %s", task_id, exc_info=True)
            return
        if row is not None and row[0] in cap.tenants:
            self.maintenance_started().setdefault(task_id, self.now)

    def maintenance_verdict(self, task: Any) -> Optional[QuotaVerdict]:
        """Refusal of ``anthropic`` for a new system card past the weekly cap (module doc).
        Ready lane only: finished work must not wait a week for its review."""
        cap = self.cfg.maintenance
        if cap is None or getattr(task, "tenant", None) not in cap.tenants:
            return None
        started = self.maintenance_started()
        if (len(started) < cap.weekly_cards or task.id in started
                or self.gate_priority(task)[1] >= MAINTENANCE_PRIORITY):
            return None
        reset = self._claude_week()[1]
        return QuotaVerdict(MODE_PROVIDER, 0.0, 0.0, MAINTENANCE_PRIORITY,
                            min(started.values()) + _WEEK_SECONDS if reset is None else reset,
                            kind="maintenance", cap=(len(started), cap.weekly_cards))

    def session_window(self) -> Optional[QuotaWindow]:
        """Anthropic's session window, unless it has already reset; None = no session
        requirement (fail-open, design § 4.1). A fresh reading wins. An old one counts
        only when it is below ``session_floor`` and its reset is known and still ahead:
        use inside one session only rises, so it stays below the floor until then."""
        snap = self.quota()
        window = snap.sessions.get(MODE_PROVIDER)
        if window is None:
            window = snap.old_sessions.get(MODE_PROVIDER)
            if window is None or window.resets_at is None or window.headroom >= self.cfg.quota_gate.session_floor:
                return None
        if window.resets_at is not None and window.resets_at <= self.now:
            return None
        return window

    def session_verdict(self, priority: int) -> Optional[QuotaVerdict]:
        """Refusal of ``anthropic`` while its session headroom is below ``session_floor``."""
        floor = self.cfg.quota_gate.session_floor
        window = self.session_window()
        if window is None or window.headroom >= floor or priority >= SESSION_FLOOR_PRIORITY:
            return None
        return QuotaVerdict(MODE_PROVIDER, window.headroom, floor, SESSION_FLOOR_PRIORITY, window.resets_at,
                            kind="session", window="session")

    def quota_verdict(self, provider: Optional[str], priority: int, model: Optional[str] = None) -> Optional[QuotaVerdict]:
        """The gate's refusal of ``provider`` (running ``model``, when given) for a
        card of ``priority``, or None (gate off, headroom unknown, or the card's
        priority meets the requirement). ``anthropic`` is gated by the quota mode
        while it is fresh (``model`` ignored); everything else, and anthropic
        without a fresh mode, by the level gate on the model's window
        (``gate_requirement``). For ``anthropic`` the session floor applies on top:
        the higher requirement wins (a tie keeps the mode/level verdict, whose
        reset is the later one)."""
        gate = self.cfg.quota_gate
        if not gate.enabled or not provider:
            return None
        base = self._week_verdict(provider, priority, model)
        if provider.strip().lower() != MODE_PROVIDER:
            return base
        session = self.session_verdict(priority)
        if session is not None and (base is None or session.required > base.required):
            return session
        return base

    def _week_verdict(self, provider: str, priority: int, model: Optional[str]) -> Optional[QuotaVerdict]:
        """Quota mode (anthropic, fresh) or level gate verdict; see ``quota_verdict``."""
        if provider.strip().lower() == MODE_PROVIDER:
            mode = self.quota_mode()
            if mode.active:
                if priority >= mode.min_priority:
                    return None
                return QuotaVerdict(MODE_PROVIDER, 0.0, 0.0, mode.min_priority, mode.resets_at,
                                    kind="mode", mode=mode.mode)
        snap = self.quota()
        if snap.status != "ok":
            return None
        req = gate_requirement(snap, provider, model)
        return None if req is None else req.verdict(priority)

    def order_tier(self, cands: tuple[TierCandidate, ...] | list[TierCandidate]) -> list[TierCandidate]:
        """One tier's candidates in walk order: static order, re-ordered only by spend-down."""
        return self.spend_down_order(cands)

    def spend_down_order(self, cands: list[TierCandidate] | tuple[TierCandidate, ...]) -> list[TierCandidate]:
        """In quota mode ``open``: Opus first, other Anthropic models next, the rest
        in their existing order. Otherwise unchanged."""
        cands = list(cands)
        return sorted(cands, key=_spend_down_key) if self.spend_down() else cands

    def _is_payg(self, provider: Optional[str]) -> bool:
        return bool(provider) and provider.strip().lower() in self.cfg.quota_gate.payg_providers

    def _tier_entries(self, tiers: tuple[str, ...]) -> list[tuple[Optional[str], TierCandidate]]:
        """``(tier, candidate)`` walk entries; tiers stay in escalation order and
        only candidates within one tier are re-ordered (spend-down)."""
        return [(t, c) for t in tiers for c in self.order_tier(self.cfg.tiers.get(t, ()))]

    def _walk(self, entries: list[tuple[Optional[str], TierCandidate]], task: Any,
              profile_home: Optional[str], check: _ClassCheck,
              maintenance: Optional[QuotaVerdict] = None) -> _Walk:
        """First usable candidate of ``(tier, candidate)`` entries in the given
        order (spend-down ordering is applied by ``_tier_entries``). The
        card's data class and its provider allowlist are both resolved under
        the assignee profile's home, so the router never picks a provider the
        profile's worker then denies. A quota-gated candidate is skipped like
        an unavailable one; after the first gate skip, pay-as-you-go providers
        are skipped too. A provider ``availability()`` found unavailable at one
        tier is not escalated onto at a later tier (same-tier candidates are
        still tried); that skip adds no wait, the first skip already did. Keyed on
        provider: one usable credential per provider is assumed (``TierCandidate``
        has no credential identity). Quota-gate skips are not recorded there: a
        provider-wide verdict gates every tier of this walk anyway, and a
        ``match``-window verdict belongs to its own pool. ``maintenance`` (ready
        lane only) refuses every Claude candidate."""
        walk = _Walk()
        # Effective, not stored: an open higher descendant passes a hold the card itself would not.
        priority = self.gate_priority(task)[1]
        unavailable_at: dict[str, str] = {}  # provider -> lowest tier where availability() refused it
        for tier, cand in entries:
            where = {"tier": tier} if tier else {}
            refusal = check.refusal(cand.provider)
            if refusal:
                walk.skipped.append({**where, "model": cand.model, "provider": cand.provider, "reason": refusal})
                continue
            seen_at = unavailable_at.get(cand.provider or "")
            if seen_at and tier in TIER_ORDER and TIER_ORDER.index(tier) > TIER_ORDER.index(seen_at):
                walk.skipped.append({**where, "model": cand.model, "provider": cand.provider,
                                     "reason": f"no escalation: {cand.provider} unavailable at tier {seen_at}"})
                continue
            if walk.gated and self._is_payg(cand.provider):
                walk.skipped.append({**where, "model": cand.model, "provider": cand.provider,
                                     "reason": "quota: no paid fallthrough"})
                continue
            verdict = self._refusal(cand, priority, maintenance)
            if verdict is not None:
                walk.gated.append(verdict)
                walk.skipped.append({**where, "model": cand.model, "provider": cand.provider,
                                     "reason": f"quota: {verdict.describe()}"})
                continue
            avail = self.availability(cand, profile_home, getattr(task, "id", None))
            if avail.available:
                walk.chosen = (tier, cand)
                return walk
            walk.skipped.append({**where, "model": cand.model, "provider": cand.provider, "reason": avail.reason})
            if avail.until:
                walk.waits.append(avail.until)
            if cand.provider and tier in TIER_ORDER:
                unavailable_at.setdefault(cand.provider, tier)
        return walk

    def _refusal(self, cand: Optional[TierCandidate], priority: int,
                 maintenance: Optional[QuotaVerdict]) -> Optional[QuotaVerdict]:
        """The first verdict refusing ``cand``. The maintenance cap goes first: it lasts longest, so
        the hold note does not flip whenever an in-flight slot or the session window changes."""
        provider = cand.provider if cand else None
        if maintenance is not None and (provider or "").strip().lower() == maintenance.provider:
            return maintenance
        return self.inflight_verdict(provider) or self.quota_verdict(
            provider, priority, model=cand.model if cand else None)

    def _quota_held(self, task: Any, gated: list[QuotaVerdict], *, lane: str = "ready",
                    requested_tier: Optional[str] = None, skipped: Optional[list[dict]] = None,
                    candidate: Optional[TierCandidate] = None) -> RouteDecision:
        seen: dict[tuple[str, Optional[str], str], QuotaVerdict] = {}
        for v in gated:
            seen.setdefault((v.provider, v.window, v.kind), v)
        # A capped candidate frees up when a run ends, not at a reset: re-evaluate next tick.
        capped = any(v.kind == "inflight" for v in seen.values())
        resets = [] if capped else [v.resets_at for v in seen.values() if v.resets_at]
        own, eff, via = self.gate_priority(task)
        raised = f", gate P{eff} via {format_gate_via(via)}" if via else ""
        note = "; ".join(v.describe() for v in seen.values()) + f" (card P{own}{raised})"
        return RouteDecision("quota_held", lane=lane, requested_tier=requested_tier, candidate=candidate,
                             skipped=list(skipped or []), retry_at=min(resets) if resets else None, note=note)

    def _gate_fixed(self, task: Any, decision: RouteDecision) -> RouteDecision:
        """Pinned / profile routes have no alternative: a gated or capped provider holds the card."""
        cand = decision.candidate
        verdict = self._refusal(cand, self.gate_priority(task)[1], self.maintenance_verdict(task))
        if verdict is None:
            return decision
        skipped = [*decision.skipped, {"model": cand.model if cand else None, "provider": cand.provider if cand else None,
                                       "reason": f"quota: {verdict.describe()}"}]
        return self._quota_held(task, [verdict], lane=decision.lane, requested_tier=decision.requested_tier,
                                skipped=skipped, candidate=cand)

    def _profile_route(self, task: Any, decision: RouteDecision, check: _ClassCheck,
                       cand: Optional[TierCandidate] = None) -> RouteDecision:
        """A profile route (or the review lane's pin/profile run, ``cand``) must pass the
        data class like a tier candidate; a refused one holds the card, never falls
        through (fail closed). Then, on the ready lane, the quota gate applies as for
        any fixed route (the review lane's profile run was never gated)."""
        cand = decision.candidate if cand is None else cand
        refusal = check.refusal(cand.provider if cand else None)
        if refusal is None:
            if decision.lane != "review":
                decision = self._gate_fixed(task, decision)
            down = self.outage_refusal(cand.provider if cand else None, getattr(task, "id", None))
            if decision.source != "profile" or cand is None or down is None:
                return decision
            return RouteDecision("exhausted", lane=decision.lane, requested_tier=decision.requested_tier,
                                 retry_at=down.until, note=decision.note, skipped=[
                                     *decision.skipped,
                                     {"model": cand.model, "provider": cand.provider, "reason": down.reason}])
        skipped = [*decision.skipped, {"model": cand.model if cand else None,
                                       "provider": cand.provider if cand else None, "reason": refusal}]
        return RouteDecision("exhausted", lane=decision.lane, requested_tier=decision.requested_tier,
                             skipped=skipped, note=check.held_note)

    def recently_rate_limited(self) -> dict[tuple[str, str], tuple[int, str]]:
        """``(provider, model) -> (latest hit time, source)`` within ``cooldown_seconds``
        (whole board), keyed on the run's routed ``(provider, model)``. Two sources,
        merged by max time (``outcome`` wins a tie):

        - ``outcome``: routed runs that exited ``rate_limited`` (time = ``ended_at``).
        - ``fallback``: ``provider_fallback`` events (written by the worker from
          ``try_activate_fallback``) with reason in ``_COOLDOWN_FALLBACK_REASONS``
          whose ``from_model`` is the run's newest routed model (time = the event's
          ``created_at``). Such a run survives the 429 and ends as a success, so the
          outcome source never sees it; a later hop (sonnet -> codex) does not match
          the routed model and never benches the first route."""
        if self._recent is not None:
            return self._recent
        recent: dict[tuple[str, str], tuple[int, str]] = {}

        def merge(payload_text: Any, at: Any, source: str) -> None:
            try:
                payload = json.loads(payload_text or "{}")
            except (TypeError, ValueError):
                return
            if not isinstance(payload, dict):
                return
            model = str(payload.get("model") or "")
            if not model:
                return
            k = (str(payload.get("provider") or ""), model)
            t = int(at or 0)
            if k not in recent or t > recent[k][0]:
                recent[k] = (t, source)

        if self.cfg.cooldown_seconds > 0:
            since = int(self.now) - self.cfg.cooldown_seconds
            try:
                rows = self.conn.execute(
                    "SELECT e.payload AS payload, r.ended_at AS ended_at FROM task_runs r "
                    "JOIN task_events e ON e.run_id = r.id AND e.kind = 'routed' "
                    "WHERE r.outcome = 'rate_limited' AND r.ended_at >= ?",
                    (since,),
                ).fetchall()
            except sqlite3.Error:
                rows = []
            for row in rows:
                merge(row["payload"], row["ended_at"], "outcome")
            for routed, at in self._fallback_hits(since):
                merge(routed, at, "fallback")
        self._recent = recent
        return recent

    def _fallback_hits(self, since: int) -> list[tuple[str, int]]:
        """``(routed payload, created_at)`` of quota-wall ``provider_fallback`` events
        since ``since`` whose ``from_model`` equals the run's newest routed model."""
        try:
            rows = self.conn.execute(
                "SELECT f.payload AS payload, f.created_at AS created_at, "
                "(SELECT r.payload FROM task_events r WHERE r.run_id = f.run_id AND r.kind = 'routed' "
                " ORDER BY r.id DESC LIMIT 1) AS routed "
                "FROM task_events f WHERE f.kind = 'provider_fallback' AND f.run_id IS NOT NULL "
                "AND f.created_at >= ?",
                (since,),
            ).fetchall()
        except sqlite3.Error:
            return []
        hits: list[tuple[str, int]] = []
        for row in rows:
            try:
                fb = json.loads(row["payload"] or "{}")
                routed = json.loads(row["routed"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(fb, dict) or not isinstance(routed, dict):
                continue
            if str(fb.get("reason") or "") not in _COOLDOWN_FALLBACK_REASONS:
                continue
            if not routed.get("model") or str(fb.get("from_model") or "") != str(routed["model"]):
                continue
            hits.append((row["routed"], int(row["created_at"] or 0)))
        return hits

    def availability(self, cand: TierCandidate, profile_home: Optional[str],
                     task_id: Optional[str] = None) -> Availability:
        refused = self.outage_refusal(cand.provider, task_id)
        if refused is not None:
            return refused
        memo_key = (cand.provider, cand.model, str(profile_home or ""))
        cached = self._memo.get(memo_key)
        if cached is not None:
            return cached
        hit = self.recently_rate_limited().get((cand.provider or "", cand.model))
        if hit is not None:
            at, source = hit
            reason = "rate_limited on this board" + (" (fallback)" if source == "fallback" else "")
            until = at + self.cfg.cooldown_seconds
            # The board's 900 s is a guess; the pool's bench is the account's own reset, and
            # this until feeds the hold retry_at that mutes stranded_in_ready (t_d2cb1f25).
            with _pool_scope(profile_home):
                pool = pool_availability(cand.provider, cand.model, now=self.now)
            if not pool.available and pool.until and pool.until > until:
                until = pool.until
            result = Availability(False, reason, until=until)
        else:
            with _pool_scope(profile_home):
                result = pool_availability(cand.provider, cand.model, now=self.now)
        self._memo[memo_key] = result
        return result

    def requested_tier(self, task: Any) -> Optional[str]:
        tier = getattr(task, "complexity", None)
        if tier in TIER_ORDER:
            return tier
        return self.cfg.unlabeled if self.cfg.unlabeled in TIER_ORDER else None

    def decide(self, task: Any, profile_home: Optional[str] = None) -> RouteDecision:
        if getattr(task, "model_override", None):
            cand = TierCandidate(task.model_override, getattr(task, "provider_override", None))
            gated = self._gate_fixed(task, RouteDecision("pinned", candidate=cand))
            if gated.source != "pinned":
                return gated
            # A pin is an explicit choice: never walk tiers or fall to the profile
            # (its fallback_providers would run the card elsewhere) — hold it.
            avail = self.availability(cand, profile_home, getattr(task, "id", None))
            if avail.available:
                return gated
            return RouteDecision("exhausted", candidate=cand, retry_at=avail.until, note=PINNED_UNAVAILABLE_NOTE,
                                 skipped=[{"model": cand.model, "provider": cand.provider, "reason": avail.reason}])
        requested = self.requested_tier(task)
        check = _ClassCheck.for_task(task, profile_home)
        if requested is None:
            return self._profile_route(task, RouteDecision("profile", candidate=_profile_model(profile_home),
                                                           note="unlabeled"), check)
        tiers = _tier_walk(requested, self.cfg.escalate)
        if not any(self.cfg.tiers.get(t) for t in tiers):
            return self._profile_route(task, RouteDecision(
                "profile", requested_tier=requested, candidate=_profile_model(profile_home),
                note=f"no candidates configured for tier {requested}"), check)
        walk = self._walk(self._tier_entries(tiers), task, profile_home, check, self.maintenance_verdict(task))
        if walk.chosen is not None:
            tier, cand = walk.chosen
            return RouteDecision("tier", requested_tier=requested, tier=tier, candidate=cand, skipped=walk.skipped)
        if walk.gated:
            # Never on_exhausted=profile here: that would spend the gated quota anyway.
            return self._quota_held(task, walk.gated, requested_tier=requested, skipped=walk.skipped)
        if self.cfg.on_exhausted == "profile":
            return self._profile_route(task, RouteDecision(
                "profile", requested_tier=requested, candidate=_profile_model(profile_home),
                skipped=walk.skipped, note="all tier candidates unavailable"), check)
        return RouteDecision("exhausted", requested_tier=requested, skipped=walk.skipped,
                             retry_at=min(walk.waits) if walk.waits else None)

    def decide_review(self, task: Any, profile_home: Optional[str] = None) -> Optional[RouteDecision]:
        """Reviewer model from ``kanban.routing.review``; None when no review
        candidates are configured (the run keeps the card pin / profile model).
        Deliberately ignores the card's pin and complexity: both describe the
        implementer's run. The quota gate applies with the card's gate priority."""
        if not self.cfg.review:
            return None
        check = _ClassCheck.for_task(task, profile_home)
        walk = self._walk([(None, c) for c in self.spend_down_order(self.cfg.review)], task, profile_home, check)
        if walk.chosen is not None:
            return RouteDecision("review", lane="review", candidate=walk.chosen[1], skipped=walk.skipped)
        if walk.gated:
            return self._quota_held(task, walk.gated, lane="review", skipped=walk.skipped)
        if self.cfg.on_exhausted == "profile":
            # The run keeps the card pin, else the profile model: that is what must pass.
            pin = getattr(task, "model_override", None)
            runs_on = (TierCandidate(pin, getattr(task, "provider_override", None)) if pin
                       else _profile_model(profile_home))
            return self._profile_route(task, RouteDecision("profile", lane="review", skipped=walk.skipped,
                                                           note="all review candidates unavailable"),
                                       check, cand=runs_on)
        return RouteDecision("exhausted", lane="review", skipped=walk.skipped,
                             retry_at=min(walk.waits) if walk.waits else None)

    def queued_priority_work(self) -> list[str]:
        """Ids of queued priority 2+ cards (``_QUEUED_PRIORITY_SQL``), one query per context."""
        if self._queued_priority is None:
            try:
                self._queued_priority = [row[0] for row in self.conn.execute(_QUEUED_PRIORITY_SQL)]
            except sqlite3.Error:
                logger.debug("queued priority work query failed; upkeep hold open this tick", exc_info=True)
                self._queued_priority = []
        return self._queued_priority

    def upkeep_verdict(self, task: Any) -> Optional[RouteDecision]:
        """The upkeep hold on a ready-lane card, or None (module doc)."""
        cfg = self.cfg.upkeep_hold
        if (not cfg.enabled or self.gate_priority(task)[1] >= UPKEEP_PRIORITY
                or task.started_at is not None or task.created_by in cfg.exempt_creators):
            return None
        try:
            if self.conn.execute(_PARENT_BEGUN_SQL, (task.id,)).fetchone() or not self.queued_priority_work():
                return None
            first = self.conn.execute(_FIRST_UPKEEP_HOLD_SQL, (task.id,)).fetchone()
        except sqlite3.Error:
            logger.debug("upkeep hold lookup failed for %s; not held this tick", task.id, exc_info=True)
            return None
        # The valve time is fixed by the first hold: a moving ``retry_at`` would write a new hold
        # row every tick and never arrive.
        if first is not None and isinstance(first[0], int):
            valve = first[0]
        else:
            valve = int(self.now + cfg.max_wait_hours * 3600)
        return RouteDecision("upkeep_held", retry_at=valve, note=UPKEEP_NOTE) if self.now < valve else None

    def decide_for_lane(self, task: Any, lane: str, profile_home: Optional[str] = None) -> Optional[RouteDecision]:
        if lane == "review":
            return self.decide_review(task, profile_home)
        return self.upkeep_verdict(task) or self.decide(task, profile_home)


def apply_route(task: Any, decision: Optional[RouteDecision]) -> None:
    """Pin the routed model on the IN-MEMORY task used to build the worker argv.
    A task-level ``reasoning_effort`` still wins over a tier candidate's; a
    review candidate replaces it (the card's effort was set for the implementer).

    Also sets ``task.route_pinned``: ``gateway/session_kanban.build_kanban_policy`` freezes it
    into ``kanban_json`` and ``bind_worker_context`` turns it into ``HERMES_KANBAN_PINNED=1`` in
    the managed worker that builds the agent, which drops its fallback chain
    (``_default_spawn`` also sets it on the thin client's env). It is set
    BEFORE the applies-model guard because pinned decisions never pass it. With no
    decision (routing off, no review candidates) the card's own pin drives ``-m``,
    so that counts as pinned too."""
    if decision is None:
        task.route_pinned = bool(getattr(task, "model_override", None))
    else:
        task.route_pinned = decision.source == "pinned"
    if decision is None or not decision.applies_model or decision.candidate is None:
        return
    cand = decision.candidate
    task.model_override = cand.model
    task.provider_override = cand.provider
    if decision.source == "review" or cand.reasoning and not getattr(task, "reasoning_effort", None):
        task.reasoning_effort = cand.reasoning


def replay_recorded_route(conn: Any, task: Any, run_id: Optional[int]) -> None:
    """Re-apply the run's ``routed`` event to an IN-MEMORY task read back from the board.

    The routed model never lands on the card (every retry routes afresh), and the worker is
    now a thin client: the profile owner re-reads the task (``gateway/session_kanban.py``),
    so without this replay a routed attempt runs on the card pin or the profile default."""
    if run_id is None:
        return
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='routed' "
        "ORDER BY id DESC LIMIT 1", (task.id, run_id)).fetchone()
    if row is None:
        apply_route(task, None)
        return
    try:
        payload = json.loads(row[0] or "{}")
    except (TypeError, ValueError):
        return
    candidate = None
    if payload.get("model"):
        candidate = TierCandidate(model=payload["model"], provider=payload.get("provider"),
                                  reasoning=payload.get("reasoning"))
    apply_route(task, RouteDecision(source=str(payload.get("source") or "profile"),
                                    lane=str(payload.get("lane") or "ready"),
                                    requested_tier=payload.get("requested_tier"),
                                    tier=payload.get("tier"), candidate=candidate))


# --- Complexity estimate (auxiliary model) ----------------------------------

ESTIMATE_SYSTEM_PROMPT = (
    "You estimate how much work an autonomous coding agent will spend on a "
    "kanban task. Given the task title and description, respond with STRICT "
    "JSON only (no prose, no code fence):\n"
    '{"est_tokens": <integer total tokens across the whole run>, '
    '"complexity": "S"|"M"|"L", '
    '"rationale": "<one short sentence>"}\n'
    "Base the token figure on a realistic multi-turn agent run (reading files, "
    "tool calls, edits, retries) — not a single reply. S≈small/localized, "
    "M≈multi-file, L≈broad or ambiguous. Be honest that this is a rough guess.")


def _cap(s: Optional[str], n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…"


def estimate_complexity(title: str, body: Optional[str], *, task_id: Optional[str]) -> dict:
    """Aux-model S/M/L + token estimate. Never raises — errors come back as
    ``{"ok": False, "reason"}``. Shared by the dashboard and auto-labelling."""
    if not (title or "").strip():
        return {"ok": False, "reason": "a title is required to estimate"}
    try:
        from agent.auxiliary_client import call_llm
    except ImportError:
        return {"ok": False, "reason": "auxiliary client unavailable"}
    user_msg = f"Title: {_cap(title, 400)}\n\nDescription:\n{_cap(body, 4000) or '(none)'}"
    # Headless aux calls need a relay affinity key (#112043); the create dialog
    # has no task yet, so it shares one stable key.
    from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope
    affinity_token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task_id or 'estimate'}")
    try:
        resp = call_llm(
            task="kanban_estimator",
            messages=[{"role": "system", "content": ESTIMATE_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            temperature=0.0, max_tokens=300, timeout=60)
    except Exception as exc:
        logger.warning("kanban estimate: model call failed", exc_info=True)
        return {"ok": False, "reason": f"LLM error: {type(exc).__name__}"}
    finally:
        if affinity_token is not None:
            reset_affinity_scope(affinity_token)
    try:
        raw = (resp.choices[0].message.content or "").strip()
        model = getattr(resp, "model", None)
    except (AttributeError, IndexError, TypeError):
        raw, model = "", None
    try:
        m = None if raw.lstrip().startswith("{") else re.search(r"\{.*\}", raw, re.DOTALL)
        obj = json.loads(m.group(0) if m else raw)
        parsed = obj if isinstance(obj, dict) else None
    except ValueError:
        parsed = None
    if not parsed:
        return {"ok": False, "reason": "could not parse an estimate from the model"}
    try:
        est_tokens = int(parsed.get("est_tokens") or 0)
    except (TypeError, ValueError):
        est_tokens = 0
    complexity = str(parsed.get("complexity") or "").strip().upper()
    return {
        "ok": True, "est_tokens": est_tokens, "complexity": complexity if complexity in ESTIMATOR_TIERS else None,
        "rationale": str(parsed.get("rationale") or "").strip() or None, "model": model}


def unlabeled_ready_ids(conn: sqlite3.Connection, limit: int) -> list[str]:
    """Ready/todo cards with no label and no pinned model, dispatch order."""
    rows = conn.execute(
        "SELECT id FROM tasks WHERE status IN ('ready', 'todo') AND claim_lock IS NULL "
        "AND (complexity IS NULL OR complexity = '') "
        "AND (model_override IS NULL OR model_override = '') "
        "AND NOT EXISTS (SELECT 1 FROM task_events e WHERE e.task_id = tasks.id "
        "                AND e.kind IN ('complexity_set', 'complexity_estimate_failed')) "
        "ORDER BY CASE status WHEN 'ready' THEN 0 ELSE 1 END, priority DESC, created_at ASC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [r["id"] for r in rows]


def auto_label(conn: sqlite3.Connection, limit: int) -> list[tuple[str, Optional[str]]]:
    """Estimate + persist S/M/L for up to ``limit`` unlabeled cards. A failed
    estimate is recorded once (``complexity_estimate_failed``) so the card is
    not re-estimated every tick; ``set-complexity`` still works on it."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_fork_layer import set_complexity
    out: list[tuple[str, Optional[str]]] = []
    for task_id in unlabeled_ready_ids(conn, limit):
        task = kb.get_task(conn, task_id)
        if task is None:
            continue
        est = estimate_complexity(task.title, task.body, task_id=task_id)
        if est.get("ok") and est.get("complexity"):
            set_complexity(conn, task_id, est["complexity"], source="estimator")
            out.append((task_id, est["complexity"]))
        else:
            with kb.write_txn(conn):
                kb._append_event(conn, task_id, "complexity_estimate_failed",
                                 {"reason": est.get("reason") or "no complexity in reply"})
            out.append((task_id, None))
    return out
