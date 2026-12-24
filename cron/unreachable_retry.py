"""Automatic bounded re-runs for scheduled fires that never reached the model.

Inspired by Claude Cowork (desktop changelog v1.46388.1, 2026-09-04): "automatic re-runs
(after 5, 15, and 30 minutes) for a scheduled task that could not reach the model at all,
for example right after the computer wakes behind a VPN."

The class is deliberately narrow: the run must have FAILED with a transient network /
DNS error (``cron.scheduler_preflight._is_transient_provider_resolve_error``) AND the
agent must have completed zero API calls. Nothing was executed and nothing was spent, so
re-running cannot double a side effect — unlike a generic failure retry (see PR #16512),
which has to answer for one-shot dispatch accounting and mid-run side effects. Recurring
jobs only: finite one-shots are pre-claimed by ``claim_dispatch`` (at-most-times, #38758)
and must not regain a consumed dispatch here.

While a retry is pending the failure notice is suppressed (Cowork re-runs silently); a
run that reaches the model — success or not — resets the ladder. Disable with
``cron.retry_unreachable: false`` in config.yaml.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

from cron.constants import is_recurring
from hermes_time import now as _hermes_now

logger = logging.getLogger("cron.scheduler")

# Cowork's ladder: re-run after 5, 15, then 30 minutes; then give up until the
# schedule's own next occurrence.
RETRY_DELAYS_SECONDS: tuple[int, ...] = (300, 900, 1800)

# Persisted on the job while a retry cycle is active: {"attempt": <1-based count of
# retries already scheduled>, "at": <ISO instant of the last parked retry>, "expr": <the cron
# expression it was planned under>}. ``at``/``expr`` are absent when every retry so far was a
# natural occurrence. Cleared by any run that reached the model.
STATE_KEY = "unreachable_retry"


def retry_enabled(cfg: Optional[dict] = None) -> bool:
    """``cron.retry_unreachable`` — default ON (spend-neutral: only fires when zero
    model calls were made)."""
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
        except Exception:  # config unreadable — keep the reliability default
            return True
    cron_cfg = (cfg or {}).get("cron")
    if not isinstance(cron_cfg, dict):
        return True
    return cron_cfg.get("retry_unreachable") is not False


def is_model_unreachable_failure(exc: BaseException, agent: Any = None) -> bool:
    """True when *exc* is a transient network/DNS failure and *agent* (may be ``None``)
    never completed a model call — the run consumed nothing and executed nothing."""
    if int(getattr(agent, "session_api_calls", 0) or 0) > 0:
        return False
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    return _is_transient_provider_resolve_error(exc)


# ``ensure_gateway_runtime`` verdicts that clear on their own: an update (or a launch-time
# dependency sync holding the checkout lock) fences the install, or the owner is still booting.
# ``incompatible``/``inaccessible``/``absent`` are config, permission or protocol faults that must
# alert at once, so they stay out.
_TRANSIENT_GATEWAY_STATES = frozenset({"draining", "starting"})


def is_gateway_unavailable_presubmit(exc: BaseException) -> bool:
    """True when the canonical path found no ready gateway owner for a transient reason before
    submitting anything (``GatewayUnavailableError`` in a draining/starting state): the fire never
    reached the model, so the same bounded ladder applies."""
    from hermes_cli.gateway_client import GatewayUnavailableError

    return (isinstance(exc, GatewayUnavailableError)
            and getattr(exc, "state", None) in _TRANSIENT_GATEWAY_STATES)


def is_owner_draining_refusal(exc: BaseException) -> bool:
    """True when the owner refused ``cron.submit`` because it is draining for a restart: over the
    socket (``GatewayRPCError('runtime_draining')``) or in process (``RuntimeStoreError`` with that
    reason). Paired with a verified ``missing`` recover, the fire was never admitted, so the same
    bounded ladder applies. Every other refusal (retired, permission, conflict) alerts at once."""
    from hermes_cli.gateway_client import GatewayRPCError
    from hermes_state_runtime import RuntimeStoreError

    if isinstance(exc, GatewayRPCError):
        return str(exc) == "runtime_draining"
    return isinstance(exc, RuntimeStoreError) and exc.reason == "runtime_draining"


def _ladder_applies(job: dict[str, Any]) -> bool:
    """The ladder's applicability gate: recurring, not paused, and enabled in config."""
    return is_recurring(job) and job.get("state") != "paused" and retry_enabled()


def _ladder_instant(job: dict[str, Any], natural_next: Optional[datetime],
                    now: datetime) -> Optional[datetime]:
    """The instant of this flagged failure's next re-run, or None when there is none: not
    recurring, paused, disabled or ladder exhausted. When the schedule's own *natural_next*
    fires at or before the rung, that occurrence is the rung and *natural_next* itself is
    returned. The single source of that decision for ``plan_retry`` and ``will_retry``."""
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if attempt >= len(RETRY_DELAYS_SECONDS) or not _ladder_applies(job):
        return None
    # late: jobs imports this module's helpers
    from cron.jobs import _instant_at_or_before, _seconds_after

    retry_dt = _seconds_after(now, RETRY_DELAYS_SECONDS[attempt])
    if natural_next is not None and _instant_at_or_before(natural_next, retry_dt):
        return natural_next  # the natural occurrence IS the retry
    return retry_dt


def will_retry(job: dict[str, Any]) -> bool:
    """True iff ``plan_retry`` will spend a rung on this flagged failure (a parked re-run or a
    sooner natural occurrence), so the scheduler may hold the interim notice. Called before
    ``mark_job_run``."""
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    counted = 0 if is_retry_run(job) else 1  # a ladder re-run does not count (``ladder_rung``)
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + counted >= times:
        return False  # _advance_after_run completes the job; plan_retry never runs
    from cron.jobs import _parse_aware, compute_next_run

    now = _hermes_now()
    natural_next = _parse_aware(compute_next_run(
        job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone")))
    if natural_next is None:
        # The natural occurrence is uncomputable (e.g. croniter missing): _advance_after_run
        # leaves the record state=error — terminal — so plan_retry never runs either.
        return False
    return _ladder_instant(job, natural_next, now) is not None


def clear_state(job: dict[str, Any]) -> None:
    """A run reached the model (any outcome): the ladder resets."""
    job.pop(STATE_KEY, None)


def is_retry_fire(job: dict[str, Any], next_run: str) -> bool:
    """True for the exact ladder instant parked by ``plan_retry`` (off the cron lattice).

    The expression fingerprint keeps a direct ``jobs.json`` schedule edit from inheriting the
    exception, as in ``cron.quota_hold.is_recovery_fire``.
    """
    state = job.get(STATE_KEY) or {}
    return state.get("at") == next_run and state.get("expr") == (job.get("schedule") or {}).get("expr")


def is_retry_run(job: dict[str, Any]) -> bool:
    """True when this dispatch snapshot fired the ladder instant parked by ``plan_retry``: a
    re-run of an occurrence that already counted toward ``repeat``, so it must not count again.
    Manual runs carry no ``_scheduled_instant`` and always count."""
    from cron.occurrences import scheduled_instant

    instant = job.get("_scheduled_instant")
    return instant is not None and scheduled_instant((job.get(STATE_KEY) or {}).get("at")) == instant


def plan_retry(job: dict[str, Any]) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` computed the schedule's
    natural ``next_run_at`` for a failed, flagged run. Pulls ``next_run_at`` earlier to
    the ladder instant when that is sooner than the natural occurrence; exhausted or
    inapplicable cycles clear state and leave the schedule untouched. A natural occurrence at
    or before the rung keeps its slot and only spends the attempt, so a short-cadence job
    climbs the same bounded ladder. Returns True when a rung was spent."""
    from cron.jobs import _parse_aware  # late: jobs imports this module's helpers

    natural_next = _parse_aware(job.get("next_run_at"))
    retry_dt = _ladder_instant(job, natural_next, _hermes_now())
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if retry_dt is None:
        if attempt >= len(RETRY_DELAYS_SECONDS) and _ladder_applies(job):
            # Ladder exhausted: fall back to the natural schedule and reset so the NEXT
            # occurrence gets a fresh ladder if the network is still down.
            logger.warning(
                "Job '%s': model unreachable after %d automatic re-runs — waiting for the "
                "scheduled occurrence at %s",
                job.get("name", job.get("id", "?")), attempt, job.get("next_run_at"))
        clear_state(job)
        return False
    if retry_dt is natural_next:
        # The pending fire comes first and spends the rung. Its instant is not stored as ``at``:
        # a natural occurrence counts toward ``repeat`` like any other (is_retry_run). An earlier
        # ``at`` is kept: after a manual run the pending fire can be that still-parked rung, which
        # without it reads as a stale expression edit and is re-anchored unfired (is_retry_fire).
        job[STATE_KEY] = {**(job.get(STATE_KEY) or {}), "attempt": attempt + 1}
        logger.info(
            "Job '%s': model unreachable with zero API calls — the scheduled occurrence at %s "
            "is re-run %d/%d",
            job.get("name", job.get("id", "?")), job.get("next_run_at"), attempt + 1,
            len(RETRY_DELAYS_SECONDS))
        return True
    delay = RETRY_DELAYS_SECONDS[attempt]
    retry_at = retry_dt.isoformat()
    job[STATE_KEY] = {"attempt": attempt + 1, "at": retry_at, "expr": job["schedule"].get("expr")}
    job["next_run_at"] = retry_at
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    logger.info(
        "Job '%s': model unreachable with zero API calls — automatic re-run %d/%d in %ds "
        "(at %s)",
        job.get("name", job.get("id", "?")), attempt + 1, len(RETRY_DELAYS_SECONDS),
        delay, retry_at)
    return True
