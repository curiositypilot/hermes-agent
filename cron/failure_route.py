"""``cron.failure_route``: hand error notices to a command instead of a chat.

With ``cron.failure_route.command`` set, a failure notice goes to that command as JSON on stdin
(``source``, ``job_id``, ``job_name``, ``text``, ``output_file``, and ``signature`` when the notice has a
fixed dedupe key). Exit 0 means the command took the notice over, so no chat gets it. Every other
outcome (unset, non-zero exit, timeout, spawn failure, a bug here) answers False and the caller
sends its chat notice as before: an error is never dropped.

Callers: failed and crashed runs (``cron/scheduler.py``), refused deliveries (``cron/delivery_outcome.py``),
the provider-fallback line of a successful run, runs cut off by a gateway shutdown
(``gateway/run_shutdown.py``) and Kanban cards that gave up (``gateway/kanban_watchers_notifier.py``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from agent.redact import redact_sensitive_text
from agent.shell_hooks.spawn import spawn_hook
from agent.shell_hooks.spec import ShellHookSpec

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 180
# The shutdown window has to leave time for the chat fallback and the teardown behind it.
_SHUTDOWN_TIMEOUT_SECONDS = 10
# One restart is one cause, however many runs it cut off: the shutdown notice and each run's own
# failure carry the same key.
INTERRUPTED_SIGNATURE = "cron-interrupted-by-shutdown"
_OUTPUT_TAIL_CHARS = 300
_SCRIPT_EXIT = re.compile(r"(Script exited with code -?\d+)\n(stderr|stdout):\n(.*)", re.DOTALL)


@dataclass(frozen=True)
class FailureRoute:
    command: str
    timeout: int


def configured_route(cfg: Any) -> Optional[FailureRoute]:
    """The route *cfg* sets, or None when it is unset or unusable."""
    cron_cfg = cfg.get("cron") if isinstance(cfg, dict) else None
    raw = cron_cfg.get("failure_route") if isinstance(cron_cfg, dict) else None
    command = raw.get("command") if isinstance(raw, dict) else None
    if not raw or command in (None, ""):
        return None
    if not isinstance(command, str):
        logger.warning("cron.failure_route.command must be a string, got %r; failures go to chat", command)
        return None
    timeout = raw.get("timeout")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        timeout = _DEFAULT_TIMEOUT_SECONDS
    return FailureRoute(command, timeout)


def active_route() -> Optional[FailureRoute]:
    """The active profile's route; an unreadable config reads as unset."""
    from cron import scheduler
    try:
        return configured_route(scheduler.load_config())
    except Exception:  # health: allow BLE001 -- a broken config must leave the chat notice in place
        logger.warning("cron.failure_route: config unreadable; failures go to chat", exc_info=True)
        return None


def route_notice(route: Optional[FailureRoute], payload: dict[str, Any]) -> bool:
    """Hand *payload* to *route*; True when the command took it over. Never raises. Blocks up to the
    route's timeout, so an event loop calls it through a thread."""
    if route is None:
        return False
    label = f"{payload['source']} {payload['job_id'] or payload['job_name']}"
    try:
        text = redact_sensitive_text(payload["text"], force=True, redact_url_credentials=True)
        result = spawn_hook(
            ShellHookSpec(event="cron.failure_route", command=route.command, timeout=route.timeout),
            json.dumps({**payload, "text": text}))
    except Exception:  # health: allow BLE001 -- a bug here must not cost the notice
        logger.exception("%s: failure route crashed; the notice goes to chat", label)
        return False
    if result["returncode"] == 0:
        logger.info("%s: failure routed: %s", label, result["stdout"].strip()[-300:])
        return True
    cause = ("timed out" if result["timed_out"] else result["error"]
             or f"exit {result['returncode']}: {result['stderr'].strip()[-300:]}")
    logger.warning("%s: failure route did not take the notice (%s); it goes to chat", label, cause)
    return False


def route_job_notice(job: dict, text: str, *, output_file: Any = None, signature: Optional[str] = None) -> bool:
    """``route_notice`` for one cron job under the active profile's route."""
    payload = {"source": "cron", "job_id": str(job["id"]), "job_name": str(job.get("name") or job["id"]),
               "text": text, "output_file": str(output_file) if output_file else None}
    if signature:
        payload["signature"] = signature
    return route_notice(active_route(), payload)


def _script_failure_text(job: dict, error: str) -> Optional[str]:
    """A failed script's exit code and the last of its output, or None for any other error. Only the
    command reads this: the chat notice leaves captured output out because it may hold credentials."""
    match = _SCRIPT_EXIT.fullmatch(error.strip())
    if match is None:
        return None
    head, stream, section = match.groups()
    if stream == "stderr":
        section = section.partition("\nstdout:\n")[0]
    # Redact before the cut: half a credential no longer matches a pattern.
    tail = " ".join(redact_sensitive_text(section, force=True, redact_url_credentials=True).split())
    if len(tail) > _OUTPUT_TAIL_CHARS:
        tail = "…" + tail[-_OUTPUT_TAIL_CHARS:]
    return f"Cron '{job.get('name') or job['id']}' failed: {head}, last {stream} lines: {tail}"


def route_run_failure(job: dict, error: Optional[str], notice: str, *, output_file: Any = None,
                      interrupted: bool = False) -> bool:
    """Route a failed run. *notice* is its chat text; a script failure is sent with its output tail."""
    from cron.scheduler_delivery import _record_delivery_verification
    routed = route_job_notice(
        job, _script_failure_text(job, error or "") or notice, output_file=output_file,
        signature=INTERRUPTED_SIGNATURE if interrupted else None)
    if routed:
        _record_delivery_verification(job, [])  # an earlier run's queued or unverified send is not this one's
    return routed


def with_fallback_notice(job: dict, notice: str, response: str) -> str:
    """*response* led by the provider-fallback *notice*, or unchanged when the route took the notice."""
    if route_job_notice(job, notice, signature=f"cron-provider-fallback:{job['id']}"):
        return response
    return f"{notice}\n\n{response}"


def route_interrupted_runs(job_ids: Iterable[str]) -> bool:
    """Route one notice for every run a gateway shutdown cut off."""
    from cron.jobs import get_job
    route = active_route()
    if route is None:
        return False
    names = ", ".join(str((get_job(job_id) or {}).get("name") or job_id) for job_id in job_ids)
    return route_notice(
        FailureRoute(route.command, min(route.timeout, _SHUTDOWN_TIMEOUT_SECONDS)),
        {"source": "cron", "job_id": "", "job_name": "", "output_file": None,
         "text": f"The gateway stopped before these scheduled runs finished: {names}",
         "signature": INTERRUPTED_SIGNATURE})
