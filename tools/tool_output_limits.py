"""Configurable tool-output truncation limits (``tool_output`` in config.yaml):
``max_bytes`` (terminal output cap), ``max_lines`` (read_file pagination cap),
``max_line_length`` (per-line cap before '... [truncated]'). Defaults equal the
constants once hardcoded in terminal_tool / file_operations and the reader never
raises, so behaviour is unchanged when the section is absent or malformed.

``worker_max_bytes`` (unset by default) is a smaller inline budget for dispatcher-owned Kanban
workers only: their big outputs ride along on every later call of a long unattended run, while
chat, cron and delegate children keep ``max_bytes``. Over that budget a worker gets a
``WORKER_PREVIEW_CHARS`` head+tail preview plus the spill-file path instead of a cap-sized cut."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator

from hermes_constants import hermes_home_key

DEFAULT_MAX_BYTES = 50_000       # terminal_tool.MAX_OUTPUT_CHARS
DEFAULT_MAX_LINES = 2000         # file_operations.MAX_LINES
DEFAULT_MAX_LINE_LENGTH = 2000   # file_operations.MAX_LINE_LENGTH
# Preview kept inline when a worker's output exceeds ``worker_max_bytes`` and the full text was
# saved to a file: measured, a spill file is almost never read back, so a short preview rarely
# forces a follow-up call.
WORKER_PREVIEW_CHARS = 4_000
# Keyed by profile home: the multiplexed gateway serves every profile from one process, so a
# single slot would hand the launch profile's limits to every other profile.
_cached_limits: dict[str, dict[str, int]] = {}
# Set while an execute_code script's tool call is dispatched: that result goes back to the script,
# never into the model context, so the worker budget would save nothing and break scripts that
# parse a 10-20k output whole.
_sandbox_rpc: ContextVar[bool] = ContextVar("tool_output_sandbox_rpc", default=False)


def _coerce_int(value: Any, default: int, minimum: int) -> int:
    """Return ``value`` as an int >= ``minimum``, or ``default`` on any issue."""
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return default
    return default if iv < minimum else iv


def _coerce_positive_int(value: Any, default: int) -> int:
    return _coerce_int(value, default, 1)  # positive int, or ``default`` on any issue


def get_tool_output_limits() -> dict[str, int]:
    """Resolved ``{max_bytes, max_lines, max_line_length}``; never raises. Cached per profile
    home for the process — ``_reset_tool_output_limits_cache()`` forces a fresh read."""
    key = hermes_home_key()
    cached = _cached_limits.get(key)
    if cached is not None:
        return cached
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        section = cfg.get("tool_output") if isinstance(cfg, dict) else None
    except Exception:
        section = None
    if not isinstance(section, dict):
        section = {}
    _cached_limits[key] = limits = {
        "max_bytes": _coerce_positive_int(section.get("max_bytes"), DEFAULT_MAX_BYTES),
        "max_lines": _coerce_positive_int(section.get("max_lines"), DEFAULT_MAX_LINES),
        "max_line_length": _coerce_positive_int(
            section.get("max_line_length"), DEFAULT_MAX_LINE_LENGTH),
        "worker_max_bytes": _coerce_positive_int(section.get("worker_max_bytes"), 0)}  # 0 = unset
    return limits


def _reset_tool_output_limits_cache() -> None:
    """Reset the cached limits — for tests or after config hot-reload."""
    _cached_limits.clear()


@contextmanager
def sandbox_rpc_scope() -> Iterator[None]:
    """Mark tool calls made from inside an execute_code script: they keep the chat limits."""
    token = _sandbox_rpc.set(True)
    try:
        yield
    finally:
        _sandbox_rpc.reset(token)


def is_kanban_worker() -> bool:
    """True only in the dispatcher-owned Kanban worker run: delegate children and cron jobs that
    merely inherit ``HERMES_KANBAN_TASK`` are not workers (``owned_kanban_task``)."""
    from agent.delegation_context import owned_kanban_task
    return bool(owned_kanban_task())


def worker_budget_applies() -> bool:
    """True when a result lands in a Kanban worker's context: not for execute_code script calls."""
    return not _sandbox_rpc.get() and is_kanban_worker()


def worker_budget(default_cap: int) -> tuple[int, int]:
    """``(cap, preview)``: output up to ``cap`` rides inline whole; over it, only a ``preview``-sized
    head+tail rides inline (callers fall back to ``cap`` when no spill file holds the full text).
    Outside a Kanban worker, or with ``worker_max_bytes`` unset, both are ``default_cap``."""
    worker_cap = get_tool_output_limits()["worker_max_bytes"]
    if worker_cap and worker_budget_applies():
        return worker_cap, min(WORKER_PREVIEW_CHARS, worker_cap)
    return default_cap, default_cap


def get_output_budget() -> tuple[int, int]:
    """Terminal ``(cap, preview)``: ``worker_budget`` over ``max_bytes``."""
    return worker_budget(get_tool_output_limits()["max_bytes"])


def get_max_bytes() -> int: return get_output_budget()[0]
def get_max_lines() -> int: return get_tool_output_limits()["max_lines"]
def get_max_line_length() -> int: return get_tool_output_limits()["max_line_length"]
