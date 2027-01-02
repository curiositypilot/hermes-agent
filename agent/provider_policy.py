"""Data-class policy for Kanban workers' main-model provider routes.

This module needs only the standard library plus the repository's config loader,
which imports ``ruamel.yaml`` (via ``hermes_yaml``). A standalone factory script
importing it with the repository on PYTHONPATH must have ``ruamel.yaml`` in its
environment or run under the repository's interpreter. A policy that cannot be
read or is malformed raises ``PolicyUnavailable``.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from collections.abc import Iterator, Mapping
from typing import Any

_LOG = logging.getLogger(__name__)

# What ``kanban.data_policies`` holds until the user sets it; their mapping is merged over this one.
DEFAULT_DATA_POLICIES: dict[str, Any] = {
    "default": "internal",
    "tenant_defaults": {"work": "confidential"},
    "classes": {
        "internal": {"providers": "any", "fallback": True, "auxiliary": "any"},
        "confidential": {
            "providers": ["anthropic", "openai-codex"], "fallback": False, "auxiliary": "same_provider_or_fail",
        },
    },
}

# Stored in ``provider_denied`` events; ``hermes_cli.kanban_provider_outage`` matches on it.
FALLBACK_DISABLED_REASON = "fallback is disabled for this data class"


class ProviderDenied(ValueError):
    """Raised when a provider route is not allowed for a data class."""


class PolicyUnavailable(ProviderDenied):
    """The data-class policy could not be read or is malformed.

    Still a refusal (fail closed): it subclasses ``ProviderDenied`` so every existing
    ``except ProviderDenied`` keeps refusing, while callers that word their errors can
    tell "cannot evaluate the policy" from "the policy says no".
    """


def _task_value(task_row: Any, name: str) -> Any:
    if task_row is None:
        return None
    if isinstance(task_row, Mapping):
        return task_row.get(name)
    try:
        return task_row[name]
    except (KeyError, TypeError, IndexError):
        return getattr(task_row, name, None)


def _load_policies() -> dict[str, Any]:
    """Load the profile-scoped policy through the canonical config loader.

    ``load_config_readonly`` applies the managed-scope overlay and ``${VAR}`` expansion. A read
    failure or a malformed policy raises ``PolicyUnavailable`` (fails closed). The loader does not
    raise for a broken config.yaml: it serves the last good copy, or bare defaults when there is
    none. Defaults say nothing about the user's policy, so they are refused here; a last good copy
    is returned with ``stale`` set, and ``_class_policy`` refuses a restricted class on it.
    """
    try:
        from hermes_cli.config import _deep_merge, load_config_readonly
        from hermes_cli.config_backend import user_config_ignored
        from hermes_cli.config_read_errors import FailedConfigRead

        config = load_config_readonly()
    except Exception as exc:
        raise PolicyUnavailable(f"could not read data-class policy: {type(exc).__name__}: {exc}") from exc
    failed = isinstance(config, FailedConfigRead)
    if failed and config.fallback == "defaults":
        raise PolicyUnavailable(f"could not read data-class policy: {type(config.read_error).__name__}")
    kanban = config.get("kanban", {}) or {}
    if not isinstance(kanban, Mapping):
        raise PolicyUnavailable("kanban config must be a mapping")
    raw = kanban.get("data_policies")
    if raw is not None and not isinstance(raw, Mapping):
        raise PolicyUnavailable("kanban.data_policies must be a mapping")
    raw = _deep_merge(DEFAULT_DATA_POLICIES, dict(raw or {}))
    tenant_defaults = raw.get("tenant_defaults", {}) or {}
    if not isinstance(tenant_defaults, Mapping):
        raise PolicyUnavailable("kanban.data_policies.tenant_defaults must be a mapping")
    classes = raw.get("classes", {}) or {}
    if not isinstance(classes, Mapping):
        raise PolicyUnavailable("kanban.data_policies.classes must be a mapping")
    for name, value in classes.items():
        if not isinstance(value, Mapping):
            raise PolicyUnavailable(f"policy for data class {name!r} must be a mapping")
    return {
        "default": raw.get("default"),
        "tenant_defaults": dict(tenant_defaults),
        "classes": {str(name).strip().lower(): dict(value) for name, value in classes.items()},
        "stale": failed or user_config_ignored(),
    }


def _class_policy(data_class: str) -> dict[str, Any]:
    label = str(data_class or "").strip().lower()
    policies = _load_policies()
    classes = policies["classes"]
    policy = classes.get(label)
    if not label or not isinstance(policy, Mapping):
        raise ProviderDenied(f"unknown data class {label or '(empty)'!r}")
    if policies["stale"] and policy != DEFAULT_DATA_POLICIES["classes"]["internal"]:
        raise PolicyUnavailable(f"config.yaml is not in use, so the policy for data class {label!r} is unknown")
    return dict(policy)


def allowed_providers(data_class: str) -> list[str] | str:
    """Return a provider allowlist, or ``"any"`` for an unrestricted class."""
    raw = _class_policy(data_class).get("providers")
    if isinstance(raw, str) and raw.strip().lower() == "any":
        return "any"
    if isinstance(raw, (list, tuple, set)) and all(isinstance(item, str) for item in raw):
        return [item.strip().lower() for item in raw if item.strip()]
    raise ProviderDenied(f"invalid providers policy for data class {data_class!r}")


def fallback_allowed(data_class: str) -> bool:
    """Whether the class permits switching to a configured fallback provider."""
    return _class_policy(data_class).get("fallback") is True


def assert_fallback_allowed(provider: str, data_class: str) -> None:
    """Raise and record a refusal when the class disables fallback switching."""
    if not fallback_allowed(data_class):
        _deny(
            str(provider or "").strip().lower(), data_class,
            reason=FALLBACK_DISABLED_REASON, phase="fallback",
        )


def _record_denial(provider: str, data_class: str, *, reason: str, phase: str, task_id: str | None = None) -> None:
    """Persist one ``provider_denied`` event for the current Kanban card, best-effort."""
    task_id = task_id or (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        return
    payload = {
        "provider": str(provider or ""),
        "data_class": str(data_class or ""),
        "reason": reason,
        "phase": phase,
    }
    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc

        raw_run_id = (os.environ.get("HERMES_KANBAN_RUN_ID") or "").strip()
        try:
            run_id = int(raw_run_id) if raw_run_id else None
        except ValueError:
            run_id = None
        with kbc.connect_closing() as conn:
            if not conn.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone():
                return
            with kb.write_txn(conn):
                kb._append_event(conn, task_id, "provider_denied", payload, run_id=run_id)
    except Exception as exc:  # health: allow BLE001 -- the refusal stands even when its event cannot be stored
        _LOG.warning("Could not persist provider_denied event for Kanban task %s: %s", task_id, exc, exc_info=True)


def _deny(provider: str, data_class: str, *, reason: str, phase: str, task_id: str | None = None) -> None:
    _record_denial(provider, data_class, reason=reason, phase=phase, task_id=task_id)
    message = f"provider {provider!r} denied for data class {data_class!r}: {reason}"
    _LOG.warning(message)
    raise ProviderDenied(message)


def provider_in_allowlist(provider: str | None, allowed: list[str] | str) -> bool:
    """Pure membership test against an allowlist already resolved by ``allowed_providers``.

    Callers that resolve the list under another profile's home (the kanban router walking
    candidates for an assignee profile) use this so the check cannot drift to the caller's home.
    """
    candidate = str(provider or "").strip().lower()
    if allowed == "any":
        return True
    if not candidate:
        return False
    return candidate in allowed


def provider_permitted(provider: str | None, data_class: str) -> bool:
    """Return whether ``provider`` is allowed for ``data_class`` without raising or logging."""
    try:
        allowed = allowed_providers(data_class)
    except ProviderDenied:
        return False
    return provider_in_allowlist(provider, allowed)


def assert_provider_allowed(provider: str, data_class: str, *, phase: str = "main") -> None:
    """Raise ``ProviderDenied`` unless provider is permitted by the class policy."""
    allowed = allowed_providers(data_class)
    candidate = str(provider or "").strip().lower()
    if allowed != "any" and candidate not in allowed:
        _deny(candidate, data_class, reason="provider is not in the class allowlist", phase=phase)


AUXILIARY_ANY = "any"
AUXILIARY_SAME_PROVIDER = "same_provider_or_fail"


def auxiliary_policy(data_class: str) -> str:
    """Return how the class routes auxiliary (side-LLM) calls: ``any`` or ``same_provider_or_fail``.

    ``any`` still honours the class provider allowlist; ``same_provider_or_fail`` additionally pins
    every auxiliary route to the main model's provider. A missing key means ``any``; any other value
    fails closed.
    """
    raw = _class_policy(data_class).get("auxiliary", AUXILIARY_ANY)
    label = str(raw).strip().lower() if isinstance(raw, str) else ""
    if label not in (AUXILIARY_ANY, AUXILIARY_SAME_PROVIDER):
        raise ProviderDenied(f"invalid auxiliary policy {raw!r} for data class {data_class!r}")
    return label


def auxiliary_restricted(data_class: str) -> bool:
    """Whether auxiliary routing is narrowed for the class (allowlist or same-provider pin)."""
    return allowed_providers(data_class) != "any" or auxiliary_policy(data_class) != AUXILIARY_ANY


def same_provider_or_fail(main_provider: str, data_class: str, *, phase: str = "auxiliary") -> str:
    """Return the provider an auxiliary route must use: the main model's provider, else raise.

    Raises ``ProviderDenied`` (recorded as a ``provider_denied`` card event) when the main provider is
    unknown (empty or ``auto``) or is itself outside the class allowlist.
    """
    provider = str(main_provider or "").strip().lower()
    if provider in ("", "auto"):
        _deny(provider or "(none)", data_class, reason="no main provider to pin the auxiliary route to", phase=phase)
    assert_provider_allowed(provider, data_class, phase=phase)
    return provider


def assert_same_provider(provider: str, main_provider: str, data_class: str, *, phase: str = "auxiliary") -> None:
    """For a ``same_provider_or_fail`` class, raise unless ``provider`` is the main model's provider.

    A no-op for ``auxiliary: any`` (the allowlist check stays with ``assert_provider_allowed``).
    """
    if auxiliary_policy(data_class) != AUXILIARY_SAME_PROVIDER:
        return
    pinned = same_provider_or_fail(main_provider, data_class, phase=phase)
    candidate = str(provider or "").strip().lower()
    if candidate != pinned:
        _deny(candidate, data_class, reason=f"auxiliary calls are pinned to the main provider {pinned!r}", phase=phase)


def auxiliary_permits(provider: str, data_class: str, main_provider: str = "") -> bool:
    """Side-effect-free twin of ``assert_provider_allowed`` + ``assert_same_provider``.

    For callers that pick between routes (rewrite or skip a candidate) and must not log or write a
    ``provider_denied`` event for a route they are about to replace.
    """
    candidate = str(provider or "").strip().lower()
    allowed = allowed_providers(data_class)
    if allowed != "any" and candidate not in allowed:
        return False
    if auxiliary_policy(data_class) == AUXILIARY_SAME_PROVIDER:
        pinned = str(main_provider or "").strip().lower()
        return bool(pinned) and pinned != "auto" and candidate == pinned
    return True


def resolve_data_class(task_row: Any) -> str:
    """Resolve explicit task class, then tenant default, then policy default.

    Every resolved label is validated against ``classes``; there is no
    unknown-or-missing-to-unrestricted path.
    """
    explicit = _task_value(task_row, "data_class")
    tenant = _task_value(task_row, "tenant")
    policies = _load_policies()
    label = str(explicit or "").strip().lower()
    if not label:
        tenant_defaults = policies["tenant_defaults"]
        label = str(tenant_defaults.get(str(tenant or "").strip(), "") or "").strip().lower()
    if not label:
        label = str(policies.get("default") or "").strip().lower()
    if label not in policies["classes"]:
        _record_denial(
            "(unresolved)", label, reason="unknown data class", phase="resolution",
            task_id=str(_task_value(task_row, "id") or "") or None,
        )
        raise ProviderDenied(f"unknown data class {label or '(empty)'!r}")
    return label


def is_restricted(data_class: str) -> bool:
    """A class is restricted when it narrows providers or disables fallback."""
    return allowed_providers(data_class) != "any" or not fallback_allowed(data_class)


def inherit_data_class(child_row: Any, parent_rows: list[Any]) -> str | None:
    """Return the class to persist on a new card, never looser than its parents.

    Without parents the explicit value is validated and kept (NULL stays NULL so the
    tenant/default resolution applies at dispatch). With parents the result is always an
    explicit label: the child's own class when it matches or the parents are unrestricted,
    else the parents' restricted class. An explicit unrestricted child under a restricted
    parent, or two different restricted classes, raise ``ProviderDenied``.
    """
    explicit = str(_task_value(child_row, "data_class") or "").strip().lower() or None
    own = resolve_data_class(child_row)
    if not parent_rows:
        return explicit
    result = own
    for inherited in {resolve_data_class(parent) for parent in parent_rows}:
        if inherited == result or not is_restricted(inherited):
            continue
        if is_restricted(result):
            raise ProviderDenied(
                f"child data class {result!r} conflicts with parent data class {inherited!r}"
            )
        if explicit is not None:
            raise ProviderDenied(
                f"child data class {explicit!r} would loosen parent data class {inherited!r}"
            )
        result = inherited
    return result


# Per-run class bound by a non-Kanban unattended runner (a cron job's ``data_class``). A ContextVar,
# not os.environ: parallel cron jobs share one process, and copy_context() carries it into the
# agent thread.
_SCOPED_DATA_CLASS: contextvars.ContextVar[str] = contextvars.ContextVar("hermes_scoped_data_class", default="")


def validate_data_class(label: Any) -> str:
    """Lowercased label of a configured class; ``ProviderDenied`` for an unknown or empty one."""
    text = str(label or "").strip().lower()
    _class_policy(text)
    return text


def bind_data_class(label: str) -> contextvars.Token:
    """Bind ``label`` (validated) as this context's class; undo with ``reset_data_class(token)``."""
    return _SCOPED_DATA_CLASS.set(validate_data_class(label))


def reset_data_class(token: contextvars.Token) -> None:
    _SCOPED_DATA_CLASS.reset(token)


@contextlib.contextmanager
def data_class_scope(label: Any, *, validate: bool = True) -> Iterator[None]:
    """Bind ``label`` for the block; nothing is bound when it is unset. An unknown class raises
    ``ProviderDenied`` before the block runs. A restricted class already bound is never loosened:
    it stays, and a different restricted one fails closed. ``validate=False`` is for cleanup that must
    run even when the class is gone from the config: the block runs, its model calls are refused."""
    text = (validate_data_class(label) if validate else label) if label else ""
    outer = _SCOPED_DATA_CLASS.get()
    if text and outer and text != outer and is_restricted(outer):
        if is_restricted(text):
            raise ProviderDenied(f"data class {text!r} conflicts with the bound data class {outer!r}")
        text = ""
    token = _SCOPED_DATA_CLASS.set(text) if text else None
    try:
        yield
    finally:
        if token is not None:
            reset_data_class(token)


def bound_class_env() -> dict[str, str]:
    """The class bound in this context as a child process's environment: a ContextVar stops at the
    process boundary, and the child's own model calls read ``HERMES_DATA_CLASS``."""
    return {"HERMES_DATA_CLASS": current_data_class()} if _SCOPED_DATA_CLASS.get() else {}


def fallback_permits(provider: str, data_class: str) -> bool:
    """Side-effect-free: may a ``data_class`` run switch to ``provider`` as a fallback?"""
    if not fallback_allowed(data_class):
        return False
    allowed = allowed_providers(data_class)
    return allowed == "any" or str(provider or "").strip().lower() in allowed


def current_data_class() -> str:
    """Resolve and validate the current run's policy class.

    Kanban workers must receive the dispatcher-resolved environment value. A
    missing value on a worker retries resolution from its durable task row;
    ordinary non-Kanban sessions retain the ``internal`` default. A class bound
    with ``bind_data_class`` combines with that base: a restricted class always
    wins over an unrestricted one, and two different restricted classes fail closed.
    """
    base = _base_data_class()
    scoped = _SCOPED_DATA_CLASS.get()
    if not scoped or scoped == base or not is_restricted(scoped):
        return base
    if not is_restricted(base):
        return scoped
    raise ProviderDenied(f"bound data class {scoped!r} conflicts with worker data class {base!r}")


def _base_data_class() -> str:
    env_class = (os.environ.get("HERMES_DATA_CLASS") or "").strip()  # health: allow HX002 -- per-run stamp from the dispatcher to its worker (like HERMES_KANBAN_TASK), not a setting
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if env_class:
        try:
            _class_policy(env_class)
        except ProviderDenied as exc:
            _record_denial(
                "(unresolved)", env_class, reason=str(exc), phase="resolution", task_id=task_id or None,
            )
            raise
        return env_class.lower()
    if task_id:
        try:
            from hermes_cli import kanban_db as kb
            from hermes_cli import kanban_db_connect as kbc

            with kbc.connect_closing() as conn:
                task = kb.get_task(conn, task_id)
            if task is None:
                raise ProviderDenied(f"Kanban worker task {task_id!r} is missing")
            return resolve_data_class(task)
        except ProviderDenied:
            raise
        except Exception as exc:
            raise ProviderDenied(f"could not resolve data class for Kanban task {task_id!r}: {exc}") from exc
    return resolve_data_class(None)


def data_class_refuses_fallback(agent, provider: str) -> bool:
    """Whether the data class the agent was built with, or the one bound now, forbids switching to
    ``provider`` (the refusal is recorded on the card). Both count: a cached agent outlives a chat whose
    class changed. An unreadable policy refuses."""
    try:
        bound = current_data_class()
        for data_class in {bound, getattr(agent, "_data_class", None) or bound}:
            assert_provider_allowed(provider, data_class, phase="fallback")
            assert_fallback_allowed(provider, data_class)
    except ProviderDenied:
        return True
    return False
