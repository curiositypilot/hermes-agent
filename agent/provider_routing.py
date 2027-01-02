"""OpenRouter ``provider`` preferences from ``provider_routing``: the full object for agent requests, the
``zdr`` privacy pin alone for auxiliary ones."""

from __future__ import annotations

import logging
from typing import Any, Optional

from hermes_constants import resolve_per_model_provider_routing
from utils import base_url_host_matches

logger = logging.getLogger(__name__)
_OPENROUTER_PROVIDER_SORT_VALUES = {"throughput", "latency", "price"}


def _validated_openrouter_provider_sort(raw_sort: Any) -> Optional[str]:
    """Return a normalized OpenRouter provider.sort value or None."""
    if not isinstance(raw_sort, str):
        return None
    sort_value = raw_sort.strip().lower()
    if not sort_value:
        return None
    if sort_value in _OPENROUTER_PROVIDER_SORT_VALUES:
        return sort_value
    logger.warning("Ignoring invalid OpenRouter provider.sort value %r (allowed: %s)", raw_sort,
        ", ".join(sorted(_OPENROUTER_PROVIDER_SORT_VALUES)))
    return None


def _validated_zdr(raw_zdr: Any) -> Optional[bool]:
    """Return a validated OpenRouter ``provider.zdr`` boolean, or None when unset.

    ``zdr`` is a privacy control, so the value is validated, never coerced by truthiness
    (``bool("false")`` is True). Accepted: a real boolean, or the strings "true"/"false".
    Any other value is ignored with a warning: the request goes out without the pin."""
    if raw_zdr is None:
        return None
    if isinstance(raw_zdr, bool):
        return raw_zdr
    if isinstance(raw_zdr, str):
        lowered = raw_zdr.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    logger.warning("Ignoring invalid OpenRouter provider.zdr value %r (expected true or false)", raw_zdr)
    return None


def _configured_routing() -> dict[str, Any]:
    """The ``provider_routing`` block. ``{}`` with a warning when the configuration cannot be read:
    ``zdr`` is a privacy control, so its loss is never silent, and a config read error does not
    block the request."""
    try:
        from hermes_cli.config import load_config_readonly

        routing = load_config_readonly().get("provider_routing")
    except Exception:  # health: allow BLE001 -- logged with its traceback; the request still goes out
        logger.warning("provider_routing not applied: configuration read failed", exc_info=True)
        return {}
    return routing if isinstance(routing, dict) else {}


def _provider_preferences_for_agent(agent) -> dict[str, Any]:
    """Build the validated provider-routing object shared by request paths.

    ``provider_routing.models.<id>`` overlays the flat values for the CURRENT ``agent.model``
    (so ``/model`` switches, fallbacks, and delegated children on another model each get their
    own pins without any surface re-plumbing the kwargs). ``provider_routing.zdr`` is read from
    the same configuration snapshot as ``models`` — one read per call."""
    routing = _configured_routing()
    flat = {"only": agent.providers_allowed, "ignore": agent.providers_ignored, "order": agent.providers_order,
        "sort": agent.provider_sort, "require_parameters": agent.provider_require_parameters,
        "data_collection": agent.provider_data_collection, "zdr": routing.get("zdr")}
    per_model = resolve_per_model_provider_routing(agent.model, routing.get("models"))
    merged = {**flat, **{k: v for k, v in per_model.items() if k in flat}}
    merged["sort"] = _validated_openrouter_provider_sort(merged["sort"])
    merged["require_parameters"] = True if merged["require_parameters"] else None
    merged["zdr"] = _validated_zdr(merged["zdr"])
    return {key: value for key, value in merged.items() if value}


def with_zdr_pin(extra_body: dict[str, Any], provider: str, base_url: str, model: str) -> dict[str, Any]:
    """*extra_body* of an auxiliary request with the configured ``zdr`` pin for *model*, on OpenRouter only.

    The other ``provider_routing`` keys tune the main model and stay out of auxiliary tasks; retention is a
    promise about the user's data, and these tasks send the same conversation. A ``zdr`` the task sets in its
    own ``extra_body.provider`` wins."""
    if provider != "openrouter" and not base_url_host_matches(base_url, "openrouter.ai"):
        return extra_body
    preferences = extra_body.get("provider") or {}
    if not isinstance(preferences, dict) or "zdr" in preferences:
        return extra_body
    routing = _configured_routing()
    per_model = resolve_per_model_provider_routing(model, routing.get("models"))
    if not _validated_zdr(per_model.get("zdr", routing.get("zdr"))):
        return extra_body
    return {**extra_body, "provider": {**preferences, "zdr": True}}
