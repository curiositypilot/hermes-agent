"""API server: which provider login one turn needs, decided from its selection before any credential is read."""
from contextlib import suppress
import logging
from typing import Any, Optional

logger = logging.getLogger("gateway.platforms.api_server")


def _clean(value: Any) -> Optional[str]:
    return (value.strip() or None) if isinstance(value, str) else None


class TurnRuntimeMixin:
    """Mixed into ``APIServerAdapter``, whose ``_select_agent_runtime`` applies the selection."""

    def _recover_or_record_model(self, model: str, runtime_kwargs: dict[str, Any], gateway_session_key) -> str:
        """Fill an empty resolved model: provider's default catalog model, then the last-known-good
        model for this key / process-wide. Non-empty non-virtual models are recorded instead."""
        # No model.default but a provider resolved (e.g. `hermes auth add` without `hermes model`).
        if not model and runtime_kwargs.get("provider"):
            with suppress(Exception):
                from hermes_cli.models import get_default_model_for_provider
                model = get_default_model_for_provider(runtime_kwargs["provider"])
                if model:
                    logger.info(
                        "No model configured — defaulting to %s for provider %s",
                        model, runtime_kwargs["provider"])
        # Keyed by gateway_session_key only (session_id is per-request -> unbounded growth).
        _resolved_key = gateway_session_key or ""
        if not model:
            _recovered = (self._last_resolved_model.get(_resolved_key)
                          or self._last_resolved_model.get("*"))
            if _recovered and _recovered != self._model_name:
                logger.warning(
                    "Empty model resolved for session=%s — recovering "
                    "last-known-good model %s (config read likely returned "
                    "empty; see #35314)",
                    _resolved_key, _recovered)
                model = _recovered
        elif model != self._model_name:
            if _resolved_key:
                self._last_resolved_model[_resolved_key] = model
            self._last_resolved_model["*"] = model
        return model

    def _select_turn_runtime(self, resolve_default, **selection) -> tuple:
        """One turn's ``(runtime_kwargs, _select_agent_runtime(...))``, reading the selection BEFORE any credential.
        ``resolve_default(target_model)`` -> ``(model, runtime_kwargs, fell_back)`` logs in to the default provider
        for the model this turn sends. A selection with its own provider, or a confirmed lock, never calls it:
        the default's cooldown must not block those turns, nor its fallback serve them (#159980)."""
        from gateway.run import _resolve_gateway_model
        locked = selection["confirmed_runtime_lock"]
        override = None if locked else self._session_model_override_for(
            selection["gateway_session_key"] or selection["session_id"])
        route = selection["route"]
        if override:
            target, provider = override.get("model"), override.get("provider")
        elif selection["session_model"] and not locked:
            target, provider = selection["session_model"], None
        else:
            target = selection["requested_model"] if route is None else route.get("model")
            provider = selection["requested_provider"] or (route or {}).get("provider")
        if locked or _clean(provider):
            runtime_kwargs: dict[str, Any] = {}
            return runtime_kwargs, self._select_agent_runtime(runtime_kwargs, _resolve_gateway_model(), **selection)
        model, runtime_kwargs, fell_back = resolve_default(_clean(target))
        if fell_back:  # the entry's provider serves the entry's model, not the selected one (#112600)
            return runtime_kwargs, (model, override, _clean(selection["requested_model"]), None)
        return runtime_kwargs, self._select_agent_runtime(runtime_kwargs, model, **selection)
