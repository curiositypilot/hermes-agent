"""API server: which provider login one turn needs, decided from its selection before any credential is read."""
from contextlib import suppress
import logging
from typing import Any, Optional

logger = logging.getLogger("gateway.platforms.api_server")


def _clean(value: Any) -> Optional[str]:
    return (value.strip() or None) if isinstance(value, str) else None


def _default_provider_names() -> set[str]:
    """Every name a session row can hold for config's default provider. A row stores the resolved name, so
    ``auto``, an unset provider, an alias and ``custom`` plus a URL are resolved here (no login)."""
    from hermes_cli.auth import AuthError, resolve_provider
    from hermes_cli.runtime_provider import _get_model_config, resolve_requested_provider
    from hermes_cli.runtime_provider_custom import find_custom_provider_identity, has_named_custom_provider
    requested = resolve_requested_provider()
    names = {requested}
    if not has_named_custom_provider(requested):  # an entry's own name wins over a built-in alias
        with suppress(AuthError):  # nothing resolves: only the configured name is the default
            names.add(resolve_provider(requested))
    if "custom" in names:
        names.add((find_custom_provider_identity(_get_model_config().get("base_url") or "") or "custom").lower())
    return names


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

    def _stored_session_provider(self, session_id: Optional[str], model: Optional[str]) -> Optional[str]:
        """The provider that ran the session's stored ``model``, when it is not config's default one. None (the
        default provider serves the turn) for a row now on another model, a removed entry that no other one
        replaces, a Bot Chat (it follows its profile's current provider) and any failed read."""
        if not session_id or not model:
            return None
        try:
            from gateway.session_local_migration import bot_chat_row
            from hermes_cli.runtime_provider import canonical_custom_identity
            from hermes_cli.runtime_provider_custom import is_routable_provider
            db = self._ensure_session_db()
            row = db.get_session(session_id) if db is not None else None
            if not row or row.get("model") != model or bot_chat_row(row):
                return None
            stored = db.session_gateway_runtime(row)
            provider = _clean(stored.get("provider"))
            if provider and not is_routable_provider(provider):
                # Renamed or removed entry: the one now serving its endpoint, else its model.
                provider = canonical_custom_identity(base_url=_clean(stored.get("base_url")), model=model)
            return None if not provider or provider.lower() in _default_provider_names() else provider
        except Exception:
            logger.debug("stored session provider read failed for %s", session_id, exc_info=True)
            return None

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
            target = selection["session_model"]
            provider = self._stored_session_provider(selection["session_id"], _clean(target))
            if provider:
                # Resolved as this turn's own pick: a login that fails must fail the turn, never send
                # the stored model to the default provider.
                selection.update(requested_model=target, requested_provider=provider, route=None, session_model=None)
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
