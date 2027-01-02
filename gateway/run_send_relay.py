"""Control-socket verb: deliver another local process's Matrix send through the live adapter."""

import asyncio
from pathlib import Path

#: Below the relay client's 60 s socket timeout, so the caller reads this answer, not a dead socket.
_SEND_WAIT_S = 55


def _valid_payload(home, chat, message, media, thread, force_document) -> bool:
    return (isinstance(home, str) and isinstance(chat, str) and bool(chat.strip())
            and isinstance(message, str) and isinstance(media, list)
            and all(isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str)
                    and bool(item[0]) and isinstance(item[1], bool) for item in media)
            and (thread is None or isinstance(thread, str))
            and isinstance(force_document, bool) and bool(message.strip() or media))


def matrix_send_verb(runner):
    """Socket permissions provide local-user authorization; the profile home must be served here."""
    def handler(params: dict) -> dict:
        from gateway.config import Platform
        from gateway.matrix_send_relay import _OUTCOME_UNKNOWN
        from gateway.run import _profile_runtime_scope
        from gateway.outbound.senders import _matrix_send_core

        home, chat, message = params.get("home"), params.get("chat_id"), params.get("message")
        media, thread = params.get("media_files", []), params.get("thread_id")
        force_document = params.get("force_document", False)
        if not isinstance(home, str) or not _valid_payload(home, chat, message, media, thread, force_document):
            return {"error": "Invalid Matrix relay payload"}
        requested = Path(home)
        profile = runner._served_profile_for_home(requested)
        if profile is None:
            return {"error": "Profile home is not served by this gateway"}
        with _profile_runtime_scope(requested):
            adapter = runner._authorization_adapter(Platform.MATRIX, profile)
            if adapter is None:
                return {"error": "Gateway Matrix adapter is not connected"}
            target_allowed = getattr(runner, "_shared_bot_target_allowed", None)
            if target_allowed is not None and not target_allowed(Platform.MATRIX, profile, chat, thread):
                return {"error": "Target is not routed to this shared-bot profile"}
            metadata = {"thread_id": thread} if thread else None
            future = asyncio.run_coroutine_threadsafe(
                _matrix_send_core(adapter, chat, message, media, metadata, force_document=force_document),
                runner._gateway_loop)
            try:
                return future.result(timeout=_SEND_WAIT_S)
            except TimeoutError:
                return {"error": _OUTCOME_UNKNOWN}
    return handler
