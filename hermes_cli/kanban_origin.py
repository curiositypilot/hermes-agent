"""Origin of a Kanban card: the session it was created from, shared by both create paths.

The ``kanban_create`` tool and ``hermes kanban create`` run from a chat's terminal resolve the
calling session the same way: :func:`resolve_notify_target` (the notify-subscription target),
:func:`persisted_session_id` (provenance stamped on the card). :func:`cli_origin` adds the
origin-push subscription (``delivery_mode='origin'``) the gateway notifier turns into one
status wake per batch instead of a passive ping per card.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Cards created from one chat without a message id fall into the same batch when they share
# this UTC bucket (``<session_key>:<bucket>``).
ORIGIN_BATCH_BUCKET_SECONDS = 600


def live_tui_session_key(session_key: str, profile: Optional[str]) -> str:
    """Re-resolve a TUI session key at subscribe time: the inherited ``HERMES_SESSION_KEY``
    can name a session already superseded by a compaction fork, and a subscription bound to
    the dead key silently drops every later completion notification (#110068). Maps the key
    to its continuation tip via the session store's lineage walk. Best-effort, fail-open:
    any error (or an unresolvable key) returns *session_key* unchanged."""
    db_path = None
    if profile and profile != "default":
        try:
            from pathlib import Path
            from hermes_cli.profiles import get_profile_dir, profile_exists
            if profile_exists(profile):
                db_path = Path(get_profile_dir(profile)) / "state.db"
        except (OSError, ValueError):
            logger.debug("kanban origin: profile %s store lookup failed", profile, exc_info=True)
            db_path = None
    try:
        from hermes_state_registry import acquire, release_or_close
        db = acquire(db_path)
        try:
            return db.resolve_resume_session_id(session_key) or session_key
        finally:
            release_or_close(db)
    except (sqlite3.Error, OSError, RuntimeError):
        logger.debug("kanban origin: session lineage lookup failed; keeping %s", session_key, exc_info=True)
        return session_key


def persisted_session_id(session_id: Optional[str]) -> Optional[str]:
    """Return a session id only when it is present in this profile's state.db."""
    if not session_id:
        return None
    try:
        from hermes_state import SessionDB
        from hermes_constants import get_hermes_home

        state = SessionDB(db_path=get_hermes_home() / "state.db", read_only=True)
    except (sqlite3.Error, OSError):  # state.db may not exist for a CLI/dashboard invocation
        logger.debug("Could not open state.db to verify Kanban provenance", exc_info=True)
        return None
    try:
        return session_id if state.get_session(session_id) else None
    finally:
        state.close()


def resolve_notify_target() -> Optional[dict[str, Any]]:
    """``kanban_db.add_notify_sub`` kwargs for the calling session, or None (CLI/cron/tests).
    Gateway sessions: ``HERMES_SESSION_PLATFORM``/``CHAT_ID`` ContextVars. TUI/desktop:
    those are cleared but the subprocess inherits ``HERMES_SESSION_KEY`` -> ``platform="tui"``
    for the TUI poller. ``HERMES_SESSION_ID`` is deliberately NOT a fallback: it is set for
    every CLI/ACP invocation and would auto-subscribe every CLI run."""
    from gateway.session_context import get_session_env as env
    platform, chat_id = env("HERMES_SESSION_PLATFORM", ""), env("HERMES_SESSION_CHAT_ID", "")
    if not platform or not chat_id:
        session_key = env("HERMES_SESSION_KEY", "") or os.environ.get("HERMES_SESSION_KEY", "")
        if not session_key:
            return None
        platform, chat_id = "tui", session_key
    chat_type = env("HERMES_SESSION_CHAT_TYPE", "") or None
    thread_id = env("HERMES_SESSION_THREAD_ID", "") or None
    message_id = env("HERMES_SESSION_MESSAGE_ID", "") or ""
    notifier_profile = env("HERMES_SESSION_PROFILE", "")
    if not notifier_profile:
        from hermes_cli.profiles import current_profile_name
        notifier_profile = current_profile_name("default")
    if platform == "tui":
        # The inherited key can be stale after a compaction fork (#110068): bind the
        # subscription to the live continuation tip, not the key the process started with.
        chat_id = live_tui_session_key(chat_id, notifier_profile)
    delivery_metadata: dict[str, Any] = {
        k: v for k, v in (
            ("thread_id", thread_id), ("chat_type", chat_type),
            ("scope_id", env("HERMES_SESSION_SCOPE_ID", "")),
            ("parent_chat_id", env("HERMES_SESSION_PARENT_CHAT_ID", "")),
        ) if v}
    if (platform.lower() == "telegram" and thread_id
            and (chat_type or "").lower() in {"dm", "direct", "private"}):
        delivery_metadata["telegram_dm_topic_reply_fallback"] = True
        if str(thread_id) not in {"", "1"}:
            delivery_metadata["direct_messages_topic_id"] = str(thread_id)
        if message_id:
            delivery_metadata["telegram_reply_to_message_id"] = str(message_id)
    return dict(
        platform=platform, chat_id=chat_id, chat_type=chat_type, thread_id=thread_id,
        user_id=env("HERMES_SESSION_USER_ID", "") or None,
        user_id_alt=env("HERMES_SESSION_USER_ID_ALT", "") or None,
        notifier_profile=notifier_profile,
        delivery_mode="notify+wake" if platform != "tui" else None,
        delivery_metadata=delivery_metadata or None)


def _origin_push_enabled() -> bool:
    from hermes_cli.config import cfg_get, load_config
    return bool(cfg_get(load_config(), "kanban", "origin_push", "enabled", default=True))


def _origin_batch(chat_id: str, now: Optional[float] = None) -> str:
    """The inbound message id (one chat turn = one batch), else ``<session_key>:<UTC bucket>``."""
    from gateway.session_context import get_session_env as env
    message_id = env("HERMES_SESSION_MESSAGE_ID", "")
    if message_id:
        return message_id
    bucket = int(now if now is not None else time.time()) // ORIGIN_BATCH_BUCKET_SECONDS * ORIGIN_BATCH_BUCKET_SECONDS
    stamp = time.strftime("%Y%m%dT%H%MZ", time.gmtime(bucket))
    return f"{env('HERMES_SESSION_KEY', '') or chat_id}:{stamp}"


def cli_origin() -> Optional[dict[str, Any]]:
    """Origin of ``hermes kanban create`` run inside a gateway chat turn (terminal or
    execute_code child, which inherit the turn's ``HERMES_SESSION_*``), else None.

    None for a plain CLI/TUI run (no gateway chat), cron runs, and anything inside a
    dispatched Kanban worker tree (``HERMES_KANBAN_TASK``): a worker's cards inherit
    ``origin_fail`` from their parent instead. Returns ``{"session_id", "sub"}``; ``sub``
    is ``add_notify_sub`` kwargs with ``delivery_mode='origin'``.
    """
    from gateway.session_context import get_session_env as env
    if os.environ.get("HERMES_KANBAN_TASK") or env("HERMES_CRON_SESSION", "") == "1":
        return None
    if not env("HERMES_SESSION_PLATFORM", "") or not env("HERMES_SESSION_CHAT_ID", ""):
        return None
    if not _origin_push_enabled():
        return None
    target = resolve_notify_target()
    if target is None or target["platform"] == "tui":
        return None
    target["delivery_mode"] = "origin"
    target["delivery_metadata"] = {**(target["delivery_metadata"] or {}),
                                   "origin_batch": _origin_batch(target["chat_id"])}
    return {"session_id": persisted_session_id(env("HERMES_SESSION_ID", "")), "sub": target}


def subscribe_origin(conn: Any, task_id: str, origin: dict[str, Any]) -> bool:
    """Write the origin-push subscription for a freshly created card. Failures are logged and
    swallowed: bookkeeping must never fail the create."""
    try:
        from hermes_cli import kanban_db_notify as _kbn
        _kbn.add_notify_sub(conn, task_id=task_id, **origin["sub"])
        return True
    except (sqlite3.Error, ValueError):  # a bad sub must not undo the created card
        logger.warning("kanban create: origin subscription for %s failed", task_id, exc_info=True)
        return False
