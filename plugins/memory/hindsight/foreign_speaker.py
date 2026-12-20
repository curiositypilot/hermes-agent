"""Opt-in stop when a nameless chat matches a foreign-speaker pattern.

Desktop sessions carry no gateway user_name, so the bank reads every speaker as
MB. A profile that sets ``auto_retain_foreign_speaker_patterns`` latches the
session on the first match: that turn and every later turn are not auto-retained.
A known user_name is exempt — the gateway already named the speaker. Quotes,
code fences and ``>`` lines are stripped before matching so a quoted book line
does not latch the person who pasted it.

``stop_and_delete`` also removes the session document, but only after retains
already queued have landed. Deleting first lets the in-flight retain recreate it.
Turns buffered but not yet sent are dropped, not retained.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__.rpartition(".")[0])

_ACTIONS = frozenset({"stop", "stop_and_delete"})
# Fences first, then blockquote lines, then quote spans: a ``>`` inside a fence
# is code, not a quotation. Unclosed spans are left alone so a stray quote mark
# cannot hide the rest of the message.
_FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_BLOCKQUOTE_LINE_RE = re.compile(r"^>.*$", re.MULTILINE)
_QUOTE_SPAN_RES = (
    re.compile("\u00ab[^\u00bb]*\u00bb"),  # «…»
    re.compile("\u201c[^\u201d]*\u201d"),  # “…”
    re.compile('"[^"]*"'),
)


def schema_fields() -> list[dict[str, Any]]:
    """Config-wizard entries. Empty patterns means the guard is off."""
    return [
        {
            "key": "auto_retain_foreign_speaker_patterns",
            "description": (
                "Regexes (list) matched against user text when the session has "
                "no gateway user_name. The first match stops auto-retain for the "
                "rest of that session. Empty (default) does nothing. Invalid "
                "regexes are dropped. Quotes, code fences and > lines are "
                "stripped before matching."
            ),
            "default": [],
        },
        {
            "key": "auto_retain_foreign_speaker_action",
            "description": (
                "What a foreign-speaker match does. stop: skip auto-retain for "
                "the rest of the session. stop_and_delete: also delete the "
                "session document after retains already queued have landed."
            ),
            "default": "stop",
            "choices": ["stop", "stop_and_delete"],
        },
    ]


def apply_config(provider: Any, cfg: dict) -> None:
    """Compile patterns once per config load and clear any latch from a prior session."""
    provider._foreign_speaker_patterns = compile_patterns(
        cfg.get("auto_retain_foreign_speaker_patterns")
    )
    provider._foreign_speaker_action = normalize_action(
        cfg.get("auto_retain_foreign_speaker_action")
    )
    clear_latch(provider)


def clear_latch(provider: Any) -> None:
    provider._foreign_speaker_latched = False


def normalize_action(value: Any) -> str:
    if value is None or value == "":
        return "stop"
    action = str(value).strip().lower()
    if action in _ACTIONS:
        return action
    logger.warning(
        "Hindsight auto_retain_foreign_speaker_action %r is not stop or "
        "stop_and_delete; using stop",
        value,
    )
    return "stop"


def compile_patterns(value: Any) -> tuple[tuple[int, re.Pattern[str]], ...]:
    """(config-list index, compiled regex). A bad regex is dropped, never raised."""
    compiled: list[tuple[int, re.Pattern[str]]] = []
    for index, raw in enumerate(_pattern_items(value)):
        if not raw.strip():
            logger.warning(
                "Hindsight auto_retain_foreign_speaker_patterns[%s] is blank; dropped",
                index,
            )
            continue
        try:
            compiled.append((index, re.compile(raw, re.IGNORECASE)))
        except re.error as exc:
            logger.warning(
                "Hindsight auto_retain_foreign_speaker_patterns[%s] is not a "
                "valid regex (%s); dropped",
                index,
                exc,
            )
    return tuple(compiled)


def strip_quoted(text: str) -> str:
    """Text with quoted spans removed, for matching only — the stored turn stays whole."""
    stripped = _FENCE_RE.sub(" ", text)
    stripped = _BLOCKQUOTE_LINE_RE.sub(" ", stripped)
    for pattern in _QUOTE_SPAN_RES:
        stripped = pattern.sub(" ", stripped)
    return stripped


def blocks_turn(provider: Any, user_content: str) -> bool:
    """True when this turn must not be auto-retained. Logs the skip itself."""
    patterns = getattr(provider, "_foreign_speaker_patterns", ())
    if not patterns:
        return False
    if getattr(provider, "_foreign_speaker_latched", False):
        logger.debug("sync_turn: skipped (foreign speaker)")
        return True
    if str(getattr(provider, "_user_name", "") or "").strip():
        return False
    index = _first_match(patterns, user_content)
    if index is None:
        return False
    provider._foreign_speaker_latched = True
    # Session id and pattern index only: the user text must not land in the log.
    logger.warning(
        "Hindsight auto-retain stopped: session %s matched foreign-speaker pattern %s",
        provider._session_id,
        index,
    )
    logger.debug("sync_turn: skipped (foreign speaker)")
    if provider._foreign_speaker_action == "stop_and_delete":
        _enqueue_delete(provider)
    return True


def _pattern_items(value: Any) -> list[str]:
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                return [text]
            value = parsed if isinstance(parsed, list) else text
        if isinstance(value, str):
            return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    logger.warning(
        "Hindsight auto_retain_foreign_speaker_patterns must be a list of "
        "regexes; ignoring %s",
        type(value).__name__,
    )
    return []


def _first_match(
    patterns: tuple[tuple[int, re.Pattern[str]], ...], text: str
) -> int | None:
    stripped = strip_quoted(text)
    for index, pattern in patterns:
        if pattern.search(stripped):
            return index
    return None


def _enqueue_delete(provider: Any) -> None:
    """One writer job: wait for retains already queued, then DELETE the document.

    The job is itself an unfinished queue task, so the wait passes exclude_self.
    Calling ``_wait_for_retains_drained`` without that burns the timeout waiting
    on itself and the in-flight retain can recreate the document after a delete.
    A failing job is logged by the writer loop.
    """
    if provider._shutting_down.is_set():
        return
    _drop_unsent(provider)
    document_id, _update_mode = provider._resolve_retain_target(provider._document_id)
    bank_id = provider._bank_id
    timeout = _delete_wait_timeout(provider)

    def _job() -> None:
        if not provider._wait_for_retains_drained(timeout, exclude_self=True):
            logger.warning(
                "Hindsight foreign-speaker delete for document %s waited "
                "and the retain did not finish; deleting anyway",
                document_id,
            )
        _delete_document(provider, bank_id, document_id)

    provider._enqueue_retain(_job)


def _drop_unsent(provider: Any) -> None:
    """Forget buffered turns: the delete removes the document they would land in.

    Retaining them first pays for extraction on content deleted a moment later,
    and on a server without ``update_mode=append`` the buffer keeps every turn,
    so a later session-switch flush would recreate the deleted document.
    """
    provider._session_turns.clear()
    provider._last_retained_turn_count = 0


def _delete_wait_timeout(provider: Any) -> float:
    # <= 0 means "wait forever" on the drain helper. This wait must be bounded.
    raw = getattr(provider, "_prefetch_retain_drain_timeout", 10.0)
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return 10.0
    return timeout if timeout > 0 else 10.0


def _delete_document(provider: Any, bank_id: str, document_id: str) -> None:
    """DELETE /v1/default/banks/{bank}/documents/{document_id}. 404 is success."""
    from .invalidate import _bank_errors

    try:
        # SDK method serializes to that DELETE.
        provider._run_hindsight_operation(
            lambda client: client.documents.delete_document(bank_id, document_id)
        )
    except _bank_errors() as exc:
        if getattr(exc, "status", None) == 404:
            logger.debug(
                "Hindsight foreign-speaker delete: document %s already gone",
                document_id,
            )
            return
        logger.warning(
            "Hindsight foreign-speaker delete failed for document %s: %s",
            document_id,
            type(exc).__name__,
            exc_info=True,
        )
