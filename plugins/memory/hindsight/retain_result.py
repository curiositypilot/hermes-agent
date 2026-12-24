"""hindsight_retain reply: read back what the bank kept from the retained text (intake t_38aac1f9).

The tool used to answer "Memory stored successfully." whatever extraction kept. The bank drops
progress state and plain accounts of agent work by design (mission + agent-note final cuts), so a
"0.7.8 passed QA and was sent" note extracted 0 facts while the caller believed the correction
landed. The retain runs synchronously, so the facts exist when it returns: one read of the
document's facts turns the reply into what was actually kept.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from .invalidate import _bank_errors

logger = logging.getLogger(__name__)

STORED = "Memory stored successfully."
NOT_STORED = (
    "Memory NOT stored: Hindsight extracted no fact from this text. The bank drops progress and "
    "task status (passed QA, sent, done, pending) and plain accounts of what an agent did; put "
    "those on the Kanban card (its summary, or a comment on a parked card). A decision keeps MB's "
    "words and its reason; a lesson names its cause."
)
_NOTHING_REPLACED = "Nothing replaced it."
_LISTED_MAX = 5
_TEXT_MAX = 160


def _cut(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _TEXT_MAX else text[:_TEXT_MAX - 1] + "…"


def retained_facts_note(provider, bank_id: str, doc_id: str) -> str | None:
    """Reply head for document *doc_id*: NOT_STORED on 0 facts, else STORED plus the kept facts.
    None when the server or loop is unreachable or answers an unexpected shape (the caller falls
    back to STORED: the retain itself succeeded, so an error reply would invite a duplicate retry).
    Any other error is a bug and propagates."""
    try:
        resp = provider._run_hindsight_operation(
            lambda c: c.memory.list_memories(bank_id, document_id=doc_id, limit=_LISTED_MAX))
    except (*_bank_errors(), RuntimeError) as exc:  # RuntimeError: _run_sync's loop is unavailable
        logger.debug("Tool hindsight_retain: reading back document %s failed: %s", doc_id, exc, exc_info=True)
        return None
    total, items = getattr(resp, "total", None), getattr(resp, "items", None)
    if not isinstance(total, int) or isinstance(total, bool) or total < 0 or not isinstance(items, list):
        logger.debug("Tool hindsight_retain: unexpected list_memories reply %.200r", resp)
        return None
    texts = [str(getattr(item, "text", "")) for item in items[:_LISTED_MAX]]
    if total == 0:
        return NOT_STORED
    listed = " ".join(f"{n}) {_cut(text)}" for n, text in enumerate(texts, 1))
    return f"{STORED} Kept {total} fact{'' if total == 1 else 's'}: {listed}"


def retain_and_report(provider, item: dict, superseded: list[str], notes: list[str]) -> str:
    """Retain *item* as a fresh document and answer with what extraction kept. An async reply
    (facts not there yet) keeps the bare STORED head."""
    bank_id, doc_id = provider._bank_id, str(uuid.uuid4())
    resp: Any = provider._retain_batch(item, bank_id=bank_id, document_id=doc_id)
    pending = getattr(resp, "var_async", False) is True
    head = None if pending else provider._retained_facts_note(bank_id, doc_id)
    logger.debug("Tool hindsight_retain: bank=%s, doc=%s, content_len=%d, async=%s, head=%.60r",
                 bank_id, doc_id, len(str(item.get("content", ""))), pending, head)
    if head == NOT_STORED and superseded:
        # supersede() already invalidated the stale fact; that stays, but nothing took its place.
        superseded = [*superseded, _NOTHING_REPLACED]
    return " ".join([head or STORED, *superseded, *notes])
