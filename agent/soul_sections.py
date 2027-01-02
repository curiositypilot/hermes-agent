"""SOUL.md sections meant only for a conversation with a person.

Lines between ``<!-- chat-only -->`` and ``<!-- /chat-only -->`` (each marker alone on its line) are left
out of a dispatcher-owned Kanban worker's prompt: it reports to the board and nobody reads its replies.
Every other session keeps them. The marker lines never reach a prompt, so marking up a SOUL.md does not
change what a chat session sends.
"""

import logging
import re

from agent.delegation_context import owned_kanban_task

logger = logging.getLogger(__name__)

_MARKER_LINE = re.compile(r"^[ \t]*<!-- (/?)chat-only -->[ \t\r]*(?:\n|\Z)", re.MULTILINE)


def resolve_chat_only_sections(text: str) -> str:
    """*text* as this session should see it: marker lines removed, and for a Kanban worker the marked
    sections too. Ownership of the task is fixed for the process, so a prompt rebuilt mid-session
    (compaction) gets the same bytes.

    Markers that do not pair up keep every section and log a warning: a forgotten end marker must not
    silently cut the rest of the identity."""
    pieces = _MARKER_LINE.split(text)  # [text, slash, text, slash, text, ...]
    chunks, slashes = pieces[::2], pieces[1::2]
    paired = slashes == ["", "/"] * (len(slashes) // 2)
    if not paired:
        logger.warning("SOUL.md has a chat-only marker without its partner; keeping every section. Each "
                       "'<!-- chat-only -->' line needs a '<!-- /chat-only -->' line after it.")
    if not paired or not owned_kanban_task():
        return "".join(chunks)
    kept = chunks[0]
    for chunk in chunks[2::2]:
        # The blank lines around a dropped section collapse into one paragraph break.
        kept += chunk.lstrip("\n") if kept.endswith("\n\n") else chunk
    return kept
