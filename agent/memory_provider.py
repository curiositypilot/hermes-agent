"""Abstract base class for pluggable memory providers.

Plugins ship in ``plugins/memory/<name>/``, activated via ``memory.provider`` (ONE external
provider at a time). Lifecycle, driven by MemoryManager: initialize -> system_prompt_block /
prefetch / sync_turn per turn -> tool dispatch -> shutdown, plus optional ``on_*`` hooks.
"""

from __future__ import annotations

import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol

from hermes_scope import carry as ctx_bound
from session_rules.turns import extract_user_instruction_from_skill_message, is_runtime_user_text

logger = logging.getLogger(__name__)


def spawn_context_thread(target: Callable[..., Any], *, name: str, daemon: bool = True,
                         args: tuple = (), kwargs: Optional[dict[str, Any]] = None) -> threading.Thread:
    """Unstarted thread running *target* under the spawner's contextvars (see :func:`ctx_bound`).
    Every memory-provider background job (prefetch, sync, writer loops) must go through this."""
    return threading.Thread(target=ctx_bound(target), args=args, kwargs=kwargs, name=name, daemon=daemon)

# v1 = best-effort on_pre_compress() with the raw message list; v2 = opt-in fail-closed
# checkpoint (normalized evidence handoff + strict-mode failure propagation).
PRE_COMPRESS_CHECKPOINT_API_VERSION = 2

# Default glyph for recall indicators; providers may use their own brand mark.
INDICATOR_GLYPH = "🧠"

# ``memory.provider`` values that mean "the built-in store, no external plugin". The built-in
# store is core: doctor, migration and dependency refresh must never look these up as plugins.
CORE_MEMORY_PROVIDER_SENTINELS = frozenset({"", "default", "builtin", "built-in", "none"})


def is_core_memory_provider(name: Optional[str]) -> bool:
    """True when ``memory.provider`` selects the built-in store rather than an external plugin."""
    return str(name or "").strip().lower() in CORE_MEMORY_PROVIDER_SENTINELS


@dataclass(frozen=True)
class RecallStatus:
    """What the last prefetch injected, for the deterministic recall indicator
    (``MemoryManager.describe_recall``). ``count == 0`` means content without a
    discrete count (e.g. a synthesized reflect answer) and renders generically."""

    provider_label: str
    count: int
    glyph: str = INDICATOR_GLYPH


class RecallOutcome(str, Enum):
    """Why one provider's prefetch injected what it did this turn (``MemoryManager.recall_outcomes``).

    Content-free by design: a code, never the query, the recalled text or a count of what a provider
    held back, so it can be logged and shown without leaking what was (not) remembered."""

    RECALLED = "recalled"
    NO_MATCH = "no_match"            # the provider answered with nothing
    TRUNCATED = "truncated"          # recalled, but cut to the prefetch size cap
    TIMED_OUT = "timed_out"          # still running after the prefetch timeout; nothing injected
    SKIPPED_STUCK = "skipped_stuck"  # an earlier call is still stuck, so this turn did not ask
    FAILED = "failed"                # the provider raised
    REFUSED = "refused"              # the caller is not the profile the provider is bound to
    SKIPPED = "skipped"              # the prompt had no semantic signal ("thanks"), so no provider was asked


# Prompts with no semantic signal; single source of truth for the core prefetch gate and
# provider-side classifiers. Anchored and followed only by whitespace/punctuation, so
# "k8s"/"yolo"/"note" do NOT match while "hi!"/"thanks :)"/"done???" do.
TRIVIAL_PROMPT_RE = re.compile(
    r'^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|'
    r'hi|hey|hello|yo|sup|'
    r'continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)'
    r'[\s!?.:;,"' + "'" + r'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$',
    re.IGNORECASE,
)


def is_trivial_prompt(text: Optional[str]) -> bool:
    """True for empty input, slash commands and bare greetings/acknowledgements (skipping
    recall saves a round-trip and keeps stale context from derailing one-word replies)."""
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("/"):
        return True
    return bool(TRIVIAL_PROMPT_RE.match(stripped))


# Fork: below this a prompt carries too little topic for semantic recall: "card", "good", "1" pulled
# 20-40 off-topic memories each. Reply turns carry their quote in the query, so they stay above it.
LOW_SIGNAL_MAX_WORDS = 2
LOW_SIGNAL_MAX_CHARS = 24
_WORD_RE = re.compile(r"\w+", re.UNICODE)
# Scripts written without spaces: word counting says nothing about their signal.
_UNSPACED_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0e00-\u0e7f]")


def is_low_signal_prompt(text: Optional[str]) -> bool:
    """True for a short prompt (both caps above) that ``is_trivial_prompt`` does not already cover.
    Auto-recall skips it; explicit recall tools still work."""
    stripped = (text or "").strip()
    if not stripped or is_trivial_prompt(stripped):
        return False
    if len(stripped) > LOW_SIGNAL_MAX_CHARS or _UNSPACED_SCRIPT_RE.search(stripped):
        return False
    return len(_WORD_RE.findall(stripped)) <= LOW_SIGNAL_MAX_WORDS


# Fork: turns the runtime injected (process completion, delegation results), not typed by a person.
SYNTHETIC_PROMPT_RE = re.compile(
    r"^\s*(?:\[IMPORTANT: Background process |\[IMPORTANT: Shell hook wake\.|"
    r"\[ASYNC (?:DELEGATION )?(?:BATCH )?COMPLETE\b|"
    r"A background fan-out of \d+ subagent\(s\) you dispatched earlier has finished\.|"
    r"A background subagent you dispatched earlier has finished\.)",
    re.IGNORECASE,
)


def is_synthetic_prompt(text: Optional[str]) -> bool:
    """Recall keyed on a runtime notice returns nothing useful, and its external round-trip can leave
    a stuck prefetch thread that skips the next human turn."""
    return bool(text) and bool(SYNTHETIC_PROMPT_RE.match(text))


# Fork: delegation notices ``is_runtime_user_text`` leaves out (it covers process notices and hook wakes).
_DELEGATION_NOTICE_RE = re.compile(
    r"\s*(?:\[ASYNC DELEGATION\b|A background (?:fan-out of \d+ subagent\(s\)|subagent) you dispatched earlier has finished\.)",
    re.IGNORECASE,
)


def is_synthetic_prompt(text: Optional[str]) -> bool:
    """Fork: True for a turn the runtime injected. Recall keyed on a notice finds nothing useful, and its
    round-trip can leave a stuck prefetch that skips the next human turn."""
    return bool(text) and (is_runtime_user_text(text) or _DELEGATION_NOTICE_RE.match(text) is not None)


# Fork: the gateway's reply pointer (``gateway.inbound_reply_context.reply_pointer``), group 1 = the quote.
REPLY_ENVELOPE_RE = re.compile(
    r'\A(?:\[Triggering message id: [^\n]*\]\n\n)?'
    r'\[Replying to(?: your previous message| an earlier scheduled cron delivery \([^)\n]*\))?: "(.*?)"\]\n\n',
    re.DOTALL,
)

# Fork: the footer an expanded @file:/@url: reference adds after the typed message.
_CONTEXT_FOOTER_RE = re.compile(r"(?:\A|\n+)--- (?:Context Warnings|Attached Context) ---\n")


def user_text_for_memory(content: Any) -> Optional[str]:
    """Fork: what providers see of a user turn: skill scaffolding reduced to the typed text, and no expanded
    @-reference bodies (documents, not conversation; the typed @ tokens stay). None when nothing typed is left."""
    # The gateway puts the reply pointer ahead of an auto-loaded skill, which hides the scaffold from the parser.
    envelope = REPLY_ENVELOPE_RE.match(content) if isinstance(content, str) else None
    pointer = envelope.group() if envelope else ""
    typed = extract_user_instruction_from_skill_message(content[len(pointer):] if pointer else content)
    text = f"{pointer}{typed}" if pointer and typed else typed or pointer.rstrip()
    if not text or (footer := _CONTEXT_FOOTER_RE.search(text)) is None:
        return text or None
    return text[:footer.start()].rstrip() or None


@dataclass(frozen=True, slots=True)
class MemoryMessage:
    """One user or assistant message from the session."""

    role: str
    text: str


class MemoryStore(Protocol):
    """Read-only history of the session a memory provider is bound to."""

    def recent(self, limit: int = 20) -> tuple[MemoryMessage, ...]:
        """Read recent user and assistant text from the current session, oldest first."""
        ...


@dataclass(frozen=True, slots=True)
class SessionMemory:
    """The owner supplies a reader, not a database handle or a path."""

    read: Callable[[int], tuple[tuple[str, str], ...] | None]

    def recent(self, limit: int = 20) -> tuple[MemoryMessage, ...]:
        return tuple(MemoryMessage(role, text) for role, text in (self.read(limit) or ()))


class CommittedScopeVersions:
    """Scopes with committed memory changes a consolidating provider has not examined yet.

    ``note(target, metadata["scope_version"])`` from ``on_memory_write``; repeated notes for a
    scope keep one pending version. Before a review take ``pending()``, and after it succeeds
    pass that snapshot to ``mark_examined``: a scope that received a newer version meanwhile
    stays pending for the next review.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, str] = {}

    def note(self, scope: str, version: str) -> None:
        with self._lock:
            self._latest[scope] = version

    def pending(self) -> dict[str, str]:
        with self._lock:
            return dict(self._latest)

    def mark_examined(self, examined: dict[str, str]) -> None:
        with self._lock:
            for scope, version in examined.items():
                if self._latest.get(scope) == version:
                    del self._latest[scope]


class MemoryProvider(ABC):
    """Abstract base class for memory providers.

    Multiplexing contract (#140058). One gateway process can serve several profiles, and each agent's
    ``MemoryManager`` owns its own provider instance, initialized for one profile. A provider must:

    - hand every load a NEW instance (``register(ctx)`` / the loader constructs one per agent). The
      manager refuses an instance another profile's manager already bound, rather than rebinding it;
    - bind every store, path, client, bank or tenant from ``initialize()``'s ``hermes_home`` (and
      scoped secrets read during ``initialize``) and keep that binding on the instance;
    - keep no profile-specific mutable state at module or class level, and never "rebind" a shared
      binding per call: two profiles' calls interleave on different threads.

    The manager runs tool calls and lifecycle hooks only from the profile the instance was initialized
    for (refusing callers that name another profile, or none on a multiplexed process), runs its
    background hooks under that profile's ``HERMES_HOME``, and passes ``hermes_home`` /
    ``agent_identity`` / ``caller_gsk`` to ``handle_tool_call`` when it accepts ``**kwargs``. Those
    keywords name the same profile the instance is bound to; they are not a reason to rebind. Core
    cannot see inside a provider: one that keeps a process-wide binding still breaks this contract.
    """

    # Providers that durably checkpoint every successful on_pre_compress() set this to
    # PRE_COMPRESS_CHECKPOINT_API_VERSION; 1 = best-effort legacy.
    pre_compress_checkpoint_api_version = 1

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g. 'builtin', 'honcho', 'hindsight')."""

    # -- Core lifecycle (implement these) ------------------------------------

    @abstractmethod
    def is_available(self) -> bool:
        """Configured, credentialed and ready? Gates activation; check config/deps only, no network."""

    @abstractmethod
    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize once at agent startup (connections, resources, threads).

        kwargs always include ``hermes_home`` (profile-scoped storage; never hardcode
        ``~/.hermes``) and ``platform``; may include ``agent_context`` ("primary" |
        "subagent" | "cron" | "flush" — skip writes for non-primary contexts),
        ``agent_identity``, ``agent_workspace``, ``parent_session_id``, ``user_id``, ``user_id_alt``.
        Agent builds also pass ``resumed`` (bool: an earlier turn of this session id ran) and
        ``message_count`` (int: messages already stored for it, which on TUI/Desktop can include the
        prompt being submitted). A new session id (subagent, cron run, fresh chat) or no session
        store gives ``False`` and a count of 0 or 1; a ``/branch`` child seeded with copied history
        reports the copy. Read both with ``kwargs.get``: older Hermes omits them. A mid-process
        ``/resume`` rebinds through :meth:`on_session_switch` instead. kwargs may also include
        ``notice_callback`` — call it once with an ``AgentNotice`` (``agent.credits_tracker.AgentNotice``)
        when the provider pauses or degrades for the session (out of credits, rejected credential).
        Every ``AIAgent`` build passes it (a direct ``MemoryManager.initialize_all()`` call may not —
        read with ``kwargs.get`` and guard for ``None``); it resolves against the active driver's notice
        sink per call. Emissions are not buffered: a notice fired while no sink is attached is dropped,
        so on gateway surfaces (the sink is wired per turn, after the build) an emit during
        ``initialize()`` itself does not reach the user — mid-session degradations after the wiring do.
        """

    def bind_store(self, store: MemoryStore) -> None:
        """Receive the session reader before initialization. It follows session changes and expires at shutdown."""

    def unavailable_reason(self) -> str:
        """User-facing hint for the "provider unavailable" warning (``initialize()`` never runs then)."""
        return ""

    def system_prompt_block(self) -> str:
        """STATIC system-prompt text; "" to skip. Recalled context goes through prefetch(), not here."""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Formatted recall context for the upcoming turn ("" if none). Must be fast — recall
        in the background and return cached results; ``session_id`` scopes concurrent sessions."""
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Queue a background recall after each turn; prefetch() consumes it next turn."""

    def recall_status(self) -> Optional[RecallStatus]:
        """What the most recent :meth:`prefetch` injected (``None`` = no indicator). Must reflect
        only the LAST prefetch, never a stale prior count."""
        return None

    def sync_turn(
        self, user_content: str, assistant_content: str, *,
        session_id: str = "", messages: Optional[list[dict[str, Any]]] = None,
        turn_author: Optional[dict[str, Any]] = None,
    ) -> None:
        """Persist a completed turn (non-blocking). ``messages`` is the OpenAI-style list so far.
        ``turn_author`` (``{"id", "name", "is_bot"}``) is who wrote the user side; the manager sends it only to signatures that accept it."""

    @abstractmethod
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """OpenAI function-calling schemas ({"name", "description", "parameters"}); [] if none."""

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        """Handle one of this provider's tools; must return a JSON string."""
        raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

    def shutdown(self) -> None:
        """Clean shutdown — flush queues, close connections."""

    # -- Optional hooks (override to opt in) ---------------------------------

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        """Per-turn tick. kwargs may include remaining_tokens, model, platform, tool_count, author_id, author_name,
        author_is_bot, previous_message. ``model`` is the turn's primary model id at turn start ("" when unset; a
        preset name under mixture-of-agents). The author trio names who wrote THIS turn (None, None, False without
        one): a shared session carries several participants, so a provider keying durable state on identity must read
        it per turn. ``previous_message`` is the secret-scrubbed text of the person's last message before this turn
        ("" on a first turn or an image-only one), from the transcript Hermes holds, so a resumed process can redo
        what a live one queued at the end of that turn. Context Hermes appended to an image turn (recalled memory,
        plugin and gateway notes) is not part of it. Best-effort: known runtime user-role rows and /steer messages
        are skipped, but a notice a gateway replays after a restart (cron delivery, process heartbeat, watch-disabled
        notice) can come through, and so can the notes on an image turn an older Hermes stored or that repair or
        compaction later merged with another turn."""

    def identity_signature(self) -> dict[str, Any]:
        """Identity-mapping values that must bust a cached gateway agent when they change (writer identity, alias
        tables, session-name prefixing). Provider-namespaced keys, JSON-serializable values. The gateway calls this
        on an uninitialized instance on every inbound message, so keep it cheap and read-only."""
        return {}

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        """End-of-session extraction; fires only at real session boundaries, never per-turn."""

    def on_session_switch(
        self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False, rewound: bool = False, **kwargs,
    ) -> None:
        """session_id reassigned mid-process (/resume, /branch, /reset, /new, compression)
        without teardown: rebind per-session state so later writes land in the right record.
        ``reset`` is True only for a genuinely new conversation (flush buffers); ``rewound``:
        same id but the transcript was truncated."""

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        """Extract insights from ``messages`` about to be compressed, fed into the summary prompt."""
        return ""

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
        """PARENT-side observation of a completed delegation (the subagent has no provider session)."""

    def delegation_context(self, query: str) -> str:
        """Fork: PARENT-side, read-only recall for a delegated child's ``query`` (its goal); "" = nothing.
        Children run with no provider, so this is their only cross-session context. It must not touch
        per-turn prefetch or indicator state."""
        return ""

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Setup fields for ``hermes memory setup`` ([] if none): ``key``, ``description``,
        optional ``secret`` (goes to .env), ``required``, ``default``, ``choices``, ``type``
        (text | integer | number | boolean), ``minimum``/``maximum``/``step``, ``url``,
        ``env_var`` (explicit secret env var; default auto-generated)."""
        return []

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Write non-secret setup ``values`` to the provider's native config. Plugins MUST either
        override this or use only env vars (every schema field carrying ``env_var``)."""

    def on_memory_write(self, action: str, target: str, content: str, metadata: Optional[dict[str, Any]] = None) -> None:
        """Mirror a built-in memory-tool write (``action``: add | replace | remove; ``target``:
        memory | user; ``metadata``: provenance such as write_origin, session_id, tool_name).
        For replace/remove, ``metadata["previous_content"]`` is the full entry selected
        under the native-store lock. A memory-tool patch arrives as a replace whose
        ``content`` is the whole entry after the edit. Notifications follow a successful complete write
        or batch; each batch operation sees the preceding operation's result. An add of an entry
        already present is not sent, and ``metadata["scope_version"]`` is the target's committed
        content version after the write (see ``CommittedScopeVersions``). Older
        callers may omit this field: ``old_text`` alone is not authoritative identity.
        """

    def backup_paths(self) -> list[str]:
        """Absolute paths of provider state OUTSIDE HERMES_HOME for ``hermes backup``/``import``
        (paths outside the home dir are skipped). MUST work without ``initialize()`` or network."""
        return []

    # -- Profile lifecycle (uninitialized instance; that profile's home and secrets bound; errors are
    # logged). Keep them fast: the dashboard and Desktop run them inside the create/rename request,
    # so put network work (creating a remote peer) on a background thread. --

    def on_profile_created(self, profile_name: str, hermes_home: str) -> None:
        """A profile whose config selects this provider was just created by ``create_profile`` (CLI,
        dashboard, Desktop/TUI; a clone carries ``memory.provider``). Not called for profile import.
        Set up per-profile provider state here (a peer, a host entry)."""

    def on_profile_renamed(self, old_name: str, new_name: str, hermes_home: str) -> None:
        """A profile whose config selects this provider was renamed; ``hermes_home`` is its new
        directory. Re-key anything the provider stores under the old profile name."""

    # -- Dashboard config panel for a ``config_schema.py`` declaring ``storage=STORAGE_PROVIDER`` --

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        """``{"values": {field key: stored native value}, "placeholders": {field key: text}}``. A key
        absent from ``values`` reads as unset; a placeholder shows what a blank field resolves to.
        A stored secret may be included: it only marks the field as set and is never sent out."""
        return {"values": {}, "placeholders": {}}

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        """Persist the submitted fields (only those present): natives already coerced, ``None`` clears a
        key, non-blank secrets included (core saves each to ``.env`` under its ``env_key`` once this
        returns). Raise ``ValueError`` (a subclass such as ``json.JSONDecodeError`` counts, also under
        ``plugins.isolation: host``) to refuse the save (the dashboard shows it as a 400)."""
        raise NotImplementedError(f"memory provider {self.name} declares storage=provider but cannot write it")
