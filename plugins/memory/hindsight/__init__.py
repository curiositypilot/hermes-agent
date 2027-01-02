# health: allow FILE_LINES -- bundled Hindsight plugin is leaving the fork, recorded as is
"""Hindsight memory plugin — MemoryProvider with knowledge graph, entity resolution
and multi-strategy retrieval; cloud (API key), local_external, or local_embedded.

Config: $HERMES_HOME/hindsight/config.json (profile-scoped), else ~/.hindsight/
config.json (legacy, shared), else env: HINDSIGHT_API_KEY / BANK_ID / BUDGET /
API_URL / MODE / TIMEOUT / IDLE_TIMEOUT / RETAIN_TAGS / RETAIN_OBSERVATION_SCOPES /
RETAIN_SOURCE / RETAIN_USER_PREFIX / RETAIN_ASSISTANT_PREFIX, and
HINDSIGHT_EMBED_PORT_HEALTH_GRACE_TIMEOUT (config.json port_health_grace_timeout).
HINDSIGHT_AUTO_RETAIN=0 is a per-process kill switch for automatic turn retains (probe/test
launchers); explicit hindsight_retain tool calls are unaffected.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import difflib
import inspect
import json
import logging
import os
import queue
import re
import sys
import threading
import time
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent.memory_provider import MemoryProvider, RecallStatus, spawn_context_thread
from agent.provider_policy import current_data_class
from agent.secret_scope import UnscopedSecretError, get_secret
from hermes_cli.config import cfg_get
from hermes_constants import get_default_hermes_root, get_hermes_home
from hermes_time import now as _hermes_now
from tools.registry import tool_error
from utils import read_json_or_empty

from .embedded import (
    _RETRIABLE_CONNECTION_MARKERS, _build_embedded_profile_env,
    _check_local_runtime, _embedded_llm_api_key, _embedded_profile_env_path,
    _export_port_health_grace_timeout, _load_simple_env, _local_runtime_hint, _materialize_embedded_profile_env,
    _may_rewrite_profile_env,
)
from . import foreign_speaker
from . import state_lines
from .data_class_gate import policy_egress_block
from .envelope import agent_note_envelope, chat_envelope, first_line, lookup_session_title
from .invalidate import INVALIDATE_SCHEMA, SUPERSEDES_PARAM, new_id_store, remember_ids, supersede, tool_invalidate
from .project_tags import gate_retain_tags, resolve_project_tags
from .recall_log import log_recalled
from .retain_result import retain_and_report, retained_facts_note
from .settings import (
    _DEFAULT_API_URL, _DEFAULT_IDLE_TIMEOUT, _DEFAULT_LOCAL_URL, _DEFAULT_REFLECT_TIMEOUT, _DEFAULT_RETAIN_SOURCE,
    _DEFAULT_TIMEOUT, _HINDSIGHT_GLYPH, _MIN_CLIENT_VERSION, _MIN_VERSION_FOR_UPDATE_MODE_APPEND,
    _PROVIDER_DEFAULT_MODELS, _STREAM_ERROR_PREFIX, _VALID_BUDGETS, _daemon_llm_provider,
    _KANBAN_QUERY_BODY_CHARS, _kanban_recall_query, _kanban_recall_tags,
    _normalize_observation_scopes, _normalize_project_aliases, _normalize_retain_contexts,
    _normalize_retain_tags, _normalize_skip_sources, _observation_scope_tag_groups, _parse_bool_setting,
    _parse_int_setting,
    _apply_relative_floor, _parse_score_floor, _resolve_bank_id_template,
    _DATED_RECALL_HEADER, _format_recall_lines, _format_tool_recall,
)

logger = logging.getLogger(__name__)


def _parse_float_setting(value: Any, default: float) -> float:
    """Parse a non-negative float config value, falling back on blank/invalid/negative input."""
    if value is None or value == "" or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        logger.warning("Invalid number Hindsight setting %r; using default %s", value, default)
        return default
    return parsed if parsed >= 0 else default


_LOCAL_MODES = {"local", "local_embedded"}
_RETAIN_CONTEXT_DEFAULT = "conversation between Hermes Agent and the User"
# Process-level switches, deliberately read from os.environ rather than the secret scope: they
# describe THIS process (a Kanban worker the dispatcher spawned, a probe launcher), not a profile.
_KANBAN_TASK_ENV = "HERMES_KANBAN_TASK"
_KANBAN_TENANT_ENV = "HERMES_TENANT"
_AUTO_RETAIN_KILL_SWITCH_ENV = "HINDSIGHT_AUTO_RETAIN"
_CLIENT_EXTRA = "hindsight"  # pyproject extra for hindsight-client (anchor in pm/extras.py)


def _ensure_client_dependency() -> None:
    """Make the ``hindsight`` extra available through PM before importing the client.

    ``pm.ensure_import`` is a no-op when ``hindsight_client`` already imports; otherwise PM syncs
    the venv (prompting only on a TTY). Any PM failure surfaces as ImportError carrying PM's own
    remedy text, so a missing client fails loud at the call site instead of deep in the SDK.
    """
    from pm.extras import ensure_import

    try:
        ensure_import(_CLIENT_EXTRA)
    except Exception as exc:
        raise ImportError(str(exc)) from exc


def _scoped_setting(name: str, default: str = "") -> str:
    """Profile-scoped read of a retain SHAPING value, with the provider's own default on a miss.

    Under ``gateway.multiplex_profiles`` ``os.environ`` holds the DEFAULT profile's ``.env``, so a miss
    is a miss — never ``os.environ`` (same rule as the daemon's key and base URL in ``embedded.py``).
    Single-profile deployments are unchanged: with no scope installed ``get_secret`` still reads the
    process env, where the value IS this profile's own.

    Deliberately narrower than a bare ``get_secret``: this helper is only for presentation shaping
    (retain source label, speaker prefixes, tags). The isolation-critical values — ``mode``,
    ``apiKey`` and the ``bankId`` data partition — read through bare ``get_secret`` above and so
    still fail loud on a scopeless multiplexed read, matching the other scoped credential readers.
    In ``_load_config`` that read happens FIRST, so a missing scope raises on ``HINDSIGHT_MODE``
    before this helper is ever reached; swallowing here therefore cannot mask an isolation failure.
    What it does avoid is losing the whole memory provider (``initialize`` failing, and the manager
    logging + dropping it) because a speaker prefix could not be resolved.
    """
    try:
        value = get_secret(name, default)
    except UnscopedSecretError:
        return default
    return default if value is None else value


def _cloud_api_key(config: dict) -> str:
    return config.get("apiKey") or config.get("api_key") or get_secret("HINDSIGHT_API_KEY", "")  # ty: ignore[invalid-explicit-return]


def _outdated_client_version() -> str | None:
    """Installed hindsight-client version when it is below ``_MIN_CLIENT_VERSION``, else None
    (also None when the client is not installed: the import site reports that)."""
    from importlib.metadata import PackageNotFoundError, version as pkg_version

    from packaging.version import InvalidVersion, Version

    try:
        installed = pkg_version("hindsight-client")
        return installed if Version(installed) < Version(_MIN_CLIENT_VERSION) else None
    except (PackageNotFoundError, InvalidVersion):
        return None


def _maybe_upgrade_client() -> None:
    """Warn once per construction when the installed client is older than the plugin needs.

    No runtime upgrade: PM owns the venv (the ``hindsight`` extra locks the client), a mid-session
    sync cannot take effect before a restart, and this runs on every agent construction. The
    warning carries PM's one install command.
    """
    installed = _outdated_client_version()
    if installed is None:
        return
    from pm.extras import install_hint

    logger.warning("hindsight-client %s is outdated (need >=%s); run: %s, then restart Hermes",
                   installed, _MIN_CLIENT_VERSION, install_hint(_CLIENT_EXTRA))


# update_mode='append' capability (Hindsight >= 0.5.0), cached per (API URL, key fingerprint)
# per process so every provider on the same API+key shares one /version round trip. A failed probe
# caches False, so the key must include the credential or one profile's 401 would silently downgrade
# a sibling profile that shares the URL with a valid key.
_append_capability_cache: dict[tuple[str, str | None], bool] = {}
_append_capability_lock = threading.Lock()


def _fetch_hindsight_api_version(api_url: str, api_key: str | None = None,
                                 timeout: float = 5.0) -> str | None:
    """GET ``<api_url>/version`` -> version string, or None on any failure (= legacy API)."""
    import urllib.request
    if not api_url:
        return None
    url = api_url.rstrip("/") + "/version"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
        logger.debug("Hindsight /version probe failed for %s: %s", url, exc)
        return None
    version = (data.get("version") or data.get("api_version")) if isinstance(data, dict) else None
    return str(version) if version else None


def _check_api_supports_update_mode_append(api_url: str, api_key: str | None = None) -> bool:
    """Cached ``update_mode='append'`` check for *api_url*. False on any probe failure
    (safe default: per-process document_id, no update_mode = resume-overwrite fix intact).

    Probes once per URL per process. See #6654.
    """
    if not api_url:
        return False
    from agent.credential_persistence import fingerprint_secret_value

    cache_key = (api_url, fingerprint_secret_value(api_key))
    with _append_capability_lock:
        if cache_key in _append_capability_cache:
            return _append_capability_cache[cache_key]
    version = _fetch_hindsight_api_version(api_url, api_key)
    try:  # missing/invalid version -> unsupported
        from packaging.version import Version
        supported = bool(version) and Version(version) >= Version(_MIN_VERSION_FOR_UPDATE_MODE_APPEND)
    except Exception:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
        supported = False
    with _append_capability_lock:
        # A concurrent probe may have filled the cache meanwhile; its answer wins.
        supported = _append_capability_cache.setdefault(cache_key, supported)
    if supported:
        logger.debug("Hindsight API %s version %s supports update_mode='append'", api_url, version)
    else:
        logger.warning("Hindsight API at %s reports version %r, older than %s. "
                       "Falling back to per-process document_id — retains across "
                       "processes/sessions create separate documents instead of "
                       "appending to a session-scoped one. Upgrade Hindsight to "
                       "%s+ to enable update_mode='append' deduplication.",
                       api_url, version, _MIN_VERSION_FOR_UPDATE_MODE_APPEND, _MIN_VERSION_FOR_UPDATE_MODE_APPEND)
    return supported


# One long-lived event loop per process for Hindsight async calls; ephemeral
# loops would leak aiohttp sessions.
_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_lock = threading.Lock()

# Pushed to the per-provider retain queue to wake the writer for a clean exit.
_WRITER_SENTINEL = object()


def _get_loop() -> asyncio.AbstractEventLoop:
    """Return a long-lived event loop running on a background thread."""
    global _loop, _loop_thread
    with _loop_lock:
        if _loop is not None and _loop.is_running():
            return _loop
        loop = _loop = asyncio.new_event_loop()
        _loop_thread = threading.Thread(
            target=lambda: (asyncio.set_event_loop(loop), loop.run_forever()), daemon=True, name="hindsight-loop",
        )
        _loop_thread.start()
        return _loop


def _run_sync(coro, timeout: float = _DEFAULT_TIMEOUT):
    """Schedule *coro* on the shared loop and block until done."""
    from agent.async_utils import safe_schedule_threadsafe
    future = safe_schedule_threadsafe(coro, _get_loop())
    if future is None:
        raise RuntimeError("Hindsight loop unavailable")
    return future.result(timeout=timeout)


def _is_timeout_error(exc: BaseException) -> bool:
    """True for client-side timeouts: ``TimeoutError`` (concurrent.futures/asyncio alias it
    on 3.11+, aiohttp's ServerTimeoutError subclasses it) or a library timeout class such as
    urllib3's ``ReadTimeoutError`` that does not."""
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def _describe_tool_failure(exc: BaseException, budget: float) -> str:
    """Tool-error cause for *exc*. ``str(TimeoutError())`` is empty, so a bare
    ``f"{failure}: {exc}"`` told the agent nothing: name timeouts with their budget and
    fall back to the exception type for any other empty message."""
    detail = str(exc).strip()
    name = type(exc).__name__
    if _is_timeout_error(exc):
        cause = f"{name}: {detail}" if detail else name
        return f"timed out after {budget:g} s ({cause}); retry with a narrower query or tags"
    return detail or name


RETAIN_SCHEMA = {
    "name": "hindsight_retain",
    "description": (
        "Store information to long-term memory. Hindsight automatically "
        "extracts structured facts, resolves entities, and indexes for retrieval. "
        # The agent's only call-time guidance on what to send (sent every turn: keep it short).
        "Store a durable outcome once: a final decision with its reason, a finding, "
        "or a correction; not each iteration, draft or process step. Skip what is "
        "already in memory (a recall returned it; the conversation itself is "
        "auto-retained when auto-retain is on) and what config files, skills or the "
        "repo own: settings, installed tools, token or file paths, model/route "
        "choices. Give a current-state claim ('X uses Y', 'Z is blocked') its date, "
        "or skip it. When the content replaces a recalled memory (a new draft term, "
        "a changed setup), pass the old ids in supersedes."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The information to store."},
            # No "context" property: the server copies an item's context verbatim onto every
            # fact it extracts, so a per-call label ('project decision') pollutes each one.
            "tags": {"type": "array", "items": {"type": "string"},
                     "description": "Optional per-call tags to merge with configured default retain tags."},
            "occurred_at": {"type": "string", "description": (
                "When the remembered event actually happened, as an ISO-8601 date "
                "or datetime (e.g. '2026-08-20' or '2026-08-20T14:30:00+02:00'). "
                "Pass this whenever the memory references a specific event time "
                "('yesterday', 'last Tuesday', 'on March 3rd') so Hindsight can "
                "anchor it on the timeline. Omit for timeless facts/preferences."
            )},
            "supersedes": SUPERSEDES_PARAM,
        },
        "required": ["content"],
    },
}

_TAGS_MATCH_MODES = ("any", "all", "any_strict", "all_strict", "exact")
_RECALL_FACT_TYPES = ("world", "experience", "observation")
# How long the bank's project label list (tool-call slug check) is trusted before a refetch.
_PROJECT_SLUGS_TTL = 3600.0

_TAGS_PARAM = {"type": "array", "items": {"type": "string"}, "description": (
    "Tag filter, e.g. [\"project:<slug>\"] to scope to one project; valid slugs are the 'project' "
    "entity-label values in the bank config. Consolidated observations carry ONLY \"scope:personal\"; "
    "with 'any'/'any_strict' they are kept next to the project's facts automatically. Omit to use the "
    "configured default filter."
)}
_TAGS_MATCH_PARAM = {"type": "string", "enum": list(_TAGS_MATCH_MODES), "description": (
    "Default 'any'. 'any'/'all' also return untagged memories; "
    "'any_strict'/'all_strict' exclude them; 'exact' requires the exact tag set."
)}

RECALL_SCHEMA = {
    "name": "hindsight_recall",
    "description": (
        "Search long-term memory for specific facts. Returns memories ranked by relevance (semantic "
        "search, keyword matching, entity graph traversal, reranking). For broad "
        "questions (what are my preferences/plans/criteria for X) use hindsight_reflect instead. "
        "Before asking the user a question or stating a plan or status, run one recall per thing "
        "it names (max 3), phrased 'the user decided or changed about <thing>: current status', "
        "and read the whole result list, not only the top 5."
    ),
    "parameters": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "What to search for."},
        "tags": _TAGS_PARAM,
        "tags_match": _TAGS_MATCH_PARAM,
        "types": {"type": "array", "items": {"type": "string", "enum": list(_RECALL_FACT_TYPES)},
                  "description": "Fact types to return (default: configured recall_types)."},
    }},
}

REFLECT_SCHEMA = {
    "name": "hindsight_reflect",
    "description": (
        "Synthesize a reasoned answer from long-term memories. Unlike recall, "
        "this reasons across all stored memories (mental models first) to produce a coherent "
        "response. Use it for broad questions: what are my preferences/plans/criteria for X."
    ),
    "parameters": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "The question to reflect on."},
        "tags": _TAGS_PARAM,
        "tags_match": _TAGS_MATCH_PARAM,
    }},
}


def _tool_tag_filter(args: dict, *, with_types: bool) -> dict:
    """Validated per-call tag/type overrides from a recall/reflect tool call -> client kwargs.
    Empty when the call gives none, so the request falls back to the configured filter.
    Raises ValueError with a model-readable message on bad values."""
    out: dict = {}
    tags, match = args.get("tags"), args.get("tags_match")
    if match is not None and match not in _TAGS_MATCH_MODES:
        raise ValueError(f"invalid tags_match {match!r}; use one of {', '.join(_TAGS_MATCH_MODES)}")
    if tags:
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",")]
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError("tags must be a list of strings")
        if tags := [t.strip() for t in tags if t.strip()]:
            out.update(tags=tags, tags_match=match or "any")
    if with_types and (types := args.get("types")):
        if isinstance(types, str):
            types = [t.strip() for t in types.split(",") if t.strip()]
        bad = [t for t in types if t not in _RECALL_FACT_TYPES]
        if bad:
            raise ValueError(f"invalid types {bad}; use a subset of {', '.join(_RECALL_FACT_TYPES)}")
        out["types"] = list(types)
    return out


def _load_config() -> dict:
    """$HERMES_HOME/hindsight/config.json (profile-scoped), else ~/.hindsight/config.json
    (legacy, shared), else environment variables."""
    for path in (get_hermes_home() / "hindsight" / "config.json", Path.home() / ".hindsight" / "config.json"):
        # A corrupt (or empty) file falls through to the next source, as before the dedup.
        if path.exists() and (data := read_json_or_empty(path)):
            return data
    # Mode, bank (the data partition), endpoint and retain shaping are per-profile .env values like
    # the key beside them: read through the secret scope so a multiplexed secondary never inherits
    # the default profile's bank/mode. Tuning knobs (timeouts, budget) stay process-global.
    return {
        "mode": get_secret("HINDSIGHT_MODE", "") or "cloud",
        "apiKey": get_secret("HINDSIGHT_API_KEY", ""),
        "timeout": _parse_int_setting(os.environ.get("HINDSIGHT_TIMEOUT"), _DEFAULT_TIMEOUT),
        "reflect_timeout": _parse_int_setting(os.environ.get("HINDSIGHT_REFLECT_TIMEOUT"), _DEFAULT_REFLECT_TIMEOUT),
        "idle_timeout": _parse_int_setting(os.environ.get("HINDSIGHT_IDLE_TIMEOUT"), _DEFAULT_IDLE_TIMEOUT),
        "retain_tags": get_secret("HINDSIGHT_RETAIN_TAGS", "") or "",
        "observation_scopes": get_secret("HINDSIGHT_RETAIN_OBSERVATION_SCOPES", "") or "",
        "retain_source": _scoped_setting("HINDSIGHT_RETAIN_SOURCE", _DEFAULT_RETAIN_SOURCE),
        "retain_user_prefix": _scoped_setting("HINDSIGHT_RETAIN_USER_PREFIX", "User"),
        "retain_assistant_prefix": _scoped_setting("HINDSIGHT_RETAIN_ASSISTANT_PREFIX", "Assistant"),
        "banks": {"hermes": {"bankId": get_secret("HINDSIGHT_BANK_ID", "") or "hermes",
                             "budget": os.environ.get("HINDSIGHT_BUDGET", "mid"), "enabled": True}},
    }


def _event_timestamp() -> str:
    """Configured Hermes event time with an explicit UTC offset."""
    event_time = _hermes_now()
    # hermes_time.now() is aware; guard a replacement clock emitting offset-less dates.
    if event_time.tzinfo is None or event_time.utcoffset() is None:
        event_time = event_time.astimezone()
    return event_time.isoformat(timespec="seconds")


def _mint_document_id(session_id: str) -> str:
    """Per-process document id: reusing session_id alone overwrote the document on
    /resume (the reloaded session's first retain replaced the stored content)."""
    return f"{session_id}-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


# initialize() kwargs copied verbatim (str, stripped) onto ``self._<name>``.
_SESSION_KWARGS = (
    "platform", "user_id", "user_name", "chat_id", "chat_name", "chat_type",
    "thread_id", "agent_identity", "agent_workspace",
)
# Retain metadata keys, each stamped from the attribute of the same name when set.
_METADATA_ATTRS = (
    "session_id", "parent_session_id", "platform", "user_id", "user_name", "chat_id", "chat_name",
    "chat_type", "thread_id", "agent_identity",
)


# Reply-quote collapse (retain path only). The gateway prepends ``[Replying to…: "<full quoted
# message>"]`` to a reply turn (gateway/run_inbound.py::_prepend_inbound_reply_context); when the
# quote repeats an assistant message already retained in this session, the transcript would carry
# the same text twice, in different extraction chunks, and the bank gets exact fact twins.
_REPLY_QUOTE_RE = re.compile(r'\[Replying to[^:\]\n]*: "')
_REPLY_QUOTE_END = '"]'
_REPLY_QUOTE_MATCH_CHARS = 300   # normalized quote head that must occur in an earlier assistant message
_REPLY_QUOTE_KEEP_CHARS = 160    # raw quote head kept as the pointer
_SESSION_ASSISTANT_TEXTS_MAX = 500
_MD_LINK_RE = re.compile(r"\[([^\]\n]*)\]\([^)\s]*\)")
_MD_CHARS_RE = re.compile(r"[*_`~#>|\\]")


def _normalize_for_quote_match(text: str) -> str:
    """Whitespace/markdown-insensitive form: a Telegram quote is the rendered message, the
    retained assistant turn is the raw markdown."""
    text = _MD_CHARS_RE.sub("", _MD_LINK_RE.sub(r"\1", text))
    return " ".join(text.split()).lower()


def _lookup_session_assistant_texts(hermes_home: Any, session_id: str) -> list[str]:
    """Last assistant messages for *session_id*, normalized; empty on any miss/error."""
    if not hermes_home or not session_id:
        return []
    try:
        import sqlite3
        db_path = Path(hermes_home) / "state.db"
        if not db_path.is_file():
            return []
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute(
                "SELECT content FROM messages WHERE session_id = ? AND role = 'assistant' "
                "AND length(content) > 0 ORDER BY id DESC LIMIT ?",
                (session_id, _SESSION_ASSISTANT_TEXTS_MAX),
            ).fetchall()
        finally:
            conn.close()
        return [_normalize_for_quote_match(row[0]) for row in reversed(rows) if row[0]]
    except Exception:
        logger.debug("Hindsight reply quote: session assistant lookup failed", exc_info=True)
        return []


def _lookup_recent_assistant_quote(hermes_home: Any, quote: str) -> bool:
    """Whether a recent assistant message in state.db contains this normalized quote."""
    quote_head = quote[:40]
    needle = _normalize_for_quote_match(quote)[:_REPLY_QUOTE_MATCH_CHARS]
    if not hermes_home or len(quote_head) < 3 or not needle:
        return False
    try:
        import sqlite3
        db_path = Path(hermes_home) / "state.db"
        if not db_path.is_file():
            return False
        # FTS5 phrase syntax: double embedded quotes inside the quoted literal.
        fts_phrase = '"' + quote_head.replace('"', '""') + '"'
        cutoff = time.time() - 30 * 24 * 60 * 60
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute(
                "SELECT m.content FROM messages_fts_trigram "
                "JOIN messages m ON m.id = messages_fts_trigram.rowid "
                "WHERE messages_fts_trigram MATCH ? AND m.role = 'assistant' "
                "AND m.timestamp >= ? AND length(m.content) > 0",
                (fts_phrase, cutoff),
            )
            return any(needle in _normalize_for_quote_match(row[0] or "") for row in rows)
        finally:
            conn.close()
    except Exception:
        logger.debug("Hindsight reply quote: recent assistant lookup failed", exc_info=True)
        return False


def _collapse_repeated_reply_quote(
    user_content: str, assistant_texts: list[str], hermes_home: Any = None
) -> str:
    """Shorten a leading quote known to repeat Hermes assistant output.

    Session-local assistant texts are checked first. If none match, the state.db trigram index
    can identify a recent assistant message from another session (for example a cron digest).
    Quotes without a Hermes origin stay whole because they are the only copy of what is answered.
    """
    if not isinstance(user_content, str):
        return user_content
    match = _REPLY_QUOTE_RE.match(user_content)
    if not match:
        return user_content
    end = user_content.find(_REPLY_QUOTE_END + "\n\n", match.end())
    if end < 0:
        if not user_content.endswith(_REPLY_QUOTE_END):
            return user_content
        end = len(user_content) - len(_REPLY_QUOTE_END)
    quote = user_content[match.end():end]
    needle = _normalize_for_quote_match(quote)[:_REPLY_QUOTE_MATCH_CHARS]
    if len(quote) <= _REPLY_QUOTE_KEEP_CHARS or not needle:
        return user_content
    session_match = any(needle in text for text in assistant_texts)
    if not session_match and not _lookup_recent_assistant_quote(hermes_home, quote):
        return user_content
    short = quote[:_REPLY_QUOTE_KEEP_CHARS].rstrip() + " …"
    return user_content[:match.end()] + short + user_content[end:]


_SYSTEM_PROMPT_TAILS = {
    "context": "Relevant memories are automatically injected into context.",
    "tools": ("Use hindsight_recall to search, hindsight_reflect for synthesis, "
              "hindsight_retain to store facts."),
    "hybrid": ("Relevant memories are automatically injected into context. "
               "Use hindsight_recall to search, hindsight_reflect for synthesis, "
               "hindsight_retain to store facts."),
}


class HindsightMemoryProvider(MemoryProvider):
    """Hindsight long-term memory with knowledge graph and multi-strategy retrieval."""

    # Each server-side op status poll is a round trip — coarser than the 0.05s queue poll.
    _RETAIN_OP_POLL_INTERVAL_S = 0.5

    def backup_paths(self) -> list[str]:
        """Legacy shared config + embedded-mode profile env files live under ~/.hindsight."""
        with contextlib.suppress(Exception):
            return [str(Path.home() / ".hindsight")]
        return []

    def __init__(self):
        self._config = self._api_key = self._client = self._reflect_client = None
        self._api_url, self._llm_base_url, self._mode = _DEFAULT_API_URL, "", "cloud"
        self._timeout, self._idle_timeout = _DEFAULT_TIMEOUT, _DEFAULT_IDLE_TIMEOUT
        self._reflect_timeout = _DEFAULT_REFLECT_TIMEOUT
        self._bank_id, self._budget, self._bank_id_template = "hermes", "mid", ""
        self._bank_mission, self._bank_retain_mission = "", None
        self._memory_mode = "hybrid"  # "context", "tools", or "hybrid"
        self._prefetch_method = "recall"  # "recall" or "reflect"
        for name in _SESSION_KWARGS:
            setattr(self, f"_{name}", "")
        self._session_id = self._parent_session_id = self._document_id = ""
        # Envelope inputs: the home handed to initialize() (fallback only; a bound context
        # override wins per call), the session's first user line and the latest turn time.
        self._handed_hermes_home = ""
        self._first_user_line = self._last_turn_at = ""
        self._agent_context = "primary"
        self._status_callback: Optional[Callable[[str], None]] = None

        # Retain: single-writer model — sync_turn() enqueues, one writer thread
        # drains sequentially (ad-hoc threads raced interpreter shutdown:
        # "cannot schedule new futures" / "Unclosed client session").
        self._retain_queue: queue.Queue = queue.Queue()
        self._writer_thread: threading.Thread | None = None
        self._sync_thread = None  # legacy alias external callers may join; points at the writer
        self._shutting_down = threading.Event()
        self._atexit_registered = False
        self._retain_tags: list[str] = []
        self._tags: list[str] | None = None
        self._retain_source = _DEFAULT_RETAIN_SOURCE
        self._retain_user_prefix, self._retain_assistant_prefix = "User", "Assistant"
        self._turn_counter = self._turn_index = 0
        self._session_turns: list[str] = []  # ALL turns for the session
        self._session_assistant_texts: list[str] = []  # normalized, for reply-quote collapse
        self._last_retained_turn_count = 0  # append-mode delta watermark
        # Server-side async retain ops still in flight: aretain_batch returns on
        # *acceptance*, not durability, so the prefetch gates on these via
        # get_operation_status (a drained local queue is not a read-after-write signal).
        self._pending_retain_ops: set[str] = set()
        self._pending_retain_ops_lock = threading.Lock()
        self._retain_ops_bank_id = ""
        self._apply_retain_policy({})

        # Recall: pending prefetch block + count, and the indicator state (recall_status()).
        self._prefetch_result, self._prefetch_count = "", 0
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        self._last_recall_returned, self._last_recall_count = False, 0
        # recall_kanban_first_turn: set when the worker's one recall starts (any outcome).
        self._kanban_first_turn_done = False
        self._call_timeout = threading.local()  # per-thread override of the operation timeout
        self._recall_ids = new_id_store()  # id8 -> (full id, type) of rows hindsight_recall served
        self._apply_recall_settings({})

    @property
    def name(self) -> str:
        return "hindsight"

    def is_available(self) -> bool:
        try:
            cfg = _load_config()
            mode = cfg.get("mode", "cloud")
            if mode in _LOCAL_MODES:
                return _check_local_runtime()[0]
            return mode == "local_external" or bool(
                _cloud_api_key(cfg) or cfg.get("api_url") or get_secret("HINDSIGHT_API_URL", ""))
        except Exception:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
            return False

    def unavailable_reason(self) -> str:
        """Install hint for an unavailable local_embedded runtime (is_available() gates
        initialize() out, so the hint it would log never fires; agent_init shows this).
        """
        try:
            if _load_config().get("mode", "cloud") not in _LOCAL_MODES:
                return ""
        except Exception:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
            return ""
        available, reason = _check_local_runtime()
        return "" if available else _local_runtime_hint(reason).strip()

    def save_config(self, values, hermes_home):
        """Merge *values* into $HERMES_HOME/hindsight/config.json."""
        from utils import atomic_json_write
        config_path = Path(hermes_home) / "hindsight" / "config.json"
        atomic_json_write(config_path, {**read_json_or_empty(config_path), **values}, mode=0o600)

    def post_setup(self, hermes_home: str, config: dict) -> None:
        """Custom setup wizard — installs only the deps needed for the selected mode."""
        from .setup import run_setup
        run_setup(self, hermes_home, config)

    def get_config_schema(self):
        return [
            {"key": "mode", "description": "Connection mode", "default": "cloud", "choices": ["cloud", "local_embedded", "local_external"]},
            # Cloud mode
            {"key": "api_url", "description": "Hindsight Cloud API URL", "default": _DEFAULT_API_URL, "when": {"mode": "cloud"}},
            {"key": "api_key", "description": "Hindsight Cloud API key", "secret": True, "env_var": "HINDSIGHT_API_KEY", "url": "https://ui.hindsight.vectorize.io", "when": {"mode": "cloud"}},
            # Local external mode
            {"key": "api_url", "description": "Hindsight API URL", "default": _DEFAULT_LOCAL_URL, "when": {"mode": "local_external"}},
            {"key": "api_key", "description": "API key (optional)", "secret": True, "env_var": "HINDSIGHT_API_KEY", "when": {"mode": "local_external"}},
            # Local embedded mode
            {"key": "llm_provider", "description": "LLM provider", "default": "openai", "choices": ["openai", "anthropic", "gemini", "groq", "openrouter", "minimax", "ollama", "lmstudio", "openai_compatible"], "when": {"mode": "local_embedded"}},
            {"key": "llm_base_url", "description": "Endpoint URL (e.g. http://192.168.1.10:8080/v1)", "default": "", "when": {"mode": "local_embedded", "llm_provider": "openai_compatible"}},
            {"key": "llm_api_key", "description": "LLM API key (optional for openai_compatible)", "secret": True, "env_var": "HINDSIGHT_LLM_API_KEY", "when": {"mode": "local_embedded"}},
            {"key": "llm_model", "description": "LLM model", "default": "gpt-4o-mini", "default_from": {"field": "llm_provider", "map": _PROVIDER_DEFAULT_MODELS}, "when": {"mode": "local_embedded"}},
            {"key": "bank_id", "description": "Memory bank name (static fallback when bank_id_template is unset)", "default": "hermes"},
            {"key": "bank_id_template", "description": "Optional template to derive bank_id dynamically. Placeholders: {profile}, {workspace}, {platform}, {user}, {session}. Example: hermes-{profile}", "default": ""},
            {"key": "bank_mission", "description": "Mission/purpose description for the memory bank"},
            {"key": "bank_retain_mission", "description": "Custom extraction prompt for memory retention"},
            {"key": "recall_budget", "description": "Recall thoroughness", "default": "mid", "choices": ["low", "mid", "high"]},
            {"key": "memory_mode", "description": "Memory integration mode", "default": "hybrid", "choices": ["hybrid", "context", "tools"]},
            {"key": "recall_prefetch_method", "description": "Auto-recall method", "default": "recall", "choices": ["recall", "reflect"]},
            {"key": "retain_tags", "description": "Default tags applied to retained memories (comma-separated)", "default": ""},
            {"key": "observation_scopes", "description": "How observations are scoped during consolidation: 'combined' (default — one pass over all tags), 'per_tag' (one isolated observation per tag), 'all_combinations' (every tag subset — expensive), or a JSON list of tag-lists for explicit custom scopes. Empty uses Hindsight's 'combined' default.", "default": ""},
            {"key": "retain_source", "description": "Metadata source value attached to retained memories (identifies the client that stored them)", "default": _DEFAULT_RETAIN_SOURCE},
            {"key": "tool_retain_strategy", "description": "Retain strategy name sent on hindsight_retain tool items, plus the agent-note source envelope (source_kind=agent-note, trust=agent). Blank sends neither", "default": ""},
            {"key": "retain_user_prefix", "description": "Label used before user turns in retained transcripts", "default": "User"},
            {"key": "retain_assistant_prefix", "description": "Label used before assistant turns in retained transcripts", "default": "Assistant"},
            {"key": "recall_tags", "description": "Tags to filter when searching memories (comma-separated)", "default": ""},
            {"key": "recall_tags_match", "description": "Tag matching mode for recall", "default": "any", "choices": ["any", "all", "any_strict", "all_strict"]},
            {"key": "recall_types", "description": "Fact types to surface on recall — applies to both auto-recall and the hindsight_recall tool (comma-separated or list). Defaults to observation-only — observations are Hindsight's consolidated, deduplicated, evidence-grounded knowledge layer; raw world/experience facts are the supporting evidence observations already summarize. Set to e.g. 'observation,world,experience' to also include raw facts.", "default": "observation"},
            {"key": "auto_recall", "description": "Automatically recall memories before each turn", "default": True},
            {"key": "recall_kanban_workers", "description": "Auto-recall in Kanban worker processes (HERMES_KANBAN_TASK set). False skips automatic prefetch only; explicit recall/reflect tools remain available", "default": True},
            {"key": "recall_kanban_first_turn", "description": "With recall_kanban_workers=false, still run ONE auto-recall per Kanban worker process, on its first turn, with the card's title + body start as the query. Pair with memory.kanban_external_prefetch_timeout_seconds in config.yaml (the slot wait exceeds the 8 s default)", "default": False},
            {"key": "recall_kanban_skip_prefixes", "description": "Card-title prefixes that get no first-turn recall (comma-separated), e.g. critics that must judge the artifact, not the bank", "default": "critique/"},
            {"key": "recall_kanban_slots", "description": "Host-wide concurrent first-turn recalls (flock slots under ~/.hermes/hindsight/locks, shared by every profile)", "default": 1},
            {"key": "recall_kanban_slot_wait_s", "description": "Seconds a worker waits for a first-turn recall slot before skipping its recall", "default": 20.0},
            {"key": "recall_kanban_recall_timeout_s", "description": "Seconds the first-turn recall call may take before its slot is released (bounds a hung server; the API timeout applies otherwise)", "default": 10.0},
            {"key": "recall_delegate_children", "description": "Before delegate_task spawns subagents, recall once per child on its goal (parent-side, read-only) and put the result in the child's system prompt. Children never get a memory provider or memory tools", "default": True},
            {"key": "recall_delegate_max_items", "description": "Maximum recalled memories handed to each delegate_task child (0 = none)", "default": 8},
            {"key": "recall_sync", "description": "Recall synchronously against the current message before each turn (higher relevance, adds recall latency to the turn). Default off: recall runs in the background and is injected on the next turn.", "default": False},
            {"key": "recall_show_dates", "description": "Prefix each recalled memory with the date it was recorded ('- [YYYY-MM-DD] text', or 'N. [YYYY-MM-DD] text' in hindsight_recall tool output; from mentioned_at only, a memory without it stays undated) and add one line telling the model the newer of two conflicting facts supersedes the older. Applies to auto-recall, delegate_task children and the hindsight_recall tool", "default": False},
            {"key": "recall_state_lines", "description": "Latest-status lines from the memory-system entity-state index (data/memory-system/entity-state/index.sqlite under the default Hermes root) for auto-recall, the Kanban first-turn recall and the hindsight_recall tool. 'on' puts up to 3 status lines above the hits and marks older hits '[older than <key> status YYYY-MM-DD]'; 'shadow' serves the block unchanged and logs what 'on' would add to data/memory-system/state_lines.jsonl ('on' logs too). A missing, foreign-schema or >6 h old index adds nothing", "default": "off", "choices": ["off", "shadow", "on"]},
            {"key": "recall_indicator", "description": "Show a '👁️ Hindsight — recalled N memories' status line when auto-recall injects memory (turn off for customer-facing agents)", "default": True},
            {"key": "retain_indicator", "description": "Show a '👁️ Hindsight — saving to memory…' status line when a turn is saved to memory (turn off for customer-facing agents)", "default": True},
            {"key": "auto_retain", "description": "Automatically retain conversation turns", "default": True},
            {"key": "retain_contexts", "description": "Agent contexts whose turns are auto-retained (list or comma-separated; values: primary, cron, subagent, flush). Default keeps interactive and cron sessions; [] retains nothing automatically. Env HINDSIGHT_AUTO_RETAIN=0 disables auto-retain for one process regardless.", "default": ["primary", "cron"]},
            {"key": "retain_kanban_workers", "description": "Auto-retain turns of Kanban worker sessions (processes with HERMES_KANBAN_TASK set)", "default": True},
            {"key": "retain_lineage_tags", "description": "Tag auto-retained turns with session:<id> / parent:<id>. Each tag set is its own consolidation scope, so these tags stop conversation facts from consolidating together; session ids stay in metadata either way.", "default": True},
            {"key": "retain_every_n_turns", "description": "Retain every N turns (1 = every turn)", "default": 1},
            {"key": "retain_async","description": "Process retain asynchronously on the Hindsight server", "default": True},
            {"key": "prefetch_waits_for_retain", "description": "Have the background next-turn prefetch wait for the just-completed retain to become recall-visible on the server (local queue drain + async operation completion) before recalling, so recall includes the just-completed turn (runs off the reply path, adds no response latency)", "default": True},
            {"key": "prefetch_retain_drain_timeout", "description": "Max seconds the background prefetch waits for the retain to become recall-visible (queue drain + server-side completion) before recalling anyway", "default": 10.0},
            {"key": "retain_context", "description": "Context label for retained memories", "default": "conversation between Hermes Agent and the User"},
            {"key": "recall_max_tokens", "description": "Maximum tokens for recall results", "default": 4096},
            {"key": "recall_kanban_max_tokens", "description": "Maximum tokens for the Kanban first-turn recall only (recall_kanban_first_turn), so a worker's one recall stays small while chat keeps recall_max_tokens. Blank or 0 uses recall_max_tokens", "default": ""},
            {"key": "recall_max_input_chars", "description": "Maximum input query length for auto-recall", "default": 800},
            {"key": "recall_prompt_preamble", "description": "Custom preamble for recalled memories in context"},
            {"key": "recall_min_reranker", "description": "Auto-recall relevance floor (0-1): drop results whose normalized reranker score is below it, so an off-topic turn injects nothing. Blank applies no floor. The explicit hindsight_recall tool is not filtered.", "default": ""},
            {"key": "recall_min_relative_reranker", "description": "Auto-recall relative floor (0-1): keep only items scoring >= this fraction of the turn's best reranker score. Blank or 0 applies no relative floor. The explicit hindsight_recall tool is filtered only with recall_tool_relative_floor.", "default": ""},
            {"key": "recall_tool_relative_floor", "description": "Also apply recall_min_relative_reranker to the hindsight_recall tool; the output then ends with one line counting the dropped lower-relevance results. recall_min_reranker never applies to the tool", "default": False},
            {"key": "recall_kanban_card_query", "description": "In Kanban workers (HERMES_KANBAN_TASK set), auto-recall with the card's title + the start of its body instead of the dispatcher's topic-free 'work kanban task <id>' message", "default": False},
            {"key": "recall_kanban_body_chars", "description": "Card-body characters appended to the title for recall_kanban_card_query (0 = title only). Longer queries dilute the reranker score", "default": _KANBAN_QUERY_BODY_CHARS},
            {"key": "recall_kanban_tags", "description": "Auto-recall tag filter for Kanban workers, replacing recall_tags there (comma-separated or list; '{tenant}' expands to the card's tenant and the tag is dropped for untenanted cards), e.g. 'project:{tenant},scope:personal'. Blank keeps recall_tags", "default": ""},
            {"key": "recall_project_aliases", "description": "Renamed project slugs for the retain/recall/reflect tools: a JSON object old -> new (e.g. {\"aperture-robotics\": \"movis\"}); each project:<old> tag in a tool call is rewritten to project:<new>", "default": {}},
            {"key": "project_registry", "description": "Path to a project registry JSON ({\"projects\": [{\"slug\", \"aliases\"}]}): the retain/recall/reflect tools rewrite a project:<alias> tag to its slug (after recall_project_aliases); only hindsight_retain also stores a registry slug the bank's project labels lack with a note instead of refusing it. Blank: only recall_project_aliases apply", "default": ""},
            {"key": "recall_kanban_tags_match", "description": "Tag matching mode for recall_kanban_tags ('any' also returns untagged memories)", "default": "any", "choices": ["any", "all", "any_strict", "all_strict"]},
            {"key": "recall_prefer_observations", "description": "When recall_types mixes observation with raw world/experience facts, drop raw facts an included observation was consolidated from (applies to auto-recall and the hindsight_recall tool)", "default": False},
            {"key": "timeout", "description": "API request timeout in seconds", "default": _DEFAULT_TIMEOUT},
            {"key": "reflect_timeout", "description": "Timeout in seconds for reflect (hindsight_reflect tool and reflect prefetch), which runs an LLM loop server-side and needs longer than recall/retain", "default": _DEFAULT_REFLECT_TIMEOUT},
            {"key": "idle_timeout", "description": "Embedded daemon idle timeout in seconds (0 disables auto-shutdown)", "default": _DEFAULT_IDLE_TIMEOUT, "when": {"mode": "local_embedded"}},
            {"key": "port_health_grace_timeout", "description": "Seconds to wait for a slow daemon /health before treating it as stale (raise on busy/low-resource hosts; blank uses the 30s default)", "default": "", "when": {"mode": "local_embedded"}},
        ] + foreign_speaker.schema_fields()

    # -- client -------------------------------------------------------------

    def _int_setting(self, key: str, env_var: str, default: int, env_default=None) -> int:
        """Config value if set (explicit 0 preserved), else env var, else default."""
        value = self._config.get(key)  # ty: ignore[missing-union-attribute]
        return _parse_int_setting(os.environ.get(env_var, env_default) if value is None else value, default)

    def _new_embedded_client(self):
        available, reason = _check_local_runtime()
        if not available:
            raise RuntimeError("Hindsight local runtime is unavailable" + (f": {reason}" if reason else ""))
        _ensure_client_dependency()
        from hindsight import HindsightEmbedded
        HindsightEmbedded.__del__ = lambda self: None
        cfg = self._config
        llm_provider = _daemon_llm_provider(cfg.get("llm_provider", ""))  # ty: ignore[missing-union-attribute]
        logger.debug("Creating HindsightEmbedded client (profile=%s, provider=%s)",
                     cfg.get("profile", "hermes"), llm_provider)  # ty: ignore[missing-union-attribute]
        self._idle_timeout = self._int_setting(
            "idle_timeout", "HINDSIGHT_IDLE_TIMEOUT", _DEFAULT_IDLE_TIMEOUT, env_default=self._idle_timeout,
        )
        kwargs = dict(profile=cfg.get("profile", "hermes"), llm_provider=llm_provider,  # ty: ignore[missing-union-attribute]
                      llm_api_key=_embedded_llm_api_key(cfg), llm_model=cfg.get("llm_model", ""),  # ty: ignore[invalid-argument-type, missing-union-attribute]
                      idle_timeout=self._idle_timeout)
        if self._llm_base_url:
            kwargs["llm_base_url"] = self._llm_base_url
        return HindsightEmbedded(**kwargs)

    def _new_cloud_client(self, timeout: float | None = None):
        _ensure_client_dependency()
        from hindsight_client import Hindsight
        kwargs = {"base_url": self._api_url, "timeout": float(timeout or self._timeout or _DEFAULT_TIMEOUT)}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        logger.debug("Creating Hindsight cloud client (url=%s, has_key=%s, timeout=%s)",
                     self._api_url, bool(self._api_key), kwargs["timeout"])
        return Hindsight(**kwargs)

    def _get_client(self):
        """Return the cached Hindsight client (created once, reused)."""
        if self._client is None:
            self._client = self._new_embedded_client() if self._mode == "local_embedded" else self._new_cloud_client()
        return self._client

    def _get_reflect_client(self):
        """Client for reflect, whose HTTP timeout is ``reflect_timeout``. The cloud client reads
        its timeout at call time, so a shared client is never retimed while recall/retain are in
        flight: a second cached client carries the reflect budget. Embedded mode (the wrapper
        owns its HTTP client) and an equal budget reuse the main client."""
        if self._mode == "local_embedded" or self._reflect_timeout == self._timeout:
            return self._get_client()
        if self._reflect_client is None:
            self._reflect_client = self._new_cloud_client(timeout=self._reflect_timeout)
        return self._reflect_client

    def _run_sync(self, coro, timeout: float | None = None):
        """Schedule *coro* on the shared loop. Effective timeout: this thread's override first
        (set by the Kanban first-turn recall so it cannot hold its slot for 120 s), then
        *timeout*, then the configured timeout. Override first because
        ``_run_hindsight_operation`` always passes *timeout* explicitly."""
        return _run_sync(coro, timeout=getattr(self._call_timeout, "value", None) or timeout or self._timeout)

    def _run_hindsight_operation(self, operation, *, reflect: bool = False):
        """Run an async client operation; for local_embedded, a stale-daemon
        connection failure recreates the client and retries once. ``reflect`` runs it
        on the reflect client with the ``reflect_timeout`` budget."""
        get_client = self._get_reflect_client if reflect else self._get_client
        timeout = self._reflect_timeout if reflect else self._timeout
        try:
            return self._run_sync(operation(get_client()), timeout=timeout)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}".lower()
            if self._mode != "local_embedded" or not any(m in text for m in _RETRIABLE_CONNECTION_MARKERS):
                raise
            logger.info("Hindsight embedded daemon appears unreachable; recreating client and retrying once: %s", exc)
            # Embedded mode: the reflect client IS the main client, so both paths rebuild _client.
            self._client = None
            self._client = client = get_client()
            return self._run_sync(operation(client), timeout=timeout)

    # -- retain writer thread + server-side visibility -------------------------

    def _ensure_writer(self) -> None:
        """Lazy-start the single retain-writer thread (tools-only providers never pay for it)."""
        if (thread := self._writer_thread) is not None and thread.is_alive():
            return
        # A previous writer may have exited after shutdown(); allow the fresh one to drain.
        self._shutting_down.clear()
        thread = spawn_context_thread(self._writer_loop, name="hindsight-writer")
        self._writer_thread = self._sync_thread = thread
        thread.start()

    def _register_atexit(self) -> None:
        """Idempotent atexit drain: a CLI exit that skips MemoryManager.shutdown_all()
        must not race interpreter teardown."""
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self._atexit_shutdown)

    def _writer_loop(self) -> None:
        """Drain the retain queue serially until the sentinel. A failing job can't
        kill the writer; task_done() always fires so queue.join() works."""
        while True:
            try:
                job = self._retain_queue.get(timeout=1.0)
            except queue.Empty:
                if self._shutting_down.is_set():
                    return
                continue
            try:
                if job is _WRITER_SENTINEL:
                    return
                job()
            except Exception as exc:
                logger.warning("Hindsight retain failed: %s", exc, exc_info=True)
            finally:
                self._retain_queue.task_done()

    def _atexit_shutdown(self) -> None:
        try:
            if not self._shutting_down.is_set():
                self.shutdown()
        except Exception as exc:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
            logger.debug("Hindsight atexit shutdown failed: %s", exc)

    def _track_retain_ops(self, retain_response, bank_id: str) -> None:
        """Record the async ``operation_id``/``operation_ids`` of an aretain_batch reply
        (pending until recall-visible). No id (older API / sync completion) leaves
        only the local queue drain as a signal."""
        raw_ids = [getattr(retain_response, "operation_id", None), *(getattr(retain_response, "operation_ids", None) or [])]
        if ids := [str(op) for op in raw_ids if op]:
            self._retain_ops_bank_id = bank_id
            with self._pending_retain_ops_lock:
                self._pending_retain_ops.update(ids)

    def _is_retain_op_complete(self, bank_id: str, op_id: str) -> bool:
        """True when a server-side retain op is done or gone (completed ops are evicted,
        so 404 = no longer pending). Transient errors -> False, caller keeps waiting."""
        from hindsight_client_api.exceptions import NotFoundException

        try:
            resp = self._run_hindsight_operation(
                lambda client: client.operations.get_operation_status(bank_id=bank_id, operation_id=op_id)
            )
        except NotFoundException:
            return True
        except Exception as exc:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
            logger.debug("Prefetch: operation status check failed for %s: %s", op_id, exc)
            return False
        return str(getattr(resp, "status", "") or "").lower() in {"completed", "failed"}

    def _wait_for_retains_drained(self, timeout: float, *, exclude_self: bool = False) -> bool:
        """Block up to *timeout* s for the last retain to become recall-visible
        (prefetch thread only, never the reply path). Two barriers on one budget:
        (1) the writer queue drains — polls ``unfinished_tasks`` rather than
        ``queue.join()`` so a wedged write can't hang the prefetch; (2) the
        server-side async ops complete (async retain returns on acceptance, not
        durability). False on timeout/shutdown."""
        deadline = None if timeout <= 0 else time.monotonic() + timeout
        expired = lambda: deadline is not None and time.monotonic() >= deadline
        # A writer job waiting here is itself an unfinished task; count it out.
        pending_floor = 1 if exclude_self else 0
        while self._retain_queue.unfinished_tasks > pending_floor:
            if self._shutting_down.is_set():
                return False
            if expired():
                logger.debug("Prefetch: retain drain timed out after %.1fs (%d pending)",
                             timeout, self._retain_queue.unfinished_tasks)
                return False
            time.sleep(0.05)
        return self._wait_for_server_retain_ops(expired, timeout)

    def _wait_for_server_retain_ops(self, _expired: Callable[[], bool], timeout: float) -> bool:
        """Poll tracked async retain ops until complete or *_expired()* (deadline
        predicate). Ops still pending at the deadline are DROPPED: keeping them
        would let a permanently failing status endpoint burn the full timeout on
        EVERY later prefetch (a per-turn latency penalty via prefetch()'s bounded
        join). Trades a possibly-stale recall for liveness; WARNING once per prefetch."""
        while True:
            with self._pending_retain_ops_lock:
                bank_id = self._retain_ops_bank_id or self._bank_id
                pending = list(self._pending_retain_ops)
            if not pending:
                return True
            if self._shutting_down.is_set():
                return False
            done: set[str] = set()
            for op_id in pending:
                if self._shutting_down.is_set():
                    return False
                if _expired():
                    break
                if self._is_retain_op_complete(bank_id, op_id):
                    done.add(op_id)
            with self._pending_retain_ops_lock:
                self._pending_retain_ops.difference_update(done)
                if not self._pending_retain_ops:
                    return True
                dropped = len(self._pending_retain_ops) if _expired() else 0
                if dropped:
                    self._pending_retain_ops.clear()
            if dropped:
                logger.warning("Prefetch: server retain visibility timed out after %.1fs; "
                               "dropping %d unresolved op(s) so later prefetches stay "
                               "bounded (recall may miss the just-completed turn)", timeout, dropped)
                return False
            time.sleep(self._RETAIN_OP_POLL_INTERVAL_S)

    # -- retain target -----------------------------------------------------------

    def _resolve_retain_target(self, fallback_document_id: str) -> tuple[str, str | None]:
        """(document_id, update_mode) from live API capability: >= 0.5.0 reuses the
        stable session-scoped id with ``update_mode='append'``; older APIs get
        *fallback_document_id* (per-process unique) and no update_mode — the only
        way the resume-overwrite fix works there. The /version probe targets the
        embedded client's dynamic per-profile port when running, else api_url.
        """
        url = getattr(self._client, "url", None) if self._mode == "local_embedded" else None
        probe_url = str(url) if url else (self._api_url or "")
        if self._session_id and _check_api_supports_update_mode_append(probe_url, self._api_key):
            return self._session_id, "append"
        return fallback_document_id, None

    # -- lifecycle ---------------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = str(session_id or "").strip()
        self._parent_session_id = str(kwargs.get("parent_session_id", "") or "").strip()
        # Status channel for the retain indicator (recall reports via recall_status()).
        if callable(kwargs.get("status_callback")):
            self._status_callback = kwargs["status_callback"]
        # Gated presentation for automatic startup warnings (agent._emit_warning on CLI).
        self._warning_callback = kwargs.get("warning_callback") if callable(kwargs.get("warning_callback")) else None
        self._platform = str(kwargs.get("platform") or "cli")
        # "primary" | "cron" | "subagent" | "flush" (agent_init._memory_provider_init_kwargs);
        # older callers omit it, and they only ever ran interactive sessions.
        self._agent_context = str(kwargs.get("agent_context") or "primary").strip().lower()
        # session_id stays in tags (unless retain_lineage_tags=false) so processes for one
        # session remain filterable together.
        self._document_id = _mint_document_id(self._session_id)
        _maybe_upgrade_client()

        self._config = cfg = _load_config()
        for name in _SESSION_KWARGS:
            setattr(self, f"_{name}", str(kwargs.get(name) or "").strip())
        self._turn_index = self._last_retained_turn_count = 0
        self._session_turns = []
        foreign_speaker.clear_latch(self)
        self._handed_hermes_home = str(kwargs.get("hermes_home") or "").strip()
        self._session_assistant_texts = _lookup_session_assistant_texts(
            self._handed_hermes_home, self._session_id
        )
        self._first_user_line = self._last_turn_at = ""
        self._mode = cfg.get("mode", "cloud")
        self._timeout = self._int_setting("timeout", "HINDSIGHT_TIMEOUT", _DEFAULT_TIMEOUT)
        self._reflect_timeout = self._int_setting("reflect_timeout", "HINDSIGHT_REFLECT_TIMEOUT",
                                                  _DEFAULT_REFLECT_TIMEOUT)
        self._idle_timeout = self._int_setting("idle_timeout", "HINDSIGHT_IDLE_TIMEOUT", _DEFAULT_IDLE_TIMEOUT)
        if self._mode == "local":  # legacy alias
            self._mode = "local_embedded"
        if self._mode == "local_embedded":
            # Must precede the daemon_embed_manager import, which reads it at import time.
            _export_port_health_grace_timeout(cfg)
            available, reason = _check_local_runtime()
            if not available:
                logger.warning("Hindsight local mode disabled because its runtime could not be imported: %s.%s",
                               reason, _local_runtime_hint(reason))
                self._mode = "disabled"
                return
        self._apply_connection_settings(cfg)
        self._apply_retain_settings(cfg)
        self._apply_recall_settings(cfg)

        client_version = "unknown"
        with contextlib.suppress(Exception):
            from importlib.metadata import version as pkg_version
            client_version = pkg_version("hindsight-client")
        logger.info("Hindsight initialized: mode=%s, api_url=%s, bank=%s, budget=%s, memory_mode=%s, prefetch_method=%s, client=%s",
                    self._mode, self._api_url, self._bank_id, self._budget, self._memory_mode, self._prefetch_method, client_version)
        if self._bank_id_template:
            logger.debug("Hindsight bank resolved from template %r: profile=%s workspace=%s platform=%s user=%s -> bank=%s",
                         self._bank_id_template, self._agent_identity, self._agent_workspace,  # ty: ignore[missing-attribute]
                         self._platform, self._user_id, self._bank_id)  # ty: ignore[missing-attribute]
        logger.debug("Hindsight config: auto_retain=%s, auto_recall=%s, retain_every_n=%d, "
                     "retain_async=%s, retain_context=%s, recall_max_tokens=%d, recall_max_input_chars=%d, tags=%s, recall_tags=%s, "
                     "agent_context=%s, retain_contexts=%s, retain_kanban_workers=%s, retain_lineage_tags=%s, "
                     "auto_retain_skip_sources=%s, auto_retain_blocked=%s",
                     self._auto_retain, self._auto_recall, self._retain_every_n_turns,
                     self._retain_async, self._retain_context, self._recall_max_tokens, self._recall_max_input_chars,
                     self._tags, self._recall_tags, self._agent_context, list(self._retain_contexts),
                     self._retain_kanban_workers, self._retain_lineage_tags,
                     list(self._auto_retain_skip_sources), self._auto_retain_block_reason)

        if self._mode == "local_embedded":
            self._start_embedded_daemon()

    def _apply_connection_settings(self, cfg: dict) -> None:
        """Endpoint, bank and mode selectors from *cfg* (env fallbacks where documented)."""
        self._api_key = _cloud_api_key(cfg)
        default_url = _DEFAULT_LOCAL_URL if self._mode in {"local_embedded", "local_external"} else _DEFAULT_API_URL
        self._api_url = cfg.get("api_url") or get_secret("HINDSIGHT_API_URL", "") or default_url
        self._llm_base_url = cfg.get("llm_base_url", "")

        banks = cfg_get(cfg, "banks", "hermes", default={})
        self._bank_id_template = cfg.get("bank_id_template", "") or ""
        self._bank_id = _resolve_bank_id_template(
            self._bank_id_template,
            fallback=cfg.get("bank_id") or banks.get("bankId", "hermes"),
            profile=self._agent_identity, workspace=self._agent_workspace,  # ty: ignore[missing-attribute]
            platform=self._platform, user=self._user_id, session=self._session_id,  # ty: ignore[missing-attribute]
        )
        budget = cfg.get("recall_budget") or cfg.get("budget") or banks.get("budget", "mid")
        self._budget = budget if budget in _VALID_BUDGETS else "mid"
        memory_mode = cfg.get("memory_mode", "hybrid")
        self._memory_mode = memory_mode if memory_mode in _SYSTEM_PROMPT_TAILS else "hybrid"
        prefetch_method = cfg.get("recall_prefetch_method") or cfg.get("prefetch_method", "recall")
        self._prefetch_method = prefetch_method if prefetch_method in {"recall", "reflect"} else "recall"
        self._bank_mission = cfg.get("bank_mission", "")
        self._bank_retain_mission = cfg.get("bank_retain_mission") or None

    def _apply_retain_settings(self, cfg: dict) -> None:
        def _cfg_or_env(key: str, env_var: str, default: str = "") -> Any:
            # The env half is the same per-profile value ``_load_config`` resolves through the scope;
            # a raw read here handed a multiplexed secondary the DEFAULT profile's retain shaping back.
            return cfg.get(key) or _scoped_setting(env_var, default)

        self._retain_tags = _normalize_retain_tags(_cfg_or_env("retain_tags", "HINDSIGHT_RETAIN_TAGS"))
        self._tags = self._retain_tags or None
        self._observation_scopes = _normalize_observation_scopes(
            _cfg_or_env("observation_scopes", "HINDSIGHT_RETAIN_OBSERVATION_SCOPES"))
        self._retain_source = str(_cfg_or_env("retain_source", "HINDSIGHT_RETAIN_SOURCE", _DEFAULT_RETAIN_SOURCE)).strip()
        self._retain_user_prefix = str(_cfg_or_env("retain_user_prefix", "HINDSIGHT_RETAIN_USER_PREFIX", "User")).strip() or "User"
        self._retain_assistant_prefix = (
            str(_cfg_or_env("retain_assistant_prefix", "HINDSIGHT_RETAIN_ASSISTANT_PREFIX", "Assistant")).strip()
            or "Assistant"
        )
        self._apply_retain_policy(cfg)
        self._auto_retain_block_reason = self._resolve_auto_retain_block()

    def _apply_retain_policy(self, cfg: dict) -> None:
        """Pure-config retain knobs (no env/secret reads; ``{}`` yields the defaults)."""
        self._auto_retain = cfg.get("auto_retain", True)
        self._retain_every_n_turns = max(1, int(cfg.get("retain_every_n_turns", 1)))
        self._retain_context = cfg.get("retain_context", _RETAIN_CONTEXT_DEFAULT)
        self._retain_async = cfg.get("retain_async", True)
        # On by default so the user SEES memory working whether or not the model
        # mentions it; off switch for customer-facing agents (recall_indicator too).
        self._retain_indicator = bool(cfg.get("retain_indicator", True))
        # The next turn's warm prefetch could read BEFORE an async retain is
        # recall-visible; when True it first waits (bounded, off the reply path)
        # for the queue to drain AND the server-side op(s) to complete.
        self._prefetch_waits_for_retain = cfg.get("prefetch_waits_for_retain", True)
        self._prefetch_retain_drain_timeout = float(cfg.get("prefetch_retain_drain_timeout", 10.0))
        # Writer controls. Every default reproduces the pre-switch behaviour: primary AND cron
        # sessions retain, Kanban workers retain, and turns carry session:/parent: lineage tags.
        self._retain_contexts = _normalize_retain_contexts(cfg.get("retain_contexts"))
        self._retain_kanban_workers = _parse_bool_setting(cfg.get("retain_kanban_workers"), True)
        self._auto_retain_skip_sources = _normalize_skip_sources(cfg.get("auto_retain_skip_sources"))
        foreign_speaker.apply_config(self, cfg)
        # Each distinct tag set is its own consolidation scope on the server, so per-session tags
        # keep conversation facts from ever consolidating with each other. session_id and
        # parent_session_id stay in the item metadata either way.
        self._retain_lineage_tags = _parse_bool_setting(cfg.get("retain_lineage_tags"), True)
        # Bank-side strategy name for hindsight_retain tool items; set, those items also carry the
        # agent-note envelope. Blank/absent sends neither (items as before the key existed).
        self._tool_retain_strategy = str(cfg.get("tool_retain_strategy") or "").strip() or None
        self._auto_retain_block_reason: str | None = None
        self._server_llm_provider = str(cfg.get("server_llm_provider") or "").strip().lower() or None

    def _resolve_auto_retain_block(self) -> str | None:
        """Why auto-retain is off for this whole process/session, or None. Evaluated once at
        initialize(): agent context, process env and a session's client env (frozen at
        ``session.create``) do not change over a provider's life. The kill switch is on when the
        process running the turn OR the shell client that started the session (a ``hermes chat``
        turn runs in the shared gateway) sets it false; either alone would miss the other."""
        from agent.session_client_env import session_env

        if not (_parse_bool_setting(os.environ.get(_AUTO_RETAIN_KILL_SWITCH_ENV), True)
                and _parse_bool_setting(session_env(_AUTO_RETAIN_KILL_SWITCH_ENV), True)):
            return f"{_AUTO_RETAIN_KILL_SWITCH_ENV}=0 kill switch"
        if self._agent_context not in self._retain_contexts:
            return f"agent_context={self._agent_context!r} not in retain_contexts {list(self._retain_contexts)}"
        if not self._retain_kanban_workers and (task := os.environ.get(_KANBAN_TASK_ENV, "").strip()):
            return f"Kanban worker ({_KANBAN_TASK_ENV}={task}) with retain_kanban_workers=false"
        if self._auto_retain_skip_sources and (src := self._session_source()) in self._auto_retain_skip_sources:
            return f"session source {src!r} in auto_retain_skip_sources"
        return None

    def _policy_egress_block(self, kind: str, log: str = "") -> str | None:
        """data_class_gate's verdict for *kind*; per call, since the gateway binds the class per turn."""
        return policy_egress_block(kind, current_data_class, self._mode, self._server_llm_provider, log=log)

    def _session_source(self) -> str:
        """This session's ``sessions.source``: the frozen launch policy of a gateway-owned turn (a
        ``hermes chat -q`` runs as platform ``cli`` there), else the process's own label (``oneshot``
        for an in-process ``-q``)."""
        try:
            from gateway.session_policy import active_policy
        except ImportError:  # install without the gateway package: no owner-bound session
            policy = None
        else:
            policy = active_policy()
        if policy is not None:
            return str(policy.source or "").lower()
        from agent.session_source import session_source_for
        return session_source_for(self._platform).lower()

    def _apply_recall_settings(self, cfg: dict) -> None:
        """Recall knobs are pure config too (``{}`` yields the defaults)."""
        self._recall_tags = cfg.get("recall_tags") or None
        self._recall_tags_match = cfg.get("recall_tags_match", "any")
        self._auto_recall = cfg.get("auto_recall", True)
        self._recall_kanban_workers = _parse_bool_setting(cfg.get("recall_kanban_workers"), True)
        # Parent-side recall handed to delegate_task children (they run with no provider).
        self._recall_delegate_children = _parse_bool_setting(cfg.get("recall_delegate_children"), True)
        self._recall_delegate_max_items = max(0, _parse_int_setting(cfg.get("recall_delegate_max_items"), 8))
        self._recall_sync = bool(cfg.get("recall_sync", False))
        self._recall_max_tokens = int(cfg.get("recall_max_tokens", 4096))
        self._recall_max_input_chars = int(cfg.get("recall_max_input_chars", 800))
        # None -> observation-only (Hindsight's consolidated, deduplicated layer; raw
        # world/experience facts re-ship the evidence they summarize and burn the
        # recall_max_tokens budget); a comma-separated string is accepted for parity
        # with recall_tags; an explicit list broadens or disables the filter.
        configured_types = cfg.get("recall_types")
        if isinstance(configured_types, str):
            self._recall_types = [t.strip() for t in configured_types.split(",") if t.strip()]
        else:
            self._recall_types = list([] if configured_types is None else configured_types) or ["observation"]
        self._recall_prompt_preamble = cfg.get("recall_prompt_preamble", "")
        self._recall_indicator = bool(cfg.get("recall_indicator", True))
        # Opt-in: prefix each auto-recalled fact with its date plus one "newer supersedes older" line.
        self._recall_show_dates = _parse_bool_setting(cfg.get("recall_show_dates"), False)
        self._recall_state_lines = state_lines.parse_mode(cfg.get("recall_state_lines"))  # off|shadow|on
        # Auto-recall abstention: a server-side reranker floor (min_scores.reranker) so an
        # off-topic turn injects nothing instead of the top-N zero-score results. None = no floor.
        self._recall_min_reranker = _parse_score_floor(cfg.get("recall_min_reranker"))
        # Relative floor: keep auto-recall items scoring >= this fraction of the turn's best
        # reranker score, cutting the weak tail behind one strong hit. None/0 = off.
        self._recall_min_relative_reranker = _parse_score_floor(cfg.get("recall_min_relative_reranker"))
        self._recall_tool_relative_floor = _parse_bool_setting(cfg.get("recall_tool_relative_floor"), False)
        self._recall_prefer_observations = _parse_bool_setting(cfg.get("recall_prefer_observations"), False)
        # Kanban-worker auto-recall (Retrieval·W2). Both default off: today's query and filter.
        self._recall_kanban_card_query = _parse_bool_setting(cfg.get("recall_kanban_card_query"), False)
        self._recall_kanban_body_chars = max(
            0, _parse_int_setting(cfg.get("recall_kanban_body_chars"), _KANBAN_QUERY_BODY_CHARS))
        self._recall_kanban_tag_templates = _normalize_retain_tags(cfg.get("recall_kanban_tags"))
        self._recall_kanban_tags_match = cfg.get("recall_kanban_tags_match") or "any"
        self._kanban_recall: tuple[str, list[str]] | None = None  # resolved lazily, once
        self._kanban_card_title = ""  # cached with _kanban_recall from the same card read
        # One first-turn recall per worker process even when recall_kanban_workers=false
        # (t_b765c677): host-wide flock slots bound the concurrent rerank load of spawn bursts.
        self._recall_kanban_first_turn = _parse_bool_setting(cfg.get("recall_kanban_first_turn"), False)
        prefixes = cfg.get("recall_kanban_skip_prefixes", "critique/")
        self._recall_kanban_skip_prefixes = tuple(
            _normalize_retain_tags(prefixes if prefixes is not None else ""))
        self._recall_kanban_slots = max(1, _parse_int_setting(cfg.get("recall_kanban_slots"), 1))
        self._recall_kanban_slot_wait_s = _parse_float_setting(cfg.get("recall_kanban_slot_wait_s"), 20.0)
        self._recall_kanban_recall_timeout_s = _parse_float_setting(
            cfg.get("recall_kanban_recall_timeout_s"), 10.0)
        self._recall_kanban_max_tokens = max(0, _parse_int_setting(cfg.get("recall_kanban_max_tokens"), 0))
        # Tool-call tag hygiene: renamed project slugs, and the bank's project label values
        # (fetched lazily on the first tagged tool call, cached; None = unknown -> no check).
        self._recall_project_aliases = _normalize_project_aliases(cfg.get("recall_project_aliases"))
        self._project_slugs_cache: tuple[float, frozenset | None] | None = None
        self._project_registry = str(cfg.get("project_registry") or "").strip()

    def _kanban_first_turn_mode(self) -> bool:
        """True in a Kanban worker whose automatic recall is limited to its first turn."""
        return (self._recall_kanban_first_turn and not self._recall_kanban_workers
                and bool(os.environ.get(_KANBAN_TASK_ENV, "").strip()))

    def _kanban_recall_context(self) -> tuple[str, list[str]]:
        """``(card query, recall tags)`` for a Kanban worker process, ``("", [])`` otherwise or
        when the knobs are off. Resolved on first auto-recall and cached: the card a worker
        serves never changes over the process's life. A card that cannot be read degrades to
        today's behaviour (turn text, recall_tags), never to a failed recall. The card title is
        cached alongside (``_kanban_card_title``) for the first-turn skip-prefix check."""
        if self._kanban_recall is not None:
            return self._kanban_recall
        query, tags = "", []
        task_id = os.environ.get(_KANBAN_TASK_ENV, "").strip()
        # First-turn mode always queries with the card: the dispatcher's turn text is topic-free.
        card_query = self._recall_kanban_card_query or self._kanban_first_turn_mode()
        if task_id and (card_query or self._recall_kanban_tag_templates):
            tenant = os.environ.get(_KANBAN_TENANT_ENV, "").strip()
            task = None
            if card_query or not tenant:
                try:
                    from hermes_cli import kanban_db as kb
                    from hermes_cli.kanban_db_connect import connect_closing

                    with connect_closing() as conn:
                        task = kb.get_task(conn, task_id)
                except Exception as exc:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
                    logger.debug("Hindsight: could not read Kanban card %s for recall: %s", task_id, exc)
            if task is not None:
                tenant = tenant or str(getattr(task, "tenant", "") or "").strip()
                self._kanban_card_title = str(getattr(task, "title", "") or "")
                if card_query:
                    query = _kanban_recall_query(task.title, task.body, self._recall_kanban_body_chars)
            tags = _kanban_recall_tags(self._recall_kanban_tag_templates, tenant)
            logger.debug("Hindsight: Kanban recall for %s: query_len=%d tags=%s", task_id, len(query), tags)
        self._kanban_recall = (query, tags)
        return self._kanban_recall

    def _start_embedded_daemon(self) -> None:
        """Start the embedded daemon on a background thread (Rich output -> log file)."""
        # PostgreSQL's initdb refuses root; without this guard the start thread
        # retries forever, reloading embedding models (~958MB RAM, ~33% CPU)
        # with no user-visible error.
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            msg = ("Hindsight local_embedded mode cannot run as root "
                   "(PostgreSQL initdb refuses root). Skipping the embedded "
                   "memory daemon. Run Hermes as a non-root user, or switch "
                   "to cloud / local_external mode via 'hermes memory setup'.")
            logger.warning(msg)
            # Surface to the terminal too — a daemon that never starts would otherwise fail silently and
            # the user would only see Hermes get sluggish (issue #13125). This is an automatic
            # startup diagnostic: it goes through the agent's gated warning sink when wired,
            # otherwise through the shared render boundary; the log line above never does.
            with contextlib.suppress(Exception):
                cb = getattr(self, "_warning_callback", None)
                if cb is not None:
                    cb(msg)
                else:
                    from gateway.warning_notifications import render_notification
                    render_notification(lambda: print(f"  ⚠ {msg}", file=sys.stderr, flush=True),
                                        platform=getattr(self, "_platform", "cli"))
            self._mode = "disabled"
            return
        spawn_context_thread(self._daemon_start_worker, name="hindsight-daemon-start").start()

    def _daemon_start_worker(self) -> None:
        import traceback
        log_path = get_hermes_home() / "logs" / "hindsight-embed.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def _log(text: str) -> None:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text)

        try:
            # Rich console -> our log file (redirecting global fds would capture other threads).
            import hindsight_embed.daemon_embed_manager as dem
            from rich.console import Console
            dem.console = Console(file=open(log_path, "a", encoding="utf-8"), force_terminal=False)

            client = self._get_client()
            profile = self._config.get("profile", "hermes")  # ty: ignore[missing-union-attribute]
            # Profile .env out of sync with config -> rewrite and restart a running daemon.
            # Fail-closed on key material: when this process holds no key (no secret
            # scope on this thread) but the file does, a rewrite would destroy the
            # only key copy the daemon subprocess can read. Skip the write AND the
            # stop: restarting the daemon now would boot it keyless, which is the
            # exact outage this guards against. _get_client() above already passed
            # whatever key WAS available into the in-process client kwargs.
            if _load_simple_env(_embedded_profile_env_path(self._config)) != _build_embedded_profile_env(self._config):  # ty: ignore[invalid-argument-type]
                if _may_rewrite_profile_env(self._config):  # ty: ignore[invalid-argument-type]
                    _materialize_embedded_profile_env(self._config)  # ty: ignore[invalid-argument-type]
                    if client._manager.is_running(profile):
                        _log("\n=== Config changed, restarting daemon ===\n")
                        client._manager.stop(profile)
                else:
                    logger.warning(
                        "Hindsight profile env for %r holds an LLM API key this process cannot see "
                        "(no secret scope); leaving the file untouched so the daemon keeps its key.",
                        profile)
                    _log("\n=== Profile env has a key this process cannot see; left untouched ===\n")
            client._ensure_started()
            _log("\n=== Daemon started successfully ===\n")
        except Exception as e:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
            _log(f"\n=== Daemon startup failed: {e} ===\n" + traceback.format_exc())

    def system_prompt_block(self) -> str:
        mode = self._memory_mode if self._memory_mode in _SYSTEM_PROMPT_TAILS else "hybrid"
        label = "" if mode == "hybrid" else f" ({mode} mode)"
        return f"# Hindsight Memory\nActive{label}. Bank: {self._bank_id}, budget: {self._budget}.\n{_SYSTEM_PROMPT_TAILS[mode]}"

    # -- recall ------------------------------------------------------------------

    def _recall_disabled(self) -> bool:
        """Guards shared by the async and synchronous recall paths. A pure read (prefetch calls
        it twice per sync turn): the first-turn recall marks itself done in its own path."""
        kanban_off = not self._recall_kanban_workers and os.environ.get(_KANBAN_TASK_ENV, "").strip()
        why = ("tools-only mode" if self._memory_mode == "tools" else "auto_recall disabled" if not self._auto_recall
               else "Kanban worker auto-recall disabled"
               if kanban_off and not self._recall_kanban_first_turn
               else "Kanban worker first-turn recall already ran"
               if kanban_off and self._kanban_first_turn_done
               else "shutting down" if self._shutting_down.is_set() else None)
        if why:
            logger.debug("Prefetch: skipped (%s)", why)
        return why is not None

    @contextlib.contextmanager
    def _kanban_recall_slot(self):
        """Yield True while holding one of ``recall_kanban_slots`` host-wide flock slots, False
        when none frees up within ``recall_kanban_slot_wait_s``. The lock files live under the
        Hermes ROOT (not the profile home) so workers of every profile share the same slots.
        The kernel drops a flock when its process dies, so a crashed worker never holds one."""
        try:
            import fcntl
        except ImportError:  # no flock (Windows): no host-wide bound, recall unthrottled
            yield True
            return
        try:
            lock_dir = get_default_hermes_root() / "hindsight" / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.info("Kanban first-turn recall skipped: lock dir unavailable (%s)", exc)
            yield False
            return
        deadline = time.monotonic() + self._recall_kanban_slot_wait_s
        held = None
        while held is None:
            for i in range(self._recall_kanban_slots):
                fd = os.open(lock_dir / f"kanban-recall-{i}.lock", os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    os.close(fd)
                    continue
                held = fd
                break
            if held is None:
                if time.monotonic() >= deadline or self._shutting_down.is_set():
                    break
                time.sleep(0.25)
        if held is None:
            yield False
            return
        try:
            yield True
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(held, fcntl.LOCK_UN)
            os.close(held)

    def _kanban_first_turn_recall(self, query: str) -> tuple[str, int]:
        """The one automatic recall of a ``recall_kanban_first_turn`` worker. Marked done before
        anything else, so a skip (prefix, no slot) or a failed/slow recall is never retried."""
        self._kanban_first_turn_done = True
        self._kanban_recall_context()  # one cached card read: query, tags and title
        title = self._kanban_card_title
        if any(title.startswith(prefix) for prefix in self._recall_kanban_skip_prefixes):
            logger.debug("Kanban first-turn recall skipped: title prefix (%s)", title[:60])
            return "", 0
        with self._kanban_recall_slot() as got:
            if not got:
                logger.info("Kanban first-turn recall skipped: no slot")
                return "", 0
            # Bound the call itself: the manager's join timeout does not stop this thread, and a
            # hung request would otherwise hold the slot for the full API timeout (120 s).
            self._call_timeout.value = self._recall_kanban_recall_timeout_s or None
            try:
                return self._do_recall(query, "kanban_first", max_tokens=self._recall_kanban_max_tokens)
            finally:
                self._call_timeout.value = None

    def _recall(self, query: str, *, auto: bool = False, overrides: dict | None = None, max_tokens: int = 0) -> list:
        """One recall. *auto* marks the injected auto-recall path, the only one the
        ``recall_min_reranker`` floor applies to: an explicit hindsight_recall is a
        deliberate search whose relevance the model judges itself, and the reranker's
        absolute scores are not calibrated across queries (the tool's opt-in relative
        floor, ``recall_tool_relative_floor``, runs in ``_tool_recall``). *max_tokens* (0 = the
        configured ``recall_max_tokens``) is the Kanban first-turn cap."""
        if self._policy_egress_block("recall", log="Recall"):
            return []
        kwargs: dict = {"bank_id": self._bank_id, "query": query, "budget": self._budget, "max_tokens": max_tokens or self._recall_max_tokens}
        kanban_tags = self._kanban_recall_context()[1] if auto else []
        if kanban_tags:
            kwargs.update(tags=kanban_tags, tags_match=self._recall_kanban_tags_match)
        elif self._recall_tags:
            kwargs.update(tags=self._recall_tags, tags_match=self._recall_tags_match)
        if self._recall_types:
            kwargs["types"] = self._recall_types
        # Per-call tool overrides (tags + tags_match, types) replace the configured ones; a
        # tag_groups override replaces the configured tags too (the server ANDs the two).
        if overrides and "tag_groups" in overrides:
            kwargs.pop("tags", None)
            kwargs.pop("tags_match", None)
        kwargs.update(overrides or {})
        # Only sent when enabled, so default requests stay byte-identical (and older
        # clients without these kwargs keep working).
        if self._recall_prefer_observations:
            kwargs["prefer_observations"] = True
        if auto and self._recall_min_reranker is not None:
            kwargs["min_scores"] = {"reranker": self._recall_min_reranker}
        resp = self._run_hindsight_operation(lambda client: client.arecall(**kwargs))
        results = resp.results or []
        if auto and self._recall_min_relative_reranker:
            results = _apply_relative_floor(results, self._recall_min_relative_reranker)
        # Fail-open append of the surfaced ids; the nightly dream's age review reads them (recall_log.py).
        log_recalled(results, query)
        return results

    def _reflect(self, query: str, overrides: dict | None = None) -> str | None:
        if self._policy_egress_block("reflect", log="Prefetch"):  # the reflect tool is refused earlier
            return None
        resp = self._run_hindsight_operation(
            lambda client: client.areflect(bank_id=self._bank_id, query=query, budget=self._budget,
                                           **(overrides or {})),
            reflect=True,
        )
        return resp.text

    def _do_recall(self, query: str, where: str = "auto", max_tokens: int = 0) -> tuple[str, int]:
        """One recall/reflect for *query* (background prefetch and ``recall_sync`` paths)
        -> (text, memory count); the count is 0 for reflect (synthesis) and on error.
        *where* labels the block for ``recall_state_lines`` (auto | kanban_first)."""
        # A Kanban worker's turns all serve one card; its title/body is the topic.
        query = self._kanban_recall_context()[0] or query
        if self._recall_max_input_chars:
            query = query[:self._recall_max_input_chars]
        try:
            if self._prefetch_method == "reflect":
                logger.debug("Recall: calling reflect (bank=%s, query_len=%d)", self._bank_id, len(query))
                return self._reflect(query) or "", 0
            logger.debug("Recall: calling recall (bank=%s, query_len=%d, budget=%s)",
                         self._bank_id, len(query), self._budget)
            results = self._recall(query, auto=True, max_tokens=max_tokens)
            logger.debug("Recall: returned %d results", len(results))
            served = [r for r in results if getattr(r, "text", None)]
            text = state_lines.decorate(self._recall_state_lines, where, query, served, lambda marks: (
                self._render_recall_lines(_format_recall_lines(served, self._recall_show_dates, marks))))
            return text, len(results)
        except Exception as e:
            # INFO (not debug): a turn with no memory block needs a logged cause at the default level.
            logger.info("Hindsight recall failed: %s", e)
            logger.debug("Hindsight recall failure detail", exc_info=True)
            return "", 0

    def _render_recall_lines(self, lines: list) -> str:
        """Join injected bullet lines; with ``recall_show_dates`` the dated-facts header leads them."""
        if not lines:
            return ""
        body = "\n".join(lines)
        return f"{_DATED_RECALL_HEADER}\n{body}" if self._recall_show_dates else body

    def _finish_prefetch(self, result: str, count: int) -> str:
        """Record indicator state (cleared on empty turns, never a stale count); format the block."""
        self._last_recall_returned, self._last_recall_count = bool(result), count if result else 0
        if not result:
            logger.debug("Prefetch: no results available")
            return ""
        logger.debug("Prefetch: returning %d chars of context", len(result))
        header = self._recall_prompt_preamble or (
            "# Hindsight Memory (persistent cross-session context)\n"
            "Use this to answer questions about the user and prior sessions. "
            "Do not call tools to look up information that is already present here."
        )
        return f"{header}\n\n{result}"

    def delegation_context(self, query: str) -> str:
        """Parent-side recall on a delegate_task child's goal for its system prompt (the child itself
        has no provider). Recalls on *query* as given — never the Kanban card text — and ignores
        ``recall_kanban_workers`` (that opt-out is per-turn latency; this is one recall per child).
        Leaves ``_prefetch_result`` and the recall indicator untouched."""
        why = ("tools-only mode" if self._memory_mode == "tools" else "auto_recall disabled" if not self._auto_recall
               else "recall_delegate_children disabled" if not self._recall_delegate_children
               else "recall_delegate_max_items is 0" if self._recall_delegate_max_items <= 0
               else "shutting down" if self._shutting_down.is_set() else None)
        if why or not query or not query.strip():
            logger.debug("Delegation recall: skipped (%s)", why or "empty query")
            return ""
        if self._recall_max_input_chars:
            query = query[:self._recall_max_input_chars]
        try:
            results = self._recall(query, auto=True)
        except Exception as e:
            # Fail-open by contract (memory never blocks a child spawn), but loud: exact error + traceback.
            logger.warning("Hindsight delegation recall failed; child gets no block: %r", e, exc_info=True)
            return ""
        lines = _format_recall_lines(results, self._recall_show_dates)[:self._recall_delegate_max_items]
        if not lines:
            return ""
        # Not the per-turn preamble: that one says "do not call tools to look things up", which a
        # child debugging or auditing must remain free to do.
        header = "# Hindsight Memory (recalled by the parent agent for this task's goal)"
        return header + "\n\n" + self._render_recall_lines(lines)

    def _join_prefetch(self, timeout: float, *, log: bool = False) -> None:
        if not (self._prefetch_thread and self._prefetch_thread.is_alive()):
            return
        if log:
            logger.debug("Prefetch: waiting for background thread to complete")
        self._prefetch_thread.join(timeout=timeout)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._recall_disabled():
            return self._finish_prefetch("", 0)
        # recall_kanban_first_turn: the worker's one recall runs synchronously on its first
        # prefetch in either recall_sync mode (no background result exists for turn 1).
        if self._kanban_first_turn_mode():
            return self._finish_prefetch(*self._kanban_first_turn_recall(query))
        # Opt-in: recall synchronously against the *current* message so the
        # injected memories match this turn's query, not the previous turn's.
        # See NousResearch/hermes-agent#5820.
        if self._recall_sync:
            return self._finish_prefetch(*(("", 0) if self._recall_disabled() else self._do_recall(query)))
        # Default: the background worker's result for the previous turn (capped join).
        self._join_prefetch(3.0, log=True)
        with self._prefetch_lock:
            result, count = self._prefetch_result, self._prefetch_count
            self._prefetch_result, self._prefetch_count = "", 0
        return self._finish_prefetch(result, count)

    def recall_status(self) -> Optional[RecallStatus]:
        """Count injected by the last prefetch; None if nothing injected or ``recall_indicator=false``."""
        if not self._recall_indicator or not self._last_recall_returned:
            return None
        return RecallStatus(provider_label="Hindsight", count=self._last_recall_count, glyph=_HINDSIGHT_GLYPH)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        # Sync mode recalls live each turn — nothing to prime in the background. A first-turn
        # Kanban worker never primes either: its one recall belongs to turn 1, not the next turn.
        if self._recall_sync or self._recall_disabled() or self._kanban_first_turn_mode():
            return

        def _run():
            # Wait (bounded, off the reply path) for the just-completed turn's
            # retain to be recall-visible so the warmed context includes it.
            if self._prefetch_waits_for_retain:
                self._wait_for_retains_drained(self._prefetch_retain_drain_timeout)
            text, count = self._do_recall(query)
            if text:
                with self._prefetch_lock:
                    self._prefetch_result, self._prefetch_count = text, count

        self._prefetch_thread = spawn_context_thread(_run, name="hindsight-prefetch")
        self._prefetch_thread.start()

    # -- retain ------------------------------------------------------------------

    def _build_turn_messages(self, user_content: str, assistant_content: str) -> list[dict[str, str]]:
        now = _event_timestamp()  # one turn -> both messages share the event timestamp
        self._last_turn_at = now
        if not self._first_user_line:
            self._first_user_line = first_line(user_content)
        user_content = _collapse_repeated_reply_quote(
            user_content, self._session_assistant_texts, self._handed_hermes_home
        )
        # Kept across append-mode retains (which clear _session_turns) so a reply to any earlier
        # turn of this session is recognised; reset on session switch.
        self._session_assistant_texts.append(_normalize_for_quote_match(str(assistant_content or "")))
        del self._session_assistant_texts[:-_SESSION_ASSISTANT_TEXTS_MAX]
        return [{"role": role, "content": f"{prefix}: {content}", "timestamp": now} for role, prefix, content in
                (("user", self._retain_user_prefix, user_content), ("assistant", self._retain_assistant_prefix, assistant_content))]

    def _build_metadata(self, *, message_count: int, turn_index: int) -> dict[str, str]:
        metadata: dict[str, str] = {
            # UTC write/audit time (event time lives on the item timestamp).
            "retained_at": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "message_count": str(message_count),
            "turn_index": str(turn_index),
        }
        if self._retain_source:
            metadata["source"] = self._retain_source
        metadata.update({name: value for name in _METADATA_ATTRS if (value := getattr(self, f"_{name}"))})
        return metadata

    def _envelope_home(self) -> str:
        """Profile home for the title lookup: the caller-bound context override, else the home
        handed to initialize(). Never ``os.environ`` (plugins/AGENTS.md lifecycle-scope rule)."""
        from hermes_constants import get_hermes_home_override
        return get_hermes_home_override() or self._handed_hermes_home

    def _source_envelope(self, *, hermes_home: str, session_id: str, first_user_line: str,
                         occurred_at: str) -> dict[str, str]:
        """Source envelope for an auto-retained chat document. Title = the SessionDB title, else
        the session's first user line; with neither, the title keys are omitted (fail open)."""
        title = lookup_session_title(hermes_home, session_id) or first_user_line
        return chat_envelope(platform=self._platform, title=title, occurred_at=occurred_at)

    def _build_retain_kwargs(self, content: str, *, context: str | None = None,
                             metadata: dict[str, str] | None = None, tags: list[str] | None = None,
                             occurred_at: str | None = None, update_mode: str | None = None,
                             strategy: str | None = None) -> dict[str, Any]:
        """Build one aretain_batch item. The server resolves occurred_start/end (incl.
        relative phrases in content) from the item timestamp: explicit occurred_at
        wins, else the configured event clock."""
        item: dict[str, Any] = {
            # See #93568.
            "content": content,
            "metadata": metadata or self._build_metadata(message_count=1, turn_index=self._turn_index),
            "timestamp": (occurred_at or "").strip() or _event_timestamp(),
        }
        merged_tags = _normalize_retain_tags(list(self._retain_tags) + _normalize_retain_tags(tags))
        item.update({k: v for k, v in (("context", context), ("update_mode", update_mode), ("strategy", strategy))
                     if v is not None})
        item.update({k: v for k, v in (("tags", merged_tags), ("observation_scopes", self._observation_scopes)) if v})
        return item

    def _retain_batch(self, item: dict, *, bank_id: str, document_id: str | None = None,
                      retain_async: bool | None = None):
        """Dispatch one item via aretain_batch (bank_id/document_id/retain_async are
        call-level args, never item keys)."""
        kwargs: dict[str, Any] = {"bank_id": bank_id, "items": [item], "document_id": document_id, "retain_async": retain_async}
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self._run_hindsight_operation(lambda client: client.aretain_batch(**kwargs))

    def _make_turn_retain_job(self, turns: list[str], *, document_id: str, update_mode: str | None,
                              label: str, track_ops: bool = True) -> Callable[[], None]:
        """Writer job shipping *turns* as one document. Inputs are snapshotted NOW: the
        writer runs after later sync_turn() calls mutate _session_turns/_turn_index/_session_id."""
        content = "[" + ",".join(turns) + "]"
        metadata = self._build_metadata(message_count=len(turns) * 2, turn_index=self._turn_index)
        lineage = ((("session", self._session_id), ("parent", self._parent_session_id))
                   if self._retain_lineage_tags else ())
        tags = [f"{kind}:{sid}" for kind, sid in lineage if sid] or None
        bank_id, retain_async, retain_context = self._bank_id, self._retain_async, self._retain_context
        envelope_args = {"hermes_home": self._envelope_home(), "session_id": self._session_id,
                         "first_user_line": self._first_user_line, "occurred_at": self._last_turn_at}

        def _job() -> None:
            # Title looked up on the writer thread: off the turn path, and the first turn's
            # auto-title has had a moment to land.
            metadata.update(self._source_envelope(**envelope_args))
            item = self._build_retain_kwargs(content, context=retain_context, metadata=metadata,
                                             tags=tags, update_mode=update_mode)
            logger.debug("Hindsight %s: bank=%s, doc=%s, mode=%s, async=%s, content_len=%d, num_turns=%d",
                         label, bank_id, document_id, update_mode, retain_async, len(content), len(turns))
            resp = self._retain_batch(item, bank_id=bank_id, document_id=document_id, retain_async=retain_async)
            # Async retains are only *accepted* here; track the op id(s) so the
            # next-turn prefetch can wait for true server-side completion.
            if retain_async and track_ops:
                self._track_retain_ops(resp, bank_id)
            logger.debug("Hindsight %s succeeded", label)

        return _job

    @staticmethod
    def _turn_skip_reason(assistant_content: Any) -> str | None:
        """Per-turn content gate: a turn with no assistant text, or whose text is the runtime's
        ``[stream error ...]`` placeholder, carries nothing worth extracting."""
        text = str(assistant_content or "").strip()
        if not text:
            return "empty assistant response"
        if text.startswith(_STREAM_ERROR_PREFIX):
            return "assistant response is a stream error"
        return None

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:  # ty: ignore[incompatible-method-override]
        """Enqueue a retain for the current turn (non-blocking; writer thread). Dropped
        once shutdown() fired so post-exit retains never reach aiohttp during teardown."""
        why = ("auto_retain disabled" if not self._auto_retain
               else "shutting down" if self._shutting_down.is_set()
               else self._auto_retain_block_reason
               # Before buffering: on_session_switch flushes _session_turns without a re-check.
               or self._policy_egress_block("retain"))
        if why:
            logger.debug("sync_turn: skipped (%s)", why)
            return
        if session_id:
            self._session_id = str(session_id).strip()
        if foreign_speaker.blocks_turn(self, user_content):
            return
        if content_why := self._turn_skip_reason(assistant_content):
            logger.debug("sync_turn: skipped (%s)", content_why)
            return

        self._session_turns.append(json.dumps(self._build_turn_messages(user_content, assistant_content), ensure_ascii=False))
        self._turn_counter = self._turn_index = self._turn_counter + 1
        if remainder := self._turn_counter % self._retain_every_n_turns:
            logger.debug("sync_turn: buffered turn %d (will retain at turn %d)",
                         self._turn_counter, self._turn_counter + (self._retain_every_n_turns - remainder))
            return

        document_id, update_mode = self._resolve_retain_target(self._document_id)
        # Append-capable APIs get only the delta since the last retain; legacy /
        # overwrite APIs need the whole session because each retain replaces the document.
        start = self._last_retained_turn_count if update_mode == "append" else 0
        turns_to_retain = self._session_turns[start:]
        if not turns_to_retain:
            logger.debug("sync_turn: skipped append retain; no new turns since last retain")
            return
        logger.debug("sync_turn: retaining %d/%d turns, payload %d chars",
                     len(turns_to_retain), len(self._session_turns), sum(len(t) for t in turns_to_retain))

        job = self._make_turn_retain_job(turns_to_retain, document_id=document_id,
                                         update_mode=update_mode, label="retain")
        # Indicator fires only past every skip/buffer gate: solely on turns that persist.
        # Model-independent status line; no-op without retain_indicator/status channel.
        if self._retain_indicator and self._status_callback is not None:
            try:
                self._status_callback(f"{_HINDSIGHT_GLYPH} Hindsight — saving to memory…")
            except Exception:
                logger.debug("Retain indicator emit failed (non-fatal)", exc_info=True)
        self._enqueue_retain(job)
        # Advance the watermark only after the delta is queued so a later retain
        # doesn't re-ship turns already handed to the writer.
        if update_mode == "append":
            # The job above holds its own copy, and append retains (here and flush-on-switch) only
            # ever read the un-retained tail — so drop shipped turns instead of pinning every turn
            # of a never-ending session (#62950). Overwrite mode resends the whole session and
            # must keep them all.
            self._session_turns.clear()
            self._last_retained_turn_count = 0

    def _enqueue_retain(self, job: Callable[[], None]) -> None:
        """Hand *job* to the (lazily started) writer and arm the atexit drain."""
        self._ensure_writer()
        self._register_atexit()
        self._retain_queue.put(job)

    # -- tools -------------------------------------------------------------------

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [] if self._memory_mode == "context" else [RETAIN_SCHEMA, RECALL_SCHEMA, REFLECT_SCHEMA, INVALIDATE_SCHEMA]

    def _tool_retain(self, args: dict) -> str:
        content = args["content"]
        # A model on an older cached schema may still pass "context": drop it, never send it
        # (the server stamps it on every extracted fact; see RETAIN_SCHEMA).
        if args.get("context"):
            logger.debug("Tool hindsight_retain: ignoring context=%r", args["context"])
        occurred_at = args.get("occurred_at")
        metadata = strategy = None
        if self._tool_retain_strategy:
            strategy = self._tool_retain_strategy
            metadata = self._build_metadata(message_count=1, turn_index=self._turn_index)
            metadata.update(agent_note_envelope(
                platform=self._platform, occurred_at=str(occurred_at or "").strip(),
                title=lookup_session_title(self._envelope_home(), self._session_id)))
        tags, notes = args.get("tags"), []
        if isinstance(tags, list) and tags:
            tags, notes, refusal = gate_retain_tags(
                [str(t) for t in tags], aliases=self._recall_project_aliases,
                registry_path=self._project_registry, labels=self._project_labels)
            if refusal:
                return refusal
        superseded, blocked = supersede(self, args.get("supersedes"), content)
        if blocked:
            return blocked
        item = self._build_retain_kwargs(content, metadata=metadata, tags=tags,
                                         occurred_at=occurred_at, strategy=strategy)
        return retain_and_report(self, item, superseded, notes)

    _retained_facts_note = retained_facts_note  # (bank_id, doc_id) -> reply head | None

    def _project_labels(self, refresh: bool) -> frozenset | None:
        """``_project_slugs``; ``refresh`` drops the cache first (a label added within the TTL)."""
        if refresh:
            self._project_slugs_cache = None
        return self._project_slugs()

    def _client_accepts(self, method: str, kwarg: str) -> bool:
        """Whether the client's *method* takes *kwarg* (explicitly or via ``**kwargs``)."""
        try:
            params = inspect.signature(getattr(self._get_client(), method)).parameters
        except (AttributeError, TypeError, ValueError):  # no such method / not introspectable
            return False
        return kwarg in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _project_slugs(self) -> frozenset | None:
        """The bank's ``project`` entity-label values, or None when unknown (fetch failed, no
        such label). Cached on the provider for ``_PROJECT_SLUGS_TTL`` seconds, failures too, so
        a down config endpoint costs one attempt per window, never one per call."""
        cached = self._project_slugs_cache
        if cached is not None and time.monotonic() - cached[0] < _PROJECT_SLUGS_TTL:
            return cached[1]
        import aiohttp  # hindsight_client's transport; its errors are the fail-open set

        slugs = None
        try:
            resp = self._run_hindsight_operation(lambda client: client.aget_bank_config(self._bank_id))
            labels = ((resp or {}).get("config") or {}).get("entity_labels") or []
            for label in labels:
                if isinstance(label, dict) and label.get("key") == "project":
                    values = [v.get("value") if isinstance(v, dict) else v for v in label.get("values") or []]
                    slugs = frozenset(str(v).strip() for v in values if str(v or "").strip()) or None
                    break
        except (aiohttp.ClientError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            # Fail open by design (spec): the slug check is advisory. Logged once per TTL window.
            logger.warning("Hindsight bank config fetch failed; project slugs unchecked for %ds: %s: %s",
                           _PROJECT_SLUGS_TTL, type(exc).__name__, exc)
        self._project_slugs_cache = (time.monotonic(), slugs)
        return slugs

    def _tool_overrides(self, args: dict, *, with_types: bool) -> tuple[dict, list[str]]:
        """Client kwargs for a recall/reflect tool call plus notes for the model.

        Order matters: aliases first (the map, then the registry, as retain does; a renamed slug is
        valid after the rewrite), then the slug check against the bank's project labels, which only
        warns: a slug missing there (e.g. a fresh Kanban tenant) can still be a live tag. Then an
        'any'/'any_strict' project filter becomes a tag group that also admits the observation scope."""
        overrides = _tool_tag_filter(args, with_types=with_types)
        tags, notes = overrides.get("tags"), []
        if not tags:
            return overrides, notes
        rewritten = resolve_project_tags(tags, self._recall_project_aliases, self._project_registry)
        projects = [t[len("project:"):] for t in rewritten if t.startswith("project:")]
        if projects and (known := self._project_slugs()):
            for slug in (p for p in projects if p not in known):
                close = difflib.get_close_matches(slug, sorted(known), n=3, cutoff=0.5)
                notes.append(f"(note: project:{slug} is not a project label in this bank"
                             + (f"; closest: {', '.join(close)})" if close else ")"))
        groups = _observation_scope_tag_groups(rewritten, overrides["tags_match"],
                                               getattr(self, "_observation_scopes", None))
        if groups is not None and not self._client_accepts("arecall" if with_types else "areflect", "tag_groups"):
            groups = None  # client predates tag_groups (< 0.10): keep the flat filter
        if groups is not None:
            del overrides["tags"], overrides["tags_match"]
            overrides["tag_groups"] = groups
        else:
            overrides["tags"] = rewritten
        if rewritten != tags or groups is not None:
            used = json.dumps(groups) if groups is not None else json.dumps(rewritten)
            notes.insert(0, f"(tags used: {used})")
        return overrides, notes

    def _tool_recall(self, args: dict) -> str:
        query = args["query"]
        logger.debug("Tool hindsight_recall: bank=%s, query_len=%d, budget=%s",
                     self._bank_id, len(query), self._budget)
        overrides, notes = self._tool_overrides(args, with_types=True)
        results = self._recall(query, overrides=overrides)
        logger.debug("Tool hindsight_recall: %d results", len(results))
        kept = results
        if self._recall_tool_relative_floor and self._recall_min_relative_reranker:
            kept = _apply_relative_floor(results, self._recall_min_relative_reranker)
        remember_ids(self._recall_ids, kept)
        text = state_lines.decorate(self._recall_state_lines, "tool", query, kept, lambda marks: (
            _format_tool_recall(kept, self._recall_show_dates, len(results) - len(kept), marks)))
        return "\n".join([*notes, text])

    def _tool_reflect(self, args: dict) -> str:
        query = args["query"]
        logger.debug("Tool hindsight_reflect: bank=%s, query_len=%d, budget=%s",
                     self._bank_id, len(query), self._budget)
        # Reflect returns synthesized prose: the filter rewrite applies, the notes do not.
        text = self._reflect(query, self._tool_overrides(args, with_types=False)[0]) or ""
        logger.debug("Tool hindsight_reflect: response_len=%d", len(text))
        return text or "No relevant memories found."

    # tool name -> (required arg, handler, user-facing failure prefix, data-class egress kind)
    _TOOL_HANDLERS = {
        "hindsight_retain": ("content", _tool_retain, "Failed to store memory", "retain"),
        "hindsight_recall": ("query", _tool_recall, "Failed to search memory", "recall"),
        "hindsight_reflect": ("query", _tool_reflect, "Failed to reflect", "reflect"),
        "hindsight_invalidate": ("reason", tool_invalidate, "Failed to invalidate memory", "recall"),
    }

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if tool_name not in self._TOOL_HANDLERS:
            return tool_error(f"Unknown tool: {tool_name}")
        required, handler, failure, egress = self._TOOL_HANDLERS[tool_name]
        if not args.get(required, ""):
            return tool_error(f"Missing required parameter: {required}")
        if blocked := self._policy_egress_block(egress):  # before the {"result": ...} wrap
            return tool_error(f"{failure}: {blocked}")
        try:
            return json.dumps({"result": handler(self, args)})
        except Exception as e:
            logger.warning("%s failed: %s", tool_name, e, exc_info=True)
            budget = self._reflect_timeout if tool_name == "hindsight_reflect" else self._timeout
            return tool_error(f"{failure}: {_describe_tool_failure(e, budget)}")

    # -- session lifecycle -------------------------------------------------------

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "",
                          reset: bool = False, **kwargs) -> None:
        """Rotate per-session state (/resume, /branch, /reset, /new, compression) so
        writes don't land in the previous session's document. Always: flush buffered
        turns under the OLD ids first (``retain_every_n_turns > 1`` would silently
        lose them), join the in-flight prefetch and drop its result (no stale recall
        for the new session), then set ``_session_id``, mint a fresh ``_document_id``
        and clear the batch buffers. ``reset`` is accepted but unneeded: buffer
        clearing is correct for every switch.

        Without this hook, initialize()-cached state (``_session_id``, ``_document_id``, ``_session_turns``,
        ``_turn_counter``) would keep pointing at the previous session and writes would land in the wrong
        document. See hermes-agent#6672.
        Always update ``_session_id`` so metadata and tags on subsequent retains reflect the active session.
        Always clear the accumulated batch buffers (``_session_turns``, ``_turn_counter``, ``_turn_index``)
        — even for /resume and /branch, the new session's batching must start from zero so an in-flight
        retain doesn't flush under the wrong ``_document_id``. See #1303.
        """
        new_id = str(new_session_id or "").strip()
        if not new_id:
            return

        # 1. Flush buffered turns under the OLD identifiers, resolved BEFORE the
        # rotation (legacy: per-process unique; >=0.5.0: session-scoped + append).
        if self._session_turns:
            old_document_id, old_update_mode = self._resolve_retain_target(self._document_id)
            job = self._make_turn_retain_job(list(self._session_turns), document_id=old_document_id,
                                             update_mode=old_update_mode, label="flush-on-switch",
                                             track_ops=False)

            def _flush():
                try:
                    job()
                except Exception as e:
                    logger.warning("Hindsight flush-on-switch failed: %s", e, exc_info=True)
            # Same writer queue as sync_turn: FIFO behind queued old-session retains,
            # no two threads racing aretain_batch on one document, shutdown drain intact.
            if not self._shutting_down.is_set():
                self._enqueue_retain(_flush)

        # 2. Drain the old session's in-flight prefetch and drop its result.
        self._join_prefetch(3.0)
        with self._prefetch_lock:
            self._prefetch_result = ""

        # 3. Rotate to the new session.
        if parent_session_id:
            self._parent_session_id = str(parent_session_id).strip()
        self._session_id, self._document_id = new_id, _mint_document_id(new_id)
        self._session_turns = []
        self._recall_ids.clear()
        self._session_assistant_texts = _lookup_session_assistant_texts(
            self._handed_hermes_home, self._session_id
        )
        self._first_user_line = self._last_turn_at = ""
        self._turn_counter = self._turn_index = self._last_retained_turn_count = 0
        foreign_speaker.clear_latch(self)
        logger.debug("Hindsight on_session_switch: new_session=%s parent=%s reset=%s doc=%s",
                     self._session_id, self._parent_session_id, reset, self._document_id)

    def _close_client(self) -> None:
        if self._mode != "local_embedded":
            self._run_sync(self._client.aclose())  # ty: ignore[missing-union-attribute]
            return
        # HindsightEmbedded.close() closes its sync client from this thread ("attached
        # to a different loop" before aiohttp releases the session): aclose the inner
        # client on the shared loop first, then let the wrapper clean up bookkeeping.
        inner_client = getattr(self._client, "_client", None)
        if inner_client is not None and hasattr(inner_client, "aclose"):
            _run_sync(inner_client.aclose())
            with contextlib.suppress(Exception):
                self._client._client = None  # ty: ignore[invalid-assignment]
        with contextlib.suppress(RuntimeError):
            self._client.close()  # ty: ignore[missing-union-attribute]

    def shutdown(self) -> None:
        logger.debug("Hindsight shutdown: stopping writer + waiting for background threads")
        # Stop accepting retain jobs first so late sync_turn() calls are dropped.
        self._shutting_down.set()
        # The writer finishes in-flight work then exits on the sentinel; the
        # bounded join keeps shutdown predictable even if the daemon is wedged.
        if (writer := self._writer_thread) is not None and writer.is_alive():
            self._retain_queue.put(_WRITER_SENTINEL)
            writer.join(timeout=10.0)
            if writer.is_alive():
                logger.warning("Hindsight writer did not stop within 10s; abandoning %d pending retain(s)",
                               self._retain_queue.qsize())
        self._join_prefetch(5.0)
        if self._reflect_client is not None and self._reflect_client is not self._client:
            with contextlib.suppress(Exception):
                self._run_sync(self._reflect_client.aclose())
            self._reflect_client = None
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._close_client()
            self._client = None
        # The module-global loop is intentionally NOT stopped: it's shared by every
        # provider in the process (one per gateway chat session); stopping it would
        # strand siblings' aiohttp sessions ("Unclosed client session", #11923). Daemon
        # thread, reclaimed at process exit.


def register(ctx) -> None:
    """Register Hindsight as a memory provider plugin."""
    ctx.register_memory_provider(HindsightMemoryProvider())


# ---- BEGIN PLUGIN-COMPAT (revert-scheduled; see COMPAT_MANIFEST.md) ----
# Names external plugins imported from this module before the Sep 2026 decomposition.
# Internal code MUST NOT use these (scripts/check_compat_pointers.py fails CI if it does).
# The whole block is removed by reverting the commit that added it.
from dataclasses import dataclass
import importlib
# ---- END PLUGIN-COMPAT ----
