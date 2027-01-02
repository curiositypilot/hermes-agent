"""Hindsight plugin constants and pure config normalizers (no I/O, no origin imports)."""

from __future__ import annotations

import contextlib
import json
import logging
import re
from typing import Any, List

# Log under the plugin package's own logger name (loader-path independent).
logger = logging.getLogger(__name__.rpartition(".")[0])

_DEFAULT_API_URL = "https://api.hindsight.vectorize.io"
_DEFAULT_LOCAL_URL = "http://localhost:8888"
# Keep in sync with plugin.yaml; the venv-level pin is the `hindsight` extra in pyproject.toml.
_MIN_CLIENT_VERSION = "0.6.1"
_DEFAULT_TIMEOUT = 120  # seconds — cloud API can take 30-40s per request
# Reflect runs an LLM agent loop server-side (primary model + failover hops), so it gets its
# own, longer client budget (``reflect_timeout``); recall/retain keep ``timeout``.
_DEFAULT_REFLECT_TIMEOUT = 300
_DEFAULT_IDLE_TIMEOUT = 300  # seconds — Hindsight embedded daemon default
# ``metadata.source`` on retained memories is OPT-IN (AGENTS.md forbids
# on-by-default attribution tags): ``retain_source`` / HINDSIGHT_RETAIN_SOURCE.
_DEFAULT_RETAIN_SOURCE = ""
# Hindsight brand mark (eye ringed by graph nodes) for the recall/retain indicators.
_HINDSIGHT_GLYPH = "👁️"
# Hindsight 0.5.0 added ``update_mode='append'``; older APIs would silently
# overwrite prior turns under a stable document_id, so they keep the per-process id.
# Mirrors hindsight-integrations/openclaw — Hindsight 0.5.0 added `update_mode='append'` semantics on retain
# (vectorize-io/hindsight#932).
_MIN_VERSION_FOR_UPDATE_MODE_APPEND = "0.5.0"
_VALID_BUDGETS = {"low", "mid", "high"}
_PROVIDER_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "gemini": "gemini-3.6-flash",
    "groq": "openai/gpt-oss-120b",
    "openrouter": "qwen/qwen3.5-9b",
    "minimax": "MiniMax-M2.7",
    "ollama": "gemma3:12b",
    "lmstudio": "local-model",
    "openai_compatible": "your-model-name",
}
# The embedded daemon speaks OpenAI wire format for these providers.
_OPENAI_WIRE_PROVIDERS = {"openai_compatible", "openrouter"}
_OBSERVATION_SCOPE_KEYWORDS = {"per_tag", "combined", "all_combinations"}
# ``agent_context`` values the agent hands initialize() (agent/memory_provider.py). Auto-retain runs
# for these by default; "subagent"/"flush" never reach this provider today (delegated children run
# with skip_memory=True), so the default only has to name the contexts that do.
_KNOWN_AGENT_CONTEXTS = {"primary", "cron", "subagent", "flush"}
_DEFAULT_RETAIN_CONTEXTS = ("primary", "cron")
# ``sessions.source`` labels local surfaces and automation write (hermes_state_local_migration
# LEGACY_LOCAL_SOURCES plus the automation labels); messaging sessions carry their platform name.
_KNOWN_SESSION_SOURCES = {"cli", "tui", "gui", "desktop", "acp", "oneshot", "tool", "cron", "kanban", "subagent"}
# Assistant text the runtime substitutes for a failed stream; such a turn carries no knowledge.
_STREAM_ERROR_PREFIX = "[stream error"
_FALSE_STRINGS = {"0", "false", "no", "off"}
_TRUE_STRINGS = {"1", "true", "yes", "on"}


def _parse_bool_setting(value: Any, default: bool) -> bool:
    """Parse a boolean config/env value ("0"/"false"/"no"/"off" and friends); unknown -> *default*."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _FALSE_STRINGS:
        return False
    if text in _TRUE_STRINGS:
        return True
    logger.warning("Invalid boolean Hindsight setting %r; using default %s", value, default)
    return default


def _normalize_retain_contexts(value: Any) -> tuple[str, ...]:
    """``retain_contexts`` (list or comma-separated) -> tuple of agent contexts that auto-retain.
    Unset/blank keeps the default; an explicit empty list disables auto-retain in every context."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return _DEFAULT_RETAIN_CONTEXTS
    contexts = tuple(c.lower() for c in _normalize_retain_tags(value))
    if unknown := [c for c in contexts if c not in _KNOWN_AGENT_CONTEXTS]:
        logger.warning("Unknown Hindsight retain_contexts %s (known: %s); those never match",
                       unknown, sorted(_KNOWN_AGENT_CONTEXTS))
    return contexts


def _normalize_skip_sources(value: Any) -> tuple[str, ...]:
    """``auto_retain_skip_sources`` (list or comma-separated) -> lower-cased session sources whose
    turns are never auto-retained. Unset/blank/``[]`` skips none (the pre-key behaviour)."""
    sources = tuple(s.lower() for s in _normalize_retain_tags(value or ""))
    if unknown := [s for s in sources if s not in _KNOWN_SESSION_SOURCES]:
        logger.warning("Unknown Hindsight auto_retain_skip_sources %s (known: %s); they match only a "
                       "session of that exact source, e.g. a messaging platform name",
                       unknown, sorted(_KNOWN_SESSION_SOURCES))
    return sources


def _parse_int_setting(value: Any, default: int) -> int:
    """Parse an integer config/env value, falling back on invalid input."""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.warning("Invalid integer Hindsight setting %r; using default %s", value, default)
        return default


def _parse_score_floor(value: Any) -> float | None:
    """Parse an optional 0-1 score floor; unset/blank/invalid/out-of-range -> None (no floor)."""
    if value is None or (isinstance(value, str) and not value.strip()) or isinstance(value, bool):
        return None
    try:
        floor = float(value)
    except (TypeError, ValueError):
        logger.warning("Invalid Hindsight score floor %r; applying no floor", value)
        return None
    if not 0.0 <= floor <= 1.0:
        logger.warning("Hindsight score floor %r outside 0-1; applying no floor", value)
        return None
    return floor


def _reranker_score(result: Any) -> float | None:
    """A recall result's reranker score, or None when absent/non-numeric.

    ``result.scores`` is a ``RecallScores`` object (``.reranker``) from the client, or a
    plain dict with ``"reranker"`` in older/mocked shapes."""
    scores = getattr(result, "scores", None)
    if scores is None:
        return None
    value = scores.get("reranker") if isinstance(scores, dict) else getattr(scores, "reranker", None)
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _apply_relative_floor(results: list, ratio: float) -> list:
    """Keep results scoring >= ratio x the best reranker score, in server order.
    Fail-open: no scored result or a non-positive top keeps everything, and an
    unscored result is always kept."""
    scored = [s for s in (_reranker_score(r) for r in results) if s is not None]
    top = max(scored) if scored else None
    if top is None or top <= 0:
        return results
    cut = ratio * top
    return [r for r in results if (s := _reranker_score(r)) is None or s >= cut]


# ``recall_show_dates``: one line above dated recall items (auto-recall and the tool), so the model resolves a stale
# pair (old and new fact injected side by side) by the date it can now see.
_DATED_RECALL_HEADER = "Each fact shows the date it was recorded. When two facts conflict, the newer one supersedes the older."
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _recall_date(result: Any) -> str:
    """YYYY-MM-DD from ``mentioned_at`` (when the fact was recorded); '' when it does not parse.
    Accepts ISO strings (the API shape) or date/datetime objects. ``occurred_start`` is never
    used: it is the event's date, often in the future, and under the "newer supersedes" header a
    plan dated by its event outranks the later cancellation of it (EDTH replay E, t_f59f3b7d#1)."""
    value = getattr(result, "mentioned_at", None)
    if value is None and isinstance(result, dict):
        value = result.get("mentioned_at")
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    m = _ISO_DATE.match(str(value).strip())
    return m.group(0) if m else ""


def _format_recall_lines(results: list, show_dates: bool = False, prefixes: dict | None = None) -> list[str]:
    """Bullet lines for injected recall results: ``- text``, or ``- [YYYY-MM-DD] text`` with
    ``show_dates`` (undated results keep the plain form). Results without text are skipped.
    *prefixes* maps a line's position to its state-lines mark, placed after the date."""
    lines = []
    for r in results:
        text = getattr(r, "text", None)
        if not text:
            continue
        date = _recall_date(r) if show_dates else ""
        text = (prefixes or {}).get(len(lines), "") + text
        lines.append(f"- [{date}] {text}" if date else f"- {text}")
    return lines


def _format_tool_recall(results: list, show_dates: bool, dropped: int = 0, prefixes: dict | None = None) -> str:
    """hindsight_recall tool body: numbered ``N. text`` lines, ``N. [YYYY-MM-DD] text`` plus the
    dated-facts header on top with *show_dates* (undated rows stay plain). With no rows it is the
    fallback line alone; *dropped* > 0 (relative floor) appends one note line in both cases.
    *prefixes* maps a row's 0-based position to its state-lines mark, placed after the date.
    A row with an id carries ``{id8}`` (its first 8 chars) after the date, before the mark: the
    handle hindsight_invalidate / retain ``supersedes`` take. Auto-recall lines stay id-free."""
    if results:
        dated = (_recall_date(r) if show_dates else "" for r in results)
        marks = prefixes or {}

        def body(i: int, r) -> str:
            rid = str(getattr(r, "id", None) or "")
            return ("{" + rid[:8] + "} " if rid else "") + marks.get(i - 1, "") + r.text

        lines = [f"{i}. [{d}] {body(i, r)}" if d else f"{i}. {body(i, r)}"
                 for i, (r, d) in enumerate(zip(results, dated), 1)]
        if show_dates:
            lines.insert(0, _DATED_RECALL_HEADER)
    else:
        lines = ["No relevant memories found."]
    if dropped:
        lines.append(f"({dropped} lower-relevance results dropped; refine the query to see them)")
    return "\n".join(lines)


def _daemon_llm_provider(provider: str) -> str:
    return "openai" if provider in _OPENAI_WIRE_PROVIDERS else provider


def _normalize_retain_tags(value: Any) -> list[str]:
    """Normalize tag config/tool values to a deduplicated list of strings."""
    if value is None:
        return []
    raw_items = value if isinstance(value, list) else [value]
    if isinstance(value, str):
        text = value.strip()
        parsed = None
        if text.startswith("["):
            with contextlib.suppress(Exception):
                parsed = json.loads(text)
        raw_items = parsed if isinstance(parsed, list) else text.split(",")
    normalized: list[str] = []
    for item in raw_items:
        tag = str(item).strip()
        if tag and tag not in normalized:
            normalized.append(tag)
    return normalized


# Kanban card text used as the worker's recall query (Retrieval·W2): the dispatcher's
# first message is the topic-free "work kanban task <id>". Default body share is 200 chars:
# measured on 5 live cards, the normalized reranker score of the best hit fell to <=0.04 with
# 600 body chars (spec, card bodies open with boilerplate) vs up to 0.51 at 200, so a
# recall_min_reranker floor would abstain on nearly every card at 600.
_KANBAN_QUERY_BODY_CHARS = 200


def _kanban_recall_query(title: Any, body: Any, body_chars: int = _KANBAN_QUERY_BODY_CHARS) -> str:
    """Card title + the first *body_chars* of its body; ``""`` when the card has neither."""
    title_text = str(title or "").strip()
    body_text = str(body or "").strip()[:max(0, body_chars)].strip()
    return "\n\n".join(part for part in (title_text, body_text) if part)


def _kanban_recall_tags(templates: Any, tenant: str) -> list[str]:
    """Expand ``recall_kanban_tags`` templates for one worker. ``{tenant}`` is the card's
    tenant (``HERMES_TENANT``); a template naming ``{tenant}`` is dropped when the card has
    none, so an untenanted card never filters on a literal ``project:``."""
    tenant = str(tenant or "").strip()
    tags: list[str] = []
    for template in _normalize_retain_tags(templates):
        if "{tenant}" in template:
            if not tenant:
                continue
            template = template.replace("{tenant}", tenant)
        if template not in tags:
            tags.append(template)
    return tags


def _normalize_observation_scopes(value: Any) -> Any:
    """Normalize observation_scopes to a keyword string, ``list[list[str]]`` (one inner
    list per consolidation pass), or ``None`` (Hindsight's ``combined`` default).
    Accepts a keyword, a JSON-encoded list, a flat tag list (one scope) or a list of
    tag-lists; anything unrecognized -> ``None`` so we never send an invalid payload."""
    if isinstance(value, str):
        text = value.strip()
        if text in _OBSERVATION_SCOPE_KEYWORDS:
            return text
        if text.startswith("["):
            try:
                return _normalize_observation_scopes(json.loads(text))
            except Exception:  # health: allow BLE001 -- bundled Hindsight plugin is leaving the fork, recorded as is
                return None
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if all(isinstance(entry, str) for entry in value):  # flat tag list -> one scope
        value = [value]
    scopes = [
        [str(tag).strip() for tag in entry if str(tag).strip()] if isinstance(entry, (list, tuple))
        else [entry.strip()] if isinstance(entry, str) and entry.strip() else []
        for entry in value
    ]
    return [s for s in scopes if s] or None


def _normalize_project_aliases(value: Any) -> dict:
    """``recall_project_aliases`` (dict or JSON-encoded dict, old slug -> new slug) -> a clean
    ``{old: new}``; anything unrecognized -> ``{}``. A ``project:`` prefix on either side is
    dropped, so both ``{"a": "b"}`` and ``{"project:a": "project:b"}`` work."""
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            logger.warning("Invalid recall_project_aliases %r; ignoring: %s", value, exc)
            return {}
    if not isinstance(value, dict):
        return {}

    def _slug(raw: Any) -> str:
        text = str(raw or "").strip()
        return text[len("project:"):].strip() if text.startswith("project:") else text

    return {old: new for old, new in ((_slug(k), _slug(v)) for k, v in value.items()) if old and new and old != new}


def _apply_project_aliases(tags: list[str], aliases: dict) -> list[str]:
    """Rewrite each ``project:<old>`` tag to ``project:<new>`` (deduped, order kept)."""
    out: list[str] = []
    for tag in tags:
        if tag.startswith("project:") and (new := aliases.get(tag[len("project:"):])):
            tag = f"project:{new}"
        if tag not in out:
            out.append(tag)
    return out


def _observation_scope_tag_groups(tags: list[str], match: str, scopes: Any) -> list | None:
    """``tag_groups`` that keep a project filter from hiding consolidated observations, or None.

    Observations carry ONLY their consolidation-scope tags (``observation_scopes``), so a
    ``project:<slug>`` filter excludes all of them. Adding the scope tag to an ``any`` filter is
    no fix: every personal fact of every project carries it too. Instead: (the project filter,
    without scope tags, in the caller's mode) OR (exactly one scope's tag set), which admits the
    observations and nothing from other projects. Only for ``any``/``any_strict`` with a
    ``project:`` tag and a list-form scope config; keyword scopes ('combined', ...) -> None."""
    if match not in ("any", "any_strict") or not any(t.startswith("project:") for t in tags):
        return None
    if not isinstance(scopes, list) or not all(isinstance(s, list) and s for s in scopes):
        return None
    scope_tags = {t for scope in scopes for t in scope}
    project_leaf = [t for t in tags if t not in scope_tags]
    groups: list = [{"tags": project_leaf, "match": match}]
    for scope in scopes:
        leaf = {"tags": list(dict.fromkeys(scope)), "match": "exact"}
        if leaf not in groups:
            groups.append(leaf)
    return [{"or": groups}]


def _sanitize_bank_segment(value: str) -> str:
    """URL/filesystem-safe bank_id placeholder: runs outside ``[A-Za-z0-9_-]`` (per
    ``str.isalnum``) become one dash; leading/trailing ``-``/``_`` are stripped."""
    # \w == str.isalnum() + "_" for str patterns, so this matches the per-char rule.
    return re.sub(r"[^\w-]+", "-", str(value)).strip("-_") if value else ""


def _resolve_bank_id_template(template: str, fallback: str, **placeholders: str) -> str:
    """Render a bank_id template ({profile}, {workspace}, {platform}, {user}, {session}),
    sanitizing each placeholder; the ``-``/``_`` runs empty placeholders leave are
    collapsed (``hermes-{user}`` -> ``hermes``). Empty/invalid template -> *fallback*."""
    if not template:
        return fallback
    try:
        rendered = template.format(**{k: _sanitize_bank_segment(v) for k, v in placeholders.items()})
    except (KeyError, IndexError) as exc:
        logger.warning("Invalid bank_id_template %r: %s — using fallback %r",
                       template, exc, fallback)
        return fallback
    return re.sub(r"([-_])\1+", r"\1", rendered).strip("-_") or fallback
