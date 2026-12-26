"""Resend rule for Claude's ``schema_enforcement_failed`` stop on auxiliary structured-output calls.

Claude models after 5.5 can end a structured-output response with this stop reason: HTTP 200, billed,
and the JSON may be cut or empty. Anthropic's rule is to discard the answer, send the request again,
and log it if it fails again:
https://platform.claude.com/docs/en/build-with-claude/structured-outputs/troubleshooting#schema-enforcement-failed
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Callable

logger = logging.getLogger(__name__)

SCHEMA_ENFORCEMENT_FAILED = "schema_enforcement_failed"


def _openai_usage(response: Any) -> SimpleNamespace | None:
    """Anthropic token counts in the OpenAI usage shape; None when the response carries none."""
    raw = getattr(response, "usage", None)
    if not raw:
        return None
    prompt_tokens = getattr(raw, "input_tokens", 0) or 0
    completion_tokens = getattr(raw, "output_tokens", 0) or 0
    return SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        total_tokens=getattr(raw, "total_tokens", 0) or (prompt_tokens + completion_tokens),
    )


def _summed_usage(first: SimpleNamespace | None, second: SimpleNamespace | None) -> SimpleNamespace | None:
    if first is None or second is None:
        return first or second
    return SimpleNamespace(**{field: value + getattr(second, field) for field, value in vars(first).items()})


def send_with_schema_resend(
    send: Callable[[dict[str, Any]], Any], request: dict[str, Any], model: str,
) -> tuple[Any, SimpleNamespace | None]:
    """``(response, usage)`` of ``send(request)``, sent once more when schema enforcement failed.
    At most two sends; the usage covers both because both are billed."""
    # The SDK boundary sanitizes the kwargs in place, so the resend needs its own copy.
    resend_request = dict(request)
    response = send(request)
    usage = _openai_usage(response)
    if getattr(response, "stop_reason", None) != SCHEMA_ENFORCEMENT_FAILED:
        return response, usage
    logger.warning("Auxiliary model %s: %s, discarding the answer and resending once", model, SCHEMA_ENFORCEMENT_FAILED)
    response = send(resend_request)
    return response, _summed_usage(usage, _openai_usage(response))
