"""Replay a recorded Anthropic week through the ``pro`` routing profile (``kanban_routing.PRO_TIERS``).

The result is in Claude Pro weeks: 1.0 = one full Pro weekly limit. It is an API-price proxy, not a
measurement: subscription limits do not move one to one with list prices, so a number at or under 1.0
does not prove that a week fits Pro.

Rows are ``{model, lane, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens}``. Lanes:
``L`` runs on Opus under the profile, ``light`` (S, M, XL, review, QA, critique) on Sonnet, and
``unmatched`` (no kanban run found: chats, cron, side calls) is not routed by the profile, so it keeps
its model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# USD per million tokens: input, output, cache read, cache write (5 min). Copied 2026-12-23 from the
# kanban cost rollup script's price table.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20, 10.0),
    "claude-opus-5-6": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10, 2.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
LIGHT_MODEL = "claude-sonnet-5-6"
HARD_MODEL = "claude-opus-5-6"


def _cost(row: dict[str, Any], model: str) -> float:
    """List-price USD of the row's tokens on ``model``; an unpriced model raises ``KeyError``."""
    return sum(row[name] * rate for name, rate in zip(TOKEN_FIELDS, PRICES[model], strict=True)) / 1e6


def _profile_model(row: dict[str, Any]) -> str:
    """The model that would run the row under the ``pro`` profile."""
    model, lane = row["model"], row["lane"]
    if lane == "unmatched":
        return model
    if lane == "light":
        return LIGHT_MODEL if "opus" in model or "fable" in model else model
    if lane == "L":
        return HARD_MODEL if "fable" in model else model
    raise ValueError(f"unknown lane {lane!r}")


def estimate(rows: Iterable[dict[str, Any]], week_used_pct: float, plan_multiple: float) -> float:
    """Pro weeks the rows would use, given they used ``week_used_pct`` of a plan ``plan_multiple`` times Pro."""
    rows = list(rows)
    original = sum(_cost(r, r["model"]) for r in rows)
    if original == 0:
        return 0.0
    repriced = sum(_cost(r, _profile_model(r)) for r in rows)
    return week_used_pct / 100 * repriced / original * plan_multiple


def summary_from_fixture(path: str | Path) -> dict[str, Any]:
    """Both plan sizes for a recorded week: ``attributed_5x`` (Max) and ``attributed_10x`` (Ultra)."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows, used = data["rows"], data["week_used_pct"]
    original = sum(_cost(r, r["model"]) for r in rows)
    unmatched = sum(_cost(r, r["model"]) for r in rows if r["lane"] == "unmatched")
    return {
        "attributed_5x": estimate(rows, used, 5),
        "attributed_10x": estimate(rows, used, 10),
        "unmatched_cost_share": unmatched / original if original else 0.0,
        "basis": "API-price proxy for subscription-limit use, not a measured Pro week",
    }
