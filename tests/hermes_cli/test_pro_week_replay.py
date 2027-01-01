"""Pro-week replay (hermes_cli/pro_week_replay.py): repricing per lane and the recorded quiet week."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hermes_cli import pro_week_replay as replay

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pro_quiet_week.json"


def _row(model: str, lane: str) -> dict:
    return {"model": model, "lane": lane, "input_tokens": 1000, "output_tokens": 2000,
            "cache_read_tokens": 50_000, "cache_write_tokens": 4000}


@pytest.mark.parametrize("model", ["claude-fable-5-2", "claude-opus-5-5"])
def test_light_lane_costs_less_than_the_original_model(model):
    assert 0 < replay.estimate([_row(model, "light")], 100, 1) < 1


@pytest.mark.parametrize(("model", "lane"), [
    ("claude-opus-5-5", "L"), ("claude-opus-5-6", "L"),
    ("claude-fable-5-2", "unmatched"), ("claude-opus-5-5", "unmatched"),
    ("claude-sonnet-5-5", "light"), ("claude-haiku-5-5", "light"),
])
def test_rows_the_profile_does_not_downgrade_keep_their_rate(model, lane):
    assert replay.estimate([_row(model, lane)], 100, 1) == pytest.approx(1)


def test_fable_on_an_l_card_moves_to_opus_not_sonnet():
    row = _row("claude-fable-5-2", "L")
    assert replay.estimate([{**row, "lane": "light"}], 100, 1) < replay.estimate([row], 100, 1) < 1


def test_estimate_scales_with_week_and_plan_and_handles_no_usage():
    rows = [_row("claude-opus-5-5", "L")]
    assert replay.estimate(rows, 37, 5) == pytest.approx(0.37 * 5)
    assert replay.estimate([], 37, 5) == 0


def test_unpriced_model_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        replay.estimate([_row("claude-unknown-9", "light")], 37, 5)


def test_quiet_week_fixture_gives_finite_positive_numbers():
    out = replay.summary_from_fixture(FIXTURE)
    for key in ("attributed_5x", "attributed_10x"):
        assert math.isfinite(out[key]) and out[key] > 0
