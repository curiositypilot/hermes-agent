"""A key whose account is out of credit is tried less and less often: 1, 2, 4, 8, 16, then every 24 hours."""

from __future__ import annotations

import json
import time

import pytest

from agent.credential_pool import _exhausted_until, load_pool

HOUR = 3600
KEY = "sk-or-test-0000"
SPENT = {"reason": "insufficient_credits", "message": "Insufficient credits. Add more to continue."}


@pytest.fixture
def clock(monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


@pytest.fixture
def home(tmp_path, monkeypatch, clock):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    row = {"id": "key0", "label": "key0", "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": KEY}
    (hermes_home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"openrouter": [row]}}), encoding="utf-8")
    return hermes_home


def _fail(pool=None, *, status_code=402, failure_reason="billing", context=SPENT, key=KEY) -> float:
    """One failure on the key; the hours it now sits out, as every process reads them from the store."""
    (pool or load_pool("openrouter")).mark_exhausted_and_rotate(
        status_code=status_code, api_key_hint=key, failure_reason=failure_reason, error_context=context)
    entry = load_pool("openrouter").entries()[0]
    return (_exhausted_until(entry) - time.time()) / HOUR


def _fail_in_a_row(clock, count: int) -> list[float]:
    benches = []
    for _ in range(count):
        assert load_pool("openrouter").select() is not None  # its cooldown is over
        benches.append(_fail())
        clock[0] += benches[-1] * HOUR + 1
    return benches


@pytest.mark.parametrize("status_code", [402, 403])
def test_each_billing_failure_in_a_row_doubles_the_bench_up_to_a_day(home, clock, status_code):
    benches = []
    for _ in range(7):
        benches.append(_fail(status_code=status_code))
        clock[0] += benches[-1] * HOUR + 1
    assert benches == pytest.approx([1, 2, 4, 8, 16, 24, 24])


def test_failures_during_one_bench_count_once(home, clock):
    """Requests already under way when the first one failed say nothing new."""
    _fail()
    clock[0] += 5
    assert _fail() == pytest.approx(1)


def test_a_day_of_quiet_after_the_bench_starts_over(home, clock):
    _fail_in_a_row(clock, 3)
    clock[0] += 24 * HOUR
    assert _fail() == pytest.approx(1)


@pytest.mark.parametrize("live", [True, False], ids=["live-pool", "fresh-pool"])
def test_auth_reset_reopens_the_key_and_starts_over(home, clock, live):
    _fail_in_a_row(clock, 3)
    pool = load_pool("openrouter")
    assert _fail(pool) == pytest.approx(8)
    clock[0] += 60
    load_pool("openrouter").reset_statuses()  # ``hermes auth reset``, in another process

    pool = pool if live else load_pool("openrouter")
    assert pool.select() is not None
    clock[0] += 60
    assert _fail(pool) == pytest.approx(1)


def test_a_live_pool_keeps_the_count_of_a_bench_it_never_saw(home, clock):
    """Another process's bench came and went while this pool was idle: its writes must keep the count."""
    idle = load_pool("openrouter")
    _fail_in_a_row(clock, 2)
    idle._persist()
    assert idle.select() is not None
    assert _fail(idle) == pytest.approx(4)


def test_only_billing_failures_grow(home, clock):
    _fail_in_a_row(clock, 3)
    spent_allowance = {"reason": "usage_limit_reached", "message": "usage limit reached"}
    assert _fail(status_code=429, failure_reason="usage_window", context=spent_allowance) == pytest.approx(1)
    dated = {**SPENT, "reset_at": clock[0] + 3 * HOUR}
    assert _fail(context=dated) == pytest.approx(3)  # the provider's own time wins


def test_another_api_key_starts_at_an_hour(home, clock, monkeypatch):
    (home / "auth.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    _fail_in_a_row(clock, 3)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-9999")
    assert load_pool("openrouter").select() is not None
    assert _fail(key="sk-or-test-9999") == pytest.approx(1)
