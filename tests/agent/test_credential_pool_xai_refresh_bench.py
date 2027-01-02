"""A token refresh does not end an xai-oauth billing bench; a login by the user does, at once.

xAI access tokens are short-lived and any process may refresh the ``providers.xai-oauth`` singleton, so the
pool regularly meets a token pair its row never held. It used to read every one as a re-login.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from agent.credential_pool import load_pool
from hermes_cli import auth as auth_mod
from hermes_cli.auth_xai import _login_xai_oauth, _save_xai_oauth_tokens

PROVIDER = "xai-oauth"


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
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}), encoding="utf-8")
    clock[0] -= 3600  # the first login is an hour old, on the clock both the store and the pool read
    monkeypatch.setattr(auth_mod, "_utc_now_z", lambda: _iso(clock[0]))
    _save_xai_oauth_tokens(_pair("a"), login=True)
    clock[0] += 3600
    return hermes_home


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _pair(tag: str) -> dict[str, str]:
    return {"access_token": f"access-{tag}", "refresh_token": f"refresh-{tag}"}


def _bench(pool, *, status_code: int = 403, failure_reason: str | None = "billing") -> None:
    pool.mark_exhausted_and_rotate(
        status_code=status_code, api_key_hint="access-a", failure_reason=failure_reason,
        error_context={"reason": "personal-team-blocked:spending-limit", "message": "run out of credits"})
    assert pool.entries()[0].last_status == "exhausted"


def _sign_in(monkeypatch, tag: str) -> None:
    """``hermes model`` / ``hermes auth``: the real login command with only the browser step replaced."""
    monkeypatch.setattr(auth_mod, "_xai_oauth_device_code_login",
                        lambda **_kw: {"tokens": _pair(tag), "last_refresh": auth_mod._utc_now_z()})
    _login_xai_oauth(SimpleNamespace(no_browser=True), None, force_new_login=True)


@pytest.mark.parametrize("live", [True, False], ids=["live-pool", "fresh-pool"])
def test_refresh_keeps_the_billing_bench_and_takes_the_new_pair(home, clock, live):
    pool = load_pool(PROVIDER)
    _bench(pool)
    clock[0] += 900
    _save_xai_oauth_tokens(_pair("b"))

    pool = pool if live else load_pool(PROVIDER)
    assert pool.select() is None
    assert (pool.entries()[0].access_token, pool.entries()[0].refresh_token) == ("access-b", "refresh-b")
    assert load_pool(PROVIDER).select() is None  # and so reads every other process


@pytest.mark.parametrize("live", [True, False], ids=["live-pool", "fresh-pool"])
def test_a_new_login_ends_the_billing_bench_at_once(home, clock, monkeypatch, live):
    pool = load_pool(PROVIDER)
    _bench(pool)
    clock[0] += 60
    _sign_in(monkeypatch, "b")
    clock[0] += 60
    _save_xai_oauth_tokens(_pair("c"))  # a refresh right after the login must not hide it

    selected = (pool if live else load_pool(PROVIDER)).select()
    assert selected is not None and selected.access_token == "access-c"
    pool._persist()  # the live pool's next write must not bring the bench back
    assert load_pool(PROVIDER).select() is not None


def test_a_login_older_than_the_bench_does_not_end_it(home, clock, monkeypatch):
    _sign_in(monkeypatch, "a")
    clock[0] += 60
    _bench(load_pool(PROVIDER))
    clock[0] += 60
    _save_xai_oauth_tokens(_pair("b"))
    assert load_pool(PROVIDER).select() is None


def test_refresh_still_ends_an_auth_bench(home, clock):
    """A 401 bench is about the old token, so a new pair is the cure."""
    _bench(load_pool(PROVIDER), status_code=401, failure_reason=None)
    clock[0] += 60
    _save_xai_oauth_tokens(_pair("b"))
    assert load_pool(PROVIDER).select() is not None
