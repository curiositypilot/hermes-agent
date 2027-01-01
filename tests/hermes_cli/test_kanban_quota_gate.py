"""Quota gate in Kanban tier routing (``kanban.routing.quota_gate``).

A provider whose live headroom (the quota-snapshot file) is below a level of
the fixed ``LEVEL_GATE`` (< 10% needs P2, < 3% needs P3) only takes cards whose
priority meets it; others route on or wait as ``quota_hold`` with no failure
counted. The Anthropic quota mode (test_kanban_quota_mode.py) replaces the
level gate for anthropic while mode.json is fresh; here no mode file exists.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db_dispatch import describe_suppression
from hermes_cli import kanban_routing as kr

_LOAD = kr.load_routing_config  # real parser, immune to monkeypatching


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    c = kbc.connect()
    yield c
    c.close()


@pytest.fixture
def headroom(tmp_path):
    path = tmp_path / "headroom.json"

    def write(providers: dict, *, age: float = 60.0, fetched_age: float | None = None) -> Path:
        """``spec``: headroom, ``(headroom, resets_at)`` or None (failed fetch, nothing kept).
        ``fetched_age``: write every entry as a failed fetch keeping its last reading that old."""
        out = {}
        now = time.time()
        for name, spec in providers.items():
            if spec is None:
                out[name] = {"ok": False, "binding": None, "windows": []}
                continue
            h, resets = spec if isinstance(spec, tuple) else (spec, None)
            entry = {"ok": True, "binding": {"name": "session", "headroom": h, "resets_at": resets}, "windows": []}
            if fetched_age is not None:
                entry.update(ok=False, error="TimeoutError: no answer within 20s",
                             fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now - fetched_age)))
            out[name] = entry
        path.write_text(json.dumps({"schema": 2, "written_at_epoch": now - age, "providers": out}))
        return path

    return write


TIERS = {
    "S": [{"model": "claude-s", "provider": "anthropic"}, {"model": "gpt-s", "provider": "openai-codex"}],
    "M": [{"model": "claude-m", "provider": "anthropic"}, {"model": "or-m", "provider": "openrouter"}],
    "L": [{"model": "claude-l", "provider": "anthropic"}],
}


def _cfg(path, **over) -> kr.RoutingConfig:
    gate = {"enabled": True, "headroom_file": str(path), **over.pop("gate", {})}
    return _LOAD({"routing": {"enabled": True, "tiers": TIERS, "escalate": False,
                              "quota_gate": gate, **over}})


def _use(monkeypatch, path, **over) -> kr.RoutingConfig:
    cfg = _cfg(path, **over)
    monkeypatch.setattr(kr, "load_routing_config", lambda kanban_cfg=None: cfg)
    return cfg


def _pool(monkeypatch, blocked=()):
    def fake(provider, model, *, now=None):
        if provider in blocked:
            return kr.Availability(False, "credential pool exhausted", until=time.time() + 600)
        return kr.Availability(True, "pool ok")
    monkeypatch.setattr(kr, "pool_availability", fake)


def _task(**kw):
    kw.setdefault("priority", 0)
    return kb.Task(id="t_x", title="x", body=None, assignee="w", status="ready",
                   created_by=None, created_at=0, started_at=None, completed_at=None,
                   workspace_kind="scratch", workspace_path=None, claim_lock=None,
                   claim_expires=None, tenant=None, **kw)


def _spawns():
    seen: list = []

    def fake_spawn(task, workspace, board=None):
        seen.append((task.id, task.model_override, task.provider_override))
        return 4242
    return seen, fake_spawn


# --- config + level math -------------------------------------------------------


def test_config_defaults_and_parse():
    off = kr.load_routing_config({})
    assert off.quota_gate.enabled is False
    assert off.quota_gate.payg_providers == ("openrouter",)
    assert off.quota_gate.max_age_seconds == 1800

    cfg = _cfg("/x.json", gate={"max_age_seconds": "60", "payg_providers": ["OpenRouter"]})
    gate = cfg.quota_gate
    assert gate.enabled and gate.headroom_file == "/x.json" and gate.max_age_seconds == 60
    assert gate.payg_providers == ("openrouter",)


def test_retired_band_keys_are_ignored():
    """bands / reserve / pace_order (pre-slice-4 config) parse to the same gate as without them."""
    raw = {"enabled": True, "bands": {"anthropic": [{"below": 0.5, "min_priority": 3}]},
           "reserve": {"anthropic": 0.2}}
    cfg = kr.load_routing_config({"routing": {"quota_gate": raw, "pace_order": True}})
    assert cfg.quota_gate == kr.load_routing_config({"routing": {"quota_gate": {"enabled": True}}}).quota_gate
    assert not hasattr(cfg, "pace_order")


def test_config_defaults_match_config_defaults_module():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    raw = DEFAULT_CONFIG["kanban"]["routing"]["quota_gate"]
    parsed = kr.load_routing_config({"routing": {"quota_gate": raw}}).quota_gate
    assert parsed == kr.QuotaGateConfig()


def test_level_math():
    assert kr.required_priority(0.90) == (0, None)
    assert kr.required_priority(0.10) == (0, None)  # strict "below"
    assert kr.required_priority(0.05) == (2, 0.10)
    assert kr.required_priority(0.02) == (3, 0.03)
    # max min_priority wins even when levels are listed out of order
    assert kr.required_priority(0.02, ((0.03, 3), (0.10, 2))) == (3, 0.03)


@pytest.mark.parametrize("case", ["stale", "ok_false", "old_reading", "missing_provider", "no_file", "garbage",
                                  "disabled"])
def test_unknown_headroom_leaves_gate_open(conn, headroom, tmp_path, case):
    def garbage():
        path = headroom({"anthropic": 0.01})
        path.write_text("{not json")
        return path

    path = {
        "stale": lambda: headroom({"anthropic": 0.01}, age=7200),
        "ok_false": lambda: headroom({"anthropic": None}),
        # failed fetches kept a reading, but it is past max_age_seconds
        "old_reading": lambda: headroom({"anthropic": 0.01}, fetched_age=7200),
        "missing_provider": lambda: headroom({"openai-codex": 0.01}),
        "no_file": lambda: tmp_path / "nope.json",
        "garbage": garbage,
        "disabled": lambda: headroom({"anthropic": 0.01}),
    }[case]()
    over = {"gate": {"enabled": False}} if case == "disabled" else {}
    ctx = kr.RoutingContext(conn, _cfg(path, **over))
    assert ctx.quota_verdict("anthropic", 0) is None


def test_failed_fetch_keeps_counting_while_its_reading_is_fresh(conn, headroom):
    """The snapshot keeps the last reading under its own fetched_at on a failed fetch; the gate
    reads it by age, not by ``ok`` (design § 4.1)."""
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05}, fetched_age=600)))
    v = ctx.quota_verdict("anthropic", 0)
    assert v is not None and v.required == 2
    assert ctx.quota().unknown == {}
    old = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05}, fetched_age=7200)))
    assert old.quota_verdict("anthropic", 0) is None
    assert "min old" in old.quota().unknown["anthropic"]


def test_headroom_read_once_per_context(conn, headroom, monkeypatch):
    path = headroom({"anthropic": 0.5})
    calls = []
    real = kr.read_headroom
    monkeypatch.setattr(kr, "read_headroom", lambda gate, now=None: calls.append(1) or real(gate, now=now))
    ctx = kr.RoutingContext(conn, _cfg(path))
    for _ in range(3):
        ctx.quota_verdict("anthropic", 0)
    assert len(calls) == 1


# --- decisions ------------------------------------------------------------------


def test_p0_skips_gated_anthropic_and_routes_to_codex(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05, "openai-codex": 0.9})))
    d = ctx.decide(_task(complexity="S", priority=0))
    assert d.source == "tier" and d.candidate.provider == "openai-codex"
    assert d.skipped[0]["reason"] == "quota: anthropic headroom 5% < 10% needs P2"


def test_p2_still_gets_anthropic(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05, "openai-codex": 0.9})))
    d = ctx.decide(_task(complexity="S", priority=2))
    assert d.source == "tier" and d.candidate.provider == "anthropic" and d.skipped == []


def test_all_gated_is_quota_held_with_retry_and_note(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    reset_a, reset_c = "2026-10-03T14:00:00+00:00", "2026-10-03T12:00:00Z"
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": (0.05, reset_a), "openai-codex": (0.05, reset_c)})))
    d = ctx.decide(_task(complexity="S", priority=1))
    assert d.source == "quota_held"
    assert d.retry_at == kr._parse_iso_epoch(reset_c)
    assert "anthropic headroom 5% < 10% needs P2" in d.note and "(card P1)" in d.note
    assert d.label().startswith("quota held")


def test_payg_not_used_after_gate_skip(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05})))
    d = ctx.decide(_task(complexity="M", priority=0))
    assert d.source == "quota_held"
    assert d.skipped[-1] == {"tier": "M", "model": "or-m", "provider": "openrouter",
                             "reason": "quota: no paid fallthrough"}


def test_payg_used_after_pure_rate_limit_skip(conn, headroom, monkeypatch):
    _pool(monkeypatch, blocked={"anthropic"})
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.9})))
    d = ctx.decide(_task(complexity="M", priority=0))
    assert d.source == "tier" and d.candidate.provider == "openrouter"


def test_on_exhausted_profile_does_not_bypass_quota_hold(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05}), on_exhausted="profile"))
    assert ctx.decide(_task(complexity="L", priority=0)).source == "quota_held"
    # Without a gate skip, on_exhausted: profile still applies.
    _pool(monkeypatch, blocked={"anthropic"})
    ctx2 = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.9}), on_exhausted="profile"))
    assert ctx2.decide(_task(complexity="L", priority=0)).source == "profile"


def test_pinned_and_profile_routes_gated_on_own_provider(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    path = headroom({"anthropic": 0.02, "openai-codex": 0.9})
    ctx = kr.RoutingContext(conn, _cfg(path))
    pinned = ctx.decide(_task(model_override="claude-x", provider_override="anthropic", priority=2))
    assert pinned.source == "quota_held" and pinned.candidate.model == "claude-x"
    assert ctx.decide(_task(model_override="claude-x", provider_override="anthropic", priority=3)).source == "pinned"
    assert ctx.decide(_task(model_override="gpt", provider_override="openai-codex")).source == "pinned"

    monkeypatch.setattr(kr, "_profile_model", lambda home: kr.TierCandidate("claude-p", "anthropic"))
    unl = ctx.decide(_task(priority=0))
    assert unl.source == "quota_held"
    monkeypatch.setattr(kr, "_profile_model", lambda home: None)
    assert ctx.decide(_task(priority=0)).source == "profile"  # unknown provider = open


def test_review_lane_gated(conn, headroom, monkeypatch):
    _pool(monkeypatch)
    review = [{"model": "rev", "provider": "anthropic"}, {"model": "or-rev", "provider": "openrouter"}]
    ctx = kr.RoutingContext(conn, _cfg(headroom({"anthropic": 0.05}), review=review))
    d = ctx.decide_review(_task(priority=0))
    assert d.source == "quota_held" and d.lane == "review"
    assert d.skipped[-1]["reason"] == "quota: no paid fallthrough"
    assert ctx.decide_review(_task(priority=2)).candidate.model == "rev"


# --- dispatcher -----------------------------------------------------------------


def test_dispatch_quota_hold_one_event_no_failure(conn, headroom, monkeypatch, all_assignees_spawnable):
    _use(monkeypatch, headroom({"anthropic": (0.05, "2026-10-03T14:00:00+00:00"), "openai-codex": 0.05}))
    _pool(monkeypatch)
    seen, spawn = _spawns()
    held = kb.create_task(conn, title="low", assignee="w", complexity="S", priority=0)
    urgent = kb.create_task(conn, title="urgent", assignee="w", complexity="S", priority=3)

    for _ in range(2):
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        assert (held, "quota_hold") in res.respawn_guarded

    assert seen == [(urgent, "claude-s", "anthropic")]
    task = kb.get_task(conn, held)
    assert task.status == "ready" and task.consecutive_failures == 0
    holds = [e for e in kb.list_events(conn, held) if e.kind == "routing_held"]
    assert len(holds) == 1
    assert holds[0].payload["reason"] == "quota_hold" and holds[0].payload["retry_at"]
    assert "needs P2" in holds[0].payload["note"]
    assert "quota_hold=1" in describe_suppression([res])


def test_held_card_does_not_consume_spawn_slot(conn, headroom, monkeypatch, all_assignees_spawnable):
    _use(monkeypatch, headroom({"anthropic": 0.05, "openai-codex": 0.9}),
         tiers={"L": [{"model": "claude-l", "provider": "anthropic"}],
                "S": [{"model": "gpt-s", "provider": "openai-codex"}]})
    _pool(monkeypatch)
    seen, spawn = _spawns()
    kb.create_task(conn, title="held", assignee="w", complexity="L", priority=1)
    later = kb.create_task(conn, title="later", assignee="w", complexity="S", priority=0)
    kbd.dispatch_once(conn, spawn_fn=spawn, max_spawn=1)
    assert [s[0] for s in seen] == [later]


def test_quota_held_review_does_not_reserve_slot(conn, headroom, monkeypatch, all_assignees_spawnable):
    _use(monkeypatch, headroom({"anthropic": 0.05, "openai-codex": 0.9}),
         review=[{"model": "rev", "provider": "anthropic"}])
    _pool(monkeypatch)
    seen, spawn = _spawns()
    rev = kb.create_task(conn, title="r", assignee="w", priority=0)
    conn.execute("UPDATE tasks SET status='review' WHERE id=?", (rev,))
    conn.commit()
    ready = kb.create_task(conn, title="s", assignee="w", complexity="S", priority=0)
    res = kbd.dispatch_once(conn, spawn_fn=spawn, max_spawn=1)
    assert [s[0] for s in seen] == [ready]
    res = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert (rev, "quota_hold") in res.respawn_guarded
    assert [s[0] for s in seen] == [ready]


def test_dry_run_prints_held_line(kanban_home, headroom, monkeypatch, capsys, all_assignees_spawnable):
    from hermes_cli import kanban as kcli
    from hermes_cli.kanban_parser import build_parser

    _use(monkeypatch, headroom({"anthropic": (0.05, "2026-10-03T14:00:00+00:00"), "openai-codex": 0.05}))
    _pool(monkeypatch)
    with kbc.connect_closing() as c:
        tid = kb.create_task(c, title="low", assignee="w", complexity="S", priority=0)
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(dest="cmd"))

    def run(*argv):
        return kcli.kanban_command(parser.parse_args(["kanban", *argv]))

    assert run("dispatch", "--dry-run") == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("Held (quota_hold):"))
    assert tid in line and "anthropic headroom 5% < 10% needs P2" in line and "(card P0)" in line
    assert "retry ~" in line
    assert f"Guarded (quota_hold): {tid}" not in out

    assert run("dispatch", "--dry-run", "--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["quota_held"][0]["task_id"] == tid and data["quota_held"][0]["retry_at"]


def test_route_cli_shows_quota_gate(kanban_home, headroom, monkeypatch, capsys):
    from hermes_cli import kanban as kcli
    from hermes_cli.kanban_parser import build_parser

    path = headroom({"anthropic": 0.05, "openai-codex": 0.9, "antigravity": None})
    monkeypatch.setattr("hermes_cli.kanban_route_cli._kanban_config", lambda: {"routing": {
        "enabled": True, "tiers": TIERS, "escalate": False,
        "quota_gate": {"enabled": True, "headroom_file": str(path)}}})
    _pool(monkeypatch)
    with kbc.connect_closing() as c:
        tid = kb.create_task(c, title="low", assignee="w", complexity="M", priority=0)
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(dest="cmd"))

    def run(*argv):
        return kcli.kanban_command(parser.parse_args(["kanban", *argv]))

    assert run("route", tid) == 0
    out = capsys.readouterr().out
    assert "Quota gate:" in out and "anthropic: headroom 5% (< 10%) -> needs P2" in out
    assert "antigravity: unknown" in out
    assert "-> quota held" in out and "no paid fallthrough" in out

    assert run("route", tid, "--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["task"]["source"] == "quota_held"
    by = {p["provider"]: p for p in data["quota_gate"]["providers"]}
    assert by["anthropic"]["required_priority"] == 2 and by["openai-codex"]["required_priority"] == 0


# --- per-model windows (``match``) ----------------------------------------------
# The 2026-10-29 16:47 headroom.json: antigravity gemini pool out, claude-gptoss pool
# full, binding = gemini. ``match`` is the model -> window contract the snapshot writes.

GEMINI = "gemini-3.8-flash-tiered"
CLAUDE = "claude-opus-5-5-high"


def _ag_window(name, headroom, match=None, resets="2026-11-01T13:08:20Z"):
    w = {"name": name, "label": f"{name} pool", "used_pct": (1 - headroom) * 100, "headroom": headroom,
         "resets_at": resets}
    if match is not None:
        w["match"] = match
    return w


def _write_ag(path, windows, *, binding_headroom=0.0, extra=None):
    providers = {"antigravity": {
        "ok": True, "fetched_at": "2026-10-29T16:47:00+00:00", "error": None, "windows": windows,
        "binding": {"name": "gemini", "headroom": binding_headroom, "resets_at": "2026-11-01T13:08:20Z"}},
        **(extra or {})}
    path.write_text(json.dumps({"schema": 2, "written_at_epoch": time.time() - 60, "providers": providers}))
    return path


@pytest.fixture
def ag(tmp_path):
    """``ag(windows=None)``: the 16:47 file; ``windows`` overrides the antigravity windows."""
    def write(windows=None, **kw):
        if windows is None:
            windows = [_ag_window("gemini", 0.0, ["gemini"]), _ag_window("claude-gptoss", 1.0, "*")]
        return _write_ag(tmp_path / "headroom.json", windows, **kw)
    return write


def test_model_gated_on_its_own_window(conn, ag):
    ctx = kr.RoutingContext(conn, _cfg(ag()))
    assert ctx.quota_verdict("antigravity", 1, model=CLAUDE) is None
    v = ctx.quota_verdict("antigravity", 1, model=GEMINI)
    assert v is not None and v.required == 3 and v.window == "gemini"
    assert v.describe() == "antigravity gemini headroom 0% < 3% needs P3"
    binding = ctx.quota_verdict("antigravity", 1)
    assert binding is not None and binding.window is None and binding.required == 3
    assert binding.describe() == "antigravity headroom 0% < 3% needs P3"  # today's text, byte-for-byte


def test_match_is_a_case_insensitive_prefix(conn, ag):
    ctx = kr.RoutingContext(conn, _cfg(ag()))
    assert ctx.quota_verdict("antigravity", 1, model="claude-gemini-x") is None  # not a prefix: falls to "*"
    v = ctx.quota_verdict("antigravity", 1, model="Gemini-3-flash")
    assert v is not None and v.window == "gemini"


def test_file_without_match_keeps_binding_for_every_model(conn, ag):
    ctx = kr.RoutingContext(conn, _cfg(ag([_ag_window("gemini", 0.0), _ag_window("claude-gptoss", 1.0)])))
    for model in (CLAUDE, GEMINI, None):
        v = ctx.quota_verdict("antigravity", 1, model=model)
        assert v is not None and v.window is None and v.required == 3


@pytest.mark.parametrize("bad", [
    pytest.param({"gemini": "gemini"}, id="string-not-list"),
    pytest.param({"gemini": []}, id="empty-list"),
    pytest.param({"gemini": [""]}, id="empty-prefix"),
    pytest.param({"gemini": [1]}, id="non-string"),
    pytest.param({"gemini": None}, id="null"),
    pytest.param({"gemini": ["gemini"], "headroom": None}, id="no-headroom"),
    pytest.param({"gemini": ["gemini"], "headroom": True}, id="bool-headroom"),
    pytest.param({"gemini": ["gemini"], "headroom": "0.5"}, id="string-headroom"),
    pytest.param({"gemini": "*"}, id="two-catch-alls"),
])
def test_malformed_match_fails_closed_to_the_binding(conn, ag, bad):
    """A broken gemini window must never let a gemini model through on the "*" window."""
    gemini = _ag_window("gemini", 0.0)
    gemini["match"] = bad["gemini"]
    if "headroom" in bad:
        gemini["headroom"] = bad["headroom"]
    ctx = kr.RoutingContext(conn, _cfg(ag([gemini, _ag_window("claude-gptoss", 1.0, "*")])))
    assert ctx.quota().windows == {}
    for model in (GEMINI, CLAUDE):
        v = ctx.quota_verdict("antigravity", 1, model=model)
        assert v is not None and v.window is None and v.required == 3


@pytest.mark.parametrize(("argon_first", "window"), [(True, "argon"), (False, "gemini")])
def test_first_matching_window_in_file_order_wins(conn, ag, argon_first, window):
    """Overlapping prefixes: the first window in file order gates the model (the producer's
    first-match rule), so a narrower pool gates its models only when written first."""
    gemini = _ag_window("gemini", 0.0, ["gemini"])
    argon = _ag_window("argon", 1.0, ["gemini-4-argon"])
    windows = [argon, gemini] if argon_first else [gemini, argon]
    ctx = kr.RoutingContext(conn, _cfg(ag([*windows, _ag_window("claude-gptoss", 1.0, "*")], binding_headroom=0.0)))
    v = ctx.quota_verdict("antigravity", 1, model="gemini-4-argon-high")
    if window == "argon":
        assert v is None
    else:
        assert v is not None and v.window == "gemini" and v.required == 3
    held = ctx.quota_verdict("antigravity", 1, model=GEMINI)
    assert held is not None and held.window == "gemini"
    assert ctx.quota_verdict("antigravity", 1, model=CLAUDE) is None


def test_no_catch_all_falls_back_to_binding(conn, ag):
    ctx = kr.RoutingContext(conn, _cfg(ag([_ag_window("gemini", 1.0, ["gemini"])], binding_headroom=0.0)))
    assert ctx.quota_verdict("antigravity", 1, model=GEMINI) is None
    v = ctx.quota_verdict("antigravity", 1, model=CLAUDE)
    assert v is not None and v.window is None


def test_tier_walk_skips_gemini_and_takes_antigravity_claude(conn, ag, monkeypatch):
    _pool(monkeypatch)
    tiers = {"S": [{"model": GEMINI, "provider": "antigravity"},
                   {"model": "claude-sonnet-4-6", "provider": "antigravity"}]}
    ctx = kr.RoutingContext(conn, _cfg(ag(), tiers=tiers))
    d = ctx.decide(_task(complexity="S", priority=1))
    assert d.source == "tier" and d.candidate.model == "claude-sonnet-4-6"
    assert d.skipped == [{"tier": "S", "model": GEMINI, "provider": "antigravity",
                          "reason": "quota: antigravity gemini headroom 0% < 3% needs P3"}]


def test_pinned_route_gated_on_its_models_window(conn, ag, monkeypatch):
    _pool(monkeypatch)
    ctx = kr.RoutingContext(conn, _cfg(ag()))
    assert ctx.decide(_task(model_override=CLAUDE, provider_override="antigravity", priority=1)).source == "pinned"
    held = ctx.decide(_task(model_override=GEMINI, provider_override="antigravity", priority=1))
    assert held.source == "quota_held" and "antigravity gemini headroom 0%" in held.note


def test_incident_replay_2026_10_29(conn, ag):
    """history.jsonl ts 1793272613: gemini used 97.2% (headroom 0.028 < 3%); claude-gptoss full."""
    ctx = kr.RoutingContext(conn, _cfg(ag([_ag_window("gemini", 0.028, ["gemini"]),
                                           _ag_window("claude-gptoss", 1.0, "*")], binding_headroom=0.028)))
    v = ctx.quota_verdict("antigravity", 1, model=GEMINI)
    assert v is not None and v.required == 3 and v.window == "gemini"
    assert ctx.quota_verdict("antigravity", 1, model=CLAUDE) is None


def test_anthropic_mode_ignores_model(conn, ag, tmp_path):
    mode = tmp_path / "mode.json"
    mode.write_text(json.dumps({"mode": "critical", "written_at_epoch": time.time() - 60, "reason": "test"}))
    anthropic = {"anthropic": {"ok": True, "windows": [{"name": "session", "headroom": 1.0, "match": "*"}],
                               "binding": {"name": "session", "headroom": 1.0}}}
    ctx = kr.RoutingContext(conn, _cfg(ag(extra=anthropic), gate={"mode_file": str(mode)}))
    v = ctx.quota_verdict("anthropic", 1, model="claude-opus-5-5")
    assert v is not None and v.kind == "mode" and v.required == 3


def test_route_cli_lists_windows(kanban_home, ag, monkeypatch, capsys):
    from hermes_cli import kanban as kcli
    from hermes_cli.kanban_parser import build_parser

    path = ag()
    monkeypatch.setattr("hermes_cli.kanban_route_cli._kanban_config", lambda: {"routing": {
        "enabled": True, "tiers": TIERS, "escalate": False,
        "quota_gate": {"enabled": True, "headroom_file": str(path)}}})
    _pool(monkeypatch)
    with kbc.connect_closing() as c:
        tid = kb.create_task(c, title="p1", assignee="w", complexity="S", priority=1)
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(dest="cmd"))
    assert kcli.kanban_command(parser.parse_args(["kanban", "route", tid])) == 0
    out = capsys.readouterr().out
    assert "antigravity: headroom 0% (< 3%) -> needs P3" in out  # provider line unchanged
    assert "-- gemini [gemini*]: headroom 0% (< 3%) -> needs P3" in out
    assert "ok claude-gptoss [*]: headroom 100% -> needs P0" in out

    assert kcli.kanban_command(parser.parse_args(["kanban", "route", tid, "--json"])) == 0
    by = {p["provider"]: p for p in json.loads(capsys.readouterr().out)["quota_gate"]["providers"]}
    assert [(w["name"], w["required_priority"]) for w in by["antigravity"]["windows"]] == [
        ("gemini", 3), ("claude-gptoss", 0)]
