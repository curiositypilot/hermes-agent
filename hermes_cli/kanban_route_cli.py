"""``hermes kanban route`` and ``set-complexity``: the CLI of ``kanban.routing``."""

from __future__ import annotations

import argparse
from typing import Any, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_fork_layer import normalize_complexity, set_complexity
from hermes_cli.kanban_ops import _kanban_config
from hermes_cli.kanban_output import _err, _fmt_ts, _print_json


def _cmd_set_complexity(args: argparse.Namespace) -> int:
    raw = (args.complexity or "").strip()
    try:
        with kbc.connect_closing() as conn:
            if raw.lower() == "auto":
                from hermes_cli import kanban_routing as kr
                task = kb.get_task(conn, args.task_id)
                if task is None:
                    return _err(f"no such task: {args.task_id}")
                est = kr.estimate_complexity(task.title, task.body, task_id=task.id)
                if not (est.get("ok") and est.get("complexity")):
                    return _err(f"kanban: estimate failed: {est.get('reason') or 'no complexity in reply'}", 1)
                ok = set_complexity(conn, args.task_id, est["complexity"], source="estimator")
                if ok:
                    why = f" — {est['rationale']}" if est.get("rationale") else ""
                    print(f"Estimated {args.task_id}: {est['complexity']} (~{est.get('est_tokens') or '?'} tokens){why}")
                    return 0
            else:
                ok = set_complexity(conn, args.task_id, raw)
    except (ValueError, RuntimeError) as exc:
        return _err(f"kanban: {exc}", 2)
    if not ok:
        return _err(f"no such task: {args.task_id}")
    value = normalize_complexity(raw)
    print(f"Set complexity on {args.task_id}: {value} (applies on next dispatch)" if value
          else f"Cleared complexity on {args.task_id}")
    return 0


def _quota_gate_view(ctx: Any, cfg: Any, task: Any) -> dict:
    """``kanban.routing.quota_gate`` state for ``route``: the mode, file age and, per
    provider in the headroom file, headroom and the priority the gate requires."""
    from hermes_cli import kanban_routing as kr

    gate = cfg.quota_gate
    snap = ctx.quota()
    mode = ctx.quota_mode()
    providers = []
    for name in sorted(snap.providers):
        req = kr.gate_requirement(snap, name)
        if req is None:  # pragma: no cover - name comes from snap.providers
            continue
        if name == kr.MODE_PROVIDER and mode.active:
            providers.append({"provider": name, "headroom": req.headroom, "required_priority": mode.min_priority,
                              "mode": mode.mode, "resets_at": int(mode.resets_at) if mode.resets_at else None})
            continue
        providers.append({
            "provider": name, "headroom": req.headroom, "required_priority": req.required,
            "band_below": req.below, "resets_at": int(req.resets_at) if req.resets_at else None,
            **_quota_windows_view(snap, name)})
    for name, why in sorted(snap.unknown.items()):
        providers.append({"provider": name, "headroom": None, "required_priority": 0,
                          "band_below": None, "resets_at": None, "unknown": why})
    if task is None:
        own, gate_p, via = None, None, ""
    else:
        own, gate_p, ids = ctx.gate_priority(task)
        via = kr.format_gate_via(ids)
    return {
        "mode": {"file": mode.path, "status": mode.status, "mode": mode.mode, "active": mode.active,
                 "min_priority": mode.min_priority, "reason": mode.reason, "since": mode.since,
                 "age_seconds": int(mode.age_seconds) if mode.age_seconds is not None else None,
                 "spend_down": gate.enabled and mode.spend_down, "line": mode.describe()},
        "enabled": gate.enabled, "file": snap.path, "status": snap.status,
        "age_seconds": int(snap.age_seconds) if snap.age_seconds is not None else None,
        "max_age_seconds": gate.max_age_seconds, "payg_providers": list(gate.payg_providers),
        "level_gate": [{"below": below, "min_priority": prio} for below, prio in kr.LEVEL_GATE],
        "card_priority": own,
        "gate_priority": gate_p,
        "gate_via": via,
        "providers": providers,
        **_session_inflight_view(ctx, gate),
    }


def _session_inflight_view(ctx: Any, gate: Any) -> dict:
    """``in_flight`` (per capped provider: running / cap) and ``session`` (Anthropic
    session floor: headroom, floor, P3 when below, ``old_reading`` when only a reading
    past ``max_age_seconds`` holds it; None = no usable session window)."""
    from hermes_cli import kanban_routing as kr

    counts = ctx.in_flight()
    window = ctx.session_window()
    session = None if window is None else {
        "headroom": window.headroom, "floor": gate.session_floor,
        "resets_at": int(window.resets_at) if window.resets_at else None,
        "required_priority": kr.SESSION_FLOOR_PRIORITY if window.headroom < gate.session_floor else 0,
        "old_reading": kr.MODE_PROVIDER not in ctx.quota().sessions}
    return {"in_flight": [{"provider": p, "running": counts.get(p, 0), "cap": cap} for p, cap in gate.max_in_flight],
            "session": session, "session_floor": gate.session_floor}


def _quota_windows_view(snap: Any, provider: str) -> dict:
    """``{"windows": [...]}`` for a provider whose headroom file carries ``match``
    windows (each gates its own models), else ``{}``."""
    from hermes_cli import kanban_routing as kr

    rows = []
    for w in snap.windows.get(provider, []):
        required, below = kr.required_priority(w.headroom)
        rows.append({"name": w.name, "match": w.match if w.match == "*" else list(w.match),
                     "headroom": w.headroom, "required_priority": required, "band_below": below,
                     "resets_at": int(w.resets_at) if w.resets_at else None})
    return {"windows": rows} if rows else {}


def _card_gate_line(q: dict) -> Optional[str]:
    """``card P{n}:`` or, when a descendant raised the gate, ``card P{own}, gate P{eff} via {ids}:``."""
    own = q.get("card_priority")
    if own is None:
        return None
    via = q.get("gate_via") or ""
    if via:
        return f"card P{own}, gate P{q['gate_priority']} via {via}:"
    return f"card P{own}:"


def _print_quota_gate(q: dict) -> None:
    m = q.get("mode") or {}
    if m:
        off = "" if q["enabled"] else " [advisory: gate disabled]"
        spend = " — spend-down: Opus first, quota parks woken" if m.get("spend_down") else ""
        print(f"\nQuota mode: {m['line']}{spend}{off}")
    if not q["enabled"]:
        print("\nQuota gate: disabled (kanban.routing.quota_gate.enabled: false)")
        return
    age = f", age {q['age_seconds']}s" if q["age_seconds"] is not None else ""
    s = q.get("session")
    floor_note = " except the session floor" if s and s["old_reading"] else ""
    open_note = "" if q["status"] == "ok" else f" — headroom unknown, gate OPEN{floor_note}"
    print(f"\nQuota gate: {q['file']} ({q['status']}{age}, max {q['max_age_seconds']}s){open_note}")
    print("  level gate: " + ", ".join(f"< {lv['below'] * 100:.0f}% needs P{lv['min_priority']}"
                                       for lv in q.get("level_gate", [])))
    if q["payg_providers"]:
        print(f"  no paid fallthrough after a gate skip: {', '.join(q['payg_providers'])}")
    for row in q.get("in_flight", []):
        full = " (full: held)" if row["running"] >= row["cap"] else ""
        print(f"  in-flight cap {row['provider']}: {row['running']}/{row['cap']}{full}")
    if s is None:
        print(f"  session floor {q.get('session_floor', 0) * 100:.0f}%: no fresh anthropic session window -> inert")
    else:
        need = f"needs P{s['required_priority']}" if s["required_priority"] else "no requirement"
        old = " (old reading, holds until the reset)" if s["old_reading"] else ""
        print(f"  session floor {s['floor'] * 100:.0f}%: anthropic session {s['headroom'] * 100:.0f}% left -> {need}{old}")
    card_line = _card_gate_line(q)
    if card_line:
        print(f"  {card_line}")
    gate_p = q["gate_priority"]
    for p in q["providers"]:
        if p["headroom"] is None:
            print(f"  ?  {p['provider']}: unknown ({p.get('unknown')}) -> gate open"
                  f"{floor_note if p['provider'] == 'anthropic' else ''}")
            continue
        mark = "ok " if gate_p is None or gate_p >= p["required_priority"] else "-- "
        if p.get("mode"):
            print(f"  {mark}{p['provider']}: headroom {p['headroom'] * 100:.0f}% -> quota mode {p['mode']} "
                  f"needs P{p['required_priority']} (level gate not used)")
            continue
        band = f" (< {p['band_below'] * 100:.0f}%)" if p["band_below"] is not None else ""
        print(f"  {mark}{p['provider']}: headroom {p['headroom'] * 100:.0f}%{band} -> needs P{p['required_priority']}")
        for w in p.get("windows", []):
            wmark = "ok " if gate_p is None or gate_p >= w["required_priority"] else "-- "
            wband = f" (< {w['band_below'] * 100:.0f}%)" if w["band_below"] is not None else ""
            match = w["match"] if w["match"] == "*" else ", ".join(f"{m}*" for m in w["match"])
            print(f"      {wmark}{w['name']} [{match}]: headroom {w['headroom'] * 100:.0f}%{wband} "
                  f"-> needs P{w['required_priority']}")


def _cmd_route(args: argparse.Namespace) -> int:
    """Routing preview: tier table with live availability, plus one task's decision."""
    from hermes_cli import kanban_routing as kr

    cfg = kr.load_routing_config(_kanban_config())
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, args.task_id) if args.task_id else None
        if args.task_id and task is None:
            return _err(f"no such task: {args.task_id}")
        ctx = kr.RoutingContext(conn, cfg)
        home = kr.resolve_profile_home(task.assignee if task else None)
        tiers: list[dict[str, Any]] = []
        for tier in kr.TIER_ORDER:
            rows = []
            # Effective walk order: Opus first in spend-down, else the configured order.
            for cand in ctx.order_tier(cfg.tiers.get(tier, ())):
                avail = ctx.availability(cand, home)
                rows.append({**cand.as_dict(), "available": avail.available, "reason": avail.reason,
                             "until": int(avail.until) if avail.until else None})
            tiers.append({"tier": tier, "candidates": rows})
        review = []
        for cand in ctx.spend_down_order(cfg.review):
            avail = ctx.availability(cand, home)
            review.append({**cand.as_dict(), "available": avail.available, "reason": avail.reason,
                           "until": int(avail.until) if avail.until else None})
        lane = "review" if task is not None and task.status == "review" else "ready"
        decision = ctx.decide_for_lane(task, lane, home) if task is not None else None
        queued = ctx.queued_priority_work() if decision is not None and decision.source == "upkeep_held" else []
        quota = _quota_gate_view(ctx, cfg, task)
    if getattr(args, "json", False):
        _print_json({
            "enabled": cfg.enabled, "unlabeled": cfg.unlabeled, "escalate": cfg.escalate,
            "on_exhausted": cfg.on_exhausted, "cooldown_seconds": cfg.cooldown_seconds,
            "auto_label": cfg.auto_label, "tiers": tiers, "review": review,
            "quota_gate": quota,
            "task": None if task is None else {
                "id": task.id, "complexity": task.complexity, "lane": lane,
                **({"decision": decision.label(), **decision.event_payload()} if decision is not None
                   else {"decision": "pinned / profile model (no kanban.routing.review)"}),
            },
        })
        return 0
    state = "ENABLED" if cfg.enabled else "disabled (kanban.routing.enabled: false — dispatch ignores tiers)"
    print(f"Routing: {state}")
    print(f"  unlabeled={cfg.unlabeled}  escalate={cfg.escalate}  on_exhausted={cfg.on_exhausted}  "
          f"cooldown={cfg.cooldown_seconds}s  auto_label={cfg.auto_label}")
    def _rows(heading: str, cands: list[dict], empty: str) -> None:
        print(f"\n{heading}:" + ("" if cands else f"  ({empty})"))
        for c in cands:
            mark = "ok " if c["available"] else "-- "
            label = f"{c['provider']}:{c['model']}" if c["provider"] else c["model"]
            extra = f" reasoning={c['reasoning']}" if c["reasoning"] else ""
            until = f" until {_fmt_ts(c['until'])}" if c["until"] else ""
            print(f"  {mark}{label}{extra}  [{c['reason']}{until}]")

    for t in tiers:
        _rows(f"Tier {t['tier']}", t["candidates"], "no candidates")
    _rows("Review lane", review, "not set: reviewers use the card pin / profile model")
    _print_quota_gate(quota)
    if task is not None:
        print(f"\nTask {task.id} (lane={lane}, complexity={task.complexity or '-'}, assignee={task.assignee or '-'}):")
        if decision is None:
            print("  -> pinned / profile model (no kanban.routing.review)")
            return 0
        print(f"  -> {decision.label()}")
        if decision.source in ("quota_held", "upkeep_held") and decision.retry_at:
            print(f"     retry ~{_fmt_ts(int(decision.retry_at))}")
        if queued:
            print(f"     queued: {', '.join(queued[:5])}")
        for s in decision.skipped:
            where = f"{s['tier']} " if s.get("tier") else ""
            print(f"     skipped {where}{s.get('provider') or ''}:{s['model']} ({s['reason']})")
    return 0


ROUTE_COMMANDS = {"set-complexity": _cmd_set_complexity, "route": _cmd_route}
