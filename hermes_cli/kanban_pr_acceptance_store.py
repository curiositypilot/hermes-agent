"""Persist acceptance with the same ownership snapshot as the terminal write.

Two contract kinds gate a terminal transition here: PR contracts
(``OWNER/REPO`` / PR URL, :mod:`hermes_cli.kanban_pr_acceptance`) and local
test contracts (``test:<cmd>``, :mod:`hermes_cli.kanban_test_gate`). Evidence
is collected outside SQLite transactions; ``record_acceptance`` re-checks the
captured run/status/contract under the caller's write lock.
"""
from __future__ import annotations

import json

from hermes_cli.kanban_db_connect import write_txn
from hermes_cli.kanban_host_seal import gate_refusal, resealing
from hermes_cli.kanban_pr_acceptance import _PR, collect_acceptance
from hermes_cli.kanban_test_gate import is_test_contract, refusal_detail, run_test_contract

_GATED_STATUSES = {"running", "ready", "blocked", "review"}


def _snapshot(conn, task_id):
    row = conn.execute("SELECT current_run_id, status, completion_contract FROM tasks WHERE id=?", (task_id,)).fetchone()
    return tuple(row) if row else None


def stage_contract_edit(conn, task_id, status, contract):
    """``kanban edit --completion-contract`` (validated *contract*): the ``{old, new}`` change,
    None when unchanged, False on done/archived (the gate already ran; an edit would rewrite
    history). A running gate sees the edit as a stale snapshot and refuses, never accepts."""
    if status in ("done", "archived"):
        return False
    old = _snapshot(conn, task_id)[2]
    return None if (old or "local-only") == contract else {"old": old, "new": contract}


def _run_test_gate(conn, task_id, snapshot):
    """Checks and runs one read of the card: a sandboxed worker can change the command or the
    workspace with SQL at any moment, also between a check and a second read."""
    from hermes_cli.kanban_db import get_task
    task = get_task(conn, task_id)
    if task is None or (task.current_run_id, task.status, task.completion_contract) != snapshot:
        return False
    return snapshot, run_test_contract(
        task.completion_contract, task.workspace_path, task_id, refused=gate_refusal(conn, task))


def prepare_acceptance(conn, task_id, expected_run_id, metadata):
    snapshot = _snapshot(conn, task_id)
    if snapshot is None:
        return False
    run_id, status, contract = snapshot
    if not contract or contract == "local-only":
        return None
    if status not in _GATED_STATUSES or (expected_run_id is not None and run_id != expected_run_id):
        return False
    if is_test_contract(contract):
        return _run_test_gate(conn, task_id, snapshot)
    published_pr = metadata.get("published_pr") if isinstance(metadata, dict) else None
    match = _PR.fullmatch(published_pr) if isinstance(published_pr, str) else None
    # Publication binds once. Retrying cannot replace the task's PR with a green sibling.
    if match and contract == match[1]:
        with write_txn(conn), resealing(conn, task_id):
            if _snapshot(conn, task_id) != snapshot:
                return False
            conn.execute("UPDATE tasks SET completion_contract=? WHERE id=?", (published_pr, task_id))
        snapshot = (run_id, status, published_pr)
        contract = published_pr
    # The assignee profile's gh login owns the repo: acceptance must not run as
    # the ambient login of whichever process completes the card (#122689).
    assignee = conn.execute("SELECT assignee FROM tasks WHERE id=?", (task_id,)).fetchone()["assignee"]
    return snapshot, collect_acceptance(contract, published_pr, assignee=assignee)


def prepare_test_gate(conn, task_id, expected_run_id):
    """``request_review`` gate: only ``test:`` contracts apply (PR contracts
    gate the final ``done``). None = no gate; False = stale ownership."""
    snapshot = _snapshot(conn, task_id)
    if snapshot is None or not is_test_contract(snapshot[2]):
        return None
    if snapshot[1] not in _GATED_STATUSES or (expected_run_id is not None and snapshot[0] != expected_run_id):
        return False
    return _run_test_gate(conn, task_id, snapshot)


def record_acceptance(conn, task_id, acceptance):
    """Called under the terminal transition's write_txn, before its UPDATE."""
    from hermes_cli.kanban_db import _append_event
    snapshot, receipt = acceptance
    if _snapshot(conn, task_id) != snapshot:
        return False
    test_gate = receipt.get("kind") == "test_gate"
    _append_event(conn, task_id, "test_gate" if test_gate else "pr_acceptance", receipt, run_id=snapshot[0])
    if test_gate and snapshot[0] is not None:
        # The open run carries the receipt even when the transition is refused.
        row = conn.execute("SELECT metadata FROM task_runs WHERE id=?", (snapshot[0],)).fetchone()
        try:
            current = json.loads(row["metadata"]) if row and row["metadata"] else {}
        except (TypeError, ValueError):
            current = {}
        if not isinstance(current, dict):
            current = {}
        conn.execute("UPDATE task_runs SET metadata=? WHERE id=?",
                     (json.dumps(_merge_receipt(current, receipt), ensure_ascii=False), snapshot[0]))
    if not receipt["ok"]:
        if test_gate:
            detail = refusal_detail(receipt)
        else:
            detail = f"PR acceptance {receipt['classification']}: {receipt.get('detail', '')} {receipt['recovery']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt["ok"]


def _merge_receipt(meta, receipt):
    """The receipt always lands under ``test_gate``; it fills ``tests`` only when the
    implementer left none (or ``tests`` is a prior attempt's receipt), so the
    implementer's own test evidence survives the gate."""
    merged = {**meta, "test_gate": receipt}
    tests = meta.get("tests")
    if not tests or (isinstance(tests, dict) and tests.get("kind") == "test_gate"):
        merged["tests"] = receipt
    return merged


def with_test_receipt(metadata, acceptance):
    """Handoff metadata with the passing test receipt under ``test_gate``, and under
    ``tests`` only when the handoff carries no ``tests`` of its own (see ``_merge_receipt``)."""
    if not acceptance or acceptance[1].get("kind") != "test_gate":
        return metadata
    return _merge_receipt(metadata if isinstance(metadata, dict) else {}, acceptance[1])
