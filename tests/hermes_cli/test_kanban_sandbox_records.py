"""A sandboxed worker changes only its own card's attachments and intake folder; new intakes go through a drop."""
import io
import json
import os
import shutil
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_sandbox as kbs
from hermes_cli import kanban_sandbox_records as records
from hermes_cli.config import _HERMES_HOME_SUBDIRS
from tests.hermes_cli import test_kanban_host_seal as seal
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _in_sandbox

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures: a base dir outside the masked /tmp,
host = control.host                     # a host with the board moved and not moved,
root, conn = seal.root, seal.conn       # and a temporary board (tenant ``boxed`` is sandboxed, ``open`` is not)

DEFAULT, NAMED, INTAKE = "kanban/attachments", "kanban/boards/x/attachments", "data/intake"
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(kbs.__file__)))


def _sh(script):
    return ["run", "sh", "-c", script]


def _folder(path, name="spec.md", text="original\n"):
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text(text)
    return path


# --- the sandbox ----------------------------------------------------------------------------

@needs_bwrap
@pytest.mark.parametrize("own_attachments", [DEFAULT, NAMED])
def test_only_the_cards_own_records_are_writable(host, own_attachments):
    root = host.root
    own = [_folder(root / own_attachments / "t_a"), _folder(root / INTAKE / "t_1")]
    others = [_folder(root / DEFAULT / "t_b"), _folder(root / NAMED / "t_c"), _folder(root / INTAKE / "t_2")]
    refused = [_sh(f"mv {root / d} {root / d}2") for d in (DEFAULT, NAMED, INTAKE, "data", "data/intake-new")]
    for other in others:
        spec, new = other / "spec.md", other.parent / "t_new"
        refused += [_sh(f"echo changed > {spec}"), _sh(f"rm {spec}"), ["write", f"{other}/new"],
                    _sh(f"echo changed > {own[0]}/f && mv {own[0]}/f {spec}"), ["rename", str(other), f"{other}2"],
                    ["write", f"{new}/f"], _sh(f"ln -s {own[0]} {new}")]
    lock = root / INTAKE / records.INTAKE_LOCK
    allowed = [*(["write", f"{folder}/sub/f"] for folder in own), *(_sh(f"echo changed > {f}/spec.md") for f in own),
               *(_sh(f"grep -q original {other}/spec.md") for other in others),
               _sh(f"flock -n {lock} true"), ["write", str(root / "data" / "intake-new" / "t_9" / "intake.json")],
               ["write", str(root / "data" / "other" / "f")]]
    late = [root / d / "t_late" for d in (DEFAULT, NAMED, INTAKE)]

    got_refused, got_allowed, got_late = _in_sandbox(
        host, refused, allowed, [["write", str(folder / "f")] for folder in late], own_records=own,
        between=lambda: [_folder(folder) for folder in late])

    assert [step for step, result in zip(refused, got_refused) if result == "ok"] == []
    assert dict(zip(map(str, allowed), got_allowed)) == dict.fromkeys(map(str, allowed), "ok")
    assert all("Read-only" in result for result in got_late), got_late
    assert [(other / "spec.md").read_text() for other in others] == ["original\n"] * 3
    assert not any((other.parent / "t_new").exists() for other in others)


@needs_bwrap
def test_a_card_attaches_and_completes_with_an_artifact(host, monkeypatch):
    root, db = host.root, host.root / "kanban.db"
    for name in _HERMES_HOME_SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    monkeypatch.delenv("HERMES_KANBAN_ATTACHMENTS_ROOT", raising=False)
    with kbc.connect_closing() as conn:
        card = kb.create_task(conn, title="x", assignee="default")
        run_id = kb.claim_task(conn, card).current_run_id
    own = records.own_records(root, card, None)
    assert own == [root / DEFAULT / card]
    (host.ws / "report.md").write_text("report")
    call = ("import base64, json; from tools import kanban_tools as t\n"
            "for out in (t._handle_attach({'filename': 'note.txt', 'content_base64': base64.b64encode(b'note').decode()}),\n"
            f"            t._handle_complete({{'summary': 'done', 'artifacts': [{str(host.ws / 'report.md')!r}]}})):\n"
            "    assert json.loads(out).get('ok'), out")
    (got,) = _in_sandbox(host, [["run", "env", f"HERMES_KANBAN_DB={db}", f"HERMES_HOME={root}", f"PYTHONPATH={_REPO}",
                                 f"HERMES_KANBAN_TASK={card}", f"HERMES_KANBAN_RUN_ID={run_id}",
                                 sys.executable, "-c", call]], own_records=own)
    assert got == ["ok"]
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, card).status == "done"
        assert {a.filename for a in kb.list_attachments(conn, card)} == {"note.txt", "report.md"}
    assert {p.name for p in own[0].iterdir()} == {"note.txt", "report.md"}


@pytest.mark.parametrize("link", ["data", "data/intake-new", INTAKE, f"{INTAKE}/.file.lock", f"{INTAKE}/t_1", DEFAULT,
                                  NAMED, f"{DEFAULT}/t_a"])
def test_a_link_in_place_of_a_record_folder_raises(tmp_path, link):
    root, elsewhere = tmp_path / ".hermes", tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "kanban" / "boards" / "x").mkdir(parents=True)
    (root / link).parent.mkdir(parents=True, exist_ok=True)
    (root / link).symlink_to(elsewhere)
    with pytest.raises(kbs.SandboxUnavailable, match=str(root / link)):
        records.record_binds(root, [root / DEFAULT / "t_a", root / INTAKE / "t_1"])
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("own", ["data", "kanban", INTAKE, f"{INTAKE}/..", f"{INTAKE}/t_1/sub", "data/other/t_1"])
def test_only_a_cards_folder_can_be_made_writable(tmp_path, own):
    root = tmp_path / ".hermes"
    (root / "kanban" / "boards").mkdir(parents=True)
    with pytest.raises(kbs.SandboxUnavailable, match="not a card's own folder"):
        records.record_binds(root, [root / own])


@needs_bwrap
def test_the_selftest_checks_the_record_folders_and_leaves_none_behind(host, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: host.home)
    for key, value in {**host.env, "HERMES_KANBAN_DB": str(host.root / "kanban.db")}.items():
        monkeypatch.setenv(key, value)
    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out)
    ok = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    for label in ("attachments folder", "intake folder"):
        assert ok[f"own {label} writable"] and ok[f"another card's {label} read-only"]
    assert list((host.root / DEFAULT).iterdir()) == []
    assert [p.name for p in (host.root / INTAKE).iterdir()] == [records.INTAKE_LOCK]


def test_the_selftest_probe_fails_on_a_writable_record_folder(tmp_path):
    own, other = _folder(tmp_path / "own"), _folder(tmp_path / "other")
    assert [r["ok"] for r in kbs._probe_card_folders([("x", str(own), str(other))])] == [True, False]


# --- which folders are the card's own -------------------------------------------------------

def _filed(root, conn, *, stage="impl", plan=None, filing=None, age=0):
    """``(intake, card)``: an intake filed ``age`` seconds ago and its stage card; None leaves a record out."""
    intake = seal._create(conn, title="intake")
    card = seal._create(conn, tenant="boxed", idempotency_key=f"intake:{intake}:{stage}")
    seal._sql(conn, "UPDATE tasks SET created_at=? WHERE id=?", int(time.time()) - age, intake)
    for name, record in (("intake.json", filing), ("plan.json", plan)):
        if record is not None:
            _folder(root / INTAKE / intake, name, json.dumps({k: card if v == "CARD" else v for k, v in record.items()}))
    return intake, card


@pytest.mark.parametrize("stage, filing, plan", [
    ("lreview", {"lreview": "CARD"}, None),
    ("impl", {"lreview": "t_0"}, {"impl": "CARD", "impl_tenant": "boxed"}),
    ("closeout", {"closeout": "CARD"}, {"impl": "t_0", "impl_tenant": "boxed", "skills": None}),
])
def test_a_stage_card_owns_its_intake_folder(root, conn, stage, filing, plan):
    intake, card = _filed(root, conn, stage=stage, filing=filing, plan=plan)
    assert records.own_records(root, card, None) == [root / DEFAULT / card, root / INTAKE / intake]


@pytest.mark.parametrize("filing, plan", [
    ({"lreview": "t_0"}, {"impl": "t_0", "impl_tenant": "boxed"}),       # the key names someone else's intake
    ({"lreview": "CARD"}, {"impl": "t_0", "impl_tenant": "open"}),       # the implementation runs on the host:
    ({"lreview": "CARD"}, {"impl": "t_0", "impl_tenant": "boxed", "skills": ["host-skill"]}),  # by its skill,
    ({"lreview": "CARD"}, {"impl": "t_0"}),                              # or by a record that does not say
    ({"lreview": "CARD", "impl": "t_0"}, None),
])
def test_a_card_gets_no_intake_folder_it_does_not_own(root, conn, filing, plan):
    _intake, card = _filed(root, conn, filing=filing, plan=plan)
    assert records.own_records(root, card, None) == [root / DEFAULT / card]


@pytest.mark.parametrize("key", [None, "intake:../t_1:impl", "intake:t_1/../t_2:impl", "intake:t_xyz:impl", "intake:t_1"])
def test_a_card_without_a_stage_key_owns_its_attachments_only(root, conn, key):
    card = seal._create(conn, idempotency_key=key)
    for intake in ("t_1", "t_2"):
        _folder(root / INTAKE / intake, "intake.json", json.dumps({"impl": card}))
    assert records.own_records(root, card, None) == [root / DEFAULT / card]


@pytest.mark.parametrize("task_id", ["../t_1", "t_1/..", "..", ".", "/etc"])
def test_a_task_id_that_is_a_path_raises(root, task_id):
    with pytest.raises(kbs.SandboxUnavailable, match="not a card id"):
        records.own_records(root, task_id, None)


def test_a_card_waits_for_its_intake_record_but_not_forever(root, conn):
    _intake, card = _filed(root, conn, stage="lreview")
    with pytest.raises(kbs.SandboxUnavailable, match="still being filed"):
        records.own_records(root, card, None)
    _intake, card = _filed(root, conn, stage="lreview", age=records.FILING_GRACE_SECONDS + 60)
    assert records.own_records(root, card, None) == [root / DEFAULT / card]


def test_an_intake_still_being_filed_costs_its_card_no_retry(root, conn, monkeypatch):
    """The dispatcher puts the start off before the gateway could lose the attempt, then starts the card."""
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr(kbs.shutil, "which", lambda _n: "/usr/bin/bwrap")
    monkeypatch.setattr(kbs, "_require_bind_fd", lambda _bwrap: None)
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    intake, card = _filed(root, conn, stage="lreview")
    seal._sql(conn, "UPDATE tasks SET status='done' WHERE id=?", intake)
    started = []

    def spawn(task, workspace, board=None):
        kbs.thin_client_preflight(task, board)
        started.append(task.id)

    for _ in range(3):
        assert kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2).auto_blocked == []
    row = conn.execute("SELECT status, consecutive_failures FROM tasks WHERE id=?", (card,)).fetchone()
    assert (row["status"], row["consecutive_failures"], started) == ("ready", 0, [])
    errors = [r[0] for r in conn.execute("SELECT error FROM task_runs WHERE task_id=?", (card,))]
    assert errors and all("still being filed" in e for e in errors)

    _drop(root, intake, lreview=card)
    kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
    assert started == [card] and (root / INTAKE / intake / "intake.json").is_file()


@pytest.mark.parametrize("card_is", [{"tenant": "open"}, {"tenant": "boxed", "skills": ["host-skill"]}])
def test_a_host_card_starts_after_its_intake_has_moved(root, conn, card_is):
    """What it writes to the intake's folder first would keep the drop out for good."""
    intake, card = _filed(root, conn, stage="lreview")
    seal._sql(conn, "UPDATE tasks SET tenant=?, skills=? WHERE id=?", card_is["tenant"],
              json.dumps(card_is.get("skills")), card)
    task = kb.get_task(conn, card)
    with pytest.raises(kbs.SandboxUnavailable, match="still being filed"):
        kbs.thin_client_preflight(task, None)
    drop = _drop(root, intake, lreview=card)
    kbs.thin_client_preflight(task, None)
    _folder(root / INTAKE / intake)  # the card writes its spec.md
    assert {p.name for p in (root / INTAKE / intake).iterdir()} == {"intake.json", "spec.md"} and not drop.exists()


def test_a_host_card_waits_for_no_record_when_it_has_no_new_intake(root, conn):
    _intake, old = _filed(root, conn, stage="lreview")
    seal._sql(conn, "UPDATE tasks SET tenant='open', created_at=created_at-? WHERE id=?",
              records.FILING_GRACE_SECONDS + 60, old)
    for card in (old, seal._create(conn)):
        assert kbs.thin_client_preflight(kb.get_task(conn, card), None) == b""


def test_a_drop_folder_that_cannot_be_listed_stops_no_card(root, conn, monkeypatch):
    drop = _drop(root)
    card = kb.get_task(conn, seal._create(conn))
    listdir = os.listdir

    def broken(path="."):
        if isinstance(path, int):  # adopt_drops lists the open folder
            raise OSError(5, "Input/output error")
        return listdir(path)

    monkeypatch.setattr(records.os, "listdir", broken)
    assert kbs.thin_client_preflight(card, None) == b""
    assert drop.is_dir()


def test_a_named_boards_card_owns_that_boards_attachments(root):
    (root / "kanban" / "boards" / "x").mkdir(parents=True)
    assert records.own_records(root, "t_a", "x") == [root / NAMED / "t_a"]


def test_the_worker_start_adopts_the_drop_then_grants_the_folder(root, conn, monkeypatch):
    """An L-review whose intake a sandboxed worker filed starts with its folder in place and writable."""
    intake, card = _filed(root, conn, stage="lreview")
    _drop(root, intake, lreview=card)
    seen = {}
    monkeypatch.setattr(kbs, "build_sandbox", lambda *a, **kw: seen.update(kw) or ("plan", b""))
    kbs.plan_for_managed_worker({"task_id": card, "tenant": "boxed", "workspace": str(root), "board": "default"},
                                ["true"], worker_env={}, profile_home=root)
    assert seen["own_records"] == [root / DEFAULT / card, root / INTAKE / intake]
    assert (root / INTAKE / intake / "intake.json").is_file()


# --- new intakes ----------------------------------------------------------------------------

def _drop(root, intake="t_1", **record):
    return _folder(root / "data" / "intake-new" / intake, "intake.json", json.dumps({"intake": intake, **record}))


def test_a_good_drop_moves_with_its_known_files_only(tmp_path):
    drop = _drop(tmp_path, title="new")
    _folder(drop, "plan.json", json.dumps({"intake": "t_1"}))
    _folder(drop, "existing-change.diff", "diff")
    _folder(drop, "spec.md", "not from file")
    _drop(tmp_path, ".new-t_2")  # `file` is still writing this one
    assert records.adopt_drops(tmp_path) == ["t_1"]
    moved = tmp_path / INTAKE / "t_1"
    assert {p.name for p in moved.iterdir()} == {"intake.json", "plan.json", "existing-change.diff"}
    assert json.loads((moved / "intake.json").read_text())["title"] == "new"
    assert [p.name for p in drop.parent.iterdir()] == [".new-t_2"]
    assert [p.name for p in moved.parent.iterdir()] == ["t_1"]
    assert records.adopt_drops(tmp_path) == []


def _link_file(tmp_path, drop):
    (drop / "intake.json").rename(tmp_path / "elsewhere.json")
    (drop / "intake.json").symlink_to(tmp_path / "elsewhere.json")


def _link_folder(tmp_path, drop):
    drop.rename(tmp_path / "elsewhere")
    drop.symlink_to(tmp_path / "elsewhere")


def _fifo(tmp_path, drop):
    os.mkfifo(drop / "plan.json")


def _oversize(tmp_path, drop):
    with open(drop / "existing-change.diff", "wb") as fh:
        fh.truncate(records.DROP_MAX_BYTES + 1)


def _mismatched(tmp_path, drop):
    _folder(drop, "intake.json", json.dumps({"intake": "t_2"}))


def _mismatched_plan(tmp_path, drop):
    _folder(drop, "plan.json", json.dumps({"intake": "t_2"}))


def _nested(tmp_path, drop):
    _folder(drop, "intake.json", "[" * 200_000)


def _no_record(tmp_path, drop):
    (drop / "intake.json").unlink()


@pytest.mark.parametrize("spoil", [_link_file, _link_folder, _fifo, _oversize, _mismatched, _mismatched_plan, _nested,
                                   _no_record])
def test_a_bad_drop_is_skipped_and_the_next_one_still_moves(tmp_path, spoil):
    spoil(tmp_path, _drop(tmp_path))
    _drop(tmp_path, "t_3")
    assert records.adopt_drops(tmp_path) == ["t_3"]
    assert [p.name for p in (tmp_path / INTAKE).iterdir()] == ["t_3"]
    assert os.path.lexists(tmp_path / "data" / "intake-new" / "t_1")


@pytest.mark.parametrize("existing", ["intake.json", "spec.md"])  # an old intake may have no intake.json
def test_a_drop_never_changes_an_intake_that_is_there(tmp_path, existing):
    there = _folder(tmp_path / INTAKE / "t_1", existing, "original")
    _drop(tmp_path, lreview="t_attacker")
    assert records.adopt_drops(tmp_path) == []
    assert [(p.name, p.read_text()) for p in there.iterdir()] == [(existing, "original")]


def test_a_drop_does_not_follow_a_link_in_place_of_the_intake(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / INTAKE).mkdir(parents=True)
    (tmp_path / INTAKE / "t_1").symlink_to(elsewhere)
    _drop(tmp_path)
    assert records.adopt_drops(tmp_path) == []
    assert list(elsewhere.iterdir()) == []


def test_a_drop_left_after_its_adoption_is_removed(tmp_path):
    drop = _drop(tmp_path)
    shutil.copytree(drop, tmp_path / INTAKE / "t_1")
    assert records.adopt_drops(tmp_path) == []
    assert not drop.exists()


def test_a_sandboxed_process_adopts_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(kbs.SANDBOX_ENV, kbs.SANDBOX_BWRAP)
    drop = _drop(tmp_path)
    assert records.adopt_drops(tmp_path) == [] and drop.is_dir()
