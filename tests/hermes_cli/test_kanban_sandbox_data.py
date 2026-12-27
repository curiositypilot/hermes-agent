"""A sandboxed worker reads ``data`` and changes only what its own plugins and its own intake write there."""
import io
import json
import os
import stat

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import needs_bwrap
from tests.hermes_cli.test_kanban_sandbox_control_paths import _in_sandbox

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # shared fixtures: a base dir outside the masked /tmp
host = control.host                     # and a host with the board moved and not moved

STATE = ("model-routing/policy.json", "kanban-orchestrator/pending_send.json", "quota/mode.json",
         "memory-system/verification.db", "bank-curator/state.json")
LOGS = ("policy_gate/audit.jsonl", "kanban_preflight/gate.jsonl", "context_ledger/2026-12-27.jsonl",
        *kbs.DATA_RW_FILES)


@pytest.fixture
def data(host):
    data = host.root / "data"
    for name in STATE:
        (data / name).parent.mkdir(exist_ok=True)
        (data / name).write_text("original")
    return data


def _sh(script):
    return ["run", "sh", "-c", script]


def _work(host, *batches, **kw):
    """For each batch of steps: ``{step: result}``."""
    return [dict(zip(map(str, steps), got)) for steps, got in zip(batches, _in_sandbox(host, *batches, **kw))]


def _all_ok(results):
    assert {step: r for step, r in results.items() if r != "ok"} == {}


def _all_read_only(results):
    assert {step: r for step, r in results.items() if "Read-only" not in r} == {}


@needs_bwrap
def test_host_state_is_readable_and_cannot_be_changed(host, data):
    receipts = data / "postflight"
    changes = [["write", str(data / "new.json")], ["write", str(data / "newdir" / "f")]]
    for path in (data / name for name in STATE):
        changes += [["write", str(path)], _sh(f"echo changed > {path}"), _sh(f"rm {path}"),
                    _sh(f"echo changed > {path}.tmp && mv {path}.tmp {path}"),
                    ["rename", str(path.parent), f"{path.parent}2"]]
    # Neither a file moved out of a writable folder nor a hard link into one gets round the bind.
    indirect = [_sh(f"echo changed > {receipts}/f && mv {receipts}/f {data / STATE[0]}"),
                ["run", "ln", str(data / STATE[0]), str(receipts / "link")],
                ["rename", str(data), f"{data}2"], ["rename", str(receipts), f"{receipts}2"]]
    reads = [_sh(f"grep -q original {data / name}") for name in STATE]
    late = data / "late" / "state.json"

    def add_late():
        late.parent.mkdir()
        late.write_text("original")

    got_changes, got_indirect, got_reads, got_late = _work(
        host, changes, indirect, reads, [["write", str(late)], ["write", str(late.parent / "new")]], between=add_late)
    _all_read_only({step: r for step, r in got_changes.items() if "'rename'" not in step})
    assert "ok" not in [*got_changes.values(), *got_indirect.values()]
    _all_ok(got_reads)
    _all_read_only(got_late)
    assert {(data / name).read_text() for name in STATE} == {"original"}


@needs_bwrap
def test_the_plugins_files_and_the_cards_intake_stay_writable(host, data):
    own, receipt = data / "intake" / "t_1", data / "postflight" / "t_a-1-gate.json"
    own.mkdir(parents=True)
    (data / "ask_contract_gate.jsonl").write_text("before\n")  # one log is there already, the other is created
    (got,) = _work(host, [
        *(_sh(f"echo row >> {data / name}") for name in LOGS),
        _sh(f"echo 1 > {receipt}.tmp && mv {receipt}.tmp {receipt}"),
        ["write", str(data / "kanban_preflight" / "stamps" / "s")],
        ["write", str(own / "spec.md")], ["write", str(data / "intake-new" / "t_9" / "intake.json")],
        _sh(f"flock -n {data / 'intake' / '.file.lock'} true"),
    ], own_records=[own])
    _all_ok(got)
    assert {name: (data / name).read_text() for name in LOGS} == {
        name: "before\nrow\n" if name == "ask_contract_gate.jsonl" else "row\n" for name in LOGS}
    assert receipt.read_text() == "1\n"


@needs_bwrap
def test_a_tenant_can_be_given_one_data_folder(host, data):
    granted, sibling = data / "bank-curator" / "backups", data / "bank-curator" / "other"
    for folder in (granted, sibling):
        folder.mkdir()
    steps = [["write", str(folder / "f")] for folder in (granted, sibling, data / "bank-curator", data / "quota")]
    (before,), (after,) = _work(host, steps), _work(host, steps, rw_paths=[str(granted)])
    _all_read_only(before)
    assert after.pop(str(steps[0])) == "ok"
    _all_read_only(after)


@needs_bwrap
def test_the_owner_token_stays_hidden(host, data):
    token = data / "memory-view" / "owner-token"
    (got,) = _in_sandbox(host, [_sh(f"grep -q OWNER {token}"), _sh(f"grep -q original {data / STATE[0]}")])
    assert got[0] != "ok" and got[1] == "ok"


def test_missing_entries_are_created_and_existing_ones_are_left_alone(tmp_path):
    kbs.data_binds(tmp_path)
    data = tmp_path / "data"
    files = [data / name for name in kbs.DATA_RW_FILES]
    assert all((data / name).is_dir() for name in kbs.DATA_RW_DIRS)
    assert [(stat.S_IMODE(f.stat().st_mode), f.read_text()) for f in files] == [(0o600, "")] * len(files)
    files[0].write_text("row\n")
    os.utime(files[0], (1, 1))
    kbs.data_binds(tmp_path)
    assert files[0].read_text() == "row\n" and files[0].stat().st_mtime == 1


@pytest.mark.parametrize("dangling", [True, False])
@pytest.mark.parametrize("link", ["data", "data/memory-system", *(f"data/{d}" for d in kbs.DATA_RW_DIRS),
                                  *(f"data/{f}" for f in kbs.DATA_RW_FILES)])
def test_a_link_in_place_of_an_entry_is_refused(tmp_path, link, dangling):
    root, elsewhere = tmp_path / ".hermes", tmp_path / "elsewhere"
    if not dangling:
        elsewhere.touch() if link.endswith(".jsonl") else elsewhere.mkdir()
    (root / link).parent.mkdir(parents=True)
    (root / link).symlink_to(elsewhere)
    with pytest.raises(kbs.SandboxUnavailable, match=str(root / link)):
        kbs.data_binds(root)
    assert elsewhere.exists() is not dangling
    assert dangling or elsewhere.is_file() or list(elsewhere.iterdir()) == []


@needs_bwrap
@pytest.mark.parametrize("broken", [False, True])
def test_the_selftest_checks_data(host, data, monkeypatch, broken):
    monkeypatch.setattr("pathlib.Path.home", lambda: host.home)
    for key, value in {**host.env, "HERMES_KANBAN_DB": str(host.root / "kanban.db")}.items():
        monkeypatch.setenv(key, value)
    if broken:  # the bind before this change, and no writable list
        monkeypatch.setattr(kbs, "data_binds", lambda root: ["--bind", str(data), str(data), "--ro-bind",
                                                             str(data / "postflight"), str(data / "postflight")])
        (data / "postflight").mkdir()
    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out)
    ok = {r["check"]: r["ok"] for r in json.loads(out.getvalue())["checks"]}
    for folder in (data, *(data / d for d in ("model-routing", "quota", "kanban-orchestrator"))):
        assert ok[f"control path {folder} read-only"] is not broken
    assert ok[f"data folder {data / 'postflight'} writable"] is not broken
    if not broken:
        assert all(ok[f"data folder {data / d} writable"] for d in kbs.DATA_RW_DIRS)
        assert all(ok[f"data file {data / f} writable"] for f in kbs.DATA_RW_FILES)
        assert [(data / f).read_text() for f in kbs.DATA_RW_FILES] == ["", ""]
    assert list(data.rglob(".sandbox-selftest-*")) == []
