"""``kanban.sandbox_ssh_keys``: one card sees its own SSH key, everything else in ~/.ssh stays hidden."""
import io
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, _task, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

KEY = "id_mac"
CARD = "t_9"  # the id base._task gives its card


def _host(tmp_path, make=_fake_host):
    """A fake host whose ~/.ssh holds the fixture's id_ed25519 plus the key a card may be granted."""
    host = make(tmp_path)
    (host.home / ".ssh" / KEY).write_text("MAC KEY")
    return host


def _build(host, names, command=("true",), **kw):
    return kbs.build_sandbox(list(command), worker_env=host.env, workspace=host.ws, run_key="t_ssh-r1",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             bwrap=shutil.which("bwrap") or "/usr/bin/bwrap", tenant="app",
                             **({"ssh_keys": names} | kw))


def _argv(host, names):
    plan = _build(host, names)
    plan.close()
    # fd numbers differ per build; everything else must be comparable.
    return ["FD" if i and plan.argv[i - 1] in ("--ro-bind-data", "--bind-fd") else a for i, a in enumerate(plan.argv)]


def _run(host, names, command):
    plan = _build(host, names, command)
    try:
        return subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()


def _cfg(keys):
    return {"sandbox": "bwrap", "sandbox_tenants": ["pilot"], "sandbox_ssh_keys": keys}


def _plan(host, task_id, **kw):
    return kbs.plan_for_managed_worker({"tenant": "pilot", "skills": [], "workspace": str(host.ws),
                                        "task_id": task_id, "run_id": 1}, ["true"], worker_env=host.env,
                                       profile_home=host.root, **kw)


# --- who gets a key -------------------------------------------------------------------------

def test_default_grants_no_key():
    from hermes_cli.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["kanban"]["sandbox_ssh_keys"] == {}


@pytest.mark.parametrize("task_id,expected", [
    (CARD, [KEY]),
    ("t_8", []),         # another card of the same tenant
    (CARD + "0", []),    # the listed id is a prefix of this one
    (CARD[:-1], []),     # and the other way round
    (None, []),
    ("", []),
])
def test_managed_worker_grants_only_the_listed_card(tmp_path, monkeypatch, task_id, expected):
    monkeypatch.setattr(kbs, "_kanban_config", lambda: _cfg({CARD: [KEY], "": [KEY]}))
    seen = {}
    monkeypatch.setattr(kbs, "build_sandbox", lambda command, **kw: seen.update(kw) or SimpleNamespace())
    _plan(_host(tmp_path), task_id)
    assert list(seen["ssh_keys"]) == expected


def test_a_list_instead_of_a_card_map_is_refused():
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_ssh_keys"):
        kbs.card_ssh_keys({"sandbox_ssh_keys": [KEY]}, CARD)


# --- the argv -------------------------------------------------------------------------------

def test_no_key_leaves_the_arguments_unchanged(tmp_path):
    host = _host(tmp_path)
    plain, granted = _argv(host, []), _argv(host, [KEY])
    assert not any(str(kbs.SSH_CONFIG_DROPINS) in a or a.endswith(KEY) for a in plain)
    # A grant only inserts one block; what surrounds it is the ungranted argv.
    i = granted.index(str(host.home / ".ssh" / KEY)) - 1
    extra = len(granted) - len(plain)
    assert extra > 0 and granted[:i] + granted[i + extra:] == plain


def test_each_key_is_bound_read_only_after_every_mask(tmp_path):
    host = _host(tmp_path)
    keys = [str(host.home / ".ssh" / n) for n in (KEY, "id_ed25519")]
    argv = _argv(host, [KEY, "id_ed25519"])
    masks = [i for i, a in enumerate(argv)
             if (a == "--tmpfs" and argv[i + 1].startswith(str(host.home)))
             or (a == "--ro-bind" and argv[i + 1] == "/dev/null")]
    assert str(host.home / ".ssh") in [argv[i + 1] for i in masks]
    for key in keys:
        i = argv.index(key)
        assert argv[i - 1:i + 2] == ["--ro-bind", key, key] and i > max(masks)


# --- what is refused ------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "sub/key", ".hidden", "link", "dangling", "sub"])
def test_refused_name_fails_the_build(tmp_path, name):
    host = _host(tmp_path)
    ssh = host.home / ".ssh"
    (host.home / "x").write_text("X")
    (ssh / ".hidden").write_text("X")
    (ssh / "sub").mkdir()
    (ssh / "sub" / "key").write_text("X")
    (ssh / "link").symlink_to(ssh / "id_ed25519")
    (ssh / "dangling").symlink_to(ssh / "gone")
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_ssh_keys"):
        _build(host, [KEY, name])


def test_missing_key_is_skipped(tmp_path):
    host = _host(tmp_path)
    assert _argv(host, ["id_gone"]) == _argv(host, [])


def test_refused_entry_stops_the_spawn_of_that_card_only(tmp_path, monkeypatch):
    """Dispatcher preflight and gateway spawn agree, both looking the entry up by card id in the
    real config.yaml."""
    host = _host(tmp_path)

    def write_config(keys):
        (host.root / "config.yaml").write_text(json.dumps({"kanban": _cfg(keys)}), encoding="utf-8")

    monkeypatch.setattr(kbs.Path, "home", lambda: host.home)
    monkeypatch.setattr(kbs.shutil, "which", lambda _n: "/usr/bin/bwrap")
    monkeypatch.setenv("HERMES_HOME", str(host.root))
    write_config({CARD: ["../x"]})
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_ssh_keys"):
        kbs.thin_client_preflight(_task("pilot"))
    with pytest.raises(kbs.SandboxUnavailable, match="sandbox_ssh_keys"):
        _plan(host, CARD)

    write_config({"t_other": ["../x"]})
    assert kbs.thin_client_preflight(_task("pilot")) == b""
    _plan(host, CARD)[0].close()


# --- the real sandbox -----------------------------------------------------------------------

@needs_bwrap
def test_worker_sees_reads_and_cannot_write_only_the_granted_key(sandbox_base_dir):
    host = _host(sandbox_base_dir, _bwrap_fake_host)
    script = ("import os, sys\n"
              "d, key = sys.argv[1:]\n"
              "print(os.listdir(d))\n"
              "print(open(os.path.join(d, key)).read())\n"
              "for op in (lambda p: open(p, 'a'), os.unlink):\n"
              "    try: op(os.path.join(d, key)); print('changed')\n"
              "    except OSError: print('refused')\n")
    proc = _run(host, [KEY], [sys.executable, "-c", script, str(host.home / ".ssh"), KEY])
    assert proc.stdout.splitlines() == [f"['{KEY}']", "MAC KEY", "refused", "refused"], proc.stderr
    assert (host.home / ".ssh" / KEY).read_text() == "MAC KEY"


@needs_bwrap
@pytest.mark.skipif(not shutil.which("ssh"), reason="no ssh client")
def test_ssh_client_starts_and_keeps_the_host_config_dropins(sandbox_base_dir):
    host = _host(sandbox_base_dir, _bwrap_fake_host)
    proc = _run(host, [KEY], ["ssh", "-G", "localhost"])
    assert proc.returncode == 0, proc.stderr

    readable = {p.name: p.read_text() for p in kbs.SSH_CONFIG_DROPINS.glob("*.conf") if os.access(p, os.R_OK)}
    script = ("import json, pathlib, sys\n"
              "print(json.dumps({p.name: p.read_text() for p in pathlib.Path(sys.argv[1]).glob('*.conf')}))\n")
    shown = _run(host, [KEY], [sys.executable, "-c", script, str(kbs.SSH_CONFIG_DROPINS)])
    assert json.loads(shown.stdout) == readable


# --- the self-test --------------------------------------------------------------------------

@pytest.mark.parametrize("present,granted,listing_ok,key_ok", [
    ([KEY], [KEY], True, True),
    ([KEY, "id_ed25519"], [KEY], False, True),  # another key shows
    ([], [KEY], False, False),                  # the granted key is missing on the host
])
def test_probe_wants_exactly_the_granted_keys(tmp_path, present, granted, listing_ok, key_ok):
    ssh_dir = tmp_path / "ssh"  # the suite's conftest puts its own folder in tmp_path
    ssh_dir.mkdir()
    for name in present:
        (ssh_dir / name).write_text("K")
    listing, key, client = kbs._probe_ssh_keys(str(ssh_dir), granted)
    assert (listing["ok"], key["ok"]) == (listing_ok, key_ok)
    assert key["check"] == f"ssh key {KEY} readable" and client["check"] == "ssh client starts"


def test_probe_adds_no_row_without_a_grant(tmp_path):
    assert kbs._probe_ssh_keys(str(tmp_path), []) == []


def test_selftest_checks_the_named_card(monkeypatch):
    monkeypatch.setattr(kbs, "_kanban_config", lambda: _cfg({CARD: ["../x"]}))
    out = io.StringIO()
    assert kbs.run_selftest(stream=out, card=CARD) != 0
    assert "sandbox_ssh_keys" in out.getvalue()


def test_selftest_command_passes_the_card_through(monkeypatch):
    import argparse

    from hermes_cli import kanban

    parser = argparse.ArgumentParser()
    kanban.build_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["kanban", "sandbox-selftest", "--tenant", "pilot", "--card", CARD])
    seen = {}
    monkeypatch.setattr(kbs, "run_selftest", lambda **kw: seen.update(kw) or 0)
    assert kanban._cmd_sandbox_selftest(args) == 0
    assert (seen["tenant"], seen["card"]) == ("pilot", CARD)
