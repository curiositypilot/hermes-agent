"""``kanban.egress``: the audit-only network log of sandboxed Kanban workers.

The proxy tests run the real forwarder (``kanban_sandbox.py exec-egress``) with a small client in place
of bwrap, against a loopback server; the last test runs a real bwrap plan (skipped without bwrap).
"""
import contextlib
import http.server
import itertools
import json
import os
import select
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_egress as kbe
from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli.test_kanban_sandbox import _bwrap_fake_host, _fake_host, _pairs, needs_bwrap

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir  # the shared fixture: a base dir outside the masked /tmp

LABELS = {"card": "t_1", "run": 7, "project": "pilot"}
SECRET = "tok-SECRET"

# argv: target host:port. One plain request and one CONNECT tunnel, each with a secret in every part.
CLIENT = textwrap.dedent(f"""
    import http.client, os, sys, time, urllib.parse
    host, port = sys.argv[1].split(":")
    proxy = urllib.parse.urlsplit(os.environ["HTTPS_PROXY"])
    def ask(tunnel):
        c = http.client.HTTPConnection(proxy.hostname, proxy.port, timeout=20)
        path = "/{SECRET}?key={SECRET}"
        if tunnel:
            c.set_tunnel(host, int(port), headers={{"Proxy-Authorization": "{SECRET}"}})
        else:
            path = f"http://{{host}}:{{port}}{{path}}"
        c.request("POST", path, body="{SECRET}", headers={{"Authorization": "{SECRET}"}})
        r = c.getresponse()
        print(r.status, r.read().decode(), flush=True)
        c.close()
""")


@pytest.fixture
def server():
    class Echo(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _run(root, code, *args):
    """Run ``code`` under the real forwarder with the network log on."""
    link, warning = kbe.open_link(LABELS, {}, root)
    assert link is not None and warning == ""
    try:
        return subprocess.run(
            [*kbs.forwarder_argv(sys.executable), "exec-egress", str(link.fd), link.spec, sys.executable, "-c", code,
             *args], env={**os.environ, **link.env}, pass_fds=(link.fd,), capture_output=True, text=True,
            timeout=60, start_new_session=True, check=False)
    finally:
        os.close(link.fd)


def _records(root):
    return list(kbe.read_log(kbe.egress_log_dir(root)))


# --- mode -----------------------------------------------------------------------------------

def _argv_for(host, monkeypatch, cfg):
    monkeypatch.setattr(kbs, "_kanban_config", lambda: {"sandbox": "bwrap", "sandbox_tenants": ["pilot"], **cfg})
    real = kbs.build_sandbox
    with monkeypatch.context() as m:
        m.setenv("HERMES_HOME", str(host.root))  # the card's own folders are looked up there too
        m.setattr(kbs, "build_sandbox", lambda command, **kw: real(
            command, **{**kw, "hermes_root": host.root, "home": host.home, "bwrap": "/usr/bin/bwrap"}))
        plan, _note = kbs.plan_for_managed_worker(
            {"tenant": "pilot", "skills": [], "workspace": str(host.ws), "task_id": "t_1", "run_id": 7}, ["true"],
            worker_env=host.env, profile_home=host.root, allow_control_socket=None)
    assert plan is not None
    plan.close()
    # fd numbers differ per build; everything else must be comparable.
    fd_flags = ("--ro-bind-data", "--bind-fd")
    return plan, ["FD" if i and plan.argv[i - 1] in fd_flags else a for i, a in enumerate(plan.argv)]


def test_off_is_the_default_and_changes_nothing(tmp_path, monkeypatch):
    from hermes_cli.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["kanban"]["egress"] == {"mode": "off"}
    host = _fake_host(tmp_path)
    _plan, unset = _argv_for(host, monkeypatch, {})
    for section in ({"mode": "off"}, {"mode": False}, {}, None, {"mode": "audti"}):
        plan, argv = _argv_for(host, monkeypatch, {"egress": section})
        assert argv == unset and plan.warning == kbs._UNMOVED_BOARD_WARNING  # nothing about egress
    assert unset[3] == "exec" and not [k for k, _ in _pairs(unset, "--setenv") if "PROXY" in k.upper()]
    assert not kbe.egress_log_dir(host.root).exists()


def test_audit_routes_the_worker_through_the_listener_and_hides_the_log(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    plan, argv = _argv_for(host, monkeypatch, {"egress": {"mode": "audit"}})
    assert argv[3] == "exec-egress" and argv[6] == "/usr/bin/bwrap"
    assert json.loads(argv[5]) == {"log_dir": str(kbe.egress_log_dir(host.root)), **LABELS}
    setenv = dict(_pairs(argv, "--setenv"))
    assert setenv["HTTPS_PROXY"] == setenv["http_proxy"] and setenv["HTTPS_PROXY"].startswith("http://127.0.0.1:")
    assert "127.0.0.1" in setenv["NO_PROXY"]
    assert ("--tmpfs", str(kbe.egress_log_dir(host.root))) in list(itertools.pairwise(argv))
    assert "HTTPS_PROXY" not in plan.outer_env  # the proxy itself must connect directly


def test_enforce_is_refused_before_any_worker_exists(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    with pytest.raises(kbs.SandboxUnavailable, match="enforce"):
        _argv_for(host, monkeypatch, {"egress": {"mode": "enforce"}})
    monkeypatch.setattr(kbs.shutil, "which", lambda *a, **k: "/usr/bin/bwrap")
    with pytest.raises(kbs.SandboxUnavailable, match="enforce"):
        kbs.thin_client_preflight(SimpleNamespace(id="t_1", tenant="pilot", skills=[]))


def test_worker_with_its_own_proxy_or_no_log_dir_runs_without_a_log(tmp_path):
    link, warning = kbe.open_link(LABELS, {"https_proxy": "http://corp:3128"}, tmp_path)
    assert link is None and warning.count("WARNING") == 1
    (tmp_path / "logs").write_text("a file where the folder should be")
    link, warning = kbe.open_link(LABELS, {}, tmp_path)
    assert link is None and warning.count("WARNING") == 1


# --- the proxy ------------------------------------------------------------------------------

def test_one_line_per_connection_and_nothing_secret(tmp_path, server):
    done = _run(tmp_path, CLIENT + "ask(False); ask(True); sys.exit(3)", f"127.0.0.1:{server}")
    assert done.returncode == 3, done.stderr  # the worker's own status
    assert done.stdout.splitlines() == [f"200 {SECRET}"] * 2
    assert "WARNING" not in done.stderr
    records = _records(tmp_path)
    assert len(records) == 2
    for r in records:
        assert set(r) == {"time", "card", "run", "project", "host", "port", "bytes_up", "bytes_down", "ok"}
        assert (r["card"], r["run"], r["project"], r["host"], r["port"]) == ("t_1", 7, "pilot", "127.0.0.1", server)
        assert r["ok"] is True and r["bytes_up"] > len(SECRET) and r["bytes_down"] > len(SECRET)
    (path,) = kbe.egress_log_dir(tmp_path).iterdir()
    assert SECRET not in path.read_text() and path.stat().st_mode & 0o077 == 0


def test_connection_still_open_at_worker_exit_is_logged(tmp_path, server):
    code = CLIENT + textwrap.dedent("""
        import socket
        s = socket.create_connection((proxy.hostname, proxy.port))
        s.sendall(f"CONNECT {sys.argv[1]} HTTP/1.1\\r\\n\\r\\n".encode())
        assert b" 200 " in s.recv(200)
        os._exit(0)
    """)
    assert _run(tmp_path, code, f"127.0.0.1:{server}").returncode == 0
    assert len(_records(tmp_path)) == 1


def test_failed_connect_answers_502_and_is_logged(tmp_path):
    code = CLIENT + "ask(False)"
    done = _run(tmp_path, code, "127.0.0.1:1")
    assert done.stdout.startswith("502")
    (record,) = _records(tmp_path)
    assert record["ok"] is False and record["port"] == 1


def test_dead_proxy_does_not_break_the_worker(tmp_path, server):
    code = CLIENT + textwrap.dedent("""
        import signal
        ask(True)
        # The proxy logs a connection after its client has the answer: kill it only once that line is there.
        deadline = time.monotonic() + 20
        while not any(entry.stat().st_size for entry in os.scandir(sys.argv[2])):
            assert time.monotonic() < deadline, "the first connection was never logged"
            time.sleep(0.01)
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                cmd = open(f"/proc/{pid}/cmdline").read().split("\\0")
                ppid = int(open(f"/proc/{pid}/stat").read().rpartition(")")[2].split()[1])
            except OSError:
                continue
            if ppid == os.getppid() and "serve" in cmd:
                os.kill(int(pid), signal.SIGKILL)
                print("killed", flush=True)
        ask(True)
        ask(False)
    """)
    done = _run(tmp_path, code, f"127.0.0.1:{server}", str(kbe.egress_log_dir(tmp_path)))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [f"200 {SECRET}", "killed", f"200 {SECRET}", f"200 {SECRET}"]
    assert done.stderr.count("WARNING") == 1 and "proxy died" in done.stderr
    assert len(_records(tmp_path)) == 3


def test_proxy_ends_with_a_sigkilled_forwarder(tmp_path):
    link, _warning = kbe.open_link(LABELS, {}, tmp_path)
    assert link is not None
    # The worker prints the proxy's pid and exits its wait when the test closes stdin.
    code = textwrap.dedent("""
        import os, sys
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                cmd = open(f"/proc/{pid}/cmdline").read().split("\\0")
                ppid = int(open(f"/proc/{pid}/stat").read().rpartition(")")[2].split()[1])
            except OSError:
                continue
            if ppid == os.getppid() and "serve" in cmd:
                print(pid, flush=True)
        sys.stdin.read()
    """)
    forwarder = subprocess.Popen(
        [*kbs.forwarder_argv(sys.executable), "exec-egress", str(link.fd), link.spec, sys.executable, "-c", code],
        pass_fds=(link.fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    os.close(link.fd)
    assert forwarder.stdin is not None and forwarder.stdout is not None
    with forwarder.stdin, forwarder.stdout:
        proxy = os.pidfd_open(int(forwarder.stdout.readline()))
        try:
            forwarder.kill()
            forwarder.wait(timeout=10)
            assert select.select([proxy], [], [], 10)[0], "the proxy outlived its forwarder"
        finally:
            os.close(proxy)


def test_unwritable_log_warns_once_and_traffic_flows(tmp_path, server):
    code = CLIENT + "import shutil; shutil.rmtree(sys.argv[2]); ask(True); ask(True)"
    done = _run(tmp_path, code, f"127.0.0.1:{server}", str(kbe.egress_log_dir(tmp_path)))
    assert done.stdout.splitlines() == [f"200 {SECRET}"] * 2
    assert done.stderr.count("WARNING") == 1


@pytest.mark.parametrize("head,expected", [
    (b"CONNECT API.Example.com:443 HTTP/1.1\r\n\r\n", ("api.example.com", 443, None)),
    (b"CONNECT [::1]:8443 HTTP/1.1\r\n\r\n", ("::1", 8443, None)),
    (b"GET http://u:p@h.test/a?b=1 HTTP/1.1\r\nHost: h.test\r\nProxy-Authorization: x\r\nConnection: keep-alive\r\n\r\n",
     ("h.test", 80, b"GET /a?b=1 HTTP/1.1\r\nHost: h.test\r\nConnection: close\r\n\r\n")),
])
def test_parse_request(head, expected):
    assert kbe.parse_request(head) == expected


@pytest.mark.parametrize("head", [b"GET /local HTTP/1.1\r\n\r\n", b"CONNECT h.test HTTP/1.1\r\n\r\n", b"junk\r\n\r\n",
                                  b"CONNECT h.test:99999 HTTP/1.1\r\n\r\n", b"GET http:///x HTTP/1.1\r\n\r\n"])
def test_parse_request_refuses(head):
    with pytest.raises(ValueError):
        kbe.parse_request(head)


# --- report ---------------------------------------------------------------------------------

def test_report_lists_hosts_per_project(tmp_path, capsys):
    log_dir = kbe.egress_log_dir(tmp_path)
    log_dir.mkdir(parents=True)
    log = kbe.ConnectionLog({"log_dir": str(log_dir), **LABELS})
    log(1_700_000_100, "b.test", 443, 1, 1, True)
    log(1_700_000_000, "b.test", 443, 1, 1, False)
    log(1_700_000_000, "a.test", 443, 1, 1, True)
    kbe.ConnectionLog({"log_dir": str(log_dir), **LABELS, "project": "other"})(1_700_000_000, "c.test", 80, 1, 1, True)
    with open(next(log_dir.iterdir()), "a", encoding="utf-8") as fh:
        fh.write('{"host": "torn')
    assert kbe.run_report(hermes_root=tmp_path, project="pilot", as_json=True) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"project": "pilot", "host": "b.test", "port": 443, "first_seen": "2023-11-14T22:13:20Z", "count": 2, "failed": 1},
        {"project": "pilot", "host": "a.test", "port": 443, "first_seen": "2023-11-14T22:13:20Z", "count": 1, "failed": 0}]
    assert kbe.run_report(hermes_root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "c.test:80" in out and "2x" in out


def test_report_command_is_wired(tmp_path, monkeypatch, capsys):
    import argparse

    from hermes_cli import kanban
    from hermes_cli.kanban_parser import build_parser

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["kanban", "egress-report", "--tenant", "pilot"])
    assert kanban._HANDLERS["egress-report"](args) == 0
    assert "No worker connections logged" in capsys.readouterr().out


# --- real bwrap -----------------------------------------------------------------------------

@needs_bwrap
def test_real_sandbox_is_logged_and_cannot_see_the_log(sandbox_base_dir, server):
    host = _bwrap_fake_host(sandbox_base_dir)
    log_dir = kbe.egress_log_dir(host.root)
    log_dir.mkdir(parents=True)
    (log_dir / "2020-01-01.jsonl").write_text("{}\n")
    code = CLIENT + f"ask(True); print(os.listdir({str(log_dir)!r}))"
    plan = kbs.build_sandbox([sys.executable, "-c", code, f"127.0.0.1:{server}"], worker_env=host.env,
                             workspace=host.ws, run_key="t_1-r7", hermes_root=host.root, home=host.home,
                             bwrap=shutil.which("bwrap"), egress=LABELS, tenant="app")
    with contextlib.closing(plan):
        done = subprocess.run(plan.argv, env=plan.outer_env, pass_fds=plan.pass_fds, capture_output=True, text=True,
                              timeout=60, start_new_session=True, check=False)
    assert done.stdout.splitlines() == [f"200 {SECRET}", "[]"], done.stderr
    assert [r["host"] for r in _records(host.root)] == ["127.0.0.1"]
