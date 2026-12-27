"""kanban.sandbox (bwrap) — policy resolution, env filtering, argv builder, spawn wiring.

The argv builder runs against a fake home tree in tmp_path; the real-bwrap tests (skipped where
bwrap or unprivileged user namespaces are missing) prove the built argv actually hides what it
claims to hide, which a string assertion on the argv cannot. Their fake home lives outside /tmp:
the sandbox mounts a private `--tmpfs /tmp`, so a home under /tmp (bare pytest's basetemp) would
be swapped for a writable tmpfs and the masking checks would test that tmpfs instead.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_sandbox as kbs

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bwrap sandbox is Linux-only")


def _bwrap_works() -> bool:
    if not shutil.which("bwrap"):
        return False
    try:
        return subprocess.run(["bwrap", "--unshare-user", "--ro-bind", "/", "/", "true"],
                              capture_output=True, timeout=10, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


needs_bwrap = pytest.mark.skipif(not _bwrap_works(), reason="bwrap with unprivileged userns unavailable")


# --- policy --------------------------------------------------------------------------------

@pytest.mark.parametrize("cfg,tenant,expected", [
    ({}, "style-and-clothes", "off"),
    ({"sandbox": False}, "x", "off"),  # YAML 1.1 reads bare `off` as False
    ({"sandbox": "off", "sandbox_tenants": ["x"]}, "x", "off"),
    ({"sandbox": "bwrap"}, None, "bwrap"),  # empty tenant list = every tenant
    ({"sandbox": "bwrap", "sandbox_tenants": ["style-and-clothes"]}, "style-and-clothes", "bwrap"),
    ({"sandbox": "bwrap", "sandbox_tenants": ["style-and-clothes"]}, "movis", "off"),
    ({"sandbox": "bwrap", "sandbox_tenants": ["style-and-clothes"]}, None, "off"),
    ({"sandbox": "BWRAP", "sandbox_tenants": "a, style-and-clothes"}, "style-and-clothes", "bwrap"),
    ({"sandbox": "gvisor"}, "x", "off"),  # unknown mode never half-applies
])
def test_resolve_sandbox_mode(cfg, tenant, expected):
    assert kbs.resolve_sandbox_mode(cfg, tenant) == expected


_PILOT = {"sandbox": "bwrap", "sandbox_tenants": ["knowledge-architecture"]}


@pytest.mark.parametrize("exempt,skills,expected", [
    (["hindsight-ops"], ["hindsight-ops"], "off"),
    (["hindsight-ops"], ["x", "hindsight-ops"], "off"),
    ("hindsight-ops", ["hindsight-ops"], "off"),  # comma string, parsed like sandbox_tenants
    (["hindsight-ops"], None, "bwrap"),
    (["hindsight-ops"], [], "bwrap"),
    (["hindsight-ops"], ["hindsight-ops-extra"], "bwrap"),  # exact match only
    (["hindsight-ops"], ["hindsight"], "bwrap"),
    ([], ["hindsight-ops"], "bwrap"),
    (None, ["hindsight-ops"], "bwrap"),
])
def test_resolve_sandbox_mode_exempt_skills(exempt, skills, expected):
    cfg = dict(_PILOT)
    if exempt is not None:
        cfg["sandbox_exempt_skills"] = exempt
    assert kbs.resolve_sandbox_mode(cfg, "knowledge-architecture", skills) == expected


def test_exempt_skill_never_turns_the_sandbox_on():
    cfg = {"sandbox": "bwrap", "sandbox_tenants": ["pilot"], "sandbox_exempt_skills": ["hindsight-ops"]}
    assert kbs.resolve_sandbox_mode(cfg, "other", ["hindsight-ops"]) == "off"
    assert kbs.resolve_sandbox_mode(cfg, "other", ["x"]) == "off"


def test_default_config_keeps_sandbox_off():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    kanban = DEFAULT_CONFIG["kanban"]
    assert kbs.resolve_sandbox_mode(kanban, "style-and-clothes") == kbs.SANDBOX_OFF


# --- env filtering ------------------------------------------------------------------------

def test_env_allow_list_drops_secrets_and_keeps_worker_vars():
    worker_env = {
        "PATH": "/usr/bin", "HOME": "/h", "LANG": "C.UTF-8", "LC_ALL": "C",
        "HERMES_HOME": "/h/.hermes", "HERMES_KANBAN_TASK": "t_1", "TERMINAL_CWD": "/ws", "PYTHONPATH": "/src",
        "HERMES_GATEWAY_TOKEN": "s", "HERMES_DASHBOARD_BASIC_AUTH_SECRET": "s",
        "BINANCE_SECRET": "s", "OPENROUTER_API_KEY": "s", "GITHUB_PAT": "s",
        "TELEGRAM_BOT_TOKEN": "s", "HERMES_SOME_API_KEY": "s", "DBUS_SESSION_BUS_ADDRESS": "unix:x",
        "TMPDIR": "/shared/scratch", "HERMES_SCRATCH_DIR": "/shared/scratch",
    }
    env = kbs.sandbox_env(worker_env, "/run/scratch", "/h")
    for kept in ("PATH", "HOME", "LANG", "LC_ALL", "HERMES_HOME", "HERMES_KANBAN_TASK", "TERMINAL_CWD", "PYTHONPATH"):
        assert env[kept] == worker_env[kept]
    for dropped in ("HERMES_GATEWAY_TOKEN", "HERMES_DASHBOARD_BASIC_AUTH_SECRET", "BINANCE_SECRET",
                    "OPENROUTER_API_KEY", "GITHUB_PAT", "TELEGRAM_BOT_TOKEN", "HERMES_SOME_API_KEY",
                    "DBUS_SESSION_BUS_ADDRESS", "HERMES_SCRATCH_DIR"):
        assert dropped not in env
    assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == env[kbs.SCRATCH_ENV] == "/run/scratch"


def test_gradle_daemon_registry_goes_to_the_run_scratch():
    env = kbs.sandbox_env({"PATH": "/usr/bin", "GRADLE_OPTS": "-Dhttp.proxyPassword=x"}, "/run/scratch", "/home/u")
    assert env["GRADLE_OPTS"] == "-Dorg.gradle.daemon.registry.base=/run/scratch/gradle-daemon"


def test_filter_env_file_keeps_only_tier1_lines():
    text = ("# comment\nOPENROUTER_API_KEY=k1\nBINANCE_SECRET=nope\nexport GITHUB_PAT=k2\n"
            "HERMES_GATEWAY_TOKEN=nope\n\nTERMINAL_TIMEOUT=60\n")
    out = kbs.filter_env_file(text)
    keys = [line.split("=")[0].replace("export ", "") for line in out.splitlines()]
    assert set(keys) == {"OPENROUTER_API_KEY", "GITHUB_PAT", "TERMINAL_TIMEOUT"}
    assert set(keys) <= kbs.TIER1_ENV_KEYS


# --- managed worker reads the filtered .env (intake t_1a897e64) ----------------------------

_HYDRATE_PROBE_KEYS = sorted(kbs.TIER1_ENV_KEYS | {"ANTHROPIC_API_KEY", "SOME_TOKEN"})


@pytest.fixture
def sandbox_home(tmp_path, monkeypatch):
    """A tmp HERMES_HOME with every probed key absent; hydrate writes os.environ directly, so the
    keys are set-then-deleted through monkeypatch to have teardown remove whatever it installs."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in _HYDRATE_PROBE_KEYS:
        monkeypatch.setenv(key, "x")
        monkeypatch.delenv(key)
    return home


def test_hydrate_sandbox_env_sets_tier1_keys(sandbox_home, monkeypatch):
    from agent.managed_worker import hydrate_sandbox_env
    (sandbox_home / ".env").write_text("OPENROUTER_API_KEY=a\nGITHUB_PAT=b\nANTHROPIC_API_KEY=c\nSOME_TOKEN=d\n")
    monkeypatch.setenv(kbs.SANDBOX_ENV, kbs.SANDBOX_BWRAP)
    assert hydrate_sandbox_env() == ["GITHUB_PAT", "OPENROUTER_API_KEY"]
    assert os.environ["OPENROUTER_API_KEY"] == "a"
    assert os.environ["GITHUB_PAT"] == "b"
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert "SOME_TOKEN" not in os.environ


def test_hydrate_sandbox_env_keeps_existing_value(sandbox_home, monkeypatch):
    from agent.managed_worker import hydrate_sandbox_env
    (sandbox_home / ".env").write_text("OPENROUTER_API_KEY=from-file\n")
    monkeypatch.setenv(kbs.SANDBOX_ENV, kbs.SANDBOX_BWRAP)
    monkeypatch.setenv("OPENROUTER_API_KEY", "preset")
    assert hydrate_sandbox_env() == []
    assert os.environ["OPENROUTER_API_KEY"] == "preset"


def test_hydrate_sandbox_env_noop_outside_sandbox(sandbox_home, monkeypatch):
    from agent.managed_worker import hydrate_sandbox_env
    (sandbox_home / ".env").write_text("OPENROUTER_API_KEY=a\nGITHUB_PAT=b\n")
    monkeypatch.delenv(kbs.SANDBOX_ENV, raising=False)
    assert hydrate_sandbox_env() == []
    assert "OPENROUTER_API_KEY" not in os.environ
    assert "GITHUB_PAT" not in os.environ


def test_hydrate_sandbox_env_missing_file(sandbox_home, monkeypatch):
    from agent.managed_worker import hydrate_sandbox_env
    monkeypatch.setenv(kbs.SANDBOX_ENV, kbs.SANDBOX_BWRAP)
    assert hydrate_sandbox_env() == []
    assert not any(key in os.environ for key in _HYDRATE_PROBE_KEYS)


# --- argv builder -------------------------------------------------------------------------

def _fake_host(tmp_path: Path):
    home = tmp_path / "home"
    root = home / ".hermes"
    for d in (".ssh", ".config/gh", ".cache", ".local/share/uv", ".hermes/mcp-tokens",
              ".hermes/cache/scratch", ".hermes/state", ".hermes/profiles/other/state",
              ".hermes/profiles/mine", ".hermes/data/memory-view", "run"):
        (home / d).mkdir(parents=True, exist_ok=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE")
    (home / ".bashrc").write_text("# rc\n")
    (root / ".solana-wallet.json").write_text("WALLET")
    (root / "data" / "memory-view" / "owner-token").write_text("OWNER")
    (root / "data" / "memory-view" / "retire-log.jsonl").write_text("{}\n")
    (root / ".env").write_text("OPENROUTER_API_KEY=ok\nBINANCE_SECRET=leak\n")
    (root / ".env.bak-1").write_text("BINANCE_SECRET=leak\n")
    (root / "profiles" / "other" / ".env").write_text("TELEGRAM_BOT_TOKEN=leak\n")
    (root / "profiles" / "other" / "auth.json").write_text("{\"leak\": 1}")
    (root / "profiles" / "mine" / ".env").write_text("FEATHERLESS_API_KEY=ok\nANTHROPIC_TOKEN=leak\n")
    (root / "profiles" / "mine" / "auth.json").write_text("{\"own\": 1}")
    (root / "cache" / "scratch" / "foreign-entry").write_text("x")
    socks = []
    cwd = os.getcwd()
    for rel in ("gateway.sock", "profiles/other/gateway.sock", "state/gateway.loop-tick.1.sock",
                "profiles/other/state/gateway.loop-tick.2.sock"):
        # tmp_path can exceed sun_path (108 bytes): bind relative to the socket's own dir.
        target = root / rel
        os.chdir(target.parent)
        try:
            s = socket.socket(socket.AF_UNIX)
            s.bind(target.name)
            s.listen(1)
        finally:
            os.chdir(cwd)
        socks.append(s)
    ws = root / "kanban" / "workspaces" / "t_ws"  # where Hermes puts a scratch card
    ws.mkdir(parents=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "XDG_RUNTIME_DIR": str(home / "run"),
           "HERMES_HOME": str(root / "profiles" / "mine"), "BINANCE_SECRET": "leak"}
    return SimpleNamespace(home=home, root=root, ws=ws, env=env, socks=socks)


def _under_tmp(path: Path) -> bool:
    resolved = path.resolve()
    return resolved == Path("/tmp") or Path("/tmp") in resolved.parents


@pytest.fixture
def bwrap_host_dir(tmp_path):
    """A base dir for a real-bwrap fake host that does not resolve under /tmp."""
    if not _under_tmp(tmp_path):
        yield tmp_path
        return
    if not os.path.isdir("/var/tmp"):
        pytest.skip("tmp_path is under /tmp (masked by the sandbox's --tmpfs /tmp) and /var/tmp is missing")
    base = Path(tempfile.mkdtemp(prefix="hermes-sbx-", dir="/var/tmp"))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _bwrap_fake_host(base: Path):
    host = _fake_host(base)
    assert not _under_tmp(host.home), (
        f"fake home {host.home} is under /tmp: build_sandbox mounts --tmpfs /tmp, which would replace it "
        "with a writable tmpfs and make the masking checks vacuous")
    return host


def _pairs(argv, flag):
    return [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == flag]


def test_build_sandbox_argv_shape(tmp_path):
    host = _fake_host(tmp_path)
    plan = kbs.build_sandbox(["hermes", "chat"], worker_env=host.env, workspace=host.ws, run_key="t_1-r5",
                             hermes_root=host.root, home=host.home, assignee_home=host.root / "profiles" / "mine",
                             tenant="app", bwrap="/usr/bin/bwrap", python="/py")
    try:
        argv = plan.argv
        assert argv[:3] == ["/py", "-P", str(Path(kbs.__file__).resolve())]
        assert argv[3] == "exec" and argv[4] == "/usr/bin/bwrap"
        assert argv[-2:] == ["hermes", "chat"]
        assert "--die-with-parent" in argv and "--clearenv" in argv
        assert ("/", "/") in _pairs(argv, "--ro-bind")
        binds = dict(_pairs(argv, "--bind"))
        assert binds[str(host.root)] == str(host.root) and str(host.ws) not in binds
        assert [dst for _fd, dst in _pairs(argv, "--bind-fd")] == [str(host.ws)]
        assert str(plan.scratch_dir) in binds and plan.scratch_dir.name == "kanban-t_1-r5"

        tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
        for d in (host.home / ".ssh", host.home / ".config/gh", host.root / "mcp-tokens", host.home / "run",
                  host.root / "cache" / "scratch"):
            assert str(d) in tmpfs
        devnull = [dst for src, dst in _pairs(argv, "--ro-bind") if src == "/dev/null"]
        for f in (".solana-wallet.json", ".env.bak-1", "profiles/other/.env", "profiles/other/auth.json",
                  "gateway.sock", "profiles/other/gateway.sock", "state/gateway.loop-tick.1.sock",
                  "profiles/other/state/gateway.loop-tick.2.sock"):
            assert str(host.root / f) in devnull
        # The assignee's own auth.json (LLM OAuth) stays readable; its .env is filtered instead.
        assert str(host.root / "profiles/mine/auth.json") not in devnull
        data_dsts = [argv[i + 2] for i, a in enumerate(argv) if a == "--ro-bind-data"]
        assert data_dsts == [str(host.root / ".env"), str(host.root / "profiles/mine/.env")]
        assert len(plan.pass_fds) == 3

        # Masks come after every rw grant, the private scratch bind after the shared-scratch tmpfs.
        last_grant = max(i for i, a in enumerate(argv) if a in ("--bind", "--bind-fd") and argv[i + 1] != str(plan.scratch_dir))
        first_mask = min(i for i, a in enumerate(argv) if a in ("--tmpfs",) and i > 20)
        assert first_mask > last_grant
        assert argv.index(str(host.root / "cache" / "scratch")) < argv.index(str(plan.scratch_dir))
        # No secret value ever lands in argv.
        assert "leak" not in " ".join(argv)
        setenv = dict(_pairs(argv, "--setenv"))
        assert "BINANCE_SECRET" not in setenv and setenv["TMPDIR"] == str(plan.scratch_dir)
        assert b"bwrap argv" in plan.log_line()
    finally:
        plan.close()


@pytest.fixture
def var_tmp_host_dir(tmp_path):
    """A base dir for a fake host whose home resolves under /var/tmp (the run_tests.sh layout)."""
    var_tmp = Path("/var/tmp")  # no-tmp: ok — the sandbox remounts this path; the test needs a home under it
    if not var_tmp.is_dir():
        pytest.skip("/var/tmp is missing")
    if var_tmp.resolve() in tmp_path.resolve().parents:
        yield tmp_path
        return
    base = Path(tempfile.mkdtemp(prefix="hermes-sbx-", dir=var_tmp))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_build_sandbox_binds_private_var_tmp(var_tmp_host_dir, monkeypatch):
    """Regression for intake t_f485baf2: ``/var/tmp`` (the test runner's scratch root) stayed
    read-only under ``--ro-bind / /``; it is now a private per-run dir from the run's scratch."""
    host = _fake_host(var_tmp_host_dir)
    plan = kbs.build_sandbox(["true"], worker_env=host.env, workspace=host.ws, run_key="t_4-r1",
                             hermes_root=host.root, home=host.home, tenant="app", bwrap="/usr/bin/bwrap", python="/py")
    try:
        argv = plan.bwrap_argv
        private = plan.scratch_dir / ".var-tmp"
        pair = ["--bind", str(private), "/var/tmp"]  # no-tmp: ok — asserts the sandbox mount target
        at = next(i for i in range(len(argv)) if argv[i:i + 3] == pair)
        assert private.is_dir()
        root_bind = next(i for i in range(len(argv)) if argv[i:i + 3] == ["--bind", str(host.root), str(host.root)])
        assert at < root_bind
        # The home under /var/tmp is bound back right after, so the later masks hit the real tree.
        assert argv[at + 3:at + 6] == ["--ro-bind", str(host.home), str(host.home)]
    finally:
        plan.close()

    elsewhere = Path("/nonexistent-sandbox-home")  # tmp_path itself sits under /var/tmp in run_tests.sh
    monkeypatch.setattr(kbs, "_private_cache_binds", lambda *a, **kw: [])  # it would create folders in that home
    plan = kbs.build_sandbox(["true"], worker_env=host.env, workspace=host.ws, run_key="t_4-r2",
                             hermes_root=host.root, home=elsewhere, tenant="app", bwrap="/usr/bin/bwrap", python="/py")
    try:
        assert (str(elsewhere), str(elsewhere)) not in _pairs(plan.bwrap_argv, "--ro-bind")
    finally:
        plan.close()


def test_build_sandbox_fails_closed_without_bwrap(tmp_path, monkeypatch):
    host = _fake_host(tmp_path)
    monkeypatch.setattr(kbs.shutil, "which", lambda _name: None)
    with pytest.raises(kbs.SandboxUnavailable):
        kbs.build_sandbox(["true"], worker_env=host.env, workspace=host.ws, run_key="r",
                          hermes_root=host.root, home=host.home, tenant="app")


@needs_bwrap
def test_selftest_probes_a_scratch_folder_too_large_for_one_argument(bwrap_host_dir, monkeypatch):
    """Every shared scratch name reaches the probe, however many there are: Linux caps a single
    argv string at 128 KiB, which a busy host's scratch listing exceeds."""
    import io
    import json

    host = _bwrap_fake_host(bwrap_host_dir)
    scratch = host.root / "cache" / "scratch"
    for i in range(1000):
        (scratch / f"{i:04d}-{'x' * 200}").touch()
    names = os.listdir(scratch)
    assert len(json.dumps(names)) > 128 * 1024
    monkeypatch.setattr(Path, "home", lambda: host.home)
    for key, value in host.env.items():
        monkeypatch.setenv(key, value)

    out = io.StringIO()
    kbs.run_selftest(hermes_root=host.root, as_json=True, stream=out)
    rows = {r["check"]: r for r in json.loads(out.getvalue())["checks"]}
    row = rows["shared scratch hides other sessions"]
    assert row["ok"] and row["detail"] == f"{len(names)} hidden"


@pytest.mark.platforms("posix")
def test_worker_terminal_uv_finds_managed_uv_off_path(tmp_path, monkeypatch):
    """The selftest's uv check asks what a worker's terminal tool resolves (PATH + local.py's
    managed dirs), so a managed-only ``$HERMES_HOME/bin/uv`` is found, not reported missing."""
    import pm
    from tools.environments import local

    empty = tmp_path / "empty"
    empty.mkdir()
    # Pin the host-dependent PATH sources so only the fake home can supply uv.
    monkeypatch.setattr(local, "_SANE_PATH", str(empty))
    monkeypatch.setattr(pm, "env_for", lambda *_a, **_k: {"PATH": ""})
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PATH", str(empty))

    home = tmp_path / "hermes"
    (home / "bin").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert kbs._worker_terminal_uv() is None

    uv = home / "bin" / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    assert kbs._worker_terminal_uv() == str(uv)


@needs_bwrap
def test_built_sandbox_hides_what_it_claims(bwrap_host_dir):
    host = _bwrap_fake_host(bwrap_host_dir)
    probe = f"hermes-sbx-probe-{os.getpid()}-{uuid.uuid4().hex}"
    script = (
        "import os,socket,sys\n"
        "def rd(p):\n"
        "    try: return open(p).read()\n"
        "    except OSError as e: return type(e).__name__\n"
        "def conn(p):\n"
        "    s=socket.socket(socket.AF_UNIX)\n"
        "    try: s.connect(p); return 'CONNECTED'\n"
        "    except OSError as e: return type(e).__name__\n"
        "def wr(p):\n"
        "    try: open(p,'a').close(); return 'WRITABLE'\n"
        "    except OSError as e: return type(e).__name__\n"
        f"H={str(host.home)!r}; R={str(host.root)!r}; V={'/var/tmp/' + probe!r}\n"  # no-tmp: ok
        "print(repr({'vartmp': wr(V), 'ssh': os.listdir(H+'/.ssh'), 'wallet': rd(R+'/.solana-wallet.json'),"
        " 'owner': rd(R+'/data/memory-view/owner-token'), 'view_log': rd(R+'/data/memory-view/retire-log.jsonl'),"
        " 'env': rd(R+'/.env'), 'own_env': rd(R+'/profiles/mine/.env'), 'own_auth': rd(R+'/profiles/mine/auth.json'),"
        " 'other_auth': rd(R+'/profiles/other/auth.json'), 'bak': rd(R+'/.env.bak-1'),"
        " 'gw': conn(R+'/gateway.sock'), 'tick': conn(R+'/state/gateway.loop-tick.1.sock'),"
        " 'scratch': os.listdir(R+'/cache/scratch'), 'bashrc': wr(H+'/.bashrc'), 'ws': wr(os.getcwd()+'/f'),"
        " 'tmpdir': os.environ.get('TMPDIR'), 'secret': os.environ.get('BINANCE_SECRET')}))\n"
    )
    plan = kbs.build_sandbox([sys.executable, "-c", script], worker_env=host.env, workspace=host.ws,
                             run_key="t_2-r1", hermes_root=host.root, home=host.home, tenant="app",
                             assignee_home=host.root / "profiles" / "mine")
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.returncode == 0, proc.stderr
    seen = eval(proc.stdout.strip().splitlines()[-1])
    assert seen["ssh"] == []
    assert seen["wallet"] in ("", "PermissionError")
    # The control panel's owner token is hidden; the rest of its folder stays readable.
    assert seen["owner"] in ("", "PermissionError") and seen["view_log"] == "{}\n"
    assert seen["env"] == "OPENROUTER_API_KEY=ok\n"
    assert seen["own_env"] == "FEATHERLESS_API_KEY=ok\n"
    assert seen["own_auth"] == "{\"own\": 1}"
    assert seen["other_auth"] in ("", "PermissionError") and seen["bak"] in ("", "PermissionError")
    assert seen["gw"] != "CONNECTED" and seen["tick"] != "CONNECTED"
    assert seen["scratch"] == ["kanban-t_2-r1"]
    assert seen["bashrc"] != "WRITABLE" and seen["ws"] == "WRITABLE"
    assert seen["tmpdir"] == str(plan.scratch_dir) and seen["secret"] is None
    # /var/tmp is private and writable: the write lands in the run's scratch, never on the host.
    assert seen["vartmp"] == "WRITABLE"
    assert (plan.scratch_dir / ".var-tmp" / probe).exists()
    assert not (Path("/var/tmp") / probe).exists()  # no-tmp: ok — the host's /var/tmp stays untouched
    # Host files are untouched by the masks.
    assert (host.root / ".env").read_text().startswith("OPENROUTER_API_KEY=ok\nBINANCE_SECRET=leak")


@needs_bwrap
@pytest.mark.parametrize("victim_first", [True, False])
def test_gradle_daemon_registry_is_hidden_from_other_sandboxes(bwrap_host_dir, victim_first):
    """Intake t_f7a089f2: a worker that reads another one's registry can run code in its daemon."""
    host = _bwrap_fake_host(bwrap_host_dir)
    write = ("import os, pathlib, sys\n"
             "base = pathlib.Path(os.environ['GRADLE_OPTS'].partition('registry.base=')[2])\n"
             "base.mkdir(); (base / 'registry.bin').write_text('TOKEN'); print(base, flush=True)\n"
             "sys.stdin.read()\n")
    # Up before it reads, so the order of the two starts is the one under test.
    read = ("import sys\nprint('up', flush=True)\n"
            "try: print(open(sys.stdin.readline().strip()).read())\n"
            "except OSError as e: print(type(e).__name__)\n")

    def start(script, run_key, tenant):
        plan = kbs.build_sandbox([sys.executable, "-c", script], worker_env=host.env, workspace=host.ws,
                                 run_key=run_key, hermes_root=host.root, home=host.home, tenant=tenant)
        try:
            proc = subprocess.Popen(plan.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    env=plan.outer_env, pass_fds=plan.pass_fds)
        finally:
            plan.close()
        return proc, proc.stdout.readline().strip()

    procs = []
    try:
        if not victim_first:
            procs.append(start(read, "t_other-r1", "other"))
        victim, base = start(write, "t_victim-r1", "victim")
        procs.append((victim, base))
        if victim_first:
            procs.append(start(read, "t_other-r1", "other"))
        other, ready = next(p for p in procs if p[0] is not victim)
        registry = Path(base) / "registry.bin"
        assert ready == "up" and registry.read_text() == "TOKEN"  # on the host it is really there
        assert other.communicate(f"{registry}\n", timeout=60)[0].strip() == "FileNotFoundError"
    finally:
        for proc, _line in procs:
            if proc.poll() is None:
                proc.communicate(timeout=60)  # both exit when their stdin closes


@needs_bwrap
def test_runner_scratch_root_works_in_sandbox(bwrap_host_dir):
    """Incident replay (t_2a9c152a gate, 2026-11-21): the runner's per-file temp root call raised
    ``OSError(30, 'Read-only file system')`` inside the sandbox, so every file crashed."""
    host = _bwrap_fake_host(bwrap_host_dir)
    repo = str(Path(__file__).resolve().parents[2])
    script = (
        f"import sys, tempfile; sys.path.insert(0, {repo!r})\n"
        "import scripts.run_tests_parallel as r\n"
        "print(tempfile.mkdtemp(prefix='r-', dir=r._runner_scratch_root()))\n"
    )
    plan = kbs.build_sandbox([sys.executable, "-c", script], worker_env=host.env, workspace=host.ws,
                             run_key="t_5-r1", hermes_root=host.root, home=host.home, tenant="app")
    try:
        proc = subprocess.run(plan.argv, capture_output=True, text=True, timeout=60, env=plan.outer_env,
                              pass_fds=plan.pass_fds, check=False)
    finally:
        plan.close()
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1].startswith("/var/tmp/hermes-pytest-")  # no-tmp: ok


@needs_bwrap
def test_forwarder_relays_sigterm_to_the_worker(bwrap_host_dir):
    host = _bwrap_fake_host(bwrap_host_dir)
    marker = host.ws / "got-term"
    script = (
        "import signal,sys,time\n"
        f"signal.signal(signal.SIGTERM, lambda *a: (open({str(marker)!r},'w').write('1'), sys.exit(7)))\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    plan = kbs.build_sandbox([sys.executable, "-c", script], worker_env=host.env, workspace=host.ws,
                             run_key="t_3-r1", hermes_root=host.root, home=host.home, tenant="app")
    try:
        proc = subprocess.Popen(plan.argv, stdout=subprocess.PIPE, text=True, env=plan.outer_env,
                                pass_fds=plan.pass_fds, start_new_session=True)
    finally:
        plan.close()
    assert proc.stdout.readline().strip() == "ready"
    proc.terminate()
    assert proc.wait(timeout=20) == 7
    assert marker.read_text() == "1"


# --- spawn wiring -------------------------------------------------------------------------

def _patch_spawn(monkeypatch, tmp_path, cfg):
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli import profiles, config
    from tools.environments import local
    from tools import process_registry
    from agent import secret_scope

    monkeypatch.setattr(profiles, "normalize_profile_name", lambda name: name)
    monkeypatch.setattr(profiles, "resolve_profile_env", lambda _name: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(local, "build_subprocess_env", lambda **_kw: {"PATH": "/usr/bin", "HERMES_KANBAN_TASK": "parent",
                                                                     "HERMES_KANBAN_BRANCH": "parent-branch"})
    monkeypatch.setattr(local, "_is_routed_home", lambda _home: False)
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: False)
    monkeypatch.setattr(process_registry, "systemd_user_bus_env", lambda env: env)
    monkeypatch.setattr(kbd, "_worker_argv", lambda *_a: ["hermes", "chat"])
    monkeypatch.setattr(kbd, "_restart_safe_worker_argv", lambda _t, command: ["systemd-run", "--scope", *command])
    monkeypatch.setattr(kbd, "_retag_legacy_worker_sessions", lambda _root: None)
    monkeypatch.setattr(kbd._kb, "worker_logs_dir", lambda **_kw: tmp_path / "logs")
    monkeypatch.setattr(kbd._kb, "kanban_db_path", lambda **_kw: tmp_path / "kanban.db")
    monkeypatch.setattr(kbd._kb, "workspaces_root", lambda **_kw: str(tmp_path / "workspaces"))
    monkeypatch.setattr(kbd._kb, "get_current_board", lambda: "default")
    monkeypatch.setattr(kbd._kb, "_normalize_board_slug", lambda _b: "default")
    monkeypatch.setattr(config, "load_config", lambda: {"kanban": cfg})
    captured = {}
    monkeypatch.setattr(kbd.subprocess, "Popen",
                        lambda argv, **kw: (captured.update(kw, argv=argv) or SimpleNamespace(pid=4242)))
    return kbd, captured


def _task(tenant, skills=None):
    return SimpleNamespace(id="t_9", assignee="worker", tenant=tenant, data_class=None, branch_name=None,
                           current_run_id=3, claim_lock="host:1", goal_mode=False, max_runtime_seconds=None,
                           skills=skills)


def test_spawn_unsandboxed_when_flag_off(monkeypatch, tmp_path):
    kbd, captured = _patch_spawn(monkeypatch, tmp_path, {"sandbox": "off", "sandbox_tenants": ["pilot"]})
    assert kbd._default_spawn(_task("pilot"), str(tmp_path)) == 4242
    assert captured["argv"] == ["systemd-run", "--scope", "hermes", "chat"]
    assert "pass_fds" not in captured


def test_thin_client_is_never_wrapped_for_a_sandboxed_tenant(monkeypatch, tmp_path):
    """The agent runs in the gateway's managed worker, which the gateway sandboxes; the thin client
    only dials gateway.sock, so the dispatcher spawns it bare even for a listed tenant."""
    host = _fake_host(tmp_path)
    monkeypatch.setattr(kbs.shutil, "which", lambda _n: "/usr/bin/bwrap")
    monkeypatch.setattr(kbs, "_require_bind_fd", lambda _bwrap: None)  # it would run through the fake Popen
    kbd, captured = _patch_spawn(monkeypatch, tmp_path, {"sandbox": "bwrap", "sandbox_tenants": ["pilot"]})

    kbd._default_spawn(_task("pilot"), str(host.ws))
    argv = captured["argv"]
    assert argv == ["systemd-run", "--scope", "hermes", "chat"]
    assert "exec" not in argv and "--clearenv" not in argv and "pass_fds" not in captured
    log = (tmp_path / "logs" / "t_9.log").read_bytes()
    assert b"[kanban sandbox]" not in log


def test_exempt_skill_logs_the_exemption_in_the_dispatcher_log(monkeypatch, tmp_path):
    host = _fake_host(tmp_path)
    cfg = {"sandbox": "bwrap", "sandbox_tenants": ["pilot"], "sandbox_exempt_skills": ["hindsight-ops"]}
    kbd, captured = _patch_spawn(monkeypatch, tmp_path, cfg)
    monkeypatch.setattr(kbs.shutil, "which", lambda _n: None)  # an exempt card never needs bwrap
    task = _task("pilot", skills=["hindsight-ops"])

    kbd._default_spawn(task, str(host.ws))
    assert captured["argv"] == ["systemd-run", "--scope", "hermes", "chat"]
    log = (tmp_path / "logs" / "t_9.log").read_bytes()
    assert b"[kanban sandbox] exempt: skill hindsight-ops\n" in log
    assert b"bwrap argv" not in log


def test_unbuildable_sandbox_is_an_infrastructure_deferral(monkeypatch, tmp_path):
    kbd, captured = _patch_spawn(monkeypatch, tmp_path, {"sandbox": "bwrap"})
    monkeypatch.setattr(kbs.shutil, "which", lambda _n: None)
    with pytest.raises(kbs.SandboxUnavailable):
        kbd._default_spawn(_task("any"), str(tmp_path))
    assert "argv" not in captured  # never spawned bare


def test_missing_bwrap_defers_the_card_without_charging_it(tmp_path, monkeypatch, all_assignees_spawnable):
    """Through the real dispatcher accounting: the preflight's SandboxUnavailable is an
    infrastructure refusal (#114720), so the card stays ready, spends no failure budget and its
    run is tagged ``infrastructure``."""
    import json

    from hermes_cli import config
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    kb.init_db()
    monkeypatch.setattr(config, "load_config", lambda: {"kanban": {"sandbox": "bwrap", "sandbox_tenants": ["pilot"]}})
    monkeypatch.setattr(kbs.shutil, "which", lambda _n: None)

    def spawn_via_preflight(task, workspace, board=None):
        kbs.thin_client_preflight(task)
        raise AssertionError("unreachable: the preflight refuses")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no bwrap on host", assignee="a", tenant="pilot")
        for _ in range(3):
            assert kbd.dispatch_once(conn, spawn_fn=spawn_via_preflight, failure_limit=2).auto_blocked == []
        row = conn.execute("SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
        assert (row["status"], row["consecutive_failures"]) == ("ready", 0)
        runs = conn.execute("SELECT outcome, metadata FROM task_runs WHERE task_id = ?", (tid,)).fetchall()
        assert runs and all(r["outcome"] == "spawn_failed" for r in runs)
        assert all(json.loads(r["metadata"])["infrastructure"] is True for r in runs)
