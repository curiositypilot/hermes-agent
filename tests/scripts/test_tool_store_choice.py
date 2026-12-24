"""A real-HOME checkout on other pins stays off the account's tool store.

The account store's facts.json holds one entry per package, so a worktree or a
renovate branch provisioning its pins into it re-points the live install
(t_4f98fc8f). Such a checkout gets a private store keyed by its lock; the
installed checkout (install-stamp.json), a checkout on the account's pins and
every non-default layout keep today's choice.
"""
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_STORE = ROOT / "scripts" / "_tool_store.sh"


def _home(tmp_path: Path, name: str = "home", facts: bool = True) -> Path:
    home = tmp_path / name
    tools = home / ".hermes" / "tools"
    tools.mkdir(parents=True)
    if facts:
        (tools / "facts.json").write_text('{"packages": {}}')
    return home


def _checkout(tmp_path: Path, name: str = "checkout", lock: str = '{"pins": 1}') -> Path:
    repo = tmp_path / name
    (repo / "pm").mkdir(parents=True)
    (repo / "pm" / "lock.json").write_text(lock)
    return repo


def _run(func: str, repo: Path, home: Path, account: Path, pins: int = 1, **env: str):
    script = (
        f'REPO_ROOT="$1"; . "{TOOL_STORE}"; '
        '_account_home() { printf "%s\\n" "$FAKE_ACCOUNT"; }; '
        '_store_has_pins() { [ "$PINS" -eq 0 ] && echo 3.14; return "$PINS"; }; '
        f"{func}"
    )
    base = {k: v for k, v in os.environ.items() if k not in ("HERMES_RUNTIME_DIR", "HERMES_HOME")}
    return subprocess.run(
        ["bash", "-c", script, "bash", str(repo)],
        env={**base, "HOME": str(home), "FAKE_ACCOUNT": str(account), "PINS": str(pins), **env},
        capture_output=True, text=True, timeout=30, check=False,
    )


@pytest.mark.platforms("posix")
def test_real_home_checkout_on_other_pins_gets_a_private_store_per_lock(tmp_path):
    home = _home(tmp_path)
    first = _run("_private_tool_store", _checkout(tmp_path, "a"), home, home)
    assert first.returncode == 0, first.stderr
    store = first.stdout.strip()
    assert re.fullmatch(re.escape(f"{home}/.hermes/cache/tool-stores/") + "[0-9a-f]{16}", store)

    same = _run("_private_tool_store", _checkout(tmp_path, "b"), home, home)
    assert same.stdout.strip() == store, "identical pins must share one private store"

    other = _run("_private_tool_store", _checkout(tmp_path, "c", lock='{"pins": 2}'), home, home)
    assert other.returncode == 0, other.stderr
    assert other.stdout.strip() != store, "a lock change must get its own store"


def _stamped(tmp_path: Path) -> dict:
    repo = _checkout(tmp_path)
    (repo / "install-stamp.json").write_text("{}")
    home = _home(tmp_path)
    return {"repo": repo, "home": home, "account": home}


def _base(tmp_path: Path, **overrides) -> dict:
    home = _home(tmp_path)
    return {"repo": _checkout(tmp_path), "home": home, "account": home, **overrides}


NO_PRIVATE_STORE = {
    "installed_checkout": _stamped,
    "pins_match": lambda tmp: _base(tmp, pins=0),
    "runtime_dir_set": lambda tmp: _base(tmp, HERMES_RUNTIME_DIR=str(tmp / "explicit")),
    "custom_hermes_home": lambda tmp: _base(tmp, HERMES_HOME="/elsewhere"),
    "no_account_store": lambda tmp: {"repo": _checkout(tmp), "home": (h := _home(tmp, facts=False)),
                                     "account": h},
    "faked_home": lambda tmp: _base(tmp, account=_home(tmp, "account")),
}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", sorted(NO_PRIVATE_STORE))
def test_other_layouts_keep_todays_store(tmp_path, case):
    result = _run("_private_tool_store", **NO_PRIVATE_STORE[case](tmp_path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout == ""


@pytest.mark.platforms("posix")
def test_faked_home_still_borrows_the_account_store_on_matching_pins(tmp_path):
    account = _home(tmp_path, "account")
    faked = tmp_path / "faked"
    faked.mkdir()
    result = _run("_account_tool_store", _checkout(tmp_path), faked, account, pins=0)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{account}\n3.14\n"


def _entry_checkout(tmp_path: Path, name: str = "checkout", **kwargs) -> Path:
    """A checkout with the real entry points; setup-hermes.sh stops once it has picked its store."""
    repo = _checkout(tmp_path, name, **kwargs)
    (repo / "scripts").mkdir()
    for relative in ("activate", "scripts/run-in-hermes-env", "scripts/_activation.sh", "scripts/_tool_store.sh"):
        shutil.copy2(ROOT / relative, repo / relative)
    setup = (ROOT / "setup-hermes.sh").read_text(encoding="utf-8")
    line = 'store="${HERMES_RUNTIME_DIR:-$HOME/.hermes/tools}"\n'
    assert setup.count(line) == 1
    # The stub lock holds no uv pin, which setup reads before it picks a store.
    setup = setup.replace('uv_version="$(pin version)"', "uv_version=0")
    (repo / "setup-hermes.sh").write_text(setup.replace(line, line + 'echo "STORE=$store" >&2; exit 9\n'))
    (repo / "pm" / "artifact-mirror.json").write_text("{}")
    # Fake the two host lookups at the chooser's end, so every entry point sees them.
    with (repo / "scripts" / "_tool_store.sh").open("a") as chooser:
        chooser.write('_account_home() { printf "%s\\n" "$HOME"; }\n'
                      '_store_has_pins() { [ -e "$REPO_ROOT/pins-match" ] && echo 3.14; }\n')
    return repo


ENTRY_POINTS = {
    "run-in-hermes-env": 'bash "$1/scripts/run-in-hermes-env" true',
    "activate": '. "$1/activate"',
    "setup-runtime-only": 'bash "$1/setup-hermes.sh" --runtime-only',
    "setup-full": 'bash "$1/setup-hermes.sh"',
}


def _picked(entry: str, repo: Path, home: Path, **env: str) -> str:
    drop = ("HERMES_RUNTIME_DIR", "HERMES_HOME", "__HERMES_ACTIVATED", "__HERMES_TEST_PYTHON")
    base = {k: v for k, v in os.environ.items() if k not in drop}
    run = subprocess.run(["bash", "-c", ENTRY_POINTS[entry], "bash", str(repo)],
                         env={**base, "HOME": str(home), **env},
                         capture_output=True, text=True, timeout=30, check=False)
    stores = re.findall(r"^STORE=(.*)$", run.stderr, re.MULTILINE)
    assert len(stores) == 1, run.stdout + run.stderr
    return stores[0]


def _private(home: Path, repo: Path) -> str:
    key = hashlib.sha256((repo / "pm" / "lock.json").read_bytes()).hexdigest()[:16]
    return f"{home}/.hermes/cache/tool-stores/{key}"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("entry", ["run-in-hermes-env", "activate", "setup-runtime-only"])
def test_every_entry_point_keeps_other_pins_off_the_account_store(tmp_path, entry):
    """Only run_tests.sh chose a store, so these re-staged the live install (t_7a4da632)."""
    home, repo = _home(tmp_path), _entry_checkout(tmp_path)
    account = f"{home}/.hermes/tools"
    assert _picked(entry, repo, home) == _private(home, repo)
    assert Path(_private(home, repo)).is_dir()
    assert _picked(entry, repo, home, HERMES_RUNTIME_DIR="/explicit") == "/explicit"
    (repo / "pins-match").touch()
    assert _picked(entry, repo, home) == account
    (repo / "pins-match").unlink()
    (repo / "install-stamp.json").write_text("{}")
    assert _picked(entry, repo, home) == account, "the installed checkout owns the account store"


@pytest.mark.platforms("posix")
def test_full_setup_keeps_the_store_its_launchers_bind(tmp_path):
    home = _home(tmp_path)
    assert _picked("setup-full", _entry_checkout(tmp_path), home) == f"{home}/.hermes/tools"


@pytest.mark.platforms("posix")
def test_a_private_store_inherited_from_another_checkout_is_dropped(tmp_path):
    """An activated shell exports its checkout's private store to every checkout it runs next."""
    home = _home(tmp_path)
    first, second = _entry_checkout(tmp_path, "a"), _entry_checkout(tmp_path, "b", lock='{"pins": 2}')
    inherited = _private(home, first)
    assert _picked("run-in-hermes-env", first, home, HERMES_RUNTIME_DIR=inherited) == inherited
    assert _picked("run-in-hermes-env", second, home, HERMES_RUNTIME_DIR=inherited) == _private(home, second)
    (second / "pins-match").touch()
    assert _picked("run-in-hermes-env", second, home, HERMES_RUNTIME_DIR=inherited) == f"{home}/.hermes/tools"


@pytest.mark.platforms("posix")
def test_idle_private_stores_are_pruned(tmp_path):
    home, repo = _home(tmp_path), _entry_checkout(tmp_path)
    idle, recent = (home / ".hermes/cache/tool-stores" / name for name in ("idle", "recent"))
    for store in (idle, recent):
        store.mkdir(parents=True)
    os.utime(idle, (0, 0))
    _picked("run-in-hermes-env", repo, home)
    assert not idle.exists() and recent.is_dir()
