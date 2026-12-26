"""``hermes kanban sandbox-selftest`` leaves no probe folders behind when it is killed."""
import contextlib
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from hermes_cli import kanban_sandbox as kbs
from tests.hermes_cli import test_kanban_sandbox as base
from tests.hermes_cli import test_kanban_sandbox_control_paths as control
from tests.hermes_cli.test_kanban_sandbox import needs_bwrap
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")
sandbox_base_dir = base.bwrap_host_dir
host = control.host

BASES = ("kanban/workspaces", "kanban/attachments", "data/intake")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(kbs.__file__)))
_RUN = "import sys; from hermes_cli import kanban_sandbox as k; sys.exit(k.run_selftest(hermes_root=sys.argv[1]))"


def _left(root):
    return [p for base_dir in BASES for p in (root / base_dir).glob("selftest-*")]


@needs_bwrap
def test_sigterm_during_the_probe_removes_every_folder(host):
    env = {**os.environ, **host.env, "HOME": str(host.home), "HERMES_HOME": str(host.root), "PYTHONPATH": _REPO,
           "HERMES_KANBAN_DB": str(host.root / "kanban.db")}
    proc = subprocess.Popen([sys.executable, "-c", _RUN, str(host.root)], env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # The probe writes into its own scratch folder first thing, so content there means it is running.
        wait_until(lambda: any(any(p.iterdir()) for p in (host.root / BASES[0]).glob("selftest-own-*")), timeout=60)
        assert len(_left(host.root)) == 6
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    finally:
        with contextlib.suppress(ProcessLookupError):  # nothing of it is left when the cleanup worked
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert _left(host.root) == []
    assert list((host.root / "cache" / "scratch").glob("kanban-selftest-*")) == []


def test_the_next_selftest_removes_only_old_empty_leftovers(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    old, recent, full = [], [], []
    for base_dir in BASES:
        for made, name in ((old, "selftest-own-old"), (old, "selftest-other-old"), (recent, "selftest-own-recent"),
                           (full, "selftest-own-full"), (full, "t_card")):
            folder = tmp_path / base_dir / name
            folder.mkdir(parents=True)
            made.append(folder)
            if name == "selftest-own-full":
                (folder / "file").touch()
            if made is not recent:
                os.utime(folder, (0, 0))
    with kbs._selftest_folders(tmp_path) as folders:
        assert not any(p.exists() for p in old)
        assert all(p.is_dir() for p in recent + full)
        assert all(os.path.isdir(p) for _, *pair in folders for p in pair)
    assert sorted(_left(tmp_path)) == sorted(recent + [p for p in full if p.name != "t_card"])
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_selftest_in_a_worker_thread_cleans_up_and_leaves_sigterm_alone(tmp_path):
    """``/kanban sandbox-selftest`` runs off the main thread, where Python refuses to set a signal handler."""
    before = signal.getsignal(signal.SIGTERM)

    def run():
        with kbs._selftest_folders(tmp_path) as folders:
            return [os.path.isdir(p) for _, *pair in folders for p in pair], signal.getsignal(signal.SIGTERM)

    with ThreadPoolExecutor(1) as pool:
        made, during = pool.submit(run).result()
    assert made == [True] * 6
    assert during is before
    assert signal.getsignal(signal.SIGTERM) is before
    assert _left(tmp_path) == []
