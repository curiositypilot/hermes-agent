"""Children that tests crash on purpose do not reach the host's crash collector (intake t_1e22c587).

``tests/conftest.py`` lowers the soft ``RLIMIT_CORE`` to 1 at import; every child inherits it.
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_child_with_rebuilt_env_inherits_the_limit():
    out = subprocess.run(
        [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_CORE)[0])"],
        env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"


def test_crashing_child_still_reports_its_signal():
    assert subprocess.run(["/bin/sh", "-c", "kill -TRAP $$"], check=False).returncode == -signal.SIGTRAP


def test_helper_tolerates_a_zero_hard_limit():
    script = (
        "import resource\n"
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "from tests._fixtures.core_dumps import keep_crashes_from_host_collector\n"
        "keep_crashes_from_host_collector()\n"
        "print(resource.getrlimit(resource.RLIMIT_CORE))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, check=False,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "(0, 0)"
