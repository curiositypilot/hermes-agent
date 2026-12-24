"""``pm.environments --format`` refuses a store that does not hold the pinned Python (t_821d3142)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.pm.activation_support import CANARY, bash, bash_env, fake_store, isolated_checkout, posix


def _compose(root: Path, store: Path) -> subprocess.CompletedProcess:
    script = f'. "{posix(root / "scripts" / "_activation.sh")}" && hermes_compose_env "{posix(root)}" sh'
    return subprocess.run([bash(), "-c", script], capture_output=True, text=True, env=bash_env(store),
                          timeout=60, check=False)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("state", ["pinned", "other-version", "other-artifact", "not-recorded"])
def test_compose_env_needs_the_pinned_python(tmp_path: Path, state: str):
    root = isolated_checkout(tmp_path)
    store, _ = fake_store(tmp_path)
    facts = json.loads((store / "facts.json").read_text(encoding="utf-8"))
    if state == "other-version":
        facts["packages"]["python"]["version"] = "3.14.0+other"
    elif state == "other-artifact":
        facts["packages"]["python"]["artifacts"] = ["0" * 64]
    elif state == "not-recorded":
        del facts["packages"]["python"]
    (store / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    result = _compose(root, store)
    if state == "pinned":
        assert result.returncode == 0, result.stderr
        assert CANARY in result.stdout
    else:
        assert result.returncode != 0
        assert result.stdout == ""
        assert "pinned Python" in result.stderr
