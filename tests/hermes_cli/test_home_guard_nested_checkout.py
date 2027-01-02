"""A checkout that lives inside the data home is not a license to touch that home.

The suite is often run from a worktree under ``~/.hermes``. These tests pin the two
edges that must survive that layout: a write to the real home is still refused, and
psutil's ``"<path> (deleted)"`` label is not treated as a path in that home.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def test_guard_refuses_a_write_to_the_real_hermes_home(monkeypatch):
    real = Path.home() / ".hermes"
    if not real.is_dir():
        pytest.skip("no real hermes home on this machine")
    probe = real / ".home-io-guard-probe-should-not-exist"
    from tests import conftest

    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [real])
    try:
        with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
            probe.write_text("refused", encoding="utf-8")
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
        if probe.exists():
            probe.unlink()
    assert not probe.exists()


def test_deleted_binary_label_is_not_home_io(monkeypatch, tmp_path):
    """psutil appends `` (deleted)`` to a replaced binary. That string is not a path."""
    from tests import conftest
    from tests.home_io_guard import HomeIOGuard

    home = tmp_path / "protected"
    home.mkdir()
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    guard = HomeIOGuard(lambda: [home])
    guard.check(f"{home / 'python'} (deleted)", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(home / "config.yaml", destructive=True)
