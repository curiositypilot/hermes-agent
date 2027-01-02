"""Scope MemoryMax with an explicit request (``kanban.worker_memory_max_mb``): it tightens the built-in
bound, never lifts it, and never drops below the 64 MiB floor (intake t_058789f6)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import gateway.systemd_scope as scope

GiB = 1024 * 1024 * 1024
MiB = 1024 * 1024


@pytest.fixture
def fake_host(monkeypatch: pytest.MonkeyPatch):
    """Pin physical RAM and the gateway cgroup's memory.max; the real host never leaks in."""
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run")
    real_read_text = Path.read_text

    def install(*, physical: int, cgroup_max: str = "max") -> None:
        def read_text(self, *args, **kwargs):
            if str(self) == "/proc/self/cgroup":
                return "0::/user.slice/hermes-gateway.service\n"
            if str(self).startswith("/sys/fs/cgroup/") and self.name == "memory.max":
                return f"{cgroup_max}\n"
            return real_read_text(self, *args, **kwargs)

        page = 4096
        monkeypatch.setattr(Path, "read_text", read_text)
        monkeypatch.setattr(
            os, "sysconf", lambda name: physical // page if name == "SC_PHYS_PAGES" else page,
        )

    return install


def _memory_max(argv: list[str]) -> int:
    (value,) = [arg for arg in argv if arg.startswith("MemoryMax=")]
    return int(value.split("=", 1)[1])


def _scope_argv(memory_max_bytes):
    return scope._build_systemd_scope_argv(
        ["/bin/sh", "-c", "true"], unit_suffix="test", memory_max_bytes=memory_max_bytes,
    )


def test_request_tightens_the_built_in_bound(fake_host) -> None:
    fake_host(physical=64 * GiB)
    assert _memory_max(_scope_argv(12 * GiB)) == 12 * GiB < scope._worker_memory_max_bytes()


def test_request_never_lifts_the_bound_or_an_enclosing_cgroup(fake_host) -> None:
    fake_host(physical=64 * GiB)
    assert _memory_max(_scope_argv(200 * GiB)) == scope._worker_memory_max_bytes() < 64 * GiB

    fake_host(physical=64 * GiB, cgroup_max=str(8 * GiB))
    assert _memory_max(_scope_argv(200 * GiB)) == 8 * GiB


def test_request_below_the_floor_gets_the_floor(fake_host) -> None:
    fake_host(physical=64 * GiB)
    assert _memory_max(_scope_argv(1 * MiB)) == scope._MIN_WORKER_MEMORY_MAX_BYTES


def test_no_request_keeps_the_built_in_bound(fake_host) -> None:
    fake_host(physical=64 * GiB, cgroup_max=str(2 * GiB))
    assert _memory_max(_scope_argv(None)) == scope._worker_memory_max_bytes() == 2 * GiB
