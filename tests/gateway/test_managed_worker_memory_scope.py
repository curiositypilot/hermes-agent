"""``kanban.worker_memory_max_mb`` bounds the process that runs a card's turn, not only the thin client.

The agent and its tools run in the gateway's ``python -m agent.managed_worker``. Under a
systemd-supervised gateway a card's turn spawns in its run's ``-turn`` scope with that MemoryMax;
chat and cron spawns, and gateways outside systemd, are unchanged.
"""
import asyncio
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import session_kanban, systemd_scope
from gateway import session_managed_worker as managed
from persistence.core.errors import AuthorityRefusal

pytestmark = pytest.mark.platforms('linux')

WORKER_ARGV = [sys.executable, '-m', 'agent.managed_worker']
MiB = 1024 * 1024
CARD = {'task_id': 't_ab12', 'run_id': 12}
ROW = {'admission_id': 'a' * 32, 'generation': 1}


def _policy(card, detached=False):
    return SimpleNamespace(kanban_json=json.dumps(card) if card else None,
                           config=lambda: {'gateway': {'detached_workers': detached}})


def _owner():
    return SimpleNamespace(profile_id='profile', pending_results={}, pending_stops={})


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / '.hermes'
    root.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.delenv('TERMINAL_LOCAL_MEMORY_MAX_MB', raising=False)
    return root


@pytest.fixture
def supervised(home, monkeypatch):
    """A supervised gateway whose scope probe passes; ``_worker_env`` is the inherited one."""
    (home / 'config.yaml').write_text('kanban: {worker_memory_max_mb: 512}\n', encoding='utf-8')
    which = shutil.which
    monkeypatch.setattr(shutil, 'which', lambda name, *a, **k: '/usr/bin/systemd-run' if name == 'systemd-run' else which(name, *a, **k))
    monkeypatch.setenv('INVOCATION_ID', 'gateway-unit')
    monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)
    monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: True)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: None)
    return home


def _memory_max(argv):
    (value,) = [arg for arg in argv[:argv.index('--')] if arg.startswith('MemoryMax=')]
    return int(value.partition('=')[2])


@pytest.mark.parametrize('detached', [False, True])
def test_card_turn_runs_in_its_run_scope_with_the_configured_cap(supervised, detached):
    argv, env, detachable = managed._worker_launch(_owner(), ROW, _policy(CARD, detached))
    assert argv[argv.index('--unit') + 1] == 'hermes-worker-kanban-t_ab12-run-12-turn'
    assert _memory_max(argv) == 512 * MiB
    assert argv[-3:] == WORKER_ARGV and 'PATH' in env
    assert detachable is detached  # the scope alone does not opt a card into surviving a restart


def test_chat_turn_gets_no_scope(supervised):
    assert managed._worker_launch(_owner(), ROW, _policy(None)) == (WORKER_ARGV, None, False)


def test_card_turn_outside_a_supervised_gateway_is_unchanged(supervised, monkeypatch):
    monkeypatch.delenv('INVOCATION_ID')
    assert managed._worker_launch(_owner(), ROW, _policy(CARD)) == (WORKER_ARGV, None, False)


def test_card_turn_is_refused_when_its_scope_cannot_be_created(supervised, monkeypatch):
    """Never an uncapped turn; the card's run learns why, and the session can spawn again."""
    spawned, losses = [], []
    monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: False)
    monkeypatch.setattr(managed.subprocess, 'Popen', lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(session_kanban, 'record_worker_loss', lambda policy, reason, **kw: losses.append(reason))
    owner = _owner()
    with pytest.raises(AuthorityRefusal) as refused:
        asyncio.run(managed._spawn_registered_worker(owner, SimpleNamespace(session_id='s'), ROW, _policy(CARD)))
    assert refused.value.reason == 'scope_unavailable'
    assert spawned == [] and losses == ['scope_unavailable']


@pytest.mark.asyncio
@pytest.mark.live_system_guard_bypass
async def test_real_scope_caps_the_process_that_runs_the_turn(home, monkeypatch):
    """The real spawn, a real user scope: systemd reports the cap and the worker is inside it."""
    monkeypatch.setattr(systemd_scope, '_SYSTEMD_SCOPE_AVAILABLE', None)
    if not systemd_scope._systemd_run_user_scope_available():
        pytest.skip('no systemd user manager')
    (home / 'config.yaml').write_text('kanban: {worker_memory_max_mb: 512}\n', encoding='utf-8')
    monkeypatch.setenv('INVOCATION_ID', 'gateway-unit')
    monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: None)
    card = {'task_id': f't_{uuid.uuid4().hex[:12]}', 'run_id': '1-test'}
    unit = f"hermes-worker-kanban-{card['task_id']}-run-1-test-turn.scope"
    spawned = await managed._spawn_registered_worker(_owner(), SimpleNamespace(session_id='s'), ROW, _policy(card))
    assert spawned is not None
    worker, process = spawned[:2]
    try:
        hello = await worker.next_frame(60, ack=0)
        shown = await asyncio.to_thread(
            subprocess.run, ['systemctl', '--user', 'show', unit, '-p', 'MemoryMax'], capture_output=True,
            text=True, env=systemd_scope.systemd_user_bus_env(), timeout=15, check=True)
        assert shown.stdout.strip() == f'MemoryMax={512 * MiB}'
        assert hello['pid'] == process.pid
        assert Path(f'/proc/{process.pid}/cgroup').read_text(encoding='utf-8').strip().endswith('/' + unit)
    finally:
        await asyncio.to_thread(worker.close)
        systemd_scope._stop_systemd_unit(unit)
