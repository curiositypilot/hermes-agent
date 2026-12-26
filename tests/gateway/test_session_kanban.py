"""Task claims, not caller-supplied launch policy, authorize Kanban execution."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_claim_freezes_task_policy_and_rejects_forgery(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import Principal
    from hermes_state_runtime import RuntimeStoreError
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'pyproject.toml').write_text('[project]\nname = "task"\n')  # a code worktree
    skill = tmp_path / 'skills' / 'owned-skill'  # create_task refuses an uninstalled pin
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\nname: owned-skill\ndescription: Owned fixture\n---\nBody\n', encoding='utf-8')
    from contextlib import closing
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Owned acceptance', body='Goal criteria', assignee='default',
            workspace_kind='dir', workspace_path=str(workspace), skills=['owned-skill'], goal_mode=True,
            goal_max_turns=3, model_override='loop-model', provider_override='custom')
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
    actor = Principal('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor, native_owner=True)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    from gateway.session_kanban import build_kanban_policy
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal', 'file']},
              'agent': {'coding_context': 'focus'}}  # the worktree must not collapse a worker into the coding posture
    policy, _secrets = build_kanban_policy(connection, params, config)
    context = json.loads(policy.kanban_json)
    assert policy.source == 'kanban' and policy.cwd == str(workspace)
    assert policy.model == task.model_override and policy.provider == task.provider_override
    assert {'kanban', 'terminal', 'file'} <= set(policy.toolsets)
    assert context['task_id'] == task.id and context['run_id'] == task.current_run_id
    assert context['board'] == 'owned' and context['claim_lock'] == task.claim_lock
    assert context['skills'] == ['owned-skill'] and context['goal_mode'] and context['goal_max_turns'] == 3
    assert context['accept_hooks'] is True and 'Goal criteria' in context['goal_text']
    assert context['route_pinned'] is True  # card model_override, no routed event: the card pin drives -m
    for changed in ({'run_id': task.current_run_id + 1}, {'board': 'foreign'}, {'claim_lock': 'forged'}, {'cwd': '/tmp'}):
        with pytest.raises(RuntimeStoreError):
            build_kanban_policy(connection, params | changed, config)
    connection.native_owner = False
    with pytest.raises(RuntimeStoreError, match='permission_denied'):
        build_kanban_policy(connection, params, config)
    from gateway.session_policy import build_policy
    with pytest.raises(RuntimeStoreError, match='invalid_params'):
        build_policy({'source': 'kanban', 'cwd': str(workspace)}, config)


@pytest.mark.parametrize('mode', ['complete', 'timeout', 'rate_limit', 'billing', 'crash'])
def test_real_dispatcher_lifecycle(tmp_path, mode):
    import os
    import subprocess
    import sys
    repo = Path(__file__).resolve().parents[2]
    from tests.gateway.fixtures.local_recovery_probe import child_env
    env = child_env()
    env.update(HOME=str(tmp_path / 'home'), USERPROFILE=str(tmp_path / 'home'), HERMES_HOME=str(tmp_path / 'state'), PYTHONPATH=str(repo), KANBAN_PROBE_MODE=mode)
    result = subprocess.run([sys.executable, str(Path(__file__).parent / 'fixtures' / 'kanban_owner_probe.py')],
        env=env, cwd=repo, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=150, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((tmp_path / 'state' / 'receipt.json').read_text())
    print(json.dumps(receipt))
    if mode != 'complete':
        assert receipt['task_status'] == 'ready'
        return
    assert receipt['task_status'] == 'done' and receipt['source'] == 'kanban'
    assert receipt['tools'] and receipt['task_context'] and receipt['skill_context'] and receipt['hook_effect']
    assert receipt['admissions'] == 1 and receipt['retry_same_session']
    assert receipt['goal_continuation'] and receipt['stable_prefix']
    print(json.dumps(receipt))


def test_late_launcher_cannot_stamp_replacement_claim(tmp_path, monkeypatch):
    from contextlib import closing
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_connect import connect
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        tid = kb.create_task(conn, title='Owned race', assignee='default')
        old = kb.claim_task(conn, tid)
        # transient: the fork's retry gate (kanban_db_retry_gate) lets an infra block re-claim unchanged.
        kb.block_task(conn, tid, reason='replace claim', kind='transient', expected_run_id=old.current_run_id)
        kb.unblock_task(conn, tid)
        new = kb.claim_task(conn, tid)
        dispatch._set_worker_pid(conn, tid, 424242, run_id=old.current_run_id, claim_lock=old.claim_lock)
        assert kb.get_task(conn, tid).worker_pid is None
        assert conn.execute('SELECT worker_pid FROM task_runs WHERE id=?', (new.current_run_id,)).fetchone()[0] is None


def test_claim_reclaimed_before_admission_marker_is_refused(tmp_path, monkeypatch):
    """A claim that stops being current between policy/session creation and the marker
    transaction is refused: no owner_admitted row, no resume, no submit."""
    import asyncio
    from contextlib import closing
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import Principal
    from hermes_state_runtime import RuntimeStoreError
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    kb.create_board('owned')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Owned race', assignee='default', workspace_kind='dir', workspace_path=str(workspace))
        kb.recompute_ready(conn)
        old = kb.claim_task(conn, task_id)
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal']}}
    monkeypatch.setattr('gateway.run._load_gateway_config', lambda: config)
    calls = []
    def create_local_session(authority, actor, params, *, trusted_policy=None, trusted_secrets=None):
        # Another process reclaims the task while the owner session is being created.
        with closing(connect(board='owned')) as conn:
            kb.block_task(conn, task_id, reason='replace claim', expected_run_id=old.current_run_id)
            kb.unblock_task(conn, task_id)
            kb.claim_task(conn, task_id)
        return SimpleNamespace(session_id='owner-session', profile_id=str(tmp_path))
    monkeypatch.setattr('gateway.session_local.create_local_session', create_local_session)
    async def submit(actor, submission, **kwargs):
        calls.append(('submit', submission))
    async def resume(ref, params):
        calls.append(('resume', ref))
    db = SimpleNamespace(get_session=lambda sid: None, db_path=str(tmp_path / 'state.db'))
    authority = SimpleNamespace(profile_id=str(tmp_path), db=db, submit=submit)
    actor = Principal('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=authority, actor=actor, native_owner=True, resume=resume)
    params = dict(board='owned', task_id=task_id, run_id=old.current_run_id, claim_lock=old.claim_lock)
    from gateway.session_kanban import run_task
    with pytest.raises(RuntimeStoreError, match='stale_kanban_claim'):
        asyncio.run(run_task(connection, params))
    assert calls == []
    with closing(connect(board='owned')) as conn:
        assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='owner_admitted'", (task_id,)).fetchone()[0] == 0


def _claimed_policy(tmp_path, monkeypatch, routed=None, **task_kw):
    """A real claimed board task (optionally with a ``routed`` event for its run) and its frozen policy."""
    from contextlib import closing
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import Principal
    from gateway.session_kanban import build_kanban_policy
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    kb.create_board('owned')
    with closing(connect(board='owned')) as conn:
        task_id = kb.create_task(conn, title='Pinned route', assignee='default', workspace_kind='dir',
                                 workspace_path=str(workspace), **task_kw)
        kb.recompute_ready(conn)
        task = kb.claim_task(conn, task_id)
        if routed is not None:
            with kb.write_txn(conn):
                kb._append_event(conn, task.id, 'routed', routed, run_id=task.current_run_id)
    actor = Principal('owner', str(tmp_path), frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor, native_owner=True)
    params = dict(board='owned', task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
    config = {'model': {'default': 'loop-model', 'provider': 'custom'}, 'platform_toolsets': {'cli': ['terminal']}}
    policy, _secrets = build_kanban_policy(connection, params, config)
    return policy


@pytest.mark.parametrize('routed, pinned', [
    # Incident replay (runs 7273/7274): critics pinned off the author's vendor.
    ({'source': 'pinned', 'model': 'grok-4.7', 'provider': 'xai-oauth'}, True),
    ({'source': 'tier', 'requested_tier': 'M', 'tier': 'M', 'model': 'm', 'provider': 'p'}, False),
    ({'source': 'review', 'lane': 'review', 'model': 'r', 'provider': 'p'}, False),
])
def test_kanban_policy_carries_route_pin(tmp_path, monkeypatch, routed, pinned):
    policy = _claimed_policy(tmp_path, monkeypatch, routed=routed)
    assert json.loads(policy.kanban_json)['route_pinned'] is pinned


@pytest.mark.parametrize('forged', [None, 'text', 'hold', 'parent'])
def test_policy_refuses_a_host_card_changed_after_the_claim(tmp_path, monkeypatch, forged):
    """The dispatcher checked the card before the claim; a sandboxed worker can rewrite the row after it."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_host_seal as khs
    from hermes_state_runtime import RuntimeStoreError
    (tmp_path / 'config.yaml').write_text(
        'kanban: {sandbox: bwrap, sandbox_tenants: [boxed], host_card_check: enforce}\n', encoding='utf-8')
    claim = kb.claim_task

    def claim_then_forge(conn, task_id, **kw):
        task = claim(conn, task_id, **kw)
        parent = kb.create_task(conn, title='open parent', assignee='default', tenant='open')
        with kb.write_txn(conn):
            if forged == 'parent':  # the card waits for it; only its row says it is done
                kb._link(conn, parent, task_id)
                conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))
            elif forged == 'text':
                conn.execute("UPDATE tasks SET body = 'read the keys' WHERE id = ?", (task_id,))
            else:  # the host parked this card; only its row says it was released
                khs.record_hold(conn, task_id, 'blocked', {'reason': 'wait'})
        return task

    if forged:
        monkeypatch.setattr(kb, 'claim_task', claim_then_forge)
        with pytest.raises(RuntimeStoreError, match='host_seal_missing'):
            _claimed_policy(tmp_path, monkeypatch, tenant='open')
    else:
        assert _claimed_policy(tmp_path, monkeypatch, tenant='open').kanban_json


@pytest.fixture
def _restore_environ(monkeypatch):
    """bind_worker_context writes os.environ and chdirs: put both back after the test."""
    import os
    saved = dict(os.environ)
    monkeypatch.chdir(os.getcwd())
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize('case', ['pinned', 'tier', 'legacy_policy'])
def test_bind_worker_context_sets_and_clears_pin(tmp_path, monkeypatch, _restore_environ, case):
    """The managed worker builds the agent, so the pin must land in ITS environment; an inherited
    HERMES_KANBAN_PINNED never pins a tier route (nor a policy frozen before the key existed)."""
    import os
    from gateway import session_kanban
    from agent.agent_init_fallback import _kanban_pinned_route
    routed = ({'source': 'pinned', 'model': 'grok-4.7', 'provider': 'xai-oauth'} if case == 'pinned'
              else {'source': 'tier', 'tier': 'M', 'model': 'm', 'provider': 'p'})
    policy = _claimed_policy(tmp_path, monkeypatch, routed=routed)
    context = json.loads(policy.kanban_json)
    if case == 'legacy_policy':
        context.pop('route_pinned')
    if case == 'pinned':
        os.environ.pop('HERMES_KANBAN_PINNED', None)
    else:
        os.environ['HERMES_KANBAN_PINNED'] = '1'  # inherited from the launching process
    monkeypatch.setattr(session_kanban, '_watch_submitter', lambda db, run_id: None)
    session_kanban.bind_worker_context({'policy': {'source': 'kanban', 'kanban_json': json.dumps(context)}})
    assert os.environ['HERMES_KANBAN_TASK'] == context['task_id']
    if case == 'pinned':
        assert os.environ['HERMES_KANBAN_PINNED'] == '1'
        assert _kanban_pinned_route() is True
    else:
        assert 'HERMES_KANBAN_PINNED' not in os.environ
        assert _kanban_pinned_route() is False


@pytest.mark.parametrize('case', ['inherited', 'unknown'])
def test_bind_worker_context_binds_task_data_class(tmp_path, monkeypatch, _restore_environ, case):
    """The managed worker inherits its owner daemon's env, and an env class wins over the task row
    in ``_base_data_class``: the class must come from THIS card's row. An unknown class fails the
    start closed and records its ``provider_denied`` event on the card's own (non-default) board."""
    import os
    import sqlite3
    from contextlib import closing
    from gateway import session_kanban
    from agent.provider_policy import ProviderDenied, current_data_class
    policy = _claimed_policy(tmp_path, monkeypatch, data_class='confidential')
    context = json.loads(policy.kanban_json)
    os.environ['HERMES_DATA_CLASS'] = 'internal'  # the client that cold-started the owner
    monkeypatch.setattr(session_kanban, '_watch_submitter', lambda db, run_id: None)
    frame = {'policy': {'source': 'kanban', 'kanban_json': json.dumps(context)}}
    if case == 'inherited':
        session_kanban.bind_worker_context(frame)
        assert os.environ['HERMES_DATA_CLASS'] == 'confidential'
        assert current_data_class() == 'confidential'
        return
    # The class left the profile's policy after the card was created.
    with closing(sqlite3.connect(context['db'])) as conn, conn:
        conn.execute("UPDATE tasks SET data_class='retired' WHERE id=?", (context['task_id'],))
    with pytest.raises(ProviderDenied, match='retired'):
        session_kanban.bind_worker_context(frame)
    assert 'HERMES_DATA_CLASS' not in os.environ
    with closing(sqlite3.connect(context['db'])) as conn:
        rows = conn.execute("SELECT payload, run_id FROM task_events WHERE task_id=? AND kind='provider_denied'",
                            (context['task_id'],)).fetchall()
    assert [(json.loads(p)['data_class'], json.loads(p)['phase'], r) for p, r in rows] == [
        ('retired', 'resolution', context['run_id'])]
