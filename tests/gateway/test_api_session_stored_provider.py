"""An API session's later turns run on the provider stored with its model, not the default one (live HTTP door)."""
import asyncio
import json
from pathlib import Path
import socket

import aiohttp
import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon
from tests.gateway.test_managed_worker_construct import Backup, Primary, _serve


@pytest.mark.platforms("linux")
def test_later_turns_stay_on_the_provider_the_session_started_on(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    default, named = _serve(Primary), _serve(Backup)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        api_port = sock.getsockname()[1]
    entries = [{'name': name, 'base_url': f'http://127.0.0.1:{server.server_port}/v1',
                'api_key': 'loopback-only', 'model': f'{name}-model'}
               for name, server in (('main', default), ('named', named))]
    (home / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'custom:main', 'default': 'main-model'}, 'custom_providers': entries,
        'gateway': {'multiplex_profiles': False,
                    'platforms': {'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}}},
        'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)},
        'platform_toolsets': {'api_server': []}, 'memory': {'memory_enabled': False}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               API_SERVER_KEY='selection-owned-secret-0123456789', API_SERVER_ENABLED='true',
               API_SERVER_PORT=str(api_port), PYTHONUNBUFFERED='1')

    async def exercise():
        headers = {'Authorization': 'Bearer selection-owned-secret-0123456789'}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
            base = f'http://127.0.0.1:{api_port}/api/sessions'
            for sid, pick in (('picked', {'provider': 'custom:named', 'model': 'named-model'}), ('plain', {})):
                async with client.post(base, json={'id': sid, 'title': sid}, headers=headers) as response:
                    assert response.status in (200, 201), await response.text()
                for turn in (pick, {}):
                    async with client.post(f'{base}/{sid}/chat', headers=headers,
                                           json={'message': 'hi', **turn}) as response:
                        assert response.status == 200, await response.text()
    try:
        with daemon(root, home, env, barrier=False):
            asyncio.run(exercise())
    finally:
        for server in (default, named):
            server.shutdown()
            server.server_close()
    assert [r['model'] for r in named.requests] == ['named-model', 'named-model']
    assert [r['model'] for r in default.requests] == ['main-model', 'main-model']


@pytest.mark.parametrize("row, expected", [
    ({}, 'custom:named'),
    ({'provider': 'custom:main'}, None),  # the default provider keeps its own login and fallback
    ({'model': 'other-model', 'sends': 'named-model'}, None),
    ({'provider': 'custom:removed', 'base_url': 'http://127.0.0.1:1/v1', 'model': 'gone-model'}, None),
    ({'provider': 'custom:renamed'}, 'custom:named'),  # same endpoint under a new name
    ({'provider': None}, None),
    ({'title': 'Bot Chat'}, None),  # follows its profile's current provider
])
def test_which_stored_provider_a_turn_uses(tmp_path, monkeypatch, row, expected):
    from gateway.platforms.api_server_turn_runtime import TurnRuntimeMixin
    from hermes_state import SessionDB
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'custom:main', 'default': 'main-model'},
        'custom_providers': [{'name': name, 'base_url': f'http://127.0.0.1:{port}/v1', 'api_key': 'k', 'model': f'{name}-model'}
                             for name, port in (('main', 8), ('named', 9))]}))
    row = {'model': 'named-model', 'title': 's', 'provider': 'custom:named', 'base_url': 'http://127.0.0.1:9/v1', **row}
    db = SessionDB(tmp_path / 'state.db')
    db.create_session('s', source='api_server', model=row['model'])
    db.set_session_title('s', row['title'])
    db.update_session_meta('s', json.dumps({'gateway_runtime': {k: row[k] for k in ('provider', 'base_url')}}), model=row['model'])
    door = TurnRuntimeMixin()
    door._ensure_session_db = lambda: db
    try:
        assert door._stored_session_provider('s', row.get('sends', row['model'])) == expected
        assert door._stored_session_provider('missing', 'named-model') is None
    finally:
        db.close()


@pytest.mark.parametrize("model, env, stored, expected", [
    ({'provider': 'Custom:Main'}, {}, 'custom:main', None),
    ({'provider': 'custom', 'base_url': 'http://127.0.0.1:8/v1'}, {}, 'custom:main', None),
    ({'provider': 'auto'}, {'OPENROUTER_API_KEY': 'sk-or-test'}, 'openrouter', None),
    ({}, {'HERMES_INFERENCE_PROVIDER': 'openrouter'}, 'openrouter', None),
    ({'provider': 'claude'}, {}, 'anthropic', None),
    ({'provider': 'auto'}, {'OPENROUTER_API_KEY': 'sk-or-test'}, 'custom:main', 'custom:main'),
    ({'provider': 'custom', 'base_url': 'http://127.0.0.1:7/v1'}, {}, 'custom:main', 'custom:main'),
])
def test_the_default_provider_is_recognised_however_config_spells_it(tmp_path, monkeypatch, model, env, stored, expected):
    """A session that never picked a provider keeps the default's login and its fallback."""
    from gateway.platforms.api_server_turn_runtime import TurnRuntimeMixin
    from hermes_state import SessionDB
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    (tmp_path / 'config.yaml').write_text(json.dumps({
        'model': {'default': 'main-model', **model},
        'custom_providers': [{'name': 'main', 'base_url': 'http://127.0.0.1:8/v1', 'api_key': 'k', 'model': 'main-model'}]}))
    db = SessionDB(tmp_path / 'state.db')
    db.create_session('s', source='api_server', model='main-model')
    db.update_session_meta('s', json.dumps({'gateway_runtime': {'provider': stored}}), model='main-model')
    door = TurnRuntimeMixin()
    door._ensure_session_db = lambda: db
    try:
        assert door._stored_session_provider('s', 'main-model') == expected
    finally:
        db.close()


def test_a_stored_provider_without_a_login_fails_the_turn():
    """The stored model is never sent to the default provider because its own one cannot log in."""
    from types import SimpleNamespace
    from gateway.platforms.api_server import APIServerAdapter, _ProviderAuthResolutionError
    door = SimpleNamespace(_session_model_override_for=lambda _key: None,
                           _stored_session_provider=lambda _sid, _model: 'custom:named',
                           _recover_or_record_model=lambda model, _runtime, _key: model)

    def apply(_runtime, provider, *, target_model, required=False):
        assert (provider, target_model, required) == ('custom:named', 'named-model', True)
        raise _ProviderAuthResolutionError('no login')
    door._apply_provider_runtime = apply
    door._select_agent_runtime = lambda *a, **kw: APIServerAdapter._select_agent_runtime(door, *a, **kw)
    with pytest.raises(_ProviderAuthResolutionError):
        APIServerAdapter._select_turn_runtime(
            door, lambda _model: pytest.fail('the default provider was logged in'), requested_model=None,
            requested_provider=None, route=None, session_model='named-model', confirmed_runtime_lock=False,
            gateway_session_key=None, session_id='s')
