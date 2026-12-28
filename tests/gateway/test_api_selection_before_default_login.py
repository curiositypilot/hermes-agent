"""A turn that names its own provider runs while the default provider has no usable login (live HTTP door).

The default (anthropic) is cooling down for its model; the request names a healthy custom provider. The
gateway used to log in to the default first and fail the turn before reading the selection.
"""
import asyncio
import json
import os
from pathlib import Path
import socket
import time

import aiohttp
import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon
from tests.gateway.test_managed_worker_construct import Primary, _serve


@pytest.mark.platforms("linux")
def test_named_provider_runs_while_the_default_model_cools(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    named = _serve(Primary)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        api_port = sock.getsockname()[1]
    (home / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'anthropic', 'default': 'claude-opus-5-6'},
        'custom_providers': [{'name': 'named', 'base_url': f'http://127.0.0.1:{named.server_port}/v1',
                              'api_key': 'loopback-only', 'model': 'named-model'}],
        'gateway': {'multiplex_profiles': False,
                    'platforms': {'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}}},
        'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)},
        'platform_toolsets': {'api_server': []}, 'memory': {'memory_enabled': False}}))
    now = time.time()
    (home / 'auth.json').write_text(json.dumps({'version': 1, 'providers': {}, 'credential_pool': {'anthropic': [{
        'id': 'row0', 'label': 'l0', 'auth_type': 'oauth', 'priority': 0, 'source': 'manual:hermes_pkce',
        'access_token': 'tok-0', 'refresh_token': 'ref-0', 'last_status': 'ok', 'request_count': 0,
        'base_url': 'http://127.0.0.1:9', 'expires_at_ms': int((now + 21600) * 1000),
        'model_cooldowns': {'claude-opus-5-6': now + 3000}}]}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               CLAUDE_CONFIG_DIR=str(user / 'none'), API_SERVER_KEY='selection-owned-secret-0123456789',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(api_port), PYTHONUNBUFFERED='1')

    async def exercise():
        headers = {'Authorization': 'Bearer selection-owned-secret-0123456789'}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
            base = f'http://127.0.0.1:{api_port}/api/sessions'
            replies = []
            for sid, pick in (('picked', {'provider': 'custom:named', 'model': 'named-model'}), ('default', {})):
                async with client.post(base, json={'id': sid, 'title': sid}, headers=headers) as response:
                    assert response.status in (200, 201), await response.text()
                async with client.post(f'{base}/{sid}/chat', headers=headers, json={'message': 'hi', **pick}) as response:
                    replies.append(await response.text())
            return replies
    try:
        with daemon(root, home, env, barrier=False):
            picked, default = asyncio.run(exercise())
    finally:
        named.shutdown()
        named.server_close()
    assert 'PRIMARY_OK' in picked, picked
    # The default route itself still reports its own cooldown.
    assert '"status": "failed"' in default and 'PRIMARY_OK' not in default, default
