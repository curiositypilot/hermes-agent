"""One Matrix E2EE client per crypto store: a second one is refused before it opens ``crypto.db``.

The adapter's own E2EE setup runs on a throwaway store, each case twice: on the suite's fake mautrix
(the test environment ships no mautrix) and, where installed, on real mautrix and its Olm backend. No
network: every client call that would reach a homeserver is stubbed.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from gateway.config import PlatformConfig
from plugins.platforms.matrix import adapter as matrix_adapter
from plugins.platforms.matrix import crypto_backend
from plugins.platforms.matrix.adapter import MatrixAdapter
from tests.gateway.test_matrix import _make_fake_mautrix

pytestmark = pytest.mark.platforms("posix")

REPO_ROOT = Path(__file__).resolve().parents[2]
BOT, DEVICE = "@bot:x", "COSUMHERMES"
# Outside sends admitted to the gateway's store on 2026-12-28 (UTC instant, target room).
INCIDENTS = [
    ("2026-12-28T14:47:50Z", "!vKQU3pzl"),
    ("2026-12-28T14:47:57Z", "!3BG3xDIz"),
    ("2026-12-28T17:02:00Z", "!6_i7bm8A"),
]


@pytest.fixture(params=["fake-mautrix", "real-mautrix"], autouse=True)
def mautrix_stack(request, monkeypatch):
    if request.param == "real-mautrix":
        pytest.importorskip("mautrix")
        if crypto_backend.select_backend() == crypto_backend.NONE:
            pytest.skip("no Olm backend installed")
        return
    modules = _make_fake_mautrix()
    machine = modules["mautrix.crypto"].OlmMachine
    for name in ("_find_olm_sessions", "share_group_session", "encrypt_megolm_event"):  # MissedKeyShares wraps them
        setattr(machine, name, AsyncMock())
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(matrix_adapter, "_check_e2ee_deps", lambda: True)


def _client(device=DEVICE, api=None, client_class=None):
    from mautrix.api import HTTPAPI
    from mautrix.client import Client
    from mautrix.client.state_store import MemoryStateStore, MemorySyncStore
    client = (client_class or Client)(
        mxid=BOT, device_id=device, api=api or HTTPAPI(base_url="http://matrix.invalid", token="t"),
        state_store=MemoryStateStore(), sync_store=MemorySyncStore())
    client.api.request = AsyncMock(side_effect=AssertionError("unexpected homeserver request"))
    client.upload_keys = AsyncMock(return_value={})
    client.whoami = AsyncMock(return_value=SimpleNamespace(user_id=BOT, device_id=device))
    client.sync = AsyncMock(return_value={})
    return client


@pytest_asyncio.fixture
async def make_adapter(tmp_path, mautrix_stack):
    """Build adapters on ``tmp_path/<store>``. Teardown disconnects them all: a crypto database left
    open by a failed test keeps its thread, and with it the test process, alive."""
    made = []

    def make(store="store", device=DEVICE, encryption=True):
        adapter = MatrixAdapter(PlatformConfig(
            enabled=True, token="t",
            extra={"homeserver": "https://matrix.invalid", "user_id": BOT, "encryption": encryption}))
        adapter._store_dir = tmp_path / store
        adapter._store_dir.mkdir(exist_ok=True)
        adapter._resolve_store_dir = lambda: adapter._store_dir
        adapter._verify_device_keys_on_server = AsyncMock(return_value=True)
        adapter._verify_or_bootstrap_cross_signing = AsyncMock()
        adapter._sync_loop = AsyncMock()
        adapter._client = _client(device)
        made.append(adapter)
        return adapter

    yield make
    for adapter in made:
        await adapter.disconnect()


@pytest.fixture
def stub_homeserver(mautrix_stack, monkeypatch):
    """``connect()`` builds its own client; give it one that never reaches a homeserver."""
    from mautrix.client import Client
    monkeypatch.setattr("mautrix.client.Client", lambda *, api, **_: _client(api=api, client_class=Client))


def _is_stopped(database):
    return database.stop.await_count > 0 if isinstance(database.stop, AsyncMock) else database._stopped


async def _setup(adapter):
    client = adapter._client
    return await adapter._connect_setup_e2ee(client, client.api, client.state_store)


def _assert_refused(adapter, code):
    assert adapter.fatal_error_code == code
    assert adapter.fatal_error_retryable is True
    assert getattr(adapter._client, "crypto", None) is None
    assert adapter._crypto_db is None


@pytest.mark.asyncio
@pytest.mark.parametrize("instant, room", INCIDENTS)
async def test_outside_client_is_refused_while_the_gateway_holds_the_store(make_adapter, instant, room):
    gateway, outside = make_adapter(), make_adapter()
    assert await _setup(gateway)
    try:
        assert await _setup(outside) is False, f"{instant}: send to {room} opened the gateway's store"
        _assert_refused(outside, "matrix_store_busy")
        assert gateway._client.crypto is not None
    finally:
        await outside.disconnect()
        await gateway.disconnect()


@pytest.mark.asyncio
async def test_gateway_is_refused_until_the_outside_client_disconnects(make_adapter):
    outside, gateway = make_adapter(), make_adapter()
    assert await _setup(outside)
    assert await _setup(gateway) is False
    _assert_refused(gateway, "matrix_store_busy")
    await outside.disconnect()

    retried = make_adapter()
    assert await _setup(retried)
    assert retried._client.crypto is not None
    await retried.disconnect()


@pytest.mark.asyncio
async def test_store_held_by_another_process_is_free_once_that_process_is_killed(make_adapter):
    adapter = make_adapter()
    child_code = f"""
import sys, time
from pathlib import Path
from types import SimpleNamespace
from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter
adapter = MatrixAdapter(PlatformConfig(enabled=True, token="t", extra={{"encryption": True}}))
adapter._store_dir = Path(sys.argv[1])
adapter._client = SimpleNamespace(mxid={BOT!r}, device_id={DEVICE!r})
print("held" if adapter._acquire_matrix_store_lock(adapter._client) else adapter.fatal_error_code, flush=True)
time.sleep(600)
"""
    child = subprocess.Popen(  # noqa: ASYNC220 -- Popen returns immediately; the test drives the child through its handle
        [sys.executable, "-c", child_code, str(adapter._store_dir)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        assert not adapter._acquire_matrix_store_lock(adapter._client)
        _assert_refused(adapter, "matrix_store_busy")
    finally:
        child.kill()
        child.communicate()
    assert adapter._acquire_matrix_store_lock(adapter._client)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["device_keys_rejected", "setup_raises"])
async def test_failed_connect_closes_the_store_and_gives_it_back(make_adapter, failure):
    first, second = make_adapter(), make_adapter()
    if failure == "device_keys_rejected":
        first._verify_device_keys_on_server.return_value = False
    else:
        first._verify_device_keys_on_server.side_effect = RuntimeError("homeserver hung up")
    assert await _setup(first) is False
    assert _is_stopped(first._crypto_db)
    assert await _setup(second)
    await second.disconnect()


@pytest.mark.asyncio
async def test_optional_mode_gives_the_store_back_when_it_continues_unencrypted(make_adapter):
    first, second = make_adapter(), make_adapter()
    first._e2ee_mode = "optional"
    first._verify_device_keys_on_server.side_effect = RuntimeError("homeserver hung up")
    assert await _setup(first) is True
    assert first._encryption is False
    assert _is_stopped(first._crypto_db)
    first._client.api.request.assert_not_called()
    assert await _setup(second)
    await second.disconnect()


@pytest.mark.asyncio
async def test_disconnect_gives_the_store_back_when_closing_the_database_fails(make_adapter):
    first, second = make_adapter(), make_adapter()
    assert await _setup(first)
    stop = first._crypto_db.stop
    first._crypto_db.stop = AsyncMock(side_effect=RuntimeError("synthetic close failure"))
    try:
        await first.disconnect()
        assert await _setup(second)
        await second.disconnect()
    finally:
        await stop()


@pytest.mark.asyncio
async def test_refused_clients_disconnect_leaves_the_owner_locked(make_adapter):
    owner, refused, third = make_adapter(), make_adapter(), make_adapter()
    assert await _setup(owner)
    assert await _setup(refused) is False
    await refused.disconnect()
    assert await _setup(third) is False
    _assert_refused(third, "matrix_store_busy")
    await owner.disconnect()


@pytest.mark.asyncio
async def test_same_adapter_reconnects_onto_its_own_store(make_adapter, stub_homeserver):
    adapter = make_adapter()
    assert await adapter.connect()
    first_client = adapter._client
    assert await adapter.connect(is_reconnect=True)
    assert adapter._client is not first_client
    assert adapter._client.crypto is not None
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_unencrypted_client_connects_while_the_store_is_held(make_adapter, stub_homeserver):
    owner, plain, contender = make_adapter(), make_adapter(encryption=False), make_adapter()
    assert await _setup(owner)
    assert await plain.connect()
    await owner.disconnect()
    assert await _setup(contender), "the unencrypted client must not hold the store"
    await contender.disconnect()
    await plain.disconnect()


@pytest.mark.asyncio
async def test_device_is_owned_across_store_directories(make_adapter):
    owner, same_device = make_adapter("one"), make_adapter("two")
    other_device = make_adapter("three", device="ANOTHER")
    assert await _setup(owner)
    assert await _setup(same_device) is False
    _assert_refused(same_device, "matrix_device_busy")
    assert await _setup(other_device)
    await other_device.disconnect()
    await owner.disconnect()


@pytest.mark.asyncio
async def test_unresolved_device_is_refused(make_adapter):
    adapter = make_adapter(device="")
    assert await _setup(adapter) is False
    _assert_refused(adapter, "matrix_device_unknown")
