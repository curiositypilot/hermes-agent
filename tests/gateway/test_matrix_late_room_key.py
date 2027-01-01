"""A room key stored after its message must delay the message, not lose it.

Real mautrix and its Olm backend: Alice's machine encrypts; the bot's machine is the one the adapter's own E2EE
setup builds (SQLite crypto store included), fed through ``MatrixAdapter._dispatch_sync``.
No network: the client calls that would reach a homeserver are stubbed.
"""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from plugins.platforms.matrix import crypto_backend

pytest.importorskip("mautrix")
if crypto_backend.select_backend() == crypto_backend.NONE:  # before anything imports mautrix.crypto
    pytest.skip("no Olm backend installed", allow_module_level=True)

from mautrix.api import HTTPAPI
from mautrix.client import Client
from mautrix.client.state_store import MemoryStateStore, MemorySyncStore
from mautrix.crypto import OlmMachine
from mautrix.crypto.store import MemoryCryptoStore
from mautrix.types import (
    DeviceIdentity,
    EncryptionAlgorithm,
    EventType,
    MessageType,
    RoomEncryptionStateEventContent,
    TextMessageEventContent,
    TrustState,
)

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter
from tests.waiting import async_wait_until

ROOM = "!room:x"
ALICE, BOT = "@alice:x", "@bot:x"
ROOM_ENCRYPTION = RoomEncryptionStateEventContent(
    algorithm=EncryptionAlgorithm.MEGOLM_V1, rotation_period_ms=604_800_000, rotation_period_msgs=100)


class _EncryptedRoomState:
    async def is_encrypted(self, room_id):
        return True

    async def get_encryption_info(self, room_id):
        return ROOM_ENCRYPTION

    async def find_shared_rooms(self, user_id):
        return [ROOM]


def _make_client(user_id, device_id):
    client = Client(
        mxid=user_id, device_id=device_id, api=HTTPAPI(base_url="http://matrix.invalid", token="t"),
        state_store=MemoryStateStore(), sync_store=MemorySyncStore())
    client.api.request = AsyncMock(side_effect=AssertionError("unexpected homeserver request"))
    client.upload_keys = AsyncMock(return_value={})
    client.get_state_event = AsyncMock(return_value=ROOM_ENCRYPTION)
    client.send_to_device = AsyncMock()
    return client


def _identity(user_id, device_id, machine):
    return DeviceIdentity(
        user_id=user_id, device_id=device_id, identity_key=machine.account.identity_key,
        signing_key=machine.account.signing_key, trust=TrustState.UNVERIFIED, deleted=False, name="d")


async def _connected_bot(tmp_path):
    """An adapter whose client went through the production E2EE setup."""
    adapter = MatrixAdapter(PlatformConfig(
        enabled=True, token="t",
        extra={"homeserver": "https://matrix.invalid", "user_id": BOT, "encryption": True}))
    adapter._store_dir = tmp_path / "store"
    adapter._joined_rooms.add(ROOM)
    adapter._verify_device_keys_on_server = AsyncMock(return_value=True)
    adapter._verify_or_bootstrap_cross_signing = AsyncMock()
    client = adapter._client = _make_client(BOT, "B")
    assert await adapter._connect_setup_e2ee(client, client.api, client.state_store)
    assert client.crypto is not None
    return adapter, client


@pytest_asyncio.fixture
async def room(tmp_path):
    """A connected bot, one encrypted message for it and the to-device event carrying its key."""
    adapter, bot_client = await _connected_bot(tmp_path)
    bot = bot_client.crypto
    alice_client = _make_client(ALICE, "A")
    alice = OlmMachine(alice_client, MemoryCryptoStore(ALICE, "pickle"), _EncryptedRoomState())
    alice.share_keys_min_trust = alice.send_keys_min_trust = TrustState.UNVERIFIED
    await alice.load()
    bot_device = _identity(BOT, "B", bot)
    await alice.crypto_store.put_devices(BOT, {"B": bot_device})
    await bot.crypto_store.put_devices(ALICE, {"A": _identity(ALICE, "A", alice)})

    one_time_keys = bot_client.upload_keys.await_args.kwargs["one_time_keys"]
    await alice.crypto_store.add_session(bot_device.identity_key, alice.account.new_outbound_session(
        bot_device.identity_key, next(iter(one_time_keys.values()))["key"]))
    await alice.share_group_session(ROOM, [BOT])
    key = next(c.args[1][BOT]["B"] for c in alice_client.send_to_device.await_args_list if BOT in c.args[1])
    message = await alice.encrypt_megolm_event(
        ROOM, EventType.ROOM_MESSAGE, TextMessageEventContent(msgtype=MessageType.TEXT, body="hi"))

    received = []

    async def on_message(evt):
        received.append(evt.content.body)

    bot_client.add_event_handler(EventType.ROOM_MESSAGE, on_message)
    bot.wait_for_session = AsyncMock(wraps=bot.wait_for_session)
    # Without a count mautrix makes 50 new one-time keys per sync and drops the one Alice used.
    key_count = {"device_one_time_keys_count": {"signed_curve25519": 100}}
    yield SimpleNamespace(
        adapter=adapter, machine=bot, received=received,
        key_sync={**key_count, "to_device": {"events": [
            {"type": "m.room.encrypted", "sender": ALICE, "content": key.serialize()}]}},
        message_sync={**key_count, "rooms": {"join": {ROOM: {"timeline": {"events": [
            {"type": "m.room.encrypted", "event_id": "$1", "sender": ALICE,
             "origin_server_ts": 1, "content": message.serialize()}]}}}}})
    await adapter._crypto_db.stop()
    await alice_client.api.session.close()
    await bot_client.api.session.close()


async def _handlers_done():
    """mautrix runs its crypto handlers as background tasks; wait until none is left."""
    await async_wait_until(lambda: asyncio.all_tasks() == {asyncio.current_task()}, what="handlers to finish")


@pytest.mark.asyncio
async def test_key_and_message_in_one_sync(room, caplog):
    store_key = room.machine.crypto_store.put_group_session

    async def store_key_after_first_look(*args, **kwargs):
        # The losing order, made certain: the message is handled before its key is stored.
        await async_wait_until(
            lambda: room.machine.wait_for_session.await_count or "Failed to decrypt $1" in caplog.text)
        await store_key(*args, **kwargs)

    room.machine.crypto_store.put_group_session = store_key_after_first_look
    await room.adapter._dispatch_sync({**room.key_sync, **room.message_sync})
    await _handlers_done()
    assert room.received == ["hi"]


@pytest.mark.asyncio
async def test_key_one_sync_after_the_message(room):
    await room.adapter._dispatch_sync(room.message_sync)
    # Either the handler now waits for the key, or it has given up: both end this wait.
    await async_wait_until(
        lambda: room.machine.wait_for_session.await_count or len(asyncio.all_tasks()) == 1)
    assert room.received == []
    await room.adapter._dispatch_sync(room.key_sync)
    await _handlers_done()
    assert room.received == ["hi"]


@pytest.mark.asyncio
async def test_stored_key_is_used_without_waiting(room):
    await room.adapter._dispatch_sync(room.key_sync)
    await _handlers_done()
    await room.adapter._dispatch_sync(room.message_sync)
    await _handlers_done()
    assert room.received == ["hi"]
    room.machine.wait_for_session.assert_not_called()


@pytest.mark.asyncio
async def test_key_that_never_arrives_is_reported_without_blocking_sync(room, caplog):
    wait_for_session = room.machine.wait_for_session

    async def short_wait(room_id, session_id, timeout):
        return await wait_for_session(room_id, session_id, timeout=2)

    room.machine.wait_for_session = short_wait

    def warnings():
        return [r for r in caplog.records if "Failed to decrypt $1" in r.getMessage()]

    with caplog.at_level(logging.WARNING):
        await room.adapter._dispatch_sync(room.message_sync)
        assert warnings() == []  # the sync loop is free again while the message still waits
        await _handlers_done()
    assert wait_for_session.await_count == 1
    assert len(warnings()) == 1
    assert room.received == []
