"""Matrix sends from outside the gateway go through it and never open a second E2EE client.

Regression for the 2026-12-28 incident: three `hermes send` runs beside a live gateway each connected
their own client to the gateway's crypto store, and the user's devices could not decrypt later replies.
Every adapter here is a fake; no test connects to Matrix.
"""

import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import run_send_relay
from gateway.config import Platform
from gateway.control_socket import _MAX_REQUEST_BYTES, GatewayControlServer
from gateway.matrix_send_relay import relay_matrix_delivery
from gateway.run_send_relay import matrix_send_verb
from gateway.outbound.senders import _send_matrix_via_adapter

ROOM = "!room:example.org"
posix_socket = pytest.mark.platforms("posix")


@pytest.fixture()
def home(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "home" / ".hermes"
    path.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


@pytest.fixture()
def connects(monkeypatch) -> list:
    """Replace the real adapter with a fake that records every connect()."""
    calls = []

    class EphemeralAdapter:
        def __init__(self, _config):
            pass

        async def connect(self):
            calls.append("connect")
            return True

        async def send(self, chat_id, message, metadata=None):
            return SimpleNamespace(success=True, message_id="$ephemeral")

        async def disconnect(self):
            pass

    monkeypatch.setitem(sys.modules, "plugins.platforms.matrix.adapter",
                        SimpleNamespace(MatrixAdapter=EphemeralAdapter))
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: None)
    return calls


async def _send_beside_gateway(home, handlers, *args, **kwargs):
    server = GatewayControlServer(home, verb_handlers=handlers)
    assert await server.start()
    try:
        return await _send_matrix_via_adapter(None, *args, **kwargs)
    finally:
        await server.stop()


def _capable(send):
    return {"send-capabilities": lambda: {"supported_verbs": ["matrix-send"]}, "matrix-send": send}


# --- the sending process -----------------------------------------------------------------------


@posix_socket
@pytest.mark.parametrize("room", [
    pytest.param("!vKQU3pzl:example.org", id="14:47:50Z"),
    pytest.param("!3BG3xDIz:example.org", id="14:47:57Z"),
    pytest.param("!6_i7bm8A5bVfSi_zZfGhqamXJDilRN7qpun-lPQVuSk", id="17:02:00Z"),
])
def test_incident_send_is_relayed_and_opens_no_second_client(home, connects, room):
    received = []

    def send(params):
        received.append(params)
        return {"success": True, "platform": "matrix", "chat_id": params["chat_id"], "message_id": "$relayed"}

    result = asyncio.run(_send_beside_gateway(home, _capable(send), room, "replay"))

    assert connects == []
    assert result["message_id"] == "$relayed"
    assert [params["chat_id"] for params in received] == [room]


@posix_socket
def test_relay_passes_media_thread_and_document_choice(home, connects):
    received = []

    def send(params):
        received.append(params)
        return {"success": True, "message_id": "$relayed"}

    asyncio.run(_send_beside_gateway(
        home, _capable(send), ROOM, "hello", media_files=[("/tmp/a.png", False)], thread_id="$thread",
        force_document=True))
    assert received == [{"home": str(home), "chat_id": ROOM, "message": "hello",
                         "media_files": [["/tmp/a.png", False]], "thread_id": "$thread", "force_document": True}]
    assert connects == []


@posix_socket
def test_named_profile_send_goes_to_the_gateway_that_serves_it(home, connects, monkeypatch):
    """One gateway serves every profile, so a named profile's own home has no control socket."""
    from gateway.host_attach import HostGateway

    profile_home = home / "profiles" / "work"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setattr("gateway.host_attach.host_gateway_serving",
                        lambda name, **_kwargs: HostGateway(4242, home, ("default", "work")))
    received = []

    def send(params):
        received.append(params["home"])
        return {"success": True, "message_id": "$relayed"}

    result = asyncio.run(_send_beside_gateway(home, _capable(send), ROOM, "hello"))
    assert result["message_id"] == "$relayed"
    assert received == [str(profile_home)]
    assert connects == []


@posix_socket
def test_gateway_without_the_verb_is_an_error_not_a_second_client(home, connects):
    result = asyncio.run(_send_beside_gateway(home, None, ROOM, "hello"))
    assert "Restart the gateway" in result["error"]
    assert connects == []


def test_live_gateway_pid_with_a_silent_socket_is_an_error(home, connects, monkeypatch):
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: 4242)
    result = asyncio.run(_send_matrix_via_adapter(None, ROOM, "hello"))
    assert "Restart the gateway" in result["error"]
    assert connects == []


def test_no_gateway_keeps_the_ephemeral_send(home, connects):
    assert relay_matrix_delivery(ROOM, "hello") is None
    result = asyncio.run(_send_matrix_via_adapter(None, ROOM, "hello"))
    assert result["message_id"] == "$ephemeral"
    assert connects == ["connect"]


def test_unanswered_send_is_unknown_and_not_retried(home, connects, monkeypatch):
    verbs = []

    def query(_home, verb, **_kwargs):
        verbs.append(verb)
        return {"supported_verbs": ["matrix-send"]} if verb == "send-capabilities" else None

    monkeypatch.setattr("gateway.control_socket.query_gateway_control", query)
    result = asyncio.run(_send_matrix_via_adapter(None, ROOM, "hello"))
    assert "outcome unknown" in result["error"]
    assert verbs == ["send-capabilities", "matrix-send"]
    assert connects == []


@posix_socket
def test_request_limit_is_exact_and_an_oversize_send_never_leaves(home, connects):
    received = []

    def send(params):
        received.append(params["message"])
        return {"success": True, "message_id": "$relayed"}

    overhead = len(json.dumps({"verb": "matrix-send", "id": 1, "protocol": 1, "params": {
        "home": str(home), "chat_id": ROOM, "message": "", "media_files": [], "thread_id": None,
        "force_document": False}})) + 1
    largest = "x" * (_MAX_REQUEST_BYTES - overhead)

    assert asyncio.run(_send_beside_gateway(home, _capable(send), ROOM, largest))["success"] is True
    result = asyncio.run(_send_beside_gateway(home, _capable(send), ROOM, largest + "x"))
    assert "request limit" in result["error"]
    assert received == [largest]
    assert connects == []


# --- the gateway's verb ------------------------------------------------------------------------


class _LiveAdapter:
    def __init__(self):
        self.calls = []

    def _record(self, kind, *args):
        self.calls.append((kind, asyncio.get_running_loop(), *args))
        return SimpleNamespace(success=True, message_id=f"${kind}")

    async def send(self, chat_id, message, metadata=None):
        return self._record("text", chat_id, message, metadata)

    async def send_image_file(self, chat_id, path, metadata=None):
        return self._record("image", chat_id, path, metadata)

    async def send_document(self, chat_id, path, metadata=None):
        return self._record("document", chat_id, path, metadata)


@pytest.fixture()
def gateway_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5.0)
    loop.close()


def _runner(home, adapter, loop=None):
    return SimpleNamespace(
        _gateway_loop=loop,
        _served_profile_for_home=lambda requested: "default" if requested == home else None,
        _authorization_adapter=lambda platform, _profile: adapter if platform is Platform.MATRIX else None)


@pytest.mark.parametrize("bad", [
    {"home": None}, {"chat_id": " "}, {"message": None}, {"message": " "}, {"media_files": [["/tmp/a.png"]]},
    {"media_files": [["", False]]}, {"media_files": "x"}, {"thread_id": 5}, {"force_document": "yes"},
])
def test_verb_refuses_a_bad_payload(home, bad):
    adapter = _LiveAdapter()
    result = matrix_send_verb(_runner(home, adapter))(
        {"home": str(home), "chat_id": ROOM, "message": "hello", **bad})
    assert result == {"error": "Invalid Matrix relay payload"}
    assert adapter.calls == []


def test_verb_refuses_an_unserved_home_and_a_missing_adapter(home, tmp_path):
    payload = {"home": str(home), "chat_id": ROOM, "message": "hello"}
    unserved = matrix_send_verb(_runner(home, _LiveAdapter()))({**payload, "home": str(tmp_path / "other")})
    assert "not served" in unserved["error"]
    assert "not connected" in matrix_send_verb(_runner(home, None))(payload)["error"]


@pytest.mark.parametrize("force_document, kind", [(False, "image"), (True, "document")])
def test_verb_delivers_text_media_and_thread_on_the_gateway_loop(home, tmp_path, gateway_loop, force_document, kind):
    image = tmp_path / "a.png"
    image.write_bytes(b"fixture")
    adapter = _LiveAdapter()
    result = matrix_send_verb(_runner(home, adapter, gateway_loop))({
        "home": str(home), "chat_id": ROOM, "message": "hello", "media_files": [[str(image), False]],
        "thread_id": "$thread", "force_document": force_document})
    assert result["success"] is True
    assert result["message_id"] == f"${kind}"
    metadata = {"thread_id": "$thread"}
    assert adapter.calls == [("text", gateway_loop, ROOM, "hello", metadata),
                             (kind, gateway_loop, ROOM, str(image), metadata)]


def test_verb_timeout_reports_unknown_and_sends_once(home, gateway_loop, monkeypatch):
    monkeypatch.setattr(run_send_relay, "_SEND_WAIT_S", 0.05)
    release = asyncio.Event()
    finished = threading.Event()
    sends = []

    class SlowAdapter:
        async def send(self, chat_id, message, metadata=None):
            sends.append(message)
            await release.wait()
            finished.set()
            return SimpleNamespace(success=True, message_id="$late")

    result = matrix_send_verb(_runner(home, SlowAdapter(), gateway_loop))(
        {"home": str(home), "chat_id": ROOM, "message": "hello"})
    assert "outcome unknown" in result["error"]
    gateway_loop.call_soon_threadsafe(release.set)
    assert finished.wait(timeout=5.0)  # the send already handed over still completes
    assert sends == ["hello"]


@posix_socket
def test_bootstrap_registers_the_relay_verbs(home, connects):
    """End to end over the real gateway bootstrap: outside send -> socket -> live adapter."""
    from gateway.run_bootstrap import _start_gateway_start_control_socket

    adapter = _LiveAdapter()

    async def scenario():
        runner = _runner(home, adapter, asyncio.get_running_loop())
        runner.session_runtime_descriptor = {}
        runner.session_ticket_store = None
        server = await _start_gateway_start_control_socket(runner)
        assert server is not None
        try:
            return await _send_matrix_via_adapter(None, ROOM, "hello"), asyncio.get_running_loop()
        finally:
            await server.stop()

    result, loop = asyncio.run(scenario())
    assert result["message_id"] == "$text"
    assert adapter.calls == [("text", loop, ROOM, "hello", None)]
    assert connects == []
