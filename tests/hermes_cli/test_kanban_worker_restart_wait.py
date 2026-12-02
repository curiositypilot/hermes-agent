"""A Kanban worker never re-enters an owner's restart after-turn wait, and outlives it.

The wait cuts every socket opened before it so their clients go to the NEXT owner, which holds the
receipt. The worker stays out of the wait (it reads nothing from the restarting owner) but stays
alive through it: its exit makes ``_watch_submitter`` end the very turn the wait is for. The wait is
bounded by ``agent.restart_after_turn_timeout``, so the worker gives up only past that cap plus
``OWNER_WAIT_S``. The wait still admits interactive clients (#139041).
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_client, gateway_runtime, kanban_worker_client
from gateway.drain_control import RESTART_WAIT_REASON

GUE = gateway_client.GatewayUnavailableError


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)


def _restart_wait_verdict(*_, **__):
    return gateway_runtime.GatewayDiscovery(
        "draining", gateway_runtime.GatewayEndpoint("p", "i", 1, 1, "http://127.0.0.1:1", "none", frozenset()),
        reason_code=RESTART_WAIT_REASON)


@pytest.mark.asyncio
async def test_a_machine_client_is_refused_by_a_restart_wait_and_mints_no_ticket(monkeypatch):
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", _restart_wait_verdict)
    minted = []

    def ticket(*args, **kwargs):
        minted.append(args)
        raise RuntimeError("ticket minted")
    monkeypatch.setattr(gateway_client, "_session_ticket", ticket)

    with pytest.raises(GUE) as raised, gateway_client.outside_restart_wait():
        async with gateway_client.connect_gateway():
            pass
    assert (raised.value.state, raised.value.reason_code) == ("draining", RESTART_WAIT_REASON)
    assert minted == []

    # An interactive client still attaches to answer a parked prompt.
    with pytest.raises(RuntimeError, match="ticket minted"):
        async with gateway_client.connect_gateway():
            pass
    assert len(minted) == 1


class _RestartingOwner:
    """First connection: the claim is admitted and pending, then the restart wait cuts the socket.
    Every later dial lands in the wait, where the turn stays pending (its LLM call is held)."""

    def __init__(self):
        self.dials = 0
        self.receipts_in_wait = 0

    def connect(self):
        owner = self

        @asynccontextmanager
        async def _connect(*_, **__):
            owner.dials += 1
            in_wait = owner.dials > 1
            # The verdict the real connect_gateway gives a restart-wait owner (tested above).
            refuse = getattr(gateway_client, "_REFUSE_RESTART_WAIT", None)
            if in_wait and refuse is not None and refuse.get():
                raise GUE(f"Gateway draining: {RESTART_WAIT_REASON}", "draining", RESTART_WAIT_REASON)

            class _Client:
                events = asyncio.Queue()

                async def rpc(self, method, **params):
                    if method == "kanban.run":
                        return {"session_id": "s1", "receipt": {"status": "pending", "admission_id": "a1"}}
                    if not in_wait:
                        raise gateway_client.GatewayClientError("Gateway disconnected; turn outcome is unknown")
                    owner.receipts_in_wait += 1
                    if owner.receipts_in_wait > 50:
                        raise AssertionError("the worker keeps polling its card inside the restart wait")
                    return {"status": "pending"}

            yield _Client()

        return _connect


def _fake_clock(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kanban_worker_client, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def _sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _sleep)
    return clock


@pytest.mark.asyncio
async def test_a_worker_cut_by_a_restart_wait_waits_outside_it(monkeypatch, tmp_path):
    clock = _fake_clock(monkeypatch)
    cap = 600.0
    monkeypatch.setattr(kanban_worker_client, "_restart_wait_cap", lambda: cap)
    owner = _RestartingOwner()
    dials = []
    connect = owner.connect()

    def _timed(*args, **kwargs):
        dials.append(clock[0])
        return connect(*args, **kwargs)
    monkeypatch.setattr(gateway_client, "connect_gateway", _timed)

    # The worker waits for the next owner without reading anything from the restarting one; it is
    # still redialing past OWNER_WAIT_S and right up to the wait's cap, and an owner that never
    # comes back fails it only once the cap plus OWNER_WAIT_S have passed.
    with pytest.raises(gateway_client.GatewayClientError, match="Kanban owner restart wait outlasted its cap"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    owner_wait = kanban_worker_client.OWNER_WAIT_S
    assert any(t >= owner_wait + 1 for t in dials[:-1])
    assert any(t >= cap - 1 for t in dials[:-1])
    assert max(dials[:-1]) < cap + owner_wait <= dials[-1]
    assert owner.receipts_in_wait == 0


class _ScriptedOwner:
    """The first dial admits the claim (pending) and the socket is then cut; every later dial is
    answered by ``refusal(now)``: an exception to raise, or None to answer a terminal receipt."""

    def __init__(self, clock, refusal):
        self.clock, self.refusal = clock, refusal
        self.dials = []

    @asynccontextmanager
    async def connect(self, *_, **__):
        now = self.clock[0]
        self.dials.append(now)
        first = len(self.dials) == 1
        if not first and (exc := self.refusal(now)) is not None:
            raise exc

        class _Client:
            events = asyncio.Queue()

            async def rpc(self, method, **params):
                if method == "kanban.run":
                    return {"session_id": "s1", "receipt": {"status": "pending", "admission_id": "a1"}}
                if first:
                    raise gateway_client.GatewayClientError("Gateway disconnected; turn outcome is unknown")
                return {"status": "terminal"}

        yield _Client()


def _restart_wait():
    return GUE(f"Gateway draining: {RESTART_WAIT_REASON}", "draining", RESTART_WAIT_REASON)


def _rig(monkeypatch, cap, refusal):
    clock = _fake_clock(monkeypatch)
    monkeypatch.setattr(kanban_worker_client, "_restart_wait_cap", lambda: cap)
    owner = _ScriptedOwner(clock, refusal)
    monkeypatch.setattr(gateway_client, "connect_gateway", owner.connect)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "card closed"})
    return clock, owner


async def _run(tmp_path):
    return await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))


@pytest.mark.asyncio
async def test_restart_wait_does_not_count_against_owner_wait(monkeypatch, tmp_path):
    # Both incidents (11-26, 11-28): the restart cut the socket and refused the worker for 184-189 s
    # while the turn it waited on kept running; the worker exited at 180 s and killed that turn.
    # Here the wait lasts 1000 s under an 1800 s cap, then the next owner answers the receipt.
    clock, owner = _rig(monkeypatch, 1800.0, lambda now: _restart_wait() if now < 1000 else None)
    assert await _run(tmp_path) == 0
    assert clock[0] >= 1000
    assert len(owner.dials) > 2


@pytest.mark.asyncio
async def test_restart_wait_bounded_by_cap(monkeypatch, tmp_path):
    clock, owner = _rig(monkeypatch, 600.0, lambda now: _restart_wait())
    with pytest.raises(gateway_client.GatewayClientError, match="Kanban owner"):
        await _run(tmp_path)
    assert max(owner.dials[:-1]) < 780 <= owner.dials[-1] == clock[0]


@pytest.mark.asyncio
async def test_new_owner_starting_after_long_wait_gets_full_owner_wait(monkeypatch, tmp_path):
    starting = GUE("Gateway starting", "starting")
    clock, owner = _rig(monkeypatch, 1800.0, lambda now: _restart_wait() if now < 1000 else starting)
    with pytest.raises(gateway_client.GatewayClientError, match="Kanban owner silent for"):
        await _run(tmp_path)
    last_wait = max(t for t in owner.dials[1:] if t < 1000)
    assert clock[0] - last_wait >= kanban_worker_client.OWNER_WAIT_S
    assert max(owner.dials[:-1]) - last_wait < kanban_worker_client.OWNER_WAIT_S


@pytest.mark.asyncio
async def test_zero_cap_keeps_legacy_180s(monkeypatch, tmp_path):
    # ``restart_after_turn_timeout: 0`` is the legacy immediate drain: no after-turn wait to outlast.
    clock, owner = _rig(monkeypatch, 0.0, lambda now: _restart_wait())
    with pytest.raises(gateway_client.GatewayClientError, match="Kanban owner"):
        await _run(tmp_path)
    assert max(owner.dials[:-1]) < kanban_worker_client.OWNER_WAIT_S <= clock[0]


@pytest.mark.parametrize("refusal", [
    GUE("Gateway draining: update_paused", "draining"),  # an update pause or an idle exit: no turn held
    gateway_client.GatewayClientError("connection failed"),
], ids=["draining-without-restart-wait", "connection-failed"])
@pytest.mark.asyncio
async def test_other_draining_keeps_owner_wait(monkeypatch, tmp_path, refusal):
    clock, owner = _rig(monkeypatch, 1800.0, lambda now: refusal)
    with pytest.raises(gateway_client.GatewayClientError, match="Kanban owner silent for"):
        await _run(tmp_path)
    assert max(owner.dials[:-1]) < kanban_worker_client.OWNER_WAIT_S <= clock[0]


def test_restart_wait_cap_reads_env_then_config(monkeypatch):
    from gateway.restart import DEFAULT_GATEWAY_RESTART_AFTER_TURN_TIMEOUT
    from hermes_constants import get_hermes_home

    def _config(value):
        (get_hermes_home() / "config.yaml").write_text(f"agent:\n  restart_after_turn_timeout: {value}\n")

    get_hermes_home().mkdir(parents=True, exist_ok=True)
    _config(900)
    monkeypatch.setenv("HERMES_RESTART_AFTER_TURN_TIMEOUT", "42")
    assert kanban_worker_client._restart_wait_cap() == 42.0  # env wins

    monkeypatch.setenv("HERMES_RESTART_AFTER_TURN_TIMEOUT", "  ")
    assert kanban_worker_client._restart_wait_cap() == 900.0  # blank env: config

    _config("soon")
    assert kanban_worker_client._restart_wait_cap() == DEFAULT_GATEWAY_RESTART_AFTER_TURN_TIMEOUT

    (get_hermes_home() / "config.yaml").write_text("agent: [unclosed\n")  # unreadable YAML: defaults
    assert kanban_worker_client._restart_wait_cap() == DEFAULT_GATEWAY_RESTART_AFTER_TURN_TIMEOUT


class _Attached(Exception):
    """The owner admitted the socket into its handler."""


def _owner_rig(tmp_path, monkeypatch, *, old_owner=False):
    """A ready owner whose restart wait opens while the client mints its ticket: after discovery
    said ``ready`` and before the WebSocket dials. Tickets come from the real control-socket verb
    and the dial is admitted (or refused) by the real ``GatewayRuntimeAPI``."""
    import json

    from gateway.control_socket import GatewayControlServer
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.runtime_bootstrap import TicketStore
    from hermes_cli import web_server as web
    from hermes_cli import web_server_chat

    profile = str(tmp_path)
    tickets = TicketStore("owner", [profile])
    control = GatewayControlServer(tmp_path)
    control.ticket_store = tickets
    runner = SimpleNamespace(_draining=False, _running=True, session_runtime_descriptor={"state": "ready"},
                             session_authority=SimpleNamespace(db=SimpleNamespace(db_path=tmp_path / "state.db"),
                                                               profile_id=profile, runner=None),
                             session_ticket_store=tickets)
    endpoint = gateway_runtime.GatewayEndpoint(profile, "owner", 1, 1, "http://127.0.0.1:1", "none", frozenset())
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                        lambda *a, **k: gateway_runtime.GatewayDiscovery("ready", endpoint))

    def control_query(home, request, timeout=5):
        params = json.loads(request)["params"]
        if old_owner and "restart_wait" in params:  # an owner from before the policy existed
            return json.dumps({"ok": False, "error": gateway_client._UNKNOWN_TICKET_PARAMS, "protocol": 1,
                               "id": 1}).encode() + b"\n"
        answer = control.handle_request_line(request, "uid:test")
        runner._draining = True  # the restart begins: its after-turn wait is open by the dial
        runner.session_runtime_descriptor.update(state="draining", drain_reason=RESTART_WAIT_REASON)
        return answer
    monkeypatch.setattr(gateway_client, "private_control_query", control_query)

    async def handle(ws, **kwargs):
        raise _Attached

    async def fallback(*args):
        pytest.fail("a ticketed native socket must not enter the legacy fallback")
    monkeypatch.setattr("tui_gateway.ws.handle_ws", handle)
    monkeypatch.setattr(web, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(web_server_chat, "_ws_request_is_allowed", lambda ws: True)
    api = GatewayRuntimeAPI(fallback, runner, web.app)

    @asynccontextmanager
    async def dial(url, *, subprotocols, **_):
        closed = []

        async def receive():
            return {"type": "websocket.connect"}

        async def send(message):
            closed.append(message)
        scope = {"type": "websocket", "path": "/api/ws", "scheme": "ws", "query_string": b"",
                 "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 1),
                 "headers": [(b"sec-websocket-protocol", ", ".join(subprotocols).encode())],
                 "subprotocols": subprotocols}
        await api(scope, receive, send)
        assert [(m["type"], m.get("code")) for m in closed] == [("websocket.close", 1013)], closed
        raise OSError("owner refused the upgrade (1013)")
        yield
    monkeypatch.setattr("websockets.asyncio.client.connect", dial)


@pytest.mark.asyncio
async def test_a_restart_that_begins_after_discovery_still_refuses_the_worker_at_admission(tmp_path, monkeypatch):
    _owner_rig(tmp_path, monkeypatch)
    with pytest.raises(gateway_client.GatewayClientError, match="connection failed"), \
            gateway_client.outside_restart_wait():
        async with gateway_client.connect_gateway():
            pytest.fail("attached inside the restart wait")

    # An interactive client dialing the same race still attaches to answer a parked prompt (#139041).
    _owner_rig(tmp_path, monkeypatch)
    with pytest.raises(_Attached):
        async with gateway_client.connect_gateway():
            pass


@pytest.mark.asyncio
async def test_an_owner_older_than_the_policy_still_mints_the_worker_a_ticket(tmp_path, monkeypatch):
    # The code on disk was updated under a running owner: the worker still attaches to it (the
    # pre-dial check is all that owner can honour) instead of being stranded until it restarts.
    _owner_rig(tmp_path, monkeypatch, old_owner=True)
    with pytest.raises(_Attached), gateway_client.outside_restart_wait():
        async with gateway_client.connect_gateway():
            pass
