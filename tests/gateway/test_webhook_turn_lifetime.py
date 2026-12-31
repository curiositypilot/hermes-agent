"""A webhook delivery's session ends with its turn, so work the turn starts must report inside it.

A signed HTTP delivery through the real ``WebhookAdapter``, session authority, ``GatewayRunner`` and
``AIAgent`` against a loopback model that does what the tool result tells it.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import aiohttp
import pytest

import hermes_yaml as yaml
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.webhook import WebhookAdapter
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.gateway.fixtures.webhook_route_authority import standard_webhook_headers
from tests.waiting import async_wait_until

SECRET = "turn-lifetime-secret"
DELEGATE = ToolCall("delegate_task", {"tasks": [{"goal": "Audit the billing", "context": "The invoices."}]})


def _model(first_call: ToolCall):
    """Starts ``first_call`` for the delivery, answers once a message carries the finding, waits on a process
    whose tool result says it cannot report later, and otherwise ends its turn as a background result asks."""
    def respond(request):
        messages = request["body"]["messages"]
        last = messages[-1]
        if "Audit the billing" in str(next(m["content"] for m in messages if m["role"] == "user")):
            return Text("FINDING-77")
        if "FINDING-77" in str(last["content"]):
            return Text("ANSWER FINDING-77")
        if last["role"] != "tool":
            return first_call
        result = json.loads(last["content"])
        if result.get("notify_on_complete") is False:
            return ToolCall("process_manage", {"action": "wait", "session_id": result["session_id"], "timeout": 30})
        return Text("PAUSE")
    return respond


@asynccontextmanager
async def _webhook(respond, config: dict | None = None):
    """A listening webhook adapter on a real runner. Yields ``deliver`` (posts one signed delivery and returns
    once its session has ended) and the list of messages the route has sent."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority

    with FakeLLMServer(respond, aux=lambda _req: Text("Fake summary.")) as srv:
        merged = {"tools": {"tool_search": {"enabled": "off"}},
                  "platform_toolsets": {"webhook": ["delegation", "terminal"]}, **(config or {})}
        write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url,
                          extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + yaml.safe_dump(merged))
        runner = GatewayRunner()
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="lifetime-test")
        adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
            "host": "127.0.0.1", "port": 0, "secret": SECRET,
            "routes": {"fixture": {"prompt": "{text}", "deliver": "log"}}}))
        adapter.gateway_runner = runner
        runner.adapters[Platform.WEBHOOK] = adapter
        runner._wire_adapter_handlers(adapter)
        sent: list[str] = []

        async def record(_delivery, _chat_id, content):
            sent.append(content)
            return SendResult(success=True)

        adapter._deliver_to = record
        assert await adapter.connect()
        port = next(iter(adapter._runner.sites))._server.sockets[0].getsockname()[1]
        runner._running = True  # a started gateway: the completion watcher drains only then
        watcher = asyncio.create_task(runner._async_delegation_watcher(interval=0.05))

        def ended() -> bool:
            rows = [authority.persistence.sessions.get(sid) for sid in authority.sessions]
            return any(row is not None and row.end_reason == "webhook_complete" for row in rows)

        async def deliver(text: str) -> None:
            body = json.dumps({"text": text}).encode()
            async with aiohttp.ClientSession() as client:
                resp = await client.post(f"http://127.0.0.1:{port}/webhooks/fixture", data=body,
                                         headers=standard_webhook_headers(SECRET, "delivery-1", body))
                assert resp.status == 202, await resp.text()
            await async_wait_until(ended, timeout=60, what="the webhook session to end")

        try:
            yield deliver, sent
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
            await adapter.disconnect()


@pytest.mark.asyncio
async def test_delegated_result_is_answered_inside_the_delivery():
    async with _webhook(_model(DELEGATE)) as (deliver, sent):
        await deliver("ship it")
        assert sent == ["ANSWER FINDING-77"]


@pytest.mark.platforms("posix")  # the background command is POSIX shell
@pytest.mark.asyncio
async def test_background_process_is_waited_for_inside_the_delivery():
    command = ToolCall("terminal", {"command": "sleep 1; echo FINDING-$((70+7))", "background": True,
                                    "notify_on_complete": True})
    async with _webhook(_model(command)) as (deliver, sent):
        await deliver("ship it")
        assert sent == ["ANSWER FINDING-77"]


@pytest.mark.asyncio
async def test_explicit_background_mode_still_pushes_the_result_after_the_turn():
    """The channel keeps its wake capability: only ``auto`` changed for webhooks."""
    async with _webhook(_model(DELEGATE), {"delegation": {"gateway_mode": "background"}}) as (deliver, sent):
        await deliver("ship it")
        assert sent[0] == "PAUSE"
        await async_wait_until(lambda: len(sent) > 1, timeout=30, what="the pushed delegation result")
        assert "FINDING-77" in sent[1]
