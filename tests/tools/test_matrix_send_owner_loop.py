"""An in-process Matrix send runs on the gateway's event loop, not on the caller's.

Ported from NousResearch/hermes-agent#101220.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

from gateway.config import Platform
from tools.send_message_senders import _send_matrix_via_adapter


def test_live_adapter_send_runs_on_gateway_owner_loop():
    owner_loop = asyncio.new_event_loop()
    owner_thread = threading.Thread(target=owner_loop.run_forever, daemon=True)
    owner_thread.start()
    observed_loops = []

    class LiveAdapter:
        async def send(self, chat_id, message, metadata=None):
            observed_loops.append(asyncio.get_running_loop())
            return SimpleNamespace(success=True, message_id="$encrypted")

    runner = SimpleNamespace(adapters={Platform.MATRIX: LiveAdapter()}, _gateway_loop=owner_loop)
    try:
        with patch("gateway.run._gateway_runner_ref", return_value=runner):
            result = asyncio.run(_send_matrix_via_adapter(
                SimpleNamespace(enabled=True, token="tok", extra={}), "!room:example.com", "hello"))
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        owner_thread.join(timeout=5.0)
        owner_loop.close()

    assert result["success"] is True
    assert result["message_id"] == "$encrypted"
    assert observed_loops == [owner_loop]
