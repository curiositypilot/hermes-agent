"""hindsight_retain answers with what extraction kept, read back from the retained document.

Regression for intake t_38aac1f9: two explicit retains of "Strilka 0.7.8 passed QA and was sent"
extracted 0 facts (16 Dec) and only two restatements (17 Dec), while the tool replied "Memory stored
successfully." both times, so the caller believed the correction had landed.
"""
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.memory.hindsight import HindsightMemoryProvider

STALE = "11111111-2222-3333-4444-555555555555"


@pytest.fixture(autouse=True)
def _clean_env(tmp_path, monkeypatch):
    for key in ("HINDSIGHT_API_KEY", "HINDSIGHT_API_URL", "HINDSIGHT_BANK_ID", "HINDSIGHT_MODE",
                "HINDSIGHT_RETAIN_TAGS", "HINDSIGHT_RETAIN_SOURCE", "HINDSIGHT_AUTO_RETAIN",
                "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "user-home"))
    monkeypatch.setattr("pm.extras.ensure_import", lambda *args, **kwargs: None)


def _listing(*texts, total=None):
    items = [SimpleNamespace(id=str(uuid.uuid4()), text=t, fact_type="world") for t in texts]
    return SimpleNamespace(items=items[:5], total=len(texts) if total is None else total, limit=5, offset=0)


def _provider(tmp_path, monkeypatch, listing=None, *, retain_reply=None, list_error=None):
    path = tmp_path / "hindsight" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode": "cloud", "apiKey": "k", "api_url": "http://localhost:9999",
                                "bank_id": "test-bank", "retain_async": False}))
    monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)
    p = HindsightMemoryProvider()
    p.initialize(session_id="sess-1", hermes_home=str(tmp_path), platform="cli")
    client = MagicMock()
    client.aretain_batch = AsyncMock(return_value=retain_reply or SimpleNamespace(var_async=False, success=True))
    client.memory.list_memories = AsyncMock(return_value=listing, side_effect=list_error)
    client.aclose = AsyncMock()
    p._client = client
    return p, client


def _retain(p, **args) -> str:
    out = json.loads(p.handle_tool_call("hindsight_retain", {"content": "a note", **args}))
    assert "result" in out, out
    return out["result"]


def test_zero_facts_says_not_stored_and_reads_the_retained_document(tmp_path, monkeypatch):
    p, client = _provider(tmp_path, monkeypatch, _listing())

    result = _retain(p, content="Strilka 0.7.8 passed QA and its signed APK was sent to MB")

    assert result.startswith("Memory NOT stored:")
    assert "Kanban card" in result and "## Now" not in result
    doc_id = client.aretain_batch.call_args.kwargs["document_id"]
    assert str(uuid.UUID(doc_id)) == doc_id
    assert client.memory.list_memories.call_args.kwargs["document_id"] == doc_id
    assert client.memory.list_memories.call_args.args[0] == "test-bank"


def test_kept_facts_are_listed_and_cut(tmp_path, monkeypatch):
    long_text = "x" * 400
    p, _ = _provider(tmp_path, monkeypatch, _listing("MB chose Telegram DM as the delivery path", long_text))

    result = _retain(p)

    assert result.startswith("Memory stored successfully. Kept 2 facts:")
    assert "1) MB chose Telegram DM as the delivery path" in result
    listed = result.split("2) ", 1)[1]
    assert 0 < len(listed) <= 160 and long_text not in result


def test_one_fact_is_singular(tmp_path, monkeypatch):
    result = _retain(_provider(tmp_path, monkeypatch, _listing("MB chose Telegram DM"))[0])
    assert result == "Memory stored successfully. Kept 1 fact: 1) MB chose Telegram DM"


def test_at_most_five_listed_count_is_the_total(tmp_path, monkeypatch):
    result = _retain(_provider(tmp_path, monkeypatch, _listing(*(f"fact {n}" for n in range(1, 8))))[0])

    assert result.startswith("Memory stored successfully. Kept 7 facts:")
    assert "5) fact 5" in result and "6)" not in result and "fact 6" not in result


def test_failed_read_back_keeps_the_plain_reply(tmp_path, monkeypatch):
    p, _ = _provider(tmp_path, monkeypatch, list_error=ConnectionError("server gone"))
    assert _retain(p) == "Memory stored successfully."


def test_read_back_bug_is_not_swallowed(tmp_path, monkeypatch):
    p, _ = _provider(tmp_path, monkeypatch, list_error=KeyError("bug"))
    assert "error" in json.loads(p.handle_tool_call("hindsight_retain", {"content": "a note"}))


def test_unexpected_listing_shape_keeps_the_plain_reply(tmp_path, monkeypatch):
    p, _ = _provider(tmp_path, monkeypatch, SimpleNamespace(items=[], total="0"))
    assert _retain(p) == "Memory stored successfully."


def test_async_retain_does_not_read_back(tmp_path, monkeypatch):
    p, client = _provider(tmp_path, monkeypatch, _listing(),
                          retain_reply=SimpleNamespace(var_async=True, success=True))

    assert _retain(p) == "Memory stored successfully."
    client.memory.list_memories.assert_not_called()


def test_supersedes_with_zero_facts_reports_both(tmp_path, monkeypatch):
    p, client = _provider(tmp_path, monkeypatch, _listing())
    client.memory.get_memory = AsyncMock(
        return_value={"id": STALE, "type": "world", "state": "valid", "entities": [], "text": "stale"})
    client.memory.update_memory = AsyncMock(return_value={"success": True})

    result = _retain(p, supersedes=[STALE])

    assert result.startswith("Memory NOT stored:")
    assert "Superseded:" in result and "Nothing replaced it." in result
