"""hindsight_recall / hindsight_reflect resolve ``project:`` aliases from ``project_registry``.

Regression for intake t_ca395cd7: only hindsight_retain read the registry, so a fact stored under
``project:<slug>`` through an alias could not be found by searching for that same alias.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.memory.hindsight import HindsightMemoryProvider


@pytest.fixture
def make_provider(tmp_path, monkeypatch):
    for key in ("HINDSIGHT_API_KEY", "HINDSIGHT_API_URL", "HINDSIGHT_BANK_ID", "HINDSIGHT_MODE",
                "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "user-home"))
    monkeypatch.setattr("pm.extras.ensure_import", lambda *args, **kwargs: None)
    monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

    def _make(**config):
        path = tmp_path / "hindsight" / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mode": "cloud", "apiKey": "k", "api_url": "http://localhost:9999",
                                    "bank_id": "test-bank", **config}))
        p = HindsightMemoryProvider()
        p.initialize(session_id="sess-1", hermes_home=str(tmp_path), platform="cli")
        client = MagicMock()
        client.arecall = AsyncMock(return_value=SimpleNamespace(results=[SimpleNamespace(text="Memory 1")]))
        client.areflect = AsyncMock(return_value=SimpleNamespace(text="Synthesized answer"))
        client.aget_bank_config = AsyncMock(side_effect=RuntimeError("no bank config"))
        client.aclose = AsyncMock()
        p._client = p._reflect_client = client
        return p
    return _make


def _registry(tmp_path, slug, *aliases) -> str:
    path = tmp_path / "projects.json"
    path.write_text(json.dumps({"projects": [{"slug": slug, "aliases": list(aliases)}]}))
    return str(path)


def _call(p, tool, *tags) -> tuple[list, dict]:
    """(tags the client received, tool result) for a strict call that keeps the flat tag filter."""
    out = json.loads(p.handle_tool_call(tool, {"query": "q", "tags": list(tags), "tags_match": "all"}))
    method = p._client.arecall if tool == "hindsight_recall" else p._client.areflect
    return method.await_args.kwargs["tags"], out


def test_registry_alias_rewrites_for_recall_and_reflect(make_provider, tmp_path):
    p = make_provider(project_registry=_registry(tmp_path, "car", "honda-wheels"))
    sent, out = _call(p, "hindsight_recall", "project:honda-wheels")
    assert sent == ["project:car"]
    assert '(tags used: ["project:car"])' in out["result"]
    assert _call(p, "hindsight_reflect", "project:honda-wheels")[0] == ["project:car"]


def test_alias_map_wins_over_registry(make_provider, tmp_path):
    p = make_provider(recall_project_aliases={"old": "a"}, project_registry=_registry(tmp_path, "b", "old"))
    assert _call(p, "hindsight_recall", "project:old")[0] == ["project:a"]


def test_registry_leaves_other_tags_alone(make_provider, tmp_path):
    p = make_provider(project_registry=_registry(tmp_path, "car", "honda-wheels"))
    tags = ["project:car", "project:honda", "topic:honda-wheels", "honda-wheels"]
    assert _call(p, "hindsight_recall", *tags)[0] == tags


def test_unreadable_registry_keeps_the_tag(make_provider, tmp_path):
    p = make_provider(project_registry=str(tmp_path / "missing.json"))
    sent, out = _call(p, "hindsight_recall", "project:honda-wheels")
    assert sent == ["project:honda-wheels"] and "Memory 1" in out["result"]
