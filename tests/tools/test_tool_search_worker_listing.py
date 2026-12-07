"""kanban.worker_tool_listing: a dispatcher-owned worker's tool_search lists deferred tools by
name only and skips the connected-apps sentence; every other session keeps its exact bytes."""
import json

import pytest

from tools.tool_search import (
    TOOL_SEARCH_NAME, ToolSearchConfig, _CONNECTIONS_HINT, _worker_listing_from, assemble_tool_defs,
    build_catalog_listing_with_form, dataclass_replace)


def _td(name: str, description: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "required": []}}}


# manage_connections puts hosted connectors in scope, which is what adds the connected-apps sentence.
_RAW = [_td("read_file", "Read a file."),
        _td("zz_alpha", "Alpha does a thing. More detail."),
        _td("zz_beta", "Beta does another thing."),
        _td("manage_connections", "Connect the user to apps.")]


def _config(listing: str) -> ToolSearchConfig:
    return dataclass_replace(ToolSearchConfig.from_raw(
        {"enabled": "on", "defer": ["zz_alpha", "zz_beta", "manage_connections"]}),
                             worker_listing=listing)


def _search_description(result) -> str:
    return next(td["function"]["description"] for td in result.tool_defs
                if td["function"]["name"] == TOOL_SEARCH_NAME)


def _owned(monkeypatch, task: str) -> None:
    monkeypatch.setattr("agent.delegation_context.owned_kanban_task", lambda: task)


def test_owned_worker_gets_names_only_listing_without_connector_sentence(monkeypatch):
    _owned(monkeypatch, "t_x")
    worker = assemble_tool_defs(_RAW, config=_config("names"))
    desc = _search_description(worker)
    assert worker.listing_form == "names"
    assert "zz_alpha" in desc and "Alpha does a thing" not in desc
    assert _CONNECTIONS_HINT not in desc
    # The full listing (the old worker bytes) carries both.
    full = _search_description(assemble_tool_defs(_RAW, config=_config("auto")))
    assert "Alpha does a thing" in full and _CONNECTIONS_HINT in full
    assert len(desc) < len(full)


def test_chat_bytes_unchanged_by_worker_listing(monkeypatch):
    # HERMES_KANBAN_TASK without ownership (delegate child, cron in a worker) is chat too.
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_x")
    _owned(monkeypatch, "")
    names = assemble_tool_defs(_RAW, config=_config("names"))
    auto = assemble_tool_defs(_RAW, config=_config("auto"))
    assert json.dumps(names.tool_defs) == json.dumps(auto.tool_defs)
    assert names.listing_form == "full"


def test_names_only_skips_full_rung_even_when_it_fits():
    deferrable = _RAW[1:3]
    assert build_catalog_listing_with_form(deferrable)[1] == "full"
    text, form = build_catalog_listing_with_form(deferrable, names_only=True)
    assert form == "names" and text is not None
    assert "zz_alpha, zz_beta" in text and "Alpha" not in text


@pytest.mark.parametrize("kanban, expected", [
    ({}, "names"), ({"worker_tool_listing": "auto"}, "auto"), ({"worker_tool_listing": " Names "}, "names")])
def test_worker_listing_config(kanban, expected):
    assert _worker_listing_from({"kanban": kanban}) == expected


def test_worker_listing_typo_warns_and_uses_default(caplog):
    with caplog.at_level("WARNING", logger="tools.tool_search"):
        assert _worker_listing_from({"kanban": {"worker_tool_listing": "short"}}) == "names"
    assert any("worker_tool_listing" in r.message for r in caplog.records)


def test_loader_reads_worker_listing_from_config_yaml(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("kanban:\n  worker_tool_listing: auto\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from tools.tool_search import load_config_readonly
    assert load_config_readonly().worker_listing == "auto"
