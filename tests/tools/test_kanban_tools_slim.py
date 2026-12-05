"""Registered kanban schemas carry the fork's description text without changing their shape."""

from __future__ import annotations

import pytest

import tools.kanban_tools  # registers the kanban tools
from tools import kanban_tools_schemas as kts
from tools.kanban_tools_slim import TEXT, slim
from tools.registry import registry

BASE = {schema["name"]: schema for attr, schema in vars(kts).items()
        if attr.startswith("KANBAN_") and attr.endswith("_SCHEMA")}


def _shape(schema):
    params = schema["parameters"]
    props = {name: {k: v for k, v in prop.items() if k != "description"}
             for name, prop in params["properties"].items()}
    return props, params.get("required")


@pytest.mark.parametrize("name", sorted(BASE))
def test_registered_schema_keeps_upstream_shape(name):
    registered = registry.get_schema(name)

    assert registered is not None
    assert _shape(registered) == _shape(BASE[name])


@pytest.mark.parametrize("name", sorted(BASE))
def test_registered_board_and_task_id_texts_keep_their_contracts(name):
    """Board text names both env pins; a task_id that promises the env default says it exists
    for dispatcher-spawned workers only (#91431)."""
    props = registry.get_schema(name)["parameters"]["properties"]
    board = props["board"]["description"]
    assert "HERMES_KANBAN_DB" in board and "HERMES_KANBAN_BOARD" in board
    task_id = (props.get("task_id") or {}).get("description") or ""
    if "HERMES_KANBAN_TASK" in task_id:
        assert "worker" in task_id and "no default" in task_id


def test_slim_text_targets_real_tools_and_keeps_the_moved_rules():
    assert set(TEXT) <= set(BASE)
    complete = registry.get_schema("kanban_complete")["parameters"]["properties"]
    assert "Paths in metadata are not uploaded" in complete["artifacts"]["description"]
    assert "kanban_attach" in registry.get_schema("kanban_comment")["description"]
    assert "review column" in registry.get_schema("kanban_request_changes")["description"]


def test_slim_refuses_a_parameter_upstream_no_longer_has(monkeypatch):
    import tools.kanban_tools_slim as mod
    monkeypatch.setitem(mod.TEXT, "kanban_heartbeat", ("y", {"note": "renamed upstream"}))
    schema = {"name": "kanban_heartbeat", "description": "x",
              "parameters": {"type": "object", "properties": {"board": {"type": "string"}}}}

    with pytest.raises(KeyError):
        slim(schema)
