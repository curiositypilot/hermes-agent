"""``@`` references of a turn whose default provider is down: expanded, and sized by the model the turn runs on."""
import asyncio
from types import MethodType

import pytest

from agent import model_metadata
from gateway import run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_api_turn import api_execution
from gateway.session_cli_turn import cli_turn_scope
from gateway.session_context_refs import inbound_references
from hermes_cli.auth import AuthError
from tests.gateway.test_pre_agent_fallback_notice import _runner_with_real_runtime_resolution

CONFIG = {"model": {"provider": "anthropic", "default": "claude-opus-5-6"},
          "custom_providers": [{"name": "local", "base_url": "http://127.0.0.1:9/v1", "model": "qwen"}]}


@pytest.fixture
def sized_by(tmp_path, monkeypatch):
    """The ``provider/model`` whose window sized the references; only ``custom:local`` has a login."""
    (tmp_path / "note.txt").write_text("NOTE-BODY", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: CONFIG)
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda *_a: None)
    monkeypatch.setattr(gateway_run, "_get_channel_override", lambda *_a, **_k: None)

    def resolve(**kw):
        if kw.get("requested") != "custom:local":
            raise AuthError("rate limited")
        return {"provider": "custom:local", "api_key": "k", "base_url": "http://127.0.0.1:9/v1",
                "api_mode": "chat_completions"}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *_a, **_k: CONFIG)
    seen = []

    async def length(model, **kw):
        seen.append(f"{kw.get('provider')}/{model}")
        return 200_000

    monkeypatch.setattr(model_metadata, "get_model_context_length_async", length)
    return seen


def _expand(text, platform=Platform.LOCAL):
    runner = _runner_with_real_runtime_resolution()
    runner._inbound_model_context_length = MethodType(GatewayRunner._inbound_model_context_length, runner)
    source = SessionSource(platform=platform, chat_id="c", user_id="u")
    return asyncio.run(inbound_references(runner, source, "test-session-key", text, "adm"))


def test_references_expand_when_no_provider_can_serve_the_turn(sized_by):
    text, refusal = _expand("read @file:note.txt")
    assert "NOTE-BODY" in text and refusal is None
    assert sized_by == ["anthropic/claude-opus-5-6"]


def test_one_turn_provider_sizes_its_own_references(sized_by, monkeypatch):
    monkeypatch.setattr("gateway.session_cli_turn.one_turn_runtime", lambda override, *_a: (
        override["model"], {"provider": override["provider"], "base_url": "http://127.0.0.1:9/v1"}))
    with cli_turn_scope("adm", {"model_override": {"model": "qwen", "provider": "custom:local"}}):
        text, _ = _expand("read @file:note.txt")
    assert "NOTE-BODY" in text and sized_by == ["custom:local/qwen"]


def test_api_request_provider_sizes_its_own_references(sized_by):
    token = api_execution.set({"adapter": APIServerAdapter(PlatformConfig(enabled=True)), "history": None,
                               "settings": {"requested_model": "qwen", "requested_provider": "custom:local"},
                               "content": "hi", "relay_metadata": None})
    try:
        text, _ = _expand("read @file:note.txt", Platform.API_SERVER)
    finally:
        api_execution.reset(token)
    assert "NOTE-BODY" in text and sized_by == ["custom:local/qwen"]


@pytest.mark.parametrize("text, warned", [("read @file:note.txt", True), ("mail bob@example.com or @bob", False)])
def test_a_failed_expansion_names_the_references_it_left(sized_by, monkeypatch, text, warned):
    async def broken(*_a, **_k):
        raise OSError("http://secret.example")

    monkeypatch.setattr(model_metadata, "get_model_context_length_async", broken)
    out, refusal = _expand(text)
    assert refusal is None and out.startswith(text) and "secret.example" not in out
    assert ("not attached" in out and out.count("@file:note.txt") == 2) if warned else out == text
