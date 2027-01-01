"""Tests for the Hindsight memory provider plugin.

Tests cover config loading, tool handlers (tags, max_tokens, types),
prefetch (auto_recall, preamble, query truncation), sync_turn (auto_retain,
turn counting, tags), and schema completeness.
"""

import importlib.util
import json
import os
import re
import stat
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from hermes_cli.memory_setup import _CANCELLED
from plugins.memory.hindsight import (
    HindsightMemoryProvider,
    RECALL_SCHEMA,
    REFLECT_SCHEMA,
    RETAIN_SCHEMA,
    _load_config,
    _load_simple_env,
    _build_embedded_profile_env,
    _normalize_observation_scopes,
    _normalize_retain_tags,
    _resolve_bank_id_template,
    _WRITER_SENTINEL,
)
from plugins.memory.hindsight.settings import _sanitize_bank_segment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_env(tmp_path, monkeypatch):
    """Ensure no stale env vars or Windows home state leak between tests."""
    for key in (
        "HINDSIGHT_API_KEY", "HINDSIGHT_API_URL", "HINDSIGHT_BANK_ID",
        "HINDSIGHT_BUDGET", "HINDSIGHT_MODE", "HINDSIGHT_TIMEOUT", "HINDSIGHT_REFLECT_TIMEOUT",
        "HINDSIGHT_IDLE_TIMEOUT", "HINDSIGHT_LLM_API_KEY",
        "HINDSIGHT_RETAIN_TAGS", "HINDSIGHT_RETAIN_OBSERVATION_SCOPES",
        "HINDSIGHT_RETAIN_SOURCE",
        "HINDSIGHT_RETAIN_USER_PREFIX", "HINDSIGHT_RETAIN_ASSISTANT_PREFIX",
        # Process-level auto-retain switches: this suite may itself run inside a Kanban worker.
        "HINDSIGHT_AUTO_RETAIN", "HERMES_KANBAN_TASK",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HERMES_DATA_CLASS", "internal")  # what the dispatcher hands a worker beside its task id

    # On Windows pathlib.Path.home() resolves USERPROFILE/HOMEDRIVE+HOMEPATH,
    # not the POSIX HOME alias that these tests historically monkeypatched.
    # Patch the actual API and keep all legacy profile writes in tmp_path.
    isolated_home = tmp_path / "user-home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: isolated_home))

    # These tests provide client doubles, so they must not attempt a network
    # install merely because the optional SDK is absent from the test env.
    monkeypatch.setattr("pm.extras.ensure_import", lambda *args, **kwargs: None)

    # The retain-operation path imports this exception solely to classify a
    # fake client's response. Supply the smallest matching SDK surface so the
    # mocked tests remain runnable without the optional Hindsight extra.
    # Only when the real SDK is absent: shadowing an installed SDK with a
    # fake (no ``__path__``) breaks ``import hindsight_client`` and turns the
    # pinned-client test into a permanent skip.
    if importlib.util.find_spec("hindsight_client_api") is not None:
        return
    client_api = ModuleType("hindsight_client_api")
    exceptions = ModuleType("hindsight_client_api.exceptions")

    class NotFoundException(Exception):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)

    exceptions.NotFoundException = NotFoundException
    client_api.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "hindsight_client_api", client_api)
    monkeypatch.setitem(sys.modules, "hindsight_client_api.exceptions", exceptions)


def _make_mock_client():
    """Create a mock Hindsight client with async methods."""
    async def _aretain(
        bank_id,
        content,
        timestamp=None,
        context=None,
        document_id=None,
        metadata=None,
        entities=None,
        tags=None,
        update_mode=None,
        retain_async=None,
    ):
        return SimpleNamespace(ok=True)

    client = MagicMock()
    client.aretain = AsyncMock(side_effect=_aretain)
    client.arecall = AsyncMock(
        return_value=SimpleNamespace(
            results=[
                SimpleNamespace(text="Memory 1"),
                SimpleNamespace(text="Memory 2"),
            ]
        )
    )
    client.areflect = AsyncMock(
        return_value=SimpleNamespace(text="Synthesized answer")
    )
    client.aretain_batch = AsyncMock()
    client.aclose = AsyncMock()
    return client


def _provider_for_mode(tmp_path, monkeypatch, mode: str):
    """Create an initialized provider without pre-seeding its client."""
    config = {
        "mode": mode,
        "apiKey": "test-key",
        "api_url": "http://localhost:9999",
        "bank_id": "test-bank",
        "budget": "mid",
        "memory_mode": "hybrid",
    }
    config_path = tmp_path / "hindsight" / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config))

    monkeypatch.setattr(
        "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
    )

    provider = HindsightMemoryProvider()
    provider.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
    return provider


def _assert_cloud_client_lazy_installed_before_import(tmp_path, monkeypatch, mode: str):
    """Cloud/local-external clients must ensure the PM extra before importing the SDK."""
    import builtins

    provider = _provider_for_mode(tmp_path, monkeypatch, mode)
    ensure_calls = []

    def fake_ensure(extra):
        ensure_calls.append(extra)

    class FakeHindsight:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "hindsight_client":
            if ensure_calls != ["hindsight"]:
                raise ModuleNotFoundError("No module named 'hindsight_client'")
            return SimpleNamespace(Hindsight=FakeHindsight)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("pm.extras.ensure_import", fake_ensure)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    client = provider._get_client()

    assert ensure_calls == ["hindsight"]
    assert isinstance(client, FakeHindsight)
    assert client.kwargs == {
        "base_url": "http://localhost:9999",
        "timeout": 120.0,
        "api_key": "test-key",
    }


class _FakeSessionDB:
    def __init__(self, messages=None):
        self._messages = list(messages or [])

    def get_messages_as_conversation(self, session_id):
        return list(self._messages)


@pytest.fixture()
def provider(tmp_path, monkeypatch):
    """Create an initialized HindsightMemoryProvider with a mock client."""
    config = {
        "mode": "cloud",
        "apiKey": "test-key",
        "api_url": "http://localhost:9999",
        "bank_id": "test-bank",
        "budget": "mid",
        "memory_mode": "hybrid",
    }
    config_path = tmp_path / "hindsight" / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config))

    monkeypatch.setattr(
        "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
    )

    p = HindsightMemoryProvider()
    p.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
    # One mock serves both clients (reflect gets its own client when reflect_timeout != timeout).
    p._client = p._reflect_client = _make_mock_client()
    return p


@pytest.fixture()
def provider_with_config(tmp_path, monkeypatch):
    """Create a provider factory that accepts custom config overrides."""
    def _make(**overrides):
        config = {
            "mode": "cloud",
            "apiKey": "test-key",
            "api_url": "http://localhost:9999",
            "bank_id": "test-bank",
            "budget": "mid",
            "memory_mode": "hybrid",
        }
        config.update(overrides)
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))

        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
        )

        p = HindsightMemoryProvider()
        p.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
        p._client = p._reflect_client = _make_mock_client()
        return p
    return _make


def test_normalize_retain_tags_accepts_csv_and_dedupes():
    assert _normalize_retain_tags("agent:fakeassistantname, source_system:hermes-agent, agent:fakeassistantname") == [
        "agent:fakeassistantname",
        "source_system:hermes-agent",
    ]


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_retain_schema_has_content(self):
        assert RETAIN_SCHEMA["name"] == "hindsight_retain"
        assert "content" in RETAIN_SCHEMA["parameters"]["properties"]
        assert "tags" in RETAIN_SCHEMA["parameters"]["properties"]
        assert "content" in RETAIN_SCHEMA["parameters"]["required"]

    def test_retain_schema_steers_what_to_store(self):
        desc = RETAIN_SCHEMA["description"]
        # Store an outcome once; skip what memory already holds, config/install state the
        # config/skills/repo own; date state claims; retire replaced memories via supersedes.
        for stem in ("once", "already", "config", "date", "supersedes"):
            assert stem in desc, stem
        assert "MB" not in desc
        assert len(desc) <= 700  # sent on every turn

    def test_recall_schema_steers_ask_time_decision_recall(self):
        desc = RECALL_SCHEMA["description"]
        assert "before asking" in desc.lower()
        assert "plan or status" in desc
        assert "decided or changed about" in desc
        assert "max 3" in desc
        # The plugin serves several profiles; never name one user in the shared schema.
        assert "MB" not in desc

    def test_every_tool_schema_has_a_handler(self, provider):
        schemas = provider.get_tool_schemas()
        names = {s["name"] for s in schemas}
        assert len(names) == len(schemas) and names == set(provider._TOOL_HANDLERS)
        assert {"hindsight_retain", "hindsight_recall", "hindsight_reflect", "hindsight_invalidate"} <= names

    def test_context_mode_returns_no_tools(self, provider_with_config):
        p = provider_with_config(memory_mode="context")
        assert p.get_tool_schemas() == []


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_cloud_client_lazy_installs_dependency_before_import(self, tmp_path, monkeypatch):
        _assert_cloud_client_lazy_installed_before_import(tmp_path, monkeypatch, "cloud")


    def test_default_values(self, provider):
        assert provider._auto_retain is True
        assert provider._auto_recall is True
        assert provider._retain_every_n_turns == 1
        assert provider._recall_max_tokens == 4096
        assert provider._recall_max_input_chars == 800
        assert provider._tags is None
        assert provider._observation_scopes is None
        assert provider._recall_tags is None
        # Default recall narrowed to observation-only; world/experience are
        # aggregate facts that often crowd out concrete-event signal during
        # auto-recall. Users opt back in via the recall_types config key.
        assert provider._recall_types == ["observation"]
        assert provider._bank_mission == ""
        assert provider._bank_retain_mission is None
        assert provider._retain_context == "conversation between Hermes Agent and the User"

    def test_recall_types_default_is_observation_only(self, provider):
        """Auto-recall must filter to observation by default."""
        assert provider._recall_types == ["observation"]


    def test_observation_scopes_keyword_config(self, provider_with_config):
        p = provider_with_config(observation_scopes="per_tag")
        assert p._observation_scopes == "per_tag"


    def test_custom_config_values(self, provider_with_config):
        p = provider_with_config(
            retain_tags=["tag1", "tag2"],
            retain_source="hermes",
            retain_user_prefix="User (fakeusername)",
            retain_assistant_prefix="Assistant (fakeassistantname)",
            recall_tags=["recall-tag"],
            recall_tags_match="all",
            auto_retain=False,
            auto_recall=False,
            retain_every_n_turns=3,
            retain_context="custom-ctx",
            bank_retain_mission="Extract key facts",
            recall_max_tokens=2048,
            recall_types=["world", "experience"],
            recall_prompt_preamble="Custom preamble:",
            recall_max_input_chars=500,
            bank_mission="Test agent mission",
        )
        assert p._tags == ["tag1", "tag2"]
        assert p._retain_tags == ["tag1", "tag2"]
        assert p._retain_source == "hermes"
        assert p._retain_user_prefix == "User (fakeusername)"
        assert p._retain_assistant_prefix == "Assistant (fakeassistantname)"
        assert p._recall_tags == ["recall-tag"]
        assert p._recall_tags_match == "all"
        assert p._auto_retain is False
        assert p._auto_recall is False
        assert p._retain_every_n_turns == 3
        assert p._retain_context == "custom-ctx"
        assert p._bank_retain_mission == "Extract key facts"
        assert p._recall_max_tokens == 2048
        assert p._recall_types == ["world", "experience"]
        assert p._recall_prompt_preamble == "Custom preamble:"
        assert p._recall_max_input_chars == 500
        assert p._bank_mission == "Test agent mission"

    def test_retain_source_defaults_empty(self, provider):
        # Opt-in per AGENTS.md: no attribution tag ships by default.
        assert provider._retain_source == ""

    def test_retain_source_absent_from_metadata_by_default(self, provider):
        # metadata.source is stamped only when the user sets retain_source.
        meta = provider._build_metadata(message_count=2, turn_index=1)
        assert "source" not in meta

    def test_retain_source_user_override_wins(self, provider_with_config):
        # Users can still opt in explicitly (config key / env var).
        p = provider_with_config(retain_source="cogoport")
        assert p._retain_source == "cogoport"
        assert p._build_metadata(message_count=2, turn_index=1)["source"] == "cogoport"

    def test_embedded_profile_env_includes_idle_timeout_from_config(self):
        env = _build_embedded_profile_env({
            "llm_provider": "openai",
            "llm_model": "gpt-4o-mini",
            "idle_timeout": 0,
        })

        assert env["HINDSIGHT_EMBED_DAEMON_IDLE_TIMEOUT"] == "0"


    def test_get_client_passes_idle_timeout_to_hindsight_embedded(self, monkeypatch):
        captured = {}

        class FakeHindsightEmbedded:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setitem(sys.modules, "hindsight", SimpleNamespace(HindsightEmbedded=FakeHindsightEmbedded))
        monkeypatch.setattr("plugins.memory.hindsight._check_local_runtime", lambda: (True, ""))

        p = HindsightMemoryProvider()
        p._mode = "local_embedded"
        p._config = {
            "profile": "hermes",
            "llm_provider": "openai_compatible",
            "llm_api_key": "test-key",
            "llm_model": "test-model",
            "idle_timeout": 0,
        }
        p._llm_base_url = "http://localhost:8060/v1"

        p._get_client()

        assert captured["idle_timeout"] == 0
        assert captured["llm_provider"] == "openai"


class TestPostSetup:
    def test_setup_cancel_at_mode_picker_writes_nothing(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / "hermes-home"
        user_home = tmp_path / "user-home"
        user_home.mkdir()
        monkeypatch.setenv("HOME", str(user_home))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: hermes_home)

        save_config = MagicMock()
        which = MagicMock(return_value="/usr/bin/uv")
        run = MagicMock()
        monkeypatch.setattr("hermes_cli.memory_setup._curses_select", lambda *args, **kwargs: _CANCELLED)
        monkeypatch.setattr("shutil.which", which)
        monkeypatch.setattr("subprocess.run", run)
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=AssertionError("prompt should not run")))
        monkeypatch.setattr("getpass.getpass", MagicMock(side_effect=AssertionError("prompt should not run")))
        monkeypatch.setattr("hermes_cli.config.save_config", save_config)

        provider = HindsightMemoryProvider()
        provider.post_setup(str(hermes_home), {"memory": {"provider": "builtin"}})

        save_config.assert_not_called()
        which.assert_not_called()
        run.assert_not_called()
        assert not (hermes_home / ".env").exists()
        assert not (hermes_home / "hindsight" / "config.json").exists()
        assert not (user_home / ".hindsight" / "profiles" / "hermes.env").exists()


    def test_local_embedded_setup_materializes_profile_env(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / "hermes-home"
        user_home = tmp_path / "user-home"
        user_home.mkdir()
        monkeypatch.setenv("HOME", str(user_home))

        selections = iter([1, 0])  # local_embedded, openai
        monkeypatch.setattr("hermes_cli.memory_setup._curses_select", lambda *args, **kwargs: next(selections))
        monkeypatch.setattr("shutil.which", lambda name: None)
        monkeypatch.setattr("builtins.input", lambda prompt="": "")
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-local-test")
        saved_configs = []
        monkeypatch.setattr("hermes_cli.config.save_config", lambda cfg: saved_configs.append(cfg.copy()))

        provider = HindsightMemoryProvider()
        provider.post_setup(str(hermes_home), {"memory": {}})

        assert saved_configs[-1]["memory"]["provider"] == "hindsight"
        env_text = (hermes_home / ".env").read_text()
        assert "HINDSIGHT_LLM_API_KEY=sk-local-test\n" in env_text
        assert "HINDSIGHT_TIMEOUT=120\n" in env_text
        assert "HINDSIGHT_IDLE_TIMEOUT=300\n" in env_text

        profile_env = user_home / ".hindsight" / "profiles" / "hermes.env"
        assert profile_env.exists()
        assert profile_env.read_text() == (
            "HINDSIGHT_API_LLM_PROVIDER=openai\n"
            "HINDSIGHT_API_LLM_API_KEY=sk-local-test\n"
            "HINDSIGHT_API_LLM_MODEL=gpt-4o-mini\n"
            "HINDSIGHT_API_LOG_LEVEL=info\n"
            "HINDSIGHT_EMBED_DAEMON_IDLE_TIMEOUT=300\n"
        )


# ---------------------------------------------------------------------------
# Tool handler tests
# ---------------------------------------------------------------------------


class TestToolHandlers:
    def test_retain_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "user likes dark mode"}
        ))
        assert result["result"] == "Memory stored successfully."
        provider._client.aretain_batch.assert_called_once()
        call_kwargs = provider._client.aretain_batch.call_args.kwargs
        assert call_kwargs["bank_id"] == "test-bank"
        item = call_kwargs["items"][0]
        assert item["content"] == "user likes dark mode"
        # bank_id/retain_async are call-level args, never item keys.
        assert "bank_id" not in item
        assert "retain_async" not in item

    def test_retain_defaults_item_timestamp_when_no_occurred_at(self, provider, monkeypatch):
        event_time = datetime(2026, 8, 24, 9, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
        monkeypatch.setattr("plugins.memory.hindsight._hermes_now", lambda: event_time)
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "user likes dark mode"}
        ))
        assert result["result"] == "Memory stored successfully."
        item = provider._client.aretain_batch.call_args.kwargs["items"][0]
        # Non-temporal retains still carry a defaulted event timestamp so the
        # server can resolve any relative time phrases (#93568).
        assert item["timestamp"] == event_time.isoformat(timespec="seconds")

    def test_retain_threads_explicit_occurred_at_into_item_timestamp(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain",
            {"content": "user visited Paris", "occurred_at": "2026-03-03"},
        ))
        assert result["result"] == "Memory stored successfully."
        item = provider._client.aretain_batch.call_args.kwargs["items"][0]
        assert item["timestamp"] == "2026-03-03"

    def test_retain_ignores_blank_occurred_at(self, provider, monkeypatch):
        event_time = datetime(2026, 8, 24, 9, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
        monkeypatch.setattr("plugins.memory.hindsight._hermes_now", lambda: event_time)
        json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "hello", "occurred_at": "   "}
        ))
        item = provider._client.aretain_batch.call_args.kwargs["items"][0]
        assert item["timestamp"] == event_time.isoformat(timespec="seconds")

    def test_build_retain_kwargs_accepts_explicit_occurred_at(self, provider):
        item = provider._build_retain_kwargs("dinner with Sam", occurred_at="2026-08-20T19:00:00+02:00")
        assert item["timestamp"] == "2026-08-20T19:00:00+02:00"

    def test_retain_schema_exposes_occurred_at(self):
        from plugins.memory.hindsight import RETAIN_SCHEMA

        props = RETAIN_SCHEMA["parameters"]["properties"]
        assert "occurred_at" in props
        assert props["occurred_at"]["type"] == "string"
        # The description must steer the model to pass event times.
        assert "event" in props["occurred_at"]["description"].lower()
        assert "occurred_at" not in RETAIN_SCHEMA["parameters"]["required"]

    def test_retain_schema_has_no_context_and_tool_never_sends_it(self, provider):
        # The server copies an item's context onto every extracted fact, so the tool must
        # neither invite a per-call label nor forward one a model passes anyway.
        assert "context" not in RETAIN_SCHEMA["parameters"]["properties"]
        result = json.loads(provider.handle_tool_call(
            "hindsight_retain", {"content": "chose Postgres", "context": "project decision"}
        ))
        assert result["result"] == "Memory stored successfully."
        item = provider._client.aretain_batch.call_args.kwargs["items"][0]
        assert "context" not in item


    def test_recall_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "dark mode"}
        ))
        assert "Memory 1" in result["result"]
        assert "Memory 2" in result["result"]


    def test_reflect_success(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {"query": "summarize"}
        ))
        assert result["result"] == "Synthesized answer"


    def test_unknown_tool(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_unknown", {}
        ))
        assert "error" in result

    def test_tool_error_names_timeout(self, provider):
        """Replay of the recorded failures: the client budget expired and
        ``str(concurrent.futures.TimeoutError())`` is empty, which used to yield
        the bare 'Failed to reflect: '."""
        import concurrent.futures
        provider._client.areflect.side_effect = concurrent.futures.TimeoutError()
        error = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {"query": "what is MB's plan"}
        ))["error"]
        assert "timed out" in error
        assert str(provider._reflect_timeout) in error
        assert not error.rstrip().endswith("Failed to reflect:")

    @pytest.mark.parametrize("tool,arg", [
        ("hindsight_recall", "query"), ("hindsight_retain", "content"),
    ])
    def test_tool_error_names_timeout_on_every_tool(self, provider, tool, arg):
        provider._client.arecall.side_effect = TimeoutError()
        provider._client.aretain_batch.side_effect = TimeoutError()
        error = json.loads(provider.handle_tool_call(tool, {arg: "x"}))["error"]
        assert "timed out" in error and str(provider._timeout) in error

    def test_tool_error_with_empty_message_shows_type_name(self, provider):
        class EmptyServerError(Exception):
            pass
        provider._client.areflect.side_effect = EmptyServerError()
        error = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {"query": "q"}
        ))["error"]
        assert error.endswith("Failed to reflect: EmptyServerError")

    def test_tool_error_keeps_a_non_empty_message_unchanged(self, provider):
        provider._client.areflect.side_effect = RuntimeError("LLM failover exhausted")
        error = json.loads(provider.handle_tool_call(
            "hindsight_reflect", {"query": "q"}
        ))["error"]
        assert error.endswith("Failed to reflect: LLM failover exhausted")

    def test_reflect_uses_reflect_timeout(self, provider, monkeypatch):
        """reflect runs with reflect_timeout (HTTP client + future.result); recall keeps timeout."""
        import plugins.memory.hindsight as hindsight_mod
        provider._timeout, provider._reflect_timeout = 120, 300
        provider._reflect_client = None  # built on first reflect
        reflect_client = _make_mock_client()
        built = []

        def fake_new_cloud_client(timeout=None):
            built.append(timeout)
            return reflect_client
        monkeypatch.setattr(provider, "_new_cloud_client", fake_new_cloud_client)
        waits = []
        real_run_sync = hindsight_mod._run_sync

        def recording_run_sync(coro, timeout=hindsight_mod._DEFAULT_TIMEOUT):
            waits.append(timeout)
            return real_run_sync(coro, timeout=timeout)
        monkeypatch.setattr(hindsight_mod, "_run_sync", recording_run_sync)

        result = json.loads(provider.handle_tool_call("hindsight_reflect", {"query": "q"}))
        assert result["result"] == "Synthesized answer"
        assert built == [300]  # the reflect client's HTTP timeout
        assert waits == [300]
        reflect_client.areflect.assert_awaited_once()
        provider._client.areflect.assert_not_called()  # the shared client is never retimed

        waits.clear()
        provider.handle_tool_call("hindsight_recall", {"query": "q"})
        assert waits == [120]
        provider._client.arecall.assert_awaited_once()
        reflect_client.arecall.assert_not_called()

        provider.shutdown()
        reflect_client.aclose.assert_awaited_once()
        assert provider._reflect_client is None

    def test_reflect_timeout_reads_config_and_env(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch, reflect_timeout=450)
        assert _init_provider(tmp_path)._reflect_timeout == 450
        _write_config(tmp_path, monkeypatch)
        monkeypatch.setenv("HINDSIGHT_REFLECT_TIMEOUT", "222")
        assert _init_provider(tmp_path)._reflect_timeout == 222
        monkeypatch.delenv("HINDSIGHT_REFLECT_TIMEOUT")
        from plugins.memory.hindsight.settings import _DEFAULT_REFLECT_TIMEOUT
        assert _init_provider(tmp_path)._reflect_timeout == _DEFAULT_REFLECT_TIMEOUT

    def test_local_embedded_reflect_reuses_main_client_with_reflect_budget(self, provider, monkeypatch):
        import plugins.memory.hindsight as hindsight_mod
        provider._mode = "local_embedded"
        provider._timeout, provider._reflect_timeout = 120, 300
        provider._reflect_client = None
        first_client = _make_mock_client()
        first_client.areflect.side_effect = RuntimeError("Cannot connect to host 127.0.0.1:8888")
        second_client = _make_mock_client()
        clients = iter([first_client, second_client])
        provider._client = first_client
        monkeypatch.setattr(provider, "_get_client", lambda: next(clients))
        waits = []
        real_run_sync = hindsight_mod._run_sync
        monkeypatch.setattr(hindsight_mod, "_run_sync",
                            lambda coro, timeout=120: (waits.append(timeout), real_run_sync(coro, timeout))[1])

        result = json.loads(provider.handle_tool_call("hindsight_reflect", {"query": "q"}))
        assert result["result"] == "Synthesized answer"
        assert provider._client is second_client
        assert provider._reflect_client is None
        assert waits == [300, 300]


    def test_local_embedded_recall_reconnects_after_idle_shutdown(self, provider, monkeypatch):
        first_client = _make_mock_client()
        first_client.arecall.side_effect = RuntimeError("Cannot connect to host 127.0.0.1:8888")
        second_client = _make_mock_client()
        second_client.arecall.return_value = SimpleNamespace(
            results=[SimpleNamespace(text="Recovered memory")]
        )
        clients = iter([first_client, second_client])

        provider._mode = "local_embedded"
        provider._client = first_client
        monkeypatch.setattr(provider, "_get_client", lambda: next(clients))

        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "test"}
        ))

        assert result["result"] == "1. Recovered memory"
        assert provider._client is second_client
        first_client.arecall.assert_called_once()
        second_client.arecall.assert_called_once()


# ---------------------------------------------------------------------------
# Prefetch tests
# ---------------------------------------------------------------------------


class TestPrefetch:
    def test_prefetch_returns_empty_when_no_result(self, provider):
        assert provider.prefetch("test") == ""


    def test_recall_sync_defaults_off(self, provider):
        assert provider._recall_sync is False

    def test_recall_sync_recalls_current_query_synchronously(self, provider_with_config):
        # recall_sync=True: prefetch() must do a live recall against the
        # *current* query (not read a previously queued buffer). #5820
        p = provider_with_config(recall_sync=True)
        captured = {}

        def _capture_recall(**kwargs):
            captured["query"] = kwargs.get("query", "")
            return SimpleNamespace(results=[SimpleNamespace(text="fresh memory")])

        p._client.arecall = AsyncMock(side_effect=_capture_recall)

        # Nothing pre-buffered — proves the result comes from a live recall.
        assert p._prefetch_result == ""
        result = p.prefetch("fix tests")

        assert captured["query"] == "fix tests"       # current query, not ignored
        assert "fresh memory" in result
        p._client.arecall.assert_called_once()

    def test_recall_sync_skips_background_queue(self, provider_with_config):
        # With sync recall there's nothing to prime in the background.
        p = provider_with_config(recall_sync=True)
        p.queue_prefetch("anything")
        assert p._prefetch_thread is None

    def test_async_default_ignores_current_query_and_reads_buffer(self, provider):
        # Default (recall_sync off): prefetch returns the buffered result and
        # does NOT issue a live recall for the current query.
        provider._prefetch_result = "- buffered from previous turn"
        result = provider.prefetch("a totally different current query")
        assert "buffered from previous turn" in result
        provider._client.arecall.assert_not_called()

    def test_queue_prefetch_skipped_in_tools_mode(self, provider_with_config):
        p = provider_with_config(memory_mode="tools")
        p.queue_prefetch("test")
        # Should not start a thread
        assert p._prefetch_thread is None

    def test_prefetch_waits_for_pending_retain_before_recall(self, provider):
        """The background prefetch must wait for queued retains to drain so the
        next turn's recall observes the just-completed turn (no retain race)."""
        import threading

        order = []
        release = threading.Event()

        async def _slow_retain(*args, **kwargs):
            release.wait(timeout=5.0)
            order.append("retain")

        async def _recall(**kwargs):
            order.append("recall")
            return SimpleNamespace(results=[SimpleNamespace(text="m")])

        provider._client.aretain_batch = AsyncMock(side_effect=_slow_retain)
        provider._client.arecall = AsyncMock(side_effect=_recall)

        # Enqueue a slow retain, then immediately queue the next-turn prefetch.
        provider.sync_turn("hello", "world")
        provider.queue_prefetch("next turn query")

        # Let the prefetch thread start and reach the drain barrier.
        time.sleep(0.2)
        assert order == [], "recall ran before the pending retain drained"

        # Release the retain; the prefetch should now proceed AFTER it.
        release.set()
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)
        provider._retain_queue.join()
        assert order and order[0] == "retain"
        assert "recall" in order

    def test_prefetch_wait_for_retain_can_be_disabled(self, provider_with_config):
        p = provider_with_config(prefetch_waits_for_retain=False)
        p._client = _make_mock_client()
        assert p._prefetch_waits_for_retain is False


class TestPrefetchServerRetainVisibility:
    """PR #62871 review follow-up: draining the local writer queue is not a
    read-after-write signal for async retains. With ``retain_async=True`` the
    server accepts the write and returns an ``operation_id`` that stays
    ``pending`` until the write is durable/recall-visible. The background
    prefetch must gate on server-side operation completion, not just the local
    queue, before recalling.
    """

    @pytest.fixture(autouse=True)
    def _warm_sdk(self):
        pytest.importorskip("hindsight_client_api.exceptions")

    def _client_with_ops(self, statuses):
        """Mock client whose aretain_batch returns an async operation_id and
        whose operations.get_operation_status yields *statuses* in order
        (last value repeats)."""
        client = _make_mock_client()
        client.aretain_batch = AsyncMock(
            return_value=SimpleNamespace(operation_id="op-1", operation_ids=None)
        )
        seq = list(statuses)

        async def _status(**kwargs):
            value = seq.pop(0) if len(seq) > 1 else seq[0]
            return SimpleNamespace(status=value)

        client.operations = MagicMock()
        client.operations.get_operation_status = AsyncMock(side_effect=_status)
        return client

    def test_tracks_async_operation_id_from_retain(self, provider):
        provider._client.aretain_batch = AsyncMock(
            return_value=SimpleNamespace(operation_id="op-async-1", operation_ids=None)
        )
        provider.sync_turn("hello", "world")
        provider._retain_queue.join()
        assert "op-async-1" in provider._pending_retain_ops

    def test_tracks_multiple_operation_ids(self, provider):
        provider._client.aretain_batch = AsyncMock(
            return_value=SimpleNamespace(
                operation_id=None, operation_ids=["op-a", "op-b"]
            )
        )
        provider.sync_turn("hello", "world")
        provider._retain_queue.join()
        assert {"op-a", "op-b"} <= provider._pending_retain_ops

    def test_sync_retain_tracks_no_ops(self, provider_with_config):
        p = provider_with_config(retain_async=False)
        p._client = _make_mock_client()
        p._client.aretain_batch = AsyncMock(
            return_value=SimpleNamespace(operation_id="op-x", operation_ids=None)
        )
        p.sync_turn("hello", "world")
        p._retain_queue.join()
        # retain_async=False → no server-side op to wait on.
        assert p._pending_retain_ops == set()

    def test_prefetch_waits_for_server_completion_before_recall(self, provider):
        """Recall must not run until the tracked async op reports completed."""
        order = []

        async def _recall(**kwargs):
            order.append("recall")
            return SimpleNamespace(results=[SimpleNamespace(text="m")])

        provider._client = self._client_with_ops(["pending", "pending", "completed"])
        provider._client.arecall = AsyncMock(side_effect=_recall)

        provider.sync_turn("hello", "world")
        provider._retain_queue.join()
        assert "op-1" in provider._pending_retain_ops

        provider.queue_prefetch("next turn query")
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)

        # Recall ran, the op was polled to completion, and the pending set
        # was cleared (so a later prefetch won't re-poll it).
        assert order == ["recall"]
        assert provider._client.operations.get_operation_status.await_count >= 3
        assert provider._pending_retain_ops == set()

    def test_prefetch_proceeds_after_server_wait_timeout(self, provider_with_config):
        """A wedged/never-completing async op must not hang prefetch forever;
        it recalls anyway once the drain budget is exhausted."""
        p = provider_with_config(prefetch_retain_drain_timeout=0.3)
        order = []

        async def _recall(**kwargs):
            order.append("recall")
            return SimpleNamespace(results=[SimpleNamespace(text="m")])

        p._client = self._client_with_ops(["pending"])  # never completes
        p._client.arecall = AsyncMock(side_effect=_recall)

        p.sync_turn("hello", "world")
        p._retain_queue.join()

        start = time.monotonic()
        p.queue_prefetch("next turn query")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)
        elapsed = time.monotonic() - start

        assert order == ["recall"], "prefetch should recall after the timeout"
        assert elapsed < 3.0, "prefetch must not block well past the drain budget"

    def test_timed_out_ops_are_dropped_not_repolled(self, provider_with_config):
        """Ops unresolved at deadline must be EVICTED so a permanently failing
        status endpoint can't make every later prefetch re-burn the full
        timeout on a growing pending set (unbounded session-wide degradation
        + reply-path join penalty)."""
        p = provider_with_config(prefetch_retain_drain_timeout=0.3)
        p._client = self._client_with_ops(["pending"])  # never completes
        p._client.arecall = AsyncMock(
            return_value=SimpleNamespace(results=[SimpleNamespace(text="m")])
        )

        p.sync_turn("hello", "world")
        p._retain_queue.join()
        assert p._pending_retain_ops, "op should be tracked before the wait"

        # First prefetch burns the budget and must DROP the wedged op.
        p.queue_prefetch("q1")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)
        assert p._pending_retain_ops == set(), (
            "unresolved ops must be evicted at deadline, not retained"
        )

        # A later prefetch with nothing pending must be near-instant.
        start = time.monotonic()
        p.queue_prefetch("q2")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)
        assert time.monotonic() - start < 0.25, (
            "second prefetch re-polled dropped ops — eviction regressed"
        )

    def test_operation_notfound_treated_as_complete(self, provider):
        """A NotFound (completed+evicted) op is treated as done, not pending."""
        exceptions = pytest.importorskip(
            "hindsight_client_api.exceptions",
            reason="Hindsight SDK is not installed",
        )
        NotFoundException = exceptions.NotFoundException

        client = _make_mock_client()
        client.operations = MagicMock()
        client.operations.get_operation_status = AsyncMock(
            side_effect=NotFoundException(status=404, reason="gone")
        )
        provider._client = client

        assert provider._is_retain_op_complete("bank", "op-gone") is True

    def test_transient_status_error_keeps_waiting(self, provider):
        """A transient status-check error means 'unknown', so keep waiting."""
        client = _make_mock_client()
        client.operations = MagicMock()
        client.operations.get_operation_status = AsyncMock(
            side_effect=RuntimeError("temporary blip")
        )
        provider._client = client

        assert provider._is_retain_op_complete("bank", "op-1") is False


# ---------------------------------------------------------------------------
# recall_status (deterministic recall indicator) tests
# ---------------------------------------------------------------------------


class TestRecallStatus:
    def test_none_before_any_prefetch(self, provider):
        # Nothing recalled yet → no indicator.
        assert provider.recall_status() is None

    def test_reports_count_after_recall(self, provider):
        # Mock client returns 2 memories; prefetch consumes the block.
        provider.queue_prefetch("test")
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)
        provider.prefetch("test")

        status = provider.recall_status()
        assert status is not None
        assert status.provider_label == "Hindsight"
        assert status.count == 2

    def test_reports_count_in_recall_sync_mode(self, provider_with_config):
        # recall_sync path does a live recall inside prefetch() (no background
        # prime) — the indicator must still report the count for that turn.
        p = provider_with_config(recall_sync=True)
        assert p.prefetch("test")  # live recall returns the 2 mock memories
        status = p.recall_status()
        assert status is not None
        assert status.count == 2

    def test_none_when_recall_returned_nothing(self, provider):
        provider._client.arecall = AsyncMock(
            return_value=SimpleNamespace(results=[])
        )
        provider.queue_prefetch("test")
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)
        assert provider.prefetch("test") == ""
        assert provider.recall_status() is None

    def test_stale_count_cleared_on_empty_turn(self, provider):
        # First turn recalls 2 memories.
        provider.queue_prefetch("test")
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)
        provider.prefetch("test")
        assert provider.recall_status().count == 2

        # Next turn recalls nothing — the prior count must not linger.
        provider._client.arecall = AsyncMock(
            return_value=SimpleNamespace(results=[])
        )
        provider.queue_prefetch("test2")
        if provider._prefetch_thread:
            provider._prefetch_thread.join(timeout=5.0)
        provider.prefetch("test2")
        assert provider.recall_status() is None

    def test_suppressed_when_indicator_off(self, provider_with_config):
        p = provider_with_config(recall_indicator=False)
        p.queue_prefetch("test")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)
        p.prefetch("test")
        # Memory was injected, but the indicator is turned off.
        assert p._last_recall_returned is True
        assert p.recall_status() is None

    def test_reflect_mode_reports_generic_count(self, provider_with_config):
        p = provider_with_config(recall_prefetch_method="reflect")
        p.queue_prefetch("test")
        if p._prefetch_thread:
            p._prefetch_thread.join(timeout=5.0)
        p.prefetch("test")
        status = p.recall_status()
        assert status is not None
        # Reflect synthesizes across memories → no discrete count (0).
        assert status.count == 0


# ---------------------------------------------------------------------------
# Kanban-worker auto-recall: card query + tenant tags (Retrieval·W2)
# ---------------------------------------------------------------------------


@pytest.fixture()
def kanban_card(tmp_path, monkeypatch):
    """A real card on an isolated board; returns a factory ``(title, body, tenant) -> id``
    that also points this process at it the way the dispatcher does (HERMES_KANBAN_TASK)."""
    home = tmp_path / "kanban-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_TENANT"):
        monkeypatch.delenv(name, raising=False)
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()

    def _make(title, body=None, tenant=None, *, set_tenant_env=True):
        with connect_closing() as conn:
            tid = kb.create_task(conn, title=title, body=body, tenant=tenant, assignee="w")
        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        if tenant and set_tenant_env:
            monkeypatch.setenv("HERMES_TENANT", tenant)
        return tid
    return _make


_DISPATCH_MESSAGE = "work kanban task t_0000"


class TestKanbanRecall:
    def test_defaults_keep_the_turn_text_and_recall_tags(self, provider_with_config, kanban_card):
        kanban_card("Rotate brake pads", "Order pads for the Octavia.", tenant="garage")
        p = provider_with_config(recall_tags="x")
        kwargs = _auto_recall_kwargs(p, _DISPATCH_MESSAGE)
        assert kwargs["query"] == _DISPATCH_MESSAGE
        assert kwargs["tags"] == "x"

    def test_card_query_replaces_dispatch_message(self, provider_with_config, kanban_card):
        body = "Order pads for the Octavia. " * 40  # > 600 chars
        kanban_card("Rotate brake pads", body)
        p = provider_with_config(recall_kanban_card_query=True, recall_max_input_chars=5000)
        query = _auto_recall_kwargs(p, _DISPATCH_MESSAGE)["query"]
        assert query.startswith("Rotate brake pads\n\nOrder pads for the Octavia.")
        assert len(query) <= len("Rotate brake pads\n\n") + p._recall_kanban_body_chars
        assert _DISPATCH_MESSAGE not in query

    @pytest.mark.parametrize("chars", [0, 600])
    def test_body_chars_bounds_the_body_share(self, provider_with_config, kanban_card, chars):
        kanban_card("Rotate brake pads", "x" * 1000)
        p = provider_with_config(recall_kanban_card_query=True, recall_kanban_body_chars=chars,
                                 recall_max_input_chars=5000)
        query = _auto_recall_kwargs(p, _DISPATCH_MESSAGE)["query"]
        assert query.count("x") == chars
        assert query.startswith("Rotate brake pads")

    def test_card_query_reaches_recall_sync_and_is_still_truncated(self, provider_with_config, kanban_card):
        kanban_card("Rotate brake pads", "Order pads " * 100)
        p = provider_with_config(recall_kanban_card_query=True, recall_sync=True, recall_max_input_chars=50)
        p.prefetch(_DISPATCH_MESSAGE)
        query = p._client.arecall.await_args.kwargs["query"]
        assert query.startswith("Rotate brake pads") and len(query) == 50

    def test_tenant_tags_replace_recall_tags_for_auto_recall_only(self, provider_with_config, kanban_card):
        kanban_card("Rotate brake pads", tenant="garage")
        p = provider_with_config(recall_tags="x", recall_kanban_tags="project:{tenant},scope:personal")
        kwargs = _auto_recall_kwargs(p, _DISPATCH_MESSAGE)
        assert kwargs["tags"] == ["project:garage", "scope:personal"]
        assert kwargs["tags_match"] == "any"
        # The explicit tool is a deliberate search: the configured recall_tags still govern it.
        p.handle_tool_call("hindsight_recall", {"query": "q"})
        assert p._client.arecall.await_args.kwargs["tags"] == "x"

    def test_tenant_read_from_card_when_env_absent(self, provider_with_config, kanban_card):
        kanban_card("Rotate brake pads", tenant="garage", set_tenant_env=False)
        p = provider_with_config(recall_kanban_tags=["project:{tenant}"], recall_kanban_tags_match="any_strict")
        kwargs = _auto_recall_kwargs(p, _DISPATCH_MESSAGE)
        assert kwargs["tags"] == ["project:garage"]
        assert kwargs["tags_match"] == "any_strict"

    def test_untenanted_card_drops_tenant_templates(self, provider_with_config, kanban_card):
        kanban_card("Rotate brake pads")
        p = provider_with_config(recall_kanban_tags="project:{tenant}")
        assert "tags" not in _auto_recall_kwargs(p, _DISPATCH_MESSAGE)

    def test_non_worker_process_is_unaffected(self, provider_with_config, monkeypatch):
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        p = provider_with_config(recall_kanban_card_query=True, recall_kanban_tags="project:{tenant},scope:personal")
        kwargs = _auto_recall_kwargs(p, "brake pads")
        assert kwargs["query"] == "brake pads"
        assert "tags" not in kwargs

    def test_unreadable_card_falls_back_to_turn_text(self, provider_with_config, kanban_card, monkeypatch):
        kanban_card("Rotate brake pads")
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_missing")
        p = provider_with_config(recall_kanban_card_query=True)
        assert _auto_recall_kwargs(p, _DISPATCH_MESSAGE)["query"] == _DISPATCH_MESSAGE

    def test_card_is_read_once_per_process(self, provider_with_config, kanban_card, monkeypatch):
        kanban_card("Rotate brake pads")
        p = provider_with_config(recall_kanban_card_query=True, recall_sync=True)
        from hermes_cli import kanban_db as kb

        calls = []
        real = kb.get_task
        monkeypatch.setattr(kb, "get_task", lambda conn, tid: calls.append(tid) or real(conn, tid))
        p.prefetch("turn one")
        p.prefetch("turn two")
        assert len(calls) == 1
        assert p._client.arecall.await_args.kwargs["query"].startswith("Rotate brake pads")

    def test_schema_lists_kanban_keys_with_todays_defaults(self, provider):
        fields = {f["key"]: f for f in provider.get_config_schema()}
        assert fields["recall_kanban_card_query"]["default"] is False
        assert fields["recall_kanban_body_chars"]["default"] == provider._recall_kanban_body_chars
        assert fields["recall_kanban_tags"]["default"] == ""
        assert fields["recall_kanban_tags_match"]["default"] == "any"


# ---------------------------------------------------------------------------
# Auto-recall relevance floor / prefer_observations
# ---------------------------------------------------------------------------


def _auto_recall_kwargs(p, query="replace the brake pads on my car"):
    """Run one background auto-recall and return the kwargs the client saw."""
    p.queue_prefetch(query)
    if p._prefetch_thread:
        p._prefetch_thread.join(timeout=5.0)
    p.prefetch(query)
    return p._client.arecall.await_args.kwargs


class TestToolTagFilter:
    """Per-call tags/tags_match/types on hindsight_recall and hindsight_reflect."""

    def test_schemas_expose_optional_filter_params(self):
        from plugins.memory.hindsight import RECALL_SCHEMA, REFLECT_SCHEMA
        for schema, extra in ((RECALL_SCHEMA, {"types"}), (REFLECT_SCHEMA, set())):
            props = schema["parameters"]["properties"]
            assert {"tags", "tags_match"} | extra <= set(props)
            assert schema["parameters"]["required"] == ["query"]
            # The pooled-observation pitfall is spelled out where the model reads it.
            assert "scope:personal" in props["tags"]["description"]

    def test_recall_tags_and_types_reach_client(self, provider_with_config):
        p = provider_with_config(recall_tags="default:tag", recall_types="observation")
        p.handle_tool_call("hindsight_recall", {
            "query": "q", "tags": ["project:x", "scope:personal"], "tags_match": "any_strict",
            "types": ["world", "observation"]})
        kw = p._client.arecall.await_args.kwargs
        assert kw["tags"] == ["project:x", "scope:personal"]
        assert kw["tags_match"] == "any_strict"
        assert kw["types"] == ["world", "observation"]

    def test_recall_tags_match_defaults_to_any(self, provider):
        provider.handle_tool_call("hindsight_recall", {"query": "q", "tags": ["project:x"]})
        assert provider._client.arecall.await_args.kwargs["tags_match"] == "any"

    def test_recall_without_tags_keeps_configured_request(self, provider_with_config):
        p = provider_with_config(recall_tags="default:tag", recall_tags_match="all")
        p.handle_tool_call("hindsight_recall", {"query": "q"})
        baseline = dict(p._client.arecall.await_args.kwargs)
        p.handle_tool_call("hindsight_recall", {"query": "q", "tags": [], "types": None})
        assert p._client.arecall.await_args.kwargs == baseline
        assert baseline["tags"] == p._recall_tags and baseline["tags_match"] == "all"

    def test_reflect_tags_reach_client(self, provider):
        provider.handle_tool_call("hindsight_reflect", {
            "query": "q", "tags": ["project:work", "scope:personal"], "tags_match": "all"})
        kw = provider._client.areflect.await_args.kwargs
        assert kw["tags"] == ["project:work", "scope:personal"] and kw["tags_match"] == "all"

    def test_reflect_without_tags_sends_no_filter(self, provider):
        provider.handle_tool_call("hindsight_reflect", {"query": "q"})
        kw = provider._client.areflect.await_args.kwargs
        assert "tags" not in kw and "tags_match" not in kw

    @pytest.mark.parametrize("tool", ["hindsight_recall", "hindsight_reflect"])
    def test_invalid_tags_match_is_rejected_clearly(self, provider, tool):
        result = json.loads(provider.handle_tool_call(
            tool, {"query": "q", "tags": ["project:x"], "tags_match": "some"}))
        assert "error" in result and "tags_match" in result["error"] and "any_strict" in result["error"]
        method = provider._client.arecall if tool == "hindsight_recall" else provider._client.areflect
        method.assert_not_called()

    def test_invalid_type_is_rejected_clearly(self, provider):
        result = json.loads(provider.handle_tool_call(
            "hindsight_recall", {"query": "q", "types": ["mental_model"]}))
        assert "error" in result and "types" in result["error"]
        provider._client.arecall.assert_not_called()


_SCOPES = [["scope:personal"]]
_SCOPE_GROUP = {"tags": ["scope:personal"], "match": "exact"}


def _bank_config(*slugs):
    return {"bank_id": "test-bank", "overrides": {}, "config": {"entity_labels": [
        {"key": "topic", "values": [{"value": "x"}]},
        {"key": "project", "values": [{"value": s, "description": ""} for s in slugs]}]}}


def _tool_result(p, tool, args):
    return json.loads(p.handle_tool_call(tool, {"query": "q", **args}))


class TestToolProjectFilterHygiene:
    """Project filters keep observations visible without leaking other projects; renamed
    slugs are aliased; unknown slugs earn a note. Tool-call path only."""

    def test_project_filter_admits_observation_scope_as_separate_group(self, provider_with_config):
        p = provider_with_config(observation_scopes=_SCOPES)
        out = _tool_result(p, "hindsight_recall", {"tags": ["project:x"], "tags_match": "any_strict"})
        kw = p._client.arecall.await_args.kwargs
        # (project filter) OR (exactly the observation scope): never a flat OR with scope:personal,
        # which every personal fact of every project carries.
        assert kw["tag_groups"] == [{"or": [{"tags": ["project:x"], "match": "any_strict"}, _SCOPE_GROUP]}]
        assert "tags" not in kw and "tags_match" not in kw
        assert out["result"].splitlines()[0].startswith("(tags used: ")
        assert out["result"].splitlines()[1:] == ["1. Memory 1", "2. Memory 2"]

    def test_scope_tag_given_by_the_model_moves_to_its_own_group(self, provider_with_config):
        p = provider_with_config(observation_scopes=_SCOPES)
        _tool_result(p, "hindsight_recall", {"tags": ["project:x", "scope:personal"], "tags_match": "any"})
        groups = p._client.arecall.await_args.kwargs["tag_groups"][0]["or"]
        assert groups == [{"tags": ["project:x"], "match": "any"}, _SCOPE_GROUP]

    @pytest.mark.parametrize("args, scopes", [
        ({"tags": ["project:x"], "tags_match": "all"}, _SCOPES),
        ({"tags": ["project:x"], "tags_match": "exact"}, _SCOPES),
        ({"tags": ["topic:x"], "tags_match": "any_strict"}, _SCOPES),
        ({"tags": ["project:x"], "tags_match": "any_strict"}, None),
        ({"tags": ["project:x"], "tags_match": "any_strict"}, "combined"),
    ])
    def test_filter_unchanged_outside_the_rewrite_case(self, provider_with_config, args, scopes):
        p = provider_with_config(**({"observation_scopes": scopes} if scopes else {}))
        out = _tool_result(p, "hindsight_recall", args)
        kw = p._client.arecall.await_args.kwargs
        assert kw["tags"] == args["tags"] and kw["tags_match"] == args["tags_match"]
        assert "tag_groups" not in kw
        assert out["result"] == "1. Memory 1\n2. Memory 2"

    def test_reflect_gets_the_same_filter_and_clean_text(self, provider_with_config):
        p = provider_with_config(observation_scopes=_SCOPES)
        out = _tool_result(p, "hindsight_reflect", {"tags": ["project:x"]})
        kw = p._client.areflect.await_args.kwargs
        assert kw["tag_groups"] == [{"or": [{"tags": ["project:x"], "match": "any"}, _SCOPE_GROUP]}]
        assert "(tags used" not in out["result"]

    def test_tag_groups_override_replaces_configured_recall_tags(self, provider_with_config):
        p = provider_with_config(observation_scopes=_SCOPES, recall_tags="default:tag")
        _tool_result(p, "hindsight_recall", {"tags": ["project:x"]})
        kw = p._client.arecall.await_args.kwargs
        assert "tags" not in kw and "tag_groups" in kw

    def test_empty_recall_still_says_no_memories(self, provider_with_config):
        p = provider_with_config(observation_scopes=_SCOPES)
        p._client.arecall.return_value = SimpleNamespace(results=[])
        lines = _tool_result(p, "hindsight_recall", {"tags": ["project:x"]})["result"].splitlines()
        assert lines[0].startswith("(tags used: ") and lines[-1] == "No relevant memories found."

    def test_project_alias_rewrites(self, provider_with_config):
        p = provider_with_config(recall_project_aliases={"aperture-robotics": "movis"})
        out = _tool_result(p, "hindsight_recall", {"tags": ["project:aperture-robotics", "project:movis"],
                                                   "tags_match": "any_strict"})
        assert p._client.arecall.await_args.kwargs["tags"] == ["project:movis"]
        assert '(tags used: ["project:movis"])' in out["result"]

    def test_project_alias_accepts_json_string(self, provider_with_config):
        p = provider_with_config(recall_project_aliases='{"project:old": "project:new"}')
        _tool_result(p, "hindsight_recall", {"tags": ["project:old"], "tags_match": "all"})
        assert p._client.arecall.await_args.kwargs["tags"] == ["project:new"]

    def test_alias_applies_before_slug_check(self, provider_with_config):
        p = provider_with_config(recall_project_aliases={"aperture-robotics": "movis"})
        p._client.aget_bank_config = AsyncMock(return_value=_bank_config("movis", "car"))
        out = _tool_result(p, "hindsight_recall", {"tags": ["project:aperture-robotics"]})
        assert "not a project label" not in out["result"]
        assert p._client.arecall.await_args.kwargs["tags"] == ["project:movis"]

    def test_unknown_project_slug_gets_a_note_and_still_runs(self, provider_with_config):
        p = provider_with_config()
        p._client.aget_bank_config = AsyncMock(return_value=_bank_config("movis", "car"))
        out = _tool_result(p, "hindsight_recall", {"tags": ["project:moviz"]})
        assert "error" not in out
        assert "project:moviz is not a project label" in out["result"] and "movis" in out["result"]
        p._client.arecall.assert_awaited_once()
        # Second tagged call within the TTL does not refetch the bank config.
        _tool_result(p, "hindsight_recall", {"tags": ["project:car"]})
        p._client.aget_bank_config.assert_awaited_once()

    def test_bank_config_failure_fails_open_and_is_cached(self, provider_with_config):
        p = provider_with_config()
        p._client.aget_bank_config = AsyncMock(side_effect=RuntimeError("down"))
        for _ in range(2):
            out = _tool_result(p, "hindsight_recall", {"tags": ["project:anything"]})
            assert out["result"] == "1. Memory 1\n2. Memory 2"
        p._client.aget_bank_config.assert_awaited_once()

    def test_untagged_call_never_fetches_bank_config(self, provider_with_config):
        p = provider_with_config()
        p._client.aget_bank_config = AsyncMock(return_value=_bank_config("movis"))
        _tool_result(p, "hindsight_recall", {})
        _tool_result(p, "hindsight_reflect", {})
        p._client.aget_bank_config.assert_not_called()

    def test_schema_lists_recall_project_aliases(self, provider):
        assert "recall_project_aliases" in {f["key"] for f in provider.get_config_schema()}


class TestRecallRelevanceFloor:
    def test_defaults_send_neither_kwarg(self, provider):
        # Default config keeps today's request shape exactly.
        assert provider._recall_min_reranker is None
        assert provider._recall_prefer_observations is False
        kwargs = _auto_recall_kwargs(provider)
        assert "min_scores" not in kwargs
        assert "prefer_observations" not in kwargs
        provider.handle_tool_call("hindsight_recall", {"query": "q"})
        assert "min_scores" not in provider._client.arecall.await_args.kwargs

    def test_floor_reaches_auto_recall_as_reranker_min_score(self, provider_with_config):
        p = provider_with_config(recall_min_reranker=0.1)
        assert _auto_recall_kwargs(p)["min_scores"] == {"reranker": 0.1}

    def test_floor_reaches_recall_sync_path(self, provider_with_config):
        p = provider_with_config(recall_min_reranker="0.2", recall_sync=True)
        p.prefetch("pizza dough")
        assert p._client.arecall.await_args.kwargs["min_scores"] == {"reranker": 0.2}

    def test_floor_does_not_filter_explicit_tool_recall(self, provider_with_config):
        # The model asked for this search; it judges relevance itself.
        p = provider_with_config(recall_min_reranker=0.1)
        p.handle_tool_call("hindsight_recall", {"query": "brake pads"})
        assert "min_scores" not in p._client.arecall.await_args.kwargs

    def test_floor_abstention_injects_nothing(self, provider_with_config):
        # Server returns nothing above the floor -> no block, no indicator.
        p = provider_with_config(recall_min_reranker=0.1, recall_sync=True)
        p._client.arecall = AsyncMock(return_value=SimpleNamespace(results=[]))
        assert p.prefetch("replace the brake pads on my car") == ""
        assert p.recall_status() is None

    @pytest.mark.parametrize("value", ["", None, "abc", -0.1, 1.5, True])
    def test_invalid_or_blank_floor_means_no_floor(self, provider_with_config, value):
        p = provider_with_config(recall_min_reranker=value)
        assert p._recall_min_reranker is None
        assert "min_scores" not in _auto_recall_kwargs(p)

    def test_zero_floor_is_a_real_floor(self, provider_with_config):
        # 0 is a valid (if permissive) floor, distinct from unset.
        p = provider_with_config(recall_min_reranker=0)
        assert _auto_recall_kwargs(p)["min_scores"] == {"reranker": 0.0}

    @pytest.mark.parametrize("value", [True, "true", "1"])
    def test_prefer_observations_reaches_auto_and_tool_recall(self, provider_with_config, value):
        p = provider_with_config(recall_prefer_observations=value,
                                 recall_types=["observation", "world", "experience"])
        assert _auto_recall_kwargs(p)["prefer_observations"] is True
        p.handle_tool_call("hindsight_recall", {"query": "q"})
        assert p._client.arecall.await_args.kwargs["prefer_observations"] is True

    def test_schema_lists_new_keys_with_todays_defaults(self, provider):
        fields = {f["key"]: f for f in provider.get_config_schema()}
        assert fields["recall_min_reranker"]["default"] == ""
        assert fields["recall_prefer_observations"]["default"] is False

    # Relative floor (t_4107c22b): keep items >= ratio x the turn's best reranker score.
    @staticmethod
    def _scored(*scores):
        return SimpleNamespace(results=[
            SimpleNamespace(text=f"m{i}", scores=None if s is None else SimpleNamespace(reranker=s))
            for i, s in enumerate(scores)])

    def test_relative_floor_keeps_items_near_top(self, provider_with_config):
        p = provider_with_config(recall_min_relative_reranker=0.2, recall_sync=True)
        p._client.arecall = AsyncMock(return_value=self._scored(0.9, 0.3, 0.1, 0.05))
        block = p.prefetch("replace the brake pads on my car")
        assert "m0" in block and "m1" in block and block.index("m0") < block.index("m1")
        assert "m2" not in block and "m3" not in block

    def test_relative_floor_skips_tool_recall(self, provider_with_config):
        p = provider_with_config(recall_min_relative_reranker=0.2)
        p._client.arecall = AsyncMock(return_value=self._scored(0.9, 0.3, 0.1, 0.05))
        out = json.loads(p.handle_tool_call("hindsight_recall", {"query": "brake pads"}))["result"]
        assert all(f"m{i}" in out for i in range(4))

    def test_relative_floor_fail_open_without_scores(self, provider_with_config):
        p = provider_with_config(recall_min_relative_reranker=0.2)
        # Unscored results are kept; dict-shaped scores filter like RecallScores objects.
        p._client.arecall = AsyncMock(return_value=SimpleNamespace(results=[
            SimpleNamespace(text="a", scores={"reranker": 0.9}),
            SimpleNamespace(text="b", scores=None),
            SimpleNamespace(text="c", scores={"reranker": 0.1}),
            SimpleNamespace(text="d"),
        ]))
        assert [r.text for r in p._recall("q", auto=True)] == ["a", "b", "d"]
        # No result has a score -> everything kept.
        p._client.arecall = AsyncMock(return_value=self._scored(None, None))
        assert [r.text for r in p._recall("q", auto=True)] == ["m0", "m1"]

    @pytest.mark.parametrize("scores", [(0.0, 0.0), (-0.2, -0.5), (0.0, None)])
    def test_relative_floor_fail_open_when_top_not_positive(self, provider_with_config, scores):
        p = provider_with_config(recall_min_relative_reranker=0.2)
        p._client.arecall = AsyncMock(return_value=self._scored(*scores))
        assert [r.text for r in p._recall("q", auto=True)] == [f"m{i}" for i in range(len(scores))]

    @pytest.mark.parametrize("value", [None, "", "abc", 1.5])
    def test_relative_floor_unset_or_invalid_is_off(self, provider_with_config, value):
        cfg = {} if value is None else {"recall_min_relative_reranker": value}
        p = provider_with_config(**cfg)
        assert p._recall_min_relative_reranker is None
        resp = self._scored(0.9, 0.3, 0.1, 0.05)
        p._client.arecall = AsyncMock(return_value=resp)
        assert p._recall("q", auto=True) == resp.results

    def test_schema_lists_relative_floor(self, provider):
        fields = {f["key"]: f for f in provider.get_config_schema()}
        assert fields["recall_min_relative_reranker"]["default"] == ""

    @pytest.mark.asyncio
    async def test_pinned_client_serializes_floor_and_prefer_observations(self, provider_with_config):
        hindsight_client = pytest.importorskip(
            "hindsight_client", reason="pinned hindsight-client SDK not installed"
        )
        p = provider_with_config(recall_min_reranker=0.1, recall_prefer_observations=True,
                                 recall_types=["observation", "world"])
        # Capture the kwargs _recall builds, then feed them to the real SDK.
        p._client.arecall = AsyncMock(return_value=SimpleNamespace(results=[]))
        p._recall("brake pads", auto=True)
        kwargs = dict(p._client.arecall.await_args.kwargs)
        bank_id = kwargs.pop("bank_id")

        client = hindsight_client.Hindsight(base_url="http://localhost:9999", api_key="test-key")
        client._memory_api.recall_memories = AsyncMock(return_value=SimpleNamespace(results=[]))
        try:
            await client.arecall(bank_id=bank_id, **kwargs)
            body = client._memory_api.recall_memories.await_args.args[1].to_dict()
            assert body["min_scores"]["reranker"] == 0.1
            # Unset floors serialize as null, which the server treats as "no floor".
            assert not any(v for k, v in body["min_scores"].items() if k != "reranker")
            assert body["prefer_observations"] is True
        finally:
            await client.aclose()


# ---------------------------------------------------------------------------
# sync_turn tests
# ---------------------------------------------------------------------------


class TestSyncTurn:
    def test_sync_turn_retains_metadata_rich_turn(self, provider_with_config, monkeypatch):
        event_time = datetime(2026, 8, 10, 11, 9, tzinfo=ZoneInfo("Asia/Shanghai"))
        monkeypatch.setattr("plugins.memory.hindsight._hermes_now", lambda: event_time)
        p = provider_with_config(
            retain_tags=["conv", "session1"],
            retain_source="hermes",
            retain_user_prefix="User (fakeusername)",
            retain_assistant_prefix="Assistant (fakeassistantname)",
        )
        p.initialize(
            session_id="session-1",
            platform="discord",
            user_id="fakeusername-123",
            user_name="fakeusername",
            chat_id="1485316232612941897",
            chat_name="fakeassistantname-forums",
            chat_type="thread",
            thread_id="1491249007475949698",
            agent_identity="fakeassistantname",
        )
        p._client = _make_mock_client()

        p.sync_turn("hello", "hi there")
        p._retain_queue.join()

        p._client.aretain_batch.assert_called_once()
        call_kwargs = p._client.aretain_batch.call_args.kwargs
        assert call_kwargs["bank_id"] == "test-bank"
        assert call_kwargs["document_id"].startswith("session-1-")
        assert call_kwargs["retain_async"] is True
        assert len(call_kwargs["items"]) == 1
        item = call_kwargs["items"][0]
        assert item["context"] == "conversation between Hermes Agent and the User"
        assert item["tags"] == ["conv", "session1", "session:session-1"]
        content = json.loads(item["content"])
        assert len(content) == 1
        assert content[0][0]["role"] == "user"
        assert content[0][0]["content"] == "User (fakeusername): hello"
        assert content[0][1]["role"] == "assistant"
        assert content[0][1]["content"] == "Assistant (fakeassistantname): hi there"
        assert item["metadata"]["source"] == "hermes"
        assert item["metadata"]["session_id"] == "session-1"
        assert item["metadata"]["platform"] == "discord"
        assert item["metadata"]["user_id"] == "fakeusername-123"
        assert item["metadata"]["user_name"] == "fakeusername"
        assert item["metadata"]["chat_id"] == "1485316232612941897"
        assert item["metadata"]["chat_name"] == "fakeassistantname-forums"
        assert item["metadata"]["chat_type"] == "thread"
        assert item["metadata"]["thread_id"] == "1491249007475949698"
        assert item["metadata"]["agent_identity"] == "fakeassistantname"
        assert item["metadata"]["turn_index"] == "1"
        assert item["metadata"]["message_count"] == "2"
        assert content[0][0]["timestamp"] == event_time.isoformat(timespec="seconds")
        assert content[0][1]["timestamp"] == event_time.isoformat(timespec="seconds")
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", item["metadata"]["retained_at"])
        assert item["timestamp"] == event_time.isoformat(timespec="seconds")

    def test_retain_timestamp_normalizes_a_naive_clock(self, provider, monkeypatch):
        event_time = datetime(2026, 8, 10, 11, 9)
        monkeypatch.setattr("plugins.memory.hindsight._hermes_now", lambda: event_time)

        timestamp = provider._build_retain_kwargs("hello")["timestamp"]
        parsed = datetime.fromisoformat(timestamp)

        assert parsed.tzinfo is not None
        assert parsed.utcoffset() is not None

    @pytest.mark.asyncio
    async def test_retain_timestamp_is_serialized_by_pinned_client(self, provider):
        hindsight_client = pytest.importorskip(
            "hindsight_client", reason="pinned hindsight-client SDK not installed"
        )
        Hindsight = hindsight_client.Hindsight

        item = provider._build_retain_kwargs("hello")
        item.pop("bank_id", None)
        item.pop("retain_async", None)

        client = Hindsight(base_url="http://localhost:9999", api_key="test-key")
        client._memory_api.retain_memories = AsyncMock(return_value=SimpleNamespace(ok=True))
        try:
            await client.aretain_batch(bank_id="test-bank", items=[item])
            call = client._memory_api.retain_memories.await_args
            assert call is not None
            request = call.args[1]
            assert request.to_dict()["items"][0]["timestamp"] == item["timestamp"]
        finally:
            await client.aclose()


    def test_resume_creates_new_document(self, tmp_path, monkeypatch):
        """Resuming a session (re-initializing) gets a new document_id
        so previously stored content is not overwritten."""
        config = {"mode": "cloud", "apiKey": "k", "api_url": "http://x", "bank_id": "b"}
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p1 = HindsightMemoryProvider()
        p1.initialize(session_id="resumed-session", hermes_home=str(tmp_path), platform="cli")

        # Sleep just enough that the microsecond timestamp differs
        import time
        time.sleep(0.001)

        p2 = HindsightMemoryProvider()
        p2.initialize(session_id="resumed-session", hermes_home=str(tmp_path), platform="cli")

        # Same session, but each process gets its own document_id
        assert p1._document_id != p2._document_id
        assert p1._document_id.startswith("resumed-session-")
        assert p2._document_id.startswith("resumed-session-")


# ---------------------------------------------------------------------------
# Auto-retain writer controls
# ---------------------------------------------------------------------------


def _write_config(tmp_path, monkeypatch, **overrides):
    config = {"mode": "cloud", "apiKey": "k", "api_url": "http://localhost:9999", "bank_id": "test-bank",
              "retain_async": False, **overrides}
    config_path = tmp_path / "hindsight" / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)


def _init_provider(tmp_path, *, agent_context=None, **kwargs):
    """A provider initialized the way agent_init hands kwargs over (agent_context optional)."""
    p = HindsightMemoryProvider()
    init_kwargs = {"session_id": "sess-1", "hermes_home": str(tmp_path), "platform": "cli", **kwargs}
    if agent_context is not None:
        init_kwargs["agent_context"] = agent_context
    p.initialize(**init_kwargs)
    p._client = _make_mock_client()
    return p


def _retained_items(p) -> list:
    p._retain_queue.join()
    return [item for call in p._client.aretain_batch.call_args_list for item in call.kwargs["items"]]


def _retained_user_texts(p) -> list:
    """User messages (prefix included) of the session as last retained: this mock server has no
    append support, so each retain resends the whole session and the last item is the document."""
    return [msg["content"] for turn in json.loads(_retained_items(p)[-1]["content"])
            for msg in turn if msg["role"] == "user"]


# Shaped like session 20261001_010410_96d63b3c: a reply to a cron brief (not in this session),
# later a reply quoting one of this session's own assistant messages (rendered, no markdown).
_CRON_BRIEF = (
    "Cronjob Response: kanban-orchestrator\n(job_id: 580e25b75ad8)\n-------------\n\n"
    "2 decisions needed · 1 stray card closed · 2 finished cards checked\n"
    "1. Fork·land (t_bc22f8eb): before t_8c9f428d can merge, your desktop session must commit "
    "its uncommitted tier-routing + reviewer-routing code. Go? Rec: yes.\n"
    "2. Job leads (t_53798475): apply to Blackwall ML (contract). Rec: no.\n"
    "Reply e.g. '1 yes, 2 yes yes no'."
)
_ASSISTANT_PLAN = (
    "Both **greenhouse** workers are running again with your answers.\n\n"
    "1. Mask intake (`t_e71d6279`): since the hole is low on a wall, the airflow plan flips:\n"
    "   - Exhaust fan goes high on the opposite wall, intake stays passive.\n"
    "   - Negative pressure keeps spores from leaking into the hallway.\n"
    "2. Harness (t_5c1d0a2e): Phase 2 wiring uses the 12V rail and a relay board, see "
    "[the plan](https://example.com/plan)."
)


def _state_db_with_assistant(home, session_id: str, content: str, *, timestamp=None) -> None:
    """Persist an assistant row in a real SessionDB, including the trigram FTS index."""
    from hermes_state import SessionDB
    db = SessionDB(db_path=Path(home) / "state.db")
    try:
        db.create_session(session_id, "telegram")
        db.append_message(session_id, "assistant", content, timestamp=timestamp)
    finally:
        db.close()


class TestReplyQuoteCollapse:
    def test_quote_of_in_session_assistant_message_is_collapsed(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path, platform="telegram")
        p.sync_turn(f'[Replying to: "{_CRON_BRIEF}"]\n\n1. yes\n2. no', "Done: #1 merged.")
        p.sync_turn("what about the greenhouse?", _ASSISTANT_PLAN)
        rendered = _ASSISTANT_PLAN.replace("**", "").replace("`", "").replace(
            "[the plan](https://example.com/plan)", "the plan")
        p.sync_turn(f'[Replying to: "{rendered}"]\n\n1. do you have metal mesh?', "Yes, 2 m².")

        users = _retained_user_texts(p)
        assert len(users) == 3
        # Cron brief is not in the session: the only copy of what MB answered, kept whole.
        assert _CRON_BRIEF in users[0] and users[0].endswith("1. yes\n2. no")
        collapsed = users[2]
        assert collapsed.startswith('User: [Replying to: "' + rendered[:40])
        assert ' …"]\n\n1. do you have metal mesh?' in collapsed
        assert "Negative pressure" not in collapsed
        assert len(collapsed) < len(rendered)

    def test_fresh_provider_seeds_assistant_texts_from_state_db(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        _state_db_with_assistant(tmp_path, "sess-1", _ASSISTANT_PLAN)
        p = _init_provider(tmp_path, platform="telegram")

        rendered = _ASSISTANT_PLAN.replace("**", "").replace("`", "").replace(
            "[the plan](https://example.com/plan)", "the plan")
        p.sync_turn(f'[Replying to: "{rendered}"]\n\nIs that still the plan?', "Yes.")
        collapsed = _retained_user_texts(p)[0]

        assert ' …"]\n\nIs that still the plan?' in collapsed
        assert "Negative pressure" not in collapsed

    @pytest.mark.parametrize("other_session_row", [False, True])
    def test_quote_with_no_matching_state_db_assistant_stays_whole(
        self, tmp_path, monkeypatch, other_session_row
    ):
        _write_config(tmp_path, monkeypatch)
        if other_session_row:
            _state_db_with_assistant(tmp_path, "other-session", "Unrelated assistant response.")
        p = _init_provider(tmp_path, platform="telegram")

        p.sync_turn(f'[Replying to: "{_ASSISTANT_PLAN}"]\n\nQuestion?', "Answer.")
        user = _retained_user_texts(p)[0]

        assert _ASSISTANT_PLAN in user
        assert ' …"]' not in user

    def test_cron_digest_quote_collapses_via_recent_trigram_lookup(self, tmp_path, monkeypatch):
        digest = (
            "Daily greenhouse status: the pressure plan is unchanged; exhaust remains high on "
            "the opposite wall, passive intake stays low, and the negative-pressure boundary "
            "prevents spores from escaping toward the hallway. The harness uses a separate "
            "12V relay board with the common ground kept isolated from the sensor rail."
        )
        _write_config(tmp_path, monkeypatch)
        _state_db_with_assistant(tmp_path, "cron-session", digest)
        p = _init_provider(tmp_path, platform="telegram")

        p.sync_turn(f'[Replying to: "{digest}"]\n\nThanks, got it.', "Noted.")
        user = _retained_user_texts(p)[0]

        assert ' …"]\n\nThanks, got it.' in user
        assert "spores from escaping" not in user

    def test_session_switch_seeds_new_session_assistant_texts(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        _state_db_with_assistant(tmp_path, "sess-2", _ASSISTANT_PLAN)
        p = _init_provider(tmp_path, platform="telegram")
        monkeypatch.setattr("plugins.memory.hindsight._lookup_recent_assistant_quote", lambda *args: False)

        p.on_session_switch("sess-2")
        p.sync_turn(f'[Replying to: "{_ASSISTANT_PLAN}"]\n\nStill valid?', "Yes.")
        user = _retained_user_texts(p)[-1]

        assert ' …"]\n\nStill valid?' in user
        assert "Negative pressure" not in user

    def test_quote_not_in_session_kept_even_after_assistant_turns(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path, platform="telegram")
        p.sync_turn("hi", _ASSISTANT_PLAN)
        p.sync_turn(f'[Replying to your previous message: "{_CRON_BRIEF}"]\n\nok', "Noted.")
        assert _CRON_BRIEF in _retained_user_texts(p)[1]

    def test_session_switch_forgets_previous_assistant_messages(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path, platform="telegram")
        p.sync_turn("plan?", _ASSISTANT_PLAN)
        p.on_session_switch("sess-2")
        p.sync_turn(f'[Replying to: "{_ASSISTANT_PLAN}"]\n\nstill valid?', "Yes.")
        # In the new session's document the quote is the only copy, so it stays whole.
        assert _ASSISTANT_PLAN in _retained_user_texts(p)[-1]


def _titled_state_db(home, session_id: str, title: str) -> None:
    """A real SessionDB under *home* holding one titled session."""
    from hermes_state import SessionDB
    db = SessionDB(db_path=Path(home) / "state.db")
    try:
        db.create_session(session_id, "telegram")
        db.set_session_title(session_id, title)
    finally:
        db.close()


class TestSourceEnvelope:
    """Auto-retained chat documents carry the source envelope (universal_v3 envelope_keys)."""

    def test_envelope_uses_session_title_from_handed_home(self, tmp_path, monkeypatch):
        event_time = datetime(2026, 10, 1, 9, 30, tzinfo=ZoneInfo("Europe/Lisbon"))
        monkeypatch.setattr("plugins.memory.hindsight._hermes_now", lambda: event_time)
        _write_config(tmp_path, monkeypatch)
        home = tmp_path / "profile-home"
        home.mkdir()
        _titled_state_db(home, "sess-1", "Mortgage offer comparison")
        p = _init_provider(tmp_path, platform="telegram", hermes_home=str(home))

        p.sync_turn("compare the two bank offers\nsecond line", "done")
        [item] = _retained_items(p)

        md = item["metadata"]
        assert md["source_kind"] == "chat"
        assert md["source_origin"] == "telegram"
        assert md["source_site_or_author"] == "hermes telegram session"
        assert md["trust"] == "self"
        assert md["source_title"] == md["session_topic"] == "Mortgage offer comparison"
        assert md["occurred_at"] == event_time.isoformat(timespec="seconds")
        # Existing writer controls are untouched.
        assert md["session_id"] == "sess-1" and md["platform"] == "telegram"
        assert item["tags"] == ["session:sess-1"]

    def test_untitled_session_falls_back_to_first_user_line(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path, platform="cli")  # tmp_path holds no state.db

        p.sync_turn("  \n" + "x" * 200 + "\nmore", "ok")
        p.sync_turn("a later question", "ok")
        items = _retained_items(p)

        assert len(items) == 2
        for item in items:
            assert item["metadata"]["source_title"] == "x" * 120
            assert item["metadata"]["session_topic"] == "x" * 120
            assert item["metadata"]["source_origin"] == "cli"

    def test_no_title_omits_title_keys_and_still_retains(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        (tmp_path / "state.db").write_text("not a sqlite database")  # lookup must fail open
        p = _init_provider(tmp_path)

        p.sync_turn("   ", "an answer")
        [item] = _retained_items(p)

        md = item["metadata"]
        assert "source_title" not in md and "session_topic" not in md
        assert md["source_kind"] == "chat" and md["trust"] == "self"

    def test_envelope_keys_match_universal_v3(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path)
        p.sync_turn("hello", "hi")
        [item] = _retained_items(p)
        # universal_v3.json envelope_keys minus retrieved_at (web sources only).
        v3_keys = {"source_kind", "source_origin", "source_title", "source_site_or_author",
                   "occurred_at", "session_topic", "trust"}
        assert v3_keys <= set(item["metadata"])

    def test_session_switch_resets_first_user_line(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path)
        p.sync_turn("first session topic", "ok")
        p.on_session_switch("sess-2")
        p.sync_turn("second session topic", "ok")
        titles = [i["metadata"]["session_topic"] for i in _retained_items(p)]
        # Overwrite mode also flushes the old session's turns on switch, under the old topic.
        assert set(titles[:-1]) == {"first session topic"}
        assert titles[-1] == "second session topic"


class TestAutoRetainWriterControls:
    """Each switch defaults to the pre-switch behaviour; set, it drops the turn with one debug
    line naming the reason. Explicit hindsight_retain tool calls are never gated."""

    @pytest.fixture()
    def debug_log(self, caplog):
        caplog.set_level("DEBUG", logger="plugins.memory.hindsight")
        return lambda: [r.getMessage() for r in caplog.records if r.getMessage().startswith("sync_turn: skipped")]

    # -- 1. agent_context / retain_contexts -------------------------------------------------

    @pytest.mark.parametrize("agent_context", [None, "primary", "cron"])
    def test_default_contexts_retain(self, tmp_path, monkeypatch, agent_context):
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path, agent_context=agent_context)
        p.sync_turn("hello", "hi there")
        assert len(_retained_items(p)) == 1

    def test_context_outside_retain_contexts_is_skipped(self, tmp_path, monkeypatch, debug_log):
        _write_config(tmp_path, monkeypatch, retain_contexts=["primary"])
        cron = _init_provider(tmp_path, agent_context="cron")
        cron.sync_turn("run the digest", "digest sent")
        assert _retained_items(cron) == []
        assert debug_log() == ["sync_turn: skipped (agent_context='cron' not in retain_contexts ['primary'])"]

        primary = _init_provider(tmp_path, agent_context="primary")
        primary.sync_turn("hello", "hi there")
        assert len(_retained_items(primary)) == 1

    def test_retain_contexts_accepts_csv_and_real_agent_init_kwargs(self, tmp_path, monkeypatch):
        """The kwargs agent_init actually builds carry agent_context; a CSV config names them."""
        from agent.agent_init import _GATEWAY_IDENTITY_PARAMS, _memory_provider_init_kwargs

        _write_config(tmp_path, monkeypatch, retain_contexts="primary")
        fake_agent = SimpleNamespace(session_id="sess-cron", _session_db=None, _emit_warning=None,
                                     _emit_status=None, _emit_notice=None, session_cwd=None,
                                     **{f"_{name}": None for name in _GATEWAY_IDENTITY_PARAMS})
        results = {}
        for platform in ("cron", "telegram"):
            p = HindsightMemoryProvider()
            p.initialize(**_memory_provider_init_kwargs(fake_agent, platform))
            p._client = _make_mock_client()
            p.sync_turn("hello", "hi there")
            results[platform] = len(_retained_items(p))
        assert results == {"cron": 0, "telegram": 1}

    def test_empty_retain_contexts_disables_every_context(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch, retain_contexts=[])
        p = _init_provider(tmp_path, agent_context="primary")
        p.sync_turn("hello", "hi there")
        assert _retained_items(p) == []

    # -- 2. Kanban workers -------------------------------------------------------------------

    def test_kanban_worker_retains_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path)
        p.sync_turn("hello", "hi there")
        assert len(_retained_items(p)) == 1

    def test_kanban_worker_skipped_when_disabled(self, tmp_path, monkeypatch, debug_log):
        _write_config(tmp_path, monkeypatch, retain_kanban_workers=False)
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
        worker = _init_provider(tmp_path)
        worker.sync_turn("hello", "hi there")
        assert _retained_items(worker) == []
        assert debug_log() == [
            "sync_turn: skipped (Kanban worker (HERMES_KANBAN_TASK=t_test) with retain_kanban_workers=false)"]

        monkeypatch.delenv("HERMES_KANBAN_TASK")
        interactive = _init_provider(tmp_path)
        interactive.sync_turn("hello", "hi there")
        assert len(_retained_items(interactive)) == 1

    # -- 3. kill switch ------------------------------------------------------------------------

    @pytest.mark.parametrize("value", ["0", "false", "off"])
    def test_kill_switch_disables_auto_retain_but_not_the_tool(self, tmp_path, monkeypatch, debug_log, value):
        monkeypatch.setenv("HINDSIGHT_AUTO_RETAIN", value)
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path)
        p.sync_turn("hello", "hi there")
        assert _retained_items(p) == []
        assert debug_log() == ["sync_turn: skipped (HINDSIGHT_AUTO_RETAIN=0 kill switch)"]

        # A deliberate write still goes through.
        result = json.loads(p.handle_tool_call("hindsight_retain", {"content": "MB prefers tea"}))
        assert result == {"result": "Memory stored successfully."}
        assert [i["content"] for i in _retained_items(p)] == ["MB prefers tea"]

    def test_kill_switch_set_to_one_keeps_auto_retain(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HINDSIGHT_AUTO_RETAIN", "1")
        _write_config(tmp_path, monkeypatch)
        p = _init_provider(tmp_path)
        p.sync_turn("hello", "hi there")
        assert len(_retained_items(p)) == 1

    # -- 4. stream-error / empty turns -------------------------------------------------------------

    @pytest.mark.parametrize(("assistant", "reason"), [
        ("", "empty assistant response"),
        ("   \n", "empty assistant response"),
        (None, "empty assistant response"),
        ('[stream error: Upstream stream HTTP 400: {"error": {}}]', "assistant response is a stream error"),
        ("  [stream error: connection reset]", "assistant response is a stream error"),
    ])
    def test_error_and_empty_turns_are_skipped(self, provider, debug_log, assistant, reason):
        provider.sync_turn("hello", assistant)
        assert _retained_items(provider) == []
        assert provider._session_turns == []  # never buffered into a later batch either
        assert debug_log() == [f"sync_turn: skipped ({reason})"]

    def test_skipped_turn_does_not_leak_into_the_next_batch(self, provider_with_config):
        p = provider_with_config(retain_every_n_turns=2, retain_async=False)
        p.sync_turn("q1", "[stream error: boom]")
        p.sync_turn("q2", "a2")
        assert _retained_items(p) == []  # only one real turn buffered so far
        p.sync_turn("q3", "a3")
        (item,) = _retained_items(p)
        users = [turn[0]["content"] for turn in json.loads(item["content"])]
        assert users == ["User: q2", "User: q3"]

    def test_text_mentioning_stream_error_later_is_kept(self, provider):
        provider.sync_turn("what is a [stream error", "It is the placeholder text for a failed stream.")
        assert len(_retained_items(provider)) == 1

    # -- 5. lineage tags ------------------------------------------------------------------------------

    def test_lineage_tags_on_by_default(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch, retain_tags=["project:x"])
        p = _init_provider(tmp_path, parent_session_id="sess-0")
        p.sync_turn("hello", "hi there")
        (item,) = _retained_items(p)
        assert item["tags"] == ["project:x", "session:sess-1", "parent:sess-0"]

    def test_lineage_tags_off_keeps_ids_in_metadata(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch, retain_lineage_tags=False, retain_tags=["project:x"])
        p = _init_provider(tmp_path, parent_session_id="sess-0")
        p.sync_turn("hello", "hi there")
        (item,) = _retained_items(p)
        assert item["tags"] == ["project:x"]
        assert item["metadata"]["session_id"] == "sess-1"
        assert item["metadata"]["parent_session_id"] == "sess-0"

    def test_lineage_tags_off_and_no_retain_tags_sends_no_tags_key(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch, retain_lineage_tags="false")
        p = _init_provider(tmp_path, parent_session_id="sess-0")
        p.sync_turn("hello", "hi there")
        (item,) = _retained_items(p)
        assert "tags" not in item

    # -- 7. named observation scope (tag taxonomy option C) -------------------------------------------

    @pytest.mark.parametrize("raw", [
        [["scope:personal"]], '[["scope:personal"]]', ["scope:personal"], '["scope:personal"]',
    ])
    def test_named_observation_scope_survives_normalizer(self, raw):
        assert _normalize_observation_scopes(raw) == [["scope:personal"]]

    @pytest.mark.parametrize("raw", ["shared", [[]], "[[]]", "", None])
    def test_unnamed_scopes_are_dropped(self, raw):
        assert _normalize_observation_scopes(raw) is None

    @pytest.mark.parametrize("source", ["config", "env"])
    def test_named_scope_reaches_the_retain_item(self, tmp_path, monkeypatch, source):
        if source == "config":
            _write_config(tmp_path, monkeypatch, observation_scopes=[["scope:personal"]],
                          retain_lineage_tags=False)
        else:
            monkeypatch.setenv("HINDSIGHT_RETAIN_OBSERVATION_SCOPES", '[["scope:personal"]]')
            _write_config(tmp_path, monkeypatch, retain_lineage_tags=False)
        p = _init_provider(tmp_path)
        p.sync_turn("hello", "hi there")
        p.handle_tool_call("hindsight_retain", {"content": "MB prefers tea"})
        items = _retained_items(p)
        assert [i["observation_scopes"] for i in items] == [[["scope:personal"]]] * 2
        assert all("tags" not in i for i in items)


# ---------------------------------------------------------------------------
# retain indicator ("saving to memory") tests
# ---------------------------------------------------------------------------


class TestRetainIndicator:
    _SAVING = "👁️ Hindsight — saving to memory…"

    def test_emits_saving_on_dispatch(self, provider_with_config):
        calls = []
        p = provider_with_config(retain_async=False)
        p._status_callback = calls.append
        p.sync_turn("hello", "hi")
        p._retain_queue.join()
        assert self._SAVING in calls

    def test_suppressed_when_indicator_off(self, provider_with_config):
        calls = []
        p = provider_with_config(retain_indicator=False, retain_async=False)
        p._status_callback = calls.append
        p.sync_turn("hello", "hi")
        p._retain_queue.join()
        assert calls == []

    def test_no_emit_when_auto_retain_off(self, provider_with_config):
        calls = []
        p = provider_with_config(auto_retain=False)
        p._status_callback = calls.append
        p.sync_turn("hello", "hi")  # returns early — nothing dispatched
        assert calls == []

    def test_no_emit_on_buffered_turn(self, provider_with_config):
        # retain_every_n_turns=2: turn 1 buffers (no write, no line),
        # turn 2 flushes (one line) — "saving" only fires on a real write.
        calls = []
        p = provider_with_config(retain_every_n_turns=2, retain_async=False)
        p._status_callback = calls.append
        p.sync_turn("t1-u", "t1-a")
        assert calls == []
        p.sync_turn("t2-u", "t2-a")
        p._retain_queue.join()
        assert calls == [self._SAVING]

    def test_no_crash_without_callback(self, provider_with_config):
        p = provider_with_config(retain_async=False)
        assert p._status_callback is None
        p.sync_turn("hello", "hi")  # must not raise
        p._retain_queue.join()

    def test_status_callback_wired_from_initialize(self, tmp_path, monkeypatch):
        cb = lambda _m: None
        p = _provider_for_mode(tmp_path, monkeypatch, "cloud")
        p.initialize(session_id="s", hermes_home=str(tmp_path), status_callback=cb)
        assert p._status_callback is cb


# ---------------------------------------------------------------------------
# Shutdown / writer tests
# ---------------------------------------------------------------------------


class TestShutdownRace:
    def test_sync_turn_uses_single_writer_thread(self, provider):
        """All retains run through one long-lived writer thread."""
        provider.sync_turn("a", "b")
        provider._retain_queue.join()
        first_writer = provider._writer_thread
        assert first_writer is not None
        assert first_writer.is_alive()

        provider.sync_turn("c", "d")
        provider._retain_queue.join()
        # Same thread reused — no ad-hoc thread per call.
        assert provider._writer_thread is first_writer
        assert provider._client.aretain_batch.call_count == 2


    def test_shutdown_drains_pending_retains(self, provider):
        """Shutdown must wait for queued retains to complete, not abandon them.

        Otherwise the LAST in-flight turn — typically the most important —
        is silently lost.
        """
        client = provider._client
        provider.sync_turn("a", "b")
        provider.sync_turn("c", "d")
        provider.shutdown()
        # Both retains drained before shutdown returned.
        assert client.aretain_batch.call_count == 2
        assert provider._retain_queue.empty()


# ---------------------------------------------------------------------------
# on_session_switch — flush + prefetch reset behavior
# ---------------------------------------------------------------------------


class TestSessionSwitchBufferFlush:
    def test_buffered_turns_flushed_before_clear(self, provider_with_config):
        """retain_every_n_turns > 1 must not silently drop partial buffers
        on session switch. Whatever's in _session_turns at switch time
        should land in the OLD document under the OLD session id."""
        p = provider_with_config(retain_every_n_turns=3, retain_async=False)
        old_doc = p._document_id

        # Two turns buffered, no retain yet (boundary is at turn 3). The
        # writer hasn't been started either — sync_turn's early return
        # skips _ensure_writer when no retain is due.
        p.sync_turn("turn1-user", "turn1-asst")
        p.sync_turn("turn2-user", "turn2-asst")
        assert p._sync_thread is None
        p._client.aretain_batch.assert_not_called()

        # Switch — flush should fire under OLD document_id via the writer queue.
        p.on_session_switch("new-sid", parent_session_id="test-session", reset=True)
        p._retain_queue.join()

        p._client.aretain_batch.assert_called_once()
        kw = p._client.aretain_batch.call_args.kwargs
        assert kw["document_id"] == old_doc
        item = kw["items"][0]
        # Both buffered turns must be present in the flushed payload.
        content = json.loads(item["content"])
        flat = json.dumps(content)
        assert "turn1-user" in flat
        assert "turn2-user" in flat
        # Old session id must appear in lineage tags / metadata.
        assert "session:test-session" in item["tags"]
        assert item["metadata"]["session_id"] == "test-session"

        # And the new session must start with a clean slate.
        assert p._session_id == "new-sid"
        assert p._session_turns == []
        assert p._turn_counter == 0
        assert p._document_id != old_doc
        assert p._document_id.startswith("new-sid-")


    def test_in_flight_prefetch_thread_drained_on_switch(self, provider, monkeypatch):
        """on_session_switch must wait for an in-flight prefetch from the
        old session to settle before clearing _prefetch_result, otherwise
        the thread can race and re-populate the field after the clear."""
        import threading

        gate = threading.Event()
        finished = threading.Event()

        def _slow_prefetch():
            gate.wait(timeout=5.0)
            with provider._prefetch_lock:
                provider._prefetch_result = "old-session recall"
            finished.set()

        provider._prefetch_thread = threading.Thread(target=_slow_prefetch, daemon=True)
        provider._prefetch_thread.start()

        # Release the prefetch worker so it writes _prefetch_result, then
        # call on_session_switch — it must join the thread before clearing.
        gate.set()
        provider.on_session_switch("new-sid")

        assert finished.is_set(), "switch returned before prefetch thread settled"
        assert provider._prefetch_result == ""

    def test_flush_serializes_behind_pending_retains_via_writer_queue(
        self, provider_with_config
    ):
        """The flush closure must ride the same _retain_queue sync_turn
        uses, so it lands FIFO behind any still-queued old-session
        retains rather than racing them on a separate thread.

        Regression guard: an earlier draft spawned a raw threading.Thread
        for flush, overwriting _sync_thread and racing the writer against
        the same document_id.
        """
        import threading as _threading

        p = provider_with_config(retain_every_n_turns=2, retain_async=False)

        # Block the first writer job until we've enqueued the flush
        # behind it. This proves ordering — the flush MUST wait.
        gate = _threading.Event()
        call_order: list[str] = []

        def _aretain_batch_tracking(**kw):
            idx = kw["items"][0]["metadata"].get("turn_index", "")
            call_order.append(str(idx))
            if idx == "2":
                # First retain blocks until we've enqueued the flush.
                gate.wait(timeout=5.0)

        p._client.aretain_batch = AsyncMock(side_effect=_aretain_batch_tracking)

        # Turn 1+2 → boundary hit → retain enqueued (will block).
        p.sync_turn("turn1-user", "turn1-asst")
        p.sync_turn("turn2-user", "turn2-asst")

        # One more buffered turn so flush has something to land.
        p.sync_turn("turn3-user", "turn3-asst")

        # Switch while the first retain is still blocked on `gate`.
        p.on_session_switch("new-sid", parent_session_id="test-session")

        # Release the first retain. Flush must have been enqueued
        # BEHIND it, and run second.
        gate.set()
        p._retain_queue.join()

        # The flush carries all buffered turns; sync_turn's retain #2
        # carried the batch at boundary time. Two distinct calls.
        assert p._client.aretain_batch.call_count == 2
        # First call landed while buffer was [t1, t2]; flush landed
        # after we added t3. So the second call must be strictly after.
        assert call_order[0] == "2"
        # Flush retain has turn_index matching the buffered count at
        # switch time (3 turns accumulated, _turn_index was set to 3
        # by the last sync_turn).
        assert call_order[1] == "3"


# ---------------------------------------------------------------------------
# update_mode='append' capability probe + retain dispatch
# ---------------------------------------------------------------------------


class TestUpdateModeAppendCapability:
    def _clear_capability_cache(self):
        from plugins.memory.hindsight import _append_capability_cache, _append_capability_lock
        with _append_capability_lock:
            _append_capability_cache.clear()

    def test_legacy_api_falls_back_to_per_process_doc_id(self, provider, monkeypatch):
        """API returns no /version (or pre-0.5.0) — sync_turn must use the
        per-process unique doc_id and NOT pass update_mode."""
        self._clear_capability_cache()
        monkeypatch.setattr(
            "plugins.memory.hindsight._fetch_hindsight_api_version",
            lambda *a, **kw: None,
        )
        old_doc = provider._document_id
        provider.sync_turn("hello", "hi")
        provider._retain_queue.join()

        kw = provider._client.aretain_batch.call_args.kwargs
        assert kw["document_id"] == old_doc
        assert kw["document_id"].startswith("test-session-")
        item = kw["items"][0]
        assert "update_mode" not in item

    def test_modern_api_uses_stable_doc_id_with_append(self, provider, monkeypatch):
        """API on >=0.5.0 — retain uses stable session_id and sets update_mode='append'."""
        self._clear_capability_cache()
        monkeypatch.setattr(
            "plugins.memory.hindsight._fetch_hindsight_api_version",
            lambda *a, **kw: "0.5.6",
        )
        provider.sync_turn("hello", "hi")
        provider._retain_queue.join()

        kw = provider._client.aretain_batch.call_args.kwargs
        # Stable: just the session id, no per-process timestamp suffix.
        assert kw["document_id"] == "test-session"
        item = kw["items"][0]
        assert item["update_mode"] == "append"


    def test_session_switch_flush_picks_capability_against_old_session(
        self, provider_with_config, monkeypatch
    ):
        """When the API supports append, the flush on /reset must land
        in the OLD session's stable document, not a per-process id."""
        self._clear_capability_cache()
        monkeypatch.setattr(
            "plugins.memory.hindsight._fetch_hindsight_api_version",
            lambda *a, **kw: "0.5.6",
        )
        p = provider_with_config(retain_every_n_turns=3, retain_async=False)
        p.sync_turn("turn1-user", "turn1-asst")
        p.sync_turn("turn2-user", "turn2-asst")
        p.on_session_switch("new-sid", parent_session_id="test-session", reset=True)
        p._retain_queue.join()

        kw = p._client.aretain_batch.call_args.kwargs
        # Flush goes to the OLD session's stable doc, not new-sid's.
        assert kw["document_id"] == "test-session"
        assert kw["items"][0]["update_mode"] == "append"


# ---------------------------------------------------------------------------
# System prompt tests
# ---------------------------------------------------------------------------


class TestSystemPrompt:
    def test_hybrid_mode_prompt(self, provider):
        block = provider.system_prompt_block()
        assert "Hindsight Memory" in block
        assert "hindsight_recall" in block
        assert "automatically injected" in block


# ---------------------------------------------------------------------------
# Config schema tests
# ---------------------------------------------------------------------------


class TestConfigSchema:
    def test_schema_has_all_new_fields(self, provider):
        schema = provider.get_config_schema()
        keys = {f["key"] for f in schema}
        expected_keys = {
            "mode", "api_url", "api_key", "llm_provider", "llm_api_key",
            "llm_model", "bank_id", "bank_id_template", "bank_mission", "bank_retain_mission",
            "recall_budget", "memory_mode", "recall_prefetch_method",
            "retain_tags", "retain_source",
            "retain_user_prefix", "retain_assistant_prefix",
            "recall_tags", "recall_tags_match",
            "auto_recall", "auto_retain",
            "retain_every_n_turns", "retain_async", "retain_context",
            "recall_max_tokens", "recall_max_input_chars",
            "recall_prompt_preamble",
        }
        assert expected_keys.issubset(keys), f"Missing: {expected_keys - keys}"


# ---------------------------------------------------------------------------
# bank_id_template tests
# ---------------------------------------------------------------------------


class TestBankIdTemplate:
    def test_sanitize_bank_segment_passthrough(self):
        assert _sanitize_bank_segment("hermes") == "hermes"
        assert _sanitize_bank_segment("my-agent_1") == "my-agent_1"


    def test_resolve_empty_template_uses_fallback(self):
        result = _resolve_bank_id_template(
            "", fallback="hermes", profile="coder"
        )
        assert result == "hermes"


    def test_resolve_sanitizes_placeholder_values(self):
        result = _resolve_bank_id_template(
            "user-{user}", fallback="hermes",
            profile="", workspace="", platform="",
            user="josh@example.com", session="",
        )
        assert result == "user-josh-example-com"


    def test_provider_uses_bank_id_template_from_config(self, tmp_path, monkeypatch):
        config = {
            "mode": "cloud",
            "apiKey": "k",
            "api_url": "http://x",
            "bank_id": "fallback-bank",
            "bank_id_template": "hermes-{profile}",
        }
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: tmp_path)

        p = HindsightMemoryProvider()
        p.initialize(
            session_id="s1",
            hermes_home=str(tmp_path),
            platform="cli",
            agent_identity="coder",
            agent_workspace="hermes",
        )
        assert p._bank_id == "hermes-coder"
        assert p._bank_id_template == "hermes-{profile}"


# ---------------------------------------------------------------------------
# Availability tests
# ---------------------------------------------------------------------------


class TestAvailability:
    def test_available_with_api_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        monkeypatch.setenv("HINDSIGHT_API_KEY", "test-key")
        p = HindsightMemoryProvider()
        assert p.is_available()


    def test_local_mode_unavailable_when_runtime_import_fails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home",
            lambda: tmp_path / "nonexistent",
        )
        monkeypatch.setenv("HINDSIGHT_MODE", "local")

        def _raise(_name):
            raise RuntimeError(
                "NumPy was built with baseline optimizations: (x86_64-v2)"
            )

        monkeypatch.setattr(
            "importlib.import_module",
            _raise,
        )
        p = HindsightMemoryProvider()
        assert not p.is_available()

    def test_initialize_disables_local_mode_when_runtime_import_fails(self, tmp_path, monkeypatch):
        config = {"mode": "local_embedded"}
        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
        )

        def _raise(_name):
            raise RuntimeError("x86_64-v2 unsupported")

        monkeypatch.setattr(
            "importlib.import_module",
            _raise,
        )

        p = HindsightMemoryProvider()
        p.initialize(session_id="test-session", hermes_home=str(tmp_path), platform="cli")
        assert p._mode == "disabled"


class TestSharedEventLoopLifecycle:
    """Regression tests for #11923 — Hindsight leaking aiohttp ClientSession /
    TCPConnector objects in long-running gateway processes.

    Root cause: the module-global ``_loop`` / ``_loop_thread`` pair is shared
    across every HindsightMemoryProvider instance in the process (the plugin
    loader builds one provider per AIAgent, and the gateway builds one AIAgent
    per concurrent chat session). When a session ended, ``shutdown()`` stopped
    the shared loop, which orphaned every *other* live provider's aiohttp
    ClientSession on a dead loop. Those sessions were never closed and surfaced
    as ``Unclosed client session`` / ``Unclosed connector`` errors.
    """

    def test_shutdown_does_not_stop_shared_event_loop(self, provider_with_config):
        from plugins.memory import hindsight as hindsight_mod

        async def _noop():
            return 1

        # Prime the shared loop by scheduling a trivial coroutine — mirrors
        # the first time any real async call (arecall/aretain/areflect) runs.
        assert hindsight_mod._run_sync(_noop()) == 1

        loop_before = hindsight_mod._loop
        thread_before = hindsight_mod._loop_thread
        assert loop_before is not None and loop_before.is_running()
        assert thread_before is not None and thread_before.is_alive()

        # Build two independent providers (two concurrent chat sessions).
        provider_a = provider_with_config()
        provider_b = provider_with_config()

        # End session A.
        provider_a.shutdown()

        # Module-global loop/thread must still be the same live objects —
        # provider B (and any other sibling provider) is still relying on them.
        assert hindsight_mod._loop is loop_before, (
            "shutdown() swapped out the shared event loop — sibling providers "
            "would have their aiohttp ClientSession orphaned (#11923)"
        )
        assert hindsight_mod._loop.is_running(), (
            "shutdown() stopped the shared event loop — sibling providers' "
            "aiohttp sessions would leak (#11923)"
        )
        assert hindsight_mod._loop_thread is thread_before
        assert hindsight_mod._loop_thread.is_alive()

        # Provider B can still dispatch async work on the shared loop.
        async def _still_working():
            return 42

        assert hindsight_mod._run_sync(_still_working()) == 42

        provider_b.shutdown()

    def test_client_aclose_called_on_cloud_mode_shutdown(self, provider):
        """Per-provider session cleanup still runs even though the shared
        loop is preserved. Each provider's own aiohttp session is closed
        via ``self._client.aclose()``; only the (empty) shared loop survives.
        """
        assert provider._client is not None
        mock_client = provider._client

        provider.shutdown()

        mock_client.aclose.assert_called_once()
        assert provider._client is None


class TestShutdown:
    def test_local_embedded_shutdown_closes_inner_async_client_on_shared_loop(self, provider):
        inner_client = _make_mock_client()
        embedded = MagicMock()
        embedded._client = inner_client
        embedded.close = MagicMock()

        provider._mode = "local_embedded"
        provider._client = embedded

        provider.shutdown()

        inner_client.aclose.assert_awaited_once()
        embedded.close.assert_called_once()
        assert embedded._client is None
        assert provider._client is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits not enforced on Windows")
def test_save_config_sets_owner_only_permissions(tmp_path):
    """hindsight/config.json must be written with 0o600 so API key is not world-readable."""
    provider = HindsightMemoryProvider()
    provider.save_config({"api_key": "hd-test-key"}, str(tmp_path))
    config_file = tmp_path / "hindsight" / "config.json"
    assert config_file.exists()
    mode = stat.S_IMODE(config_file.stat().st_mode)
    assert mode == 0o600, f"Expected 0o600 (owner-only), got {oct(mode)}"


def test_load_config_corrupt_profile_file_falls_through_to_env(tmp_path, monkeypatch):
    """A corrupt $HERMES_HOME/hindsight/config.json is not the config: the loader falls through
    (legacy file, then env) instead of returning an empty, silently-unconfigured mapping."""
    home = tmp_path / "home"
    (home / "hindsight").mkdir(parents=True)
    (home / "hindsight" / "config.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
    monkeypatch.setenv("HINDSIGHT_MODE", "local")
    monkeypatch.setenv("HINDSIGHT_BANK_ID", "from-env")

    cfg = _load_config()

    assert cfg["mode"] == "local"
    assert cfg["banks"]["hermes"]["bankId"] == "from-env"


class TestLoadSimpleEnv:
    def test_bom_first_key_is_recognized(self, tmp_path):
        """A Notepad-edited .env carries a BOM; the first key must still parse
        instead of becoming '\ufeffHINDSIGHT_LLM_API_KEY'."""
        env_path = tmp_path / ".env"
        env_path.write_bytes("﻿HINDSIGHT_LLM_API_KEY=sk-test\n".encode())
        values = _load_simple_env(env_path)
        assert values.get("HINDSIGHT_LLM_API_KEY") == "sk-test"


class TestPostSetupEnvEncoding:
    def _run_cloud_post_setup(self, tmp_path, monkeypatch):
        """Drive post_setup through the cloud path with piped stdin."""
        import io

        monkeypatch.setattr("hermes_cli.memory_setup._curses_select",
                            lambda *a, **kw: 0)  # cloud mode
        monkeypatch.setattr("hermes_cli.config.save_config", lambda c: None)
        # Skip the dependency sync (routed through PM's extra machinery).
        monkeypatch.setattr("pm.extras.ensure_import", lambda extra: None)
        # First line: API key prompt (readline). Second line: API URL (input).
        monkeypatch.setattr(sys, "stdin", io.StringIO("sk-new\n\n"))

        provider = HindsightMemoryProvider()
        provider.post_setup(str(tmp_path), {"memory": {}})

    def test_bom_first_key_updated_in_place(self, tmp_path, monkeypatch):
        """The setup writer reads the existing .env BOM-tolerantly, so a
        BOM'd first key is matched and rewritten, not duplicated."""
        env_path = tmp_path / ".env"
        env_path.write_bytes("﻿HINDSIGHT_API_KEY=old\n".encode())

        self._run_cloud_post_setup(tmp_path, monkeypatch)

        content = env_path.read_text(encoding="utf-8")
        assert content.count("HINDSIGHT_API_KEY=") == 1
        assert "HINDSIGHT_API_KEY=sk-new" in content
        assert "old" not in content
        assert "﻿" not in content


class TestOutdatedClientWarnsWithPmHint:
    """An outdated hindsight-client is reported with PM's install command and never
    upgraded at initialize() time: PM owns the venv, and a mid-session sync cannot take
    effect before a restart (no `uv pip install` subprocess, no venv sync)."""

    def _init_with_client_version(self, tmp_path, monkeypatch, installed: str):
        import importlib.metadata as md
        import subprocess as subprocess_mod

        config_path = tmp_path / "hindsight" / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps({"mode": "cloud"}))
        monkeypatch.setattr(
            "plugins.memory.hindsight.get_hermes_home", lambda: tmp_path
        )
        monkeypatch.setattr(md, "version", lambda name: installed)

        def _no_subprocess(*a, **kw):  # pragma: no cover - fails loudly
            raise AssertionError(f"unexpected subprocess.run during initialize: {a}")
        monkeypatch.setattr(subprocess_mod, "run", _no_subprocess)

        def _no_sync(*a, **kw):  # pragma: no cover - fails loudly
            raise AssertionError("initialize() must not sync the venv")
        monkeypatch.setattr("pm.client.sync_venv", _no_sync)

        provider = HindsightMemoryProvider()
        provider.initialize(session_id="s", hermes_home=str(tmp_path), platform="cli")

    def test_outdated_client_is_nonfatal_and_names_pm_command(self, tmp_path, monkeypatch, caplog):
        import logging

        from plugins.memory.hindsight import _MIN_CLIENT_VERSION

        with caplog.at_level(logging.WARNING):
            self._init_with_client_version(tmp_path, monkeypatch, "0.0.1")
        warnings = [r.getMessage() for r in caplog.records if "hindsight-client 0.0.1" in r.getMessage()]
        assert len(warnings) == 1
        assert _MIN_CLIENT_VERSION in warnings[0]
        assert "hermes pm install --extra hindsight" in warnings[0]

    def test_current_client_is_silent(self, tmp_path, monkeypatch, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._init_with_client_version(tmp_path, monkeypatch, "99.0.0")
        assert not [r for r in caplog.records if "outdated" in r.getMessage()]



class TestMultiplexBackgroundScope:
    """Under multiplex_profiles get_secret fails closed on an unscoped thread;
    the writer / daemon-start threads are spawned from a scoped context and
    must carry it along (#92608, #94933)."""

    @pytest.fixture()
    def scoped_embedded(self, tmp_path, monkeypatch):
        from agent.secret_scope import (
            build_profile_secret_scope, reset_secret_scope, set_multiplex_active, set_secret_scope,
        )
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        created = []

        class FakeHindsightEmbedded:
            def __init__(self, **kwargs):
                created.append(kwargs["llm_api_key"])
                self._manager = SimpleNamespace(is_running=lambda profile: False, stop=lambda profile: None)
                self._ensure_started = lambda: None

        dem = SimpleNamespace(console=None)
        monkeypatch.setitem(sys.modules, "hindsight", SimpleNamespace(HindsightEmbedded=FakeHindsightEmbedded))
        monkeypatch.setitem(sys.modules, "hindsight_embed", SimpleNamespace(daemon_embed_manager=dem))
        monkeypatch.setitem(sys.modules, "hindsight_embed.daemon_embed_manager", dem)
        monkeypatch.setattr("plugins.memory.hindsight._check_local_runtime", lambda: (True, ""))

        home = tmp_path / "profiles" / "p1"
        (home / "hindsight").mkdir(parents=True)
        (home / ".env").write_text("HINDSIGHT_LLM_API_KEY=p1-secret\n")
        (home / "hindsight" / "config.json").write_text(json.dumps(
            {"mode": "local_embedded", "llm_provider": "openai", "llm_model": "m", "memory_mode": "hybrid"}
        ))
        # Enter the profile scope the way gateway _profile_runtime_scope does.
        set_multiplex_active(True)
        monkeypatch.setattr("plugins.memory.hindsight.get_hermes_home", lambda: home)
        home_tok = set_hermes_home_override(str(home))
        scope_tok = set_secret_scope(build_profile_secret_scope(home))
        yield created, home
        set_multiplex_active(False)
        reset_secret_scope(scope_tok)
        reset_hermes_home_override(home_tok)

    def test_writer_thread_resolves_profile_secret(self, scoped_embedded):
        created, _home = scoped_embedded
        p = HindsightMemoryProvider()
        p._mode = "local_embedded"
        p._config = {"profile": "hermes", "llm_provider": "openai", "llm_model": "m"}
        p._ensure_writer()
        p._retain_queue.put(p._get_client)   # real body: get_secret(HINDSIGHT_LLM_API_KEY)
        p._retain_queue.put(_WRITER_SENTINEL)
        p._writer_thread.join(timeout=5)
        assert created == ["p1-secret"]

    def test_daemon_start_thread_resolves_profile_secret(self, scoped_embedded):
        created, home = scoped_embedded
        p = HindsightMemoryProvider()
        p.initialize(session_id="s1", hermes_home=str(home), platform="cli")
        for t in threading.enumerate():
            if t.name == "hindsight-daemon-start":
                t.join(timeout=5)
        assert created == ["p1-secret"]
        assert "Daemon started successfully" in (home / "logs" / "hindsight-embed.log").read_text()


def test_append_mode_trims_retained_turns_without_dropping_any(provider, monkeypatch):
    """Append retains ship only the delta, so retained turns leave `_session_turns` (a never-ending
    session no longer pins every turn) while every turn is still shipped exactly once."""
    provider._auto_retain = True
    provider._retain_every_n_turns = 3
    monkeypatch.setattr(provider, "_ensure_writer", lambda: None)
    monkeypatch.setattr(provider, "_register_atexit", lambda: None)
    monkeypatch.setattr(provider, "_resolve_retain_target", lambda doc: ("doc", "append"))
    shipped: list[str] = []
    monkeypatch.setattr(provider, "_make_turn_retain_job",
                        lambda turns, **kw: (lambda: shipped.extend(turns)))
    provider._retain_queue = MagicMock(put=lambda job: job())

    for i in range(7):
        provider.sync_turn(f"user {i}", f"assistant {i}")

    assert len(provider._session_turns) == 1  # only the un-retained tail (turn 7)
    assert provider._last_retained_turn_count == 0
    assert len(shipped) == 6 and len(set(shipped)) == 6
