"""A ``local-only`` chat (``providers: [custom]``) on a named custom endpoint: its own turn and side tasks
run there, and no configured, named or mislabelled route takes them to a cloud vendor."""
from __future__ import annotations

import pytest

from agent import auxiliary_client as ac
from agent.provider_policy import ProviderDenied, bind_data_class, reset_data_class

_LOCAL_URL = "http://127.0.0.1:9/v1"
_CONFIG = f"""
model: {{provider: anthropic, default: claude-x}}
custom_providers:
- {{name: Local Qwen4, base_url: "{_LOCAL_URL}", api_key: k, model: qwen, api_mode: chat_completions}}
auxiliary:
  title_generation: {{provider: anthropic, model: claude-h}}
kanban:
  data_policies:
    classes:
      local-only: {{providers: [custom], fallback: false, auxiliary: same_provider_or_fail}}
"""


@pytest.fixture
def local_agent(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-fake")
    for name in ("HERMES_KANBAN_TASK", "HERMES_DATA_CLASS"):
        monkeypatch.delenv(name, raising=False)
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    token = bind_data_class("local-only")
    route = resolve_runtime_provider(requested="custom:local-qwen4")
    yield AIAgent(
        provider=route["provider"], base_url=route["base_url"], api_key=route["api_key"], api_mode=route["api_mode"],
        model="qwen", quiet_mode=True, skip_memory=True, skip_context_files=True, enabled_toolsets=[])
    reset_data_class(token)


def _runtime(agent, provider):
    return {"provider": provider, "model": "qwen", "base_url": agent.base_url, "api_key": "k", "api_mode": agent.api_mode}


def test_turn_request_builds_on_the_local_endpoint(local_agent):
    assert local_agent._build_api_kwargs([{"role": "user", "content": "x"}])["model"] == "qwen"


@pytest.mark.parametrize("task", ["title_generation", "compression"])
def test_side_tasks_stay_on_the_local_endpoint(local_agent, task):
    client, model = ac.get_text_auxiliary_client(task, main_runtime=_runtime(local_agent, local_agent.provider))
    assert (str(client.base_url).rstrip("/"), model) == (_LOCAL_URL, "qwen")


@pytest.mark.parametrize("provider, kwargs", [
    ("anthropic", {}),
    ("custom", {"explicit_base_url": "https://openrouter.ai/api/v1", "explicit_api_key": "k"}),
])
def test_cloud_routes_are_refused(local_agent, provider, kwargs):
    with pytest.raises(ProviderDenied):
        ac.resolve_provider_client(provider, "m", **kwargs)
