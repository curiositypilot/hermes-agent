"""``provider_routing.zdr`` covers auxiliary OpenRouter requests; no other routing key, and no other provider."""
import pytest

from agent.auxiliary_client import _build_call_kwargs

OPENROUTER = "https://openrouter.ai/api/v1"
MODEL = "z-ai/glm-5.3-flash"


def _provider_object(provider="openrouter", base_url=OPENROUTER, model=MODEL, **kwargs):
    request = _build_call_kwargs(
        provider, model, [{"role": "user", "content": "hi"}], base_url=base_url, task="title_generation", **kwargs)
    return request.get("extra_body", {}).get("provider")


@pytest.fixture
def routing(monkeypatch):
    def _set(block):
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"provider_routing": block})
    return _set


@pytest.mark.parametrize("block", [
    {"zdr": True, "only": ["fireworks"], "sort": "price"},
    {"models": {MODEL: {"zdr": True, "only": ["fireworks"]}}},
])
def test_the_pin_alone_reaches_an_auxiliary_openrouter_request(routing, block):
    routing(block)
    assert _provider_object() == {"zdr": True}
    # ``auto`` / a custom entry that resolves to OpenRouter is the same destination.
    assert _provider_object(provider="custom") == {"zdr": True}
    assert _provider_object(provider="custom", base_url="https://llm.example.com/v1") is None


def test_the_pin_follows_the_auxiliary_model(routing):
    routing({"zdr": True, "models": {MODEL: {"zdr": False}}})
    assert _provider_object() is None
    assert _provider_object(model="google/gemini-3-flash-preview") == {"zdr": True}


def test_the_pin_joins_the_tasks_own_preferences_and_a_task_value_wins(routing):
    routing({"zdr": True})
    task_body = {"provider": {"sort": "latency"}}
    assert _provider_object(extra_body=task_body) == {"sort": "latency", "zdr": True}
    assert task_body == {"provider": {"sort": "latency"}}  # shared across retries: never mutated
    assert _provider_object(extra_body={"provider": {"zdr": False}}) == {"zdr": False}
