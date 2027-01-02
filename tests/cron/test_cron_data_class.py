"""A cron job's ``data_class`` filters its provider routes exactly as a Kanban card's does.

Cron runs never get the dispatcher's ``HERMES_DATA_CLASS``, so without a per-job class a job that
reads confidential data resolved to the default class and kept the global fallback chain
(xai-oauth, antigravity): a primary outage sent the confidential prompt to another vendor.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
from types import SimpleNamespace

import pytest

import run_agent  # reads the install state at import, before the home I/O guard arms
from agent.provider_policy import (
    ProviderDenied, bind_data_class, current_data_class, data_class_scope, reset_data_class)

_CONFIG = """
model:
  default: claude-opus-5-5
  provider: anthropic
auxiliary:
  compression:
    provider: antigravity
    model: gemini-3.8-flash
fallback_providers:
  - provider: xai-oauth
    model: grok-4.7
  - provider: antigravity
    model: claude-opus-4-6-thinking
  - provider: openai-codex
    model: gpt-5.4
kanban:
  data_policies:
    default: internal
    classes:
      internal:
        providers: any
        fallback: true
        auxiliary: any
      confidential:
        providers: [anthropic, openai-codex]
        fallback: false
        auxiliary: same_provider_or_fail
      vendor-pair:
        providers: [anthropic, openai-codex]
        fallback: true
        auxiliary: any
"""


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("HERMES_KANBAN_TASK", "HERMES_DATA_CLASS", "HERMES_KANBAN_PINNED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setattr("agent.agent_runtime_helpers.sync_credential_pool_entry_id", lambda a: None)
    return home


def _in_run_scope(job, fn):
    """``fn`` on the agent thread of a run of ``job``: the scheduler hands it a copied context."""
    from cron.scheduler import _CronRunScope

    scope = _CronRunScope(job, job["id"], "exec-1")
    try:
        scope.enter()
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, fn).result()
    finally:
        scope.exit()


def _agent_chain_in_run_scope(job):
    """The fallback chain a cron agent gets: the scheduler's config chain, filtered by
    ``_init_fallback_chain``."""
    from agent.agent_init import _init_fallback_chain
    from hermes_cli.config import load_config_readonly
    from hermes_cli.fallback_config import drop_chat_only_entries, get_fallback_chain

    def build():
        agent = SimpleNamespace(provider="anthropic", platform="cron", quiet_mode=True)
        chain = drop_chat_only_entries(get_fallback_chain(load_config_readonly()), background=True)
        _init_fallback_chain(agent, chain)
        return agent

    return _in_run_scope(job, build)


def _providers(agent):
    return [entry["provider"] for entry in agent._fallback_chain]


def test_confidential_job_drops_cross_vendor_fallbacks():
    from cron.jobs import create_job

    job = create_job(prompt="brief", schedule="every 1h", data_class="Confidential")
    assert job["data_class"] == "confidential"

    agent = _agent_chain_in_run_scope(job)
    assert agent._data_class == "confidential"
    assert agent._fallback_chain == [] and agent._fallback_model is None
    assert current_data_class() == "internal"  # scope reset after the run


def test_job_without_class_keeps_the_global_chain():
    from cron.jobs import create_job

    job = create_job(prompt="brief", schedule="every 1h")
    assert "data_class" not in job
    agent = _agent_chain_in_run_scope(job)
    assert agent._data_class == "internal"
    assert _providers(agent) == ["xai-oauth", "antigravity", "openai-codex"]


def test_fallback_class_keeps_only_allowlisted_providers():
    job = {"id": "j1", "data_class": "vendor-pair"}
    assert _providers(_agent_chain_in_run_scope(job)) == ["openai-codex"]


def test_confidential_job_refuses_an_off_list_primary():
    from agent.agent_init import _init_fallback_chain

    agent = SimpleNamespace(provider="xai-oauth", platform="cron", quiet_mode=True)
    with pytest.raises(ProviderDenied, match="xai-oauth"):
        _in_run_scope({"id": "j1", "data_class": "confidential"}, lambda: _init_fallback_chain(agent, []))


def test_pre_agent_resolve_fallback_skips_denied_providers(monkeypatch):
    """The scheduler's own resolve-time fallback walk (primary auth failure) honours the class."""
    from cron import scheduler
    from hermes_cli.auth import AuthError
    from hermes_cli.config import load_config_readonly

    tried = []

    def fake_resolve(requested=None, **kw):
        tried.append(requested)
        if requested == "anthropic":
            raise AuthError("expired")
        return {"provider": requested, "api_key": "k", "base_url": "https://x"}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", fake_resolve)
    # Unpinned: a pinned job has no chain to walk.
    jc = scheduler._CronJobConfig(cfg=load_config_readonly(), model="claude-opus-5-5",
                                  model_cfg={}, cron_default_provider="anthropic")

    def resolve(job):
        tried.clear()
        return _in_run_scope(job, lambda: scheduler._resolve_job_runtime(job, job["id"], jc))

    with pytest.raises(RuntimeError):
        resolve({"id": "j1", "data_class": "confidential"})
    assert tried == ["anthropic"]
    assert resolve({"id": "j2", "data_class": "vendor-pair"})[0]["provider"] == "openai-codex"
    assert tried == ["anthropic", "openai-codex"]
    assert resolve({"id": "j3"})[0]["provider"] == "xai-oauth"


def test_store_rejects_unknown_class_and_edit_clears():
    from cron.jobs import create_job, update_job

    with pytest.raises(ValueError, match="data_class"):
        create_job(prompt="brief", schedule="every 1h", data_class="top-secret")
    job = create_job(prompt="brief", schedule="every 1h")
    assert update_job(job["id"], {"data_class": "confidential"})["data_class"] == "confidential"
    with pytest.raises(ValueError, match="data_class"):
        update_job(job["id"], {"data_class": "nope"})
    assert update_job(job["id"], {"data_class": ""}).get("data_class") is None


def test_bound_class_never_loosens_a_restricted_worker(monkeypatch):
    monkeypatch.setenv("HERMES_DATA_CLASS", "confidential")
    token = bind_data_class("internal")
    try:
        assert current_data_class() == "confidential"
    finally:
        reset_data_class(token)
    token = bind_data_class("vendor-pair")
    try:
        with pytest.raises(ProviderDenied, match="conflicts"):
            current_data_class()
    finally:
        reset_data_class(token)


def test_nested_scope_never_loosens_the_bound_class():
    with data_class_scope("confidential"):
        with data_class_scope("internal"):
            assert current_data_class() == "confidential"
        with pytest.raises(ProviderDenied, match="conflicts"), data_class_scope("vendor-pair"):
            pass
        assert current_data_class() == "confidential"
    with data_class_scope("internal"), data_class_scope("confidential"):
        assert current_data_class() == "confidential"
    assert current_data_class() == "internal"


def test_cli_create_edit_and_list_round_trip(capsys):
    from cron.jobs import create_job, get_job
    from hermes_cli.cron import cron_edit, cron_list

    job = create_job(prompt="brief", schedule="every 1h")
    assert cron_edit(SimpleNamespace(job_id=job["id"], data_class="confidential")) == 0
    assert get_job(job["id"])["data_class"] == "confidential"
    assert "Data class: confidential" in capsys.readouterr().out
    cron_list()
    assert any(line.split() == ["Class:", "confidential"] for line in capsys.readouterr().out.splitlines())
    assert cron_edit(SimpleNamespace(job_id=job["id"], data_class="nope")) == 1
    assert get_job(job["id"])["data_class"] == "confidential"


def test_model_tool_cannot_set_the_class():
    from tools.cronjob_tools import CRONJOB_SCHEMA

    assert "data_class" not in CRONJOB_SCHEMA["parameters"]["properties"]


@pytest.mark.parametrize("extra", [{}, {"no_agent": True, "script": "x.py"}])
@pytest.mark.parametrize("in_gateway", [True, False])
def test_stored_unknown_class_fails_the_run_before_anything_starts(monkeypatch, extra, in_gateway):
    from cron import scheduler

    started = []
    monkeypatch.setattr("cron.scheduler_authority.job_executes_in_gateway", lambda job: in_gateway)
    monkeypatch.setattr("cron.scheduler_pregate.pregate_and_submit", lambda *a, **k: started.append("gateway"))
    monkeypatch.setattr(scheduler, "_prepare_job_prompt", lambda *a, **k: started.append("gates"))
    with pytest.raises(ProviderDenied, match="nope"):
        scheduler.run_job({"id": "j1", "name": "j", "prompt": "brief", "data_class": "nope", **extra})
    assert started == []


@pytest.mark.parametrize("in_gateway", [True, False])
def test_gates_run_under_the_class(monkeypatch, in_gateway):
    """Monitors and scripts run before the agent's scope, in the firing process or the gateway."""
    from cron import scheduler

    seen = []
    done = (True, "", "", None)

    def gate(*_a, **_k):
        seen.append(current_data_class())
        return done if in_gateway else (done, None)

    monkeypatch.setattr("cron.scheduler_authority.job_executes_in_gateway", lambda job: in_gateway)
    monkeypatch.setattr("cron.scheduler_pregate.pregate_and_submit", gate)
    monkeypatch.setattr(scheduler, "_prepare_job_prompt", gate)
    scheduler.run_job({"id": "j1", "name": "j", "prompt": "brief", "data_class": "confidential"})
    assert seen == ["confidential"]
    assert current_data_class() == "internal"


def test_compression_side_call_never_leaves_the_allowlist(monkeypatch):
    """Compression is configured on another vendor and the main provider is out of quota: the side
    call fails instead of handing the job's text to that vendor."""
    from agent import auxiliary_client as ac

    called = []

    def client(provider, model=None, **_kw):
        def create(**_request):
            called.append(provider)
            if provider == "anthropic":
                exc = RuntimeError("rate limit exceeded")
                exc.status_code = 429
                raise exc
            message = SimpleNamespace(content="summary", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

        completions = SimpleNamespace(create=create)
        return SimpleNamespace(base_url=f"https://{provider}.example", api_key="k", _hermes_test_provider=provider,
                               chat=SimpleNamespace(completions=completions)), model or "m"

    monkeypatch.setattr(ac, "_get_cached_client", client)
    monkeypatch.setattr(ac, "resolve_provider_client", client)

    def compress():
        return ac.call_llm(task="compression", messages=[{"role": "user", "content": "job text"}], max_tokens=50,
                           main_runtime={"provider": "anthropic", "model": "claude-opus-5-5"})

    with pytest.raises(Exception, match="rate limit"):
        _in_run_scope({"id": "j1", "data_class": "confidential"}, compress)
    assert called and set(called) == {"anthropic"}
    called.clear()
    _in_run_scope({"id": "j2"}, compress)  # no class: the configured vendor still serves it
    assert called == ["antigravity"]


def test_script_and_its_chats_inherit_the_class(home, monkeypatch):
    """A job's script is another process: its model calls read the class from the environment, and a
    chat it starts through the gateway is bound from the environment its client sent."""
    from agent.session_client_env import client_env_scope
    from cron import scheduler

    # Looks for a manifest beside the checkout, which the home guard refuses in a worktree under ~/.hermes.
    monkeypatch.setattr("pm.environments._payload_manifest", lambda root: None)
    scripts = home / "scripts"
    scripts.mkdir()
    (scripts / "show.py").write_text("import os; print(os.environ.get('HERMES_DATA_CLASS'))", encoding="utf-8")
    job = {"id": "j1", "name": "j", "no_agent": True, "script": "show.py", "deliver": "local"}
    assert scheduler.run_job({**job, "data_class": "confidential"})[2].strip() == "confidential"
    assert scheduler.run_job(job)[2].strip() == "None"

    with client_env_scope({"HERMES_DATA_CLASS": "confidential"}):
        assert current_data_class() == "confidential"
    assert current_data_class() == "internal"


def test_tool_subprocesses_of_the_run_carry_the_class():
    from agent.session_client_env import toolchain_environ
    from tools.code_execution_env import _scrub_child_env

    env = _in_run_scope({"id": "j1", "data_class": "confidential"}, lambda: toolchain_environ({}))
    assert env["HERMES_DATA_CLASS"] == "confidential"
    assert _scrub_child_env(env)["HERMES_DATA_CLASS"] == "confidential"
    assert "HERMES_DATA_CLASS" not in toolchain_environ({})


def test_agent_teardown_after_delivery_keeps_the_class():
    from cron.scheduler import _teardown_cron_agent

    seen = []
    agent = SimpleNamespace(_data_class="confidential", close=lambda: seen.append(current_data_class()))
    _teardown_cron_agent(agent, "j1")
    assert seen == ["confidential"]


def test_agent_is_closed_even_when_its_class_left_the_config():
    """Resources are released, but a model call made while closing is refused."""
    from cron.scheduler import _teardown_cron_agent

    closed = []

    def close():
        closed.append("started")
        with pytest.raises(ProviderDenied):
            current_data_class()
        closed.append("refused")

    _teardown_cron_agent(SimpleNamespace(_data_class="removed", close=close), "j1")
    assert closed == ["started", "refused"]


def test_mcp_sampling_runs_in_the_tool_calls_context(monkeypatch):
    """A server's sampling request arrives on the SDK's receive task, whose context has no class."""
    from tools.mcp.elicitation import SamplingHandler

    call = contextvars.copy_context()
    call.run(bind_data_class, "confidential")
    seen = []
    handler = SamplingHandler("srv", {}, call_context=lambda: call)
    monkeypatch.setattr(handler, "_admit", lambda params: ("", None))
    monkeypatch.setattr(handler, "_build_llm_call", lambda params, model: lambda: seen.append(current_data_class()))
    monkeypatch.setattr(handler, "_fail", lambda message: message)
    asyncio.run(handler(None, SimpleNamespace()))
    assert seen == ["confidential"]
