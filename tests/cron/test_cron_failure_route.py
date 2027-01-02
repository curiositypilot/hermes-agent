"""``cron.failure_route``: a command takes failure notices over from chat.

Exit 0 means the command owns the notice, so nothing is sent. Every other outcome leaves the chat
notice exactly as it was: an error is never dropped.
"""

import asyncio
import json
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import cron.scheduler as s
from cron import failure_route as fr
from tests.cron import test_cron_failure_deliver as _fd
from tests.cron import test_cron_pre_agent_fallback_notice as _fb

run_env = _fd.run_env
_failing_run_job = _fd._failing_run_job
_succeeding_run_job = _fd._succeeding_run_job
_CHAT = "slack:D0MAIN"


@pytest.fixture(autouse=True)
def _owner_seam(cron_owner):
    return cron_owner


class Router:
    """A real command that logs its stdin and exits with ``rc``."""

    def __init__(self, tmp_path: Path, *, rc: int = 0, sleep: float = 0):
        self.log = tmp_path / "router-calls.jsonl"
        script = tmp_path / "router.py"
        script.write_text(
            "import sys, time\n"
            f"time.sleep({sleep})\n"
            f"open({str(self.log)!r}, 'a', encoding='utf-8').write(sys.stdin.read() + '\\n')\n"
            f"sys.exit({rc})\n", encoding="utf-8")
        self.command = shlex.join([sys.executable, str(script)])

    def config(self, timeout: int = 30) -> dict:
        return {"cron": {"failure_route": {"command": self.command, "timeout": timeout}}}

    @property
    def calls(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_and_drain(job: dict) -> None:
    s.run_one_job(job)
    s.drain_delivery_queue(adapters={}, loop=None)


def _chats(run_env) -> list[str]:
    return [call["chat_id"] for call in run_env["send"]]


def test_failed_run_goes_to_the_command_not_the_chat(run_env, monkeypatch, tmp_path):
    router = Router(tmp_path)
    monkeypatch.setattr(s, "load_config", router.config)
    monkeypatch.setattr(s, "run_job", _failing_run_job())

    _run_and_drain({"id": "j1", "name": "scout", "deliver": _CHAT})

    assert run_env["send"] == []
    (call,) = router.calls
    assert (call["source"], call["job_id"], call["job_name"]) == ("cron", "j1", "scout")
    assert call["output_file"] == "/tmp/j1.txt"
    assert "scout" in call["text"] and "failed" in call["text"]
    assert run_env["finished"][-1][1]["delivery_outcome"] == "routed"


@pytest.mark.parametrize("router_args,timeout", [({"rc": 3}, 30), ({"sleep": 30}, 1)], ids=["exit-3", "timeout"])
def test_a_command_that_fails_leaves_the_chat_notice(run_env, monkeypatch, tmp_path, router_args, timeout):
    router = Router(tmp_path, **router_args)
    monkeypatch.setattr(s, "load_config", lambda: router.config(timeout))
    monkeypatch.setattr(s, "run_job", _failing_run_job())

    _run_and_drain({"id": "j2", "name": "scout", "deliver": _CHAT})

    assert _chats(run_env) == ["D0MAIN"]
    assert run_env["finished"][-1][1]["delivery_outcome"] != "routed"


def test_a_missing_command_or_a_bug_in_the_route_leaves_the_chat_notice(run_env, monkeypatch, tmp_path):
    missing = {"cron": {"failure_route": {"command": shlex.quote(str(tmp_path / "no-such-router"))}}}
    monkeypatch.setattr(s, "load_config", lambda: missing)
    monkeypatch.setattr(s, "run_job", _failing_run_job())
    s.run_one_job({"id": "j3", "name": "scout", "deliver": _CHAT, "no_agent": True})
    assert _chats(run_env) == ["D0MAIN"]

    def _bug(*_args, **_kwargs):
        raise KeyError("bug")

    monkeypatch.setattr(fr, "spawn_hook", _bug)
    s.run_one_job({"id": "j3", "name": "scout", "deliver": _CHAT, "no_agent": True})
    assert _chats(run_env) == ["D0MAIN", "D0MAIN"]


def test_a_successful_run_never_calls_the_command(run_env, monkeypatch, tmp_path):
    router = Router(tmp_path)
    monkeypatch.setattr(s, "load_config", router.config)
    monkeypatch.setattr(s, "run_job", _succeeding_run_job())

    _run_and_drain({"id": "j4", "name": "scout", "deliver": _CHAT})

    assert router.calls == []
    assert _chats(run_env) == ["D0MAIN"]


def test_a_job_with_local_failure_delivery_is_routed_too(run_env, monkeypatch, tmp_path):
    router = Router(tmp_path)
    monkeypatch.setattr(s, "load_config", router.config)
    monkeypatch.setattr(s, "run_job", _failing_run_job())

    _run_and_drain({"id": "j5", "name": "scout", "deliver": _CHAT, "failure_deliver": "local"})

    assert len(router.calls) == 1 and run_env["send"] == []


@pytest.mark.parametrize("rc,chats", [(0, []), (3, ["D0MAIN"])])
def test_a_run_that_raised_is_routed(run_env, monkeypatch, tmp_path, rc, chats):
    router = Router(tmp_path, rc=rc)
    monkeypatch.setattr(s, "load_config", router.config)

    def _raise(job, **_kw):
        raise RuntimeError("scheduler exploded")

    monkeypatch.setattr(s, "run_job", _raise)
    s.run_one_job({"id": "j6", "name": "scout", "deliver": _CHAT, "no_agent": True})

    assert len(router.calls) == 1
    assert _chats(run_env) == chats


_STDERR_SCRIPT = (
    "import sys\n"
    "print('progress ' * 100, file=sys.stderr)\n"
    "print('token ghp_' + 'a' * 36, file=sys.stderr)\n"
    "print('boom-cause', file=sys.stderr)\n"
    "sys.exit(7)\n")


@pytest.mark.parametrize("rc", [0, 3])
def test_script_stderr_reaches_the_command_and_never_the_chat(run_env, monkeypatch, tmp_path, rc):
    """A real failing script: the command reads the redacted end of its stderr, the chat none of it."""
    router = Router(tmp_path, rc=rc)
    monkeypatch.setattr(s, "load_config", router.config)
    scripts = s._get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "fail.py").write_text(_STDERR_SCRIPT, encoding="utf-8")

    s.run_one_job({"id": "j7", "name": "scout", "deliver": _CHAT, "no_agent": True, "script": "fail.py"})

    (call,) = router.calls
    assert call["text"].startswith("Cron 'scout' failed: Script exited with code 7, last stderr lines: ")
    assert call["text"].endswith("boom-cause")
    assert "ghp_" + "a" * 36 not in call["text"]
    assert len(call["text"]) < 400
    assert _chats(run_env) == ([] if rc == 0 else ["D0MAIN"])
    assert all("boom-cause" not in json.dumps(sent, default=str) for sent in run_env["send"])


@pytest.mark.parametrize("rc", [0, 3])
def test_provider_fallback_line_of_a_successful_run(monkeypatch, tmp_path, rc):
    router = Router(tmp_path, rc=rc)
    monkeypatch.setattr(s, "load_config", router.config)

    success, final, error, _kwargs = _fb._run(tmp_path, response="Morning brief: all green.", primary_fails=True)

    assert (success, error) == (True, None)
    (call,) = router.calls
    assert "anthropic/claude-sonnet-5" in call["text"]
    assert call["signature"] == "cron-provider-fallback:fb-test"
    if rc == 0:
        assert final == "Morning brief: all green."
    else:
        notice, _, rest = final.partition("\n\n")
        assert "anthropic/claude-sonnet-5" in notice and rest == "Morning brief: all green."


def test_a_refused_delivery_is_routed_without_a_second_chat(run_env, monkeypatch, tmp_path):
    """The platform refused a good report and there is no other chat: the command still hears of it."""
    from cron import delivery_outcome
    router = Router(tmp_path)
    monkeypatch.setattr(s, "load_config", router.config)
    monkeypatch.setattr(delivery_outcome, "_notice_lane", lambda _job: (None, None))
    monkeypatch.setattr(delivery_outcome, "_due_delivery_incident",
                        lambda _job, *, has_lane: "inc-1" if has_lane else None)

    delivery_outcome.record_delivery_result(
        {"id": "j8", "name": "scout", "deliver": _CHAT}, "exec-t", "transport refused")

    (call,) = router.calls
    assert call["job_id"] == "j8" and "transport refused" in call["text"]


@pytest.mark.parametrize("cfg,expected", [
    ({}, None),
    ({"cron": "oops"}, None),
    ({"cron": {"failure_route": {"command": "", "timeout": 180}}}, None),
    ({"cron": {"failure_route": {"command": 42}}}, None),
    ({"cron": {"failure_route": {"command": "r.py"}}}, fr.FailureRoute("r.py", 180)),
    ({"cron": {"failure_route": {"command": "r.py", "timeout": 0}}}, fr.FailureRoute("r.py", 180)),
    ({"cron": {"failure_route": {"command": "r.py", "timeout": 20}}}, fr.FailureRoute("r.py", 20)),
])
def test_config_shapes(cfg, expected):
    assert fr.configured_route(cfg) == expected


def test_the_default_config_has_no_route():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert fr.configured_route(DEFAULT_CONFIG) is None


@pytest.mark.parametrize("rc,sent", [(0, 0), (3, 1)])
def test_runs_cut_off_by_a_shutdown(monkeypatch, tmp_path, rc, sent):
    from tests.gateway import test_cron_interrupt_notification as interrupt
    from tests.gateway.restart_test_helpers import make_restart_runner
    router = Router(tmp_path, rc=rc)
    monkeypatch.setattr(s, "load_config", router.config)
    runner, adapter = make_restart_runner()
    interrupt._bind_notifier(runner)
    job = interrupt._telegram_job()

    with patch("cron.jobs.get_job", return_value=job), \
         patch("cron.scheduler._resolve_delivery_targets", return_value=[interrupt._telegram_target()]):
        asyncio.run(runner._notify_interrupted_cron_jobs([job["id"]]))

    (call,) = router.calls
    assert job["name"] in call["text"] and call["signature"] == fr.INTERRUPTED_SIGNATURE
    assert len(adapter.sent) == sent
