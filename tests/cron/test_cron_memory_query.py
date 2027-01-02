"""A job's memory_query is what gets searched; the assembled prompt is not."""

import json
from types import SimpleNamespace

from cron.jobs import create_job, load_jobs, update_job
from cron.scheduler import _cron_memory_query, _run_agent_with_watchdog
from agent.turn_context import _memory_turn_start_and_prefetch


def test_query_text_replaces_the_prompt_and_an_extra_does_not_override_it():
    topic = "MB decided who makes technical decisions"
    job = {"prompt": "Check the lidar bracket", "memory_query": topic}
    assert _cron_memory_query(job, "EXTRA") == topic
    assert "Check the lidar bracket" not in _cron_memory_query(job, "EXTRA")
    plain = {"prompt": "Check the lidar bracket"}
    assert _cron_memory_query(plain, "EXTRA") == "Check the lidar bracket\n\nEXTRA"
    assert _cron_memory_query({"prompt": "Check the lidar bracket", "memory_query": "/no-recall"}) == "/no-recall"


def test_the_run_searches_the_query_not_the_assembled_prompt():
    seen = {}

    class _Agent:
        def run_conversation(self, prompt, *args, **kwargs):
            seen["prompt"] = prompt
            seen["memory_query"] = kwargs.get("memory_query")
            return {"final_response": "ok", "messages": []}

    topic = "MB decided who makes technical decisions"
    job = {"id": "j", "prompt": "Check the lidar bracket", "memory_query": topic,
           "schedule": {"kind": "interval"}}
    _run_agent_with_watchdog(
        _Agent(), "ASSEMBLED:\nCheck the lidar bracket", job, "j", "bracket", "task", None,
        memory_query=_cron_memory_query(job),
    )
    assert seen["prompt"].startswith("ASSEMBLED:")
    assert seen["memory_query"] == topic
    assert "ASSEMBLED" not in seen["memory_query"]


class _Memory:
    def __init__(self):
        self.prefetched = []
        self.skipped = 0
        self.started = []

    def on_turn_start(self, turn, message, **kwargs):
        self.started.append(message)

    def skip_prefetch(self):
        self.skipped += 1

    def prefetch_all(self, query, *, session_id=""):
        self.prefetched.append(query)
        return "hit"


def _agent():
    return SimpleNamespace(_memory_manager=_Memory(), _user_turn_count=1, session_id="s")


def test_no_recall_makes_no_memory_search_and_a_query_replaces_the_prompt():
    prompt = "Write the daily digest from these private notes about the rover."
    agent = _agent()
    _memory_turn_start_and_prefetch(agent, prompt, None, "", memory_query="/no-recall")
    assert agent._memory_manager.prefetched == []
    assert agent._memory_manager.skipped == 1
    assert prompt not in agent._memory_manager.started

    agent = _agent()
    topic = "MB decided who makes technical decisions"
    _memory_turn_start_and_prefetch(agent, prompt, None, "", memory_query=topic)
    assert agent._memory_manager.prefetched == [topic]
    assert prompt not in agent._memory_manager.prefetched


def test_jobs_json_key_survives_an_unrelated_save(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    job = create_job(prompt="backup the repo", schedule="every 30m", name="git-backup")
    path = home / "cron" / "jobs.json"
    data = json.loads(path.read_text())
    data["jobs"][0]["memory_query"] = "/no-recall"
    path.write_text(json.dumps(data))
    update_job(job["id"], {"name": "git-backup-renamed"})
    stored = load_jobs()
    assert stored[0]["memory_query"] == "/no-recall"
    assert stored[0]["name"] == "git-backup-renamed"
