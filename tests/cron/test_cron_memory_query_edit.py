"""hermes cron edit --memory-query stores the recall text and can clear it."""

import json
from types import SimpleNamespace

from cron.jobs import create_job, load_jobs
from hermes_cli.cron import cron_edit
from tools.cronjob_tools import CRONJOB_SCHEMA, cronjob


def _home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return create_job(prompt="original task", schedule="every 30m", name="digest")


def test_edit_sets_memory_query_and_prints_it(tmp_path, monkeypatch, capsys):
    job = _home(tmp_path, monkeypatch)
    assert cron_edit(SimpleNamespace(job_id=job["id"], memory_query="/no-recall")) == 0
    stored = load_jobs()
    assert stored[0]["memory_query"] == "/no-recall"
    assert stored[0]["prompt"] == "original task"
    assert "Memory query: /no-recall" in capsys.readouterr().out


def test_empty_string_clears_memory_query(tmp_path, monkeypatch):
    job = _home(tmp_path, monkeypatch)
    cronjob(action="update", job_id=job["id"], memory_query="/no-recall")
    cronjob(action="update", job_id=job["id"], memory_query="")
    assert load_jobs()[0].get("memory_query") is None


def test_editing_the_prompt_keeps_memory_query(tmp_path, monkeypatch):
    job = _home(tmp_path, monkeypatch)
    cronjob(action="update", job_id=job["id"], memory_query="who decides hardware")
    cronjob(action="update", job_id=job["id"], prompt="revised task")
    stored = load_jobs()[0]
    assert stored["prompt"] == "revised task"
    assert stored["memory_query"] == "who decides hardware"


def test_memory_query_stays_out_of_the_model_schema():
    assert "memory_query" not in CRONJOB_SCHEMA["parameters"]["properties"]


def test_formatted_job_echoes_the_query(tmp_path, monkeypatch):
    job = _home(tmp_path, monkeypatch)
    payload = json.loads(cronjob(action="update", job_id=job["id"], memory_query="/no-recall"))
    assert payload["success"] is True
    assert payload["job"]["memory_query"] == "/no-recall"
