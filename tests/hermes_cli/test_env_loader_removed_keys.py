"""A key deleted from the launch ``.env`` stops being used without a restart.

A load only sets what the file defines, so a deleted ``ANTHROPIC_API_KEY`` stayed in the gateway's
``os.environ`` and in the launch env frozen for multi-profile hosting, and reached every turn and Kanban
worker until a restart.
"""

import os

import pytest

from hermes_cli import env_loader
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.env_loader import load_hermes_dotenv
from tui_gateway import launch_profile_policy as policy

KEY = "ANTHROPIC_API_KEY"


@pytest.fixture
def home(tmp_path, monkeypatch):
    from agent import secret_scope

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(policy, "_snapshot", None)
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None)
    yield home
    secret_scope.set_multiplex_active(False)


def _load(home, text):
    (home / ".env").write_text(text, encoding="utf-8")
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)


@pytest.mark.parametrize("multiplex", [True, False])
def test_removed_key_leaves_the_environ_and_the_frozen_launch_env(home, monkeypatch, multiplex):
    monkeypatch.setenv("SHELL_ONLY_API_KEY", "from-shell")
    monkeypatch.delenv("REPLACED_API_KEY", raising=False)
    _load(home, f"{KEY}=first\nREPLACED_API_KEY=from-file\nKEPT_SETTING=1\n")
    if multiplex:
        policy.activate_multi_profile_hosting()
    _load(home, f"{KEY}=rotated\nREPLACED_API_KEY=from-file\nKEPT_SETTING=1\n")  # the frozen env still holds "first"
    monkeypatch.setenv("REPLACED_API_KEY", "set-by-someone-else")

    _load(home, "KEPT_SETTING=1\n")

    scope = policy.launch_secret_scope(home)
    assert KEY not in os.environ
    assert KEY not in scope
    assert os.environ["REPLACED_API_KEY"] == "set-by-someone-else"
    assert scope["SHELL_ONLY_API_KEY"] == os.environ["SHELL_ONLY_API_KEY"] == "from-shell"
    assert scope["KEPT_SETTING"] == "1"


@pytest.mark.parametrize("launch, after", [("from-shell", "from-shell"), ("first", None)])
def test_removed_key_gives_back_only_a_value_dotenv_never_held(home, monkeypatch, launch, after):
    """A different launch value comes back, as after a restart. One equal to the ``.env`` line was inherited
    from a parent that loaded the file, so it goes with the line, even after a rotation."""
    monkeypatch.setenv(KEY, launch)
    _load(home, f"{KEY}=first\n")
    policy.activate_multi_profile_hosting()
    _load(home, f"{KEY}=rotated\n")

    _load(home, "\n")

    assert os.environ.get(KEY) == after
    assert policy.launch_secret_scope(home).get(KEY) == after


def test_removed_key_misses_the_next_scope_and_worker_without_a_reload(home, monkeypatch, tmp_path):
    spawned = {}

    class _Proc:
        pid = 4321

    def _popen(_cmd, **kwargs):
        spawned.update(kwargs["env"])
        return _Proc()

    monkeypatch.setattr("subprocess.Popen", _popen)
    monkeypatch.setattr(kbd, "_retag_legacy_worker_sessions", lambda _root: None)
    monkeypatch.setattr(kb, "worker_logs_dir", lambda board=None: tmp_path / "logs")
    task = kb.Task(
        id="t_1", title="t", body=None, assignee="default", status="in_progress", priority=0, created_by=None,
        created_at=0, started_at=None, completed_at=None, workspace_kind="scratch", workspace_path=None,
        claim_lock=None, claim_expires=None, tenant=None)
    _load(home, f"{KEY}=dead\nTERMINAL_TIMEOUT=77\n")

    (home / ".env").write_text("\n", encoding="utf-8")
    kbd._default_spawn(task, str(tmp_path))

    assert spawned and KEY not in spawned
    assert KEY not in policy.launch_secret_scope(home)
    assert os.environ["TERMINAL_TIMEOUT"] == "77"  # left to the next load, which re-bridges config.yaml
