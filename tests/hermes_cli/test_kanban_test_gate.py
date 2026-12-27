"""Test-command completion gate: ``completion_contract = "test:<cmd>"``.

Real SQLite + real subprocesses in a temp workspace; the contract is that a
card's terminal transition (done, review) happens only when the declared
command exits 0 in that card's workspace, and the receipt rides the run.
"""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_pr_acceptance import validate_contract
from hermes_cli.kanban_test_gate import TAIL_LINES, resolve_test_command


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    kb.init_db()
    repo = tmp_path / "repo"
    repo.mkdir()
    with connect() as conn:
        yield conn, repo


def _claimed(conn, repo, contract):
    tid = kb.create_task(conn, title="gated", assignee="default", workspace_kind="dir",
                         workspace_path=str(repo), completion_contract=contract)
    return tid, kb.claim_task(conn, tid).current_run_id


def _run_metadata(conn, run_id):
    row = conn.execute("SELECT metadata FROM task_runs WHERE id=?", (run_id,)).fetchone()
    return json.loads(row["metadata"]) if row["metadata"] else {}


@pytest.mark.parametrize("value, expected", [
    (None, "local-only"),
    ("local-only", "local-only"),
    ("test:true", "test:true"),
    ("test:  make test  ", "test:make test"),
    ("acme/repo", "acme/repo"),
    ("https://github.com/acme/repo/pull/7", "https://github.com/acme/repo/pull/7"),
])
def test_validate_contract_accepts(value, expected):
    assert validate_contract(value) == expected


@pytest.mark.parametrize("value", ["test:", "test:   ", "test:a\nb", "tests:true", "nonsense"])
def test_validate_contract_rejects(value):
    with pytest.raises(ValueError):
        validate_contract(value)


@pytest.mark.platforms("linux")
def test_failing_command_refuses_completion_with_tail_and_keeps_run_open(board):
    conn, repo = board
    script = "; ".join(f"echo line{i}" for i in range(60)) + "; echo boom >&2; exit 3"
    tid, run_id = _claimed(conn, repo, "test:" + script)

    assert kb.complete_task(conn, tid, summary="claims done", expected_run_id=run_id) is False

    task = kb.get_task(conn, tid)
    assert task.status == "running" and task.current_run_id == run_id
    assert "exited 3" in task.last_failure_error and "boom" in task.last_failure_error
    receipt = _run_metadata(conn, run_id)["tests"]
    assert receipt["exit_code"] == 3 and receipt["ok"] is False
    assert receipt["cwd"] == str(repo)
    tail = receipt["tail"].splitlines()
    assert len(tail) == TAIL_LINES and tail[-1] == "boom" and "line0" not in tail
    kinds = [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (tid,))]
    assert "test_gate" in kinds and "completed" not in kinds


@pytest.mark.platforms("linux")
def test_passing_command_runs_in_workspace_and_lands_receipt_on_closed_run(board):
    conn, repo = board
    (repo / "marker").write_text("x")
    tid, run_id = _claimed(conn, repo, "test:test -f marker && echo green")

    assert kb.complete_task(conn, tid, summary="done", metadata={"k": 1}, expected_run_id=run_id)

    task = kb.get_task(conn, tid)
    assert task.status == "done"
    meta = _run_metadata(conn, run_id)
    assert meta["k"] == 1
    assert meta["tests"]["exit_code"] == 0 and meta["tests"]["tail"] == "green"


@pytest.mark.platforms("linux")
def test_request_review_is_gated_by_the_same_command(board):
    conn, repo = board
    tid, run_id = _claimed(conn, repo, "test:echo red; exit 1")
    ok, reason = kb.request_review(conn, tid, summary="ready", expected_run_id=run_id, with_reason=True)
    assert ok is False and "exited 1" in reason and "red" in reason
    assert kb.get_task(conn, tid).status == "running"

    tid2, run2 = _claimed(conn, repo, "test:true")
    ok, reason = kb.request_review(conn, tid2, summary="ready", expected_run_id=run2, with_reason=True)
    assert ok is True, reason
    assert kb.get_task(conn, tid2).status == "review"
    assert _run_metadata(conn, run2)["tests"]["exit_code"] == 0


@pytest.mark.platforms("linux")
def test_receipt_keeps_implementer_tests(board):
    conn, repo = board
    implementer_tests = ["true -> ok"]
    tid, run_id = _claimed(conn, repo, "test:true")
    assert kb.complete_task(conn, tid, summary="done", metadata={"tests": implementer_tests},
                            expected_run_id=run_id)
    meta = _run_metadata(conn, run_id)
    assert meta["tests"] == implementer_tests
    assert meta["test_gate"]["kind"] == "test_gate" and meta["test_gate"]["exit_code"] == 0

    tid2, run2 = _claimed(conn, repo, "test:true")
    ok, reason = kb.request_review(conn, tid2, summary="ready", metadata={"tests": implementer_tests},
                                   expected_run_id=run2, with_reason=True)
    assert ok is True, reason
    meta = _run_metadata(conn, run2)
    assert meta["tests"] == implementer_tests
    assert meta["test_gate"]["kind"] == "test_gate" and meta["test_gate"]["exit_code"] == 0


@pytest.mark.platforms("linux")
def test_prior_receipt_in_tests_is_replaced_by_the_latest_attempt(board):
    conn, repo = board
    tid, run_id = _claimed(conn, repo, "test:test -f marker")
    assert kb.complete_task(conn, tid, summary="early", expected_run_id=run_id) is False
    refused = _run_metadata(conn, run_id)
    assert refused["tests"]["ok"] is False and refused["test_gate"]["ok"] is False

    (repo / "marker").write_text("x")
    assert kb.complete_task(conn, tid, summary="done", expected_run_id=run_id)
    meta = _run_metadata(conn, run_id)
    assert meta["tests"]["ok"] is True and meta["tests"]["exit_code"] == 0
    assert meta["test_gate"]["ok"] is True and meta["test_gate"]["exit_code"] == 0


@pytest.mark.platforms("linux")
def test_kanban_complete_tool_surfaces_the_refusal_tail(board, monkeypatch):
    from tools import kanban_tools

    conn, repo = board
    tid, run_id = _claimed(conn, repo, "test:echo failing-assert; false")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setattr(kanban_tools, "_worker_run_id", lambda _tid: run_id)
    out = json.loads(kanban_tools._handle_complete({"summary": "done"}))
    assert "failing-assert" in json.dumps(out) and "Test gate refused" in json.dumps(out)
    assert kb.get_task(conn, tid).status == "running"


@pytest.mark.platforms("linux")
def test_timed_out_command_is_killed_and_refused(tmp_path, monkeypatch):
    from hermes_cli import kanban_test_gate

    monkeypatch.setattr(kanban_test_gate, "TIMEOUT_SECONDS", 1)
    receipt = kanban_test_gate.run_test_contract("test:echo started; sleep 30", str(tmp_path))
    assert receipt["ok"] is False and receipt["exit_code"] is None
    assert receipt["duration_s"] < 15
    assert "started" in receipt["tail"] and "timed out" in receipt["tail"]


def test_resolve_test_command_order(tmp_path):
    assert resolve_test_command(tmp_path) is None
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": 'echo "Error: no test specified" && exit 1'}}))
    assert resolve_test_command(tmp_path) is None
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "vitest run"}}))
    assert resolve_test_command(tmp_path) == "npm test"
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    resolved = resolve_test_command(tmp_path)
    assert resolved is not None
    assert resolved.endswith("-m pytest -q")
    # A bare-interpreter fallback (python3 -m pytest -q) fails this assertion.
    head = shlex.split(resolved)[0]
    assert "/" in head or not re.fullmatch(r"python3(?:\.\d+)?|python", head)
    assert resolved == "uv run --no-project --with pytest python -m pytest -q"
    (tmp_path / "Makefile").write_text("build:\n\ttrue\ntest: build\n\ttrue\n")
    assert resolve_test_command(tmp_path) == "make test"
    (tmp_path / ".hermes-test").write_text("# comment\n\nscripts/run_tests.sh tests/x\n")
    assert resolve_test_command(tmp_path) == "scripts/run_tests.sh tests/x"


def test_repo_workspace_defaults_to_resolved_test_contract(board, tmp_path):
    conn, repo = board
    (repo / ".hermes-test").write_text("true\n")
    default = kb.create_task(conn, title="d", workspace_kind="dir", workspace_path=str(repo))
    explicit = kb.create_task(conn, title="e", workspace_kind="dir", workspace_path=str(repo),
                              completion_contract="local-only")
    scratch = kb.create_task(conn, title="s")
    bare = tmp_path / "bare"
    bare.mkdir()
    unresolved = kb.create_task(conn, title="u", workspace_kind="dir", workspace_path=str(bare))
    assert kb.get_task(conn, default).completion_contract == "test:true"
    assert kb.get_task(conn, explicit).completion_contract == "local-only"
    assert kb.get_task(conn, scratch).completion_contract == "local-only"
    assert kb.get_task(conn, unresolved).completion_contract == "local-only"


def test_task_id_is_exported_to_the_command(tmp_path):
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract("test:echo id=$HERMES_KANBAN_TASK", str(tmp_path),
                                                 task_id="t_abc")
    assert receipt["ok"] and "id=t_abc" in receipt["tail"]


# The recorded failure: python3 -m pytest … in a venv with no pytest.
_BARE_PYTEST = (
    "python3 -m pytest /home/humansimulacrum/.hermes/workspace/dashboards/tests -q"
)


def _exe(path: Path, script: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script)
    path.chmod(0o755)
    return path


def _sh(path: Path, body: str) -> Path:
    return _exe(path, "#!/bin/sh\n" + body)


@pytest.mark.platforms("linux")
def test_bare_pytest_rewrites_to_uv_not_the_runtime_interpreter(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    py_marker = tmp_path / "python3.ran"
    uv_argv = tmp_path / "uv.argv"
    _sh(
        bin_dir / "python3",
        "echo 'No module named pytest' >&2\n"
        f"printf ran > {shlex.quote(str(py_marker))}\n"
        "exit 1\n",
    )
    _sh(
        bin_dir / "uv",
        f"printf '%s\\n' \"$@\" > {shlex.quote(str(uv_argv))}\nexit 0\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract("test:" + _BARE_PYTEST, str(workspace))
    assert receipt["ok"] is True
    assert not py_marker.exists()
    argv = uv_argv.read_text().splitlines()
    assert argv[:7] == [
        "run", "--no-project", "--with", "pytest", "python", "-m", "pytest",
    ]
    assert argv[7:] == [
        "/home/humansimulacrum/.hermes/workspace/dashboards/tests",
        "-q",
    ]
    assert "run --no-project --with pytest python -m pytest" in receipt["command"]
    assert "No module named pytest" not in receipt["tail"]


@pytest.mark.platforms("linux")
def test_absolute_interpreter_is_not_rewritten(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    uv_marker = tmp_path / "uv.ran"
    interp_marker = tmp_path / "interp.ran"
    interp = _sh(
        tmp_path / "abs-python",
        f"printf ran > {shlex.quote(str(interp_marker))}\nexit 0\n",
    )
    _sh(bin_dir / "uv", f"printf ran > {shlex.quote(str(uv_marker))}\nexit 0\n")
    monkeypatch.setenv("PATH", str(bin_dir))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    command = f"{interp} -m pytest tests -q"
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract("test:" + command, str(workspace))
    assert receipt["ok"] is True
    assert interp_marker.is_file()
    assert not uv_marker.exists()
    assert receipt["command"] == command


@pytest.mark.platforms("linux")
def test_workspace_venv_python_is_used_instead_of_uv(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    uv_marker = tmp_path / "uv.ran"
    venv_marker = tmp_path / "venv.ran"
    _sh(bin_dir / "uv", f"printf ran > {shlex.quote(str(uv_marker))}\nexit 0\n")
    _sh(bin_dir / "python3", "echo 'No module named pytest' >&2\nexit 1\n")
    workspace = tmp_path / "ws"
    _sh(
        workspace / "venv" / "bin" / "python",
        f"printf ran > {shlex.quote(str(venv_marker))}\nexit 0\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir))
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract(
        "test:python3 -m pytest tests -q", str(workspace),
    )
    expected = str(workspace.resolve() / "venv" / "bin" / "python")
    assert receipt["ok"] is True
    assert receipt["command"] == f"{expected} -m pytest tests -q"
    assert venv_marker.is_file()
    assert not uv_marker.exists()


@pytest.mark.platforms("linux")
def test_bare_pytest_without_launcher_does_not_run_interpreter(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    py_marker = tmp_path / "python3.ran"
    _sh(
        bin_dir / "python3",
        "echo 'No module named pytest' >&2\n"
        f"printf ran > {shlex.quote(str(py_marker))}\n"
        "exit 1\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("pm.uv_launcher", lambda name: None)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract(
        "test:python3 -m pytest tests -q", str(workspace),
    )
    assert receipt["ok"] is False
    assert receipt["exit_code"] is None
    assert "uv" in receipt["tail"] and "launcher" in receipt["tail"]
    assert "No module named pytest" not in receipt["tail"]
    assert not py_marker.exists()


@pytest.mark.platforms("linux")
def test_bare_pytest_uses_the_managed_uv_when_the_user_has_none(tmp_path, monkeypatch):
    # PM's uv is on no ambient PATH; looking only there refused a machine that had one.
    argv_out = tmp_path / "argv"
    managed = _argv_recorder(tmp_path / "store" / "uv", argv_out)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("pm.uv_launcher", lambda name: managed)
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract("test:python3 -m pytest tests -q", str(tmp_path))
    assert receipt["ok"] is True, receipt["tail"]
    assert receipt["command"].startswith(f"{managed} run ")
    assert argv_out.read_text().splitlines()[-4:] == ["-m", "pytest", "tests", "-q"]


def test_non_pytest_python_is_not_rewritten(tmp_path):
    from hermes_cli.kanban_test_gate import _rewrite_bare_pytest

    for command in (
        "python3 -c 'import sys'",
        "python3 tests/run.py",
        "python script.py",
        "cd tests && python3 -m pytest -q",
        "python3 -m pytest tests -q | cat",
        "python3 -m pytest 'unterminated",
    ):
        rewritten, refusal = _rewrite_bare_pytest(command, tmp_path)
        assert rewritten == command
        assert refusal is None


def test_resolve_test_command_uses_absolute_venv_python(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    for name in (".venv", "venv"):
        path = tmp_path / name / "bin" / "python"
        path.parent.mkdir(parents=True)
        path.write_text("")
    expected = str(tmp_path.resolve() / ".venv" / "bin" / "python")
    assert resolve_test_command(tmp_path) == f"{expected} -m pytest -q"


def _argv_recorder(path: Path, out: Path) -> Path:
    return _sh(path, f"printf '%s\\n' \"$@\" > {shlex.quote(str(out))}\nexit 0\n")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("launcher", ["uv", "venv"])
def test_rewrite_keeps_shell_expansion_of_tilde_glob_and_var(tmp_path, monkeypatch, launcher):
    # Re-quoting the arguments froze ~, globs and $VAR: pytest got literal
    # '~/suite' and exited 4 "no tests ran".
    home = tmp_path / "home"
    (home / "suite").mkdir(parents=True)
    workspace = tmp_path / "ws"
    for name in ("test_a.py", "test_b.py"):
        _exe(workspace / "tests" / name, "")
    argv_out = tmp_path / "argv"
    bin_dir = tmp_path / "bin"
    if launcher == "uv":
        _argv_recorder(bin_dir / "uv", argv_out)
        prefix = ["run", "--no-project", "--with", "pytest", "python"]
    else:
        _argv_recorder(workspace / ".venv" / "bin" / "python", argv_out)
        prefix = []
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SUITE_DIR", str(home / "suite"))
    from hermes_cli import kanban_test_gate

    receipt = kanban_test_gate.run_test_contract(
        "test:python3 -m pytest ~/suite tests/test_*.py $SUITE_DIR -q", str(workspace),
    )
    assert receipt["ok"] is True, receipt["tail"]
    assert argv_out.read_text().splitlines() == [
        *prefix, "-m", "pytest", str(home / "suite"),
        "tests/test_a.py", "tests/test_b.py", str(home / "suite"), "-q",
    ]
    assert receipt["command"].endswith(" -m pytest ~/suite tests/test_*.py $SUITE_DIR -q")


def test_quoted_interpreter_token_is_left_unchanged(tmp_path):
    from hermes_cli.kanban_test_gate import _rewrite_bare_pytest

    for command in ('"python3" -m pytest tests -q', "python3'' -m pytest tests -q"):
        assert _rewrite_bare_pytest(command, tmp_path) == (command, None)
