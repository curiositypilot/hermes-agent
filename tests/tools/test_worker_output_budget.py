"""Kanban worker inline budget (``tool_output.worker_max_bytes``, ``worker_file_read_max_chars``):
only the dispatcher-owned worker gets the smaller cap; chat, cron and delegate children keep the
normal limits. Real temp HERMES_HOME + config.yaml, real tool entry points."""

import json
from pathlib import Path

import pytest

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER

CONFIG = (
    "file_read_max_chars: 40000\n"
    "worker_file_read_max_chars: 16000\n"
    "tool_output:\n  max_bytes: 50000\n  worker_max_bytes: 10000\n"
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv(DELEGATED_CHILD_ENV_MARKER, raising=False)
    import tools.tool_output_limits as lim
    lim._reset_tool_output_limits_cache()
    yield hermes_home
    lim._reset_tool_output_limits_cache()


@pytest.fixture
def worker(home, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test_worker")
    return home


def test_budget_applies_only_to_dispatcher_owned_worker(home, monkeypatch):
    from tools.file_tools import _get_max_read_chars
    from tools.tool_output_limits import get_output_budget

    assert get_output_budget() == (50000, 50000)
    assert _get_max_read_chars() == 40000

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test_worker")
    assert get_output_budget() == (10000, 4000)
    assert _get_max_read_chars() == 16000

    # A delegate child inherits HERMES_KANBAN_TASK but is not the worker.
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
    assert get_output_budget() == (50000, 50000)
    assert _get_max_read_chars() == 40000


def test_unset_worker_keys_keep_todays_limits(home, monkeypatch):
    from tools.file_tools import _get_max_read_chars
    from tools.tool_output_limits import _reset_tool_output_limits_cache, get_output_budget

    (home / "config.yaml").write_text(
        "file_read_max_chars: 40000\ntool_output:\n  max_bytes: 20000\n", encoding="utf-8")
    _reset_tool_output_limits_cache()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test_worker")
    assert get_output_budget() == (20000, 20000)
    assert _get_max_read_chars() == 40000


def _stdout(n_rows: int) -> str:
    return "HEAD_MARK\n" + "".join(f"row_{i:05d} " + "x" * 90 + "\n" for i in range(n_rows)) + "TAIL_MARK\n"


def test_execute_code_stdout_honours_worker_budget_and_spills(worker):
    from tools.code_execution_tool import _truncate_stdout_text

    text = _stdout(300)  # ~30k: under chat's 50KB, over the worker's 10k
    out, meta = _truncate_stdout_text(text)
    assert meta["stdout_truncated"] is True
    assert len(out) < 4600
    assert out.startswith("HEAD_MARK") and out.rstrip().endswith("TAIL_MARK")
    spill = Path(meta["stdout_spill_path"])
    assert spill.read_text(encoding="utf-8") == text
    assert "read_file" in meta["warning"] and "search_files" in meta["warning"]

    # Under the worker cap: inline whole, no spill.
    small = _stdout(50)
    out, meta = _truncate_stdout_text(small)
    assert out == small and meta["stdout_truncated"] is False


def test_execute_code_stdout_unchanged_outside_worker(home):
    from tools.code_execution_tool import _truncate_stdout_text

    text = _stdout(300)
    out, meta = _truncate_stdout_text(text)
    assert out == text and meta["stdout_truncated"] is False


def _terminal_rows(task_id: str) -> dict:
    from tools.terminal_tool import terminal_tool
    return json.loads(terminal_tool(
        "python3 -c \"print('HEAD_MARK'); [print(f'row_{i:05d}', 'x'*90) for i in range(300)]; print('TAIL_MARK')\"",
        task_id=task_id))


@pytest.mark.platforms("linux")
def test_terminal_worker_gets_short_preview_with_spill_path(worker):
    r = _terminal_rows("t-worker-budget-1")
    assert r["exit_code"] == 0
    assert len(r["output"]) < 4600
    assert "HEAD_MARK" in r["output"] and "TAIL_MARK" in r["output"]
    full = Path(r["full_output_path"]).read_text(encoding="utf-8")
    assert "row_00150 " in full and "TAIL_MARK" in full
    assert "search_files" in r["truncation_note"]


@pytest.mark.platforms("linux")
def test_terminal_chat_limit_unchanged(home):
    r = _terminal_rows("t-worker-budget-2")
    assert r["exit_code"] == 0
    assert "full_output_path" not in r
    assert "row_00150 " in r["output"]


_SCRIPT_CALLS = """
import json
from hermes_tools import terminal, read_file
r = terminal("python3 -c \\"import json; print(json.dumps([{'i': i, 'x': 'x' * 90} for i in range(160)]))\\"")
rows = json.loads(r["output"])
f = read_file(BIG_FILE)
print("SCRIPT_TERMINAL", len(r["output"]), len(rows), "full_output_path" in r)
print("SCRIPT_READ", len(f.get("content", "")), "error" in f)
print("y" * 30000)
print("STDOUT_TAIL")
"""


@pytest.mark.platforms("linux")
def test_execute_code_script_tool_calls_keep_chat_limits_in_worker(worker, tmp_path, monkeypatch):
    """A script's terminal/read_file results go back to the script, not the model context: the
    worker budget must not cut them, while the script's own stdout still gets the preview."""
    from unittest.mock import patch

    from tools.code_execution_tool import execute_code
    from tools.code_kernel import shutdown_all_kernels

    monkeypatch.setenv("TERMINAL_ENV", "local")
    big = tmp_path / "big.txt"
    big.write_text("".join(f"line_{i:05d} " + "z" * 90 + "\n" for i in range(300)), encoding="utf-8")
    code = f"BIG_FILE = {str(big)!r}\n" + _SCRIPT_CALLS
    shutdown_all_kernels()
    try:
        with patch("tools.code_execution_tool._load_config",
                   return_value={"mode": "strict", "timeout": 60}):
            r = json.loads(execute_code(code, task_id="t-worker-budget-rpc"))
    finally:
        shutdown_all_kernels()
    assert r["status"] == "success", r
    out = r["output"]
    term = next(line for line in out.splitlines() if line.startswith("SCRIPT_TERMINAL"))
    assert term.split()[2:] == ["160", "False"], term  # ~16k JSON came back whole and parsed
    read = next(line for line in out.splitlines() if line.startswith("SCRIPT_READ"))
    assert int(read.split()[1]) > 16000 and read.split()[2] == "False", read
    assert len(out) < 4600 and "STDOUT_TAIL" in out  # the script's own stdout: worker preview

    from tools.code_execution_tool import build_execute_code_schema
    desc = build_execute_code_schema()["description"]
    assert "Over 50KB, output is head+tail cut" in desc  # scripts are told the chat cap
