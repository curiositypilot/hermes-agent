"""Local test-command completion gate (``completion_contract = "test:<cmd>"``).

A card whose contract is ``test:<cmd>`` cannot reach ``done`` or ``review``
until ``<cmd>`` exits 0 in the card's workspace. The command runs outside any
SQLite transaction; the receipt is persisted by the lifecycle owner under the
same ownership snapshot as the terminal write
(:mod:`hermes_cli.kanban_pr_acceptance_store`).

:func:`resolve_test_command` is the create-time default for repo workspaces
(``dir:``/``worktree:`` with no explicit contract). It is stdlib-only so the
filing preflight script can import it without pulling in the kanban DB.

A bare ``python``/``python3 -m pytest`` is rewritten before spawn. The worker's
runtime venv has no pytest, so that command fails before a test starts.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Optional

TEST_PREFIX = "test:"
TAIL_LINES = 40
TIMEOUT_SECONDS = 3600
HERMES_TEST_FILE = ".hermes-test"
_NPM_PLACEHOLDER = 'echo "Error: no test specified"'
_MAKE_TEST = re.compile(r"^test\s*:(?!=)", re.MULTILINE)
# argv[0] with no slash: python, python3, or python3.N. Not python3.N.M.
_BARE_PYTHON = re.compile(r"^(?:python|python3(?:\.\d+)?)$")
# Compound shell and redirects stay unchanged; shlex would hide them.
_SHELL_META = ("&&", "||", ";", "|", ">", "<", "`", "$(")
_UV_PYTEST_ARGS = ("run", "--no-project", "--with", "pytest", "python")
_UV_PYTEST_FORM = "uv " + " ".join(_UV_PYTEST_ARGS)
_NO_PYTEST_LAUNCHER = (
    "bare pytest command was not run: no workspace venv python "
    "(.venv/bin/python or venv/bin/python) and no uv launcher"
)


def _workspace_venv_python(root: Path) -> Optional[str]:
    """Absolute ``.venv`` then ``venv`` python, or None.

    Absolute: the command runs in a linked worktree, which has no venv of its own.
    """
    return next(
        (
            str(root.resolve() / name / "bin" / "python")
            for name in (".venv", "venv")
            if (root / name / "bin" / "python").exists()
        ),
        None,
    )


def _resolve_uv() -> Optional[str]:
    """The user's uv (PATH, then ``~/.local/bin``), else the one PM installed.

    PM's uv is on no ambient PATH, so without the last step a machine whose only
    uv is the managed one is refused as having no launcher.
    """
    from hermes_platform.resolver import locate_command
    from hermes_platform.resolver.known_dirs import user_local_bin

    found = locate_command("uv", known_dirs=user_local_bin()).command
    if found:
        return str(Path(found[0]).resolve())
    import pm

    managed = pm.uv_launcher("uv")
    return str(managed) if managed else None


def _rewrite_bare_pytest(command: str, workspace: Path) -> tuple[str, Optional[str]]:
    """Rewrite a bare ``python -m pytest``, or leave ``command`` unchanged.

    Returns ``(command, refusal)``. ``refusal`` is set only when the command
    is a bare pytest invocation and neither a workspace venv nor uv exists;
    the caller must not spawn the runtime interpreter.
    """
    if any(token in command for token in _SHELL_META):
        return command, None
    try:
        argv = shlex.split(command)
    except ValueError:
        return command, None
    if (
        len(argv) < 3
        or not _BARE_PYTHON.fullmatch(argv[0])
        or argv[1:3] != ["-m", "pytest"]
    ):
        return command, None
    # Swap only the interpreter token and keep the original remainder: the
    # shell must still expand ~, globs and $VAR (re-quoting would freeze them).
    stripped = command.lstrip()
    remainder = stripped[len(argv[0]):]
    if not stripped.startswith(argv[0]) or not remainder[:1].isspace():
        return command, None
    venv_python = _workspace_venv_python(workspace)
    if venv_python:
        return shlex.quote(venv_python) + remainder, None
    uv = _resolve_uv()
    if not uv:
        return command, _NO_PYTEST_LAUNCHER
    return " ".join([shlex.quote(uv), *_UV_PYTEST_ARGS]) + remainder, None


def is_test_contract(value: Optional[str]) -> bool:
    return isinstance(value, str) and value.startswith(TEST_PREFIX)


def test_command(contract: str) -> str:
    return contract[len(TEST_PREFIX):].strip()


def resolve_test_command(repo: Optional[str | os.PathLike]) -> Optional[str]:
    """The repo's test command, or None. Order: ``.hermes-test`` (first
    non-blank, non-comment line), Makefile ``test`` target, pyproject pytest
    config, package.json ``scripts.test``."""
    if not repo:
        return None
    root = Path(repo).expanduser()
    if not root.is_dir():
        return None
    marker = root / HERMES_TEST_FILE
    if marker.is_file():
        for line in _read(marker).splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    for name in ("Makefile", "makefile", "GNUmakefile"):
        if (root / name).is_file() and _MAKE_TEST.search(_read(root / name)):
            return "make test"
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and "[tool.pytest" in _read(pyproject):
        # Runtime venv has no pytest; a bare interpreter is the failing command.
        venv_python = _workspace_venv_python(root)
        return f"{venv_python or _UV_PYTEST_FORM} -m pytest -q"
    package = root / "package.json"
    if package.is_file():
        try:
            script = (json.loads(_read(package)).get("scripts") or {}).get("test")
        except (ValueError, AttributeError):
            script = None
        if isinstance(script, str) and script.strip() and _NPM_PLACEHOLDER not in script:
            return "npm test"
    return None


def default_contract(workspace_kind: Optional[str], workspace_path: Optional[str]) -> Optional[str]:
    """``test:<cmd>`` for a repo workspace whose test command resolves, else None."""
    if workspace_kind not in {"dir", "worktree"}:
        return None
    command = resolve_test_command(workspace_path)
    return TEST_PREFIX + command if command else None


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def run_test_contract(
    contract: str, workspace: Optional[str], task_id: Optional[str] = None, *, refused: Optional[str] = None,
) -> dict:
    """Run the contract's command in ``workspace``; return the receipt.

    ``task_id`` is exported as ``HERMES_KANBAN_TASK`` so a command can find the
    card's own state (the repo gate finds its post-merge trial worktree) even
    when a CLI or orchestrator, not the worker, completes the card.
    ``refused``: why the command must not run at all; the receipt then fails with that text.

    The receipt is what lands in run metadata ``tests`` and the ``test_gate``
    event: command, cwd, exit_code (None when it never ran or timed out),
    duration and the last ``TAIL_LINES`` lines of combined output (redacted).
    """
    command = test_command(contract)
    receipt: dict = {"kind": "test_gate", "ok": False, "command": command, "cwd": workspace,
                     "exit_code": None, "duration_s": 0.0, "tail": ""}
    if refused:
        receipt["tail"] = refused
        return receipt
    if not command:
        receipt["tail"] = "completion contract test: has an empty command"
        return receipt
    wp = Path(workspace).expanduser() if workspace else None
    if wp is None or not wp.is_dir():
        receipt["tail"] = f"workspace {workspace or '(none)'} does not exist; the test gate needs the worker's checkout"
        return receipt
    # Bare python -m pytest hits the runtime venv, which has no pytest.
    command, refusal = _rewrite_bare_pytest(command, wp)
    receipt["command"] = command
    if refusal:
        receipt["tail"] = refusal
        return receipt
    from hermes_cli._subprocess_compat import IS_WINDOWS, windows_hide_flags

    # Own process group (POSIX) so a timeout kills the whole test tree, never ours.
    # detached-spawn: ok — awaited here; a timeout kills the whole group.
    group_kw: dict = {"creationflags": windows_hide_flags()} if IS_WINDOWS else {"process_group": 0}
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command, shell=True, cwd=str(wp), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, "HERMES_KANBAN_TASK": task_id} if task_id else None, **group_kw,
        )
    except OSError as exc:
        receipt["tail"] = f"could not start test command: {exc}"
        return receipt
    try:
        out, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        receipt["exit_code"] = proc.returncode
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, _ = proc.communicate()
        out = (out or b"") + f"\n[test gate] timed out after {TIMEOUT_SECONDS}s\n".encode()
    receipt["duration_s"] = round(time.monotonic() - started, 2)
    receipt["tail"] = _tail(out or b"")
    receipt["ok"] = receipt["exit_code"] == 0
    return receipt


def _kill_group(proc: subprocess.Popen) -> None:
    from hermes_cli._subprocess_compat import kill_process_tree

    kill_process_tree(proc)


def _tail(output: bytes) -> str:
    text = "\n".join(output.decode("utf-8", errors="replace").splitlines()[-TAIL_LINES:])
    try:
        from agent.redact import redact_sensitive_text
    except ImportError:  # pragma: no cover - agent package always ships with hermes_cli
        return text
    return redact_sensitive_text(text, force=True)


def refusal_detail(receipt: dict) -> str:
    code = receipt.get("exit_code")
    status = "did not run" if code is None else f"exited {code}"
    return (f"Test gate refused: `{receipt.get('command')}` {status} in {receipt.get('cwd')}. "
            f"The card stays in-flight; fix the failures and retry. Last output:\n{receipt.get('tail', '')}")
