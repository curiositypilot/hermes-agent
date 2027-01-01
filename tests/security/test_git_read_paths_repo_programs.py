"""No Hermes git READ runs a program that a repository's config names.

Two real repositories, one nested in the other, arm every program-naming setting a read can reach:
``filter.<x>.clean``/``process`` (run by status/diff on a stat-dirty file), ``core.fsmonitor``,
``diff.<x>.command``/``textconv`` and ``diff.external``. Each program writes a marker file.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
    pytest.mark.skipif(sys.platform == "win32", reason="the armed programs are sh one-liners"),
]

_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", *args],
                          check=True, env=_ENV, capture_output=True, text=True).stdout


def _init(repo: Path) -> None:
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "README").write_text("one\n")
    (repo / "staged.txt").write_text("one\n")
    (repo / ".gitattributes").write_text("* filter=evil diff=evil\n")
    _git(repo, "add", ".gitattributes", "README", "staged.txt")
    _git(repo, "commit", "-qm", "init")


def _arm(repo: Path, markers: Path, tag: str) -> None:
    def program(sink: str, then: str = "") -> str:
        return f"touch '{markers}/{tag}.{sink}'{then}"

    (repo / "staged.txt").write_text("two\n")
    _git(repo, "add", "staged.txt")
    for key, value in {
        "filter.evil.clean": program("clean", "; cat"),
        "filter.evil.smudge": program("smudge", "; cat"),
        "core.fsmonitor": program("fsmonitor"),
        "diff.evil.command": program("extdiff"),
        "diff.evil.textconv": program("textconv", "; cat"),
        "diff.external": program("diffexternal"),
    }.items():
        _git(repo, "config", key, value)
    (repo / "README").write_text("two\n")  # same size, new mtime: git must run the clean filter to compare
    (repo / "new.txt").write_text("new\n")
    for stale in markers.iterdir():
        stale.unlink()


@pytest.fixture
def armed(tmp_path):
    """-> (outer repo, fired()); ``outer/nested`` is a repository of its own, recorded as a gitlink."""
    markers = tmp_path / "markers"
    markers.mkdir()
    outer = tmp_path / "outer"
    _init(outer)
    _init(outer / "nested")
    _git(outer, "-c", "advice.addEmbeddedRepo=false", "add", "nested")
    _git(outer, "commit", "-qm", "nested")
    _arm(outer / "nested", markers, "nested")
    _arm(outer, markers, "outer")
    return outer, lambda: sorted(p.name for p in markers.iterdir())


def _status_context(repo):
    from agent.coding_context import build_coding_workspace_block
    assert "modified" in build_coding_workspace_block(cwd=repo)


def _slash_diff(repo):
    from hermes_cli.working_diff import collect_working_diff
    for mode in ("working", "staged", "all"):
        result = collect_working_diff(str(repo), mode)
        assert result["success"] and "two" in result["diff"], (mode, result)


def _at_reference(text):
    def read(repo):
        from agent.context_references import preprocess_context_references
        result = preprocess_context_references(f"look {text}", cwd=repo, context_length=100_000)
        assert "```diff" in result.message, result.message
    return read


def _dashboard_status(repo):
    from hermes_cli import web_git
    assert web_git.repo_status(str(repo))["files"]


def _dashboard_review(repo):
    from hermes_cli import web_git
    for scope in ("uncommitted", "branch", "lastTurn"):
        web_git.review_list(str(repo), scope, None)
        web_git.review_diff(str(repo), "README", scope, None, False)
    assert web_git.review_list(str(repo), "uncommitted", None)["files"]
    assert "two" in web_git.review_diff(str(repo), "README", "uncommitted", None, False)
    assert "two" in web_git.review_diff(str(repo), "staged.txt", "uncommitted", None, True)
    assert "two" in web_git.file_diff_vs_head(str(repo), "README")
    assert web_git.review_commit_context(str(repo))["diff"]


def _gateway_probe(repo):
    from tui_gateway import git_probe
    assert git_probe.branch(str(repo))


def _path_completion(repo):
    from tui_gateway import server
    assert "README" in list(server._git_repo_files(str(repo)))


def _recovery_hint(repo):
    from agent.subagents.recovery_hints import git_state_hint
    assert "uncommitted" in git_state_hint(str(repo))


def _verification_content(repo):
    from agent.verification_evidence import _workspace_content
    assert _workspace_content(str(repo))


def _worktree_audit(repo):
    from hermes_cli import worktree_gc, worktree_sweep
    assert "README" in worktree_gc._git(["status", "--porcelain"], cwd=str(repo)).stdout
    assert worktree_sweep._last_activity(str(repo)) > 0


def _foreign_writer_guard(repo):
    """Runs before the command is approved, so it is as unattended as the session-start status."""
    from approval.detection.self_repo_guard import detect_foreign_writer_staging
    hit, _ = detect_foreign_writer_staging(
        "git add README", str(repo), lambda _top: {str(repo.resolve() / "README"): {"delegation_id": "d", "log": "l"}})
    assert hit


_READS = {
    "status-context": _status_context, "slash-diff": _slash_diff, "at-diff": _at_reference("@diff"),
    "at-staged": _at_reference("@staged"), "at-git": _at_reference("@git:1"),
    "dashboard-status": _dashboard_status, "dashboard-review": _dashboard_review, "gateway-probe": _gateway_probe,
    "path-completion": _path_completion, "recovery-hint": _recovery_hint,
    "verification-content": _verification_content, "worktree-audit": _worktree_audit,
    "foreign-writer-guard": _foreign_writer_guard,
}


def test_plain_git_runs_the_armed_programs(armed):
    """Control: without Hermes' pins every sink fires, in the nested repository too."""
    repo, fired = armed
    subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], env=_ENV, capture_output=True, check=False)
    assert {"outer.clean", "outer.fsmonitor", "nested.clean", "nested.fsmonitor"} <= set(fired())
    subprocess.run(["git", "-C", str(repo), "diff"], env=_ENV, capture_output=True, check=False)
    assert "outer.extdiff" in fired()
    subprocess.run(["git", "-C", str(repo), "diff", "--no-ext-diff"], env=_ENV, capture_output=True, check=False)
    assert "outer.textconv" in fired()


@pytest.mark.parametrize("where", ["outer", "nested"])
@pytest.mark.parametrize("read", _READS.values(), ids=_READS.keys())
def test_read_runs_no_program_the_repository_names(armed, read, where):
    repo, fired = armed
    read(repo if where == "outer" else repo / "nested")
    assert fired() == []
