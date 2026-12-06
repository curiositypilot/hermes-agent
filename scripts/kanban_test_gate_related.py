#!/usr/bin/env python3
"""Kanban test gate for this repo (``.hermes-test``): run the tests related to the branch diff.

Related = changed ``tests/**/test_*.py`` files (wherever they live), plus, for each changed source
module ``<dir>/<stem>.py``, the ``test_<stem>*.py`` files under the nearest mirror directory: search
``tests/<dir>/`` recursively, and if nothing matches walk up one level at a time (``tests/<parent>/``,
..., ``tests/``) and stop at the first level with a match. Stem matches under an ``integration``,
``e2e`` or ``docker`` directory are dropped: those suites have their own CI jobs and need sandboxes or
images. The full suite (~50 min) is too slow to gate every card; CI still runs it. A change that can
alter the rendered prompt or tool schemas also selects ``tests/ci/test_prompt_surface.py`` (its stem
never matches a changed module).

Tool-surface rule: a changed non-test ``.py`` under ``tools/`` (or ``toolsets.py`` / ``model_tools.py``)
also selects every test that calls ``discover_builtin_tools()``. Those registry-wide invariants walk
every registered tool and never import the changed tool module by name, so no path rule finds them
(a ``tools/kanban_tools_slim.py`` change missed ``tests/tools/test_tool_search.py``, t_3a3a676c).

Importer fallback: a changed source module with no stem match (and before ``CROSS_DIR_TESTS``) selects
every ``tests/**/test_*.py`` (minus SKIP_PARTS) that imports or patches it by its dotted path
(``a.b.c``, ``from a.b import c``); a root module ``m.py`` counts only in an import statement or a
quoted ``"m.`` string. Without it, ``gateway/session_managed_worker.py`` (tested by
``test_managed_worker_*.py``) selected nothing and the gate passed (t_3096260b). Base ref:
``KANBAN_TEST_BASE`` or ``main``. No related tests -> exit 0 with a note (docs-only diffs). Runs
through ``scripts/run_tests.sh`` so CI isolation rules apply.

Diff base: the merge base of HEAD and the base ref. In a post-merge trial worktree the merge bases
are the merged branch tips, off HEAD's first-parent chain; then the first commit on that chain that
is an ancestor of the base is used (the pre-merge main). Post-merge run: when HEAD *is* the base with no tracked edits (a fork
landing card's gate runs in the live checkout after the merge, so the diff is empty), the gate re-runs itself in
``.worktrees/<HERMES_KANBAN_TASK>-trial`` when that trial worktree exists, else exits 0 with a
note that there is nothing to compare.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent

# Mirrors scripts/run_tests_parallel.py ``_SKIP_PARTS``. The runner applies its skip list only to
# discovered files, and this gate passes explicit paths, so the gate filters them itself.
SKIP_PARTS = frozenset({"integration", "e2e", "docker"})

# Explicit cross-package contract test mapping for critical runtime/root modules whose
# dependents live outside the mirror directory structure.
CROSS_DIR_TESTS: dict[str, tuple[str, ...]] = {
    "hermes_cli/venv_sync.py": (
        "tests/pm/test_source_update_launch.py",
        "tests/cron/test_restart_safe_worker.py",
    ),
    "hermes_bootstrap.py": (
        "tests/pm/test_bootstrap_import_closure.py",
        "tests/pm/test_source_update_launch.py",
    ),
    "cron/worker_bootstrap.py": (
        "tests/cron/test_restart_safe_worker.py",
    ),
}


# The snapshot test's stem never matches a changed module, so select it explicitly.
PROMPT_SURFACE_TEST = "tests/ci/test_prompt_surface.py"
# Trailing slash: directory prefix. Code dirs select non-test .py only; the snapshot tree
# selects any file. Bare names are exact paths.
PROMPT_SURFACE_PREFIXES = (
    "agent/",
    "tools/",
    "plugins/",
    "hermes_cli/",
    "tests/fixtures/prompt_surface/",
    "scripts/ci/prompt_surface.py",
    "toolsets.py",
    "run_agent.py",
    "model_tools.py",
)

# Registry-wide invariant tests are found by this call, not by a hand list (it would rot).
TOOL_SURFACE_MARKER = "discover_builtin_tools()"
TOOL_SURFACE_FILES = frozenset({"toolsets.py", "model_tools.py"})


def _affects_tool_surface(path: str) -> bool:
    if path in TOOL_SURFACE_FILES:
        return True
    return (path.startswith("tools/") and path.endswith(".py")
            and not PurePosixPath(path).name.startswith("test_"))


def _affects_prompt_surface(path: str) -> bool:
    for prefix in PROMPT_SURFACE_PREFIXES:
        if prefix.endswith("/"):
            if not path.startswith(prefix):
                continue
            if prefix.startswith("tests/"):
                return True
            return path.endswith(".py") and not PurePosixPath(path).name.startswith("test_")
        if path == prefix:
            return True
    return False


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", stdin=subprocess.DEVNULL, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def _first_parent_base(base: str) -> str | None:
    """The first commit on HEAD's first-parent chain that is an ancestor of ``base``."""
    for sha in _git("rev-list", "--first-parent", "HEAD"):
        if subprocess.run(["git", "merge-base", "--is-ancestor", sha, base], cwd=ROOT,
                          stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=60).returncode == 0:
            return sha
    return None


def _merge_base(base: str) -> str:
    """The merge base, unless it is off HEAD's first-parent chain.

    A post-merge trial worktree and main both merged the same branch tips, so the merge base is a
    tip (one per merged branch) and the diff from it misses those branches' changes. The
    first-parent base is the pre-merge main the trial started from. For an ordinary branch the
    two agree; a branch that merged main into itself diffs from its original branch point
    (more tests, never fewer).
    """
    bases = _git("merge-base", "--all", "HEAD", base)
    first = _first_parent_base(base)
    if first is None or bases == [first]:
        return bases[0]
    print(f"kanban test gate: {len(bases)} merge base(s) off HEAD's first-parent chain; "
          f"using first-parent base {first}", file=sys.stderr, flush=True)
    return first


def changed_files(base: str) -> set[str]:
    merge_base = _merge_base(base)
    files = set(_git("diff", "--name-only", merge_base))
    files |= set(_git("ls-files", "--others", "--exclude-standard"))
    return {f for f in files if (ROOT / f).exists()}


def _mirror_tests(source: str) -> set[str]:
    """``test_<stem>*.py`` under the nearest ``tests/<dir>`` level that has one, minus SKIP_PARTS."""
    path = PurePosixPath(source)
    tests_root = ROOT / "tests"
    for depth in range(len(path.parent.parts), -1, -1):
        level = tests_root.joinpath(*path.parent.parts[:depth])
        if not level.is_dir():
            continue
        found = {p.relative_to(ROOT).as_posix() for p in level.rglob(f"test_{path.stem}*.py")}
        found = {f for f in found if not SKIP_PARTS.intersection(PurePosixPath(f).parts)}
        if found:
            return found
    return set()


def _importer_pattern(source: str) -> re.Pattern[str]:
    parts = PurePosixPath(source).with_suffix("").parts
    if len(parts) == 1:
        name = re.escape(parts[0])
        return re.compile(rf"(?m)^\s*(?:from|import)\s+{name}\b|['\"]{name}\.")
    dotted = re.escape(".".join(parts))
    package, leaf = re.escape(".".join(parts[:-1])), re.escape(parts[-1])
    return re.compile(rf"(?<![\w.]){dotted}(?!\w)"
                      rf"|\bfrom\s+{package}\s+import\s+(?:\([\w\s,]*?|[\w \t,]*?)\b{leaf}\b")


def _tests():
    """``(rel, path)`` of every ``tests/**/test_*.py`` file outside SKIP_PARTS."""
    for path in (ROOT / "tests").rglob("test_*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if SKIP_PARTS.intersection(PurePosixPath(rel).parts) or not path.is_file():
            continue
        yield rel, path


def _tool_surface_tests() -> set[str]:
    return {rel for rel, path in _tests()
            if TOOL_SURFACE_MARKER in path.read_text(encoding="utf-8-sig", errors="replace")}


def _importer_tests(sources: list[str]) -> dict[str, set[str]]:
    """Test files (minus SKIP_PARTS) that reference each source module, from one scan of ``tests/``."""
    patterns = {s: _importer_pattern(s) for s in sources}
    found: dict[str, set[str]] = {s: set() for s in sources}
    for rel, path in _tests():
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        for source, pattern in patterns.items():
            if pattern.search(text):
                found[source].add(rel)
    return found


def related_tests(files: set[str], fallback_notes: list[str] | None = None) -> list[str]:
    tests = {f for f in files if f.startswith("tests/") and Path(f).name.startswith("test_") and f.endswith(".py")}
    unmatched: list[str] = []
    for f in files:
        if f.endswith(".py") and not f.startswith("tests/") and Path(f).stem not in {"__init__", "conftest"}:
            mirror = _mirror_tests(f)
            if not mirror:
                unmatched.append(f)
            tests |= mirror
            mapped = CROSS_DIR_TESTS.get(f) or ()
            for target in mapped:
                if not SKIP_PARTS.intersection(PurePosixPath(target).parts) and (ROOT / target).is_file():
                    tests.add(target)
    if unmatched:
        for source, importers in sorted(_importer_tests(unmatched).items()):
            tests |= importers
            if fallback_notes is not None:
                fallback_notes.append(f"importer fallback: {source} -> {len(importers)} file(s)")
    if any(_affects_prompt_surface(f) for f in files) and (ROOT / PROMPT_SURFACE_TEST).is_file():
        tests.add(PROMPT_SURFACE_TEST)
    if any(_affects_tool_surface(f) for f in files):
        tests |= _tool_surface_tests()
    return sorted(tests)


def _post_merge_run(base: str) -> int:
    """HEAD is the base itself: re-run in this card's trial worktree, which still holds the diff."""
    task = os.environ.get("HERMES_KANBAN_TASK", "").strip()
    trial = ROOT / ".worktrees" / f"{task}-trial"
    script = trial / "scripts" / "kanban_test_gate_related.py"
    if task and script.is_file() and trial.resolve() != ROOT.resolve():
        print(f"kanban test gate: post-merge run on {base}; re-running in .worktrees/{task}-trial", flush=True)
        # health: allow HX006 -- a full test gate; run_test_contract bounds it and kills the group
        return subprocess.run([sys.executable, str(script)], cwd=trial, stdin=subprocess.DEVNULL,
                              check=False).returncode
    print(f"kanban test gate: HEAD is {base} itself (post-merge run) and no trial worktree for "
          f"{task or 'this run'}; nothing to compare")
    return 0


def main() -> int:
    base = os.environ.get("KANBAN_TEST_BASE", "main")
    # Uncommitted tracked edits on the base are a diff to gate, not a post-merge run.
    if _git("rev-parse", "HEAD") == _git("rev-parse", base) and not _git("diff", "--name-only", "HEAD"):
        return _post_merge_run(base)
    notes: list[str] = []
    tests = related_tests(changed_files(base), notes)
    for note in notes:
        print(f"kanban test gate: {note}", file=sys.stderr, flush=True)
    if not tests:
        print(f"kanban test gate: no tests relate to the diff against {base}; nothing to run")
        return 0
    print(f"kanban test gate: {len(tests)} related test file(s) against {base}", flush=True)
    return subprocess.run([str(ROOT / "scripts/run_tests.sh"), "-j", "8", *tests], cwd=ROOT,
                          stdin=subprocess.DEVNULL, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
