"""Task workspace lifecycle: scratch/dir/worktree resolution (incl. git worktree creation), post-completion cleanup with containment guards, worker tmux teardown and the first-use scratch-workspace tip.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Optional
from typing import TYPE_CHECKING
import contextlib

from hermes_cli.worktree_ops import (
    _cleanup_failed_worktree_add,
    _worktreeexclude_entries,
    ensure_worktrees_excluded,
    release_lsp_clients,
)

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task

_REMOVABLE_KINDS = ("scratch", "worktree")

# Budget for one ``git worktree add``. A 92,000-file, 7.4 GB checkout took 54 s on a loaded box, so
# the former 60 s killed real adds. Stays well under the 15 min claim TTL: a claim must not expire
# while its own checkout still runs.
_WORKTREE_ADD_TIMEOUT = 300
_PARALLEL_CHECKOUT = ("-c", "checkout.workers=8", "-c", "checkout.thresholdForParallelism=100")


def _path_key(path: Path | str | None) -> str:
    """Unicode-form-insensitive identity for a filesystem path.

    macOS hands back DECOMPOSED path strings (NFD: ``o`` + U+0308) for names the
    user typed in composed form (NFC: ``ö``) — a OneDrive/FileProvider path like
    ``OneDrive-Persönlich`` round-trips through ``git rev-parse --show-toplevel``
    as NFD while the DB row holds NFC. Raw ``Path`` equality then reports a real
    repo root as "not a repo" purely on Unicode form, so every path identity
    check here goes through this key.
    """
    return unicodedata.normalize("NFC", str(path)) if path is not None else ""

# Statuses after which a task no longer needs a workspace: a child stops
# needing its parent's handoff artifacts, and a sharer stops holding a dir.
_TERMINAL_STATUSES_SQL = "('done', 'archived', 'failed', 'cancelled')"

_ACTIVE_CHILDREN_SQL = (
    "SELECT 1 FROM task_links l "
    "JOIN tasks t ON t.id = l.child_id "
    f"WHERE l.parent_id = ? AND t.status NOT IN {_TERMINAL_STATUSES_SQL} "
    "LIMIT 1"
)

_WORKSPACE_ROW_SQL = "SELECT workspace_kind, workspace_path, branch_name FROM tasks WHERE id = ?"


def _run_in_own_group(
    argv: list[str], *, timeout: float, input: Optional[str] = None, **popen_kwargs,
) -> subprocess.CompletedProcess:
    """Captured ``subprocess.run`` that kills the child's whole process group when it does not finish.

    ``worktree add`` checks files out in child processes. ``subprocess.run`` kills only the parent
    on a timeout, so they would keep writing into the tree being cleaned up.
    """
    from hermes_cli._subprocess_compat import kill_and_drain
    if input is not None:
        popen_kwargs["stdin"] = subprocess.PIPE
    # detached-spawn: ok — awaited with a timeout that kills its group; an orphan only finishes one checkout
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
    except BaseException:
        kill_and_drain(proc, 30)
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def _git(
    repo_root: Path, *args: str, timeout: float, own_group: bool = False, stdin_text: Optional[str] = None,
) -> subprocess.CompletedProcess:
    """``git -C repo_root args``; never raises on a non-zero exit. ``own_group``: a timeout kills
    git's children too (:func:`_run_in_own_group`).

    :func:`noninteractive_repo_git_env` (GHSA-7x36-8jrh-v4pw): the dispatcher runs ``worktree add``
    unattended, which executes the repo's hooks, ``core.fsmonitor`` and smudge filters.
    """
    from hermes_cli._subprocess_compat import FILTER_DISCOVERY_FAILED, noninteractive_repo_git_env
    argv = ["git", "-C", str(repo_root), *args]
    env = noninteractive_repo_git_env(repo_root)
    if env is None:
        return subprocess.CompletedProcess(argv, 1, "", FILTER_DISCOVERY_FAILED)
    spawn = {"text": True, "encoding": "utf-8", "errors": "replace", "env": env}
    spawn |= {"stdin": subprocess.DEVNULL} if stdin_text is None else {"input": stdin_text}
    if own_group:
        return _run_in_own_group(argv, timeout=timeout, **spawn)
    return subprocess.run(argv, capture_output=True, timeout=timeout, check=False, **spawn)


def _has_active_children(conn: sqlite3.Connection, task_id: str) -> bool:
    return conn.execute(_ACTIVE_CHILDREN_SQL, (task_id,)).fetchone() is not None


_TERMINAL_TASK_SQL = (
    f"SELECT 1 FROM tasks WHERE id = ? AND status IN {_TERMINAL_STATUSES_SQL}"
)


def _is_terminal_task(conn: sqlite3.Connection, task_id: str) -> bool:
    return conn.execute(_TERMINAL_TASK_SQL, (task_id,)).fetchone() is not None


_OTHER_LIVE_PATHS_SQL = (
    "SELECT workspace_path FROM tasks "
    "WHERE id != ? AND workspace_path IS NOT NULL "
    f"AND status NOT IN {_TERMINAL_STATUSES_SQL}"
)
# Sibling boards mint their own ids, so the id being cleaned up here can
# name a different live task there. Do not exclude it.
_ANY_LIVE_PATHS_SQL = (
    "SELECT workspace_path FROM tasks "
    "WHERE workspace_path IS NOT NULL "
    f"AND status NOT IN {_TERMINAL_STATUSES_SQL}"
)


def _conn_uses_path(
    conn: sqlite3.Connection, task_id: str, key: str, *, exclude_task_id: bool = True
) -> bool:
    if exclude_task_id:
        rows = conn.execute(_OTHER_LIVE_PATHS_SQL, (task_id,)).fetchall()
    else:
        rows = conn.execute(_ANY_LIVE_PATHS_SQL).fetchall()
    for row in rows:
        other = row["workspace_path"]
        if not other:
            continue
        try:
            other_key = _path_key(Path(other).expanduser().resolve(strict=False))
        except OSError:
            continue
        if other_key == key:
            return True
    return False


def _sibling_board_db_files(conn: sqlite3.Connection) -> list[Path]:
    """Every other board's ``kanban.db``. Raises ``OSError`` when the set is unknown.

    ``kanban_db_path`` follows ``HERMES_KANBAN_DB`` and would collapse every
    slug onto the pinned file, so the scan uses the on-disk layout: the
    default board at ``<home>/kanban.db`` and named boards at
    ``<home>/kanban/boards/<slug>/kanban.db``.
    """
    from hermes_cli.kanban_db_connect import _main_db_file  # late: import cycle

    current_file = _main_db_file(conn)
    current = Path(current_file).resolve() if current_file else None
    candidates = [_kb.kanban_home() / "kanban.db"]
    root = _kb.boards_root()
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                candidates.append(child / "kanban.db")
    found: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if not path.is_file():
            continue
        resolved = path.resolve()
        if current is not None and resolved == current:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(resolved)
    return found


def _other_board_uses_path(db_file: Path, task_id: str, key: str) -> bool:
    uri = db_file.as_uri() + "?mode=ro"
    other = sqlite3.connect(uri, uri=True, timeout=1.0)
    try:
        other.row_factory = sqlite3.Row
        return _conn_uses_path(other, task_id, key, exclude_task_id=False)
    finally:
        other.close()


def _workspace_in_use_by_other(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> Optional[str]:
    """Why *path* must be kept: ``"shared"``, ``"unknown"``, or None when free.

    ``gc``, completion and deferred parent cleanup used to ``rmtree`` a shared
    ``workspace_path`` as soon as one of its tasks went terminal. Compare the
    resolved path: a row may store ``~`` or a symlinked spelling.

    The connection covers one board. A ready task on a named board can point
    at the same directory. If that set of databases cannot be read, refuse
    the delete (``"unknown"``) and log the board DB that failed, so one broken
    sibling DB is not reported as a live sharer.
    """
    try:
        key = _path_key(Path(path).expanduser().resolve(strict=False))
    except OSError as exc:
        _kb._log.warning("Cannot resolve workspace %s for task %s: %s", path, task_id, exc)
        return "unknown"
    if not key:
        return None
    try:
        if _conn_uses_path(conn, task_id, key):
            return "shared"
    except sqlite3.Error as exc:
        _kb._log.warning("Cannot read live workspaces for task %s: %s", task_id, exc)
        return "unknown"
    try:
        siblings = _sibling_board_db_files(conn)
    except OSError as exc:
        _kb._log.warning("Cannot list kanban boards for task %s: %s", task_id, exc)
        return "unknown"
    for db_file in siblings:
        try:
            if _other_board_uses_path(db_file, task_id, key):
                return "shared"
        except (OSError, sqlite3.Error) as exc:
            _kb._log.warning(
                "Cannot read board db %s for task %s: %s", db_file, task_id, exc,
            )
            return "unknown"
    return None


def _defer_shared_workspace_cleanup(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> bool:
    """Skip removal and record why, when *path* may still be used by a live task."""
    reason = _workspace_in_use_by_other(conn, task_id, path)
    if reason is None:
        return False
    if reason == "shared":
        _kb._log.warning(
            "Deferring workspace cleanup for task %s: %s is still used by "
            "another non-terminal task",
            task_id, path,
        )
    else:
        _kb._log.warning(
            "Deferring workspace cleanup for task %s: cannot tell whether "
            "another task still uses %s",
            task_id, path,
        )
    try:
        _kb._append_event(
            conn, task_id, "workspace_cleanup_deferred_shared",
            {"path": str(path), "reason": reason},
        )
    except sqlite3.Error:
        pass
    return True


def _defer_shared_worktree_cleanup(
    conn: sqlite3.Connection, task_id: str, path: Path | str
) -> bool:
    """Defer removing a linked worktree another live task may still use.

    Only a real linked worktree is ever removed, so the sharing scan runs just
    for those.
    """
    wt = Path(path).expanduser()
    return (
        wt.is_dir()
        and _is_linked_worktree_checkout(wt)
        and _defer_shared_workspace_cleanup(conn, task_id, path)
    )


def _lexical_path(path: Path | str) -> Path:
    """Absolute, ``..``-collapsed, NFC form of *path* WITHOUT following symlinks."""
    return Path(_path_key(os.path.abspath(path)))


def _managed_scratch_match(p: Path) -> Optional[tuple[Path, Optional[str]]]:
    """The resolved managed root that holds *p* and its board, or None when *p* is not managed scratch storage.

    *p* must be strictly below a managed root both after resolving symlinks
    AND lexically (as spelled, without resolving). Resolved containment alone
    is not enough: when a root is itself a symlink to a broad directory
    (relocated storage, or a planted link), every path inside the link target
    would resolve "under" the root, so a scratch task naming such a path
    directly would get it rmtree'd. Tasks created through the root are spelled
    through it, so the lexical check keeps them managed. A root's lexical form
    is accepted both as configured and with its anchor (kanban home, or the
    override's parent) resolved, so a process spelling a symlinked home by its
    real path still matches; the managed ``kanban/.../workspaces`` components
    themselves are never resolved for the lexical check.
    """
    try:
        p_abs = p.resolve(strict=False)
    except OSError:
        return None
    p_lex = _lexical_path(p)
    # (resolved root, lexical spellings of the root, board)
    roots: list[tuple[Path, tuple[Path, ...], Optional[str]]] = []

    def _add_root(
        anchor: Path, anchor_real: Path, parts: tuple[str, ...], board: Optional[str]
    ) -> None:
        root = anchor.joinpath(*parts)
        with contextlib.suppress(OSError):
            roots.append((
                root.resolve(strict=False),
                (_lexical_path(root), _lexical_path(anchor_real.joinpath(*parts))),
                board,
            ))

    override = os.environ.get("HERMES_KANBAN_WORKSPACES_ROOT", "").strip()
    if override:
        override_root = Path(override).expanduser()
        with contextlib.suppress(OSError):
            override_parent = override_root.parent
            _add_root(
                override_parent,
                override_parent.resolve(strict=False),
                (override_root.name,),
                None,
            )
    try:
        home = _kb.kanban_home()
        # Resolve the shared anchor once, not once per board root.
        home_real = home.resolve(strict=False)
    except OSError:
        home = None
    if home is not None:
        _add_root(home, home_real, ("kanban", "workspaces"), _kb.DEFAULT_BOARD)
        entries: list[Path] = []
        with contextlib.suppress(OSError):
            entries = list((home / "kanban" / "boards").resolve(strict=False).iterdir())
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir():
                    _add_root(
                        home, home_real, ("kanban", "boards", entry.name, "workspaces"), entry.name
                    )
    for root, lexical_roots, board in roots:
        if p_abs == root:
            continue
        try:
            if p_abs.is_relative_to(root) and any(
                p_lex != lex and p_lex.is_relative_to(lex) for lex in lexical_roots
            ):
                return root, board
        except ValueError:
            continue
    return None


def _managed_scratch_path_info(p: Path) -> tuple[bool, Optional[str]]:
    """Return whether *p* is managed scratch storage and the matching board."""
    match = _managed_scratch_match(p)
    return (True, match[1]) if match else (False, None)


def _scratch_workspace(conn: sqlite3.Connection, task_id: str) -> Optional[Path]:
    """Expanded ``workspace_path`` when the task uses a scratch workspace, else ``None``."""
    row = conn.execute(
        "SELECT workspace_kind, workspace_path FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if not row or row["workspace_kind"] != "scratch" or not row["workspace_path"]:
        return None
    return Path(row["workspace_path"]).expanduser()


def _is_managed_scratch_path(p: Path) -> bool:
    """True iff *p* is a STRICT descendant of a kanban-managed ``workspaces/``
    root (``HERMES_KANBAN_WORKSPACES_ROOT``, ``<kanban_home>/kanban/workspaces``,
    or ``<kanban_home>/kanban/boards/<slug>/workspaces``). A path equal to a
    root is not managed (deleting it would wipe every task's scratch dir);
    ``<kanban_home>/kanban``, ``.../logs`` and ``.../boards/<slug>`` hold
    Hermes' own DB and metadata. :func:`_cleanup_workspace` refuses
    ``rmtree`` outside managed storage — a board ``default_workdir`` on a real
    source tree paired with ``workspace_kind='scratch'`` would otherwise make
    task completion delete user data.

    See #28818.
    """
    return _managed_scratch_path_info(p)[0]


def _rmtree_below(root: Path, target: Path) -> None:
    """Delete *target*, strictly below *root*, without following a link in any folder between them.

    A worker can swap a folder in its workspace for a link at any moment, so a path that was checked and is
    then deleted by name may lead elsewhere. Each folder is opened from the one above it instead. Raises
    OSError when one of them is a link or gone; errors inside *target* are ignored.
    """
    *middle, name = target.relative_to(root).parts
    if not shutil.rmtree.avoids_symlink_attacks:  # Windows: no dir_fd, so only a last look before the delete
        if target.parent.resolve() != target.parent:
            raise OSError(f"{target.parent} leads through a link")
        shutil.rmtree(target, ignore_errors=True)
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in middle:
            below = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = below
        shutil.rmtree(name, ignore_errors=True, dir_fd=fd)
    finally:
        os.close(fd)


def remove_managed_scratch(conn: sqlite3.Connection, task_id: str, path: Path | str) -> bool:
    """Delete the scratch folder *path* of a finished card; True when it is gone.

    Kept: a path outside the managed roots, a link, and a folder another live card uses. The path is
    resolved once; the shared-use check and the delete both take that value.
    """
    spelled = Path(path)
    if spelled.is_symlink() or not spelled.is_dir():
        return False
    match = _managed_scratch_match(spelled)
    if match is None:
        return False
    root = match[0]
    # The last part stays as spelled: rmtree refuses it when it is a link.
    target = spelled.parent.resolve() / spelled.name
    if spelled.name == ".." or target == root or not target.is_relative_to(root):
        return False
    if _defer_shared_workspace_cleanup(conn, task_id, target):
        return False
    release_lsp_clients(str(target))
    try:
        _rmtree_below(root, target)
    except OSError as exc:
        _kb._log.warning("Keeping scratch workspace %s of task %s: %s", target, task_id, exc)
        return False
    return not os.path.lexists(target)


def _cleanup_workspace(conn: sqlite3.Connection, task_id: str) -> None:
    """Remove a task's scratch workspace dir and kill its stale tmux session.
    Called from :func:`complete_task` after the transaction commits; best-effort
    so cleanup never blocks completion. ``scratch`` is removed; ``worktree``
    only when provably free of work (clean tree, every commit reachable from a
    remote-tracking ref); ``dir`` is intentionally preserved."""
    try:
        row = conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone()
        if not row:
            return
        kind: Optional[str] = row["workspace_kind"]
        path: Optional[str] = row["workspace_path"]
        if kind not in _REMOVABLE_KINDS or not path:
            # Not removable itself, but completing may still unblock a deferred
            # parent scratch cleanup (e.g. a 'dir' child of a scratch parent).
            # See #33774.
            _try_cleanup_parent_workspaces(conn, task_id)
            return
        # Defer while any child is not yet terminal so it can still read
        # handoff artifacts from this workspace.
        if _has_active_children(conn, task_id):
            _kb._log.debug(
                "Deferring %s workspace cleanup for task %s: "
                "active children still need workspace at %s",
                kind, task_id, path,
            )
            return
        # Kill the (dead) tmux worker session BEFORE removing a worktree so a
        # lingering worker never has its cwd deleted from under it.
        if kind == "worktree":
            _cleanup_worker_tmux(conn, task_id)
            if not _defer_shared_worktree_cleanup(conn, task_id, path):
                _cleanup_worktree_workspace(task_id, path, row["branch_name"])
            _try_cleanup_parent_workspaces(conn, task_id)
            return
        wp = Path(path)
        if wp.is_dir():
            # Containment guard: a board's ``default_workdir`` can pair
            # ``workspace_kind='scratch'`` with a user path pointing at a real
            # source tree; without this, completion would rmtree the user's data.
            # See #28818. Containment runs first so an unmanaged dir that is
            # never removed does not pay for (or log) the shared-use scan.
            if _is_managed_scratch_path(wp):
                if remove_managed_scratch(conn, task_id, wp):
                    _kb._log.debug("Removed scratch workspace: %s", wp)
            else:
                _kb._log.warning(
                    "Refusing to remove out-of-scratch workspace for task %s: %s "
                    "(workspace_kind='scratch' but path is outside any "
                    "kanban-managed workspaces root)",
                    task_id, wp,
                )
        # Kill the owning worker's tmux session if it is now dead, then let any
        # parent whose children are all done run its deferred cleanup.
        _cleanup_worker_tmux(conn, task_id)
        # After cleaning up this task's workspace, check if any parent tasks now have all children done —
        # their deferred cleanup can proceed (#33774).
        _try_cleanup_parent_workspaces(conn, task_id)
    except Exception:
        pass  # best-effort — never block completion


def _cleanup_worktree_workspace(
    task_id: str, path: str, branch_name: Optional[str] = None
) -> None:
    """Remove a finished task's linked git worktree when it holds no work.
    Mirrors the CLI startup pruner (``cli._prune_stale_worktrees``): removal
    requires a clean tree AND every commit reachable from a remote-tracking
    ref; any doubt (dirty, unpushed, unresolvable repo, failing git) preserves
    it. The auto-generated ``wt/<task-id>`` branch is deleted with it; custom
    branches are kept. Best-effort."""
    try:
        from hermes_cli.worktree_ops import _worktree_has_unpushed_commits, _worktree_is_dirty
    except Exception:
        return  # CLI safety predicates unavailable — preserve
    try:
        wp = Path(path).expanduser()
        if not wp.is_dir():
            return
        common = _git_common_dir(wp)
        if common is None or common.name != ".git":
            return  # not a linked worktree of a normal repo — never guess
        repo_root = common.parent
        if _path_key(wp.resolve(strict=False)) == _path_key(repo_root.resolve(strict=False)):
            return  # never remove the main checkout
        if _worktree_is_dirty(str(wp), str(repo_root)) or _worktree_has_unpushed_commits(str(wp)):
            _kb._log.info(
                "Preserving worktree for task %s: dirty or unpushed work at %s",
                task_id, wp,
            )
            return
        # Windows cannot delete a directory while this process has its current
        # directory inside it. Completed workers normally run from their own
        # linked worktree, so move this process back to the main checkout
        # before asking Git to remove the worktree.
        worktree_path = wp.resolve(strict=False)
        try:
            cwd = Path.cwd().resolve(strict=False)
        except OSError:
            # cwd was already deleted (a scratch-kind child's own workspace is
            # rmtree'd before this deferred parent cleanup runs, #33774). A
            # dead cwd cannot hold the worktree open, so leaving it is safe.
            cwd = None
        if cwd is None or cwd == worktree_path or cwd.is_relative_to(worktree_path):
            try:
                os.chdir(repo_root)
            except OSError as exc:
                _kb._log.warning(
                    "Preserving worktree for task %s: cannot leave %s for %s: %s",
                    task_id, cwd or "<deleted cwd>", repo_root, exc,
                )
                return
        # No --force: git's own dirty guard re-verifies at removal time, so if
        # the tree became dirty since our check (TOCTOU) removal fails safe.
        release_lsp_clients(str(worktree_path))
        result = _git(repo_root, "worktree", "remove", str(wp), timeout=60)
        if result.returncode != 0:
            # Windows can retain a directory handle briefly after cwd changes.
            # Retry once without --force; Git still enforces its dirty guard.
            time.sleep(0.1)
            result = _git(repo_root, "worktree", "remove", str(wp), timeout=60)
        if result.returncode != 0:
            _kb._log.warning(
                "git worktree remove failed for task %s at %s: %s",
                task_id, wp, (result.stderr or result.stdout or "").strip(),
            )
            return
        _kb._log.debug("Removed worktree workspace: %s", wp)
        branch = (branch_name or "").strip() or f"wt/{task_id}"
        if branch.startswith("wt/"):
            _git(repo_root, "branch", "-D", branch, timeout=30)
    except Exception:
        pass  # best-effort — never block completion


def _try_cleanup_parent_workspaces(conn: sqlite3.Connection, task_id: str) -> None:
    """Run the deferred cleanup of any parent scratch/worktree workspace whose
    children are now all done/archived/failed/cancelled (called after each
    child completes).

    See #33774.
    """
    try:
        parents = conn.execute(
            "SELECT parent_id FROM task_links WHERE child_id = ?",
            (task_id,),
        ).fetchall()
        for (parent_id,) in parents:
            row = conn.execute(_WORKSPACE_ROW_SQL, (parent_id,)).fetchone()
            if (
                not row
                or row["workspace_kind"] not in _REMOVABLE_KINDS
                or not row["workspace_path"]
                or not _is_terminal_task(conn, parent_id)
                or _has_active_children(conn, parent_id)
            ):
                continue
            ws_path = row["workspace_path"]
            if row["workspace_kind"] == "worktree":
                if _defer_shared_worktree_cleanup(conn, parent_id, ws_path):
                    continue
                _cleanup_worktree_workspace(parent_id, ws_path, row["branch_name"])
                continue
            if remove_managed_scratch(conn, parent_id, ws_path):
                _kb._log.debug("Deferred cleanup: removed parent %s scratch workspace: %s", parent_id, ws_path)
    except Exception:
        pass  # best-effort


def _is_cards_own_scratch_folder(resolved: Path, task_id: str) -> bool:
    """True iff *resolved* is exactly ``<workspaces root>/<task_id>``.

    Compared as plain paths: *resolved* must not be resolved again, or a worker that swaps a folder for a
    link between two lookups gets a path checked that is not the one deleted.
    """
    root = resolved.parent
    kanban = _kb.kanban_home().resolve() / "kanban"
    roots = [kanban / "workspaces"]
    if root.parent.parent == kanban / "boards":
        roots.append(root.parent / "workspaces")
    override = os.environ.get("HERMES_KANBAN_WORKSPACES_ROOT", "").strip()
    if override:
        configured = Path(override).expanduser()
        roots.append(configured.parent.resolve() / configured.name)
    return resolved.name == task_id and root in roots


def _remove_finished_scratch(conn: sqlite3.Connection, task_id: str) -> None:
    row = conn.execute(_WORKSPACE_ROW_SQL, (task_id,)).fetchone()
    if not row or row["workspace_kind"] != "scratch" or not row["workspace_path"]:
        return
    if not _is_terminal_task(conn, task_id) or _has_active_children(conn, task_id):
        return
    # A worker can edit card rows and swap folders for links while this runs: resolve once, delete that value,
    # and only the card's own folder. A finished card that used another folder leaves it to `hermes kanban gc`.
    wp = Path(row["workspace_path"]).expanduser().resolve()
    if not _is_cards_own_scratch_folder(wp, task_id):
        return
    if not wp.is_dir() or not _is_managed_scratch_path(wp) or _workspace_in_use_by_other(conn, task_id, wp):
        return
    release_lsp_clients(str(wp))
    _rmtree_below(wp.parent, wp)
    _kb._log.debug("Removed scratch workspace of %s after its run: %s", task_id, wp)


def cleanup_scratch_after_run(conn: sqlite3.Connection, task_id: str) -> None:
    """Host side, once a run's worker is gone: remove the finished scratch folders of the card and its parents.

    A sandboxed worker's own :func:`_cleanup_workspace` cannot do it: other cards' folders are read-only
    there, and its own is a mount point that can only be emptied. Scratch only: worktree cleanup runs git
    in a folder the worker could write, which the host must not do for a sandboxed card. Never raises.
    """
    try:
        parents = [r[0] for r in conn.execute("SELECT parent_id FROM task_links WHERE child_id = ?", (task_id,))]
    except sqlite3.Error as exc:
        _kb._log.warning("Cannot read the parents of task %s for scratch cleanup: %s", task_id, exc)
        parents = []
    for card in (task_id, *parents):
        try:
            _remove_finished_scratch(conn, card)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:  # Value/Runtime: a row that is no path
            _kb._log.warning("Scratch cleanup of task %s after a run of %s failed: %s", card, task_id, exc)


def _cleanup_worker_tmux(conn: sqlite3.Connection, task_id: str) -> None:
    """Kill the tmux session associated with a task's assignee, if dead."""
    try:
        row = conn.execute(
            "SELECT assignee FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not row or not row["assignee"]:
            return
        # Workers named swarm1-12 use tmux sessions named swarm-swarm1 etc.
        session = f"swarm-{row['assignee']}"
        out = subprocess.run(
            ["tmux", "list-panes", "-t", session, "-F", "#{pane_dead}"],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5,
            check=False,
        )
        if out.stdout.strip() == "1":
            subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True, timeout=5, check=False)
            _kb._log.debug("Killed stale tmux session: %s", session)
    except Exception:
        pass  # best-effort — never block completion


_SCRATCH_TIP_SENTINEL_NAME = ".scratch_tip_shown"


_SCRATCH_TIP_MESSAGE = (
    "scratch workspaces are ephemeral — they're deleted when the task "
    "completes. Use --workspace worktree: (git worktree) or "
    "--workspace dir:/abs/path (existing dir) to preserve worker output."
)


def _scratch_tip_sentinel_path() -> Path:
    """Path to the per-install scratch-workspace-tip sentinel file."""
    return _kb.kanban_home() / _SCRATCH_TIP_SENTINEL_NAME


def _scratch_tip_shown() -> bool:
    """True iff the scratch-workspace tip was already emitted on this install.
    Best-effort — any error re-emits, the safer failure mode for a help message."""
    try:
        return _scratch_tip_sentinel_path().exists()
    except OSError:
        return False


def _mark_scratch_tip_shown() -> None:
    """Touch the sentinel so future scratch workspaces stay silent. Best-effort:
    a failure means the tip may appear once more, preferable to crashing dispatch."""
    try:
        path = _scratch_tip_sentinel_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
    except OSError:
        pass


def _maybe_emit_scratch_tip(
    conn: sqlite3.Connection,
    task_id: str,
    workspace_kind: Optional[str],
) -> None:
    """Emit the first-use scratch-workspace tip once per install, right after a
    scratch workspace is materialized. No-op for ``worktree``/``dir`` (preserved
    by design) and once the sentinel exists."""
    if (workspace_kind or "scratch") != "scratch" or _scratch_tip_shown():
        return
    try:
        _kb._log.warning("kanban: %s (task %s)", _SCRATCH_TIP_MESSAGE, task_id)
        with _kb.write_txn(conn):
            _kb._append_event(
                conn, task_id, "tip_scratch_workspace",
                {"message": _SCRATCH_TIP_MESSAGE},
            )
    except Exception:
        # Best-effort — never block the spawn loop over a help message.
        pass
    finally:
        _mark_scratch_tip_shown()


# ---------------------------------------------------------------------------
# Workspace resolution
# ---------------------------------------------------------------------------

def _git_toplevel(path: Path) -> Optional[Path]:
    """Return the git toplevel containing ``path``, or ``None`` if not in a repo."""
    out = _kb._git_out(path, "rev-parse", "--show-toplevel")
    if out is None:
        return None
    try:
        return Path(out).expanduser().resolve()
    except Exception:
        return Path(out).expanduser()


def _git_branch_exists(repo_root: Path, branch_name: str) -> bool:
    try:
        result = _git(repo_root, "show-ref", "--verify", f"refs/heads/{branch_name}", timeout=30)
    except Exception:
        return False
    return result.returncode == 0


def _git_abs_path(path: Path, flag: str) -> Optional[Path]:
    out = _kb._git_out(path, "rev-parse", "--path-format=absolute", flag)
    return Path(out).expanduser().resolve(strict=False) if out else None


def _git_common_dir(path: Path) -> Optional[Path]:
    return _git_abs_path(path, "--git-common-dir")


def _git_current_branch(path: Path) -> Optional[str]:
    return _kb._git_out(path, "branch", "--show-current")


def _is_linked_worktree_checkout(path: Path) -> bool:
    """True when *path* is a linked worktree (git-dir differs from common-dir).

    One ``rev-parse`` call answers both directories.
    """
    out = _kb._git_out(
        path, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
    )
    lines = out.splitlines() if out else []
    return len(lines) == 2 and (
        Path(lines[0]).resolve(strict=False) != Path(lines[1]).resolve(strict=False)
    )


def _is_half_made_worktree(path: Path) -> bool:
    """True when *path* is a linked worktree whose ``git worktree add`` never finished.

    Git locks the admin entry first and writes the index last, so "locked, no index" is a killed
    checkout: ``git status`` there shows every file as a staged deletion. The lock text is not
    matched (git may translate it), and a tree with an index may hold work, so it never counts.
    """
    if not (path / ".git").is_file():
        return False  # git would answer for the enclosing repo, not for *path*
    admin = _git_abs_path(path, "--git-dir")
    return admin is not None and (admin / "locked").exists() and not (admin / "index").exists()


def _nearest_existing_path(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _repo_root_for_worktree_target(path: Path) -> Optional[Path]:
    current = _nearest_existing_path(path).resolve(strict=False)
    while True:
        repo_root = _git_toplevel(current)
        if repo_root is not None:
            return repo_root
        if current == current.parent:
            return None
        current = current.parent


def main_repo_root(path: Optional[str]) -> Optional[str]:
    """Main checkout of the git repo holding *path*, or ``None`` if not a git checkout.

    A linked worktree resolves to its main repo (the parent of the shared
    ``.git``), so a worktree anchor never points at another task's checkout.
    *path* may not exist yet (an unmaterialized ``<repo>/.worktrees/<id>``):
    the nearest existing ancestor answers. A relative *path* answers ``None``:
    git would resolve it against the process CWD, not the card's repo.
    """
    if not path or not str(path).strip():
        return None
    candidate = Path(str(path).strip()).expanduser()
    if not candidate.is_absolute():
        return None
    start = _nearest_existing_path(candidate)
    common = _git_common_dir(start)
    if common is None:
        return None
    if common.name == ".git":
        return str(common.parent)
    # Submodule or bare-backed checkout: only a main checkout's toplevel is safe.
    if _is_linked_worktree_checkout(start):
        return None
    toplevel = _git_toplevel(start)
    return str(toplevel) if toplevel is not None else None


def _has_entries(path: Path) -> bool:
    """False for a missing path or an empty directory."""
    return path.exists() and not (path.is_dir() and next(path.iterdir(), None) is None)


def _fill_sparse_worktree(
    repo_root: Path, target: Path, branch_name: str, excluded: list[str], deadline: float,
) -> None:
    """Check out everything but *excluded* in the empty, locked worktree *target*, then unlock it.

    ``read-tree`` writes the index last, so until then a killed build is "locked, no index" and
    :func:`_is_half_made_worktree` sees it. A failure removes the tree and raises: falling back to
    a full checkout would hide it.
    """
    patterns = "".join(["/*\n", *(f"!/{entry}/\n" for entry in excluded)])
    try:
        for args, stdin_text in (
            (("sparse-checkout", "set", "--no-cone", "--stdin"), patterns),
            ((*_PARALLEL_CHECKOUT, "read-tree", "-m", "-u", "HEAD"), None),
            (("worktree", "unlock", str(target)), None),
        ):
            # The unlock only removes a file: a checkout that just made the deadline is not thrown away.
            timeout = 30 if "unlock" in args else max(deadline - time.monotonic(), 0)
            result = _git(target, *args, timeout=timeout, own_group=True, stdin_text=stdin_text)
            if result.returncode != 0:
                stderr = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(
                    f"sparse git worktree build failed for {target} on branch {branch_name} "
                    f"(git {' '.join(args)}): {stderr}"
                )
    except Exception:
        _cleanup_failed_worktree_add(str(repo_root), target, None)
        raise


def sparse_excluded_dirs(tree: Path) -> list[str]:
    """Directories the sparse worktree *tree* leaves out (``[]`` for a full or missing tree).

    Read from the tree's own patterns, not ``.worktreeexclude``: that file may have changed since,
    and ``git sparse-checkout add /<dir>/`` brings a directory back by appending ``/<dir>/``.
    """
    if not (tree / ".git").is_file():
        return []  # git would answer for the enclosing repo, not for *tree*
    if _kb._git_out(tree, "config", "--type=bool", "core.sparseCheckout") != "true":
        return []
    admin = _git_abs_path(tree, "--git-dir")
    if admin is None:
        return []
    excluded: dict[str, None] = {}
    for line in (admin / "info" / "sparse-checkout").read_text(encoding="utf-8-sig").splitlines():
        directory = line.removeprefix("!").strip("/")
        if line.startswith("!/") and line.endswith("/") and "*" not in line:
            excluded[directory] = None
        elif line.startswith("/"):
            excluded.pop(directory, None)
    return list(excluded)


def _ensure_git_worktree(repo_root: Path, target: Path, branch_name: str) -> None:
    """Materialize ``target`` as a linked git worktree under ``repo_root``.

    A finished worktree is reused as it is; a half-made one is rebuilt. A failed add is cleaned up
    before the error is raised, so the retry starts clean. The branch always stays: it may hold an
    earlier run's commits, and the retry checks it out again.

    A new branch leaves out the directories in ``<repo_root>/.worktreeexclude``. An existing branch
    gets the full checkout: it may hold commits in one of them.
    """
    target = target.expanduser()
    repo_common = _git_common_dir(repo_root)
    managed = _path_key(target.parent.resolve(strict=False)) == _path_key((repo_root / ".worktrees").resolve(strict=False))
    # Git answers for the enclosing repo in a plain directory, so one under ``.worktrees`` (say, the
    # rest of a cleanup that could not finish) would pass as a checkout and put the worker on main's.
    leftover = managed and not (target / ".git").exists()
    if (
        not leftover and target.exists()
        and repo_common is not None and _path_key(_git_common_dir(target)) == _path_key(repo_common)
    ):
        if not _is_half_made_worktree(target):
            return
        _kb._log.warning("Rebuilding half-made worktree %s (its checkout never finished)", target)
        _cleanup_failed_worktree_add(str(repo_root), target, None)
    target.parent.mkdir(parents=True, exist_ok=True)
    if managed:
        ensure_worktrees_excluded(repo_root)
    excluded: list[str] = []
    if _git_branch_exists(repo_root, branch_name):
        args = ["worktree", "add", str(target), branch_name]
    else:
        excluded = _worktreeexclude_entries(repo_root)
        args = ["worktree", "add", *(["--no-checkout", "--lock"] if excluded else []),
                "-b", branch_name, str(target), "HEAD"]
    # Whatever is in ``target`` before the add belongs to someone else and must survive its failure.
    was_free = not _has_entries(target)
    deadline = time.monotonic() + _WORKTREE_ADD_TIMEOUT
    try:
        result = _git(repo_root, *_PARALLEL_CHECKOUT, *args, timeout=_WORKTREE_ADD_TIMEOUT, own_group=True)
    except subprocess.TimeoutExpired:
        if was_free:
            _cleanup_failed_worktree_add(str(repo_root), target, None)
        raise
    if result.returncode != 0:
        # Nothing in ``target``: git refused before creating anything. Cleaning up then would unlock
        # and prune an existing entry, e.g. a worktree locked because its disk is not mounted.
        if was_free and _has_entries(target):
            _cleanup_failed_worktree_add(str(repo_root), target, None)
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"git worktree add failed for {target} on branch {branch_name}: {stderr}"
        )
    if excluded:
        _fill_sparse_worktree(repo_root, target, branch_name, excluded, deadline)


def _anchored_worktree(repo_root: Path, task_id: str, branch_name: str) -> tuple[Path, str]:
    """Materialize the canonical ``<repo>/.worktrees/<task-id>`` worktree."""
    target = repo_root / ".worktrees" / task_id
    _ensure_git_worktree(repo_root, target, branch_name)
    return target, branch_name


def _resolve_created_workspace_path(
    board: Optional[str],
    workspace_kind: str,
    workspace_path: Optional[str],
    project_repo: Optional[str],
) -> Optional[str]:
    """Path to persist, or raise if a worktree has nothing to anchor on.

    Dir and worktree tasks with no path and no project repo inherit the board
    ``default_workdir``. Scratch must not: cleanup would then target the user's
    tree. A blank path counts as missing.

    A worktree that still has no path, no project repo, and no board default
    cannot be materialized at dispatch. ``create_task`` rejects it here so the
    dispatcher does not burn spawn retries into ``gave_up``. The spawn-time
    ``ValueError`` in ``_resolve_worktree_workspace`` stays for rows already
    stored or written by a direct DB edit.
    """
    path = str(workspace_path).strip() if workspace_path is not None else ""
    if path:
        return workspace_path
    board_default = ""
    if not project_repo and workspace_kind in {"dir", "worktree"}:
        raw = _kb._board_meta_for(board).get("default_workdir")
        board_default = str(raw).strip() if raw else ""
        if board_default:
            return board_default
    if workspace_kind == "worktree" and not project_repo:
        slug = board if board else _kb.get_current_board()
        raise ValueError(
            "cannot create a task with workspace_kind=worktree but no "
            f"workspace_path, and board {slug!r} has no default_workdir set. "
            "Set a board default workdir (a git repo), link a project, or "
            "create the task with --workspace worktree:<absolute-repo-path>."
        )
    return None


def _resolve_worktree_workspace(task: Task, *, board: Optional[str] = None) -> tuple[Path, str]:
    """Resolve + materialize a linked git worktree for ``task``. With no
    ``task.workspace_path`` the anchor is the board's ``default_workdir`` so
    every worktree lands under a board-owned repo (``<repo>/.worktrees/<id>``)
    instead of the dispatcher's incidental CWD (whatever dir the gateway was
    launched from); with no anchor configured we fail loudly rather than guess."""
    branch_name = (task.branch_name or "").strip() or f"wt/{task.id}"
    if not task.workspace_path:
        board_slug = board if board else _kb.get_current_board()
        board_default = (_kb.read_board_metadata(board_slug).get("default_workdir") or "").strip()
        if not board_default:
            # create_task rejects this shape. Kept for rows stored before that
            # check and for a direct DB edit that bypasses it.
            raise ValueError(
                f"task {task.id} has workspace_kind=worktree but no workspace_path, "
                f"and board {board_slug!r} has no default_workdir set. Set a board "
                "default workdir (a git repo) or create the task with "
                "--workspace worktree:<absolute-repo-path>."
            )
        anchor = Path(board_default).expanduser()
        if not anchor.is_absolute():
            raise ValueError(
                f"board {board_slug!r} default_workdir {board_default!r} is not "
                "absolute; use an absolute path to a git repo"
            )
        repo_root = _git_toplevel(anchor)
        if repo_root is None:
            raise ValueError(
                f"task {task.id} has workspace_kind=worktree but board "
                f"{board_slug!r} default_workdir {board_default!r} is not inside a git repo"
            )
        return _anchored_worktree(repo_root, task.id, branch_name)

    requested = Path(task.workspace_path).expanduser()
    if not requested.is_absolute():
        raise ValueError(
            f"task {task.id} has non-absolute worktree path "
            f"{task.workspace_path!r}; use an absolute path"
        )
    requested_resolved = requested.resolve(strict=False)

    # Its git toplevel is itself, so a half-made tree must skip both branches below; the
    # ``_ensure_git_worktree`` at the end rebuilds it in place.
    half_made = _is_half_made_worktree(requested)
    if not half_made and requested.exists() and _is_linked_worktree_checkout(requested):
        actual_branch = _git_current_branch(requested)
        if actual_branch == branch_name:
            return requested_resolved, actual_branch
        # The requested path is an existing checkout of a DIFFERENT task's
        # branch (decompose children inherit the root's workspace_path
        # verbatim, so siblings all point here). Reusing it would run this task
        # on the other task's branch — silent cross-task provenance corruption,
        # unsafe under concurrency — so fall back to our own worktree.
        fallback_root = _repo_root_for_worktree_target(requested.parent)
        if fallback_root is not None:
            fallback = fallback_root / ".worktrees" / task.id
            if _path_key(fallback.resolve(strict=False)) != _path_key(requested_resolved):
                _ensure_git_worktree(fallback_root, fallback, branch_name)
                return fallback.resolve(strict=False), branch_name
        # No repo to anchor a fallback on (or the occupied path IS this task's
        # own canonical worktree): keep the legacy reuse rather than fail dispatch.
        return requested_resolved, actual_branch or branch_name

    repo_root = None if half_made else _git_toplevel(requested)
    if repo_root is not None and _path_key(requested_resolved) == _path_key(repo_root):
        return _anchored_worktree(repo_root, task.id, branch_name)

    repo_root = _repo_root_for_worktree_target(requested.parent)
    if repo_root is None:
        raise ValueError(
            f"task {task.id} worktree path {task.workspace_path!r} is not inside a git repo "
            "and does not point at a git repo root"
        )
    _ensure_git_worktree(repo_root, requested, branch_name)
    return requested, branch_name


def resolve_workspace(task: Task, *, board: Optional[str] = None) -> Path:
    """Resolve (and create if needed) the workspace for a task.

    ``scratch``: ``<board-root>/workspaces/<id>/`` — path-stable across the
    dispatcher and every profile worker. ``dir``: ``workspace_path``, created
    if missing; MUST be absolute (relative paths would resolve against the
    dispatcher's CWD — confused-deputy traversal). ``worktree``: a linked git
    worktree; a repo-root ``workspace_path`` anchors ``<repo>/.worktrees/<id>``,
    a concrete path is created/reused, none -> the board's ``default_workdir``
    (raises if unset rather than guessing). Persist via ``set_workspace_path``.
    """
    kind = task.workspace_kind or "scratch"
    if kind == "worktree":
        return _resolve_worktree_workspace(task, board=board)[0]
    if kind == "scratch" and not task.workspace_path:
        p = _kb.workspaces_root(board=board) / task.id
    elif kind == "scratch":
        # Legacy explicit-path scratch tasks get the same absolute-path guard
        # as dir: — same threat model.
        p = Path(task.workspace_path).expanduser()
        if not p.is_absolute():
            raise ValueError(
                f"task {task.id} has non-absolute workspace_path "
                f"{task.workspace_path!r}; workspace paths must be absolute"
            )
    elif kind == "dir":
        if not task.workspace_path:
            raise ValueError(f"task {task.id} has workspace_kind=dir but no workspace_path")
        p = Path(task.workspace_path).expanduser()
        if not p.is_absolute():
            raise ValueError(
                f"task {task.id} has non-absolute workspace_path "
                f"{task.workspace_path!r}; use an absolute path "
                f"(relative paths are ambiguous against the dispatcher's CWD)"
            )
    else:
        raise ValueError(f"unknown workspace_kind: {kind}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _set_task_column(conn: sqlite3.Connection, task_id: str, column: str, value: str) -> None:
    with _kb.write_txn(conn):
        conn.execute(f"UPDATE tasks SET {column} = ? WHERE id = ?", (value, task_id))


def set_workspace_path(conn: sqlite3.Connection, task_id: str, path: Path | str) -> None:
    _set_task_column(conn, task_id, "workspace_path", str(path))


def set_branch_name(conn: sqlite3.Connection, task_id: str, branch_name: str) -> None:
    _set_task_column(conn, task_id, "branch_name", str(branch_name))


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
