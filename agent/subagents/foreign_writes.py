"""Which files a still-running delegated worker has written, read from the live-transcript manifests.

The terminal's foreign-writer git guard asks this before `git add` / `git commit`. ``live_log``
records the host pid + start time, each task's terminal ``task_id`` and its ``files_written``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from agent.subagents.live_log import live_transcript_root
from gateway.status import _pid_exists, get_process_start_time, start_time_fingerprints_match

logger = logging.getLogger(__name__)


def _host_alive(manifest: dict[str, Any]) -> bool:
    """The manifest's host process still runs: pid exists and its start time matches (no PID
    reuse). A manifest without them predates the fields and proves nothing, so it is not live."""
    pid, recorded = manifest.get("pid"), manifest.get("pid_start")
    if not isinstance(pid, int) or not isinstance(recorded, int) or not _pid_exists(pid):
        return False
    current = get_process_start_time(pid)
    return current is not None and start_time_fingerprints_match(recorded, current)


def live_foreign_writes(checkout_root: Path | str, caller_task_id: Optional[str],
                        root: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """``{path: {"delegation_id", "log"}}`` for files under ``checkout_root`` written by a delegated
    task that is still running in a live process and is not the caller (``caller_task_id`` is the
    terminal task_id of the asking agent; a parent's differs from its children's).

    Liveness is status ``running``, no ``completed`` on the manifest, and the host pid alive with a
    matching start time; no age cutoff, so a long worker stays protected (t_f1500e3d#6). Fails
    open: an unreadable manifest is skipped with a debug log.
    """
    out: dict[str, dict[str, Any]] = {}
    base = Path(checkout_root)
    root_dir = root if root is not None else live_transcript_root()
    if not root_dir.is_dir():
        return out
    for mp in root_dir.glob("*/manifest.json"):
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8-sig"))
            if manifest.get("completed") or not _host_alive(manifest):
                continue
            for task in manifest.get("tasks", []):
                writer = task.get("task_id")
                if task.get("status") != "running" or not writer or writer == caller_task_id:
                    continue
                for p in task.get("files_written") or []:
                    if Path(p).is_relative_to(base):
                        out.setdefault(str(p), {"delegation_id": manifest.get("delegation_id") or mp.parent.name,
                                                "log": task.get("log")})
        except (OSError, ValueError, TypeError, AttributeError) as exc:  # unreadable or malformed: fail open
            logger.debug("live_foreign_writes: skipping %s: %s", mp, exc)
    return out
