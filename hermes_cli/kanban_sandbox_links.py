"""Files in a worker-writable folder that are also a file elsewhere (hardlinks), and giving the folder its own copies.

A sandboxed worker that edits such a file in place changes the other one too, which the host may run. The worker
cannot make the link itself: it comes from ``uv`` (link mode hardlink) or a local ``git clone`` run on the host.

``python3 -m hermes_cli.kanban_sandbox_links [--fix] [--skip DIR]... DIR...`` prints the counts per folder and exits
1 while shared files remain; only ``--fix`` changes anything. Run it with no worker busy in the folders: a write
during the copy of that very file can be lost.

Only stdlib imports, so the file also runs by its path.
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
import shlex
import stat
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

logger = logging.getLogger(__name__)

_Inode = tuple[int, int]


def _walk(root: Path, skip: Iterable[Path]) -> Iterator[tuple[str, str, int, os.stat_result]]:
    """``(folder, name, folder fd, stat)`` of every regular file below ``root``, outside the ``skip`` folders.

    A worker may change the tree meanwhile, so no link is followed: every step goes through the folder's fd.
    """
    skipped = {os.path.realpath(s) for s in skip}

    def unreadable(exc: OSError) -> None:
        if not isinstance(exc, FileNotFoundError):
            logger.warning("cannot read %s, its files are not checked: %s", exc.filename, exc.strerror)

    for folder, dirs, files, fd in os.fwalk(os.path.realpath(root), onerror=unreadable):
        dirs[:] = [d for d in dirs if os.path.join(folder, d) not in skipped]
        for name in files:
            try:
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue  # gone since the listing
            if stat.S_ISREG(st.st_mode):
                yield folder, name, fd, st


def shared_files(root: Path, skip: Iterable[Path] = ()) -> dict[_Inode, list[str]]:
    """``{(device, inode): paths below root}`` of the regular files with a link outside ``root``.

    A link in a ``skip`` folder counts as outside.
    """
    paths: dict[_Inode, list[str]] = defaultdict(list)
    links: dict[_Inode, int] = {}
    for folder, name, _fd, st in _walk(root, skip):
        if st.st_nlink > 1:
            key = (st.st_dev, st.st_ino)
            paths[key].append(os.path.join(folder, name))
            links[key] = st.st_nlink
    return {key: found for key, found in paths.items() if links[key] > len(found)}


def _own_copy(name: str, fd: int, key: _Inode) -> bool:
    """Replace ``name`` in the folder ``fd`` with a copy of itself; False when it is no longer the file ``key``."""
    src = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        st = os.fstat(src)
        if (st.st_dev, st.st_ino) != key:
            return False
        tmp = f".unshare-{secrets.token_hex(8)}"
        dst = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        try:
            try:
                while os.sendfile(dst, src, None, 1 << 24):
                    pass
                os.fchmod(dst, stat.S_IMODE(st.st_mode))
                os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))  # Python checks a .pyc against its source's mtime
            finally:
                os.close(dst)
            os.rename(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            os.unlink(tmp, dir_fd=fd)
            raise
        return True
    finally:
        os.close(src)


def unshare(root: Path, skip: Iterable[Path] = ()) -> int:
    """Give ``root`` its own copy of each of its :func:`shared_files`; how many paths were replaced.

    A file that cannot be copied, or that changed since the scan, stays as it is.
    """
    skip = list(skip)
    keys = shared_files(root, skip).keys()
    copied = 0
    for folder, name, fd, st in _walk(root, skip) if keys else ():
        key = (st.st_dev, st.st_ino)
        if key not in keys:
            continue
        try:
            copied += _own_copy(name, fd, key)
        except OSError as exc:
            logger.warning("%s keeps its link: %s", os.path.join(folder, name), exc)
    return copied


def check_shared_files(roots: Iterable[Path], skip: Iterable[Path]) -> dict:
    """The self-test row over the folders a worker may write; a missing folder has nothing to share."""
    skip = list(skip)
    found = {root: paths for root in roots
             if root.is_dir() and (paths := [p for links in shared_files(root, skip).values() for p in links])}
    if not found:
        return {"check": "shared files", "ok": True, "detail": "none"}
    paths = [p for listed in found.values() for p in listed]
    skips = [arg for s in skip for arg in ("--skip", str(s))]
    fix = shlex.join([sys.executable, "-P", os.path.abspath(__file__), "--fix", *skips, *map(str, found)])
    return {"check": "shared files", "ok": False,
            "detail": f"{len(paths)} files a worker may write are also files elsewhere on the host: "
                      f"{', '.join(paths[:3])}{', ...' if len(paths) > 3 else ''}; with no card running: {fix}"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m hermes_cli.kanban_sandbox_links",
                                     description="Find files that are also a file outside the folder (hardlinks).")
    parser.add_argument("--fix", action="store_true", help="give the folder its own copy of each")
    parser.add_argument("--skip", action="append", default=[], type=Path, metavar="DIR", help="leave this folder out")
    parser.add_argument("folders", nargs="+", type=Path, metavar="DIR")
    args = parser.parse_args(argv)
    for folder in args.folders:
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder")
    left = 0
    for folder in args.folders:
        copied = unshare(folder, args.skip) if args.fix else 0
        still = sum(map(len, shared_files(folder, args.skip).values()))
        left += still
        print(f"{folder}: {copied} copied, {still} still shared")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
