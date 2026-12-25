"""Network log for sandboxed Kanban workers: an audit-only HTTP(S) forward proxy.

``kanban.egress.mode`` is ``off`` (default), ``audit`` or ``enforce`` (not implemented: refused). It
applies only to workers that ``kanban.sandbox`` already sandboxes. In ``audit`` the worker's proxy
variables point at a loopback listener, and every connection made through it appends one JSON line to
``<hermes root>/logs/kanban-egress/<UTC date>.jsonl``: start time, card, run, project, host, port, bytes
each way, and whether the upstream connect worked. HTTPS is tunnelled, never decrypted. URL paths,
headers and bodies are never logged; for plain ``http://`` they pass through memory only.

Failing open is the contract: nothing here may cost a worker its network.

- The gateway binds the listener (:func:`open_link`) and hands it to the sandbox forwarder, which holds
  it for the worker's whole life. No listener, or a worker env that already has a proxy: the worker runs
  without a network log and its log says so.
- The proxy runs as the forwarder's child. If it dies, the forwarder writes one warning and serves the
  same listener itself (:class:`ProxyGuard`). Connections open at that moment break and lose their line.
- A log line that cannot be written is dropped, with one warning.

Not seen (audit is cooperative; the sandbox shares the host network): clients that ignore proxy
variables (ssh, JVM tools such as Gradle, raw sockets, DNS), and loopback, which ``NO_PROXY`` skips.

Nothing here knows about bwrap: ``serve`` takes an inherited socket (``--fd``) or an address
(``--listen HOST:PORT``), so the same proxy can sit outside a gVisor or microVM sandbox.

Only stdlib imports at module level: the forwarder runs this file as a script.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence
from urllib.parse import urlsplit

EGRESS_OFF = "off"
EGRESS_AUDIT = "audit"
EGRESS_ENFORCE = "enforce"

_PROXY_KEYS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
_ANY_PROXY_KEYS = (*_PROXY_KEYS, "ALL_PROXY", "all_proxy")
_NO_PROXY = "localhost,127.0.0.1,::1"
_LABELS = ("card", "run", "project")

_HEAD_LIMIT = 64 * 1024
_HEAD_TIMEOUT_S = 60
_CONNECT_TIMEOUT_S = 30
_STOP_TIMEOUT_S = 5
_HOST_RE = re.compile(r"[a-z0-9._:%-]{1,253}")
_WARNING_PREFIX = "[kanban egress] WARNING: "


def egress_log_dir(hermes_root: Path) -> Path:
    return Path(hermes_root) / "logs" / "kanban-egress"


# ---------------------------------------------------------------------------
# Gateway side: the listener and the worker's env
# ---------------------------------------------------------------------------

@dataclass
class EgressLink:
    """The bound listener and what the sandbox builder needs to route a worker through it."""

    fd: int
    env: dict[str, str]
    spec: str
    log_dir: Path


def open_link(labels: Mapping[str, Any], worker_env: Mapping[str, str],
              hermes_root: Path) -> tuple[Optional[EgressLink], str]:
    """``(link, "")``, or ``(None, warning)`` when this worker has to run without a network log. The
    caller owns ``link.fd``."""
    if any(worker_env.get(k) for k in _ANY_PROXY_KEYS):
        return None, _WARNING_PREFIX + "no network log, the worker env already sets a proxy\n"
    log_dir = egress_log_dir(hermes_root)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        listener = socket.create_server(("127.0.0.1", 0), backlog=128)
    except OSError as exc:
        return None, _WARNING_PREFIX + f"no network log, the proxy could not be set up: {exc}\n"
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    bypass = worker_env.get("NO_PROXY") or worker_env.get("no_proxy")
    no_proxy = f"{bypass},{_NO_PROXY}" if bypass else _NO_PROXY
    env = {**dict.fromkeys(_PROXY_KEYS, url), "NO_PROXY": no_proxy, "no_proxy": no_proxy,
           "NODE_USE_ENV_PROXY": "1"}  # Node's fetch ignores proxy variables without it
    spec = {"log_dir": str(log_dir), **{k: labels.get(k) for k in _LABELS}}
    return EgressLink(fd=listener.detach(), env=env, spec=json.dumps(spec), log_dir=log_dir), ""


# ---------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------

def _warn(text: str) -> None:
    with contextlib.suppress(OSError, ValueError):  # a closed stderr must not stop the traffic
        print(_WARNING_PREFIX + text, file=sys.stderr, flush=True)


class ConnectionLog:
    """Appends one JSON line per connection; the first failure warns, later ones are silent."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self._dir = Path(spec["log_dir"])
        self._labels = {k: spec.get(k) for k in _LABELS}
        self._warned = False

    def __call__(self, started: float, host: str, port: int, up: int, down: int, ok: bool) -> None:
        stamp = time.gmtime(started)
        line = json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", stamp), **self._labels, "host": host,
                           "port": port, "bytes_up": up, "bytes_down": down, "ok": ok}) + "\n"
        try:
            fd = os.open(self._dir / time.strftime("%Y-%m-%d.jsonl", stamp),
                         os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode("ascii"))  # one write: proxies of parallel workers share the file
            finally:
                os.close(fd)
        except OSError as exc:
            if not self._warned:
                self._warned = True
                _warn(f"network log not written, the worker continues: {exc}")


def _clean_host(host: Optional[str]) -> str:
    host = (host or "").lower().rstrip(".")
    if not _HOST_RE.fullmatch(host):
        raise ValueError("bad host")
    return host


def parse_request(head: bytes) -> tuple[str, int, Optional[bytes]]:
    """``(host, port, head to forward)`` of a proxy request; the head is None for ``CONNECT``. Raises
    ValueError for anything else. A plain request is rewritten to origin form with ``Connection:
    close``, so one client connection carries one request to one host."""
    request, *headers = head.decode("latin-1").rstrip("\r\n").split("\r\n")
    method, target, version = request.split(" ")
    if method == "CONNECT":
        parts = urlsplit(f"//{target}")
        if parts.port is None:
            raise ValueError("CONNECT without a port")
        return _clean_host(parts.hostname), parts.port, None
    parts = urlsplit(target)
    if parts.scheme.lower() != "http":
        raise ValueError("not a proxy request")
    named = [(h.partition(":")[0].strip().lower(), h) for h in headers]
    upgrade = any(n == "connection" and "upgrade" in h.lower() for n, h in named)
    dropped = {"proxy-connection", "proxy-authorization", "keep-alive"} | (set() if upgrade else {"connection"})
    kept = [h for n, h in named if n not in dropped] + ([] if upgrade else ["Connection: close"])
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    forward = "\r\n".join([f"{method} {path} {version}", *kept, "", ""]).encode("latin-1")
    return _clean_host(parts.hostname), parts.port or 80, forward


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, count: Callable[[int], None]) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        count(len(data))
        await writer.drain()
    writer.write_eof()


class AuditProxy:
    def __init__(self, log: Callable[..., None]) -> None:
        self._log = log
        self._open: set[asyncio.Task] = set()

    async def serve(self, listener: socket.socket, stop: asyncio.Event) -> None:
        """Serve until ``stop``; connections still open then are closed and logged."""
        server = await asyncio.start_server(self._client, sock=listener, limit=_HEAD_LIMIT)
        try:
            await stop.wait()
        finally:
            server.close()
            for task in self._open:
                task.cancel()
            await asyncio.gather(*self._open, return_exceptions=True)

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._open.add(task)
        try:
            await self._proxy(reader, writer)
        except (OSError, asyncio.CancelledError):  # a peer reset, or the proxy is stopping
            pass
        finally:
            self._open.discard(task)
            writer.close()

    async def _proxy(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        started = time.time()
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), _HEAD_TIMEOUT_S)
            host, port, forward = parse_request(head)
        except (asyncio.IncompleteReadError, TimeoutError):
            return  # opened and never used
        except (ValueError, asyncio.LimitOverrunError):
            writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            return
        moved = {"up": 0, "down": 0}
        upstream = None
        try:
            try:
                up_reader, upstream = await asyncio.wait_for(
                    asyncio.open_connection(host, port, happy_eyeballs_delay=0.25), _CONNECT_TIMEOUT_S)
            except (OSError, ValueError):  # TimeoutError is an OSError; ValueError: a host IDNA refuses
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if forward is None:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                upstream.write(forward)
                moved["up"] += len(forward)
            await self._splice(reader, writer, up_reader, upstream, moved)
        finally:
            self._log(started, host, port, moved["up"], moved["down"], upstream is not None)
            if upstream is not None:
                upstream.close()

    @staticmethod
    async def _splice(reader, writer, up_reader, upstream, moved: dict[str, int]) -> None:
        def add(way: str) -> Callable[[int], None]:
            return lambda n: moved.__setitem__(way, moved[way] + n)

        up = asyncio.create_task(_pump(reader, upstream, add("up")))
        down = asyncio.create_task(_pump(up_reader, writer, add("down")))
        try:
            await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            if not down.done() and up.exception() is None:
                await asyncio.wait({down})  # the client half-closed: its answer is still coming
        finally:
            up.cancel()
            down.cancel()
            await asyncio.gather(up, down, return_exceptions=True)


# ---------------------------------------------------------------------------
# Forwarder side: keep the listener served for the worker's whole life
# ---------------------------------------------------------------------------

class ProxyGuard:
    """Runs the proxy as a child on an inherited listener and takes the listener over if it dies."""

    def __init__(self, fd: int, spec: str) -> None:
        os.set_inheritable(fd, False)  # the sandboxed worker must not hold its own auditor's listener
        self._listener = socket.socket(fileno=fd)
        self._spec = json.loads(spec)
        self._stopping = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop: Optional[asyncio.Event] = None
        self._lock = threading.Lock()
        # stdin is the lifeline: EOF means this forwarder is gone, however it died. An own process group
        # keeps a worker's SIGTERM from cutting the network while the worker still flushes. stdout is
        # the worker's frame pipe, so the child must not hold it.
        try:
            self._child: Optional[subprocess.Popen] = subprocess.Popen(
                [sys.executable, "-P", str(Path(__file__).resolve()), "serve", "--fd", str(fd), "--spec", spec],
                # detached-spawn: ok — EOF on its stdin ends it when this forwarder dies, SIGKILL included
                pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, process_group=0)
        except OSError:
            self._child = None
        self._thread = threading.Thread(target=self._watch, name="kanban-egress-guard", daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        # health: allow HX006 -- unbounded by design, the wait IS the proxy's lifetime
        rc = self._child.wait() if self._child is not None else "not started"
        with self._lock:
            if self._stopping:
                return
            self._loop = asyncio.new_event_loop()
            self._stop = asyncio.Event()
        _warn(f"the network log proxy died (exit {rc}); the worker continues, connections open at that "
              "moment are missing from the log")
        try:
            self._loop.run_until_complete(AuditProxy(ConnectionLog(self._spec)).serve(self._listener, self._stop))
        finally:
            self._loop.close()

    def stop(self) -> None:
        """The worker has ended: let whoever serves log the connections still open, then return."""
        with self._lock:
            self._stopping = True
        if self._loop is not None and self._stop is not None:
            with contextlib.suppress(RuntimeError):  # the loop has already ended
                self._loop.call_soon_threadsafe(self._stop.set)
        elif self._child is not None and self._child.stdin is not None:
            self._child.stdin.close()
        self._thread.join(_STOP_TIMEOUT_S)
        if self._child is not None and self._child.poll() is None:
            self._child.kill()


async def _serve_until_eof(listener: socket.socket, spec: Mapping[str, Any]) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stop.set)  # windows-footgun: ok — the bwrap sandbox is Linux-only

    def lifeline() -> None:
        while os.read(0, 4096):
            pass
        with contextlib.suppress(RuntimeError):  # SIGTERM already ended the loop
            loop.call_soon_threadsafe(stop.set)

    threading.Thread(target=lifeline, name="kanban-egress-lifeline", daemon=True).start()
    await AuditProxy(ConnectionLog(spec)).serve(listener, stop)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def read_log(log_dir: Path) -> Iterator[dict[str, Any]]:
    """Every readable record, oldest file first. A torn line (full disk) is skipped."""
    for path in sorted(log_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("host"):
                    yield record


def summarize(records: Iterable[Mapping[str, Any]], project: Optional[str] = None) -> list[dict[str, Any]]:
    """One row per project, host and port: first seen, connection count, how many failed to connect."""
    rows: dict[tuple, dict[str, Any]] = {}
    for r in records:
        name = r.get("project") or "-"
        if project and name != project:
            continue
        row = rows.setdefault((name, r["host"], r.get("port")), {
            "project": name, "host": r["host"], "port": r.get("port"), "first_seen": r.get("time") or "",
            "count": 0, "failed": 0})
        row["first_seen"] = min(row["first_seen"], r.get("time") or "")
        row["count"] += 1
        row["failed"] += not r.get("ok")
    return sorted(rows.values(), key=lambda x: (x["project"], -x["count"], x["host"], x["port"] or 0))


def run_report(*, hermes_root: Optional[Path] = None, project: Optional[str] = None, as_json: bool = False) -> int:
    """``hermes kanban egress-report``: the hosts each project reached, for the later allow-list."""
    if hermes_root is None:
        from hermes_constants import get_default_hermes_root
        hermes_root = Path(get_default_hermes_root())
    log_dir = egress_log_dir(hermes_root)
    rows = summarize(read_log(log_dir), project)
    if as_json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print(f"No worker connections logged in {log_dir} (kanban.egress.mode: audit turns the log on).")
        return 0
    width = max(len(f"{r['host']}:{r['port']}") for r in rows)
    for name in dict.fromkeys(r["project"] for r in rows):
        print(name)
        for r in (r for r in rows if r["project"] == name):
            failed = f"  ({r['failed']} failed)" if r["failed"] else ""
            address = f"{r['host']}:{r['port']}"
            print(f"  {address:<{width}}  first {r['first_seen']}  {r['count']}x{failed}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="kanban_egress")
    serve = parser.add_subparsers(dest="command", required=True).add_parser("serve")
    where = serve.add_mutually_exclusive_group(required=True)
    where.add_argument("--fd", type=int, help="inherited listening socket")
    where.add_argument("--listen", metavar="HOST:PORT", help="address to bind")
    serve.add_argument("--spec", required=True, help="JSON: log_dir, card, run, project")
    args = parser.parse_args(argv)
    if args.fd is not None:
        listener = socket.socket(fileno=args.fd)
    else:
        host, _, port = args.listen.rpartition(":")
        listener = socket.create_server((host, int(port)), backlog=128)
    asyncio.run(_serve_until_eof(listener, json.loads(args.spec)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
