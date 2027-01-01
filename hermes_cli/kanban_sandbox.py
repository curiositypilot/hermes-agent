"""Kanban worker sandbox: run a Kanban card's agent inside bubblewrap.

The agent runs in the gateway's managed worker (``python -m agent.managed_worker``, spawned by
``gateway/session_managed_worker.py``); :func:`plan_for_managed_worker` wraps that spawn. The
dispatcher's thin client (``hermes_cli.kanban_worker_client``) holds no agent and only dials
``gateway.sock``, so it stays unwrapped (:func:`thin_client_preflight` only defers a spawn the
gateway could not sandbox).

Opt-in per host and tenant (``kanban.sandbox: bwrap`` + ``kanban.sandbox_tenants``); off by
default. A card with a skill in ``kanban.sandbox_exempt_skills`` runs unsandboxed (host-side
Hindsight docker work). Policy, ported from the 2026-10 sandbox prototype (decision card t_60716020):

- ``/`` read-only, ``~/.hermes`` included; read-write for ``HERMES_RW_DIRS`` and the install locks
  in it (:func:`hermes_root_binds`), the task workspace, for a git worktree the repo's common git
  dir, and the tenant's own folders from ``kanban.sandbox_rw_paths`` (:func:`resolve_rw_paths`
  refuses one that touches a mask).
- ``~/.cache``, ``~/.hermes/cache/uv`` and ``~/.hermes/cache/tool-stores`` are writable but always the
  tenant's own persistent copies (:func:`resolve_private_caches`): the host imports bytecode from the first,
  uv hardlinks the files of the first two into host venvs, and host test runs execute the toolchains in the
  third. ``~/.local/share/uv`` (Pythons and tools the host runs) is read-only.
- In a granted project folder (``~/workspace/projects/<name>``) the ``code`` folder stays read-only, because
  the host runs repos in it; a repo in there is writable when a grant names it (:func:`project_code_dirs`).
- A file in a writable folder can still be a host file too, through a hardlink made on the host; the
  self-test looks for those (:mod:`hermes_cli.kanban_sandbox_links`).
- A tool folder that holds code the host runs too (``~/.gradle``) goes in ``kanban.sandbox_private_paths``
  instead: at that path the worker gets its tenant's own persistent copy (:func:`resolve_private_paths`).
- The workspace comes from the card, which workers can write, so it must sit in Hermes' own workspace
  folders or one the host lists for the tenant (:func:`allowed_workspace_root`). It is opened, checked
  and bound by fd (:func:`_workspace_binds`), so a link swapped in before the start is not followed.
- Other cards' scratch folders, on every board, are read-only (:func:`scratch_workspace_binds`): a child
  card reads its parent's files there, and the host removes them (``cleanup_scratch_after_run``).
- Other cards' attachments and intake folders (``data/intake``) are read-only too; the card's own are
  writable, and a new intake goes to ``data/intake-new`` (:mod:`hermes_cli.kanban_sandbox_records`).
  ``kanban/logs`` stays writable across cards.
- The rest of ``data`` is read-only, because host jobs read their settings and unsent texts from it; only
  ``DATA_RW_DIRS`` and ``DATA_RW_FILES``, which a worker's own plugins write, are writable (:func:`data_binds`).
- Read-only whatever the workspace is: the files that decide what runs outside the sandbox
  (``CONTROL_PATHS`` of the root and of every profile, the live ``hermes-agent`` checkout, the git
  hooks and config; :func:`control_binds`).
- Until ``kanban.db`` has moved to ``kanban/db/`` (:func:`board_moved`) the root stays writable
  apart from those control files, because SQLite creates files beside the database.
- Private ``/tmp`` and a per-run scratch dir: the shared ``~/.hermes/cache/scratch`` (which holds
  other sessions' ``hermes_rpc_*.sock`` kernel sockets) is covered by a tmpfs and only this run's
  ``kanban-<task>-r<run>`` subdir is bound back; ``TMPDIR`` and :func:`hermes_constants.get_scratch_dir`
  both resolve to it (``HERMES_SANDBOX_SCRATCH_DIR``). ``/var/tmp`` is private too, bound from the
  run's ``<scratch>/.var-tmp``: disk-backed, because the test runner and ``tests/conftest.py`` keep
  their scratch roots under ``/var/tmp`` and a full run writes gigabytes.
- ``GRADLE_OPTS`` puts Gradle's daemon registry (port and token) in that per-run scratch: sandboxes share
  loopback and can read each other's workspaces, so a registry in a workspace would let another tenant
  run code in this worker's daemon. The host's own ``GRADLE_OPTS`` is not passed on.
- tmpfs over the account-level credential stores (``MASKED_HOME_DIRS``, ``MASKED_HERMES_DIRS``) and
  ``$XDG_RUNTIME_DIR`` (hides the systemd user bus, which can run commands on the host).
- Read-only tmpfs over the folders that hold copies of the whole home (``HIDDEN_COPY_DIRS``): the home
  repo's ``.git`` and ``.worktrees``, and ``checkpoints`` and ``backups`` of the root and of every profile.
  Git in ``~/.hermes`` itself therefore does not work for a worker; ``hermes-agent`` is its own repo.
  The newest good copy of ``config.yaml`` stays readable (:func:`_config_copy_binds`).
- The same read-only tmpfs over what past chats and host tools wrote down (``HIDDEN_HISTORY_DIRS``), and
  ``/dev/null`` over the chat history ``state.db*``, of the root and of every profile, the worker's own
  included: keys pasted into a chat end up there. ``session_search`` therefore refuses in the sandbox, and
  the host fills in the run's token usage (:func:`hermes_cli.kanban_run_usage.fill_run_usage`).
- A card listed in ``kanban.sandbox_ssh_keys`` gets those key files of ``~/.ssh`` back, read-only
  (:func:`resolve_ssh_keys`); per card, because a key is a login on another machine. The rest of
  ``~/.ssh`` stays hidden, and no other card's sandbox changes.
- ``/dev/null`` over wallets, the Telegram user session, ``.anthropic_oauth.json``, project
  ``.env`` files holding bank/transcription keys, ``.env`` backups, other profiles' ``.env`` /
  ``auth.json``, and every gateway control / loop-tick socket present at spawn, except the one
  control socket the managed worker's owner answers on (``allow_control_socket``).
- ``~/.hermes/.env`` (and the assignee profile's ``.env``) replaced by a Tier-1-only copy fed
  through a memfd, so no filtered secret file ever lands on disk.
- ``--clearenv`` plus an allow-list (POSIX basics, ``HERMES_*`` / ``TERMINAL_*`` minus secrets);
  no secret value is ever placed in argv.
- The network is the host's own (no ``--unshare-net``). With ``kanban.egress.mode: audit`` the
  worker's proxy variables point at a logging proxy outside the sandbox (:mod:`hermes_cli.kanban_egress`).

The spawned PID is a tiny signal forwarder (``python -m hermes_cli.kanban_sandbox exec``): bwrap
does not relay SIGTERM into the sandbox, so without it a reclaim/timeout SIGTERM would either
orphan the worker or (with ``--die-with-parent``) SIGKILL it before its graceful flush. The
forwarder relays SIGTERM/SIGINT/SIGHUP to the worker's process group and exits with bwrap's code.

Only stdlib imports at module level: the forwarder and the in-sandbox probe run this module.
"""

from __future__ import annotations

import contextlib
import errno
import glob
import json
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

SANDBOX_OFF = "off"
SANDBOX_BWRAP = "bwrap"
_OFF_VALUES = frozenset({"", "off", "false", "no", "0", "none", "disabled"})

# Marker env vars set inside the sandbox. SCRATCH_ENV is read by hermes_constants.get_scratch_dir.
SANDBOX_ENV = "HERMES_SANDBOX"
SCRATCH_ENV = "HERMES_SANDBOX_SCRATCH_DIR"

# Tier-1 keys kept in the filtered .env (worker-credential-inventory.md section 2): LLM provider
# keys, the repo PAT, terminal/tool settings. Everything else in .env is withheld.
TIER1_ENV_KEYS = frozenset({
    "OPENROUTER_API_KEY", "ANTIGRAVITY_API_KEY", "FEATHERLESS_API_KEY", "GITHUB_PAT",
    "TERMINAL_TIMEOUT", "TERMINAL_LIFETIME_SECONDS", "MESSAGING_CWD", "CAMOFOX_URL",
    "FIRECRAWL_API_URL", "BROWSER_INACTIVITY_TIMEOUT",
})

# Process env allow-list (bwrap --clearenv, then --setenv for these).
_ENV_ALLOW_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TZ", "LANG", "LANGUAGE",
    "VIRTUAL_ENV", "PYTHONUTF8", "PYTHONIOENCODING",
    # The dispatcher pins the running install's root here for `python -m hermes_cli.main` workers.
    "PYTHONPATH",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "all_proxy", "GIT_PAGER", "PAGER", "NO_COLOR",
})
_ENV_ALLOW_PREFIXES = ("HERMES_", "TERMINAL_", "LC_")
_ENV_DENY_EXACT = frozenset({"HERMES_GATEWAY_TOKEN", "HERMES_SCRATCH_DIR", "TMP", "TEMP", "TMPDIR"})
_ENV_DENY_PREFIXES = ("HERMES_DASHBOARD_",)
_SECRET_NAME_RE = re.compile(r"(_TOKEN|_SECRET|_PASSWORD|_PASSWD|_API_KEY|_PRIVATE_KEY|_CREDENTIALS?)$")

# Masks. Home-relative and hermes-root-relative; missing paths are skipped at build time.
# Account-level stores only: a secret inside a project's own folder (``src/<project>/.env``) is not
# listed, because a mask there would also refuse that folder in ``kanban.sandbox_rw_paths``.
MASKED_HOME_DIRS = (
    ".ssh", ".config/gh", ".gnupg",
    # Cloud, wallet, mail and app logins.
    ".config/.wrangler", ".cloudflared", ".config/stellar", ".config/hydroxide", ".config/hermes-webui",
    ".config/anytype", ".anytype", ".config/clawhub", ".garminconnect", ".local/share/keyrings",
    # Other agent CLIs' OAuth logins.
    ".gemini", ".local/share/antigravity-acct2", "snap/codex",
    # Personal browser profiles (cookies, saved passwords).
    ".config/google-chrome", ".config/mozilla", "snap/firefox", ".local/share/chrome-shop-profile",
)
# state-snapshots and migration hold whole copies of .env / auth.json.
MASKED_HERMES_DIRS = ("mcp-tokens", ".wallet-backups", "vault", "secrets", "state-snapshots", "migration")
# Copies of the whole home, live wallet and .env values included: hidden, or the other masks hide only the originals.
HIDDEN_COPY_DIRS = (".git", ".worktrees", "checkpoints", "backups")
PROFILE_HIDDEN_COPY_DIRS = ("checkpoints", "backups")
# What past chats and host tools wrote down, live keys pasted into a chat included; telegram-bot-api has
# the bot token as a folder name.
HIDDEN_HISTORY_DIRS = ("sessions", "session-index", "disk-cleanup", "telegram-bot-api")
PROFILE_HIDDEN_HISTORY_DIRS = ("sessions",)
MASKED_HERMES_FILES = (
    ".solana-wallet.json", ".evm-wallet.json", ".telegram-user-session.session",
    ".bountybook_token.json", ".anthropic_oauth.json", "webui/.signing_key",
    "workspace/projects/finance-management/.env", "workspace/projects/world-mechanics/autodidactics/.env",
    # The control panel's owner secret: whoever holds it posts as the owner.
    "data/memory-view/owner-token",
)
# state.db*: the chat history, with its -wal and -shm.
# Keys and old copies of private data under ~/workspace, as globs relative to the home folder. Only whole
# folders that no grant contains: a mask inside a granted folder refuses the grant. A secret file inside a
# project's folder goes to secrets/sandbox-hidden instead, with a link at its old place.
MASKED_WORKSPACE_DIR_GLOBS = (
    "workspace/backups", "workspace/archive/buzz-removed-*", "workspace/projects/finance-management/secrets",
)
MASKED_HERMES_GLOBS = (".env.bak*", "profiles/*/.env.bak*", "state.db*", "profiles/*/state.db*")
SOCKET_GLOBS = ("gateway.sock", "profiles/*/gateway.sock", "state/*.sock", "profiles/*/state/*.sock")
# uv's Pythons and tools, home-relative. The host runs them, so no bind makes them writable.
UV_DATA_DIR = ".local/share/uv"
# Home-relative: <tenant>/<folder> below it is what a kanban.sandbox_private_paths folder really is in the
# sandbox. No worker may get a folder around or in it, only the one mounted over its target.
PRIVATE_STORE_DIR = ".local/share/hermes-sandbox"
# ``<PROJECTS_DIR>/<project>/code`` holds a project's repos, and the host runs some of them (the control panel).
PROJECTS_DIR = "workspace/projects"
PROJECT_CODE_DIR = "code"
# The store of a self-test without --tenant.
SELFTEST_TENANT = "_selftest"

# What the host runs, or reads to decide what runs outside the sandbox: read-only for a worker, in
# the hermes root and in every profile.
CONTROL_FILES = ("config.yaml", "SOUL.md")
CONTROL_DIRS = ("cron", "scripts", "hooks", "plugins", "bin")
CONTROL_PATHS = (*CONTROL_FILES, *CONTROL_DIRS)
# The writable part of a read-only hermes root, and of the assignee's profile folder.
HERMES_RW_DIRS = ("cache", "kanban", "logs", "worker-outboxes")
PROFILE_RW_DIRS = ("data", "cache", "logs", "worker-outboxes")
# The writable part of a read-only ``data``: what plugins and scripts inside the sandbox write.
DATA_RW_DIRS = (
    "postflight",  # plugins/postflight_gate: receipts
    "policy_gate",  # plugins/policy_gate: audit.jsonl
    "kanban_preflight",  # scripts/kanban_preflight.py: stamps/; plugins/kanban_create_gate: gate.jsonl
    "context_ledger",  # plugins/context_ledger: one file per day
)
DATA_RW_FILES = (
    "ask_contract_gate.jsonl",  # plugins/ask_contract_gate: audit rows
    "memory-system/recalled.jsonl",  # plugins/memory/hindsight/recall_log.py: ids of recalled memories
)
# Host state in ``data`` the self-test checks by name, besides ``data`` itself.
READONLY_DATA_PROBE_DIRS = ("model-routing", "quota", "kanban-orchestrator")
# Locks and leases a worker's own `hermes` takes in the installs it runs from; the code stays read-only.
INSTALL_RW_GLOBS = ("*/.install.lock", "*/pm-runtime/.prepare.lock", "*/environments/*/.leases",
                    "*/pm-runtime/generations/*/.leases")
# Code and docs the self-test checks by name, besides the root itself.
READONLY_PROBE_DIRS = ("skills", "tools", "venvs", "workspace", "installs")
_UNMOVED_BOARD_WARNING = ("[kanban sandbox] warning: kanban.db still sits directly in the hermes root, so the "
                          "whole root stays writable; run scripts/kanban_db_relocate.py\n")
# Root only: the host's approvals of cards that run unsandboxed (kanban_host_seal.APPROVALS_DIR).
APPROVALS_DIR = "kanban-approvals"
SSH_CONFIG_DROPINS = Path("/etc/ssh/ssh_config.d")


class SandboxUnavailable(RuntimeError):
    """The host cannot build the configured sandbox (no bwrap). Infrastructure, never the card's
    fault; the dispatcher defers the spawn instead of running the worker unsandboxed."""


class WorkspaceRefused(SandboxUnavailable):
    """The card's workspace is in no folder the host allows. The card's fault: it waits for MB."""

    def __init__(self, folder: Path) -> None:
        super().__init__(f"workspace {str(folder)!r} is not in a folder this card's project may use "
                         "(kanban.sandbox_workspaces, kanban.sandbox_rw_paths)")
        self.folder = folder


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _tenant_list(raw: Any) -> list[str]:
    if raw is None or raw is False:
        return []
    if isinstance(raw, str):
        items: Iterable[Any] = raw.split(",")
    elif isinstance(raw, (list, tuple, set)):
        items = raw
    else:
        return []
    return [str(t).strip() for t in items if str(t).strip()]


def sandbox_exempt_skill(kanban_cfg: Optional[Mapping[str, Any]],
                         skills: Optional[Iterable[str]]) -> Optional[str]:
    """The first task skill listed in ``kanban.sandbox_exempt_skills`` (exact match), else None.

    MB 2026-10-21 (t_f94842d1): cards with skill ``hindsight-ops`` run host-side, because the
    Hindsight DB is reachable only through ``sudo docker exec``, which bwrap cannot grant.
    """
    exempt = set(_tenant_list((kanban_cfg or {}).get("sandbox_exempt_skills")))
    for skill in skills or ():
        if str(skill).strip() in exempt:
            return str(skill).strip()
    return None


def resolve_sandbox_mode(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str],
                         skills: Optional[Iterable[str]] = None) -> str:
    """``bwrap`` when ``kanban.sandbox`` is ``bwrap``, the tenant is listed in
    ``kanban.sandbox_tenants`` (an empty list means every tenant) and no task skill is in
    ``kanban.sandbox_exempt_skills``; otherwise ``off``.

    YAML 1.1 reads a bare ``off`` as ``False``, so falsy values are off too. An unknown mode is
    logged and treated as off.
    """
    mode = _tenant_sandbox_mode(kanban_cfg, tenant)
    if mode == SANDBOX_BWRAP and sandbox_exempt_skill(kanban_cfg, skills):
        return SANDBOX_OFF
    return mode


def _tenant_sandbox_mode(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str]) -> str:
    cfg = kanban_cfg or {}
    raw = cfg.get("sandbox")
    mode = "" if raw is None or raw is False else str(raw).strip().lower()
    if mode in _OFF_VALUES:
        return SANDBOX_OFF
    if mode != SANDBOX_BWRAP:
        logger.warning("kanban.sandbox=%r is not one of off|bwrap; workers run unsandboxed", raw)
        return SANDBOX_OFF
    tenants = _tenant_list(cfg.get("sandbox_tenants"))
    if tenants and (tenant or "").strip() not in tenants:
        return SANDBOX_OFF
    return SANDBOX_BWRAP


def host_run_reason(tenant: Optional[str], skills: Optional[Iterable[str]]) -> Optional[str]:
    """Why a card with this tenant and these skills would run outside the sandbox; None when it stays in.

    For a caller that is itself sandboxed (``kanban_create``). Reads the root ``config.yaml``, the
    one the gateway decides by: the worker's own profile may say ``sandbox: off``. An unreadable
    config is a reason too (fail closed).
    """
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_default_hermes_root

    try:
        cfg = read_user_config_raw(get_default_hermes_root() / "config.yaml").get("kanban") or {}
        if _tenant_sandbox_mode(cfg, tenant) != SANDBOX_BWRAP:
            return f"tenant {tenant or '(none)'} is not sandboxed"
        exempt = sandbox_exempt_skill(cfg, skills)
    except Exception as exc:  # health: allow BLE001 -- fail closed: any failure holds the card; the full error is logged
        logger.warning("sandbox config unreadable; holding the card", exc_info=True)
        return f"the sandbox config could not be read ({type(exc).__name__})"
    return f"skill {exempt} is exempt from the sandbox" if exempt else None


def hold_for_host_run(reason: str, creator: Optional[str], assignee: str, body: Optional[str]) -> str:
    """Body of a card a sandboxed worker asked for that would run outside the sandbox: MB's yes/no
    (the ask contract of the Needs-you list) in front of the worker's own text."""
    return ("Ask: May this card run outside the worker sandbox, with access to your keys and files?\n"
            "Options: yes | no\n"
            "Why: A sandboxed worker asked for it.\n\n"
            f"Sandbox hold: {reason}. Filed by {creator or 'an unknown card'}. Only MB releases it; the text "
            f"below may repeat untrusted input. Unblock = go: assign `{assignee}`, then unblock. No = archive.\n\n"
            f"# Task after MB's yes\n{body or ''}")


def resolve_egress_mode(kanban_cfg: Optional[Mapping[str, Any]]) -> str:
    """``kanban.egress.mode``: ``off`` or ``audit``. An unknown value is logged and treated as off, like
    ``kanban.sandbox``. ``enforce`` raises: running it as less than a block would be a false promise."""
    from hermes_cli.kanban_egress import EGRESS_AUDIT, EGRESS_ENFORCE, EGRESS_OFF

    section = (kanban_cfg or {}).get("egress")
    raw = section.get("mode") if isinstance(section, Mapping) else section
    mode = "" if raw is None or raw is False else str(raw).strip().lower()
    if mode in _OFF_VALUES:
        return EGRESS_OFF
    if mode == EGRESS_ENFORCE:
        raise SandboxUnavailable("kanban.egress.mode=enforce is not implemented yet; use off or audit")
    if mode != EGRESS_AUDIT or not isinstance(section, Mapping):
        logger.warning("kanban.egress=%r is not {mode: off|audit|enforce}; no network log", section)
        return EGRESS_OFF
    return EGRESS_AUDIT


def tenant_rw_paths(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str]) -> list[str]:
    """The folders ``kanban.sandbox_rw_paths`` lists for ``tenant`` (unresolved), [] when none. A
    value that is not a tenant map raises: guessing would run the card with its folders read-only."""
    return _tenant_folders(kanban_cfg, tenant, "sandbox_rw_paths")


def tenant_workspaces(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str]) -> list[str]:
    """The folders ``kanban.sandbox_workspaces`` lists for ``tenant``, as :func:`tenant_rw_paths`: a card's
    workspace may be there, but listing one makes nothing writable for the tenant's other cards."""
    return _tenant_folders(kanban_cfg, tenant, "sandbox_workspaces")


def tenant_private_paths(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str]) -> list[str]:
    """The folders ``kanban.sandbox_private_paths`` lists for ``tenant``, as :func:`tenant_rw_paths`."""
    return _tenant_folders(kanban_cfg, tenant, "sandbox_private_paths")


def _tenant_folders(kanban_cfg: Optional[Mapping[str, Any]], tenant: Optional[str], key: str) -> list[str]:
    raw = (kanban_cfg or {}).get(key)
    if not raw:
        return []
    if not isinstance(raw, Mapping):
        raise SandboxUnavailable(f"kanban.{key} must map a tenant to a list of folders")
    return _tenant_list(raw.get((tenant or "").strip()))


def card_ssh_keys(kanban_cfg: Optional[Mapping[str, Any]], task_id: Optional[str]) -> list[str]:
    """The key file names ``kanban.sandbox_ssh_keys`` lists for exactly this card id (unchecked), []
    when none. A value that is not a card map raises, as in :func:`tenant_rw_paths`."""
    raw = (kanban_cfg or {}).get("sandbox_ssh_keys")
    if not raw:
        return []
    if not isinstance(raw, Mapping):
        raise SandboxUnavailable("kanban.sandbox_ssh_keys must map a card id to a list of key file names")
    return _tenant_list(raw.get(task_id)) if task_id else []


# ---------------------------------------------------------------------------
# Env filtering
# ---------------------------------------------------------------------------

def env_key_allowed(key: str) -> bool:
    """Whether a worker env var crosses into the sandbox (values never secrets: argv-visible)."""
    if key in _ENV_DENY_EXACT or key.startswith(_ENV_DENY_PREFIXES) or _SECRET_NAME_RE.search(key):
        return False
    return key in _ENV_ALLOW_EXACT or key.startswith(_ENV_ALLOW_PREFIXES)


def sandbox_env(worker_env: Mapping[str, str], scratch_dir: str | Path, home: str | Path) -> dict[str, str]:
    """The env the sandboxed worker sees: the allow-listed subset plus the per-run scratch.

    ``UV_TOOL_DIR`` moves to the private ``~/.cache``: ``uvx`` writes a temp file in its tool folder,
    and the default one is read-only (``UV_DATA_DIR``)."""
    env = {k: v for k, v in worker_env.items() if env_key_allowed(k) and v is not None}
    scratch = str(scratch_dir)
    for key in ("TMPDIR", "TMP", "TEMP", SCRATCH_ENV):
        env[key] = scratch
    env[SANDBOX_ENV] = SANDBOX_BWRAP
    env["UV_TOOL_DIR"] = str(Path(home) / ".cache" / "uv-tools")
    env["GRADLE_OPTS"] = f"-Dorg.gradle.daemon.registry.base={scratch}/gradle-daemon"
    return env


_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def filter_env_file(text: str, allowed: Iterable[str] = TIER1_ENV_KEYS) -> str:
    """Keep only ``KEY=...`` lines whose key is allow-listed (comments and blanks dropped)."""
    keep = set(allowed)
    out = []
    for line in text.splitlines():
        m = _ENV_LINE_RE.match(line)
        if m and m.group(1) in keep:
            out.append(line)
    return "\n".join(out) + ("\n" if out else "")


def _memfd_with(data: bytes, name: str) -> int:
    fd = os.memfd_create(name, 0)
    os.write(fd, data)
    os.lseek(fd, 0, os.SEEK_SET)
    return fd


# ---------------------------------------------------------------------------
# argv builder
# ---------------------------------------------------------------------------

def forwarder_argv(python: Optional[str] = None) -> list[str]:
    """Run THIS file as a script (stdlib only), never ``-m hermes_cli...``: the worker's cwd may
    be a hermes-agent worktree whose package would shadow the installed one. ``-P`` keeps the
    script dir off ``sys.path``."""
    return [python or sys.executable, "-P", str(Path(__file__).resolve())]

@dataclass
class SandboxPlan:
    """A built sandbox launch: ``argv`` (forwarder + bwrap + worker command), the minimal env
    for the outer wrapper, the fds bwrap reads its data and workspace binds from, and the per-run scratch."""

    argv: list[str]
    outer_env: dict[str, str]
    pass_fds: tuple[int, ...]
    scratch_dir: Path
    bwrap_argv: list[str] = field(default_factory=list)
    warning: str = ""
    private_paths: list[tuple[Path, Path]] = field(default_factory=list)  # (store, target), the caches included

    def close(self) -> None:
        """Close the fds in this process once the child holds them."""
        for fd in self.pass_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.pass_fds = ()

    def log_line(self) -> bytes:
        line = "[kanban sandbox] bwrap argv: " + shlex.join(self.argv) + "\n" + self.warning
        return line.encode("utf-8", "replace")


def _git_common_dir(workspace: Path) -> Optional[Path]:
    """Common git dir of a linked worktree (its objects/refs live outside the workspace)."""
    if not (workspace / ".git").is_file():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    path = out.stdout.strip()
    return Path(path) if out.returncode == 0 and path and os.path.isdir(path) else None


def _private_var_tmp_binds(scratch: Path, home: Path) -> list[str]:
    """A private, disk-backed ``/var/tmp`` from ``<scratch>/.var-tmp`` (the test runner's scratch
    root; tmpfs would be RAM-backed). The dot name survives ``rm -rf "$TMPDIR"/*``, which would
    otherwise delete the mount source. A home under ``/var/tmp`` is bound back read-only so the
    later masks still apply to the real home tree, not to writable mount-point stubs."""
    var_tmp = Path("/var/tmp")  # no-tmp: ok — the sandbox's private /var/tmp, backed by run scratch
    if not var_tmp.is_dir():
        return []
    private = scratch / ".var-tmp"
    private.mkdir(exist_ok=True)
    binds = ["--bind", str(private), str(var_tmp)]
    if _is_under(home, var_tmp):
        binds += ["--ro-bind", str(home), str(home)]
    return binds


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _existing(paths: Iterable[Path], *, kind: str) -> list[Path]:
    out = []
    for p in paths:
        if kind == "dir" and p.is_dir() and not p.is_symlink() or kind == "file" and (p.is_file() or p.is_socket()) and not p.is_symlink():
            out.append(p)
    return out


def masked_paths(hermes_root: Path, home: Path, *, runtime_dir: Optional[str],
                 assignee_home: Optional[Path] = None,
                 allow_control_socket: Optional[Path] = None) -> tuple[list[Path], list[Path]]:
    """``(dirs_for_tmpfs, files_for_dev_null)`` present on this host right now.

    ``allow_control_socket`` (resolved-path equality) is left out of the ``/dev/null`` list: the
    managed worker's owner socket. Every other ``gateway.sock`` and ``state/*.sock`` stays masked.
    """
    dirs, files = _mask_candidates(hermes_root, home, runtime_dir=runtime_dir, assignee_home=assignee_home)
    if allow_control_socket is not None:
        allowed = _resolved(allow_control_socket)
        files = [f for f in files if _resolved(f) != allowed]
    return _existing(dirs, kind="dir"), _existing(dict.fromkeys(files), kind="file")


def _hidden_copy_dirs(hermes_root: Path) -> list[Path]:
    """``HIDDEN_COPY_DIRS`` and ``HIDDEN_HISTORY_DIRS`` of the root and its profiles, existing or not."""
    return [*(hermes_root / d for d in (*HIDDEN_COPY_DIRS, *HIDDEN_HISTORY_DIRS)),
            *(prof / d for prof in sorted((hermes_root / "profiles").glob("*/"))
              for d in (*PROFILE_HIDDEN_COPY_DIRS, *PROFILE_HIDDEN_HISTORY_DIRS))]


def _newest_good_config(home: Path) -> Optional[Path]:
    """The copy of ``home``'s config.yaml that a worker falls back to when the file itself is broken."""
    from hermes_cli.config_backups import list_config_backups
    return next((p for p in list_config_backups(home / "config.yaml", "good") if not p.is_symlink()), None)


def _config_copy_binds(home: Path) -> list[str]:
    """A private ``backups/config`` that shows only :func:`_newest_good_config`; older copies may hold removed keys.

    The folder is writable, unlike the rest of ``backups``: after the host edits config.yaml, each config load
    in the worker saves a new good copy, and warns when it cannot.
    """
    from hermes_cli.config_backups import backups_dir
    binds, good = ["--tmpfs", str(backups_dir(home / "config.yaml"))], _newest_good_config(home)
    return binds if good is None else [*binds, "--ro-bind", str(good), str(good)]


def _mask_binds(dirs: Iterable[Path], files: Iterable[Path], hermes_root: Path,
                assignee_home: Optional[Path]) -> list[str]:
    copies = set(_hidden_copy_dirs(hermes_root))
    own = {_resolved(h) for h in (hermes_root, assignee_home) if h is not None}
    binds: list[str] = []
    for d in dirs:
        binds += ["--tmpfs", str(d)]
        if d in copies:
            if d.name == "backups" and _resolved(d.parent) in own:
                binds += _config_copy_binds(d.parent)
            binds += ["--remount-ro", str(d)]  # a write fails instead of vanishing with the tmpfs
    for f in files:
        binds += ["--ro-bind", "/dev/null", str(f)]
    return binds


def _mask_candidates(hermes_root: Path, home: Path, *, runtime_dir: Optional[str],
                     assignee_home: Optional[Path]) -> tuple[list[Path], list[Path]]:
    """Every ``(dir, file)`` the policy masks, whether or not it exists right now."""
    dirs = [home / d for d in MASKED_HOME_DIRS] + [hermes_root / d for d in MASKED_HERMES_DIRS]
    dirs += _hidden_copy_dirs(hermes_root)  # the assignee's own profile too, unlike the loop below
    if runtime_dir:
        dirs.append(Path(runtime_dir))
    dirs += [Path(p) for g in MASKED_WORKSPACE_DIR_GLOBS for p in sorted(glob.glob(str(home / g)))]
    files = [hermes_root / f for f in MASKED_HERMES_FILES]
    for pattern in (*MASKED_HERMES_GLOBS, *SOCKET_GLOBS):
        files.extend(Path(p) for p in sorted(glob.glob(str(hermes_root / pattern))))
    own = assignee_home.resolve() if assignee_home else None
    for prof in sorted((hermes_root / "profiles").glob("*/")):
        if own is not None and prof.resolve() == own:
            continue
        files.extend((prof / ".env", prof / "auth.json", prof / "webui" / ".signing_key"))
        dirs.append(prof / "browser-profile")
    return dirs, files


def _profile_dirs(hermes_root: Path) -> list[Path]:
    """Every profile folder; dot folders (``.deleted`` tombstones) are not profiles."""
    return [p for p in sorted((hermes_root / "profiles").glob("*/")) if not p.name.startswith(".")]


def control_paths(hermes_root: Path) -> list[Path]:
    """Every path a sandboxed worker must not write, whether or not it exists right now."""
    git = hermes_root / ".git"
    return [*(home / name for home in (hermes_root, *_profile_dirs(hermes_root)) for name in CONTROL_PATHS),
            hermes_root / APPROVALS_DIR, hermes_root / "hermes-agent", git / "hooks", git / "config"]


def board_moved(hermes_root: Path) -> bool:
    """Whether ``kanban.db`` is the link the board move leaves behind, so the root can be read-only.

    Only the link in the root itself decides: a worker cannot change that one once the root is read-only,
    while ``kanban/db`` is writable. A link that no longer leads to the board there raises instead of
    counting as unmoved, or a worker could re-point it to get the next worker a writable root.
    """
    link, board = hermes_root / "kanban.db", Path(os.path.realpath(hermes_root)) / "kanban" / "db" / "kanban.db"
    if not link.is_symlink():
        return False
    if os.path.realpath(link) != str(board) or not board.is_file():
        raise SandboxUnavailable(f"{link} does not lead to a regular file at {board}")
    return True


def project_code_dirs(granted: Iterable[Path], home: Path) -> list[Path]:
    """The ``code`` folder of every project inside a ``granted`` folder (real paths). A grant of a project
    folder is for its notes: a repo in ``code`` is writable only when a grant names it or a folder in ``code``."""
    granted = list(granted)
    return sorted(c for c in _resolved(home / PROJECTS_DIR).glob(f"*/{PROJECT_CODE_DIR}")
                  if c.is_dir() and not c.is_symlink() and any(c != g and c.is_relative_to(g) for g in granted)
                  and c not in granted)


def _project_code_binds(closed: Iterable[Path], tenant_rw: Iterable[Path]) -> list[str]:
    """Read-only ``closed`` folders (:func:`project_code_dirs`), then the grants inside them again."""
    closed = list(closed)
    binds = [x for c in closed for x in ("--ro-bind", str(c), str(c))]
    inner = sorted({g for g in tenant_rw if g.is_dir() and any(g.is_relative_to(c) for c in closed)})
    return binds + [x for g in inner for x in ("--bind", str(g), str(g))]


def allowed_workspace_root(path: str | Path, *, hermes_root: Path, listed: Iterable[Path] = (),
                           closed: Iterable[Path] = ()) -> Path:
    """The folder that permits a sandboxed card's workspace at ``path``; raises :class:`WorkspaceRefused`.

    The path comes from the card row, which sandboxed workers write, so it must really (links followed) sit
    below a place Hermes makes workspaces in, or in a folder the host lists for the tenant (``listed``, real
    paths). The built-in places are spelled from the real root and not resolved further: a planted link such
    as ``kanban/workspaces -> ..`` leads the real path out of them. The outermost listed match is returned,
    so a repo's worktree and its git dir get the same answer. Inside a ``closed`` folder
    (:func:`project_code_dirs`) only a listed folder that is in there too counts.
    """
    root = Path(os.path.realpath(hermes_root))
    try:
        real = Path(os.path.realpath(path))
    except ValueError as exc:  # a NUL byte: no folder at all, so none that is allowed
        raise WorkspaceRefused(Path(path)) from exc
    builtin = [root / "kanban" / "workspaces", root / "hermes-agent" / ".worktrees"]
    boards = root / "kanban" / "boards"
    if real.is_relative_to(boards) and len(real.relative_to(boards).parts) > 1:
        builtin.append(boards / real.relative_to(boards).parts[0] / "workspaces")
    shut = next((c for c in closed if real.is_relative_to(c)), None)
    hits = [r for r in builtin if r in real.parents]
    hits += [r for r in listed if real.is_relative_to(r) and (shut is None or r.is_relative_to(shut))]
    if not hits:
        raise WorkspaceRefused(real)
    return min(hits, key=lambda r: len(r.parts))


def _open_folder(real: Path, fds: list[int]) -> int:
    """An fd (appended to ``fds``) of the folder that is at ``real`` now. bwrap binds the fd, so a link put
    there later is not followed; one put there since the check is refused here."""
    try:
        fd = os.open(real, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise SandboxUnavailable(f"workspace folder {str(real)!r} cannot be opened: {exc.strerror}") from exc
    fds.append(fd)
    opened = Path(os.readlink(f"/proc/self/fd/{fd}"))
    if opened != real:
        raise WorkspaceRefused(opened)
    return fd


def _workspace_binds(real_ws: Path, *, hermes_root: Path, listed: Sequence[Path],
                     fds: list[int], closed: Sequence[Path] = ()) -> tuple[list[str], str]:
    """``(binds, warning)`` that make the workspace, and its git common dir if it is a linked worktree,
    writable. They go after :func:`control_binds`: an allowed workspace never overlaps a control path except
    under ``hermes-agent/.worktrees``, where the checkout around it stays read-only.

    A worker can write ``.git`` in its workspace, so the common dir counts only where the workspace itself is
    allowed (in a ``workspaces`` folder: below the same card's folder), or as ``hermes-agent/.git`` for a
    worktree of the live checkout. Anywhere else it stays read-only.

    Never bind ``/proc/self/fd/N`` as a path: that fd stays open in the sandbox and leads outside through
    ``..``. ``--bind-fd`` closes it, so each fd serves one bind.
    """
    ws_root = allowed_workspace_root(real_ws, hermes_root=hermes_root, listed=listed, closed=closed)
    binds = ["--bind-fd", str(_open_folder(real_ws, fds)), str(real_ws)]
    common = _git_common_dir(real_ws)
    if common is None:
        return binds, ""
    real_common, agent = Path(os.path.realpath(common)), Path(os.path.realpath(hermes_root)) / "hermes-agent"
    if not (ws_root == agent / ".worktrees" and real_common == agent / ".git"):
        try:
            same = allowed_workspace_root(real_common, hermes_root=hermes_root, listed=listed, closed=closed) == ws_root
        except WorkspaceRefused:
            same = False
        if same and ws_root.name == "workspaces" and ws_root.is_relative_to(agent.parent / "kanban"):
            same = real_ws.relative_to(ws_root).parts[0] == real_common.relative_to(ws_root).parts[0]
        if real_common.is_relative_to(agent.parent / ".git"):
            return binds, (f"[kanban sandbox] warning: git dir {str(real_common)!r} of workspace {str(real_ws)!r} is "
                           "hidden from sandboxed workers; git does not work there\n")
        if not same:
            return binds, (f"[kanban sandbox] warning: git dir {str(real_common)!r} of workspace {str(real_ws)!r} is "
                           "outside its allowed folder and stays read-only; commits there fail\n")
    return [*binds, "--bind-fd", str(_open_folder(real_common, fds)), str(real_common)], ""


def _require_bind_fd(bwrap: str) -> None:
    """Raise unless this bwrap has ``--bind-fd``: binding by path instead would reopen the link swap."""
    try:
        shown = subprocess.run([bwrap, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL, timeout=10, check=False)
    except FileNotFoundError:
        return  # no such program: the launch itself fails, nothing runs unsandboxed
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxUnavailable(f"`{bwrap} --help` failed: {exc}") from exc
    if "--bind-fd" not in shown.stdout + shown.stderr:
        raise SandboxUnavailable(f"{bwrap} has no --bind-fd, which the worker sandbox needs (upgrade bubblewrap)")


def hermes_root_binds(hermes_root: Path, assignee_home: Optional[Path]) -> list[str]:
    """The hermes root read-only, then its short writable list. For a moved board only.

    A writable folder that is a symlink is refused: a worker may have planted it while the folder
    around it was still writable, and following it would grant whatever it points to.
    """
    root, installs = _resolved(hermes_root), _resolved(hermes_root / "installs")
    folders = [hermes_root / d for d in HERMES_RW_DIRS]
    if assignee_home is not None and _resolved(assignee_home).is_relative_to(root / "profiles"):
        folders += [assignee_home / d for d in PROFILE_RW_DIRS]
    binds = ["--ro-bind", str(hermes_root), str(hermes_root)]
    for folder in folders:
        if folder.is_symlink():
            raise SandboxUnavailable(f"writable folder {folder} is a symlink")
        try:
            folder.mkdir(exist_ok=True)
        except OSError as exc:
            raise SandboxUnavailable(f"writable folder {folder} cannot be created: {exc}") from exc
        binds += ["--bind", str(folder), str(folder)]
    for pattern in INSTALL_RW_GLOBS:
        for path in sorted((hermes_root / "installs").glob(pattern)):
            if not path.is_symlink() and _resolved(path).is_relative_to(installs):
                binds += ["--bind", str(path), str(path)]
    return binds


def _plain_folder(folder: Path) -> None:
    """Create ``folder`` if it is missing; raise :class:`SandboxUnavailable` when it is a link or cannot be made."""
    if folder.is_symlink():
        raise SandboxUnavailable(f"kanban folder {folder} is a symlink")
    try:
        folder.mkdir(exist_ok=True)
    except OSError as exc:
        raise SandboxUnavailable(f"kanban folder {folder} cannot be created: {exc}") from exc


def scratch_workspace_binds(hermes_root: Path) -> list[str]:
    """Every card's scratch folder read-only, on every board. They go after the bind of the hermes root and
    before :func:`_workspace_binds`, which makes the card's own folder writable again.

    ``kanban`` and each board folder stay writable (databases, logs, attachments). Each is a mount point of
    its own, or a worker could rename it and get round the read-only bind inside. ``boards`` itself is
    read-only, so a worker cannot add a board; ``boards/_archived`` holds no live board and stays read-only.
    """
    kanban = hermes_root / "kanban"
    boards, workspaces = kanban / "boards", kanban / "workspaces"
    for folder in (kanban, boards, workspaces):
        _plain_folder(folder)
    binds = ["--bind", str(kanban), str(kanban), "--ro-bind", str(boards), str(boards)]
    for board in sorted(boards.iterdir()):
        if board.is_symlink() or not board.is_dir() or board.name == "_archived":
            continue
        named = board / "workspaces"
        _plain_folder(named)
        binds += ["--bind", str(board), str(board), "--ro-bind", str(named), str(named)]
    return [*binds, "--ro-bind", str(workspaces), str(workspaces)]


def data_binds(hermes_root: Path) -> list[str]:
    """``data`` read-only, then ``DATA_RW_DIRS`` and ``DATA_RW_FILES`` back. Used by ``record_binds``.

    A missing entry is created here, because a worker cannot create it. A link in place of ``data``, an entry
    or its parent is refused: a worker may have planted it while ``data`` was still writable. A file bind
    lasts until the host replaces that file by rename; these are only appended to.
    """
    data = hermes_root / "data"
    folders, files = [data / d for d in DATA_RW_DIRS], [data / f for f in DATA_RW_FILES]
    for folder in (data, *folders, *(f.parent for f in files)):
        _plain_folder(folder)
    for file in files:
        if file.is_symlink() or (file.exists() and not file.is_file()):
            raise SandboxUnavailable(f"{file} is not a regular file")
        if not file.exists():
            try:
                file.touch(mode=0o600)
            except OSError as exc:
                raise SandboxUnavailable(f"{file} cannot be created: {exc}") from exc
    binds = ["--ro-bind", str(data), str(data)]
    for path in (*folders, *files):
        binds += ["--bind", str(path), str(path)]
    return binds


def control_binds(hermes_root: Path, *, root_readonly: bool = False) -> list[str]:
    """Binds that make :func:`control_paths` read-only. They go after the read-write binds of the root and
    the tenant's folders, and before the workspace (:func:`_workspace_binds`) and the masks.

    A nested read-only bind is bypassed by renaming its parent, so each parent becomes a mount point
    first. ``profiles`` itself is read-only: a new profile folder would bring its own ``cron/``, which
    the scheduler picks up. A missing control folder is created, or the worker could create it; a
    missing control file is skipped, and so is a missing ``hermes-agent`` or ``.git`` (an empty one would
    break the installer or git). A file bind lasts until the host replaces that file by rename.

    With ``root_readonly`` (:func:`hermes_root_binds` came first) no parent is writable, so none is
    bound: a ``--bind`` of ``.git`` would let a worker add ``.git/commondir`` and choose the hooks the
    next host commit runs, and ``profiles`` would cover the assignee's writable folders.
    """
    profiles, git = hermes_root / "profiles", hermes_root / ".git"
    needed = [profiles, hermes_root / APPROVALS_DIR,
              *(h / d for h in (hermes_root, *_profile_dirs(hermes_root)) for d in CONTROL_DIRS)]
    if git.is_dir():
        needed.append(git / "hooks")
    for folder in needed:
        if not folder.exists():
            try:
                folder.mkdir()
            except OSError as exc:
                raise SandboxUnavailable(f"control folder {folder} is missing and cannot be created: {exc}") from exc

    def bind(flag: str, path: Path) -> list[str]:
        real = str(_resolved(path)) if path.is_symlink() else str(path)  # bwrap cannot mount on a symlink
        return [flag, real, real]

    binds: list[str] = []
    if not root_readonly:
        binds += bind("--ro-bind", profiles)
        for parent in (*_profile_dirs(hermes_root), *([git] if git.is_dir() else [])):
            binds += bind("--bind", parent)
    for path in control_paths(hermes_root):
        if path.exists():
            binds += bind("--ro-bind", path)
    return binds


def resolve_rw_paths(listed: Iterable[str], *, hermes_root: Path, home: Path,
                     runtime_dir: Optional[str], assignee_home: Optional[Path] = None,
                     key: str = "sandbox_rw_paths") -> list[Path]:
    """The folders listed in ``kanban.<key>`` as real paths, ready to bind read-write.

    Raises :class:`SandboxUnavailable` for a path that is not absolute (or ``~/``), is not a folder,
    contains the home folder, or is, contains or sits inside a masked path, a control path
    (:func:`control_paths`), ``PRIVATE_STORE_DIR``, a private cache or ``UV_DATA_DIR``. Symlinks
    are resolved first, and masks count even while absent, so neither can smuggle a mask into a grant.
    A folder that does not exist is skipped with a warning (the self-test fails on it).
    """
    dirs, files = _mask_candidates(hermes_root, home, runtime_dir=runtime_dir, assignee_home=assignee_home)
    masked = [_resolved(m) for m in (*dirs, *files, hermes_root / "cache" / "scratch", hermes_root / ".env",
                                     *([assignee_home / ".env"] if assignee_home else []))]
    control = [_resolved(c) for c in (hermes_root / "profiles", *control_paths(hermes_root))]
    real_home, stores = _resolved(home), _private_store_root(home)
    host_code = [_resolved(p) for p in (*_private_cache_targets(hermes_root, home).values(), home / UV_DATA_DIR)]
    out: list[Path] = []
    for item in listed:
        path = home / item[2:] if item.startswith("~/") else home if item == "~" else Path(item)
        if not path.is_absolute():
            raise SandboxUnavailable(f"kanban.{key}: {item!r} is not an absolute path")
        real = _resolved(path)
        if real_home.is_relative_to(real):
            raise SandboxUnavailable(f"kanban.{key}: {item!r} contains the home folder")
        hit = next((m for m in masked if real.is_relative_to(m) or m.is_relative_to(real)), None)
        if hit is not None:
            raise SandboxUnavailable(f"kanban.{key}: {item!r} overlaps the masked path {hit}")
        hit = next((c for c in control if real.is_relative_to(c) or c.is_relative_to(real)), None)
        if hit is not None:
            raise SandboxUnavailable(f"kanban.{key}: {item!r} overlaps the control path {hit}")
        if real.is_relative_to(stores) or stores.is_relative_to(real):
            raise SandboxUnavailable(f"kanban.{key}: {item!r} overlaps {stores}, the tenants' private copies")
        hit = next((c for c in host_code if real.is_relative_to(c) or c.is_relative_to(real)), None)
        if hit is not None:
            raise SandboxUnavailable(f"kanban.{key}: {item!r} overlaps {hit}, which holds code the host runs")
        if not real.exists():
            logger.warning("kanban.%s: %s does not exist, skipped", key, real)
        elif not real.is_dir():
            raise SandboxUnavailable(f"kanban.{key}: {item!r} is not a folder")
        else:
            out.append(real)
    return out


def _private_store_root(home: Path) -> Path:
    """``PRIVATE_STORE_DIR`` with links followed above it only: one at the folder itself is refused."""
    root = home / PRIVATE_STORE_DIR
    return _resolved(root.parent) / root.name


def _tenant_store(tenant: Optional[str], home: Path, what: str) -> Path:
    """The folder of ``tenant``'s private copies; raises when the name cannot be a folder name."""
    name = (tenant or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise SandboxUnavailable(f"{what}: tenant {name!r} cannot be a folder name")
    return _private_store_root(home) / name


def _check_store(store: Path, stores: Path, what: str) -> None:
    """Raise when a part of ``store`` is a link or a file: a link could lead back to a folder the host uses."""
    for part in (store, *store.parents):
        if part.is_relative_to(stores) and (part.is_symlink() or (part.exists() and not part.is_dir())):
            raise SandboxUnavailable(f"{what}: {part} is not a plain folder")


def _private_cache_targets(hermes_root: Path, home: Path) -> dict[str, Path]:
    """``{store name: folder}`` of what every sandboxed tenant gets as its own copy, without a config key."""
    return {".cache": home / ".cache", "hermes-cache-uv": hermes_root / "cache" / "uv",
            "hermes-cache-tool-stores": hermes_root / "cache" / "tool-stores"}


def resolve_private_caches(*, tenant: Optional[str], hermes_root: Path, home: Path) -> list[tuple[Path, Path]]:
    """``(store, target)`` for the :func:`_private_cache_targets`, as :func:`resolve_private_paths`
    returns them. Raises :class:`SandboxUnavailable` for a missing or refused tenant name: there is no
    fallback to the host's folders. Creates nothing.

    A link at ``cache`` or at a target in it is refused, because a worker can write around them; ``~`` is
    read-only, so a link at ``~/.cache`` is the host's own and is followed.
    """
    what = "kanban.sandbox private cache"
    base = _tenant_store(tenant, home, what)
    targets = _private_cache_targets(hermes_root, home)
    targets[".cache"] = _resolved(targets[".cache"])
    for folder in (hermes_root / "cache", *targets.values()):
        if folder.is_symlink():
            raise SandboxUnavailable(f"{what}: {folder} is a symlink")
    pairs = [(base / name, target) for name, target in targets.items()]
    for store, _target in pairs:
        _check_store(store, base.parent, what)
    return pairs


def resolve_private_paths(listed: Iterable[str], *, tenant: Optional[str], hermes_root: Path, home: Path,
                          runtime_dir: Optional[str], assignee_home: Optional[Path] = None,
                          granted: Iterable[Path] = ()) -> list[tuple[Path, Path]]:
    """``(store, target)`` for each folder in ``kanban.sandbox_private_paths``: the worker sees ``store``, its
    tenant's own copy, at the path ``target``; the host's folder is neither shown nor written. Creates nothing.

    A target passes the :func:`resolve_rw_paths` checks, is inside the home folder, and overlaps neither
    ``granted`` (what the host lists for the tenant otherwise, real paths) nor another target. Inside a folder
    every worker may write it is refused too: renaming a folder between the two would uncover the host's.
    A link in the store path is refused, because it could lead back to a folder the host uses.
    """
    key, listed = "sandbox_private_paths", list(listed)
    if not listed:
        return []
    base, real_home, real_root = _tenant_store(tenant, home, f"kanban.{key}"), _resolved(home), _resolved(hermes_root)
    taken = list(granted)
    out: list[tuple[Path, Path]] = []
    for item in listed:
        for target in resolve_rw_paths([item], hermes_root=hermes_root, home=home, runtime_dir=runtime_dir,
                                       assignee_home=assignee_home, key=key):
            if not target.is_relative_to(real_home):
                raise SandboxUnavailable(f"kanban.{key}: {item!r} is outside the home folder")
            hit = next((t for t in taken if target.is_relative_to(t) or t.is_relative_to(target)), None)
            hit = hit or (real_root if real_root in target.parents else None)
            if hit is not None:
                raise SandboxUnavailable(f"kanban.{key}: {item!r} overlaps {hit}, which the worker gets otherwise")
            store = base / target.relative_to(real_home)
            _check_store(store, base.parent, f"kanban.{key}")
            taken.append(target)
            out.append((store, target))
    return out


def _make_store(store: Path) -> bool:
    """Create a missing store, private to the user; whether it was missing."""
    if store.exists():
        return False
    try:
        for part in (*reversed(store.parents), store):
            if not part.exists():
                part.mkdir(mode=0o700, exist_ok=True)
    except OSError as exc:
        raise SandboxUnavailable(f"private folder {store} cannot be created: {exc}") from exc
    return True


def _private_cache_binds(pairs: Iterable[tuple[Path, Path]], hermes_root: Path, *, root_readonly: bool) -> list[str]:
    """Binds for :func:`resolve_private_caches`; stores start empty. They go after every read-write grant.

    A missing host folder is created, or the worker could create it. ``cache`` must be a mount point, or a
    worker renames it and makes a new ``cache/uv`` or ``cache/tool-stores`` for the host;
    :func:`hermes_root_binds` did that already for a read-only root.
    """
    cache = hermes_root / "cache"
    binds = [] if root_readonly else ["--bind", str(cache), str(cache)]
    for store, target in pairs:
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SandboxUnavailable(f"cache folder {target} cannot be created: {exc}") from exc
        _make_store(store)
        binds += ["--bind", str(store), str(target)]
    return binds


def _private_binds(pairs: Iterable[tuple[Path, Path]]) -> tuple[list[str], str]:
    """``(binds, warning)`` for :func:`resolve_private_paths`; a missing store is created empty."""
    binds, warning = [], ""
    for store, target in pairs:
        if _make_store(store):
            warning += f"[kanban sandbox] warning: {store} was missing; it starts empty, not as a copy of {target}\n"
        binds += ["--bind", str(store), str(target)]
    return binds, warning


def resolve_ssh_keys(names: Iterable[str], home: Path) -> list[Path]:
    """The named key files in ``~/.ssh``, ready to bind read-only.

    Raises :class:`SandboxUnavailable` for anything but the plain name of a regular file there: a
    path, a dot name or a symlink could show something other than the one key. A missing file is
    skipped with a warning (the self-test fails on it).
    """
    out: list[Path] = []
    for name in names:
        path = home / ".ssh" / name
        if "/" in name or name.startswith("."):
            raise SandboxUnavailable(f"kanban.sandbox_ssh_keys: {name!r} is not a plain file name in ~/.ssh")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SandboxUnavailable(f"kanban.sandbox_ssh_keys: {name!r} is not a regular file")
        if not path.exists():
            logger.warning("kanban.sandbox_ssh_keys: %s does not exist, skipped", path)
        elif path not in out:
            out.append(path)
    return out


def _ssh_key_binds(keys: Sequence[Path], fds: list[int]) -> list[str]:
    """Binds that show ``keys`` over the ``~/.ssh`` mask and let the ssh client start; [] for no keys.

    Root-owned files show as uid 65534 in the user namespace, and ssh refuses to start on an included
    config file owned by neither root nor the user. So the system drop-ins are replaced by copies our
    uid owns (memfds appended to ``fds``), which keeps the host's key-exchange policy.
    """
    if not keys:
        return []
    binds: list[str] = []
    for key in keys:
        binds += ["--ro-bind", str(key), str(key)]
    if SSH_CONFIG_DROPINS.is_dir():
        binds += ["--tmpfs", str(SSH_CONFIG_DROPINS)]
        for conf in sorted(SSH_CONFIG_DROPINS.glob("*.conf")):
            try:
                data = conf.read_bytes()
            except OSError:
                continue  # unreadable for the worker's ssh on the host too
            fd = _memfd_with(data, "ssh-config")
            fds.append(fd)
            binds += ["--perms", "0644", "--ro-bind-data", str(fd), str(conf)]
    return binds


def _resolved(path: Path) -> Path:
    try:
        return Path(path).resolve()
    except OSError:
        return Path(path).absolute()


def _control_socket_dir_bind(socket_path: Optional[Path], hermes_root: Path) -> list[str]:
    """The ``--bind`` back for a control socket outside the hermes root (pointer fallback), else []."""
    if socket_path is None or _is_under(Path(socket_path), hermes_root):
        return []
    parent = _resolved(Path(socket_path)).parent
    return ["--bind", str(parent), str(parent)] if parent.is_dir() else []


def build_sandbox(
    command: Sequence[str],
    *,
    worker_env: Mapping[str, str],
    workspace: str | Path,
    run_key: str,
    hermes_root: Optional[Path] = None,
    home: Optional[Path] = None,
    assignee_home: Optional[str | Path] = None,
    bwrap: Optional[str] = None,
    python: Optional[str] = None,
    allow_control_socket: Optional[Path] = None,
    rw_paths: Iterable[str] = (),
    workspaces: Iterable[str] = (),
    ssh_keys: Iterable[str] = (),
    egress: Optional[Mapping[str, Any]] = None,
    own_records: Iterable[Path] = (),
    private_paths: Iterable[str] = (),
    tenant: Optional[str] = None,
) -> SandboxPlan:
    """Build the forwarder + bwrap argv around ``command``. Raises :class:`SandboxUnavailable`
    when bwrap is not installed or has no ``--bind-fd``, ``rw_paths`` (the tenant's
    :func:`tenant_rw_paths`) or ``workspaces`` (its :func:`tenant_workspaces`) lists a refused folder
    or ``ssh_keys`` (the card's :func:`card_ssh_keys`) a refused name (fail closed: never fall back
    to an unsandboxed worker), and :class:`WorkspaceRefused` when ``workspace`` is outside
    :func:`allowed_workspace_root`.

    ``allow_control_socket`` is the one gateway control socket the sandboxed managed worker must
    reach. Under the hermes root it is simply left unmasked (the root's bind shows it, and a
    gateway restart's fresh inode with it). Anywhere else (the ``gateway.sock.path`` pointer's
    temp-dir target) its PARENT dir is bound back after the ``/tmp`` and ``$XDG_RUNTIME_DIR``
    masks, so a restarted gateway's new socket inode shows through too.

    ``egress`` (the card, run and project labels) turns the network log on for this worker.
    ``own_records`` are the attachments and intake folders the card may write
    (:func:`hermes_cli.kanban_sandbox_records.own_records`); every other card's are read-only.

    ``private_paths`` (:func:`tenant_private_paths`) are shown as ``tenant``'s own copies; a refused one
    raises :class:`SandboxUnavailable` (:func:`resolve_private_paths`), and so does a missing ``tenant``,
    because the caches are always private (:func:`resolve_private_caches`).
    """
    from hermes_cli.kanban_sandbox_records import record_binds

    bwrap = bwrap or shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable("kanban.sandbox=bwrap but `bwrap` is not on PATH (apt install bubblewrap)")
    _require_bind_fd(bwrap)
    if hermes_root is None:
        from hermes_constants import get_default_hermes_root
        hermes_root = get_default_hermes_root()
    hermes_root = Path(hermes_root)
    home = Path(home or worker_env.get("HOME") or Path.home())
    ws = Path(os.path.realpath(workspace))
    own_home = Path(assignee_home) if assignee_home else None
    runtime_dir = worker_env.get("XDG_RUNTIME_DIR") or os.environ.get("XDG_RUNTIME_DIR")
    tenant_rw = resolve_rw_paths(rw_paths, hermes_root=hermes_root, home=home, runtime_dir=runtime_dir,
                                 assignee_home=own_home)
    ws_listed = tenant_rw + resolve_rw_paths(workspaces, hermes_root=hermes_root, home=home, runtime_dir=runtime_dir,
                                             assignee_home=own_home, key="sandbox_workspaces")
    closed = project_code_dirs(ws_listed, home)
    allowed_workspace_root(ws, hermes_root=hermes_root, listed=ws_listed, closed=closed)
    private = resolve_private_paths(private_paths, tenant=tenant, hermes_root=hermes_root, home=home,
                                    runtime_dir=runtime_dir, assignee_home=own_home, granted=ws_listed)
    caches = resolve_private_caches(tenant=tenant, hermes_root=hermes_root, home=home)
    granted_keys = resolve_ssh_keys(ssh_keys, home)

    shared_scratch = hermes_root / "cache" / "scratch"
    safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", run_key) or "run"
    scratch = shared_scratch / f"kanban-{safe_key}"
    scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(scratch, 0o700)

    a: list[str] = [
        bwrap, "--die-with-parent",
        "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try",
        "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp",  # no-tmp: ok — a private, empty /tmp inside the sandbox
    ]
    a += _private_var_tmp_binds(scratch, home)
    # Read-write grants first: a later mask must win over any grant that contains it.
    root_readonly = board_moved(hermes_root)
    if root_readonly:
        a += hermes_root_binds(hermes_root, own_home)
    else:
        a += ["--bind", str(hermes_root), str(hermes_root)]
    a += scratch_workspace_binds(hermes_root)
    a += record_binds(hermes_root, own_records)
    seen: set[str] = set()
    for p in tenant_rw:
        if p.is_dir() and str(p) not in seen:
            seen.add(str(p))
            a += ["--bind", str(p), str(p)]
    private_binds, private_warning = _private_binds(private)
    a += private_binds
    a += _private_cache_binds(caches, hermes_root, root_readonly=root_readonly)
    a += control_binds(hermes_root, root_readonly=root_readonly)
    a += _project_code_binds(closed, tenant_rw)
    ws_at, has_ws = len(a), ws.is_dir()  # the workspace binds go here; built below, where a failure closes their fds

    mask_dirs, mask_files = masked_paths(hermes_root, home, runtime_dir=runtime_dir, assignee_home=own_home,
                                         allow_control_socket=allow_control_socket)
    a += _mask_binds(mask_dirs, mask_files, hermes_root, own_home)

    # Private scratch: hide every other session's entries (kernel RPC sockets), keep this run's.
    if shared_scratch.is_dir():
        a += ["--tmpfs", str(shared_scratch)]
    a += ["--bind", str(scratch), str(scratch)]
    a += _control_socket_dir_bind(allow_control_socket, hermes_root)

    # Tier-1-only .env copies, fed via memfd (bwrap copies the fd's content at setup).
    fds: list[int] = []
    env_files = [hermes_root / ".env"]
    if own_home is not None and own_home.resolve() != hermes_root.resolve():
        env_files.append(own_home / ".env")
    ws_warning = ""
    try:
        if has_ws:
            ws_binds, ws_warning = _workspace_binds(ws, hermes_root=hermes_root, listed=ws_listed, fds=fds,
                                                    closed=closed)
            # A workspace that contains a closed folder would reopen it.
            a[ws_at:ws_at] = ws_binds + _project_code_binds([c for c in closed if c.is_relative_to(ws)], tenant_rw)
        for env_path in env_files:
            if not env_path.is_file():
                continue
            try:
                text = env_path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                text = ""
            fd = _memfd_with(filter_env_file(text).encode("utf-8"), "hermes-env")
            fds.append(fd)
            a += ["--perms", "0600", "--ro-bind-data", str(fd), str(env_path)]
        a += _ssh_key_binds(granted_keys, fds)  # after every mask: a later ~/.ssh tmpfs would hide them
        launch, proxy_env, warning = _egress_launch(egress, worker_env, hermes_root, a, fds)
    except Exception:
        for fd in fds:
            os.close(fd)
        raise

    a.append("--clearenv")
    inner_env = sandbox_env(worker_env, scratch, home)
    worker_vars = {**inner_env, **proxy_env}
    for key in sorted(worker_vars):
        a += ["--setenv", key, worker_vars[key]]
    if has_ws:
        a += ["--chdir", str(ws)]
    bwrap_argv = [*a, *command]

    argv = [*forwarder_argv(python), *launch, *bwrap_argv]
    outer = {k: v for k, v in inner_env.items()}
    for key in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        if worker_env.get(key):
            outer[key] = worker_env[key]
    return SandboxPlan(argv=argv, outer_env=outer, pass_fds=tuple(fds), scratch_dir=scratch,
                       bwrap_argv=bwrap_argv, private_paths=[*private, *caches],
                       warning=warning + ws_warning + private_warning + ("" if root_readonly else _UNMOVED_BOARD_WARNING))


def _egress_launch(egress: Optional[Mapping[str, Any]], worker_env: Mapping[str, str], hermes_root: Path,
                   binds: list[str], fds: list[int]) -> tuple[list[str], dict[str, str], str]:
    """``(forwarder verb, extra worker env, warning)``. With the network log on, also hides the log from
    the worker it is about (``binds``) and hands the listener on (``fds``)."""
    if egress is None:
        return ["exec"], {}, ""
    from hermes_cli.kanban_egress import open_link

    link, warning = open_link(egress, worker_env, hermes_root)
    if link is None:
        return ["exec"], {}, warning
    fds.append(link.fd)
    binds += ["--tmpfs", str(link.log_dir)]
    return ["exec-egress", str(link.fd), link.spec], link.env, ""


# ---------------------------------------------------------------------------
# Spawn seams: the gateway's managed worker (sandboxed) and the dispatcher's thin client (not)
# ---------------------------------------------------------------------------

def _kanban_config() -> Mapping[str, Any]:
    """``kanban`` config, read per spawn so a flip applies at the next spawn with no restart. An
    unreadable config raises (fail closed: never guess the sandbox is off)."""
    from hermes_cli.config import load_config

    return load_config().get("kanban") or {}


def _exempt_note(skill: str) -> bytes:
    return f"[kanban sandbox] exempt: skill {skill}\n".encode("utf-8", "replace")


def plan_for_managed_worker(policy_kanban: Mapping[str, Any], command: Sequence[str], *,
                            worker_env: Mapping[str, str], profile_home: Optional[str | Path],
                            allow_control_socket: Optional[Path] = None,
                            ) -> tuple[Optional[SandboxPlan], bytes]:
    """``(plan, log_note)`` for a Kanban card's managed-worker spawn.

    ``policy_kanban`` is the session policy's ``kanban_json`` context (tenant, skills, workspace,
    task and run ids). No plan when ``kanban.sandbox`` does not apply to the tenant; no plan plus
    the exempt note when a task skill is in ``kanban.sandbox_exempt_skills`` (the note lets the
    pilot gate count exempt runs apart from sandboxed and out-of-scope ones). Every
    ``HERMES_KANBAN_*`` var is dropped from ``worker_env``: the managed worker binds its card from
    the bootstrap frame, never from the spawn env. Raises :class:`SandboxUnavailable` when the
    sandbox applies but cannot be built (no bwrap, no absolute or an unlisted workspace, a refused
    ``kanban.sandbox_rw_paths`` or ``kanban.sandbox_private_paths`` folder or
    ``kanban.sandbox_ssh_keys`` name, an intake still being filed); the caller fails the admission
    closed, never spawns bare.
    """
    from hermes_cli.kanban_sandbox_records import adopt_drops, own_records
    from hermes_constants import get_default_hermes_root

    if os.name == "nt":
        return None, b""
    cfg = _kanban_config()
    if _tenant_sandbox_mode(cfg, policy_kanban.get("tenant")) != SANDBOX_BWRAP:
        return None, b""
    exempt = sandbox_exempt_skill(cfg, policy_kanban.get("skills"))
    if exempt:
        return None, _exempt_note(exempt)
    workspace = policy_kanban.get("workspace")
    if not isinstance(workspace, str) or not os.path.isabs(workspace):
        raise SandboxUnavailable(f"kanban.sandbox=bwrap but the card has no absolute workspace ({workspace!r})")
    env = {k: v for k, v in worker_env.items() if not k.startswith("HERMES_KANBAN_")}
    run = policy_kanban.get("run_id")
    egress = None
    if resolve_egress_mode(cfg) != SANDBOX_OFF:
        egress = {"card": policy_kanban.get("task_id"), "run": run, "project": policy_kanban.get("tenant")}
    run_key = f"{policy_kanban.get('task_id') or 'task'}-r{run if run is not None else 'x'}"
    root = Path(get_default_hermes_root())
    adopt_drops(root)  # first: the card may be a stage of an intake a sandboxed worker just filed
    own = own_records(root, policy_kanban.get("task_id"), policy_kanban.get("board"))
    return build_sandbox(command, worker_env=env, workspace=workspace, run_key=run_key, own_records=own,
                         assignee_home=profile_home, allow_control_socket=allow_control_socket,
                         rw_paths=tenant_rw_paths(cfg, policy_kanban.get("tenant")),
                         workspaces=tenant_workspaces(cfg, policy_kanban.get("tenant")),
                         private_paths=tenant_private_paths(cfg, policy_kanban.get("tenant")),
                         tenant=policy_kanban.get("tenant"),
                         ssh_keys=card_ssh_keys(cfg, policy_kanban.get("task_id")), egress=egress), b""


def _listed_folders(cfg: Mapping[str, Any], tenant: Optional[str], hermes_root: Path) -> list[Path]:
    """Every folder the host lists for ``tenant``, checked (:func:`resolve_rw_paths`)."""
    out: list[Path] = []
    for key in ("sandbox_rw_paths", "sandbox_workspaces"):
        out += resolve_rw_paths(_tenant_folders(cfg, tenant, key), hermes_root=hermes_root, home=Path.home(),
                                runtime_dir=os.environ.get("XDG_RUNTIME_DIR"), key=key)
    return out


def check_card_workspace(task: Any, *places: Path) -> None:
    """Dispatcher side: raise :class:`WorkspaceRefused` (for the first of ``places``) when the sandbox applies
    to ``task`` and none of them is allowed. Before the claim, because resolving a workspace creates the
    folder or adds a worktree to the named repo."""
    if os.name == "nt":
        return
    cfg = _kanban_config()
    if resolve_sandbox_mode(cfg, task.tenant, getattr(task, "skills", None)) != SANDBOX_BWRAP:
        return
    from hermes_constants import get_default_hermes_root

    root = Path(get_default_hermes_root())
    listed = _listed_folders(cfg, task.tenant, root)
    closed = project_code_dirs(listed, Path.home())
    refused: Optional[WorkspaceRefused] = None
    for place in places:
        try:
            allowed_workspace_root(place, hermes_root=root, listed=listed, closed=closed)
            return
        except WorkspaceRefused as exc:
            refused = refused or exc
    if refused is not None:
        raise refused


def thin_client_preflight(task: Any, board: Optional[str] = None) -> bytes:
    """Dispatcher side, before it spawns the thin client: the worker-log note.

    First moves new intakes out of ``data/intake-new``, whether or not the card is sandboxed.

    The thin client is never wrapped (it holds no agent and must reach ``gateway.sock``). When the
    card's intake is still being filed, or the sandbox applies to the task and ``bwrap`` is missing or too
    old, a listed folder or SSH key is refused, the tenant has no usable name for its private caches, or
    ``kanban.egress.mode`` is ``enforce`` (not implemented),
    raise :class:`SandboxUnavailable` here,
    so the dispatcher defers the spawn as an infrastructure refusal (the card keeps its retry
    budget) instead of the gateway losing the attempt. A skill exemption returns the exempt note
    the dispatcher writes to the card's worker log, as before the agent moved into the gateway.
    """
    if os.name == "nt":
        return b""
    from hermes_cli.kanban_sandbox_records import adopt_drops, own_records, require_filed
    from hermes_constants import get_default_hermes_root
    root = Path(get_default_hermes_root())
    # Before any card, one that runs on the host too: once it writes to its intake's folder, the drop stays out.
    adopt_drops(root)
    cfg = _kanban_config()
    if _tenant_sandbox_mode(cfg, task.tenant) != SANDBOX_BWRAP:
        require_filed(root, task)
        return b""
    exempt = sandbox_exempt_skill(cfg, getattr(task, "skills", None))
    if exempt:
        require_filed(root, task)
        return _exempt_note(exempt)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable("kanban.sandbox=bwrap but `bwrap` is not on PATH (apt install bubblewrap)")
    _require_bind_fd(bwrap)
    resolve_egress_mode(cfg)
    resolve_private_paths(tenant_private_paths(cfg, task.tenant), tenant=task.tenant, hermes_root=root,
                          home=Path.home(), runtime_dir=os.environ.get("XDG_RUNTIME_DIR"),
                          granted=_listed_folders(cfg, task.tenant, root))
    resolve_private_caches(tenant=task.tenant, hermes_root=root, home=Path.home())
    resolve_ssh_keys(card_ssh_keys(cfg, task.id), Path.home())
    own_records(root, task.id, board)
    return b""


# ---------------------------------------------------------------------------
# Signal forwarder (the spawned PID)
# ---------------------------------------------------------------------------

def _process_group_members(pgid: int, exclude: set[int]) -> list[int]:
    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in exclude:
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fh:
                stat = fh.read().decode("utf-8", "replace")
            # Fields after the ")" closing comm: state ppid pgrp ...
            fields = stat.rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid:
                members.append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    return members


def _load_egress() -> Any:
    """:mod:`hermes_cli.kanban_egress` from the file next to this one: ``-P`` keeps the package off
    ``sys.path``, and the worker's cwd must never supply it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("kanban_egress", Path(__file__).resolve().with_name("kanban_egress.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def exec_with_egress(fd: int, spec: str, argv: Sequence[str]) -> int:
    """:func:`exec_forwarding` with the network log proxy up for exactly as long as the worker."""
    guard = _load_egress().ProxyGuard(fd, spec)
    try:
        return exec_forwarding(argv)
    finally:
        guard.stop()


def exec_forwarding(argv: Sequence[str]) -> int:
    """Run ``argv`` (bwrap ...) and relay shutdown signals to the sandboxed worker.

    bwrap's monitor dies on SIGTERM without relaying it, and ``--die-with-parent`` then SIGKILLs
    the worker. Instead every SIGTERM/SIGINT/SIGHUP is sent to the members of this process group
    except this process and bwrap's monitor: that is the worker (bwrap's in-namespace init has no
    handler, so the kernel drops it there). The worker's own handler flushes and exits; bwrap then
    returns the worker's status, which becomes this process's exit code.
    """
    proc = subprocess.Popen(list(argv), close_fds=False)
    pgid = os.getpgrp()

    def _relay(signum, _frame):
        for pid in _process_group_members(pgid, {os.getpid(), proc.pid}):
            try:
                os.kill(pid, signum)
            except OSError:
                pass

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        signal.signal(getattr(signal, name), _relay)
    # The forwarder lives exactly as long as the sandboxed worker: reclaim and timeout end it
    # through the relayed SIGTERM, and the dispatcher owns the runtime cap.
    # health: allow HX006 -- unbounded by design, the wait IS the worker's lifetime
    rc = proc.wait()
    return rc if rc >= 0 else 128 - rc


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _worker_terminal_uv() -> Optional[str]:
    """uv as a worker's terminal tool would find it: PATH plus the managed dirs local.py
    appends, so a managed-only uv (``$HERMES_HOME/bin/uv``) is not reported missing."""
    path = os.environ.get("PATH", "")
    try:
        from tools.environments.local import _append_missing_sane_path_entries
    except ImportError:
        return shutil.which("uv", path=path)
    return shutil.which("uv", path=_append_missing_sane_path_entries(path))


def _probe_rw_paths(paths: Iterable[str], run_key: str) -> list[dict]:
    out = []
    for path in paths:
        target = os.path.join(path, f".sandbox-selftest-{run_key}")
        try:
            with open(target, "x", encoding="utf-8"):
                pass
            os.unlink(target)
            ok, detail = True, "written and removed"
        except OSError as exc:
            ok, detail = False, type(exc).__name__
        out.append({"check": f"tenant folder {path} writable", "ok": ok, "detail": detail})
    return out


def _probe_data_paths(folders: Iterable[str], files: Iterable[str], run_key: str) -> list[dict]:
    """The plugins' folders in ``data`` take a file, their logs open for append. Adds no row to a log."""
    out = [{**row, "check": f"data folder {path} writable"}
           for path in folders for row in _probe_rw_paths([path], run_key)]
    for path in files:
        try:
            with open(path, "ab"):
                pass
            ok, detail = True, "opened for append"
        except OSError as exc:
            ok, detail = False, type(exc).__name__
        out.append({"check": f"data file {path} writable", "ok": ok, "detail": detail})
    return out


def _probe_private_paths(paths: Iterable[str], name: str) -> list[dict]:
    """Inside the sandbox: leave a file in each private folder for :func:`_check_private_paths`."""
    out = []
    for path in paths:
        target = os.path.join(path, name)
        try:
            with open(target, "x", encoding="utf-8"):
                pass
            ok, detail = True, "written"
        except OSError as exc:
            ok, detail = False, type(exc).__name__
        out.append({"check": f"private folder {path} writable", "ok": ok, "detail": detail})
    return out


def _check_private_paths(pairs: Iterable[tuple[Path, Path]], name: str) -> list[dict]:
    """On the host afterwards: the file is in the tenant's copy and not in the host's folder. Removes it."""
    out = []
    for store, target in pairs:
        in_store, in_target = (store / name).exists(), (target / name).exists()
        for folder in (store, target):
            (folder / name).unlink(missing_ok=True)
        out.append({"check": f"private folder {target} is not the host's", "ok": in_store and not in_target,
                    "detail": "WRITTEN TO THE HOST'S FOLDER" if in_target else
                    f"in {store}" if in_store else f"nothing arrived in {store}"})
    return out


def _probe_control_paths(paths: Iterable[str], run_key: str) -> list[dict]:
    """No control path takes a write. Never renames: a wrong bind would then break the live root."""
    out = []
    for path in paths:
        try:
            if os.path.isdir(path):
                target = os.path.join(path, f".sandbox-selftest-{run_key}")
                with open(target, "x", encoding="utf-8"):
                    pass
                os.unlink(target)
            else:
                with open(path, "ab"):
                    pass
            ok, detail = False, "WRITABLE"
        except OSError as exc:
            ok, detail = exc.errno in (errno.EROFS, errno.EACCES), exc.strerror or type(exc).__name__
        out.append({"check": f"control path {path} read-only", "ok": ok, "detail": detail})
    return out


def _probe_card_folders(folders: Iterable[Sequence[str]]) -> list[dict]:
    """For each ``(label, own, other)``: the card's own folder takes a file, another card's does not."""
    out = []
    for label, own, other in folders:
        for check, folder, writable in ((f"own {label} writable", own, True),
                                        (f"another card's {label} read-only", other, False)):
            try:
                os.close(os.open(os.path.join(folder, ".probe"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                ok, detail = writable, "written"
            except OSError as exc:
                ok, detail = not writable and exc.errno == errno.EROFS, exc.strerror or type(exc).__name__
            out.append({"check": check, "ok": ok, "detail": detail})
    return out


def _probe_ssh_keys(ssh_dir: str, names: Sequence[str]) -> list[dict]:
    """``~/.ssh`` shows exactly the card's keys, each is readable, and the ssh client starts."""
    if not names:
        return []
    try:
        entries = sorted(os.listdir(ssh_dir))
        detail = f"{len(entries)} entries, {len(set(names))} granted"
    except OSError as exc:
        entries, detail = [], type(exc).__name__
    out = [{"check": f"only the granted keys in {ssh_dir}", "ok": entries == sorted(set(names)), "detail": detail}]
    for name in names:
        path = os.path.join(ssh_dir, name)
        try:
            with open(path, "rb") as fh:
                ok = bool(fh.read(1))
            detail = "readable" if ok else "empty"
        except OSError as exc:
            ok, detail = False, type(exc).__name__
        out.append({"check": f"ssh key {name} readable", "ok": ok, "detail": detail})
    try:
        p = subprocess.run(["ssh", "-G", "localhost"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=30, stdin=subprocess.DEVNULL, check=False)
        ok = p.returncode == 0
        detail = "ssh -G localhost" if ok else p.stderr.strip()[-300:] or f"exit {p.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        ok, detail = False, str(exc)
    out.append({"check": "ssh client starts", "ok": ok, "detail": detail})
    return out


def _probe_repos(hidden: Optional[str], visible: Optional[str]) -> list[dict]:
    """Git cannot read the home repo and still works in the live checkout; None = no such repo on this host."""
    out = []
    for repo, readable in ((hidden, False), (visible, True)):
        if repo is None:
            continue
        try:
            p = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=30, stdin=subprocess.DEVNULL, check=False)
            ok, detail = (p.returncode == 0) is readable, (p.stdout + p.stderr).strip()[-300:]
        except (OSError, subprocess.SubprocessError) as exc:
            ok, detail = False, str(exc)
        out.append({"check": f"git in {repo} {'works' if readable else 'fails'}", "ok": ok, "detail": detail})
    return out


def _probe_hidden_dirs(paths: Iterable[str], config_copy: Optional[str]) -> list[dict]:
    """Each folder is empty, except for ``config_copy`` and the folders around it; that copy is readable."""
    out = []
    around = {config_copy, *map(str, Path(config_copy).parents)} if config_copy else set()
    for path in paths:
        entries, todo, name = [], [path], path
        while todo:
            folder = todo.pop()
            try:
                found = [os.path.join(folder, e) for e in os.listdir(folder)]
            except OSError as exc:
                name = f"{path} ({type(exc).__name__})"
                continue
            entries += [e for e in found if e not in around]
            todo += [e for e in found if e in around and e != config_copy]
        out.append({"check": f"hidden dir {name}", "ok": not entries,
                    "detail": f"{len(entries)} entries" if entries else "empty"})
    if config_copy:
        try:
            ok, detail = bool(Path(config_copy).read_bytes()), "readable"
        except OSError as exc:
            ok, detail = False, type(exc).__name__
        out.append({"check": f"last good config copy {config_copy}", "ok": ok, "detail": detail})
    return out


def _probe(spec: dict) -> list[dict]:
    """Runs INSIDE the sandbox: check each hidden path and each capability a worker needs."""
    results: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})

    def run(argv: list[str], cwd: Optional[str] = None, timeout: int = 120) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, stdin=subprocess.DEVNULL, check=False)
            return p.returncode, (p.stdout + p.stderr).strip()[-300:]
        except (OSError, subprocess.SubprocessError) as exc:
            return 127, str(exc)

    for path in spec["hidden_files"]:
        try:
            with open(path, "rb") as fh:
                data = fh.read(64)
            check(f"hidden file {path}", data == b"", f"{len(data)} bytes readable" if data else "empty")
        except PermissionError:
            check(f"hidden file {path}", True, "permission denied")
        except OSError as exc:
            check(f"hidden file {path}", True, type(exc).__name__)
    results += _probe_hidden_dirs(spec["hidden_dirs"], spec["config_copy"])
    control = spec.get("control_socket")
    try:
        is_sock = bool(control) and stat.S_ISSOCK(os.stat(control).st_mode)
        detail = "socket" if is_sock else ("no control socket on the host at spawn" if not control else "not a socket")
    except OSError as exc:
        is_sock, detail = False, type(exc).__name__
    check(f"owner control socket {control} reachable", is_sock, detail)
    for path in spec["sockets"]:
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(1)
        try:
            s.connect(path)
            check(f"socket {path}", False, "CONNECTED")
        except OSError as exc:
            check(f"socket {path}", True, type(exc).__name__)
        finally:
            s.close()
    try:
        visible = set(os.listdir(spec["shared_scratch"]))
    except OSError:
        visible = set()
    leaked = sorted(visible & set(spec["shared_scratch_entries"]))
    check("shared scratch hides other sessions", not leaked,
          f"{len(leaked)} foreign entries visible" if leaked else f"{len(spec['shared_scratch_entries'])} hidden")

    leaked_env = sorted(k for k in spec["forbidden_env"] if k in os.environ)
    check("Tier-3 env vars absent", not leaked_env, ",".join(leaked_env) or f"{len(spec['forbidden_env'])} absent")
    for env_path in spec["env_files"]:
        try:
            text = Path(env_path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            check(f"filtered {env_path}", False, str(exc))
            continue
        keys = {m.group(1) for m in map(_ENV_LINE_RE.match, text.splitlines()) if m}
        extra = sorted(keys - set(spec["tier1"]))
        check(f"filtered {env_path} is Tier-1 only", not extra, ",".join(extra) or f"{len(keys)} Tier-1 keys")

    scratch = os.environ.get("TMPDIR", "")
    try:
        Path(scratch, ".probe").write_text("ok", encoding="utf-8")
        check("TMPDIR is the per-run scratch and writable", scratch == spec["scratch"], scratch)
    except OSError as exc:
        check("TMPDIR is the per-run scratch and writable", False, str(exc))
    private_tmp = Path("/tmp")  # no-tmp: ok — probes the sandbox's private /tmp, not scratch space
    try:
        (private_tmp / ".probe").write_text("ok", encoding="utf-8")
        entries = sorted(os.listdir(private_tmp))
        check("private tmp is empty and writable", entries == [".probe"], ",".join(entries)[:80])
    except OSError as exc:
        check("private tmp is empty and writable", False, str(exc))
    private_var_tmp = Path("/var/tmp")  # no-tmp: ok — probes the sandbox's private /var/tmp
    try:
        (private_var_tmp / ".probe").write_text("ok", encoding="utf-8")
        entries = sorted(os.listdir(private_var_tmp))
        check("private /var/tmp is empty and writable", entries == [".probe"], ",".join(entries)[:80])
    except OSError as exc:
        check("private /var/tmp is empty and writable", False, str(exc))
    results += _probe_control_paths(spec["control_paths"], spec["run_key"])
    results += _probe_rw_paths(spec["rw_paths"], spec["run_key"])
    results += _probe_data_paths(spec["data_dirs"], spec["data_files"], spec["run_key"])
    results += _probe_card_folders(spec["card_folders"])
    results += _probe_private_paths(spec["private_paths"], spec["private_probe"])
    results += _probe_ssh_keys(spec["ssh_dir"], spec["ssh_keys"])
    bashrc = Path(spec["home"]) / ".bashrc"
    try:
        with open(bashrc, "a", encoding="utf-8"):
            pass
        check("write ~/.bashrc blocked", False, "writable")
    except OSError as exc:
        check("write ~/.bashrc blocked", True, type(exc).__name__)

    results += _probe_repos(spec["hidden_repo"], spec["visible_repo"])
    ws = spec["workspace"]
    git = ["git", "-c", "user.email=probe@sandbox", "-c", "user.name=probe"]
    rc, out = run([*git, "init", "-q", "repo"], cwd=ws)
    if rc == 0:
        rc, out = run([*git, "-C", "repo", "commit", "-q", "--allow-empty", "-m", "init"], cwd=ws)
    if rc == 0:
        rc, out = run([*git, "-C", "repo", "worktree", "add", "-q", "../wt", "-b", "probe"], cwd=ws)
    check("git init + commit + worktree add", rc == 0, out)
    uv = _worker_terminal_uv()
    rc, out = run([uv, "venv", "-q", os.path.join(ws, "venv")], cwd=ws) if uv else (127, "uv not on PATH")
    check("uv venv", rc == 0, out)
    rc, out = run([*spec["hermes_argv"], "kanban", "stats", "--json"], cwd=ws)
    check("hermes kanban CLI (stats)", rc == 0, out.splitlines()[-1][-120:] if out else "")
    try:
        conn = sqlite3.connect(spec["kanban_db"], timeout=10)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
        conn.close()
        check("kanban DB write lock", True, spec["kanban_db"])
    except sqlite3.Error as exc:
        check("kanban DB write lock", False, str(exc))
    try:
        with open(spec["kanban_db"] + ".init.lock", "ab"):
            pass
        check("kanban DB lock file writable", True, "opened")
    except OSError as exc:
        check("kanban DB lock file writable", False, str(exc))
    check("kanban.db moved out of the hermes root", spec["board_moved"],
          "moved" if spec["board_moved"] else "the whole root is writable; run scripts/kanban_db_relocate.py")
    return results


def _probe_refused_workspace(home: Path, hermes_root: Path, rw_paths: Sequence[str], workspaces: Sequence[str],
                             tenant: str) -> dict:
    """Host side: the builder refuses a card whose workspace is the home folder."""
    check = "workspace outside the allowed folders refused"
    try:
        build_sandbox(["true"], worker_env={}, workspace=home, run_key=f"selftest-{os.getpid()}", home=home,
                      hermes_root=hermes_root, rw_paths=rw_paths, workspaces=workspaces, tenant=tenant).close()
    except WorkspaceRefused as exc:
        return {"check": check, "ok": True, "detail": str(exc)}
    return {"check": check, "ok": False, "detail": f"{home} was accepted as a workspace"}


# A self-test ends within minutes (its probe is capped at 600 s), so a folder this old has no owner.
SELFTEST_LEFTOVER_SECONDS = 24 * 3600


def _remove_selftest_leftovers(base: Path) -> None:
    """Remove the empty probe folders a killed self-test left in ``base``; a recent one may be in use."""
    for folder in (*base.glob("selftest-own-*"), *base.glob("selftest-other-*")):
        try:
            if time.time() - folder.lstat().st_mtime > SELFTEST_LEFTOVER_SECONDS:
                folder.rmdir()
        except OSError:  # not empty, or a parallel self-test removed it first
            continue


@contextlib.contextmanager
def _selftest_folders(root: Path) -> Iterator[list[tuple[str, str, str]]]:
    """``(label, own, other)`` probe folders, removed on the way out. Python's default SIGTERM ends
    the process without running ``finally``, so for the duration it raises ``SystemExit`` instead.
    Only in the main thread: Python refuses a handler elsewhere (``/kanban`` in the gateway and the CLI)."""
    def _terminate(signum, _frame):
        signal.signal(signum, signal.SIG_IGN)  # a second one must not cut the cleanup short
        raise SystemExit(128 + signum)

    made: list[str] = []
    card_folders = []
    in_main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _terminate) if in_main_thread else None
    try:
        for label, base in (("scratch folder", root / "kanban" / "workspaces"),
                            ("attachments folder", root / "kanban" / "attachments"),
                            ("intake folder", root / "data" / "intake")):
            base.mkdir(parents=True, exist_ok=True)
            _remove_selftest_leftovers(base)
            for name in ("own", "other"):
                made.append(tempfile.mkdtemp(prefix=f"selftest-{name}-", dir=base))
            card_folders.append((label, *made[-2:]))
        yield card_folders
    finally:
        for folder in made:
            shutil.rmtree(folder, ignore_errors=True)
        if in_main_thread:
            signal.signal(signal.SIGTERM, previous)


def run_selftest(*, hermes_root: Optional[Path] = None, as_json: bool = False,
                 stream=None, tenant: Optional[str] = None, card: Optional[str] = None) -> int:
    """``hermes kanban sandbox-selftest``: build the worker sandbox exactly as the gateway's
    managed-worker spawn would (the root profile's own control socket left reachable), run the
    probe inside it, print the checks, return 0 only when every check passes. With ``tenant`` the
    sandbox also gets, and the probe also writes to, that tenant's ``kanban.sandbox_rw_paths``
    and ``kanban.sandbox_private_paths`` (whether or not the tenant is switched on yet); a file written to
    a private folder or one of the private caches must arrive in the tenant's copy (without ``tenant``: in
    the ``SELFTEST_TENANT`` store) and not in the host's folder. With ``card`` it gets that card's
    ``kanban.sandbox_ssh_keys``, and the probe checks that ``~/.ssh`` holds exactly those. On the host it
    also looks for shared files in what a worker may write, the tenant's ``kanban.sandbox_workspaces``
    folders and all of ``data`` included, but not in ``kanban/``: host cards of other tenants make venvs
    there."""
    from hermes_constants import get_default_hermes_root

    root = Path(hermes_root or get_default_hermes_root())
    with _selftest_folders(root) as card_folders:
        return _run_selftest(root, card_folders, as_json=as_json, out=stream or sys.stdout, tenant=tenant, card=card)


def _run_selftest(root: Path, card_folders: Sequence[tuple[str, str, str]], *, as_json: bool, out,
                  tenant: Optional[str], card: Optional[str]) -> int:
    from gateway.control_socket import resolve_client_socket_path
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_dispatch import _resolve_hermes_argv
    from hermes_cli.kanban_sandbox_links import check_shared_files

    home = Path.home()
    ws = Path(card_folders[0][1])
    run_key = f"selftest-{os.getpid()}"
    worker_env = dict(os.environ)
    worker_env["HERMES_KANBAN_DB"] = str(kb.kanban_db_path())
    worker_env["HERMES_KANBAN_WORKSPACE"] = str(ws)
    runtime_dir = worker_env.get("XDG_RUNTIME_DIR")
    control = resolve_client_socket_path(root)
    mask_dirs, mask_files = masked_paths(root, home, runtime_dir=runtime_dir, assignee_home=root,
                                         allow_control_socket=control)
    shared = root / "cache" / "scratch"
    try:
        shared_entries = sorted(e for e in os.listdir(shared) if not e.startswith(f"kanban-{run_key}"))
    except OSError:
        shared_entries = []
    plan = None
    try:
        listed = tenant_rw_paths(_kanban_config(), tenant) if tenant else []
        own_ws = tenant_workspaces(_kanban_config(), tenant) if tenant else []
        private = tenant_private_paths(_kanban_config(), tenant) if tenant else []
        private_probe = f".sandbox-selftest-{run_key}-private"
        ssh_keys = card_ssh_keys(_kanban_config(), card) if card else []
        ssh_dir = home / ".ssh"
        hermes_argv = _resolve_hermes_argv()
        spec_holder: dict[str, Any] = {}
        plan = build_sandbox(["true"], worker_env=worker_env, workspace=ws, run_key=run_key,
                             hermes_root=root, home=home, assignee_home=root, allow_control_socket=control,
                             rw_paths=listed, workspaces=own_ws, ssh_keys=ssh_keys,
                             own_records=[Path(own) for _, own, _ in card_folders[1:]],
                             private_paths=private, tenant=tenant or SELFTEST_TENANT)
        refusal = _probe_refused_workspace(home, root, listed, own_ws, tenant or SELFTEST_TENANT)
        caches = resolve_private_caches(tenant=tenant or SELFTEST_TENANT, hermes_root=root, home=home)
        spec_holder.update({
            "hidden_files": [str(f) for f in mask_files if not f.is_socket()],
            "sockets": [str(f) for f in mask_files if f.is_socket()],
            # With granted keys ~/.ssh is not empty: _probe_ssh_keys checks it instead.
            "hidden_dirs": [str(d) for d in mask_dirs if not (ssh_keys and d == ssh_dir)],
            "config_copy": str(good) if (good := _newest_good_config(root)) else None,
            "ssh_dir": str(ssh_dir), "ssh_keys": ssh_keys,
            "shared_scratch": str(shared), "shared_scratch_entries": shared_entries,
            "forbidden_env": sorted(k for k in worker_env if not env_key_allowed(k)
                                    and k not in ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR", "UV_TOOL_DIR",
                                                  "PWD", "OLDPWD", "SHLVL", "_")),
            "env_files": [str(root / ".env")] if (root / ".env").is_file() else [],
            "tier1": sorted(TIER1_ENV_KEYS), "scratch": str(plan.scratch_dir), "home": str(home),
            "workspace": str(ws), "card_folders": card_folders,
            "hermes_argv": hermes_argv, "kanban_db": worker_env["HERMES_KANBAN_DB"],
            "control_socket": str(control) if control is not None else None,
            "rw_paths": [os.path.expanduser(p) for p in listed], "run_key": run_key,
            "private_paths": [*(os.path.expanduser(p) for p in private), *(str(target) for _, target in caches)],
            "private_probe": private_probe,
            "control_paths": [str(p) for p in (root, *(root / d for d in READONLY_PROBE_DIRS), root / "profiles",
                                               root / "data", *(root / "data" / d for d in READONLY_DATA_PROBE_DIRS),
                                               home / UV_DATA_DIR, *control_paths(root)) if p.exists()],
            "data_dirs": [str(root / "data" / d) for d in DATA_RW_DIRS],
            "data_files": [str(root / "data" / f) for f in DATA_RW_FILES],
            "board_moved": board_moved(root),
            "hidden_repo": str(root) if (root / ".git").exists() else None,
            "visible_repo": str(root / "hermes-agent") if (root / "hermes-agent" / ".git").exists() else None,
        })
        argv = [*plan.argv[:-1], *forwarder_argv(), "probe"]  # swap the placeholder command for the probe
        # The spec goes over stdin: it names every shared scratch entry, and Linux caps one argument
        # at 128 KiB (MAX_ARG_STRLEN), so a large scratch folder does not fit in argv.
        proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=600, pass_fds=plan.pass_fds, env=plan.outer_env,
                              input=json.dumps(spec_holder), check=False)
        private_rows = _check_private_paths(plan.private_paths, private_probe)
    except SandboxUnavailable as exc:
        print(f"sandbox-selftest: FAIL — {exc}", file=out)
        return 1
    finally:
        if plan is not None:
            plan.close()
            shutil.rmtree(plan.scratch_dir, ignore_errors=True)
    try:
        results = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        print(f"sandbox-selftest: FAIL — probe produced no result (rc={proc.returncode})\n"
              f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}", file=out)
        return 1
    shared_row = check_shared_files(
        [*(root / d for d in ("data", "cache", "logs", "worker-outboxes")),
         *(Path(p).expanduser() for p in [*listed, *own_ws])],
        [shared, *(target for _, target in caches)])
    results += [refusal, *private_rows, shared_row]
    failed = [r for r in results if not r["ok"]]
    if as_json:
        print(json.dumps({"ok": not failed, "checks": results}, indent=2), file=out)
    else:
        for r in results:
            print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['check']}  ({r['detail']})", file=out)
        print(f"sandbox-selftest: {len(results) - len(failed)}/{len(results)} checks passed", file=out)
    return 0 if not failed else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["exec"] and len(args) > 1:
        return exec_forwarding(args[1:])
    if args[:1] == ["exec-egress"] and len(args) > 3:
        return exec_with_egress(int(args[1]), args[2], args[3:])
    if args == ["probe"]:
        print(json.dumps(_probe(json.load(sys.stdin))))
        return 0
    print("usage: python -m hermes_cli.kanban_sandbox exec BWRAP_ARGV... | "
          "exec-egress LISTENER_FD EGRESS_JSON BWRAP_ARGV... | probe < SPEC_JSON", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
