"""Detect Git operations that can rewrite the checkout backing this process."""

from __future__ import annotations

import contextlib
import fnmatch
import importlib
import os
import re
import shlex
import subprocess
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from hermes_cli._startup_fast import project_root_str
from hermes_cli._subprocess_compat import workspace_git
from approval.detection.patterns import (
    _bash_exec_payload, _deobfuscate_shell_word_for_detection, _iter_shell_command_starts,
    _is_shell_comment_start, _read_shell_word)
from approval.detection.parser_budget import _scan_shell

# Mirrors current git_options.GIT_GLOBAL_OPTIONS_WITH_VALUE (9 options; pinned in tests) for v0.23.6 caches.
_DEFAULT_GIT_GLOBAL_OPTIONS_WITH_VALUE = (
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path",
    "--super-prefix", "--config-env", "--attr-source",
)
# v0.23.6 processes cache approval.detection.git_options at boot before GIT_GLOBAL_OPTIONS_WITH_VALUE existed.
GIT_GLOBAL_OPTIONS_WITH_VALUE = getattr(
    importlib.import_module("approval.detection.git_options"),
    "GIT_GLOBAL_OPTIONS_WITH_VALUE",
    _DEFAULT_GIT_GLOBAL_OPTIONS_WITH_VALUE,
)

# bisect drives repeated checkouts of the running root — the exact skew hazard guarded here.
_WORKTREE_MUTATIONS = frozenset({
    "checkout", "switch", "rebase", "merge", "pull", "restore", "clean", "cherry-pick", "revert",
    "bisect"})
_WORKTREE_TARGET_ACTIONS = frozenset({"move", "remove"})
_STASH_SAFE_ACTIONS = frozenset({"list", "show", "create", "store", "drop", "clear"})
# A shared checkout's stash list holds other agents' parked work: drop/clear destroy it.
_SHARED_STASH_SAFE_ACTIONS = frozenset({"list", "show", "create", "store"})
_RESET_WORKTREE_MODES = frozenset({"--hard", "--merge", "--keep"})
# `reset`/`stash`/`clean`/`restore` reach this set only in their SAFE forms (_mutates_worktree
# runs first); listing them skips a pointless `git config --get alias.<sub>` subprocess.
_KNOWN_GIT_BUILTINS = frozenset({
    "add", "am", "apply", "blame", "branch", "bundle", "cat-file", "clean", "clone", "commit",
    "config", "describe", "diff", "fetch", "format-patch", "grep", "help", "init", "log",
    "ls-files", "ls-remote", "ls-tree", "maintenance", "merge-base", "mv", "notes", "push",
    "range-diff", "reflog", "remote", "repack", "replace", "reset", "restore", "rev-list",
    "rev-parse", "rm", "shortlog", "show", "show-ref", "stash", "status", "submodule", "tag",
    "worktree"})
_SHELL_EXECUTABLES = frozenset({"bash", "dash", "ksh", "sh", "zsh"})
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=(.*)", re.DOTALL)
_RESET_HARD_RE = re.compile(r"--h(?:a(?:r(?:d)?)?)?\Z")
# ``<<-`` opener + optional blanks + a quoted delimiter (closing quote required) or a bare word.
_HEREDOC_OPENER_RE = re.compile(
    r"<<(?P<dash>-?)[ \t]*(?:(?P<q>['\"])(?P<quoted>.*?)(?P=q)|(?!['\"])(?P<bare>[^\s;|&<>]*))")
_NO_OPTIONS: frozenset[str] = frozenset()
# Wrapper executables skipped to reach the real command -> options that consume an argument.
_WRAPPER_OPTIONS_WITH_ARG: dict[str, frozenset[str]] = {
    "sudo": frozenset({
        "-C", "--chdir", "-c", "--close-from", "-g", "--group", "-h", "--host",
        "-p", "--prompt", "-R", "--chroot", "-T", "--command-timeout", "-u", "--user"}),
    "env": frozenset({"-a", "--argv0", "-C", "--chdir", "-S", "--split-string", "-u", "--unset"}),
    "command": _NO_OPTIONS, "builtin": _NO_OPTIONS, "nohup": _NO_OPTIONS, "setsid": _NO_OPTIONS,
    "exec": frozenset({"-a"}), "nice": frozenset({"-n", "--adjustment"}),
    "time": frozenset({"-f", "--format", "-o", "--output"})}
_MAX_RECURSION = 4
# git global options that consume the next argument (-C/--work-tree/-c are acted on).
_GIT_GLOBAL_OPTIONS_WITH_ARG = frozenset(GIT_GLOBAL_OPTIONS_WITH_VALUE)
# Builtins whose ``NAME=value`` operands set variables in the current shell.
_DECLARATION_BUILTINS = frozenset({"export", "declare", "typeset", "local", "readonly"})
# A `cd` or assignment reaches the next command only through these (not `|`, `&`, `||`).
_SEQUENTIAL_OPERATORS = frozenset({"&&", ";", "\n"})
# ``$NAME`` / ``${NAME}`` (groups 1/2), or a form the guard does not evaluate: ``$(``, a non-simple
# ``${...}``, a positional or special parameter, a backtick.
_EXPANSION_RE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)|\$[({0-9@*#?$!-]|`")


@dataclass(frozen=True)
class _Unresolved:
    """A target the guard cannot name: ``word`` still holds an unknown ``$NAME``, ``$(...)`` or a
    backtick after expansion (or relies on a variable whose value did)."""
    word: str


_Target = Path | _Unresolved


class _Operation(str):
    """An operation name; ``unresolved`` is the target word the guard could not name when that is
    why it refuses the operation."""
    unresolved: str | None = None


@dataclass(frozen=True)
class _Scope:
    """What one guard protects. ``contains(target)``: a git command run against ``target`` acts
    on a protected checkout. ``is_root(path)``: ``path`` names a protected checkout itself (the
    `worktree remove|move` victim). ``mutates(subcommand, args)``: the git call rewrites it.
    ``operation_at(target, subcommand, args)``: a guard whose verdict depends on the target repo's
    state (the foreign-writer guard) names the operation it refuses, else None; checked first."""
    contains: Callable[[Path], bool]
    is_root: Callable[[Path], bool]
    mutates: Callable[[str, list[str]], bool]
    operation_at: Callable[[Path, str, list[str]], str | None] | None = None
    # Variables exported in earlier calls (the session snapshot); looked up after the command's
    # own assignments and before ``os.environ``.
    base_vars: Mapping[str, str] | None = None
    # An unresolved target is ``_Unresolved`` (mutating git there is refused) instead of a
    # literal joined onto the cwd.
    fail_closed: bool = False


@dataclass
class _Heredoc:
    delimiter: str
    strip_tabs: bool
    opener: int  # offset of the ``<<`` in the masked command
    body: list[str] = field(default_factory=list)


@dataclass
class _ShellContext:  # one `(` / `$(` / backtick nesting level and its live quote state
    kind: str
    opener: int
    quote: str | None = None


def get_running_source_root() -> Path | None:
    """The source checkout backing this process, if there is one."""
    root = Path(project_root_str())
    return root if (root / ".git").exists() else None


def _expand_word(word: str, lookup: Callable[[str], str | None]) -> tuple[str, bool]:
    """Expand ``$NAME`` / ``${NAME}`` through ``lookup``, then a leading ``~`` -> (text, resolved).
    The shell expands these before ``cd``/``git -C`` see the word; left literal, ``$TMPDIR/x`` would
    join onto the cwd. A name ``lookup`` cannot answer, and every form not evaluated here, stays
    literal and clears ``resolved``."""
    resolved = True

    def substitute(match: re.Match[str]) -> str:
        nonlocal resolved
        name = match.group(1) or match.group(2)
        value = lookup(name) if name else None
        if value is None:
            resolved = False
            return match.group(0)
        return value

    return os.path.expanduser(_EXPANSION_RE.sub(substitute, word)), resolved


def _absolute(text: str, base: Path) -> Path:
    path = base / Path(text)  # ``/`` keeps an absolute right operand
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        return path.resolve()
    return path


def _resolve(path_str: str, base: Path) -> Path:
    """``path_str`` expanded from ``os.environ`` and resolved against ``base``; an unknown name
    stays literal (cwd-relative fallback)."""
    return _absolute(_expand_word(path_str, os.environ.get)[0], base)


def _lookup_in(
    shell_vars: Mapping[str, str | None], base_vars: Mapping[str, str] | None,
) -> Callable[[str], str | None]:
    """Variable lookup: the command's own assignments (None = value unknown), then the session
    snapshot, then ``os.environ``."""
    def lookup(name: str) -> str | None:
        if name in shell_vars:
            return shell_vars[name]
        if base_vars is not None and name in base_vars:
            return base_vars[name]
        return os.environ.get(name)
    return lookup


def _target(
    word: str, base: _Target, shell_vars: Mapping[str, str | None], scope: _Scope,
) -> _Target:
    """Directory ``word`` names, run from ``base``. Only a fail-closed scope sees ``_Unresolved``;
    the others keep the literal, cwd-relative fallback."""
    text, resolved = _expand_word(word, _lookup_in(shell_vars, scope.base_vars))
    if scope.fail_closed and not resolved:
        return _Unresolved(word)
    if isinstance(base, _Unresolved):  # only an absolute word escapes an unresolved cwd
        return _absolute(text, Path("/")) if os.path.isabs(text) else base
    return _absolute(text, base)


def _unresolved_operation(name: str, target: _Unresolved) -> _Operation:
    operation = _Operation(name)
    operation.unresolved = target.word
    return operation


def _is_within(path: Path, root: Path) -> bool:
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        return path == root or path.is_relative_to(root)
    return False


def _executable_name(value: str) -> str:
    return Path(value.replace("\\", "/")).name.removesuffix(".exe").lower()


def _shell_words_at(command: str, start: int) -> list[str]:
    """Deobfuscated words of the simple command at ``start`` (stops at a newline, a redirection
    or a trailing ``# comment``; max 64). The fd prefix of ``2>/dev/null`` / ``2>&1`` belongs to
    the redirection, not to the command's operands."""
    words: list[str] = []
    cursor = start
    for _ in range(64):
        word_start, word_end, raw_word = _read_shell_word(command, cursor)
        if word_start == word_end or (words and "\n" in command[cursor:word_start]) or (
                _is_shell_comment_start(command, word_start)) or (
                raw_word.isdigit() and command[word_end : word_end + 1] in ("<", ">")):
            break
        words.append(_deobfuscate_shell_word_for_detection(raw_word))
        cursor = word_end
    return words


def _consume_options(
    words: list[str], start: int, options_with_arg: frozenset[str] = _NO_OPTIONS) -> int:
    """Index of the first positional at/after ``start`` (``--`` ends options)."""
    index = start
    while index < len(words) and words[index].startswith("-") and words[index] != "-":
        if words[index] == "--":
            return index + 1
        index += 2 if "=" not in words[index] and words[index] in options_with_arg else 1
    return index


def _command_parts(words: list[str]) -> tuple[dict[str, str], str | None, list[str]]:
    """Split leading VAR=value assignments and wrappers off -> (env, executable, args)."""
    env: dict[str, str] = {}
    index = 0
    while index < len(words):
        if _ASSIGNMENT_RE.fullmatch(words[index]):
            name, value = words[index].split("=", 1)
            env[name] = value
            index += 1
            continue
        executable = _executable_name(words[index])
        wrapper_options = _WRAPPER_OPTIONS_WITH_ARG.get(executable)
        if wrapper_options is None:
            return env, words[index], words[index + 1 :]
        if executable == "command" and words[index + 1 : index + 2] in (["-v"], ["-V"]):
            break  # `command -v/-V` only reports; nothing runs
        index = _consume_options(words, index + 1, wrapper_options)
    return env, None, []


def _scope_keys(command: str, starts: list[int]) -> dict[int, tuple[int, ...]]:
    """Map each command start to the tuple of enclosing ``(``/``$(``/backtick openers."""
    contexts = [_ShellContext("root", -1)]
    scopes: dict[int, tuple[int, ...]] = {}
    cursor = 0
    for start in sorted(set(starts)):
        while cursor < start:
            context = contexts[-1]
            quote = context.quote
            char = command[cursor]
            closes = quote is None and len(contexts) > 1  # an unquoted closer may pop a scope
            if quote is not None and char == quote:
                context.quote = None
            elif quote == "'":
                pass  # single quotes: no escapes, no substitutions
            elif char == "\\" and cursor + 1 < start:
                cursor += 1
            elif quote is None and char in "'\"":
                context.quote = char
            # Unquoted or inside double quotes: substitutions still open scopes.
            elif command.startswith("$(", cursor):
                contexts.append(_ShellContext("$(", cursor))
                cursor += 1
            elif quote is None and char == "(":
                contexts.append(_ShellContext("(", cursor))
            elif (char == ")" and closes and context.kind in {"(", "$("}) or (
                    char == "`" and closes and context.kind == "`"):
                contexts.pop()
            elif char == "`":
                contexts.append(_ShellContext("`", cursor))
            cursor += 1
        scopes[start] = tuple(item.opener for item in contexts[1:])
    return scopes


def _operator_before(command: str, start: int) -> str | None:
    """The list/grouping operator (or newline) immediately preceding a command start."""
    head = command[:start].rstrip()
    for tail in (head[-2:], head[-1:]):
        if tail in {"&&", "||", ";", "|", "&", "(", "{"}:
            return tail
    return "\n" if "\n" in command[len(head):start] else None


def _cd_target(
    executable: str, args: list[str], cwd: _Target, shell_vars: Mapping[str, str | None],
    scope: _Scope,
) -> _Target | None:
    """Directory a ``cd``/``pushd`` would land in (existing dirs, or ``_Unresolved``), else None."""
    if _executable_name(executable) not in {"cd", "pushd"}:
        return None
    index = _consume_options(args, 0)
    if index >= len(args) or args[index] == "-":
        return None
    target = _target(args[index], cwd, shell_vars, scope)
    return target if isinstance(target, _Unresolved) or target.is_dir() else None


def _shell_assignments(
    env: dict[str, str], executable: str | None, args: list[str],
) -> list[tuple[str, str | None]]:
    """``(name, raw value)`` pairs a command sets in the current shell: a bare assignment list, a
    declaration builtin's ``NAME=value`` operands, or ``unset`` (value None). Prefix assignments
    (``R=x git ...``) only reach that command's environment, so they are not listed."""
    if executable is None:
        return list(env.items())
    name = _executable_name(executable)
    if name == "unset":
        return [(arg, None) for arg in args if not arg.startswith("-")]
    if name not in _DECLARATION_BUILTINS:
        return []
    return [(arg.split("=", 1)[0], arg.split("=", 1)[1]) for arg in args
            if _ASSIGNMENT_RE.fullmatch(arg)]


@dataclass
class _ShellState:
    """cwd and shell variables of one subshell scope, plus the `cd` / assignments waiting for the
    next command's operator. A variable whose value is unknown maps to None."""
    cwd: _Target
    variables: dict[str, str | None]
    pending_cd: _Target | None = None
    pending_vars: dict[str, str | None] | None = None

    def settle(self, operator: str | None) -> None:
        if operator in _SEQUENTIAL_OPERATORS:
            if self.pending_cd is not None:
                self.cwd = self.pending_cd
            self.variables.update(self.pending_vars or {})
        self.pending_cd = self.pending_vars = None

    def assign(self, pairs: list[tuple[str, str | None]], scope: _Scope) -> None:
        """Queue assignments, each value expanded when assigned (left to right, like bash)."""
        if not pairs:
            return
        pending: dict[str, str | None] = {}
        lookup = _lookup_in(ChainMap(pending, self.variables), scope.base_vars)
        for name, raw in pairs:
            text, resolved = _expand_word(raw, lookup) if raw is not None else ("", False)
            pending[name] = text if resolved else None
        self.pending_vars = pending


def _shell_script_arg(args: list[str]) -> str | None:
    """Script string owned by a shell's ``-c``, if present. ``_bash_exec_payload`` parses bash's
    real option grammar (``-o pipefail -c '<script>'``); when it finds no ``-c``, fall back to a
    permissive scan: zsh/dash/ksh letters (``zsh -yc``) would otherwise fail this guard open."""
    has_c, payload = _bash_exec_payload(args)
    if has_c:
        return payload
    for index, arg in enumerate(args):
        if arg == "--" or not arg.startswith("-"):
            return None
        if "c" in arg[1:]:
            return args[index + 1] if index + 1 < len(args) else None
    return None


def _executes_heredoc_body(words: list[str]) -> bool:
    """A bare shell (no ``-c`` script, no script operand) executes whatever it reads on stdin."""
    _, executable, args = _command_parts(words)
    return bool(
        executable and _executable_name(executable) in _SHELL_EXECUTABLES
        and _shell_script_arg(args) is None
        and not any(arg and not arg.startswith("-") for arg in args))


def _group_token(masked: str, index: int) -> bool:
    """``{`` / ``}`` at ``index`` is a brace-group delimiter (its own word), not ``${x}``/``a{b,c}``."""
    before = masked[index - 1] if index else " "
    after = masked[index + 1] if index + 1 < len(masked) else " "
    return (before.isspace() or before in "(;&|") and (after.isspace() or after in ";)|&")


def _pipeline_end(masked: str, opener: int) -> int:
    """Offset where the pipeline carrying a heredoc ends: the first ``;``/``&&``/``||``/``&`` or
    bare newline at top level. Newlines right after ``|`` continue the pipeline (the consumer may
    follow the terminator line). Inside a group the walk runs on until the group closes, then a
    pipe after the closer continues it (``(cat <<EOF; echo) | bash``) and anything else ends it."""
    depth = 0
    level: int | None = None  # nesting depth of the opener's command, once the scan reaches it
    after_pipe = False
    backtick = False
    for kind, index, end, quote in _scan_shell(masked, comments=True):
        if level is None and index >= opener:
            level = depth
        if kind == "comment":
            continue
        if kind != "char" or quote is not None:
            after_pipe = False  # part of a word
            continue
        char = masked[index]
        if char.isspace():
            if char == "\n" and level == 0 and depth == 0 and not after_pipe:
                return index
            continue
        if char in ";&|":
            if char == "&" and (masked[index - 1] in "<>" or masked.startswith("&>", index)):
                continue  # `2>&1` / `>&2` / `&>file` redirect fds: not a list operator
            if char == "|" and not masked.startswith("||", index):
                after_pipe = True
            elif level == 0 and depth == 0 and masked[index - 1] != "|":  # `|&` is a pipe
                return index
            continue
        after_pipe = False
        if char == "`":
            depth += -1 if backtick else 1
            backtick = not backtick
        elif char == "(" or (char == "{" and _group_token(masked, index)):
            depth += 1
        elif char == ")" or (char == "}" and _group_token(masked, index)):
            depth -= 1
            if level is not None and depth < level:
                rest = masked[end:].lstrip(" \t")
                if not rest.startswith("|") or rest.startswith("||"):
                    return index
                level = depth
    return len(masked)


def _shell_consumes_heredoc(
    masked: str, starts: list[int], scopes: dict[int, tuple[int, ...]], opener: int) -> bool:
    """Whether a bare shell reads the heredoc body: the command owning the ``<<`` or anything
    downstream in its pipeline. Pipe-joined segments, and the groups or substitutions inside them,
    all inherit the pipe as stdin (``| tee f | bash``, ``| (bash)``, ``| { echo; bash; }``)."""
    scope = scopes[opener]
    owner = max((start for start in starts if start <= opener and scopes[start] == scope),
                default=None)
    end = _pipeline_end(masked, opener)
    candidates = [*([owner] if owner is not None else []),
                  *(start for start in starts if opener < start < end)]
    return any(_executes_heredoc_body(_shell_words_at(masked, start)) for start in candidates)


def _heredoc_specs(line: str) -> list[_Heredoc]:
    """Heredoc openers on one command line, with their ``<<`` offsets."""
    specs: list[_Heredoc] = []
    quote: str | None = None
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == "\\" and quote == '"' and index + 1 < len(line):
                index += 1  # skip the escaped character too
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        if quote or not line.startswith("<<", index) or line.startswith("<<<", index):
            index += 1
            continue
        opener = _HEREDOC_OPENER_RE.match(line, index)
        if opener is None:  # unterminated quoted delimiter: give up on this line
            break
        start, index = index, opener.end()
        delimiter = opener.group("quoted") if opener.group("q") else opener.group("bare")
        if delimiter:
            specs.append(_Heredoc(delimiter, bool(opener.group("dash")), start))
    return specs


def _join_continued_line(lines: list[str], index: int) -> tuple[str, int]:
    """Physical line ``index`` plus every line a trailing ``\\`` joins onto it -> (line, next).
    The shell removes backslash-newline before it reads anything else, so the heredoc body only
    starts after the joined line: ``cat <<EOF | \\`` + ``bash`` pipes the body into bash. The pair
    is blanked (offsets preserved) so the joined text reads as one command line."""
    line = lines[index]
    index += 1
    while index < len(lines):
        text = line.rstrip("\r\n")
        newline = line[len(text):]
        if not newline or (len(text) - len(text.rstrip("\\"))) % 2 == 0:
            break
        line = text[:-1] + " " * (1 + len(newline)) + lines[index]
        index += 1
    return line, index


def _mask_heredocs(command: str) -> tuple[str, list[_Heredoc]]:
    """Blank heredoc bodies -> (masked command, heredocs with their bodies). Unterminated heredocs
    run to end of input and are still reported."""
    output: list[str] = []
    offset = 0
    pending: list[_Heredoc] = []
    finished: list[_Heredoc] = []
    lines = command.splitlines(keepends=True)
    index = 0
    while index < len(lines):
        if not pending:
            line, index = _join_continued_line(lines, index)
            for spec in _heredoc_specs(line):
                spec.opener += offset
                pending.append(spec)
            output.append(line)
            offset += len(line)
            continue
        line = lines[index]
        index += 1
        current = pending[0]
        candidate = line.rstrip("\r\n")
        if (candidate.lstrip("\t") if current.strip_tabs else candidate) == current.delimiter:
            finished.append(pending.pop(0))
        else:
            current.body.append(line)
        output.append(re.sub(r"[^\r\n]", " ", line))
        offset += len(line)
    return "".join(output), finished + pending


def _record_alias(config: str, aliases: dict[str, str]) -> None:
    """Record an inline ``-c alias.<name>=<value>`` git config override."""
    key, sep, value = config.partition("=")
    if sep and key.lower().startswith("alias."):
        aliases[key[6:].lower()] = value


def _git_target_and_subcommand(
    args: list[str], current_dir: _Target, env: dict[str, str],
    shell_vars: Mapping[str, str | None], scope: _Scope,
) -> tuple[_Target, str | None, list[str], dict[str, str]]:
    """Parse git's global options -> (target dir, subcommand, sub args, inline aliases)."""
    target = current_dir
    work_tree: str | None = None
    aliases: dict[str, str] = {}
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            index += 1
            break
        if not arg.startswith("-"):
            break
        # Separate-argument form (`-C dir`) vs attached form (`-Cdir`, `--work-tree=dir`, `-cK=V`).
        if arg in _GIT_GLOBAL_OPTIONS_WITH_ARG:
            option, value = arg, args[index + 1] if index + 1 < len(args) else None
            index += 2
        else:
            option, value = next(((o, arg[len(o):]) for o in ("-C", "--work-tree=", "-c")
                                  if arg.startswith(o) and len(arg) > len(o)), (None, None))
            index += 1
        if option == "-C" and value is not None:
            target = _target(value, target, shell_vars, scope)
        elif option and option.startswith("--work-tree") and value is not None:
            work_tree = value
        elif option == "-c" and value is not None:
            _record_alias(value, aliases)  # only alias.* overrides matter; others are ignored
    explicit_work_tree = work_tree or env.get("GIT_WORK_TREE")
    if explicit_work_tree:
        target = _target(explicit_work_tree, target, shell_vars, scope)
    return target, args[index].lower() if index < len(args) else None, args[index + 1 :], aliases


def _has_flag(args: list[str], long: str, letter: str, short_only: bool = False) -> bool:
    """``--long`` present, or ``letter`` inside a dash-prefixed arg (``-fdn``; ``short_only``
    additionally excludes ``--`` args from the letter scan)."""
    return any(
        arg == long or (arg.startswith("-") and letter in arg[1:]
                        and not (short_only and arg.startswith("--")))
        for arg in args)


# Subcommands whose worktree impact depends on their arguments -> predicate(args).
_CONDITIONAL_MUTATIONS: dict[str, Callable[[list[str]], bool]] = {
    "reset": lambda args: any(
        arg in _RESET_WORKTREE_MODES or _RESET_HARD_RE.fullmatch(arg) for arg in args),
    "stash": lambda args: next(
        (arg for arg in args if not arg.startswith("-")), "push") not in _STASH_SAFE_ACTIONS,
    "clean": lambda args: not _has_flag(args, "--dry-run", "n", short_only=True),
    # `restore` touches the worktree unless ONLY --staged was requested.
    "restore": lambda args: (_has_flag(args, "--worktree", "W")
                             or not _has_flag(args, "--staged", "S"))}


def _mutates_worktree(subcommand: str, args: list[str]) -> bool:
    check = _CONDITIONAL_MUTATIONS.get(subcommand, lambda _args: subcommand in _WORKTREE_MUTATIONS)
    return check(args)


def _mutates_shared_checkout(subcommand: str, args: list[str]) -> bool:
    """``_mutates_worktree`` plus `stash drop|clear` (they delete other agents' stashed work)."""
    if subcommand == "stash":
        return next((arg for arg in args if not arg.startswith("-")), "push") not in (
            _SHARED_STASH_SAFE_ACTIONS)
    return _mutates_worktree(subcommand, args)


def _inspect_git_worktree(
    args: list[str], cwd: _Target, scope: _Scope, shell_vars: Mapping[str, str | None],
) -> str | None:
    """Block `worktree remove|move` aimed at a protected root, from any directory. An unresolved
    victim passes: git refuses to remove or move a main working tree, which every root is."""
    action_index = _consume_options(args, 0)
    action = args[action_index].lower() if action_index < len(args) else None
    target_index = _consume_options(args, action_index + 1)
    if action not in _WORKTREE_TARGET_ACTIONS or target_index >= len(args):
        return None
    victim = _target(args[target_index], cwd, shell_vars, scope)
    return f"git worktree {action}" if isinstance(victim, Path) and scope.is_root(victim) else None


def _read_git_alias(executable: str, target: Path, alias: str) -> str | None:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        result = subprocess.run(
            [executable, "-C", str(target), "config", "--get", f"alias.{alias}"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1, check=False)
        return (result.stdout.strip() or None) if result.returncode == 0 else None
    return None


def _inspect_git(
    executable: str, args: list[str], current_dir: _Target, env: dict[str, str], scope: _Scope,
    depth: int, shell_vars: Mapping[str, str | None],
) -> str | None:
    target, subcommand, sub_args, inline_aliases = _git_target_and_subcommand(
        args, current_dir, env, shell_vars, scope)
    if subcommand is None:
        return None
    if subcommand == "worktree":  # names its victim as an argument: the cwd check does not apply
        return _inspect_git_worktree(sub_args, target, scope, shell_vars)
    if isinstance(target, _Unresolved):  # fail closed: the target may be a protected checkout
        if scope.mutates(subcommand, sub_args):
            return _unresolved_operation(f"git {subcommand}", target)
    elif scope.operation_at is not None and (
            operation := scope.operation_at(target, subcommand, sub_args)):
        return operation
    elif not scope.contains(target):
        return None
    elif scope.mutates(subcommand, sub_args):
        return f"git {subcommand}"
    if subcommand in _KNOWN_GIT_BUILTINS or depth >= _MAX_RECURSION:
        return None
    if subcommand in inline_aliases:
        alias = inline_aliases[subcommand]
    else:  # config aliases of an unresolved target cannot be read
        alias = None if isinstance(target, _Unresolved) else _read_git_alias(
            executable, target, subcommand)
    if not alias:
        return None
    if alias.startswith("!"):  # shell alias: scan it as a command
        return _find_mutation(alias[1:], target, scope, depth + 1, shell_vars)
    try:
        alias_args = shlex.split(alias, posix=True)
    except ValueError:
        return None
    return _inspect_git(
        executable, [*alias_args, *sub_args], target, {}, scope, depth + 1, shell_vars)


def _inspect_github_cli(
    executable: str, args: list[str], current_dir: _Target, env: dict[str, str], scope: _Scope,
    depth: int, shell_vars: Mapping[str, str | None],
) -> str | None:
    index = _consume_options(args, 0, frozenset({"-R", "--repo", "--hostname"}))
    if args[index : index + 2] != ["pr", "checkout"]:
        return None
    operation = f"{_executable_name(executable)} pr checkout"
    if isinstance(current_dir, _Unresolved):
        return _unresolved_operation(operation, current_dir)
    return operation if scope.contains(current_dir) else None


def _inspect_shell(
    executable: str, args: list[str], current_dir: _Target, env: dict[str, str], scope: _Scope,
    depth: int, shell_vars: Mapping[str, str | None],
) -> str | None:
    script = _shell_script_arg(args)
    return _find_mutation(script, current_dir, scope, depth + 1, shell_vars) if script else None


# executable name -> inspector(executable, args, current_dir, env, scope, depth, shell_vars)
_INSPECTORS: dict[str, Callable[..., str | None]] = {
    "git": _inspect_git, "gh": _inspect_github_cli, "hub": _inspect_github_cli,
    **{shell: _inspect_shell for shell in _SHELL_EXECUTABLES}}


def _find_mutation(
    command: str, cwd: _Target, scope: _Scope, depth: int = 0,
    shell_vars: Mapping[str, str | None] | None = None,
) -> str | None:
    """Name of the first command in ``command`` that would rewrite a checkout ``scope`` protects.
    ``shell_vars``: variables already set in the shell that runs ``command``."""
    if depth > _MAX_RECURSION:
        return None
    masked_command, heredocs = _mask_heredocs(command)
    starts = sorted(set(_iter_shell_command_starts(masked_command)))
    scopes = _scope_keys(masked_command, [*starts, *(heredoc.opener for heredoc in heredocs)])
    # Bodies a bare shell reads (`bash <<EOF`, `cat <<EOF | bash`) are scripts: scan them.
    for heredoc in heredocs:
        if _shell_consumes_heredoc(masked_command, starts, scopes, heredoc.opener) and (
                operation := _find_mutation("".join(heredoc.body), cwd, scope, depth + 1, shell_vars)):
            return operation
    # cwd and variables per subshell scope, inherited from the enclosing scope on first sight; a
    # `cd` or assignment applies to the NEXT command only via `&&`, `;`, newline.
    states: dict[tuple[int, ...], _ShellState] = {(): _ShellState(cwd, dict(shell_vars or {}))}
    for start in starts:
        state = _scope_state(states, scopes[start])
        state.settle(_operator_before(masked_command, start))
        env, executable, args = _command_parts(_shell_words_at(masked_command, start))
        state.assign(_shell_assignments(env, executable, args), scope)
        if executable is None:
            continue
        if (cd_target := _cd_target(executable, args, state.cwd, state.variables, scope)) is not None:
            state.pending_cd = cd_target
        elif (inspect := _INSPECTORS.get(_executable_name(executable))) and (operation := inspect(
                executable, args, state.cwd, env, scope, depth, state.variables)):
            return operation
    return None


def _scope_state(
    states: dict[tuple[int, ...], _ShellState], shell_scope: tuple[int, ...],
) -> _ShellState:
    if shell_scope not in states:
        parent = _scope_state(states, shell_scope[:-1])
        states[shell_scope] = _ShellState(parent.cwd, dict(parent.variables))
    return states[shell_scope]


def guard_active() -> bool:
    """Windows-only: NTFS locks loaded .py/.pyd files, so overwriting the live checkout can
    corrupt the running process. On POSIX open handles keep the old inode alive; the mixed-module
    hazard is limited to later lazy imports — not worth blocking every git workflow for."""
    return os.name == "nt"


def detect_self_repo_git_mutation(
    command: str, cwd: str | None, source_root: Path | None = None) -> tuple[bool, str | None]:
    """-> (blocked, message): whether a command would rewrite the live source checkout."""
    root = source_root if source_root is not None else get_running_source_root()
    if root is None or not command:
        return False, None
    root = _resolve(str(root), Path("/"))
    scope = _Scope(contains=lambda target: _is_within(target, root),
                   is_root=lambda path: path == root, mutates=_mutates_worktree)
    operation = _find_mutation(command, _resolve(cwd or "/", Path("/")), scope)
    return (True, _block_message(operation, root)) if operation is not None else (False, None)


def _enclosing_toplevel(path: Path) -> Path | None:
    """Nearest ancestor (``path`` included) holding a ``.git`` dir or file: the repo or worktree
    a git command run there acts on. Filesystem only — no git subprocess on the hot path."""
    for candidate in (path, *path.parents):
        with contextlib.suppress(OSError):
            if (candidate / ".git").exists():
                return candidate
    return None


def protected_checkout_roots(configured: object, hermes_home: Path) -> list[Path]:
    """``approvals.protected_checkouts`` -> resolved roots. Unset (None): ``[hermes_home]`` when it
    is a git checkout, else ``[]``. An explicit list (``[]`` included) is used as given."""
    if configured is None:
        return [_resolve(str(hermes_home), Path("/"))] if (hermes_home / ".git").exists() else []
    if isinstance(configured, str):
        configured = [configured]
    if not isinstance(configured, (list, tuple)):
        return []
    return [_resolve(str(item), Path("/")) for item in configured if str(item or "").strip()]


def detect_shared_checkout_git_mutation(
    command: str, cwd: str | None, protected_roots: list[Path],
    base_vars: Mapping[str, str] | None = None,
) -> tuple[bool, str | None]:
    """-> (blocked, message): whether a command would rewrite (or drop the stashes of) a shared
    checkout that holds other agents' uncommitted work. A target counts only when its nearest
    enclosing repo toplevel IS a protected root, so nested repos and worktrees stay free.

    ``$NAME`` in a target resolves from the command's own assignments, then ``base_vars`` (the
    session's exported variables), then ``os.environ``. A target that still cannot be resolved
    (unknown name, ``$(...)``, backtick) fails closed: a mutating git command there is refused."""
    if not command or not protected_roots:
        return False, None
    current_dir = _resolve(cwd or "/", Path("/"))
    for configured_root in protected_roots:
        root = _resolve(str(configured_root), Path("/"))
        scope = _Scope(contains=lambda target, root=root: _enclosing_toplevel(target) == root,
                       is_root=lambda path, root=root: path == root,
                       mutates=_mutates_shared_checkout, base_vars=base_vars, fail_closed=True)
        operation = _find_mutation(command, current_dir, scope)
        if operation is not None:
            return True, _shared_block_message(operation, root)
    return False, None


def _shared_block_message(operation: str, root: Path) -> str:
    unresolved = getattr(operation, "unresolved", None)
    if unresolved is not None:
        return (
            f"Blocked: `{operation}` runs against a directory the guard cannot resolve: "
            f"`{unresolved}` (an unknown variable, command substitution or backtick). It may be the "
            f"shared checkout {root}, where this would overwrite or discard other agents' "
            "uncommitted work. Rerun with a literal absolute path (`cd /abs/dir && git ...` or "
            "`git -C /abs/dir ...`). Read-only git (status, log, diff) is not affected.")
    return (
        f"Blocked: `{operation}` would overwrite or discard uncommitted work in the shared checkout "
        f"{root}. Other agents keep their uncommitted edits in this tree; git cannot bring them "
        "back. Read or test without touching the worktree instead: `git show <rev>:<path>` to read "
        "a file at a revision; a temporary index (`GIT_INDEX_FILE=<tmp>/idx git read-tree <rev>` "
        "then `GIT_INDEX_FILE=<tmp>/idx git apply --cached --check <diff>`) to test a patch; or "
        "`git worktree add --detach <dir> <rev>` for a full checkout elsewhere. If a human really "
        "wants this, they run it themselves outside Hermes.")


# ── Foreign-writer guard: `git add` / `git commit` of a live delegated worker's files ──────────

_ADD_LONG_WITH_ARG = frozenset({"--chmod", "--pathspec-from-file"})
_COMMIT_SHORT_WITH_ARG = frozenset("mFCct")
_COMMIT_LONG_WITH_ARG = frozenset({
    "--message", "--file", "--reuse-message", "--reedit-message", "--fixup", "--squash", "--author",
    "--date", "--template", "--cleanup", "--trailer", "--pathspec-from-file"})
_PATHSPEC_GLOB_CHARS = frozenset("*?[")


@dataclass(frozen=True)
class _ForeignState:
    """Foreign paths of one checkout by git state (absolute path strings)."""
    untracked: frozenset[str]
    modified: frozenset[str]  # tracked, changed in the worktree against the index
    staged: frozenset[str]  # changed in the index against HEAD


def _split_git_args(
    args: list[str], short_with_arg: frozenset[str], long_with_arg: frozenset[str],
) -> tuple[set[str], list[str]]:
    """-> (flags, positionals). ``-am x`` -> {-a, -m}; ``--x=v`` -> {--x}; after ``--`` every word
    is a positional (pathspec)."""
    flags: set[str] = set()
    positionals: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--":
            positionals.extend(args[index:])
            break
        if arg.startswith("--"):
            name = arg.split("=", 1)[0]
            flags.add(name)
            index += 1 if "=" not in arg and name in long_with_arg else 0
        elif arg.startswith("-") and arg != "-":
            for position, letter in enumerate(arg[1:], start=1):
                flags.add("-" + letter)
                if letter in short_with_arg:  # the rest of the word, or the next word, is its value
                    index += 1 if position == len(arg) - 1 else 0
                    break
        else:
            positionals.append(arg)
    return flags, positionals


def _foreign_state(toplevel: Path, paths: list[str]) -> _ForeignState:
    """git state of ``paths`` in ``toplevel``; raises on any git failure (the caller fails open)."""
    # This runs before the command is approved, so nothing the repo's config names may run.
    guarded = workspace_git(toplevel)
    if guarded is None:
        raise OSError("git is unusable here, or the repository's filters cannot be disabled")
    result = subprocess.run(
        [guarded[0], "--literal-pathspecs", "-C", str(toplevel), "status", "--porcelain=v1", "-z",
         "--untracked-files=all", "--", *paths],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=True, env=guarded[1])
    untracked: set[str] = set()
    modified: set[str] = set()
    staged: set[str] = set()
    entries = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4:
            continue
        x, y, path = entry[0], entry[1], str(toplevel / entry[3:])
        if x in "RC":
            index += 1  # the rename/copy source follows as its own entry
        if x == "?":
            untracked.add(path)
            continue
        if y != " ":
            modified.add(path)
        if x != " ":
            staged.add(path)
    return _ForeignState(frozenset(untracked), frozenset(modified), frozenset(staged))


def _pathspec_covers(spec: str, path: str, base: Path, toplevel: Path) -> bool:
    """Whether git pathspec ``spec`` given in ``base`` reaches ``path``. Pathspec magic other
    than ``:/`` / ``:(top)`` is not evaluated and counts as reaching it."""
    if spec.startswith(":/"):
        spec, base = spec[2:], toplevel
    elif spec.startswith(":(top)"):
        spec, base = spec[6:], toplevel
    elif spec.startswith(":"):
        return True
    spec = spec or "."
    if any(char in spec for char in _PATHSPEC_GLOB_CHARS):  # git globs: `*` crosses `/`
        return fnmatch.fnmatchcase(os.path.relpath(path, base), os.path.normpath(spec))
    covered = _resolve(spec, base)
    return _is_within(Path(path), covered)


def _add_hits(state: _ForeignState, args: list[str], target: Path, toplevel: Path) -> set[str]:
    flags, specs = _split_git_args(args, _NO_OPTIONS, _ADD_LONG_WITH_ARG)
    if flags & {"-n", "--dry-run"}:
        return set()
    update = bool(flags & {"-u", "--update"})
    candidates = state.modified if update else state.modified | state.untracked
    if "--pathspec-from-file" in flags:
        return set(candidates)
    if not specs:  # bare `git add` stages nothing; -A / -u without a pathspec take the whole tree
        return set(candidates) if update or flags & {"-A", "--all"} else set()
    return {p for p in candidates if any(_pathspec_covers(s, p, target, toplevel) for s in specs)}


def _commit_hits(state: _ForeignState, args: list[str], target: Path, toplevel: Path) -> set[str]:
    flags, specs = _split_git_args(args, _COMMIT_SHORT_WITH_ARG, _COMMIT_LONG_WITH_ARG)
    if "--dry-run" in flags:
        return set()
    if specs or "--pathspec-from-file" in flags:
        # `git commit <paths>` commits those paths only (--only); --include adds the index.
        hits = {p for p in state.modified | state.staged if "--pathspec-from-file" in flags
                or any(_pathspec_covers(s, p, target, toplevel) for s in specs)}
        return hits | (set(state.staged) if flags & {"-i", "--include"} else set())
    return set(state.staged) | (set(state.modified) if flags & {"-a", "--all"} else set())


_FOREIGN_HITS: dict[str, Callable[[_ForeignState, list[str], Path, Path], set[str]]] = {
    "add": _add_hits, "commit": _commit_hits}


def detect_foreign_writer_staging(
    command: str, cwd: str | None, lookup: Callable[[Path], dict[str, dict]],
) -> tuple[bool, str | None]:
    """-> (blocked, message): whether a `git add` / `git commit` in ``command`` would stage or
    commit a file that a still-running delegated worker (not the caller) is writing.

    ``lookup(toplevel)`` returns ``{path: {"delegation_id", "log"}}`` for that checkout
    (``agent.subagents.foreign_writes.live_foreign_writes``); it runs only for checkouts a git add/commit
    targets, once each. Only foreign paths git would actually take count: untracked or modified
    for `add` (tracked only with ``-u``), staged, or modified under ``-a`` / a pathspec, for
    `commit`. Git aliases are not expanded. git failures raise; the caller fails open.
    """
    if not command:
        return False, None
    by_toplevel: dict[Path, dict[str, dict]] = {}
    hits: dict[str, dict] = {}

    def foreign_in(toplevel: Path) -> dict[str, dict]:
        if toplevel not in by_toplevel:  # paths inside a nested repo/worktree belong to that one
            by_toplevel[toplevel] = {p: info for p, info in lookup(toplevel).items()
                                     if _enclosing_toplevel(Path(p).parent) == toplevel}
        return by_toplevel[toplevel]

    def operation_at(target: Path, subcommand: str, args: list[str]) -> str | None:
        inspect = _FOREIGN_HITS.get(subcommand)
        toplevel = _enclosing_toplevel(target) if inspect else None
        if inspect is None or toplevel is None:
            return None
        foreign = foreign_in(toplevel)
        if not foreign:
            return None
        state = _foreign_state(toplevel, sorted(foreign))
        found = inspect(state, args, target, toplevel)
        hits.update({p: foreign[p] for p in found})
        return f"git {subcommand}" if found else None

    scope = _Scope(contains=lambda _target: False, is_root=lambda _path: False,
                   mutates=lambda _sub, _args: False, operation_at=operation_at)
    operation = _find_mutation(command, _resolve(cwd or "/", Path("/")), scope)
    return (True, _foreign_block_message(operation, hits)) if operation is not None else (False, None)


def _foreign_block_message(operation: str, hits: dict[str, dict]) -> str:
    lines = "\n".join(
        f"  - {path} (worker {info.get('delegation_id')}, live log: {info.get('log')})"
        for path, info in sorted(hits.items()))
    return (
        f"Blocked: `{operation}` would stage or commit files that a still-running delegated worker "
        f"is writing:\n{lines}\n"
        "That worker has not finished, so these files may be half-done and are not yours to ship "
        "(this applies to the session that delegated it too). Wait for the worker to finish, or "
        "leave these paths out: name your own files instead of `.`, `-A` or `-a`, and unstage the "
        "worker's with `git restore --staged <path>`. The block clears by itself when the worker "
        "ends; there is no override.")


def _block_message(operation: str, root: Path) -> str:
    from hermes_constants import get_scratch_dir

    scratch = get_scratch_dir()
    return (
        f"Blocked: `{operation}` would rewrite Hermes's live source checkout "
        f"({root}) and can mix module versions in this running process. "
        f"Use a separate worktree or a shared clone on real disk, e.g. "
        f"`git clone --shared {root} {scratch}/<task>` — avoid /tmp for "  # no-tmp: ok — guidance telling the model to AVOID /tmp
        "clones that install node/python deps: /tmp is usually RAM-backed tmpfs and a few "  # no-tmp: ok — guidance telling the model to AVOID /tmp
        "dependency installs can fill it and ENOSPC other work. Delete the clone when the branch "
        "is pushed. To change this checkout, stop Hermes, run the command externally, then restart "
        "Hermes.")
