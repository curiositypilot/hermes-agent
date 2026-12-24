# Sourced, never executed: how a POSIX shell gets the Hermes dev environment.
# `activate` (interactive, reversible) and `scripts/run-in-hermes-env` (a child
# process, one-way) both build on it; neither owns any of it.
#
#   hermes_sync REPO [FLAG]         bring the install up to date (setup-hermes.sh)
#   hermes_compose_env REPO DIALECT print the composed environment, `sh` or `fish`
#   hermes_apply_env SCRIPT         evaluate a composed `sh` script into this shell
#   hermes_activation_current REPO  is the inherited environment still REPO's?
#   hermes_ensure_env REPO          sync, compose and apply unless it is current
#   hermes_own_store REPO           the installed checkout drops a foreign HERMES_RUNTIME_DIR
#   hermes_private_store REPO       any other checkout on other pins gets its own tool store
#
# pm records, beside the installed-state file named by __HERMES_ACTIVATED, one
# stamp per dependency input carrying the exact mtime that input had when the
# install was last verified against it (pm.environments.record_activation_inputs).
# Any input whose mtime DIFFERS from its stamp (newer or older, since a branch
# switch can move it either way) means the inherited environment may not match
# its inputs. `-nt`/`-ot` are bash builtins, so the check costs no process
# spawn, and every successful sync re-records, so one re-sync settles it.
# Missing stamps or inputs, a dangling sentinel or a literal "1" all read as
# stale, and so does an install that did not build the test environment:
# every environment this library composes includes it.

# hermes_own_store REPO: unset HERMES_RUNTIME_DIR in this shell when REPO is the
# account's installed checkout and the variable names some other store. Install
# state is keyed by checkout, not by store, so a private store (a scratch dir for
# a tree on other pins) would become the interpreter behind the live install's
# test environment and die with that dir (t_eb02cb50). install-stamp.json marks
# the installed checkout, as in scripts/_tool_store.sh; worktrees, `git archive`
# trees, a custom HERMES_HOME and an install that has no store at the default
# place (Docker, a permanent override) keep the override.
hermes_own_store() {
    local own="$HOME/.hermes/tools"
    [ -n "${HERMES_RUNTIME_DIR:-}" ] && [ -f "$1/install-stamp.json" ] && [ -f "$own/facts.json" ] || return 0
    case "${HERMES_HOME:-}" in "" | "$HOME/.hermes" | "$HOME/.hermes/"*) ;; *) return 0 ;; esac
    [ ! "$HERMES_RUNTIME_DIR" -ef "$own" ] || return 0
    echo "▶ $1 is the installed checkout: ignoring HERMES_RUNTIME_DIR=$HERMES_RUNTIME_DIR, using $own" >&2
    unset HERMES_RUNTIME_DIR
}

# hermes_private_store REPO: a checkout that is not the installed one and whose
# pins the account's tool store lacks provisions into a private store, so it
# never re-points the live install (scripts/_tool_store.sh, t_7a4da632). Exports
# HERMES_RUNTIME_DIR, so setup, the composed environment and the command agree.
# The subshell keeps the chooser's helpers out of an activated user shell.
hermes_private_store() {
    local store
    [ ! -e "$1/install-stamp.json" ] && [ -f "$1/scripts/_tool_store.sh" ] || return 0
    store="$(
        REPO_ROOT="$1"
        . "$1/scripts/_tool_store.sh"
        _use_private_tool_store || exit 1
        printf '%s' "${HERMES_RUNTIME_DIR:-}"
    )" || return 1
    if [ -n "$store" ]; then export HERMES_RUNTIME_DIR="$store"; else unset HERMES_RUNTIME_DIR; fi
}

# hermes_sync REPO [--test-environment[=EXTRAS]]: run setup in a child, so a
# failure cannot exit or half-change the caller's shell and setup never
# republishes launchers or shell config. Progress goes to stderr.
hermes_sync() {
    local repo="$1" test_environment="${2:---test-environment}"
    (
        unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
        hermes_own_store "$repo"
        hermes_private_store "$repo" || exit 1
        bash "$repo/setup-hermes.sh" --runtime-only "$test_environment"
    ) >&2
}

# hermes_bootstrap_python REPO: print the interpreter that can run pm before
# any dependency is importable. It only emits the environment; it installs nothing.
hermes_bootstrap_python() {
    local repo="$1" store candidate
    for candidate in "$repo/.venv/bin/python" "$repo/.venv/Scripts/python.exe" \
                     "$repo/venv/bin/python" "$repo/venv/Scripts/python.exe"; do
        [ -x "$candidate" ] && { printf '%s\n' "$candidate"; return 0; }
    done
    for store in "${HERMES_RUNTIME_DIR:-}" "$repo/../tools" "${HERMES_HOME:-$HOME/.hermes}/tools"; do
        [ -n "$store" ] || continue
        for candidate in "$store"/python-*/bin/python3 "$store"/python-*/python.exe \
                         "$store"/python-*/bin/python "$store"/python-*/bin/python.exe; do
            [ -x "$candidate" ] && { printf '%s\n' "$candidate"; return 0; }
        done
    done
    return 1
}

# hermes_compose_env REPO DIALECT: print the environment of the installed state
# as a script for a shell of DIALECT (`sh` or `fish`).
hermes_compose_env() {
    local repo="$1" dialect="$2" python script
    hermes_own_store "$repo" 2>/dev/null
    hermes_private_store "$repo" 2>/dev/null || return 1
    python="$(hermes_bootstrap_python "$repo")" || {
        echo "no bootstrap Python found; run setup-hermes.sh" >&2
        return 1
    }
    # -P: `python -m` puts the cwd ahead of PYTHONPATH, so from a linked worktree
    # the worktree's own pm would key a different install (t_5177c277).
    script="$(PYTHONHOME= PYTHONPATH="$repo" "$python" -P -m pm.environments --format "$dialect")" &&
        [ -n "$script" ] || {
        echo "could not read pm env (run ./setup-hermes.sh first)" >&2
        return 1
    }
    printf '%s\n' "$script"
}

# hermes_apply_env SCRIPT: evaluate a script from `hermes_compose_env REPO sh`.
hermes_apply_env() {
    # Resolved before the eval replaces PATH.
    local cygpath name
    cygpath="$(command -v cygpath 2>/dev/null || :)"
    eval "$1"
    # The MSYS/Cygwin runtime hands a native Windows Python these variables in
    # Windows form (`C:\a;C:\b`) and converts them back only for its own
    # children. Exported verbatim, bash splits PATH on ':' and finds no commands.
    if [ -n "$cygpath" ]; then
        PATH="$("$cygpath" -u -p "$PATH")"
        for name in HOME TMPDIR TMP TEMP; do
            if [ -n "${!name-}" ]; then
                printf -v "$name" '%s' "$("$cygpath" -u "${!name}")"
            fi
        done
    fi
}

# hermes_activation_current REPO: status 0 when the inherited environment
# matches REPO's current inputs.
hermes_activation_current() {
    local repo="$1" sentinel stamps stamp input stamped=0
    [ -n "${__HERMES_ACTIVATED:-}" ] && [ -e "${__HERMES_ACTIVATED}" ] || return 1
    # The stamps cannot tell that the store behind the test interpreter was
    # deleted; -x follows the venv's symlink, so a dangling one re-syncs (t_eb02cb50).
    [ -x "${__HERMES_TEST_PYTHON:-}" ] || return 1
    # activate.ps1 records a Windows path; Git Bash accepts it with slashes.
    sentinel="${__HERMES_ACTIVATED//\\//}"
    stamps="${sentinel%/*}/inputs"
    [ -f "$stamps/.project-root" ] && [ -f "$stamps/.test-environment" ] || return 1
    local owner="$repo" recorded
    recorded="$(< "$stamps/.project-root")"
    if command -v cygpath >/dev/null 2>&1; then
        owner="$(cygpath -am "$repo")" || return 1
        recorded="${recorded//\\//}"
        [ "${owner,,}" = "${recorded,,}" ] || return 1
    else
        [ "$(cd "$owner" && pwd -P)" = "$recorded" ] || return 1
    fi
    for stamp in "$stamps"/* "$stamps"/*/*; do
        [ -f "$stamp" ] || continue
        stamped=1
        input="$repo/${stamp#"$stamps"/}"
        if [ ! -e "$input" ] || [ "$input" -nt "$stamp" ] || [ "$input" -ot "$stamp" ]; then
            return 1
        fi
    done
    [ "$stamped" = 1 ]
}

# hermes_ensure_env REPO: leave this shell with REPO's environment, doing
# nothing when the inherited one is current.
hermes_ensure_env() {
    local repo="$1" script
    hermes_own_store "$repo"
    hermes_activation_current "$repo" && return 0
    hermes_private_store "$repo" || return 1
    hermes_sync "$repo" || {
        echo "setup failed" >&2
        return 1
    }
    script="$(hermes_compose_env "$repo" sh)" || return 1
    hermes_apply_env "$script"
}
