#!/bin/bash
# autoenv.sh - composable per-directory shell setup for any repository.
#
# Entering a repository (its root or any subdirectory) sources every
# environment*.sh / environment*.env file found in the repository root, then
# activates the repository virtualenv (auto-detected at .venv or venv).
# Leaving the repository restores every variable to its previous value (or
# unsets it) and deactivates the virtualenv.
#
# The same script can be copied into any number of repositories: all copies
# share one directory-change hook and registry, so switching directly between
# repositories leaves the old environment and enters the new one cleanly.
#
# Usage:
#   source ./autoenv.sh --install     # add this repo's hook to ~/.bashrc and activate now
#   source ./autoenv.sh --uninstall   # remove this repo's hook and deactivate now
#   ./autoenv.sh --install           # edit ~/.bashrc only (then source it)
#   ./autoenv.sh --uninstall         # edit ~/.bashrc only
#   source ./autoenv.sh --status     # show install/active state and detection
#
# The hook wraps `cd` (pushd/popd are not covered). An existing non-autoenv
# `cd` shell function is preserved and restored on uninstall.

# 1 when sourced (can change the current shell), 0 when executed.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    _autoenv_self_sourced=1
else
    _autoenv_self_sourced=0
fi

_autoenv_self_file="${BASH_SOURCE[0]}"
_autoenv_self_root="$(builtin cd -P -- "$(dirname "$_autoenv_self_file")" >/dev/null 2>&1 && pwd -P)"
if [[ -z "$_autoenv_self_root" ]]; then
    echo "autoenv: cannot determine repository root" >&2
    unset _autoenv_self_file _autoenv_self_root _autoenv_self_sourced
    if [[ $_autoenv_self_sourced -eq 1 ]]; then return 1; else exit 1; fi
fi

# ---------------------------------------------------------------------------
# Shared runtime: defined once, used by every autoenv.sh copy in the shell.
# ---------------------------------------------------------------------------

if ! declare -F _autoenv_global_refresh >/dev/null 2>&1; then
    declare -a _AUTOENV_ROOTS=()
    declare -A _AUTOENV_ACTIVE=()
    declare -A _AUTOENV_SAVED_SET=()
    declare -A _AUTOENV_SAVED_VALUE=()
    declare -A _AUTOENV_VENV=()
    _AUTOENV_VENV_OWNER=""
    _AUTOENV_BASHRC="$HOME/.bashrc"
    _AUTOENV_PREV_CD_SAVED=0
    _AUTOENV_REFRESHING=0

    _autoenv_env_files() {
        local root="$1" f
        local -a files=()
        for f in "$root"/environment*.sh "$root"/environment*.env; do
            [[ -f "$f" ]] && files+=("$f")
        done
        if ((${#files[@]})); then
            printf '%s\n' "${files[@]}" | LC_ALL=C sort
        fi
    }

    _autoenv_env_names() {
        local root="$1" f
        local -a files=()
        while IFS= read -r f; do
            [[ -n "$f" ]] && files+=("$f")
        done < <(_autoenv_env_files "$root")
        if ((${#files[@]})); then
            sed -nE 's/^[[:space:]]*(export[[:space:]]+|declare[[:space:]]+-x[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' "${files[@]}" \
                | awk 'NF && !seen[$0]++'
        fi
    }

    _autoenv_detect_venv() {
        local root="$1" cand
        for cand in "$root/.venv" "$root/venv"; do
            if [[ -f "$cand/bin/activate" ]]; then
                printf '%s\n' "$cand/bin/activate"
                return 0
            fi
        done
        return 1
    }

    _autoenv_register() {
        local root="$1" i known=0 venv=""
        for i in "${!_AUTOENV_ROOTS[@]}"; do
            if [[ "${_AUTOENV_ROOTS[$i]}" == "$root" ]]; then
                known=1
                break
            fi
        done
        if [[ $known -eq 0 ]]; then
            _AUTOENV_ROOTS+=("$root")
        fi
        venv="$(_autoenv_detect_venv "$root" 2>/dev/null || true)"
        _AUTOENV_VENV["$root"]="$venv"
        [[ -n "${_AUTOENV_ACTIVE[$root]:-}" ]] || _AUTOENV_ACTIVE["$root"]=0
    }

    _autoenv_contains() {
        local root="$1" path="$2"
        [[ "$path" == "$root" || "$path" == "$root"/* ]]
    }

    _autoenv_save_and_source_env() {
        local root="$1" name key f
        while IFS= read -r name; do
            [[ -z "$name" ]] && continue
            key="$root"$'\x1f'"$name"
            if [[ -v $name ]]; then
                _AUTOENV_SAVED_SET["$key"]=1
                _AUTOENV_SAVED_VALUE["$key"]="${!name}"
            else
                _AUTOENV_SAVED_SET["$key"]=0
            fi
        done < <(_autoenv_env_names "$root")

        local -a files=()
        while IFS= read -r f; do
            [[ -n "$f" ]] && files+=("$f")
        done < <(_autoenv_env_files "$root")
        for f in "${files[@]}"; do
            local had_a=0
            [[ $- == *a* ]] && had_a=1
            set -a
            # shellcheck disable=SC1090
            if ! source "$f"; then
                echo "autoenv: warning: failed to source $f" >&2
            fi
            ((had_a)) || set +a
        done
    }

    _autoenv_enter_root() {
        local root="$1"
        [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]] && return 0
        _autoenv_save_and_source_env "$root"
        _AUTOENV_ACTIVE["$root"]=1
    }

    _autoenv_leave_root() {
        local root="$1" name key
        [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]] || return 0
        while IFS= read -r name; do
            [[ -z "$name" ]] && continue
            key="$root"$'\x1f'"$name"
            if [[ "${_AUTOENV_SAVED_SET[$key]:-0}" == 1 ]]; then
                export "$name=${_AUTOENV_SAVED_VALUE[$key]}"
            else
                unset "$name"
            fi
            unset "_AUTOENV_SAVED_SET[$key]" "_AUTOENV_SAVED_VALUE[$key]"
        done < <(_autoenv_env_names "$root")
        _AUTOENV_ACTIVE["$root"]=0
    }

    _autoenv_deactivate_owner() {
        if [[ -n "${_AUTOENV_VENV_OWNER:-}" ]]; then
            if declare -F deactivate >/dev/null 2>&1; then
                deactivate
            elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
                # Inherited VIRTUAL_ENV without the activate script's
                # deactivate function: do the minimal teardown ourselves.
                local vbin="${VIRTUAL_ENV%/}/bin" newpath="" p
                local IFS=:
                for p in $PATH; do
                    [[ "$p" == "$vbin" ]] && continue
                    newpath="${newpath:+$newpath:}$p"
                done
                export PATH="$newpath"
                unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
            fi
            _AUTOENV_VENV_OWNER=""
        fi
    }

    _autoenv_reconcile_venv() {
        # If VIRTUAL_ENV vanished (e.g. the user ran deactivate), forget owner.
        if [[ -n "${_AUTOENV_VENV_OWNER:-}" && -z "${VIRTUAL_ENV:-}" ]]; then
            _AUTOENV_VENV_OWNER=""
        fi
        local desired="" best=-1 root venv
        for root in "${_AUTOENV_ROOTS[@]}"; do
            [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]] || continue
            venv="$(_autoenv_detect_venv "$root" 2>/dev/null || true)"
            _AUTOENV_VENV["$root"]="$venv"
            [[ -n "$venv" ]] || continue
            if (( ${#root} > best )); then
                best=${#root}
                desired="$root"
            fi
        done
        # Adopt a venv already active for an active autoenv repo (e.g.
        # inherited into a child shell) so leaving/switching still manages it.
        if [[ -z "${_AUTOENV_VENV_OWNER:-}" && -n "${VIRTUAL_ENV:-}" ]]; then
            local active_venv="${VIRTUAL_ENV%/}" canon_active r v_venv
            canon_active="$(builtin cd -P -- "$active_venv" 2>/dev/null && pwd -P)" \
                || canon_active="$active_venv"
            for r in "${_AUTOENV_ROOTS[@]}"; do
                [[ "${_AUTOENV_ACTIVE[$r]:-0}" == 1 ]] || continue
                v_venv="${_AUTOENV_VENV[$r]:-}"
                [[ -n "$v_venv" ]] || continue
                if [[ "$canon_active" == "${v_venv%/bin/activate}" ]]; then
                    _AUTOENV_VENV_OWNER="$r"
                    break
                fi
            done
        fi
        [[ "${_AUTOENV_VENV_OWNER:-}" == "$desired" ]] && return 0
        if [[ -n "${_AUTOENV_VENV_OWNER:-}" ]]; then
            _autoenv_deactivate_owner
        fi
        if [[ -n "$desired" && -z "${VIRTUAL_ENV:-}" ]]; then
            # shellcheck disable=SC1090
            if source "${_AUTOENV_VENV[$desired]}"; then
                _AUTOENV_VENV_OWNER="$desired"
            fi
        fi
    }

    _autoenv_global_refresh() {
        local cur root sorted
        # Re-entrancy guard: activate scripts or env files might call `cd`
        # (directly or via command substitutions); never recurse.
        [[ "${_AUTOENV_REFRESHING:-0}" == 1 ]] && return 0
        _AUTOENV_REFRESHING=1
        cur="$(pwd -P)" || { _AUTOENV_REFRESHING=0; return 0; }
        local -a to_leave=() to_enter=()
        for root in "${_AUTOENV_ROOTS[@]}"; do
            if _autoenv_contains "$root" "$cur"; then
                [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]] || to_enter+=("$root")
            else
                [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]] && to_leave+=("$root")
            fi
        done
        if ((${#to_leave[@]})); then
            sorted="$(for r in "${to_leave[@]}"; do printf '%08d\t%s\n' "${#r}" "$r"; done \
                | sort -r | cut -f2-)"
            while IFS= read -r root; do
                [[ -n "$root" ]] && _autoenv_leave_root "$root"
            done <<< "$sorted"
        fi
        # If the venv's repo was left, deactivate before sourcing another
        # repo's environment files or arming another venv.
        if [[ -n "${_AUTOENV_VENV_OWNER:-}" && "${_AUTOENV_ACTIVE[$_AUTOENV_VENV_OWNER]:-0}" != 1 ]]; then
            _autoenv_deactivate_owner
        fi
        if ((${#to_enter[@]})); then
            sorted="$(for r in "${to_enter[@]}"; do printf '%08d\t%s\n' "${#r}" "$r"; done \
                | sort -n | cut -f2-)"
            while IFS= read -r root; do
                [[ -n "$root" ]] && _autoenv_enter_root "$root"
            done <<< "$sorted"
        fi
        _autoenv_reconcile_venv
        _AUTOENV_REFRESHING=0
    }

    _autoenv_cd() {
        if declare -F _autoenv_prev_cd >/dev/null 2>&1; then
            _autoenv_prev_cd "$@" || return
        else
            builtin cd "$@" || return
        fi
        _autoenv_global_refresh
    }

    _autoenv_enable_hook() {
        if declare -F cd >/dev/null 2>&1 && ! declare -f cd | grep -q '_autoenv_cd'; then
            eval "$(declare -f cd | sed '1s/^cd/_autoenv_prev_cd/')"
            _AUTOENV_PREV_CD_SAVED=1
        fi
        if ! declare -F cd >/dev/null 2>&1 || ! declare -f cd | grep -q '_autoenv_cd'; then
            cd() { _autoenv_cd "$@"; }
        fi
        _autoenv_global_refresh
    }

    _autoenv_unregister() {
        local root="$1" i k
        if [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]]; then
            _autoenv_leave_root "$root"
        fi
        if [[ "${_AUTOENV_VENV_OWNER:-}" == "$root" ]]; then
            _autoenv_deactivate_owner
        fi
        local -a kept=()
        for i in "${!_AUTOENV_ROOTS[@]}"; do
            [[ "${_AUTOENV_ROOTS[$i]}" != "$root" ]] && kept+=("${_AUTOENV_ROOTS[$i]}")
        done
        _AUTOENV_ROOTS=("${kept[@]}")
        unset "_AUTOENV_ACTIVE[$root]" "_AUTOENV_VENV[$root]"
        for k in "${!_AUTOENV_SAVED_SET[@]}"; do
            [[ "$k" == "$root"$'\x1f'* ]] && \
                unset "_AUTOENV_SAVED_SET[$k]" "_AUTOENV_SAVED_VALUE[$k]"
        done
        if ((${#_AUTOENV_ROOTS[@]})); then
            _autoenv_global_refresh
        elif declare -F cd >/dev/null 2>&1 && declare -f cd | grep -q '_autoenv_cd'; then
            if [[ "${_AUTOENV_PREV_CD_SAVED:-0}" == 1 ]] && declare -F _autoenv_prev_cd >/dev/null 2>&1; then
                eval "$(declare -f _autoenv_prev_cd | sed '1s/^_autoenv_prev_cd/cd/')"
                unset -f _autoenv_prev_cd
                _AUTOENV_PREV_CD_SAVED=0
            else
                unset -f cd
            fi
        fi
    }

    # -----------------------------------------------------------------------
    # ~/.bashrc block (one block per repository root)
    # -----------------------------------------------------------------------

    _autoenv_remove_block() {
        local file="$1" root="$2" tmp rc
        [[ -f "$file" ]] || return 0
        tmp="$(mktemp)" || return 1
        awk -v root="$root" '
            function flush_block() {
                if (inblock && !skip) {
                    for (i = 1; i <= n; i++) print block[i]
                }
                n = 0; inblock = 0; skip = 0
            }
            /^# >>> autoenv: .* >>>$/ {
                flush_block()
                inblock = 1; skip = 0
                n = 1; block[n] = $0
                if ($0 == "# >>> autoenv: " root " >>>") skip = 1
                next
            }
            /^# <<< autoenv: .* <<<$/ {
                if (inblock) {
                    n++; block[n] = $0
                    for (i = 1; i <= n; i++) {
                        # also matches legacy blocks whose header was a repo
                        # basename rather than its canonical root path
                        if (index(block[i], "\"" root "/autoenv.sh\"") > 0) skip = 1
                    }
                    flush_block()
                } else {
                    print
                }
                next
            }
            {
                if (inblock) { n++; block[n] = $0 } else { print }
            }
            END { if (inblock) flush_block() }
        ' "$file" > "$tmp"
        rc=$?
        if [[ $rc -eq 0 ]]; then
            cat "$tmp" > "$file" || rc=$?
        fi
        rm -f "$tmp"
        return $rc
    }

    _autoenv_install_block() {
        local root="$1"
        touch "$_AUTOENV_BASHRC" || return 1
        _autoenv_remove_block "$_AUTOENV_BASHRC" "$root" || return 1
        {
            printf '\n# >>> autoenv: %s >>>\n' "$root"
            printf 'if [ -f "%s/autoenv.sh" ]; then\n' "$root"
            printf '    source "%s/autoenv.sh" --hook\n' "$root"
            printf 'fi\n'
            printf '# <<< autoenv: %s <<<\n' "$root"
        } >> "$_AUTOENV_BASHRC"
    }

    _autoenv_is_installed() {
        local root="$1"
        [[ -f "$_AUTOENV_BASHRC" ]] && \
            grep -qxF "# >>> autoenv: $root >>>" "$_AUTOENV_BASHRC" 2>/dev/null
    }

    _autoenv_main() {
        local root="$1" action="${2:-}" sourced="${3:-0}"
        case "$action" in
            --install)
                if ! _autoenv_install_block "$root"; then
                    echo "autoenv: could not update $_AUTOENV_BASHRC" >&2
                    return 1
                fi
                echo "autoenv: hook installed for $root in $_AUTOENV_BASHRC"
                if [[ "$sourced" == 1 ]]; then
                    _autoenv_enable_hook
                    echo "autoenv: active in this shell"
                else
                    echo "autoenv: activate it in this shell with: source \"$root/autoenv.sh\" --install"
                fi
                ;;
            --uninstall)
                if ! _autoenv_remove_block "$_AUTOENV_BASHRC" "$root"; then
                    echo "autoenv: could not update $_AUTOENV_BASHRC" >&2
                    return 1
                fi
                echo "autoenv: hook removed for $root from $_AUTOENV_BASHRC"
                if [[ "$sourced" == 1 ]]; then
                    _autoenv_unregister "$root"
                    echo "autoenv: deactivated in this shell"
                else
                    echo "autoenv: deactivate it in this shell with: source \"$root/autoenv.sh\" --uninstall"
                fi
                ;;
            --status)
                local installed active venv files
                if _autoenv_is_installed "$root"; then
                    installed="installed (hook in $_AUTOENV_BASHRC)"
                else
                    installed="not installed"
                fi
                if [[ "${_AUTOENV_ACTIVE[$root]:-0}" == 1 ]]; then
                    active="active in this shell"
                else
                    active="not active in this shell"
                fi
                venv="$(_autoenv_detect_venv "$root" 2>/dev/null || true)"
                files="$(_autoenv_env_files "$root" | tr '\n' ' ')"
                echo "autoenv: $root"
                echo "autoenv: $installed"
                echo "autoenv: $active"
                echo "autoenv: venv ${venv:-none detected (.venv or venv)}"
                echo "autoenv: env files ${files:-none}"
                ;;
            --hook)
                _autoenv_enable_hook
                ;;
            ""|--help|-h)
                if [[ "$sourced" == 1 ]]; then
                    _autoenv_enable_hook
                else
                    cat <<EOF
Usage:
  source ./autoenv.sh --install     add this repo's hook to ~/.bashrc and activate it now
  source ./autoenv.sh --uninstall   remove this repo's hook and deactivate it now
  ./autoenv.sh --install           edit ~/.bashrc only (then source it)
  ./autoenv.sh --uninstall         edit ~/.bashrc only
  source ./autoenv.sh --status     show install/active state and detection
EOF
                fi
                ;;
            *)
                cat <<EOF
Usage:
  source ./autoenv.sh --install     add this repo's hook to ~/.bashrc and activate it now
  source ./autoenv.sh --uninstall   remove this repo's hook and deactivate it now
  ./autoenv.sh --install           edit ~/.bashrc only (then source it)
  ./autoenv.sh --uninstall         edit ~/.bashrc only
  source ./autoenv.sh --status     show install/active state and detection
EOF
                return 1
                ;;
        esac
    }
fi

# Register this repository and run the requested command.
_autoenv_register "$_autoenv_self_root"
_autoenv_main "$_autoenv_self_root" "${1:-}" "$_autoenv_self_sourced"
_autoenv_rc=$?
unset _autoenv_self_file _autoenv_self_root _autoenv_self_sourced
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return "$_autoenv_rc"
else
    exit "$_autoenv_rc"
fi
