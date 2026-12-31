#!/bin/sh
# Foundation helpers for DMA-retention sysfs state, policy, workspace, and locking.

nvdriver_sysfs_module_root=${NVDRIVER_SYSFS_MODULE_ROOT:-/sys/module}
nvdriver_proc_root=${NVDRIVER_PROC_ROOT:-/proc}
nvdriver_activation_pending=${NVDRIVER_ACTIVATION_PENDING:-/run/nvdriver-activation.pending}
nvdriver_dma_retention_lock=${NVDRIVER_DMA_RETENTION_LOCK:-/run/nvdriver-dma-retention.lock}
nvdriver_default_rollback_workspace=${NVDRIVER_DEFAULT_ROLLBACK_WORKSPACE:-/run/nvdriver-core-rollback}
nvdriver_lock_attempts=${NVDRIVER_LOCK_ATTEMPTS:-10}
nvdriver_lock_retry_delay=${NVDRIVER_LOCK_RETRY_DELAY:-1}

activation_root() { if [ "${activation_via_sudo:-0}" = 1 ]; then sudo "$@"; else "$@"; fi; }

activation_identity() { [ -n "${1:-}" ] && activation_root sh -c 'if [ -e "$1" ] || [ -L "$1" ]; then stat -c "%d:%i" -- "$1"; else printf "%s\n" -; fi' _ "$1"; }

nvdriver_companion_modules() { printf '%s\n' nvidia_rs_uvm_bridge nvidia_rs_modeset_bridge nvidia_rs_peermem nvidia_rs_modeset nvidia_rs_drm; }

desktop_boot_uses_module_payload() { [ -f "$1" ] && grep -Fxq '# nvdriver desktop boot payload v1' "$1"; }

require_loaded_module_build_id() {
    [ -r "$nvdriver_sysfs_module_root/$1/notes/.note.gnu.build-id" ] || {
        echo "ABORT: the kernel does not expose the loaded $1 build ID in sysfs." >&2; return 2
    }
}

read_module_parameter() {
    parameter_value=$(activation_root cat -- "$1" && printf '.') || return
    parameter_value=${parameter_value%.}
    parameter_value=${parameter_value%'
'}
}

save_module_parameters() (
    params_dir=$nvdriver_sysfs_module_root/$1/parameters
    [ -d "$2" ] || return 1
    entries=$(activation_root sh -c 'test -d "$1" && test -r "$1" && test -x "$1" && ls -1A -- "$1"' _ "$params_dir") || return 1
    stage=$(mktemp -d "$2/.parameter.stage.XXXXXX") || return 1
    trap 'rm -rf -- "$stage"' EXIT
    printf '%s\n' "$entries" | while IFS= read -r name; do
        [ -n "$name" ] || continue
        activation_root test -r "$params_dir/$name" && activation_root cat -- "$params_dir/$name" > "$stage/parameter.$name" || exit 1
    done || return 1
    for f in "$stage"/parameter.*; do [ -f "$f" ] || continue; mv -f -- "$f" "$2/" || return 1; done
    for f in "$2"/parameter.*; do
        [ -f "$f" ] || continue
        printf '%s\n' "$entries" | grep -Fxq -- "${f##*/parameter.}" || rm -f -- "$f" || return 1
    done
)

saved_module_parameter_names() (
    [ -d "$1" ] && [ -r "$1" ] && [ -x "$1" ] || return 1
    skip_override=${2:-}; skip_override=${skip_override%%=*}
    skip_target=${3:-}; skip_target=${skip_target%%=*}
    for parameter in "$1"/parameter.*; do
        [ -f "$parameter" ] || continue
        name=${parameter##*/parameter.}
        case "$name" in sriov_reveal_armed|"$skip_override"|"$skip_target") continue ;; esac
        printf '%s\n' "$name"
    done
)

saved_module_parameters_match() (
    activation_root test -d "$nvdriver_sysfs_module_root/$2/parameters" || return 1
    names=$(saved_module_parameter_names "$1" "${3:-}" "${4:-}") || return
    for name in $names; do
        read_module_parameter "$1/parameter.$name" || return 1
        saved_value=$parameter_value
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/$name" || return 1
        [ "$saved_value" = "$parameter_value" ] || return 1
    done
    if [ -n "${3:-}" ] && [ "${3%%=*}" != "${4:+${4%%=*}}" ]; then
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/${3%%=*}" || return
        [ "$parameter_value" = "${3#*=}" ] || return 1
    fi
    if [ -n "${4:-}" ]; then
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/${4%%=*}" || return
        [ "$parameter_value" = "${4#*=}" ] || return 1
    fi
)

with_saved_module_parameters() (
    dir=$1 override=$2 target=$3
    shift 3
    names=$(saved_module_parameter_names "$dir" "$override" "$target") || return
    for name in $names; do
        read_module_parameter "$dir/parameter.$name" || return
        [ "$parameter_value" = '(null)' ] || set -- "$@" "$name=$parameter_value"
    done
    [ -z "$override" ] || set -- "$@" "$override"
    [ -z "$target" ] || set -- "$@" "$target"
    "$@"
)

retention_has_refcount() (
    read -r refs < "$nvdriver_sysfs_module_root/nvidia_rs_dma_retention/refcnt" || return 1
    [ "$refs" = "$1" ] || return 2
)

activation_core_has_id() (
    [ -n "${1:-}" ] || return 1
    loaded_id=$(activation_root cat "$nvdriver_sysfs_module_root/nvidia_rs/parameters/activation_id" 2>/dev/null) || return
    [ "$loaded_id" = "$1" ]
)

activation_modprobe_config() {
    if ! modprobe -c; then
        echo "ABORT: nvdriver requires modprobe with configuration dump support (-c)." >&2
        return 1
    fi
}

validate_retention_policy_value() {
    if [ -n "$1" ] && { [ "${#1}" -ne 12 ] ||
        ! printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$'; }; then
        return 1
    fi
}

configured_retention_policy() (
    config=$(activation_modprobe_config) || return
    options=$(printf '%s\n' "$config" | awk '
        $1 == "options" && $2 ~ /^nvidia[-_]rs[-_]dma[-_]retention$/ {
            for (i = 3; i <= NF; i++) print $i
        }
    ') || return
    policy=
    set -f
    for option in $options "$@"; do
        case "$option" in \"*\") option=${option#\"}; option=${option%\"} ;; esac
        case "$option" in
            retained[_-]dma[_-]flr=*) value=${option#*=} ;;
            *) echo "ABORT: unsupported DMA retention option ${option%%=*}." >&2; return 1 ;;
        esac
        case "$value" in \"*\") value=${value#\"}; value=${value%\"} ;; esac
        if ! validate_retention_policy_value "$value"; then
            echo "ABORT: retained_dma_flr requires a PCI address or an empty value." >&2
            return 1
        fi
        policy="retained_dma_flr=$value"
    done
    [ -z "$policy" ] || printf '%s\n' "$policy"
)

apply_retention_policy() (
    [ "$#" -gt 0 ] || return 0
    case "$#:$1" in
        1:retained_dma_flr=*) value=${1#*=} ;;
        *) echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2; return 1 ;;
    esac
    validate_retention_policy_value "$value" || {
        echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2; return 1
    }
    parameter=$nvdriver_sysfs_module_root/nvidia_rs_dma_retention/parameters/retained_dma_flr
    read_module_parameter "$parameter" || return
    [ "$parameter_value" != "$value" ] || return 0
    printf '%s\000' "$value" | activation_root tee "$parameter" >/dev/null || return
    read_module_parameter "$parameter" || return
    [ "$parameter_value" = "$value" ]
)

activation_snapshot_root() { [ -n "${1:-}" ] && activation_root sh -c 'if [ -d "$1/current" ]; then printf "%s\n" "$1/current"; else printf "%s\n" "$1"; fi' _ "$1"; }

# shellcheck disable=SC2034
activation_new_identity() {
    _raw_activation_id=$(od -An -N16 -tx1 /dev/urandom) || return
    _new_activation_id=$(printf '%s' "$_raw_activation_id" | LC_ALL=C tr -d '[:space:]') || return
    [ "${#_new_activation_id}" -eq 32 ] && printf '%s\n' "$_new_activation_id" | LC_ALL=C grep -Eq '^[0-9a-f]{32}$' || return 1
    activation_id=$_new_activation_id
    restore_activation_id=restore-$activation_id
}

activation_pending_workspace() (
    owner=${1:-}
    raw=$(activation_root cat -- "$nvdriver_activation_pending" && printf '.') || return
    raw=${raw%.}
    profile=''; pid=''; instance=''; workspace=''
    if [ -z "$raw" ]; then
        profile=install; workspace=$nvdriver_default_rollback_workspace
    else
        record=${raw%'
'}
        case "$record" in ''|*'
'*) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;; esac
        read -r profile pid instance workspace <<RECORD
$record
RECORD
        printf '%s %s\n' "$pid" "$instance" | LC_ALL=C grep -Eq '^[0-9]+ (-|[0-9]+:[0-9]+)$' || {
            echo "ABORT: invalid nvdriver activation workspace." >&2; return 1
        }
        if [ "$pid" != "$$" ]; then
            current=$(activation_identity "$nvdriver_proc_root/$pid") || return
            if [ "$current" != - ] && [ "$current" = "$instance" ]; then
                echo "ABORT: an nvdriver activation is still running." >&2; return 1
            fi
        fi
    fi
    if [ "$profile" != "$owner" ]; then
        case "$profile" in
            install) echo "ABORT: an interrupted ./install.sh activation is pending; rerun ./install.sh to recover it first." >&2 ;;
            dev-reload) echo "ABORT: an interrupted development reload is pending; rerun tools/dev_reload.sh." >&2 ;;
            stage1) echo "ABORT: an interrupted Stage 1 reload is pending; rerun tools/reload_stage1.sh." >&2 ;;
            *) echo "ABORT: unrecognized nvdriver activation owner." >&2 ;;
        esac
        return 1
    fi
    case "$workspace" in
        /*) case "$workspace" in *[[:space:]]*) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;; esac
            printf '%s\n' "$workspace" ;;
        *) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;;
    esac
)

_release_dma_retention_lock() {
    exec 8>&-
    [ -z "${_nvdriver_lock_holder_pid:-}" ] || wait "$_nvdriver_lock_holder_pid" 2>/dev/null || :
    _nvdriver_lock_holder_pid=''
}

acquire_dma_retention_lock() {
    case "$#:${1:-}" in 0:|1:|1:--recovery) ;; *) echo "ABORT: invalid nvdriver lock arguments." >&2; return 1 ;; esac
    case "$nvdriver_lock_attempts" in ''|*[!0-9]*|0?*) echo "ABORT: invalid nvdriver lock attempts." >&2; return 1 ;; esac
    case "$nvdriver_lock_retry_delay" in ''|*[!0-9.]*|*.*.*|.*|*.) echo "ABORT: invalid nvdriver lock retry delay." >&2; return 1 ;; esac
    [ -n "$nvdriver_dma_retention_lock" ] || { echo "ABORT: invalid nvdriver lock path." >&2; return 1; }
    [ "${activation_via_sudo:-0}" != 1 ] || activation_root true || return 1
    [ -z "${_nvdriver_lock_holder_pid:-}" ] || _release_dma_retention_lock
    _lock_ipc=$(mktemp -d) || return 1
    if ! mkfifo "$_lock_ipc/hold" "$_lock_ipc/ready"; then rm -rf -- "$_lock_ipc"; return 1; fi
    command exec 8<> "$_lock_ipc/hold" || { rm -rf -- "$_lock_ipc"; return 1; }
    (
        activation_root sh -c '
            _dir=$(dirname -- "$1")
            [ -d "$_dir" ] && [ ! -L "$_dir" ] || { echo "ABORT: invalid nvdriver lock path." >&2; exit 1; }
            _meta=$(stat -c "%u %a" -- "$_dir") || exit 1
            _uid=${_meta%% *}; _mode=${_meta#* }
            case "$_uid" in 0|"$(id -u)") ;; *) echo "ABORT: invalid nvdriver lock path." >&2; exit 1 ;; esac
            case "$_mode" in *[2367]?|*[2367]) echo "ABORT: invalid nvdriver lock path." >&2; exit 1 ;; esac
            [ ! -L "$1" ] && { [ ! -e "$1" ] || [ -f "$1" ]; } || { echo "ABORT: invalid nvdriver lock path." >&2; exit 1; }
            umask 077
            command exec 8>> "$1" || exit 1
            [ -f /proc/self/fd/8 ] && chmod 0600 /proc/self/fd/8 && [ ! -L "$1" ] &&
                [ "$(stat -L -c "%d:%i" -- /proc/self/fd/8)" = "$(stat -c "%d:%i" -- "$1")" ] || {
                    echo "ABORT: invalid nvdriver lock path." >&2; exit 1
                }
            _attempts=$2
            until flock -x -n 8; do
                [ "$_attempts" -ne 0 ] || { echo "ABORT: could not acquire the nvdriver activation lock." >&2; exit 1; }
                _attempts=$((_attempts - 1))
                [ "$3" = 0 ] || sleep "$3" || exit 1
            done
            printf "locked\n"
            exec >&- 2>&-
            cat >/dev/null
        ' _ "$nvdriver_dma_retention_lock" "$nvdriver_lock_attempts" "$nvdriver_lock_retry_delay"
    ) < "$_lock_ipc/hold" > "$_lock_ipc/ready" 8>&- &
    _nvdriver_lock_holder_pid=$!
    command exec 9< "$_lock_ipc/ready"
    rm -rf -- "$_lock_ipc"
    _lock_ready=''
    IFS= read -r _lock_ready <&9 || :
    exec 9<&-
    [ "$_lock_ready" = locked ] || { _release_dma_retention_lock; return 1; }
    if [ "${1:-}" != --recovery ]; then
        _pending_id=$(activation_identity "$nvdriver_activation_pending") || { _release_dma_retention_lock; return 1; }
        [ "$_pending_id" = - ] || { activation_pending_workspace loader >/dev/null || :; _release_dma_retention_lock; return 1; }
    fi
}

with_dma_retention_lock() (
    [ "$#" -gt 0 ] || return 1
    acquire_dma_retention_lock "" || return 1
    if ( _nvdriver_lock_holder_pid=''; "$@" ) 8<&-; then _lock_rc=0; else _lock_rc=$?; fi
    _release_dma_retention_lock
    return "$_lock_rc"
)
