#!/bin/sh
# Foundation helpers for DMA-retention module sysfs state, policy, journal, and locking.

nvdriver_sysfs_module_root=${NVDRIVER_SYSFS_MODULE_ROOT:-/sys/module}
nvdriver_proc_root=${NVDRIVER_PROC_ROOT:-/proc}
nvdriver_activation_pending=${NVDRIVER_ACTIVATION_PENDING:-/run/nvdriver-activation.pending}
nvdriver_dma_retention_lock=${NVDRIVER_DMA_RETENTION_LOCK:-/run/nvdriver-dma-retention.lock}
nvdriver_default_rollback_workspace=${NVDRIVER_DEFAULT_ROLLBACK_WORKSPACE:-/run/nvdriver-core-rollback}
nvdriver_lock_attempts=${NVDRIVER_LOCK_ATTEMPTS:-10}
nvdriver_lock_retry_delay=${NVDRIVER_LOCK_RETRY_DELAY:-1}

activation_root() { if [ "${activation_via_sudo:-0}" = 1 ]; then sudo "$@"; else "$@"; fi; }

activation_identity() { if [ -e "$1" ] || [ -L "$1" ]; then stat -c '%d:%i' -- "$1"; else printf '%s\n' -; fi; }

nvdriver_companion_modules() { printf '%s\n' nvidia_rs_uvm_bridge nvidia_rs_modeset_bridge nvidia_rs_peermem nvidia_rs_modeset nvidia_rs_drm; }

desktop_boot_uses_module_payload() { [ -f "$1" ] && grep -Fxq '# nvdriver desktop boot payload v1' "$1"; }

require_loaded_module_build_id() {
    [ -r "$nvdriver_sysfs_module_root/$1/notes/.note.gnu.build-id" ] || {
        echo "ABORT: the kernel does not expose the loaded $1 build ID in sysfs." >&2; return 2
    }
}

read_module_parameter() {
    parameter_value=$(cat "$1" && printf '.') || return
    parameter_value=${parameter_value%.}
    parameter_value=${parameter_value%'
'}
}

save_module_parameters() (
    for parameter in "$nvdriver_sysfs_module_root/$1"/parameters/*; do
        [ -r "$parameter" ] || continue
        cp -- "$parameter" "$2/parameter.${parameter##*/}" || return 1
    done
)

saved_module_parameter_names() (
    skip_override=${2:-}
    skip_override=${skip_override%%=*}
    skip_target=${3:-}
    skip_target=${skip_target%%=*}
    for parameter in "$1"/parameter.*; do
        [ -f "$parameter" ] || continue
        name=${parameter##*/parameter.}
        case "$name" in sriov_reveal_armed|"$skip_override"|"$skip_target") continue ;; esac
        printf '%s\n' "$name"
    done
)

saved_module_parameters_match() (
    names=$(saved_module_parameter_names "$1" "${3:-}" "${4:-}") || return
    for name in $names; do
        read_module_parameter "$1/parameter.$name" || return 1
        saved_value=$parameter_value
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/$name" || return 1
        [ "$saved_value" = "$parameter_value" ] || return 1
    done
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
    if [ "$#" -ne 1 ]; then
        echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2
        return 1
    fi
    case "$1" in
        retained_dma_flr=*) value=${1#*=} ;;
        *)
            echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2
            return 1
            ;;
    esac
    if ! validate_retention_policy_value "$value"; then
        echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2
        return 1
    fi
    parameter=$nvdriver_sysfs_module_root/nvidia_rs_dma_retention/parameters/retained_dma_flr
    read_module_parameter "$parameter" || return
    [ "$parameter_value" != "$value" ] || return 0
    printf '%s\000' "$value" | tee "$parameter" >/dev/null || return
    read_module_parameter "$parameter" || return
    [ "$parameter_value" = "$value" ]
)

activation_snapshot_root() {
    if activation_root test -d "$1/current"; then
        printf '%s\n' "$1/current"
    else
        printf '%s\n' "$1"
    fi
}

activation_new_identity() {
    _raw_activation_id=$(od -An -N16 -tx1 /dev/urandom) || return
    activation_id=$(printf '%s' "$_raw_activation_id" | tr -d ' \n') || return
    [ "${#activation_id}" -eq 32 ] || return 1
    restore_activation_id=restore-$activation_id
}

activation_pending_workspace() (
    owner=$1
    record=$(activation_root cat "$nvdriver_activation_pending") || return
    profile=''
    pid=''
    instance=''
    workspace=''
    if [ -z "$record" ]; then
        profile=install
        workspace=$nvdriver_default_rollback_workspace
    else
        read -r profile pid instance workspace <<RECORD
$record
RECORD
        if [ -n "$pid" ] && [ "$pid" != "$$" ]; then
            current=$(activation_identity "$nvdriver_proc_root/$pid") || return
            if [ "$current" != - ] && [ "$current" = "$instance" ]; then
                echo "ABORT: an nvdriver activation is still running." >&2
                return 1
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
        /*) printf '%s\n' "$workspace" ;;
        *) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;;
    esac
)

# shellcheck disable=SC2034
activation_configure_journal() {
    restore_dir=$1
    activation_owner=${2:-install}
    activation_pending=$nvdriver_activation_pending
    binding_snapshot=$restore_dir/pci-bindings
    alias_snapshot=$restore_dir/device-aliases
    installation_snapshot=$restore_dir/module-installation
    dependency_restore_pending=$restore_dir/depmod-pending
    disk_rollback_done=$restore_dir/disk-rollback-done
    restored_core_snapshot=$restore_dir/restored-core-instance
    legacy_restore_pending=$restore_dir/legacy-restore-pending
    configuration_snapshot=$restore_dir/configuration
    stock_modules_snapshot=$restore_dir/stock-modules
    journal_version=v3
    journal_kind=activation
}

activation_validate_journal() {
    case "$stage_dir" in
        /*) case "$stage_dir" in *[[:space:]]*) return 1 ;; esac ;;
        *) return 1 ;;
    esac
    if [ "$journal_kind" = disk ]; then
        [ -z "$previous_core_instance" ] &&
            printf '%s %s\n' "$staged_identity" "$previous_identity" |
            LC_ALL=C grep -Eq '^[0-9]+:[0-9]+ (-|[0-9]+:[0-9]+)$'
        return
    fi
    [ "$journal_kind" = activation ] &&
        printf '%s %s %s\n' "$staged_identity" "$previous_identity" "$previous_core_instance" |
        LC_ALL=C grep -Eq '^[0-9]+:[0-9]+ (-|[0-9]+:[0-9]+) (-|[0-9]+:[0-9]+)$' &&
        [ "${#activation_id}" -eq 32 ] && [ "$restore_activation_id" = "restore-$activation_id" ] &&
        printf '%s\n' "$activation_id" | LC_ALL=C grep -Eq '^[0-9a-f]{32}$'
}

activation_write_journal() (
    previous_core_instance=''
    activation_id=''
    restore_activation_id=''
    if [ -n "${1:-}" ]; then
        read -r previous_core_instance activation_id restore_activation_id <<RECORD
$1
RECORD
    fi
    if ! activation_validate_journal; then
        echo "ABORT: invalid nvdriver activation journal." >&2
        return 1
    fi
    journal_file=$installation_snapshot.$$
    if ! printf '%s\n' "v3 $journal_kind $stage_dir $staged_identity $previous_identity${1:+ $1}" |
        activation_root tee "$journal_file" >/dev/null ||
        ! activation_root mv -f -- "$journal_file" "$installation_snapshot"; then
        activation_root rm -f -- "$journal_file" >/dev/null 2>&1 || :
        return 1
    fi
    activation_root rm -f "$dependency_restore_pending" "$disk_rollback_done" \
        "$restored_core_snapshot" "$legacy_restore_pending" || return
    pending_file=$activation_pending.$$
    if [ "$activation_owner" = install ] && [ "$restore_dir" = "$nvdriver_default_rollback_workspace" ]; then
        : | activation_root tee "$pending_file" >/dev/null || return
    else
        process=$(activation_identity "$nvdriver_proc_root/$$") || return
        printf '%s %s %s %s\n' "$activation_owner" "$$" "$process" "$restore_dir" |
            activation_root tee "$pending_file" >/dev/null || return
    fi
    activation_root mv -f -- "$pending_file" "$activation_pending"
)

activation_read_journal() {
    _activation_journal=$(activation_root cat "$installation_snapshot") || return
    case "$_activation_journal" in *'
'*) echo "ABORT: unrecognized nvdriver activation journal." >&2; return 1 ;; esac
    journal_kind=activation
    stage_dir=''
    staged_identity=''
    previous_identity=''
    previous_core_instance=''
    activation_id=''
    restore_activation_id=''
    case "$_activation_journal" in
        v3\ *)
            read -r journal_version journal_kind stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$_activation_journal
RECORD
            ;;
        v2\ *)
            read -r journal_version stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$_activation_journal
RECORD
            ;;
        /*)
            journal_version=v1
            read -r stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$_activation_journal
RECORD
            restore_activation_id=${restore_activation_id:-restore-$activation_id}
            ;;
        *) journal_version=unknown ;;
    esac
    if [ "$journal_version" = unknown ] || ! activation_validate_journal; then
        echo "ABORT: unrecognized nvdriver activation journal." >&2
        return 1
    fi
}

acquire_dma_retention_lock() {
    _lock_attempts=$nvdriver_lock_attempts
    case "$_lock_attempts" in ''|*[!0-9]*) echo "ABORT: invalid nvdriver lock attempts." >&2; return 1 ;; esac
    _lock_path=$nvdriver_dma_retention_lock
    (umask 077; : >> "$_lock_path") && chmod 0600 "$_lock_path" || return 1
    exec 8< "$_lock_path"
    until flock -x -n 8; do
        if [ "$_lock_attempts" -eq 0 ]; then
            echo "ABORT: could not acquire the nvdriver activation lock." >&2
            exec 8<&-
            return 1
        fi
        _lock_attempts=$((_lock_attempts - 1))
        [ "$nvdriver_lock_retry_delay" = 0 ] || sleep "$nvdriver_lock_retry_delay"
    done
    if [ "${1:-}" != --recovery ] && [ -e "$nvdriver_activation_pending" ]; then
        activation_pending_workspace loader >/dev/null || :
        exec 8<&-
        return 1
    fi
}

with_dma_retention_lock() (
    acquire_dma_retention_lock || return 1
    rc=0
    "$@" 8<&- || rc=$?
    return "$rc"
)
