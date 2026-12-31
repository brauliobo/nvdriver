#!/bin/sh
# Foundation helpers for DMA-retention module sysfs state, parameters, and policy.

nvdriver_sysfs_module_root=${NVDRIVER_SYSFS_MODULE_ROOT:-/sys/module}

activation_root() { if [ "${activation_via_sudo:-0}" = 1 ]; then sudo "$@"; else "$@"; fi; }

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
