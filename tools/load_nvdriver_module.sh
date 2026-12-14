#!/bin/sh
set -eu

tool_path=$0
if [ -L "$tool_path" ]; then
    tool_path=$(readlink -f "$tool_path")
fi
tool_dir=$(dirname "$tool_path")
. "$tool_dir/dma_retention_module.sh"

case "$1" in
    --check-tools)
        for tool in modprobe modinfo objcopy; do
            if ! command -v "$tool" >/dev/null; then
                echo "ABORT: nvdriver requires $tool in the loader PATH." >&2
                exit 1
            fi
        done
        activation_modprobe_config >/dev/null
        exit ;;
    --check-pair)
        retention="$(dirname "$2")/nvidia_rs_dma_retention.ko"
        for image in "$2" "$retention"; do
            if [ ! -f "$image" ] || [ ! -r "$image" ]; then
                echo "ABORT: cannot read module image $image." >&2
                exit 1
            fi
        done
        for image in "$2" "$retention"; do
            vermagic=$(modinfo -F vermagic "$image")
            if [ "${vermagic%% *}" != "$3" ]; then
                echo "ABORT: $image targets kernel ${vermagic%% *}. Expected $3." >&2
                exit 1
            fi
        done
        exit 0 ;;
    --locked) shift ;;
    *) [ "${NVDRIVER_MODPROBE_LOCKED:-0}" = 1 ] || acquire_dma_retention_lock ;;
esac

mode=$1
shift
case "$mode" in
    --modprobe)
        [ "$1" = --rollback-snapshot ] || exit 2
        activation_verify_kmod_selection "$tool_dir"
        export NVDRIVER_MODPROBE_LOCKED=1 NVDRIVER_ACTIVATION_SNAPSHOT="$2"
        shift 2
        count=$#
        while [ "$count" -gt 0 ]; do
            arg=$1
            shift
            case "$arg" in
                *\"*) ;;
                *=*[[:space:]]*) arg="${arg%%=*}=\"${arg#*=}\"" ;;
            esac
            set -- "$@" "$arg"
            count=$((count - 1))
        done
        modprobe nvidia_rs "$@"
        ;;
    --verify-kmod)
        activation_verify_kmod_selection "$1"
        ;;
    --preflight-retention)
        activation_preflight_retention "$@"
        ;;
    --snapshot)
        activation_snapshot_pair "$@"
        ;;
    --recover-pair)
        activation_restore_pair "$@"
        ;;
    --check-saved-core-options)
        snap=$(activation_snapshot_root "$1")
        saved_module_parameters_match "$snap" nvidia_rs "${2:-}" "${3:-}"
        ;;
    --restore-desktop)
        restore_saved_desktop_modules "$1"
        ;;
    --replace-retention)
        activation_activate_snapshot "$@"
        ;;
    --staged|--retention)
        activation_load_staged "$tool_dir" "$mode" "$@"
        ;;
    *)
        activation_load_from_path "$mode" "$@"
        ;;
esac
