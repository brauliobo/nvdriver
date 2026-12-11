#!/bin/sh
set -eu

tool_path=$0
if [ -L "$tool_path" ]; then
    tool_path=$(readlink -f "$tool_path")
fi
tool_dir=$(dirname "$tool_path")
. "$tool_dir/dma_retention_module.sh"

load_core_dependencies() (
    dependencies=$(modinfo -F depends "$1") || return 1
    IFS=,
    set -f
    for dependency in $dependencies; do
        case "$dependency" in
            nvidia_rs_dma_retention|nvidia-rs-dma-retention) ;;
            *) modprobe "$dependency" || return 1 ;;
        esac
    done
)

case "$1" in
    --check-pair)
        retention="$(dirname "$2")/nvidia_rs_dma_retention.ko"
        for image in "$2" "$retention"; do
            if [ ! -f "$image" ] || [ ! -r "$image" ]; then
                echo "ABORT: cannot read module image $image." >&2
                exit 1
            fi
        done
        modinfo "$2" >/dev/null
        modinfo "$retention" >/dev/null
        exit 0 ;;
    --locked) shift ;;
    *) [ "${NVDRIVER_MODPROBE_LOCKED:-0}" = 1 ] || acquire_dma_retention_lock ;;
esac

mode=$1
shift
case "$mode" in
    --modprobe)
        export NVDRIVER_MODPROBE_LOCKED=1
        modprobe nvidia_rs "$@"
        ;;
    --save-core)
        dir=$1 pair_dir=$2 retention_candidate=$3
        shift 3
        save_dma_retention_core "$dir" "$pair_dir" core "$retention_candidate" "$@"
        ;;
    --save-pair)
        dir=$1 pair_dir=$2
        shift 2
        save_dma_retention_core "$dir" "$pair_dir" pair "" "$@"
        ;;
    --save-retention)
        save_dma_retention_only "$@"
        ;;
    --restore-retention)
        restore_saved_retention "$1" 1 "${2:-}"
        ;;
    --restore-core|--restore-pair)
        restore_pair=0
        [ "$mode" != --restore-pair ] || restore_pair=1
        if restore_dma_retention_core "$1" "${2:-}" "$restore_pair"; then
            echo "ABORT: activation refused; previous nvidia_rs core restored." >&2
        else
            echo "ABORT: nvidia_rs core is unloaded; the previous module pair could not be restored." >&2
            exit 1
        fi
        ;;
    --check-saved-retention)
        restore_saved_retention "$1" 0
        ;;
    --check-saved-core-options)
        for parameter in "$1"/parameter.*; do
            [ -f "$parameter" ] || continue
            name=${parameter##*/parameter.}
            case "$name" in sriov_reveal_armed|"${2:-}") continue ;; esac
            cmp -s "$parameter" "/sys/module/nvidia_rs/parameters/$name" || exit 1
        done
        ;;
    --restore-desktop)
        restore_saved_desktop_modules "$1"
        ;;
    --replace-retention)
        snapshot=$1 module=$2
        shift 2
        verify_retention_rollback_snapshot "$snapshot"
        retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
        activate_dma_retention_pair "$retention_ko" insmod "$module" "$@"
        ;;
    --staged|--retention)
        retention_mode=preserve
        activate=activate_dma_retention_pair_preserving
        if [ "${1:-}" = --rollback-snapshot ]; then
            verify_retention_rollback_snapshot "$2"
            shift 2
            retention_mode=load
            activate=activate_dma_retention_pair
        fi
        module=$(dma_retention_pair_member "$tool_dir" nvidia_rs)
        retention_ko=$(dma_retention_pair_member "$tool_dir" nvidia_rs_dma_retention)
        pair_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvdriver-pair.XXXXXX")
        trap 'rm -rf "$pair_dir"' EXIT
        copy_verified_dma_retention_pair "$tool_dir" "$pair_dir" "${module##*/}" "${retention_ko##*/}"
        module=$pair_dir/${module##*/}
        retention_ko=$pair_dir/${retention_ko##*/}
        if [ "$mode" = --retention ]; then
            prepare_dma_retention "$retention_mode" "$retention_ko"
        else
            load_core_dependencies "$module"
            "$activate" "$retention_ko" insmod_with_supported_nvdriver_args "$module" "$@"
        fi
        ;;
    *)
        module=$mode
        retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
        activate_dma_retention_pair_preserving "$retention_ko" insmod "$module" "$@"
        ;;
esac
