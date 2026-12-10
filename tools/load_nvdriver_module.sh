#!/bin/sh
set -eu

tool_path=$0
if [ -L "$tool_path" ]; then
    tool_path=$(readlink -f "$tool_path")
fi
tool_dir=$(dirname "$tool_path")
. "$tool_dir/dma_retention_module.sh"

if [ "$1" = --locked ]; then
    shift
else
    acquire_dma_retention_lock
fi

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

mode=$1
shift
case "$mode" in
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
            [ "$name" != sriov_reveal_armed ] || continue
            cmp -s "$parameter" "/sys/module/nvidia_rs/parameters/$name" || exit 1
        done
        ;;
    --restore-desktop)
        restore_saved_desktop_modules "$1"
        ;;
    --staged|--retention)
        module=$(dma_retention_pair_member "$tool_dir" nvidia_rs)
        retention_ko=$(dma_retention_pair_member "$tool_dir" nvidia_rs_dma_retention)
        pair_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvdriver-pair.XXXXXX")
        trap 'rm -rf "$pair_dir"' EXIT
        copy_verified_dma_retention_pair "$tool_dir" "$pair_dir" "${module##*/}" "${retention_ko##*/}"
        module=$pair_dir/${module##*/}
        retention_ko=$pair_dir/${retention_ko##*/}
        if [ "$mode" = --retention ]; then
            prepare_dma_retention load "$retention_ko"
        else
            load_core_dependencies "$module"
            activate_dma_retention_pair "$retention_ko" insmod_with_supported_nvdriver_args "$module" "$@"
        fi
        ;;
    *)
        module=$mode
        retention_ko="$(dirname "$module")/nvidia_rs_dma_retention.ko"
        activate_dma_retention_pair "$retention_ko" insmod "$module" "$@"
        ;;
esac
