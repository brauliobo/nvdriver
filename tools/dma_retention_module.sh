#!/bin/sh

running_module_matches_build() (
    note=$(mktemp) || return 2
    trap 'rm -f "$note"' EXIT
    objcopy --only-section=.note.gnu.build-id -O binary "$2" "$note" || return 2
    [ -s "$note" ] || return 2
    cmp -s "$note" "/sys/module/$1/notes/.note.gnu.build-id"
)

unload_mismatched_dma_retention() (
    staged=$1
    shift
    sysfs=/sys/module/nvidia_rs_dma_retention
    [ -d "$sysfs" ] || return 0
    if running_module_matches_build nvidia_rs_dma_retention "$staged"; then
        return 0
    elif [ "$?" -ne 1 ]; then
        echo "ABORT: could not compare loaded nvidia_rs_dma_retention build ID with $staged." >&2
        return 1
    fi
    read -r refs < "$sysfs/refcnt" || return 1
    if [ "$refs" != 0 ]; then
        echo "Activation of nvidia_rs.ko and nvidia_rs_dma_retention.ko is deferred." \
            "nvidia_rs_dma_retention is pinned." >&2
        return 2
    fi
    "$@" rmmod nvidia_rs_dma_retention || return 1
)
