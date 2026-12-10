#!/bin/sh

running_module_matches_build() (
    note=$(mktemp) || return 2
    trap 'rm -f "$note"' EXIT
    objcopy --only-section=.note.gnu.build-id -O binary "$2" "$note" || return 2
    [ -s "$note" ] || return 2
    cmp -s "$note" "/sys/module/$1/notes/.note.gnu.build-id"
)

dma_retention_pair_hashes() (
    cd "$1" || exit 1
    sha256sum nvidia_rs.ko nvidia_rs_dma_retention.ko
)

stage_dma_retention_pair() (
    source=$1 dest=$2
    shift 2
    hashes=$(dma_retention_pair_hashes "$source") || return 1
    "$@" install -m 0644 "$source/nvidia_rs.ko" "$source/nvidia_rs_dma_retention.ko" "$dest/" || return 1
    printf '%s\n' "$hashes" | "$@" tee "$dest/dma-retention-pair.sha256" >/dev/null
)

verify_dma_retention_pair() (
    if hashes=$(dma_retention_pair_hashes "$1") &&
        [ "$hashes" = "$(cat "$1/dma-retention-pair.sha256")" ]; then
        return 0
    fi
    echo "ABORT: nvidia_rs and nvidia_rs_dma_retention do not match the staged pair in $1; restage both modules." >&2
    return 1
)

prepare_dma_retention() (
    mode=$1 staged=$2
    shift 2
    sysfs=/sys/module/nvidia_rs_dma_retention
    [ -d "$sysfs" ] || return 0
    if running_module_matches_build nvidia_rs_dma_retention "$staged"; then
        return 0
    elif [ "$?" -ne 1 ]; then
        echo "ABORT: could not compare loaded nvidia_rs_dma_retention build ID with $staged." >&2
        return 1
    fi
    read -r refs < "$sysfs/refcnt" || return 1
    replaceable_refs=0
    if [ "$mode" = preflight ] && [ -e "$sysfs/holders/nvidia_rs" ]; then
        replaceable_refs=1
    fi
    if [ "$refs" != "$replaceable_refs" ]; then
        echo "Activation of nvidia_rs.ko and nvidia_rs_dma_retention.ko is deferred." \
            "nvidia_rs_dma_retention is pinned." >&2
        return 2
    fi
    [ "$mode" = preflight ] && return 0
    "$@" rmmod nvidia_rs_dma_retention || return 1
)
