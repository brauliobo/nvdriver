#!/bin/sh

running_module_matches_build() (
    work=$(mktemp -d) || return 2
    trap 'rm -rf "$work"' EXIT
    module=$2
    case "$module" in
        *.ko.gz)  compressor=gzip ;;
        *.ko.xz)  compressor=xz ;;
        *.ko.zst) compressor=zstd ;;
        *)        compressor= ;;
    esac
    if [ -n "$compressor" ]; then
        "$compressor" -dc -- "$module" > "$work/module.ko" || return 2
        module=$work/module.ko
    fi
    objcopy --only-section=.note.gnu.build-id -O binary "$module" "$work/note" || return 2
    [ -s "$work/note" ] || return 2
    cmp -s "$work/note" "/sys/module/$1/notes/.note.gnu.build-id"
)

dma_retention_pair_member() (
    dir=$1 name=$2
    module=$(find -H "$dir" -maxdepth 1 \
        \( -name "$name.ko" -o -name "$name.ko.gz" -o -name "$name.ko.xz" -o -name "$name.ko.zst" \) -print) ||
        return 1
    if [ ! -f "$module" ]; then
        echo "Expected one installed $name module in $dir." >&2
        return 1
    fi
    printf '%s\n' "$module"
)

dma_retention_pair_hashes() (
    cd "$1" || exit 1
    sha256sum "${2:-nvidia_rs.ko}" "${3:-nvidia_rs_dma_retention.ko}"
)

record_dma_retention_install() (
    entry_dir=$1
    shift
    "$@" install -D -m 0644 /dev/null "$entry_dir/dma-retention-install.paired"
)

with_supported_nvdriver_args() (
    module=$1
    shift
    parameters=$(modinfo -p "$module") || exit 1
    if ! printf '%s\n' "$parameters" | grep -q '^uvm_sysfs_compat:'; then
        for arg do
            shift
            case "$arg" in
                uvm_sysfs_compat=*) ;;
                *) set -- "$@" "$arg" ;;
            esac
        done
    fi
    "$@"
)

stage_dma_retention_pair() (
    source=$1 dest=$2
    shift 2
    hashes=$(dma_retention_pair_hashes "$source") || return 1
    record_dma_retention_install "$dest" "$@" || return 1
    "$@" install -m 0644 "$source/nvidia_rs.ko" "$source/nvidia_rs_dma_retention.ko" "$dest/" || return 1
    installed_hashes=$(dma_retention_pair_hashes "$dest") || return 1
    if [ "$hashes" != "$installed_hashes" ]; then
        echo "ABORT: installed modules in $dest differ from the source pair in $source." >&2
        return 1
    fi
    printf '%s\n' "$hashes" | "$@" tee "$dest/dma-retention-pair.sha256" >/dev/null
)

verify_dma_retention_pair() (
    if hashes=$(dma_retention_pair_hashes "$@") &&
        [ "$hashes" = "$(cat "$1/dma-retention-pair.sha256")" ]; then
        return 0
    fi
    echo "ABORT: nvidia_rs and nvidia_rs_dma_retention do not match the staged pair in $1; restage both modules." >&2
    return 1
)

copy_verified_dma_retention_pair() (
    source=$1 dest=$2
    module=${3:-nvidia_rs.ko} retention=${4:-nvidia_rs_dma_retention.ko}
    cp -- "$source/$module" "$source/$retention" "$source/dma-retention-pair.sha256" "$dest/" || return 1
    verify_dma_retention_pair "$dest" "$module" "$retention"
)

prepare_dma_retention() (
    mode=$1 staged=$2
    sysfs=/sys/module/nvidia_rs_dma_retention
    if [ -d "$sysfs" ]; then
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
        rmmod nvidia_rs_dma_retention || return 1
    fi
    if [ "$mode" = load ]; then
        insmod "$staged"
    fi
)

with_dma_retention_lock() (
    flock -x 9 || return 1
    "$@"
) 9>>/run/nvdriver-dma-retention.lock

load_dma_retention_pair() {
    with_dma_retention_lock activate_dma_retention_pair "$@"
}

activate_dma_retention_pair() (
    retention=$1
    shift
    prepare_dma_retention load "$retention" || return "$?"
    "$@"
)
