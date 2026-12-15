#!/usr/bin/env bash
# Bind-mount nvidia_rs device nodes onto standard /dev/nvidia* paths so
# unmodified CUDA/NVML userspace tools (nvidia-smi, btop, llama.cpp, PyTorch)
# work system-wide without a per-process mount namespace.
#
# Refuses to run while stock nvidia.ko is loaded (safe for Dual-GPU hosts).
set -euo pipefail

usage() {
    echo "Usage: $0 [--bind|--unbind]"
    echo "       $0 --bind|--unbind --only [ALIAS...]"
    echo "       $0 --list-bound | -h | --help"
    echo "Default: --bind. --only binds caps only when control or UVM is selected."
    echo "ALIAS: nvidiactl, nvidia-uvm, nvidia-modeset or nvidiaN."
}

alias_source() {
    case "$1" in
        nvidiactl) echo /dev/nvidia-rs-rmapi-ctl ;;
        nvidia-uvm) echo /dev/nvidia-rs-uvm ;;
        nvidia-modeset) echo /dev/nvidia-rs-modeset ;;
        nvidia*)
            [[ "${1#nvidia}" =~ ^(0|[1-9][0-9]*)$ ]] || return 1
            printf '/dev/nvidia-rs-rmapi-gpu%s\n' "${1#nvidia}" ;;
        *) return 1 ;;
    esac
}

MODE="${1---bind}"
case "$MODE" in
    --bind|--unbind) [ "$#" -eq 0 ] || shift ;;
    --list-bound) [ "$#" -eq 1 ] || { usage >&2; exit 2; }; shift ;;
    -h|--help)
        [ "$#" -eq 1 ] || { usage >&2; exit 2; }
        usage
        exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
SELECTIVE=0
declare -A SELECTED=()
declare -A GPU_BINDINGS=()
if [ "$#" -ne 0 ]; then
    [ "$1" = --only ] || { usage >&2; exit 2; }
    SELECTIVE=1
    shift
    while [ "$#" -gt 0 ]; do
        alias=$1
        if [ "$alias" = --gpu-binding ]; then
            [ "$MODE" = --bind ] && [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            shift
            read -r bdf pci_id minor node_id origin extra <<< "$1"
            [[ $bdf =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ &&
               $pci_id =~ ^[0-9]+:[0-9]+$ && $minor =~ ^(0|[1-9][0-9]*)$ &&
               $node_id =~ ^[0-9]+:[0-9]+$ && ( $origin = pci || $origin = legacy ) &&
               -z $extra ]] || { usage >&2; exit 2; }
            GPU_BINDINGS["$minor"]=$1
            alias=nvidia$minor
        fi
        alias_source "$alias" >/dev/null &&
            [ -z "${SELECTED[$alias]:-}" ] || { usage >&2; exit 2; }
        SELECTED["$alias"]=1
        shift
    done
fi
selected() {
    [ "$SELECTIVE" -eq 0 ] || [ -n "${SELECTED[$1]:-}" ]
}
ALIAS_FAILED=0
record_alias_failure() {
    [ "$SELECTIVE" -eq 1 ] || exit 1
    ALIAS_FAILED=1
}

verify_gpu_binding() {
    local minor=$1 bdf pci_id node_id origin node bound
    [ -n "$minor" ] && [ -n "${GPU_BINDINGS[$minor]:-}" ] || return 0
    read -r bdf pci_id minor node_id origin <<< "${GPU_BINDINGS[$minor]}"
    node=/sys/class/misc/nvidia-rs-rmapi-gpu$minor
    bound=/sys/bus/pci/drivers/nvidia_rs/$bdf
    if [ "$(stat -Lc '%d:%i' -- "$bound" 2>/dev/null)" = "$pci_id" ] &&
       [ "$(stat -Lc '%d:%i' -- "$node" 2>/dev/null)" = "$node_id" ] &&
       { { [ "$origin" = pci ] && [ "$node/device" -ef "$bound" ]; } ||
         { [ "$origin" = legacy ] && [ ! -L "$node/device" ]; }; }; then
        return 0
    fi
    echo "ABORT: the verified GPU binding for $bdf changed before its alias could be restored." >&2
    return 1
}

verify_or_mount_gpu_node() {
    local src=$1 gpu=$2 dst=${3:-} device
    device=$(cat "/sys/class/misc/nvidia-rs-rmapi-gpu$gpu/dev") || return 1
    python3 - "$src" "$device" "$dst" <<'PYTHON'
import os
import stat
import subprocess
import sys

src, device, dst = sys.argv[1:]
fd = os.open(src, os.O_PATH | os.O_NOFOLLOW)
try:
    source = os.fstat(fd)
    if not stat.S_ISCHR(source.st_mode) or f"{os.major(source.st_rdev)}:{os.minor(source.st_rdev)}" != device:
        sys.exit(f"ABORT: {src} no longer matches the verified GPU node")
    if dst:
        sys.exit(subprocess.run(
            ["mount", "--no-canonicalize", "--bind", f"/proc/self/fd/{fd}", dst],
            pass_fds=(fd,),
        ).returncode)
finally:
    os.close(fd)
PYTHON
}

verify_gpu_device() {
    local target=$1 gpu=${2:-}
    [ -n "$gpu" ] && [ -n "${GPU_BINDINGS[$gpu]:-}" ] || return 0
    verify_or_mount_gpu_node "$target" "$gpu"
}

mount_alias_source() {
    local src=$1 dst=$2 gpu=${3:-}
    if [ -z "$gpu" ] || [ -z "${GPU_BINDINGS[$gpu]:-}" ]; then
        mount --bind "$src" "$dst"
        return
    fi
    verify_or_mount_gpu_node "$src" "$gpu" "$dst"
}

# A raw rmmod without --unbind lets udev delete our node but leaves the bind mount on the alias. mountinfo then
# shows the alias mount's root as "/<node>//deleted" on the filesystem mounted at /dev. Only that exact source
# (this alias's own nvidia-rs node, deleted) counts as stale; any other mount stays unrelated. More than one
# record at the alias means an overmount: the visible one cannot be told from a hidden one, so none is stale.
stale_alias_mount() {
    awk -v dst="$1" -v dir="${1%/*}" -v root="/${2##*/}//deleted" '
        $5 == dir { dev = $3 }
        $5 == dst { mnt = $3 " " $4; n++ }
        END { exit !(n == 1 && dev != "" && mnt == dev " " root) }' /proc/self/mountinfo 2>/dev/null
}

bind_one() {
    local src="$1"
    local dst="$2"
    local gpu=${3:-}
    verify_gpu_binding "$gpu" || return 1
    [ -c "$src" ] || return "$SELECTIVE"
    local mount_status=0
    if [ -e "$dst" ] || [ -L "$dst" ]; then
        inspect_owned_mount "$dst" "$src" || mount_status=$?
        case "$mount_status" in
            0) verify_gpu_binding "$gpu" && verify_gpu_device "$dst" "$gpu" && verify_gpu_binding "$gpu"; return $? ;;
            2)
                local src_dev dst_dev
                src_dev=$(stat -Lc '%t:%T' "$src") || return 1
                dst_dev=$(stat -Lc '%t:%T' "$dst" 2>/dev/null || true)
                # A mount with the source's device number still opens the live device, stale or not: keep it rather
                # than unmount it and risk leaving the alias offline if the new bind fails.
                if [ "$dst_dev" = "$src_dev" ]; then
                    verify_gpu_binding "$gpu" && verify_gpu_device "$dst" "$gpu" && verify_gpu_binding "$gpu"
                    return $?
                fi
                umount "$dst" || return 1
                ;;
            32) ;;
            *) return 1 ;;
        esac
    fi
    if [ -L "$dst" ]; then
        # Always replace symlinks with real bind mounts: nvidia-ctk cdi generate skips symlinks (#158).
        rm -f "$dst" || return 1
    fi
    local created_stub=0
    if [ ! -e "$dst" ]; then
        touch "$dst" || return 1
        created_stub=1
    fi
    if ! verify_gpu_binding "$gpu" || ! mount_alias_source "$src" "$dst" "$gpu"; then
        if [ "$created_stub" -eq 1 ]; then
            rm -f "$dst"
        fi
        return 1
    fi
    if [ -n "$gpu" ] && [ -n "${GPU_BINDINGS[$gpu]:-}" ] &&
       { ! verify_gpu_binding "$gpu" || [ ! "$dst" -ef "$src" ]; }; then
        umount "$dst" || return 1
        if [ "$created_stub" -eq 1 ]; then rm -f "$dst" || return 1; fi
        return 1
    fi
}

# Stock nvidia.ko is loaded. nvidia_rs presents /sys/module/nvidia as a symlink to itself whenever it owns
# the major-195 nodes (standard or compat_chardev_major registration), so a symlink is not stock.
stock_nvidia_loaded() {
    [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]
}

# Stock nvidia-modeset.ko is loaded (not nvidia_rs_modeset's /sys/module/nvidia_modeset compat symlink).
stock_nvidia_modeset_loaded() {
    [ -d /sys/module/nvidia_modeset ] && [ ! /sys/module/nvidia_modeset -ef /sys/module/nvidia_rs_modeset ]
}

inspect_owned_mount() {
    local dst=$1 src=$2 rc
    if mountpoint --nofollow -q -- "$dst" 2>/dev/null; then
        if [ -L "$dst" ] || [ -L "$src" ] || [ ! -c "$src" ] || [ ! "$dst" -ef "$src" ]; then
            if stale_alias_mount "$dst" "$src"; then
                return 2
            fi
            echo "refusing unrelated mount at $dst" >&2
            return 1
        fi
        return 0
    else
        rc=$?
        if [ "$rc" -ne 32 ]; then
            echo "cannot inspect $dst (mountpoint exit $rc)" >&2
            return 1
        fi
        return 32
    fi
}

unbind_one() {
    local dst=$1 src rc
    if [ "$SELECTIVE" -eq 1 ]; then
        src=$(alias_source "${dst##*/}") || return 1
        rc=0
        inspect_owned_mount "$dst" "$src" || rc=$?
        case "$rc" in
            0|2) umount "$dst" || return 1 ;;
            32) ;;
            *) return 1 ;;
        esac
    elif mountpoint -q "$dst" 2>/dev/null; then
        umount "$dst" || return 1
    fi
    # Clean up empty regular-file stub created by bind_one even if already unmounted
    # (never delete real char device nodes, symlinks, or non-empty files).
    if [ ! -L "$dst" ] && [ -f "$dst" ] && [ ! -s "$dst" ]; then
        rm -f "$dst" || return 1
    fi
}

case "$MODE" in
    --list-bound)
        for dst in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset /dev/nvidia[0-9]*; do
            alias=${dst##*/}
            src=$(alias_source "$alias") || continue
            [ -e "$dst" ] || [ -L "$dst" ] || continue
            rc=0
            inspect_owned_mount "$dst" "$src" || rc=$?
            case "$rc" in
                0|2) printf '%s\n' "$alias" ;;
                32) ;;
                *) exit 1 ;;
            esac
        done
        exit 0 ;;
    --bind)
        # A bind-mount made inside a container/unshare mount namespace is invisible to the host: nvidia-smi
        # still enumerates, but cuInit then fails with NO_DEVICE (#367). Refuse unless explicitly overridden.
        # PID 1 of a container with its own PID namespace shares the container's mount namespace, so the
        # namespace comparison alone misses that case; the container markers cover it.
        if [ "${NV_RS_BIND_ALLOW_NONHOST_NS:-0}" != 1 ] \
            && { [ -e /.dockerenv ] || [ -e /run/.containerenv ] \
                || { [ -e /proc/1/ns/mnt ] && [ -e /proc/self/ns/mnt ] \
                    && [ ! /proc/1/ns/mnt -ef /proc/self/ns/mnt ]; }; }; then
            echo "ABORT: not in the host mount namespace (container marker present or mount namespace differs from PID 1); bind mounts would not reach host processes. Run on the host, or set NV_RS_BIND_ALLOW_NONHOST_NS=1 to bind for this namespace only." >&2
            exit 1
        fi
        if stock_nvidia_loaded \
            || { [ -d /sys/module/nvidia_uvm ] && [ ! /sys/module/nvidia_uvm -ef /sys/module/nvidia_rs ]; } \
            || { [ "$SELECTIVE" -eq 0 ] && [ -d /sys/module/nvidia_drm ]; }; then
            echo "ABORT: stock NVIDIA kernel module (nvidia/nvidia_uvm/nvidia_drm) is loaded; refusing to overwrite /dev/nvidia*." >&2
            exit 1
        fi
        if [ "$SELECTIVE" -eq 1 ]; then
            for alias in "${!SELECTED[@]}"; do
                src=$(alias_source "$alias")
                if [ ! -c "$src" ] || { [ "$alias" = nvidia-modeset ] && stock_nvidia_modeset_loaded; }; then
                    echo "cannot restore selected alias $alias from $src" >&2
                    ALIAS_FAILED=1
                    unset "SELECTED[$alias]"
                fi
            done
        fi
        if [ "$SELECTIVE" -eq 0 ] && [ ! -c /dev/nvidia-rs-rmapi-ctl ]; then
            echo "ABORT: /dev/nvidia-rs-rmapi-ctl not found (is nvidia_rs loaded?)." >&2
            exit 1
        fi
        # When nvidia_rs registered major 195 directly (stock nvidia.ko unloaded),
        # /dev/nvidiactl (195:255) and /dev/nvidia0 (195:0) already route to nvidia_rs;
        # do not shadow them with misc (major 10) nodes because libnvidia-ml checks major==195.
        if selected nvidiactl && grep -qE '^\s*195\s+(nvidia-ctl|nvidiactl)$' /proc/devices 2>/dev/null; then
            if [ -L /dev/nvidiactl ] || [ ! -c /dev/nvidiactl ] || [ "$(stat -Lc '%t:%T' /dev/nvidiactl 2>/dev/null || true)" != "c3:ff" ]; then
                if mountpoint -q /dev/nvidiactl 2>/dev/null; then
                    umount /dev/nvidiactl
                fi
                rm -f /dev/nvidiactl
                mknod -m 666 /dev/nvidiactl c 195 255
            fi
        elif selected nvidiactl; then
            bind_one /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl || record_alias_failure
        fi
        # Enumerate requested GPU sources even if one disappears after preflight.
        gpu_sources=(/dev/nvidia-rs-rmapi-gpu[0-9]*)
        if [ "$SELECTIVE" -eq 1 ]; then
            gpu_sources=()
            for alias in "${!SELECTED[@]}"; do
                case "$alias" in nvidia[0-9]*) gpu_sources+=("$(alias_source "$alias")") ;; esac
            done
        fi
        if grep -qE '^\s*195\s+(nvidia-ctl|nvidiactl)$' /proc/devices 2>/dev/null &&
           grep -qE '^\s*195\s+(nvidia-gpu|nvidia)$' /proc/devices 2>/dev/null; then
            for src in "${gpu_sources[@]}"; do
                if [ ! -c "$src" ]; then
                    [ "$SELECTIVE" -eq 0 ] || record_alias_failure
                    continue
                fi
                idx="${src#/dev/nvidia-rs-rmapi-gpu}"
                selected "nvidia${idx}" || continue
                hex_idx=$(printf '%x' "$idx")
                dst="/dev/nvidia${idx}"
                if ! verify_gpu_binding "$idx"; then
                    record_alias_failure
                    continue
                fi
                created_node=0
                if [ -L "$dst" ] || [ ! -c "$dst" ] || [ "$(stat -Lc '%t:%T' "$dst" 2>/dev/null || true)" != "c3:${hex_idx}" ]; then
                    if mountpoint --nofollow -q -- "$dst" 2>/dev/null; then
                        rc=0
                        inspect_owned_mount "$dst" "$src" || rc=$?
                        case "$rc" in
                            0|2) umount "$dst" || { record_alias_failure; continue; } ;;
                            *) record_alias_failure; continue ;;
                        esac
                    fi
                    rm -f "$dst"
                    mknod -m 666 "$dst" c 195 "$idx"
                    created_node=1
                fi
                if ! verify_gpu_binding "$idx"; then
                    [ "$created_node" -eq 0 ] || rm -f "$dst"
                    record_alias_failure
                fi
            done
        else
            for src in "${gpu_sources[@]}"; do
                if [ ! -c "$src" ]; then
                    [ "$SELECTIVE" -eq 0 ] || record_alias_failure
                    continue
                fi
                idx="${src#/dev/nvidia-rs-rmapi-gpu}"
                selected "nvidia${idx}" || continue
                bind_one "$src" "/dev/nvidia${idx}" "$idx" || record_alias_failure
            done
        fi
        if selected nvidia-uvm; then
            bind_one /dev/nvidia-rs-uvm /dev/nvidia-uvm || record_alias_failure
        fi
        if selected nvidia-modeset; then
            if [ -c /dev/nvidia-rs-modeset ] && ! stock_nvidia_modeset_loaded; then
                bind_one /dev/nvidia-rs-modeset /dev/nvidia-modeset || record_alias_failure
            elif [ "$SELECTIVE" -eq 1 ]; then
                record_alias_failure
            fi
        fi
        caps_major=$(awk '/^Character devices:/{c=1;next} /^Block devices:/{c=0} c && $2 == "nvidia-caps" { print $1; exit }' /proc/devices 2>/dev/null || true)
        if [ -n "$caps_major" ] && { selected nvidiactl || selected nvidia-uvm; }; then
            mkdir -p -m 755 /dev/nvidia-caps
            for minor in 1 2 4323; do
                cap_node="/dev/nvidia-caps/nvidia-cap${minor}"
                # Match stock os.c (OS_RUGO for mig/monitor, OS_RUSR for mig/config and
                # fabric-imex-mgmt) and kernel-open/nvidia/rmapi_node.c nv_rs_proc_cap_show.
                if [ "$minor" -eq 2 ]; then
                    cap_mode=444
                else
                    cap_mode=400
                fi
                if [ -L "$cap_node" ] || { [ -e "$cap_node" ] && [ ! -c "$cap_node" ]; }; then
                    rm -f "$cap_node"
                fi
                if [ -c "$cap_node" ]; then
                    cur_dev=$(stat -Lc '%t:%T' "$cap_node" 2>/dev/null || true)
                    want_dev=$(printf '%x:%x' "$caps_major" "$minor")
                    if [ "$cur_dev" != "$want_dev" ]; then
                        rm -f "$cap_node"
                    fi
                fi
                if [ ! -c "$cap_node" ]; then
                    mknod -m "$cap_mode" "$cap_node" c "$caps_major" "$minor"
                fi
                chmod "$cap_mode" "$cap_node"
            done
        fi
        ;;
    --unbind)
        for dst in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset /dev/nvidia[0-9]*; do
            # A shell glob also matches suffixes such as nvidia0-backup.
            case "${dst##*/}" in
                nvidiactl|nvidia-uvm|nvidia-modeset|nvidia0) ;;
                nvidia[1-9]*)
                    case "${dst##*/nvidia}" in *[!0-9]*) continue ;; esac
                    ;;
                *) continue ;;
            esac
            [ -e "$dst" ] || continue
            selected "${dst##*/}" || continue
            # Do not remove further aliases or caps after a teardown failure.
            unbind_one "$dst" || exit 1
        done
        if ! stock_nvidia_loaded && [ -d /dev/nvidia-caps ]; then
            for cap_node in /dev/nvidia-caps/nvidia-cap1 /dev/nvidia-caps/nvidia-cap2 /dev/nvidia-caps/nvidia-cap4323; do
                [ -c "$cap_node" ] && rm -f "$cap_node"
            done
            rmdir /dev/nvidia-caps 2>/dev/null || true
        fi
        ;;
esac
exit "$ALIAS_FAILED"
