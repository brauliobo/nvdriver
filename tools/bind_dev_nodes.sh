#!/bin/bash
# Bind-mount nvidia_rs device nodes onto standard /dev/nvidia* paths so
# unmodified CUDA/NVML userspace tools (nvidia-smi, btop, llama.cpp, PyTorch)
# work system-wide without a per-process mount namespace.
#
# Refuses to run while stock nvidia.ko is loaded (safe for Dual-GPU hosts).
set -euo pipefail

MODE="${1:---bind}"

bind_one() {
    local src="$1"
    local dst="$2"
    [ -c "$src" ] || return 0
    local src_dev
    src_dev=$(stat -Lc '%t:%T' "$src")
    if mountpoint -q "$dst" 2>/dev/null; then
        local dst_dev
        dst_dev=$(stat -Lc '%t:%T' "$dst" 2>/dev/null || true)
        if [ "$dst_dev" = "$src_dev" ]; then
            return 0
        fi
        umount "$dst"
    fi
    if [ ! -e "$dst" ]; then
        touch "$dst"
    fi
    mount --bind "$src" "$dst"
}

unbind_one() {
    local dst="$1"
    if mountpoint -q "$dst" 2>/dev/null; then
        umount "$dst"
    fi
}

case "$MODE" in
    --bind)
        if [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; then
            echo "ABORT: stock nvidia.ko is loaded; refusing to overwrite /dev/nvidia*." >&2
            exit 1
        fi
        if [ ! -c /dev/nvidia-rs-rmapi-ctl ]; then
            echo "ABORT: /dev/nvidia-rs-rmapi-ctl not found (is nvidia_rs loaded?)." >&2
            exit 1
        fi
        # When nvidia_rs registered major 195 directly (stock nvidia.ko unloaded),
        # /dev/nvidiactl (195:255) and /dev/nvidia0 (195:0) already route to nvidia_rs;
        # do not shadow them with misc (major 10) nodes because libnvidia-ml checks major==195.
        if grep -qE '^\s*195\s+nvidiactl$' /proc/devices 2>/dev/null; then
            if [ ! -c /dev/nvidiactl ] || [ "$(stat -Lc '%t:%T' /dev/nvidiactl 2>/dev/null || true)" != "c3:ff" ]; then
                rm -f /dev/nvidiactl
                mknod -m 666 /dev/nvidiactl c 195 255
            fi
            for src in /dev/nvidia-rs-rmapi-gpu[0-9]*; do
                [ -c "$src" ] || continue
                idx="${src#/dev/nvidia-rs-rmapi-gpu}"
                hex_idx=$(printf '%x' "$idx")
                dst="/dev/nvidia${idx}"
                if [ ! -c "$dst" ] || [ "$(stat -Lc '%t:%T' "$dst" 2>/dev/null || true)" != "c3:${hex_idx}" ]; then
                    rm -f "$dst"
                    mknod -m 666 "$dst" c 195 "$idx"
                fi
            done
        else
            bind_one /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
            for src in /dev/nvidia-rs-rmapi-gpu[0-9]*; do
                [ -c "$src" ] || continue
                idx="${src#/dev/nvidia-rs-rmapi-gpu}"
                bind_one "$src" "/dev/nvidia${idx}"
            done
        fi
        cap_major=$(awk '$2 == "nvidia-caps" { print $1; exit }' /proc/devices 2>/dev/null || true)
        if [ -n "$cap_major" ]; then
            mkdir -p /dev/nvidia-caps
            hex_cap=$(printf '%x' "$cap_major")
            for cap_minor in 1 2; do
                cap_path="/dev/nvidia-caps/nvidia-cap${cap_minor}"
                if [ ! -c "$cap_path" ] || [ "$(stat -Lc '%t:%T' "$cap_path" 2>/dev/null || true)" != "${hex_cap}:${cap_minor}" ]; then
                    rm -f "$cap_path"
                    mknod -m 444 "$cap_path" c "$cap_major" "$cap_minor"
                fi
            done
        fi
        bind_one /dev/nvidia-rs-uvm /dev/nvidia-uvm
        if [ -c /dev/nvidia-rs-modeset ] && [ ! -d /sys/module/nvidia_modeset ]; then
            bind_one /dev/nvidia-rs-modeset /dev/nvidia-modeset
        fi
        ;;
    --unbind)
        for dst in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset /dev/nvidia[0-9]*; do
            [ -e "$dst" ] || continue
            unbind_one "$dst"
        done
        ;;
    *)
        echo "Usage: $0 [--bind|--unbind]" >&2
        exit 2
        ;;
esac
