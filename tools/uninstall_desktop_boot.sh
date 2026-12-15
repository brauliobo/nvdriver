#!/usr/bin/env bash
# Cleanly removes all nvidia_rs normal-boot desktop integration installed by install_desktop_boot.sh.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
DEST_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
# shellcheck source=tools/dma_retention_module.sh
. "${REPO_ROOT}/tools/dma_retention_module.sh"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
acquire_dma_retention_lock || exit 1
INIT_SYSTEM="$(nv_rs_init_system)"
nv_rs_grub_select || exit 1

# The entries go from the menu first, while their hook still loads nvidia_rs: an entry left published without its hook
# would blacklist the stock modules and load nothing. If regenerating fails, nothing else is removed.
rm -f /etc/grub.d/42_nvidia_rs
rm -f /etc/default/grub.d/42-nvidia-rs-saved.cfg
if ! nv_rs_grub_update; then
    echo "error: regenerating the GRUB menu failed; the boot hook and modules stay so its entries still work." \
        "Run this again once the menu regenerates" >&2
    exit 1
fi

if [ "${INIT_SYSTEM}" = systemd ]; then
    systemctl disable nvidia-rs-boot.service 2>/dev/null || true
fi
rm -f /etc/systemd/system/nvidia-rs-boot.service
rm -f "${NV_RS_RUNIT_HOOK}"
rm -f /usr/local/sbin/nvidia-rs-boot.sh{,.previous}
rm -f /etc/udev/rules.d/72-nvidia-rs.rules
FAILED_DEPMOD_KVERS=()
clean_desktop_module_dir() {
    local dir="$1" kver="$2" has_desktop_install=0
    [[ -d "$dir" && ! -L "$dir" ]] || return 0
    if [[ -f "$dir/nvidia-rs-boot.sh" ]]; then
        has_desktop_install=1
    fi
    # For non-running kernel trees, only touch directories that carry installer-owned desktop markers.
    if [[ "$dir" != "$DEST_DIR" && "$has_desktop_install" -eq 0 ]]; then
        return 0
    fi
    for module in nvidia_rs nvidia_rs_dma_retention nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem \
                  nvidia_rs_modeset_bridge; do
        rm -f -- "$dir/$module.ko"
    done
    # Remove nvidia_rs_uvm_bridge.ko only when published by the desktop installer;
    # preserve bridge files owned by a separate installation.
    if [ -f "$dir/desktop-uvm-bridge.owned" ]; then
        rm -f -- "$dir/nvidia_rs_uvm_bridge.ko" "$dir/desktop-uvm-bridge.owned"
    fi
    rm -f -- "$dir"/{dma-retention-pair.sha256,dma-retention-install.paired,dma_retention_module.sh,nvidia-rs-boot.sh}
    rmdir --ignore-fail-on-non-empty -- "$dir" 2>/dev/null || true
    if [ "$kver" != "$KVER" ] && [ -d "/lib/modules/$kver" ]; then
        if ! depmod -a "$kver"; then
            echo "error: depmod failed for kernel ${kver}; rerun manually: depmod -a ${kver}" >&2
            FAILED_DEPMOD_KVERS+=("$kver")
        fi
    fi
}

clean_desktop_module_dir "$DEST_DIR" "$KVER"
for other_dir in /lib/modules/*/updates/nvidia-rs; do
    [ -d "$other_dir" ] || continue
    [ "$other_dir" != "$DEST_DIR" ] || continue
    other_kver="${other_dir#/lib/modules/}"
    other_kver="${other_kver%/updates/nvidia-rs}"
    clean_desktop_module_dir "$other_dir" "$other_kver"
done

if ! depmod -a "${KVER}"; then
    echo "error: depmod failed for kernel ${KVER}; rerun manually: depmod -a ${KVER}" >&2
    FAILED_DEPMOD_KVERS+=("${KVER}")
fi
udevadm control --reload-rules
if [ "${INIT_SYSTEM}" = systemd ]; then
    systemctl daemon-reload
fi

if [ "${#FAILED_DEPMOD_KVERS[@]}" -gt 0 ]; then
    echo "error: nvidia_rs desktop boot uninstall finished with depmod refresh failures for: ${FAILED_DEPMOD_KVERS[*]}" >&2
    for failed_kver in "${FAILED_DEPMOD_KVERS[@]}"; do
        echo "  recovery: depmod -a ${failed_kver}" >&2
    done
    exit 1
fi

echo "Uninstalled nvidia_rs desktop boot integration cleanly."
grep -E "^menuentry " "${NV_RS_GRUB_CFG}" | nl -v 0
