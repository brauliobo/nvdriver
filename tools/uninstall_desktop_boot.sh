#!/usr/bin/env bash
# Cleanly removes all nvidia_rs normal-boot desktop integration installed by install_desktop_boot.sh.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

KVER="$(uname -r)"
DEST_DIR="/lib/modules/${KVER}/updates/nvidia-rs"

systemctl disable nvidia-rs-boot.service 2>/dev/null || true
rm -f /etc/systemd/system/nvidia-rs-boot.service
rm -f /usr/local/sbin/nvidia-rs-boot.sh{,.previous}
rm -f /etc/udev/rules.d/72-nvidia-rs.rules
rm -f /etc/grub.d/42_nvidia_rs
rm -f /etc/default/grub.d/42-nvidia-rs-saved.cfg
if [[ -d "$DEST_DIR" && ! -L "$DEST_DIR" ]]; then
    for module in nvidia_rs nvidia_rs_dma_retention nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem \
                  nvidia_rs_modeset_bridge; do
        rm -f -- "$DEST_DIR/$module.ko"
    done
    rm -f -- "$DEST_DIR"/{dma-retention-pair.sha256,dma-retention-install.paired,dma_retention_module.sh,nvidia-rs-boot.sh}
    rmdir --ignore-fail-on-non-empty -- "$DEST_DIR"
fi

depmod -a "${KVER}"
udevadm control --reload-rules
systemctl daemon-reload
update-grub

echo "Uninstalled nvidia_rs desktop boot integration cleanly."
grep -E "^menuentry " /boot/grub/grub.cfg | nl -v 0
