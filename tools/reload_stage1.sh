#!/usr/bin/env bash
# Safely reload Stage 1 live desktop stack:
#   nvidia_rs.ko + nvidia_rs_modeset_bridge.ko + stock nvidia-modeset.ko + stock nvidia-drm.ko
# Run from an SSH session (stopping gdm3 ends any active graphical session).
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "${REPO_ROOT}/tools/dma_retention_module.sh"
KVER="$(uname -r)"
MOD_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
STOCK_DIR="/lib/modules/${KVER}/kernel/nvidia-580-open"
PCI_BDF="${NV_RS_PCI_TARGET:-0000:01:00.0}"
DRIVER_VER="${NV_RS_DRIVER_VERSION:-$(modinfo -F version "${STOCK_DIR}/nvidia-modeset.ko" 2>/dev/null || echo 580.178.04)}"

# Pre-flight health check (allow nvidia_rs_rt* normally parked in nv_rs_runtime_park_wait)
STUCK_NV="$(ps -eo pid,stat,comm,wchan:32 | awk '$2 ~ /^D/ && ($3 ~ /nv_open_q|nvidia/) && !($3 ~ /^nvidia_rs_rt/ && $4 == "nv_rs_runtime_park_wait")')"
if [ -n "${STUCK_NV}" ]; then
    echo "error: found uninterruptible (D-state) nvidia process; refusing to reload" >&2
    echo "${STUCK_NV}" >&2
    exit 1
fi

fw_file_exists() {
    local rel="$1"
    local dir
    for dir in "/lib/firmware/updates/${KVER}" "/lib/firmware/updates" "/lib/firmware/${KVER}" "/lib/firmware"; do
        if [ -r "${dir}/${rel}" ] || [ -r "${dir}/${rel}.zst" ] || [ -r "${dir}/${rel}.xz" ]; then
            return 0
        fi
    done
    return 1
}

# Ada Lovelace (RTX 40 series) firmware check: cold-boot AD10x requires scrubber-580.bin
# (in ad102/gsp/ or ad102/sec2/) plus bootloader/booter_{load,unload}-580.bin in ad102/gsp/.
if [ -r "/sys/bus/pci/devices/${PCI_BDF}/device" ]; then
    PCI_DEV_HEX="$(cat "/sys/bus/pci/devices/${PCI_BDF}/device" 2>/dev/null || echo 0)"
    PCI_DEV_NUM=$((PCI_DEV_HEX))
    if [ "${PCI_DEV_NUM}" -ge $((0x2680)) ] && [ "${PCI_DEV_NUM}" -le $((0x28ff)) ]; then
        MISSING_ADA_FW=""
        for fw in bootloader-580.bin booter_load-580.bin booter_unload-580.bin; do
            if ! fw_file_exists "nvidia/ad102/gsp/${fw}"; then
                MISSING_ADA_FW="${MISSING_ADA_FW} ${fw}"
            fi
        done
        if ! fw_file_exists "nvidia/ad102/gsp/scrubber-580.bin" && \
           ! fw_file_exists "nvidia/ad102/sec2/scrubber-580.bin"; then
            MISSING_ADA_FW="${MISSING_ADA_FW} scrubber-580.bin"
        fi
        if [ -n "${MISSING_ADA_FW}" ]; then
            RM_OBJ_HINT="/usr/src/nvidia-${DRIVER_VER}/nvidia/nv-kernel.o_binary"
            if [ ! -r "${RM_OBJ_HINT}" ]; then
                RM_OBJ_HINT="$(find /usr/src -maxdepth 3 -path '/usr/src/nvidia-580*/nvidia/nv-kernel.o_binary' 2>/dev/null | head -n 1 || true)"
                [ -n "${RM_OBJ_HINT}" ] || RM_OBJ_HINT="/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"
            fi
            echo "error: Ada Lovelace GPU (${PCI_BDF}, dev=${PCI_DEV_HEX}) is missing /lib/firmware/nvidia/ad102/gsp/:${MISSING_ADA_FW}" >&2
            echo "       Extract 580 Ada GSP boot/scrubber ucode before cutting over the live desktop:" >&2
            echo "         sudo python3 ${REPO_ROOT}/tools/extract_gsp_boot_ucode.py --rm-object \"${RM_OBJ_HINT}\" --chip ad102 --out-dir /lib/firmware/nvidia" >&2
            if [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
                echo "       Refusing to stop GDM/unbind stock nvidia without required cold-boot firmware (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
                exit 1
            fi
        fi
    elif { [ "${PCI_DEV_NUM}" -ge $((0x2b80)) ] && [ "${PCI_DEV_NUM}" -le $((0x2dff)) ]; } || \
         { [ "${PCI_DEV_NUM}" -ge $((0x2f00)) ] && [ "${PCI_DEV_NUM}" -le $((0x2fff)) ]; }; then
        MISSING_BW_FW=""
        for fw in bootloader-580.bin fmc-580.bin; do
            if ! fw_file_exists "nvidia/gb202/gsp/${fw}"; then
                MISSING_BW_FW="${MISSING_BW_FW} ${fw}"
            fi
        done
        if [ -n "${MISSING_BW_FW}" ]; then
            RM_OBJ_HINT="/usr/src/nvidia-${DRIVER_VER}/nvidia/nv-kernel.o_binary"
            if [ ! -r "${RM_OBJ_HINT}" ]; then
                RM_OBJ_HINT="$(find /usr/src -maxdepth 3 -path '/usr/src/nvidia-580*/nvidia/nv-kernel.o_binary' 2>/dev/null | head -n 1 || true)"
                [ -n "${RM_OBJ_HINT}" ] || RM_OBJ_HINT="/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"
            fi
            echo "error: Blackwell GPU (${PCI_BDF}, dev=${PCI_DEV_HEX}) is missing /lib/firmware/nvidia/gb202/gsp/:${MISSING_BW_FW}" >&2
            echo "       Extract 580 Blackwell GSP-FMC ucode before cutting over the live desktop:" >&2
            echo "         sudo python3 ${REPO_ROOT}/tools/extract_gsp_boot_ucode.py --rm-object \"${RM_OBJ_HINT}\" --chip gb202 --out-dir /lib/firmware/nvidia" >&2
            if [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
                echo "       Refusing to stop GDM/unbind stock nvidia without required cold-boot firmware (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
                exit 1
            fi
        fi
    fi
fi

# Resolve the selected MOK certificate using the same key-pair precedence as
# tools/sign_modules.sh, with certificate-only fallback for pre-signed modules.
SELECTED_MOK_CERT=""
if [ -n "${MOK_KEY:-}" ] && [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -r /var/lib/shim-signed/mok/MOK.priv ] && [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.key ] && [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
elif [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
fi

module_matches_mok() {
    local ko="$1"
    [ -r "${ko}" ] || return 1
    [ -n "${SELECTED_MOK_CERT}" ] && [ -r "${SELECTED_MOK_CERT}" ] || return 1
    command -v openssl >/dev/null 2>&1 || return 1

    local size id_type b0 b1 b2 b3 sig_len payload_len tmpdir rc=0
    size="$(stat -c '%s' "${ko}" 2>/dev/null || echo 0)"
    if [ "${size}" -le 40 ]; then
        return 1
    fi

    # Verify exact 28-byte kernel module signature magic: "~Module signature appended~\n"
    if [ "$(tail -c 28 "${ko}" | od -An -tx1 -v | tr -d ' \n')" != "7e4d6f64756c65207369676e617475726520617070656e6465647e0a" ]; then
        return 1
    fi

    # Parse 12-byte struct module_signature preceding the magic (id_type=2 is PKCS#7).
    read -r _ _ id_type _ _ _ _ _ b0 b1 b2 b3 <<< "$(
        tail -c 40 "${ko}" | head -c 12 | od -An -tu1 -v | tr '\n' ' '
    )" || return 1
    if [ -z "${id_type}" ] || [ -z "${b3}" ] || [ "${id_type}" -ne 2 ]; then
        return 1
    fi
    sig_len=$(( (b0 << 24) | (b1 << 16) | (b2 << 8) | b3 ))
    if [ "${sig_len}" -le 0 ] || [ "${size}" -le $((sig_len + 40)) ]; then
        return 1
    fi
    payload_len=$((size - 40 - sig_len))

    tmpdir="$(mktemp -d)"
    if ! { openssl x509 -inform DER -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null \
           || openssl x509 -inform PEM -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null; }; then
        rm -rf "${tmpdir}"
        return 1
    fi

    head -c "${payload_len}" "${ko}" > "${tmpdir}/payload"
    tail -c "$((sig_len + 40))" "${ko}" | head -c "${sig_len}" > "${tmpdir}/sig.der"

    openssl cms -verify -binary -inform DER \
        -in "${tmpdir}/sig.der" \
        -content "${tmpdir}/payload" \
        -certfile "${tmpdir}/mok.pem" \
        -nointern -noverify \
        -out /dev/null >/dev/null 2>&1 || rc=$?
    rm -rf "${tmpdir}"
    return "${rc}"
}

activation_tools_dir=${REPO_ROOT}/tools
activation_label="Stage 1 reload"
INSTALL_DIR=$MOD_DIR
MODPROBE_MASK=/run/modprobe.d/nvidia-rs-mask.conf

clean_stage1() {
    rm -rf -- "${ROLLBACK_DIR}" "${PUBLISH_DIR}"
}

prepare_stage1() {
    BOOT_LOADER=/usr/local/sbin/nvidia-rs-boot.sh
    if [[ -e "$BOOT_LOADER" ]] &&
       { ! desktop_boot_uses_module_payload "$BOOT_LOADER" || [ ! -x "${MOD_DIR}/nvidia-rs-boot.sh" ]; }; then
        echo "error: run tools/install_desktop_boot.sh before replacing the Stage 1 boot modules." >&2
        exit 1
    fi
    PAIR_SOURCE="${REPO_ROOT}/kernel-open"
    BRIDGE_SOURCE="${PAIR_SOURCE}/modeset_bridge/nvidia_rs_modeset_bridge.ko"
    if [ ! -f "${PAIR_SOURCE}/nvidia_rs.ko" ] && [ ! -f "${PAIR_SOURCE}/nvidia_rs_dma_retention.ko" ]; then
        PAIR_SOURCE="${MOD_DIR}"
        BRIDGE_SOURCE="${MOD_DIR}/nvidia_rs_modeset_bridge.ko"
        verify_dma_retention_pair "${PAIR_SOURCE}"
    fi

    ROLLBACK_DIR=$(mktemp -d)
    trap 'rm -rf -- "${ROLLBACK_DIR}"' EXIT
    mkdir -p "${MOD_DIR%/*}"
    PUBLISH_DIR=$(mktemp -d "${MOD_DIR%/*}/.nvidia-rs-stage1.XXXXXX")
    trap clean_stage1 EXIT
    RUNNING="${ROLLBACK_DIR}/running"
    activation_configure_journal "${RUNNING}" stage1
    activation_snapshot_pair "${RUNNING}" "${MOD_DIR}" "${REPO_ROOT}/kernel-open/nvidia_rs_dma_retention.ko" \
        "${MOD_DIR}/nvidia_rs.ko" "${REPO_ROOT}/kernel-open/nvidia_rs.ko"
    MODPROBE_MASK=/run/modprobe.d/nvidia-rs-mask.conf
    if [ -f "${MODPROBE_MASK}" ]; then cp -- "${MODPROBE_MASK}" "${ROLLBACK_DIR}/"; fi

    SIGNED="${ROLLBACK_DIR}/replacement"
    mkdir "${SIGNED}"
    cp -- "${PAIR_SOURCE}/nvidia_rs.ko" "${PAIR_SOURCE}/nvidia_rs_dma_retention.ko" "${BRIDGE_SOURCE}" "${SIGNED}/"
    for mod in $(nvdriver_companion_modules); do
        [ "${mod}" != nvidia_rs_modeset_bridge ] || continue
        source="${PAIR_SOURCE}/${mod}.ko"
        if [[ "${PAIR_SOURCE}" != "${MOD_DIR}" && "${mod}" = nvidia_rs_uvm_bridge ]]; then
            source="${PAIR_SOURCE}/uvm_bridge/${mod}.ko"
        fi
        if [ -f "${source}" ]; then
            cp -- "${source}" "${SIGNED}/"
        elif [ -f "${MOD_DIR}/${mod}.ko" ]; then
            echo "error: missing ${source} from the replacement build." >&2
            exit 1
        fi
    done
    SIGN_TARGETS=()
    for image in "${SIGNED}"/*.ko; do
        if ! module_matches_mok "${image}"; then SIGN_TARGETS+=("${image}"); fi
    done
    if [ "${#SIGN_TARGETS[@]}" -gt 0 ]; then
        echo "=== Signing required Stage 1 modules ==="
        bash "${REPO_ROOT}/tools/sign_modules.sh" "${SIGN_TARGETS[@]}"
    fi
    for image in "${SIGNED}"/*.ko; do
        if ! module_matches_mok "${image}"; then
            echo "error: module signature failed verification against ${SELECTED_MOK_CERT:-<none>}: ${image}" >&2
            exit 1
        fi
    done
    REPLACEMENT="${PUBLISH_DIR}/replacement"
    mkdir -m 0755 "${REPLACEMENT}"
    if [ -d "${MOD_DIR}" ]; then
        find -H "${MOD_DIR}" -mindepth 1 -maxdepth 1 \
            ! -name 'nvidia_rs*.ko*' ! -name dma-retention-pair.sha256 ! -name dma-retention-install.paired \
            -exec cp -a -t "${REPLACEMENT}" -- {} +
    fi
    stage_dma_retention_pair "${SIGNED}" "${REPLACEMENT}"
    verify_dma_retention_pair "${REPLACEMENT}"
    companions=("${REPO_ROOT}/tools/dma_retention_module.sh")
    for image in "${SIGNED}"/*.ko; do
        case "${image##*/}" in
            nvidia_rs.ko|nvidia_rs_dma_retention.ko) continue ;;
        esac
        companions+=("${image}")
    done
    stage_nvdriver_companions "${REPLACEMENT}" "${companions[@]}"
    activation_record_replacement "${RUNNING}" "${SIGNED}/nvidia_rs_dma_retention.ko"
    activation_loader --preflight-retention "${RUNNING}/replacement/nvidia_rs_dma_retention.ko"
    stage_dir=$REPLACEMENT
}

restore_module() {
    local mod="$1"
    case "${mod}" in
        nvidia_rs_modeset_bridge|nvidia_rs_drm)
            restore_saved_module "${RUNNING}/${mod}" "${mod}" "" || return
            ;;
        nvidia_modeset)
            insmod "${STOCK_DIR}/nvidia-modeset.ko" || return
            if [ ! -e /dev/nvidia-modeset ]; then
                mknod -m 0666 /dev/nvidia-modeset c 195 254 || true
            else
                chmod 0666 /dev/nvidia-modeset || true
            fi
            ;;
        nvidia_drm)
            insmod "${STOCK_DIR}/nvidia-drm.ko" modeset=1 || return
            ;;
        nvidia_rs_modeset)
            restore_saved_module "${RUNNING}/${mod}" "${mod}" "" || return
            if [ -e /dev/nvidia-rs-modeset ] && [ ! -e /dev/nvidia-modeset ]; then
                ln -sf nvidia-rs-modeset /dev/nvidia-modeset || true
            fi
            ;;
    esac
}

bind_nvidia_rs() {
    local driver=/sys/bus/pci/drivers/nvidia_rs
    if [ ! -e "${driver}/${PCI_BDF}" ]; then
        if ! echo "${PCI_BDF}" > "${driver}/bind" || [ ! -e "${driver}/${PCI_BDF}" ]; then
            echo "error: failed to bind ${PCI_BDF} to nvidia_rs" >&2
            return 1
        fi
    fi
}

wait_nvidia_rs_unloadable() {
    local module=/sys/module/nvidia_rs
    local deadline=$((SECONDS + 60)) refcnt
    while :; do
        if [ ! -e "${module}" ]; then
            return 0
        fi
        if read -r refcnt 2>/dev/null < "${module}/refcnt" && [ "${refcnt}" = 0 ] &&
            [ -d "${module}/holders" ] && ! compgen -G "${module}/holders/*" > /dev/null; then
            return 0
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            return 1
        fi
        sleep 1
    done
}

stage1_module_dependency() {
    case "$1" in
        nvidia_rs_modeset|nvidia_rs_modeset_bridge) echo nvidia_rs ;;
        nvidia_rs_drm) echo nvidia_rs_modeset ;;
        nvidia_drm) echo nvidia_modeset ;;
        nvidia_modeset) printf '%s\n' "${STOCK_MODESET_PROVIDER}" ;;
    esac
}

restore_removed_modules() {
    local i mod dependency status=0
    for (( i=${#REMOVED_MODS[@]}-1; i>=0; i-- )); do
        mod=${REMOVED_MODS[$i]}
        [ ! -d "/sys/module/${mod}" ] || continue
        dependency=$(stage1_module_dependency "${mod}")
        if [[ -n ${dependency} && ! -d /sys/module/${dependency} ]]; then
            echo "error: cannot restore ${mod} without ${dependency}" >&2
            status=1
        elif ! restore_module "${mod}"; then
            echo "error: could not restore ${mod}" >&2
            status=1
        fi
    done
    return "${status}"
}

restart_stage1_gdm() {
    [ "${GDM_WAS_ACTIVE}" -eq 1 ] || return 0
    echo "  restarting gdm3" >&2
    systemctl start gdm3
}

report_incomplete_stage1_rollback() {
    echo "ABORT: rollback incomplete. Saved images are in ${ROLLBACK_DIR} and ${PUBLISH_DIR}." >&2
}

teardown_stage1_activation() {
    local mod
    systemctl stop gdm3 || return
    for mod in nvidia_drm nvidia_modeset nvidia_rs_modeset_bridge; do
        if [ -d "/sys/module/${mod}" ]; then rmmod "${mod}" || return; fi
    done
    if [ -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
        printf '%s\n' "${PCI_BDF}" > /sys/bus/pci/drivers/nvidia_rs/unbind || return
        wait_nvidia_rs_unloadable || return
    fi
    if [ -d /sys/module/nvidia_rs ]; then rmmod nvidia_rs || return; fi
}

verify_stage1_binding() {
    [ -z "$binding_identity" ] || activation_verify_binding "$PCI_BDF" "$binding_identity"
}

restore_stage1_files() {
    activation_restore_files || return
    if [ -f "${ROLLBACK_DIR}/nvidia-rs-mask.conf" ]; then
        cp -- "${ROLLBACK_DIR}/nvidia-rs-mask.conf" "$MODPROBE_MASK"
    else
        rm -f "$MODPROBE_MASK"
    fi
}

restore_stage1_devices() {
    if [ -n "$binding_identity" ]; then
        bind_nvidia_rs || return
    fi
    restore_removed_modules || return
    local aliases
    aliases=$(cat "$alias_snapshot") || return
    (set -f; activation_bind_aliases --bind $aliases) || return
    restart_stage1_gdm
}

recover_stage1_activation() {
    activation_recover verify_stage1_binding teardown_stage1_activation restore_stage1_files restore_stage1_devices ||
        { report_incomplete_stage1_rollback; return 1; }
    activation_commit || return
    clean_stage1
}

rollback_stage1_activation() {
    local rc=$?
    trap - EXIT
    recover_stage1_activation || exit 1
    exit "$rc"
}

acquire_dma_retention_lock --recovery
if [ -e "$nvdriver_activation_pending" ]; then
    RUNNING=$(activation_pending_workspace stage1)
    activation_configure_journal "$RUNNING" stage1
    activation_read_journal
    ROLLBACK_DIR=${RUNNING%/*}
    PUBLISH_DIR=${stage_dir%/*}
    read -r saved_bdf binding_identity GDM_WAS_ACTIVE < "$binding_snapshot"
    if [ "$binding_identity" = - ]; then binding_identity=; fi
    if [ "$saved_bdf" != "$PCI_BDF" ]; then
        echo "ABORT: rerun the interrupted Stage 1 reload with NV_RS_PCI_TARGET=$saved_bdf." >&2
        exit 1
    fi
    read -r STOCK_MODESET_PROVIDER < "$RUNNING/stage1-modeset-provider"
    mapfile -t REMOVED_MODS < "$RUNNING/stage1-modules"
    recover_stage1_activation
    echo "Previous Stage 1 activation restored. Rerun the loader to install the replacement." >&2
    exit 1
fi

prepare_stage1
binding_identity=
bindings=$(activation_snapshot_bindings)
while read -r bdf identity; do
    [ -n "$bdf" ] || continue
    if [ "$bdf" != "$PCI_BDF" ]; then
        echo "ABORT: nvidia_rs is also bound to $bdf." >&2
        exit 1
    fi
    binding_identity=$identity
done <<< "$bindings"

GDM_WAS_ACTIVE=0
if systemctl is-active --quiet gdm3; then
    GDM_WAS_ACTIVE=1
fi
printf '%s %s %s\n' "$PCI_BDF" "${binding_identity:--}" "$GDM_WAS_ACTIVE" > "$binding_snapshot"
activation_snapshot_aliases > "$alias_snapshot"
STOCK_MODESET_PROVIDER=
for provider in nvidia_rs_modeset_bridge nvidia; do
    if [ -e "/sys/module/${provider}/holders/nvidia_modeset" ]; then
        STOCK_MODESET_PROVIDER=$provider
        break
    fi
done
printf '%s\n' "$STOCK_MODESET_PROVIDER" > "$RUNNING/stage1-modeset-provider"
REMOVED_MODS=()
for mod in nvidia_rs_drm nvidia_rs_modeset nvidia_drm nvidia_modeset nvidia_rs_modeset_bridge; do
    if [ -d "/sys/module/$mod" ]; then REMOVED_MODS+=("$mod"); fi
done
: > "$RUNNING/stage1-modules"
if [ "${#REMOVED_MODS[@]}" -gt 0 ]; then
    printf '%s\n' "${REMOVED_MODS[@]}" > "$RUNNING/stage1-modules"
fi
activation_begin_journal
trap rollback_stage1_activation EXIT
activation_check_previous_core

echo "=== 1. Stopping gdm3 ==="
systemctl stop gdm3

# Give GUI apps a few seconds to release /dev/dri/* and /dev/nvidia*
for _ in $(seq 1 20); do
    if ! lsof /dev/dri/card0 /dev/dri/renderD128 /dev/nvidiactl /dev/nvidia0 /dev/nvidia-modeset >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done


aliases=$(cat "$alias_snapshot")
(set -f; activation_bind_aliases --unbind $aliases)
echo "=== 2. Unloading Stage 1/2 modules ==="
for mod in "${REMOVED_MODS[@]}"; do
    rmmod "$mod"
done
if [ -n "$binding_identity" ]; then
    verify_stage1_binding
    printf '%s\n' "$PCI_BDF" > /sys/bus/pci/drivers/nvidia_rs/unbind
    wait_nvidia_rs_unloadable
fi
if [ -d /sys/module/nvidia_rs ]; then rmmod nvidia_rs; fi

echo "=== 3. Loading Stage 1 modules ==="
activation_publish_files
mkdir -p /run/modprobe.d
cat > "$MODPROBE_MASK" <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
MASK

modprobe drm_ttm_helper || true
modprobe video || true

activation_loader --replace-retention "$RUNNING" "$SIGNED/nvidia_rs.ko" \
    "activation_id=$activation_id" \
    compat_chardev_major=1 \
    pci_target="${PCI_BDF}" \
    runtime_engines=1 \
    gsp_abi=580 \
    driver_version="${DRIVER_VER}"

bind_nvidia_rs

chmod 0666 /dev/nvidiactl /dev/nvidia0 2>/dev/null || true
if [ -e /dev/nvidia-rs-uvm ] && [ ! -e /dev/nvidia-uvm ]; then
    ln -sf nvidia-rs-uvm /dev/nvidia-uvm
fi

insmod "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"
insmod "${STOCK_DIR}/nvidia-modeset.ko"
if [ ! -e /dev/nvidia-modeset ]; then
    mknod -m 0666 /dev/nvidia-modeset c 195 254
else
    chmod 0666 /dev/nvidia-modeset
fi
insmod "${STOCK_DIR}/nvidia-drm.ko" modeset=1

udevadm trigger --subsystem-match=drm --action=add || true
udevadm trigger --subsystem-match=misc --action=add || true
udevadm settle --timeout=10 || true

echo "=== 4. Starting gdm3 ==="
systemctl start gdm3
activation_commit
trap clean_stage1 EXIT

echo "=== Loaded modules ==="
lsmod | grep -iE 'nvidia|drm'
echo "=== Reload complete ==="
