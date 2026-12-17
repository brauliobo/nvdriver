#!/bin/sh
# Replaces the loaded nvidia_rs with a fresh build, without a reboot.
#
#   NV_RS_DEV_RELOAD_BDF=0000:01:00.0 sh tools/dev_reload.sh [path/to/nvidia_rs.ko] [extra module parameters...]
#
# NV_RS_DEV_RELOAD_BDF is required and names the only GPU this script may unbind; it also becomes
# pci_target. Nothing else is bound or reset. Extra parameters are passed to insmod as given
# (for example dyndbg=+p, which needs CONFIG_DYNAMIC_DEBUG).
# Set NV_RS_DEV_RELOAD_PREVIOUS_KO to a saved image if rebuilding overwrote the loaded core's file.
#
# Needs development mode (tools/dev_mode.sh on): any process holding a node pins the module.
# The runtime thread keeps a module reference while a GPU is bound, so the script first
# unbinds the GPU from nvidia_rs (the driver's own remove/teardown path) and then rmmods.
# Only pci_target and runtime_engines are defaulted (modprobe.d is not read); pass overrides as
# arguments, with or without a leading module path. An enabled UVM sysfs alias is carried over.
# A wedged GSP-RM makes unbind/rmmod wait forever; the script then reports it and leaves
# the stuck command behind.
# Exit 3 specifically reports failed udev settling after replacement and alias restoration.
# Exit 4 comes from tools/dev_health.sh post: the module loaded but /dev/nvidiactl or /dev/nvidia0
# does not exist (no 70-nvdriver.rules / nvdriver-devnodes.service). Activation remains pending
# (/run/nvdriver-activation.pending is kept) until finalized: bind/repair the device nodes, verify
# tools/dev_health.sh post, then rerun this script once to roll back the pending activation (which
# restores the previous pair and exits) and run it a second time to reload the new build.
# If the replacement build lacks the activation_id parameter, rollback refuses to unload a core
# that cannot present the journal's token: manually unbind and rmmod that tokenless replacement
# first (after confirming ownership; see interrupted rollback in docs/INSTALL.md), then rerun
# this script to restore the previous pair.
set -u
cd "$(dirname "$0")/.." || exit 2
. tools/dma_retention_module.sh
activation_via_sudo=1
# Opt-in: the reload unbinds a GPU from nvidia_rs, so it must be told which single device it may touch.
# On a multi-GPU or data-center host this script never runs unless that is set deliberately.
NV_RS_DEV_RELOAD_BDF=${NV_RS_DEV_RELOAD_BDF:-}
case "$NV_RS_DEV_RELOAD_BDF" in
[0-9a-f][0-9a-f][0-9a-f][0-9a-f]:[0-9a-f][0-9a-f]:[0-9a-f][0-9a-f].[0-7]) ;;
*) echo "refusing: set NV_RS_DEV_RELOAD_BDF=<lowercase domain:bus:dev.fn> (the one GPU this reload may unbind)" >&2; exit 2 ;;
esac
[ -d "/sys/bus/pci/devices/$NV_RS_DEV_RELOAD_BDF" ] || { echo "refusing: PCI device $NV_RS_DEV_RELOAD_BDF does not exist" >&2; exit 2; }
KO=kernel-open/nvidia_rs.ko
# A leading name=value is a module parameter, not the module path.
case "${1:-}" in ""|*=*) ;; *) KO=$1; shift ;; esac
KO_DIR=$(dirname "$KO")
MODESET_KO="$KO_DIR/nvidia_rs_modeset.ko"
DRM_KO="$KO_DIR/nvidia_rs_drm.ko"
set -- "pci_target=$NV_RS_DEV_RELOAD_BDF" runtime_engines=1 "$@"
STAMP=$(date '+%Y-%m-%d %H:%M:%S')


driver=/sys/bus/pci/drivers/nvidia_rs
binding=$driver/$NV_RS_DEV_RELOAD_BDF
original_bdf=$NV_RS_DEV_RELOAD_BDF
was_bound=0
[ ! -e "$binding" ] || was_bound=1
acquire_sudo_dma_retention_lock --recovery || exit 1
resume_dir=
if [ -e "$nvdriver_activation_pending" ]; then
    resume_dir=$(activation_pending_workspace dev-reload) || exit 1
fi
if [ -z "$resume_dir" ] && [ ! -f "$KO" ]; then
    echo "missing $KO (make CONFIG_DEBUG_INFO_BTF_MODULES= modules)"
    exit 2
fi
if [ -e "$binding" ]; then
    selected_bound=1
elif [ -z "$resume_dir" ] && [ "$was_bound" -eq 1 ] && [ -d /sys/module/nvidia_rs ]; then
    echo "refusing: $NV_RS_DEV_RELOAD_BDF is no longer bound to nvidia_rs" >&2
    exit 1
else
    selected_bound=0
fi
if [ -z "$resume_dir" ]; then
    for d in "$driver"/*:*:*.*; do
        [ -e "$d" ] || continue
        [ "${d##*/}" = "$NV_RS_DEV_RELOAD_BDF" ] || { echo "refusing: nvidia_rs is also bound to ${d##*/}; only $NV_RS_DEV_RELOAD_BDF is allowed"; exit 2; }
    done
fi

RELOAD_MODESET=0
RELOAD_DRM=0
MODESET_ARGS=""
DRM_ARGS=""

read_bool_param() {
    if [ -r "$1" ]; then
        case "$(cat "$1" 2>/dev/null)" in
            Y|y|1) echo 1 ;;
            N|n|0) echo 0 ;;
        esac
    fi
}

v=$(read_bool_param /sys/module/nvidia_rs/parameters/uvm_sysfs_compat)
[ "$v" != 1 ] || set -- uvm_sysfs_compat=1 "$@"

if [ -z "$resume_dir" ] && [ -e /sys/module/nvidia_rs_modeset ]; then
    [ -f "$MODESET_KO" ] || { echo "missing $MODESET_KO (needed to reload loaded nvidia_rs_modeset)"; exit 2; }
    RELOAD_MODESET=1
    for p in virtual_display modeset_sysfs_compat; do
        v=$(read_bool_param "/sys/module/nvidia_rs_modeset/parameters/$p")
        [ -n "$v" ] && MODESET_ARGS="$MODESET_ARGS $p=$v"
    done
    for p in virtual_heads max_alloc_mb; do
        parameter="/sys/module/nvidia_rs_modeset/parameters/$p"
        [ -r "$parameter" ] || continue
        v=$(cat "$parameter")
        case "$v" in ''|*[!0-9]*) ;; *) MODESET_ARGS="$MODESET_ARGS $p=$v" ;; esac
    done
fi

if [ -z "$resume_dir" ] && [ -e /sys/module/nvidia_rs_drm ]; then
    [ -f "$DRM_KO" ] || { echo "missing $DRM_KO (needed to reload loaded nvidia_rs_drm)"; exit 2; }
    RELOAD_DRM=1
    for p in modeset fbdev compat_drm_name; do
        v=$(read_bool_param "/sys/module/nvidia_rs_drm/parameters/$p")
        [ -n "$v" ] && DRM_ARGS="$DRM_ARGS $p=$v"
    done
fi

sh tools/dev_health.sh pre || { echo "health check failed: no reload attempted"; exit 1; }

holders() {
    for p in /proc/[0-9]*; do
        if sudo ls -l "$p/fd" 2>/dev/null | grep -Eq 'nvidia-rs|/dev/nvidia(ctl|[0-9]|-uvm|-modeset)'; then
            echo "  ${p#/proc/} $(cat "$p/comm" 2>/dev/null)"
        fi
    done
}

wait_for_child() {
    pid="$1"
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 60 ]; do sleep 1; i=$((i + 1)); done
    if kill -0 "$pid" 2>/dev/null; then
        return 124
    fi
    wait "$pid" || return 1
}

rmmod_wait() {
    mod="$1"
    sudo rmmod "$mod" &
    child_rc=0
    wait_for_child "$!" || child_rc=$?
    if [ "$child_rc" -eq 124 ]; then
        echo "rmmod $mod has not returned after 60 s."
        sudo journalctl -k --no-pager --since "$STAMP" | tail -20
        return 124
    fi
    if [ "$child_rc" -ne 0 ]; then
        echo "rmmod $mod failed"
        sudo journalctl -k --no-pager --since "$STAMP" | tail -20
        return 1
    fi
    [ -e "/sys/module/$mod" ] && { echo "$mod is still loaded"; return 1; }
    return 0
}

apply_saved_aliases() (
    mode=$1
    set -f
    # The helper only emits validated basenames; keep splitting local to this subshell.
    # shellcheck disable=SC2086
    set -- $SAVED_ALIASES
    activation_bind_aliases "$mode" "$@"
)

if [ -n "$resume_dir" ]; then
    restore_dir=$resume_dir
else
    restore_dir=$(mktemp -d) || exit 1
fi
activation_configure_journal "$restore_dir" dev-reload
stage_dir=-
activation_label="development reload"
keep_snapshot=0
if [ -n "$resume_dir" ]; then keep_snapshot=1; fi
clean_reload_snapshot() {
    if [ "$keep_snapshot" -ne 0 ]; then
        echo "Snapshot kept at $restore_dir." >&2
    else
        activation_root rm -rf -- "$restore_dir" || echo "Could not remove reload snapshot $restore_dir." >&2
    fi
}
trap clean_reload_snapshot EXIT

replacement_dir=$restore_dir/replacement
replacement_core=$replacement_dir/${KO##*/}
supports_activation_id=0
if [ -z "$resume_dir" ]; then
    activation_stage_reload_pair "$KO" "$replacement_dir" || exit 1
    objcopy --only-section=.note.gnu.build-id -O binary "$replacement_core" "$restore_dir/activated-build-id" || exit 1
    [ -s "$restore_dir/activated-build-id" ] || exit 1
    parameters=$(modinfo -p "$replacement_core") || exit 1
    if printf '%s\n' "$parameters" | grep -q '^activation_id:'; then supports_activation_id=1; fi
    activation_loader --preflight-retention "$restore_dir" "$replacement_dir/nvidia_rs_dma_retention.ko" || exit 1

    previous_ko=${NV_RS_DEV_RELOAD_PREVIOUS_KO:-$KO}
    previous_dir=$(dirname "$previous_ko")
    activation_loader --snapshot "$restore_dir" "$previous_dir" "$KO_DIR/nvidia_rs_dma_retention.ko" \
        "$previous_ko" "$KO" kernel-open/nvidia_rs.ko || exit 1
fi

preserve_reload_snapshot() {
    keep_snapshot=1
    echo "ABORT: rollback incomplete; $1." >&2
}
restore_companions() {
    if [ "$RELOAD_MODESET" -ne 0 ]; then
        # shellcheck disable=SC2086
        sudo insmod "$1" $MODESET_ARGS || { echo "failed to restore nvidia_rs_modeset" >&2; return 1; }
    fi
    if [ "$RELOAD_DRM" -ne 0 ]; then
        # shellcheck disable=SC2086
        sudo insmod "$2" $DRM_ARGS || { echo "failed to restore nvidia_rs_drm" >&2; return 1; }
    fi
}

restore_binding() {
    [ "$selected_bound" -ne 0 ] || return 0
    verify_reload_binding || return
    if ! activation_require_bound_binding "$original_bdf" "$previous_binding_identity"; then
        echo "failed to restore the binding for $original_bdf" >&2
        return 1
    fi
}

target_selects() {
    case ",$PCI_TARGET," in ",*,"|*",$1,"*) return 0 ;; esac
    return 1
}

restore_aliases() {
    [ -z "$SAVED_ALIASES" ] || apply_saved_aliases --bind || {
        echo "failed to rebind /dev/nvidia* node aliases" >&2
        return 1
    }
}

restore_persistence() {
    [ "$PERSISTED" -ne 0 ] || return 0
    PERSISTED=0
    if [ "$selected_bound" -ne 0 ] && [ ! -e "$driver/$original_bdf" ]; then
        echo "selected PCI binding is missing; could not restore nvidia-persistenced" >&2
        return 1
    fi
    # A daemon start can open GPU nodes, so recheck passive host safety first.
    if ! sh tools/dev_health.sh pre; then
        echo "unsafe host after core reload; not restarting nvidia-persistenced" >&2
        return 1
    fi
    # The pre-load check allows a missing core. Restoration requires a live one.
    if ! core_state=$(cat /sys/module/nvidia_rs/initstate 2>/dev/null) ||
       [ "$core_state" != live ]; then
        echo "nvidia_rs is not live; not restarting nvidia-persistenced" >&2
        return 1
    fi
    # Bound the client wait. A timed-out systemd job may still be active;
    # fail closed without probing GPU nodes or retrying the start.
    sudo timeout --kill-after=5s 30s systemctl start nvidia-persistenced 2>/dev/null
    start_rc=$?
    if [ "$start_rc" -eq 124 ] || [ "$start_rc" -eq 137 ]; then
        echo "persistence start timed out; systemd job may still be running; not probing GPU" >&2
        return 1
    fi
    if [ "$start_rc" -ne 0 ] ||
       ! systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
        echo "failed to restore nvidia-persistenced after core reload" >&2
        return 1
    fi
}

verify_reload_binding() {
    [ -z "$previous_binding_identity" ] || activation_verify_binding "$original_bdf" "$previous_binding_identity"
}

restore_reload_devices() {
    local status=0 device owned=
    restore_binding || return
    if [ -e "$restored_core_snapshot" ] || activation_core_has_id "$restore_activation_id"; then
        [ "$selected_bound" -ne 0 ] && owned=$original_bdf
        for device in "$driver"/*:*:*.*; do
            [ -e "$device" ] && [ "${device##*/}" != "$owned" ] || continue
            echo "rollback incomplete: the restored core also owns ${device##*/}" >&2
            return 1
        done
    fi
    activation_loader --restore-desktop "$restore_dir" || status=1
    restore_aliases || status=1
    restore_persistence || status=1
    return "$status"
}

unbind_replacement_gpu() {
    printf '%s\n' "$1" | sudo tee "$driver/unbind" >/dev/null &
    wait_for_child "$!" || return
    [ ! -e "$driver/$1" ]
}

remove_reload_core() {
    local records current module
    records=$(activation_authorized_bindings "${NV_RS_DEV_RELOAD_RECOVERY_BDFS:-$NV_RS_DEV_RELOAD_BDF}" \
        "$replacement_target") || return
    stop_persistence rollback || return
    activation_unbind_current_aliases || return
    for module in nvidia_rs_drm nvidia_rs_modeset; do
        [ ! -e "/sys/module/$module" ] || rmmod_wait "$module" || return
    done
    current=$(activation_snapshot_bindings) || return
    [ "$records" = "$current" ] || { echo "ABORT: replacement bindings changed during recovery." >&2; return 1; }
    activation_unbind_replacement "$records" unbind_replacement_gpu || return
    current=$(activation_snapshot_bindings) || return
    [ -z "$current" ] || { echo "ABORT: replacement GPUs are still bound during rollback." >&2; return 1; }
    activation_core_has_id "$activation_id" || return
    rmmod_wait nvidia_rs
}

rollback_reload() {
    persistence_job_finished || return
    selected_bound=0
    [ -z "$previous_binding_identity" ] || selected_bound=1
    if ! activation_recover verify_reload_binding remove_reload_core restore_reload_devices; then
        preserve_reload_snapshot "could not restore the saved module pair and device state"
        return 1
    fi
    activation_commit || return
    keep_snapshot=0
}

recover_loaded_core() {
    rollback_reload || exit 1
    release_sudo_dma_retention_lock
    exit 1
}

persistence_job_finished() {
    command -v systemctl >/dev/null 2>&1 || return 0
    local job
    job=$(systemctl show -p Job --value nvidia-persistenced) || return
    case "$job" in ''|0) ;; *) echo "A persistence service job is still active." >&2; return 1 ;; esac
}

stop_persistence() {
    command -v systemctl >/dev/null 2>&1 || return 0
    persistence_job_finished || return
    load_state=$(systemctl show -p LoadState --value nvidia-persistenced) || return 1
    case "$load_state" in
        loaded|masked|not-found) ;;
        *) return 1 ;;
    esac
    # Removing or masking a unit file does not stop an already active daemon.
    activity=$(systemctl show -p ActiveState --value nvidia-persistenced) || return 1
    case "$activity" in
        inactive|failed) return 0 ;;
        active) [ "$load_state" = loaded ] || return 1 ;;
        *) return 1 ;;
    esac
    # A timed-out stop job may still be running. Never race it with teardown or restart.
    if [ "${1:-}" != rollback ]; then
        touch "$restore_dir/persistence-active" || return
    fi
    local status=0
    sudo timeout --kill-after=5s 30s systemctl stop nvidia-persistenced || status=$?
    if [ "$status" -ne 0 ]; then
        echo "nvidia-persistenced was active before reload. A retry cannot recover that state." >&2
        echo "Wait for the stop job to finish, then restore and verify the service before retrying." >&2
        return "$status"
    fi
    if [ "${1:-}" != rollback ]; then PERSISTED=1; fi
}

PERSISTED=0
SAVED_ALIASES=
previous_binding_identity=
activation_restore_target=pci_target=
if [ -n "$resume_dir" ]; then
    activation_read_journal || exit 1
    read -r original_bdf previous_binding_identity < "$binding_snapshot" || exit 1
    replacement_target=$original_bdf
    if [ -f "$restore_dir/replacement-target" ]; then
        replacement_target=$(cat "$restore_dir/replacement-target") || exit 1
    fi
    if [ "$original_bdf" != "$NV_RS_DEV_RELOAD_BDF" ]; then
        PCI_TARGET=$replacement_target
        if ! activation_core_has_id "$activation_id" || ! target_selects "$NV_RS_DEV_RELOAD_BDF" || [ ! -e "$binding" ]; then
            echo "ABORT: rerun the interrupted reload with NV_RS_DEV_RELOAD_BDF=$original_bdf." >&2
            exit 1
        fi
    fi
    SAVED_ALIASES=$(cat "$alias_snapshot") || exit 1
    selected_bound=0
    if [ -n "$previous_binding_identity" ]; then
        selected_bound=1
        activation_restore_target=pci_target=$original_bdf
    fi
    [ ! -e "$restore_dir/persistence-active" ] || PERSISTED=1
    if rollback_reload; then
        echo "Previous driver activation restored. Rerun the loader to install the replacement." >&2
    fi
    exit 1
fi
if [ "$selected_bound" -eq 1 ]; then
    previous_binding_identity=$(activation_binding_identity "$binding") || exit 1
    activation_restore_target=pci_target=$NV_RS_DEV_RELOAD_BDF
fi
SAVED_ALIASES=$(activation_snapshot_aliases) || {
    echo "cannot snapshot device aliases; no reload attempted" >&2
    exit 1
}
printf '%s %s\n' "$NV_RS_DEV_RELOAD_BDF" "$previous_binding_identity" > "$binding_snapshot" || exit 1
printf '%s\n' "$SAVED_ALIASES" > "$alias_snapshot" || exit 1
replacement_target=$NV_RS_DEV_RELOAD_BDF
for arg do
    case "$arg" in pci_target=*|pci-target=*) replacement_target=${arg#*=} ;; esac
done
printf '%s\n' "$replacement_target" > "$restore_dir/replacement-target" || exit 1
keep_snapshot=1
activation_stage_transaction true || exit 1
if [ -e /sys/module/nvidia_rs ]; then
    stop_persistence || {
        stop_status=$?
        echo "cannot safely stop nvidia-persistenced; aborting before device teardown" >&2
        case "$stop_status" in
            124|137) ;;
            *) if persistence_job_finished && activation_commit; then keep_snapshot=0; fi ;;
        esac
        exit 1
    }
    H=$(holders)
    if [ -n "$H" ]; then
        echo "these processes hold nvidia_rs nodes; close them first:"
        echo "$H"
        # Nothing was torn down yet: put the service back.
        restore_persistence && activation_commit && keep_snapshot=0
        exit 1
    fi
    # The standard-path aliases keep the old inodes across a reload; drop them now and rebind after insmod.
    if ! apply_saved_aliases --unbind; then
        echo "failed to unbind /dev/nvidia* node aliases; aborting reload" >&2
        recover_loaded_core
    fi
    if [ "$RELOAD_DRM" -ne 0 ]; then
        rmmod_rc=0
        rmmod_wait nvidia_rs_drm || rmmod_rc=$?
        if [ "$rmmod_rc" -ne 0 ]; then
            # A timed-out worker may still unregister devices; do not race it.
            [ "$rmmod_rc" -ne 124 ] || exit 1
            recover_loaded_core
        fi
    fi
    if [ "$RELOAD_MODESET" -ne 0 ]; then
        rmmod_rc=0
        rmmod_wait nvidia_rs_modeset || rmmod_rc=$?
        if [ "$rmmod_rc" -ne 0 ]; then
            [ "$rmmod_rc" -ne 124 ] || exit 1
            recover_loaded_core
        fi
    fi
    if [ "$selected_bound" -ne 0 ]; then
        verify_reload_binding || exit 1
        printf '%s\n' "$NV_RS_DEV_RELOAD_BDF" | sudo tee "$driver/unbind" >/dev/null &
        unbind_rc=0
        wait_for_child "$!" || unbind_rc=$?
        if [ "$unbind_rc" -eq 124 ]; then
            echo "unbind of $NV_RS_DEV_RELOAD_BDF has not returned after 60 s; not attempting rmmod or insmod."
            sudo journalctl -k --no-pager --since "$STAMP" | tail -20
            exit 1
        fi
        if [ "$unbind_rc" -ne 0 ] || [ -e "$binding" ]; then
            echo "unbind of $NV_RS_DEV_RELOAD_BDF failed; not attempting rmmod or insmod." >&2
            sudo journalctl -k --no-pager --since "$STAMP" | tail -20
            recover_loaded_core
        fi
    fi
    rmmod_rc=0
    rmmod_wait nvidia_rs || rmmod_rc=$?
    if [ "$rmmod_rc" -ne 0 ]; then
        if [ "$rmmod_rc" -ne 124 ] && [ -d /sys/module/nvidia_rs ]; then
            recover_loaded_core
        fi
        exit 1
    fi
fi

if [ "$supports_activation_id" -eq 1 ]; then
    set -- "$@" "activation_id=$activation_id"
fi
if ! activation_loader --replace-retention "$restore_dir" "$replacement_core" "$@"; then
    echo "insmod failed" >&2
    sudo journalctl -k --no-pager --since "$STAMP" | tail -30
    rollback_reload || exit 1
    release_sudo_dma_retention_lock
    exit 1
fi

PCI_TARGET=$(sudo cat /sys/module/nvidia_rs/parameters/pci_target) || recover_loaded_core
if ! target_selects "$NV_RS_DEV_RELOAD_BDF"; then selected_bound=0; fi
restore_binding || recover_loaded_core
restore_persistence_on_exit() {
    reload_rc=$?
    trap - 0
    restore_persistence || { [ "$reload_rc" -ne 0 ] || reload_rc=1; }
    clean_reload_snapshot
    exit "$reload_rc"
}
trap restore_persistence_on_exit EXIT
activation_status=0
restore_companions "$MODESET_KO" "$DRM_KO" || activation_status=1
release_sudo_dma_retention_lock || exit 1
UDEV_FAILED=0
if ! sudo udevadm settle; then
    echo "udev settle failed" >&2
    UDEV_FAILED=1
fi
# Restore requested aliases before reporting a settle failure.
if ! restore_aliases; then
    PERSISTED=0
    exit 1
fi
restore_persistence || exit 1
[ "$activation_status" -eq 0 ] || exit 1
verify_replacement_core() {
    if ! cmp -s "$restore_dir/activated-build-id" /sys/module/nvidia_rs/notes/.note.gnu.build-id ||
       { [ "$supports_activation_id" -eq 1 ] && ! activation_core_has_id "$activation_id"; }; then
        echo "the loaded nvidia_rs is no longer the core this reload activated" >&2
        return 1
    fi
}

if [ "$UDEV_FAILED" -ne 0 ]; then
    activation_commit verify_replacement_core || exit 1
    keep_snapshot=0
    exit 3
fi
sudo journalctl -k --no-pager --since "$STAMP" -g 'nvidia_rs' | grep -v 'TRACE' | tail -40
if [ -e /dev/nvidia-modeset ]; then
    ls -l /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-modeset 2>&1
else
    ls -l /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm 2>&1
fi
sh tools/dev_health.sh post || exit
activation_commit verify_replacement_core || exit 1
keep_snapshot=0
