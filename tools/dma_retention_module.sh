#!/bin/sh

exchange_module_directories() (
    source=$1 destination=$2
    shift 2
    "$@" python3 - "$source" "$destination" <<'PYTHON'
import ctypes
import os
import sys

source, destination = map(os.fsencode, sys.argv[1:])
if os.path.lexists(destination):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, source, -100, destination, 2) != 0:
        raise OSError(ctypes.get_errno(), "could not exchange installed module directories")
else:
    os.rename(source, destination)
PYTHON
)

require_loaded_module_build_id() {
    if [ ! -r "/sys/module/$1/notes/.note.gnu.build-id" ]; then
        echo "ABORT: the kernel does not expose the loaded $1 build ID in sysfs." >&2
        return 2
    fi
}

copy_module_image() {
    case "$1" in
        *.ko.gz)  gzip -dc -- "$1" > "$2" ;;
        *.ko.xz)  xz -dc -- "$1" > "$2" ;;
        *.ko.zst) zstd -dc -- "$1" > "$2" ;;
        *)        cp -- "$1" "$2" ;;
    esac
}

module_matches_build_id() (
    work=$(mktemp -d) || return 2
    trap 'rm -rf "$work"' EXIT
    module=$1
    case "$module" in
        *.ko.gz|*.ko.xz|*.ko.zst)
            copy_module_image "$module" "$work/module.ko" || return 2
            module=$work/module.ko
            ;;
    esac
    objcopy --only-section=.note.gnu.build-id -O binary "$module" "$work/note" || return 2
    [ -s "$work/note" ] || return 2
    cmp -s "$work/note" "$2"
)

running_module_matches_build() {
    require_loaded_module_build_id "$1" || return 2
    module_matches_build_id "$2" "/sys/module/$1/notes/.note.gnu.build-id"
}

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

insmod_with_supported_nvdriver_args() (
    module=$1
    shift
    if [ "$#" -eq 0 ]; then
        insmod "$module"
        return
    fi
    parameters=$(modinfo -p "$module") || return 1
    compat=0
    if printf '%s\n' "$parameters" | grep -q '^uvm_sysfs_compat:'; then
        compat=1
    fi
    for arg do
        shift
        case "$arg" in
            uvm_sysfs_compat|uvm-sysfs-compat|uvm_sysfs_compat=*|uvm-sysfs-compat=*)
                [ "$compat" = 1 ] || continue ;;

        esac
        case "$arg" in
            *=*[[:space:]]*) arg="${arg%%=*}=\"${arg#*=}\"" ;;
        esac
        set -- "$@" "$arg"
    done
    insmod "$module" "$@"
)

nvdriver_companion_modules() {
    printf '%s\n' nvidia_rs_uvm_bridge nvidia_rs_modeset_bridge nvidia_rs_peermem nvidia_rs_modeset nvidia_rs_drm
}

activation_snapshot_root() {
    if activation_root test -d "$1/current"; then
        printf '%s\n' "$1/current"
    else
        printf '%s\n' "$1"
    fi
}

activation_snapshot_pair() (
    dir=$1 pair_dir=$2 retention_candidate=$3
    shift 3
    mkdir -p -m 0700 -- "$dir" || return 1
    snap_dir=$(activation_snapshot_root "$dir") || return 1
    prev_gen=
    if [ -L "$dir/current" ]; then
        prev_gen=$(readlink -- "$dir/current") || prev_gen=
    fi
    work=$(mktemp -d "$dir/snapshot.XXXXXX") || return 1
    link_tmp=$dir/.current.tmp.$$
    trap 'rm -rf -- "$work" "$link_tmp"' EXIT

    core=/sys/module/nvidia_rs
    instance=$(activation_identity "$core") || return 1
    if [ -d "$core" ]; then
        require_loaded_module_build_id nvidia_rs || return 1
        cp -- "$core/notes/.note.gnu.build-id" "$work/core-build-id" || return 1
        save_matching_module_image nvidia_rs "$work/core-build-id" "$work/nvidia_rs.ko" \
            "$snap_dir/nvidia_rs.ko" "$dir/nvidia_rs.ko" "$@" || return 1
        save_module_parameters nvidia_rs "$work" || return 1
    else
        touch "$work/no-core" || return 1
    fi
    save_loaded_retention "$dir" "$pair_dir" "$work" "$retention_candidate" || return 1

    candidate_dir=$(dirname -- "$retention_candidate") || return
    for name in $(nvdriver_companion_modules); do
        [ -d "/sys/module/$name" ] || continue
        mkdir "$work/$name" || return 1
        require_loaded_module_build_id "$name" || return 1
        save_matching_module_image "$name" "/sys/module/$name/notes/.note.gnu.build-id" \
            "$work/$name/$name.ko" "$snap_dir/$name/$name.ko" "$dir/$name/$name.ko" "$pair_dir/$name.ko" \
            "$pair_dir/$name.ko.gz" "$pair_dir/$name.ko.xz" "$pair_dir/$name.ko.zst" \
            "$candidate_dir/$name.ko" || return 1
        save_module_parameters "$name" "$work/$name" || return 1
    done
    if [ "$(activation_identity "$core")" != "$instance" ]; then
        echo "ABORT: the loaded core changed during the activation snapshot." >&2
        return 1
    fi
    printf '%s\n' "$instance" > "$work/core-instance" || return 1
    gen_name=$(basename -- "$work") || return 1
    ln -s -- "$gen_name" "$link_tmp" || return 1
    mv -fT -- "$link_tmp" "$dir/current" || return 1
    trap - EXIT
    if [ -n "$prev_gen" ] && [ "$prev_gen" != "$gen_name" ]; then
        rm -rf -- "$dir/$prev_gen"
    fi
    for stale in "$dir"/snapshot.*; do
        [ -d "$stale" ] || continue
        [ "$(basename -- "$stale")" = "$gen_name" ] || rm -rf -- "$stale"
    done
    rm -rf -- "$dir"/parameter.* "$dir/core-build-id" "$dir/core-instance" "$dir/nvidia_rs.ko" \
        "$dir/retention-build-id" "$dir/nvidia_rs_dma_retention.ko" "$dir/no-core" "$dir/no-retention" \
        "$dir/retention-parameters"
    for name in $(nvdriver_companion_modules); do
        rm -rf -- "$dir/$name"
    done
)

save_module_parameters() (
    for parameter in "/sys/module/$1"/parameters/*; do
        [ -r "$parameter" ] || continue
        cp -- "$parameter" "$2/parameter.${parameter##*/}" || return 1
    done
)

save_retention_image() (
    dir=$1 pair_dir=$2 work=$3
    snap_dir=$(activation_snapshot_root "$dir") || return 1
    name=nvidia_rs_dma_retention
    save_matching_module_image "$name" "$work/retention-build-id" "$work/$name.ko" \
        "$snap_dir/$name.ko" "$dir/$name.ko" "$pair_dir/$name.ko" "$pair_dir/$name.ko.gz" \
        "$pair_dir/$name.ko.xz" "$pair_dir/$name.ko.zst" "kernel-open/$name.ko" "${4:-}"
)

save_loaded_retention() (
    retention=/sys/module/nvidia_rs_dma_retention
    if [ -d "$retention" ]; then
        require_loaded_module_build_id nvidia_rs_dma_retention || return 1
        cp -- "$retention/notes/.note.gnu.build-id" "$3/retention-build-id" || return 1
        save_retention_image "$@" || return 1
        mkdir "$3/retention-parameters" || return 1
        save_module_parameters nvidia_rs_dma_retention "$3/retention-parameters"
    else
        touch "$3/no-retention"
    fi
)

save_matching_module_image() (
    name=$1 note=$2 destination=$3
    shift 3
    installed=$(modinfo -n "$name" 2>/dev/null) || installed=
    for module in "$installed" "$@"; do
        [ -f "$module" ] || continue
        copy_module_image "$module" "$destination" || continue
        if module_matches_build_id "$destination" "$note"; then
            return 0
        fi
    done
    echo "ABORT: No on-disk $name module matches the loaded build ID." >&2
    return 1
)

restore_saved_retention() (
    dir=$1 replace=$2
    snap=$(activation_snapshot_root "$dir") || return 1
    sysfs=/sys/module/nvidia_rs_dma_retention
    if [ -f "$snap/no-retention" ]; then
        [ -d "$sysfs" ] || return 0
        [ "$replace" = 1 ] || return 1
        remove_introduced_retention "$dir/replacement/nvidia_rs_dma_retention.ko"
        return
    fi
    if cmp -s "$snap/retention-build-id" "$sysfs/notes/.note.gnu.build-id"; then
        if [ "$replace" = 1 ]; then
            with_saved_module_parameters "$snap/retention-parameters" "" "" apply_retention_policy || return
        fi
    else
        [ "$replace" = 1 ] || return 1
        retention=$snap/nvidia_rs_dma_retention.ko
        [ -f "$retention" ] && module_matches_build_id "$retention" "$snap/retention-build-id" || return 1
        with_saved_module_parameters "$snap/retention-parameters" "" "" prepare_dma_retention_with_policy restore "$retention" || return
        cmp -s "$snap/retention-build-id" "$sysfs/notes/.note.gnu.build-id" || return 1
    fi
    saved_module_parameters_match "$snap/retention-parameters" nvidia_rs_dma_retention ||
        { echo "ABORT: the loaded DMA retention policy differs from the snapshot." >&2; return 1; }
)

verify_retention_rollback_snapshot() (
    dir=$1
    snap=$(activation_snapshot_root "$dir") || return 1
    if restore_saved_retention "$dir" 0 &&
        { [ -f "$snap/no-retention" ] ||
            module_matches_build_id "$snap/nvidia_rs_dma_retention.ko" "$snap/retention-build-id"; }; then
        return 0
    fi
    echo "ABORT: cannot verify the saved DMA retention state and rollback image." >&2
    return 1
)

restore_saved_desktop_modules() (
    snap=$(activation_snapshot_root "$1") || return 1
    for name in $(nvdriver_companion_modules); do
        [ -d "$snap/$name" ] && [ ! -d "/sys/module/$name" ] || continue
        if ! restore_saved_module "$snap/$name" "$name" ""; then
            echo "ABORT: rollback incomplete; could not restore $name." >&2
            return 1
        fi
    done
)

saved_module_parameter_names() (
    for parameter in "$1"/parameter.*; do
        [ -f "$parameter" ] || continue
        name=${parameter##*/parameter.}
        case "$name" in sriov_reveal_armed|"${2%%=*}"|"${3%%=*}") continue ;; esac
        printf '%s\n' "$name"
    done
)

saved_module_parameters_match() (
    names=$(saved_module_parameter_names "$1" "${3:-}" "${4:-}") || return
    for name in $names; do
        cmp -s "$1/parameter.$name" "/sys/module/$2/parameters/$name" || return 1
    done
    if [ -n "${4:-}" ]; then
        read_module_parameter "/sys/module/$2/parameters/${4%%=*}" || return
        [ "$parameter_value" = "${4#*=}" ] || return 1
    fi
)

read_module_parameter() {
    parameter_value=$(cat "$1" && printf '.') || return
    parameter_value=${parameter_value%.}
    parameter_value=${parameter_value%'
'}
}

with_saved_module_parameters() (
    dir=$1 override=$2 target=$3
    shift 3
    names=$(saved_module_parameter_names "$dir" "$override" "$target") || return
    for name in $names; do
        read_module_parameter "$dir/parameter.$name" || return
        [ "$parameter_value" = '(null)' ] || set -- "$@" "$name=$parameter_value"
    done
    [ -z "$override" ] || set -- "$@" "$override"
    [ -z "$target" ] || set -- "$@" "$target"
    "$@"
)

restore_saved_module() {
    with_saved_module_parameters "$1" "$3" "${4:-}" insmod_with_supported_nvdriver_args "$1/$2.ko"
}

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

desktop_boot_uses_module_payload() {
    [ -f "$1" ] && grep -Fxq '# nvdriver desktop boot payload v1' "$1"
}

stage_nvdriver_companions() (
    dest=$1
    shift
    install -m 0644 "$@" "$dest/" || return
    for file do
        cmp -- "$file" "$dest/${file##*/}" || return
    done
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

retention_has_refcount() (
    read -r refs < /sys/module/nvidia_rs_dma_retention/refcnt || return 1
    [ "$refs" = "$1" ] || return 2
)

remove_introduced_retention() {
    if [ -z "$1" ] || ! running_module_matches_build nvidia_rs_dma_retention "$1"; then
        echo "ABORT: loaded DMA retention module does not match the replacement image." >&2
        return 1
    fi
    if ! retention_has_refcount 0; then
        echo "ABORT: cannot remove DMA retention without a zero reference count." >&2
        return 1
    fi
    rmmod nvidia_rs_dma_retention
}

activation_modprobe_config() {
    if ! modprobe -c; then
        echo "ABORT: nvdriver requires modprobe with configuration dump support (-c)." >&2
        return 1
    fi
}

configured_retention_policy() (
    config=$(activation_modprobe_config) || return
    options=$(printf '%s\n' "$config" | awk '
        $1 == "options" && $2 ~ /^nvidia[-_]rs[-_]dma[-_]retention$/ {
            for (i = 3; i <= NF; i++) print $i
        }
    ') || return
    policy=
    set -f
    for option in $options "$@"; do
        case "$option" in \"*\") option=${option#\"}; option=${option%\"} ;; esac
        case "$option" in
            retained[_-]dma[_-]flr=*) value=${option#*=} ;;
            *) echo "ABORT: unsupported DMA retention option ${option%%=*}." >&2; return 1 ;;
        esac
        case "$value" in \"*\") value=${value#\"}; value=${value%\"} ;; esac
        if [ -n "$value" ] && { [ "${#value}" -ne 12 ] ||
            ! printf '%s\n' "$value" | LC_ALL=C grep -Eq '^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$'; }; then
            echo "ABORT: retained_dma_flr requires a PCI address or an empty value." >&2
            return 1
        fi
        policy="retained_dma_flr=$value"
    done
    [ -z "$policy" ] || printf '%s\n' "$policy"
)

apply_retention_policy() (
    [ "$#" -gt 0 ] || return 0
    if [ "$#" -ne 1 ] || [ "${1%%=*}" != retained_dma_flr ]; then
        echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2
        return 1
    fi
    parameter=/sys/module/nvidia_rs_dma_retention/parameters/retained_dma_flr
    value=${1#*=}
    read_module_parameter "$parameter" || return
    [ "$parameter_value" != "$value" ] || return 0
    printf '%s\000' "$value" | tee "$parameter" >/dev/null || return
    read_module_parameter "$parameter" || return
    [ "$parameter_value" = "$value" ]
)

prepare_dma_retention() (
    mode=$1 staged=$2
    shift 2
    policy=$(configured_retention_policy "$@") || return
    set --
    [ -z "$policy" ] || set -- "$policy"
    prepare_dma_retention_with_policy "$mode" "$staged" "$@"
)

prepare_dma_retention_with_policy() (
    mode=$1 staged=$2
    shift 2
    if [ ! -f "$staged" ] || [ ! -r "$staged" ]; then
        echo "ABORT: cannot read staged nvidia_rs_dma_retention module $staged." >&2
        return 1
    fi
    sysfs=/sys/module/nvidia_rs_dma_retention
    if [ -d "$sysfs" ]; then
        if running_module_matches_build nvidia_rs_dma_retention "$staged"; then
            case "$mode" in preflight|dependency) return 0 ;; esac
            apply_retention_policy "$@"
            return
        elif [ "$?" -ne 1 ]; then
            echo "ABORT: could not compare loaded nvidia_rs_dma_retention build ID with $staged." >&2
            return 1
        fi
        replaceable_refs=0
        if [ "$mode" = preflight ] && [ -e "$sysfs/holders/nvidia_rs" ]; then
            replaceable_refs=1
        fi
        refcount_status=0
        retention_has_refcount "$replaceable_refs" || refcount_status=$?
        [ "$refcount_status" -ne 1 ] || return 1
        if [ "$refcount_status" -eq 2 ]; then
            if [ "$mode" = preflight ]; then
                echo "Activation of nvidia_rs.ko and nvidia_rs_dma_retention.ko is deferred." \
                    "nvidia_rs_dma_retention is pinned." >&2
            else
                echo "ABORT: nvidia_rs_dma_retention is pinned and cannot be replaced." >&2
            fi
            return 2
        fi
        if [ "$mode" = preserve ] || [ "$mode" = dependency ]; then
            echo "ABORT: use tools/dev_reload.sh to replace the loaded DMA retention module with rollback." >&2
            return 1
        fi
        [ "$mode" = preflight ] && return 0
        rmmod nvidia_rs_dma_retention || return 1
    fi
    if [ "$mode" != preflight ]; then
        insmod_with_supported_nvdriver_args "$staged" "$@"
    fi
)

activation_root() {
    if [ "${activation_via_sudo:-0}" = 1 ]; then
        sudo "$@"
    else
        "$@"
    fi
}

activation_identity() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        stat -c '%d:%i' -- "$1"
    else
        printf '%s\n' -
    fi
}

activation_loader() {
    activation_root sh "${activation_tools_dir:-tools}/load_nvdriver_module.sh" --locked "$@"
}

activation_verify_kmod_softdeps() {
    local type pattern rest module
    while read -r type pattern rest; do
        [ "$type" = softdep ] || continue
        for module in nvidia_rs nvidia_rs_dma_retention; do
            case "$module" in
                $pattern)
                    echo "ABORT: the managed loader cannot honor modprobe soft dependencies for $module ($pattern)." >&2
                    return 1 ;;
            esac
        done
    done
}

activation_verify_kmod_selection() (
    local member expected selected plan action path rest config
    config=$(activation_modprobe_config) || return
    activation_verify_kmod_softdeps <<CONFIG || return
$config
CONFIG
    for member in nvidia_rs nvidia_rs_dma_retention; do
        expected=$(dma_retention_pair_member "$1" "$member") || return
        selected=$(modinfo -n "$member") || return
        if [ ! "$expected" -ef "$selected" ]; then
            echo "ABORT: kmod selects $selected instead of $expected." >&2
            return 1
        fi
    done
    plan=$(modprobe --show-depends nvidia_rs) || return
    while read -r action path rest; do
        [ "$action" = insmod ] || continue
        case "${path##*/}" in
            nvidia_rs.ko|nvidia_rs.ko.*) member=nvidia_rs ;;
            nvidia_rs_dma_retention.ko|nvidia_rs_dma_retention.ko.*) member=nvidia_rs_dma_retention ;;
            *) continue ;;
        esac
        expected=$(dma_retention_pair_member "$1" "$member") || return
        if [ ! "$expected" -ef "$path" ]; then
            echo "ABORT: kmod plans to insert $path instead of $expected." >&2
            return 1
        fi
    done <<PLAN
$plan
PLAN
)

activation_new_identity() {
    activation_id=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n') || return
    restore_activation_id=restore-$activation_id
}

activation_pending_workspace() {
    local owner=$1 record profile workspace pid instance current
    record=$(activation_root cat "$nvdriver_activation_pending") || return
    if [ -z "$record" ]; then
        profile=install
        workspace=/run/nvdriver-core-rollback
    else
        read -r profile pid instance workspace <<RECORD
$record
RECORD
        if [ -n "$pid" ] && [ "$pid" != "$$" ]; then
            current=$(activation_identity "/proc/$pid") || return
            if [ "$current" = "$instance" ]; then
                echo "ABORT: an nvdriver activation is still running." >&2
                return 1
            fi
        fi
    fi
    if [ "$profile" != "$owner" ]; then
        case "$profile" in
            install) echo "ABORT: an interrupted ./install.sh activation is pending; rerun ./install.sh to recover it first." >&2 ;;
            dev-reload) echo "ABORT: an interrupted development reload is pending; rerun tools/dev_reload.sh." >&2 ;;
            stage1) echo "ABORT: an interrupted Stage 1 reload is pending; rerun tools/reload_stage1.sh." >&2 ;;
            *) echo "ABORT: unrecognized nvdriver activation owner." >&2 ;;
        esac
        return 1
    fi
    case "$workspace" in
        /*) printf '%s\n' "$workspace" ;;
        *) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;;
    esac
}

activation_configure_journal() {
    restore_dir=$1
    activation_owner=${2:-install}
    activation_pending=$nvdriver_activation_pending
    binding_snapshot=$restore_dir/pci-bindings
    alias_snapshot=$restore_dir/device-aliases
    installation_snapshot=$restore_dir/module-installation
    dependency_restore_pending=$restore_dir/depmod-pending
    disk_rollback_done=$restore_dir/disk-rollback-done
    restored_core_snapshot=$restore_dir/restored-core-instance
    legacy_restore_pending=$restore_dir/legacy-restore-pending
    configuration_snapshot=$restore_dir/configuration
    stock_modules_snapshot=$restore_dir/stock-modules
    journal_version=v3
    journal_kind=activation
}

activation_begin_journal() {
    if [ "$stage_dir" != - ]; then
        previous_identity=$(activation_identity "$INSTALL_DIR") || return
        staged_identity=$(activation_identity "$stage_dir") || return
    else
        previous_identity=-
        staged_identity=-
    fi
    if [ "$journal_kind" = disk ]; then
        activation_write_journal ""
    else
        snap_dir=$(activation_snapshot_root "$restore_dir") || return
        previous_core_instance=$(activation_root cat "$snap_dir/core-instance") || return
        activation_new_identity || return
        activation_write_journal "$previous_core_instance $activation_id $restore_activation_id"
    fi
}

activation_stage_transaction() {
    activation_begin_journal || return
    if [ "$journal_kind" = activation ]; then
        activation_check_previous_core || return
    fi
    activation_publish_files || return
    "$@"
}

activation_check_previous_core() {
    if [ "$previous_core_instance" = - ]; then
        [ ! -d /sys/module/nvidia_rs ] && return 0
    elif activation_previous_core_is_loaded; then
        return 0
    fi
    echo "ABORT: the loaded core differs from the activation snapshot." >&2
    return 1
}

activation_binding_identity() {
    stat -Lc '%d:%i' -- "$1"
}

activation_verify_binding() {
    local bdf=$1 expected=$2 path=${3:-/sys/bus/pci/devices/$1} current
    if ! current=$(activation_binding_identity "$path" 2>/dev/null) ||
        [ "$current" != "$expected" ]; then
        echo "ABORT: the PCI function at $bdf differs from the rollback snapshot." >&2
        return 1
    fi
}

activation_require_bound_binding() {
    local bdf=$1 identity=$2 path=/sys/bus/pci/drivers/nvidia_rs/$1
    if [ ! -e "$path" ]; then
        echo "ABORT: could not restore the nvidia_rs binding for $bdf; the driver did not bind the saved PCI function." >&2
        return 1
    fi
    [ -z "$identity" ] || activation_verify_binding "$bdf" "$identity" "$path"
}

activation_snapshot_bindings() (
    local device
    for device in /sys/bus/pci/drivers/nvidia_rs/????:*:*.*; do
        [ "${device##*/}" != '????:*:*.*' ] || continue
        identity=$(activation_binding_identity "$device") || return
        printf '%s %s\n' "${device##*/}" "$identity"
    done
)

activation_resolve_gpu_bindings() {
    activation_root timeout 5 python3 "${activation_tools_dir:-tools}/read_nvdriver_gpu_minors.py"
}

activation_authorized_bindings() (
    local allowed=$1 target=$2 records bdf identity
    records=$(activation_snapshot_bindings) || return
    while read -r bdf identity; do
        [ -n "$bdf" ] || continue
        case ",$target," in
            ",*,"|*",$bdf,"*) ;;
            *) echo "ABORT: $bdf is outside the recorded replacement binding targets." >&2; return 1 ;;
        esac
        case ",$allowed," in
            *",$bdf,"*) ;;
            *)
                echo "Refusing rollback: rerun with NV_RS_DEV_RELOAD_BDF=$bdf for a single GPU, or authorize all replacement GPUs with NV_RS_DEV_RELOAD_RECOVERY_BDFS." >&2
                return 1 ;;
        esac
    done <<RECORD
$records
RECORD
    [ -z "$records" ] || printf '%s\n' "$records"
)

activation_unbind_replacement() (
    local records=$1 unbind=$2 bdf identity
    while read -r bdf identity; do
        [ -n "$bdf" ] || continue
        activation_core_has_id "$activation_id" || return
        activation_verify_binding "$bdf" "$identity" "/sys/bus/pci/drivers/nvidia_rs/$bdf" || return
        "$unbind" "$bdf" || return
    done <<RECORD
$records
RECORD
)

activation_snapshot_aliases() {
    activation_root bash "${activation_tools_dir:-tools}/bind_dev_nodes.sh" --list-bound
}

activation_bind_aliases() {
    local mode=$1
    shift
    [ "$#" -gt 0 ] || return 0
    activation_root bash "${activation_tools_dir:-tools}/bind_dev_nodes.sh" "$mode" --only "$@"
}

activation_unbind_current_aliases() (
    local aliases
    aliases=$(activation_snapshot_aliases) || return
    set -f
    activation_bind_aliases --unbind $aliases
)

activation_restore_alias_snapshot() (
    local aliases alias native_alias=${1:-}
    aliases=$(activation_root cat "$alias_snapshot") || return
    set -f
    set --
    for alias in $aliases; do
        [ "$alias" = "$native_alias" ] || set -- "$@" "$alias"
    done
    activation_bind_aliases --bind "$@"
)

activation_write_journal() {
    activation_root rm -f "$dependency_restore_pending" "$disk_rollback_done" \
        "$restored_core_snapshot" "$legacy_restore_pending" || return
    printf '%s\n' "$journal_version $journal_kind $stage_dir $staged_identity $previous_identity${1:+ $1}" |
        activation_root tee "$installation_snapshot" >/dev/null || return
    if [ "$activation_owner" = install ]; then
        activation_root touch "$activation_pending"
    else
        local process
        process=$(activation_identity "/proc/$$") || return
        local pending_file=$activation_pending.$$
        printf '%s %s %s %s\n' "$activation_owner" "$$" "$process" "$restore_dir" |
            activation_root tee "$pending_file" >/dev/null || return
        activation_root mv -f -- "$pending_file" "$activation_pending"
    fi
}

activation_read_journal() {
    local journal
    journal=$(activation_root cat "$installation_snapshot") || return
    journal_kind=activation
    case "$journal" in
        v3\ *)
            read -r journal_version journal_kind stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$journal
RECORD
            if [ "$journal_kind" = disk ] && [ -z "$previous_core_instance" ]; then
                case "$stage_dir" in
                    /*) printf '%s %s\n' "$staged_identity" "$previous_identity" |
                        LC_ALL=C grep -Eq '^[0-9]+:[0-9]+ (-|[0-9]+:[0-9]+)$' && return 0 ;;
                esac
            fi
            ;;
        v2\ *)
            read -r journal_version stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$journal
RECORD
            ;;
        /*)
            journal_version=v1
            read -r stage_dir staged_identity previous_identity previous_core_instance \
                activation_id restore_activation_id <<RECORD
$journal
RECORD
            restore_activation_id=${restore_activation_id:-restore-$activation_id}
            ;;
        *) journal_version=unknown ;;
    esac
    if [ "$journal_version" = unknown ] || [ "$journal_kind" != activation ] ||
        [ "${#activation_id}" -ne 32 ] || [ "$restore_activation_id" != "restore-$activation_id" ] ||
        ! printf '%s\n' "$activation_id" | LC_ALL=C grep -Eq '^[0-9a-f]{32}$'; then
        echo "ABORT: unrecognized nvdriver activation journal." >&2
        return 1
    fi
}

activation_restore_files() {
    local live_identity displaced_identity
    [ "$stage_dir" != - ] || return 0
    live_identity=$(activation_identity "$INSTALL_DIR") || return
    displaced_identity=$(activation_identity "$stage_dir") || return
    if [ "$live_identity" = "$staged_identity" ] && [ "$displaced_identity" = "$previous_identity" ]; then
        activation_root touch "$dependency_restore_pending" || return
        exchange_module_directories "$INSTALL_DIR" "$stage_dir" activation_root || {
            echo "ABORT: could not restore the previous installation at $stage_dir." >&2
            return 1
        }
    elif [ "$live_identity" != "$previous_identity" ] || [ "$displaced_identity" != "$staged_identity" ]; then
        echo "ABORT: cannot identify the previous and staged installations at $INSTALL_DIR and $stage_dir." >&2
        return 1
    elif ! activation_root test -e "$dependency_restore_pending"; then
        return 0
    fi
    if ! activation_refresh_dependencies; then
        echo "ABORT: could not refresh module dependencies after rollback. Preserving $stage_dir." >&2
        return 1
    fi
}

activation_publish_files() {
    [ "$stage_dir" != - ] || return 0
    exchange_module_directories "$stage_dir" "$INSTALL_DIR" activation_root || return
    activation_refresh_dependencies
}

activation_refresh_dependencies() {
    [ -z "${activation_kernel_release:-}" ] || activation_root depmod -a "$activation_kernel_release"
}

activation_commit() {
    if [ "$#" -gt 0 ]; then
        "$@" || return
    fi
    activation_root rm -f "$activation_pending"
}

activation_core_has_id() {
    local loaded_id
    [ -n "$1" ] || return 1
    loaded_id=$(activation_root cat /sys/module/nvidia_rs/parameters/activation_id 2>/dev/null) || return
    [ "$loaded_id" = "$1" ]
}

activation_remove_replacement() {
    if ! activation_core_has_id "$activation_id"; then
        echo "ABORT: the loaded nvidia_rs core was not activated by this ${activation_label:-install}; unload it, then retry." >&2
        if activation_root test -f "$legacy_restore_pending"; then
            echo "A legacy core restore was in progress. See interrupted rollback in docs/INSTALL.md." >&2
        fi
        return 1
    fi
    "$@"
}

activation_previous_core_is_loaded() {
    local instance override= target=
    local snap_dir
    snap_dir=$(activation_snapshot_root "$restore_dir") || return
    activation_root cmp -s "$snap_dir/core-build-id" /sys/module/nvidia_rs/notes/.note.gnu.build-id || return
    instance=$(activation_identity /sys/module/nvidia_rs) || return
    if activation_core_has_id "$restore_activation_id"; then
        override=activation_id
        target=${activation_restore_target:-}
    elif [ "$instance" != "$previous_core_instance" ] || activation_root test -f "$legacy_restore_pending"; then
        activation_root grep -Fxq -- "$instance" "$restored_core_snapshot" 2>/dev/null || return 1
        target=${activation_restore_target:-}
    fi
    activation_loader --check-saved-core-options "$restore_dir" "$override" "$target"
}

activation_record_replacement() {
    local dir=$1 image=$2
    local saved=$dir/replacement/nvidia_rs_dma_retention.ko
    if [ "$saved" -ef "$image" ]; then
        return 0
    fi
    activation_root install -d -m 0700 "$dir/replacement" || return
    activation_root cp -- "$image" "$saved"
}

activation_preflight_retention() (
    local snapshot=$1 image=$2 policy
    activation_record_replacement "$snapshot" "$image" || return
    policy=$(configured_retention_policy) || return
    printf '%s\n' "$policy" > "$snapshot/replacement/retention-policy" || return
    prepare_dma_retention_with_policy preflight "$snapshot/replacement/nvidia_rs_dma_retention.ko" ${policy:+"$policy"}
)

activation_load_recorded_retention() (
    local snapshot=$1 policy
    policy=$(cat "$snapshot/replacement/retention-policy") || return
    prepare_dma_retention_with_policy load "$snapshot/replacement/nvidia_rs_dma_retention.ko" ${policy:+"$policy"}
)

activation_restore_snapshot() {
    local override= snap_dir
    snap_dir=$(activation_snapshot_root "$restore_dir") || return
    if activation_root test -f "$snap_dir/no-core"; then
        activation_loader --recover-pair "$restore_dir"
        return
    fi
    if [ -d /sys/module/nvidia_rs ]; then
        activation_previous_core_is_loaded || return
        activation_loader --recover-pair "$restore_dir"
        return
    fi
    if activation_root test -f "$snap_dir/parameter.activation_id"; then
        override="activation_id=$restore_activation_id"
    else
        activation_root touch "$legacy_restore_pending" || return
    fi
    activation_loader --recover-pair "$restore_dir" "$override" "${activation_restore_target:-}" || return
    if [ -z "$override" ]; then
        activation_identity /sys/module/nvidia_rs |
            activation_root tee "$restored_core_snapshot" >/dev/null || return
    fi
    if ! activation_previous_core_is_loaded; then
        echo "ABORT: recovery incomplete; the loaded nvidia_rs core differs from the saved activation." >&2
        return 1
    fi
}

activation_recover_disk() {
    if activation_root test -f "$disk_rollback_done"; then
        return 0
    fi
    activation_restore_files && activation_restore_configuration &&
        activation_root touch "$disk_rollback_done"
}

activation_recover_devices() {
    local verify_bindings=$1 teardown=$2 restore_devices=$3
    "$verify_bindings" || return
    if [ -d /sys/module/nvidia_rs ] && ! activation_previous_core_is_loaded; then
        activation_remove_replacement "$teardown" || return
    fi
    "$verify_bindings" || return
    activation_restore_snapshot || return
    "$restore_devices"
}

activation_recover() {
    activation_recover_disk || return
    [ "$journal_kind" = disk ] || activation_recover_devices "$@"
}

activation_reload_udev_rules() (
    local records bdf identity device
    activation_root udevadm control --reload-rules || return
    [ "$1" = activation ] || return 0
    activation_root udevadm trigger --settle --action=add --subsystem-match=misc --sysname-match='nvidia-rs-*' || return
    records=$(activation_snapshot_bindings) || return
    while read -r bdf identity; do
        [ -n "$bdf" ] || continue
        device=$(readlink -f "/sys/bus/pci/drivers/nvidia_rs/$bdf") || return
        activation_root udevadm trigger --settle --action=add --subsystem-match=drm --parent-match="$device" \
            --sysname-match='card[0-9]*' --sysname-match='renderD[0-9]*' || return
    done <<RECORD
$records
RECORD
)

activation_stock_module_order() {
    printf '%s\n' nvidia nvidia_uvm nvidia_modeset nvidia_drm
}

activation_snapshot_stock() (
    [ "$1" = 1 ] || return 0
    local loaded module
    loaded=$(lsmod) || return
    for module in $(activation_stock_module_order); do
        if printf '%s\n' "$loaded" | grep -q "^$module "; then
            printf '%s\n' "$module"
        fi
    done
)

activation_unload_stock() (
    local module modules
    modules=$(activation_root cat "$stock_modules_snapshot") || return
    set --
    for module in $modules; do set -- "$module" "$@"; done
    for module do
        activation_root rmmod "$module" || echo "WARN: stock $module could not be removed." >&2
    done
)

activation_restore_stock() (
    local module modules loaded dependency probe_status status=0
    activation_root test -f "$stock_modules_snapshot" || return 0
    modules=$(activation_root cat "$stock_modules_snapshot") || return
    loaded=$(lsmod) || return
    for module in $(activation_stock_module_order); do
        printf '%s\n' "$modules" | grep -Fxq "$module" || continue
        if printf '%s\n' "$loaded" | grep -q "^$module "; then continue; fi
        dependency=
        case "$module" in
            nvidia_uvm|nvidia_modeset) dependency=nvidia ;;
            nvidia_drm) dependency=nvidia_modeset ;;
        esac
        if [ -n "$dependency" ] && ! printf '%s\n' "$loaded" | grep -q "^$dependency "; then
            echo "ABORT: recovery could not restore stock module $module without $dependency." >&2
            status=1
            continue
        fi
        probe_status=0
        activation_root modprobe --ignore-install "$module" || probe_status=$?
        loaded=$(lsmod) || return
        if [ "$probe_status" -ne 0 ] || ! printf '%s\n' "$loaded" | grep -q "^$module "; then
            echo "ABORT: recovery could not restore stock module $module (modprobe status $probe_status)." >&2
            status=1
        fi
    done
    return "$status"
)

activation_save_configuration() {
    local path=$1
    activation_root install -d -m 0700 "$configuration_snapshot" || return
    if activation_root test -f "$configuration_snapshot/paths" &&
        activation_root grep -Fxq -- "$path" "$configuration_snapshot/paths"; then
        return 0
    fi
    if activation_root test -e "$path" || activation_root test -L "$path"; then
        activation_root cp -a --parents -- "$path" "$configuration_snapshot" || return
    fi
    printf '%s\n' "$path" | activation_root tee -a "$configuration_snapshot/paths" >/dev/null
}

activation_write_configuration() {
    local target
    target=$(activation_root readlink -f -- "$1") || return
    activation_save_configuration "$target" || return
    activation_root tee "$target" >/dev/null
}

activation_install_configuration() {
    local mode=$1 source=$2 path=$3
    activation_save_configuration "$path" || return
    activation_root install -m "$mode" "$source" "$path"
}

activation_restore_configuration() {
    local paths path reload_systemd=0
    if ! activation_root test -f "$configuration_snapshot/paths"; then
        return 0
    fi
    paths=$(activation_root cat "$configuration_snapshot/paths") || return
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        if activation_root test -e "$configuration_snapshot$path" ||
            activation_root test -L "$configuration_snapshot$path"; then
            activation_root cp -a --remove-destination -- "$configuration_snapshot$path" "$path" || return
        else
            activation_root rm -f -- "$path" || return
        fi
        case "$path" in
            /etc/systemd/system/*|/run/systemd/system/*|/usr/lib/systemd/system/*) reload_systemd=1 ;;
        esac
    done <<RECORD
$paths
RECORD
    if [ "$reload_systemd" -eq 1 ]; then
        activation_root systemctl daemon-reload
    fi
}

activation_stage_reload_pair() (
    core=$1 destination=$2
    retention=$(dirname -- "$core")/nvidia_rs_dma_retention.ko
    if [ ! -r "$retention" ]; then
        echo "ABORT: cannot read staged nvidia_rs_dma_retention module $retention." >&2
        return 1
    fi
    mkdir -- "$destination" || return
    cp -- "$core" "$retention" "$destination/"
)

activation_restore_pair() (
    dir=$1 override=${2:-} target=${3:-}
    snap=$(activation_snapshot_root "$dir") || return 1
    if [ -f "$snap/core-build-id" ] && [ ! -d /sys/module/nvidia_rs ]; then
        module=$snap/nvidia_rs.ko
        if ! module_matches_build_id "$module" "$snap/core-build-id" ||
            ! restore_saved_retention "$dir" 1 ||
            ! restore_saved_module "$snap" nvidia_rs "$override" "$target"; then
            echo "ABORT: the previous module pair could not be restored. The nvidia_rs core is unloaded." >&2
            return 1
        fi
        echo "ABORT: activation refused; previous nvidia_rs core restored." >&2
    else
        restore_saved_retention "$dir" 1
    fi
)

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

activation_activate_snapshot() (
    snapshot=$1 module=$2
    shift 2
    verify_retention_rollback_snapshot "$snapshot" || return
    activation_activate_recorded_core "$snapshot" "$module" "$@"
)

activation_activate_recorded_core() (
    snapshot=$1 module=$2
    shift 2
    load_core_dependencies "$module" || return
    activation_load_recorded_retention "$snapshot" || return
    insmod_with_supported_nvdriver_args "$module" "$@"
)

activation_load_staged() (
    tool_dir=$1 mode=$2
    shift 2
    snapshot=${NVDRIVER_ACTIVATION_SNAPSHOT:-}
    if [ "${1:-}" = --rollback-snapshot ]; then
        snapshot=$2
        verify_retention_rollback_snapshot "$snapshot" || return
        shift 2
    elif [ -n "$snapshot" ]; then
        running_module_matches_build nvidia_rs_dma_retention "$snapshot/replacement/nvidia_rs_dma_retention.ko" || return
    fi
    module=$(dma_retention_pair_member "$tool_dir" nvidia_rs) || return
    retention=$(dma_retention_pair_member "$tool_dir" nvidia_rs_dma_retention) || return
    pair_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvdriver-pair.XXXXXX") || return
    trap 'rm -rf "$pair_dir"' EXIT
    copy_verified_dma_retention_pair "$tool_dir" "$pair_dir" "${module##*/}" "${retention##*/}" || return
    module=$pair_dir/${module##*/}
    retention=$pair_dir/${retention##*/}
    if [ -n "$snapshot" ]; then
        retention_image=$retention
        case "$retention_image" in
            *.ko.gz|*.ko.xz|*.ko.zst)
                retention_image=$pair_dir/nvidia_rs_dma_retention.ko
                copy_module_image "$retention" "$retention_image" || return
                ;;
        esac
        if ! cmp -s -- "$retention_image" "$snapshot/replacement/nvidia_rs_dma_retention.ko"; then
            echo "ABORT: the staged DMA retention image differs from the activation record." >&2
            return 1
        fi
        if [ "$mode" = --retention ]; then
            activation_load_recorded_retention "$snapshot"
            return
        fi
        activation_activate_recorded_core "$snapshot" "$module" "$@"
        return
    fi
    if [ "$mode" = --retention ]; then
        prepare_dma_retention dependency "$retention" "$@"
    else
        load_core_dependencies "$module" || return
        activate_dma_retention_pair_preserving "$retention" insmod_with_supported_nvdriver_args "$module" "$@"
    fi
)

activation_load_from_path() (
    module=$1
    shift
    retention=$(dirname -- "$module")/nvidia_rs_dma_retention.ko
    load_core_dependencies "$module" || return
    activate_dma_retention_pair_preserving "$retention" insmod "$module" "$@"
)

nvdriver_activation_pending=/run/nvdriver-activation.pending

acquire_dma_retention_lock() {
    lock=/run/nvdriver-dma-retention.lock
    (umask 077; : >> "$lock") && chmod 0600 "$lock" || return 1
    exec 8< "$lock"
    attempts=10
    until flock -x -n 8; do
        if [ "$attempts" -eq 0 ]; then
            echo "ABORT: could not acquire the nvdriver activation lock." >&2
            exec 8<&-
            return 1
        fi
        attempts=$((attempts - 1))
        sleep 1
    done
    if [ "${1:-}" != --recovery ] && [ -e "$nvdriver_activation_pending" ]; then
        activation_pending_workspace loader >/dev/null || :
        exec 8<&-
        return 1
    fi
}

acquire_sudo_dma_retention_lock() {
    sudo sh -c ':' || return 1
    lock_channels=$(mktemp -d) || return 1
    if ! mkfifo "$lock_channels/hold" "$lock_channels/ready"; then
        rm -rf "$lock_channels"
        return 1
    fi
    exec 8<> "$lock_channels/hold"
    (
        sudo -n sh -c '
            . "$1"
            acquire_dma_retention_lock "$2" || exit 1
            printf "locked\n"
            cat >/dev/null
        ' sh "$PWD/tools/dma_retention_module.sh" "${1:-}"
    ) < "$lock_channels/hold" > "$lock_channels/ready" 8>&- &
    lock_holder_pid=$!
    exec 9< "$lock_channels/ready"
    rm -rf "$lock_channels"
    if IFS= read -r lock_ready <&9 && [ "$lock_ready" = locked ]; then
        exec 9<&-
        return 0
    fi
    exec 9<&-
    release_sudo_dma_retention_lock
    return 1
}

release_sudo_dma_retention_lock() {
    exec 8>&-
    wait "$lock_holder_pid"
}

with_dma_retention_lock() (
    acquire_dma_retention_lock || return 1
    "$@"
)

load_dma_retention_pair() {
    with_dma_retention_lock activate_dma_retention_pair "$@"
}

activate_dma_retention_pair() (
    retention=$1
    shift
    activate_dma_retention_pair_transaction load "$retention" "$@"
)

activate_dma_retention_pair_preserving() (
    activate_dma_retention_pair_transaction preserve "$@"
)

activate_dma_retention_pair_transaction() (
    mode=$1
    shift
    retention=$1
    shift
    sysfs=/sys/module/nvidia_rs_dma_retention
    policy=$(configured_retention_policy) || return
    instance=
    previous_policy=
    if [ -d "$sysfs" ]; then
        instance=$(stat -c '%d:%i' -- "$sysfs") || return
        if [ -n "$policy" ] && [ -e "$sysfs/parameters/retained_dma_flr" ]; then
            read_module_parameter "$sysfs/parameters/retained_dma_flr" || return
            previous_policy="retained_dma_flr=$parameter_value"
        fi
    fi

    activation_status=0
    prepared=0
    if prepare_dma_retention_with_policy "$mode" "$retention" ${policy:+"$policy"}; then
        prepared=1
        "$@" || activation_status=$?
    else
        activation_status=$?
    fi
    [ "$activation_status" -ne 0 ] || return 0
    if [ -z "$instance" ] && [ "$prepared" -eq 1 ]; then
        remove_introduced_retention "$retention" ||
            echo "ABORT: could not remove DMA retention after failed core activation." >&2
    elif [ -n "$previous_policy" ] && [ "$previous_policy" != "$policy" ]; then
        if [ "$(stat -c '%d:%i' -- "$sysfs")" != "$instance" ] ||
            ! apply_retention_policy "$previous_policy"; then
            echo "ABORT: could not restore DMA retention policy after failed core activation." >&2
        fi
    fi
    return "$activation_status"
)
