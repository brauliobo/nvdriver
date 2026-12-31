#!/bin/sh
# Foundation helpers for DMA-retention sysfs state, policy, workspace, journal, and locking.

nvdriver_sysfs_module_root=${NVDRIVER_SYSFS_MODULE_ROOT:-/sys/module}
nvdriver_proc_root=${NVDRIVER_PROC_ROOT:-/proc}
nvdriver_activation_pending=${NVDRIVER_ACTIVATION_PENDING:-/run/nvdriver-activation.pending}
nvdriver_dma_retention_lock=${NVDRIVER_DMA_RETENTION_LOCK:-/run/nvdriver-dma-retention.lock}
nvdriver_default_rollback_workspace=${NVDRIVER_DEFAULT_ROLLBACK_WORKSPACE:-/run/nvdriver-core-rollback}
nvdriver_lock_attempts=${NVDRIVER_LOCK_ATTEMPTS:-10}
nvdriver_lock_retry_delay=${NVDRIVER_LOCK_RETRY_DELAY:-1}

activation_root() { if [ "${activation_via_sudo:-0}" = 1 ]; then sudo "$@"; else "$@"; fi; }

activation_identity() { [ -n "${1:-}" ] && activation_root sh -c 'if [ -e "$1" ] || [ -L "$1" ]; then stat -c "%d:%i" -- "$1"; else printf "%s\n" -; fi' _ "$1"; }

nvdriver_companion_modules() { printf '%s\n' nvidia_rs_uvm_bridge nvidia_rs_modeset_bridge nvidia_rs_peermem nvidia_rs_modeset nvidia_rs_drm; }

desktop_boot_uses_module_payload() { [ -f "$1" ] && grep -Fxq '# nvdriver desktop boot payload v1' "$1"; }

require_loaded_module_build_id() {
    [ -r "$nvdriver_sysfs_module_root/$1/notes/.note.gnu.build-id" ] || {
        echo "ABORT: the kernel does not expose the loaded $1 build ID in sysfs." >&2; return 2
    }
}

read_module_parameter() {
    parameter_value=$(activation_root cat -- "$1" && printf '.') || return
    parameter_value=${parameter_value%.}
    parameter_value=${parameter_value%'
'}
}

save_module_parameters() (
    params_dir=$nvdriver_sysfs_module_root/$1/parameters
    [ -d "$2" ] || return 1
    entries=$(activation_root sh -c 'test -d "$1" && test -r "$1" && test -x "$1" && ls -1A -- "$1"' _ "$params_dir") || return 1
    stage=$(mktemp -d "$2/.parameter.stage.XXXXXX") || return 1
    trap 'rm -rf -- "$stage"' EXIT
    printf '%s\n' "$entries" | while IFS= read -r name; do
        [ -n "$name" ] || continue
        activation_root test -r "$params_dir/$name" && activation_root cat -- "$params_dir/$name" > "$stage/parameter.$name" || exit 1
    done || return 1
    for f in "$stage"/parameter.*; do [ -f "$f" ] || continue; mv -f -- "$f" "$2/" || return 1; done
    for f in "$2"/parameter.*; do
        [ -f "$f" ] || continue
        printf '%s\n' "$entries" | grep -Fxq -- "${f##*/parameter.}" || rm -f -- "$f" || return 1
    done
)

saved_module_parameter_names() (
    [ -d "$1" ] && [ -r "$1" ] && [ -x "$1" ] || return 1
    skip_override=${2:-}; skip_override=${skip_override%%=*}
    skip_target=${3:-}; skip_target=${skip_target%%=*}
    for parameter in "$1"/parameter.*; do
        [ -f "$parameter" ] || continue
        name=${parameter##*/parameter.}
        case "$name" in sriov_reveal_armed|"$skip_override"|"$skip_target") continue ;; esac
        printf '%s\n' "$name"
    done
)

saved_module_parameters_match() (
    activation_root test -d "$nvdriver_sysfs_module_root/$2/parameters" || return 1
    names=$(saved_module_parameter_names "$1" "${3:-}" "${4:-}") || return
    for name in $names; do
        read_module_parameter "$1/parameter.$name" || return 1
        saved_value=$parameter_value
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/$name" || return 1
        [ "$saved_value" = "$parameter_value" ] || return 1
    done
    if [ -n "${3:-}" ] && [ "${3%%=*}" != "${4:+${4%%=*}}" ]; then
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/${3%%=*}" || return
        [ "$parameter_value" = "${3#*=}" ] || return 1
    fi
    if [ -n "${4:-}" ]; then
        read_module_parameter "$nvdriver_sysfs_module_root/$2/parameters/${4%%=*}" || return
        [ "$parameter_value" = "${4#*=}" ] || return 1
    fi
)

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

retention_has_refcount() (
    read -r refs < "$nvdriver_sysfs_module_root/nvidia_rs_dma_retention/refcnt" || return 1
    [ "$refs" = "$1" ] || return 2
)

activation_core_has_id() (
    [ -n "${1:-}" ] || return 1
    loaded_id=$(activation_root cat "$nvdriver_sysfs_module_root/nvidia_rs/parameters/activation_id" 2>/dev/null) || return
    [ "$loaded_id" = "$1" ]
)

activation_modprobe_config() {
    if ! modprobe -c; then
        echo "ABORT: nvdriver requires modprobe with configuration dump support (-c)." >&2
        return 1
    fi
}

validate_retention_policy_value() {
    if [ -n "$1" ] && { [ "${#1}" -ne 12 ] ||
        ! printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$'; }; then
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
        if ! validate_retention_policy_value "$value"; then
            echo "ABORT: retained_dma_flr requires a PCI address or an empty value." >&2
            return 1
        fi
        policy="retained_dma_flr=$value"
    done
    [ -z "$policy" ] || printf '%s\n' "$policy"
)

apply_retention_policy() (
    [ "$#" -gt 0 ] || return 0
    case "$#:$1" in
        1:retained_dma_flr=*) value=${1#*=} ;;
        *) echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2; return 1 ;;
    esac
    validate_retention_policy_value "$value" || {
        echo "ABORT: cannot apply the saved DMA retention policy to the running module." >&2; return 1
    }
    parameter=$nvdriver_sysfs_module_root/nvidia_rs_dma_retention/parameters/retained_dma_flr
    read_module_parameter "$parameter" || return
    [ "$parameter_value" != "$value" ] || return 0
    printf '%s\000' "$value" | activation_root tee "$parameter" >/dev/null || return
    read_module_parameter "$parameter" || return
    [ "$parameter_value" = "$value" ]
)

activation_snapshot_root() { [ -n "${1:-}" ] && activation_root sh -c 'if [ -d "$1/current" ]; then printf "%s\n" "$1/current"; else printf "%s\n" "$1"; fi' _ "$1"; }

# shellcheck disable=SC2034
activation_new_identity() {
    _raw_activation_id=$(od -An -N16 -tx1 /dev/urandom) || return
    _new_activation_id=$(printf '%s' "$_raw_activation_id" | LC_ALL=C tr -d '[:space:]') || return
    [ "${#_new_activation_id}" -eq 32 ] && printf '%s\n' "$_new_activation_id" | LC_ALL=C grep -Eq '^[0-9a-f]{32}$' || return 1
    activation_id=$_new_activation_id
    restore_activation_id=restore-$activation_id
}

activation_pending_workspace() (
    owner=${1:-}
    record=$(activation_root cat -- "$nvdriver_activation_pending") || return
    profile=''; pid=''; instance=''; workspace=''
    if [ -z "$record" ]; then
        profile=install; workspace=$nvdriver_default_rollback_workspace
    else
        case "$record" in *'
'*) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;; esac
        read -r profile pid instance workspace <<RECORD
$record
RECORD
        printf '%s %s\n' "$pid" "$instance" | LC_ALL=C grep -Eq '^[0-9]+ (-|[0-9]+:[0-9]+)$' || {
            echo "ABORT: invalid nvdriver activation workspace." >&2; return 1
        }
        if [ "$pid" != "$$" ]; then
            current=$(activation_identity "$nvdriver_proc_root/$pid") || return
            if [ "$current" != - ] && [ "$current" = "$instance" ]; then
                echo "ABORT: an nvdriver activation is still running." >&2; return 1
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
        /*) case "$workspace" in *[[:space:]]*) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;; esac
            printf '%s\n' "$workspace" ;;
        *) echo "ABORT: invalid nvdriver activation workspace." >&2; return 1 ;;
    esac
)

# shellcheck disable=SC2034
activation_configure_journal() {
    [ "$#" -le 2 ] || return 1
    case "${1:-}" in /*) case "$1" in *[[:space:]]*) return 1 ;; esac ;; *) return 1 ;; esac
    case "${2:-install}" in install|dev-reload|stage1) ;; *) return 1 ;; esac
    restore_dir=$1; activation_owner=${2:-install}; activation_pending=$nvdriver_activation_pending
    binding_snapshot=$restore_dir/pci-bindings; alias_snapshot=$restore_dir/device-aliases
    installation_snapshot=$restore_dir/module-installation; dependency_restore_pending=$restore_dir/depmod-pending
    disk_rollback_done=$restore_dir/disk-rollback-done; restored_core_snapshot=$restore_dir/restored-core-instance
    legacy_restore_pending=$restore_dir/legacy-restore-pending; configuration_snapshot=$restore_dir/configuration
    stock_modules_snapshot=$restore_dir/stock-modules; journal_version=v3; journal_kind=activation
}

activation_validate_journal() {
    case "${stage_dir:-}" in /*) ;; *) return 1 ;; esac
    case "${stage_dir:-}${staged_identity:-}${previous_identity:-}${previous_core_instance:-}${activation_id:-}${restore_activation_id:-}" in *[[:space:]]*) return 1 ;; esac
    if [ "${journal_kind:-}" = disk ]; then
        [ -z "${previous_core_instance:-}" ] && [ -z "${activation_id:-}" ] && [ -z "${restore_activation_id:-}" ] &&
            printf '%s %s\n' "${staged_identity:-}" "${previous_identity:-}" |
            LC_ALL=C grep -Eq '^[0-9]+:[0-9]+ (-|[0-9]+:[0-9]+)$'
        return
    fi
    [ "${journal_kind:-}" = activation ] &&
        printf '%s %s %s\n' "${staged_identity:-}" "${previous_identity:-}" "${previous_core_instance:-}" |
        LC_ALL=C grep -Eq '^[0-9]+:[0-9]+ (-|[0-9]+:[0-9]+) (-|[0-9]+:[0-9]+)$' &&
        [ -n "${activation_id:-}" ] && [ "${#activation_id}" -eq 32 ] &&
        [ "${restore_activation_id:-}" = "restore-$activation_id" ] &&
        printf '%s\n' "$activation_id" | LC_ALL=C grep -Eq '^[0-9a-f]{32}$'
}

activation_write_journal() (
    previous_core_instance=''; activation_id=''; restore_activation_id=''; extra=''; valid=1
    case "$#:${activation_owner:-}:${restore_dir:-}" in
        0:install:/*|0:dev-reload:/*|0:stage1:/*|1:install:/*|1:dev-reload:/*|1:stage1:/*)
            case "$restore_dir" in *[[:space:]]*) valid=0 ;; esac ;;
        *) valid=0 ;;
    esac
    [ -n "${installation_snapshot:-}" ] && [ -n "${activation_pending:-}" ] || valid=0
    if [ "$valid" -eq 1 ] && [ "${journal_kind:-}" = disk ]; then
        [ -z "${1:-}" ] || valid=0
    elif [ "$valid" -eq 1 ] && [ "${journal_kind:-}" = activation ]; then
        case "${1:-}" in ''|*'
'*) valid=0 ;; esac
        [ "$valid" -ne 1 ] || { IFS=' ' read -r previous_core_instance activation_id restore_activation_id extra <<RECORD
$1
RECORD
            [ -z "$extra" ] || valid=0; }
    else valid=0; fi
    if [ "$valid" -ne 1 ] || ! activation_validate_journal; then
        echo "ABORT: invalid nvdriver activation journal." >&2; return 1
    fi
    journal_line="v3 $journal_kind $stage_dir $staged_identity $previous_identity"
    [ "$journal_kind" = disk ] || journal_line="$journal_line $previous_core_instance $activation_id $restore_activation_id"
    journal_file=$installation_snapshot.$$
    if ! printf '%s\n' "$journal_line" | activation_root tee -- "$journal_file" >/dev/null ||
        ! activation_root mv -fT -- "$journal_file" "$installation_snapshot"; then
        activation_root rm -f -- "$journal_file" >/dev/null 2>&1 || :; return 1
    fi
    activation_root rm -f -- "$dependency_restore_pending" "$disk_rollback_done" \
        "$restored_core_snapshot" "$legacy_restore_pending" || return
    pending_file=$activation_pending.$$; pending_ok=0
    if [ "$activation_owner" = install ] && [ "$restore_dir" = "$nvdriver_default_rollback_workspace" ]; then
        if : | activation_root tee -- "$pending_file" >/dev/null; then pending_ok=1; fi
    elif process=$(activation_identity "$nvdriver_proc_root/$$") &&
        printf '%s %s %s %s\n' "$activation_owner" "$$" "$process" "$restore_dir" |
        activation_root tee -- "$pending_file" >/dev/null; then
        pending_ok=1
    fi
    if [ "$pending_ok" -ne 1 ] || ! activation_root mv -fT -- "$pending_file" "$activation_pending"; then
        activation_root rm -f -- "$pending_file" >/dev/null 2>&1 || :; return 1
    fi
)

activation_read_journal() {
    [ -n "${installation_snapshot:-}" ] || return 1
    _activation_journal=$(activation_root cat -- "$installation_snapshot" && printf '.') || return
    _activation_journal=${_activation_journal%.}; _activation_journal=${_activation_journal%'
'}
    case "$_activation_journal" in ''|*'
'*) echo "ABORT: unrecognized nvdriver activation journal." >&2; return 1 ;; esac
    journal_kind=activation; stage_dir=''; staged_identity=''; previous_identity=''
    previous_core_instance=''; activation_id=''; restore_activation_id=''; _extra=''
    case "$_activation_journal" in
        v3\ *) IFS=' ' read -r journal_version journal_kind stage_dir staged_identity previous_identity \
            previous_core_instance activation_id restore_activation_id _extra <<RECORD
$_activation_journal
RECORD
            ;;
        v2\ *) IFS=' ' read -r journal_version stage_dir staged_identity previous_identity \
            previous_core_instance activation_id restore_activation_id _extra <<RECORD
$_activation_journal
RECORD
            ;;
        /*) journal_version=v1
            IFS=' ' read -r stage_dir staged_identity previous_identity \
                previous_core_instance activation_id restore_activation_id _extra <<RECORD
$_activation_journal
RECORD
            restore_activation_id=${restore_activation_id:-restore-$activation_id} ;;
        *) journal_version=unknown ;;
    esac
    if [ "$journal_version" = unknown ] || [ -n "$_extra" ] || ! activation_validate_journal; then
        echo "ABORT: unrecognized nvdriver activation journal." >&2; return 1
    fi
}

acquire_dma_retention_lock() {
    case "$#:${1:-}" in 0:|1:|1:--recovery) ;; *) echo "ABORT: invalid nvdriver lock arguments." >&2; return 1 ;; esac
    _lock_attempts=$nvdriver_lock_attempts
    case "$_lock_attempts" in ''|*[!0-9]*|0?*) echo "ABORT: invalid nvdriver lock attempts." >&2; return 1 ;; esac
    case "$nvdriver_lock_retry_delay" in ''|*[!0-9.]*|*.*.*|.*|*.) echo "ABORT: invalid nvdriver lock retry delay." >&2; return 1 ;; esac
    _lock_path=$nvdriver_dma_retention_lock
    [ -n "$_lock_path" ] && [ ! -L "$_lock_path" ] || { echo "ABORT: invalid nvdriver lock path." >&2; return 1; }
    (umask 077; : >> "$_lock_path") && chmod 0600 -- "$_lock_path" || return 1
    exec 8< "$_lock_path"
    until flock -x -n 8; do
        [ "$_lock_attempts" -ne 0 ] || { echo "ABORT: could not acquire the nvdriver activation lock." >&2; exec 8<&-; return 1; }
        _lock_attempts=$((_lock_attempts - 1))
        [ "$nvdriver_lock_retry_delay" = 0 ] || sleep "$nvdriver_lock_retry_delay" || { exec 8<&-; return 1; }
    done
    if [ "${1:-}" != --recovery ]; then
        _pending_id=$(activation_identity "$nvdriver_activation_pending") || { exec 8<&-; return 1; }
        [ "$_pending_id" = - ] || { activation_pending_workspace loader >/dev/null || :; exec 8<&-; return 1; }
    fi
}

with_dma_retention_lock() (
    [ "$#" -gt 0 ] || return 1
    acquire_dma_retention_lock "" || return 1
    if ( "$@" ) 8<&-; then return 0; else return "$?"; fi
)

exchange_module_directories() (
    [ "$#" -ge 2 ] && [ -n "$1" ] && [ -n "$2" ] || return 1
    source=$1 destination=$2; shift 2
    "$@" python3 - "$source" "$destination" <<'PYTHON'
import ctypes, os, stat, sys
source, destination = map(os.fsencode, sys.argv[1:])
if not stat.S_ISDIR(os.lstat(source).st_mode):
    raise NotADirectoryError(source)
if os.path.lexists(destination):
    if not stat.S_ISDIR(os.lstat(destination).st_mode):
        raise NotADirectoryError(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    libc.renameat2.restype = ctypes.c_int
    if libc.renameat2(-100, source, -100, destination, 2) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"could not exchange installed module directories: {os.strerror(err)}")
else:
    os.rename(source, destination)
PYTHON
)

copy_module_image() (
    [ "$#" -eq 2 ] && [ -f "$1" ] && [ -n "$2" ] && [ ! -d "$2" ] || return 1
    [ ! -e "$2" ] || [ "$(stat -L -c '%d:%i' -- "$1")" != "$(stat -L -c '%d:%i' -- "$2")" ] || return 1
    tmp=$(mktemp -- "$(dirname -- "$2")/.copy_module_image.XXXXXX") || return 1
    trap 'rm -f -- "$tmp"' EXIT
    case "$1" in
        *.ko.gz)  gzip -dc -- "$1" > "$tmp" || return 1 ;;
        *.ko.xz)  xz -dc -- "$1" > "$tmp" || return 1 ;;
        *.ko.zst) zstd -dc -- "$1" > "$tmp" || return 1 ;;
        *)        cp -f -- "$1" "$tmp" || return 1 ;;
    esac
    chmod 0644 -- "$tmp" && mv -fT -- "$tmp" "$2"
)

module_matches_build_id() (
    [ "$#" -eq 2 ] && [ -f "$1" ] && [ -r "$1" ] && [ -r "$2" ] && [ ! -d "$2" ] || return 2
    work=$(mktemp -d) || return 2
    trap 'rm -rf -- "$work"' EXIT
    module=$1
    case "$module" in
        *.ko.gz|*.ko.xz|*.ko.zst) copy_module_image "$module" "$work/module.ko" || return 2; module=$work/module.ko ;;
    esac
    objcopy --only-section=.note.gnu.build-id -O binary -- "$module" "$work/note" || return 2
    [ -s "$work/note" ] || return 2
    cmp -s -- "$work/note" "$2"
)

_is_valid_module_name() { case "${1:-}" in ''|.|..|*[!_[:alnum:].-]*) return 1 ;; esac; }

running_module_matches_build() {
    [ "$#" -eq 2 ] && [ -n "$2" ] && _is_valid_module_name "$1" || return 2
    require_loaded_module_build_id "$1" || return 2
    module_matches_build_id "$2" "$nvdriver_sysfs_module_root/$1/notes/.note.gnu.build-id"
}

dma_retention_pair_member() (
    [ "$#" -eq 2 ] && [ -n "$1" ] && [ -d "$1" ] && _is_valid_module_name "$2" || return 1
    dir=$1 name=$2
    case "$dir" in /*) ;; *) dir=./$dir ;; esac
    module=$(find -H "$dir" -mindepth 1 -maxdepth 1 \
        \( -name "$name.ko" -o -name "$name.ko.gz" -o -name "$name.ko.xz" -o -name "$name.ko.zst" \) -print) || return 1
    case "$module" in ''|*'
'*) echo "Expected one installed $name module in $dir." >&2; return 1 ;; esac
    [ ! -L "$module" ] && [ -f "$module" ] || { echo "Expected one installed $name module in $dir." >&2; return 1; }
    printf '%s\n' "$module"
)

dma_retention_pair_hashes() (
    [ "$#" -ge 1 ] && [ "$#" -le 3 ] && [ -n "$1" ] || exit 1
    dir=$1 core=${2:-nvidia_rs.ko} retention=${3:-nvidia_rs_dma_retention.ko}
    case "$dir" in /*) ;; *) dir=./$dir ;; esac
    CDPATH='' cd -P -- "$dir" || exit 1
    for f in "$core" "$retention"; do
        case "$f" in ''|.|..|*/*) exit 1 ;; esac
        [ ! -L "$f" ] && [ -f "$f" ] || exit 1
    done
    sha256sum -- "$core" "$retention"
)

record_dma_retention_install() (
    [ "$#" -ge 1 ] && [ -n "$1" ] || return 1
    entry_dir=$1; shift
    "$@" install -D -T -m 0644 -- /dev/null "$entry_dir/dma-retention-install.paired"
)

insmod_with_supported_nvdriver_args() (
    [ "$#" -ge 1 ] && [ -n "$1" ] || return 1
    module=$1; shift
    if [ "$#" -eq 0 ]; then insmod "$module"; return; fi
    parameters=$(modinfo -p -- "$module") || return 1
    compat=0
    if printf '%s\n' "$parameters" | tr '-' '_' | grep -q '^uvm_sysfs_compat:'; then compat=1; fi
    for arg do
        shift
        arg_name=$(printf '%s\n' "${arg%%=*}" | tr '-' '_')
        [ "$arg_name" != uvm_sysfs_compat ] || [ "$compat" = 1 ] || continue
        case "$arg" in
            *=\"*\") ;;
            *=*[[:space:]]*) arg="${arg%%=*}=\"${arg#*=}\"" ;;
        esac
        set -- "$@" "$arg"
    done
    insmod "$module" "$@"
)

restore_saved_module() {
    [ "$#" -ge 3 ] && [ "$#" -le 4 ] && [ -n "$1" ] && [ -d "$1" ] && _is_valid_module_name "$2" &&
        [ ! -L "$1/$2.ko" ] && [ -f "$1/$2.ko" ] || return 1
    with_saved_module_parameters "$1" "$3" "${4:-}" insmod_with_supported_nvdriver_args "$1/$2.ko"
}

_publish_staged_files() (
    dest=$1 count=$2; shift 2
    t1=$1 n1=$2 t2=$3 n2=$4 t3=$5 n3=$6; shift 6
    t4='' n4=''
    if [ "$count" -eq 4 ]; then t4=$1 n4=$2; shift 2; fi
    [ "$#" -le 3 ] || return 1
    w1=${1:-} w2=${2:-} w3=${3:-}
    bak_dir=$("$@" mktemp -d -- "$dest/.pair_bak.XXXXXX") || return 1
    trap '${w1:+"$w1"} ${w2:+"$w2"} ${w3:+"$w3"} rm -rf -- "$bak_dir" >/dev/null 2>&1 || :' EXIT
    trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    pub=0 failed=0 idx=0
    while [ "$idx" -lt "$count" ]; do
        idx=$((idx + 1))
        case "$idx" in
            1) _t=$t1 _n=$n1 ;; 2) _t=$t2 _n=$n2 ;; 3) _t=$t3 _n=$n3 ;; 4) _t=$t4 _n=$n4 ;;
        esac
        _dst=$dest/$_n
        if "$@" test -e "$_dst" || "$@" test -L "$_dst"; then
            "$@" cp -P -p -- "$_dst" "$bak_dir/$idx" || { failed=1; break; }
        fi
        if "$@" mv -fT -- "$_t" "$_dst"; then pub=$idx; else failed=1; break; fi
    done
    if [ "$failed" -eq 0 ]; then return 0; fi
    while [ "$pub" -gt 0 ]; do
        case "$pub" in
            1) _n=$n1 ;; 2) _n=$n2 ;; 3) _n=$n3 ;; 4) _n=$n4 ;;
        esac
        _dst=$dest/$_n
        if "$@" test -e "$bak_dir/$pub" || "$@" test -L "$bak_dir/$pub"; then
            "$@" mv -fT -- "$bak_dir/$pub" "$_dst" >/dev/null 2>&1 || :
        else
            "$@" rm -f -- "$_dst" >/dev/null 2>&1 || :
        fi
        pub=$((pub - 1))
    done
    return 1
)

stage_dma_retention_pair() (
    [ "$#" -ge 2 ] && [ -n "$1" ] && [ -n "$2" ] && [ -d "$1" ] || return 1
    source=$1 dest=$2; shift 2
    [ "$#" -le 3 ] || return 1
    w1=${1:-} w2=${2:-} w3=${3:-}
    "$@" test -d "$dest" || return 1
    [ "$(stat -L -c '%d:%i' -- "$source")" != "$(stat -L -c '%d:%i' -- "$dest")" ] || return 1
    for f in nvidia_rs.ko nvidia_rs_dma_retention.ko dma-retention-pair.sha256 dma-retention-install.paired; do
        ! "$@" test -d "$dest/$f" || return 1
    done
    tmp_mod=''; tmp_ret=''; tmp_sha=''; tmp_mark=''
    trap 'for _t in "$tmp_mod" "$tmp_ret" "$tmp_sha" "$tmp_mark"; do [ -z "$_t" ] || ${w1:+"$w1"} ${w2:+"$w2"} ${w3:+"$w3"} rm -f -- "$_t" >/dev/null 2>&1 || :; done' EXIT
    trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    hashes=$(dma_retention_pair_hashes "$source") || return 1
    tmp_mod=$("$@" mktemp -- "$dest/.stage_mod.XXXXXX") || return 1
    tmp_ret=$("$@" mktemp -- "$dest/.stage_ret.XXXXXX") || return 1
    tmp_sha=$("$@" mktemp -- "$dest/.stage_sha.XXXXXX") || return 1
    tmp_mark=$("$@" mktemp -- "$dest/.stage_mark.XXXXXX") || return 1
    "$@" install -m 0644 -T -- "$source/nvidia_rs.ko" "$tmp_mod" || return 1
    "$@" install -m 0644 -T -- "$source/nvidia_rs_dma_retention.ko" "$tmp_ret" || return 1
    "$@" install -m 0644 -T -- /dev/null "$tmp_mark" || return 1
    staged_hashes=$(dma_retention_pair_hashes "$dest" "${tmp_mod##*/}" "${tmp_ret##*/}") || return 1
    if [ "$(printf '%s\n' "$hashes" | awk '{print $1}')" != "$(printf '%s\n' "$staged_hashes" | awk '{print $1}')" ]; then
        echo "ABORT: installed modules in $dest differ from the source pair in $source." >&2; return 1
    fi
    "$@" sh -c 'printf "%s\n" "$1" > "$2" && chmod 0644 -- "$2"' _ "$hashes" "$tmp_sha" || return 1
    _publish_staged_files "$dest" 4 \
        "$tmp_mod" nvidia_rs.ko "$tmp_ret" nvidia_rs_dma_retention.ko \
        "$tmp_sha" dma-retention-pair.sha256 "$tmp_mark" dma-retention-install.paired "$@"
)

stage_nvdriver_companions() (
    [ "$#" -ge 2 ] && [ -n "$1" ] && [ -d "$1" ] || return 1
    dest=$1; shift
    nl='
'
    seen=$nl
    for file do
        base=${file##*/}
        case "$base" in ''|.|..|*"$nl"*) return 1 ;; esac
        case "$seen" in *"$nl$base$nl"*) return 1 ;; esac
        seen="$seen$base$nl"
        [ ! -L "$file" ] && [ -f "$file" ] && [ ! -d "$dest/$base" ] || return 1
    done
    tmp=''
    trap '[ -z "$tmp" ] || rm -f -- "$tmp" >/dev/null 2>&1 || :' EXIT
    trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    for file do
        base=${file##*/}
        tmp=$(mktemp -- "$dest/.stage_companion.XXXXXX") || return 1
        install -m 0644 -T -- "$file" "$tmp" && cmp -s -- "$file" "$tmp" && mv -fT -- "$tmp" "$dest/$base" || return 1
        tmp=''
    done
)

verify_dma_retention_pair() (
    if [ "$#" -ge 1 ] && [ "$#" -le 3 ] && [ -n "$1" ] && [ -d "$1" ] &&
        [ ! -L "$1/dma-retention-pair.sha256" ] && [ -f "$1/dma-retention-pair.sha256" ] &&
        hashes=$(dma_retention_pair_hashes "$@") &&
        printf '%s\n' "$hashes" | cmp -s -- "$1/dma-retention-pair.sha256" -; then
        return 0
    fi
    echo "ABORT: nvidia_rs and nvidia_rs_dma_retention do not match the staged pair in ${1:-}; restage both modules." >&2
    return 1
)

copy_verified_dma_retention_pair() (
    [ "$#" -ge 2 ] && [ "$#" -le 4 ] && [ -n "$1" ] && [ -n "$2" ] && [ -d "$1" ] && [ -d "$2" ] || return 1
    source=$1 dest=$2 module=${3:-nvidia_rs.ko} retention=${4:-nvidia_rs_dma_retention.ko}
    for f in "$module" "$retention"; do case "$f" in ''|.|..|*/*) return 1 ;; esac; done
    [ ! -L "$source/dma-retention-pair.sha256" ] && [ -f "$source/dma-retention-pair.sha256" ] || return 1
    verify_dma_retention_pair "$source" "$module" "$retention" || return 1
    for f in "$module" "$retention" dma-retention-pair.sha256; do
        [ ! -d "$dest/$f" ] || return 1
        [ ! -e "$dest/$f" ] || [ "$(stat -L -c '%d:%i' -- "$source/$f")" != "$(stat -L -c '%d:%i' -- "$dest/$f")" ] || return 1
    done
    tmp_mod=''; tmp_ret=''; tmp_sha=''
    trap 'for _t in "$tmp_mod" "$tmp_ret" "$tmp_sha"; do [ -z "$_t" ] || rm -f -- "$_t" >/dev/null 2>&1 || :; done' EXIT
    trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    tmp_mod=$(mktemp -- "$dest/.copy_pair.XXXXXX") || return 1
    tmp_ret=$(mktemp -- "$dest/.copy_pair.XXXXXX") || return 1
    tmp_sha=$(mktemp -- "$dest/.copy_pair.XXXXXX") || return 1
    cp -f -- "$source/$module" "$tmp_mod" && chmod 0644 -- "$tmp_mod" || return 1
    cp -f -- "$source/$retention" "$tmp_ret" && chmod 0644 -- "$tmp_ret" || return 1
    cp -f -- "$source/dma-retention-pair.sha256" "$tmp_sha" && chmod 0644 -- "$tmp_sha" || return 1
    staged_hashes=$(dma_retention_pair_hashes "$dest" "${tmp_mod##*/}" "${tmp_ret##*/}") || return 1
    src_hashes=$(dma_retention_pair_hashes "$source" "$module" "$retention") || return 1
    [ "$(printf '%s\n' "$src_hashes" | awk '{print $1}')" = "$(printf '%s\n' "$staged_hashes" | awk '{print $1}')" ] || return 1
    printf '%s\n' "$src_hashes" | cmp -s -- "$tmp_sha" - || return 1
    _publish_staged_files "$dest" 3 "$tmp_mod" "$module" "$tmp_ret" "$retention" "$tmp_sha" dma-retention-pair.sha256 || return 1
    verify_dma_retention_pair "$dest" "$module" "$retention"
)

remove_introduced_retention() {
    if [ "$#" -ne 1 ] || [ -z "$1" ]; then
        echo "ABORT: remove_introduced_retention requires a replacement module path." >&2; return 1
    fi
    if ! running_module_matches_build nvidia_rs_dma_retention "$1"; then
        echo "ABORT: loaded DMA retention module does not match the replacement image." >&2; return 1
    fi
    if ! retention_has_refcount 0; then
        echo "ABORT: cannot remove DMA retention without a zero reference count." >&2; return 1
    fi
    rmmod nvidia_rs_dma_retention
}
