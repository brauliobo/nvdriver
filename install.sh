#!/bin/bash
# Build, sign (when Secure Boot needs it), install and reload nvdriver
# (standalone nvidia_rs.ko + nvidia_rs_modeset.ko + nvidia_rs_drm.ko, plus
# optional UVM/modeset bridge modules).
#
# Order matters: build first, so a build failure leaves the running driver
# untouched. Unload only once there is something to install.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./tools/dma_retention_module.sh

RUNNING_KREL=$(uname -r)
KREL=${KREL:-$RUNNING_KREL}
if [[ "$KREL" != "$RUNNING_KREL" ]]; then
  printf 'KREL=%s does not match running kernel %s. Use make modules_install with KERNEL_UNAME and INSTALL_MOD_PATH to stage for another kernel.\n' "$KREL" "$RUNNING_KREL" >&2
  exit 2
fi
SIGN_FILE=/lib/modules/$KREL/build/scripts/sign-file
MOK_PRIV=${MOK_PRIV:-/var/lib/shim-signed/mok/MOK.priv}
MOK_DER=${MOK_DER:-/var/lib/shim-signed/mok/MOK.der}
INSTALL_DIR=/lib/modules/$KREL/updates/nvdriver
STANDALONE_DESKTOP=${STANDALONE_DESKTOP:-1}
LOAD_DESKTOP_KMS=${LOAD_DESKTOP_KMS:-$STANDALONE_DESKTOP}
BUILD_BRIDGES=${BUILD_BRIDGES:-1}
BIND_DEV_NODES=${BIND_DEV_NODES:-1}
CONFIGURE_MODPROBE=${CONFIGURE_MODPROBE:-1}
CONFIGURE_UDEV=${CONFIGURE_UDEV:-1}
modprobe_conf=/etc/modprobe.d/nvdriver.conf
managed_modprobe_header='# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)'
managed_install_dir='dir=/lib/modules/$(uname -r)/updates/nvdriver;'
managed_install_start="$managed_install_dir "'helper=$dir/load_nvdriver_module.sh; set --'
previous_retention_install="$managed_install_dir "'exec /bin/sh "$dir/load_nvdriver_module.sh" --retention'
managed_retention_install="$previous_retention_install "'$CMDLINE_OPTS'
# Keep stock NVIDIA modules loaded by default when the user opted into side-by-side mode
# (BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0) so another GPU retains its stock driver.
if [ -z "${UNLOAD_STOCK+x}" ]; then
  if [ "$BIND_DEV_NODES" = "0" ] && [ "$CONFIGURE_MODPROBE" = "0" ]; then
    UNLOAD_STOCK=0
  else
    UNLOAD_STOCK=1
  fi
fi
EXTRACT_FIRMWARE=${EXTRACT_FIRMWARE:-1}
parse_module_options() {
  local option_text=${1//$'\n'/ } option value
  local pattern='^[[:space:]]*(([^[:space:]"]|"[^"]*")+)([[:space:]]|$)'
  parsed_options=()
  while [[ $option_text =~ $pattern ]]; do
    option=${BASH_REMATCH[1]}
    option_text=${option_text:${#BASH_REMATCH[0]}}
    if [[ $option = \"*\" ]]; then
      option=${option:1:-1}
    elif [[ $option = *=\"*\" ]]; then
      value=${option#*=}
      option="${option%%=*}=${value:1:-1}"
    fi
    [[ $option != *\"* && $option =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]*(=|$) ]] || return 1
    parsed_options+=("$option")
  done
  [[ ! $option_text =~ [^[:space:]] ]]
}

module_option_name() {
  local name=${1%%=*}
  printf '%s' "${name//-/_}"
}

if ! parse_module_options "${MODPROBE_ARGS:-}"; then
  echo "ABORT: invalid module options in MODPROBE_ARGS." >&2
  exit 1
fi
requested_args=("${parsed_options[@]}")
explicit_policy_marker='# Explicit installer options'

check_saved_module_policy() {
  local saved_policy directive module options name arg header managed_install= managed_options=
  local saved_mode=default saved_compat=none effective_compat=none managed_retention_rule=
  local -a saved_args=() explicit_args=()
  local -A explicit_options=()
  boot_args=()
  if [[ -r $modprobe_conf ]]; then
    {
      if IFS= read -r header && [[ $header = "$managed_modprobe_header" ]]; then
        while read -r directive module options; do
          if [[ $directive = install && $module = nvidia_rs && $options = "$managed_install_start "* ]]; then
            managed_install=$options
            read -r saved_mode saved_compat _ <<< "${options#"$managed_install_start "}"
          elif [[ $directive = install && $module = nvidia_rs_dma_retention &&
                  ( $options = "$managed_retention_install" || $options = "$previous_retention_install" ) ]]; then
            managed_retention_rule=$options
          elif [[ $directive = options && $module = nvidia_rs ]]; then
            managed_options=$options
            if ! parse_module_options "$options"; then
              echo "ABORT: cannot reproduce saved nvidia_rs options in $modprobe_conf." >&2
              return 1
            fi
            saved_args=("${parsed_options[@]}")
          fi
        done
      fi
    } < "$modprobe_conf"
  fi
  compat_mode=$saved_mode
  compat_arg=$saved_compat
  if [[ $compat_mode = default && $compat_arg = none && $CONFIGURE_MODPROBE = 1 &&
        $BIND_DEV_NODES = 1 && $UNLOAD_STOCK = 1 ]]; then
    compat_arg=uvm_sysfs_compat=1
  fi
  for arg in "${requested_args[@]}"; do
    explicit_options[$(module_option_name "$arg")]=1
  done
  for arg in "${saved_args[@]}"; do
    name=$(module_option_name "$arg")
    [[ ${explicit_options[$name]:-0} = 1 ]] || explicit_args+=("$arg")
  done
  common_args=()
  for arg in "${explicit_args[@]}" "${requested_args[@]}"; do
    if [[ $(module_option_name "$arg") = uvm_sysfs_compat ]]; then
      compat_mode=force
      compat_arg="uvm_sysfs_compat${arg#"${arg%%=*}"}"
    else
      common_args+=("$arg")
    fi
  done
  for arg in "${common_args[@]}"; do
    explicit_options[$(module_option_name "$arg")]=1
  done
  if ! saved_policy=$(sudo modprobe -c); then
    echo "ABORT: cannot read saved nvidia_rs options. Supply them in MODPROBE_ARGS and make the modprobe configuration readable." >&2
    return 1
  fi
  local runtime_default=0 policy_sets_runtime=0 saved_defaults_runtime=0
  local runtime_default_pattern='; runtime_default=1;'
  [[ -n ${MODPROBE_ARGS:-} || ${explicit_options[runtime_engines]:-0} = 1 ]] || runtime_default=1
  boot_runtime_default=$runtime_default
  effective_compat=$compat_arg
  saved_install_rule=0
  override_managed_compat=0
  while read -r directive module options; do
    if [[ $directive = install && ( nvidia_rs == $module || nvidia_rs_dma_retention == $module ) ]]; then
      if [[ $module = nvidia_rs && -n $managed_install && $options = "$managed_install" ]]; then
        saved_install_rule=1
        managed_install=
        if [[ $saved_mode = force && $compat_arg != "$saved_compat" ]]; then
          override_managed_compat=1
          if [[ $options =~ $runtime_default_pattern ]]; then saved_defaults_runtime=1; fi
        fi
      elif [[ $module = nvidia_rs_dma_retention && -n $managed_retention_rule && $options = "$managed_retention_rule" ]]; then
        managed_retention_rule=
      elif [[ ${ALLOW_MODPROBE_INSTALL_BYPASS:-0} != 1 ]]; then
        echo "ABORT: a saved modprobe install rule applies: $module." >&2
        echo "       Set ALLOW_MODPROBE_INSTALL_BYPASS=1 only if you intend to bypass it for the immediate load." >&2
        exit 1
      fi
    fi
    [[ $directive = options && $module = nvidia[_-]rs ]] || continue
    if [[ $module = nvidia_rs && $options = "$managed_options" ]]; then
      managed_options=
      continue
    fi
    if ! parse_module_options "$options"; then
      echo "ABORT: cannot reproduce saved nvidia_rs options. Correct the saved options and supply them in MODPROBE_ARGS." >&2
      return 1
    fi
    for arg in "${parsed_options[@]}"; do
      name=$(module_option_name "$arg")
      case "$name" in
        uvm_sysfs_compat)
          [[ $compat_mode = force ]] || effective_compat="uvm_sysfs_compat${arg#"${arg%%=*}"}"
          ;;
        runtime_engines) runtime_default=0; policy_sets_runtime=1 ;;
      esac
      [[ $name = uvm_sysfs_compat || ${explicit_options[$name]:-0} = 1 ]] || boot_args+=("$arg")
    done
  done <<< "$saved_policy"
  if [[ $CONFIGURE_MODPROBE = 0 && $saved_defaults_runtime = 1 &&
        ${explicit_options[runtime_engines]:-0} = 0 && $policy_sets_runtime = 0 ]]; then
    runtime_default=1
  fi
  modprobe_args=("${requested_args[@]}")
  if [[ $saved_install_rule = 0 && $runtime_default = 1 ]]; then
    modprobe_args+=(runtime_engines=1)
  fi
  [[ $runtime_default = 0 ]] || boot_args+=(runtime_engines=1)
  boot_args+=("${common_args[@]}")
  [[ $effective_compat = none ]] || boot_args+=("$effective_compat")
}

INSTALL_VOLTA_FOREVER=${INSTALL_VOLTA_FOREVER:-auto}
SKIP_VOLTA_FOREVER=${SKIP_VOLTA_FOREVER:-0}
VOLTA_FOREVER_VERSION=${VOLTA_FOREVER_VERSION:-0.1.6}
VOLTA_FOREVER_DEFAULT_VERSION=0.1.6
VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256=c71507aada55892087bce2df05621533ba9edf60cd805ac12bc0e6f55c5b52e1

sb_enabled() { mokutil --sb-state 2>/dev/null | grep -q 'SecureBoot enabled'; }
# mokutil exits non-zero when the key IS enrolled; under pipefail a plain pipeline would read as "not enrolled"
mok_enrolled() { local out; out=$(mokutil --test-key "$MOK_DER" 2>/dev/null || true); grep -q 'is already enrolled' <<<"$out"; }

has_volta_gpu() {
  local dev vendor id
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "$vendor" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x1d81|0x1db1|0x1db2|0x1db3|0x1db4|0x1db5|0x1db6|0x1db7|0x1db8|0x1dba|0x1df0|0x1df2|0x1df5|0x1df6)
        return 0
        ;;
    esac
  done
  return 1
}

install_volta_forever() {
  if [ "$SKIP_VOLTA_FOREVER" = "1" ] || [ "$INSTALL_VOLTA_FOREVER" = "0" ]; then
    return 0
  fi
  if [ "$INSTALL_VOLTA_FOREVER" = "auto" ]; then
    if ! has_volta_gpu; then
      return 0
    fi
  elif [ "$INSTALL_VOLTA_FOREVER" != "1" ]; then
    echo "WARN: unknown INSTALL_VOLTA_FOREVER=$INSTALL_VOLTA_FOREVER (expected auto, 1, or 0); skipping volta-forever." >&2
    return 0
  fi

  local vf_prefix vf_bin vf_url vf_script expected_sha got_sha
  if [ "$(id -u)" = "0" ]; then
    vf_prefix=${VF_PREFIX:-/opt/volta-forever}
    vf_bin=${VF_BIN:-/usr/local/bin}
  else
    vf_prefix=${VF_PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/volta-forever}
    vf_bin=${VF_BIN:-$HOME/.local/bin}
  fi

  if [ -x "$vf_bin/vf" ] && [ -f "$vf_prefix/volta-forever-$VOLTA_FOREVER_VERSION-linux-x86_64/VERSION" ]; then
    echo "== volta-forever =="
    echo "volta-forever v$VOLTA_FOREVER_VERSION already installed at $vf_bin/vf (set SKIP_VOLTA_FOREVER=1 to skip)."
    return 0
  fi

  echo "== volta-forever (CUDA 13 compatibility for Volta / V100) =="
  echo "Volta GPU detected; installing pinned volta-forever v$VOLTA_FOREVER_VERSION (set SKIP_VOLTA_FOREVER=1 to opt out)."
  vf_url="https://raw.githubusercontent.com/nbald/volta-forever/v${VOLTA_FOREVER_VERSION}/install.sh"
  vf_script=$(mktemp "${TMPDIR:-/tmp}/nvdriver-vf-install.XXXXXX")

  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 -o "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -q --https-only -O "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  else
    rm -f "$vf_script"
    echo "WARN: neither curl nor wget found; skipping volta-forever install." >&2
    return 0
  fi

  expected_sha=${VOLTA_FOREVER_INSTALLER_SHA256:-}
  if [ -z "$expected_sha" ] && [ "$VOLTA_FOREVER_VERSION" = "$VOLTA_FOREVER_DEFAULT_VERSION" ]; then
    expected_sha=$VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256
  fi
  if [ -n "$expected_sha" ]; then
    got_sha=$(sha256sum "$vf_script" | awk '{print $1}')
    if [ "$got_sha" != "$expected_sha" ]; then
      rm -f "$vf_script"
      echo "WARN: volta-forever installer SHA-256 mismatch (got $got_sha, expected $expected_sha); refusing to run it." >&2
      return 0
    fi
  fi

  if ! VF_VERSION="$VOLTA_FOREVER_VERSION" sh "$vf_script"; then
    echo "WARN: volta-forever install did not complete; nvdriver files are installed." >&2
  fi
  rm -f "$vf_script"
}

build_modules() {
  echo "== build =="
  make modules
  KO_FILES=(kernel-open/nvidia_rs.ko kernel-open/nvidia_rs_dma_retention.ko)
  HAS_MODESET_KO=0
  HAS_DRM_KO=0
  for opt_ko in kernel-open/nvidia_rs_modeset.ko kernel-open/nvidia_rs_drm.ko kernel-open/nvidia_rs_peermem.ko; do
    if [ -f "$opt_ko" ]; then
      KO_FILES+=("$opt_ko")
    fi
  done
  if [ -f kernel-open/nvidia_rs_modeset.ko ]; then HAS_MODESET_KO=1; fi
  if [ -f kernel-open/nvidia_rs_drm.ko ]; then HAS_DRM_KO=1; fi
  if [ "$BUILD_BRIDGES" = "1" ]; then
    make uvm-bridge
    make modeset-bridge
    KO_FILES+=(
      kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko
      kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko
    )
  fi

  if sb_enabled; then
    echo "== Secure Boot is enabled: signing =="
    if [ ! -r "$MOK_PRIV" ] && ! sudo test -r "$MOK_PRIV"; then
      echo "ABORT: Secure Boot is on and no MOK private key at $MOK_PRIV." >&2
      echo "       Unsigned modules will not load; the box would come up GPU-less." >&2
      echo "       Create one (e.g. 'sudo update-secureboot-policy --new-key') or set MOK_PRIV/MOK_DER." >&2
      exit 1
    fi
    if ! mok_enrolled; then
      echo "ABORT: $MOK_DER is not enrolled in the firmware; signed modules would still be rejected." >&2
      echo "       Run: sudo mokutil --import $MOK_DER ; reboot ; 'Enroll MOK' in MokManager. Then rerun." >&2
      exit 1
    fi
    for ko in "${KO_FILES[@]}"; do
      sudo "$SIGN_FILE" sha256 "$MOK_PRIV" "$MOK_DER" "$ko"
      modinfo -F signer "$ko" | grep -q . || { echo "ABORT: signing $ko failed" >&2; exit 1; }
    done
  fi
}

require_kernel_module_build_ids() {
  local note
  for note in /sys/module/*/notes/.note.gnu.build-id; do
    if [ -r "$note" ]; then
      return 0
    fi
  done
  echo "ABORT: cannot verify module build IDs in sysfs. No loaded module exposes a readable build ID." >&2
  return 1
}

unload_driver() {
  echo "== unload =="
  if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
    sudo touch "$persistenced_pending" || return
    sudo systemctl stop nvidia-persistenced || return
  fi
  apply_aliases --unbind "${saved_aliases[@]}" || return
  unbind_nvdriver || return
  if [ "$UNLOAD_STOCK" = "1" ]; then
    for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
      # Stock DRM/modeset modules can remain pinned by fbdev/DRM registration with no /dev/nvidia* holders (#178);
      # unload base nvidia last (#133, #177) and tolerate rmmod failure so install can proceed cleanly.
      module_list=$(lsmod) || return
      if grep -q "^$m " <<<"$module_list"; then
        if [ "$CONFIGURE_MODPROBE" = "1" ]; then
          sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; modprobe blacklist will keep it out after reboot." >&2
        else
          sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; CONFIGURE_MODPROBE=0, so configure a modprobe blacklist separately to keep it out after reboot." >&2
        fi
      fi
    done
  else
    echo "Keeping stock NVIDIA modules loaded (UNLOAD_STOCK=0 / side-by-side mode)."
  fi
  unload_nvdriver
}

unbind_nvdriver() {
  local dev
  if [ -d /sys/bus/pci/drivers/nvidia_rs ]; then
    for dev in /sys/bus/pci/drivers/nvidia_rs/[0-9a-f][0-9a-f][0-9a-f][0-9a-f]:*; do
      [ -e "$dev" ] || continue
      printf '%s\n' "${dev##*/}" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null || return
      if [ -e "$dev" ]; then
        echo "ABORT: ${dev##*/} is still bound to nvidia_rs." >&2
        return 1
      fi
    done
  fi
}

unload_nvdriver() {
  local m module_list
  for m in nvidia_rs_drm nvidia_rs_modeset nvidia_rs_peermem nvidia_rs_modeset_bridge nvidia_rs_uvm_bridge nvidia_rs; do
    # A short-circuiting grep can give lsmod SIGPIPE under pipefail.
    module_list=$(lsmod) || return
    if grep -q "^$m " <<<"$module_list"; then sudo rmmod "$m" || return; fi
  done
  module_list=$(lsmod) || return
  if grep -q '^nvidia_rs ' <<<"$module_list"; then
    echo "ABORT: nvidia_rs is still loaded (something holds /dev/nvidia*). Stop GPU users and rerun." >&2
    echo "       sudo fuser -v /dev/nvidia*" >&2
    return 1
  fi
}

restart_persistenced() {
  [ -f "$persistenced_pending" ] || return 0
  local bdf
  for bdf; do
    if [ ! -e "/sys/bus/pci/drivers/nvidia_rs/$bdf" ]; then
      echo "ABORT: recovery incomplete; the binding for $bdf is required by nvidia-persistenced." >&2
      return 1
    fi
  done
  if sudo systemctl start nvidia-persistenced 2>/dev/null; then
    sudo rm "$persistenced_pending"
  else
    echo "ABORT: recovery incomplete; nvidia-persistenced did not restart." >&2
    return 1
  fi
}

apply_aliases() {
  local mode=$1
  shift
  [ "$#" -gt 0 ] || return 0
  sudo bash tools/bind_dev_nodes.sh "$mode" --only "$@"
}

read_legacy_gpu_minors() {
  local path bdf slot minor inventory
  local -A unique_bdf_by_slot=()
  for path in /sys/bus/pci/drivers/nvidia_rs/????:*:*.*; do
    [ -e "$path" ] || continue
    bdf=${path##*/}
    slot=${bdf%.*}
    if [[ ${unique_bdf_by_slot[$slot]+present} ]]; then
      unique_bdf_by_slot[$slot]=
    else
      unique_bdf_by_slot[$slot]=$bdf
    fi
  done
  inventory=$(sudo timeout 5 python3 tools/read_nvdriver_gpu_minors.py) || return
  while read -r slot minor; do
    [ -n "$slot" ] || continue
    bdf=${unique_bdf_by_slot[$slot]:-}
    [[ -n $bdf && ! ${gpu_minors[$bdf]+present} ]] || continue
    gpu_minors[$bdf]=$minor
  done <<< "$inventory"
}

read_gpu_minors() {
  local driver=/sys/bus/pci/drivers/nvidia_rs node device bdf legacy=0
  gpu_minors=()
  for node in /sys/class/misc/nvidia-rs-rmapi-gpu[0-9]*; do
    [ -e "$node" ] || continue
    if [ ! -e "$node/device" ]; then
      legacy=1
      continue
    fi
    device=$(readlink -f "$node/device") || return
    bdf=${device##*/}
    [ "$device" -ef "$driver/$bdf" ] || continue
    gpu_minors[$bdf]=${node##*gpu}
  done
  [ "$legacy" = 0 ] || read_legacy_gpu_minors
}

snapshot_aliases() {
  local mounted alias bdf minor
  local -A gpu_by_alias=()
  mounted=$(sudo bash tools/bind_dev_nodes.sh --list-bound) || return
  if [[ $mounted =~ (^|$'\n')nvidia[0-9] ]]; then
    read_gpu_minors || return
    for bdf in "${saved_bindings[@]}"; do
      minor=${gpu_minors[$bdf]:-}
      [[ -z $minor ]] || gpu_by_alias[nvidia$minor]=$bdf
    done
  fi
  while IFS= read -r alias; do
    case "$alias" in
      '') ;;
      nvidia[0-9]*)
        bdf=${gpu_by_alias[$alias]:-}
        if [ -z "$bdf" ]; then
          echo "ABORT: could not identify the PCI device for $alias." >&2
          return 1
        fi
        printf '%s %s\n' "$alias" "$bdf" ;;
      *) printf '%s\n' "$alias" ;;
    esac
  done <<< "$mounted"
}

read_saved_aliases() {
  local records alias bdf
  records=$(sudo cat "$alias_snapshot") || return
  saved_aliases=()
  alias_devices=()
  while read -r alias bdf; do
    [ -n "$alias" ] || continue
    saved_aliases+=("$alias")
    alias_devices[$alias]=$bdf
  done <<< "$records"
}

bind_saved_aliases() {
  local phase=$1 alias bdf minor mapped=0
  local -a aliases=()
  for alias in "${saved_aliases[@]}"; do
    bdf=${alias_devices[$alias]}
    if [[ $phase = activation ]]; then
      if [[ $alias = nvidia-modeset && ( $LOAD_DESKTOP_KMS != 1 || $HAS_MODESET_KO != 1 ) ]]; then
        continue
      fi
      if [[ -n $bdf && $activation_target != '*' && ,$activation_target, != *",$bdf,"* ]]; then
        continue
      fi
    fi
    if [ -n "$bdf" ]; then
      verify_saved_bindings "$bdf" || return
      if [ "$mapped" = 0 ]; then
        read_gpu_minors || return
        mapped=1
      fi
      minor=${gpu_minors[$bdf]:-}
      if [ -z "$minor" ]; then
        echo "ABORT: could not resolve the current GPU minor for $bdf." >&2
        return 1
      fi
      alias=nvidia$minor
    fi
    aliases+=("$alias")
  done
  apply_aliases --bind "${aliases[@]}"
}

activate_device_aliases() {
  [ "$BIND_DEV_NODES" = 1 ] || return 0
  if [ "${#saved_aliases[@]}" -eq 0 ]; then
    if [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; then
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* aliases will bind after reboot." >&2
      return 0
    fi
    sudo bash tools/bind_dev_nodes.sh --bind
    return
  fi
  bind_saved_aliases activation
}

restore_saved_aliases() {
  if ! bind_saved_aliases rollback; then
    echo "ABORT: recovery incomplete; could not restore the saved device aliases." >&2
    return 1
  fi
}

snapshot_bindings() {
  local dev bdf identity
  for dev in /sys/bus/pci/drivers/nvidia_rs/????:*:*.*; do
    [[ -L $dev || -e $dev ]] || continue
    bdf=${dev##*/}
    identity=$(stat -Lc '%d:%i' -- "$dev") || return
    printf '%s %s\n' "$bdf" "$identity"
  done
}

read_saved_bindings() {
  local records bdf identity
  records=$(sudo cat "$binding_snapshot") || return
  saved_bindings=()
  binding_devices=()
  while read -r bdf identity; do
    [ -n "$bdf" ] || continue
    if [[ $journal_version != v1 && ! $identity =~ ^[0-9]+:[0-9]+$ ]]; then
      echo "ABORT: the rollback journal has no PCI device identity for $bdf." >&2
      return 1
    fi
    saved_bindings+=("$bdf")
    binding_devices[$bdf]=$identity
  done <<< "$records"
}

verify_saved_bindings() {
  local bdf identity
  for bdf; do
    [ -n "${binding_devices[$bdf]}" ] || continue
    if ! identity=$(stat -Lc '%d:%i' -- "/sys/bus/pci/devices/$bdf" 2>/dev/null) ||
       [ "$identity" != "${binding_devices[$bdf]}" ]; then
      echo "ABORT: the PCI function at $bdf differs from the rollback snapshot." >&2
      return 1
    fi
  done
}

require_bindings() {
  local driver=/sys/bus/pci/drivers/nvidia_rs bdf
  verify_saved_bindings "$@" || return
  for bdf; do
    if [ ! -e "$driver/$bdf" ] &&
       ! { printf '%s\n' "$bdf" | sudo tee "$driver/bind" >/dev/null && [ -e "$driver/$bdf" ]; }; then
      echo "ABORT: recovery incomplete; could not restore the nvidia_rs binding for $bdf." >&2
      return 1
    fi
  done
  verify_saved_bindings "$@"
}

select_activation_bindings() {
  local bdf
  activation_bindings=()
  [ "${#saved_bindings[@]}" -ne 0 ] || return 0
  activation_target=$(sudo cat /sys/module/nvidia_rs/parameters/pci_target) || return
  for bdf in "${saved_bindings[@]}"; do
    if [[ $activation_target = '*' || ,$activation_target, = *",$bdf,"* ]]; then
      activation_bindings+=("$bdf")
    fi
  done
}

restore_previous_core() {
  if [ ! -d /sys/module/nvidia_rs ]; then
    local override=
    if sudo test -f "$restore_dir/parameter.activation_id"; then
      override="activation_id=$restore_activation_id"
    else
      sudo touch "$legacy_restore_pending" || return
    fi
    sudo sh tools/load_nvdriver_module.sh --locked --restore-pair "$restore_dir" "$override" \
      "$stage_dir/nvidia_rs_dma_retention.ko" || return
    if [ -z "$override" ]; then
      installation_identity /sys/module/nvidia_rs | sudo tee "$restored_core_snapshot" >/dev/null || return
    fi
  fi
  if ! previous_core_is_loaded; then
    echo "ABORT: recovery incomplete; the loaded nvidia_rs core differs from the saved activation." >&2
    return 1
  fi
  sudo sh tools/load_nvdriver_module.sh --locked --restore-retention "$restore_dir" \
    "$stage_dir/nvidia_rs_dma_retention.ko" || return
  require_bindings "${saved_bindings[@]}" || return
  sudo sh tools/load_nvdriver_module.sh --locked --restore-desktop "$restore_dir" || return
  restore_saved_aliases || return
  restart_persistenced "${saved_bindings[@]}" || return
}

installation_identity() {
  if [[ -e $1 || -L $1 ]]; then
    stat -c '%d:%i' -- "$1"
  else
    printf '%s\n' -
  fi
}

restore_installation() {
  local live_identity displaced_identity
  live_identity=$(installation_identity "$INSTALL_DIR") || return
  displaced_identity=$(installation_identity "$stage_dir") || return
  if [[ $live_identity = "$staged_identity" && $displaced_identity = "$previous_identity" ]]; then
    sudo touch "$dependency_restore_pending" || return
    exchange_module_directories "$INSTALL_DIR" "$stage_dir" sudo || {
      echo "ABORT: could not restore the previous installation at $stage_dir." >&2
      return 1
    }
  elif [[ $live_identity != "$previous_identity" || $displaced_identity != "$staged_identity" ]]; then
    echo "ABORT: cannot identify the previous and staged installations at $INSTALL_DIR and $stage_dir." >&2
    return 1
  elif ! sudo test -e "$dependency_restore_pending"; then
    return 0
  fi
  if ! sudo depmod -a "$KREL"; then
    echo "ABORT: could not refresh module dependencies after rollback. Preserving $stage_dir." >&2
    return 1
  fi
}

clean_install_stage() {
  local status=$?
  [ ! -e "$activation_pending" ] || return "$status"
  sudo rm -rf -- "$stage_dir"
  return "$status"
}

read_installation_snapshot() {
  local journal
  journal=$(sudo cat "$installation_snapshot") || return
  journal_kind=activation
  case "$journal" in
    v3\ *)
      read -r journal_version journal_kind stage_dir staged_identity previous_identity previous_core_instance \
        activation_id restore_activation_id <<< "$journal"
      if [[ $journal_kind = disk && -z $previous_core_instance && $stage_dir = /* &&
            $staged_identity =~ ^[0-9]+:[0-9]+$ && $previous_identity =~ ^(-|[0-9]+:[0-9]+)$ ]]; then
        return 0
      fi
      ;;
    v2\ *)
      read -r journal_version stage_dir staged_identity previous_identity previous_core_instance \
        activation_id restore_activation_id <<< "$journal"
      ;;
    /*)
      journal_version=v1
      read -r stage_dir staged_identity previous_identity previous_core_instance activation_id restore_activation_id <<< "$journal"
      restore_activation_id=${restore_activation_id:-restore-$activation_id}
      ;;
    *) journal_version=unknown ;;
  esac
  if [[ $journal_version = unknown || $journal_kind != activation || ! $activation_id =~ ^[0-9a-f]{32}$ ||
        $restore_activation_id != "restore-$activation_id" ]]; then
    echo "ABORT: unrecognized nvdriver activation journal." >&2
    return 1
  fi
}

finish_rollback() {
  restore_installation || return
  if [[ $journal_kind = disk ]]; then
    complete_installation_rollback
    return
  fi
  if sudo test -f "$restore_dir/no-core"; then
    sudo sh tools/load_nvdriver_module.sh --locked --restore-retention "$restore_dir" \
      "$stage_dir/nvidia_rs_dma_retention.ko" || {
      echo "ABORT: recovery incomplete; could not restore DMA retention from $restore_dir." >&2
      return 1
    }
    restart_persistenced || return
  else
    restore_previous_core || return
  fi
  complete_installation_rollback
}

complete_installation_rollback() {
  sudo rm -f "$activation_pending" || return
  sudo rm -rf -- "$stage_dir" || return
  sudo rm -f "$installation_snapshot" "$dependency_restore_pending" "$alias_snapshot" \
    "$restored_core_snapshot" "$legacy_restore_pending"
}

core_has_activation_id() {
  local loaded_id
  [ -n "$1" ] || return 1
  loaded_id=$(sudo cat /sys/module/nvidia_rs/parameters/activation_id 2>/dev/null) || return
  [ "$loaded_id" = "$1" ]
}

previous_core_is_loaded() {
  local instance override=
  sudo cmp -s "$restore_dir/core-build-id" /sys/module/nvidia_rs/notes/.note.gnu.build-id || return
  instance=$(installation_identity /sys/module/nvidia_rs) || return
  if core_has_activation_id "$restore_activation_id"; then
    override=activation_id
  elif [[ $instance != "$previous_core_instance" ]] || sudo test -f "$legacy_restore_pending"; then
    sudo grep -Fxq -- "$instance" "$restored_core_snapshot" 2>/dev/null || return 1
  fi
  sudo sh tools/load_nvdriver_module.sh --locked --check-saved-core-options "$restore_dir" "$override"
}

remove_replacement() {
  if ! core_has_activation_id "$activation_id"; then
    echo "ABORT: the loaded nvidia_rs core was not activated by this install; unload it, then rerun the installer." >&2
    if sudo test -f "$legacy_restore_pending"; then
      echo "A legacy core restore was in progress. See interrupted legacy rollback in docs/INSTALL.md." >&2
    fi
    return 1
  fi
  local mounted
  local -a aliases=()
  if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
    sudo touch "$persistenced_pending" || return
    sudo systemctl stop nvidia-persistenced || return
  fi
  mounted=$(sudo bash tools/bind_dev_nodes.sh --list-bound) || return
  if [ -n "$mounted" ]; then
    mapfile -t aliases <<< "$mounted"
    apply_aliases --unbind "${aliases[@]}" || return
  fi
  unbind_nvdriver || return
  unload_nvdriver
}

rollback_pending_activation() {
  if [[ $journal_kind = activation ]]; then
    verify_saved_bindings "${saved_bindings[@]}" || return
    if [ -d /sys/module/nvidia_rs ] && ! previous_core_is_loaded; then
      remove_replacement || return
    fi
  fi
  finish_rollback
}

rollback_activation() {
  local status=$1
  if [ -e "$activation_pending" ] && ! rollback_pending_activation; then
    echo "ABORT: rollback incomplete; an interrupted activation still needs recovery." >&2
  fi
  exit "$status"
}

persistenced_pending=/run/nvdriver-persistenced.was-active
restore_dir=/run/nvdriver-core-rollback
activation_pending=$nvdriver_activation_pending
binding_snapshot=$restore_dir/pci-bindings
alias_snapshot=$restore_dir/device-aliases
installation_snapshot=$restore_dir/module-installation
dependency_restore_pending=$restore_dir/depmod-pending
restored_core_snapshot=$restore_dir/restored-core-instance
legacy_restore_pending=$restore_dir/legacy-restore-pending
journal_version=v3
journal_kind=activation
saved_bindings=()
saved_aliases=()
declare -A binding_devices=()
declare -A alias_devices=()
declare -A gpu_minors=()
recover_pending_activation() {
  [ -e "$activation_pending" ] || return 0
  read_installation_snapshot
  if [[ $journal_kind = activation ]]; then
    read_saved_aliases
    read_saved_bindings
  fi
  rollback_pending_activation
  if [[ $journal_kind = disk ]]; then
    echo "Previous driver installation restored. Rerun the installer to attempt the upgrade." >&2
  else
    echo "Previous driver activation restored. Rerun the installer to attempt the upgrade." >&2
  fi
  exit 1
}

if [ -e "$activation_pending" ]; then
  acquire_sudo_dma_retention_lock --recovery
  recover_pending_activation
  release_sudo_dma_retention_lock
fi
check_saved_module_policy
build_modules
acquire_sudo_dma_retention_lock --recovery
recover_pending_activation
check_saved_module_policy
require_kernel_module_build_ids
preflight_status=0
prepare_dma_retention preflight kernel-open/nvidia_rs_dma_retention.ko || preflight_status=$?
case "$preflight_status" in
  0) ;;
  2)
    bound_gpus=(/sys/bus/pci/drivers/nvidia_rs/????:*:*.*)
    if [ -e "$persistenced_pending" ] ||
      { [ -d /sys/module/nvidia_rs ] && [ ! -e "${bound_gpus[0]}" ]; }; then
      echo "ABORT: an interrupted activation still needs recovery and DMA claims prevent replacement." >&2
      exit 1
    fi
    ;;
  *) exit "$preflight_status" ;;
esac
previous_core_instance=$(installation_identity /sys/module/nvidia_rs)
if [ "$preflight_status" = 2 ]; then
  journal_kind=disk
  sudo install -d -m 0700 "$restore_dir"
fi
if [ "$previous_core_instance" != - ]; then
  sudo sh tools/load_nvdriver_module.sh --locked --save-pair "$restore_dir" "$INSTALL_DIR" "$INSTALL_DIR/nvidia_rs.ko"
elif [ "$preflight_status" = 0 ]; then
  sudo sh tools/load_nvdriver_module.sh --locked --save-retention "$restore_dir" "$INSTALL_DIR" \
    kernel-open/nvidia_rs_dma_retention.ko
fi

sudo install -d -m 0755 "$(dirname "$INSTALL_DIR")"
stage_dir=$(sudo mktemp -d /lib/modules/.nvdriver.XXXXXX)
trap clean_install_stage EXIT
sudo chmod 0755 "$stage_dir"
stage_dma_retention_pair kernel-open "$stage_dir" sudo
verify_dma_retention_pair "$stage_dir"
sudo install -m 0644 tools/load_nvdriver_module.sh tools/dma_retention_module.sh "$stage_dir/"
for ko in "${KO_FILES[@]:2}"; do
  sudo install -m 0644 "$ko" "$stage_dir/"
done

echo "== install =="
# Auto-extract packed pre-GSP firmware (GV100 / Maxwell / Pascal) from the local
# 580.178.04 nv-kernel.o_binary when present, so first-open bring-up works out of the box.
if [ "$EXTRACT_FIRMWARE" = "1" ] && [ -f tools/extract_gv100_firmware.py ]; then
  pre_gsp_dir=target/firmware/nvidia-rs/580.178.04
  pre_gsp_families=(gv100 gm20x gp100 gp10x)
  missing_families=()
  for family in "${pre_gsp_families[@]}"; do
    if [ ! -f "$pre_gsp_dir/$family.fw" ]; then
      missing_families+=("$family")
    fi
  done
  if [ "${#missing_families[@]}" -eq "${#pre_gsp_families[@]}" ]; then
    missing_families=(all)
  fi
  if [ "${#missing_families[@]}" -gt 0 ]; then
    for cand in \
      /usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary \
      /usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary \
      /usr/src/nvidia*/nvidia/nv-kernel.o_binary; do
      if [ -r "$cand" ]; then
        for family in "${missing_families[@]}"; do
          echo "Extracting pre-GSP firmware ($family) from $cand ..."
          python3 tools/extract_gv100_firmware.py --rm-object "$cand" --family "$family" || \
            echo "WARN: pre-GSP firmware extraction ($family) from $cand failed; continuing." >&2
        done
        break
      fi
    done
  fi
fi
# Install any extracted ROM/firmware packs (tools/extract_gv100_firmware.py writes
# under target/firmware) so first-open PMU/SEC2 bring-up finds them.
if [ -d target/firmware/nvidia-rs ]; then
  for fw in target/firmware/nvidia-rs/*/*.fw; do
    [ -e "$fw" ] || continue
    rel=${fw#target/firmware/}
    sudo install -d -m 0755 "/lib/firmware/$(dirname "$rel")"
    sudo install -m 0644 "$fw" "/lib/firmware/$rel"
  done
fi
# Copy GSP firmware blobs into /lib/firmware/nvidia/<ver>/ if found under /usr/src/nvidia*
# and not already installed.
for fwdir in /usr/src/nvidia*/firmware; do
  [ -d "$fwdir" ] || continue
  for gsp in "$fwdir"/gsp_*.bin; do
    [ -r "$gsp" ] || continue
    ver=$(basename "$(dirname "$fwdir")" | sed -E 's/^nvidia(-srv)?-//')
    if [ -n "$ver" ] && [ ! -f "/lib/firmware/nvidia/$ver/$(basename "$gsp")" ]; then
      sudo install -d -m 0755 "/lib/firmware/nvidia/$ver"
      sudo install -m 0644 "$gsp" "/lib/firmware/nvidia/$ver/$(basename "$gsp")"
    fi
  done
done
# Warn early when a host has non-580 stock GSP firmware (e.g. 595/620) but lacks the
# 580.178.04 / 580.196.07 GSP-RM blobs required by default ga10x_gsp=1 (#501).
if [ ! -f /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin ] && \
   [ ! -f /lib/firmware/nvidia/580.196.07/gsp_ga10x.bin ]; then
  other_gsp=$(ls /lib/firmware/nvidia/*/gsp_ga10x.bin 2>/dev/null | head -n 1 || true)
  if [ -n "$other_gsp" ]; then
    echo "WARN: /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin not found (only found $other_gsp)." >&2
    echo "      Do NOT copy a 595/620 blob into 580.178.04/; extract genuine 580.178.04 gsp_ga10x.bin" >&2
    echo "      (or gsp_tu10x.bin for Turing/GA100) from NVIDIA-Linux-x86_64-580.178.04.run." >&2
  fi
fi
publish_staged_install() {
  local -a core_snapshot=()
  previous_identity=$(installation_identity "$INSTALL_DIR") || return
  staged_identity=$(installation_identity "$stage_dir") || return
  if [[ $journal_kind = activation ]]; then
    if [ "$previous_core_instance" != - ]; then
      snapshot_bindings | sudo tee "$binding_snapshot" >/dev/null || return
      read_saved_bindings || return
      snapshot_aliases | sudo tee "$alias_snapshot" >/dev/null || return
      read_saved_aliases || return
    else
      sudo tee "$binding_snapshot" "$alias_snapshot" </dev/null >/dev/null || return
    fi
    activation_id=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n') || return
    restore_activation_id="restore-$activation_id"
    core_snapshot=("$previous_core_instance" "$activation_id" "$restore_activation_id")
  fi
  sudo rm -f "$dependency_restore_pending" "$restored_core_snapshot" "$legacy_restore_pending" || return
  printf '%s\n' "$journal_version $journal_kind $stage_dir $staged_identity $previous_identity ${core_snapshot[*]}" |
    sudo tee "$installation_snapshot" >/dev/null || return
  sudo touch "$activation_pending" || return
  if [[ $journal_kind = activation ]]; then
    unload_driver || return
  fi
  exchange_module_directories "$stage_dir" "$INSTALL_DIR" sudo || return
  sudo depmod -a "$KREL"
}

publish_staged_install || rollback_activation "$?"

activate_staged_install() {
  local -a rollback_args=(--rollback-snapshot "$restore_dir")
  local activation_arg="activation_id=$activation_id"
  echo "== reload =="
  if [[ $CONFIGURE_MODPROBE = 0 && $override_managed_compat = 0 &&
        ${ALLOW_MODPROBE_INSTALL_BYPASS:-0} != 1 ]]; then
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --retention "${rollback_args[@]}" || rollback_activation "$?"
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --modprobe "${modprobe_args[@]}" "$activation_arg" ||
      rollback_activation "$?"
  else
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --staged "${rollback_args[@]}" "${boot_args[@]}" \
      "$activation_arg" || rollback_activation "$?"
  fi
  if ! core_has_activation_id "$activation_id"; then
    echo "ABORT: could not verify ownership of the loaded nvidia_rs core." >&2
    rollback_activation 1
  fi
  echo "== verify =="
  loaded=$(modinfo -n nvidia_rs) || rollback_activation "$?"
  echo "module file: $loaded"
  verify_status=0
  running_module_matches_build nvidia_rs "$INSTALL_DIR/nvidia_rs.ko" || verify_status=$?
  case "$verify_status" in
    0) ;;
    1)
      echo "ABORT: loaded nvidia_rs build ID differs from freshly built module" >&2
      rollback_activation "$verify_status"
      ;;
    *)
      echo "ABORT: could not compare loaded nvidia_rs build ID with freshly built module." >&2
      rollback_activation "$verify_status"
      ;;
  esac
  select_activation_bindings || rollback_activation "$?"
  require_bindings "${activation_bindings[@]}" || rollback_activation "$?"
  if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
    if [ "$HAS_MODESET_KO" = "1" ]; then
      sudo modprobe nvidia_rs_modeset || rollback_activation "$?"
    fi
    if [ "$HAS_DRM_KO" = "1" ]; then
      sudo modprobe nvidia_rs_drm modeset=1 || rollback_activation "$?"
    fi
  fi
  if [ "$BUILD_BRIDGES" = "1" ]; then
    sudo modprobe nvidia_rs_uvm_bridge || true
    sudo modprobe nvidia_rs_modeset_bridge || true
  fi
}

if [ "$preflight_status" = 0 ]; then
  activate_staged_install
  activate_device_aliases || rollback_activation "$?"
  restart_persistenced "${activation_bindings[@]}" || rollback_activation "$?"
fi
sudo rm -f "$activation_pending"

if [ "$CONFIGURE_MODPROBE" = "1" ]; then
  echo "== configure modprobe & autoload =="
  {
    printf '%s\n' "$managed_modprobe_header"
    cat <<'EOF'
blacklist nouveau
blacklist nvidia
blacklist nvidia_drm
blacklist nvidia_modeset
blacklist nvidia_uvm
install nvidia /bin/false
install nvidia_drm /bin/false
install nvidia_modeset /bin/false
install nvidia_uvm /bin/false
alias char-major-195-* nvidia_rs
EOF
    printf 'install nvidia_rs_dma_retention %s\n' "$managed_retention_install"
    printf '%s %s %q' "install nvidia_rs $managed_install_start" "$compat_mode" "$compat_arg"
    printf '%s' ' $CMDLINE_OPTS; mode=$1; compat=$2; shift 2;'
    printf ' runtime_default=%s;' "$boot_runtime_default"
    printf '%s' ' for arg do shift; case "$arg" in'
    printf '%s' ' uvm_sysfs_compat|uvm-sysfs-compat|uvm_sysfs_compat=*|uvm-sysfs-compat=*)'
    printf '%s' ' [ "$mode" = force ] || compat=uvm_sysfs_compat${arg#"${arg%%=*}"};;'
    printf '%s' ' runtime_engines|runtime-engines|runtime_engines=*|runtime-engines=*) runtime_default=0; set -- "$@" "$arg";;'
    printf '%s' ' *) set -- "$@" "$arg";; esac; done;'
    printf '%s' ' [ "$runtime_default" = 0 ] || set -- "$@" runtime_engines=1;'
    printf '%s' ' if [ -f "$helper" ]; then'
    printf '%s' ' [ "$compat" = none ] || set -- "$compat" "$@"; exec /bin/sh "$helper" --staged "$@"; fi;'
    printf '%s' ' incomplete() { echo "ABORT: incomplete paired nvdriver installation in $dir." >&2; exit 1; };'
    printf '%s' ' [ ! -e "$dir/dma-retention-install.paired" ] || incomplete;'
    printf '%s' ' deps=$(modinfo -F depends nvidia_rs) || exit 1;'
    printf '%s' ' case ",$deps," in *,nvidia_rs_dma_retention,*) incomplete;; esac;'
    printf '%s\n' ' [ "$compat" = none ] || set -- "$@" "$compat"; exec modprobe --ignore-install nvidia_rs "$@"'
    if [ "${#common_args[@]}" -gt 0 ]; then
      printf '%s\noptions nvidia_rs' "$explicit_policy_marker"
      for arg in "${common_args[@]}"; do
        if [[ $arg =~ [[:space:]] ]]; then
          printf ' %s="%s"' "${arg%%=*}" "${arg#*=}"
        else
          printf ' %s' "$arg"
        fi
      done
      printf '\n'
    fi
    if [ "$LOAD_DESKTOP_KMS" = "1" ] && [ "$HAS_DRM_KO" = "1" ]; then
      echo "options nvidia_rs_drm modeset=1"
    fi
  } | sudo tee "$modprobe_conf" >/dev/null
  {
    echo "nvidia_rs"
    if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
      if [ "$HAS_MODESET_KO" = "1" ]; then
        echo "nvidia_rs_modeset"
      fi
      if [ "$HAS_DRM_KO" = "1" ]; then
        echo "nvidia_rs_drm"
      fi
    fi
    if [ "$BUILD_BRIDGES" = "1" ]; then
      echo "nvidia_rs_uvm_bridge"
      echo "nvidia_rs_modeset_bridge"
    fi
  } | sudo tee /etc/modules-load.d/nvdriver.conf >/dev/null
fi

if [ "$CONFIGURE_UDEV" = "1" ]; then
  echo "== configure udev permissions (real bind-mounted /dev/nvidia* nodes via systemd) =="
  sudo tee /etc/udev/rules.d/70-nvdriver.rules >/dev/null <<'EOF'
# Managed by nvdriver ./install.sh (set CONFIGURE_UDEV=0 to opt out)
# Note: /dev/nvidia* symlinks are intentionally omitted because nvidia-ctk cdi generate skips
# symlinks (#158); nvdriver-devnodes.service creates real bind mounts at boot.
# /dev/char/195:* symlinks are published so NVML char-major-195 lookups succeed (#178).
KERNEL=="nvidia-rs-rmapi-ctl", MODE="0666", SYMLINK+="char/195:255"
KERNEL=="nvidia-rs-uvm", MODE="0666", SYMLINK+="char/504:0"
KERNEL=="nvidia-rs-modeset", MODE="0666", SYMLINK+="char/195:254"
KERNEL=="nvidia-rs-rmapi-gpu[0-9]*", MODE="0666", SYMLINK+="char/195:%n"
# Standalone DRM KMS/render nodes exposed by nvidia_rs_drm
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", DRIVERS=="nvidia_rs", MODE="0660"
SUBSYSTEM=="drm", KERNEL=="renderD[0-9]*", DRIVERS=="nvidia_rs", MODE="0666"
SUBSYSTEM=="drm", KERNEL=="card[0-9]*|renderD[0-9]*", DRIVERS=="nvidia_rs", TEST!="/etc/udev/rules.d/62-nvdriver-dev.rules", TEST!="/run/udev/rules.d/62-nvdriver-dev.rules", TAG+="uaccess"
EOF
  sudo udevadm control --reload-rules 2>/dev/null || true
fi

if [ "$BIND_DEV_NODES" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install boot-time /dev/nvidia* bind-mount service (Docker/CDI compatible) =="
  sudo install -m 0755 tools/bind_dev_nodes.sh /usr/local/sbin/nvdriver-bind-dev-nodes
  sudo tee /etc/systemd/system/nvdriver-devnodes.service >/dev/null <<'EOF'
[Unit]
Description=Bind-mount nvidia_rs character devices onto /dev/nvidia*
After=systemd-modules-load.service systemd-udev-trigger.service
Before=docker.service containerd.service nvidia-cdi-refresh.service nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=/bin/sh -c 'for i in $(seq 1 60); do [ -c /dev/nvidia-rs-rmapi-ctl ] && exit 0; sleep 1; done; exit 1'
ExecStart=/usr/local/sbin/nvdriver-bind-dev-nodes --bind
ExecStop=/usr/local/sbin/nvdriver-bind-dev-nodes --unbind

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload 2>/dev/null || true
  sudo systemctl enable nvdriver-devnodes.service 2>/dev/null || true

  # If NVIDIA Container Toolkit's nvidia-cdi-refresh.service is present, ensure the
  # generated CDI spec includes a read-only /dev/char bind mount so NVML inside
  # containers can resolve misc-major nvidia_rs nodes (#159).
  if systemctl list-unit-files nvidia-cdi-refresh.service 2>/dev/null | grep -q nvidia-cdi-refresh; then
    if ! python3 -c 'import yaml' >/dev/null 2>&1; then
      echo "WARN: NVIDIA CDI integration requires PyYAML for python3. Install it and restart nvidia-cdi-refresh.service." >&2
    fi
    sudo install -m 0755 tools/patch_cdi.py /usr/local/sbin/nvdriver-cdi-patch
    sudo install -d -m 0755 /etc/systemd/system/nvidia-cdi-refresh.service.d
    sudo tee /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf >/dev/null <<'EOF'
[Unit]
After=nvdriver-devnodes.service
[Service]
ExecStartPost=-/usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml
EOF
    sudo systemctl daemon-reload 2>/dev/null || true
  fi
fi

if [ "$preflight_status" = 2 ]; then
  sudo rm -f "$installation_snapshot" "$dependency_restore_pending"
  release_sudo_dma_retention_lock
  echo "WARN: nvdriver files updated on disk." \
    "Rerun the installer after outstanding DMA claims drain, or restart the host." >&2
  install_volta_forever
  exit 0
fi

echo "nvdriver installed and verified."

sudo rm -rf -- "$restore_dir"
release_sudo_dma_retention_lock
install_volta_forever
