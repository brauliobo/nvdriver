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
activation_via_sudo=1
case "$#:${1:-}" in
  0:) disk_recovery_only=0 ;;
  1:--recover-disk-only) disk_recovery_only=1 ;;
  *) echo "Usage: $0 [--recover-disk-only]" >&2; exit 2 ;;
esac

RUNNING_KREL=$(uname -r)
KREL=${KREL:-$RUNNING_KREL}
activation_kernel_release=$KREL
if [[ "$KREL" != "$RUNNING_KREL" ]]; then
  printf 'KREL=%s does not match running kernel %s. Use make modules_install with KERNEL_UNAME and INSTALL_MOD_PATH to stage for another kernel.\n' "$KREL" "$RUNNING_KREL" >&2
  exit 2
fi
SIGN_FILE=/lib/modules/$KREL/build/scripts/sign-file
MOK_PRIV=${MOK_PRIV:-/var/lib/shim-signed/mok/MOK.priv}
MOK_DER=${MOK_DER:-/var/lib/shim-signed/mok/MOK.der}
INSTALL_DIR=/lib/modules/$KREL/updates/nvdriver
STANDALONE_DESKTOP=${STANDALONE_DESKTOP:-1}
# On hosts where every NVIDIA GPU is a headless 3D controller (PCI class 0x030200,
# e.g. Tesla V100 SXM2/PCIe) with no VGA/display controller (0x030000), default
# LOAD_DESKTOP_KMS=0 unless explicitly overridden so Wayland compositors running
# on an iGPU do not bind libEGL_nvidia to a headless compute card (#994).
if [ -z "${LOAD_DESKTOP_KMS+x}" ]; then
  LOAD_DESKTOP_KMS="$STANDALONE_DESKTOP"
  if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
    nv_gpu_count=0
    nv_vga_count=0
    for d in /sys/bus/pci/devices/*; do
      [ -r "$d/vendor" ] && [ -r "$d/class" ] || continue
      if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ]; then
        cls="$(cat "$d/class" 2>/dev/null)"
        case "$cls" in
          0x0300*) nv_gpu_count=$((nv_gpu_count + 1)); nv_vga_count=$((nv_vga_count + 1)) ;;
          0x0302*) nv_gpu_count=$((nv_gpu_count + 1)) ;;
        esac
      fi
    done
    if [ "$nv_gpu_count" -gt 0 ] && [ "$nv_vga_count" -eq 0 ]; then
      LOAD_DESKTOP_KMS=0
      echo "note: detected $nv_gpu_count headless NVIDIA 3D controller(s) and no NVIDIA display controller; defaulting LOAD_DESKTOP_KMS=0 (pass LOAD_DESKTOP_KMS=1 to override)"
    fi
  fi
fi
BUILD_BRIDGES=${BUILD_BRIDGES:-1}
BIND_DEV_NODES=${BIND_DEV_NODES:-1}
CONFIGURE_MODPROBE=${CONFIGURE_MODPROBE:-1}
CONFIGURE_UDEV=${CONFIGURE_UDEV:-1}
AUTO_TUNE=${AUTO_TUNE:-1}
modprobe_conf=/etc/modprobe.d/nvdriver.conf
managed_modprobe_header='# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)'
managed_modprobe_trial_header='# Managed by nvdriver ./install.sh (AUTOLOAD=0: stock nvidia stays loadable on purpose)'
managed_install_dir='dir=/lib/modules/$(uname -r)/updates/nvdriver;'
managed_install_start="$managed_install_dir "'helper=$dir/load_nvdriver_module.sh; set --'
previous_retention_install="$managed_install_dir "'exec /bin/sh "$dir/load_nvdriver_module.sh" --retention'
managed_retention_install="$previous_retention_install "'$CMDLINE_OPTS'
# Autoloading at boot and the stock blacklist come as one package, and it is opt-in.
# AUTOLOAD=0 (default) writes module options only: the stock driver keeps loading at
# boot, so a reboot after a failed bring-up comes back with a working desktop instead
# of nvidia_rs_drm with fbdev=0 (no console, no framebuffer) while the blacklist keeps
# stock out and there is no way to see why. AUTOLOAD=1 is for a machine that runs
# nvidia_rs as its only display driver: blacklist stock, point char-major-195-* at
# nvidia_rs, and autoload the modules from modules-load.d.
AUTOLOAD=${AUTOLOAD:-0}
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
      if IFS= read -r header && [[ $header = "$managed_modprobe_header" || $header = "$managed_modprobe_trial_header" ]]; then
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
  local runtime_default=0 policy_sets_runtime=0 saved_defaults_runtime=0 managed_driver_version=
  local runtime_default_pattern='; runtime_default=1;'
  [[ -n ${MODPROBE_ARGS:-} || ${explicit_options[runtime_engines]:-0} = 1 ]] || runtime_default=1
  boot_runtime_default=$runtime_default
  effective_compat=$compat_arg
  saved_install_rule=0
  override_managed_compat=0
  activation_verify_kmod_softdeps <<< "$saved_policy" || return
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
      for arg in "${saved_args[@]}"; do
        if [[ $(module_option_name "$arg") = driver_version && $arg = *=* ]]; then
          managed_driver_version=${arg#*=}
        fi
      done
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
        driver_version) [[ $arg = *=* ]] && managed_driver_version=${arg#*=} ;;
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
  effective_driver_version=
  if use_managed_modprobe; then
    effective_driver_version=$managed_driver_version
    for arg in "${modprobe_args[@]}"; do
      if [[ $(module_option_name "$arg") = driver_version && $arg = *=* ]]; then
        effective_driver_version=${arg#*=}
      fi
    done
  else
    for arg in "${boot_args[@]}"; do
      if [[ $(module_option_name "$arg") = driver_version && $arg = *=* ]]; then
        effective_driver_version=${arg#*=}
      fi
    done
  fi
}

use_managed_modprobe() {
  [[ $CONFIGURE_MODPROBE = 0 && $saved_install_rule = 1 && $override_managed_compat = 0 &&
     ${ALLOW_MODPROBE_INSTALL_BYPASS:-0} != 1 ]]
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

# Two installs that select opposite AUTOLOAD modes must not interleave their
# policy writes: trial mode removes /etc/modules-load.d/nvdriver.conf, so a
# concurrent opt-in install could leave the stock blacklist in place with
# nothing to autoload at boot. The lock is taken before the unload phase, not
# around the configuration writes: refusing a stale lock after the display
# driver was already stopped and the module files replaced would leave the
# machine without the driver it booted with. It is released after the
# configuration writes complete (or on exit).
POLICY_LOCK=${NVDRIVER_POLICY_LOCK:-/run/lock/nvdriver-policy.lock}
POLICY_LOCK_HELD=0
release_policy_lock() {
  if [ "$POLICY_LOCK_HELD" = "1" ]; then
    POLICY_LOCK_HELD=0
    sudo rm -rf -- "$POLICY_LOCK" 2>/dev/null || true
  fi
}
acquire_policy_lock() {
  local tries=${NVDRIVER_POLICY_LOCK_TRIES:-60}
  # /run/lock is not guaranteed to exist (minimal images, hosts without systemd), and a
  # missing parent would turn every acquire into a full wait that ends in the ERROR path.
  # Use mkdir -p so existing parent directory permissions (e.g. /run/lock) are preserved.
  sudo mkdir -p -- "$(dirname -- "$POLICY_LOCK")" 2>/dev/null || true
  while ! sudo mkdir -- "$POLICY_LOCK" 2>/dev/null; do
    tries=$((tries - 1))
    if [ "$tries" -le 0 ]; then
      echo "ERROR: cannot create $POLICY_LOCK; another install may hold it - remove the directory once no install is running." >&2
      exit 3
    fi
    sleep 1
  done
  POLICY_LOCK_HELD=1
  trap on_install_exit EXIT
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
  HAS_NVDRIVER_TUNE_BIN=0
  if [ "$AUTO_TUNE" = "1" ] && [ -f src/tools/nvdriver-tune/Cargo.toml ] && command -v cargo >/dev/null 2>&1; then
    echo "== build nvdriver-tune =="
    cargo build --release --manifest-path src/tools/nvdriver-tune/Cargo.toml
    if [ -x target/release/nvdriver-tune ]; then
      HAS_NVDRIVER_TUNE_BIN=1
    fi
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
  if [ "$EXTRACT_FIRMWARE" = "1" ] && [ -f tools/stage_ad102_firmware.sh ]; then
    source tools/stage_ad102_firmware.sh
    stage_ad102_firmware /sys/bus/pci/devices /usr/src /lib/firmware "$MODPROBE_ARGS"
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
  activation_bind_aliases --unbind "${saved_aliases[@]}" || return
  unbind_nvdriver || return
  if [ "$UNLOAD_STOCK" = "1" ]; then
    activation_unload_stock || return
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
  require_bindings "$@" || return
  if sudo systemctl start nvidia-persistenced 2>/dev/null; then
    sudo rm "$persistenced_pending"
  else
    echo "ABORT: recovery incomplete; nvidia-persistenced did not restart." >&2
    return 1
  fi
}

snapshot_aliases() {
  local mounted alias bdf identity minor node_id origin records
  local -A gpu_by_alias=()
  mounted=$(activation_snapshot_aliases) || return
  if [[ $mounted =~ (^|$'\n')nvidia[0-9] ]]; then
    records=$(activation_resolve_gpu_bindings) || return
    while read -r bdf identity minor node_id origin; do
      [ -n "$bdf" ] || continue
      if [[ ${binding_devices[$bdf]:-} = "$identity" ]]; then
        gpu_by_alias[nvidia$minor]=$bdf
      fi
    done <<< "$records"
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
  local alias bdf resolved_bdf identity minor node_id origin records resolved=0
  local -a aliases=()
  local -A gpu_by_bdf=()
  for alias in "${saved_aliases[@]}"; do
    bdf=${alias_devices[$alias]}
    if [ -z "$bdf" ]; then
      aliases+=("$alias")
      continue
    fi
    if [ "$resolved" = 0 ]; then
      records=$(activation_resolve_gpu_bindings) || return
      while read -r resolved_bdf identity minor node_id origin; do
        [ -n "$resolved_bdf" ] || continue
        if [[ ${binding_devices[$resolved_bdf]-missing} = "$identity" ||
              ${binding_devices[$resolved_bdf]-missing} = "" ]]; then
          gpu_by_bdf[$resolved_bdf]="$resolved_bdf $identity $minor $node_id $origin"
        fi
      done <<< "$records"
      resolved=1
    fi
    if [[ -z ${gpu_by_bdf[$bdf]:-} ]]; then
      echo "ABORT: could not resolve a GPU node for the saved PCI function $bdf." >&2
      return 1
    fi
    aliases+=(--gpu-binding "${gpu_by_bdf[$bdf]}")
  done
  activation_bind_aliases --bind "${aliases[@]}"
}

activate_device_aliases() {
  [ "$BIND_DEV_NODES" = 1 ] || return 0
  if [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; then
    # bind_dev_nodes.sh refuses to cover the stock driver's nodes; failing here under set -e would skip
    # the verify step after the host configuration above has already been written.
    if [ "$AUTOLOAD" = "1" ]; then
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now; nvdriver-devnodes.service binds them on the next boot, once the blacklist keeps stock nvidia out." >&2
    elif [ "$CONFIGURE_MODPROBE" = "0" ]; then
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now; nvdriver-devnodes.service binds them at boot once the module loading you manage yourself keeps stock nvidia out." >&2
    else
      echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now, and nvdriver-devnodes.service is not enabled (AUTOLOAD=0 does not autoload nvidia_rs at boot)." >&2
      echo "      Rerun with AUTOLOAD=1 to take over at boot, or with BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0 on a host that keeps stock nvidia for another GPU." >&2
    fi
    return 0
  fi
  sudo bash tools/bind_dev_nodes.sh --bind
}

restore_saved_aliases() {
  if ! bind_saved_aliases; then
    echo "ABORT: recovery incomplete; could not restore the saved device aliases." >&2
    return 1
  fi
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
  local bdf
  for bdf; do
    [ -n "${binding_devices[$bdf]}" ] || continue
    activation_verify_binding "$bdf" "${binding_devices[$bdf]}" || return
  done
}

require_bindings() {
  local bdf
  for bdf; do
    activation_require_bound_binding "$bdf" "${binding_devices[$bdf]}" || return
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

clean_install_stage() {
  local status=$?
  [ -n "${stage_dir:-}" ] || return "$status"
  [ ! -e "$activation_pending" ] || return "$status"
  sudo rm -rf -- "$stage_dir"
  return "$status"
}

on_install_exit() {
  local status=$?
  release_policy_lock
  clean_install_stage
  return "$status"
}

complete_installation_rollback() {
  activation_commit || return
  sudo rm -rf -- "$stage_dir" || return
  sudo rm -f "$installation_snapshot" "$dependency_restore_pending" "$disk_rollback_done" "$alias_snapshot" \
    "$restored_core_snapshot" "$legacy_restore_pending" "$stock_modules_snapshot" || return
  sudo rm -rf -- "$configuration_snapshot"
}

teardown_replacement() {
  if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
    sudo touch "$persistenced_pending" || return
    sudo systemctl stop nvidia-persistenced || return
  fi
  activation_unbind_current_aliases || return
  unbind_nvdriver || return
  unload_nvdriver
}

verify_activation_bindings() {
  verify_saved_bindings "${saved_bindings[@]}"
}

restore_activation_devices() {
  local snap_dir
  activation_restore_stock || return
  snap_dir=$(activation_snapshot_root "$restore_dir") || return
  if sudo test -f "$snap_dir/no-core"; then
    restart_persistenced
    return
  fi
  require_bindings "${saved_bindings[@]}" || return
  activation_loader --restore-desktop "$restore_dir" || return
  restore_saved_aliases || return
  restart_persistenced "${saved_bindings[@]}"
}

ensure_rollback_retention_image() {
  if ! sudo test -f "$restore_dir/replacement/nvidia_rs_dma_retention.ko"; then
    activation_record_replacement "$restore_dir" "$stage_dir/nvidia_rs_dma_retention.ko"
  fi
}

rollback_pending_activation() {
  activation_recover_disk || return
  if [[ $journal_kind = activation ]]; then
    read_saved_aliases || return
    read_saved_bindings || return
    ensure_rollback_retention_image || return
    if ! activation_recover_devices verify_activation_bindings teardown_replacement restore_activation_devices; then
      echo "Previous driver installation restored. Device recovery is still pending." >&2
      return 1
    fi
  fi
  complete_installation_rollback
}

rollback_activation() {
  local status=$1
  if [ -e "$activation_pending" ] && ! rollback_pending_activation; then
    echo "ABORT: rollback incomplete; an interrupted activation still needs recovery." >&2
  fi
  exit "$status"
}

persistenced_pending=/run/nvdriver-persistenced.was-active
activation_configure_journal /run/nvdriver-core-rollback
saved_bindings=()
saved_aliases=()
declare -A binding_devices=()
declare -A alias_devices=()
recover_pending_activation() {
  [ -e "$activation_pending" ] || return 0
  activation_pending_workspace install >/dev/null
  activation_read_journal
  if [[ $disk_recovery_only = 1 ]]; then
    activation_recover_disk
    sudo rm -f -- "$persistenced_pending"
    complete_installation_rollback
    echo "Previous driver installation restored. Saved device replay skipped."
    exit 0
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
if [[ $disk_recovery_only = 1 ]]; then
  echo "No interrupted installer activation is pending." >&2
  exit 1
fi
check_saved_module_policy
build_modules
acquire_sudo_dma_retention_lock --recovery
recover_pending_activation
check_saved_module_policy
require_kernel_module_build_ids
if [ "$CONFIGURE_MODPROBE" = "1" ] || [ "$CONFIGURE_UDEV" = "1" ] || [ "$BIND_DEV_NODES" = "1" ] ||
   [ "$AUTO_TUNE" = "1" ] || [ -e /etc/systemd/system/nvdriver-devnodes.service ] ||
   [ -e /etc/systemd/system/nvdriver-tune.service ]; then
  # The binder reconcile below writes systemd state even when every configuration
  # switch is off, so an existing unit puts that run in the same lock domain as an
  # install that enables it: without the lock an all-off rerun could disable the
  # unit right after a concurrent opt-in install enabled it.
  acquire_policy_lock
fi
sudo install -d -m 0755 "$(dirname "$INSTALL_DIR")"
stage_dir=$(sudo mktemp -d /lib/modules/.nvdriver.XXXXXX)
trap on_install_exit EXIT
sudo chmod 0755 "$stage_dir"
stage_dma_retention_pair kernel-open "$stage_dir" sudo
verify_dma_retention_pair "$stage_dir"
sudo install -m 0644 tools/load_nvdriver_module.sh tools/dma_retention_module.sh "$stage_dir/"
for ko in "${KO_FILES[@]:2}"; do
  sudo install -m 0644 "$ko" "$stage_dir/"
done

preflight_status=0
activation_loader --preflight-retention "$restore_dir" \
  "$stage_dir/nvidia_rs_dma_retention.ko" || preflight_status=$?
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
previous_core_instance=$(activation_identity /sys/module/nvidia_rs)
if [ "$preflight_status" = 2 ]; then
  journal_kind=disk
fi
sudo rm -rf -- "$configuration_snapshot"
if [ "$previous_core_instance" != - ] || [ -d /sys/module/nvidia_rs_dma_retention ] || [ "$preflight_status" = 0 ]; then
  activation_loader --snapshot "$restore_dir" "$INSTALL_DIR" \
    "$stage_dir/nvidia_rs_dma_retention.ko" "$INSTALL_DIR/nvidia_rs.ko"
  previous_core_instance=$(sudo cat "$(activation_snapshot_root "$restore_dir")/core-instance")
fi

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
# Detect NVIDIA userspace library version mismatch early to prevent black screens on reboot (#1473).
detect_nv_lib_version() {
  local base="$1" soname="$2" lib target cand ver
  # Prefer the active SONAME symlink target (e.g. libcuda.so.1 -> libcuda.so.580.178.04)
  # so coexisting versions resolve to whichever library is actually active.
  for lib in \
    "/usr/lib/x86_64-linux-gnu/$soname" \
    "/usr/lib64/$soname" \
    "/usr/lib/$soname"; do
    [ -e "$lib" ] || continue
    target=$(readlink -f "$lib" 2>/dev/null || true)
    cand=$(basename "${target:-$lib}")
    ver=${cand#*.so.}
    if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
      printf '%s\n' "$ver"
      return 0
    fi
  done
  for lib in \
    /usr/lib/x86_64-linux-gnu/"${base}".so.*.* \
    /usr/lib64/"${base}".so.*.* \
    /usr/lib/"${base}".so.*.*; do
    [ -e "$lib" ] || continue
    cand=$(basename "$lib")
    ver=${cand#*.so.}
    if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
      printf '%s\n' "$ver"
      return 0
    fi
  done
}
check_userspace_version_mismatch() {
  local cuda_ver="" glx_ver="" ver configured_ver="" major="" any_unsupported=0
  cuda_ver=$(detect_nv_lib_version libcuda libcuda.so.1 || true)
  glx_ver=$(detect_nv_lib_version libGLX_nvidia libGLX_nvidia.so.0 || true)
  if [ -z "$cuda_ver" ] && [ -z "$glx_ver" ]; then
    return 0
  fi
  if [ -n "$cuda_ver" ] && [ -n "$glx_ver" ] && [ "$cuda_ver" != "$glx_ver" ]; then
    echo "WARN: installed NVIDIA userspace libraries disagree: libcuda=$cuda_ver vs libGLX_nvidia=$glx_ver (#1473)." >&2
    echo "      Align both packages to the same supported version (580/615/620/621) before rebooting." >&2
  fi
  configured_ver="${effective_driver_version:-}"
  for ver in "$cuda_ver" "$glx_ver"; do
    [ -n "$ver" ] || continue
    major="${ver%%.*}"
    if [ "$major" != "580" ] && [ "$major" != "615" ] && [ "$major" != "620" ] && [ "$major" != "621" ]; then
      any_unsupported=1
      echo "WARN: installed NVIDIA userspace ($ver) is outside supported nvdriver profiles (580/615/620/621, #1473)." >&2
      echo "      Install matching 580.178.04 / 580.196.07 / 620.x userspace and pin it (e.g. apt-mark hold / pacman IgnorePkg)." >&2
    elif [ -n "$configured_ver" ] && [ "$configured_ver" != "auto" ] && [ "$configured_ver" != "$ver" ]; then
      echo "WARN: installed NVIDIA userspace ($ver) does not match configured driver_version=$configured_ver (#1473)." >&2
      echo "      A version mismatch can cause a black screen on reboot. Either pass" >&2
      echo "      MODPROBE_ARGS=\"driver_version=$ver ...\" or align/pin your NVIDIA userspace package." >&2
    fi
  done
  if [ "$any_unsupported" = "0" ]; then
    echo "Detected NVIDIA userspace libraries: libcuda=${cuda_ver:-none} libGLX_nvidia=${glx_ver:-none}"
  fi
}
check_userspace_version_mismatch

publish_staged_install() {
  if [[ $journal_kind = activation ]]; then
    if [ "$previous_core_instance" != - ]; then
      activation_snapshot_bindings | sudo tee "$binding_snapshot" >/dev/null || return
      read_saved_bindings || return
      snapshot_aliases | sudo tee "$alias_snapshot" >/dev/null || return
      read_saved_aliases || return
    else
      sudo tee "$binding_snapshot" "$alias_snapshot" </dev/null >/dev/null || return
    fi
    activation_snapshot_stock "$UNLOAD_STOCK" | activation_root tee "$stock_modules_snapshot" >/dev/null || return
  fi
  activation_stage_transaction teardown_install_snapshot
}

teardown_install_snapshot() {
  if [[ $journal_kind = activation ]]; then
    if use_managed_modprobe; then activation_loader --verify-kmod "$INSTALL_DIR" || return; fi
    verify_saved_bindings "${saved_bindings[@]}" || return
    unload_driver || return
  fi
}

publish_staged_install || rollback_activation "$?"

activate_staged_install() {
  local -a rollback_args=(--rollback-snapshot "$restore_dir")
  local activation_arg="activation_id=$activation_id"
  echo "== reload =="
  if use_managed_modprobe; then
    local -a managed_modprobe_args=()
    local arg
    for arg in "${modprobe_args[@]}"; do
      if [[ $arg = *=*[[:space:]]* && $arg != *\"* ]]; then
        arg="${arg%%=*}=\"${arg#*=}\""
      fi
      managed_modprobe_args+=("$arg")
    done
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --retention "${rollback_args[@]}" || rollback_activation "$?"
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --modprobe "${rollback_args[@]}" \
      "${managed_modprobe_args[@]}" "$activation_arg" ||
      rollback_activation "$?"
  else
    sudo sh "$INSTALL_DIR/load_nvdriver_module.sh" --locked --staged "${rollback_args[@]}" "${boot_args[@]}" \
      "$activation_arg" || rollback_activation "$?"
  fi
  if ! activation_core_has_id "$activation_id"; then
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
fi

# Module options and paired-loader rules are the same in both modes; only the
# stock blacklist, char-major-195 alias, and modules-load entry differ.
nvdriver_modprobe_options() {
  local arg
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
}

write_install_configuration() {
if [ "$CONFIGURE_MODPROBE" = "1" ]; then
  echo "== configure modprobe & autoload (AUTOLOAD=$AUTOLOAD) =="
  if [ "$AUTOLOAD" = "1" ]; then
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
      nvdriver_modprobe_options
    } | activation_write_configuration "$modprobe_conf" || return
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
    } | activation_write_configuration /etc/modules-load.d/nvdriver.conf || return
    echo "note: stock nvidia is blacklisted and nvidia_rs loads at boot via /etc/modules-load.d/nvdriver.conf"
  else
    # Options and paired-loader rules only: no stock blacklist, no stock install override,
    # no char-major-195 alias, so the stock driver still loads at boot and takes the card
    # back on a reboot. The autoload entry goes first and the blacklist is dropped after it:
    # an interrupted conversion then boots with stock still blacklisted and nothing loading
    # nvidia_rs, which leaves the console to the firmware driver. The other order would drop
    # the blacklist while nvidia_rs still autoloads, so a reboot could put nvidia_rs_drm
    # (fbdev=0) in front of the stock driver trial mode is meant to bring back. Both files
    # are read back below.
    if [ -e /etc/modules-load.d/nvdriver.conf ]; then
      activation_save_configuration /etc/modules-load.d/nvdriver.conf || return
      sudo rm -f /etc/modules-load.d/nvdriver.conf || return
      echo "note: removed /etc/modules-load.d/nvdriver.conf so the next boot does not autoload nvidia_rs"
    fi
    {
      printf '%s\n' "$managed_modprobe_trial_header"
      nvdriver_modprobe_options
    } | activation_write_configuration "$modprobe_conf" || return
    # A leftover autoload entry or a blacklist means the conversion stopped half-way, so
    # the next boot would not end the trial. Fail now and name the fix instead of leaving
    # a machine that silently ignores the fallback it was promised.
    if [ -e /etc/modules-load.d/nvdriver.conf ] ||
       grep -qE '^[[:space:]]*(blacklist[[:space:]]+nvidia|install[[:space:]]+nvidia[[:space:]])' "$modprobe_conf"; then
      echo "ABORT: the trial configuration is only half applied (an nvdriver autoload entry or a stock nvidia blacklist is still in place). Rerun ./install.sh before rebooting." >&2
      return 1
    fi
    echo "note: nvidia_rs loads in this run only, and stock nvidia comes back on the next boot; pass AUTOLOAD=1 to blacklist stock and autoload nvidia_rs at boot"
    echo "      this rewrites the live configuration only: if the initramfs still carries an earlier nvdriver blacklist, rebuild it before rebooting (Step 5 in docs/INSTALL.md)"
  fi
fi

if [ "$CONFIGURE_MODPROBE" != "1" ]; then
  echo "note: CONFIGURE_MODPROBE=0 leaves boot-time policy alone: nothing was written to or removed from /etc/modprobe.d or /etc/modules-load.d, so what loads or blacklists NVIDIA modules at boot is still yours to change"
fi

if [ "$CONFIGURE_UDEV" = "1" ]; then
  echo "== configure udev permissions (real bind-mounted /dev/nvidia* nodes via systemd) =="
  activation_write_configuration /etc/udev/rules.d/70-nvdriver.rules <<'EOF' || return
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
fi

if [ "$BIND_DEV_NODES" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install boot-time /dev/nvidia* bind-mount service (Docker/CDI compatible) =="
  activation_install_configuration 0755 tools/bind_dev_nodes.sh /usr/local/sbin/nvdriver-bind-dev-nodes || return
  activation_write_configuration /etc/systemd/system/nvdriver-devnodes.service <<'EOF' || return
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

  # If NVIDIA Container Toolkit's nvidia-cdi-refresh.service is present, ensure the
  # generated CDI spec includes a read-only /dev/char bind mount so NVML inside
  # containers can resolve misc-major nvidia_rs nodes (#159).
  if systemctl list-unit-files nvidia-cdi-refresh.service 2>/dev/null | grep -q nvidia-cdi-refresh; then
    if ! python3 -c 'import yaml' >/dev/null 2>&1; then
      echo "WARN: NVIDIA CDI integration requires PyYAML for python3. Install it and restart nvidia-cdi-refresh.service." >&2
    fi
    activation_install_configuration 0755 tools/patch_cdi.py /usr/local/sbin/nvdriver-cdi-patch || return
    sudo install -d -m 0755 /etc/systemd/system/nvidia-cdi-refresh.service.d || return
    activation_write_configuration /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf <<'EOF' || return
[Unit]
After=nvdriver-devnodes.service
[Service]
ExecStartPost=-/usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml
EOF
  fi
  sudo systemctl daemon-reload 2>/dev/null || true
fi

# Whether the boot-time binder is armed follows one question: is nvidia_rs
# expected to load at boot? It is under AUTOLOAD=1, and it is on a host that
# manages module loading itself (CONFIGURE_MODPROBE=0), where disabling the
# binder would leave a driver that loads but no /dev/nvidia* nodes for the
# workloads that rely on them. Trial mode loads nvidia_rs for this boot only, so
# nothing would create the control node: the unit would wait 60 s, fail, and
# delay docker, containerd, CDI refresh and nvidia-persistenced that order
# themselves after it. This check runs outside the block above on purpose, so a
# rerun with BIND_DEV_NODES=0 disables a unit an earlier run installed.
if command -v systemctl >/dev/null 2>&1 && [ -e /etc/systemd/system/nvdriver-devnodes.service ]; then
  activation_save_configuration /etc/systemd/system/multi-user.target.wants/nvdriver-devnodes.service || return
  if [ "$BIND_DEV_NODES" = "1" ] && { [ "$AUTOLOAD" = "1" ] || [ "$CONFIGURE_MODPROBE" = "0" ]; }; then
    sudo systemctl enable nvdriver-devnodes.service || return
  else
    sudo systemctl disable nvdriver-devnodes.service 2>/dev/null || true
    if [ "$BIND_DEV_NODES" != "1" ]; then
      echo "note: nvdriver-devnodes.service is disabled (BIND_DEV_NODES=0: no /dev/nvidia* bind mounts at boot)"
    else
      echo "note: nvdriver-devnodes.service is installed but not enabled (AUTOLOAD=0: nvidia_rs does not autoload at boot)"
    fi
  fi
fi

if [ "$HAS_NVDRIVER_TUNE_BIN" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install automatic per-GPU calibrator & fault ratchet (nvdriver-tune.service) =="
  sudo install -m 0755 target/release/nvdriver-tune /usr/local/sbin/nvdriver-tune || return
  activation_write_configuration /etc/systemd/system/nvdriver-tune.service <<'EOF' || return
[Unit]
Description=Per-GPU silicon calibrator, profile applier, and fault ratchet for nvidia_rs
ConditionPathIsDirectory=/sys/module/nvidia_rs/parameters
After=systemd-modules-load.service systemd-udev-trigger.service nvdriver-devnodes.service

[Service]
Type=simple
Nice=19
IOSchedulingClass=idle
ExecStart=/usr/local/sbin/nvdriver-tune watch
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload 2>/dev/null || true
fi
if command -v systemctl >/dev/null 2>&1 && [ -e /etc/systemd/system/nvdriver-tune.service ]; then
  activation_save_configuration /etc/systemd/system/multi-user.target.wants/nvdriver-tune.service || return
  if [ "$AUTO_TUNE" = "1" ] && { [ "$AUTOLOAD" = "1" ] || [ "$CONFIGURE_MODPROBE" = "0" ]; }; then
    sudo systemctl enable nvdriver-tune.service 2>/dev/null || true
  else
    sudo systemctl disable nvdriver-tune.service 2>/dev/null || true
    if [ "$AUTO_TUNE" != "1" ]; then
      echo "note: nvdriver-tune.service is disabled (AUTO_TUNE=0)"
    else
      echo "note: nvdriver-tune.service is installed but not enabled (AUTOLOAD=0: trial boot)"
    fi
  fi
fi

if [ "$CONFIGURE_UDEV" = "1" ]; then
  activation_reload_udev_rules "$journal_kind" || return
fi
}

write_install_configuration || rollback_activation "$?"
release_policy_lock
if [[ $journal_kind = disk ]]; then
  activation_commit
else
  restart_persistenced "${activation_bindings[@]}" || rollback_activation "$?"
  activation_commit activation_core_has_id "$activation_id" || rollback_activation "$?"
fi
if [ "$preflight_status" = 2 ]; then
  sudo rm -f "$installation_snapshot" "$dependency_restore_pending"
  sudo rm -rf -- "$configuration_snapshot"
  release_sudo_dma_retention_lock
  echo "WARN: nvdriver files updated on disk." \
    "Rerun the installer after outstanding DMA claims drain, or restart the host." >&2
  install_volta_forever
  exit 0
fi

echo "nvdriver installed and verified."

if [ "$AUTO_TUNE" = "1" ] && [ -e /etc/systemd/system/nvdriver-tune.service ] && command -v systemctl >/dev/null 2>&1; then
  sudo systemctl start nvdriver-tune.service 2>/dev/null || true
fi

sudo rm -rf -- "$restore_dir"
release_sudo_dma_retention_lock
install_volta_forever
