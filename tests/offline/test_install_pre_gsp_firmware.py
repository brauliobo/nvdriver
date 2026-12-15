"""Exercise installer configuration and pre-GSP firmware staging in a private namespace."""
import contextlib
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PACKS = ("gv100.fw", "gm20x.fw", "gp100.fw", "gp10x.fw")
FIRMWARE = Path("nvidia-rs/580.178.04")
STAGED = Path("target/firmware") / FIRMWARE
RM_OBJECT = Path("nvidia-580.178.04/nvidia/nv-kernel.o_binary")
RETENTION = "nvidia_rs_dma_retention"
BUILD_ID = ".note.gnu.build-id"
LEGACY_IOCTL_SHIM = """
from pathlib import Path

def ioctl(fd, request, buffer):
    if request != 0xc90046c8:
        raise ValueError(f"unexpected ioctl request {request:#x}")
    buffer[:] = Path("/work/cards").read_bytes()
    return 0
"""
HOOKS = r"""
make() {
    [ "${FAIL_BUILD:-0}" = 0 ] || return 96
    if [ -f /work/policy-during-build ]; then
        flock /run/nvdriver-dma-retention.lock cp /work/policy-during-build /etc/modprobe.d/10-site.conf
    fi
}
uname() { echo "${TEST_KERNEL:-test-kernel}"; }
lsmod() {
    for module in nvidia nvidia_uvm nvidia_modeset nvidia_drm nvidia_rs nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem nvidia_rs_modeset_bridge nvidia_rs_uvm_bridge; do
        if [ -d "/sys/module/$module" ]; then printf '%s 0 0\n' "$module"; fi
    done
}
mokutil() { return 1; }
cp() {
    if [ "${ACTIVATION_COPY_FAILURE:-}" ] && [[ ${!#} = /work/tmp/nvdriver-pair.*/* || ${!#} = /work/tmp/nvdriver-pair.* ]]; then
        if [ "$ACTIVATION_COPY_FAILURE" = mismatched ]; then
            command cp /work/built.build-id /sys/module/nvidia_rs_dma_retention/notes/.note.gnu.build-id
        fi
        return 1
    fi
    command cp "$@"
}
systemctl() {
    case "$1" in
        is-active) test -e /work/service-active ;;
        stop|start)
            if [ "$1" = start ] && [ -n "${CHECK_STOCK_ROLLBACK:-}" ]; then
                [ -d /sys/module/nvidia_drm ] || return 1
            fi
            printf '%s\n' "$1" >> /work/service-events
            if [ "$1" = stop ]; then rm /work/service-active; else touch /work/service-active; fi ;;
    esac
}
modprobe() {
    case "$1" in
        --show-depends)
            printf 'insmod /lib/modules/test-kernel/updates/nvdriver/nvidia_rs.ko\n'
            printf 'insmod /lib/modules/test-kernel/updates/nvdriver/nvidia_rs_dma_retention.ko\n' ;;
        -c)
            if [ -f /work/policy-during-build ]; then
                if flock -n /run/nvdriver-dma-retention.lock true; then
                    echo unlocked
                else
                    echo locked
                fi >> /work/policy-reads
            fi
            if [ "${ROOT_RETENTION_OPTION:-}" ] && [ "${PRIVILEGED_RETENTION_PREFLIGHT:-0}" = 1 ]; then
                printf 'options nvidia_rs_dma_retention retained_dma_flr=%s\n' "$ROOT_RETENTION_OPTION"
            fi
            /work/host-tools/modprobe -C /etc/modprobe.d -c ;;
        hwmon) printf 'modprobe hwmon\n' >> /work/module-commands ;;
        --ignore-install)
            shift
            case "$1" in nvidia|nvidia_uvm|nvidia_modeset|nvidia_drm) ;; *) return 98 ;; esac
            printf 'modprobe %s\n' "$1" >> /work/module-commands
            [ "${FAIL_STOCK_RELOAD:-}" != "$1" ] || return 1
            mkdir "/sys/module/$1"
            printf '0\n' > "/sys/module/$1/refcnt" ;;
        nvidia_rs_drm) insmod "/lib/modules/test-kernel/updates/nvdriver/$1.ko" "${@:2}" ;;
        nvidia_rs)
            shift
            local -a policy=()
            for arg; do [[ $arg = activation_id=* ]] || policy+=("$arg"); done
            printf '%s\n' "${policy[*]}" >> /work/modprobe-events
            local directive module arguments cmdline arg name
            local -a options=() explicit=("$@")
            local -A overridden=()
            for arg; do
                name=${arg%%=*}
                overridden[${name//-/_}]=1
            done
            local rule=
            while read -r directive module arguments; do
                [ "$module" = nvidia_rs ] || continue
                if [ "$directive" = options ]; then
                    eval "set -- $arguments"
                    for arg; do
                        name=${arg%%=*}
                        [ "${overridden[${name//-/_}]:-0}" = 1 ] || options+=("$arg")
                    done
                elif [ "$directive" = install ]; then
                    rule=$arguments
                fi
            done < <(/work/host-tools/modprobe -C /etc/modprobe.d -c)
            if [ -n "$rule" ]; then
                cmdline=
                for arg in "${options[@]}" "${explicit[@]}"; do
                    case "$arg" in
                        *' '*)
                            case "$arg" in
                                *\"*) cmdline="${cmdline:+$cmdline }$arg" ;;
                                *) cmdline="${cmdline:+$cmdline }\"$arg\"" ;;
                            esac
                            ;;
                        *) cmdline="${cmdline:+$cmdline }$arg" ;;
                    esac
                done
                rule=${rule//\$CMDLINE_OPTS/$cmdline}
                bash -c "${rule//\/bin\/sh/\/bin\/bash}"
            else
                . /work/tools/dma_retention_module.sh
                insmod_with_supported_nvdriver_args /lib/modules/test-kernel/updates/nvdriver/nvidia_rs.ko \
                    "${options[@]}" "${explicit[@]}"
            fi ;;
        *) return 1 ;;
    esac
}
modinfo() {
    if [ "$1" = -n ]; then
        echo "/lib/modules/test-kernel/updates/nvdriver/$2.ko"
    else
        /work/host-tools/modinfo "$@"
    fi
}
unbind() {
    read -r bdf
    printf '%s\n' "$bdf" >> /work/unbind-events
    [ "${FAIL_TEARDOWN:-}" != unbind ] || return 88
    rm "/sys/bus/pci/drivers/nvidia_rs/$bdf"
    if [ "${PIN_ON_UNBIND:-}" = 1 ]; then
        printf '2\n' > /sys/module/nvidia_rs_dma_retention/refcnt
        if [ "${DROP_SAVED_CORE:-}" = 1 ]; then
            rm -f /run/nvdriver-core-rollback/nvidia_rs.ko /run/nvdriver-core-rollback/current/nvidia_rs.ko
        fi
    fi
}
tee() {
    if [ "$#" -eq 1 ] && [ "$1" = /sys/module/nvidia_rs_dma_retention/parameters/retained_dma_flr ]; then
        local value
        IFS= read -r -d '' value || return
        printf '%s\n' "$value" > "$1"
    else
        command tee "$@"
    fi
}
probe_nvdriver() {
    local target device bdf driver=/sys/bus/pci/drivers/nvidia_rs
    read -r target < /sys/module/nvidia_rs/parameters/pci_target
    for device in /sys/bus/pci/devices/????:*:*.*; do
        [ -e "$device" ] || continue
        bdf=${device##*/}
        case ",$target," in
            ",*,"|*",$bdf,"*) mkdir -p "$driver" && ln -sfn "../../devices/$bdf" "$driver/$bdf" || return ;;
        esac
    done
}
insmod() {
    local filename=$1 module=${1##*/}
    shift
    module=${module%.ko}
    if [[ $module = nvidia_rs && ${FOREIGN_ACTIVATION:-} = "races staged load" &&
          $* == *activation_id=* ]]; then
        insmod "$filename" pci_target=0000:02:00.0 runtime_engines=1
        mkdir -p /sys/bus/pci/devices/0000:02:00.0
        ln -s ../../devices/0000:02:00.0 /sys/bus/pci/drivers/nvidia_rs/0000:02:00.0
        touch /work/service-active /work/nvidiactl-mounted
        return 1
    fi
    printf 'insmod %s\n' "$module" >> /work/module-commands
    if [ "$module" = nvidia_rs ]; then
        if [ ! -f /run/nvdriver-core-rollback/no-retention ] && [ ! -f /run/nvdriver-core-rollback/current/no-retention ]; then
            [ -d /sys/module/nvidia_rs_dma_retention ] || return 1
        fi
        if [ "${FAIL_NEW_CORE:-0}" = 1 ] && cmp -s "$filename" /work/built.ko; then
            if [ "${CHECK_BOOT_POLICY_FAILURE:-}" = 1 ]; then
                cat /sys/module/nvidia_rs_dma_retention/parameters/retained_dma_flr > /work/failed-core-policy
            fi
            printf '%s\n' "${REPLACEMENT_CLAIMS:-0}" > /sys/module/nvidia_rs_dma_retention/refcnt
            return 1
        fi
        local -a policy=()
        for option in "$@"; do
            case "$option" in
                activation_id=*) printf '%s\n' "${option#*=}" > /work/activation-id ;;
                *) policy+=("$option") ;;
            esac
        done
        printf '%s\n' "${policy[@]}" > /work/modprobe-args
        mkdir -p /sys/module/nvidia_rs/parameters
        printf '*\n' > /sys/module/nvidia_rs/parameters/pci_target
        if [ "${PIN_ON_UNBIND:-}" = 1 ]; then
            mkdir /sys/module/nvidia_rs_dma_retention/holders/nvidia_rs
            printf '2\n' > /sys/module/nvidia_rs_dma_retention/refcnt
        fi
    fi
    case "$module" in
        nvidia_rs_modeset|nvidia_rs_drm|nvidia_rs_uvm_bridge|nvidia_rs_modeset_bridge|nvidia_rs_peermem)
            [ "${FAIL_RESTORE_DESKTOP:-}" != "$module" ] || return 1
            printf '%s\n' "$@" > "/work/$module-args" ;;
    esac
    local name value
    for option in "$@"; do
        name=${option%%=*}
        value=${option#*=}
        if [[ $value == '"'*'"' ]]; then value=${value:1:-1}; fi
        mkdir -p "/sys/module/$module/parameters"
        printf '%s\n' "$value" > "/sys/module/$module/parameters/${name//-/_}"
    done
    if [ "$module" = nvidia_rs ] && [ "${CHECK_MISSING_ROLLBACK_BINDING:-}" != 1 ]; then
        probe_nvdriver || return
    fi
    if [[ $module = nvidia_rs && -n ${CHECK_GPU_ALIAS:-} ]]; then
        local gpu_b
        read -r gpu_b < /sys/module/nvidia_rs/parameters/pci_target
        gpu_b=${gpu_b%%,*}
        mkdir -p /sys/class/misc/nvidia-rs-rmapi-gpu0
        ln -sfn "/sys/bus/pci/drivers/nvidia_rs/$gpu_b" /sys/class/misc/nvidia-rs-rmapi-gpu0/device
    fi
    if [ "$module" = nvidia_rs ] && [ -n "${CHECK_DRM_UDEV:-}" ]; then
        mkdir -p /sys/bus/pci/devices/0000:01:00.0 /sys/bus/pci/drivers/nvidia_rs
        ln -sfn ../../devices/0000:01:00.0 /sys/bus/pci/drivers/nvidia_rs/0000:01:00.0
    fi
    mkdir -p "/sys/module/$module/notes"
    if [ "$module" = nvidia_rs_dma_retention ]; then printf '0\n' > "/sys/module/$module/refcnt"; fi
    if [ "${MISSING_NOTE:-}" = kernel ] || [ "${MISSING_NOTE:-}" = "$module" ]; then return 0; fi
    /work/host-tools/objcopy -j .note.gnu.build-id -O binary "$filename" "/sys/module/$module/notes/.note.gnu.build-id"
    printf 'insmod %s\n' "$module" >> /work/udev-order.log
}
rmmod() {
    printf 'rmmod %s\n' "$1" >> /work/module-commands
    [ "${FAIL_TEARDOWN:-}" != "$1" ] || return 88
    if [ "$1" = nvidia_rs ]; then
        local retention=/sys/module/nvidia_rs_dma_retention
        rm -f /sys/bus/pci/drivers/nvidia_rs/????:*:*.*
        rm -rf /sys/class/misc/nvidia-rs-rmapi-gpu[0-9]*
        if [ -d "$retention/holders/nvidia_rs" ]; then
            rmdir "$retention/holders/nvidia_rs"
            printf '%s\n' "$(($(cat "$retention/refcnt") - 1))" > "$retention/refcnt"
        fi
        if [ "${CHANGE_RETENTION_POLICY:-}" = 1 ]; then
            printf '0000:03:00.0\n' > "$retention/parameters/retained_dma_flr"
        fi
    else
        [ "$(cat "/sys/module/$1/refcnt")" = 0 ] || return 1
    fi
    if [ "$1" = nvidia_rs ]; then
        mv "/sys/module/$1" "$(mktemp -d /work/unloaded.XXXXXX)/$1"
    else
        rm -r "/sys/module/$1"
    fi
    if [ "$1" = nvidia_rs ] && [ "${INTERRUPT_AFTER_CORE_UNLOAD:-}" = 1 ]; then
        kill -KILL "$$"
    fi
}
sudo() {
    case "$1:${!#}" in
        -n:*) shift; sudo "$@" ;;
        rmmod:nvidia_rs)
            if [ "${INTERRUPT_BEFORE_CORE_UNLOAD:-0}" = 1 ]; then kill -KILL "$$"; fi
            "$@" ;;
        modprobe:-c|modprobe:nvidia|modprobe:nvidia_uvm|modprobe:nvidia_modeset|modprobe:nvidia_drm|modprobe:modeset=1|rmmod:*) "$@" ;;
        tee:/run/nvdriver-core-rollback/restored-core-instance)
            if [ "${INTERRUPT_RESTORING_CORE:-}" = legacy ]; then
                kill -KILL "$$"
                return 137
            fi
            "$@" ;;
        tee:/sys/bus/pci/drivers/nvidia_rs/unbind) unbind ;;
        tee:/sys/bus/pci/drivers/nvidia_rs/bind)
            read -r bdf
            [ "${FAIL_REBIND:-0}" = 0 ] || return 1
            if [ "${CHECK_MISSING_ROLLBACK_BINDING:-}" = 1 ]; then
                local device=/sys/bus/pci/devices/$bdf
                mv "$device" "$device.old"
                mkdir "$device"
            fi
            ln -s "../../devices/$bdf" "/sys/bus/pci/drivers/nvidia_rs/$bdf" ;;
        rm:/run/nvdriver-activation.pending)
            if [ -n "${INTERRUPT_AFTER_ACTIVATION:-}" ]; then kill -KILL "$$"; fi
            "$@" ;;
        install:/run/nvdriver-core-rollback*) "$@" ;;
        install:/lib/modules/.nvdriver.*/|install:/lib/firmware/*|install:/lib/modules/*)
            if [[ ${FAIL_PAIR_STAGE:-0} = 1 && $4 = kernel-open/nvidia_rs.ko ]]; then
                command install -m 0644 "$4" "${!#}"
                return 89
            fi
            "$@" ;;
        mktemp:/lib/modules/*|chmod:/lib/modules/*|rm:/lib/modules/*) "$@" ;;
        timeout:tools/read_nvdriver_gpu_minors.py)
            if [ -e /work/replace-before-resolving ]; then
                local device=/sys/bus/pci/devices/0000:01:00.0
                mv "$device" "$device.old"
                mkdir "$device"
                rm /work/replace-before-resolving
            fi
            PYTHONPATH=/work/fake-ioctl "$@" ;;
        python3:/lib/modules/*)
            [ "${FAIL_PAIR_SWITCH:-0}" = 0 ] || return 90
            if [[ ${FAIL_PAIR_RECOVERY:-0} = 1 && -f /work/depmod-events ]]; then return 91; fi
            if [ "${INTERRUPT_PUBLISH:-}" = "before exchange" ]; then
                kill -KILL "$$"
                return 137
            fi
            "$@" || return
            if [ "${INTERRUPT_PUBLISH:-}" = "after exchange" ]; then kill -KILL "$$"; fi ;;
        sh:*)
            shift
            if [[ ${3:-} = --preflight-retention ]]; then
                PRIVILEGED_RETENTION_PREFLIGHT=1 bash "$@" || return
            else
                bash "$@" || return
            fi
            if [[ ${2:-} = --locked && ${3:-} = --recover-pair &&
                  ${INTERRUPT_RESTORING_CORE:-} = modern ]]; then
                kill -KILL "$$"
            fi ;;
        tee:/lib/modules/*) "$@" ;;
        tee:/etc/modprobe.d/nvdriver.conf)
            mkdir -p /etc/modprobe.d
            printf '%s\n' "write-modprobe" >> /work/order.log
            if [ "${CHECK_DISK_CONFIG:-0}" != 0 ]; then
                "$@"
            else
                tee /work/modprobe.conf /etc/modprobe.d/nvdriver.conf > /dev/null
            fi ;;
        tee:/etc/modules-load.d/nvdriver.conf)
            mkdir -p /etc/modules-load.d
            printf '%s\n' "write-autoload" >> /work/order.log
            if [ "${CHECK_DISK_CONFIG:-0}" = interrupted ]; then "$@"; return; fi
            if [ "${CHECK_DISK_CONFIG:-0}" != 0 ]; then
                printf 'partial update\n' > "$2"
                return 89
            fi
            tee /work/modules-load.conf /etc/modules-load.d/nvdriver.conf > /dev/null ;;
        tee:/etc/systemd/system/nvdriver-devnodes.service)
            mkdir -p /etc/systemd/system
            cat > /etc/systemd/system/nvdriver-devnodes.service ;;
        tee:/etc/udev/rules.d/*) "$@" ;;
        mkdir:*|rm:/work/*|rm:/etc/modules-load.d/nvdriver.conf)
            printf '%s\n' "$1 ${!#}" >> /work/order.log
            "$@" ;;
        udevadm:*)
            printf '%s\n' "$*" >> /work/udev-events
            printf '%s\n' "$*" >> /work/udev-order.log
            if [ "${FAIL_GPU_ALIAS_CONFIG:-}" = replace ]; then touch /work/replace-before-resolving; fi
            [ -z "${CHECK_STOCK_ROLLBACK:-}${FAIL_GPU_ALIAS_CONFIG:-}" ] || return 89 ;;
        readlink:/etc/*|cp:/run/*|cp:/etc/*) "$@" ;;
        test:/usr/local/sbin/*|rm:/usr/local/sbin/*|systemctl:nvidia-persistenced|touch:/run/*|rm:/run/*|test:/run/*|test:/etc/*|rm:/etc/*|cat:/run/*|cat:/sys/*|tee:/run/*|objcopy:/run/*|cmp:*|grep:/run/*) "$@" ;;
        bash:*)
            case "$3" in
                --list-bound)
                    if [ -f /work/nvidiactl-mounted ]; then printf 'nvidiactl\n'; fi
                    if [ -n "${CHECK_GPU_ALIAS:-}" ]; then
                        if [ -d /work/bound-aliases ]; then
                            for alias in /work/bound-aliases/*; do
                                [ -e "$alias" ] && printf '%s\n' "${alias##*/}"
                            done
                        else
                            printf 'nvidia1\n'
                        fi
                    fi
                    if [ -f /work/nvidia-modeset-mounted ]; then printf 'nvidia-modeset\n'; fi ;;
                --bind)
                    if [ -n "${CHECK_GPU_ALIAS:-}" ]; then
                        printf '%q ' "$@" >> /work/gpu-alias-events
                        printf '\n' >> /work/gpu-alias-events
                        if [ "${CHECK_GPU_ALIAS:-}" = sysfs ] && [ -z "${FAIL_GPU_ALIAS_CONFIG:-}" ] && [ "$#" -eq 3 ]; then
                            BASH_ENV=/dev/null NV_RS_BIND_ALLOW_NONHOST_NS=1 PATH="/work/bind-stubs:$PATH" command "$@"
                            return
                        fi
                        return
                    fi
                    if [ "$#" -eq 3 ]; then
                        if [ "${CHECK_ALIAS_POLICY:-0}" = 1 ]; then
                            touch /work/nvidiactl-mounted
                            echo 'bind default' >> /work/alias-events
                        fi
                        return 0
                    fi
                    [ "$4:$5:$#" = --only:nvidiactl:5 ] || return 99
                    [ "${FAIL_RESTORE_ALIAS:-0}" = 0 ] || return 1
                    touch /work/nvidiactl-mounted
                    echo bind >> /work/alias-events ;;
                --unbind)
                    if [ -n "${CHECK_GPU_ALIAS:-}" ]; then
                        if [ -f /run/nvdriver-core-rollback/device-aliases ]; then
                            cp /run/nvdriver-core-rollback/device-aliases /work/saved-gpu-aliases
                        fi
                        printf '%q ' "$@" >> /work/gpu-alias-events
                        printf '\n' >> /work/gpu-alias-events
                        if [ "${CHECK_GPU_ALIAS:-}" = sysfs ] && [ -z "${FAIL_GPU_ALIAS_CONFIG:-}" ]; then
                            local rc=0
                            BASH_ENV=/dev/null unshare -Ur -m /bin/bash -c '
                                set -e
                                touch /dev/nvidia-rs-rmapi-gpu1 /dev/nvidia1
                                mount --bind /dev/full /dev/nvidia-rs-rmapi-gpu1
                                mount --bind /dev/full /dev/nvidia1
                                exec env BASH_ENV=/dev/null NV_RS_BIND_ALLOW_NONHOST_NS=1 PATH="/work/bind-stubs:$PATH" "$@"
                            ' _ "$@" || rc=$?
                            rm -f /dev/nvidia-rs-rmapi-gpu1 /dev/nvidia1
                            return "$rc"
                        fi
                        return
                    fi
                    [ "$4:$5:$#" = --only:nvidiactl:5 ] || [ "$4:$5:${6:-}:$#" = --only:nvidiactl:nvidia-modeset:6 ] || return 99
                    rm -f /work/nvidiactl-mounted /work/nvidia-modeset-mounted
                    echo unmount >> /work/alias-events
                    [ "${FAIL_TEARDOWN:-}" != aliases ] || return 88 ;;
                *) return 98 ;;
            esac ;;
        depmod:*)
            if [ "${FAIL_RESTORE_DEPMOD:-0}" = 1 ] &&
               [ -e /lib/modules/test-kernel/updates/nvdriver/previous-install ]; then
                return 92
            fi
            if [ -e /lib/modules/test-kernel/updates/nvdriver/nvidia_rs.ko ]; then
                core_hash=$(sha256sum /lib/modules/test-kernel/updates/nvdriver/nvidia_rs.ko | awk '{print $1}')
                retention_hash=missing
                if [ -e /lib/modules/test-kernel/updates/nvdriver/nvidia_rs_dma_retention.ko ]; then
                    retention_hash=$(sha256sum /lib/modules/test-kernel/updates/nvdriver/nvidia_rs_dma_retention.ko | awk '{print $1}')
                fi
                printf '%s %s\n' "$core_hash" "$retention_hash" >> /work/depmod-events
            fi
            if [ "${INTERRUPT_PUBLISH:-}" = "after depmod" ]; then kill -KILL "$$"; fi ;;
        systemctl:*) printf '%s\n' "$*" >> /work/systemctl.log; return 0 ;;
        install:*) return 0 ;;
        *) echo "unexpected sudo command: $*" >&2; return 98 ;;
    esac
}
"""


def run_dkms_hook(module_tree, kernel, destination, hook):
    return subprocess.run(
        ["bash", "-c", 'set -e\n'
         'override_dest_module_location() {\n'
         '    test "$#" -eq 1 && test "$1" = "${DEST_MODULE_LOCATION[0]}" || return 1\n'
         '    printf "%s\\n" "$destination"\n'
         '}\n'
         '. ./dkms.conf\n'
         'test -n "${!hook:-}"\n'
         'command=${!hook}\n'
         'script=${command%% *}\n'
         'expected="$script $install_tree/$kernelver"\n'
         'if [ "$hook" = POST_INSTALL ]; then\n'
         '    expected="$expected $destination"\n'
         'fi\n'
         'if [ "$command" != "$expected" ]; then\n'
         '    printf "unexpected %s command: %s (expected %s)\\n" "$hook" "$command" "$expected" >&2\n'
         '    exit 1\n'
         'fi\n'
         'set -f\n'
         'set -- $command\n'
         'script=$1\n'
         'shift\n'
         'exec "./$script" "$@"'],
        cwd=ROOT,
        env={"PATH": "/usr/bin:/bin", "install_tree": str(module_tree), "kernelver": kernel,
             "destination": destination, "hook": hook},
        capture_output=True, text=True, timeout=15,
    )


@contextlib.contextmanager
def whitespace_free_path(target: Path):
    """Yield a whitespace-free path referring to ``target``."""
    if not any(ch.isspace() for ch in str(target)):
        yield target
        return
    for candidate in (Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp"), ROOT):
        if candidate.is_dir() and not any(ch.isspace() for ch in str(candidate)):
            try:
                tmp_dir = tempfile.TemporaryDirectory(dir=candidate)
            except OSError:
                continue
            with tmp_dir as tmp:
                link = Path(tmp) / "modules"
                link.symlink_to(target.resolve(), target_is_directory=True)
                yield link
                return
    raise AssertionError(f"no whitespace-free directory available for {target}")


class InstallGuide(unittest.TestCase):
    def test_initramfs_documents_paired_loader_tools(self):
        guide = (ROOT / "docs/INSTALL.md").read_text()
        early_boot = guide.split("## Step 5", 1)[1].split("\n## ", 1)[0]
        for tool in ("/bin/sh", "uname -r", "modprobe -c", "flock", "chmod", "find", "sha256sum",
                     "mktemp", "cp", "readlink -f", "modinfo", "objcopy", "gzip", "xz", "zstd",
                     "awk", "grep", "cat", "tee", "stat"):
            with self.subTest(tool=tool):
                self.assertIn(f"`{tool}`", early_boot)


class InstallPreGspFirmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise unittest.SkipTest("requires bubblewrap")
        cls.modinfo = shutil.which("modinfo")
        cls.modprobe = shutil.which("modprobe")
        if not cls.modinfo or not cls.modprobe:
            raise unittest.SkipTest("requires installed modinfo and modprobe")
        cls.objcopy = cls.require_binutils()["objcopy"]
        cls.sandbox = [
            bwrap, "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        ]
        probe = subprocess.run([*cls.sandbox, "/usr/bin/true"], capture_output=True, timeout=15)
        if probe.returncode:
            raise unittest.SkipTest("requires unprivileged user namespaces")
        objcopy_probe = subprocess.run(
            [*cls.sandbox, "--tmpfs", "/work", "--ro-bind", cls.objcopy, "/work/host-tools/objcopy",
             "--clearenv", "/work/host-tools/objcopy", "--version"],
            capture_output=True, timeout=15,
        )
        if objcopy_probe.returncode:
            raise unittest.SkipTest("requires objcopy runnable inside sandbox")
        with tempfile.TemporaryDirectory() as td:
            ov = Path(td) / "ov"
            (ov / "modules").mkdir(parents=True)
            (ov / "firmware").mkdir(parents=True)
            overlay_probe = subprocess.run(
                [*cls.sandbox, "--overlay-src", str(ov), "--overlay-src", "/usr/lib",
                 "--ro-overlay", "/usr/lib", "/usr/bin/true"],
                capture_output=True, timeout=15,
            )
            cls.has_ro_overlay = overlay_probe.returncode == 0
        if not cls.has_ro_overlay and not (Path("/usr/lib/modules").is_dir() and Path("/usr/lib/firmware").is_dir()):
            raise unittest.SkipTest("requires bwrap --ro-overlay or host /usr/lib/{modules,firmware}")
        nested_probe = subprocess.run(
            [*cls.sandbox, "--dev", "/dev", "/bin/bash", "-c",
             "command -v unshare >/dev/null && unshare -Ur -m /bin/bash -c "
             "'set -e; touch /dev/nv-probe-a /dev/nv-probe-b; "
             "mount --bind /dev/full /dev/nv-probe-a; mount --bind /dev/full /dev/nv-probe-b'"],
            capture_output=True, timeout=15,
        )
        cls.has_nested_unshare_bind = nested_probe.returncode == 0

    @staticmethod
    def require_binutils():
        tools = {tool: shutil.which(tool) for tool in ("as", "ld", "objcopy")}
        missing = [tool for tool, path in tools.items() if not path]
        if missing:
            raise unittest.SkipTest(f"requires installed binutils ({', '.join(missing)} missing)")
        return {tool: os.path.abspath(path) for tool, path in tools.items()}

    @staticmethod
    def module_with_build_id(work, name, uvm_sysfs_compat=False, depends="", extra_assembly=""):
        tools = InstallPreGspFirmware.require_binutils()
        module = name + ".ko"
        obj = name + ".o"
        assembly = f'.text\n.ascii "{name}"\n.section .modinfo,"a"\n.asciz "license=GPL"\n'
        if depends:
            assembly += f'.asciz "depends={depends}"\n'
        if uvm_sysfs_compat:
            assembly += '.asciz "parmtype=uvm_sysfs_compat:bool"\n'
        subprocess.run([tools["as"], "-o", obj], input=assembly + extra_assembly, text=True, cwd=work, check=True)
        subprocess.run([tools["ld"], "-r", "--build-id", obj, "-o", module], cwd=work, check=True)
        note_file = work / f"{name}.build-id"
        subprocess.run([tools["objcopy"], "-j", BUILD_ID, "-O", "binary", module, note_file], cwd=work, check=True)
        note = note_file.read_bytes()
        if not note:
            raise ValueError(f"missing build ID in {module}")
        return work / module, note

    def exercise(self, staged, extract="1", retention_refs=None, boot_case=None, supports_compat=True,
                 saved_options=None, managed_config=None, saved_during_build=None, refuse_policy=False,
                 missing_note=None, persistenced=False, retry=False, interrupted=None,
                 working_core=False, lock_mode=None, pin_on_unbind=False, previous_core=None,
                 mounted_alias=False, matching_retention=False, activation_copy_failure=None,
                 retry_desktop=False, unit_present=False, stale_autoload=False, **settings):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            tmp = work / "tmp"
            tmp.mkdir()
            (work / "run").mkdir()
            lock = work / "run/nvdriver-dma-retention.lock"
            if lock_mode is not None:
                lock.touch()
                lock.chmod(lock_mode)
            etc = work / "etc"
            modprobe_config = etc / "modprobe.d"
            modprobe_config.mkdir(parents=True)
            modules_load = etc / "modules-load.d"
            modules_load.mkdir(parents=True)
            systemd_units = etc / "systemd/system"
            systemd_units.mkdir(parents=True)
            udev_rules = etc / "udev/rules.d"
            udev_rules.mkdir(parents=True)
            if unit_present:
                # A unit left behind by an earlier AUTOLOAD=1 install.
                (systemd_units / "nvdriver-devnodes.service").write_text("[Unit]\nDescription=earlier run\n")
            if stale_autoload:
                # The autoload entry an earlier AUTOLOAD=1 install left behind.
                (modules_load / "nvdriver.conf").write_text("nvidia_rs\n")
            if settings.get("CHECK_DISK_CONFIG"):
                (modprobe_config / "nvdriver.conf").write_text("# previous modprobe configuration\n")
                (modules_load / "nvdriver.conf").write_text("# previous autoload configuration\n")
            shutil.copyfile(ROOT / "install.sh", work / "install.sh")
            (work / "hooks.sh").write_text(HOOKS)
            (work / "sys/module").mkdir(parents=True)
            (work / "kernel-open").mkdir()
            (work / "modules").mkdir()
            built, note = self.module_with_build_id(work, "built", uvm_sysfs_compat=supports_compat, depends=f"{RETENTION},hwmon" if settings.get("QUICK_LOADER") else RETENTION)
            for module in ("nvidia_rs", RETENTION):
                shutil.copyfile(built, work / f"kernel-open/{module}.ko")
            first_activation_failure = settings.get("FAIL_NEW_CORE") and not working_core and retention_refs is None
            if first_activation_failure:
                retention_image, retention_note = self.module_with_build_id(work, "replacement-retention")
                shutil.copyfile(retention_image, work / f"kernel-open/{RETENTION}.ko")
            if boot_case and boot_case.startswith("kmod "):
                core, _ = self.module_with_build_id(
                    work, "core", uvm_sysfs_compat=supports_compat, depends=f"{RETENTION},hwmon", extra_assembly=".text\n.quad retention_probe\n",
                )
                dependency, _ = self.module_with_build_id(
                    work, "dependency", extra_assembly='.section __ksymtab_strings,"a"\n.asciz "retention_probe"\n',
                )
                shutil.copyfile(core, work / "kernel-open/nvidia_rs.ko")
                shutil.copyfile(dependency, work / f"kernel-open/{RETENTION}.ko")
            if settings.get("CHECK_STOCK_ROLLBACK"):
                stock_modules = ("nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm")
                (modprobe_config / "nvdriver.conf").write_text(
                    "# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)\n"
                    + "".join(f"install {name} /bin/false\n" for name in stock_modules))
                for name in stock_modules:
                    stock = work / "sys/module" / name
                    stock.mkdir()
                    (stock / "refcnt").write_text("0\n")
            if settings.get("CHECK_DRM_UDEV"):
                shutil.copyfile(built, work / "kernel-open/nvidia_rs_drm.ko")
            previous_module, previous = self.module_with_build_id(work, "previous", uvm_sysfs_compat=True)
            self.assertNotEqual(previous, note)
            if settings.get("CHECK_DISK_CONFIG") or settings.get("CHECK_DISK_RECOVERY"):
                previous_retention_module, previous_retention = self.module_with_build_id(
                    work, "previous-retention"
                )
                self.assertNotEqual(previous_retention, previous)
                self.assertNotEqual(previous_retention, note)
            else:
                previous_retention_module, previous_retention = previous_module, previous
            if missing_note == "kernel":
                stock = work / "sys/module/nvidia"
                stock.mkdir()
                (stock / "refcnt").write_text("0\n")
            else:
                notes = work / "sys/module/fixture/notes"
                notes.mkdir(parents=True)
                (notes / BUILD_ID).write_bytes(previous)
            if boot_case == "legacy kernel":
                legacy = work / "modules/legacy-kernel/updates/nvdriver"
                legacy.mkdir(parents=True)
                shutil.copyfile(previous_module, legacy / "nvidia_rs.ko")
            elif boot_case == "incomplete DKMS":
                hook_tree = work / "DKMS modules"
                hook_tree.symlink_to(work / "modules", target_is_directory=True)
                for hook in ("PRE_INSTALL", "POST_INSTALL"):
                    rejected = run_dkms_hook(hook_tree, "dkms-kernel", "/updates/dkms", hook)
                    self.assertNotEqual(rejected.returncode, 0, rejected.stdout + rejected.stderr)
                    self.assertIn("whitespace", rejected.stderr)
                with whitespace_free_path(work / "modules") as clean_tree:
                    result = run_dkms_hook(clean_tree, "dkms-kernel", "/updates/dkms", "PRE_INSTALL")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                installed = work / "modules/dkms-kernel/updates/dkms"
                installed.mkdir()
                for module in ("nvidia_rs", RETENTION):
                    shutil.copyfile(built, installed / f"{module}.ko")
            retention = work / "sys/module" / RETENTION
            if retention_refs is not None:
                (retention / "notes").mkdir(parents=True)
                if missing_note != RETENTION:
                    (retention / "notes" / BUILD_ID).write_bytes(note if matching_retention else previous_retention)
                (retention / "refcnt").write_text(f"{retention_refs}\n")
                if settings.get("CHECK_RETENTION_PARAMETER"):
                    (retention / "parameters").mkdir()
                    (retention / "parameters/retained_dma_flr").write_text(
                        "\n\n" if settings.get("FLR_DISABLED") else "0000:02:00.0\n")
            core_note = work / "sys/module/nvidia_rs/notes" / BUILD_ID
            binding = work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0"
            if working_core:
                core_note.parent.mkdir(parents=True)
                core_note.write_bytes(previous)
                binding.mkdir(parents=True)
                if not settings.get("LEGACY_RUNNING_CORE"):
                    (retention / "holders/nvidia_rs").mkdir(parents=True)
            (work / "proc-driver").mkdir()
            alias_mapping = settings.get("CHECK_GPU_ALIAS")
            if alias_mapping:
                gpu_bdfs = ((1, "0000:02:00.0"),) if alias_mapping == "legacy" else (
                    (0, "0000:02:00.0"), (1, "0000:01:00.0"),
                )
                if alias_mapping == "legacy":
                    binding.rmdir()
                for minor, bdf in gpu_bdfs:
                    device = binding.parent / bdf
                    device.mkdir(exist_ok=True)
                    node = work / f"sys/class/misc/nvidia-rs-rmapi-gpu{minor}"
                    node.mkdir(parents=True)
                    if alias_mapping == "sysfs":
                        (node / "device").symlink_to(f"/sys/bus/pci/drivers/nvidia_rs/{bdf}")
                if settings.get("AMBIGUOUS_PCI_SLOT"):
                    (binding.parent / "0000:01:00.1").mkdir()
                if alias_mapping != "sysfs":
                    cards = bytearray(32 * 72)
                    for index, (minor, bdf) in enumerate(gpu_bdfs):
                        domain, bus, slot = (int(value, 16) for value in bdf.split(".")[0].split(":"))
                        struct.pack_into("<B3xIBB", cards, index * 72, 1, domain, bus, slot)
                        struct.pack_into("<I", cards, index * 72 + 56, minor)
                    (work / "cards").write_bytes(cards)
                    (work / "fake-ioctl").mkdir()
                    (work / "fake-ioctl/fcntl.py").write_text(LEGACY_IOCTL_SHIM)
            if previous_core is not None:
                installed = work / "modules/test-kernel/updates/nvdriver"
                installed.mkdir(parents=True)
                (installed / "previous-install").touch()
                disk_core = previous_module
                if previous_core == "different":
                    disk_core, _ = self.module_with_build_id(work, "unrelated")
                elif previous_core == "same as replacement":
                    disk_core = built
                    core_note.write_bytes(note)
                shutil.copyfile(disk_core, installed / "nvidia_rs.ko")
                shutil.copyfile(previous_retention_module, installed / f"{RETENTION}.ko")
                previous_pair_record = subprocess.check_output(
                    ["sha256sum", "nvidia_rs.ko", f"{RETENTION}.ko"], cwd=installed)
                (installed / "dma-retention-pair.sha256").write_bytes(previous_pair_record)
                if working_core:
                    params = core_note.parent.parent / "parameters"
                    params.mkdir()
                    targets = sorted(device.name for device in binding.parent.glob("????:*:*.*"))
                    (params / "pci_target").write_text(",".join(targets) + "\n")
                    if previous_core == "same as replacement":
                        (params / "runtime_engines").write_text("N\n")
                    if settings.get("INTERRUPT_RESTORING_CORE") == "modern" or settings.get("LEGACY_JOURNAL"):
                        (params / "activation_id").write_text("\n")
                    if settings.get("CHECK_CORE_PARAMETER"):
                        (params / "p100_hbm_ndiv_map").write_text("0000:01:00.0:9\n\n")
            pci_devices = work / "sys/bus/pci/devices"
            pci_devices.mkdir(parents=True)
            for device in binding.parent.glob("????:*:*.*"):
                (pci_devices / device.name).mkdir()
                device.rmdir()
                device.symlink_to(f"../../devices/{device.name}")
            if settings.get("RETENTION_OPTION"):
                (modprobe_config / "15-retention.conf").write_text(
                    f"options {RETENTION} retained_dma_flr={settings['RETENTION_OPTION']}\n")
            for name in settings.get("LOADED_DESKTOP", "").split():
                shutil.copyfile(previous_module, installed / f"{name}.ko")
                module = work / "sys/module" / name
                (module / "notes").mkdir(parents=True)
                (module / "notes" / BUILD_ID).write_bytes(previous)
                (module / "refcnt").write_text("0\n")
                (module / "parameters").mkdir()
                parameter = "virtual_display" if name == "nvidia_rs_modeset" else "modeset"
                (module / "parameters" / parameter).write_text("Y\n")
            if saved_options is not None:
                (modprobe_config / "10-site.conf").write_text(saved_options)
            if managed_config is not None:
                (modprobe_config / "nvdriver.conf").write_text(managed_config)
            if saved_during_build is not None:
                (work / "policy-during-build").write_text(saved_during_build)
            if persistenced:
                (work / "service-active").touch()
            if mounted_alias:
                (work / "nvidiactl-mounted").touch()
            if settings.get("CHECK_ALIAS_POLICY") == "1" and mounted_alias:
                (work / "nvidia-modeset-mounted").touch()
            (work / "firmware").mkdir()
            obj = work / "src" / RM_OBJECT
            obj.parent.mkdir(parents=True)
            obj.touch()
            if staged:
                (work / STAGED).mkdir(parents=True, exist_ok=True)
            for name in staged:
                (work / STAGED / name).write_bytes(b"staged")
            (work / "tools").mkdir()
            for script in ("dma_retention_module.sh", "load_nvdriver_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            (work / "tools/extract_gv100_firmware.py").write_text(f"""
from pathlib import Path
import sys

with Path("extract-args").open("a") as log:
    print(*sys.argv[1:], file=log)
family = sys.argv[-1]
stage = Path({str(STAGED)!r})
stage.mkdir(parents=True, exist_ok=True)
for name in {PACKS!r} if family == "all" else (f"{{family}}.fw",):
    (stage / name).write_bytes(b"extracted")
""")
            options = []
            defaults = {"BIND_DEV_NODES": "0", "CONFIGURE_MODPROBE": "0", "MISSING_NOTE": missing_note}
            if pin_on_unbind:
                defaults["PIN_ON_UNBIND"] = "1"
            if interrupted:
                point = "BEFORE" if interrupted == "core still loaded" else "AFTER"
                defaults[f"INTERRUPT_{point}_CORE_UNLOAD"] = "1"
            if activation_copy_failure:
                defaults["ACTIVATION_COPY_FAILURE"] = activation_copy_failure
            for name, value in {**defaults, **settings}.items():
                if value is not None:
                    options.extend(["--setenv", name, value])
            usr_lib_overlay = []
            if self.has_ro_overlay:
                ov_lib = work / "usr-lib-mountpoints"
                (ov_lib / "modules").mkdir(parents=True)
                (ov_lib / "firmware").mkdir(parents=True)
                usr_lib_overlay = [
                    "--overlay-src", str(ov_lib), "--overlay-src", "/usr/lib",
                    "--ro-overlay", "/usr/lib",
                ]
            sandbox = [
                *self.sandbox, *usr_lib_overlay, "--dev", "/dev", "--proc", "/proc",
                "--bind", str(work / "sys"), "/sys",
                "--bind", str(work / "proc-driver"), "/proc/driver",
                "--bind", str(work / "modules"), "/usr/lib/modules",
                "--ro-bind", str(work / "src"), "/usr/src",
                "--bind", str(etc), "/etc",
                "--bind", str(work / "firmware"), "/usr/lib/firmware",
                "--bind", str(work / "run"), "/run",
                "--bind", str(work), "/work", "--ro-bind", self.modinfo, "/work/host-tools/modinfo",
                "--ro-bind", self.modprobe, "/work/host-tools/modprobe",
                "--ro-bind", self.objcopy, "/work/host-tools/objcopy",
                "--chdir", "/work", "--clearenv",
                "--setenv", "PATH", "/work/host-tools:/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                "--setenv", "TMPDIR", "/work/tmp",
                "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", extract,
                "--setenv", "NVDRIVER_POLICY_LOCK", "/work/policy.lock",
                *options,
            ]
            if alias_mapping:
                shutil.copyfile(ROOT / "tools/read_nvdriver_gpu_minors.py", work / "tools/read_nvdriver_gpu_minors.py")
                if alias_mapping == "sysfs" and not settings.get("FAIL_GPU_ALIAS_CONFIG"):
                    shutil.copyfile(ROOT / "tools/bind_dev_nodes.sh", work / "tools/bind_dev_nodes.sh")
                    (work / "proc-devices").write_text("Character devices:\n")
                    bound_aliases = work / "bound-aliases"
                    bound_aliases.mkdir()
                    (bound_aliases / "nvidia1").write_text("/dev/nvidia-rs-rmapi-gpu1\n")
                    bind_stubs = work / "bind-stubs"
                    bind_stubs.mkdir()
                    mount_stub = bind_stubs / "mount"
                    mount_stub.write_text(
                        '#!/bin/sh\nset -e\n'
                        '[ "$#" -eq 3 ] && [ "$1" = --bind ] || exit 97\n'
                        'printf "%s\\n" "$2" > "/work/bound-aliases/${3##*/}"\n'
                    )
                    mount_stub.chmod(0o755)
                    umount_stub = bind_stubs / "umount"
                    umount_stub.write_text(
                        '#!/bin/sh\nset -e\n'
                        'printf "%s\\n" "$1" >> /work/unmounted-aliases\n'
                        'rm -f "/work/bound-aliases/${1##*/}"\n'
                    )
                    umount_stub.chmod(0o755)
                    mp_stub = bind_stubs / "mountpoint"
                    mp_stub.write_text(
                        '#!/bin/sh\n'
                        'for last; do :; done\n'
                        '[ -e "/work/bound-aliases/${last##*/}" ] || exit 32\n'
                    )
                    mp_stub.chmod(0o755)
                    sandbox += [
                        "--ro-bind", str(work / "proc-devices"), "/proc/devices",
                        "--dev-bind", "/dev/null", "/dev/nvidia-rs-rmapi-ctl",
                        "--dev-bind", "/dev/zero", "/dev/nvidia-rs-rmapi-gpu0",
                    ]
                elif alias_mapping != "sysfs":
                    sandbox += ["--dev-bind", "/dev/null", "/dev/nvidia-rs-rmapi-ctl"]
            if settings.get("QUICK_LOADER"):
                proc = subprocess.run(
                    [*sandbox, "/bin/bash", "/work/tools/load_nvdriver_module.sh", "/work/kernel-open/nvidia_rs.ko"],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(proc.returncode, int(settings.get("FAIL_NEW_CORE", "0")), proc.stderr)
                self.assertEqual((work / "module-commands").read_text().splitlines(),
                                 ["modprobe hwmon", "insmod nvidia_rs"])
                self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), note)
                expected = "\n\n" if proc.returncode else settings["RETENTION_OPTION"] + "\n"
                self.assertEqual((retention / "parameters/retained_dma_flr").read_text(), expected)
                return proc
            proc = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                  capture_output=True, text=True, timeout=15)
            if settings.get("CHECK_MISSING_ROLLBACK_BINDING"):
                self.assertNotEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue((work / "run/nvdriver-activation.pending").exists())
                self.assertEqual(core_note.read_bytes(), previous)
                self.assertFalse(binding.exists(), "a manual BDF bind probed the replacement")
                self.assertFalse((pci_devices / (binding.name + ".old")).exists())
                self.assertIn("could not restore the nvidia_rs binding", proc.stderr)
                self.assertFalse((work / "nvidiactl-mounted").exists())
                self.assertEqual((work / "service-events").read_text(), "stop\n")
                return proc
            if settings.get("CHECK_STOCK_ROLLBACK"):
                self.assertNotEqual(proc.returncode, 0, proc.stderr)
                commands = (work / "module-commands").read_text().splitlines()
                self.assertEqual(commands[:4], [f"rmmod {name}" for name in
                                                ("nvidia_drm", "nvidia_modeset", "nvidia_uvm", "nvidia")])
                restored = [line for line in commands if line.startswith("modprobe nvidia")]
                failed = settings.get("FAIL_STOCK_RELOAD")
                stock_order = ("nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm")
                planned = stock_order[:1] if failed == "nvidia" else (
                    stock_order[:3] if failed == "nvidia_modeset" else stock_order)
                self.assertEqual(restored, [f"modprobe {name}" for name in planned])
                if failed:
                    self.assertIn(f"could not restore stock module {failed}", proc.stderr)
                for name in stock_order:
                    self.assertEqual((work / "sys/module" / name).exists(), name in planned and name != failed)
                self.assertFalse((work / "sys/module/nvidia_rs").exists())
                self.assertEqual((work / "service-events").read_text().splitlines(),
                                 ["stop"] if failed else ["stop", "start"])
                self.assertEqual((work / "run/nvdriver-activation.pending").exists(), bool(failed))
                return proc
            if settings.get("CONFIGURE_UDEV") == "1" and not settings.get("FAIL_GPU_ALIAS_CONFIG"):
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertTrue((udev_rules / "70-nvdriver.rules").is_file())
                misc_trigger = (
                    "udevadm trigger --settle --action=add --subsystem-match=misc --sysname-match=nvidia-rs-*"
                )
                events = [
                    "udevadm control --reload-rules",
                    misc_trigger,
                ]
                order = (work / "udev-order.log").read_text().splitlines()
                self.assertIn("insmod nvidia_rs", order)
                self.assertLess(order.index("insmod nvidia_rs"), order.index(misc_trigger))
                if settings.get("CHECK_DRM_UDEV"):
                    self.assertIn("insmod nvidia_rs_drm", (work / "module-commands").read_text())
                    drm_trigger = (
                        "udevadm trigger --settle --action=add --subsystem-match=drm "
                        "--parent-match=/sys/bus/pci/devices/0000:01:00.0 "
                        "--sysname-match=card[0-9]* --sysname-match=renderD[0-9]*"
                    )
                    events.append(drm_trigger)
                    self.assertIn("insmod nvidia_rs_drm", order)
                    self.assertLess(order.index("insmod nvidia_rs_drm"), order.index(drm_trigger))
                self.assertEqual((work / "udev-events").read_text().splitlines(), events)
                if settings.get("CHECK_DRM_UDEV"):
                    return proc
            if settings.get("CHECK_DISK_CONFIG") and settings["CHECK_DISK_CONFIG"] != "interrupted":
                pending = work / "run/nvdriver-activation.pending"
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertFalse(pending.exists())
                self.assertTrue((installed / "previous-install").exists())
                self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                self.assertEqual((installed / f"{RETENTION}.ko").read_bytes(), previous_retention_module.read_bytes())
                self.assertEqual((installed / "dma-retention-pair.sha256").read_bytes(), previous_pair_record)
                self.assertEqual((modules_load / "nvdriver.conf").read_text(), "# previous autoload configuration\n")
                self.assertEqual((modprobe_config / "nvdriver.conf").read_text(), "# previous modprobe configuration\n")
                self.assertEqual(core_note.read_bytes(), previous)
                self.assertEqual((work / "module-commands").exists(), settings["CHECK_DISK_CONFIG"] == "runtime")
                if settings["CHECK_DISK_CONFIG"] == "runtime":
                    self.assertTrue(binding.is_symlink())
                    self.assertEqual(str(binding.readlink()), "../../devices/0000:01:00.0")
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous_retention)
                return proc
            if settings.get("CHECK_INVALID_RETENTION") or settings.get("CHECK_DISK_RECOVERY"):
                pending = work / "run/nvdriver-activation.pending"
                if settings.get("CHECK_DISK_RECOVERY"):
                    self.assertEqual(proc.returncode, 137, proc.stdout + proc.stderr)
                    self.assertTrue(pending.exists())
                    snapshot = work / "run/nvdriver-core-rollback/module-installation"
                    self.assertEqual(snapshot.read_text().split()[:2], ["v3", "disk"])
                    self.assertFalse((installed / "previous-install").exists())
                    self.assertFalse((work / "depmod-events").exists())
                    recovery = [*sandbox, "--unsetenv", "INTERRUPT_PUBLISH", "--setenv", "FAIL_BUILD", "1"]
                    proc = subprocess.run([*recovery, "/bin/bash", "/work/install.sh"],
                                          capture_output=True, text=True, timeout=15)
                    self.assertIn("Previous driver installation restored", proc.stderr)
                    expected_depmod = (
                        f"{hashlib.sha256(previous_module.read_bytes()).hexdigest()} "
                        f"{hashlib.sha256(previous_retention_module.read_bytes()).hexdigest()}"
                    )
                    self.assertEqual((work / "depmod-events").read_text().splitlines(), [expected_depmod])
                    self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                    self.assertEqual(
                        (installed / f"{RETENTION}.ko").read_bytes(),
                        previous_retention_module.read_bytes(),
                    )
                    self.assertEqual((installed / "dma-retention-pair.sha256").read_bytes(), previous_pair_record)
                else:
                    self.assertIn("retained_dma_flr requires a PCI address", proc.stderr)
                    self.assertFalse((work / "depmod-events").exists())
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertFalse(pending.exists())
                self.assertTrue((installed / "previous-install").exists())
                self.assertEqual(core_note.read_bytes(), previous)
                self.assertTrue(binding.is_dir())
                self.assertTrue((work / "nvidiactl-mounted").exists())
                self.assertTrue((work / "service-active").exists())
                for name in ("module-commands", "alias-events", "service-events", "unbind-events"):
                    self.assertFalse((work / name).exists(), name)
                return proc
            if settings.get("INTERRUPT_RESTORING_CORE"):
                self.assertEqual(proc.returncode, 137, proc.stdout + proc.stderr)
                self.assertEqual(core_note.read_bytes(), previous)
                pending = work / "run/nvdriver-activation.pending"
                snapshot = work / "run/nvdriver-core-rollback/module-installation"
                self.assertTrue(pending.exists())
                recovery = [*sandbox, "--unsetenv", "INTERRUPT_RESTORING_CORE", "/bin/bash", "/work/install.sh"]
                if settings["INTERRUPT_RESTORING_CORE"] == "modern":
                    self.assertEqual((work / "activation-id").read_text().strip(), snapshot.read_text().split()[-1])
                else:
                    self.assertFalse((core_note.parent.parent / "parameters/activation_id").exists())
                    self.assertFalse(snapshot.with_name("restored-core-instance").exists())
                    commands = (work / "module-commands").read_text()
                    proc = subprocess.run(recovery, capture_output=True, text=True, timeout=15)
                    self.assertIn("A legacy core restore was in progress", proc.stderr)
                    self.assertEqual((work / "module-commands").read_text(), commands)
                    self.assertEqual(core_note.read_bytes(), previous)
                    self.assertTrue(pending.exists())
                    self.assertTrue(binding.exists())
                    shutil.rmtree(core_note.parent.parent)
                    binding.unlink()
                proc = subprocess.run(recovery, capture_output=True, text=True, timeout=15)
                self.assertIn("Previous driver activation restored", proc.stderr)
                self.assertTrue(binding.exists())
                self.assertTrue((work / "nvidiactl-mounted").exists())
                self.assertTrue((work / "service-active").exists())
                self.assertFalse(pending.exists())
                return proc
            if settings.get("INTERRUPT_PUBLISH") or settings.get("FOREIGN_ACTIVATION") == "races staged load":
                pending = work / "run/nvdriver-activation.pending"
                snapshot = work / "run/nvdriver-core-rollback/module-installation"
                self.assertTrue(pending.exists())
                phase = settings.get("INTERRUPT_PUBLISH")
                if phase:
                    self.assertEqual(proc.returncode, 137, proc.stdout + proc.stderr)
                    self.assertEqual((installed / "previous-install").exists(), phase == "before exchange")
                    self.assertEqual((work / "depmod-events").exists(), phase == "after depmod")
                    self.assertTrue(binding.exists())
                    self.assertFalse((work / "unbind-events").exists())
                    recovery = [*sandbox, "--unsetenv", "INTERRUPT_PUBLISH", "--setenv", "FAIL_BUILD", "1"]
                    if settings.get("FOREIGN_ACTIVATION"):
                        shutil.rmtree(core_note.parent.parent)
                        core_note.parent.mkdir(parents=True)
                        core_note.write_bytes(note)
                        params = core_note.parent.parent / "parameters"
                        params.mkdir()
                        (params / "pci_target").write_text("0000:01:00.0\n")
                        (params / "runtime_engines").write_text("N\n")
                        (params / "activation_id").write_text("independent-activation\n")
                        (pci_devices / "0000:02:00.0").mkdir(exist_ok=True)
                        binding.with_name("0000:02:00.0").symlink_to("../../devices/0000:02:00.0")
                        (work / "service-active").touch()
                        (work / "nvidiactl-mounted").touch()
                    proc = subprocess.run([*recovery, "/bin/bash", "/work/install.sh"],
                                          capture_output=True, text=True, timeout=15)
                if settings.get("FOREIGN_ACTIVATION"):
                    self.assertIn("was not activated by this install", proc.stderr)
                    activation, restore = snapshot.read_text().split()[-2:]
                    self.assertRegex(activation, r"^[0-9a-f]{32}$")
                    self.assertEqual(restore, f"restore-{activation}")
                    self.assertTrue(pending.exists())
                    self.assertTrue(binding.with_name("0000:02:00.0").exists())
                    self.assertTrue((work / "service-active").exists())
                    self.assertTrue((work / "nvidiactl-mounted").exists())
                    self.assertEqual(core_note.read_bytes(), note)
                    if phase:
                        for name in ("unbind-events", "service-events", "alias-events"):
                            self.assertFalse((work / name).exists())
                    else:
                        self.assertEqual((work / "unbind-events").read_text(), "0000:01:00.0\n")
                        self.assertEqual((work / "service-events").read_text(), "stop\n")
                        self.assertEqual((work / "alias-events").read_text(), "unmount\n")
                else:
                    self.assertIn("Previous driver activation restored", proc.stderr)
                    self.assertFalse(pending.exists())
                    self.assertTrue(binding.exists())
                    self.assertTrue((installed / "previous-install").exists())
                    self.assertFalse((work / "module-commands").exists())
                return proc
            if settings.get("INTERRUPT_AFTER_ACTIVATION"):
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                pending = work / "run/nvdriver-activation.pending"
                self.assertTrue(pending.exists())
                self.assertFalse((installed / "previous-install").exists())
                self.assertEqual(core_note.read_bytes(), note)
                self.assertIn("runtime_engines=1", (work / "modprobe-args").read_text())
                recovery = [*sandbox, "--unsetenv", "INTERRUPT_AFTER_ACTIVATION", "--setenv", "FAIL_BUILD", "1"]
                if settings.get("REPLACED_PCI_FUNCTION"):
                    device = pci_devices / binding.name
                    device.rename(work / "removed-pci-device")
                    if settings["REPLACED_PCI_FUNCTION"] == "replacement":
                        device.mkdir()
                    events = [work / name for name in ("module-commands", "alias-events", "service-events")]
                    before = [path.read_bytes() for path in events]
                    self.assertIn("Managed by nvdriver", (modprobe_config / "nvdriver.conf").read_text())
                    self.assertEqual((modules_load / "nvdriver.conf").read_text(), "nvidia_rs\n")
                    result = subprocess.run([*recovery, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("differs from the rollback snapshot", result.stderr)
                    self.assertTrue((installed / "previous-install").exists())
                    self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                    self.assertEqual(
                        (installed / f"{RETENTION}.ko").read_bytes(),
                        previous_retention_module.read_bytes(),
                    )
                    depmod = (work / "depmod-events").read_text().splitlines()
                    self.assertEqual(len(depmod), 2)
                    self.assertNotEqual(*depmod)
                    self.assertEqual((modprobe_config / "nvdriver.conf").read_text(), "# previous modprobe configuration\n")
                    self.assertEqual((modules_load / "nvdriver.conf").read_text(), "# previous autoload configuration\n")
                    self.assertTrue(pending.exists())
                    self.assertEqual([path.read_bytes() for path in events], before)
                    done = subprocess.run([*recovery, "/bin/bash", "/work/install.sh", "--recover-disk-only"],
                                          capture_output=True, text=True, timeout=15)
                    self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                    self.assertIn("Saved device replay skipped", done.stdout)
                    self.assertFalse(pending.exists())
                    self.assertFalse((work / "run/nvdriver-persistenced.was-active").exists())
                    self.assertFalse(list((work / "modules").glob(".nvdriver.*")))
                    self.assertEqual((work / "depmod-events").read_text().splitlines(), depmod)
                    self.assertEqual([path.read_bytes() for path in events], before)
                    return result
                if settings.get("LEGACY_JOURNAL"):
                    rollback = work / "run/nvdriver-core-rollback"
                    journal = rollback / "module-installation"
                    fields = journal.read_text().split()[2:-1]
                    expected_restore_id = f"restore-{fields[-1]}"
                    journal.write_text(" ".join(fields) + "\n")
                    bindings = rollback / "pci-bindings"
                    bindings.write_text(binding.name + "\n")
                if settings.get("FOREIGN_ACTIVATION"):
                    self.assertTrue((work / "activation-id").read_text().strip())
                    (work / "sys/module/nvidia_rs/parameters/activation_id").write_text("\n")
                    result = subprocess.run([*recovery, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("was not activated by this install", result.stderr)
                    self.assertTrue(pending.exists())
                    self.assertEqual(core_note.read_bytes(), note)
                    self.assertTrue((work / "sys/module/nvidia_rs").is_dir())
                    return result
                if settings.get("FAIL_RESTORE_DEPMOD"):
                    result = subprocess.run([*recovery, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("could not refresh module dependencies after rollback", result.stderr)
                    self.assertNotIn("Previous driver activation restored", result.stderr)
                    self.assertTrue(pending.exists())
                    self.assertTrue(list((work / "modules").glob(".nvdriver.*")))
                    recovery += ["--unsetenv", "FAIL_RESTORE_DEPMOD"]
                result = subprocess.run(
                    [*recovery, "/bin/bash", "/work/install.sh"],
                    capture_output=True, text=True, timeout=15)
                self.assertIn("Previous driver activation restored", result.stderr)
                self.assertEqual(core_note.read_bytes(), note)
                self.assertIn("runtime_engines=N", (work / "modprobe-args").read_text())
                if settings.get("LEGACY_JOURNAL"):
                    self.assertEqual((work / "activation-id").read_text().strip(), expected_restore_id)
                self.assertFalse(pending.exists())
                self.assertTrue((installed / "previous-install").exists())
                self.assertEqual((installed / f"{RETENTION}.ko").read_bytes(), previous_module.read_bytes())
                self.assertEqual(len((work / "depmod-events").read_text().splitlines()), 2)
                self.assertEqual((work / "nvidiactl-mounted").exists(), mounted_alias)
                self.assertFalse(list((work / "modules").glob(".nvdriver.*")))
                return result
            if settings.get("FAIL_GPU_ALIAS_CONFIG"):
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                events = [shlex.split(line) for line in (work / "gpu-alias-events").read_text().splitlines()]
                restored = [argv for argv in events if argv[2:5] == ["--bind", "--only", "--gpu-binding"]]
                pending = work / "run/nvdriver-activation.pending"
                if settings["FAIL_GPU_ALIAS_CONFIG"] == "replace":
                    self.assertEqual(restored, [], events)
                    self.assertIn("could not resolve a GPU node for the saved PCI function", proc.stderr)
                    self.assertTrue(pending.exists())
                else:
                    pci = (pci_devices / "0000:01:00.0").stat()
                    node = (work / "sys/class/misc/nvidia-rs-rmapi-gpu0").stat()
                    self.assertEqual(restored, [[
                        "bash", "tools/bind_dev_nodes.sh", "--bind", "--only", "--gpu-binding",
                        f"0000:01:00.0 {pci.st_dev}:{pci.st_ino} 0 {node.st_dev}:{node.st_ino} pci",
                    ]])
                    self.assertFalse(pending.exists())
                return proc
            if alias_mapping:
                if settings.get("AMBIGUOUS_PCI_SLOT"):
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("could not identify the PCI device for nvidia1", proc.stderr)
                    self.assertFalse((work / "gpu-alias-events").exists())
                    self.assertFalse((work / "unbind-events").exists())
                    self.assertEqual(core_note.read_bytes(), previous)
                    return proc
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                expected_bdf = "0000:02:00.0" if alias_mapping == "legacy" else "0000:01:00.0"
                self.assertEqual((work / "saved-gpu-aliases").read_text().splitlines(),
                                 [f"nvidia1 {expected_bdf}"])
                events = [shlex.split(line) for line in (work / "gpu-alias-events").read_text().splitlines()]
                self.assertEqual(events, [
                    ["bash", "tools/bind_dev_nodes.sh", "--unbind", "--only", "nvidia1"],
                    ["bash", "tools/bind_dev_nodes.sh", "--bind"],
                ])
                if alias_mapping == "sysfs":
                    self.assertEqual((work / "unmounted-aliases").read_text().splitlines(),
                                     ["/dev/nvidia1"])
                    self.assertEqual((work / "bound-aliases/nvidiactl").read_text().strip(),
                                     "/dev/nvidia-rs-rmapi-ctl")
                    self.assertEqual((work / "bound-aliases/nvidia0").read_text().strip(),
                                     "/dev/nvidia-rs-rmapi-gpu0")
                    self.assertFalse((work / "bound-aliases/nvidia1").exists())
                    self.assertEqual(
                        str((work / "sys/class/misc/nvidia-rs-rmapi-gpu0/device").readlink()),
                        "/sys/bus/pci/drivers/nvidia_rs/0000:01:00.0",
                    )
                    self.assertFalse((work / "sys/class/misc/nvidia-rs-rmapi-gpu1").exists())
                return proc
            if settings.get("CHECK_MANAGED_RULE") == "1":
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual((work / "modprobe-events").read_text().strip(), "pci_target=0000:02:00.0")
                self.assertIn("uvm_sysfs_compat=1", (work / "modprobe-args").read_text())
                self.assertEqual((modprobe_config / "nvdriver.conf").read_text(), managed_config)
                self.assertFalse((work / "modprobe.conf").exists())
                return proc
            if settings.get("CHANGE_RETENTION_POLICY"):
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertFalse((work / "run/nvdriver-activation.pending").exists())
                self.assertEqual((retention / "parameters/retained_dma_flr").read_text(), "0000:02:00.0\n")
                self.assertEqual((retention / "refcnt").read_text(), "1\n")
                self.assertEqual((work / "module-commands").read_text().splitlines(),
                                 ["rmmod nvidia_rs", "insmod nvidia_rs"])
                self.assertTrue(binding.exists())
                return proc
            if settings.get("RETENTION_OPTION"):
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                parameter = retention / "parameters/retained_dma_flr"
                self.assertEqual(parameter.read_text(), settings["RETENTION_OPTION"] + "\n")
                rule = next(line.split(maxsplit=2)[2] for line in (work / "modprobe.conf").read_text().splitlines()
                            if line.startswith(f"install {RETENTION} "))
                boot_failure = settings.get("CHECK_BOOT_POLICY_FAILURE")
                if boot_failure:
                    shutil.rmtree(core_note.parent.parent)
                    parameter.write_text("\n")
                    retention_instance = retention.stat().st_ino
                command = rule.replace("$CMDLINE_OPTS", "retained_dma_flr=0000:04:00.0").replace("/bin/sh", "/bin/bash")
                proc = subprocess.run([*sandbox, "/bin/bash", "-c", command], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(parameter.read_text(), "\n" if boot_failure else settings["RETENTION_OPTION"] + "\n")
                if boot_failure:
                    core_rule = next(line.split(maxsplit=2)[2] for line in (work / "modprobe.conf").read_text().splitlines()
                                     if line.startswith("install nvidia_rs "))
                    command = core_rule.replace("$CMDLINE_OPTS", "").replace("/bin/sh", "/bin/bash")
                    proc = subprocess.run([*sandbox, "--setenv", "FAIL_NEW_CORE", "1", "/bin/bash", "-c", command],
                                          capture_output=True, text=True, timeout=15)
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                    self.assertEqual((work / "failed-core-policy").read_text(), settings["RETENTION_OPTION"] + "\n")
                    self.assertEqual(parameter.read_text(), "\n")
                    self.assertEqual(retention.stat().st_ino, retention_instance)
                return proc
            if settings.get("CHECK_PCI_TARGET") == "1":
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertFalse(binding.exists())
                self.assertEqual((work / "service-events").read_text().splitlines(), ["stop", "start"])
                return proc
            if settings.get("CHECK_ALIAS_POLICY") == "1":
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertTrue((work / "nvidiactl-mounted").exists())
                self.assertFalse((work / "nvidia-modeset-mounted").exists())
                self.assertEqual((work / "alias-events").read_text().splitlines(),
                                 ["unmount", "bind default"] if mounted_alias else ["bind default"])
                return proc
            if interrupted == "core still loaded":
                self.assertEqual(proc.returncode, 137, proc.stdout + proc.stderr)
                self.assertEqual(core_note.read_bytes(), previous)
                self.assertFalse(binding.exists())
                self.assertFalse((work / "service-active").exists())
                result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                        capture_output=True, text=True, timeout=15)
                self.assertIn("could not restore the nvidia_rs binding", result.stderr)
                self.assertFalse(binding.exists())
                self.assertFalse((work / "service-active").exists())
                self.assertTrue((work / "run/nvdriver-activation.pending").exists())
                subprocess.run([*sandbox, "/bin/bash", "-c", "rmmod nvidia_rs"], check=True,
                               capture_output=True, text=True, timeout=15)
                result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                        capture_output=True, text=True, timeout=15)
                self.assertIn("Previous driver activation restored", result.stderr)
                self.assertTrue(binding.exists())
                self.assertTrue((work / "service-active").exists())
                self.assertTrue((work / "nvidiactl-mounted").exists())
                self.assertFalse((work / "run/nvdriver-activation.pending").exists())
                return result
            if settings.get("FAIL_TEARDOWN"):
                self.assertEqual(proc.returncode, 88, proc.stdout + proc.stderr)
                self.assertEqual(core_note.read_bytes(), previous)
                blocked = settings["FAIL_TEARDOWN"] == "nvidia_rs"
                self.assertEqual(binding.exists(), not blocked)
                self.assertEqual((work / "service-active").exists(), not blocked)
                self.assertEqual((work / "nvidiactl-mounted").exists(), not blocked)
                self.assertEqual((work / "run/nvdriver-activation.pending").exists(), blocked)
                self.assertTrue((installed / "previous-install").exists())
                operations = work / "module-commands"
                if blocked:
                    self.assertIn("could not restore the nvidia_rs binding", proc.stderr)
                    self.assertEqual(operations.read_text().splitlines(), [
                        "rmmod nvidia_rs_drm", "rmmod nvidia_rs_modeset", "rmmod nvidia_rs",
                    ])
                else:
                    self.assertFalse(list((work / "modules").glob(".nvdriver.*")))
                    self.assertFalse(operations.exists())
                return proc
            if settings.get("FAIL_PAIR_STAGE") or settings.get("FAIL_PAIR_SWITCH"):
                self.assertEqual(proc.returncode, 1 if settings.get("FAIL_PAIR_STAGE") else 90,
                                 proc.stdout + proc.stderr)
                for name in ("nvidia_rs", RETENTION):
                    self.assertEqual((installed / f"{name}.ko").read_bytes(), previous_module.read_bytes())
                subprocess.run(["sha256sum", "-c", "dma-retention-pair.sha256"], cwd=installed, check=True,
                               capture_output=True)
                self.assertFalse(list((work / "modules").glob(".nvdriver.*")))
                self.assertEqual(core_note.read_bytes(), previous)
                if settings.get("FAIL_PAIR_STAGE"):
                    self.assertFalse((work / "module-commands").exists())
                    self.assertTrue(binding.exists())
                if settings.get("CHECK_DEFERRED_SWITCH"):
                    self.assertFalse((work / "module-commands").exists())
                    self.assertTrue(binding.exists())
                if settings.get("LEGACY_RUNNING_CORE"):
                    self.assertTrue((work / "run/nvdriver-core-rollback/current/no-retention").is_file())
                return proc
            if first_activation_failure:
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                pending = work / "run/nvdriver-activation.pending"
                commands = work / "module-commands"
                expected = [f"insmod {RETENTION}", "insmod nvidia_rs"]
                self.assertFalse(core_note.exists())
                self.assertEqual((installed / f"{RETENTION}.ko").read_bytes(), previous_module.read_bytes())
                if settings.get("REPLACEMENT_CLAIMS") == "1":
                    self.assertIn("without a zero reference count", proc.stderr)
                    self.assertTrue(pending.is_file())
                    self.assertTrue((work / "run/nvdriver-core-rollback/current/no-retention").is_file())
                    self.assertEqual(commands.read_text().splitlines(), expected)
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), retention_note)
                    (retention / "refcnt").write_text("0\n")
                    (retention / "notes" / BUILD_ID).write_bytes(previous)
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("does not match", result.stderr)
                    self.assertTrue(pending.is_file())
                    self.assertEqual(commands.read_text().splitlines(), expected)
                    (retention / "notes" / BUILD_ID).write_bytes(retention_note)
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("Previous driver activation restored", result.stderr)
                self.assertFalse(retention.exists())
                self.assertFalse(pending.exists())
                self.assertEqual(commands.read_text().splitlines(), [*expected, f"rmmod {RETENTION}"])
                return proc
            if settings.get("FAIL_NEW_CORE") and not working_core:
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                pinned = settings.get("REPLACEMENT_CLAIMS") == "1"
                expected = [f"rmmod {RETENTION}", f"insmod {RETENTION}", "insmod nvidia_rs"]
                if not pinned:
                    expected += [f"rmmod {RETENTION}", f"insmod {RETENTION}"]
                self.assertEqual((work / "module-commands").read_text().splitlines(), expected)
                self.assertFalse(core_note.exists())
                self.assertTrue((installed / "previous-install").exists())
                self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                self.assertEqual(
                    (installed / f"{RETENTION}.ko").read_bytes(),
                    previous_retention_module.read_bytes(),
                )
                self.assertEqual((installed / "dma-retention-pair.sha256").read_bytes(), previous_pair_record)
                pending = work / "run/nvdriver-activation.pending"
                self.assertEqual(pending.exists(), pinned)
                self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), note if pinned else previous)
                if pinned:
                    snapshot = work / "run/nvdriver-core-rollback/current"
                    self.assertTrue((snapshot / "no-core").is_file())
                    self.assertEqual((snapshot / f"{RETENTION}.ko").read_bytes(), previous_module.read_bytes())
                    (retention / "refcnt").write_text("0\n")
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("Previous driver activation restored", result.stderr)
                    self.assertFalse(pending.exists())
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous)
                return proc
            if settings.get("FAIL_NEW_CORE"):
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                disk_restore_failed = settings.get("FAIL_PAIR_RECOVERY") == "1"
                pair_restored = settings.get("REPLACEMENT_CLAIMS") != "1" and not disk_restore_failed
                desktop = settings.get("LOADED_DESKTOP", "").split()
                expected = [f"rmmod {name}" for name in reversed(desktop)]
                expected += ["rmmod nvidia_rs", f"rmmod {RETENTION}", f"insmod {RETENTION}", "insmod nvidia_rs"]
                if pair_restored:
                    expected.extend([f"rmmod {RETENTION}", f"insmod {RETENTION}", "insmod nvidia_rs"])
                    failure = settings.get("FAIL_RESTORE_DESKTOP")
                    for name in desktop:
                        expected.append(f"insmod {name}")
                        if name == failure:
                            self.assertIn(f"rollback incomplete; could not restore {name}", proc.stderr)
                            break
                        param = "virtual_display" if name == "nvidia_rs_modeset" else "modeset"
                        self.assertEqual((work / f"{name}-args").read_text(), f"{param}=Y\n")
                    restored = set(desktop[:desktop.index(failure)]) if failure else set(desktop)
                    for name in ("nvidia_rs_modeset", "nvidia_rs_drm", "nvidia_rs_uvm_bridge",
                                 "nvidia_rs_modeset_bridge", "nvidia_rs_peermem"):
                        self.assertEqual((work / "sys/module" / name).exists(), name in restored)
                self.assertEqual((work / "module-commands").read_text().splitlines(), expected)
                self.assertEqual(core_note.exists(), pair_restored)
                self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous if pair_restored else note)
                if pair_restored:
                    self.assertEqual(core_note.read_bytes(), previous)
                    if settings.get("CHECK_CORE_PARAMETER"):
                        self.assertEqual((core_note.parent.parent / "parameters/p100_hbm_ndiv_map").read_text(),
                                         "0000:01:00.0:9\n\n")
                    if settings.get("CHECK_RETENTION_PARAMETER"):
                        self.assertEqual((retention / "parameters/retained_dma_flr").read_text(), "0000:02:00.0\n")
                displaced = list((work / "modules").glob(".nvdriver.*"))
                depmod = (work / "depmod-events").read_text().splitlines()
                if disk_restore_failed:
                    self.assertEqual(len(displaced), 1)
                    self.assertEqual((displaced[0] / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                    self.assertIn("could not restore the previous installation", proc.stderr)
                    self.assertNotIn("previous nvidia_rs core restored", proc.stderr)
                    self.assertEqual(len(depmod), 1)
                else:
                    pending = not pair_restored or settings.get("FAIL_RESTORE_ALIAS") or settings.get("FAIL_RESTORE_DESKTOP")
                    self.assertEqual(len(displaced), int(bool(pending)))
                    self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                    self.assertEqual(
                        (installed / f"{RETENTION}.ko").read_bytes(),
                        previous_retention_module.read_bytes(),
                    )
                    self.assertEqual(len(depmod), 2)
                    self.assertNotEqual(depmod[0], depmod[1])
                if retry_desktop:
                    activation_pending = work / "run/nvdriver-activation.pending"
                    self.assertTrue(activation_pending.is_file())
                    (retention / "refcnt").write_text("2\n")
                    commands = work / "module-commands"
                    commands.unlink()
                    core_note.write_bytes(note)
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("was not activated by this install", result.stderr)
                    self.assertFalse(commands.exists())
                    self.assertTrue(activation_pending.is_file())
                    core_note.write_bytes(previous)
                    for still_failing in (True, False):
                        retry_env = [] if still_failing else ["--unsetenv", "FAIL_RESTORE_DESKTOP"]
                        result = subprocess.run([*sandbox, *retry_env, "/bin/bash", "/work/install.sh"],
                                                capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                        self.assertTrue(commands.exists(), result.stdout + result.stderr)
                        self.assertEqual(commands.read_text().splitlines(), ["insmod nvidia_rs_drm"])
                        commands.unlink()
                        self.assertEqual(activation_pending.is_file(), still_failing)
                        self.assertEqual(core_note.read_bytes(), previous)
                        self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous)
                        self.assertEqual((retention / "refcnt").read_text(), "2\n")
                        self.assertEqual((work / "sys/module/nvidia_rs_drm").is_dir(), not still_failing)
                if settings.get("FAIL_RESTORE_ALIAS"):
                    pending = work / "run/nvdriver-activation.pending"
                    aliases = work / "run/nvdriver-core-rollback/device-aliases"
                    self.assertTrue(pending.is_file())
                    self.assertEqual(aliases.read_text(), "nvidiactl\n")
                    self.assertFalse((work / "service-active").exists())
                    result = subprocess.run(
                        [*sandbox, "--unsetenv", "FAIL_RESTORE_ALIAS", "/bin/bash", "/work/install.sh"],
                        capture_output=True, text=True, timeout=15)
                    self.assertIn("Previous driver activation restored", result.stderr)
                    self.assertFalse(pending.exists())
                    self.assertFalse(aliases.exists())
                    self.assertTrue((work / "nvidiactl-mounted").exists())
                    self.assertTrue((work / "service-active").exists())
                return proc
            if interrupted:
                self.assertEqual(proc.returncode, 137, proc.stdout + proc.stderr)
                rollback = work / "run/nvdriver-core-rollback/current"
                self.assertEqual((rollback / "nvidia_rs.ko").read_bytes(), previous_module.read_bytes())
                self.assertFalse(core_note.exists())
                self.assertFalse((work / "nvidiactl-mounted").exists())
                self.assertTrue((work / "run/nvdriver-core-rollback/device-aliases").exists())
                if interrupted == "foreign retention":
                    (retention / "notes").mkdir(parents=True)
                    (retention / "notes" / BUILD_ID).write_bytes(previous)
                    (retention / "refcnt").write_text("0\n")
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("loaded DMA retention module does not match", result.stderr)
                    self.assertEqual((work / "module-commands").read_text().splitlines(), ["rmmod nvidia_rs"])
                    self.assertTrue((work / "run/nvdriver-activation.pending").exists())
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous)
                    self.assertFalse(core_note.exists())
                    return result
                if interrupted == "zero refs":
                    self.assertEqual((retention / "refcnt").read_text(), "0\n")
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    self.assertIn("previous nvidia_rs core restored", result.stderr)
                    self.assertEqual(core_note.read_bytes(), previous)
                    self.assertTrue(binding.is_dir())
                    self.assertFalse((work / "run/nvdriver-activation.pending").exists())
                    return result
                if interrupted == "mismatched":
                    (rollback / "retention-build-id").write_bytes(note)
                elif interrupted == "missing":
                    (rollback / "nvidia_rs.ko").unlink()
                result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                        capture_output=True, text=True, timeout=15)
                restored = interrupted == "matching"
                self.assert_refused_activation(work, result, previous, persistenced, restored, mounted_alias)
                self.assertNotIn("is deferred", result.stderr)
                self.assertNotIn("== install ==", result.stdout)
                pending = work / "run/nvdriver-persistenced.was-active"
                self.assertEqual(pending.exists(), persistenced and not restored)
                return result
            if activation_copy_failure:
                restored = activation_copy_failure == "matching"
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertEqual(core_note.exists(), restored)
                self.assertEqual(
                    (work / "module-commands").read_text().splitlines(),
                    ["rmmod nvidia_rs", "insmod nvidia_rs"] if restored else ["rmmod nvidia_rs"],
                )
                if restored:
                    self.assertEqual(core_note.read_bytes(), previous)
                self.assertNotIn("installed and verified", proc.stdout)
                return proc
            if missing_note == "nvidia_rs":
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("== verify ==", proc.stdout)
                return proc
            if missing_note or refuse_policy:
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertNotIn("== unload ==", proc.stdout)
                self.assertFalse((work / "unbind-events").exists())
                self.assertFalse((work / "module-commands").exists())
                self.assertFalse((work / "service-events").exists())
                if saved_during_build is not None:
                    reads = (work / "policy-reads").read_text().splitlines()
                    self.assertEqual(reads[:2], ["unlocked", "locked"])
                    self.assertTrue(all(status == "locked" for status in reads[2:]))
                return proc
            if working_core and previous_core == "different":
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("No on-disk nvidia_rs module matches the loaded build ID", proc.stderr)
                self.assertNotIn("== unload ==", proc.stdout)
                self.assertNotIn("== install ==", proc.stdout)
                self.assertEqual((installed / "nvidia_rs.ko").read_bytes(), disk_core.read_bytes())
                self.assertEqual((installed / f"{RETENTION}.ko").read_bytes(), previous_module.read_bytes())
                self.assertEqual(core_note.read_bytes(), previous)
                self.assertTrue(binding.is_dir())
                self.assertTrue((work / "service-active").exists())
                self.assertFalse((work / "service-events").exists())
                self.assertFalse((work / "module-commands").exists())
                return proc
            if pin_on_unbind and not retry:
                self.assert_refused_activation(work, proc, previous, persistenced,
                                               restored=settings.get("DROP_SAVED_CORE") != "1", mounted_alias=mounted_alias)
                return proc
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(list(tmp.iterdir()), [])
            self.assertEqual(lock.stat().st_mode & 0o777, 0o600)
            if retention_refs is not None:
                commands = work / "module-commands"
                updated = work / "modules/test-kernel/updates/nvdriver"
                for module in ("nvidia_rs", RETENTION):
                    self.assertEqual((updated / f"{module}.ko").read_bytes(), built.read_bytes())
                if matching_retention:
                    self.assertEqual(commands.read_text().splitlines(), ["insmod nvidia_rs"])
                    self.assertEqual((retention / "refcnt").read_text(), f"{retention_refs}\n")
                    self.assertIn("installed and verified", proc.stdout)
                elif retention_refs:
                    self.assertIn("files updated on disk", proc.stderr)
                    self.assertIn("Activation of nvidia_rs.ko and nvidia_rs_dma_retention.ko is deferred", proc.stderr)
                    self.assertIn("outstanding DMA claims drain", proc.stderr)
                    self.assertIn("restart the host", proc.stderr)
                    self.assertNotIn("installed and verified", proc.stdout + proc.stderr)
                    self.assertFalse(commands.exists())
                    self.assertFalse((work / "unbind-events").exists())
                    self.assertNotIn("== unload ==", proc.stdout)
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous)
                    if working_core:
                        self.assertEqual(core_note.read_bytes(), previous)
                        self.assertTrue(binding.is_dir())
                else:
                    self.assertEqual(commands.read_text().splitlines(), [
                        f"rmmod {RETENTION}", f"insmod {RETENTION}", "insmod nvidia_rs",
                    ])
                    self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), note)
                    self.assertIn("installed and verified", proc.stdout)
            if persistenced:
                events = work / "service-events"
                if retention_refs:
                    self.assertFalse(events.exists())
                    self.assertFalse((work / "run/nvdriver-persistenced.was-active").exists())
                else:
                    self.assertEqual(events.read_text().splitlines(), ["stop", "start"])
                self.assertTrue((work / "service-active").exists())
                if retry:
                    rollback_core = work / "run/nvdriver-core-rollback/current/nvidia_rs.ko"
                    self.assertEqual(rollback_core.read_bytes(), previous_module.read_bytes())
                    (retention / "refcnt").write_text("1\n")
                    result = subprocess.run([*sandbox, "/bin/bash", "/work/install.sh"],
                                            capture_output=True, text=True, timeout=15)
                    if pin_on_unbind:
                        self.assert_refused_activation(work, result, previous, persistenced, restored=True)
                        self.assertEqual(rollback_core.read_bytes(), previous_module.read_bytes())
                    else:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertEqual(events.read_text().splitlines(), ["stop", "start"])
                        self.assertTrue((work / "service-active").exists())
                        self.assertFalse(rollback_core.exists())
                    self.assertFalse((work / "run/nvdriver-persistenced.was-active").exists())
            else:
                self.assertFalse((work / "service-events").exists())
            if boot_case and boot_case.startswith("kmod "):
                self.assert_kmod_activation(work, sandbox, boot_case)
            elif boot_case:
                self.assert_boot_activation(work, sandbox, boot_case, retention_refs, previous_module, supports_compat)
            log = work / "systemctl.log"
            self.last_systemctl = log.read_text().splitlines() if log.exists() else []
            self.last_policy_lock_left = (work / "policy.lock").exists()
            order = work / "order.log"
            self.last_order = order.read_text().splitlines() if order.exists() else []
            self.last_etc = {str(path.relative_to(etc)): path.read_text()
                             for path in etc.rglob("*") if path.is_file()}
            args = work / "extract-args"
            installed = {pack.name: pack.read_bytes()
                         for pack in (work / "firmware" / FIRMWARE).glob("*.fw")}
            config = work / "modprobe.conf"
            modprobe_args = work / "modprobe-args"
            autoload = work / "modules-load.conf"
            return (args.read_text().splitlines() if args.exists() else [], installed,
                    modprobe_args.read_text().splitlines() if modprobe_args.exists() else [],
                    config.read_text() if config.exists() else None,
                    autoload.read_text() if autoload.exists() else None)

    def assert_refused_activation(self, work, proc, previous, persistenced, restored, mounted_alias=False):
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("installed and verified", proc.stdout)
        self.assertEqual(list((work / "tmp").iterdir()), [])
        self.assertEqual((work / "unbind-events").read_text(), "0000:01:00.0\n")
        retention = work / "sys/module" / RETENTION
        self.assertEqual((retention / "notes" / BUILD_ID).read_bytes(), previous)
        self.assertEqual((retention / "refcnt").read_text(), f"{1 + restored}\n")
        expected = ["rmmod nvidia_rs", "insmod nvidia_rs"] if restored else ["rmmod nvidia_rs"]
        self.assertEqual((work / "module-commands").read_text().splitlines(), expected)
        core_note = work / "sys/module/nvidia_rs/notes" / BUILD_ID
        self.assertEqual(core_note.exists(), restored)
        self.assertEqual((work / "service-active").exists(), restored and persistenced)
        events = work / "service-events"
        self.assertEqual(events.read_text().splitlines() if events.exists() else [],
                         (["stop", "start"] if restored else ["stop"]) if persistenced else [])
        self.assertEqual((work / "nvidiactl-mounted").exists(), mounted_alias and restored)
        self.assertEqual((work / "run/nvdriver-core-rollback/device-aliases").exists(), not restored)
        aliases = work / "alias-events"
        self.assertEqual(aliases.read_text().splitlines() if aliases.exists() else [],
                         (["unmount", "bind"] if restored else ["unmount"]) if mounted_alias else [])
        if restored:
            self.assertEqual(core_note.read_bytes(), previous)
            self.assertIn("previous nvidia_rs core restored", proc.stderr)
            self.assertEqual((work / "modprobe-args").read_text(), "pci_target=0000:01:00.0\n")
        else:
            self.assertIn("nvidia_rs core is unloaded", proc.stderr)
            self.assertIn("previous module pair could not be restored", proc.stderr)

    def assert_boot_activation(self, work, sandbox, case, retention_refs, previous_module, supports_compat):
        config = (work / "modprobe.conf").read_text().splitlines()
        command, = (line.removeprefix("install nvidia_rs ") for line in config
                    if line.startswith("install nvidia_rs "))
        installed = work / "modules/test-kernel/updates/nvdriver"
        expected_error = None
        if retention_refs:
            expected_error = "nvidia_rs_dma_retention is pinned"
        else:
            shutil.rmtree(work / "sys/module")
            (work / "sys/module").mkdir()
        if case in ("nvidia_rs", RETENTION):
            shutil.copyfile(previous_module, installed / f"{case}.ko")
            expected_error = "restage both modules"
        elif case == "missing record":
            (installed / "dma-retention-pair.sha256").unlink()
            expected_error = "dma-retention-pair.sha256"
        elif case == "incomplete DKMS":
            expected_error = "incomplete paired nvdriver installation"
        elif case == "incomplete initramfs":
            for name in ("dma-retention-install.paired", "dma-retention-pair.sha256", "load_nvdriver_module.sh",
                         "dma_retention_module.sh"):
                (installed / name).unlink()
            expected_error = "incomplete paired nvdriver installation"
        elif case == "incomplete initramfs marker only":
            no_dep_core, _ = self.module_with_build_id(
                work, "no-dep-core", uvm_sysfs_compat=supports_compat, depends=""
            )
            shutil.copyfile(no_dep_core, installed / "nvidia_rs.ko")
            for name in ("dma-retention-pair.sha256", "load_nvdriver_module.sh", "dma_retention_module.sh"):
                (installed / name).unlink()
            self.assertTrue((installed / "dma-retention-install.paired").is_file())
            expected_error = "incomplete paired nvdriver installation"
        for tool in ("insmod", "rmmod"):
            stub = work / tool
            stub.write_text(f'#!/bin/sh\nprintf "{tool} %s\\n" "$*" >> /work/boot-loads\n')
            stub.chmod(0o755)
        if case == "concurrent restage":
            (work / "insmod").write_text(
                '#!/bin/sh\n'
                'set -e\n'
                'status=0\n'
                'flock -n -E 89 /run/nvdriver-dma-retention.lock true || status=$?\n'
                'test "$status" = 89\n'
                'dir=/lib/modules/$TEST_KERNEL/updates/nvdriver\n'
                f'if [ "${{1##*/}}" = "{RETENTION}.ko" ]; then\n'
                f'    for module in nvidia_rs {RETENTION}; do cp /work/previous.ko "$dir/$module.ko"; done\n'
                'fi\n'
                'cmp "$1" /work/built.ko\n'
                'printf "insmod %s\\n" "$*" >> /work/boot-loads\n'
            )
        uname = work / "uname"
        uname.write_text('#!/bin/sh\nprintf "%s\n" "$TEST_KERNEL"\n')
        uname.chmod(0o755)
        modprobe = work / "modprobe"
        modprobe.write_text(
            '#!/bin/sh\n'
            'set -e\n'
            'if [ "$1" = -c ]; then exec /work/host-tools/modprobe -C /etc/modprobe.d -c; fi\n'
            'test -f "/lib/modules/$TEST_KERNEL/updates/nvdriver/nvidia_rs.ko" || '
            'test -f "/lib/modules/$TEST_KERNEL/updates/dkms/nvidia_rs.ko"\n'
            'printf "modprobe %s\\n" "$*" >> /work/boot-loads\n'
        )
        modprobe.chmod(0o755)
        modinfo = work / "modinfo"
        modinfo.write_text(
            '#!/bin/sh\n'
            'if [ "$*" = "-F depends nvidia_rs" ]; then\n'
            '    for file in /lib/modules/"$TEST_KERNEL"/updates/*/nvidia_rs.ko; do\n'
            '        if [ -f "$file" ]; then exec /work/host-tools/modinfo -F depends "$file"; fi\n'
            '    done\n'
            '    exit 1\n'
            'fi\n'
            'exec /work/host-tools/modinfo "$@"\n'
        )
        modinfo.chmod(0o755)
        kernel = {"legacy kernel": "legacy-kernel", "incomplete DKMS": "dkms-kernel"}.get(case, "test-kernel")
        options = [line.removeprefix("options nvidia_rs ") for line in config
                   if line.startswith("options nvidia_rs ")]
        options = " ".join([*options, "runtime_engines=1"])
        boot = subprocess.run(
            [*sandbox, "--setenv", "PATH", "/work:/work/host-tools:/usr/bin:/bin", "--setenv", "TEST_KERNEL", kernel,
             "/bin/sh", "-c", command.replace("$CMDLINE_OPTS", options)],
            capture_output=True, text=True, timeout=15,
        )
        loads = work / "boot-loads"
        self.assertEqual(list((work / "tmp").iterdir()), [])
        if expected_error:
            self.assertNotEqual(boot.returncode, 0, boot.stdout + boot.stderr)
            self.assertIn(expected_error, boot.stderr)
            self.assertFalse(loads.exists())
        else:
            self.assertEqual(boot.returncode, 0, boot.stdout + boot.stderr)
            if case == "legacy kernel":
                self.assertEqual(loads.read_text().splitlines(), [
                    f"modprobe --ignore-install nvidia_rs {options} uvm_sysfs_compat=0",
                ])
                return
            lines = loads.read_text().splitlines()
            path = Path(lines[0].split()[1]).parent
            self.assertEqual(path.parent, Path("/work/tmp"))
            if supports_compat and case == "paired compat":
                options = "uvm_sysfs_compat=1 " + options
            self.assertEqual(lines, [
                f"insmod {path}/{RETENTION}.ko", f"insmod {path}/nvidia_rs.ko {options}",
            ])

    def assert_kmod_activation(self, work, sandbox, case):
        modprobe = shutil.which("modprobe")
        depmod = shutil.which("depmod")
        if not modprobe or not depmod:
            self.skipTest("requires installed modprobe and depmod")
        kernel = "9.9.9"
        tree = work / "modules" / kernel
        (work / "modules/test-kernel").rename(tree)
        for name in ("modules.order", "modules.builtin", "modules.builtin.modinfo"):
            (tree / name).touch()
        (work / "lib").mkdir()
        (work / "lib/modules").symlink_to(work / "modules", target_is_directory=True)
        (work / "usr/lib").mkdir(parents=True)
        (work / "usr/lib/modules").symlink_to(work / "modules", target_is_directory=True)
        subprocess.run([depmod, "-b", str(work), kernel], check=True)
        self.assertRegex((tree / "modules.dep").read_text(), rf"nvidia_rs\.ko: .*{RETENTION}\.ko")
        shutil.rmtree(work / "sys/module")
        (work / "sys/module").mkdir()
        if case == "kmod corrupt":
            (tree / f"updates/nvdriver/{RETENTION}.ko").write_text("replaced after depmod")
        (work / "uname").write_text(f"#!/bin/sh\necho {kernel}\n")
        (work / "insmod").write_text(
            '#!/bin/sh\nset -e\n'
            'filename=$1; module=${1##*/}; module=${module%.ko}; shift\n'
            'if [ "$module" = nvidia_rs ]; then test -d /sys/module/nvidia_rs_dma_retention; fi\n'
            'mkdir -p "/sys/module/$module/notes"\n'
            '/work/host-tools/objcopy -j .note.gnu.build-id -O binary "$filename" "/sys/module/$module/notes/.note.gnu.build-id"\n'
            'printf "%s\n" "$module" "$@" >> /work/boot-loads\n'
        )
        for name in ("uname", "insmod"):
            (work / name).chmod(0o755)
        with (work / "modprobe.conf").open("a") as config:
            config.write('install hwmon echo hwmon >> /work/boot-loads\n')
            if case in ("kmod override", "kmod site"):
                config.write("options nvidia-rs uvm_sysfs_compat=1 uvm-sysfs-compat=1\n")
        boot = subprocess.run(
            [*sandbox, "--ro-bind", modprobe, "/work/modprobe",
             "--setenv", "PATH", "/work:/work/host-tools:/usr/bin:/bin:/usr/sbin",
             "/work/modprobe", "-S", kernel, "-C", "/work/modprobe.conf", "nvidia_rs"],
            capture_output=True, text=True, timeout=15,
        )
        loads = work / "boot-loads"
        if case == "kmod corrupt":
            self.assertNotEqual(boot.returncode, 0, boot.stdout + boot.stderr)
            self.assertIn("restage both modules", boot.stderr)
            self.assertFalse(loads.exists())
        else:
            self.assertEqual(boot.returncode, 0, boot.stdout + boot.stderr)
            compat = {"kmod override": ["uvm_sysfs_compat=0"], "kmod site": ["uvm_sysfs_compat=1"]}
            self.assertEqual(loads.read_text().splitlines(), [
                RETENTION, "hwmon", "nvidia_rs", *compat.get(case, []),
                'dyndbg="+p module fixture"', "runtime_engines=1",
            ])

    def test_kmod_dispatches_the_verified_retention_dependency(self):
        for case in ("kmod complete", "kmod corrupt"):
            with self.subTest(case=case):
                _, _, args, _, _ = self.exercise(
                    PACKS, boot_case=case, CONFIGURE_MODPROBE="1",
                    MODPROBE_ARGS='dyndbg="+p module fixture" runtime_engines=1',
                )
                self.assertEqual(args, ['dyndbg="+p module fixture"', "runtime_engines=1"])

    def test_kmod_dispatch_resolves_both_compat_spellings(self):
        for case, options in (("kmod override", " uvm-sysfs-compat=0"), ("kmod site", "")):
            with self.subTest(case=case):
                self.exercise(PACKS, boot_case=case, CONFIGURE_MODPROBE="1",
                              MODPROBE_ARGS='dyndbg="+p module fixture" runtime_engines=1' + options)

    def test_missing_sysfs_build_note_refuses_before_stopping_service(self):
        result = self.exercise(PACKS, retention_refs=0, missing_note=RETENTION, persistenced=True)
        self.assertIn("does not expose the loaded", result.stderr)

    def test_first_install_requires_module_build_ids_before_unloading_stock(self):
        result = self.exercise(PACKS, missing_note="kernel", persistenced=True, UNLOAD_STOCK="1")
        self.assertIn("cannot verify module build IDs in sysfs", result.stderr)

    def test_missing_build_note_after_load_is_not_a_mismatch(self):
        result = self.exercise(PACKS, missing_note="nvidia_rs")
        self.assertIn("does not expose the loaded nvidia_rs build ID", result.stderr)
        self.assertNotIn("build ID differs", result.stderr)

    def test_saved_module_options_are_applied_to_the_immediate_load(self):
        saved = 'options nvidia-rs pci_target=0000:01:00.0 unpriv-profiling=0 ga10x_gsp=0 dyndbg="+p fixture"\n'
        for configure in ("0", "1"):
            with self.subTest(configure=configure):
                _, _, args, _, _ = self.exercise(PACKS, saved_options=saved, CONFIGURE_MODPROBE=configure)
                self.assertEqual(args, [
                    "pci_target=0000:01:00.0", "unpriv-profiling=0", "ga10x_gsp=0",
                    'dyndbg="+p fixture"', "runtime_engines=1",
                ])

    def test_unreproducible_saved_options_stop_before_teardown(self):
        result = self.exercise(
            PACKS, saved_options='options nvidia_rs dyndbg="unterminated\n', refuse_policy=True,
            working_core=True, retention_refs=1, persistenced=True,
        )
        self.assertIn("cannot reproduce saved nvidia_rs options", result.stderr)
        self.assertIn("MODPROBE_ARGS", result.stderr)

    def test_site_install_rule_requires_explicit_bypass(self):
        for configure in ("0", "1"):
            for module in ("nvidia-rs", "nvidia-r*", "nvidia[-_]r[!a-q]"):
                with self.subTest(configure=configure, module=module):
                    result = self.exercise(
                        PACKS, saved_options=f"install {module} /bin/false\n", refuse_policy=True,
                        working_core=True, retention_refs=1, persistenced=True, CONFIGURE_MODPROBE=configure,
                        MODPROBE_ARGS="runtime_engines=1 pci_target=0000:01:00.0 unpriv_profiling=0",
                    )
                    self.assertIn("ALLOW_MODPROBE_INSTALL_BYPASS=1", result.stderr)

    def test_retention_site_install_rule_requires_explicit_bypass(self):
        for configure in ("0", "1"):
            for module in ("nvidia-rs-dma-retention", "nvidia_rs_dma_*"):
                with self.subTest(configure=configure, module=module):
                    result = self.exercise(
                        PACKS, saved_options=f"install {module} /bin/false\n", refuse_policy=True,
                        working_core=True, retention_refs=1, persistenced=True, CONFIGURE_MODPROBE=configure,
                        previous_core="matching",
                    )
                    self.assertIn("ALLOW_MODPROBE_INSTALL_BYPASS=1", result.stderr)
        self.exercise(PACKS, saved_options=f"install {RETENTION} /bin/false\n", ALLOW_MODPROBE_INSTALL_BYPASS="1")

    def test_managed_install_rule_does_not_exempt_a_separate_site_rule(self):
        _, _, _, managed_config, _ = self.exercise(PACKS, CONFIGURE_MODPROBE=None, BIND_DEV_NODES="1")
        self.exercise(PACKS, CONFIGURE_MODPROBE=None, managed_config=managed_config)
        managed_rule, = (line for line in managed_config.splitlines() if line.startswith("install nvidia_rs "))
        site = "install nvidia_rs /bin/false\n"
        for rule in (site, managed_rule + "\n"):
            with self.subTest(rule=rule):
                result = self.exercise(PACKS, CONFIGURE_MODPROBE=None, managed_config=managed_config,
                                       saved_options=rule, refuse_policy=True)
                self.assertIn("ALLOW_MODPROBE_INSTALL_BYPASS=1", result.stderr)
        _, _, args, config, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE=None, managed_config=managed_config, saved_options=site,
            ALLOW_MODPROBE_INSTALL_BYPASS="1",
        )
        self.assertEqual(args, ["runtime_engines=1", "uvm_sysfs_compat=1"])
        self.assertIsNotNone(config)

    def test_explicit_site_install_rule_bypass_leaves_configuration_untouched(self):
        rule = "install nvidia_rs /bin/false\n"
        _, _, args, config, _ = self.exercise(
            PACKS, saved_options=rule, ALLOW_MODPROBE_INSTALL_BYPASS="1",
        )
        self.assertEqual(args, ["runtime_engines=1"])
        self.assertIsNone(config)
        self.assertEqual(self.last_etc.get("modprobe.d/10-site.conf"), rule)

    def test_opt_out_activates_through_the_saved_managed_rule(self):
        _, _, _, config, _ = self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1")
        self.exercise(PACKS, CONFIGURE_MODPROBE="0", managed_config=config, CHECK_MANAGED_RULE="1",
                      MODPROBE_ARGS="pci_target=0000:02:00.0")

    def test_explicit_compat_overrides_only_the_conflicting_saved_value(self):
        _, _, _, config, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", MODPROBE_ARGS="uvm_sysfs_compat=1 ga10x_gsp=0",
        )
        config = config.replace("runtime_default=0;", "runtime_default=1;")
        _, _, args, rewritten, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="0", managed_config=config, MODPROBE_ARGS="uvm-sysfs-compat=0",
            saved_options="options nvidia_rs unpriv_profiling=0\n",
        )
        self.assertCountEqual(args, ["uvm_sysfs_compat=0", "ga10x_gsp=0", "unpriv_profiling=0", "runtime_engines=1"])
        self.assertIsNone(rewritten)

    def test_activation_binds_the_retained_gpu_at_its_new_minor(self):
        for mapping, target in (("sysfs", "0000:01:00.0"), ("legacy", "0000:02:00.0")):
            with self.subTest(mapping=mapping, target=target):
                if mapping == "sysfs" and not self.has_nested_unshare_bind:
                    self.skipTest("requires unshare and nested user/mount namespace bind mounts inside bubblewrap")
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              CHECK_GPU_ALIAS=mapping, BIND_DEV_NODES="1", MODPROBE_ARGS=f"pci_target={target}")

    def test_rollback_passes_the_verified_gpu_record_and_refuses_a_replacement(self):
        for case in ("restore", "replace"):
            with self.subTest(case=case):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              BIND_DEV_NODES="1", CHECK_GPU_ALIAS="sysfs", CONFIGURE_UDEV="1",
                              MODPROBE_ARGS="pci_target=0000:01:00.0", FAIL_GPU_ALIAS_CONFIG=case)

    def test_legacy_ioctl_shim_rejects_an_unexpected_request_with_optimization(self):
        result = subprocess.run(
            ["python3", "-O", "-c", LEGACY_IOCTL_SHIM + "\nioctl(0, 0, bytearray())"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertIn("ValueError: unexpected ioctl request 0x0", result.stderr)

    def test_legacy_multi_gpu_alias_uses_the_control_inventory(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      CHECK_GPU_ALIAS="legacy-multi", BIND_DEV_NODES="1", MODPROBE_ARGS="pci_target=0000:01:00.0")

    def test_legacy_gpu_alias_refuses_an_ambiguous_pci_slot_before_teardown(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching", AMBIGUOUS_PCI_SLOT="1",
                      CHECK_GPU_ALIAS="legacy-multi", BIND_DEV_NODES="1", MODPROBE_ARGS="pci_target=0000:01:00.0")

    def test_interrupted_activation_retries_depmod_and_restores_aliases(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="same as replacement",
                      mounted_alias=True, BIND_DEV_NODES="1", INTERRUPT_AFTER_ACTIVATION="1", FAIL_RESTORE_DEPMOD="1")

    def test_interrupted_deferred_publication_recovers_disk_only(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, previous_core="matching",
                      persistenced=True, mounted_alias=True, BIND_DEV_NODES="1",
                      INTERRUPT_PUBLISH="after exchange", CHECK_DISK_RECOVERY="1")

    def test_failed_deferred_configuration_recovers_files_and_configuration(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, previous_core="matching",
                      CONFIGURE_MODPROBE="1", AUTOLOAD="1", CHECK_DISK_CONFIG="1")

    def test_failed_runtime_configuration_recovers_files_and_previous_activation(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      CONFIGURE_MODPROBE="1", AUTOLOAD="1", CHECK_DISK_CONFIG="runtime")

    def test_runtime_install_replays_udev_for_the_already_created_device_nodes(self):
        self.exercise(PACKS, CONFIGURE_UDEV="1")

    def test_first_desktop_activation_replays_udev_for_its_drm_nodes(self):
        self.exercise(PACKS, CONFIGURE_UDEV="1", LOAD_DESKTOP_KMS="1", CHECK_DRM_UDEV="1")

    def test_failed_first_stock_migration_restores_modules_before_persistence(self):
        for failed in (None, "nvidia_uvm", "nvidia", "nvidia_modeset"):
            with self.subTest(failed=failed):
                self.exercise(PACKS, UNLOAD_STOCK="1", CONFIGURE_UDEV="1", persistenced=True,
                              CHECK_STOCK_ROLLBACK="1", FAIL_STOCK_RELOAD=failed)

    def test_real_kmod_can_bypass_stock_refusal_without_skipping_dependencies(self):
        depmod = shutil.which("depmod")
        if not depmod:
            self.skipTest("requires installed depmod")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            release = "9.9.9-fixture"
            modules = root / "lib/modules" / release
            modules.mkdir(parents=True)
            (root / "usr/lib").mkdir(parents=True)
            (root / "usr/lib/modules").symlink_to(root / "lib/modules", target_is_directory=True)
            for name in ("modules.order", "modules.builtin", "modules.builtin.modinfo"):
                (modules / name).touch()
            core, _ = self.module_with_build_id(
                root, "nvidia", extra_assembly=".text\n.quad stock_fixture_dependency\n",
            )
            dep, _ = self.module_with_build_id(
                root, "stock_dep", extra_assembly='.section __ksymtab_strings,"a"\n.asciz "stock_fixture_dependency"\n',
            )
            for image in (core, dep):
                shutil.move(image, modules / image.name)
            subprocess.run([depmod, "-b", str(root), release], check=True)
            config = root / "modprobe.conf"
            config.write_text("install nvidia /bin/false\n")
            args = [self.modprobe, "-d", str(root), "-S", release, "-C", str(config), "--show-depends"]
            blocked = subprocess.check_output([*args, "nvidia"], text=True)
            self.assertIn("install /bin/false", blocked)
            restored = subprocess.check_output([*args, "--ignore-install", "nvidia"], text=True)
            restored_lines = [line.rstrip() for line in restored.splitlines()]
            self.assertTrue(all(line.startswith("insmod ") for line in restored_lines), restored_lines)
            self.assertEqual(
                [Path(line.removeprefix("insmod ")).resolve() for line in restored_lines],
                [(modules / name).resolve() for name in ("stock_dep.ko", "nvidia.ko")],
            )

    def test_install_rejects_a_managed_module_soft_dependency_before_teardown(self):
        for configure in ("0", "1"):
            for module in ("nvidia_rs", RETENTION):
                with self.subTest(configure=configure, module=module):
                    result = self.exercise(
                        PACKS, saved_options=f"softdep {module} pre: hwmon\n", refuse_policy=True,
                        working_core=True, previous_core="matching", retention_refs=1, persistenced=True,
                        mounted_alias=True, BIND_DEV_NODES="1", CONFIGURE_MODPROBE=configure,
                    )
                    self.assertIn(f"modprobe soft dependencies for {module}", result.stderr)

    def test_real_kmod_prefers_a_resolvable_soft_dependency_to_the_retention_hook(self):
        depmod = shutil.which("depmod")
        if not depmod:
            self.skipTest("requires installed depmod")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            release = "9.9.9-fixture"
            modules = root / "lib/modules" / release
            modules.mkdir(parents=True)
            (root / "usr/lib").mkdir(parents=True)
            (root / "usr/lib/modules").symlink_to(root / "lib/modules", target_is_directory=True)
            for name in ("modules.order", "modules.builtin", "modules.builtin.modinfo"):
                (modules / name).touch()
            for name in ("hwmon", RETENTION):
                image, _ = self.module_with_build_id(root, name)
                shutil.move(image, modules / image.name)
            subprocess.run([depmod, "-b", str(root), release], check=True)
            conf = root / "modprobe.conf"
            library = ROOT / "tools/dma_retention_module.sh"
            for pattern, matches in ((RETENTION, True), ("nvidia-rs-dma_*", True),
                                     ("nvidia_r[s-t]_dma_*", True), ("nvidia_rs_other_*", False)):
                with self.subTest(pattern=pattern):
                    conf.write_text(f"install {RETENTION} /bin/false\nsoftdep {pattern} pre: hwmon\n")
                    args = [self.modprobe, "-d", str(root), "-S", release, "-C", str(conf)]
                    plan = subprocess.check_output([*args, "--show-depends", RETENTION], text=True)
                    if matches:
                        self.assertEqual(
                            [
                                Path(line.rstrip().removeprefix("insmod ")).resolve()
                                for line in plan.splitlines()
                                if line.startswith("insmod ")
                            ],
                            [(modules / name).resolve() for name in ("hwmon.ko", RETENTION + ".ko")],
                        )
                    self.assertEqual("/bin/false" in plan, not matches)
                    config = subprocess.check_output([*args, "-c"], text=True)
                    result = subprocess.run(["sh", "-c", '. "$1"; activation_verify_kmod_softdeps',
                                             "sh", str(library)], input=config, capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(matches), result.stderr)

    def test_invalid_retention_policy_leaves_driver_active(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      persistenced=True, mounted_alias=True, BIND_DEV_NODES="1",
                      ROOT_RETENTION_OPTION="0000:01:00.8", CHECK_INVALID_RETENTION="1")

    def test_quick_loader_applies_retention_policy_only_on_success(self):
        for fails in ("0", "1"):
            with self.subTest(fails=fails):
                self.exercise(PACKS, retention_refs=0, matching_retention=True,
                              CHECK_RETENTION_PARAMETER="1", FLR_DISABLED="1", QUICK_LOADER="1",
                              RETENTION_OPTION="0000:04:00.0", FAIL_NEW_CORE=fails)

    def test_boot_dependency_preserves_the_policy_restored_on_core_failure(self):
        self.exercise(PACKS, retention_refs=0, matching_retention=True, CHECK_RETENTION_PARAMETER="1",
                      CONFIGURE_MODPROBE="1", RETENTION_OPTION="0000:01:00.0", CHECK_BOOT_POLICY_FAILURE="1")

    def test_failed_deferred_publication_keeps_running_modules(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, previous_core="matching",
                      FAIL_PAIR_SWITCH="1", CHECK_DEFERRED_SWITCH="1")

    def test_rechecks_policy_saved_during_build_under_activation_lock(self):
        cases = (
            ("0", "install nvidia-rs /bin/false", "ALLOW_MODPROBE_INSTALL_BYPASS=1"),
            ("1", "install nvidia-rs /bin/false", "ALLOW_MODPROBE_INSTALL_BYPASS=1"),
            ("0", "softdep nvidia_rs pre: hwmon", "modprobe soft dependencies for nvidia_rs"),
            ("0", 'options nvidia_rs dyndbg="unterminated', "cannot reproduce saved nvidia_rs options"),
            ("1", 'options nvidia_rs dyndbg="unterminated', "cannot reproduce saved nvidia_rs options"),
        )
        for configure, policy, message in cases:
            with self.subTest(configure=configure, policy=policy):
                result = self.exercise(
                    PACKS, saved_during_build=policy + "\n", refuse_policy=True,
                    working_core=True, retention_refs=1, persistenced=True, CONFIGURE_MODPROBE=configure,
                )
                self.assertIn(message, result.stderr)

    def test_explicit_immediate_target_is_passed_to_insmod(self):
        _, _, args, _, _ = self.exercise(PACKS, saved_options="options nvidia_rs pci-target=0000:02:00.0\n",
                                         MODPROBE_ARGS="runtime_engines=1 pci_target=0000:01:00.0")
        self.assertEqual(args, ["runtime_engines=1", "pci_target=0000:01:00.0"])

    def test_explicit_immediate_profiling_is_passed_to_insmod(self):
        _, _, args, _, _ = self.exercise(PACKS, saved_options="options nvidia_rs unpriv_profiling=0\n",
                                         MODPROBE_ARGS="runtime_engines=1 unpriv-profiling=1")
        self.assertEqual(args, ["runtime_engines=1", "unpriv-profiling=1"])

    def test_persistenced_stays_active_until_deferred_activation_is_retried(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, persistenced=True, retry=True,
                      previous_core="matching")

    def test_deferred_retry_restores_saved_core_when_unbind_pins_retention(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, persistenced=True, retry=True,
                      previous_core="matching", pin_on_unbind=True)

    def test_unmatched_running_core_refuses_before_replacing_installed_core(self):
        for refs in (1, 2):
            with self.subTest(refs=refs):
                self.exercise(PACKS, retention_refs=refs, working_core=True, persistenced=True,
                              previous_core="different")

    def test_unbind_pins_retention_after_preflight(self):
        for persistenced in (True, False):
            with self.subTest(persistenced=persistenced):
                self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                              previous_core="matching", persistenced=persistenced, mounted_alias=persistenced)

    def test_refused_activation_fails_when_the_saved_core_is_missing(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                      previous_core="matching", persistenced=True, DROP_SAVED_CORE="1")

    def test_interrupted_teardown_with_loaded_core_restores_on_retry(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                      previous_core="matching", persistenced=True, mounted_alias=True, interrupted="core still loaded")

    def test_partial_teardown_recovers_immediately(self):
        for failure in ("aliases", "unbind", "nvidia_rs"):
            with self.subTest(failure=failure):
                desktop = "nvidia_rs_modeset nvidia_rs_drm" if failure == "nvidia_rs" else ""
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              persistenced=True, mounted_alias=True, FAIL_TEARDOWN=failure, LOADED_DESKTOP=desktop)

    def test_failed_pair_staging_or_switch_preserves_the_published_pair(self):
        for failure in ("FAIL_PAIR_STAGE", "FAIL_PAIR_SWITCH"):
            with self.subTest(failure=failure):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching", **{failure: "1"})

    def test_failed_core_load_restores_the_old_pair_only_when_replacement_has_no_claims(self):
        for refs in ("0", "1"):
            with self.subTest(refs=refs):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              FAIL_NEW_CORE="1", REPLACEMENT_CLAIMS=refs)

    def test_failed_install_restores_only_loaded_desktop_modules_in_dependency_order(self):
        for loaded, failure in (
            ("nvidia_rs_modeset", ""),
            ("nvidia_rs_uvm_bridge nvidia_rs_modeset_bridge nvidia_rs_peermem nvidia_rs_modeset nvidia_rs_drm", ""),
            ("nvidia_rs_uvm_bridge nvidia_rs_peermem", "nvidia_rs_peermem"),
            ("nvidia_rs_modeset nvidia_rs_drm", ""),
            ("nvidia_rs_modeset nvidia_rs_drm", "nvidia_rs_modeset"),
            ("nvidia_rs_modeset nvidia_rs_drm", "nvidia_rs_drm"),
        ):
            with self.subTest(loaded=loaded, failure=failure):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              FAIL_NEW_CORE="1", LOADED_DESKTOP=loaded, FAIL_RESTORE_DESKTOP=failure)

    def test_pending_alias_recovery_is_retried_before_restarting_persistence(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      persistenced=True, mounted_alias=True, FAIL_NEW_CORE="1", FAIL_RESTORE_ALIAS="1")

    def test_pinned_retention_does_not_skip_retrying_missing_desktop_modules(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      FAIL_NEW_CORE="1", LOADED_DESKTOP="nvidia_rs_modeset nvidia_rs_drm",
                      FAIL_RESTORE_DESKTOP="nvidia_rs_drm", retry_desktop=True)

    def test_failed_directory_restore_keeps_the_displaced_installation(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      FAIL_NEW_CORE="1", FAIL_PAIR_RECOVERY="1")

    def test_failed_switch_restores_a_pre_retention_core(self):
        self.exercise(PACKS, working_core=True, previous_core="matching",
                      LEGACY_RUNNING_CORE="1", FAIL_PAIR_SWITCH="1")

    def test_pair_restore_leaves_independently_loaded_retention_in_place(self):
        self.exercise(PACKS, working_core=True, previous_core="matching", interrupted="foreign retention",
                      LEGACY_RUNNING_CORE="1")

    def test_interrupted_same_build_activation_replays_saved_runtime_options(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                      previous_core="same as replacement", INTERRUPT_AFTER_ACTIVATION="1",
                      MODPROBE_ARGS="runtime_engines=1")

    def test_recovery_at_each_publication_boundary(self):
        for phase in ("before exchange", "after exchange", "after depmod"):
            with self.subTest(phase=phase):
                self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                              previous_core="same as replacement", INTERRUPT_PUBLISH=phase)

    def test_recovery_leaves_foreign_same_build_loaded_at_each_publication_boundary(self):
        for phase in ("before exchange", "after exchange", "after depmod"):
            with self.subTest(phase=phase):
                self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                              previous_core="same as replacement", INTERRUPT_PUBLISH=phase,
                              persistenced=True, mounted_alias=True, BIND_DEV_NODES="1", FOREIGN_ACTIVATION="1")

    def test_recovery_resumes_after_the_saved_core_loads(self):
        for core in ("modern", "legacy"):
            with self.subTest(core=core):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              persistenced=True, mounted_alias=True, FAIL_NEW_CORE="1", INTERRUPT_RESTORING_CORE=core)

    def test_rollback_replays_core_strings_and_retention_policy(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      FAIL_NEW_CORE="1", CHECK_CORE_PARAMETER="1", CHECK_RETENTION_PARAMETER="1")

    def test_recovers_five_field_journal_with_the_derived_restore_token(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                      previous_core="same as replacement", INTERRUPT_AFTER_ACTIVATION="1",
                      LEGACY_JOURNAL="1", MODPROBE_ARGS="runtime_engines=1")

    def test_recovery_restores_disk_when_pci_function_is_missing_or_replaced(self):
        for pci_state in ("missing", "replacement"):
            with self.subTest(pci_state=pci_state):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              INTERRUPT_AFTER_ACTIVATION="1", persistenced=True, mounted_alias=True,
                              BIND_DEV_NODES="1", REPLACED_PCI_FUNCTION=pci_state, CONFIGURE_MODPROBE="1",
                              AUTOLOAD="1", CHECK_DISK_CONFIG="interrupted", MODPROBE_ARGS="runtime_engines=1")

    def test_rollback_does_not_manually_bind_an_unprobed_pci_address(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      persistenced=True, mounted_alias=True, BIND_DEV_NODES="1", FAIL_NEW_CORE="1",
                      CHECK_MISSING_ROLLBACK_BINDING="1")

    def test_matching_retention_rollback_restores_policy_in_place(self):
        self.exercise(PACKS, retention_refs=2, working_core=True, matching_retention=True,
                      previous_core="matching", CHECK_RETENTION_PARAMETER="1", CHANGE_RETENTION_POLICY="1")

    def test_retention_policy_applies_to_fresh_and_matching_managed_loads(self):
        for refs in (None, 1):
            with self.subTest(refs=refs):
                self.exercise(PACKS, retention_refs=refs, matching_retention=True, CONFIGURE_MODPROBE="1",
                              CHECK_RETENTION_PARAMETER="1", RETENTION_OPTION="0000:01:00.0")

    def test_synchronous_rollback_leaves_foreign_activation_loaded(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                      previous_core="same as replacement", FOREIGN_ACTIVATION="races staged load",
                      persistenced=True, mounted_alias=True, BIND_DEV_NODES="1",
                      ALLOW_MODPROBE_INSTALL_BYPASS="1")

    def test_retry_leaves_a_replacement_core_loaded_by_another_activation(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, matching_retention=True,
                      previous_core="same as replacement", INTERRUPT_AFTER_ACTIVATION="recorded replacement",
                      MODPROBE_ARGS="runtime_engines=1", FOREIGN_ACTIVATION="1")

    def test_activation_restarts_persistence_without_excluded_pci_binding(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      persistenced=True, CHECK_PCI_TARGET="1", FAIL_REBIND="1",
                      MODPROBE_ARGS="pci-target=0000:02:00.0,0000:03:00.0")

    def test_activation_skips_disabled_modeset_alias_and_binds_when_no_aliases_were_saved(self):
        for mounted_alias in (True, False):
            with self.subTest(mounted_alias=mounted_alias):
                self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                              mounted_alias=mounted_alias, CHECK_ALIAS_POLICY="1", BIND_DEV_NODES="1",
                              LOAD_DESKTOP_KMS="0")

    def test_interrupted_teardown_restores_the_saved_core(self):
        for persistenced in (True, False):
            with self.subTest(persistenced=persistenced):
                self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                              previous_core="matching", persistenced=persistenced, interrupted="matching",
                              mounted_alias=persistenced)

    def test_interrupted_teardown_restores_saved_pair_with_zero_retention_refs(self):
        self.exercise(PACKS, retention_refs=1, working_core=True, previous_core="matching",
                      interrupted="zero refs")

    def test_interrupted_teardown_fails_without_a_matching_saved_core(self):
        for interrupted in ("missing", "mismatched"):
            with self.subTest(interrupted=interrupted):
                self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                              previous_core="matching", persistenced=True, interrupted=interrupted)

    def test_failed_activation_copy_only_restores_a_compatible_core(self):
        for retention_build in ("matching", "mismatched"):
            with self.subTest(retention_build=retention_build):
                self.exercise(PACKS, retention_refs=1, working_core=True, pin_on_unbind=True,
                              previous_core="matching", activation_copy_failure=retention_build)

    def test_matching_pinned_retention_without_snapshot_loads_the_pair(self):
        self.exercise(PACKS, retention_refs=2, matching_retention=True)

    def test_activation_restricts_permissions_on_an_existing_lock(self):
        self.exercise(PACKS, lock_mode=0o644)

    def assert_extracts_missing_packs(self, staged, families):
        args, installed, _, _, _ = self.exercise(staged)
        self.assertEqual(args, [
            f"--rm-object /usr/src/{RM_OBJECT} --family {family}" for family in families
        ])
        self.assertEqual(installed, {
            name: b"staged" if name in staged else b"extracted" for name in PACKS
        })

    def test_extracts_when_any_pack_is_missing(self):
        for missing in PACKS:
            with self.subTest(missing=missing):
                self.assert_extracts_missing_packs(
                    [name for name in PACKS if name != missing], [Path(missing).stem]
                )

    def test_extracts_maxwell_and_pascal_when_only_volta_is_staged(self):
        self.assert_extracts_missing_packs(["gv100.fw"], ["gm20x", "gp100", "gp10x"])

    def test_extracts_with_no_staging_directory(self):
        self.assert_extracts_missing_packs([], ["all"])

    def test_skips_extraction_when_all_packs_are_staged(self):
        args, installed, _, _, _ = self.exercise(PACKS)
        self.assertEqual(args, [])
        self.assertEqual(installed, dict.fromkeys(PACKS, b"staged"))

    def test_extraction_opt_out_still_installs_staged_packs(self):
        args, installed, _, _, _ = self.exercise(["gv100.fw"], extract="0")
        self.assertEqual(args, [])
        self.assertEqual(installed, {"gv100.fw": b"staged"})

    def test_old_retention_is_replaced_after_claims_drain(self):
        self.exercise(PACKS, retention_refs=0, previous_core="matching")

    def test_failed_first_activation_restores_absent_retention_when_unpinned(self):
        for configure in ("0", "1"):
            for claims in ("0", "1"):
                with self.subTest(configure=configure, claims=claims):
                    self.exercise(PACKS, previous_core="matching", CONFIGURE_MODPROBE=configure,
                                  FAIL_NEW_CORE="1", REPLACEMENT_CLAIMS=claims)

    def test_retention_only_rollback_restores_the_snapshot_when_unpinned(self):
        for claims in ("0", "1"):
            with self.subTest(claims=claims):
                self.exercise(PACKS, retention_refs=0, previous_core="matching",
                              FAIL_NEW_CORE="1", REPLACEMENT_CLAIMS=claims)

    def test_boot_loads_the_staged_pair_and_refuses_mixed_files(self):
        for case in ("complete", "nvidia_rs", RETENTION, "missing record"):
            with self.subTest(case=case):
                self.exercise(PACKS, boot_case=case, CONFIGURE_MODPROBE="1")

    def test_boot_defers_activation_with_pinned_old_retention(self):
        self.exercise(PACKS, retention_refs=2, boot_case="complete", CONFIGURE_MODPROBE="1",
                      working_core=True, previous_core="matching")

    def test_boot_refuses_incomplete_dkms_install(self):
        self.exercise(PACKS, boot_case="incomplete DKMS", CONFIGURE_MODPROBE="1")

    def test_boot_refuses_paired_modules_without_the_initramfs_helper_or_marker(self):
        for case in ("incomplete initramfs", "incomplete initramfs marker only"):
            with self.subTest(case=case):
                self.exercise(PACKS, boot_case=case, CONFIGURE_MODPROBE="1")

    def test_boot_loads_verified_bytes_during_a_concurrent_restage(self):
        self.exercise(PACKS, boot_case="concurrent restage", CONFIGURE_MODPROBE="1")

    def test_boot_applies_saved_compat_to_legacy_kernel(self):
        self.exercise(PACKS, boot_case="legacy kernel", supports_compat=False,
                      CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1",
                      MODPROBE_ARGS="runtime_engines=1 pci_target=* uvm_sysfs_compat=0")

    def test_paired_load_checks_module_parameter_support(self):
        for supports_compat in (True, False):
            with self.subTest(supports_compat=supports_compat):
                _, _, loaded, _, _ = self.exercise(
                    PACKS, boot_case="paired compat", supports_compat=supports_compat,
                    CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1",
                )
                self.assertEqual("uvm_sysfs_compat=1" in loaded, supports_compat)

    def test_uvm_sysfs_compat_install_options(self):
        cases = (
            ("standalone defaults", None, None, {}, ["uvm_sysfs_compat=1"]),
            ("side by side", "0", "0", {}, []),
            ("without node binding", "0", "1", {}, []),
            ("without modprobe configuration", "1", "0", {}, []),
            ("keep stock loaded", "1", "1", {"UNLOAD_STOCK": "0"}, []),
            ("explicit override", "1", "1", {"MODPROBE_ARGS": "runtime_engines=1 uvm_sysfs_compat=0"},
             ["uvm_sysfs_compat=0"]),
        )
        for name, bind_nodes, configure_modprobe, settings, expected in cases:
            with self.subTest(name=name):
                _, _, loaded, config, _ = self.exercise(
                    PACKS, BIND_DEV_NODES=bind_nodes, CONFIGURE_MODPROBE=configure_modprobe, **settings,
                )
                self.assertEqual([arg for arg in loaded if arg.startswith("uvm_sysfs_compat=")], expected)
                if configure_modprobe == "0":
                    self.assertIsNone(config)
                else:
                    self.assertIsNotNone(config)
                    directives = [line.split() for line in config.splitlines()]
                    saved = [words[2:] for words in directives if words[:2] == ["options", "nvidia_rs"]]
                    self.assertEqual(saved, [["runtime_engines=1"]] if name == "explicit override" else [])
                    command, = (line for line in config.splitlines() if line.startswith("install nvidia_rs "))
                    self.assertEqual([arg for arg in shlex.split(command) if arg.startswith("uvm_sysfs_compat=")],
                                     expected)

    def test_rerun_imports_unmarked_managed_options_and_honors_new_overrides(self):
        managed = (
            "# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)\n"
            "options nvidia_rs pci_target=0000:01:00.0\n"
        )
        site = "options nvidia_rs unpriv_profiling=0\n"
        for new_options, target in (("", "0000:01:00.0"), ("pci-target=0000:02:00.0", "0000:02:00.0")):
            with self.subTest(new_options=new_options):
                _, _, args, config, _ = self.exercise(
                    PACKS, CONFIGURE_MODPROBE="1", managed_config=managed,
                    saved_options=site, MODPROBE_ARGS=new_options,
                )
                targets = [arg for arg in args if arg.startswith(("pci_target=", "pci-target="))]
                self.assertEqual([arg.split("=")[1] for arg in targets], [target])
                self.assertIn("unpriv_profiling=0", args)
                self.assertIn("# Explicit installer options\noptions nvidia_rs " + targets[0], config)
                self.assertNotIn("unpriv_profiling", config)

    def test_rerun_preserves_forced_compat_and_keeps_site_options_out_of_generated_config(self):
        site = "options nvidia_rs uvm_sysfs_compat=1 unpriv_profiling=1\n"
        _, _, _, config, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", saved_options=site,
            MODPROBE_ARGS="uvm_sysfs_compat=0 pci_target=0000:01:00.0",
        )
        _, _, args, rewritten, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", managed_config=config,
            saved_options=site.replace("unpriv_profiling=1", "unpriv_profiling=0"),
        )
        self.assertIn("force uvm_sysfs_compat=0", rewritten)
        self.assertIn("options nvidia_rs pci_target=0000:01:00.0", rewritten)
        self.assertNotIn("unpriv_profiling", rewritten)
        self.assertIn("unpriv_profiling=0", args)
        self.assertIn("uvm_sysfs_compat=0", args)
        self.assertIn("pci_target=0000:01:00.0", args)

    def test_rerun_site_compat_overrides_saved_default_without_persisting_the_site_value(self):
        _, _, _, config, _ = self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1")
        _, _, args, rewritten, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1", managed_config=config,
            saved_options="options nvidia_rs uvm-sysfs-compat=0\n",
        )
        self.assertIn("default uvm_sysfs_compat=1", rewritten)
        self.assertNotIn("uvm_sysfs_compat=0", rewritten)
        self.assertNotIn("uvm-sysfs-compat=0", rewritten)
        self.assertIn("uvm_sysfs_compat=0", args)

    def test_multiline_modprobe_args_reach_immediate_load_and_managed_config(self):
        expected = ["runtime_engines=1", "pci_target=0000:01:00.0"]
        for configure_modprobe in ("0", "1"):
            with self.subTest(configure_modprobe=configure_modprobe):
                _, _, loaded, config, _ = self.exercise(
                    PACKS, CONFIGURE_MODPROBE=configure_modprobe, MODPROBE_ARGS="\n".join(expected),
                )
                self.assertEqual(loaded, expected)
                if configure_modprobe == "1":
                    self.assertIn(f"options nvidia_rs {' '.join(expected)}\n", config)

    def test_managed_activation_preserves_tab_separated_dyndbg_through_real_kmod(self):
        depmod = shutil.which("depmod")
        if not depmod:
            self.skipTest("requires installed depmod")
        _, _, _, config, _ = self.exercise(PACKS, CONFIGURE_MODPROBE="1")
        tab_value = "module\tnvidia_rs\t+p"
        _, _, loaded, _, _ = self.exercise(
            PACKS, CONFIGURE_MODPROBE="0", managed_config=config,
            MODPROBE_ARGS=f'dyndbg="{tab_value}" runtime_engines=1',
        )
        self.assertIn(f'dyndbg="{tab_value}"', loaded)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = "9.9.9-fixture"
            modules = tmp_path / "lib/modules" / release
            modules.mkdir(parents=True)
            (tmp_path / "usr/lib").mkdir(parents=True)
            (tmp_path / "usr/lib/modules").symlink_to("../../lib/modules", target_is_directory=True)
            (tmp_path / "sys/module").mkdir(parents=True)
            for name in ("modules.order", "modules.builtin", "modules.builtin.modinfo"):
                (modules / name).touch()
            core, _ = self.module_with_build_id(tmp_path, "nvidia_rs")
            shutil.move(core, modules / core.name)
            subprocess.run([depmod, "-b", str(tmp_path), release], check=True)
            probe_dir = tmp_path / "probe dir"
            probe_dir.mkdir()
            conf = probe_dir / "nvdriver.conf"
            probe = probe_dir / "probe.sh"
            out = probe_dir / "args.txt"
            probe.write_text('#!/bin/sh\nfor a do printf "%s\\n" "$a"; done > "/work/probe dir/args.txt"\n')
            probe.chmod(0o755)
            install_line = next(line for line in config.splitlines() if line.startswith("install nvidia_rs "))
            rewritten = install_line.replace(
                'helper=$dir/load_nvdriver_module.sh;',
                "helper='/work/probe dir/probe.sh';",
            )
            conf.write_text(rewritten + "\n")
            res = subprocess.run(
                [*self.sandbox, "--dev", "/dev", "--proc", "/proc",
                 "--bind", str(tmp_path / "sys"), "/sys",
                 "--bind", str(tmp_path), "/work",
                 "--ro-bind", self.modprobe, "/work/host-tools/modprobe",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin:/usr/sbin:/sbin",
                 "/work/host-tools/modprobe", "-d", "/work", "-S", release,
                 "-C", "/work/probe dir/nvdriver.conf", "nvidia_rs",
                 f'dyndbg="{tab_value}"', "runtime_engines=1", "activation_id=test-tab"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn(f"dyndbg={tab_value}", out.read_text().splitlines())

    def test_whitespace_free_path_skips_unwritable_candidate_and_propagates_caller_error(self):
        with tempfile.TemporaryDirectory(prefix="nvdriver space ") as tmp:
            target = Path(tmp) / "target"
            target.mkdir()
            orig_td = tempfile.TemporaryDirectory
            attempts = []

            def fake_td(*args, dir=None, **kwargs):
                attempts.append(dir)
                if len(attempts) == 1:
                    raise PermissionError("not writable")
                return orig_td(*args, dir=dir, **kwargs)

            with mock.patch.object(tempfile, "TemporaryDirectory", side_effect=fake_td):
                with whitespace_free_path(target) as link:
                    self.assertFalse(any(ch.isspace() for ch in str(link)))
                    self.assertEqual(link.resolve(), target.resolve())
                self.assertGreaterEqual(len(attempts), 2)

                with self.assertRaises(RuntimeError):
                    with whitespace_free_path(target):
                        raise RuntimeError("caller failure")

    def test_autoload_is_opt_in(self):
        # Boot autoload and the stock blacklist go together: leaving them on by default
        # boots a driver that has no framebuffer yet with nothing behind it.
        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1")
        self.assertIsNotNone(config)
        self.assertNotIn("blacklist", config)
        self.assertNotIn("install nvidia ", config)
        self.assertNotIn("/bin/false", config)
        self.assertNotIn("alias char-major-195-*", config)
        self.assertIn("install nvidia_rs ", config)
        self.assertIn("install nvidia_rs_dma_retention ", config)
        self.assertIsNone(autoload)
        # Trial mode does not autoload nvidia_rs, so the boot-time binder would wait
        # for a control node nobody creates and fail; it must stay disabled.
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        _, _, _, config, autoload = self.exercise(
            PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="1", AUTOLOAD="1")
        self.assertIn("blacklist nvidia\n", config)
        self.assertIn("install nvidia /bin/false\n", config)
        self.assertEqual(autoload.splitlines()[0], "nvidia_rs")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))

        # A rerun with BIND_DEV_NODES=0 installs nothing, but must still disable the unit
        # an earlier opt-in run enabled: at boot it would wait 60 s for a control node
        # that nothing creates and then delay the services ordered after it.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # A host that manages module loading itself (CONFIGURE_MODPROBE=0) keeps the
        # binder: nvidia_rs still loads at boot, and only the unit creates the
        # /dev/nvidia* nodes its workloads open.
        self.exercise(PACKS, CONFIGURE_MODPROBE="0", BIND_DEV_NODES="1")
        self.assertIn("enable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertFalse(self.last_policy_lock_left)

        # Converting a takeover to trial removes the autoload entry before it drops the
        # blacklist: an interrupted conversion then boots with stock still blocked and
        # nothing loading nvidia_rs, which keeps the console. The reverse order would
        # leave nvidia_rs_drm (fbdev=0) able to claim the display ahead of the stock
        # driver that trial mode is supposed to bring back.
        self.exercise(PACKS, CONFIGURE_MODPROBE="1", BIND_DEV_NODES="0", stale_autoload=True)
        self.assertNotIn("modules-load.d/nvdriver.conf", self.last_etc)
        self.assertNotIn("blacklist", self.last_etc["modprobe.d/nvdriver.conf"])
        self.assertLess(self.last_order.index("rm /etc/modules-load.d/nvdriver.conf"),
                        self.last_order.index("write-modprobe"))

        # An all-off rerun writes no configuration file, but the binder reconcile still
        # touches systemd state, so it has to take the same lock an opt-in install does:
        # otherwise its disable can land right after that install enabled the unit.
        self.exercise(PACKS, unit_present=True)
        self.assertIn("disable nvdriver-devnodes.service", " ".join(self.last_systemctl))
        self.assertIn("mkdir /work/policy.lock", self.last_order)
        self.assertFalse(self.last_policy_lock_left)

    def test_require_binutils_preserves_symlink_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "lld"
            target.write_text("#!/bin/sh\n")
            ld_link = root / "ld"
            ld_link.symlink_to(target)
            as_bin = root / "as"
            as_bin.write_text("#!/bin/sh\n")
            objcopy_bin = root / "objcopy"
            objcopy_bin.write_text("#!/bin/sh\n")
            mapping = {"as": str(as_bin), "ld": str(ld_link), "objcopy": str(objcopy_bin)}
            with mock.patch("shutil.which", side_effect=lambda name: mapping.get(name)):
                tools = self.require_binutils()
            self.assertEqual(Path(tools["ld"]).name, "ld")
            self.assertEqual(tools["ld"], os.path.abspath(str(ld_link)))


if __name__ == "__main__":
    unittest.main()
