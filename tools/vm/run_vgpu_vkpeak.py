#!/usr/bin/env python3
"""Disposable QEMU/KVM Linux VM test harness for SR-IOV/vGPU + stock nvidia + vulkaninfo + vkpeak.

Boots the host kernel with a minimal busybox initramfs and read-only virtio-9p-pci
shares of host /usr (providing stock nvidia.ko, firmware, nvidia-smi, vulkaninfo,
and glibc/Vulkan libraries) plus a cached vkpeak binary.

Uses `-cpu host,kvm=off` so `bIsHVMGuest == FALSE` in nvidia-open 620.73.04's
`rm_is_vgpu_supported_device()` and `/lib/firmware/nvidia/<ver>/` remains accessible
over 9p via `/lib -> /usr/lib`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED_VKPEAK_DIR = Path("/home/braulio/Projects/nvdriver/target/vkpeak")
DEFAULT_VKPEAK_DIR = SHARED_VKPEAK_DIR if SHARED_VKPEAK_DIR.parent.exists() else (ROOT / "target/vkpeak")
OUT_BASE = ROOT / "target/vm-vgpu"

VKPEAK_PINNED_URL = "https://github.com/nihui/vkpeak/releases/download/20260527/vkpeak-20260527-linux.zip"
VKPEAK_LATEST_API = "https://api.github.com/repos/nihui/vkpeak/releases/latest"


def sh(cmd: list[str] | str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        text=True,
        capture_output=True,
        check=check,
        timeout=timeout,
    )


def resolve_latest_vkpeak_url() -> str:
    req = urllib.request.Request(
        VKPEAK_LATEST_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "nvdriver-vgpu-vkpeak"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for asset in data.get("assets", []):
        name = asset.get("name", "")
        if name.endswith("-linux.zip") and "vkpeak" in name:
            url = asset.get("browser_download_url")
            if url:
                return url
    raise RuntimeError("Could not find *-linux.zip asset in nihui/vkpeak latest release")


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "nvdriver-vgpu-vkpeak"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)


def ensure_vkpeak(vkpeak_dir: Path, force_fetch: bool = False) -> Path:
    vkpeak_bin = vkpeak_dir / "vkpeak"
    if vkpeak_bin.is_file() and not force_fetch:
        vkpeak_bin.chmod(0o755)
        return vkpeak_bin

    vkpeak_dir.mkdir(parents=True, exist_ok=True)
    zip_path = vkpeak_dir / "vkpeak-linux.zip"

    urls = [VKPEAK_PINNED_URL]
    last_err: Exception | None = None
    downloaded = False
    for attempt in range(2):
        if attempt == 1:
            try:
                latest_url = resolve_latest_vkpeak_url()
                if latest_url not in urls:
                    urls.append(latest_url)
                else:
                    break
            except Exception as exc:
                last_err = exc
                break
        url = urls[attempt]
        try:
            print(f"Downloading vkpeak from {url} -> {zip_path}", file=sys.stderr)
            download_file(url, zip_path)
            downloaded = True
            break
        except Exception as exc:
            last_err = exc

    if not downloaded:
        raise RuntimeError(f"Failed to download vkpeak: {last_err}")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(vkpeak_dir)
        candidates = [
            vkpeak_dir / name
            for name in zf.namelist()
            if name.endswith("/vkpeak") or name == "vkpeak"
        ]
    if not candidates or not candidates[0].is_file():
        raise FileNotFoundError(f"vkpeak binary not found inside {zip_path}")

    if candidates[0].resolve() != vkpeak_bin.resolve():
        shutil.copy2(candidates[0], vkpeak_bin)
    vkpeak_bin.chmod(0o755)
    return vkpeak_bin


def find_kernel(kver: str, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Kernel image not found: {p}")
        return p

    candidates: list[Path] = [
        Path(f"/usr/lib/modules/{kver}/vmlinuz"),
        Path(f"/boot/vmlinuz-{kver}"),
    ]
    parts = kver.split("-")
    if len(parts) >= 3:
        flavor = "-".join(parts[2:])
        candidates.append(Path(f"/boot/vmlinuz-linux-{flavor}"))
    candidates.append(Path("/boot/vmlinuz-linux"))

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate vmlinuz for kernel {kver}; pass --kernel explicitly")


def collect_9p_kmods(kver: str, kmods_dir: Path) -> list[str]:
    """Resolve 9p & virtio-9p modules from modules.dep in load order, decompressing if needed."""
    kbase = Path(f"/lib/modules/{kver}")
    dep_file = kbase / "modules.dep"
    if not dep_file.is_file():
        raise FileNotFoundError(f"Missing modules.dep: {dep_file}")

    deps_map: dict[str, list[str]] = {}
    by_stem: dict[str, str] = {}
    for line in dep_file.read_text().splitlines():
        if ":" not in line:
            continue
        mod_rel, raw_deps = line.split(":", 1)
        mod_rel = mod_rel.strip()
        dep_list = [d.strip() for d in raw_deps.split() if d.strip()]
        deps_map[mod_rel] = dep_list
        stem = Path(mod_rel).name.split(".", 1)[0]
        by_stem[stem] = mod_rel

    builtin_stems: set[str] = set()
    builtin_file = kbase / "modules.builtin"
    if builtin_file.is_file():
        for line in builtin_file.read_text().splitlines():
            line = line.strip()
            if line:
                builtin_stems.add(Path(line).name.split(".", 1)[0])

    wanted = ["9pnet_virtio", "9p"]
    ordered: list[str] = []
    visited: set[str] = set()

    def visit(mod_rel: str) -> None:
        if mod_rel in visited:
            return
        visited.add(mod_rel)
        for dep in deps_map.get(mod_rel, []):
            visit(dep)
        ordered.append(mod_rel)

    for stem in wanted:
        if stem in by_stem:
            visit(by_stem[stem])
        elif stem in builtin_stems:
            continue
        else:
            raise FileNotFoundError(f"Required 9p module '{stem}' not found in {dep_file} or modules.builtin")

    if "fscache" in by_stem and by_stem["fscache"] not in visited:
        # Insert fscache before 9p/netfs only if it's a module on this kernel
        pass

    copied_names: list[str] = []
    for rel in ordered:
        src = kbase / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing kernel module: {src}")
        name = src.name
        if name.endswith(".ko.zst"):
            out_name = name[:-4]
            out_path = kmods_dir / out_name
            with out_path.open("wb") as out_f:
                subprocess.run(["zstd", "-d", "-c", str(src)], stdout=out_f, check=True)
        elif name.endswith(".ko.xz"):
            out_name = name[:-3]
            out_path = kmods_dir / out_name
            with out_path.open("wb") as out_f:
                subprocess.run(["xz", "-d", "-c", str(src)], stdout=out_f, check=True)
        elif name.endswith(".ko.gz"):
            out_name = name[:-3]
            out_path = kmods_dir / out_name
            with out_path.open("wb") as out_f:
                subprocess.run(["gzip", "-d", "-c", str(src)], stdout=out_f, check=True)
        else:
            out_name = name
            shutil.copy2(src, kmods_dir / out_name)
        copied_names.append(out_name)

    return copied_names


def ensure_vfio_bound(bdf: str, allow_bind: bool) -> int:
    iommu_dir = Path(f"/sys/bus/pci/devices/{bdf}/iommu_group/devices")
    if not iommu_dir.exists():
        raise RuntimeError(f"{bdf} has no IOMMU group (is intel_iommu=on/amd_iommu=on active?)")
    group_num = int(Path(f"/sys/bus/pci/devices/{bdf}/iommu_group").resolve().name)

    drv_link = Path(f"/sys/bus/pci/devices/{bdf}/driver")
    current_drv = drv_link.resolve().name if drv_link.exists() else None
    if current_drv == "vfio-pci":
        return group_num

    if not allow_bind:
        raise RuntimeError(
            f"PCI device {bdf} is currently bound to {current_drv!r}, not 'vfio-pci'. "
            "Bind it to vfio-pci first or pass --bind-vfio."
        )

    if current_drv is not None:
        sh(f"echo {shlex.quote(bdf)} | sudo -n tee /sys/bus/pci/drivers/{shlex.quote(current_drv)}/unbind >/dev/null")
    sh(f"echo vfio-pci | sudo -n tee /sys/bus/pci/devices/{shlex.quote(bdf)}/driver_override >/dev/null")
    sh(f"echo {shlex.quote(bdf)} | sudo -n tee /sys/bus/pci/drivers/vfio-pci/bind >/dev/null")
    return group_num


def build_init_script(
    kmods: list[str],
    mode: str,
    nv_modparams: list[str],
    extra_modules: list[str],
    vkpeak_args: str,
    vkpeak_timeout: int,
) -> str:
    kmod_lines = "\n".join(f"/bin/busybox insmod /kmods/{m}" for m in kmods)

    common_header = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /tmp /var/tmp /run
mount -t devpts devpts /dev/pts
mount -t tmpfs -o mode=1777 tmpfs /dev/shm
mount -t tmpfs tmpfs /tmp
mount -t tmpfs tmpfs /var/tmp

echo "VGPU_VKPEAK_BOOT_OK"
{kmod_lines}

mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hostusr /usr
mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 vkpeak /mnt/vkpeak

export PATH="/usr/bin:/usr/sbin:/bin:/mnt/vkpeak"
export LD_LIBRARY_PATH="/usr/lib:/usr/lib64"
export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"
export VK_DRIVER_FILES="/usr/share/vulkan/icd.d/nvidia_icd.json"
export HOME="/tmp"

echo "=== SECTION:ENV ==="
uname -a
if dmesg | grep -qi "Hypervisor detected: KVM"; then
    echo "KVM_CPUID_VISIBLE=1"
else
    echo "KVM_CPUID_VISIBLE=0"
fi
"""

    if mode == "no-gpu":
        body = """
FAIL=0

echo "=== SECTION:MODINFO ==="
if /usr/bin/modinfo nvidia; then
    NV_VER=$(/usr/bin/modinfo -F version nvidia)
    echo "MODINFO_NVIDIA_VERSION=$NV_VER"
else
    echo "MODINFO_NVIDIA_FAIL"
    FAIL=1
fi

echo "=== SECTION:FIRMWARE ==="
if [ -n "$NV_VER" ] && [ -d "/lib/firmware/nvidia/$NV_VER" ]; then
    ls -la --color=never "/lib/firmware/nvidia/$NV_VER" 2>/dev/null || ls -la "/lib/firmware/nvidia/$NV_VER"
else
    echo "FIRMWARE_DIR_MISSING /lib/firmware/nvidia/$NV_VER"
    FAIL=1
fi

echo "=== SECTION:WHICH ==="
NVIDIA_SMI_BIN=$(command -v nvidia-smi || true)
VULKANINFO_BIN=$(command -v vulkaninfo || true)
VKPEAK_BIN=$(command -v vkpeak || true)
echo "NVIDIA_SMI_BIN=$NVIDIA_SMI_BIN"
echo "VULKANINFO_BIN=$VULKANINFO_BIN"
echo "VKPEAK_BIN=$VKPEAK_BIN"
[ -n "$NVIDIA_SMI_BIN" ] || FAIL=1
[ -n "$VULKANINFO_BIN" ] || FAIL=1
[ -x "$VKPEAK_BIN" ] || FAIL=1

echo "=== SECTION:NVIDIA_SMI_HELP ==="
if /usr/bin/nvidia-smi -h > /tmp/smi_help.txt 2>&1; then
    head -n 8 /tmp/smi_help.txt
    echo "NVIDIA_SMI_HELP_OK=1"
else
    cat /tmp/smi_help.txt
    echo "NVIDIA_SMI_HELP_OK=0"
    FAIL=1
fi

echo "=== SECTION:VULKANINFO_HELP ==="
/usr/bin/vulkaninfo --help > /tmp/vkinfo_help.txt 2>&1 || true
head -n 8 /tmp/vkinfo_help.txt
if grep -q "USAGE:" /tmp/vkinfo_help.txt; then
    echo "VULKANINFO_HELP_OK=1"
else
    cat /tmp/vkinfo_help.txt
    echo "VULKANINFO_HELP_OK=0"
    FAIL=1
fi

echo "=== SECTION:VKPEAK_CHECK ==="
# vkpeak prints usage and exits non-zero when argc > 3 without initializing Vulkan
/mnt/vkpeak/vkpeak --help 0 0 > /tmp/vkpeak_usage.txt 2>&1 || true
cat /tmp/vkpeak_usage.txt
if grep -q "Usage:" /tmp/vkpeak_usage.txt && grep -q "fp32-scalar" /tmp/vkpeak_usage.txt; then
    echo "VKPEAK_USAGE_OK=1"
else
    echo "VKPEAK_USAGE_OK=0"
    FAIL=1
fi

# Also verify vkpeak dynamically links libvulkan + nvidia_icd.json cleanly with no GPU
/mnt/vkpeak/vkpeak > /tmp/vkpeak_nogpu.txt 2>&1
VK_NOGPU_RC=$?
cat /tmp/vkpeak_nogpu.txt
if grep -qi "no vulkan device" /tmp/vkpeak_nogpu.txt; then
    echo "VKPEAK_VULKAN_LINK_OK=1 rc=$VK_NOGPU_RC"
else
    echo "VKPEAK_VULKAN_LINK_OK=0 rc=$VK_NOGPU_RC"
    FAIL=1
fi

if [ "$FAIL" -eq 0 ]; then
    echo "VGPU_VKPEAK_NO_GPU_PASS"
else
    echo "VGPU_VKPEAK_NO_GPU_FAIL"
fi
"""
    else:
        modparam_str = " ".join(shlex.quote(p) for p in nv_modparams)
        extra_load_lines = []
        for mod in extra_modules:
            extra_load_lines.append(
                f'if /usr/bin/modprobe {mod}; then echo "MODPROBE_{mod.upper()}_RC=0"; '
                f'else echo "MODPROBE_{mod.upper()}_RC=$?"; fi'
            )
        extra_load_block = "\n".join(extra_load_lines)
        unload_lines = """for m in nvidia_drm nvidia_modeset nvidia_uvm; do
    if [ -d "/sys/module/$m" ]; then
        if /usr/bin/rmmod "$m" 2>&1; then
            echo "RMMOD_${m}_RC=0"
        else
            echo "RMMOD_${m}_RC=$?"
        fi
    fi
done
if /usr/bin/rmmod nvidia 2>&1; then
    echo "RMMOD_NVIDIA_RC=0"
else
    echo "RMMOD_NVIDIA_RC=$?"
fi"""
        vk_args = vkpeak_args.strip()
        vk_invoke = f"/mnt/vkpeak/vkpeak {vk_args}" if vk_args else "/mnt/vkpeak/vkpeak"

        body = f"""
echo "=== SECTION:LSPCI ==="
/usr/bin/lspci -nn

GPU_COUNT=0
for p in /sys/bus/pci/devices/*; do
    v=$(cat "$p/vendor" 2>/dev/null || true)
    d=$(cat "$p/device" 2>/dev/null || true)
    c=$(cat "$p/class" 2>/dev/null || true)
    if [ "$v" = "0x10de" ]; then
        bdf=$(basename "$p")
        echo "FOUND_NVIDIA_PCI=$bdf vendor=$v device=$d class=$c"
        GPU_COUNT=$((GPU_COUNT + 1))
    fi
done
echo "NVIDIA_PCI_COUNT=$GPU_COUNT"

/usr/bin/dmesg -c >/dev/null 2>&1 || true

echo "=== SECTION:MODPROBE ==="
/usr/bin/modprobe nvidia {modparam_str} 2>&1
MODPROBE_NV_RC=$?
echo "MODPROBE_NVIDIA_RC=$MODPROBE_NV_RC"
{extra_load_block}

echo "=== SECTION:DMESG_LOAD ==="
/usr/bin/dmesg -c

echo "=== SECTION:DEVNODES ==="
sleep 0.2 2>/dev/null || true
if command -v mdev >/dev/null 2>&1; then
    mdev -s 2>/dev/null || true
fi
[ -e /dev/nvidiactl ] || mknod -m 666 /dev/nvidiactl c 195 255 2>/dev/null || true
i=0
LIMIT=$GPU_COUNT
[ "$LIMIT" -gt 0 ] || LIMIT=1
while [ "$i" -lt "$LIMIT" ]; do
    [ -e "/dev/nvidia$i" ] || mknod -m 666 "/dev/nvidia$i" c 195 "$i" 2>/dev/null || true
    i=$((i + 1))
done
if grep -q "nvidia-modeset" /proc/devices 2>/dev/null || [ -d /sys/module/nvidia_modeset ]; then
    [ -e /dev/nvidia-modeset ] || mknod -m 666 /dev/nvidia-modeset c 195 254 2>/dev/null || true
fi
UVM_MAJ=$(awk '$2=="nvidia-uvm"{{print $1}}' /proc/devices 2>/dev/null || true)
if [ -n "$UVM_MAJ" ]; then
    [ -e /dev/nvidia-uvm ] || mknod -m 666 /dev/nvidia-uvm c "$UVM_MAJ" 0 2>/dev/null || true
    [ -e /dev/nvidia-uvm-tools ] || mknod -m 666 /dev/nvidia-uvm-tools c "$UVM_MAJ" 1 2>/dev/null || true
fi
chmod 666 /dev/nvidia* 2>/dev/null || true
ls -la /dev/nvidia* 2>&1 || true

echo "=== SECTION:NVIDIA_SMI ==="
/usr/bin/timeout 15 /usr/bin/nvidia-smi 2>&1
NVIDIA_SMI_RC=$?
echo "NVIDIA_SMI_RC=$NVIDIA_SMI_RC"

echo "=== SECTION:VULKANINFO ==="
/usr/bin/timeout 15 /usr/bin/vulkaninfo --summary 2>&1
VULKANINFO_RC=$?
echo "VULKANINFO_RC=$VULKANINFO_RC"

echo "=== SECTION:VKPEAK ==="
/usr/bin/timeout {vkpeak_timeout} {vk_invoke} 2>&1
VKPEAK_RC=$?
echo "VKPEAK_RC=$VKPEAK_RC"

echo "=== SECTION:UNLOAD ==="
{unload_lines}

echo "=== SECTION:DMESG_UNLOAD ==="
/usr/bin/dmesg -c

echo "VGPU_VKPEAK_GPU_DONE modprobe_rc=$MODPROBE_NV_RC nvidia_smi_rc=$NVIDIA_SMI_RC vulkaninfo_rc=$VULKANINFO_RC vkpeak_rc=$VKPEAK_RC"
"""

    return common_header + body + "\n/bin/sync\n/bin/poweroff -f\n"


def build_initramfs(
    out_dir: Path,
    kver: str,
    init_script: str,
) -> Path:
    fs = out_dir / "root"
    if fs.exists():
        shutil.rmtree(fs)

    for d in (
        "bin",
        "dev",
        "etc",
        "etc/vulkan",
        "etc/vulkan/icd.d",
        "etc/modprobe.d",
        "proc",
        "sys",
        "tmp",
        "usr",
        "mnt",
        "mnt/vkpeak",
        "run",
        "var",
        "var/tmp",
        "kmods",
    ):
        (fs / d).mkdir(parents=True, exist_ok=True)

    for link_name, target in (("lib", "usr/lib"), ("lib64", "usr/lib"), ("sbin", "usr/bin")):
        (fs / link_name).symlink_to(target)

    shutil.copy2("/usr/bin/busybox", fs / "bin/busybox")
    (fs / "bin/busybox").chmod(0o755)

    ld_cache = Path("/etc/ld.so.cache")
    if ld_cache.is_file():
        shutil.copy2(ld_cache, fs / "etc/ld.so.cache")

    nv_icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    if nv_icd.is_file():
        shutil.copy2(nv_icd, fs / "etc/vulkan/icd.d/nvidia_icd.json")

    (fs / "etc/modprobe.d/nvidia-utils.conf").write_text(
        "blacklist nouveau\n"
        "blacklist nova_core\n"
        "blacklist nova_drm\n"
        "options nvidia NVreg_TemporaryFilePath=/var/tmp\n"
    )
    (fs / "etc/passwd").write_text("root:x:0:0:root:/tmp:/bin/sh\n")
    (fs / "etc/group").write_text("root:x:0:\n")
    (fs / "etc/nsswitch.conf").write_text("passwd: files\ngroup: files\nhosts: files\n")

    collect_9p_kmods(kver, fs / "kmods")

    init_path = fs / "init"
    init_path.write_text(init_script)
    init_path.chmod(0o755)

    initramfs_path = out_dir / "initramfs.cpio.gz"
    sh(
        f"cd {shlex.quote(str(fs))} && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > {shlex.quote(str(initramfs_path))}"
    )
    return initramfs_path


def extract_sections(serial_log: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in serial_log.splitlines():
        m = re.match(r"^=== SECTION:([A-Z0-9_]+) ===$", line.strip())
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
        elif current is not None:
            if line.strip().startswith("reboot: Power down") or line.strip().startswith("ACPI: "):
                current = None
                continue
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def parse_kv_int(text: str, key: str) -> int | None:
    m = re.search(rf"\b{re.escape(key)}=(-?\d+)\b", text)
    return int(m.group(1)) if m else None


def parse_kv_str(text: str, key: str) -> str | None:
    m = re.search(rf"^{re.escape(key)}=(.*)$", text, flags=re.MULTILINE)
    return m.group(1).strip() if m else None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run a disposable QEMU/KVM VM to validate SR-IOV/vGPU VF with stock nvidia + vulkaninfo + vkpeak"
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--no-gpu",
        action="store_true",
        help="Boot without VFIO GPU passthrough; verify 9p mount, modinfo nvidia, nvidia-smi, vulkaninfo, and vkpeak",
    )
    mode_grp.add_argument(
        "--vfio-bdf",
        help="Host PCI BDF to pass through via vfio-pci (e.g. 0000:07:00.4)",
    )

    ap.add_argument("--fetch-vkpeak", action="store_true", help="Download/refresh vkpeak into --vkpeak-dir")
    ap.add_argument(
        "--vkpeak-dir",
        type=Path,
        default=DEFAULT_VKPEAK_DIR,
        help=f"Local vkpeak cache directory (default: {DEFAULT_VKPEAK_DIR})",
    )
    ap.add_argument("--romfile", help="Optional VBIOS ROM path for vfio-pci (,romfile=...)")
    ap.add_argument("--x-vga", action="store_true", help="Pass ,x-vga=on to vfio-pci")
    ap.add_argument(
        "--extra-qemu-arg",
        action="append",
        default=[],
        help="Additional QEMU argument (repeatable, e.g. --extra-qemu-arg=-d --extra-qemu-arg=guest_errors)",
    )
    ap.add_argument(
        "--nv-modparam",
        action="append",
        default=[],
        help="Module parameter for nvidia.ko (repeatable, e.g. --nv-modparam NVreg_EnableGpuFirmware=1)",
    )
    ap.add_argument("--with-uvm", action="store_true", help="Also load nvidia_uvm in GPU mode")
    ap.add_argument("--with-modeset", action="store_true", help="Also load nvidia_modeset in GPU mode")
    ap.add_argument("--with-drm", action="store_true", help="Also load nvidia_drm (implies --with-modeset) in GPU mode")
    ap.add_argument("--with-all-modules", action="store_true", help="Load nvidia_uvm, nvidia_modeset, and nvidia_drm")
    ap.add_argument("--bind-vfio", action="store_true", help="Bind --vfio-bdf to vfio-pci if not already bound")
    ap.add_argument("--sudo", action="store_true", help="Run qemu-system-x86_64 via sudo -n")
    ap.add_argument("--kernel", help="Guest vmlinuz path (default: auto-detect matching uname -r)")
    ap.add_argument("--smp", type=int, default=4, help="Guest vCPU count (default: 4)")
    ap.add_argument("--mem", default="4G", help="Guest memory size (default: 4G)")
    ap.add_argument("--timeout", type=int, default=120, help="Overall QEMU wall-clock timeout in seconds (default: 120)")
    ap.add_argument("--vkpeak-args", default="", help="Arguments passed to vkpeak in GPU mode")
    ap.add_argument("--vkpeak-timeout", type=int, default=60, help="Guest timeout for vkpeak in seconds (default: 60)")
    ap.add_argument("--log-out", type=Path, help="Optional path for raw serial log")
    ap.add_argument("--json-out", type=Path, help="Optional path for structured JSON report")
    args = ap.parse_args()

    if not args.no_gpu and not args.vfio_bdf and not args.fetch_vkpeak:
        ap.error("Specify --no-gpu, --vfio-bdf <bdf>, or --fetch-vkpeak")

    vkpeak_bin = ensure_vkpeak(args.vkpeak_dir, force_fetch=args.fetch_vkpeak)
    if args.fetch_vkpeak and not args.no_gpu and not args.vfio_bdf:
        print(json.dumps({"vkpeak_bin": str(vkpeak_bin), "fetched": True}, indent=2))
        return 0

    kver = os.uname().release
    kernel_path = find_kernel(kver, args.kernel)

    mode = "no-gpu" if args.no_gpu else "vfio"
    tag = "no-gpu" if args.no_gpu else args.vfio_bdf.replace(":", "_").replace(".", "_")
    out_dir = OUT_BASE / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log_out = args.log_out or (out_dir / "serial.log")
    json_out = args.json_out or (out_dir / "result.json")

    extra_modules: list[str] = []
    if args.with_all_modules:
        extra_modules = ["nvidia_uvm", "nvidia_modeset", "nvidia_drm"]
    else:
        if args.with_uvm:
            extra_modules.append("nvidia_uvm")
        if args.with_modeset or args.with_drm:
            extra_modules.append("nvidia_modeset")
        if args.with_drm:
            extra_modules.append("nvidia_drm")

    # Collect 9p modules list once so init script matches exactly
    probe_kmods_dir = out_dir / "kmods_tmp"
    if probe_kmods_dir.exists():
        shutil.rmtree(probe_kmods_dir)
    probe_kmods_dir.mkdir(parents=True, exist_ok=True)
    kmod_names = collect_9p_kmods(kver, probe_kmods_dir)
    shutil.rmtree(probe_kmods_dir)

    init_script = build_init_script(
        kmods=kmod_names,
        mode=mode,
        nv_modparams=args.nv_modparam,
        extra_modules=extra_modules,
        vkpeak_args=args.vkpeak_args,
        vkpeak_timeout=args.vkpeak_timeout,
    )
    initramfs_path = build_initramfs(out_dir, kver, init_script)

    need_sudo = args.sudo
    if args.vfio_bdf:
        group_num = ensure_vfio_bound(args.vfio_bdf, allow_bind=args.bind_vfio)
        vfio_dev = Path(f"/dev/vfio/{group_num}")
        if not os.access(vfio_dev, os.R_OK | os.W_OK):
            need_sudo = True

    qemu_cmd: list[str] = []
    if need_sudo:
        qemu_cmd += ["sudo", "-n"]

    qemu_cmd += [
        "qemu-system-x86_64",
        "-enable-kvm",
        "-machine",
        "q35,accel=kvm",
        "-cpu",
        "host,kvm=off",
        "-smp",
        str(args.smp),
        "-m",
        str(args.mem),
        "-nographic",
        "-monitor",
        "none",
        "-no-reboot",
        "-nic",
        "none",
    ]

    append_opts = "console=ttyS0 rdinit=/init panic=-1 nokaslr"

    if args.vfio_bdf:
        vfio_opt = f"vfio-pci,host={args.vfio_bdf},bus=rp0"
        if args.romfile:
            vfio_opt += f",romfile={args.romfile}"
        if args.x_vga:
            vfio_opt += ",x-vga=on"
        qemu_cmd += [
            "-global",
            "q35-pcihost.pci-hole64-size=64G",
            "-device",
            "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device",
            vfio_opt,
        ]
        append_opts += " pci=realloc"

    qemu_cmd += [
        "-virtfs",
        "local,path=/usr,mount_tag=hostusr,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={args.vkpeak_dir.resolve()},mount_tag=vkpeak,security_model=none,readonly=on",
        "-kernel",
        str(kernel_path),
        "-initrd",
        str(initramfs_path),
        "-append",
        append_opts,
    ]

    if args.extra_qemu_arg:
        qemu_cmd += args.extra_qemu_arg

    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(qemu_cmd, capture_output=True, text=True, timeout=args.timeout)
        serial = proc.stdout + proc.stderr
        qemu_rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        serial = stdout + stderr
        qemu_rc = None
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)

    log_out.parent.mkdir(parents=True, exist_ok=True)
    log_out.write_text(serial)

    sections = extract_sections(serial)
    boot_ok = "VGPU_VKPEAK_BOOT_OK" in serial
    kvm_visible = parse_kv_int(serial, "KVM_CPUID_VISIBLE")

    report: dict[str, object] = {
        "mode": mode,
        "vfio_bdf": args.vfio_bdf,
        "kernel": str(kernel_path),
        "vkpeak_bin": str(vkpeak_bin),
        "elapsed_ms": elapsed_ms,
        "timed_out": timed_out,
        "qemu_rc": qemu_rc,
        "boot_ok": boot_ok,
        "kvm_hidden": (kvm_visible == 0) if kvm_visible is not None else None,
        "log": str(log_out),
    }

    if mode == "no-gpu":
        nv_ver = parse_kv_str(serial, "MODINFO_NVIDIA_VERSION")
        smi_ok = parse_kv_int(serial, "NVIDIA_SMI_HELP_OK") == 1
        vkinfo_ok = parse_kv_int(serial, "VULKANINFO_HELP_OK") == 1
        vkpeak_usage_ok = parse_kv_int(serial, "VKPEAK_USAGE_OK") == 1
        vkpeak_link_ok = parse_kv_int(serial, "VKPEAK_VULKAN_LINK_OK") == 1
        guest_pass = "VGPU_VKPEAK_NO_GPU_PASS" in serial

        passed = (
            not timed_out
            and qemu_rc == 0
            and boot_ok
            and guest_pass
            and bool(nv_ver)
            and smi_ok
            and vkinfo_ok
            and vkpeak_usage_ok
            and vkpeak_link_ok
        )
        report.update(
            {
                "passed": passed,
                "nvidia_version": nv_ver,
                "nvidia_smi_bin": parse_kv_str(serial, "NVIDIA_SMI_BIN"),
                "vulkaninfo_bin": parse_kv_str(serial, "VULKANINFO_BIN"),
                "vkpeak_guest_bin": parse_kv_str(serial, "VKPEAK_BIN"),
                "nvidia_smi_help_ok": smi_ok,
                "vulkaninfo_help_ok": vkinfo_ok,
                "vkpeak_usage_ok": vkpeak_usage_ok,
                "vkpeak_vulkan_link_ok": vkpeak_link_ok,
                "sections": sections,
            }
        )
    else:
        modprobe_rc = parse_kv_int(serial, "MODPROBE_NVIDIA_RC")
        smi_rc = parse_kv_int(serial, "NVIDIA_SMI_RC")
        vkinfo_rc = parse_kv_int(serial, "VULKANINFO_RC")
        vkpeak_rc = parse_kv_int(serial, "VKPEAK_RC")
        rmmod_rc = parse_kv_int(serial, "RMMOD_NVIDIA_RC")
        done_marker = "VGPU_VKPEAK_GPU_DONE" in serial

        passed = (
            not timed_out
            and qemu_rc == 0
            and boot_ok
            and done_marker
            and modprobe_rc == 0
            and smi_rc == 0
            and vkinfo_rc == 0
            and vkpeak_rc == 0
            and rmmod_rc == 0
        )
        report.update(
            {
                "passed": passed,
                "modprobe_nvidia_rc": modprobe_rc,
                "nvidia_smi_rc": smi_rc,
                "vulkaninfo_rc": vkinfo_rc,
                "vkpeak_rc": vkpeak_rc,
                "rmmod_nvidia_rc": rmmod_rc,
                "sections": sections,
            }
        )

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
