#!/usr/bin/env python3
"""Disposable QEMU/KVM Linux VM test harness for SR-IOV/vGPU + Vulkan + OpenGL/EGL.

Boots the host kernel with a minimal busybox initramfs and read-only virtio-9p-pci
shares of host /usr (providing stock nvidia.ko, firmware, nvidia-smi, vulkaninfo,
vkmark, eglinfo, glmark2, and glibc/Vulkan/EGL/GBM libraries) plus a cached vkpeak binary.

Uses `-cpu host` so KVM CPUID is visible (`bIsHVMGuest == TRUE` in nvidia-open 620.73.04's
`rm_get_is_gsp_capable_vgpu()`, which sets `request_firmware = FALSE` for vGPU-GSP VFs)
and `/lib/firmware/nvidia/<ver>/` remains accessible over 9p via `/lib -> /usr/lib`.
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
DEFAULT_VKPEAK_DIR = Path(os.environ.get("NV_RS_VKPEAK_DIR", str(ROOT / "target/vkpeak")))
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
        if (vkpeak_bin.stat().st_mode & 0o111) == 0:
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

    # Guard 1: never launch a second QEMU if another process already holds /dev/vfio/<group>.
    vfio_dev = Path(f"/dev/vfio/{group_num}")
    if vfio_dev.exists():
        chk = sh(["fuser", str(vfio_dev)], check=False, timeout=10)
        if chk.returncode == 0 and chk.stdout.strip():
            raise RuntimeError(
                f"{vfio_dev} is already held by PID(s) {chk.stdout.strip()}; "
                "refusing to launch a second QEMU that would block on vfio_group_fops_open."
            )

    drv_link = Path(f"/sys/bus/pci/devices/{bdf}/driver")
    current_drv = drv_link.resolve().name if drv_link.exists() else None
    if current_drv in ("vfio-pci", "nvidia_rs_vfio_pci"):
        # Guard 2: on nvidia_rs_vfio_pci (GA10x VF), hardware FLR hangs the VF; verify reset_method is cleared.
        reset_method_path = Path(f"/sys/bus/pci/devices/{bdf}/reset_method")
        if current_drv == "nvidia_rs_vfio_pci" and reset_method_path.is_file():
            methods = reset_method_path.read_text().strip()
            if methods:
                raise RuntimeError(
                    f"{bdf} bound to nvidia_rs_vfio_pci still advertises hardware reset_method={methods!r}; "
                    "refusing to start QEMU to prevent GA10x VF FLR hang."
                )
        return group_num

    if not allow_bind:
        raise RuntimeError(
            f"PCI device {bdf} is currently bound to {current_drv!r}, not 'vfio-pci' or 'nvidia_rs_vfio_pci'. "
            "Bind it to vfio-pci/nvidia_rs_vfio_pci first or pass --bind-vfio."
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
    run_gl: bool = False,
    run_vkmark: bool = False,
    eglinfo_timeout: int = 15,
    glmark2_bin: str = "auto",
    glmark2_args: str = "-b build:use-vbo=true:duration=4 -b texture:duration=4 -b shading:shading=phong:duration=4 -b shadow:duration=4 -b refract:duration=4",
    glmark2_timeout: int = 45,
    vkmark_winsys: str = "auto",
    vkmark_args: str = "-b vertex:duration=3 -b texture:duration=3 -b shading:shading=phong:duration=3 -b cube:duration=3",
    vkmark_timeout: int = 30,
) -> str:
    kmod_lines = "\n".join(f"/bin/busybox insmod /kmods/{m}" for m in kmods)

    common_header = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /dev/dri /tmp /var/tmp /run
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
VKMARK_BIN=$(command -v vkmark || true)
EGLINFO_BIN=$(command -v eglinfo || true)
GLMARK2_BIN=$(command -v glmark2 || true)
GLMARK2_DRM_BIN=$(command -v glmark2-drm || true)
GLMARK2_ES2_DRM_BIN=$(command -v glmark2-es2-drm || true)
echo "NVIDIA_SMI_BIN=$NVIDIA_SMI_BIN"
echo "VULKANINFO_BIN=$VULKANINFO_BIN"
echo "VKPEAK_BIN=$VKPEAK_BIN"
echo "VKMARK_BIN=$VKMARK_BIN"
echo "EGLINFO_BIN=$EGLINFO_BIN"
echo "GLMARK2_BIN=$GLMARK2_BIN"
echo "GLMARK2_DRM_BIN=$GLMARK2_DRM_BIN"
echo "GLMARK2_ES2_DRM_BIN=$GLMARK2_ES2_DRM_BIN"
[ -n "$NVIDIA_SMI_BIN" ] || FAIL=1
[ -n "$VULKANINFO_BIN" ] || FAIL=1
[ -x "$VKPEAK_BIN" ] || FAIL=1
[ -n "$VKMARK_BIN" ] || FAIL=1
[ -n "$EGLINFO_BIN" ] || FAIL=1
[ -n "$GLMARK2_BIN" ] || FAIL=1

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

echo "=== SECTION:VKMARK_HELP ==="
/usr/bin/vkmark --help > /tmp/vkmark_help.txt 2>&1 || true
head -n 8 /tmp/vkmark_help.txt
if grep -q "A benchmark for Vulkan" /tmp/vkmark_help.txt && grep -q -- "--winsys" /tmp/vkmark_help.txt; then
    echo "VKMARK_HELP_OK=1"
else
    cat /tmp/vkmark_help.txt
    echo "VKMARK_HELP_OK=0"
    FAIL=1
fi
if [ -d /usr/lib/vkmark ]; then
    ls -la --color=never /usr/lib/vkmark 2>/dev/null || ls -la /usr/lib/vkmark 2>&1 || true
    echo "VKMARK_WINSYS_DIR_OK=1"
else
    echo "VKMARK_WINSYS_DIR_OK=0"
fi

echo "=== SECTION:EGLINFO_HELP ==="
if /usr/bin/eglinfo -h > /tmp/eglinfo_help.txt 2>&1; then
    head -n 8 /tmp/eglinfo_help.txt
    if grep -q "Usage: eglinfo" /tmp/eglinfo_help.txt; then
        echo "EGLINFO_HELP_OK=1"
    else
        echo "EGLINFO_HELP_OK=0"
        FAIL=1
    fi
else
    cat /tmp/eglinfo_help.txt
    echo "EGLINFO_HELP_OK=0"
    FAIL=1
fi

echo "=== SECTION:GLMARK2_HELP ==="
if /usr/bin/glmark2 --help > /tmp/glmark2_help.txt 2>&1; then
    head -n 8 /tmp/glmark2_help.txt
    if grep -q -- "--off-screen" /tmp/glmark2_help.txt; then
        echo "GLMARK2_HELP_OK=1"
    else
        echo "GLMARK2_HELP_OK=0"
        FAIL=1
    fi
else
    cat /tmp/glmark2_help.txt
    echo "GLMARK2_HELP_OK=0"
    FAIL=1
fi
GLMARK2_DRM_CHECK_BIN="${GLMARK2_ES2_DRM_BIN:-$GLMARK2_DRM_BIN}"
if [ -n "$GLMARK2_DRM_CHECK_BIN" ] && "$GLMARK2_DRM_CHECK_BIN" --help > /tmp/glmark2_drm_help.txt 2>&1; then
    if grep -q -- "--off-screen" /tmp/glmark2_drm_help.txt; then
        echo "GLMARK2_DRM_HELP_OK=1"
    else
        echo "GLMARK2_DRM_HELP_OK=0"
    fi
else
    echo "GLMARK2_DRM_HELP_OK=0"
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

        vkmark_block = ""
        if run_vkmark:
            vkm_args = vkmark_args.strip()
            vkm_extra = f" {vkm_args}" if vkm_args else ""
            if vkmark_winsys == "auto":
                vkm_ws_candidates = "headless display"
            else:
                vkm_ws_candidates = vkmark_winsys
            vkmark_block = f"""
echo "=== SECTION:VKMARK ==="
VKMARK_RC=1
VKMARK_WINSYS_USED=""
VKMARK_SUPPORTED=0
VKMARK_UNSUPPORTED=0
if [ ! -x /usr/bin/vkmark ]; then
    echo "VKMARK_MISSING=1"
    VKMARK_RC=127
else
    for ws in {vkm_ws_candidates}; do
        if [ -d /usr/lib/vkmark ] && [ ! -e "/usr/lib/vkmark/${{ws}}.so" ]; then
            echo "VKMARK_WINSYS_MISSING=$ws"
            continue
        fi
        echo "VKMARK_TRY_WINSYS=$ws"
        /usr/bin/timeout {vkmark_timeout} /usr/bin/vkmark --winsys-dir /usr/lib/vkmark --winsys "$ws"{vkm_extra} > /tmp/vkmark_out.txt 2>&1
        rc=$?
        cat /tmp/vkmark_out.txt
        VKMARK_RC=$rc
        VKMARK_WINSYS_USED="$ws"
        if [ "$rc" -eq 0 ]; then
            VKMARK_SUPPORTED=1
            VKMARK_UNSUPPORTED=0
            break
        fi
        if grep -qiE "ExtensionNotPresent|VK_EXT_headless_surface|IncompatibleDisplay|Failed to find usable window system|no display|0 display|not supported|not present" /tmp/vkmark_out.txt; then
            VKMARK_UNSUPPORTED=1
            continue
        fi
        break
    done
fi
echo "VKMARK_WINSYS_USED=$VKMARK_WINSYS_USED"
echo "VKMARK_SUPPORTED=$VKMARK_SUPPORTED"
echo "VKMARK_UNSUPPORTED=$VKMARK_UNSUPPORTED"
echo "VKMARK_RC=$VKMARK_RC"
"""

        gl_block = ""
        if run_gl:
            gm_args = glmark2_args.strip()
            gm_extra = f" {gm_args}" if gm_args else ""
            if glmark2_bin == "auto":
                gm_candidates = "/usr/bin/glmark2-drm /usr/bin/glmark2-es2-drm"
            else:
                gm_candidates = f"/usr/bin/{glmark2_bin}"
            gl_block = f"""
echo "=== SECTION:EGLINFO ==="
if [ -x /usr/bin/eglinfo ]; then
    /usr/bin/timeout {eglinfo_timeout} /usr/bin/eglinfo -B 2>&1
    EGLINFO_RC=$?
else
    echo "EGLINFO_MISSING=1"
    EGLINFO_RC=127
fi
echo "EGLINFO_RC=$EGLINFO_RC"

echo "=== SECTION:GLMARK2 ==="
GLMARK2_RC=1
GLMARK2_BIN_USED=""
GLMARK2_DRM_DEV=""
if [ -e /dev/dri/card0 ]; then
    GLMARK2_DRM_DEV="/dev/dri/card0"
elif [ -e /dev/dri/renderD128 ]; then
    GLMARK2_DRM_DEV="/dev/dri/renderD128"
fi
echo "GLMARK2_DRM_DEV=$GLMARK2_DRM_DEV"
for gm_bin in {gm_candidates}; do
    [ -x "$gm_bin" ] || continue
    GLMARK2_BIN_USED="$gm_bin"
    echo "GLMARK2_TRY_BIN=$gm_bin"
    if [ -n "$GLMARK2_DRM_DEV" ]; then
        /usr/bin/timeout {glmark2_timeout} "$gm_bin" --off-screen --winsys-options "drm-device=$GLMARK2_DRM_DEV"{gm_extra} > /tmp/glmark2_out.txt 2>&1
    else
        /usr/bin/timeout {glmark2_timeout} "$gm_bin" --off-screen{gm_extra} > /tmp/glmark2_out.txt 2>&1
    fi
    GLMARK2_RC=$?
    cat /tmp/glmark2_out.txt
    if [ "$GLMARK2_RC" -eq 0 ]; then
        break
    fi
done
echo "GLMARK2_BIN_USED=$GLMARK2_BIN_USED"
echo "GLMARK2_RC=$GLMARK2_RC"
"""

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
mkdir -p /dev/dri
if [ -d /sys/class/drm ]; then
    for d in /sys/class/drm/card[0-9]* /sys/class/drm/renderD[0-9]*; do
        [ -e "$d/dev" ] || continue
        name=$(basename "$d")
        dev_mm=$(cat "$d/dev" 2>/dev/null || true)
        maj=${{dev_mm%%:*}}
        min=${{dev_mm#*:}}
        if [ -n "$maj" ] && [ -n "$min" ] && [ ! -e "/dev/dri/$name" ]; then
            mknod -m 666 "/dev/dri/$name" c "$maj" "$min" 2>/dev/null || true
        fi
    done
fi
if grep -q "drm" /proc/devices 2>/dev/null && [ -d /sys/module/nvidia_drm ]; then
    DRM_MAJ=$(awk '$2=="drm"{{print $1}}' /proc/devices 2>/dev/null | head -n 1 || true)
    [ -n "$DRM_MAJ" ] || DRM_MAJ=226
    [ -e /dev/dri/card0 ] || mknod -m 666 /dev/dri/card0 c "$DRM_MAJ" 0 2>/dev/null || true
    [ -e /dev/dri/renderD128 ] || mknod -m 666 /dev/dri/renderD128 c "$DRM_MAJ" 128 2>/dev/null || true
fi
chmod 666 /dev/nvidia* /dev/dri/* 2>/dev/null || true
ls -la /dev/nvidia* /dev/dri/* 2>&1 || true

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
{vkmark_block}
{gl_block}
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
            stripped = line.strip()
            if (
                stripped.startswith("VGPU_VKPEAK_")
                or "reboot: Power down" in stripped
                or stripped.startswith("ACPI: ")
            ):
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


def parse_vkpeak_metrics(section_text: str) -> dict[str, object]:
    device: str | None = None
    gflops: dict[str, float] = {}
    bandwidth_gbps: dict[str, float] = {}
    for line in section_text.splitlines():
        s = line.strip()
        if not s:
            continue
        m_dev = re.match(r"^\[0\]\s+(.+)$", s)
        if m_dev and device is None:
            device = m_dev.group(1).strip()
            continue
        m = re.match(
            r"^([a-zA-Z0-9][a-zA-Z0-9_.-]*)\s*(?:=|:)?\s+([0-9]+(?:\.[0-9]+)?)\s*(GFLOPS|GB/s)\b",
            s,
        )
        if m:
            metric, val_str, unit = m.group(1), m.group(2), m.group(3)
            val = float(val_str)
            if unit == "GFLOPS":
                gflops[metric] = val
            else:
                bandwidth_gbps[metric] = val
    return {
        "device": device,
        "gflops": gflops,
        "bandwidth_gbps": bandwidth_gbps,
    }


def parse_eglinfo(section_text: str) -> dict[str, object]:
    platforms: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("EGLINFO_RC="):
            continue
        m_plat = re.match(r"^([A-Za-z0-9_ #.-]+ platform|Device #\d+):$", line)
        if m_plat:
            cur = {"platform": m_plat.group(1)}
            platforms.append(cur)
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if cur is None:
                cur = {"platform": "default"}
                platforms.append(cur)
            key_map = {
                "EGL API version": "egl_api_version",
                "EGL vendor string": "egl_vendor",
                "EGL version string": "egl_version",
                "EGL client APIs": "egl_client_apis",
                "OpenGL core profile vendor": "opengl_core_vendor",
                "OpenGL core profile renderer": "opengl_core_renderer",
                "OpenGL core profile version": "opengl_core_version",
                "OpenGL compatibility profile vendor": "opengl_compat_vendor",
                "OpenGL compatibility profile renderer": "opengl_compat_renderer",
                "OpenGL compatibility profile version": "opengl_compat_version",
                "OpenGL vendor": "opengl_vendor",
                "OpenGL renderer": "opengl_renderer",
                "OpenGL version": "opengl_version",
                "OpenGL ES profile vendor": "opengl_es_vendor",
                "OpenGL ES profile renderer": "opengl_es_renderer",
                "OpenGL ES profile version": "opengl_es_version",
                "OpenGL ES vendor": "opengl_es_vendor",
                "OpenGL ES renderer": "opengl_es_renderer",
                "OpenGL ES version": "opengl_es_version",
            }
            if k in key_map:
                cur[key_map[k]] = v

    def _pick_summary(blocks: list[dict[str, str]]) -> dict[str, str | None]:
        ranked = sorted(
            blocks,
            key=lambda b: (
                0 if "nvidia" in b.get("egl_vendor", "").lower() else 1,
                0 if (b.get("opengl_core_renderer") or b.get("opengl_renderer") or b.get("opengl_es_renderer")) else 1,
            ),
        )
        best = ranked[0] if ranked else {}
        return {
            "egl_vendor": best.get("egl_vendor"),
            "egl_version": best.get("egl_version"),
            "opengl_vendor": (
                best.get("opengl_core_vendor")
                or best.get("opengl_compat_vendor")
                or best.get("opengl_vendor")
            ),
            "opengl_renderer": (
                best.get("opengl_core_renderer")
                or best.get("opengl_compat_renderer")
                or best.get("opengl_renderer")
            ),
            "opengl_version": (
                best.get("opengl_core_version")
                or best.get("opengl_compat_version")
                or best.get("opengl_version")
            ),
            "opengl_es_renderer": best.get("opengl_es_renderer"),
            "opengl_es_version": best.get("opengl_es_version"),
        }

    summary = _pick_summary(platforms)
    return {
        **summary,
        "platforms": platforms,
    }


def parse_glmark2(section_text: str) -> dict[str, object]:
    gl_vendor: str | None = None
    gl_renderer: str | None = None
    gl_version: str | None = None
    score: int | None = None
    scenes: list[dict[str, object]] = []
    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if line.startswith("GL_VENDOR:"):
            gl_vendor = line.split(":", 1)[1].strip()
        elif line.startswith("GL_RENDERER:"):
            gl_renderer = line.split(":", 1)[1].strip()
        elif line.startswith("GL_VERSION:"):
            gl_version = line.split(":", 1)[1].strip()
        else:
            m_scene = re.match(
                r"^\[([^\]]+)\]\s*(.*?):\s*FPS:\s*([0-9]+(?:\.[0-9]+)?)\s*FrameTime:\s*([0-9]+(?:\.[0-9]+)?)\s*ms",
                line,
            )
            if m_scene:
                scenes.append(
                    {
                        "scene": m_scene.group(1).strip(),
                        "options": m_scene.group(2).strip(),
                        "fps": float(m_scene.group(3)),
                        "frame_time_ms": float(m_scene.group(4)),
                    }
                )
            m_score = re.search(r"glmark2 Score:\s*([0-9]+)", line)
            if m_score:
                score = int(m_score.group(1))
    return {
        "bin": parse_kv_str(section_text, "GLMARK2_BIN_USED"),
        "drm_device": parse_kv_str(section_text, "GLMARK2_DRM_DEV"),
        "gl_vendor": gl_vendor,
        "gl_renderer": gl_renderer,
        "gl_version": gl_version,
        "score": score,
        "scenes": scenes,
    }


def parse_vkmark(section_text: str) -> dict[str, object]:
    vendor_id: str | None = None
    device_id: str | None = None
    device_name: str | None = None
    driver_version: str | None = None
    score: int | None = None
    scenes: list[dict[str, object]] = []
    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if line.startswith("Vendor ID:"):
            vendor_id = line.split(":", 1)[1].strip()
        elif line.startswith("Device ID:"):
            device_id = line.split(":", 1)[1].strip()
        elif line.startswith("Device Name:"):
            device_name = line.split(":", 1)[1].strip()
        elif line.startswith("Driver Version:"):
            driver_version = line.split(":", 1)[1].strip()
        else:
            m_scene = re.match(
                r"^\[([^\]]+)\]\s*(.*?):\s*FPS:\s*([0-9]+(?:\.[0-9]+)?)\s*FrameTime:\s*([0-9]+(?:\.[0-9]+)?)\s*ms",
                line,
            )
            if m_scene:
                scenes.append(
                    {
                        "scene": m_scene.group(1).strip(),
                        "options": m_scene.group(2).strip(),
                        "fps": float(m_scene.group(3)),
                        "frame_time_ms": float(m_scene.group(4)),
                    }
                )
            m_score = re.search(r"vkmark Score:\s*([0-9]+)", line)
            if m_score:
                score = int(m_score.group(1))
    return {
        "winsys": parse_kv_str(section_text, "VKMARK_WINSYS_USED"),
        "supported": parse_kv_int(section_text, "VKMARK_SUPPORTED") == 1,
        "unsupported": parse_kv_int(section_text, "VKMARK_UNSUPPORTED") == 1,
        "vendor_id": vendor_id,
        "device_id": device_id,
        "device_name": device_name,
        "driver_version": driver_version,
        "score": score,
        "scenes": scenes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run a disposable QEMU/KVM VM to validate SR-IOV/vGPU VF with Vulkan (vulkaninfo, vkpeak, vkmark) + OpenGL/EGL (eglinfo, glmark2)"
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--no-gpu",
        action="store_true",
        help="Boot without VFIO GPU passthrough; verify 9p mount, modinfo nvidia, nvidia-smi, vulkaninfo, vkpeak, vkmark, eglinfo, and glmark2",
    )
    mode_grp.add_argument(
        "--vfio-bdf",
        help="Host PCI BDF to pass through via vfio-pci (e.g. 0000:01:00.4)",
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
    ap.add_argument(
        "--suite",
        choices=["quick", "full"],
        default="quick",
        help="Validation suite preset in GPU mode: 'quick' (nvidia-smi + vulkaninfo + vkpeak) or 'full' (all modules + eglinfo + glmark2 + vkmark)",
    )
    ap.add_argument("--with-uvm", action="store_true", help="Also load nvidia_uvm in GPU mode")
    ap.add_argument("--with-modeset", action="store_true", help="Also load nvidia_modeset in GPU mode")
    ap.add_argument("--with-drm", action="store_true", help="Also load nvidia_drm (implies --with-modeset and enables OpenGL/EGL checks) in GPU mode")
    ap.add_argument("--with-all-modules", action="store_true", help="Load nvidia_uvm, nvidia_modeset, and nvidia_drm (also enables OpenGL/EGL checks)")
    ap.add_argument("--with-gl", action="store_true", help="Run OpenGL/EGL checks (eglinfo -B and glmark2 off-screen; implies --with-drm) in GPU mode")
    ap.add_argument("--with-vkmark", action="store_true", help="Run vkmark benchmark in GPU mode (uses headless/display winsys if supported)")
    ap.add_argument("--require-vkmark", action="store_true", help="Fail if vkmark winsys is unsupported in GPU mode")
    ap.add_argument("--bind-vfio", action="store_true", help="Bind --vfio-bdf to vfio-pci if not already bound")
    ap.add_argument("--sudo", action="store_true", help="Run qemu-system-x86_64 via sudo -n")
    ap.add_argument("--kernel", help="Guest vmlinuz path (default: auto-detect matching uname -r)")
    ap.add_argument("--smp", type=int, default=4, help="Guest vCPU count (default: 4)")
    ap.add_argument("--mem", default="4G", help="Guest memory size (default: 4G)")
    ap.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Overall QEMU wall-clock timeout in seconds (default: 120 for quick, 180 when GL/vkmark enabled)",
    )
    ap.add_argument("--vkpeak-args", default="", help="Arguments passed to vkpeak in GPU mode")
    ap.add_argument("--vkpeak-timeout", type=int, default=60, help="Guest timeout for vkpeak in seconds (default: 60)")
    ap.add_argument("--eglinfo-timeout", type=int, default=15, help="Guest timeout for eglinfo -B in seconds (default: 15)")
    ap.add_argument(
        "--glmark2-bin",
        choices=["auto", "glmark2-drm", "glmark2-es2-drm"],
        default="auto",
        help="glmark2 DRM binary to use in GPU mode (default: auto, tries glmark2-drm then glmark2-es2-drm)",
    )
    ap.add_argument(
        "--glmark2-args",
        default="-b build:use-vbo=true:duration=4 -b texture:duration=4 -b shading:shading=phong:duration=4 -b shadow:duration=4 -b refract:duration=4",
        help="Curated benchmark arguments passed to glmark2 --off-screen in GPU mode",
    )
    ap.add_argument("--glmark2-timeout", type=int, default=45, help="Guest timeout for glmark2 in seconds (default: 45)")
    ap.add_argument(
        "--vkmark-winsys",
        choices=["auto", "headless", "display"],
        default="auto",
        help="vkmark winsys plugin in GPU mode (default: auto, tries headless then display)",
    )
    ap.add_argument(
        "--vkmark-args",
        default="-b vertex:duration=3 -b texture:duration=3 -b shading:shading=phong:duration=3 -b cube:duration=3",
        help="Curated benchmark arguments passed to vkmark in GPU mode",
    )
    ap.add_argument("--vkmark-timeout", type=int, default=30, help="Guest timeout for vkmark in seconds (default: 30)")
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

    run_gl = (mode == "vfio") and (
        args.suite == "full" or args.with_gl or args.with_drm or args.with_all_modules
    )
    run_vkmark = (mode == "vfio") and (
        args.suite == "full" or args.with_vkmark or args.with_all_modules
    )
    qemu_timeout = args.timeout if args.timeout is not None else (180 if (run_gl or run_vkmark) else 120)

    extra_modules: list[str] = []
    if args.suite == "full" or args.with_all_modules:
        extra_modules = ["nvidia_uvm", "nvidia_modeset", "nvidia_drm"]
    else:
        if args.with_uvm:
            extra_modules.append("nvidia_uvm")
        if args.with_modeset or args.with_drm or args.with_gl:
            extra_modules.append("nvidia_modeset")
        if args.with_drm or args.with_gl:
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
        run_gl=run_gl,
        run_vkmark=run_vkmark,
        eglinfo_timeout=args.eglinfo_timeout,
        glmark2_bin=args.glmark2_bin,
        glmark2_args=args.glmark2_args,
        glmark2_timeout=args.glmark2_timeout,
        vkmark_winsys=args.vkmark_winsys,
        vkmark_args=args.vkmark_args,
        vkmark_timeout=args.vkmark_timeout,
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
        "host",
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
        proc = subprocess.run(qemu_cmd, capture_output=True, text=True, timeout=qemu_timeout)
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
        "suite": args.suite,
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
        vkmark_ok = parse_kv_int(serial, "VKMARK_HELP_OK") == 1
        vkmark_winsys_dir_ok = parse_kv_int(serial, "VKMARK_WINSYS_DIR_OK") == 1
        eglinfo_ok = parse_kv_int(serial, "EGLINFO_HELP_OK") == 1
        glmark2_ok = parse_kv_int(serial, "GLMARK2_HELP_OK") == 1
        glmark2_drm_ok = parse_kv_int(serial, "GLMARK2_DRM_HELP_OK") == 1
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
            and vkmark_ok
            and eglinfo_ok
            and glmark2_ok
        )
        report.update(
            {
                "passed": passed,
                "nvidia_version": nv_ver,
                "nvidia_smi_bin": parse_kv_str(serial, "NVIDIA_SMI_BIN"),
                "vulkaninfo_bin": parse_kv_str(serial, "VULKANINFO_BIN"),
                "vkpeak_guest_bin": parse_kv_str(serial, "VKPEAK_BIN"),
                "vkmark_guest_bin": parse_kv_str(serial, "VKMARK_BIN"),
                "eglinfo_guest_bin": parse_kv_str(serial, "EGLINFO_BIN"),
                "glmark2_guest_bin": parse_kv_str(serial, "GLMARK2_BIN"),
                "glmark2_drm_guest_bin": parse_kv_str(serial, "GLMARK2_DRM_BIN"),
                "glmark2_es2_drm_guest_bin": parse_kv_str(serial, "GLMARK2_ES2_DRM_BIN"),
                "nvidia_smi_help_ok": smi_ok,
                "vulkaninfo_help_ok": vkinfo_ok,
                "vkpeak_usage_ok": vkpeak_usage_ok,
                "vkpeak_vulkan_link_ok": vkpeak_link_ok,
                "vkmark_help_ok": vkmark_ok,
                "vkmark_winsys_dir_ok": vkmark_winsys_dir_ok,
                "eglinfo_help_ok": eglinfo_ok,
                "glmark2_help_ok": glmark2_ok,
                "glmark2_drm_help_ok": glmark2_drm_ok,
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

        vkpeak_parsed = parse_vkpeak_metrics(sections.get("VKPEAK", ""))

        extra_mod_rcs = {
            mod: parse_kv_int(serial, f"MODPROBE_{mod.upper()}_RC")
            for mod in extra_modules
        }
        extra_mods_ok = all(rc == 0 for rc in extra_mod_rcs.values())

        eglinfo_rc: int | None = None
        eglinfo_parsed: dict[str, object] | None = None
        glmark2_rc: int | None = None
        glmark2_parsed: dict[str, object] | None = None
        gl_ok = True
        if run_gl:
            eglinfo_rc = parse_kv_int(serial, "EGLINFO_RC")
            eglinfo_parsed = parse_eglinfo(sections.get("EGLINFO", ""))
            glmark2_rc = parse_kv_int(serial, "GLMARK2_RC")
            glmark2_parsed = parse_glmark2(sections.get("GLMARK2", ""))
            gl_ok = (eglinfo_rc == 0) and (glmark2_rc == 0)

        vkmark_rc: int | None = None
        vkmark_parsed: dict[str, object] | None = None
        vkmark_ok = True
        if run_vkmark:
            vkmark_rc = parse_kv_int(serial, "VKMARK_RC")
            vkmark_parsed = parse_vkmark(sections.get("VKMARK", ""))
            if vkmark_rc == 0:
                vkmark_ok = True
            elif vkmark_parsed.get("unsupported") and not args.require_vkmark:
                vkmark_ok = True
            else:
                vkmark_ok = False

        passed = (
            not timed_out
            and qemu_rc == 0
            and boot_ok
            and done_marker
            and modprobe_rc == 0
            and extra_mods_ok
            and smi_rc == 0
            and vkinfo_rc == 0
            and vkpeak_rc == 0
            and gl_ok
            and vkmark_ok
            and rmmod_rc == 0
        )
        report.update(
            {
                "passed": passed,
                "modprobe_nvidia_rc": modprobe_rc,
                "extra_module_rcs": extra_mod_rcs,
                "nvidia_smi_rc": smi_rc,
                "vulkaninfo_rc": vkinfo_rc,
                "vkpeak_rc": vkpeak_rc,
                "vkpeak": vkpeak_parsed,
                "run_gl": run_gl,
                "eglinfo_rc": eglinfo_rc,
                "eglinfo": eglinfo_parsed,
                "glmark2_rc": glmark2_rc,
                "glmark2": glmark2_parsed,
                "run_vkmark": run_vkmark,
                "vkmark_rc": vkmark_rc,
                "vkmark": vkmark_parsed,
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
