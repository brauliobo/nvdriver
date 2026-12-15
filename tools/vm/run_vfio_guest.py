#!/usr/bin/env python3
"""Disposable VFIO QEMU/KVM VM runner for testing nvidia_rs.ko on real physical GPUs.

Passes one or more IOMMU-isolated NVIDIA GPUs (default 0000:b3:00.0) into a lightweight
QEMU/KVM VM running the host kernel + 9p mounts of /usr and the repo, loads
kernel-open/nvidia_rs.ko inside the VM, runs a test command (default: cuda-parity-suite),
and powers off the VM.

If nvidia_rs.ko oopses, deadlocks, or panics inside the VM, only the disposable VM exits (~3s);
the host kernel stays 100% untainted and never needs a reboot.

Run `--self-check` for the offline unit test suite (touches no GPU or sysfs).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import json
import lzma
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/vm-vfio"
FS = OUT / "root"
INITRAMFS = OUT / "initramfs.cpio.gz"
LOG_OUT = ROOT / "reports/vfio-guest-serial.log"
REPORT_OUT = ROOT / "reports/vfio-guest-result.json"

# Only needed when --extra-blk is used; missing (built-in) entries are skipped.
OPTIONAL_KMODS = [
    ("virtio", "kernel/drivers/virtio/virtio.ko"),
    ("virtio_ring", "kernel/drivers/virtio/virtio_ring.ko"),
    ("virtio_pci", "kernel/drivers/virtio/virtio_pci.ko"),
    ("virtio_blk", "kernel/drivers/block/virtio_blk.ko"),
]

KMODS_ORDER = [
    ("netfs", "kernel/fs/netfs/netfs.ko", True),
    ("fscache", "kernel/fs/fscache/fscache.ko", False),  # merged into netfs in Linux 6.8+
    ("9pnet", "kernel/net/9p/9pnet.ko", True),
    ("9pnet_virtio", "kernel/net/9p/9pnet_virtio.ko", True),
    ("9p", "kernel/fs/9p/9p.ko", True),
]

# Stock `nvidia.ko` (580.x) links against the kernel's ECDH helpers for its SPDM/confidential
# computing code (`crypto_ecdh_shared_secret`, `ecc_*`). Distribution kernels such as Ubuntu's
# build them as modules, so the stock arm stages them (when not built in) ahead of nvidia.ko.
STOCK_KMODS = [
    ("ecc", "kernel/crypto/ecc.ko"),
    ("ecdh_generic", "kernel/crypto/ecdh_generic.ko"),
]

def resolve_host_kmod(kbase: Path, rel: str) -> Path | None:
    """Locate a host kernel module whether uncompressed (.ko) or compressed (.ko.zst/.xz/.gz)."""
    for suffix in ("", ".zst", ".xz", ".gz"):
        cand = kbase / f"{rel}{suffix}"
        if cand.exists():
            return cand
    return None


def stage_kmod(src: Path, dst_dir: Path, mod_name: str) -> Path:
    """Copy or decompress a host kernel module into dst_dir as <mod_name>.ko for busybox insmod."""
    dst = dst_dir / f"{mod_name}.ko"
    if src.suffix == ".ko":
        shutil.copy2(src, dst)
    elif src.suffix == ".zst":
        subprocess.run(["zstd", "-d", "-q", "-f", str(src), "-o", str(dst)], check=True, timeout=30)
    elif src.suffix == ".xz":
        with dst.open("wb") as out_f:
            subprocess.run(["xz", "-d", "-c", str(src)], stdout=out_f, check=True, timeout=30)
    elif src.suffix == ".gz":
        with dst.open("wb") as out_f:
            subprocess.run(["gzip", "-d", "-c", str(src)], stdout=out_f, check=True, timeout=30)
    else:
        raise ValueError(f"Unsupported kernel module compression suffix: {src}")
    return dst


def check_clean_unload(out: str, driver: str) -> bool:
    """Verify clean driver teardown for pre-GSP (GV100/Maxwell/Pascal) and GSP-RM GPUs."""
    return evaluate_clean_unload(driver, out)


def sh(cmd: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, check=check, timeout=timeout)


def pci_slot_prefix(bdf: str) -> str:
    """Returns `domain:bus:slot` (dropping `.func`), e.g. `0000:01:00.0` -> `0000:01:00`."""
    return bdf.rsplit(".", 1)[0]


# PCI class code for a PCI-to-PCI bridge (base class 0x06, sub-class 0x04), top 16 bits of
# the 24-bit class code sysfs exposes as e.g. "0x060400".
PCI_CLASS_BRIDGE_PCI_TO_PCI = 0x0604


def pci_class(bdf: str, sys_root: Path = Path("/sys")) -> int | None:
    """24-bit PCI class code for `bdf` (e.g. `0x060400` for a PCI-to-PCI bridge), or None
    if it cannot be read.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    path = sys_root / "bus/pci/devices" / bdf / "class"
    try:
        return int(path.read_text().strip(), 16)
    except (OSError, ValueError):
        return None


_BDF_RE = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


def privileged_exists(path: Path) -> bool:
    """Whether `path` exists and is non-empty, looked up as root: /boot may be searchable only by root."""
    cmd = ["test", "-s", str(path)] if os.geteuid() == 0 else ["sudo", "-n", "test", "-s", str(path)]
    return subprocess.run(cmd, check=False).returncode == 0


def host_kernel_image_candidates(kver: str, root: Path = Path("/")) -> Tuple[Path, ...]:
    """Candidate host kernel images for `kver`, in preference order."""
    return (root / f"lib/modules/{kver}/vmlinuz", root / f"boot/vmlinuz-{kver}")


def host_kernel_image(kver: str, root: Path = Path("/"), exists=privileged_exists) -> Path:
    """The running kernel's image, in its module directory or in /boot; `root` and `exists` are injectable for tests."""
    images = host_kernel_image_candidates(kver, root=root)
    image = next((image for image in images if exists(image)), None)
    if image is None:
        raise FileNotFoundError(f"No kernel image for {kver}: none of {', '.join(map(str, images))}")
    return image


def _same_file_content(staged: Path, image: Path) -> bool:
    """Return True iff `staged` and `image` have identical bytes, using `sudo -n cmp` if needed."""
    try:
        if staged.stat().st_size != image.stat().st_size:
            return False
        with staged.open("rb") as left, image.open("rb") as right:
            while True:
                lb = left.read(65536)
                rb = right.read(65536)
                if lb != rb:
                    return False
                if not lb:
                    return True
    except PermissionError:
        if os.geteuid() == 0:
            return False
        try:
            res = subprocess.run(
                ["sudo", "-n", "cmp", "-s", str(image), str(staged)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return res.returncode == 0
        except OSError:
            return False
    except OSError:
        return False


def guest_vmlinuz(kver: str, root: Path = Path("/"), exists=privileged_exists) -> Path:
    """The host kernel's image staged for the guest, one per release, refreshed if the host image changes."""
    staged = ROOT / f"target/vm/vmlinuz-{kver}"
    staged.parent.mkdir(parents=True, exist_ok=True)
    primary = (
        host_kernel_image(kver)
        if root == Path("/") and exists is privileged_exists
        else host_kernel_image(kver, root=root, exists=exists)
    )
    staged_ok = staged.is_file() and staged.stat().st_size > 0
    if staged_ok and _same_file_content(staged, primary):
        return staged

    with tempfile.TemporaryDirectory(dir=staged.parent) as tmp:
        partial = Path(tmp) / staged.name

        def _try_stage(image: Path) -> Exception | None:
            partial.unlink(missing_ok=True)
            try:
                sh(f"sudo -n cat {shlex.quote(str(image))} > {shlex.quote(str(partial))}")
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                return exc
            if partial.is_file() and partial.stat().st_size > 0:
                partial.replace(staged)
                return None
            return RuntimeError(f"Staged kernel image for {kver} from {image} is empty")

        last_err = _try_stage(primary)
        if last_err is not None:
            for alt in host_kernel_image_candidates(kver, root=root):
                if alt == primary or not exists(alt):
                    continue
                if staged_ok and _same_file_content(staged, alt):
                    return staged
                last_err = _try_stage(alt)
                if last_err is None:
                    break
        if last_err is not None:
            raise last_err
    return staged


def parent_bdf(bdf: str, sys_root: Path = Path("/sys")) -> str | None:
    """BDF of `bdf`'s upstream bridge/root port, resolved from the sysfs device-tree
    symlink (`/sys/bus/pci/devices/<bdf>` -> `.../devices/pci.../<parent>/<bdf>`), or None
    if the link is missing or its parent directory name isn't a BDF (e.g. a PCI root bus).

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf
    try:
        resolved = link.resolve(strict=True)
    except OSError:
        return None
    parent_name = resolved.parent.name
    return parent_name if _BDF_RE.fullmatch(parent_name) else None


def bridge_driver_ok(bdf: str, sys_root: Path = Path("/sys")) -> bool:
    """True if `bdf` (an accepted-upstream-bridge candidate) is unbound or bound to
    `pcieport`, read directly via `os.readlink()` on its own driver symlink -- never
    inferred. `FileNotFoundError` (no `driver` symlink at all) means unbound: True. Any
    other `OSError` reading the link fails closed: False. Otherwise the last path
    component of the link's target is compared to `pcieport`.

    `ensure_vfio_bound()` never rebinds the accepted bridge, so `pcieport`'s own
    `driver_managed_dma = true` (the kernel-side exemption documented in this PR's
    description) is what keeps a VFIO ownership claim from blocking on it -- a different
    driver gives no such guarantee.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf / "driver"
    try:
        target = os.readlink(link)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return os.path.basename(target) == "pcieport"


def bindable_members(bdf: str, members: Sequence[str]) -> List[str]:
    """The members of an already-`validate_iommu_group`-checked group that should be
    bound to `vfio-pci`: those sharing `bdf`'s own `domain:bus:slot`. Never includes an
    accepted upstream bridge on a different slot -- passthrough only needs the GPU's own
    slot; the bridge stays on its own driver (normally `pcieport`).
    """
    slot = pci_slot_prefix(bdf)
    return [m for m in members if pci_slot_prefix(m) == slot]


def validate_iommu_group(bdf: str, members: Sequence[str], *, sys_root: Path = Path("/sys")) -> List[str]:
    """Validates an IOMMU group for VFIO passthrough.

    Accepts a single-device group (`[bdf]`), a consumer multifunction GPU group where
    every member shares the exact same `domain:bus:slot` prefix (e.g., `.0` GPU + `.1`
    HDA audio + `.2` USB-C + `.3` UCSI), or either of those plus `bdf`'s own upstream
    PCI-to-PCI bridge (class `0x0604`, verified via sysfs to be `bdf`'s actual parent
    device, not merely some other bridge sharing the group, and currently unbound or
    bound to `pcieport` -- see `bridge_driver_ok()`) -- the root port a desktop/laptop
    chipset commonly places in the same IOMMU group as the GPU behind it. Rejects any
    group containing a device on an unrelated slot that is not that specific, safely-owned
    bridge.
    """
    ordered = sorted(set(members))
    if bdf not in ordered:
        raise RuntimeError(f"{bdf} not present in IOMMU group members: {ordered}")
    slot = pci_slot_prefix(bdf)
    foreign = [m for m in ordered if pci_slot_prefix(m) != slot]
    upstream = parent_bdf(bdf, sys_root=sys_root)
    bad_foreign = [
        m for m in foreign
        if not (
            m == upstream
            and (pci_class(m, sys_root=sys_root) or 0) >> 8 == PCI_CLASS_BRIDGE_PCI_TO_PCI
            and bridge_driver_ok(m, sys_root=sys_root)
        )
    ]
    if bad_foreign:
        raise RuntimeError(
            f"{bdf} IOMMU group is not isolated (unrelated devices: {bad_foreign}, all: {ordered})"
        )
    return ordered


def find_nvidia_dev_holders(proc_root: Path = Path("/proc")) -> List[Tuple[int, str, str]]:
    """Returns `[(pid, comm, target_path), ...]` for processes holding `/dev/nvidia*` open.

    Scans both `/proc/<pid>/fd` and live worker threads under `/proc/<pid>/task/<tid>/fd`
    so an exited thread-group leader (e.g. `pthread_exit()`) or unshared worker FD table
    cannot hide an active `/dev/nvidia*` holder. Fails closed (raises `RuntimeError`) if
    `/proc`, `task/`, or any readable thread's `fd/` directory cannot be inspected (e.g.
    `PermissionError` when running unprivileged), while tolerating transient
    `FileNotFoundError` / `ProcessLookupError` from fully departed processes or threads.
    """
    holders: List[Tuple[int, str, str]] = []
    if not proc_root.is_dir():
        raise RuntimeError(
            f"Cannot scan {proc_root} for active /dev/nvidia* holders (not a directory)"
        )
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        fd_dirs: List[Path] = [entry / "fd"]
        task_dir = entry / "task"
        try:
            task_entries = list(task_dir.iterdir())
        except (FileNotFoundError, ProcessLookupError):
            task_entries = []
        except OSError as exc:
            raise RuntimeError(
                f"Incomplete /dev/nvidia* holder scan: cannot inspect {task_dir} ({exc}). "
                "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
            ) from exc
        for tid_entry in task_entries:
            if tid_entry.name.isdigit() and tid_entry.name != entry.name:
                fd_dirs.append(tid_entry / "fd")

        comm = ""
        found = False
        for fd_dir in fd_dirs:
            try:
                fds = list(fd_dir.iterdir())
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(
                    f"Incomplete /dev/nvidia* holder scan: cannot inspect {fd_dir} ({exc}). "
                    "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
                ) from exc
            for fd in fds:
                try:
                    target = os.readlink(fd)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except OSError as exc:
                    raise RuntimeError(
                        f"Incomplete /dev/nvidia* holder scan: cannot readlink {fd} ({exc}). "
                        "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
                    ) from exc
                if target.startswith("/dev/nvidia"):
                    if not comm:
                        try:
                            comm = (entry / "comm").read_text().strip()
                        except OSError:
                            comm = "?"
                    holders.append((pid, comm, target))
                    found = True
                    break
            if found:
                break
    return holders


def target_gpu_dev_nodes(
    bdf: str,
    dev_root: Path = Path("/dev"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> list[str]:
    """Resolve device nodes belonging to the target GPU `bdf`.

    Resolves the GPU's exact `/dev/nvidia<minor>` from `/proc/driver/nvidia/gpus/<bdf>/information`
    and its DRM nodes from `/sys/bus/pci/devices/<bdf>/drm` and `/dev/dri/by-path/pci-<bdf>-*`,
    avoiding false rejections when another GPU on a multi-GPU host is busy. Shared control nodes
    (`/dev/nvidiactl`, `/dev/nvidia-modeset`, `/dev/nvidia-uvm*`) are included only when `bdf` is
    the sole NVIDIA GPU under `/proc/driver/nvidia/gpus` (e.g. an Optimus laptop).
    """
    nodes: list[str] = []
    seen: set[str] = set()

    def add_node(path: Path) -> None:
        if not (path.is_char_device() or path.is_file()):
            return
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.add(resolved)
            nodes.append(resolved)

    gpus_dir = proc_root / "driver/nvidia/gpus"
    gpu_dirs = sorted(p for p in gpus_dir.iterdir() if p.is_dir()) if gpus_dir.exists() else []
    target_info: Path | None = None
    for gd in gpu_dirs:
        if gd.name.lower() == bdf.lower():
            candidate = gd / "information"
            if candidate.is_file():
                target_info = candidate
            break

    minor_found = False
    if target_info is not None:
        m = re.search(r"^\s*Device Minor:\s*(\d+)\s*$", target_info.read_text(errors="replace"), re.M)
        if m:
            minor_found = True
            add_node(dev_root / f"nvidia{m.group(1)}")

    # Target GPU's DRM card/render nodes from sysfs and /dev/dri/by-path.
    sys_drm = sys_root / "bus/pci/devices" / bdf / "drm"
    if sys_drm.exists():
        for entry in sorted(sys_drm.iterdir()):
            if entry.name.startswith(("card", "renderD")):
                add_node(dev_root / "dri" / entry.name)
    by_path = dev_root / "dri/by-path"
    if by_path.exists():
        for p in sorted(by_path.glob(f"pci-{bdf}-*")):
            add_node(p)

    # Include shared NVIDIA control/modeset nodes only when this is the sole NVIDIA GPU
    # (on multi-GPU hosts, another GPU's client legitimately holds /dev/nvidiactl).
    if len(gpu_dirs) == 1 and target_info is not None:
        for shared in ("nvidiactl", "nvidia-modeset", "nvidia-uvm", "nvidia-uvm-tools"):
            add_node(dev_root / shared)
    elif not minor_found and not gpu_dirs and dev_root.exists():
        # Procfs unavailable: fall back conservatively to all nvidia* nodes if no minor was resolved.
        for p in sorted(dev_root.glob("nvidia*")):
            add_node(p)

    return nodes


def check_no_active_gpu_clients(
    bdf: str,
    dev_root: Path = Path("/dev"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> None:
    """Refuse to unbind a GPU from stock nvidia while host clients hold its device nodes.

    Stock nvidia.ko's nv_pci_remove() waits indefinitely while nvl->usage_count != 0.
    Checking the target GPU's resolved `/dev/nvidia<minor>` and DRI nodes prevents hanging
    unbind without blocking on clients attached to a different GPU on multi-GPU hosts.
    """
    nodes = target_gpu_dev_nodes(bdf, dev_root=dev_root, proc_root=proc_root, sys_root=sys_root)
    if not nodes:
        return
    is_root = os.geteuid() == 0
    if is_root:
        cmd = ["fuser", "-v", *nodes]
        clean_rc = 1
    else:
        # Run fuser as root so other users' GPU processes cannot be hidden by /proc permissions.
        # Map fuser's exit code 1 ("no processes found") to sentinel 42 so a sudo failure (which
        # also exits 1) can never be mistaken for an idle GPU.
        cmd = [
            "sudo",
            "-n",
            "--",
            "sh",
            "-c",
            'fuser -v "$@"; rc=$?; if [ "$rc" -eq 0 ]; then exit 0; elif [ "$rc" -eq 1 ]; then exit 42; else exit "$rc"; fi',
            "fuser-check",
            *nodes,
        ]
        clean_rc = 42
    try:
        res = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot verify active clients before unbinding {bdf}: {exc}") from exc
    if res.returncode == 0:
        detail = (res.stdout + res.stderr).strip()
        raise RuntimeError(
            f"refusing to unbind {bdf} from stock nvidia while processes hold GPU nodes:\n{detail}"
        )
    if res.returncode != clean_rc:
        detail = (res.stdout + res.stderr).strip()
        raise RuntimeError(
            f"cannot guarantee complete GPU client visibility before unbinding {bdf} "
            f"(exit code {res.returncode}): {detail}"
        )


def bound_driver(bdf: str, sys_root: Path = Path("/sys")) -> str | None:
    """Name of the driver currently bound to `bdf`, or None when the device is unbound.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf / "driver"
    if not link.exists():
        return None
    return link.resolve().name


def _read_sysfs_hex(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip().lower()
    except OSError as exc:
        raise RuntimeError(f"cannot read PCI sysfs attribute {path}: {exc}") from exc


def validate_nvidia_gpu_device(
    bdf: str,
    bindable: Sequence[str] | None = None,
    *,
    sys_root: Path = Path("/sys"),
) -> None:
    """Refuse to touch any PCI device that is not an NVIDIA display/compute GPU.

    Verifies `bdf` has `vendor == 0x10de` and PCI `class` in `0x03xxxx` (VGA/3D/Display),
    and when `bindable` is provided verifies every same-slot device to be bound also
    belongs to NVIDIA (`vendor == 0x10de`, e.g. GPU HDA audio / USB-C). Fails closed
    before any driver unbind so a wrong BDF (such as an NVMe boot drive or NIC) can never
    be detached from the host.
    """
    dev_dir = sys_root / "bus/pci/devices" / bdf
    if not dev_dir.exists():
        raise RuntimeError(f"refusing to bind {bdf} to vfio-pci: PCI device does not exist")
    vendor = _read_sysfs_hex(dev_dir / "vendor")
    pci_class = _read_sysfs_hex(dev_dir / "class")
    if vendor != "0x10de" or not pci_class.startswith("0x03"):
        raise RuntimeError(
            f"refusing to bind {bdf} to vfio-pci: not an NVIDIA display/compute GPU "
            f"(vendor={vendor}, class={pci_class}; expected vendor=0x10de, class=0x03xxxx)"
        )
    if bindable is not None:
        for dev in bindable:
            m_dir = sys_root / "bus/pci/devices" / dev
            m_vendor = _read_sysfs_hex(m_dir / "vendor")
            if m_vendor != "0x10de":
                m_class = _read_sysfs_hex(m_dir / "class") if (m_dir / "class").exists() else "?"
                raise RuntimeError(
                    f"refusing to bind {dev} (IOMMU group sibling of {bdf}) to vfio-pci: "
                    f"non-NVIDIA device (vendor={m_vendor}, class={m_class})"
                )


MEDIATED_GUEST_SERIES = "620"
STOCK_MODULES = ("nvidia.ko", "nvidia-uvm.ko")
GUEST_USERSPACE_SONAMES = ("libcuda.so.1", "libnvidia-ml.so.1")
GUEST_LD_LIBRARY_DIRS = (Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/local/cuda/lib64"))


def kmod_version(path: Path) -> str:
    return subprocess.run(["modinfo", "-F", "version", str(path)], text=True, capture_output=True,
                          check=True).stdout.strip()


def local_stock_dir(series: str | None) -> str:
    return f"target/stock-{series or '580'}-kmods"


def host_stock_kmods(kbase: Path, series: str | None) -> list[Tuple[str, Path]] | None:
    """The host's DKMS stock modules to stage, or None to load the local stock modules. A required release
    `series` is met by one of the two or refused before the guest starts."""
    in_series = lambda path: series is None or kmod_version(path).split(".")[0] == series
    host = [resolve_host_kmod_kind(kbase, f"updates/dkms/{name}") for name in STOCK_MODULES]
    if all(src is not None and in_series(src) for _, src in host):
        return host
    local = [ROOT / local_stock_dir(series) / name for name in STOCK_MODULES]
    if series is not None and not all(path.exists() and in_series(path) for path in local):
        raise RuntimeError(f"no stock {series}-series nvidia.ko/nvidia-uvm.ko in updates/dkms or {local_stock_dir(series)}")
    return None


def require_matching_userspace(
    modules_version: str,
    ldconfig: str,
    *,
    search_dirs: Tuple[Path, ...] = GUEST_LD_LIBRARY_DIRS,
) -> None:
    """The guest mounts the host's /usr: its CUDA and NVML libraries must be the release of the guest's modules."""
    for soname in GUEST_USERSPACE_SONAMES:
        selected = next((d / soname for d in search_dirs if (d / soname).exists()), None)
        if selected is None:
            paths = [line.split(" => ")[1] for line in ldconfig.splitlines()
                     if line.strip().startswith(f"{soname} (") and "x86-64" in line]
            if not paths:
                raise RuntimeError(f"no {soname} in the host userspace the guest mounts")
            selected = Path(paths[0])
        version = selected.resolve().name.removeprefix(soname.removesuffix("1"))
        if version != modules_version:
            raise RuntimeError(f"guest userspace {soname} is {version}, guest kernel modules are {modules_version}")


def guest_driver(mediated_vf: bool, requested: str | None) -> str:
    """The guest driver: a mediated VF boots only under the stock driver, which takes the guest vGPU path."""
    if not mediated_vf:
        return requested or "rust"
    if requested == "rust":
        raise ValueError("--mediated-vf needs the stock guest driver: nvidia_rs would boot the VF as a bare PF")
    return "stock"


def require_own_iommu_group(bdf: str, *, sys_root: Path = Path("/sys")) -> None:
    """A mediated VF is handed to QEMU alone, so its IOMMU group must hold only that VF."""
    group = sys_root / "bus/pci/devices" / bdf / "iommu_group/devices"
    members = {p.name for p in group.iterdir()} if group.is_dir() else set()
    if members != {bdf}:
        raise RuntimeError(f"{bdf} needs its own IOMMU group (members: {sorted(members)})")


def validate_not_nvidia_rs_vf(dev: str, sys_root: Path = Path("/sys")) -> None:
    """Refuse a generic vfio-pci bind of a VF whose PF nvidia_rs drives: only nvidia_rs_vfio_pci's probe waits for
    the VF's retirement record to be released."""
    if bound_driver(f"{dev}/physfn", sys_root=sys_root) == "nvidia_rs":
        raise RuntimeError(
            f"refusing to bind {dev} to vfio-pci: it is a VF of an nvidia_rs PF; bind it to nvidia_rs_vfio_pci, "
            "whose probe waits for the VF's retirement"
        )


def check_no_gpu_framebuffer(bdf: str, *, sys_root: Path = Path("/sys")) -> None:
    """Refuse a host framebuffer, which fuser cannot identify as a GPU client."""
    graphics = sys_root / "class/graphics"
    try:
        frames = list(graphics.iterdir())
    except FileNotFoundError:
        return  # A kernel without framebuffer support has no graphics class.
    except OSError as exc:
        raise RuntimeError(f"cannot inspect host framebuffers: {exc}") from exc
    try:
        gpu = (sys_root / "bus/pci/devices" / bdf).resolve(strict=True)
        for fb in frames:
            if not re.fullmatch(r"fb\d+", fb.name):
                continue
            device = fb / "device"
            if not device.is_symlink():
                continue  # Virtual framebuffers need not have a PCI device link.
            if device.resolve(strict=True) == gpu:
                raise RuntimeError(
                    f"refusing to unbind {bdf}: host framebuffer {fb.name} belongs to the GPU; "
                    "release the host display through a verified recovery procedure first"
                )
    except OSError as exc:
        raise RuntimeError(f"cannot resolve framebuffer or GPU device: {exc}") from exc


def validate_vfio_targets(
    bdfs: Sequence[str],
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
    audio_bdfs: dict[str, str] | None = None,
) -> list[list[str]]:
    """Validate every requested GPU and its IOMMU group before mutating any driver binding.

    Returns the list of bindable same-slot device lists (one per BDF) only after all
    requested BDFs (and any separately grouped `--pass-audio` `.1` siblings) pass NVIDIA
    device/class, IOMMU group, sibling-vendor, and active-client checks, so a later invalid
    target never leaves an earlier GPU detached from its host driver.
    """
    plans: list[list[str]] = []
    for bdf in bdfs:
        # Hard safety guard: verify target is an NVIDIA GPU before inspecting or touching sysfs.
        validate_nvidia_gpu_device(bdf, sys_root=sys_root)

        iommu_dir = sys_root / "bus/pci/devices" / bdf / "iommu_group/devices"
        if not iommu_dir.exists():
            raise RuntimeError(f"{bdf} has no IOMMU group (is intel_iommu=on / amd_iommu=on active?)")
        members = validate_iommu_group(bdf, [p.name for p in iommu_dir.iterdir()], sys_root=sys_root)

        # Only the GPU's own same-slot functions get bound to vfio-pci. An upstream PCI
        # bridge validate_iommu_group accepted into the group (e.g. a shared root port) stays
        # on its own driver (normally pcieport); passthrough only needs the GPU's slot.
        bindable = bindable_members(bdf, members)
        validate_nvidia_gpu_device(bdf, bindable, sys_root=sys_root)
        for dev in bindable:
            validate_not_nvidia_rs_vf(dev, sys_root=sys_root)

        # When --pass-audio targets a .1 HDA sibling that sits in its own IOMMU group
        # (e.g., ACS multifunction isolation), fail closed before mutating any GPU binding
        # unless that separate group isolates ONLY the audio function itself and it is
        # already detached from any host audio driver (unbound or on vfio-pci). We never
        # detach unrelated USB-C/UCSI functions or unbind a host-active snd_hda_intel
        # device from a separate IOMMU group.
        aud = (audio_bdfs or {}).get(bdf)
        if aud and aud not in bindable:
            aud_iommu_dir = sys_root / "bus/pci/devices" / aud / "iommu_group/devices"
            if not aud_iommu_dir.exists():
                raise RuntimeError(
                    f"{aud} (audio sibling of {bdf}) has no IOMMU group "
                    "(is intel_iommu=on / amd_iommu=on active?)"
                )
            aud_members = validate_iommu_group(
                aud, [p.name for p in aud_iommu_dir.iterdir()], sys_root=sys_root
            )
            aud_bindable = bindable_members(aud, aud_members)
            if aud_bindable != [aud]:
                extra = [d for d in aud_bindable if d != aud]
                raise RuntimeError(
                    f"refusing --pass-audio for separately grouped {aud}: IOMMU group "
                    f"contains additional same-slot functions {extra} that QEMU does not attach"
                )
            validate_nvidia_gpu_device(bdf, aud_bindable, sys_root=sys_root)
            aud_drv = bound_driver(aud, sys_root=sys_root)
            if aud_drv not in (None, "vfio-pci"):
                raise RuntimeError(
                    f"refusing to unbind separately grouped audio {aud} from host driver "
                    f"'{aud_drv}' (active ALSA clients could hang unbind); bind {aud} to "
                    "vfio-pci manually first or omit --pass-audio"
                )
            bindable.append(aud)

        # Kernel framebuffer clients do not hold /dev/nvidia* and evade fuser.
        # The force flag only bypasses the userspace-client check, not this guard.
        check_no_gpu_framebuffer(bdf, sys_root=sys_root)

        # Check whether any member is still bound to stock `nvidia` while processes hold target GPU nodes.
        if not force_unbind:
            for dev in bindable:
                if bound_driver(dev, sys_root=sys_root) == "nvidia":
                    check_no_active_gpu_clients(dev, sys_root=sys_root)

        plans.append(bindable)
    return plans


def ensure_all_vfio_bound(
    bdfs: Sequence[str],
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
    audio_bdfs: dict[str, str] | None = None,
) -> None:
    plans = validate_vfio_targets(
        bdfs,
        force_unbind=force_unbind,
        sys_root=sys_root,
        audio_bdfs=audio_bdfs,
    )
    separate_audio: set[str] = set()
    for bdf, aud in (audio_bdfs or {}).items():
        gpu_grp = sys_root / "bus/pci/devices" / bdf / "iommu_group/devices"
        if not (gpu_grp / aud).exists():
            separate_audio.add(aud)

    # Bind every validated same-slot member to vfio-pci so VFIO group ownership succeeds.
    for bindable in plans:
        for dev in bindable:
            drv = bound_driver(dev, sys_root=sys_root)
            if drv == "vfio-pci":
                continue
            if drv is not None:
                if dev in separate_audio:
                    raise RuntimeError(
                        f"refusing to unbind separately grouped audio {dev} from host driver "
                        f"'{drv}' (acquired after preflight); bind {dev} to vfio-pci manually "
                        "first or omit --pass-audio"
                    )
                sh(f"echo {dev} | sudo tee /sys/bus/pci/drivers/{drv}/unbind >/dev/null")

            if not (sys_root / "bus/pci/drivers/vfio-pci").exists():
                # The driver directory this bind writes to does not exist until the module is
                # loaded, and a host that has never used passthrough will not have it loaded.
                sh("sudo -n modprobe vfio-pci")
            sh(f"echo vfio-pci | sudo tee /sys/bus/pci/devices/{dev}/driver_override >/dev/null")
            try:
                sh(f"echo {dev} | sudo tee /sys/bus/pci/drivers/vfio-pci/bind >/dev/null")
            except subprocess.CalledProcessError:
                # Writing driver_override can make the driver core bind the device on its own, in
                # which case the explicit bind returns EBUSY even though the device is where we
                # want it. Only re-raise if it really did not end up on vfio-pci.
                if bound_driver(dev, sys_root=sys_root) != "vfio-pci":
                    raise


def ensure_vfio_bound(
    bdf: str,
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
) -> None:
    ensure_all_vfio_bound([bdf], force_unbind=force_unbind, sys_root=sys_root)


def stage_busybox(fs: Path, src: Path | None = None) -> None:
    """Copy busybox into the initramfs and, when it is dynamically linked (Debian's is),
    stage its ELF interpreter and shared libraries too. Without this the kernel cannot exec
    /init and panics with "Failed to execute /init (error -2)".

    `src` is overridable so the staging behaviour is unit-testable without touching the
    host's own busybox."""
    if src is None:
        search_path = os.pathsep.join((os.environ.get("PATH", os.defpath), os.defpath))
        configured = (
            os.environ.get("BUSYBOX")
            or shutil.which("busybox.static", path=search_path)
            or shutil.which("busybox", path=search_path)
        )
        if not configured:
            raise FileNotFoundError("BusyBox not found (set BUSYBOX to its executable)")
        src = Path(configured)
    src = Path(src)
    (fs / "bin").mkdir(parents=True, exist_ok=True)
    dst = fs / "bin/busybox"
    shutil.copy2(src, dst)
    try:
        # ldd localises its "not a dynamic executable" message (e.g. German "Das Programm ist
        # nicht dynamisch gelinkt"); force the C locale so the static-binary check below matches.
        ldd = subprocess.run(
            ["ldd", str(src)],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "LC_ALL": "C", "LANGUAGE": "C"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"failed to inspect busybox dependencies with ldd for {src}: {exc}") from exc
    out = ldd.stdout or ""
    err = ldd.stderr or ""
    combined = f"{out}\n{err}"
    if "not a dynamic executable" in combined or "statically linked" in combined:
        return
    if ldd.returncode != 0:
        raise RuntimeError(
            f"ldd failed while inspecting busybox {src} (exit {ldd.returncode}): {combined.strip()}"
        )
    libs = []
    for line in out.splitlines():
        if "=> not found" in line:
            raise RuntimeError(f"unresolved library required by busybox: {line.strip()}")
        for tok in line.split():
            if tok.startswith("/"):
                libs.append(tok)
    for lib in libs:
        real = Path(lib)
        if not real.exists():
            raise RuntimeError(f"missing library required by busybox: {lib}")
        target = fs / lib.lstrip("/")
        # fs/lib and fs/lib64 are symlinks into usr/, so create the resolved parent.
        Path(os.path.realpath(target.parent)).mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(Path(os.path.realpath(real)), target)


def stock_drm_preload_line(kver: str) -> str:
    """The `insmod drm.ko` that must precede stock `nvidia.ko`.

    Best-effort on purpose: CONFIG_DRM is built in on PVE and several distro kernels, so
    `drm.ko` does not exist there, and a hard `insmod ... && \\` chain aborts the whole stock
    arm before `nvidia.ko` is ever tried."""
    return f"insmod /usr/lib/modules/{kver}/kernel/drivers/gpu/drm/drm.ko 2>/dev/null || true"


def resolve_host_kmod_kind(kbase: Path, rel_ko: str, builtin_lines: Optional[set[str]] = None) -> Tuple[str, Optional[Path]]:
    """Resolves a host kernel module path across `.ko`, `.ko.zst`, `.ko.xz`, `.ko.gz`, or built-in.

    Returns `(kind, path)` where `kind` is one of `"builtin"`, `"raw"`, `"zst"`, `"xz"`, `"gz"`, or `"missing"`.
    """
    if builtin_lines is not None and rel_ko in builtin_lines:
        return "builtin", None
    raw = kbase / rel_ko
    if raw.exists():
        return "raw", raw
    for kind, suffix in (("zst", ".zst"), ("xz", ".xz"), ("gz", ".gz")):
        cand = kbase / (rel_ko + suffix)
        if cand.exists():
            return kind, cand
    return "missing", None


def host_module_load_order(names: Sequence[str], modules_dep: str) -> List[str]:
    """The `modules.dep` paths that load the host modules `names`, each module's dependencies first."""
    entries = {}
    for line in modules_dep.splitlines():
        path, _, needs = line.partition(":")
        entries[Path(path).name.split(".ko")[0].replace("-", "_")] = (path, needs.split())
    order: List[str] = []
    for name in names:
        if name.replace("-", "_") not in entries:
            raise FileNotFoundError(f"Host kernel module {name} is not in modules.dep")
        path, needs = entries[name.replace("-", "_")]
        order += [rel for rel in (*reversed(needs), path) if rel not in order]
    return order


def stage_host_kmod(kind: str, src: Path, dst_ko: Path) -> None:
    """Stages a raw or compressed kernel module as an uncompressed `.ko` inside the initramfs."""
    if kind == "raw":
        shutil.copy2(src, dst_ko)
    elif kind == "gz":
        with gzip.open(src, "rb") as fin, dst_ko.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    elif kind == "xz":
        with lzma.open(src, "rb") as fin, dst_ko.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    elif kind == "zst":
        zstd_bin = shutil.which("zstd") or shutil.which("unzstd")
        if not zstd_bin:
            raise RuntimeError(f"zstd is required to decompress {src}")
        subprocess.run([zstd_bin, "-d", "-q", "-f", str(src), "-o", str(dst_ko)], check=True)
    else:
        raise ValueError(f"unsupported kmod kind: {kind}")


PCI_ID_PROPERTIES = ("device-id", "sub-vendor-id", "sub-device-id")


def find_audio_sibling_bdf(bdf: str, sys_root: Path = Path("/sys")) -> Optional[str]:
    """Return the validated same-slot NVIDIA HD Audio (.1) sibling BDF, if present."""
    if not bdf.endswith(".0"):
        return None
    sib = f"{bdf[:-2]}.1"
    dev_dir = sys_root / "bus/pci/devices" / sib
    if not dev_dir.exists():
        return None
    try:
        vendor = _read_sysfs_hex(dev_dir / "vendor")
        pci_class = _read_sysfs_hex(dev_dir / "class")
    except RuntimeError:
        return None
    if vendor == "0x10de" and pci_class.startswith("0x0403"):
        return sib
    return None


def build_vfio_device_arg(
    bdf: str,
    bus: str,
    *,
    rombar_off: bool = False,
    romfile: Optional[str] = None,
    addr: Optional[str] = None,
    multifunction: bool = False,
    pci_ids: dict[str, int] | None = None,
) -> str:
    """Constructs the QEMU `-device vfio-pci,...` argument."""
    parts = ["vfio-pci", f"host={bdf}", f"bus={bus}"]
    if addr:
        parts.append(f"addr={addr}")
    if multifunction:
        parts.append("multifunction=on")
    if rombar_off:
        parts.append("rombar=0")
    if romfile:
        parts.append(f"romfile={romfile.replace(',', ',,')}")
    if pci_ids:
        parts.extend(f"x-pci-{name}={value:#06x}" for name, value in pci_ids.items())
    return ",".join(parts)


def evaluate_clean_unload(driver: str, serial_log: str) -> bool:
    """Checks whether the guest driver unloaded cleanly across GV100, Maxwell/Pascal, and GSP-RM."""
    if any(tok in serial_log for tok in ("BUG:", "Oops:", "Kernel panic")):
        return False
    if driver != "rust":
        return True
    for bad in (
        "unload: falcon reset failed",
        "unload: GSP mailbox0",
        "unload: BAR0 reads all-ones",
        "GSP-RM not confirmed stopped",
    ):
        if bad in serial_log:
            return False
    if "NV_RS_VFIO_RMMOD_OK" not in serial_log:
        return False
    # Only enforce GV100 GR teardown sentinel `4752001a 00000000` when GV100 GR bring-up ran.
    if "bringup note 475200" in serial_log:
        return "4752001a 00000000" in serial_log
    return True


def build_initramfs(guest_cmd: str, extra_modparams: str, driver: str, out_dir: Path, initramfs_path: Path, mount_block: str = "", stage_virtio: bool = False, stock_series: str | None = None) -> None:
    fs = out_dir / "root"
    if fs.exists():
        shutil.rmtree(fs)
    for d in ("bin", "dev", "etc", "proc", "sys", "tmp", "usr", "repo", "run", "kmods"):
        (fs / d).mkdir(parents=True, exist_ok=True)
    for link_name, target in (("lib", "usr/lib"), ("lib64", "usr/lib64"), ("sbin", "usr/sbin")):
        (fs / link_name).symlink_to(target)

    stage_busybox(fs)
    shutil.copy2("/etc/ld.so.cache", fs / "etc/ld.so.cache")

    kver = os.uname().release
    kbase = Path(f"/lib/modules/{kver}")
    builtin_file = kbase / "modules.builtin"
    builtin_lines = set(builtin_file.read_text().splitlines()) if builtin_file.exists() else set()
    staged_kmods: List[str] = []
    for mod_name, rel, required in KMODS_ORDER:
        kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
        if kind == "builtin":
            continue
        if kind == "missing" or src is None:
            if required:
                raise FileNotFoundError(
                    f"Missing host kernel module: {kbase / rel} (also checked .zst/.xz/.gz/builtin)"
                )
            continue
        ko_name = f"{mod_name}.ko"
        stage_host_kmod(kind, src, fs / "kmods" / ko_name)
        staged_kmods.append(ko_name)
    if driver == "stock":
        for mod_name, rel in STOCK_KMODS:
            kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
            if kind not in ("builtin", "missing") and src is not None:
                ko_name = f"{mod_name}.ko"
                stage_host_kmod(kind, src, fs / "kmods" / ko_name)
                staged_kmods.append(ko_name)
    else:
        depends = subprocess.run(["modinfo", "-F", "depends", str(ROOT / "kernel-open/nvidia_rs.ko")],
                                 capture_output=True, text=True, check=True).stdout.strip().split(",")
        for rel in host_module_load_order([name for name in depends if name], (kbase / "modules.dep").read_text()):
            ko_name = Path(rel).name.split(".ko")[0] + ".ko"
            stage_host_kmod(*resolve_host_kmod_kind(kbase, rel.split(".ko")[0] + ".ko"), fs / "kmods" / ko_name)
            staged_kmods.append(ko_name)
    if stage_virtio:
        # --extra-blk: the guest needs virtio_blk (and its deps) before it can mount the disk.
        # Absent on kernels that build these in, which is why each is best-effort.
        for mod_name, rel in OPTIONAL_KMODS:
            kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
            if kind not in ("builtin", "missing") and src is not None:
                stage_host_kmod(kind, src, fs / "kmods" / f"{mod_name}.ko")

    kmod_insmod_lines = "\n".join(f"insmod /kmods/{name}" for name in staged_kmods)

    if driver == "stock":
        stock_paths = host_stock_kmods(kbase, stock_series)
        stock_dir = f"/repo/{local_stock_dir(stock_series)}"
        if stock_series is not None:
            nvidia_ko = stock_paths[0][1] if stock_paths else ROOT / local_stock_dir(stock_series) / "nvidia.ko"
            ldconfig = subprocess.run(["ldconfig", "-p"], text=True, capture_output=True, check=True).stdout
            require_matching_userspace(kmod_version(nvidia_ko), ldconfig)
        if stock_paths:
            for name, (kind, src) in zip(STOCK_MODULES, stock_paths, strict=True):
                stage_host_kmod(kind, src, fs / "kmods" / name)
            stock_dir = "/kmods"
        load_block = f"""
STOCK_DIR="{stock_dir}"
{stock_drm_preload_line(kver)}
insmod "$STOCK_DIR/nvidia.ko" {extra_modparams} && \\
insmod "$STOCK_DIR/nvidia-uvm.ko" && \\
echo "NV_RS_VFIO_INSMOD_OK $GPU_BDFS stock" || {{ echo "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS stock"; dmesg | tail -n 40; poweroff -f; }}
mknod -m 666 /dev/nvidiactl c 195 255 2>/dev/null || true
i=0
while [ "$i" -lt "$GPU_COUNT" ]; do
    mknod -m 666 "/dev/nvidia$i" c 195 "$i" 2>/dev/null || true
    i=$((i + 1))
done
UVM_MAJ=$(awk '$2=="nvidia-uvm"{{print $1}}' /proc/devices)
[ -n "$UVM_MAJ" ] && mknod -m 666 /dev/nvidia-uvm c "$UVM_MAJ" 0 2>/dev/null || true
"""
        unload_block = """
rmmod nvidia_uvm 2>/dev/null || true
if rmmod nvidia; then echo "NV_RS_VFIO_RMMOD_OK"; else echo "NV_RS_VFIO_RMMOD_FAIL"; fi
"""
    else:
        load_block = f"""
if insmod /repo/kernel-open/nvidia_rs.ko pci_target="$GPU_BDFS" runtime_engines=1 {extra_modparams}; then
    echo "NV_RS_VFIO_INSMOD_OK $GPU_BDFS"
else
    echo "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS"
    dmesg | tail -n 40
    poweroff -f
fi

# Expose standalone /dev/nvidia* character device nodes + /proc/driver/nvidia/params + /sys/module/nvidia*/initstate
touch /dev/nvidiactl /dev/nvidia-uvm
mount --bind /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
mount --bind /dev/nvidia-rs-uvm /dev/nvidia-uvm
ln -sf ../nvidiactl /dev/char/195:255
if [ -e /dev/nvidia-rs-modeset ]; then
    touch /dev/nvidia-modeset
    mount --bind /dev/nvidia-rs-modeset /dev/nvidia-modeset
    ln -sf ../nvidia-modeset /dev/char/195:254
fi
i=0
while [ "$i" -lt "$GPU_COUNT" ]; do
    if [ -e "/dev/nvidia-rs-rmapi-gpu$i" ]; then
        touch "/dev/nvidia$i"
        mount --bind "/dev/nvidia-rs-rmapi-gpu$i" "/dev/nvidia$i"
        ln -sf "../nvidia$i" "/dev/char/195:$i"
    fi
    i=$((i + 1))
done

mkdir -p /tmp/proc_driver/nvidia/gpus
for bdf in $GPU_BDF_LIST; do
    mkdir -p "/tmp/proc_driver/nvidia/gpus/$bdf"
done
printf 'ModifyDeviceFiles: 0\\nDeviceFileUID: 0\\nDeviceFileGID: 0\\nDeviceFileMode: 438\\n' > /tmp/proc_driver/nvidia/params
mount --bind /tmp/proc_driver /proc/driver

mkdir -p /tmp/sys_module/nvidia /tmp/sys_module/nvidia_uvm
echo live > /tmp/sys_module/nvidia/initstate
echo live > /tmp/sys_module/nvidia_uvm/initstate
mount --bind /tmp/sys_module /sys/module
"""
        unload_block = """
for bdf in $GPU_BDF_LIST; do
    echo "$bdf" > /sys/bus/pci/drivers/nvidia_rs/unbind 2>/dev/null || true
done
if rmmod nvidia_rs; then
    dmesg -n 1 2>/dev/null || true
    printf '\\nNV_RS_VFIO_RMMOD_OK\\n'
else
    dmesg -n 1 2>/dev/null || true
    printf '\\nNV_RS_VFIO_RMMOD_FAIL\\n'
fi
"""

    init_script = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /dev/pts /dev/shm /dev/char /tmp
mount -t devpts devpts /dev/pts
mount -t tmpfs -o mode=1777 tmpfs /dev/shm
mount -t tmpfs tmpfs /tmp

echo "NV_RS_VFIO_BOOT_OK"
{kmod_insmod_lines}

mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hostusr /usr
{mount_block}
mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 repo /repo
export PATH="/bin:/usr/bin:/usr/sbin"
export LD_LIBRARY_PATH="{":".join(str(d) for d in GUEST_LD_LIBRARY_DIRS)}"

echo "NV_RS_VFIO_PCI_DEVICES:"
ls -la /sys/bus/pci/devices/
GPU_BDF=""
GPU_BDFS=""
GPU_BDF_LIST=""
GPU_COUNT=0
for p in /sys/bus/pci/devices/*; do
    v=$(cat "$p/vendor" 2>/dev/null || true)
    d=$(cat "$p/device" 2>/dev/null || true)
    c=$(cat "$p/class" 2>/dev/null || true)
    case "$c" in
        0x03*) ;;
        *) continue ;;
    esac
    if [ "$v" = "0x10de" ]; then
        bdf=$(basename "$p")
        if [ -z "$GPU_BDF" ]; then
            GPU_BDF="$bdf"
            GPU_BDFS="$bdf"
        else
            GPU_BDFS="$GPU_BDFS,$bdf"
        fi
        GPU_BDF_LIST="$GPU_BDF_LIST $bdf"
        GPU_COUNT=$((GPU_COUNT + 1))
        echo "NV_RS_VFIO_FOUND_GPU $bdf vendor=$v device=$d class=$c index=$((GPU_COUNT - 1))"
    fi
done

if [ "$GPU_COUNT" -eq 0 ]; then
    echo "NV_RS_VFIO_ERROR no_nvidia_gpu_found"
    poweroff -f
fi
{load_block}
echo "NV_RS_VFIO_RUN_START"
{guest_cmd}
RC=$?
echo "NV_RS_VFIO_RUN_END rc=$RC"
{unload_block}
dmesg | grep -E 'unload: (falcon reset failed|GSP mailbox0|BAR0 reads all-ones)|GSP-RM not confirmed stopped|4752001a|BUG:|Oops:|Kernel panic' || true
dmesg | grep -E 'nvidia_rs|ga10x|NVRM|4752001a|BUG|Oops' | tail -n 120
sync
poweroff -f
"""
    init_path = fs / "init"
    init_path.write_text(init_script)
    init_path.chmod(0o755)
    sh(f"(cd {fs} && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > {initramfs_path})")


DEFAULT_PHYS_BITS_LIMIT = 39
DEFAULT_GUEST_CPU = f"host,host-phys-bits=on,host-phys-bits-limit={DEFAULT_PHYS_BITS_LIMIT}"


def _bar_sizes(bdf: str, sysfs: str) -> Iterable[int]:
    for line in Path(sysfs, bdf, "resource").read_text().splitlines()[:6]:
        start, end = (int(v, 16) for v in line.split()[:2])
        if end > start:
            yield end - start + 1


def hole64_gb_for(bdfs: list[str], *, sysfs: str = "/sys/bus/pci/devices") -> int:
    """Size in GiB of the guest 64-bit PCI hole: at least 64 GiB per GPU, and at least twice the
    sum of the GPUs' BAR sizes, rounded up to a power of two, so that each BAR fits at its
    natural alignment. A 128 GiB BAR1 (RTX PRO 6000 Blackwell Server Edition) needs 512 GiB."""
    floor = max(64, 64 * len(bdfs))
    total = 0
    for bdf in bdfs:
        try:
            for size in _bar_sizes(bdf, sysfs):
                total += size
        except (OSError, ValueError):
            continue
    need = 1 << max(0, (2 * total - 1).bit_length() - 30) if total else 0
    return max(floor, need)


def use_pcie_switch(bdfs: list[str], *, sysfs: str = "/sys/bus/pci/devices") -> bool:
    """SeaBIOS misplaces a 128 GiB BAR behind the x3130 switch, so guests with a GPU BAR
    larger than 64 GiB get one root port per GPU. A 64 GiB BAR1 (A100 40 GB) keeps the switch."""
    if len(bdfs) < 2:
        return False
    for bdf in bdfs:
        try:
            largest = max(_bar_sizes(bdf, sysfs), default=0)
        except (OSError, ValueError):
            continue
        if largest > (64 << 30):
            return False
    return True


def required_guest_phys_bits(*, ram_mb: int = 4096, hole64_gb: int = 64) -> int:
    """Minimum guest physical address width needed for RAM + aligned 64-bit PCI hole.

    Clamped to at least 39 bits (512 GiB) so single/small-GPU guests fit inside a 39-bit
    host DMAR aperture, while expanding automatically for large multi-GPU guests (e.g.
    8 GPUs -> 512 GiB PCI hole + 16 GiB RAM -> 40 bits / 1024 GiB)."""
    ram_gb = (max(0, ram_mb) + 1023) // 1024
    hole = max(0, hole64_gb)
    if hole > 0:
        # QEMU aligns the 64-bit PCI hole above guest RAM + 4 GiB low MMIO.
        hole_base = ((ram_gb + 4 + hole - 1) // hole) * hole
        top_gb = hole_base + hole
    else:
        top_gb = max(1, ram_gb + 4)
    bits = 30 + (top_gb - 1).bit_length()
    return max(DEFAULT_PHYS_BITS_LIMIT, bits)


def host_iommu_aperture_bits(bdfs: Iterable[str] = (), *, sys_class: str = "/sys/class/iommu",
                             sysfs: str = "/sys/bus/pci/devices") -> Optional[int]:
    """Return the minimum Intel VT-d aperture width of the units that own `bdfs`. AMD hosts
    return None and are not checked."""
    links = [Path(sysfs, bdf, "iommu") for bdf in bdfs]
    # Without an iommu link for every device the owners are unknown, so every unit counts.
    owners = {link.resolve().name for link in links} if links and all(link.exists() for link in links) else None
    widths = []
    for cap_path in Path(sys_class).glob("dmar*/intel-iommu/cap"):
        if owners is not None and cap_path.parent.parent.name not in owners:
            continue
        try:
            cap = int(cap_path.read_text(encoding="ascii").strip(), 16)
        except (OSError, ValueError):
            continue
        widths.append(((cap >> 16) & 0x3f) + 1)
    return min(widths, default=None)


def check_host_aperture(guest_bits: int, bdfs: Iterable[str] = (), *, sys_class: str = "/sys/class/iommu",
                        sysfs: str = "/sys/bus/pci/devices") -> None:
    aperture = host_iommu_aperture_bits(bdfs, sys_class=sys_class, sysfs=sysfs)
    if aperture is not None and guest_bits > aperture:
        raise RuntimeError(
            f"The {guest_bits}-bit guest RAM plus 64-bit PCI window does not fit the "
            f"{aperture}-bit host IOMMU aperture, so every BAR map would fail with "
            "VFIO_MAP_DMA EINVAL. Use fewer GPUs, lower NV_RS_VM_RAM_MB, or set "
            "NV_RS_VM_CPU to override."
        )


def guest_cpu(*, ram_mb: int = 4096, hole64_gb: int = 64) -> str:
    """Guest CPU model for the FW/VM.

    The physical address width is clamped to the host IOMMU aperture by default (39 bits
    for single/small-GPU guests), expanding only when the requested RAM + 64-bit PCI
    window requires more address space (such as 8-GPU guests). With host-phys-bits=on
    alone, q35 places the GPU's 64-bit BARs far above the aperture a 39-bit DMAR
    advertises, and every BAR map then fails with `VFIO_MAP_DMA ... EINVAL`.
    `phys-bits=39` is not a substitute: QEMU only warns about the mismatch and leaves the
    64-bit hole where it was. Override with NV_RS_VM_CPU."""
    override = os.environ.get("NV_RS_VM_CPU")
    if override is not None:
        return override
    limit_bits = required_guest_phys_bits(ram_mb=ram_mb, hole64_gb=hole64_gb)
    return f"host,host-phys-bits=on,host-phys-bits-limit={limit_bits}"


def build_qemu_cmd(
    bdfs: list[str],
    *,
    ram_mb: int,
    hole64_gb: int,
    root: Path,
    extra_args: list[str],
    vmlinuz: Path,
    initramfs: Path,
    cpu: str | None = None,
    rombar_off: bool = False,
    romfile: Optional[str] = None,
    pcie_switch: bool = True,
    pci_ids: dict[str, int] | None = None,
    audio_bdfs: Optional[dict[str, str]] = None,
) -> list[str]:
    """Assemble the QEMU argument list. Pure (no syscalls) so the shape is unit-testable."""
    qemu_cmd = [
        "sudo", "-n", "qemu-system-x86_64",
        "-machine", "q35,accel=kvm",
        "-cpu", cpu or guest_cpu(ram_mb=ram_mb, hole64_gb=hole64_gb),
        "-m", str(ram_mb),
        "-smp", "4",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-nic", "none",
        "-global", f"q35-pcihost.pci-hole64-size={hole64_gb}G",
    ]
    if len(bdfs) >= 2 and pcie_switch:
        # Place the VFIO devices behind a common virtual PCIe switch so
        # direct PCIe BAR1 P2P is supported across every GPU pair in stock & Rust drivers.
        qemu_cmd += [
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "x3130-upstream,id=sw_up,bus=rp0",
        ]
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            bus = f"sw_dn{idx}"
            aud = audio_bdfs.get(bdf) if audio_bdfs else None
            qemu_cmd += [
                "-device", f"xio3130-downstream,id={bus},bus=sw_up,slot={slot},chassis={slot + 1}",
                "-device", build_vfio_device_arg(
                    bdf, bus, rombar_off=rombar_off, romfile=romfile,
                    addr="00.0" if aud else None, multifunction=bool(aud),
                    pci_ids=pci_ids,
                ),
            ]
            if aud:
                qemu_cmd += ["-device", build_vfio_device_arg(aud, bus, addr="00.1")]
    else:
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            bus = f"rp{idx}"
            aud = audio_bdfs.get(bdf) if audio_bdfs else None
            qemu_cmd += [
                "-device", f"pcie-root-port,id={bus},slot={slot},chassis={slot}",
                "-device", build_vfio_device_arg(
                    bdf, bus, rombar_off=rombar_off, romfile=romfile,
                    addr="00.0" if aud else None, multifunction=bool(aud),
                    pci_ids=pci_ids,
                ),
            ]
            if aud:
                qemu_cmd += ["-device", build_vfio_device_arg(aud, bus, addr="00.1")]
    qemu_cmd += [
        "-virtfs", f"local,path={root},mount_tag=repo,security_model=none,readonly=on",
        "-virtfs", "local,path=/usr,mount_tag=hostusr,security_model=none,readonly=on",
        *extra_args,
        "-kernel", str(vmlinuz),
        "-initrd", str(initramfs),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc",
    ]
    return qemu_cmd


def resume_with_profile(listener: socket.socket, active_profile: Path, expected: str, deadline: float) -> None:
    def remaining() -> float:
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError("QEMU profile handshake deadline expired")
        return budget

    listener.settimeout(remaining())
    connection, _ = listener.accept()
    with connection, connection.makefile("rwb") as qmp:
        def receive() -> dict:
            connection.settimeout(remaining())
            line = qmp.readline()
            if not line:
                raise RuntimeError("QEMU disconnected from its QMP monitor")
            return json.loads(line)

        if "QMP" not in receive():
            raise RuntimeError("QEMU did not start its QMP monitor")

        def execute(command: str) -> dict:
            connection.settimeout(remaining())
            qmp.write(json.dumps({"execute": command}).encode() + b"\n")
            qmp.flush()
            while "return" not in (response := receive()):
                if "error" in response:
                    raise RuntimeError(f"QEMU rejected {command}: {response['error']['desc']}")
            return response["return"]

        execute("qmp_capabilities")
        if execute("query-status").get("status") != "prelaunch":
            raise RuntimeError("QEMU did not pause before guest execution")
        if active_profile.read_text(encoding="ascii").strip() != expected:
            raise RuntimeError("The opened VF has a different profile generation")
        execute("cont")


def _signal_process_group(pid: int, sig: signal.Signals, use_sudo: bool) -> None:
    """Signal every process in `pid`'s process group, falling back to `sudo -n kill`
    when the group is root-owned (e.g. QEMU launched through `sudo -n`)."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return
    except PermissionError:
        if use_sudo:
            try:
                subprocess.run(
                    ["sudo", "-n", "kill", f"-{int(sig)}", "--", f"-{pid}"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
    except OSError:
        pass


def run_qemu_streaming(
    cmd: Sequence[str],
    log_out: Path,
    timeout: float,
    *,
    profile: tuple[Path, str] | None = None,
) -> Tuple[str, Optional[int], bool]:
    """Run QEMU and stream stdout+stderr directly to `log_out` with fsync so guest dmesg
    survives a mid-VM host panic or power loss. A reader drains the pipe from the moment
    QEMU starts until it exits, so QEMU never blocks on output during the QMP handshake or
    the run. The reader is always joined once QEMU is gone, and a failure persisting the
    log stops QEMU and is raised to the caller."""
    log_out.parent.mkdir(parents=True, exist_ok=True)
    chunks: List[bytes] = []
    timed_out = False
    use_sudo = bool(cmd) and Path(cmd[0]).name == "sudo"
    with ExitStack() as stack:
        listener = None
        if profile is not None:
            directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="nvrs-qmp-"))
            endpoint = str(Path(directory) / "qmp")
            listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            listener.bind(endpoint)
            listener.listen(1)
            cmd = [*cmd, "-S", "-qmp", f"unix:{endpoint},server=off"]
        log_f = stack.enter_context(log_out.open("wb", buffering=0))
        proc: subprocess.Popen[bytes] | None = None
        output = None

        def _write_all(buf: bytes) -> None:
            view = memoryview(buf)
            while view:
                written = log_f.write(view)
                if not written:
                    raise OSError("short write (0 bytes) persisting QEMU serial log")
                view = view[written:]
            os.fsync(log_f.fileno())

        def _stop() -> None:
            if proc is None:
                return
            restore_handlers: list[tuple[signal.Signals, object]] = []
            if threading.current_thread() is threading.main_thread():
                for handled_sig in (signal.SIGINT, signal.SIGTERM):
                    restore_handlers.append((handled_sig, signal.signal(handled_sig, signal.SIG_IGN)))
            try:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if proc.poll() is not None:
                        break
                    _signal_process_group(proc.pid, sig, use_sudo)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                # Ensure no surviving descendant (e.g. QEMU under sudo) keeps the stdout
                # pipe or VFIO device open after the direct wrapper process exits.
                _signal_process_group(proc.pid, signal.SIGKILL, use_sudo)
            finally:
                for handled_sig, previous in restore_handlers:
                    signal.signal(handled_sig, previous)

        try:
            pgrp_kwargs: dict[str, object] = (
                {"process_group": 0} if sys.version_info >= (3, 11) else {"preexec_fn": os.setpgrp}
            )
            proc = subprocess.Popen(
                list(cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **pgrp_kwargs,
            )
            deadline = time.monotonic() + timeout
            assert proc.stdout is not None
            fd = proc.stdout.fileno()

            def _pump() -> None:
                try:
                    while data := os.read(fd, 4096):
                        chunks.append(data)
                        _write_all(data)
                except BaseException:
                    _signal_process_group(proc.pid, signal.SIGKILL, use_sudo)
                    raise

            reader = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="qemu-output"))
            output = reader.submit(_pump)
            if profile is not None and listener is not None:
                try:
                    resume_with_profile(listener, *profile, min(deadline, time.monotonic() + 30.0))
                except (OSError, RuntimeError, ValueError):
                    _stop()
                    raise
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            _stop()
            try:
                if output is not None:
                    output.result()
            finally:
                if proc is not None and proc.stdout is not None:
                    proc.stdout.close()
        rc = None if timed_out else proc.returncode
    return b"".join(chunks).decode(errors="replace"), rc, timed_out


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_self_check() -> int:
    """Offline unit test suite verifying VFIO runner helpers without touching any GPU (-O safe)."""
    # 0. A mediated VF must be alone in its IOMMU group.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        group = root / "bus/pci/devices/0000:01:00.4/iommu_group/devices"
        group.mkdir(parents=True)
        (group / "0000:01:00.4").touch()
        require_own_iommu_group("0000:01:00.4", sys_root=root)
        (group / "0000:01:00.5").touch()
        try:
            require_own_iommu_group("0000:01:00.4", sys_root=root)
            _check(False, "shared VF group accepted")
        except RuntimeError:
            pass
    # 0b. A failed profile handshake keeps what QEMU printed before it stopped.
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serial.log"
        fake_qemu = ["sh", "-c", "echo 'qemu: profile refused' >&2; sleep 5", "qemu"]
        try:
            run_qemu_streaming(fake_qemu, log, 1.0, profile=(Path(tmp) / "active", "0 0 0 x"))
            _check(False, "handshake without QMP accepted")
        except OSError:
            pass
        _check("qemu: profile refused" in log.read_text(), "QEMU diagnostics lost on handshake failure")
    # 0c. QEMU output is drained while the runner waits for QMP: more than a pipe holds before it connects.
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "serial.log"
        active = Path(tmp) / "active"
        active.write_text("0 0 0 x\n", encoding="ascii")
        flood = 1 << 20
        fake_qemu = [sys.executable, "-c", f"""
import json, socket, sys
sys.stdout.buffer.write(b"q" * {flood})
sys.stdout.flush()
qmp = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
qmp.connect(sys.argv[sys.argv.index("-qmp") + 1].removeprefix("unix:").split(",")[0])
stream = qmp.makefile("rwb")
replies = {{"qmp_capabilities": {{}}, "query-status": {{"status": "prelaunch"}}, "cont": {{}}}}
stream.write(json.dumps({{"QMP": {{}}}}).encode() + b"\\n")
stream.flush()
for line in stream:
    command = json.loads(line)["execute"]
    stream.write(json.dumps({{"return": replies[command]}}).encode() + b"\\n")
    stream.flush()
    if command == "cont":
        break
print("resumed")
"""]
        started = time.monotonic()
        out, rc, timed_out = run_qemu_streaming(fake_qemu, log, 20.0, profile=(active, "0 0 0 x"))
        _check(rc == 0 and not timed_out and out.endswith("resumed\n"), "QMP handshake blocked on a full output pipe")
        _check(out.count("q") == flood and time.monotonic() - started < 10.0, "QEMU output lost or drained late")
    # 0d. A log that cannot be written stops QEMU and fails the run instead of returning a partial result.
    if Path("/dev/full").exists():
        started = time.monotonic()
        try:
            run_qemu_streaming(["sh", "-c", "echo qemu; sleep 10"], Path("/dev/full"), 20.0)
            _check(False, "unwritable serial log accepted")
        except OSError:
            pass
        _check(time.monotonic() - started < 10.0, "QEMU kept running after its log failed")
    # 0e. The rust arm stages nvidia_rs.ko's host module dependencies, each one's own dependencies first.
    modules_dep = "\n".join([
        "kernel/drivers/iommu/iommufd/iommufd.ko.zst: kernel/drivers/vfio/iova_bitmap.ko.zst",
        "kernel/drivers/vfio/iova_bitmap.ko.zst:",
        "kernel/fs/netfs/netfs.ko.zst:",
    ])
    _check(host_module_load_order(["iommufd"], modules_dep)
           == ["kernel/drivers/vfio/iova_bitmap.ko.zst", "kernel/drivers/iommu/iommufd/iommufd.ko.zst"],
           "module dependencies load first")
    _check(host_module_load_order(["iova-bitmap", "iommufd"], modules_dep)
           == ["kernel/drivers/vfio/iova_bitmap.ko.zst", "kernel/drivers/iommu/iommufd/iommufd.ko.zst"],
           "a module shared by two dependencies loads once")
    try:
        host_module_load_order(["absent"], modules_dep)
        _check(False, "a dependency missing from modules.dep must be reported")
    except FileNotFoundError:
        pass
    # 0f. The guest boots the host's kernel image, wherever the distribution installs it.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            host_kernel_image("6.1.0-1", root, Path.exists)
            _check(False, "a missing kernel image must be reported")
        except FileNotFoundError:
            pass
        (root / "boot").mkdir()
        (root / "boot/vmlinuz-6.1.0-1").touch()
        _check(
            host_kernel_image("6.1.0-1", root, Path.exists) == root / "boot/vmlinuz-6.1.0-1",
            "kernel image in /boot",
        )
        (root / "lib/modules/6.1.0-1").mkdir(parents=True)
        (root / "lib/modules/6.1.0-1/vmlinuz").touch()
        _check(
            host_kernel_image("6.1.0-1", root, Path.exists) == root / "lib/modules/6.1.0-1/vmlinuz",
            "kernel image by module dir",
        )
        hidden = root / "boot/vmlinuz-6.1.0-2"
        _check(
            host_kernel_image("6.1.0-2", root, lambda p: p == hidden) == hidden,
            "kernel image found by a privileged lookup",
        )
    # 1. IOMMU group validation: single-device V100 and consumer multifunction GPU pass; unrelated fails.
    _check(validate_iommu_group("0000:b3:00.0", ["0000:b3:00.0"]) == ["0000:b3:00.0"], "single V100 group")
    _check(
        validate_iommu_group(
            "0000:01:00.0",
            ["0000:01:00.1", "0000:01:00.0", "0000:01:00.2", "0000:01:00.3"],
        ) == ["0000:01:00.0", "0000:01:00.1", "0000:01:00.2", "0000:01:00.3"],
        "multifunction consumer GPU group",
    )
    try:
        validate_iommu_group("0000:01:00.0", ["0000:01:00.0", "0000:02:00.0"])
        raise AssertionError("expected unrelated PCI device in IOMMU group to fail")
    except RuntimeError:
        pass

    # 1b. The GPU's own upstream PCI-to-PCI bridge (the root port, found as the parent of
    # the GPU's BDF in sysfs) sharing the group is accepted; a non-bridge device, and a
    # bridge that is NOT that specific parent, on a different slot are both still refused.
    # bindable_members() must never include the accepted bridge.
    with tempfile.TemporaryDirectory() as td:
        sys_root = Path(td)
        pci_root = sys_root / "devices/pci0000:00"
        real_parent = pci_root / "0000:00:01.0"
        gpu_dir = real_parent / "0000:01:00.0"
        gpu_dir.mkdir(parents=True)
        (real_parent / "class").write_text("0x060400\n")
        bus_devices = sys_root / "bus/pci/devices"
        bus_devices.mkdir(parents=True)
        gpu_fn1_dir = real_parent / "0000:01:00.1"
        gpu_fn1_dir.mkdir()
        (bus_devices / "0000:00:01.0").symlink_to(real_parent)
        (bus_devices / "0000:01:00.0").symlink_to(gpu_dir)
        (bus_devices / "0000:01:00.1").symlink_to(gpu_fn1_dir)

        _check(
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            ) == ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
            "GPU's own upstream root-port bridge accepted alongside its slot",
        )
        _check(
            bindable_members(
                "0000:01:00.0", ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"]
            ) == ["0000:01:00.0", "0000:01:00.1"],
            "bindable_members never includes the accepted bridge",
        )

        # A different bridge, same class, elsewhere on the bus -- NOT 0000:01:00.0's parent.
        other_bridge = pci_root / "0000:00:03.0"
        other_bridge.mkdir(parents=True)
        (other_bridge / "class").write_text("0x060400\n")
        (bus_devices / "0000:00:03.0").symlink_to(other_bridge)
        try:
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:03.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            )
            raise AssertionError("expected an unrelated bridge (not the GPU's parent) to still fail")
        except RuntimeError:
            pass

        other = pci_root / "0000:02:00.0"
        other.mkdir(parents=True)
        (other / "class").write_text("0x020000\n")  # Ethernet controller, not a bridge
        (bus_devices / "0000:02:00.0").symlink_to(other)
        try:
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:02:00.0"],
                sys_root=sys_root,
            )
            raise AssertionError("expected non-bridge unrelated device to still fail")
        except RuntimeError:
            pass

    # 2. QEMU vfio-pci device argument generation with --rombar-off and --romfile.
    _check(build_vfio_device_arg("0000:01:00.0", "rp0") == "vfio-pci,host=0000:01:00.0,bus=rp0", "basic vfio arg")
    _check(
        build_vfio_device_arg("0000:01:00.0", "rp0", rombar_off=True)
        == "vfio-pci,host=0000:01:00.0,bus=rp0,rombar=0",
        "rombar=0 arg",
    )
    _check(
        build_vfio_device_arg("0000:01:00.0", "sw_dn0", rombar_off=True, romfile="/tmp/vbios.rom")
        == "vfio-pci,host=0000:01:00.0,bus=sw_dn0,rombar=0,romfile=/tmp/vbios.rom",
        "romfile arg",
    )
    _check(
        build_vfio_device_arg("0000:01:00.0", "rp0", romfile="/tmp/gpu,backup.rom")
        == "vfio-pci,host=0000:01:00.0,bus=rp0,romfile=/tmp/gpu,,backup.rom",
        "comma-escaped romfile arg",
    )

    # 3. Clean unload verification across GV100, Maxwell/Pascal, GSP-RM, and shutdown/Oops errors.
    _check(
        evaluate_clean_unload("rust", "bringup note 47520001\nbringup note 4752001a 00000000\nNV_RS_VFIO_RMMOD_OK"),
        "GV100 clean unload",
    )
    _check(
        not evaluate_clean_unload("rust", "bringup note 47520001\nNV_RS_VFIO_RMMOD_OK"),
        "GV100 missing teardown sentinel must fail",
    )
    _check(
        evaluate_clean_unload("rust", "Pascal GP102 ready\nNV_RS_VFIO_RMMOD_OK"),
        "Maxwell/Pascal clean unload without GV100 sentinel",
    )
    _check(
        check_clean_unload("Pascal GP102 ready\nNV_RS_VFIO_RMMOD_OK", "rust"),
        "check_clean_unload delegates to unified evaluate_clean_unload",
    )
    _check(
        not evaluate_clean_unload("rust", "ga10x: GSP-RM up\nunload: falcon reset failed\nNV_RS_VFIO_RMMOD_OK"),
        "GSP shutdown error must fail",
    )
    _check(
        not evaluate_clean_unload("rust", "GSP-RM up\nBUG: unable to handle\nNV_RS_VFIO_RMMOD_OK"),
        "kernel BUG must fail",
    )

    # 4. Compressed & built-in kmod resolution + staging.
    with tempfile.TemporaryDirectory() as td:
        kbase = Path(td)
        (kbase / "kernel/net/9p").mkdir(parents=True)
        gz_src = kbase / "kernel/net/9p/9pnet.ko.gz"
        with gzip.open(gz_src, "wb") as f:
            f.write(b"\x7fELFfake-kmod")
        kind, src = resolve_host_kmod_kind(kbase, "kernel/net/9p/9pnet.ko", set())
        _check(kind == "gz" and src == gz_src, "gz kmod resolution")
        out_ko = kbase / "9pnet.ko"
        stage_host_kmod(kind, src, out_ko)
        _check(out_ko.read_bytes() == b"\x7fELFfake-kmod", "gz kmod staging")
        _check(
            resolve_host_kmod_kind(kbase, "kernel/fs/9p/9p.ko", {"kernel/fs/9p/9p.ko"}) == ("builtin", None),
            "builtin kmod resolution",
        )
        _check(
            resolve_host_kmod_kind(kbase, "kernel/fs/missing.ko", set()) == ("missing", None),
            "missing kmod resolution",
        )

    # 5. Active /dev/nvidia* holder scan: detects holders, tolerates vanishing pids, fails closed on errors.
    with tempfile.TemporaryDirectory() as td:
        proc = Path(td)
        # Disappearing process (pid dir without fd/) is tolerated.
        (proc / "100").mkdir()
        # Clean process with non-nvidia fd.
        (proc / "101/fd").mkdir(parents=True)
        os.symlink("/dev/null", proc / "101/fd/0")
        _check(find_nvidia_dev_holders(proc) == [], "clean proc has no holders")

        # Process holding /dev/nvidia0 is detected.
        (proc / "102/fd").mkdir(parents=True)
        (proc / "102/comm").write_text("python3\n")
        os.symlink("/dev/nvidia0", proc / "102/fd/3")
        _check(
            find_nvidia_dev_holders(proc) == [(102, "python3", "/dev/nvidia0")],
            "detect /dev/nvidia0 holder",
        )

        # Exited main thread (empty leader fd/) with live worker thread holding /dev/nvidia0.
        (proc / "104/fd").mkdir(parents=True)
        (proc / "104/comm").write_text("worker\n")
        (proc / "104/task/104/fd").mkdir(parents=True)
        (proc / "104/task/105/fd").mkdir(parents=True)
        os.symlink("/dev/nvidia0", proc / "104/task/105/fd/4")
        _check(
            sorted(find_nvidia_dev_holders(proc))
            == [
                (102, "python3", "/dev/nvidia0"),
                (104, "worker", "/dev/nvidia0"),
            ],
            "detect worker thread holder",
        )

        # Non-symlink or unreadable fd/ fails closed instead of silently skipping.
        (proc / "103").mkdir()
        (proc / "103/fd").write_text("not-a-dir")
        try:
            find_nvidia_dev_holders(proc)
            raise AssertionError("expected unreadable fd entry to fail closed")
        except RuntimeError as exc:
            _check("Incomplete /dev/nvidia* holder scan" in str(exc), "fail closed error message")

        # Unreadable worker thread task/<tid>/fd also fails closed.
        (proc / "103/fd").unlink()
        (proc / "105/fd").mkdir(parents=True)
        (proc / "105/task/106").mkdir(parents=True)
        (proc / "105/task/106/fd").write_text("not-a-dir")
        try:
            find_nvidia_dev_holders(proc)
            raise AssertionError("expected unreadable worker fd entry to fail closed")
        except RuntimeError as exc:
            _check("Incomplete /dev/nvidia* holder scan" in str(exc), "worker fail closed error message")

        # 6. Live streaming serial logger persists output immediately and handles timeouts.
        stream_log = Path(td) / "stream.log"
        out, rc, timed_out = run_qemu_streaming(
            [sys.executable, "-c", "import sys; print('line1'); sys.stdout.flush(); print('line2')"],
            stream_log,
            timeout=5.0,
        )
        _check(not timed_out and rc == 0 and "line1" in out and "line2" in out, "streaming normal exit")
        _check(stream_log.read_text() == out, "streaming log matches captured output")

        timeout_log = Path(td) / "timeout.log"
        out_t, rc_t, timed_out_t = run_qemu_streaming(
            [sys.executable, "-c", "import sys, time; print('before_hang'); sys.stdout.flush(); time.sleep(5)"],
            timeout_log,
            timeout=0.4,
        )
        _check(timed_out_t and rc_t is None and "before_hang" in out_t, "streaming timeout capture")
        _check("before_hang" in timeout_log.read_text(), "streaming timeout persisted to disk")

    # 7. NVIDIA GPU device guard: accepts NVIDIA VGA/3D + NVIDIA HDA sibling; rejects NVMe/NIC/non-display/foreign sibling.
    with tempfile.TemporaryDirectory() as td:
        sysfs = Path(td)
        for bdf, vendor, cls in (
            ("0000:26:00.0", "0x10de\n", "0x030000\n"),
            ("0000:26:00.1", "0x10de\n", "0x040300\n"),
            ("0000:01:00.0", "0x144d\n", "0x010802\n"),
            ("0000:26:00.2", "0x8086\n", "0x020000\n"),
        ):
            d = sysfs / "bus/pci/devices" / bdf
            d.mkdir(parents=True)
            (d / "vendor").write_text(vendor)
            (d / "class").write_text(cls)
        validate_nvidia_gpu_device("0000:26:00.0", ["0000:26:00.0", "0000:26:00.1"], sys_root=sysfs)
        for bad_bdf, bad_members in (
            ("0000:01:00.0", None),
            ("0000:26:00.1", None),
            ("0000:26:00.0", ["0000:26:00.0", "0000:26:00.2"]),
        ):
            try:
                validate_nvidia_gpu_device(bad_bdf, bad_members, sys_root=sysfs)
                raise AssertionError(f"expected rejection for {bad_bdf} / {bad_members}")
            except RuntimeError:
                pass

        # A VF of an nvidia_rs PF is refused a generic vfio-pci bind; a VF of another driver's PF is not.
        pf, vf = sysfs / "bus/pci/devices/0000:26:00.0", sysfs / "bus/pci/devices/0000:26:00.4"
        (sysfs / "bus/pci/drivers/nvidia_rs").mkdir(parents=True)
        vf.mkdir()
        os.symlink(pf, vf / "physfn")
        validate_not_nvidia_rs_vf("0000:26:00.4", sys_root=sysfs)
        os.symlink(sysfs / "bus/pci/drivers/nvidia_rs", pf / "driver")
        try:
            validate_not_nvidia_rs_vf("0000:26:00.4", sys_root=sysfs)
            raise AssertionError("expected rejection for a VF of an nvidia_rs PF")
        except RuntimeError:
            pass

        _check(find_audio_sibling_bdf("0000:26:00.0", sys_root=sysfs) == "0000:26:00.1", "find NVIDIA HDA .1 sibling")
        _check(find_audio_sibling_bdf("0000:01:00.0", sys_root=sysfs) is None, "absent .1 sibling returns None")
        _check(find_audio_sibling_bdf("0000:26:00.1", sys_root=sysfs) is None, "non-.0 BDF returns None")
        _check(
            build_vfio_device_arg("0000:26:00.0", "rp0", rombar_off=True, addr="00.0", multifunction=True)
            == "vfio-pci,host=0000:26:00.0,bus=rp0,addr=00.0,multifunction=on,rombar=0",
            "multifunction GPU vfio arg",
        )
        _check(
            build_vfio_device_arg("0000:26:00.1", "rp0", addr="00.1")
            == "vfio-pci,host=0000:26:00.1,bus=rp0,addr=00.1",
            "HDA sibling vfio arg",
        )

    # 8. A mediated VF boots under the stock guest driver, and a rust guest on one is refused.
    _check(guest_driver(False, None) == "rust" and guest_driver(False, "stock") == "stock", "bare-metal default")
    _check(guest_driver(True, None) == "stock" and guest_driver(True, "stock") == "stock", "mediated VF default")
    try:
        guest_driver(True, "rust")
        _check(False, "a rust guest on a mediated VF must be refused")
    except ValueError:
        pass

    print(json.dumps({"self_check": "PASS", "checks": 9}, indent=2))
    return 0


def initramfs_staging_dir(base: Path, tag: str, mediated_vf: bool, stack: ExitStack) -> Path:
    """Return the per-launch staging directory for initramfs construction.

    Mediated VF launches get an isolated temporary directory so overlapping launches for the
    same BDF and driver cannot overwrite each other's initramfs before QEMU reads it.
    """
    base.mkdir(parents=True, exist_ok=True)
    if mediated_vf:
        return Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"{tag}-", dir=base)))
    out_dir = base / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Run nvidia_rs.ko or stock nvidia.ko on one or more VFIO-passed GPUs inside a disposable QEMU/KVM VM")
    ap.add_argument("--self-check", action="store_true", help="Run offline unit tests without touching any GPU")
    ap.add_argument(
        "--bdf",
        action="append",
        default=None,
        help="Host PCI BDF to pass through (may be repeated; default: 0000:b3:00.0)",
    )
    ap.add_argument("--mediated-vf", action="store_true", help="Use one VF already bound to nvidia_rs_vfio_pci")
    ap.add_argument("--profile-snapshot", help="Start only with this committed VF profile and generation")
    for name in PCI_ID_PROPERTIES:
        ap.add_argument(f"--pci-{name}", type=lambda value: int(value, 0), help="Override a mediated VF's guest PCI ID")
    ap.add_argument("--driver", choices=("rust", "stock"),
                    help="Driver to load inside the VM (default: rust, or stock with --mediated-vf)")
    ap.add_argument("--timeout", type=int, default=90, help="QEMU wall-clock timeout in seconds")
    ap.add_argument(
        "--home-mount",
        metavar="PATH",
        help="also share PATH read-only into the guest as 9p tag 'hosthome' at the same path "
        "(for large model/pack trees); off by default",
    )
    ap.add_argument(
        "--extra-blk",
        metavar="DEV[:MOUNTPOINT]",
        action="append",
        default=[],
        help="attach a raw block device read-only as virtio-blk and mount it in the guest "
        "(9p is single-threaded and far too slow for multi-GiB model loads); repeatable",
    )
    ap.add_argument("--modparams", default="", help="Extra kernel module parameters")
    ap.add_argument("--rombar-off", action="store_true", help="Pass rombar=0 to QEMU vfio-pci (recommended on Turing+ consumer cards)")
    ap.add_argument("--romfile", default=None, help="Optional dumped VBIOS ROM file passed via romfile=<path> to QEMU vfio-pci")
    ap.add_argument("--pass-audio", action="store_true", help="Also pass through each GPU's validated NVIDIA HD Audio (.1) PCI sibling as multifunction")
    ap.add_argument("--force-unbind", action="store_true", help="Allow unbinding stock nvidia even if /dev/nvidia* holders exist")
    ap.add_argument(
        "--cmd",
        default='/repo/target/hardware-hello/cuda-parity-suite /repo/target/hardware-hello/native_hello.sm70.cubin "$GPU_BDF"',
        help="Command to execute inside the guest VM ($GPU_BDF is the first GPU BDF, $GPU_BDFS is comma-separated)",
    )
    args = ap.parse_args()
    if args.self_check:
        return run_self_check()

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        raise SystemExit(128 + int(signal.SIGTERM))

    signal.signal(signal.SIGTERM, _handle_sigterm)
    bdfs = args.bdf if args.bdf else ["0000:b3:00.0"]
    pci_ids = {name: value for name in PCI_ID_PROPERTIES
               if (value := getattr(args, f"pci_{name.replace('-', '_')}")) is not None}
    if args.mediated_vf and (not args.bdf or len(bdfs) != 1 or not _BDF_RE.fullmatch(bdfs[0])):
        ap.error("--mediated-vf requires one explicit VF BDF")
    if args.profile_snapshot and not args.mediated_vf:
        ap.error("--profile-snapshot requires --mediated-vf")
    if pci_ids and (not args.mediated_vf or any(not 0 < value < 0xffff for value in pci_ids.values())):
        ap.error("PCI ID overrides require --mediated-vf and IDs between 0x0001 and 0xfffe")
    try:
        args.driver = guest_driver(args.mediated_vf, args.driver)
    except ValueError as exc:
        ap.error(str(exc))

    taint = int(Path("/proc/sys/kernel/tainted").read_text().strip())
    if taint & 128:
        print(f"ABORT: host kernel has oops taint bit set ({taint})")
        return 1

    tag = "-".join(b.replace(":", "_").replace(".", "_") for b in bdfs) + f"-{args.driver}"
    log_out = ROOT / f"reports/vfio-guest-{tag}.log"
    report_out = ROOT / f"reports/vfio-guest-{tag}.json"

    mount_lines = []
    extra_args = []
    block_index = 0
    if args.home_mount:
        home = os.path.abspath(args.home_mount)
        extra_args += ["-virtfs", f"local,path={home},mount_tag=hosthome,security_model=none,readonly=on"]
        qhome = shlex.quote(home)
        mount_lines += [f"mkdir -p {qhome}",
                        f"mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hosthome {qhome}"]
    for spec in args.extra_blk:
        dev, _, mp = spec.partition(":")
        # Distinct default mountpoints: two disks both at /mnt/extra would hide each other.
        mp = mp or f"/mnt/extra{block_index}"
        qmp = shlex.quote(mp)
        extra_args += ["-drive", f"file={dev},format=raw,if=virtio,readonly=on,cache=writeback"]
        # virtio-blk enumerates in attach order as vda, vdb, ...; the guest needs the driver
        # loaded first when the host kernel builds it as a module.
        mount_lines += [f"insmod /kmods/virtio_blk.ko 2>/dev/null || true",
                        f"mkdir -p {qmp}",
                        f"mount -t ext4 -o ro,noload /dev/vd{chr(ord('a') + block_index)} {qmp}"]
        block_index += 1
    mount_block = "\n".join(mount_lines)

    hole64_gb = hole64_gb_for(bdfs)
    ram_mb = int(os.environ.get("NV_RS_VM_RAM_MB") or max(4096, 2048 * len(bdfs)))
    if os.environ.get("NV_RS_VM_CPU") is None:
        check_host_aperture(required_guest_phys_bits(ram_mb=ram_mb, hole64_gb=hole64_gb), bdfs)
    vmlinuz = guest_vmlinuz(os.uname().release)
    stock_series = MEDIATED_GUEST_SERIES if args.mediated_vf else None
    if args.mediated_vf:
        bdf = bdfs[0]
        if bound_driver(bdf) != "nvidia_rs_vfio_pci" or not (Path("/sys/bus/pci/devices") / bdf / "physfn").is_symlink():
            ap.error(f"{bdf} must be an SR-IOV VF bound to nvidia_rs_vfio_pci")
        try:
            require_own_iommu_group(bdf)
        except RuntimeError as error:
            ap.error(str(error))
    audio_bdfs: dict[str, str] = {}
    if args.pass_audio and not args.mediated_vf:
        for b in bdfs:
            aud = find_audio_sibling_bdf(b)
            if aud:
                audio_bdfs[b] = aud
    with ExitStack() as launch_stack:
        out_dir = initramfs_staging_dir(OUT, tag, args.mediated_vf, launch_stack)
        initramfs_path = out_dir / "initramfs.cpio.gz"
        build_initramfs(args.cmd, args.modparams, args.driver, out_dir, initramfs_path, mount_block, bool(args.extra_blk),
                        stock_series)
        if not args.mediated_vf:
            ensure_all_vfio_bound(
                bdfs,
                force_unbind=args.force_unbind,
                audio_bdfs=audio_bdfs or None,
            )

        qemu_cmd = build_qemu_cmd(
            bdfs,
            ram_mb=ram_mb,
            hole64_gb=hole64_gb,
            root=ROOT,
            extra_args=extra_args,
            vmlinuz=vmlinuz,
            initramfs=initramfs_path,
            rombar_off=args.rombar_off,
            romfile=args.romfile,
            pcie_switch=use_pcie_switch(bdfs),
            pci_ids=pci_ids,
            audio_bdfs=audio_bdfs or None,
        )

        profile = None
        if args.profile_snapshot:
            profile = (Path("/sys/bus/pci/devices") / bdfs[0] / "vgpu_active_profile", args.profile_snapshot)
        t0 = time.monotonic()
        try:
            out, rc, timed_out = run_qemu_streaming(qemu_cmd, log_out, float(args.timeout), profile=profile)
        except (OSError, RuntimeError, ValueError) as error:
            ap.error(str(error))
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    run_rc = None
    suite_json = None
    for line in out.splitlines():
        s = line.strip()
        if "NV_RS_VFIO_RUN_END rc=" in s:
            tail = s.split("NV_RS_VFIO_RUN_END rc=", 1)[1].split()[0]
            try:
                run_rc = int(tail)
            except ValueError:
                pass
        elif s.startswith("{") and s.endswith("}") and '"passed":' in s:
            try:
                suite_json = json.loads(s)
            except json.JSONDecodeError:
                pass

    clean_unload = check_clean_unload(out, args.driver)
    rmmod_ok = "NV_RS_VFIO_RMMOD_OK" in out
    passed = (not timed_out) and (rc == 0) and (run_rc == 0) and rmmod_ok and clean_unload and (
        suite_json is None or suite_json.get("passed") is True
    )
    report = {
        "passed": passed,
        "bdf": bdfs[0] if len(bdfs) == 1 else ",".join(bdfs),
        "bdfs": bdfs,
        "driver": args.driver,
        "elapsed_ms": elapsed_ms,
        "timed_out": timed_out,
        "qemu_rc": rc,
        "guest_run_rc": run_rc,
        "rmmod_ok": rmmod_ok,
        "clean_unload": clean_unload,
        "suite_result": suite_json,
        "log": str(log_out),
    }
    report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
