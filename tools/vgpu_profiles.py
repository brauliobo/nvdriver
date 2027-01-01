#!/usr/bin/env python3
"""Configure one SR-IOV VF per profile and optionally run a VFIO guest per VF."""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "vm/run_vfio_guest.py"
DRIVER = "nvidia_rs_vfio_pci"
SETTINGS = ("vram_mb", "bar1_mb", "plugin_heap_mb")
PCI_IDS = ("device_id", "sub_vendor_id", "sub_device_id")
GRACE_SECONDS = 10.0


def parse_profiles(data: object) -> list[dict[str, int]]:
    if not isinstance(data, list) or not data:
        raise ValueError("profiles must be a nonempty JSON array")
    for profile in data:
        if not isinstance(profile, dict) or profile.keys() - {*SETTINGS, *PCI_IDS}:
            raise ValueError(f"profile fields must be one of {', '.join((*SETTINGS, *PCI_IDS))}")
        for key, value in profile.items():
            minimum, maximum = (1, 0xFFFE) if key in PCI_IDS else (0, 0xFFFFFFFF)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer between {minimum} and {maximum}")
        bar1 = profile.get("bar1_mb", 0)
        if bar1 & (bar1 - 1):
            raise ValueError("bar1_mb must be a power of two or zero")
        if 0 < profile.get("plugin_heap_mb", 0) < 64:
            raise ValueError("plugin_heap_mb must be at least 64 or zero")
    return data


def driver(device: Path) -> str | None:
    link = device / "driver"
    return link.resolve().name if link.is_symlink() else None


def write_setting(path: Path, value: str | int) -> None:
    path.write_text(f"{value}\n", encoding="ascii")


def disable_vfs(numvfs: Path, cause: str) -> None:
    """Roll back VFs enabled by configure(); a failed rollback is reported because the VFs may stay enabled."""
    try:
        write_setting(numvfs, 0)
    except OSError as exc:
        msg = f"{cause}; also failed disabling VFs, which may stay enabled (run: echo 0 > {numvfs}): {exc.strerror or exc}"
        raise OSError(exc.errno, msg, exc.filename) from exc


def pf_bus(pf: Path) -> Path:
    """The PF's own bus, whose rescan assigns the new VFs' BARs; a rescan through the root port leaves them unset."""
    return pf.resolve().parent / "pci_bus" / pf.name.rsplit(":", 1)[0]


def configure(pci: Path, pf_bdf: str, profiles: list[dict[str, int]]) -> list[tuple[str, str]]:
    if not profiles:
        raise ValueError("profiles must be nonempty")
    pf = pci / "devices" / pf_bdf
    variant = pci / "drivers" / DRIVER
    if driver(pf) != "nvidia_rs" or not variant.is_dir():
        raise ValueError("bind the PF to nvidia_rs and load the VFIO mediator first")
    numvfs = pf / "sriov_numvfs"
    current = int(numvfs.read_text())
    count = len(profiles)
    if count > int((pf / "sriov_totalvfs").read_text()):
        raise ValueError("the requested number of VFs exceeds sriov_totalvfs")
    if current not in (0, count):
        raise ValueError(f"the PF already has {current} enabled VFs")
    if current == 0:
        autoprobe = pf / "sriov_drivers_autoprobe"
        original = int(autoprobe.read_text())
        write_setting(autoprobe, 0)
        rollback_error: OSError | None = None
        try:
            write_setting(numvfs, count)
            try:
                write_setting(pf_bus(pf) / "rescan", 1)
            except BaseException as exc:
                try:
                    disable_vfs(numvfs, f"rescan failed: {exc}")
                except OSError as rb_exc:
                    rollback_error = rb_exc
                    raise
                raise
        finally:
            try:
                write_setting(autoprobe, original)
            except OSError as exc:
                msg = f"failed restoring {autoprobe} to {original}: {exc.strerror or exc} (run: echo {original} > {autoprobe})"
                if rollback_error is not None:
                    msg = f"{msg}; {rollback_error}"
                raise OSError(exc.errno, msg, exc.filename) from exc

    try:
        vfs = [(pf / f"virtfn{i}").resolve(strict=True) for i in range(count)]
        for vf in vfs:
            if driver(vf) not in (None, DRIVER):
                raise ValueError(f"VF {vf.name} is bound to {driver(vf)}")
            group_devices = vf / "iommu_group" / "devices"
            if {dev.name for dev in group_devices.iterdir()} != {vf.name}:
                raise ValueError(f"VF {vf.name} needs its own IOMMU group")
    except BaseException as exc:
        if current == 0:
            disable_vfs(numvfs, str(exc))
        raise

    applied: list[tuple[str, str]] = []
    for vf, profile in zip(vfs, profiles, strict=True):
        try:
            if driver(vf) is None:
                write_setting(vf / "driver_override", DRIVER)
                write_setting(variant / "bind", vf.name)
            generation = str(uuid.uuid4())
            sizes = " ".join(str(profile.get(name, 0)) for name in SETTINGS)
            snapshot = f"{sizes} {generation}"
            write_setting(vf / "vgpu_profile", snapshot)
        except OSError as exc:
            if applied:
                committed = ", ".join(name for name, _ in applied)
                msg = f"failed configuring VF {vf.name}: {exc.strerror or exc} (already committed VFs: {committed})"
                raise OSError(exc.errno, msg, exc.filename) from exc
            raise
        applied.append((vf.name, snapshot))
    return applied


def guest_command(vf: str, snapshot: str, profile: dict[str, int], command: str) -> list[str]:
    argv = [sys.executable, str(RUNNER), "--mediated-vf", "--bdf", vf, "--rombar-off",
            "--profile-snapshot", snapshot, "--cmd", command]
    for name in PCI_IDS:
        if name in profile:
            argv += [f"--pci-{name.replace('_', '-')}", f"{profile[name]:#06x}"]
    return argv


def _stop_guests(procs: list[subprocess.Popen[bytes]], grace: float = GRACE_SECONDS) -> None:
    """SIGTERM every guest, SIGKILL the ones still running after the grace period, and reap them all.

    SIGINT/SIGTERM are ignored while stopping (main thread only) and their handlers are restored afterwards."""
    main = threading.current_thread() is threading.main_thread()
    old = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)} if main else {}
    try:
        for proc in procs:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + grace
        for proc in procs:
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                proc.wait()
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def run_guests(applied: list[tuple[str, str]], profiles: list[dict[str, int]], command: str, log_dir: Path) -> int:
    """Run one guest per configured VF, each logging to its own file. Returns 0 only if every guest succeeds.

    SIGTERM is deferred while the guests are spawned and cancels waiting guests via `_stop_guests`. Any error
    or interrupt stops the guests already started."""
    procs: list[subprocess.Popen[bytes]] = []
    deferred: list[int] = []
    spawning = True
    main = threading.current_thread() is threading.main_thread()

    def _on_sigterm(signum: int, _frame: object) -> None:
        deferred.append(signum)
        if not spawning:
            raise SystemExit(128 + signal.SIGTERM)

    old = signal.signal(signal.SIGTERM, _on_sigterm) if main else None
    try:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            for (vf, snapshot), profile in zip(applied, profiles, strict=True):
                with (log_dir / f"{vf}.log").open("wb") as log:
                    argv = guest_command(vf, snapshot, profile, command)
                    procs.append(subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT))
            spawning = False
            if deferred:
                _stop_guests(procs)
                return 128 + signal.SIGTERM
            codes = [proc.wait() for proc in procs]
        except SystemExit:
            _stop_guests(procs)
            if deferred:
                return 128 + signal.SIGTERM
            raise
        except BaseException:
            _stop_guests(procs)
            raise
        return 0 if not any(codes) else 1
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf", required=True, help="NVIDIA PF BDF (domain:bus:slot.function)")
    parser.add_argument("profiles", type=Path, help="JSON array, one profile per VF in virtfn order")
    parser.add_argument("--cmd", help="command to run in a VFIO guest on each VF after configuring them")
    parser.add_argument("--log-dir", type=Path, default=Path("guest-logs"), help="per-VF guest log directory (with --cmd)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", args.pf):
        parser.error("--pf must be a PCI BDF with its domain")
    try:
        profiles = parse_profiles(json.loads(args.profiles.read_text()))
        applied = configure(Path("/sys/bus/pci"), args.pf.lower(), profiles)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("\n".join(vf for vf, _ in applied), flush=True)
    if args.cmd is None:
        return 0
    return run_guests(applied, profiles, args.cmd, args.log_dir)


if __name__ == "__main__":
    raise SystemExit(main())
