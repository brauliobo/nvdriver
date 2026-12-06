#!/usr/bin/env python3
"""Offline unit tests for tools/vm/run_vgpu_vkpeak.py."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vm"))

import run_vgpu_vkpeak as harness  # noqa: E402


def _make_fake_bzimage(path: Path, version_str: str) -> None:
    buf = bytearray(0x600)
    buf[0x202:0x206] = b"HdrS"
    struct.pack_into("<H", buf, 0x20E, 0x100)  # 0x200 + 0x100 = 0x300
    raw = version_str.encode("ascii") + b"\x00"
    buf[0x300 : 0x300 + len(raw)] = raw
    path.write_bytes(bytes(buf))


def _make_minimal_elf64(path: Path, interp: str | None) -> None:
    """Create a tiny valid ELF64 file with optional PT_INTERP program header."""
    phnum = 1 if interp is not None else 0
    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    struct.pack_into("<Q", ehdr, 32, 64)  # e_phoff
    struct.pack_into("<HH", ehdr, 54, 56, phnum)  # e_phentsize, e_phnum
    if interp is None:
        path.write_bytes(bytes(ehdr))
        return
    interp_bytes = interp.encode("ascii") + b"\x00"
    interp_off = 64 + 56
    phdr = struct.pack(
        "<IIQQQQQQ",
        3,  # PT_INTERP
        4,  # PF_R
        interp_off,
        0,
        0,
        len(interp_bytes),
        len(interp_bytes),
        1,
    )
    path.write_bytes(bytes(ehdr) + phdr + interp_bytes)


class RunVgpuVkpeakTests(unittest.TestCase):
    def test_vkpeak_parser_prefers_selected_device_and_accepts_gbps_and_gb_per_s(self) -> None:
        sample = """
[0] llvmpipe (LLVM 19.1.7, 256 bits)
[1] NVIDIA GeForce RTX 3060
device = NVIDIA GeForce RTX 3060
fp32-scalar   = 12345.67 GFLOPS
copy-buffer   = 298.40 GBPS
copy-legacy   = 250.10 GB/s
"""
        parsed = harness.parse_vkpeak_metrics(sample)
        self.assertEqual(parsed["device"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(parsed["gflops"], {"fp32-scalar": 12345.67})
        self.assertEqual(
            parsed["bandwidth_gbps"],
            {"copy-buffer": 298.40, "copy-legacy": 250.10},
        )

    def test_glmark2_and_vkmark_parsers_isolate_selected_attempt(self) -> None:
        gl_section = """
GLMARK2_DRM_DEV=/dev/dri/card1
GLMARK2_TRY_BIN=/usr/bin/glmark2-drm
GLMARK2_ATTEMPT_BEGIN=/usr/bin/glmark2-drm
    GL_VENDOR:     Mesa
    GL_RENDERER:   Wrong
[build] use-vbo=true: FPS: 10 FrameTime: 100.0 ms
Error: failed mid-run
GLMARK2_ATTEMPT_END=/usr/bin/glmark2-drm rc=1
GLMARK2_TRY_BIN=/usr/bin/glmark2-es2-drm
GLMARK2_ATTEMPT_BEGIN=/usr/bin/glmark2-es2-drm
    GL_VENDOR:     NVIDIA Corporation
    GL_RENDERER:   NVIDIA GeForce RTX 3060/PCIe/SSE2
    GL_VERSION:    OpenGL ES 3.2 NVIDIA 620.73.04
[texture] duration=4: FPS: 4000 FrameTime: 0.250 ms
                                  glmark2 Score: 4000
GLMARK2_ATTEMPT_END=/usr/bin/glmark2-es2-drm rc=0
GLMARK2_BIN_USED=/usr/bin/glmark2-es2-drm
GLMARK2_RC=0
"""
        gl = harness.parse_glmark2(gl_section)
        self.assertEqual(gl["bin"], "/usr/bin/glmark2-es2-drm")
        self.assertEqual(gl["gl_vendor"], "NVIDIA Corporation")
        self.assertEqual(gl["score"], 4000)
        self.assertEqual([s["scene"] for s in gl["scenes"]], ["texture"])

        vk_section = """
VKMARK_TRY_WINSYS=headless
VKMARK_ATTEMPT_BEGIN=headless
[vertex] duration=3: FPS: 5 FrameTime: 200.0 ms
Error: ExtensionNotPresent
VKMARK_ATTEMPT_END=headless rc=1
VKMARK_TRY_WINSYS=display
VKMARK_ATTEMPT_BEGIN=display
    Device Name:    NVIDIA GeForce RTX 3060
[cube] duration=3: FPS: 3200 FrameTime: 0.312 ms
vkmark Score: 3200
VKMARK_ATTEMPT_END=display rc=0
VKMARK_WINSYS_USED=display
VKMARK_SUPPORTED=1
VKMARK_UNSUPPORTED=0
VKMARK_RC=0
"""
        vk = harness.parse_vkmark(vk_section)
        self.assertEqual(vk["winsys"], "display")
        self.assertTrue(vk["supported"])
        self.assertEqual(vk["score"], 3200)
        self.assertEqual([s["scene"] for s in vk["scenes"]], ["cube"])

    def test_vkmark_help_zero_scenes_is_not_marked_supported(self) -> None:
        vk_section = """
VKMARK_ATTEMPT_BEGIN=headless
Usage: vkmark [options]
VKMARK_ATTEMPT_END=headless rc=0
VKMARK_WINSYS_USED=headless
VKMARK_SUPPORTED=1
VKMARK_UNSUPPORTED=0
VKMARK_RC=0
"""
        vk = harness.parse_vkmark(vk_section)
        self.assertEqual(vk["scenes"], [])
        self.assertFalse(vk["supported"])

    def test_init_script_security_and_classification_guards(self) -> None:
        no_gpu_script = harness.build_init_script(
            kmods=["9pnet.ko"],
            mode="no-gpu",
            nv_modparams=[],
            extra_modules=[],
            vkpeak_args="",
            vkpeak_timeout=60,
        )
        self.assertIn("vk_icdGetInstanceProcAddr", no_gpu_script)
        self.assertIn("json.load(f)", no_gpu_script)
        self.assertIn("os.path.dirname(os.path.abspath(manifest_path))", no_gpu_script)
        self.assertIn("VK_LOADER_DEBUG=driver,error", no_gpu_script)
        self.assertIn("NVIDIA_ICD_LOAD_OK=$ICD_LIB_OK", no_gpu_script)

        gpu_script = harness.build_init_script(
            kmods=["9pnet.ko"],
            mode="vfio",
            nv_modparams=[],
            extra_modules=["nvidia_drm"],
            vkpeak_args="",
            vkpeak_timeout=60,
            run_gl=True,
            run_vkmark=True,
        )
        # NVIDIA DRM node resolved via sysfs vendor 0x10de instead of hardcoding card0
        self.assertIn('cat "$d/device/vendor"', gpu_script)
        self.assertIn('if [ "$v" = "0x10de" ]', gpu_script)
        self.assertIn("GLMARK2_NVIDIA_DRM_MISSING=1", gpu_script)
        # Do not pre-skip suffix-named vkmark plugins via exact `${ws}.so` check
        self.assertNotIn("VKMARK_WINSYS_MISSING", gpu_script)
        # Timeout/signal/dlopen failures classified before capability diagnostics
        self.assertIn('[ "$rc" -eq 124 ] || [ "$rc" -ge 126 ]', gpu_script)
        self.assertIn("dlopen|cannot open shared object|undefined symbol|failed to load", gpu_script)
        self.assertIn("VKMARK_HAD_EXEC_ERROR=1", gpu_script)

    def test_default_qemu_timeout_covers_full_suite_and_fallbacks(self) -> None:
        full_budget = harness.compute_default_qemu_timeout(
            mode="vfio",
            vkpeak_timeout=60,
            run_gl=True,
            eglinfo_timeout=15,
            glmark2_timeout=45,
            glmark2_bin="auto",
            run_vkmark=True,
            vkmark_timeout=30,
            vkmark_winsys="auto",
        )
        # 15 + 15 + 60 + 60(headroom) + 2*30(vkmark) + 15(eglinfo) + 2*45(glmark2) = 315s
        self.assertGreaterEqual(full_budget, 315)
        quick_budget = harness.compute_default_qemu_timeout(
            mode="vfio",
            vkpeak_timeout=60,
            run_gl=False,
            eglinfo_timeout=15,
            glmark2_timeout=45,
            glmark2_bin="auto",
            run_vkmark=False,
            vkmark_timeout=30,
            vkmark_winsys="auto",
        )
        self.assertEqual(quick_budget, 150)

    def test_vfio_group_lock_rejects_concurrent_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_dir = Path(td)
            with harness.acquire_vfio_group_lock(42, lock_dir=lock_dir):
                with self.assertRaises(RuntimeError) as ctx:
                    with harness.acquire_vfio_group_lock(42, lock_dir=lock_dir):
                        pass
                self.assertIn("already reserved", str(ctx.exception))

    def test_detect_kernel_release_from_bzimage_and_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "custom-vmlinuz"
            _make_fake_bzimage(img, "6.99.0-custom-test (builder@host) #1 SMP")
            self.assertEqual(harness.detect_kernel_release(img, "6.18.0-host"), "6.99.0-custom-test")
            with self.assertRaises(FileNotFoundError) as ctx:
                harness.find_kernel("6.18.0-host", str(img))
            self.assertIn("6.99.0-custom-test", str(ctx.exception))

            # Explicit image with unreadable release must fail naming the image (never host fallback).
            unknown_img = Path(td) / "unlabeled-kernel.bin"
            unknown_img.write_bytes(b"NOT_A_BZIMAGE")
            self.assertIsNone(harness.detect_kernel_release(unknown_img, default_kver=None))
            with self.assertRaises(RuntimeError) as ctx2:
                harness.find_kernel("6.18.0-host", str(unknown_img))
            self.assertIn(str(unknown_img), str(ctx2.exception))

    def test_elf_interp_detection_and_dynamic_busybox_staging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            static_bb = root / "busybox.static"
            dyn_bb = root / "busybox.dyn"
            fake_ld = root / "ld-linux-x86-64.so.2"
            fake_libc = root / "libc.so.6"
            fake_ld.write_bytes(b"LD")
            fake_libc.write_bytes(b"LIBC")
            _make_minimal_elf64(static_bb, None)
            _make_minimal_elf64(dyn_bb, str(fake_ld))

            self.assertIsNone(harness._read_elf_interp(static_bb))
            self.assertEqual(harness._read_elf_interp(dyn_bb), str(fake_ld))

            fs = root / "fs"
            (fs / "bin").mkdir(parents=True)
            (fs / "lib").mkdir(parents=True)
            (fs / "lib64").mkdir(parents=True)
            (fs / "usr/lib").mkdir(parents=True)

            # Staging /lib64/ld-linux-x86-64.so.2 keeps it outside /usr so mounting host /usr
            # does not shadow the ELF interpreter path.
            harness._copy_into_initramfs_path(fs, "/lib64/ld-linux-x86-64.so.2", fake_ld)
            self.assertTrue((fs / "lib64/ld-linux-x86-64.so.2").is_file())
            self.assertFalse((fs / "usr/lib/ld-linux-x86-64.so.2").exists())

            fake_ldd = subprocess.CompletedProcess(
                args=["ldd", str(dyn_bb)],
                returncode=0,
                stdout=f"\tlibc.so.6 => {fake_libc} (0x00007f00)\n",
                stderr="",
            )
            with mock.patch.object(harness.shutil, "which", return_value=str(dyn_bb)):
                with mock.patch.object(harness, "sh", return_value=fake_ldd):
                    # Force only our synthetic dynamic busybox candidate to exist
                    orig_is_file = Path.is_file

                    def _fake_is_file(self_path: Path) -> bool:
                        if str(self_path) in (
                            "/usr/bin/busybox.static",
                            "/bin/busybox.static",
                            "/usr/bin/busybox",
                            "/bin/busybox",
                        ):
                            return False
                        return orig_is_file(self_path)

                    with mock.patch.object(Path, "is_file", _fake_is_file):
                        chosen = harness._stage_busybox(fs)
            self.assertEqual(chosen, dyn_bb)
            self.assertTrue((fs / "bin/busybox").is_file())
            self.assertTrue((fs / str(fake_ld).lstrip("/")).is_file())
            self.assertTrue((fs / str(fake_libc).lstrip("/")).is_file())

    def test_pack_initramfs_fails_when_cpio_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fs = root / "fs"
            fs.mkdir()
            (fs / "init").write_text("#!/bin/busybox sh\n")
            out = root / "initramfs.cpio.gz"

            orig_run = subprocess.run

            def _fake_run(cmd, *args, **kwargs):
                if isinstance(cmd, list) and cmd and cmd[0] == "cpio":
                    return subprocess.CompletedProcess(cmd, 2, stdout=b"", stderr=b"cpio boom")
                return orig_run(cmd, *args, **kwargs)

            with mock.patch.object(harness.subprocess, "run", side_effect=_fake_run):
                with self.assertRaises(RuntimeError) as ctx:
                    harness._pack_initramfs_archive(fs, out)
            self.assertIn("cpio failed", str(ctx.exception))
            self.assertFalse(out.exists())

    def test_ensure_vfio_bound_restores_host_driver_on_bind_failure(self) -> None:
        writes: list[tuple[str, str]] = []

        def _fake_write(path: Path, value: str, check: bool = True):
            writes.append((str(path), value))
            if str(path) == "/sys/bus/pci/drivers/vfio-pci/bind":
                raise subprocess.CalledProcessError(1, ["tee", str(path)])
            return subprocess.CompletedProcess(["tee"], 0)

        with mock.patch.object(harness, "resolve_vfio_group", return_value=7):
            with mock.patch.object(harness, "check_vfio_group_idle"):
                with mock.patch.object(harness, "_sysfs_write_privileged", side_effect=_fake_write):
                    orig_exists = Path.exists
                    orig_is_file = Path.is_file
                    orig_resolve = Path.resolve
                    orig_read_text = Path.read_text

                    def _exists(p: Path) -> bool:
                        s = str(p)
                        if s in (
                            "/sys/bus/pci/devices/0000:01:00.4/driver",
                            "/sys/bus/pci/drivers/vfio-pci/bind",
                        ):
                            return True
                        return orig_exists(p)

                    def _is_file(p: Path) -> bool:
                        if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver_override":
                            return True
                        return orig_is_file(p)

                    def _resolve(p: Path, strict: bool = False) -> Path:
                        if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver":
                            return Path("/sys/bus/pci/drivers/nvidia")
                        return orig_resolve(p, strict=strict)

                    def _read_text(p: Path, *a, **kw) -> str:
                        if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver_override":
                            return "(null)\n"
                        return orig_read_text(p, *a, **kw)

                    with mock.patch.object(Path, "exists", _exists), mock.patch.object(
                        Path, "is_file", _is_file
                    ), mock.patch.object(Path, "resolve", _resolve), mock.patch.object(
                        Path, "read_text", _read_text
                    ):
                        with self.assertRaises(subprocess.CalledProcessError):
                            harness.ensure_vfio_bound("0000:01:00.4", allow_bind=True)

        self.assertEqual(
            writes,
            [
                ("/sys/bus/pci/drivers/nvidia/unbind", "0000:01:00.4"),
                ("/sys/bus/pci/devices/0000:01:00.4/driver_override", "vfio-pci"),
                ("/sys/bus/pci/drivers/vfio-pci/bind", "0000:01:00.4"),
                ("/sys/bus/pci/devices/0000:01:00.4/driver_override", ""),
                ("/sys/bus/pci/drivers/nvidia/bind", "0000:01:00.4"),
            ],
        )

    def test_qemu_supervisor_puts_timeout_inside_sudo(self) -> None:
        cmd = harness.build_qemu_supervisor_cmd(["qemu-system-x86_64", "-m", "4G"], need_sudo=True, qemu_timeout=99)
        self.assertEqual(
            cmd[:6],
            ["sudo", "-n", "timeout", "--signal=TERM", "--kill-after=10", "99"],
        )
        self.assertEqual(cmd[6:], ["qemu-system-x86_64", "-m", "4G"])

    def test_require_vkmark_enables_vkmark_and_fails_without_scenes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vkpeak_dir = root / "vkpeak"
            vkpeak_dir.mkdir()
            vkpeak_bin = vkpeak_dir / "vkpeak"
            vkpeak_bin.write_bytes(b"#!/bin/sh\n")
            vkpeak_bin.chmod(0o755)
            fake_kernel = root / "vmlinuz"
            fake_kernel.write_bytes(b"K")
            json_out = root / "out.json"
            log_out = root / "out.log"

            # Simulate --vkmark-args=--help returning rc=0 with zero parsed scenes.
            fake_serial = """
VGPU_VKPEAK_BOOT_OK
KVM_CPUID_VISIBLE=1
MODPROBE_NVIDIA_RC=0
NVIDIA_SMI_RC=0
VULKANINFO_RC=0
=== SECTION:VKPEAK ===
device = NVIDIA GeForce RTX 3060
fp32-scalar = 10000.0 GFLOPS
VKPEAK_RC=0
=== SECTION:VKMARK ===
VKMARK_ATTEMPT_BEGIN=headless
Usage: vkmark
VKMARK_ATTEMPT_END=headless rc=0
VKMARK_WINSYS_USED=headless
VKMARK_SUPPORTED=1
VKMARK_UNSUPPORTED=0
VKMARK_RC=0
=== SECTION:UNLOAD ===
RMMOD_NVIDIA_RC=0
VGPU_VKPEAK_GPU_DONE modprobe_rc=0 nvidia_smi_rc=0 vulkaninfo_rc=0 vkpeak_rc=0
"""
            captured_init: list[str] = []

            def _fake_build_initramfs(out_dir: Path, kver: str, init_script: str, staged_kmods_dir=None) -> Path:
                captured_init.append(init_script)
                p = out_dir / "initramfs.cpio.gz"
                p.write_bytes(b"G")
                return p

            with mock.patch.object(harness, "OUT_BASE", root / "runs"), mock.patch.object(
                harness, "find_kernel", return_value=(fake_kernel, "6.18.0-test")
            ), mock.patch.object(harness, "collect_9p_kmods", return_value=[]), mock.patch.object(
                harness, "build_initramfs", side_effect=_fake_build_initramfs
            ), mock.patch.object(
                harness, "resolve_vfio_group", return_value=12
            ), mock.patch.object(
                harness, "ensure_vfio_bound", return_value=12
            ), mock.patch.object(
                harness.os, "access", return_value=True
            ), mock.patch.object(
                harness.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["qemu"], 0, stdout=fake_serial, stderr=""),
            ), mock.patch.object(
                sys,
                "argv",
                [
                    "run_vgpu_vkpeak.py",
                    "--vfio-bdf",
                    "0000:01:00.4",
                    "--require-vkmark",
                    "--vkpeak-dir",
                    str(vkpeak_dir),
                    "--json-out",
                    str(json_out),
                    "--log-out",
                    str(log_out),
                ],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = harness.main()

            self.assertEqual(rc, 1)
            report = json.loads(json_out.read_text())
            self.assertTrue(report["run_vkmark"])
            self.assertFalse(report["passed"])
            self.assertIn("=== SECTION:VKMARK ===", captured_init[0])
            # Private workspace created under OUT_BASE rather than shared static directory
            self.assertTrue(Path(report["workspace"]).name.startswith(f"0000_01_00_4-{os.getpid()}-"))

    def test_fuser_prereq_and_diagnostics_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_node = Path(td) / "nonexistent-vfio-group"
            existing_node = Path(td) / "vfio-group-7"
            existing_node.write_bytes(b"")

            # Missing `fuser` must fail BEFORE rebinding even when the VFIO node does not yet exist.
            with mock.patch.object(harness.shutil, "which", return_value=None):
                with self.assertRaises(RuntimeError) as ctx:
                    harness.check_vfio_group_idle(missing_node)
            self.assertIn("fuser", str(ctx.exception))

            # rc=1 with diagnostic stderr (e.g. Cannot open /proc directory) must NOT be treated as idle.
            bad_scan = subprocess.CompletedProcess(
                ["fuser", str(existing_node)],
                returncode=1,
                stdout="",
                stderr="Cannot open /proc directory: Permission denied\n",
            )
            with mock.patch.object(harness.shutil, "which", return_value="/usr/bin/fuser"):
                with mock.patch.object(harness, "sh", return_value=bad_scan):
                    with self.assertRaises(RuntimeError) as ctx2:
                        harness.check_vfio_group_idle(existing_node)
            self.assertIn("Cannot open /proc", str(ctx2.exception))

            # Confirmed idle scan (rc=1, empty stdout & stderr) succeeds.
            idle_scan = subprocess.CompletedProcess(["fuser", str(existing_node)], returncode=1, stdout="", stderr="")
            with mock.patch.object(harness.shutil, "which", return_value="/usr/bin/fuser"):
                with mock.patch.object(harness, "sh", return_value=idle_scan):
                    harness.check_vfio_group_idle(existing_node)

    def test_ensure_vfio_bound_reports_nonzero_rollback_steps(self) -> None:
        writes: list[tuple[str, str]] = []

        def _fake_write(path: Path, value: str, check: bool = True):
            writes.append((str(path), value))
            if str(path) == "/sys/bus/pci/drivers/vfio-pci/bind":
                raise subprocess.CalledProcessError(1, ["tee", str(path)])
            if str(path) in (
                "/sys/bus/pci/devices/0000:01:00.4/driver_override",
                "/sys/bus/pci/drivers/nvidia/bind",
            ) and not check:
                return subprocess.CompletedProcess(["tee"], 1, stderr="write error\n")
            return subprocess.CompletedProcess(["tee"], 0)

        err_buf = io.StringIO()
        with mock.patch.object(harness, "resolve_vfio_group", return_value=7), mock.patch.object(
            harness, "check_vfio_group_idle"
        ), mock.patch.object(harness, "_sysfs_write_privileged", side_effect=_fake_write), mock.patch.object(
            sys, "stderr", err_buf
        ):
            orig_exists = Path.exists
            orig_is_file = Path.is_file
            orig_resolve = Path.resolve
            orig_read_text = Path.read_text

            def _exists(p: Path) -> bool:
                if str(p) in (
                    "/sys/bus/pci/devices/0000:01:00.4/driver",
                    "/sys/bus/pci/drivers/vfio-pci/bind",
                ):
                    return True
                return orig_exists(p)

            def _is_file(p: Path) -> bool:
                if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver_override":
                    return True
                return orig_is_file(p)

            def _resolve(p: Path, strict: bool = False) -> Path:
                if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver":
                    return Path("/sys/bus/pci/drivers/nvidia")
                return orig_resolve(p, strict=strict)

            def _read_text(p: Path, *a, **kw) -> str:
                if str(p) == "/sys/bus/pci/devices/0000:01:00.4/driver_override":
                    return "(null)\n"
                return orig_read_text(p, *a, **kw)

            with mock.patch.object(Path, "exists", _exists), mock.patch.object(
                Path, "is_file", _is_file
            ), mock.patch.object(Path, "resolve", _resolve), mock.patch.object(Path, "read_text", _read_text):
                with self.assertRaises(subprocess.CalledProcessError):
                    harness.ensure_vfio_bound("0000:01:00.4", allow_bind=True)

        stderr_text = err_buf.getvalue()
        self.assertIn("failed to restore driver_override", stderr_text)
        self.assertIn("failed to rebind 0000:01:00.4 back to nvidia", stderr_text)
        self.assertEqual(writes[-1], ("/sys/bus/pci/drivers/nvidia/bind", "0000:01:00.4"))

    def test_unreadable_qemu_cmdline_is_handled_and_supervisor_retains_vfio_lock(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pidfile = root / "qemu.pid"
            pidfile.write_text("999999\n")

            # Unreadable /proc/<pid>/cmdline while PID still exists must attempt signals and raise.
            signals_sent: list[int] = []

            def _fake_kill(pid: int, sig: int) -> None:
                if sig == 0:
                    raise PermissionError("hidepid")
                signals_sent.append(int(sig))

            with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("hidepid")), mock.patch.object(
                harness.os, "kill", side_effect=_fake_kill
            ), mock.patch.object(harness.time, "sleep"):
                # Shorten monotonic wait loops cleanly by advancing clock on every call.
                clock = [0.0]

                def _tick() -> float:
                    clock[0] += 10.0
                    return clock[0]

                with mock.patch.object(harness.time, "monotonic", side_effect=_tick):
                    with self.assertRaises(harness.QemuStillAliveError) as ctx:
                        harness.ensure_qemu_exited(pidfile, marker="initramfs.cpio.gz", use_sudo=False, grace_sec=0.1)
            self.assertEqual(ctx.exception.pid, 999999)
            self.assertTrue(len(signals_sent) >= 2)

            # Readonly lock file (simulating root-created lock under umask 022) can still be locked,
            # and transfer_to_supervisor keeps the lock held across ExitStack unwind until target exits.
            lock_dir = root / "locks"
            lock_dir.mkdir()
            ro_lock = lock_dir / "vfio-group-55.lock"
            ro_lock.write_bytes(b"1\n")
            ro_lock.chmod(0o444)
            with harness.acquire_vfio_group_lock(55, lock_dir=lock_dir):
                with self.assertRaises(RuntimeError):
                    with harness.acquire_vfio_group_lock(55, lock_dir=lock_dir):
                        pass

            marker = f"marker-{os.getpid()}"
            dummy = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", "qemu-system", marker],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                with harness.acquire_vfio_group_lock(56, lock_dir=lock_dir) as res:
                    res.transfer_to_supervisor(dummy.pid, marker)
                # Even after exiting `with`, the detached supervisor must still hold group 56.
                with self.assertRaises(RuntimeError) as ctx2:
                    with harness.acquire_vfio_group_lock(56, lock_dir=lock_dir):
                        pass
                self.assertIn("already reserved", str(ctx2.exception))
            finally:
                dummy.terminate()
                dummy.wait(timeout=5)

            # Once dummy exits, supervisor releases the lock within a couple of polling intervals.
            acquired = False
            for _ in range(40):
                try:
                    with harness.acquire_vfio_group_lock(56, lock_dir=lock_dir):
                        acquired = True
                        break
                except RuntimeError:
                    time.sleep(0.1)
            self.assertTrue(acquired)


if __name__ == "__main__":
    unittest.main()
