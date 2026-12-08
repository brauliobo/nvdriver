#!/usr/bin/env python3
"""Offline checks for restoring one GPU without unloading a peer."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import gpu_binding


class RestoreTargetTests(unittest.TestCase):
    target = "0000:01:00.0"
    peer = "0000:02:00.0"

    def run_restore(self, target_driver, peer_driver, peer_class="0x030200", module_loaded=True):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            devices = root / "devices"
            stock = root / "drivers/nvidia"
            replacement = root / "drivers/nvidia_rs"
            module = root / "module/nvidia_rs"
            for path in (devices, stock, replacement):
                path.mkdir(parents=True)
            if module_loaded:
                module.mkdir(parents=True)
            drivers = {"nvidia": stock, "nvidia_rs": replacement, "vfio-pci": root / "drivers/vfio-pci"}

            def add_gpu(bdf, name, device_class="0x030200"):
                driver = drivers.get(name)
                device = devices / bdf
                device.mkdir()
                (device / "vendor").write_text("0x10de\n")
                (device / "class").write_text(device_class + "\n")
                if driver is not None:
                    driver.mkdir(parents=True, exist_ok=True)
                    (device / "driver").symlink_to(driver)
                    (driver / bdf).symlink_to(device)

            if target_driver != "missing":
                add_gpu(self.target, target_driver)
            if peer_driver is not None:
                add_gpu(self.peer, peer_driver, peer_class)

            def bind(path, bdf):
                self.assertEqual(path, stock / "bind")
                self.assertEqual(bdf, self.target)
                (devices / bdf / "driver").symlink_to(stock)

            def unload(cmd, **_kwargs):
                self.assertEqual(cmd, ["rmmod", "nvidia_rs"])
                for entry in replacement.iterdir():
                    (devices / entry.name / "driver").unlink()
                    entry.unlink()
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (mock.patch.multiple(gpu_binding, DEVICES=devices, ORIGINAL=stock,
                                      REPLACEMENT=module),
                  mock.patch.object(gpu_binding.os, "geteuid", return_value=0),
                  mock.patch.object(gpu_binding, "blocked_nvidia_task", return_value=None),
                  mock.patch.object(gpu_binding, "smi_row", return_value={"memory_used_mib": 0}),
                  mock.patch.object(gpu_binding.subprocess, "run", side_effect=unload) as rmmod,
                  mock.patch.object(gpu_binding, "write", side_effect=bind) as write,
                  contextlib.redirect_stdout(io.StringIO()) as out):
                code = gpu_binding.main(["restore", self.target])
            return code, json.loads(out.getvalue()), rmmod.call_count, write.call_count

    def test_restoring_stock_or_unbound_target_keeps_other_gpu_bound(self):
        for driver, writes in (("nvidia", 0), (None, 1)):
            with self.subTest(driver=driver):
                result, report, unloads, binds = self.run_restore(driver, "nvidia_rs")
                self.assertEqual(result, 0)
                self.assertEqual(unloads, 0)
                self.assertEqual(binds, writes)
                self.assertEqual(report["bindings_final"][self.peer], "nvidia_rs")

    def test_refuses_global_unload_when_the_target_and_peer_both_use_nvdriver(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia_rs")
        self.assertEqual(result, 1)
        self.assertIn(self.peer, report["error"])
        self.assertEqual((unloads, binds), (0, 0))

    def test_driver_bindings_include_peers_outside_display_inventory(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia_rs", "0x120000")
        self.assertEqual(result, 1)
        self.assertNotIn(self.peer, report["bindings_final"])
        self.assertIn(self.peer, report["error"])
        self.assertEqual((unloads, binds), (0, 0))

    def test_rejects_missing_or_foreign_target_before_unloading(self):
        for driver in ("missing", "vfio-pci"):
            with self.subTest(driver=driver):
                result, _, unloads, binds = self.run_restore(driver, "nvidia_rs")
                self.assertEqual(result, 1)
                self.assertEqual((unloads, binds), (0, 0))

    def test_unbound_target_can_restore_without_nvdriver_loaded(self):
        result, report, unloads, binds = self.run_restore(None, "nvidia", module_loaded=False)
        self.assertEqual(result, 0)
        self.assertEqual((unloads, binds), (0, 1))
        self.assertEqual(report["bindings_final"][self.target], "nvidia")

    def test_restoring_the_only_nvdriver_gpu_still_unloads_and_rebinds(self):
        result, report, unloads, binds = self.run_restore("nvidia_rs", "nvidia")
        self.assertEqual(result, 0)
        self.assertEqual((unloads, binds), (1, 1))
        self.assertEqual(report["bindings_final"][self.target], "nvidia")


if __name__ == "__main__":
    unittest.main()
