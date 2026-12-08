"""Exercise the EDU runner's reporting with simulated subprocess outcomes."""

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "tools/vm/run_guest.py"
sys.path.insert(0, str(MODULE.parent))


class GuestReportTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.runner = self.root / "tools/vm/run_guest.py"
        self.runner.parent.mkdir(parents=True)
        shutil.copyfile(MODULE, self.runner)
        for name in ("vm/vmlinuz", "vm/initramfs.cpio.gz", "vm-module/nv_rs_edu_test.ko"):
            artifact = self.root / "target" / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"synthetic image")
        self.report = self.root / "reports/vm-adapter-validation.json"
        self.report.parent.mkdir()
        self.report.write_text('{"passed": true, "from_previous_run": true}\n', encoding="utf-8")

    def run_fixture(self, launch):
        with (
            patch.object(sys, "argv", [str(self.runner)]),
            patch.object(os, "access", return_value=True),
            patch.object(subprocess, "run", launch),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_status:
                runpy.run_path(str(self.runner), run_name="__main__")

        self.assertEqual(exit_status.exception.code, 1)
        result = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertIs(result["passed"], False)
        self.assertNotIn("from_previous_run", result)
        return result["validation_errors"]

    def test_malformed_serial_result_writes_a_failed_report(self):
        outcome = subprocess.CompletedProcess([], 0, '[timestamp] NV_RS_VM_PASS {"checks":wrong}\n', "")
        errors = self.run_fixture(lambda *args, **kwargs: outcome)
        self.assertIn("unreadable EDU guest result", errors)

    def test_tcg_uses_a_software_cpu_without_the_kvm_group_helper(self):
        def launch(command, **kwargs):
            self.assertEqual(command[0], "qemu-system-x86_64")
            self.assertEqual(command[command.index("-machine") + 1], "q35,accel=tcg")
            self.assertEqual(command[command.index("-cpu") + 1], "max")
            raise OSError("fixture stopped after checking the command")

        with patch.dict(os.environ, NV_RS_VM_ACCEL="tcg"):
            self.run_fixture(launch)

    def test_launch_failure_writes_a_failed_report(self):
        def no_qemu(*args, **kwargs):
            raise FileNotFoundError("synthetic qemu command unavailable")

        errors = self.run_fixture(no_qemu)
        self.assertTrue(any(error.startswith("cannot launch EDU guest:") for error in errors))

    def test_non_utf8_diagnostics_replace_the_previous_report(self):
        run = subprocess.run

        def noisy_guest(_args, **kwargs):
            return run(
                [sys.executable, "-c",
                 r"import os; os.write(1, b'guest:\xff\n'); os.write(2, b'qemu:\xfe\n')"],
                **kwargs,
            )

        self.run_fixture(noisy_guest)
        serial = self.report.with_name("vm-adapter-serial.log").read_text(encoding="utf-8")
        self.assertIn("guest:\ufffd", serial)
        self.assertIn("qemu:\ufffd", serial)

    def test_missing_build_artifact_writes_a_failed_report(self):
        (self.root / "target/vm/vmlinuz").unlink()
        outcome = subprocess.CompletedProcess([], 1, "", "synthetic missing kernel")
        errors = self.run_fixture(lambda *args, **kwargs: outcome)
        self.assertTrue(any(
            error.startswith("cannot hash EDU guest input target/vm/vmlinuz:")
            for error in errors
        ))

    def test_result_gate_reads_utf8_logs_in_an_ascii_locale(self):
        gate = self.root / "tests/vm/test_result_gate.py"
        gate.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "tests/vm/test_result_gate.py", gate)
        shutil.copyfile(MODULE.with_name("guest_results.py"), self.runner.with_name("guest_results.py"))
        for suffix in ("", "-iommu"):
            stem = f"vm-adapter{suffix}"
            saved = ROOT / "reports" / f"{stem}-serial.log"
            serial = self.report.parent / saved.name
            serial.write_bytes(saved.read_bytes() + "\ndiagnostic: \ufffd\n".encode("utf-8"))
            report_name = f"{stem}-validation.json"
            shutil.copyfile(ROOT / "reports" / report_name, self.report.parent / report_name)

        result = subprocess.run(
            [sys.executable, gate, "-q"], capture_output=True,
            env={**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
