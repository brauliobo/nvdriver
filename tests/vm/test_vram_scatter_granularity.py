"""Run the scatter probe with CPU buffers and a configurable CUDA VMM granularity."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ScatterGranularityTests(unittest.TestCase):
    def test_scatter_sizes_remain_larger_than_one_hole(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = Path(directory) / "libcuda.so.1"
            source = Path(__file__).with_name("scatter_runtime.c")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                            str(source), "-o", str(lib)], check=True)
            (lib.parent / "libcublas.so.12").symlink_to(lib.name)
            for gran, expected in ((2, 44), (8, 48), (16, 48), (128, None)):
                with self.subTest(gran=gran):
                    result = subprocess.run([sys.executable, str(ROOT / "tools/vm/vram_scatter_probe.py")],
                                            env={"LD_LIBRARY_PATH": directory, "TEST_GRAN_MIB": str(gran)},
                                            capture_output=True, text=True)
                    if expected is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("VMM allocation granularity", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertRegex(result.stdout, rf"VMM_SCATTER_ALLOC_OK .* size={expected}MiB")
                        self.assertIn("VRAM_SCATTER_PROBE_PASS", result.stdout)
