"""Exercise the parser's display callback with four software NV12 surfaces."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class MediaFrameOrderTests(unittest.TestCase):
    def test_only_the_expected_frame_sequence_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "frames"
            source = Path(__file__).with_name("media_frame_order.c")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-Wall", "-Wextra", "-Werror", str(source),
                            "-ldl", "-o", str(probe)], check=True)
            for mode in ("original", "repeat", "swap", "flat"):
                with self.subTest(mode=mode):
                    result = subprocess.run([str(probe), mode], capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(mode != "original"), result.stderr)
