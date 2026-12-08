"""Exercise the EDU module's staging and Kbuild includes without a kernel toolchain."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GuestModuleBuildTests(unittest.TestCase):
    def test_external_target_uses_guest_kernel_header_probes(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            checkout = scratch / "checkout"
            script = checkout / "tools/vm/build_guest_test.sh"
            script.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / "tools/vm/build_guest_test.sh", script)
            for name in ("abi", "kernel-open", "tests"):
                (checkout / name).symlink_to(ROOT / name, target_is_directory=True)
            external_target = scratch / "artifacts"
            external_target.mkdir()
            (checkout / "target").symlink_to(external_target, target_is_directory=True)

            # Run the actual staging commands and Makefile, skipping code generation.
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            kernel = scratch / "kernel"
            header = kernel / "include/linux/timer.h"
            header.parent.mkdir(parents=True)
            header.write_text("int timer_delete_sync(struct timer_list *);\n")
            (kernel / "Makefile").write_text(
                "src := $(realpath $(M))\n"
                "srctree := $(CURDIR)\n"
                "objtree := $(CURDIR)\n"
                "include $(src)/Makefile\n"
                "modules:\n"
                '\t@test -n "$(filter -DNV_RS_HAVE_TIMER_DELETE_SYNC,$(ccflags-y))"\n'
            )
            result = subprocess.run(
                ["sh", str(script)], capture_output=True, text=True,
                env=dict(os.environ, KERNEL_OUTPUT=str(kernel), RUSTC="true",
                         PATH=f"{bin_dir}:{os.environ['PATH']}"),
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
