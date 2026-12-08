"""Verify incremental rebuilds using the production Rust library recipe."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class KernelMakeFlagsTests(unittest.TestCase):
    def test_changing_ibt_rebuilds_an_existing_rust_library_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("utils.mk", "src/nvidia/Makefile", "tools/timer-timeout-build-product.py",
                         "src/common/abi/src/lib.rs"):
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            for name in ("src/nvidia/src", "src/nvidia/kernel", "kernel-open/nvidia", "headers"):
                (root / name).mkdir(parents=True)
            library = root / "kernel-open/nvidia/libnv_rs_abi.rlib"
            compiler = root / "record-arguments"
            compiler.write_text('#!/bin/sh\nfor output do :; done\nprintf "%s\\n" "$@" > "$output"\n')
            compiler.chmod(0o755)
            env = dict(os.environ, RUSTC=str(compiler), NV_RS_ARCH="x86_64", KERNEL_OUTPUT=str(root / "headers"))

            def build(ibt):
                return subprocess.run(["make", "-C", str(root / "src/nvidia"), str(library),
                                       f"NV_RS_KERNEL_IBT={ibt}"], env=env, capture_output=True, text=True, check=True)

            build(0)
            self.assertNotIn("cf-protection=branch", library.read_text().splitlines())
            build(1)
            self.assertIn("cf-protection=branch", library.read_text().splitlines())
            self.assertNotIn("--crate-name", build(1).stdout)


if __name__ == "__main__":
    unittest.main()
