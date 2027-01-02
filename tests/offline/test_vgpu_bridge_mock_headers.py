#!/usr/bin/env python3
"""Offline syntax check for tests/vgpu-bridge-mock kernel header shims."""

import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
MOCK_INC = REPO / "tests" / "vgpu-bridge-mock"
NVIDIA_INC = REPO / "kernel-open" / "nvidia"

PROBE_C = """
#include <linux/device.h>
#include <linux/err.h>
#include <linux/iommufd.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/printk.h>
#include <linux/slab.h>
#include <linux/types.h>
#include <linux/version.h>
#include <linux/workqueue.h>
#include "vgpu_bridge.h"

int main(void)
{
    struct pci_dev pf = {0};
    struct pci_dev vf = { .physfn = &pf };
    struct list_head head = { &head, &head };
    assert(list_empty(&head));
    assert(pci_physfn(&pf) == &pf);
    assert(pci_physfn(&vf) == &pf);
    assert(!IS_ERR(&pf));
    return 0;
}
"""


class VgpuBridgeMockHeadersTests(unittest.TestCase):
    def _compile(self, source: str, extra_flags: list[str] | None = None,
                 run_binary: bool = False) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="nv-vgpu-bridge-mock-") as tmp:
            probe = pathlib.Path(tmp) / "probe.c"
            probe.write_text(source, encoding="utf-8")
            out_flags = ["-o", str(pathlib.Path(tmp) / "probe")] if run_binary else ["-fsyntax-only"]
            cmd = ["cc", "-std=gnu11", "-UNDEBUG", "-Wall", "-Wextra", "-Werror", *(extra_flags or []),
                   f"-I{MOCK_INC}", f"-I{NVIDIA_INC}", *out_flags, str(probe)]
            res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
            if not run_binary or res.returncode != 0:
                return res
            return subprocess.run([str(pathlib.Path(tmp) / "probe")], check=False, capture_output=True, text=True, timeout=30)

    def test_headers_compile_and_pci_physfn_distinguishes_pf_and_vf(self) -> None:
        res = self._compile(PROBE_C, ["-DNV_RS_HAVE_IOMMUFD_DEVICE_UNBIND=1"], run_binary=True)
        self.assertEqual(res.returncode, 0, f"probe failed:\n{res.stderr}")

    def test_iommufd_header_requires_compat_guard_and_not_exposed_via_types(self) -> None:
        res = self._compile("#include <linux/iommufd.h>\n")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("linux/iommufd.h is included only where the compat probe found it", res.stderr)
        res2 = self._compile("#include <linux/types.h>\nvoid f(struct iommufd_device *d) { iommufd_device_unbind(d); }\n")
        self.assertNotEqual(res2.returncode, 0)

if __name__ == "__main__":
    unittest.main()
