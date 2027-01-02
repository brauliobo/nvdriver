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

int vgpu_bridge_mock_probe(struct pci_dev *pdev, struct nv_rs_vgpu_host_callbacks *cbs)
{
    struct list_head head = { &head, &head };
    if (!pdev || !cbs || IS_ERR(pdev))
        return -EINVAL;
    return list_empty(&head) && pci_physfn(pdev) == pdev->physfn ? 0 : -EIO;
}
"""


class VgpuBridgeMockHeadersTests(unittest.TestCase):
    def _compile(self, source: str, extra_flags: list[str] | None = None) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="nv-vgpu-bridge-mock-") as tmp:
            probe = pathlib.Path(tmp) / "probe.c"
            probe.write_text(source, encoding="utf-8")
            cmd = ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", *(extra_flags or []),
                   f"-I{MOCK_INC}", f"-I{NVIDIA_INC}", "-fsyntax-only", str(probe)]
            return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)

    def test_headers_compile_cleanly_with_vgpu_bridge_h(self) -> None:
        res = self._compile(PROBE_C, ["-DNV_RS_HAVE_IOMMUFD_DEVICE_UNBIND=1"])
        self.assertEqual(res.returncode, 0, f"syntax check failed:\n{res.stderr}")

    def test_iommufd_header_requires_compat_guard(self) -> None:
        res = self._compile("#include <linux/iommufd.h>\n")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("linux/iommufd.h is included only where the compat probe found it", res.stderr)


if __name__ == "__main__":
    unittest.main()
