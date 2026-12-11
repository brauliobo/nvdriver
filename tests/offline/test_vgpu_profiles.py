import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path[:0] = [str(TOOLS), str(TOOLS / "vm")]

from run_vfio_guest import build_vfio_device_arg
from vgpu_profiles import configure, guest_command, parse_profiles


class ProfileTests(unittest.TestCase):
    def test_invalid_profiles(self):
        for data in (
            [], [None], [{"vram_mb": True}], [{"vram_mb": -1}], [{"vram_mb": 1 << 32}],
            [{"bar1_mb": 30}], [{"plugin_heap_mb": 32}], [{"device_id": 0xffff}], [{"channels": 8}],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_profiles(data)

    def test_profile_configuration_and_guest_identity(self):
        profiles = parse_profiles([{"vram_mb": 2048, "bar1_mb": 128, "device_id": 0x1234}, {"vram_mb": 4096}])
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            pf_bdf = "0000:01:00.0"
            pf = pci / "devices" / pf_bdf
            pf.mkdir(parents=True)
            for name in ("nvidia_rs", "nvidia_rs_vfio_pci"):
                (pci / "drivers" / name).mkdir(parents=True)
            (pf / "driver").symlink_to(pci / "drivers/nvidia_rs")
            (pf / "sriov_numvfs").write_text("2\n")
            (pf / "sriov_totalvfs").write_text("8\n")
            bdfs = ["0000:02:00.0", "0000:02:00.1"]
            for index, bdf in enumerate(bdfs):
                vf = pci / "devices" / bdf
                (vf / "iommu_group/devices" / bdf).mkdir(parents=True)
                (vf / "driver").symlink_to(pci / "drivers/nvidia_rs_vfio_pci")
                (pf / f"virtfn{index}").symlink_to(vf)
            self.assertEqual(configure(pci, pf_bdf, profiles), bdfs)
            for bdf, settings in zip(bdfs, ["2048 128 0\n", "4096 0 0\n"], strict=True):
                vf = pci / "devices" / bdf
                self.assertEqual((vf / "vgpu_profile").read_text(), settings)
                self.assertEqual([p.name for p in vf.glob("vgpu_*")], ["vgpu_profile"])
            self.assertEqual(guest_command(bdfs[0], profiles[0], "stock", "true")[-2:],
                             ["--pci-device-id", "0x1234"])
            self.assertEqual(build_vfio_device_arg(bdfs[0], "rp0", pci_ids={"device-id": 0x1234}),
                             "vfio-pci,host=0000:02:00.0,bus=rp0,x-pci-device-id=0x1234")


if __name__ == "__main__":
    unittest.main()
