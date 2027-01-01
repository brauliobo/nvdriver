import errno
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import vgpu_profiles  # noqa: E402
from vgpu_profiles import DRIVER, configure, parse_profiles  # noqa: E402


def _make_pci(
    root: Path, *, pf_bdf: str = "0000:01:00.0", pf_driver: str | None = "nvidia_rs",
    has_mediator: bool = True, numvfs: int = 2, totalvfs: int = 8, autoprobe: int | None = None,
    vf_specs: list[tuple[str, str | None]] | None = None, extra_group_dev: str | None = None,
) -> Path:
    pf = root / "devices" / pf_bdf
    pf.mkdir(parents=True)
    for name in ("nvidia_rs", "vfio-pci") + ((DRIVER,) if has_mediator else ()):
        (root / "drivers" / name).mkdir(parents=True, exist_ok=True)
    if pf_driver is not None:
        (pf / "driver").symlink_to(root / "drivers" / pf_driver)
    (pf / "sriov_numvfs").write_text(f"{numvfs}\n")
    (pf / "sriov_totalvfs").write_text(f"{totalvfs}\n")
    if autoprobe is not None:
        (pf / "sriov_drivers_autoprobe").write_text(f"{autoprobe}\n")
        (root / "devices/pci_bus" / pf_bdf.rsplit(":", 1)[0]).mkdir(parents=True, exist_ok=True)
    for i, (bdf, drv) in enumerate(vf_specs or [("0000:02:00.0", DRIVER), ("0000:02:00.1", DRIVER)]):
        vf = root / "devices" / bdf
        (vf / "iommu_group/devices" / bdf).mkdir(parents=True)
        if extra_group_dev and i == 0:
            (vf / "iommu_group/devices" / extra_group_dev).mkdir(parents=True)
        if drv:
            (vf / "driver").symlink_to(root / "drivers" / drv)
        (pf / f"virtfn{i}").symlink_to(vf)
    return root


class ProfileTests(unittest.TestCase):
    def test_parse_profiles(self):
        valid = [
            {"vram_mb": 2048, "bar1_mb": 128, "plugin_heap_mb": 64, "device_id": 0x1234},
            {"vram_mb": 0, "bar1_mb": 0, "plugin_heap_mb": 0, "sub_vendor_id": 1, "sub_device_id": 0xFFFE},
            {},
        ]
        self.assertEqual(parse_profiles(valid), valid)
        bad = ([], {}, [None], [{"vram_mb": True}], [{"vram_mb": -1}], [{"vram_mb": 1 << 32}], [{"bar1_mb": 30}],
               [{"plugin_heap_mb": 32}], [{"device_id": 0}], [{"device_id": 0xFFFF}], [{"device_id": True}], [{"channels": 8}])
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_profiles(data)

    def test_configure_snapshots_and_fresh_vf_rescan(self):
        profiles = parse_profiles([{"vram_mb": 2048, "bar1_mb": 128, "device_id": 0x1234}, {"vram_mb": 4096}])
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), vf_specs=[("0000:02:00.0", DRIVER), ("0000:02:00.1", None)])
            configured = configure(pci, "0000:01:00.0", profiles)
            self.assertEqual([bdf for bdf, _ in configured], ["0000:02:00.0", "0000:02:00.1"])
            for (bdf, snap), sizes in zip(configured, ["2048 128 0", "4096 0 0"], strict=True):
                self.assertEqual((pci / "devices" / bdf / "vgpu_profile").read_text(), snap + "\n")
                self.assertEqual((snap.rsplit(" ", 1)[0], uuid.UUID(snap.rsplit(" ", 1)[1]).version), (sizes, 4))
            self.assertEqual((pci / "devices/0000:02:00.1/driver_override").read_text(), f"{DRIVER}\n")
            self.assertEqual((pci / f"drivers/{DRIVER}/bind").read_text(), "0000:02:00.1\n")
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)])
            configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 1024}]))
            pf = pci / "devices/0000:01:00.0"
            self.assertEqual([(pf / "sriov_numvfs").read_text(), (pci / "devices/pci_bus/0000:01/rescan").read_text(),
                              (pf / "sriov_drivers_autoprobe").read_text()], ["1\n", "1\n", "1\n"])

    def test_configure_errors_and_partial_commit(self):
        p1 = parse_profiles([{"vram_mb": 2048}])
        for kwargs, profs, pattern in [
            ({}, [], "nonempty"), ({"pf_driver": "vfio-pci"}, p1, "nvidia_rs"),
            ({"has_mediator": False}, p1, "mediator"), ({"totalvfs": 0, "numvfs": 0}, p1, "sriov_totalvfs"),
            ({"numvfs": 3}, p1, "already has 3"),
            ({"numvfs": 1, "vf_specs": [("0000:02:00.0", "vfio-pci")]}, p1, "bound to vfio-pci"),
            ({"numvfs": 1, "vf_specs": [("0000:02:00.0", DRIVER)], "extra_group_dev": "0000:02:00.7"}, p1, "IOMMU"),
        ]:
            with self.subTest(pattern=pattern), tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, pattern):
                configure(_make_pci(Path(tmp), **kwargs), "0000:01:00.0", profs)
        with tempfile.TemporaryDirectory() as tmp:
            pci, real_write = _make_pci(Path(tmp)), vgpu_profiles.write_setting
            def fail_second(path: Path, value: str | int) -> None:
                if path.parent.name == "0000:02:00.1" and path.name == "vgpu_profile":
                    raise OSError(errno.EBUSY, "Device or resource busy", str(path))
                real_write(path, value)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=fail_second), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 2048}, {"vram_mb": 4096}]))
            self.assertEqual(ctx.exception.errno, errno.EBUSY)
            self.assertIn("already committed VFs: 0000:02:00.0", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
