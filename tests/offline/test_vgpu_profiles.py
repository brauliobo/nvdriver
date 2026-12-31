from contextlib import suppress
import errno
import os
import signal
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import vgpu_profiles
from vgpu_profiles import _stop_guests, configure, guest_command, parse_profiles, run_guests


def _make_pci(
    root: Path, *, pf_driver: str = "nvidia_rs", numvfs: int = 2, totalvfs: int = 8,
    vf_bdfs: list[str] | None = None, vf_drivers: dict[str, str | None] | None = None,
    shared_iommu: bool = False,
) -> tuple[Path, list[str]]:
    bdfs = vf_bdfs or ["0000:02:00.0", "0000:02:00.1"]
    pf = root / "devices/0000:01:00.0"
    pf.mkdir(parents=True)
    for name in ("nvidia_rs", "nvidia_rs_vfio_pci", "other_drv"):
        (root / "drivers" / name).mkdir(parents=True)
    if pf_driver:
        (pf / "driver").symlink_to(root / "drivers" / pf_driver)
    for attr, val in (("sriov_numvfs", numvfs), ("sriov_totalvfs", totalvfs), ("sriov_drivers_autoprobe", 1)):
        (pf / attr).write_text(f"{val}\n")
    (root / "devices/pci_bus/0000:01").mkdir(parents=True)
    for idx, bdf in enumerate(bdfs):
        vf = root / "devices" / bdf
        (vf / "iommu_group/devices" / bdf).mkdir(parents=True)
        if shared_iommu and idx == 0:
            (vf / "iommu_group/devices/0000:02:00.7").mkdir(parents=True)
        drv = "nvidia_rs_vfio_pci" if vf_drivers is None else vf_drivers.get(bdf)
        if drv is not None:
            (vf / "driver").symlink_to(root / "drivers" / drv)
        (pf / f"virtfn{idx}").symlink_to(vf)
    return pf, bdfs


def _patch_write_failure(pred, exc: OSError):
    real_write = vgpu_profiles.write_setting
    def wrapped(path: Path, value: str | int) -> None:
        if pred(path):
            raise exc
        real_write(path, value)
    return mock.patch.object(vgpu_profiles, "write_setting", side_effect=wrapped)


class ProfileTests(unittest.TestCase):
    def test_parse_profiles_validation(self):
        valid = parse_profiles([
            {"vram_mb": 2048, "bar1_mb": 128, "plugin_heap_mb": 64, "device_id": 0x1234},
            {"vram_mb": 0, "bar1_mb": 0, "plugin_heap_mb": 0, "sub_vendor_id": 0x10de, "sub_device_id": 0x0001},
        ])
        self.assertEqual(len(valid), 2)
        for data in (
            None, [], [None], [{"vram_mb": True}], [{"vram_mb": -1}], [{"vram_mb": 1 << 32}],
            [{"bar1_mb": 30}], [{"plugin_heap_mb": 32}], [{"device_id": 0}], [{"device_id": 0xffff}], [{"channels": 8}],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_profiles(data)

    def test_configure_profiles_and_guest_command(self):
        profiles = parse_profiles([
            {"vram_mb": 2048, "bar1_mb": 128, "device_id": 0x1234, "sub_vendor_id": 0x10de, "sub_device_id": 0x42},
            {"vram_mb": 4096},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            _, bdfs = _make_pci(pci, vf_drivers={"0000:02:00.0": None, "0000:02:00.1": "nvidia_rs_vfio_pci"})
            configured = configure(pci, "0000:01:00.0", profiles)
            self.assertEqual([bdf for bdf, _ in configured], bdfs)
            self.assertEqual((pci / "devices" / bdfs[0] / "driver_override").read_text(), "nvidia_rs_vfio_pci\n")
            self.assertEqual((pci / "drivers/nvidia_rs_vfio_pci/bind").read_text(), f"{bdfs[0]}\n")
            for (bdf, snapshot), sizes in zip(configured, ["2048 128 0", "4096 0 0"], strict=True):
                self.assertEqual((pci / "devices" / bdf / "vgpu_profile").read_text(), snapshot + "\n")
                self.assertEqual(snapshot.rsplit(" ", 1)[0], sizes)
                self.assertEqual(uuid.UUID(snapshot.rsplit(" ", 1)[1]).version, 4)
            argv = guest_command(*configured[0], profiles[0], "true")
            self.assertNotIn("--driver", argv)
            self.assertEqual(argv[argv.index("--profile-snapshot") + 1], configured[0][1])
            self.assertEqual(argv[-6:], ["--pci-device-id", "0x1234", "--pci-sub-vendor-id", "0x10de", "--pci-sub-device-id", "0x0042"])

    def test_configure_fresh_vfs_rescan_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            pf, _ = _make_pci(pci, numvfs=0, vf_bdfs=["0000:01:00.4"])
            configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 1024}]))
            self.assertEqual((pf / "sriov_numvfs").read_text(), "1\n")
            self.assertEqual((pci / "devices/pci_bus/0000:01/rescan").read_text(), "1\n")
            self.assertEqual((pf / "sriov_drivers_autoprobe").read_text(), "1\n")
            (pf / "sriov_numvfs").write_text("0\n")
            with _patch_write_failure(lambda p: p.name == "rescan", OSError(errno.EIO, "rescan")), self.assertRaises(OSError):
                configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 1024}]))
            self.assertEqual((pf / "sriov_drivers_autoprobe").read_text(), "1\n")
        profiles = parse_profiles([{"vram_mb": 2048}, {"vram_mb": 4096}])
        for name, kwargs, pattern in (
            ("pf_driver", {"pf_driver": "other_drv"}, "bind the PF to nvidia_rs"),
            ("totalvfs", {"totalvfs": 1, "numvfs": 0}, "exceeds sriov_totalvfs"),
            ("numvfs", {"numvfs": 3}, "already has 3 enabled VFs"),
            ("vf_driver", {"vf_drivers": {"0000:02:00.0": "other_drv", "0000:02:00.1": None}}, "bound to other_drv"),
            ("iommu", {"shared_iommu": True}, "needs its own IOMMU group"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                _make_pci(Path(tmp), **kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    configure(Path(tmp), "0000:01:00.0", profiles)
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            _, bdfs = _make_pci(pci)
            pred = lambda p: p.parent.name == bdfs[1] and p.name == "vgpu_profile"
            with _patch_write_failure(pred, OSError(errno.EBUSY, "busy")), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", profiles)
            self.assertEqual(ctx.exception.errno, errno.EBUSY)
            self.assertIn(f"already committed VFs: {bdfs[0]}", str(ctx.exception))

    def test_stop_guests_and_run_guests_lifecycle(self):
        code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('r', flush=True); time.sleep(60)"
        stubborn = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(stubborn.stdout.readline().strip(), "r")
            stubborn.stdout.close()
            _stop_guests([stubborn], term_grace_s=0.1)
            self.assertEqual(stubborn.poll(), -int(signal.SIGKILL))
        finally:
            if stubborn.poll() is None:
                stubborn.kill(); stubborn.wait()

        applied = [
            ("0000:02:00.0", "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"),
            ("0000:02:00.1", "4096 0 0 76738cfc-717f-4617-91a6-44fa2e5437cf"),
        ]
        profiles = [{"vram_mb": 2048, "bar1_mb": 128}, {"vram_mb": 4096}]
        sleep_cmd = [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"]
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td) / "ok"
            with mock.patch.object(vgpu_profiles, "guest_command", return_value=[sys.executable, "-c", "print('hi')"]):
                self.assertEqual(run_guests(applied, profiles, "true", logs), [0, 0])
            self.assertEqual((logs / "0000:02:00.0.log").read_text().strip(), "hi")
            bad_logs = Path(td) / "bad_log"
            (bad_logs / "0000:02:00.1.log").mkdir(parents=True)
            spawned, opened, pids = [], [], []
            spawn_sleep = lambda _c, **kw: spawned.append(p := real_popen(sleep_cmd, **kw)) or p
            with mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=spawn_sleep), self.assertRaises(IsADirectoryError):
                run_guests(applied, profiles, "true", bad_logs)
            self.assertIsNotNone(spawned.pop().poll())

            def fail_second(_cmd, **kwargs):
                opened.append(kwargs["stdout"])
                if not spawned:
                    return spawn_sleep(_cmd, **kwargs)
                raise OSError("runner exec failed")

            with mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=fail_second), self.assertRaisesRegex(OSError, "runner exec failed"):
                run_guests(applied, profiles, "true", Path(td) / "popen_err")
            self.assertIsNotNone(spawned.pop().poll())
            self.assertTrue(all(f.closed for f in opened))

            def popen_sigterm(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                pids.append(proc.pid)
                os.kill(os.getpid(), signal.SIGTERM)
                return proc

            try:
                with mock.patch.object(vgpu_profiles, "guest_command", return_value=sleep_cmd), \
                        mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=popen_sigterm), \
                        self.assertRaises(SystemExit) as ctx:
                    run_guests(applied[:1], profiles[:1], "true", Path(td) / "sigterm")
                self.assertEqual(ctx.exception.code, 128 + int(signal.SIGTERM))
                with self.assertRaises(ProcessLookupError):
                    os.kill(pids[0], 0)
            finally:
                for pid in pids:
                    with suppress(ProcessLookupError): os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
