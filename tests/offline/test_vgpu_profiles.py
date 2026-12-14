import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path[:0] = [str(TOOLS), str(TOOLS / "vm")]

from run_vfio_guest import build_vfio_device_arg, resume_with_profile
from vgpu_profiles import configure, guest_command, parse_profiles, run_guests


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
            configured = configure(pci, pf_bdf, profiles)
            self.assertEqual([bdf for bdf, _ in configured], bdfs)
            for (bdf, snapshot), sizes in zip(configured, ["2048 128 0", "4096 0 0"], strict=True):
                vf = pci / "devices" / bdf
                self.assertEqual((vf / "vgpu_profile").read_text(), snapshot + "\n")
                self.assertEqual(snapshot.rsplit(" ", 1)[0], sizes)
                self.assertEqual(uuid.UUID(snapshot.rsplit(" ", 1)[1]).version, 4)
                self.assertEqual([p.name for p in vf.glob("vgpu_*")], ["vgpu_profile"])
            argv = guest_command(*configured[0], profiles[0], "true")
            self.assertNotIn("--driver", argv)
            self.assertEqual(argv[argv.index("--profile-snapshot") + 1], configured[0][1])
            self.assertEqual(argv[-2:], ["--pci-device-id", "0x1234"])
            self.assertEqual(build_vfio_device_arg(bdfs[0], "rp0", pci_ids={"device-id": 0x1234}),
                             "vfio-pci,host=0000:02:00.0,bus=rp0,x-pci-device-id=0x1234")


    def test_fresh_vfs_get_their_bars_from_a_rescan_of_the_pf_bus(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            pf_bdf, vf_bdf = "0000:01:00.0", "0000:01:00.4"
            pf, vf = pci / "devices" / pf_bdf, pci / "devices" / vf_bdf
            pf.mkdir(parents=True)
            for name in ("nvidia_rs", "nvidia_rs_vfio_pci"):
                (pci / "drivers" / name).mkdir(parents=True)
            (pf / "driver").symlink_to(pci / "drivers/nvidia_rs")
            (pf / "sriov_numvfs").write_text("0\n")
            (pf / "sriov_totalvfs").write_text("8\n")
            (pf / "sriov_drivers_autoprobe").write_text("1\n")
            bus = pci / "devices/pci_bus/0000:01"
            bus.mkdir(parents=True)
            (vf / "iommu_group/devices" / vf_bdf).mkdir(parents=True)
            (vf / "driver").symlink_to(pci / "drivers/nvidia_rs_vfio_pci")
            (pf / "virtfn0").symlink_to(vf)
            configure(pci, pf_bdf, parse_profiles([{"vram_mb": 1024}]))
            self.assertEqual((pf / "sriov_numvfs").read_text(), "1\n")
            self.assertEqual((bus / "rescan").read_text(), "1\n")
            self.assertEqual((pf / "sriov_drivers_autoprobe").read_text(), "1\n")

    @unittest.skipUnless(shutil.which("qemu-system-x86_64"), "QEMU is required")
    def test_paused_qemu_requires_the_expected_profile_snapshot(self):
        expected = "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"
        for snapshot in (expected, "4096 128 0 76738cfc-717f-4617-91a6-44fa2e5437cf"):
            with self.subTest(snapshot=snapshot), tempfile.TemporaryDirectory() as directory:
                endpoint = Path(directory) / "qmp"
                active = Path(directory) / "active"
                active.write_text(snapshot + "\n")
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                    listener.bind(str(endpoint))
                    listener.listen(1)
                    qemu = subprocess.Popen([
                        "qemu-system-x86_64", "-machine", "q35,accel=tcg", "-nodefaults",
                        "-display", "none", "-S", "-qmp", f"unix:{endpoint},server=off",
                    ])
                    try:
                        if snapshot == expected:
                            resume_with_profile(listener, active, expected, deadline=time.monotonic() + 10)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "different profile generation"):
                                resume_with_profile(listener, active, expected, deadline=time.monotonic() + 10)
                    finally:
                        qemu.terminate()
                        qemu.wait(timeout=10)

    def test_a_handshake_past_its_deadline_never_resumes_the_guest(self):
        expected = "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"
        with tempfile.TemporaryDirectory() as directory:
            endpoint = Path(directory) / "qmp"
            active = Path(directory) / "active"
            active.write_text(expected + "\n")
            commands, hang_ups = [], []

            def slow_qemu():
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer, peer.makefile("rb") as qmp:
                    peer.connect(str(endpoint))
                    peer.sendall(b'{"QMP": {}}\n')
                    while line := qmp.readline():
                        commands.append(json.loads(line)["execute"])
                        time.sleep(0.3)
                        answer = {"status": "prelaunch"} if commands[-1] == "query-status" else {}
                        try:
                            peer.sendall(json.dumps({"return": answer}).encode() + b"\n")
                        except BrokenPipeError as error:
                            hang_ups.append(error)
                            return

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(endpoint))
                listener.listen(1)
                peer = threading.Thread(target=slow_qemu)
                peer.start()
                try:
                    with self.assertRaises(TimeoutError):
                        resume_with_profile(listener, active, expected, deadline=time.monotonic() + 0.5)
                finally:
                    peer.join(timeout=5)
            self.assertNotIn("cont", commands)
            self.assertEqual(commands, ["qmp_capabilities", "query-status"])
            self.assertEqual(len(hang_ups), 1)

    def test_run_guests_stops_started_runners_on_later_log_open_failure(self):
        applied = [
            ("0000:02:00.0", "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"),
            ("0000:02:00.1", "2048 128 0 76738cfc-717f-4617-91a6-44fa2e5437cf"),
        ]
        profiles = [{"vram_mb": 2048, "bar1_mb": 128}, {"vram_mb": 2048, "bar1_mb": 128}]
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td) / "logs"
            logs.mkdir()
            # Force opening the second guest's log to fail with IsADirectoryError.
            (logs / "0000:02:00.1.log").mkdir()
            spawned = []
            real_popen = subprocess.Popen

            def fake_popen(_cmd, **kwargs):
                proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
                spawned.append(proc)
                return proc

            with mock.patch("vgpu_profiles.subprocess.Popen", side_effect=fake_popen):
                with self.assertRaises(IsADirectoryError):
                    run_guests(applied, profiles, "true", logs)

            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].poll(), "earlier runner was left running after log open failure")

    def test_run_guests_stops_started_runners_on_later_popen_failure(self):
        applied = [
            ("0000:02:00.0", "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"),
            ("0000:02:00.1", "2048 128 0 76738cfc-717f-4617-91a6-44fa2e5437cf"),
        ]
        profiles = [{"vram_mb": 2048, "bar1_mb": 128}, {"vram_mb": 2048, "bar1_mb": 128}]
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td) / "logs"
            spawned = []
            opened_logs = []
            real_popen = subprocess.Popen

            def fake_popen(_cmd, **kwargs):
                opened_logs.append(kwargs["stdout"])
                if not spawned:
                    proc = real_popen(
                        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"],
                        **kwargs,
                    )
                    spawned.append(proc)
                    return proc
                raise OSError("runner exec failed")

            with mock.patch("vgpu_profiles.subprocess.Popen", side_effect=fake_popen):
                with self.assertRaisesRegex(OSError, "runner exec failed"):
                    run_guests(applied, profiles, "true", logs)

            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].poll(), "earlier runner was left running after sibling Popen failure")
            self.assertEqual(len(opened_logs), 2)
            self.assertTrue(all(f.closed for f in opened_logs))


if __name__ == "__main__":
    unittest.main()
