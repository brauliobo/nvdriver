import contextlib, errno, io, json, signal, subprocess, sys, tempfile, unittest, uuid
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path[:0] = [str(TOOLS), str(TOOLS / "vm")]
import run_vfio_guest  # noqa: E402
import vgpu_profiles  # noqa: E402
from vgpu_profiles import DRIVER, _stop_guests, configure, guest_command, main, parse_profiles, run_guests  # noqa: E402


def _make_pci(root: Path, pf_driver="nvidia_rs", has_mediator=True, numvfs=2, totalvfs=8, autoprobe=None, vf_specs=None, extra_dev=None) -> Path:
    pf = root / "devices/0000:01:00.0"
    pf.mkdir(parents=True)
    for name in ("nvidia_rs", "vfio-pci") + ((DRIVER,) if has_mediator else ()):
        (root / "drivers" / name).mkdir(parents=True, exist_ok=True)
    if pf_driver is not None: (pf / "driver").symlink_to(root / "drivers" / pf_driver)
    (pf / "sriov_numvfs").write_text(f"{numvfs}\n"); (pf / "sriov_totalvfs").write_text(f"{totalvfs}\n")
    if autoprobe is not None:
        (pf / "sriov_drivers_autoprobe").write_text(f"{autoprobe}\n")
        (root / "devices/pci_bus/0000:01").mkdir(parents=True, exist_ok=True)
    for i, (bdf, drv) in enumerate(vf_specs or [("0000:02:00.0", DRIVER), ("0000:02:00.1", DRIVER)]):
        vf = root / "devices" / bdf
        (vf / "iommu_group/devices" / bdf).mkdir(parents=True)
        if extra_dev and i == 0: (vf / "iommu_group/devices" / extra_dev).mkdir(parents=True)
        if drv: (vf / "driver").symlink_to(root / "drivers" / drv)
        (pf / f"virtfn{i}").symlink_to(vf)
    return root


class ProfileTests(unittest.TestCase):
    def test_parse_profiles(self):
        valid = [{"vram_mb": 2048, "bar1_mb": 128, "plugin_heap_mb": 64, "device_id": 0x1234, "sub_vendor_id": 0x10DE, "sub_device_id": 0xFFFE},
                 {"vram_mb": 0, "bar1_mb": 0, "plugin_heap_mb": 0, "device_id": 1}, {}]
        self.assertEqual(parse_profiles(valid), valid)
        for data in ([], {}, [None], [{"vram_mb": True}], [{"vram_mb": -1}], [{"vram_mb": 1 << 32}], [{"bar1_mb": 30}],
                     [{"plugin_heap_mb": 32}], [{"device_id": 0}], [{"device_id": 0xFFFF}], [{"sub_vendor_id": True}], [{"channels": 8}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_profiles(data)

    def test_configure_snapshots_and_rescan(self):
        profiles = parse_profiles([{"vram_mb": 2048, "bar1_mb": 128}, {"vram_mb": 4096}])
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), vf_specs=[("0000:02:00.0", DRIVER), ("0000:02:00.1", None)])
            out = configure(pci, "0000:01:00.0", profiles)
            self.assertEqual([b for b, _ in out], ["0000:02:00.0", "0000:02:00.1"])
            for (bdf, snap), sizes in zip(out, ["2048 128 0", "4096 0 0"], strict=True):
                self.assertEqual(((pci / "devices" / bdf / "vgpu_profile").read_text(), snap.rsplit(" ", 1)[0],
                                  uuid.UUID(snap.rsplit(" ", 1)[1]).version), (snap + "\n", sizes, 4))
            self.assertEqual(((pci / "devices/0000:02:00.1/driver_override").read_text(), (pci / f"drivers/{DRIVER}/bind").read_text()),
                             (f"{DRIVER}\n", "0000:02:00.1\n"))
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)])
            configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 1024}]))
            pf = pci / "devices/0000:01:00.0"
            self.assertEqual([(pf / "sriov_numvfs").read_text(), (pci / "devices/pci_bus/0000:01/rescan").read_text(),
                              (pf / "sriov_drivers_autoprobe").read_text()], ["1\n", "1\n", "1\n"])

    def test_configure_errors_rescan_rollback_and_partial_commit(self):
        p1, real_write = parse_profiles([{"vram_mb": 2048}]), vgpu_profiles.write_setting
        for kw, profs, pat in [({}, [], "nonempty"), ({"pf_driver": "vfio-pci"}, p1, "nvidia_rs"), ({"has_mediator": False}, p1, "mediator"),
                               ({"totalvfs": 0, "numvfs": 0}, p1, "sriov_totalvfs"), ({"numvfs": 3}, p1, "already has 3"),
                               ({"numvfs": 1, "vf_specs": [("0000:02:00.0", "vfio-pci")]}, p1, "bound to vfio-pci"),
                               ({"numvfs": 1, "vf_specs": [("0000:02:00.0", DRIVER)], "extra_dev": "0000:02:00.7"}, p1, "IOMMU")]:
            with self.subTest(pat=pat), tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, pat):
                configure(_make_pci(Path(tmp), **kw), "0000:01:00.0", profs)
        with tempfile.TemporaryDirectory() as tmp:
            pci, fail_once = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)]), [True]
            def flaky(path: Path, val: str | int) -> None:
                if path.name == "rescan" and fail_once[0]:
                    fail_once[0] = False; raise OSError(errno.EIO, "rescan failed", str(path))
                real_write(path, val)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=flaky):
                with self.assertRaises(OSError): configure(pci, "0000:01:00.0", p1)
                self.assertEqual([(pci / "devices/0000:01:00.0/sriov_numvfs").read_text(), (pci / "devices/0000:01:00.0/sriov_drivers_autoprobe").read_text()], ["0\n", "1\n"])
                configure(pci, "0000:01:00.0", p1)
                self.assertEqual((pci / "devices/pci_bus/0000:01/rescan").read_text(), "1\n")
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)])
            def fail_restore(path: Path, val: str | int) -> None:
                if path.name == "sriov_drivers_autoprobe" and val == 1: raise OSError(errno.EIO, "io", str(path))
                real_write(path, val)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=fail_restore), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", p1)
            self.assertIn(f"echo 1 > {pci / 'devices/0000:01:00.0/sriov_drivers_autoprobe'}", str(ctx.exception))
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp))
            def fail_2nd(path: Path, val: str | int) -> None:
                if (path.parent.name, path.name) == ("0000:02:00.1", "vgpu_profile"): raise OSError(errno.EBUSY, "busy", str(path))
                real_write(path, val)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=fail_2nd), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", parse_profiles([{"vram_mb": 2048}, {"vram_mb": 4096}]))
            self.assertEqual((ctx.exception.errno, "already committed VFs: 0000:02:00.0" in str(ctx.exception)), (errno.EBUSY, True))

    def test_configure_rolls_back_vfs_enabled_before_validation_failure(self):
        p1, real_write = parse_profiles([{"vram_mb": 2048}]), vgpu_profiles.write_setting
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:02:00.0", "vfio-pci")])
            with self.assertRaisesRegex(ValueError, "bound to vfio-pci"): configure(pci, "0000:01:00.0", p1)
            pf = pci / "devices/0000:01:00.0"
            self.assertEqual([(pf / "sriov_numvfs").read_text(), (pf / "sriov_drivers_autoprobe").read_text()], ["0\n", "1\n"])
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)])
            def fail_rollback(path: Path, val: str | int) -> None:
                if path.name == "rescan": raise OSError(errno.EIO, "rescan failed", str(path))
                if path.name == "sriov_numvfs" and val == 0: raise OSError(errno.EBUSY, "busy", str(path))
                real_write(path, val)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=fail_rollback), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", p1)
            self.assertIn("may stay enabled", str(ctx.exception))
        with tempfile.TemporaryDirectory() as tmp:
            pci = _make_pci(Path(tmp), numvfs=0, autoprobe=1, vf_specs=[("0000:01:00.4", DRIVER)])
            def fail_all(path: Path, val: str | int) -> None:
                if path.name == "rescan" or (path.name == "sriov_numvfs" and val == 0) or (path.name == "sriov_drivers_autoprobe" and val == 1):
                    raise OSError(errno.EIO, "io", str(path))
                real_write(path, val)
            with mock.patch.object(vgpu_profiles, "write_setting", side_effect=fail_all), self.assertRaises(OSError) as ctx:
                configure(pci, "0000:01:00.0", p1)
            self.assertIn(f"echo 1 > {pci / 'devices/0000:01:00.0/sriov_drivers_autoprobe'}", str(ctx.exception))
            self.assertIn(f"echo 0 > {pci / 'devices/0000:01:00.0/sriov_numvfs'}", str(ctx.exception))

    def test_guest_command_and_runner_parser(self):
        snap = "2048 128 0 9c4856ab-3600-4fb4-9319-5c6239088bf8"
        plain = guest_command("0000:02:00.0", snap, {"vram_mb": 2048}, "true")
        self.assertEqual(plain[2:], ["--mediated-vf", "--bdf", "0000:02:00.0", "--rombar-off", "--profile-snapshot", snap, "--cmd", "true"])
        full = guest_command("0000:02:00.0", snap, {"device_id": 0x1234, "sub_vendor_id": 0x10DE, "sub_device_id": 0x0001}, "true")
        self.assertEqual(full[-6:], ["--pci-device-id", "0x1234", "--pci-sub-vendor-id", "0x10de", "--pci-sub-device-id", "0x0001"])
        for argv in (plain, full):
            err, flag = io.StringIO(), run_vfio_guest.SignalFlag()
            try:
                with mock.patch.object(sys, "argv", argv[1:]), mock.patch.object(run_vfio_guest, "root_refusal", return_value="parsed-ok"), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_vfio_guest._main(flag)
            finally:
                flag.restore()
            self.assertEqual((ctx.exception.code, "parsed-ok" in err.getvalue()), (2, True))

    def test_stop_guests_term_and_kill_escalation(self):
        self.assertGreaterEqual(vgpu_profiles.TERM_GRACE_S, run_vfio_guest.RUNNER_STOP_MAX_S)
        prev_sig = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
        clean = mock.Mock(pid=101, returncode=None); clean.poll.side_effect = [None, None, 0, 0]
        stubborn = mock.Mock(pid=102, returncode=None); stubborn.poll.side_effect = [None, None, None, None]
        stubborn.wait.side_effect = [subprocess.TimeoutExpired("x", 0), subprocess.TimeoutExpired("x", 0)]
        reaped_reused = mock.Mock(pid=103, returncode=0); reaped_reused.poll.return_value = 0
        reaped_free = mock.Mock(pid=104, returncode=0); reaped_free.poll.return_value = 0
        err = io.StringIO()
        start_seq = {101: [None], 103: [777], 104: [None], 4141: [100, 100, 100, 100], 4242: [200, 200, 200, 200], 4343: [300, 999, 999], 4444: [None, None]}
        def fake_start(pid: int) -> int | None:
            vals = start_seq.get(pid)
            return vals.pop(0) if vals and len(vals) > 1 else (vals[0] if vals else None)
        with mock.patch.object(vgpu_profiles, "_descendant_pids", side_effect=[[4141], [4242, 4343, 4444], [4242, 4343, 4444]]) as desc, \
             mock.patch.object(vgpu_profiles, "_pid_starttime", side_effect=fake_start), \
             mock.patch.object(vgpu_profiles.os, "getpgrp", return_value=9999), \
             mock.patch.object(vgpu_profiles.os, "getpgid", side_effect=lambda p: p), \
             mock.patch.object(vgpu_profiles.os, "killpg") as killpg, \
             mock.patch.object(vgpu_profiles.os, "kill") as kill, \
             contextlib.redirect_stderr(err):
            _stop_guests(
                [clean, stubborn, reaped_reused, reaped_free],
                term_grace_s=0.0, kill_wait_s=0.0,
                vfs=["0000:02:00.0", "0000:02:00.1", "0000:02:00.2", "0000:02:00.3"],
            )
        clean.send_signal.assert_called_once_with(signal.SIGTERM); clean.kill.assert_not_called()
        stubborn.send_signal.assert_called_once_with(signal.SIGTERM)
        self.assertNotIn(mock.call(103), desc.call_args_list)
        self.assertNotIn(mock.call(104), desc.call_args_list)
        killpg.assert_any_call(4141, signal.SIGKILL); killpg.assert_any_call(102, signal.SIGKILL)
        killpg.assert_any_call(4242, signal.SIGKILL); killpg.assert_any_call(104, signal.SIGKILL)
        self.assertNotIn(mock.call(103, signal.SIGKILL), killpg.call_args_list)
        self.assertNotIn(mock.call(4343, signal.SIGKILL), kill.call_args_list)
        self.assertNotIn(mock.call(4444, signal.SIGKILL), kill.call_args_list)
        self.assertIn("0000:02:00.0", err.getvalue()); self.assertIn("4141", err.getvalue())
        self.assertIn("0000:02:00.1", err.getvalue()); self.assertIn("102", err.getvalue()); self.assertIn("4242", err.getvalue())
        self.assertEqual((signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)), prev_sig)

    def test_run_guests_success_failure_and_cleanup(self):
        applied, profiles = [("0000:02:00.0", "2048 0 0 u1"), ("0000:02:00.1", "4096 0 0 u2")], [{"vram_mb": 2048}, {"vram_mb": 4096}]
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            procs = [mock.Mock(wait=mock.Mock(return_value=rc)) for rc in (0, 1)]
            with mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=procs):
                self.assertEqual(run_guests(applied, profiles, "true", logs), [0, 1])
            self.assertTrue((logs / "0000:02:00.0.log").is_file() and (logs / "0000:02:00.1.log").is_file())
            first = mock.Mock()
            with mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=[first, OSError("spawn")]), mock.patch.object(vgpu_profiles, "_stop_guests") as stop, self.assertRaises(OSError):
                run_guests(applied, profiles, "true", logs)
            stop.assert_called_once_with([first], vfs=["0000:02:00.0"])
            spawned = mock.Mock()
            def popen_with_sigint(*_a, **_kw):
                signal.raise_signal(signal.SIGINT)
                return spawned
            with mock.patch.object(vgpu_profiles.subprocess, "Popen", side_effect=popen_with_sigint), mock.patch.object(vgpu_profiles, "_stop_guests") as stop, self.assertRaises(KeyboardInterrupt):
                run_guests(applied[:1], profiles[:1], "true", logs)
            stop.assert_called_once_with([spawned], vfs=["0000:02:00.0"])
            prev_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
            try:
                with mock.patch.object(vgpu_profiles.subprocess, "Popen", return_value=mock.Mock(wait=mock.Mock(return_value=0))):
                    self.assertEqual(run_guests(applied[:1], profiles[:1], "true", logs), [0])
                    self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
            finally:
                signal.signal(signal.SIGHUP, prev_hup)

    def test_main_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "p.json"; pfile.write_text(json.dumps([{"vram_mb": 2048, "device_id": 0x1234}]))
            applied, out = [("0000:02:00.0", "2048 0 0 u1")], io.StringIO()
            with mock.patch.object(vgpu_profiles, "configure", return_value=applied), mock.patch.object(vgpu_profiles, "run_guests") as rg, contextlib.redirect_stdout(out):
                self.assertEqual(main(["--pf", "0000:01:00.0", str(pfile)]), 0)
            self.assertEqual((out.getvalue().strip(), rg.called), ("0000:02:00.0", False))
            with mock.patch.object(vgpu_profiles, "configure", return_value=applied), mock.patch.object(vgpu_profiles, "run_guests", side_effect=[[0], [0, 2]]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--pf", "0000:01:00.0", str(pfile), "--cmd", "true"]), 0)
                self.assertEqual(main(["--pf", "0000:01:00.0", str(pfile), "--cmd", "true"]), 1)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                main(["--pf", "01:00.0", str(pfile)])
            self.assertEqual(ctx.exception.code, 2)
