import json, socket, sys, tempfile, threading, time, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/vm"))
import run_vfio_guest as rvg  # noqa: E402


def _serve_qmp(sock: socket.socket, status: str = "prelaunch", greeting: dict | None = None,
               err_on: str | None = None, disconnect: bool = False) -> tuple[list[str], threading.Thread]:
    seen: list[str] = []
    def _run() -> None:
        with sock, sock.makefile("rwb") as f:
            if disconnect: return
            f.write(json.dumps(greeting if greeting is not None else {"QMP": {"version": {}}}).encode() + b"\n"); f.flush()
            for raw in f:
                cmd = json.loads(raw)["execute"]; seen.append(cmd)
                if cmd == err_on:
                    f.write(json.dumps({"error": {"desc": "denied"}}).encode() + b"\n"); f.flush(); return
                if cmd == "query-status": f.write(json.dumps({"event": "TIMESTAMP"}).encode() + b"\n")
                resp = {"return": {"status": status}} if cmd == "query-status" else {"return": {}}
                f.write(json.dumps(resp).encode() + b"\n"); f.flush()
                if cmd == "cont": return
    t = threading.Thread(target=_run, daemon=True); t.start()
    return seen, t


class MediatedHelperTests(unittest.TestCase):
    def test_constants_and_guest_driver(self) -> None:
        self.assertEqual((rvg.MEDIATED_GUEST_SERIES, rvg.PCI_ID_PROPERTIES), ("620", ("device-id", "sub-vendor-id", "sub-device-id")))
        self.assertEqual([rvg.guest_driver(m, r) for m, r in [(False, None), (False, "stock"), (True, None), (True, "stock")]], ["rust", "stock", "stock", "stock"])
        with self.assertRaisesRegex(ValueError, "--mediated-vf"): rvg.guest_driver(True, "rust")

    def test_require_own_iommu_group(self) -> None:
        bdf = "0000:02:00.0"
        with tempfile.TemporaryDirectory() as tmp:
            root, grp = Path(tmp), Path(tmp) / "bus/pci/devices" / bdf / "iommu_group/devices"
            with self.assertRaisesRegex(RuntimeError, "own IOMMU group"): rvg.require_own_iommu_group(bdf, sys_root=root)
            (grp / bdf).mkdir(parents=True); rvg.require_own_iommu_group(bdf, sys_root=root)
            (grp / "0000:02:00.1").mkdir()
            with self.assertRaisesRegex(RuntimeError, "own IOMMU group"): rvg.require_own_iommu_group(bdf, sys_root=root)

    def test_pci_ids_helpers(self) -> None:
        ids = {"device-id": 0x1E30, "sub-vendor-id": 0x10DE, "sub-device-id": 0x12BA}
        args = rvg.vfio_slot_device_args("0000:02:00.0", ["0000:02:00.1"], "rp0", pci_ids=ids)
        self.assertIn("x-pci-device-id=0x1e30,x-pci-sub-vendor-id=0x10de,x-pci-sub-device-id=0x12ba", args[1])
        self.assertNotIn("x-pci-", args[3])
        cmd = rvg.build_qemu_cmd(["0000:02:00.0"], ram_mb=2048, hole64_gb=32, root=Path("/repo"), extra_args=[], vmlinuz=Path("/vmlinuz"), initramfs=Path("/initrd"), pci_ids=ids)
        self.assertTrue(any("x-pci-device-id=0x1e30" in a for a in cmd))
        for bad in ({"vendor-id": 0x10DE}, {"device-id": True}, {"device-id": -1}, {"device-id": 0x10000}):
            with self.subTest(bad=bad), self.assertRaises(ValueError): rvg.build_vfio_device_arg("0000:02:00.0", "rp0", pci_ids=bad)

    def test_resume_with_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prof, sock_path = Path(tmp) / "active_profile", str(Path(tmp) / "qmp.sock")
            prof.write_text("2048 128 0 gen1\n", encoding="ascii")
            def _run_case(expected: str = "2048 128 0 gen1", **kw: object) -> list[str]:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
                    Path(sock_path).unlink(missing_ok=True); srv.bind(sock_path); srv.listen(1)
                    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); cli.connect(sock_path)
                    seen, t = _serve_qmp(cli, **kw)
                    try: rvg.resume_with_profile(srv, prof, expected, time.monotonic() + 5.0)
                    finally: t.join(timeout=2.0)
                    return seen
            self.assertEqual(_run_case(), ["qmp_capabilities", "query-status", "cont"])
            for label, exp, kw, pat in [
                ("mismatch", "wrong", {}, "different profile"), ("running", "2048 128 0 gen1", {"status": "running"}, "did not pause"),
                ("bad-greet", "2048 128 0 gen1", {"greeting": {"hello": 1}}, "did not start"),
                ("disconnect", "2048 128 0 gen1", {"disconnect": True}, "disconnected"), ("qmp-err", "2048 128 0 gen1", {"err_on": "cont"}, "rejected cont"),
            ]:
                with self.subTest(label=label), self.assertRaisesRegex(RuntimeError, pat): _run_case(exp, **kw)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv, self.assertRaises(TimeoutError):
                rvg.resume_with_profile(srv, prof, "2048 128 0 gen1", time.monotonic() - 1.0)

    def test_run_qemu_streaming_profile_handshake(self) -> None:
        stub = (
            "import json, socket, sys\nassert '-S' in sys.argv\n"
            "ep = sys.argv[sys.argv.index('-qmp') + 1].split(':', 1)[1].split(',', 1)[0]\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(ep)\n"
            "f = s.makefile('rwb'); f.write(b'{\"QMP\":{}}\\n'); f.flush()\n"
            "for raw in f:\n  c = json.loads(raw)['execute']\n"
            "  r = {'status': 'prelaunch'} if c == 'query-status' else {}\n"
            "  f.write(json.dumps({'return': r}).encode() + b'\\n'); f.flush()\n"
            "  if c == 'cont': print('RESUMED', flush=True); break\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile"; p.write_text("snap-1\n", encoding="ascii")
            self.assertEqual(rvg.run_qemu_streaming([sys.executable, "-c", stub], Path(tmp) / "ok.log", 10.0, profile=(p, "snap-1")), ("RESUMED\n", 0, False))
            with self.assertRaisesRegex(RuntimeError, "different profile"):
                rvg.run_qemu_streaming([sys.executable, "-c", stub], Path(tmp) / "bad.log", 10.0, profile=(p, "snap-2"))
