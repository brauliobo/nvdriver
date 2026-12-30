"""Offline unit tests for the foundation helpers in tools/dma_retention_module.sh."""
import fcntl, os, subprocess, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tools" / "dma_retention_module.sh"


class DmaRetentionModuleHelpersTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sysfs, self.proc, self.run_dir, self.bin_dir = (
            self.tmp / "sys" / "module", self.tmp / "proc", self.tmp / "run", self.tmp / "bin",
        )
        for d in (self.sysfs, self.proc, self.run_dir, self.bin_dir):
            d.mkdir(parents=True)
        self.base_env = {
            **os.environ, "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "NVDRIVER_SYSFS_MODULE_ROOT": str(self.sysfs), "NVDRIVER_PROC_ROOT": str(self.proc),
            "NVDRIVER_ACTIVATION_PENDING": str(self.run_dir / "activation.pending"),
            "NVDRIVER_DMA_RETENTION_LOCK": str(self.run_dir / "dma-retention.lock"),
            "NVDRIVER_DEFAULT_ROLLBACK_WORKSPACE": str(self.run_dir / "core-rollback"),
            "NVDRIVER_LOCK_ATTEMPTS": "1", "NVDRIVER_LOCK_RETRY_DELAY": "0",
        }

    def tearDown(self):
        self._tmp.cleanup()

    def run_sh(self, script, extra_env=None):
        env = {**self.base_env, **(extra_env or {})}
        cmd = f'set -eu\n. "{HELPER}"\n{script}'
        return subprocess.run(["sh", "-c", cmd], env=env, text=True, capture_output=True)

    def write_stub(self, name, body):
        path = self.bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return path

    def test_sysfs_parameters_refcount_and_core_id(self):
        ret_mod = self.sysfs / "nvidia_rs_dma_retention"
        (ret_mod / "parameters").mkdir(parents=True)
        (ret_mod / "refcnt").write_text("0\n")
        (ret_mod / "parameters" / "retained_dma_flr").write_text("0000:b3:00.0\n")
        (ret_mod / "parameters" / "sriov_reveal_armed").write_text("1\n")
        (ret_mod / "parameters" / "null_param").write_text("(null)\n")
        core_mod = self.sysfs / "nvidia_rs" / "parameters"
        core_mod.mkdir(parents=True)
        (core_mod / "activation_id").write_text("deadbeef\n")

        snap = self.tmp / "snap"
        snap.mkdir()
        res = self.run_sh(
            f'retention_has_refcount 0 && activation_core_has_id deadbeef && '
            f'save_module_parameters nvidia_rs_dma_retention "{snap}" && '
            f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention && '
            f'with_saved_module_parameters "{snap}" "" "extra=1" printf "%s\\n"'
        )
        self.assertEqual((res.returncode, res.stdout.splitlines()), (0, ["retained_dma_flr=0000:b3:00.0", "extra=1"]), res.stderr)
        self.assertEqual(self.run_sh("retention_has_refcount 1").returncode, 2)
        self.assertEqual(self.run_sh("require_loaded_module_build_id nvidia_rs").returncode, 2)
        payload = self.tmp / "boot-payload"
        payload.write_text("# nvdriver desktop boot payload v1\n")
        self.assertEqual(self.run_sh(f'desktop_boot_uses_module_payload "{payload}"').returncode, 0)

    def test_configured_and_apply_retention_policy(self):
        self.write_stub("modprobe", 'echo "options nvidia-rs-dma-retention retained-dma-flr=\\"0000:b3:00.0\\""')
        res = self.run_sh("configured_retention_policy")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "retained_dma_flr=0000:b3:00.0"), res.stderr)
        bad_bdf = self.run_sh('configured_retention_policy "retained_dma_flr=not-a-bdf"')
        self.assertNotEqual(bad_bdf.returncode, 0)
        self.assertIn("requires a PCI address", bad_bdf.stderr)
        self.assertNotEqual(self.run_sh('configured_retention_policy "retained_dma_flr=0000:b3:20.0"').returncode, 0)
        bad_opt = self.run_sh('configured_retention_policy "unknown_opt=1"')
        self.assertNotEqual(bad_opt.returncode, 0)
        self.assertIn("unsupported DMA retention option", bad_opt.stderr)
        param = self.sysfs / "nvidia_rs_dma_retention" / "parameters" / "retained_dma_flr"
        param.parent.mkdir(parents=True)
        param.write_text("0000:b3:00.0\n")
        self.assertEqual(self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        for bad in ("other=1", "retained_dma_flr", "retained_dma_flr=invalid", "retained_dma_flr=0000:b3:20.0"):
            self.assertNotEqual(self.run_sh(f'apply_retention_policy "{bad}"').returncode, 0, bad)

        param.write_text("0000:00:00.0\n")
        changed = self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"')
        self.assertEqual((changed.returncode, param.read_bytes().rstrip(b"\0")), (0, b"0000:b3:00.0"), changed.stderr)

    def test_journal_roundtrip_and_pending_workspace(self):
        restore = self.tmp / "restore"
        restore.mkdir()
        (restore / "current").mkdir()
        res = self.run_sh(
            f'activation_configure_journal "{restore}" dev-reload && '
            f'stage_dir="{self.tmp}/stage" staged_identity=1:2 previous_identity=1:3 && '
            f'activation_new_identity && '
            f'activation_write_journal "1:4 $activation_id $restore_activation_id" && '
            f'activation_read_journal && '
            f'ws=$(activation_pending_workspace dev-reload) && '
            f'snap=$(activation_snapshot_root "{restore}") && '
            f'printf "%s|%s|%s|%s\\n" "$journal_version" "$journal_kind" "$ws" "$snap"'
        )
        self.assertEqual((res.returncode, res.stdout.strip()), (0, f"v3|activation|{restore}|{restore / 'current'}"), res.stderr)
        wrong_owner = self.run_sh("activation_pending_workspace install")
        self.assertNotEqual(wrong_owner.returncode, 0)
        self.assertIn("interrupted development reload", wrong_owner.stderr)
        live_pid = self.proc / "99999"
        live_pid.mkdir()
        st = live_pid.stat()
        (self.run_dir / "activation.pending").write_text(f"dev-reload 99999 {st.st_dev}:{st.st_ino} {restore}\n")
        running = self.run_sh("activation_pending_workspace dev-reload")
        self.assertNotEqual(running.returncode, 0)
        self.assertIn("still running", running.stderr)
        (restore / "module-installation").write_text("v3 disk /tmp/stage 1:2 -\n")
        disk = self.run_sh(f'activation_configure_journal "{restore}" && activation_read_journal && printf "%s|%s\\n" "$journal_kind" "$stage_dir"')
        self.assertEqual((disk.returncode, disk.stdout.strip()), (0, "disk|/tmp/stage"), disk.stderr)
        aid = "a" * 32
        for bad in (
            f"v3 activation rel/stage 1:2 1:3 1:4 {aid} restore-{aid}\n",
            f"v3 activation /tmp/stage bad 1:3 1:4 {aid} restore-{aid}\n",
            f"v3 activation /tmp/stage 1:2 bad 1:4 {aid} restore-{aid}\n",
            f"v3 activation /tmp/stage 1:2 1:3 bad {aid} restore-{aid}\n",
            f"v3 activation /tmp/stage 1:2 1:3 1:4 {aid} restore-{aid}\nextra\n",
        ):
            (restore / "module-installation").write_text(bad)
            self.assertNotEqual(self.run_sh(f'activation_configure_journal "{restore}" && activation_read_journal').returncode, 0, bad)
        for bad_w in ('stage_dir=rel staged_identity=1:2', 'stage_dir=/tmp/stage staged_identity=-'):
            self.assertNotEqual(self.run_sh(f'activation_configure_journal "{restore}" && {bad_w} previous_identity=1:3 && activation_write_journal "1:4 {aid} restore-{aid}"').returncode, 0, bad_w)
        default_ws = self.run_dir / "core-rollback"
        default_ws.mkdir()
        (self.run_dir / "activation.pending").write_text(f"dev-reload 1 1:1 {restore}\n")
        pub = self.run_sh(f'activation_configure_journal "{default_ws}" install && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 && activation_write_journal "1:4 {aid} restore-{aid}"')
        self.assertEqual((pub.returncode, (self.run_dir / "activation.pending").read_text()), (0, ""), pub.stderr)

    def test_acquire_lock_contention_and_pending_block(self):
        ok = self.run_sh('with_dma_retention_lock printf "ran\\n"')
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "ran"), ok.stderr)
        lock_path = self.run_dir / "dma-retention.lock"
        with open(lock_path, "r") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                contended = self.run_sh("acquire_dma_retention_lock")
                self.assertNotEqual(contended.returncode, 0)
                self.assertIn("could not acquire", contended.stderr)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

        self.assertNotEqual(self.run_sh("acquire_dma_retention_lock", {"NVDRIVER_LOCK_ATTEMPTS": "-1"}).returncode, 0)
        (self.run_dir / "activation.pending").write_text("")
        self.assertNotEqual(self.run_sh("acquire_dma_retention_lock").returncode, 0)
        rec = self.run_sh('acquire_dma_retention_lock --recovery && printf "ok\\n"')
        self.assertEqual((rec.returncode, rec.stdout.strip()), (0, "ok"), rec.stderr)

if __name__ == "__main__":
    unittest.main()
