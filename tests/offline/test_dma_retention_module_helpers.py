"""Offline unit tests for DMA-retention sysfs, policy, workspace, journal, and lock helpers."""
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
        (snap / "parameter.stale").write_text("old\n")
        res = self.run_sh(
            f'retention_has_refcount 0 && activation_core_has_id deadbeef && '
            f'save_module_parameters nvidia_rs_dma_retention "{snap}" && '
            f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention && '
            f'with_saved_module_parameters "{snap}" "" "extra=1" printf "%s\\n"'
        )
        self.assertEqual((res.returncode, res.stdout.splitlines()), (0, ["retained_dma_flr=0000:b3:00.0", "extra=1"]), res.stderr)
        self.assertFalse((snap / "parameter.stale").exists())
        empty = self.tmp / "empty"; empty.mkdir()
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{empty}" unloaded_mod').returncode, 0)
        self.assertNotEqual(self.run_sh(f'save_module_parameters missing_mod "{snap}"').returncode, 0)
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{self.tmp}/no-snap" nvidia_rs_dma_retention').returncode, 0)
        self.assertEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:00:00.0"').returncode, 0)
        self.assertEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:00:00.0" "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        (ret_mod / "parameters" / "retained_dma_flr").write_text("0000:00:00.0\n")
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention').returncode, 0)
        self.write_stub("sudo", 'case "$*" in *secret*) exit 1;; esac; exec "$@"')
        (ret_mod / "parameters" / "secret").write_text("1\n")
        self.assertNotEqual(self.run_sh(f'activation_via_sudo=1 save_module_parameters nvidia_rs_dma_retention "{snap}"').returncode, 0)
        self.assertEqual(self.run_sh("retention_has_refcount 1").returncode, 2)
        self.assertEqual(self.run_sh("require_loaded_module_build_id nvidia_rs").returncode, 2)
        payload = self.tmp / "boot-payload"
        payload.write_text("# nvdriver desktop boot payload v1\n")
        self.assertEqual(self.run_sh(f'desktop_boot_uses_module_payload "{payload}"').returncode, 0)

    def test_configured_and_apply_retention_policy(self):
        self.write_stub("modprobe", 'echo "options nvidia-rs-dma-retention retained-dma-flr=\\"0000:b3:00.0\\""')
        res = self.run_sh("configured_retention_policy")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "retained_dma_flr=0000:b3:00.0"), res.stderr)
        for bad, msg in (("retained_dma_flr=not-a-bdf", "requires a PCI address"), ("retained_dma_flr=0000:b3:20.0", "requires a PCI address"), ("unknown_opt=1", "unsupported DMA retention option")):
            r = self.run_sh(f'configured_retention_policy "{bad}"')
            self.assertNotEqual(r.returncode, 0, bad); self.assertIn(msg, r.stderr)
        param = self.sysfs / "nvidia_rs_dma_retention" / "parameters" / "retained_dma_flr"
        param.parent.mkdir(parents=True)
        param.write_text("0000:b3:00.0\n")
        self.assertEqual(self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        for bad in ("other=1", "retained_dma_flr", "retained_dma_flr=invalid", "retained_dma_flr=0000:b3:20.0"):
            self.assertNotEqual(self.run_sh(f'apply_retention_policy "{bad}"').returncode, 0, bad)
        param.write_text("0000:00:00.0\n")
        sudo_log = self.tmp / "sudo.log"
        self.write_stub("sudo", f'printf "%s\\n" "$*" >> "{sudo_log}"; exec "$@"')
        changed = self.run_sh('activation_via_sudo=1 apply_retention_policy "retained_dma_flr=0000:b3:00.0"')
        self.assertEqual((changed.returncode, param.read_bytes().rstrip(b"\0")), (0, b"0000:b3:00.0"), changed.stderr)
        self.assertIn(f"tee {param}", sudo_log.read_text())
        param.write_text("0000:00:00.0\n")
        self.write_stub("tee", "cat >/dev/null")
        self.assertNotEqual(self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"').returncode, 0)

    def test_identity_snapshot_root_and_pending_workspace(self):
        restore = self.tmp / "restore"; restore.mkdir()
        target = restore / "file"; target.write_text("x")
        dangling = restore / "dangling"; os.symlink(restore / "missing", dangling)
        t_st, d_st = target.stat(), os.lstat(dangling)
        res = self.run_sh(
            f'a=$(activation_identity "{target}") && b=$(activation_identity "{dangling}") && '
            f'c=$(activation_identity "{restore}/absent") && s1=$(activation_snapshot_root "{restore}") && '
            f'mkdir "{restore}/current" && s2=$(activation_snapshot_root "{restore}") && '
            f'activation_new_identity && printf "%s|%s|%s|%s|%s|%s|%s\\n" "$a" "$b" "$c" "$s1" "$s2" "$activation_id" "$restore_activation_id"'
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        a, b, c, s1, s2, aid, raid = res.stdout.strip().split("|")
        self.assertEqual((a, b, c, s1, s2), (f"{t_st.st_dev}:{t_st.st_ino}", f"{d_st.st_dev}:{d_st.st_ino}", "-", str(restore), str(restore / "current")))
        self.assertRegex(aid, r"^[0-9a-f]{32}$"); self.assertEqual(raid, f"restore-{aid}")
        for cmd in ('activation_identity ""', 'activation_snapshot_root ""', "activation_pending_workspace install"):
            self.assertNotEqual(self.run_sh(cmd).returncode, 0, cmd)

        pending = self.run_dir / "activation.pending"; pending.write_text("")
        res = self.run_sh("activation_pending_workspace install")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, str(self.run_dir / "core-rollback")), res.stderr)
        for rec, owner, msg in (
            ("", "dev-reload", "./install.sh"),
            (f"dev-reload 99999 - {restore}\n", "install", "interrupted development reload"),
            (f"stage1 99999 - {restore}\n", "install", "interrupted Stage 1 reload"),
            (f"bogus 99999 - {restore}\n", "install", "unrecognized nvdriver activation owner"),
        ):
            pending.write_text(rec)
            r = self.run_sh(f'activation_pending_workspace "{owner}"')
            self.assertNotEqual(r.returncode, 0, rec); self.assertIn(msg, r.stderr)

        live_pid = self.proc / "99999"; live_pid.mkdir(); st = live_pid.stat()
        pending.write_text(f"dev-reload 99999 {st.st_dev}:{st.st_ino} {restore}\n")
        running = self.run_sh("activation_pending_workspace dev-reload")
        self.assertNotEqual(running.returncode, 0); self.assertIn("still running", running.stderr)
        pending.write_text(f"dev-reload 99999 0:0 {restore}\n")
        self.assertEqual(self.run_sh("activation_pending_workspace dev-reload").stdout.strip(), str(restore))
        self_ok = self.run_sh(f'printf "dev-reload %s 0:0 %s\\n" "$$" "{restore}" > "{pending}" && activation_pending_workspace dev-reload')
        self.assertEqual((self_ok.returncode, self_ok.stdout.strip()), (0, str(restore)), self_ok.stderr)
        for bad in ("dev-reload 1 - rel/ws\n", f"dev-reload 1 - {restore} extra\n", f"dev-reload ../1 - {restore}\n", f"dev-reload 1 bad {restore}\n", f"dev-reload 1 - {restore}\nextra\n"):
            pending.write_text(bad)
            r = self.run_sh("activation_pending_workspace dev-reload")
            self.assertNotEqual(r.returncode, 0, bad); self.assertIn("invalid nvdriver activation workspace", r.stderr)
        self.write_stub("sudo", "exit 1")
        for cmd in (f'activation_identity "{target}"', f'activation_snapshot_root "{restore}"', "activation_pending_workspace dev-reload"):
            self.assertNotEqual(self.run_sh(f"activation_via_sudo=1 {cmd}").returncode, 0, cmd)
        self.write_stub("od", 'echo "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"')
        self.assertNotEqual(self.run_sh("activation_new_identity").returncode, 0)

    def test_acquire_and_with_dma_retention_lock(self):
        lock_path = self.run_dir / "dma-retention.lock"
        probe = f'sh -c \'! (true <&8) 2>/dev/null && ! flock -x -n "{lock_path}" true && printf "held\\n"\''
        ok = self.run_sh(f"with_dma_retention_lock {probe}")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "held"), ok.stderr)
        exec_ok = self.run_sh(f'cb() {{ exec {probe}; }}; with_dma_retention_lock cb')
        self.assertEqual((exec_ok.returncode, exec_ok.stdout.strip()), (0, "held"), exec_ok.stderr)
        self.assertEqual(self.run_sh("cb() { rc=9; return 0; }; with_dma_retention_lock cb").returncode, 0)
        self.assertEqual(self.run_sh("with_dma_retention_lock sh -c 'exit 7'").returncode, 7)
        self.assertNotEqual(self.run_sh("with_dma_retention_lock").returncode, 0)
        with open(lock_path, "r") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                contended = self.run_sh("acquire_dma_retention_lock")
                self.assertNotEqual(contended.returncode, 0); self.assertIn("could not acquire", contended.stderr)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        sym_lock = self.run_dir / "sym.lock"; os.symlink(lock_path, sym_lock)
        for cmd, env in (
            ("acquire_dma_retention_lock", {"NVDRIVER_LOCK_ATTEMPTS": "-1"}),
            ("acquire_dma_retention_lock", {"NVDRIVER_LOCK_ATTEMPTS": "08"}),
            ("acquire_dma_retention_lock", {"NVDRIVER_LOCK_RETRY_DELAY": "abc"}),
            ("acquire_dma_retention_lock --bogus", None),
            ("acquire_dma_retention_lock", {"NVDRIVER_DMA_RETENTION_LOCK": str(sym_lock)}),
        ):
            self.assertNotEqual(self.run_sh(cmd, env).returncode, 0, (cmd, env))
        (self.run_dir / "activation.pending").write_text("")
        blocked = self.run_sh('rc=0; acquire_dma_retention_lock || rc=$?; (true <&8) 2>/dev/null && exit 99; exit "$rc"')
        self.assertEqual(blocked.returncode, 1); self.assertIn("./install.sh", blocked.stderr)
        rec = self.run_sh('acquire_dma_retention_lock --recovery && printf "ok\\n"')
        self.assertEqual((rec.returncode, rec.stdout.strip()), (0, "ok"), rec.stderr)
        self.write_stub("sudo", "exit 1")
        sudo_fail = self.run_sh('rc=0; activation_via_sudo=1 acquire_dma_retention_lock || rc=$?; (true <&8) 2>/dev/null && exit 99; exit "$rc"')
        self.assertEqual(sudo_fail.returncode, 1)

    def test_activation_configure_validate_and_write_journal(self):
        restore, default_ws, aid = self.tmp / "restore", self.run_dir / "core-rollback", "a" * 32
        restore.mkdir(); default_ws.mkdir()
        for args in ('""', '"rel/dir"', '"/tmp/a b"', '"/tmp/a\nb"', f'"{restore}" bogus', f'"{restore}" install extra'):
            self.assertNotEqual(self.run_sh(f"activation_configure_journal {args}").returncode, 0, args)
        cfg = self.run_sh(f'activation_configure_journal "{restore}" && printf "%s|%s|%s|%s\\n" "$activation_owner" "$installation_snapshot" "$journal_version" "$journal_kind"')
        self.assertEqual((cfg.returncode, cfg.stdout.strip()), (0, f"install|{restore / 'module-installation'}|v3|activation"), cfg.stderr)
        base_a = f"journal_kind=activation stage_dir=/tmp/s staged_identity=1:2 previous_identity=- previous_core_instance=1:4 activation_id={aid} restore_activation_id=restore-{aid}"
        for ok in (base_a, "journal_kind=disk stage_dir=/tmp/s staged_identity=1:2 previous_identity=1:3"):
            self.assertEqual(self.run_sh(f"{ok} activation_validate_journal").returncode, 0, ok)
        for bad in (
            f"{base_a} stage_dir=rel", f'{base_a} stage_dir="/tmp/a b"', f'{base_a} staged_identity="1:2 1:3"',
            f'{base_a} previous_identity="1:3\nevil"', f'{base_a} previous_core_instance="1:4 x"',
            f'{base_a} activation_id="{aid} x" restore_activation_id="restore-{aid} x"',
            "journal_kind=disk stage_dir=/tmp/s staged_identity=1:2 previous_identity=1:3 previous_core_instance=1:4",
            f"journal_kind=disk stage_dir=/tmp/s staged_identity=1:2 previous_identity=1:3 activation_id={aid}",
            "journal_kind=bogus stage_dir=/tmp/s staged_identity=1:2 previous_identity=1:3",
        ):
            self.assertNotEqual(self.run_sh(f"{bad} activation_validate_journal").returncode, 0, bad)
        markers = [restore / n for n in ("depmod-pending", "disk-rollback-done", "restored-core-instance", "legacy-restore-pending")]
        for m in markers: m.write_text("stale\n")
        res = self.run_sh(
            f'activation_configure_journal "{restore}" dev-reload && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 && '
            f'activation_new_identity && activation_write_journal "1:4 $activation_id $restore_activation_id" && activation_read_journal && '
            f'ws=$(activation_pending_workspace dev-reload) && printf "%s|%s|%s|%s\\n" "$journal_version" "$journal_kind" "$stage_dir" "$ws"'
        )
        self.assertEqual((res.returncode, res.stdout.strip()), (0, f"v3|activation|/tmp/stage|{restore}"), res.stderr)
        self.assertTrue(all(not m.exists() for m in markers))
        cust = self.run_sh(f'activation_configure_journal "{restore}" install && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=- journal_kind=disk && activation_write_journal')
        self.assertEqual((cust.returncode, (restore / "module-installation").read_text()), (0, "v3 disk /tmp/stage 1:2 -\n"), cust.stderr)
        self.assertTrue((self.run_dir / "activation.pending").read_text().startswith("install "))
        def_inst = self.run_sh(f'activation_configure_journal "{default_ws}" install && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 && activation_write_journal "1:4 {aid} restore-{aid}"')
        self.assertEqual((def_inst.returncode, (self.run_dir / "activation.pending").read_text()), (0, ""), def_inst.stderr)
        for kind, extra in (("disk", "1:4"), ("disk", " "), ("activation", ""), ("activation", f"1:4 {aid}"), ("activation", f"1:4 {aid} restore-{aid} extra"), ("activation", f"1:4 {aid} restore-{aid}\nevil")):
            r = self.run_sh(f'activation_configure_journal "{restore}" stage1 && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 journal_kind={kind} && activation_write_journal "{extra}"')
            self.assertNotEqual(r.returncode, 0, (kind, extra))
        for stub_body, glob_pat in (
            ('if [ "$1" = mv ] && case "$*" in *module-installation) true;; *) false;; esac; then exit 1; fi; exec "$@"', "module-installation.*"),
            ('if [ "$1" = tee ] && case "$*" in *activation.pending.*) true;; *) false;; esac; then : > "$3"; exit 1; fi; exec "$@"', "activation.pending.*"),
            ('if [ "$1" = mv ] && case "$*" in *activation.pending) true;; *) false;; esac; then exit 1; fi; exec "$@"', "activation.pending.*"),
        ):
            self.write_stub("sudo", stub_body)
            fail = self.run_sh(f'activation_via_sudo=1; activation_configure_journal "{restore}" dev-reload && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 && activation_write_journal "1:4 {aid} restore-{aid}"')
            self.assertNotEqual(fail.returncode, 0, glob_pat)
            self.assertEqual(list(restore.glob(glob_pat)) + list(self.run_dir.glob(glob_pat)), [], glob_pat)
        for dir_dest, check_cmd in (
            (restore / "module-installation", f'activation_configure_journal "{restore}" && activation_read_journal'),
            (self.run_dir / "activation.pending", "activation_pending_workspace dev-reload"),
        ):
            if dir_dest.exists(): dir_dest.unlink()
            dir_dest.mkdir()
            w = self.run_sh(f'activation_configure_journal "{restore}" dev-reload && stage_dir=/tmp/stage staged_identity=1:2 previous_identity=1:3 && activation_write_journal "1:4 {aid} restore-{aid}"')
            self.assertNotEqual(w.returncode, 0, dir_dest); self.assertEqual(list(dir_dest.iterdir()), [], dir_dest)
            self.assertNotEqual(self.run_sh(check_cmd).returncode, 0, check_cmd)
            dir_dest.rmdir()

    def test_activation_read_journal(self):
        restore, aid = self.tmp / "restore", "b" * 32
        restore.mkdir(); snap = restore / "module-installation"
        v3 = f"v3 activation /tmp/s 1:2 1:3 1:4 {aid} restore-{aid}"
        for content, expected in (
            (f"{v3}\n", f"v3|activation|/tmp/s|1:2|1:3|1:4|{aid}|restore-{aid}"), ("v3 disk /tmp/s 1:2 -", "v3|disk|/tmp/s|1:2|-|||"),
            (f"v2 /tmp/s 1:2 1:3 1:4 {aid} restore-{aid}\n", f"v2|activation|/tmp/s|1:2|1:3|1:4|{aid}|restore-{aid}"),
            (f"/tmp/s 1:2 1:3 1:4 {aid}\n", f"v1|activation|/tmp/s|1:2|1:3|1:4|{aid}|restore-{aid}"),
            (f"/tmp/s 1:2 1:3 1:4 {aid} restore-{aid}\n", f"v1|activation|/tmp/s|1:2|1:3|1:4|{aid}|restore-{aid}"),
        ):
            snap.write_text(content)
            r = self.run_sh(f'activation_configure_journal "{restore}" && activation_read_journal && printf "%s|%s|%s|%s|%s|%s|%s|%s\\n" "$journal_version" "$journal_kind" "$stage_dir" "$staged_identity" "$previous_identity" "$previous_core_instance" "$activation_id" "$restore_activation_id"')
            self.assertEqual((r.returncode, r.stdout.strip()), (0, expected), (content, r.stderr))
        for bad in (
            "", "\n", "\n\n", f"{v3}\n\n", f"{v3}\nextra\n", f"v4 activation /tmp/s 1:2 1:3 1:4 {aid} restore-{aid}\n",
            f"v1 /tmp/s 1:2 1:3 1:4 {aid} restore-{aid}\n", f"{v3} extra\n", "v3 disk /tmp/s 1:2 - extra\n",
            f"v2 /tmp/s 1:2 1:3 1:4 {aid} restore-{aid} extra\n", f"/tmp/s 1:2 1:3 1:4 {aid} restore-{aid} extra\n",
            f"v3 activation rel/s 1:2 1:3 1:4 {aid} restore-{aid}\n", f"v3 activation /tmp/s - 1:3 1:4 {aid} restore-{aid}\n",
            f"v3 activation /tmp/s 1:2 bad 1:4 {aid} restore-{aid}\n", f"v3 activation /tmp/s 1:2 1:3 1:4 {aid} wrong\n",
        ):
            snap.write_text(bad)
            r = self.run_sh(f'activation_configure_journal "{restore}" && activation_read_journal')
            self.assertNotEqual(r.returncode, 0, repr(bad)); self.assertIn("unrecognized nvdriver activation journal", r.stderr, repr(bad))
        self.write_stub("sudo", "exit 1"); snap.write_text("v3 disk /tmp/s 1:2 -\n")
        self.assertNotEqual(self.run_sh(f'activation_via_sudo=1 activation_configure_journal "{restore}" && activation_via_sudo=1 activation_read_journal').returncode, 0)


if __name__ == "__main__":
    unittest.main()
