"""reload_stage1.sh copies every module it uses before any check and stops when a copy cannot be made."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"

# Every step that would change the running stack is recorded; none may run. cp hides nvidia-drm.ko while it is being
# copied and puts it back right after (CP_VANISH=1), as a package update replacing the file during the snapshot would.
HOOKS = r'''
for cmd in rmmod insmod modprobe sv systemctl install depmod udevadm; do
    eval "$cmd() { echo \"$cmd \$*\" >> /work/ops; }"
done
modinfo() {
    case "$*" in
        *"-F version"*) echo 615.71.09 ;;
        *"-F depends"*) echo ;;
        *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
        *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
        *) return 1 ;;
    esac
}
cp() {
    local rc=0
    if [ "${CP_VANISH:-0}" = 1 ] && [ "$2" = /work/stock/nvidia-drm.ko ]; then
        mv /work/stock/nvidia-drm.ko /work/hidden.ko
        command cp "$@" || rc=$?
        mv /work/hidden.ko /work/stock/nvidia-drm.ko
        return "$rc"
    fi
    command cp "$@"
}
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class ReloadSnapshotTests(unittest.TestCase):
    def reload(self, drm_present=True, vanish=False):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "tools").mkdir()
            for script in ("reload_stage1.sh", "desktop_release.sh", "dma_retention_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            bridge = work / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
            bridge.parent.mkdir(parents=True)
            bridge.touch()
            (work / "kernel-open/nvidia_rs.ko").touch()
            (work / "kernel-open/nvidia_rs_dma_retention.ko").touch()
            (work / "stock").mkdir()
            (work / "stock/nvidia-modeset.ko").write_text("modeset")
            if drm_present:
                (work / "stock/nvidia-drm.ko").write_text("drm")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
                 "--setenv", "CP_VANISH", "1" if vanish else "0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
            return result, ops, (work / "stock/nvidia-drm.ko").exists()

    def test_module_missing_at_snapshot_stops_before_teardown(self):
        result, ops, _ = self.reload(drm_present=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot copy /work/stock/nvidia-drm.ko", result.stderr)
        self.assertEqual(ops, [], ops)

    def test_module_vanishing_during_the_copy_stops_although_it_reappears(self):
        # The file is back when the copy has failed: the reload must not fall back to the original path.
        result, ops, reappeared = self.reload(vanish=True)
        self.assertTrue(reappeared)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot copy /work/stock/nvidia-drm.ko", result.stderr)
        self.assertEqual(ops, [], ops)

    def _make_pending_stage1_workspace(self, work, saved_bdf="0000:01:00.0", tamper_drm=False):
        (work / "tools").mkdir(exist_ok=True)
        for script in ("reload_stage1.sh", "desktop_release.sh", "dma_retention_module.sh", "load_nvdriver_module.sh"):
            shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
        rollback_dir = work / "rollback"
        running = rollback_dir / "running"
        stock_dir = running / "stock"
        stock_dir.mkdir(parents=True)
        publish_dir = work / "publish"
        stage_dir = publish_dir / "replacement"
        stage_dir.mkdir(parents=True)
        (stage_dir / "saved-marker").write_text("displaced-install")
        for mod, fname, payload in (
            ("nvidia_modeset", "nvidia-modeset.ko", b"saved-modeset-bytes"),
            ("nvidia_drm", "nvidia-drm.ko", b"saved-drm-bytes"),
        ):
            p = stock_dir / fname
            p.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            (stock_dir / f"{mod}.meta").write_text(f"{sha} {fname}\n")
        if tamper_drm:
            (stock_dir / "nvidia-drm.ko").write_bytes(b"corrupted-drm-bytes")
        st = os.stat(stage_dir)
        staged_id = f"{st.st_dev}:{st.st_ino}"
        act_id = "0123456789abcdef0123456789abcdef"
        (running / "no-core").touch()
        (running / "no-retention").touch()
        (running / "core-instance").write_text("-\n")
        (running / "stage1-modeset-provider").write_text("nvidia_rs_modeset_bridge\n")
        (running / "stage1-modules").write_text("nvidia_drm\nnvidia_modeset\n")
        (running / "pci-bindings").write_text(f"{saved_bdf} - 0\n")
        (running / "device-aliases").write_text("")
        (running / "module-installation").write_text(
            f"v3 activation /work/publish/replacement {staged_id} - - {act_id} restore-{act_id}\n"
        )
        run_dir = work / "run"
        (run_dir / "systemd/system").mkdir(parents=True)
        (run_dir / "nvdriver-activation.pending").write_text("stage1 999999 dead-instance /work/rollback/running\n")
        return rollback_dir, publish_dir, running, stage_dir

    def test_pending_recovery_failure_preserves_rollback_and_publish_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rollback_dir, publish_dir, _, stage_dir = self._make_pending_stage1_workspace(
                work, saved_bdf="0000:01:00.0"
            )
            (work / "hooks.sh").write_text("modinfo() { return 1; }\n")
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", str(work / "run"), "/run",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_PCI_TARGET", "0000:02:00.0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("NV_RS_PCI_TARGET=0000:01:00.0", result.stderr)
            self.assertTrue(rollback_dir.is_dir(), "rollback dir must survive failed recovery")
            self.assertTrue(publish_dir.is_dir(), "publish dir must survive failed recovery")
            self.assertTrue((stage_dir / "saved-marker").is_file())
            self.assertTrue((work / "run/nvdriver-activation.pending").is_file())

    def test_pending_recovery_uses_saved_stock_images_and_rejects_tampered_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rollback_dir, publish_dir, running, _ = self._make_pending_stage1_workspace(
                work, tamper_drm=True
            )
            (work / "hooks.sh").write_text("modinfo() { return 1; }\n")
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", str(work / "run"), "/run",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_PCI_TARGET", "0000:01:00.0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checksum mismatch", result.stderr)
            self.assertTrue(rollback_dir.is_dir(), "rollback dir must survive checksum mismatch")
            self.assertTrue(publish_dir.is_dir(), "publish dir must survive checksum mismatch")

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rollback_dir, publish_dir, running, _ = self._make_pending_stage1_workspace(
                work, tamper_drm=False
            )
            sys_mod = work / "sys_module"
            (sys_mod / "nvidia_rs_modeset_bridge").mkdir(parents=True)
            # Live stock modules do not exist and modinfo fails; recovery must load the saved copies.
            (running / "depmod-pending").touch()
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\n"
                "systemctl() { :; }\n"
                "depmod() { echo \"depmod $*\" >> /work/ops; }\n"
                "modinfo() { return 1; }\n"
                "insmod() {\n"
                "    echo \"insmod $*\" >> /work/ops\n"
                "    case \"$1\" in\n"
                "        *nvidia-modeset.ko) mkdir -p /sys/module/nvidia_modeset ;;\n"
                "        *nvidia-drm.ko) mkdir -p /sys/module/nvidia_drm ;;\n"
                "    esac\n"
                "}\n"
            )
            (work / "modules/test-kernel/updates").mkdir(parents=True)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", str(work / "run"), "/run",
                 "--bind", str(sys_mod), "/sys/module",
                 "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_PCI_TARGET", "0000:01:00.0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Previous Stage 1 activation restored.", result.stderr)
            ops = (work / "ops").read_text().splitlines()
            self.assertEqual(
                ops,
                [
                    "depmod -a test-kernel",
                    "insmod /work/rollback/running/stock/nvidia-modeset.ko",
                    "insmod /work/rollback/running/stock/nvidia-drm.ko modeset=1",
                ],
            )
            self.assertFalse(rollback_dir.exists(), "rollback dir should be cleaned after commit")
            self.assertFalse(publish_dir.exists(), "publish dir should be cleaned after commit")

    def test_pending_recovery_does_not_manually_bind_unbound_bdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rollback_dir, publish_dir, running, _ = self._make_pending_stage1_workspace(
                work, tamper_drm=False
            )
            sys_pci_dev = work / "sys_pci_devices/0000:01:00.0"
            sys_pci_dev.mkdir(parents=True)
            dev_st = os.stat(sys_pci_dev)
            dev_id = f"{dev_st.st_dev}:{dev_st.st_ino}"
            (running / "pci-bindings").write_text(f"0000:01:00.0 {dev_id} 0\n")
            sys_drv = work / "sys_pci_drivers/nvidia_rs"
            sys_drv.mkdir(parents=True)
            bind_file = sys_drv / "bind"
            bind_file.write_text("")
            sys_mod = work / "sys_module"
            (sys_mod / "nvidia_rs_modeset_bridge").mkdir(parents=True)
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\n"
                "systemctl() { :; }\n"
                "depmod() { :; }\n"
                "modinfo() { return 1; }\n"
            )
            (work / "modules/test-kernel/updates").mkdir(parents=True)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", str(work / "run"), "/run",
                 "--bind", str(sys_mod), "/sys/module",
                 "--bind", str(work / "sys_pci_devices"), "/sys/bus/pci/devices",
                 "--bind", str(work / "sys_pci_drivers"), "/sys/bus/pci/drivers",
                 "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--bind", tmp, "/work",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "NV_RS_PCI_TARGET", "0000:01:00.0",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("the driver did not bind the saved PCI function", result.stderr)
            self.assertEqual(bind_file.read_text(), "", "recovery must never write to driver/bind")
            self.assertTrue(rollback_dir.is_dir(), "rollback dir must survive failed recovery")
            self.assertTrue(publish_dir.is_dir(), "publish dir must survive failed recovery")

    def test_save_stage1_stock_module_requires_matching_running_build_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            sys_mod = work / "sys_module/nvidia_modeset/notes"
            sys_mod.mkdir(parents=True)
            (sys_mod / ".note.gnu.build-id").write_bytes(b"running-build-id")
            running = work / "running"
            running.mkdir()
            staged_ko = work / "nvidia-modeset.ko"
            staged_ko.write_bytes(b"new-package-bytes")

            def run_save(objcopy_note_bytes):
                helper = (
                    f'. "{ROOT / "tools/dma_retention_module.sh"}"\n'
                    f'RUNNING=/work/running\n'
                    f'modinfo() {{ return 1; }}\n'
                    f'objcopy() {{ printf %s "{objcopy_note_bytes}" > "$5"; }}\n'
                    f'eval "$(sed -n "/^save_stage1_stock_module()/,/^}}/p" "{ROOT / "tools/reload_stage1.sh"}")"\n'
                    f'eval "$(sed -n "/^stage1_saved_stock_module()/,/^}}/p" "{ROOT / "tools/reload_stage1.sh"}")"\n'
                    f'save_stage1_stock_module nvidia_modeset /work/nvidia-modeset.ko && '
                    f'stage1_saved_stock_module nvidia_modeset\n'
                )
                return subprocess.run(
                    [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                     "--die-with-parent", "--cap-drop", "ALL",
                     "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                     "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                     "--ro-bind", str(ROOT), str(ROOT),
                     "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
                     "--bind", str(work / "sys_module"), "/sys/module",
                     "--bind", tmp, "/work",
                     "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                     "/bin/bash", "-c", helper],
                    capture_output=True, text=True, timeout=15,
                )

            mismatch = run_save("different-build-id")
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("matches the loaded build ID", mismatch.stderr)
            self.assertFalse((running / "stock/nvidia_modeset.meta").exists())

            matched = run_save("running-build-id")
            self.assertEqual(matched.returncode, 0, matched.stderr)
            self.assertEqual(matched.stdout.strip(), "/work/running/stock/nvidia_modeset.ko")
            self.assertTrue((running / "stock/nvidia_modeset.meta").is_file())


if __name__ == "__main__":
    unittest.main()
