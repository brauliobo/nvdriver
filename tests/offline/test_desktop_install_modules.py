"""Exercise desktop module installation and boot in a private namespace."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import test_install_pre_gsp_firmware as installer
from test_desktop_boot_grub import DESKTOP_MODULES, HOOKS, desktop_fixture_script
from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
CORE = "nvidia_rs.ko"
RETENTION = "nvidia_rs_dma_retention.ko"
PAIR = (CORE, RETENTION)
RECORD = "dma-retention-pair.sha256"
HOOKS = HOOKS + r'''
install() {
    command install "$@" || return
    case "${CORRUPT_INSTALL:-}:$*" in
        pair:*nvidia_rs_dma_retention.ko*)
            printf 'changed during copy' > "${!#}/nvidia_rs_dma_retention.ko" ;;
        companions:*nvidia_rs_drm.ko*) return 84 ;;
    esac
}
uname() { echo test-kernel; }
depmod() {
    local status=0
    flock -n -E 89 /run/nvdriver-dma-retention.lock true || status=$?
    [ "$status" = 89 ] || return 90
    return "${DEPMOD_STATUS:-0}"
}
mokutil() { :; }
mknod() { :; }
modinfo() { echo fixture; }
modprobe() { :; }
rmmod() {
    printf 'rmmod %s\n' "$1" >> /work/loads
    test "$(cat "/sys/module/$1/refcnt")" = 0 || return 1
    rm -r "/sys/module/$1"
    if [ "${RELOAD_DURING_REPLACE:-}" = 1 ]; then
        mkdir "/sys/module/$1"
    fi
}
insmod() {
    printf 'insmod %s\n' "$1" >> /work/loads
    case "${1##*/}" in
        nvidia_rs_*.ko|nvidia_rs.ko)
            local image=/work/kernel-open/${1##*/}
            if [ "${1##*/}" = nvidia_rs_modeset_bridge.ko ]; then
                image=/work/kernel-open/modeset_bridge/${1##*/}
            fi
            cmp "$1" "$image" || return
            if [ "${CHECK_PUBLICATION_LOCK:-}" = 1 ]; then
                local status=0
                flock -n -E 89 /run/nvdriver-dma-retention.lock true || status=$?
                [ "$status" = 89 ] || return 90
            fi ;;
    esac
    if [ "${1##*/}" = nvidia_rs_dma_retention.ko ] && [ -d /sys/module/nvidia_rs_dma_retention ]; then
        return 88
    fi
    if [ "${1##*/}" = "${FAIL_MODULE:-}" ]; then
        return 87
    fi
    if [ "${1##*/}" = nvidia_rs_dma_retention.ko ] && [ "${REPLACE_DURING_LOAD:-}" = 1 ]; then
        printf 'new driver' > /work/modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko
    fi
    if [ "${1##*/}" = nvidia_rs.ko ]; then
        mkdir -p /sys/module/nvidia_rs
    fi
}
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopInstallModules(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        scratch = temp.name
        self.work = work = Path(scratch)
        self.installed = work / "modules/test-kernel/updates/nvidia-rs"
        self.record = self.installed / RECORD
        self.mask = work / "run/modprobe.d/nvidia-rs-mask.conf"
        for directory in (
            self.installed, work / "tools", work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0",
            work / "etc/default/grub.d", work / "etc/grub.d", work / "etc/udev/rules.d",
            work / "etc/systemd/system", work / "sbin", work / "boot/grub", work / "run",
        ):
            directory.mkdir(parents=True)
        script = "install_desktop_boot.sh"
        (work / "tools" / script).write_text(desktop_fixture_script((ROOT / "tools" / script).read_text()))
        for script in ("sign_modules.sh", "dma_retention_module.sh"):
            shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
        sign_file = work / "sign-file"
        sign_file.write_text('#!/bin/sh\nprintf "%s\\n" "$4" >> /work/signed\nprintf signed >> "$4"\n')
        sign_file.chmod(0o755)
        for name in ("fixture.key", "fixture.der", "etc/default/grub"):
            (work / name).touch()
        (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n")
        (work / "cmdline").write_text("nv_rs_desktop=stage2\n")
        (work / "hooks.sh").write_text(HOOKS)
        for relative in DESKTOP_MODULES:
            source = work / "kernel-open" / relative
            (self.installed / source.name).write_text("previous " + relative)
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("updated " + relative)
        self.sandbox = [
            shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
            "--die-with-parent", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", scratch, "/work", "--bind", str(work / "etc"), "/etc",
            "--bind", str(work / "sys"), "/sys", "--bind", str(work / "run"), "/run",
            "--ro-bind", str(work / "boot"), "/boot", "--ro-bind", str(work / "cmdline"), "/proc/cmdline",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "TMPDIR", "/run",
            "--setenv", "SIGN_FILE", "/work/sign-file",
            "--setenv", "MOK_KEY", "/work/fixture.key", "--setenv", "MOK_CERT", "/work/fixture.der",
            "--setenv", "BASH_ENV", "/work/hooks.sh",
        ]

    def run_script(self, script, **env):
        args = [arg for key, value in env.items() for arg in ("--setenv", key, value)]
        return subprocess.run(
            [*self.sandbox, *args, "/bin/bash", script], capture_output=True, text=True, timeout=15,
        )

    def install(self, status=0):
        result = self.run_script("/work/tools/install_desktop_boot.sh", DEPMOD_STATUS=str(status))
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)

    def boot(self, status=0, **env):
        result = self.run_script("/work/sbin/nvidia-rs-boot.sh", **env)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.assertFalse(list((self.work / "run").glob("nvidia-rs-pair.*")))
        return result

    def loaded_retention(self, refs, matches=False):
        _, old_note = installer.InstallPreGspFirmware.module_with_build_id(self.work, "old")
        new, new_note = installer.InstallPreGspFirmware.module_with_build_id(self.work, "new")
        shutil.copyfile(new, self.work / "kernel-open" / RETENTION)
        sysfs = self.work / "sys/module/nvidia_rs_dma_retention"
        (sysfs / "notes").mkdir(parents=True)
        (sysfs / "notes" / installer.BUILD_ID).write_bytes(new_note if matches else old_note)
        (sysfs / "refcnt").write_text(f"{refs}\n")

    def loads(self):
        path = self.work / "loads"
        return path.read_text().splitlines() if path.exists() else []

    def test_missing_bridge_preserves_all_installed_modules(self):
        missing = "modeset_bridge/nvidia_rs_modeset_bridge.ko"
        (self.work / "kernel-open" / missing).unlink()
        result = self.run_script("/work/tools/install_desktop_boot.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(missing, result.stderr)
        for relative in DESKTOP_MODULES:
            self.assertEqual((self.installed / Path(relative).name).read_text(), "previous " + relative)
        self.assertFalse((self.work / "signed").exists())
        self.assertFalse(self.record.exists())

    def test_complete_build_signs_and_records_the_installed_pair_before_depmod(self):
        self.install()
        for relative in DESKTOP_MODULES:
            self.assertEqual((self.installed / Path(relative).name).read_text(), "updated " + relative + "signed")
        self.assertCountEqual((self.work / "signed").read_text().splitlines(),
                              ["/work/kernel-open/" + r for r in DESKTOP_MODULES])
        self.assertEqual(self.record.read_text().splitlines(), [
            f"{hashlib.sha256((self.installed / name).read_bytes()).hexdigest()}  {name}" for name in PAIR
        ])

    def test_failed_staging_or_depmod_preserves_the_previous_publication(self):
        for env, status in (({"CORRUPT_INSTALL": "pair"}, 1), ({"CORRUPT_INSTALL": "companions"}, 84),
                            ({"DEPMOD_STATUS": "85"}, 85)):
            with self.subTest(env=env):
                self.record.write_text("previous manifest")
                result = self.run_script("/work/tools/install_desktop_boot.sh", **env)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertEqual(self.record.read_text(), "previous manifest")
                for relative in DESKTOP_MODULES:
                    self.assertEqual((self.installed / Path(relative).name).read_text(), "previous " + relative)
                self.assertFalse(list(self.installed.parent.glob(".nvidia-rs-boot.*")))

    def test_boot_rejects_a_replaced_retention_file(self):
        self.install()
        (self.installed / RETENTION).write_text("replacement retention")
        self.assertIn("restage both modules", self.boot(status=1).stderr)
        self.assertEqual(self.loads(), [])

    def test_boot_rejects_a_mismatched_record(self):
        self.install()
        self.record.write_text("different pair\n")
        self.assertIn("restage both modules", self.boot(status=1).stderr)
        self.assertEqual(self.loads(), [])

    def test_boot_rejects_a_missing_record(self):
        self.install()
        self.record.unlink()
        self.assertIn(RECORD, self.boot(status=1).stderr)
        self.assertEqual(self.loads(), [])

    def test_boot_rejects_a_pinned_loaded_mismatch(self):
        self.loaded_retention(refs=1)
        self.install()
        self.assertIn("nvidia_rs_dma_retention is pinned", self.boot(status=2).stderr)
        self.assertEqual(self.loads(), [])
        self.assertFalse(self.mask.exists())

    def test_boot_replaces_an_unpinned_loaded_mismatch_before_the_driver(self):
        self.loaded_retention(refs=0)
        self.install()
        self.boot()
        self.assertEqual([Path(load).name for load in self.loads()[:3]], [
            "rmmod nvidia_rs_dma_retention", RETENTION, CORE,
        ])

    def test_boot_does_not_accept_retention_reloaded_during_replacement(self):
        self.loaded_retention(refs=0)
        self.install()
        self.boot(status=88, RELOAD_DURING_REPLACE="1")
        self.assertEqual([Path(load).name for load in self.loads()], [
            "rmmod nvidia_rs_dma_retention", RETENTION,
        ])

    def test_boot_keeps_a_matching_loaded_retention_module(self):
        self.loaded_retention(refs=1, matches=True)
        self.install()
        self.boot()
        self.assertEqual([Path(load).name for load in self.loads()], [
            CORE, "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko",
        ])
        self.assertTrue(self.mask.is_file())

    def test_boot_keeps_using_the_verified_copies_after_the_install_changes(self):
        self.install()
        self.boot(REPLACE_DURING_LOAD="1")
        paths = [Path(load.removeprefix("insmod ")) for load in self.loads()]
        self.assertEqual([path.name for path in paths[:2]], [RETENTION, CORE])
        self.assertEqual(paths[0].parent, paths[1].parent)
        self.assertEqual(paths[0].parent.parent, Path("/run"))

    def test_boot_holds_the_publication_lock_through_companion_insertion(self):
        for stage, companions in (("stage1", ["nvidia_rs_modeset_bridge.ko", "nvidia-modeset.ko", "nvidia-drm.ko"]),
                                  ("stage2", ["nvidia_rs_modeset.ko", "nvidia_rs_drm.ko"])):
            with self.subTest(stage=stage):
                (self.work / "cmdline").write_text(f"nv_rs_desktop={stage}\n")
                self.install()
                self.boot(CHECK_PUBLICATION_LOCK="1")
                self.assertEqual([Path(load).name for load in self.loads()], [RETENTION, CORE, *companions])
                (self.work / "loads").unlink()
                (self.work / "sys/module/nvidia_rs").rmdir()

    def test_boot_stops_on_insertion_failure(self):
        self.install()
        self.boot(status=87, FAIL_MODULE=RETENTION)
        self.assertEqual([Path(load).name for load in self.loads()], [RETENTION])


if __name__ == "__main__":
    unittest.main()
