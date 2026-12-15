"""Exercise desktop module installation and boot in a private namespace."""
import gzip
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
UVM_BRIDGE = "nvidia_rs_uvm_bridge.ko"
HOOKS = HOOKS + r'''
install() {
    command install "$@" || return
    case "${CORRUPT_INSTALL:-}:$*" in
        pair:*nvidia_rs_dma_retention.ko*)
            printf 'changed during copy' > "${!#}/nvidia_rs_dma_retention.ko" ;;
        companions:*nvidia_rs_drm.ko*) return 84 ;;
    esac
}
python3() {
    if [ "${FAIL_EXCHANGE:-}" = 1 ]; then
        /work/sbin/nvidia-rs-boot.sh || return
        return 86
    fi
    command python3 "$@"
}
ps() { :; }
uname() { echo test-kernel; }
depmod() {
    local status=0
    flock -n -E 89 /run/nvdriver-dma-retention.lock true || status=$?
    [ "$status" = 89 ] || return 90
    if [ "${INTERRUPT_DEPMOD:-}" = 1 ]; then kill -KILL "$$"; fi
    return "${DEPMOD_STATUS:-0}"
}
mokutil() { :; }
mknod() { :; }
modinfo() {
    if [ "${1:-}" = -F ] && [ "${2:-}" = depends ]; then return 0; fi
    echo fixture
}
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
            cmp "$1" <(cat "$image"; printf signed) || return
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
            self.installed, work / "modules/test-kernel/kernel/nvidia-580-open",
            work / "tools", work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0",
            work / "etc/default/grub.d", work / "etc/grub.d", work / "etc/udev/rules.d",
            work / "etc/systemd/system", work / "sbin", work / "boot/grub", work / "run",
        ):
            directory.mkdir(parents=True)
        for stock in ("nvidia-modeset.ko", "nvidia-drm.ko"):
            (work / "modules/test-kernel/kernel/nvidia-580-open" / stock).write_text("stock " + stock)
        script = "install_desktop_boot.sh"
        (work / "tools" / script).write_text(desktop_fixture_script((ROOT / "tools" / script).read_text()))
        reload = "reload_stage1.sh"
        (work / "tools" / reload).write_text(desktop_fixture_script((ROOT / "tools" / reload).read_text()))
        for script in ("sign_modules.sh", "dma_retention_module.sh", "desktop_release.sh",
                       "load_nvdriver_module.sh", "bind_dev_nodes.sh"):
            shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
        sign_file = work / "sign-file"
        sign_file.write_text('#!/bin/sh\nprintf "%s\\n" "$4" >> /work/signed\nprintf signed >> "$4"\n')
        sign_file.chmod(0o755)
        for name in ("fixture.key", "fixture.der", "etc/default/grub",
                     "boot/vmlinuz-test-kernel", "boot/initrd.img-test-kernel", "boot/initramfs-test-kernel.img"):
            (work / name).touch()
        (work / "etc/os-release").write_text("ID=ubuntu\nID_LIKE=debian\n")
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
            "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--bind", scratch, "/work", "--bind", str(work / "etc"), "/etc",
            "--bind", str(work / "modules"), "/usr/lib/modules",
            "--bind", str(work / "sys"), "/sys", "--bind", str(work / "run"), "/run",
            "--dir", "/run/systemd/system",
            "--ro-bind", str(work / "boot"), "/boot", "--ro-bind", str(work / "cmdline"), "/proc/cmdline",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "TMPDIR", "/run",
            "--setenv", "NV_RS_DRIVER_VERSION", "580.178.04",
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

    def test_installed_uvm_bridge_is_required_and_replaced(self):
        bridge = self.installed / f"{UVM_BRIDGE}.gz"
        bridge.write_bytes(gzip.compress(b"previous UVM bridge"))
        result = self.run_script("/work/tools/install_desktop_boot.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(UVM_BRIDGE, result.stderr)
        self.assertEqual(gzip.decompress(bridge.read_bytes()), b"previous UVM bridge")
        self.assertFalse((self.work / "signed").exists())
        self.assertFalse(self.record.exists())
        source = self.work / "kernel-open/uvm_bridge" / UVM_BRIDGE
        source.parent.mkdir()
        source.write_bytes(b"updated UVM bridge")
        self.install()
        self.assertFalse(bridge.exists())
        self.assertEqual((self.installed / UVM_BRIDGE).read_bytes(), b"updated UVM bridgesigned")

    def legacy_boot_loader(self):
        path = self.work / "sbin/nvidia-rs-boot.sh"
        path.write_text('#!/bin/sh\ncat /work/modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko > /work/legacy-boot\n')
        path.chmod(0o755)

    def test_interrupted_publication_keeps_the_previous_boot_consumer_usable(self):
        self.legacy_boot_loader()
        result = self.run_script("/work/tools/install_desktop_boot.sh", FAIL_EXCHANGE="1")
        self.assertEqual(result.returncode, 86, result.stdout + result.stderr)
        self.assertEqual((self.work / "legacy-boot").read_text(), "previous " + CORE)
        self.assertFalse(self.record.exists())
        self.install()
        self.boot()
        self.assertTrue(self.loads())

    def test_boot_loader_is_published_even_if_depmod_is_interrupted(self):
        self.legacy_boot_loader()
        result = self.run_script("/work/tools/install_desktop_boot.sh", INTERRUPT_DEPMOD="1")
        self.assertIn(result.returncode, (-9, 137), result.stdout + result.stderr)
        self.assertTrue(self.record.is_file())
        self.boot()
        self.assertTrue(self.loads())
        self.assertFalse((self.work / "legacy-boot").exists())

    def test_stage1_reload_refuses_an_old_boot_consumer_before_publication(self):
        self.legacy_boot_loader()
        result = self.run_script("/work/tools/reload_stage1.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("install_desktop_boot.sh", result.stderr)
        self.assertEqual((self.installed / CORE).read_text(), "previous " + CORE)
        self.assertFalse((self.work / "signed").exists())
        self.assertFalse(self.loads())

    def test_stage1_reload_refuses_while_an_install_activation_is_pending(self):
        (self.work / "run/nvdriver-activation.pending").touch()
        result = self.run_script("/work/tools/reload_stage1.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("interrupted ./install.sh activation is pending", result.stderr)
        self.assertEqual((self.installed / CORE).read_text(), "previous " + CORE)
        self.assertFalse((self.work / "signed").exists())
        self.assertFalse(self.loads())

    def exercise_stage1_retention_rollback(self, previous_core):
        script = self.work / "tools/reload_stage1.sh"
        script.write_text(script.read_text().replace("module_matches_mok() {", "module_matches_mok() {\n    return 0"))
        images = self.work / "kernel-open"
        for name in PAIR:
            image, _ = installer.InstallPreGspFirmware.module_with_build_id(self.work, "new-" + name)
            shutil.copyfile(image, images / name)
        binding = self.work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0"
        binding.rmdir()
        core = self.work / "sys/module/nvidia_rs"
        if previous_core:
            image, note = installer.InstallPreGspFirmware.module_with_build_id(self.work, "old-core")
            shutil.copyfile(image, self.installed / CORE)
            (core / "notes").mkdir(parents=True)
            (core / "notes" / installer.BUILD_ID).write_bytes(note)
            (core / "refcnt").write_text("0\n")
        installed_core = (self.installed / CORE).read_bytes()
        with (self.work / "hooks.sh").open("a") as hooks:
            hooks.write(r'''
sh() { /bin/bash "$@"; }
lsof() { return 1; }
insmod() {
    local name=${1##*/} module
    printf 'insmod %s\n' "$name" >> /work/loads
    if [[ $1 = */replacement/nvidia_rs.ko ]]; then
        printf 'rebuilt retention' > /work/kernel-open/nvidia_rs_dma_retention.ko
        return 87
    fi
    module=/sys/module/${name%.ko}
    mkdir -p "$module/notes"
    objcopy -j .note.gnu.build-id -O binary "$1" "$module/notes/.note.gnu.build-id"
    printf '0\n' > "$module/refcnt"
}
''')
        result = self.run_script("/work/tools/reload_stage1.sh")
        self.assertEqual(result.returncode, 87, result.stdout + result.stderr)
        self.assertEqual((self.installed / CORE).read_bytes(), installed_core)
        self.assertFalse((self.work / "run/nvdriver-activation.pending").exists())
        self.assertFalse((self.work / "sys/module/nvidia_rs_dma_retention").exists())
        self.assertIn("rmmod nvidia_rs_dma_retention", self.loads())
        self.assertEqual(core.exists(), previous_core)
        if previous_core:
            self.assertEqual((core / "notes" / installer.BUILD_ID).read_bytes(), note)

    def test_stage1_removes_the_recorded_retention_image_without_a_previous_core(self):
        self.exercise_stage1_retention_rollback(previous_core=False)

    def test_stage1_removes_the_recorded_retention_image_before_restoring_the_previous_core(self):
        self.exercise_stage1_retention_rollback(previous_core=True)

    def test_stage1_rollback_restores_companion_modules_from_generation_snapshot(self):
        script = self.work / "tools/reload_stage1.sh"
        script.write_text(script.read_text().replace("module_matches_mok() {", "module_matches_mok() {\n    return 0"))
        images = self.work / "kernel-open"
        for name in PAIR:
            image, _ = installer.InstallPreGspFirmware.module_with_build_id(self.work, "new-" + name)
            shutil.copyfile(image, images / name)
        binding = self.work / "sys/bus/pci/drivers/nvidia_rs/0000:01:00.0"
        binding.rmdir()

        expected_notes = {}
        for mod in ("nvidia_rs", "nvidia_rs_modeset_bridge", "nvidia_rs_modeset"):
            image, note = installer.InstallPreGspFirmware.module_with_build_id(self.work, "old-" + mod)
            shutil.copyfile(image, self.installed / f"{mod}.ko")
            sysfs = self.work / "sys/module" / mod
            (sysfs / "notes").mkdir(parents=True)
            (sysfs / "notes" / installer.BUILD_ID).write_bytes(note)
            (sysfs / "refcnt").write_text("0\n")
            expected_notes[mod] = note

        with (self.work / "hooks.sh").open("a") as hooks:
            hooks.write(r'''
sh() { /bin/bash "$@"; }
lsof() { return 1; }
insmod() {
    local name=${1##*/} module
    printf 'insmod %s\n' "$1" >> /work/loads
    if [[ $1 = */replacement/nvidia_rs.ko ]]; then
        return 87
    fi
    module=/sys/module/${name%.ko}
    mkdir -p "$module/notes"
    objcopy -j .note.gnu.build-id -O binary "$1" "$module/notes/.note.gnu.build-id"
    printf '0\n' > "$module/refcnt"
}
''')
        result = self.run_script("/work/tools/reload_stage1.sh")
        self.assertEqual(result.returncode, 87, result.stdout + result.stderr)
        self.assertFalse((self.work / "run/nvdriver-activation.pending").exists())
        for mod, note in expected_notes.items():
            sysfs = self.work / "sys/module" / mod
            self.assertTrue(sysfs.is_dir(), f"{mod} was not restored")
            self.assertEqual((sysfs / "notes" / installer.BUILD_ID).read_bytes(), note)
        loads = self.loads()
        self.assertTrue(
            any("/running/current/nvidia_rs_modeset_bridge/nvidia_rs_modeset_bridge.ko" in line for line in loads),
            loads,
        )
        self.assertTrue(
            any("/running/current/nvidia_rs_modeset/nvidia_rs_modeset.ko" in line for line in loads),
            loads,
        )

    def test_complete_build_signs_and_records_the_installed_pair_before_depmod(self):
        self.install()
        for relative in DESKTOP_MODULES:
            self.assertEqual((self.installed / Path(relative).name).read_text(), "updated " + relative + "signed")
        signed = (self.work / "signed").read_text().splitlines()
        self.assertCountEqual([Path(p).name for p in signed], [Path(r).name for r in DESKTOP_MODULES])
        self.assertTrue(all(p.startswith("/run/nvidia-rs-install.") for p in signed), signed)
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

    def test_missing_initramfs_stops_before_anything_is_signed_or_replaced(self):
        # The entries name the initramfs: without it the install stops while the earlier entries are still offered.
        (self.work / "boot/initrd.img-test-kernel").unlink()
        (self.work / "boot/initramfs-test-kernel.img").unlink()
        result = self.run_script("/work/tools/install_desktop_boot.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no initramfs for test-kernel", result.stderr)
        for relative in DESKTOP_MODULES:
            self.assertEqual((self.installed / Path(relative).name).read_text(), "previous " + relative)
        self.assertFalse((self.work / "signed").exists())

    def test_complete_build_signs_private_copies_in_one_staging_dir(self):
        self.install()
        signed = (self.work / "signed").read_text().splitlines()
        self.assertCountEqual([Path(p).name for p in signed], [Path(r).name for r in DESKTOP_MODULES])
        self.assertEqual(len({str(Path(p).parent) for p in signed}), 1, signed)
        self.assertTrue(all(p.startswith("/run/nvidia-rs-install.") for p in signed), signed)


if __name__ == "__main__":
    unittest.main()
