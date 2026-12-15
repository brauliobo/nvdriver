"""Exercise desktop module cleanup against a private module tree."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopUninstallTests(unittest.TestCase):
    def test_only_installer_owned_modules_are_removed(self):
        for shared in (False, True):
            with self.subTest(shared=shared), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                modules = work / "modules/test-kernel/updates/nvidia-rs"
                modules.mkdir(parents=True)
                owned = [modules / (name + ".ko") for name in (
                    "nvidia_rs", "nvidia_rs_modeset", "nvidia_rs_drm", "nvidia_rs_peermem",
                    "nvidia_rs_modeset_bridge", "nvidia_rs_dma_retention",
                )]
                owned.extend(modules / name for name in (
                    "dma-retention-pair.sha256", "dma-retention-install.paired", "dma_retention_module.sh",
                ))
                launchers = work / "sbin"
                launchers.mkdir()
                owned.extend([
                    modules / "nvidia-rs-boot.sh",
                    launchers / "nvidia-rs-boot.sh",
                    launchers / "nvidia-rs-boot.sh.previous",
                ])
                for path in owned:
                    path.touch()
                other = modules / "nvidia_rs_uvm_bridge.ko"
                if shared:
                    other.write_bytes(b"separately built bridge")
                (work / "grub.cfg").write_text("menuentry Ubuntu {}\n")
                (work / "hooks.sh").write_text(
                    "uname() { echo test-kernel; }\nsystemctl() { :; }\ndepmod() { :; }\n"
                    "udevadm() { :; }\nupdate-grub() { :; }\n"
                )
                (work / "tools").mkdir()
                for script in ("uninstall_desktop_boot.sh", "desktop_release.sh", "dma_retention_module.sh"):
                    shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
                proc = subprocess.run(
                    ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                     "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                     "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                     "--dev", "/dev", "--tmpfs", "/etc", "--tmpfs", "/usr/local",
                     # systemd (tools/desktop_release.sh, nv_rs_init_system); /run also holds the lock
                     "--dir", "/run/systemd/system",
                     "--bind", str(launchers), "/usr/local/sbin", "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                     "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                     "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                     "/bin/bash", "/work/tools/uninstall_desktop_boot.sh"], capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertFalse(any(module.exists() for module in owned))
                if shared:
                    self.assertTrue(other.is_file())
                    self.assertEqual(other.read_bytes(), b"separately built bridge")
                else:
                    self.assertFalse(modules.exists())


    def test_a_failed_menu_regeneration_keeps_the_hook(self):
        # The published entries still blacklist the stock modules: their hook must stay until they are gone.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "modules/test-kernel/updates/nvidia-rs").mkdir(parents=True)
            (work / "modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko").touch()
            (work / "etc/grub.d").mkdir(parents=True)
            (work / "etc/grub.d/42_nvidia_rs").write_text("#!/bin/sh\n")
            (work / "sbin").mkdir()
            (work / "sbin/nvidia-rs-boot.sh").write_text("#!/bin/sh\n")
            (work / "grub.cfg").write_text("menuentry Ubuntu {}\nmenuentry 'nvidia_rs' { linux /v nv_rs_desktop=stage1 }\n")
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\nsystemctl() { :; }\ndepmod() { :; }\n"
                "udevadm() { :; }\nupdate-grub() { return 1; }\n"
            )
            (work / "tools").mkdir()
            for script in ("uninstall_desktop_boot.sh", "desktop_release.sh", "dma_retention_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            proc = subprocess.run(
                ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                 "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--bind", str(work / "etc"), "/etc",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--dir", "/run/systemd/system",
                 "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                 "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/uninstall_desktop_boot.sh"], capture_output=True, text=True, timeout=5,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("regenerating the GRUB menu failed", proc.stderr)
            self.assertTrue((work / "sbin/nvidia-rs-boot.sh").is_file())
            self.assertTrue((work / "modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko").is_file())

    def test_non_running_kernel_stage1_only_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            running = work / "modules/test-kernel/updates/nvidia-rs"
            running.mkdir(parents=True)
            (running / "nvidia-rs-boot.sh").touch()
            (running / "nvidia_rs.ko").touch()
            other = work / "modules/other-stage1/updates/nvidia-rs"
            other.mkdir(parents=True)
            for name in ("nvidia_rs.ko", "dma-retention-install.paired", "dma-retention-pair.sha256"):
                (other / name).write_text("stage1")
            (work / "sbin").mkdir()
            (work / "grub.cfg").write_text("menuentry Ubuntu {}\n")
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\nsystemctl() { :; }\ndepmod() { :; }\n"
                "udevadm() { :; }\nupdate-grub() { :; }\n"
            )
            (work / "tools").mkdir()
            for script in ("uninstall_desktop_boot.sh", "desktop_release.sh", "dma_retention_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            proc = subprocess.run(
                ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                 "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--tmpfs", "/etc", "--tmpfs", "/usr/local",
                 "--dir", "/run/systemd/system",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                 "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/uninstall_desktop_boot.sh"], capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(running.exists())
            for name in ("nvidia_rs.ko", "dma-retention-install.paired", "dma-retention-pair.sha256"):
                self.assertTrue((other / name).is_file(), f"expected {name} preserved for non-desktop kernel")

    def test_depmod_failure_continues_and_reports_recovery_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for kver in ("test-kernel", "other-fail", "other-ok"):
                d = work / f"modules/{kver}/updates/nvidia-rs"
                d.mkdir(parents=True)
                (d / "nvidia-rs-boot.sh").touch()
                (d / "nvidia_rs.ko").touch()
            (work / "sbin").mkdir()
            (work / "grub.cfg").write_text("menuentry Ubuntu {}\n")
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\nsystemctl() { :; }\n"
                "depmod() { [ \"$2\" != other-fail ]; }\n"
                "udevadm() { :; }\nupdate-grub() { :; }\n"
            )
            (work / "tools").mkdir()
            for script in ("uninstall_desktop_boot.sh", "desktop_release.sh", "dma_retention_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            proc = subprocess.run(
                ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                 "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--tmpfs", "/etc", "--tmpfs", "/usr/local",
                 "--dir", "/run/systemd/system",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                 "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/uninstall_desktop_boot.sh"], capture_output=True, text=True, timeout=5,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("depmod -a other-fail", proc.stderr)
            self.assertNotIn("Uninstalled nvidia_rs desktop boot integration cleanly.", proc.stdout)
            self.assertFalse((work / "modules/other-ok/updates/nvidia-rs").exists())
            self.assertFalse((work / "modules/test-kernel/updates/nvidia-rs").exists())

    def test_pending_activation_refuses_uninstall_and_preserves_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "modules/test-kernel/updates/nvidia-rs").mkdir(parents=True)
            (work / "modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko").touch()
            (work / "modules/test-kernel/updates/nvidia-rs/nvidia-rs-boot.sh").touch()
            (work / "etc/grub.d").mkdir(parents=True)
            (work / "etc/grub.d/42_nvidia_rs").write_text("#!/bin/sh\n")
            (work / "sbin").mkdir()
            (work / "sbin/nvidia-rs-boot.sh").write_text("#!/bin/sh\n")
            (work / "run/systemd/system").mkdir(parents=True)
            (work / "run/nvdriver-activation.pending").write_text("stage1 999999 dead-instance /work/rollback/running\n")
            (work / "grub.cfg").write_text("menuentry Ubuntu {}\n")
            (work / "hooks.sh").write_text(
                "uname() { echo test-kernel; }\nsystemctl() { :; }\ndepmod() { :; }\n"
                "udevadm() { :; }\nupdate-grub() { :; }\n"
            )
            (work / "tools").mkdir()
            for script in ("uninstall_desktop_boot.sh", "desktop_release.sh", "dma_retention_module.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            proc = subprocess.run(
                ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                 "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--bind", str(work / "etc"), "/etc",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--bind", str(work / "run"), "/run",
                 "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                 "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/uninstall_desktop_boot.sh"], capture_output=True, text=True, timeout=5,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("interrupted Stage 1 reload is pending", proc.stderr)
            self.assertTrue((work / "etc/grub.d/42_nvidia_rs").is_file())
            self.assertTrue((work / "sbin/nvidia-rs-boot.sh").is_file())
            self.assertTrue((work / "modules/test-kernel/updates/nvidia-rs/nvidia_rs.ko").is_file())


if __name__ == "__main__":
    unittest.main()
