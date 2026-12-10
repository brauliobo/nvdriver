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
                shutil.copyfile(ROOT / "tools/uninstall_desktop_boot.sh", work / "uninstall.sh")
                proc = subprocess.run(
                    ["bwrap", "--unshare-all", "--uid", "0", "--gid", "0", "--die-with-parent",
                     "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                     "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                     "--dev", "/dev", "--tmpfs", "/etc", "--tmpfs", "/usr/local",
                     "--bind", str(launchers), "/usr/local/sbin", "--bind", tmp, "/work", "--bind", str(work / "modules"), "/usr/lib/modules",
                     "--ro-bind", str(work / "grub.cfg"), "/boot/grub/grub.cfg", "--clearenv",
                     "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                     "/bin/bash", "/work/uninstall.sh"], capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertFalse(any(module.exists() for module in owned))
                if shared:
                    self.assertTrue(other.is_file())
                    self.assertEqual(other.read_bytes(), b"separately built bridge")
                else:
                    self.assertFalse(modules.exists())


if __name__ == "__main__":
    unittest.main()
