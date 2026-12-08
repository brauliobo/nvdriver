"""Exercise desktop GRUB entry generation without touching the host."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]

DESKTOP_MODULES = (
    "nvidia_rs.ko", "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko", "nvidia_rs_peermem.ko",
    "modeset_bridge/nvidia_rs_modeset_bridge.ko",
)

HOOKS = r'''
install() { :; }
depmod() { :; }
udevadm() { :; }
systemctl() { :; }
update-grub() { :; }
grub-set-default() { :; }
findmnt() {
    case "$*" in
        '-no UUID /') echo root-uuid ;;
        '-no UUID --target /boot') echo boot-uuid ;;
        '-no TARGET --target /boot') echo /boot ;;
        *) return 98 ;;
    esac
}
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DesktopBootGrubTests(unittest.TestCase):
    def install(self, defaults):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for directory in (
                "tools", "etc/default/grub.d", "etc/grub.d", "etc/udev/rules.d",
                "etc/systemd/system", "sbin", "boot/grub",
            ):
                (work / directory).mkdir(parents=True)
            for relative in DESKTOP_MODULES:
                module = work / "kernel-open" / relative
                module.parent.mkdir(parents=True, exist_ok=True)
                module.touch()
            shutil.copyfile(ROOT / "tools/install_desktop_boot.sh",
                            work / "tools/install_desktop_boot.sh")
            (work / "tools/sign_modules.sh").write_text("exit 0\n")
            (work / "etc/default/grub").write_text(defaults)
            (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n")
            (work / "hooks.sh").write_text(HOOKS)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                 "--bind", tmp, "/work", "--bind", str(work / "etc"), "/etc",
                 "--bind", str(work / "sbin"), "/usr/local/sbin",
                 "--ro-bind", str(work / "boot"), "/boot",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/install_desktop_boot.sh"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            entries = (work / "etc/grub.d/42_nvidia_rs").read_text()
            linux_lines = [line for line in entries.splitlines() if line.startswith("\tlinux\t")]
            self.assertEqual(len(linux_lines), 2, entries)
            return linux_lines

    def test_optional_kernel_command_lines(self):
        for defaults, expected in (
            ('GRUB_TIMEOUT=5\n', []),
            ('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"\n', ["quiet", "splash"]),
            ('GRUB_CMDLINE_LINUX="iommu=pt"\n', ["iommu=pt"]),
            ('GRUB_CMDLINE_LINUX_DEFAULT="quiet"\nGRUB_CMDLINE_LINUX="iommu=pt"\n',
             ["quiet", "iommu=pt"]),
        ):
            with self.subTest(defaults=defaults):
                for stage, line in enumerate(self.install(defaults), 1):
                    args = line.split()
                    self.assertEqual(args[4:-2], expected)
                    self.assertEqual(args[-1], f"nv_rs_desktop=stage{stage}")


if __name__ == "__main__":
    unittest.main()
