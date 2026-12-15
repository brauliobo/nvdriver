"""reload_stage1.sh replaces the installed modules that the published boot entries load: NV_RS_ALLOW_UNSIGNED=1 is
refused before anything is replaced when one of those entries enforces signatures on its command line."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"
REPLACEMENT_CORE = b"replacement-core"
REPLACEMENT_RETENTION = b"replacement-retention"

# Every step that would change the running stack or the installed files is recorded. The running kernel loads
# unsigned modules (lockdown none below, no Secure Boot, no sig_enforce parameter) and no signing key is there.
HOOKS = r'''
for cmd in rmmod sv systemctl depmod udevadm; do
    eval "$cmd() { echo \"$cmd \$*\" >> /work/ops; }"
done
install() { echo "install $*" >> /work/ops; command install "$@"; }
mokutil() { echo "SecureBoot disabled"; }
'''

# Executable kmod stubs placed on PATH so both bash (reload_stage1.sh) and sh (load_nvdriver_module.sh)
# use the same stubs instead of host kmod commands.
KMOD_STUBS = {
    "modprobe": r'''#!/bin/sh
case "${1:-}" in
    -c) exit 0 ;;
esac
echo "modprobe $*" >> /work/ops
''',
    "modinfo": r'''#!/bin/sh
case "$*" in
    *"-F version"*) echo 615.71.09 ;;
    *"-F depends"*) echo ;;
    *"-p "*) echo "uvm_sysfs_compat:Enable UVM sysfs compat (bool)" ;;
    *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
    *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
    *) exit 1 ;;
esac
''',
    "insmod": r'''#!/bin/sh
mod_dir="/lib/modules/$(uname -r)/updates/nvidia-rs"
if [ ! -e /work/published ] && [ -d "$mod_dir" ]; then
    cp -a "$mod_dir" /work/published
fi
echo "insmod $*" >> /work/ops
''',
}


def stage1(arguments):
    return ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
            f"\tlinux\t/vmlinuz root=UUID=root-uuid ro {arguments} nv_rs_desktop=stage1\n}}\n")


def reload_sandbox_works():
    if not sandbox_works():
        return False
    bwrap = shutil.which("bwrap")
    with tempfile.TemporaryDirectory() as tmp:
        probe = subprocess.run(
            [bwrap, "--unshare-all", "--uid", "0", "--gid", "0",
             "--die-with-parent", "--cap-drop", "ALL",
             "--ro-bind", "/usr", "/usr",
             "--symlink", "usr/bin", "/bin",
             "--symlink", "usr/lib", "/lib",
             "--symlink", "usr/lib64", "/lib64",
             "--bind", tmp, "/usr/lib/modules",
             "/usr/bin/true"],
            capture_output=True, timeout=15,
        )
        return probe.returncode == 0


@unittest.skipUnless(reload_sandbox_works(), "requires bubblewrap with /usr/lib/modules bind")
class ReloadSignaturePolicyTests(unittest.TestCase):
    def reload(self, published_arguments):
        """Runs the reload with NV_RS_ALLOW_UNSIGNED=1; /boot/grub/grub.cfg offers a Stage 1 entry with
        PUBLISHED_ARGUMENTS on its command line."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "tools").mkdir()
            for script in ("reload_stage1.sh", "desktop_release.sh", "dma_retention_module.sh",
                           "load_nvdriver_module.sh", "bind_dev_nodes.sh"):
                shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
            (work / "tools/sign_modules.sh").write_text("exit 0\n")
            bridge = work / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
            bridge.parent.mkdir(parents=True)
            bridge.touch()
            (work / "kernel-open/nvidia_rs.ko").write_bytes(REPLACEMENT_CORE)
            (work / "kernel-open/nvidia_rs_dma_retention.ko").write_bytes(REPLACEMENT_RETENTION)
            (work / "modules").mkdir()
            (work / "stock").mkdir()
            (work / "stock/nvidia-modeset.ko").write_text("modeset")
            (work / "stock/nvidia-drm.ko").write_text("drm")
            (work / "boot/grub").mkdir(parents=True)
            (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n" + stage1(published_arguments))
            (work / "lockdown").write_text("[none] integrity confidentiality\n")
            (work / "hooks.sh").write_text(HOOKS)
            stub_bin = work / "bin"
            stub_bin.mkdir()
            for name, body in KMOD_STUBS.items():
                stub = stub_bin / name
                stub.write_text(body)
                stub.chmod(0o755)
            result = subprocess.run(
                [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
                 "--die-with-parent", "--cap-drop", "ALL",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
                 "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                 "--tmpfs", "/usr/local/sbin",
                 "--dir", "/run/systemd/system",
                 "--bind", tmp, "/work", "--bind", str(work / "boot"), "/boot",
                 "--bind", str(work / "modules"), "/usr/lib/modules",
                 "--ro-bind", str(work / "lockdown"), "/sys/kernel/security/lockdown",
                 "--clearenv", "--setenv", "PATH", "/work/bin:/usr/bin:/bin",
                 "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
                 "--setenv", "NV_RS_ALLOW_UNSIGNED", "1",
                 "--setenv", "NV_RS_ALLOW_MISSING_FW", "1",
                 "--setenv", "BASH_ENV", "/work/hooks.sh",
                 "/bin/bash", "/work/tools/reload_stage1.sh"],
                capture_output=True, text=True, timeout=30,
            )
            ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
            published_dir = work / "published"
            published = (
                {
                    name: (published_dir / name).read_bytes()
                    for name in ("nvidia_rs.ko", "nvidia_rs_dma_retention.ko", "dma-retention-pair.sha256")
                    if (published_dir / name).is_file()
                }
                if published_dir.is_dir()
                else None
            )
            installed = sorted(
                str(path.relative_to(work / "modules"))
                for path in (work / "modules").rglob("*")
            )
            return result, ops, published, installed

    @staticmethod
    def expected_pair_checksum():
        core_sha = hashlib.sha256(REPLACEMENT_CORE).hexdigest()
        retention_sha = hashlib.sha256(REPLACEMENT_RETENTION).hexdigest()
        return f"{core_sha}  nvidia_rs.ko\n{retention_sha}  nvidia_rs_dma_retention.ko\n".encode()

    def test_unsigned_replacement_for_entries_that_load_unsigned_modules(self):
        # The reload publishes the replacement pair into the installed module directory, loads
        # retention then core via insmod, and stops at the bind step that the sandbox has no driver for.
        result, ops, published, _ = self.reload("quiet")
        output = result.stdout + result.stderr
        self.assertIsNotNone(published, output)
        self.assertEqual(published.get("nvidia_rs.ko"), REPLACEMENT_CORE, output)
        self.assertEqual(published.get("nvidia_rs_dma_retention.ko"), REPLACEMENT_RETENTION, output)
        self.assertEqual(published.get("dma-retention-pair.sha256"), self.expected_pair_checksum(), output)

        insmods = [op for op in ops if op.startswith("insmod ")]
        retention_idx = next(
            (i for i, op in enumerate(insmods) if "nvidia_rs_dma_retention.ko" in op),
            None,
        )
        core_idx = next(
            (i for i, op in enumerate(insmods) if "nvidia_rs.ko" in op),
            None,
        )
        self.assertIsNotNone(retention_idx, f"expected retention insmod in {insmods!r}\n{output}")
        self.assertIsNotNone(core_idx, f"expected core insmod in {insmods!r}\n{output}")
        self.assertLess(retention_idx, core_idx, f"expected retention before core in {insmods!r}\n{output}")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error: failed to bind 0000:01:00.0 to nvidia_rs", result.stderr, output)

    def test_unsigned_replacement_refused_for_an_enforcing_entry(self):
        # GRUB removes the quotes before the kernel reads the arguments.
        for arguments in ("quiet module.sig_enforce=1", "lockdown=integrity", "quiet 'module.sig_enforce=1'",
                          "module.sig_enforce='1'", 'lockdown="integrity"'):
            with self.subTest(arguments=arguments):
                result, ops, published, installed = self.reload(arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("enforces signatures", result.stderr)
                self.assertEqual(ops, [], ops)
                self.assertIsNone(published)
                self.assertEqual(installed, [], installed)

    def test_unsigned_replacement_refused_for_an_entry_grub_evaluates_at_boot(self):
        # A variable's value is GRUB's state when the entry boots: it may hold an enforcing argument.
        result, ops, published, installed = self.reload("quiet $extra_cmdline")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("depends on how GRUB evaluates", result.stderr)
        self.assertEqual(ops, [], ops)
        self.assertIsNone(published)
        self.assertEqual(installed, [], installed)


if __name__ == "__main__":
    unittest.main()
