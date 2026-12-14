"""Exercise DKMS activation with private module trees and no kernel loads."""
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import test_install_pre_gsp_firmware as installer
from test_uninstall_unbind_order import sandbox_works

PAIR = ("nvidia_rs", "nvidia_rs_dma_retention")
HELPERS = ("load_nvdriver_module.sh", "dma_retention_module.sh")


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class DkmsActivation(unittest.TestCase):
    def test_kernel_upgrade_and_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            scratch = work / "tmp"
            scratch.mkdir()
            install_tree = work / "modules"
            install_tree.mkdir()
            fake_sys = work / "sys"
            fake_sys.mkdir()
            bin_dir = work / "bin"
            bin_dir.mkdir()
            insmod = bin_dir / "insmod"
            insmod.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n')
            insmod.chmod(0o755)
            rmmod = bin_dir / "rmmod"
            rmmod.write_text('#!/bin/sh\nprintf "rmmod %s\\n" "$*"\n')
            rmmod.chmod(0o755)
            modinfo = shutil.which("modinfo")
            if modinfo is None:
                self.skipTest("requires installed modinfo")
            sandbox_base = [
                shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--bind", tmp, "/work", "--ro-bind", str(fake_sys), "/sys", "--tmpfs", "/tmp", "--tmpfs", "/run",
                "--ro-bind", modinfo, "/work/bin/modinfo",
                "--clearenv", "--setenv", "PATH", "/work/bin:/usr/bin:/bin:/usr/sbin:/sbin",
                "--setenv", "TMPDIR", "/work/tmp",
            ]

            for kernel, directory, compress in (
                ("previous-kernel", "updates/nvdriver", False),
                ("next-kernel", "updates/dkms", True),
            ):
                installed = install_tree / kernel / directory
                installed.mkdir(parents=True)
                stage = install_tree / kernel / "updates/nvdriver"
                with installer.whitespace_free_path(install_tree) as clean_tree:
                    result = installer.run_dkms_hook(clean_tree, kernel, f"/{directory}", "PRE_INSTALL")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((stage / "dma-retention-install.paired").is_file())
                self.assertFalse((stage / HELPERS[0]).exists())
                if stage != installed:
                    for module in PAIR:
                        (stage / f"{module}.ko").write_bytes(b"previous manual install")
                record = installed / "dma-retention-pair.sha256"
                for version in ("original", "replacement"):
                    with self.subTest(kernel=kernel, version=version):
                        files, note = [], None
                        for module in PAIR:
                            fixture, note = installer.InstallPreGspFirmware.module_with_build_id(
                                work, f"{module}-{version}",
                            )
                            filename = module + (".ko.gz" if compress else ".ko")
                            file = installed / filename
                            content = fixture.read_bytes()
                            file.write_bytes(gzip.compress(content) if compress else content)
                            files.append(file)
                        if version == "original":
                            previous_retention, previous_id = content, note
                        with installer.whitespace_free_path(install_tree) as clean_tree:
                            result = installer.run_dkms_hook(clean_tree, kernel, f"/{directory}", "POST_INSTALL")
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertEqual(record.read_text().splitlines(), [
                            f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}" for file in files
                        ])
                        for helper in HELPERS:
                            self.assertEqual(
                                (installed / helper).read_bytes(), (installer.ROOT / "tools" / helper).read_bytes(),
                            )
                        entry = "/work/" + str((stage / HELPERS[0]).relative_to(work))
                        expected_loads = [file.name for file in reversed(files)]
                        if version == "replacement":
                            retention = fake_sys / "module" / PAIR[1] / "notes"
                            retention.mkdir(parents=True)
                            (retention / installer.BUILD_ID).write_bytes(note)
                            expected_loads.pop(0)
                        boot = subprocess.run(
                            [*sandbox_base, "/bin/sh", entry, "--staged", "runtime_engines=1"],
                            capture_output=True, text=True, timeout=15,
                        )
                        self.assertEqual(boot.returncode, 0, boot.stdout + boot.stderr)
                        self.assertEqual(list(scratch.iterdir()), [])
                        lines = boot.stdout.splitlines()
                        pair_dir = Path(lines[0].split()[0]).parent
                        self.assertEqual(pair_dir.parent, Path("/work/tmp"))
                        expected_loads[-1] += " runtime_engines=1"
                        self.assertEqual(lines, [f"{pair_dir}/{load}" for load in expected_loads])
                        if version == "replacement":
                            old_id = previous_id
                            (retention / installer.BUILD_ID).write_bytes(old_id)
                            (retention.parent / "refcnt").write_text("0\n")
                            for mode in ("--staged", "--retention"):
                                refused = subprocess.run(
                                    [*sandbox_base, "/bin/sh", entry, mode],
                                    capture_output=True, text=True, timeout=15,
                                )
                                self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
                                self.assertEqual(refused.stdout, "")
                                self.assertEqual((retention / installer.BUILD_ID).read_bytes(), old_id)
                            snapshot = work / "snapshot"
                            snapshot.mkdir(exist_ok=True)
                            (snapshot / "retention-build-id").write_bytes(old_id)
                            (snapshot / "nvidia_rs_dma_retention.ko").write_bytes(previous_retention)
                            replacement = snapshot / "replacement"
                            replacement.mkdir(exist_ok=True)
                            (replacement / "nvidia_rs_dma_retention.ko").write_bytes(content)
                            (replacement / "retention-policy").write_text("\n")
                            transaction = subprocess.run(
                                [*sandbox_base, "/bin/sh", entry, "--retention", "--rollback-snapshot", "/work/snapshot"],
                                capture_output=True, text=True, timeout=15,
                            )
                            self.assertEqual(transaction.returncode, 0, transaction.stdout + transaction.stderr)
                            calls = transaction.stdout.splitlines()
                            self.assertEqual(calls[0], "rmmod nvidia_rs_dma_retention")
                            self.assertEqual(calls[1], "/work/snapshot/replacement/nvidia_rs_dma_retention.ko")
                            self.assertFalse(list(scratch.iterdir()))
                            shutil.rmtree(fake_sys / "module")
