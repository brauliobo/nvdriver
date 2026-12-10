#!/usr/bin/env python3
"""Offline tests for development scripts and the GV100 firmware extractor."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
STOCK_OBJ = Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary")


class TestDevLoopScripts(unittest.TestCase):
    def test_shell_syntax_valid(self):
        for rel in ("tools/dev_mode.sh", "tools/dev_health.sh", "tools/dev_reload.sh"):
            proc = subprocess.run(["sh", "-n", str(REPO / rel)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{rel} syntax error: {proc.stderr}")

    def test_dev_mode_and_health_reject_bad_args(self):
        for cmd in (
            ["sh", str(REPO / "tools/dev_mode.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_mode.sh"), "status", "extra"],
            ["sh", str(REPO / "tools/dev_health.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_health.sh"), "pre", "extra"],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for {cmd}, got {proc.returncode}")

    def test_dev_reload_rejects_malformed_and_missing_bdf(self):
        for bad_bdf in ("", "0000:01:00.0/../../x", "ZZZZ:01:00.0", "0000:ff:1f.7"):
            env = os.environ.copy()
            env["NV_RS_DEV_RELOAD_BDF"] = bad_bdf
            proc = subprocess.run(
                ["sh", str(REPO / "tools/dev_reload.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for BDF={bad_bdf!r}")

    def exercise_reload(self, settle_status=0, retention_build=None, previous_core=False, persistenced=False):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools"
            tools.mkdir()
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (root / "dev").mkdir()
            bdf = "0000:01:00.0"
            (root / "sys/bus/pci/devices" / bdf).mkdir(parents=True)
            binding = root / "sys/bus/pci/drivers/nvidia_rs" / bdf
            if retention_build in ("pins on unbind", "pinned"):
                binding.mkdir(parents=True)
            params = root / "sys/module/nvidia_rs/parameters"
            params.mkdir(parents=True)
            (params / "uvm_sysfs_compat").write_text("Y\n")
            (root / "driver.ko").touch()
            if previous_core or retention_build == "matching":
                prior = root / "old/nvidia_rs.ko"
                prior.parent.mkdir()
                shutil.copyfile(shutil.which("true"), prior)
                note = params.parent / "notes/.note.gnu.build-id"
                note.parent.mkdir()
                subprocess.run(["objcopy", "-j", note.name, "-O", "binary", prior, note], check=True)
                (params / "pci_target").write_text("*\n")
                for name, value in (("sriov_reveal_armed", "N"), ("sriov_bdfs", "0000:01:00.0"),
                                    ("sriov_vfs", "4"), ("sriov_unhide_msix", "N")):
                    parameter = params / name
                    parameter.write_text(value + "\n")
                    parameter.chmod(0o444)
            if persistenced:
                (root / "service-active").touch()
            retention_ko = root / "nvidia_rs_dma_retention.ko"
            if retention_build != "missing":
                shutil.copyfile(shutil.which("true"), retention_ko)
            if retention_build not in (None, "missing"):
                loaded = root / "sys/module/nvidia_rs_dma_retention"
                (loaded / "notes").mkdir(parents=True)
                note = loaded / "notes/.note.gnu.build-id"
                subprocess.run(["objcopy", "-j", note.name, "-O", "binary", retention_ko, note], check=True)
                if retention_build != "matching":
                    note.write_bytes(b"previous build ID")
                if retention_build == "unpinned":
                    (loaded / "refcnt").write_text("0\n")
                else:
                    (loaded / "holders/nvidia_rs").mkdir(parents=True)
                    (loaded / "refcnt").write_text("2\n" if retention_build == "pinned" else "1\n")
            for name in ("load_nvdriver_module.sh", "dma_retention_module.sh"):
                source = (REPO / "tools" / name).read_text()
                for directory in ("sys", "run"):
                    source = source.replace(f"/{directory}/", f"{root}/{directory}/")
                (tools / name).write_text(source)
            (root / "run").mkdir()
            (root / "run/nvdriver-dma-retention.lock").touch()
            (tools / "dev_health.sh").write_text('printf "health:%s\\n" "$1"\n')
            source = (REPO / "tools/dev_reload.sh").read_text()
            for name in ("sys", "proc", "dev"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            script = tools / "dev_reload.sh"
            script.write_text(source)
            commands = {
                "sudo": 'case "$1" in\n'
                '-n) shift; exec "$0" "$@" ;;\n'
                'rmmod|tee|systemctl) exec "$@" ;;\n'
                'sh) exec "$@" ;;\n'
                'insmod|bash) printf "%s\\n" "$*" ;;\n'
                'udevadm) exit "$TEST_SETTLE_STATUS" ;;\n'
                'esac\n',
                "insmod": 'if flock -n "$TEST_ROOT/run/nvdriver-dma-retention.lock" true; then exit 93; fi\n'
                          'printf "insmod %s\\n" "$*"\n'
                          'case "$1" in */nvidia_rs.ko)\n'
                          '  retention="$TEST_ROOT/sys/module/nvidia_rs_dma_retention"\n'
                          '  mkdir "$TEST_ROOT/sys/module/nvidia_rs" "$retention/holders/nvidia_rs"\n'
                          '  echo 2 > "$retention/refcnt";;\n'
                          'esac\n',
                "rmmod": 'if flock -n "$TEST_ROOT/run/nvdriver-dma-retention.lock" true; then exit 93; fi\n'
                         'printf "rmmod %s\\n" "$*"\n'
                         'module="$TEST_ROOT/sys/module/$1"\n'
                         'if [ -f "$module/refcnt" ]; then [ "$(cat "$module/refcnt")" = 0 ] || exit 1; fi\n'
                         'rm -r "$module"\n'
                         'if [ "$1" = nvidia_rs ]; then\n'
                         '  retention="$TEST_ROOT/sys/module/nvidia_rs_dma_retention"\n'
                         '  if [ -d "$retention/holders/nvidia_rs" ]; then\n'
                         '    rmdir "$retention/holders/nvidia_rs"\n'
                         '    echo "$(($(cat "$retention/refcnt") - 1))" > "$retention/refcnt"\n'
                         '  fi\n'
                         'fi\n',
                "tee": 'read -r bdf\n'
                       'case "$1" in */unbind) '
                       'rmdir "${1%/*}/$bdf"; echo 2 > "$TEST_ROOT/sys/module/nvidia_rs_dma_retention/refcnt";; esac\n',
                "modinfo": 'case "$1" in\n'
                           '-n) test -f "$TEST_ROOT/old/nvidia_rs.ko" && echo "$TEST_ROOT/old/nvidia_rs.ko";;\n'
                           '-p) printf "uvm_sysfs_compat:bool\n";;\n'
                           'esac\n',
                "mountpoint": '[ "$2" = "$TEST_ROOT/dev/nvidia-uvm" ]\n',
                "systemctl": 'case "$1" in\n'
                             'is-active) test -e "$TEST_ROOT/service-active";;\n'
                             'stop) printf "service:stop\n"; rm -f "$TEST_ROOT/service-active";;\n'
                             'start) printf "service:start\n"; touch "$TEST_ROOT/service-active";;\n'
                             'esac\n',
                "ls": "exit 0\n",
            }
            for name, body in commands.items():
                command = bin_dir / name
                command.write_text("#!/bin/sh\n" + body)
                command.chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.defpath}", TEST_ROOT=td,
                       NV_RS_DEV_RELOAD_BDF=bdf, TEST_SETTLE_STATUS=str(settle_status))
            proc = subprocess.run(
                ["sh", str(script), "driver.ko", "uvm_sysfs_compat=0"],
                env=env, capture_output=True, text=True, timeout=5,
            )
            if retention_build == "pins on unbind":
                self.assertEqual((root / "sys/module/nvidia_rs_dma_retention/refcnt").read_text(),
                                 f"{1 + previous_core}\n")
                self.assertTrue(params.parent.is_dir())
                self.assertEqual((root / "service-active").exists(), persistenced)
            elif retention_build == "pinned":
                self.assertTrue(params.parent.is_dir())
                self.assertTrue(binding.is_dir())
                self.assertTrue((root / "service-active").exists())
            return proc

    def test_dev_reload_keeps_builtin_uvm_discovery(self):
        for retention_build in (None, "matching"):
            with self.subTest(retention_build=retention_build):
                proc = self.exercise_reload(retention_build=retention_build)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                loads = [line for line in proc.stdout.splitlines() if line.startswith("insmod ")]
                self.assertEqual(loads[:-1], [] if retention_build else ["insmod ./nvidia_rs_dma_retention.ko"])
                self.assertEqual([arg for arg in loads[-1].split() if arg.startswith("uvm_sysfs_compat=")],
                                 ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"])
                self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                self.assertIn("health:post", proc.stdout)

    def test_dev_reload_refuses_pinned_retention_from_another_build(self):
        proc = self.exercise_reload(retention_build="pinned", persistenced=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("is deferred", proc.stderr)
        self.assertIn("nvidia_rs_dma_retention is pinned", proc.stderr)
        self.assertNotIn("bash tools/bind_dev_nodes.sh --unbind", proc.stdout)
        self.assertNotIn("rmmod nvidia_rs\n", proc.stdout)
        self.assertNotIn("rmmod nvidia_rs_dma_retention", proc.stdout)
        self.assertNotIn("insmod ./nvidia_rs_dma_retention.ko", proc.stdout)
        self.assertNotIn("insmod driver.ko", proc.stdout)

    def test_dev_reload_refuses_a_missing_retention_file_before_unbind(self):
        proc = self.exercise_reload(retention_build="missing")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot read staged", proc.stderr)
        self.assertNotIn("--unbind", proc.stdout)
        self.assertNotIn("rmmod ", proc.stdout)

    def test_dev_reload_replaces_unpinned_retention_from_another_build(self):
        proc = self.exercise_reload(retention_build="unpinned")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        commands = [line for line in proc.stdout.splitlines() if line.startswith(("rmmod ", "insmod "))]
        self.assertEqual(commands[:3], [
            "rmmod nvidia_rs", "rmmod nvidia_rs_dma_retention", "insmod ./nvidia_rs_dma_retention.ko",
        ])
        self.assertEqual(commands[3].split()[:2], ["insmod", "driver.ko"])

    def test_dev_reload_unbind_pins_retention_after_preflight(self):
        for previous_core, persistenced in ((True, True), (True, False), (False, True)):
            with self.subTest(previous_core=previous_core, persistenced=persistenced):
                proc = self.exercise_reload(retention_build="pins on unbind", previous_core=previous_core,
                                            persistenced=persistenced)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertEqual("rmmod nvidia_rs\n" in proc.stdout, previous_core)
                self.assertNotIn("rmmod nvidia_rs_dma_retention", proc.stdout)
                self.assertNotIn("insmod ./nvidia_rs_dma_retention.ko", proc.stdout)
                self.assertNotIn("insmod driver.ko", proc.stdout)
                self.assertEqual("service:start" in proc.stdout, previous_core and persistenced)
                if previous_core:
                    core, = (line for line in proc.stdout.splitlines() if line.startswith("insmod "))
                    self.assertTrue(core.split()[1].endswith("/nvidia_rs.ko"))
                    self.assertIn("pci_target=0000:01:00.0", core)
                    self.assertNotIn("pci_target=*", core)
                    self.assertFalse(any(arg.startswith("sriov_reveal_armed=") for arg in core.split()))
                    self.assertIn("sriov_bdfs=0000:01:00.0", core.split())
                    self.assertIn("sriov_vfs=4", core.split())
                    self.assertIn("sriov_unhide_msix=N", core.split())
                    self.assertIn("previous nvidia_rs core restored", proc.stderr)
                    self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                else:
                    self.assertIn("does not expose the loaded nvidia_rs build ID", proc.stderr)
                    self.assertNotIn("service:stop", proc.stdout)

    def test_dev_reload_reports_settle_failure_after_alias_restore(self):
        for status in (1, 124):
            with self.subTest(status=status):
                proc = self.exercise_reload(settle_status=status)
                self.assertEqual(proc.returncode, 3)
                self.assertIn("udev settle failed", proc.stderr)
                self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                self.assertNotIn("health:post", proc.stdout)

    def test_capture_run_library_path_survives_sudo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools/ioctl_capture"
            tools.mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                shutil.copyfile(REPO / "tools/ioctl_capture" / name, tools / name)
            fake_sudo = root / "fake-sudo"
            # Model sudo's environment filtering without gaining privileges.
            fake_sudo.write_text('#!/bin/sh\nunset LD_LIBRARY_PATH\nexec "$@"\n')
            fake_sudo.chmod(0o755)
            env = dict(os.environ, CAPTURE_SUDO=str(fake_sudo),
                       CAPTURE_TIMEOUT="10", LD_LIBRARY_PATH="/inherited")
            env.pop("LD_PRELOAD", None)
            env.pop("NV_CAPTURE_ALLOW_WORKLOAD_FAIL", None)
            explicit = str(root / "versioned libs") + ":/another"
            for value, sudo, expected, status in (
                (None, True, "", 0),
                ("", True, "", 0),
                (explicit, True, explicit, 0),
                (explicit, False, explicit, 0),
                (explicit, True, explicit, 7),
                (None, False, "/inherited", 0),
            ):
                with self.subTest(value=value, sudo=sudo, status=status):
                    run_env = env.copy()
                    run_env.pop("NV_CAPTURE_LIBRARY_PATH", None)
                    if value is not None:
                        run_env["NV_CAPTURE_LIBRARY_PATH"] = value
                    if not sudo:
                        run_env.pop("CAPTURE_SUDO")
                    proc = subprocess.run(
                        ["sh", str(tools / "capture_stock.sh"), "run", "library-path", "--",
                         "sh", "-c", 'printf "%s\\n%s\\n" "${LD_LIBRARY_PATH:-}" "$1"; exit "$2"',
                         "_", "argument with spaces", str(status)],
                        env=run_env, capture_output=True, text=True, timeout=20,
                    )
                    self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
                    self.assertEqual((root / "captures/library-path.stdout").read_text(),
                                     expected + "\nargument with spaces\n")

    def test_capture_run_library_path_preserves_equals_in_executable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools/ioctl_capture"
            tools.mkdir(parents=True)
            for name in ("capture_stock.sh", "nv_ioctl_capture.c"):
                shutil.copyfile(REPO / "tools/ioctl_capture" / name, tools / name)
            fake_sudo = root / "fake-sudo"
            fake_sudo.write_text('#!/bin/sh\nunset LD_LIBRARY_PATH\nexec "$@"\n')
            fake_sudo.chmod(0o755)
            workload = root / "work=load"
            workload.write_text('#!/bin/sh\nprintf "%s\\n" "$LD_LIBRARY_PATH"\nprintf "<%s>\\n" "$@"\n')
            workload.chmod(0o755)
            explicit = str(root / "versioned libs")
            env = {"PATH": os.environ["PATH"], "LC_ALL": "C",
                   "CAPTURE_SUDO": str(fake_sudo), "CAPTURE_TIMEOUT": "10",
                   "NV_CAPTURE_LIBRARY_PATH": explicit}
            for args in ([], ["key=value", "argument with spaces"]):
                with self.subTest(args=args):
                    proc = subprocess.run(
                        ["sh", str(tools / "capture_stock.sh"), "run", "equals", "--",
                         str(workload), *args], env=env, capture_output=True, text=True,
                        timeout=20,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    expected = explicit + "\n" + ("".join(f"<{arg}>\n" for arg in args) or "<>\n")
                    self.assertEqual((root / "captures/equals.stdout").read_text(), expected)

    def test_capture_restore_finalizes_live_core_without_hiding_reload_failure(self):
        for reload_rc, state, trigger_rc, health_rc in (
            (0, "live", 0, 0), (3, "live", 0, 0), (3, "live", 9, 0),
            (0, "live", 9, 0), (2, None, 0, 0), (1, "live", 0, 0),
            (7, "live", 0, 0), (3, None, 0, 0), (3, "coming", 0, 0), (3, "going", 0, 0),
            (3, "live", 0, 1),
        ):
            with self.subTest(reload=reload_rc, state=state, trigger=trigger_rc, health=health_rc):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "tools/ioctl_capture").mkdir(parents=True)
                    (root / "bin").mkdir()
                    (root / "dev").mkdir()
                    if state is not None:
                        module = root / "sys/module/nvidia_rs"
                        module.mkdir(parents=True)
                        (module / "initstate").write_text(state + "\n")
                    source = (REPO / "tools/ioctl_capture/capture_stock.sh").read_text()
                    for name in ("sys", "proc", "dev"):
                        source = source.replace(f"/{name}/", f"{root}/{name}/")
                    script = root / "tools/ioctl_capture/capture_stock.sh"
                    script.write_text(source)
                    (root / "tools/dev_reload.sh").write_text(f"exit {reload_rc}\n")
                    (root / "tools/dev_health.sh").write_text(
                        f'printf "health:%s\\n" "$1"\nexit {health_rc}\n')
                    for name, body in {
                        "sync": "exit 0\n",
                        "sudo": 'case "$1" in\n'
                        'udevadm) printf "misc-replay\\n"; exit "$TRIGGER_STATUS" ;;\n'
                        'sh|rm) exit 0 ;;\n'
                        '*) exit 97 ;;\nesac\n',
                    }.items():
                        path = root / "bin" / name
                        path.write_text("#!/bin/sh\n" + body)
                        path.chmod(0o755)
                    env = dict(os.environ, PATH=f"{root / 'bin'}:{os.defpath}",
                               NV_RS_CAPTURE_BDF="0000:01:00.0",
                               TRIGGER_STATUS=str(trigger_rc))
                    proc = subprocess.run(["sh", str(script), "restore"], env=env,
                                          capture_output=True, text=True, timeout=5)
                    self.assertEqual(proc.returncode, reload_rc or trigger_rc, proc.stderr)
                    self.assertEqual("misc-replay" in proc.stdout,
                                     reload_rc == 0 or (reload_rc == 3 and state == "live" and health_rc == 0))
                    self.assertEqual("health:pre" in proc.stdout, reload_rc == 3 and state == "live")
                    self.assertNotIn("health:post", proc.stdout)


class TestBindDevNodesArguments(unittest.TestCase):
    def run_script(self, args, uvm_entry=None, node_names=(), unbind_success=False):
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys", "proc", "bin"):
                (root / name).mkdir()
            modules = root / "sys/module"
            (modules / "nvidia_rs").mkdir(parents=True)
            if uvm_entry == "stock":
                (modules / "nvidia_uvm").mkdir()
            elif uvm_entry:
                (modules / uvm_entry).mkdir(exist_ok=True)
                (modules / "nvidia_uvm").symlink_to(uvm_entry)
            # Redirect fixed device paths and trap commands so regressions cannot
            # touch host devices. The stub makes an accidental --unbind observable.
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            for name in ("nvidiactl", *node_names):
                (root / "dev" / name).touch()
            log = root / "commands.log"
            for name in ("mountpoint", "mount", "umount", "mknod", "rm", "rmdir",
                         "mkdir", "touch", "stat", "grep", "awk", "cat"):
                command = root / "bin" / name
                status = {"mountpoint": 1, "rm": 0}.get(name, 97) if unbind_success else 97
                command.write_text(
                    '#!/bin/sh\n'
                    'printf "%s\\n" "${0##*/} $*" >> "$NODE_COMMAND_LOG"\n'
                    f'exit {status}\n'
                )
                command.chmod(0o755)
            env = os.environ.copy()
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            proc = subprocess.run(
                [bash, str(script), *args],
                env=env, capture_output=True, text=True, timeout=5,
            )
            return proc, log.read_text() if log.exists() else ""

    def test_unbind_ignores_noncanonical_gpu_names(self):
        valid = ("nvidia0", "nvidia12", "nvidia-uvm", "nvidia-modeset")
        foreign = ("nvidia0-backup", "nvidia1old", "nvidia01", "nvidia00", "nvidia12.bak")
        proc, calls = self.run_script(["--unbind"], node_names=valid + foreign,
                                      unbind_success=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        removals = [Path(line.split()[-1]).name for line in calls.splitlines()
                    if line.startswith("rm ")]
        self.assertCountEqual(removals, ("nvidiactl", *valid))
        for name in foreign:
            self.assertNotIn(f"/{name}", calls)

    def test_rejects_invalid_arguments_before_device_operations(self):
        for args in (
            ["--bind", "extra"], ["--unbind", "--help"], ["--unbind", "extra"],
            ["--help", "extra"], ["-h", "extra"], ["--bogus"], [""],
        ):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("Usage:", proc.stderr)
                self.assertEqual(calls, "")

    def test_help_exits_before_device_checks(self):
        for args in (["--help"], ["-h"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Usage:", proc.stdout)
                self.assertEqual(proc.stderr, "")
                self.assertEqual(calls, "")

    def test_default_mode_remains_bind(self):
        for args in ([], ["--bind"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia-rs-rmapi-ctl not found", proc.stderr)
                self.assertEqual(calls, "")

    def test_builtin_uvm_sysfs_alias_allows_binding(self):
        proc, calls = self.run_script(["--bind"], uvm_entry="nvidia_rs")
        self.assertIn("nvidia-rs-rmapi-ctl not found", proc.stderr)
        self.assertEqual(calls, "")

    def test_stock_or_foreign_uvm_entry_blocks_binding(self):
        for entry in ("stock", "other_module"):
            with self.subTest(entry=entry):
                proc, calls = self.run_script(["--bind"], uvm_entry=entry)
                self.assertIn("stock NVIDIA kernel module", proc.stderr)
                self.assertEqual(calls, "")


class TestExtractGv100Firmware(unittest.TestCase):
    def test_atomic_write_sets_readable_mode_and_preserves_existing_metadata(self):
        spec = importlib.util.spec_from_file_location(
            "extract_gv100_firmware", REPO / "tools/extract_gv100_firmware.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            mod._atomic_write_bytes(p, b"first\n")
            self.assertEqual(p.read_bytes(), b"first\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)

            p.chmod(0o640)
            st_before = p.stat()
            with mock.patch.object(mod.os, "chown", wraps=mod.os.chown) as chown_mock:
                mod._atomic_write_bytes(p, b"second\n")
            self.assertEqual(p.read_bytes(), b"second\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o640)
            chown_mock.assert_called_once()
            self.assertEqual(chown_mock.call_args.args[1:], (st_before.st_uid, st_before.st_gid))

    def test_missing_rm_object_gives_clean_error(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
             "--rm-object", "/nonexistent/nv-kernel.o_binary"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("kernel object not found", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_legacy_family_check_mode_does_not_write_and_detects_staleness(self):
        if not STOCK_OBJ.is_file():
            self.skipTest("580.178.04 nv-kernel.o_binary not present on host")
        with tempfile.TemporaryDirectory() as td:
            out_gv = Path(td) / "gv100.fw"
            out_gm = Path(td) / "gm20x.fw"
            manifest = Path(td) / "gv100.json"

            # --check on missing gm20x.fw must fail and NOT create gm20x.fw
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_gm.exists(), "--check must never write gm20x.fw")

            # Extract gm20x.fw, then --check must pass
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_gm.is_file())

            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Corrupt one byte -> --check must fail
            data = bytearray(out_gm.read_bytes())
            data[-1] ^= 0xff
            out_gm.write_bytes(bytes(data))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
