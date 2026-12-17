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


def write_module_with_build_id(module):
    obj = module.with_suffix(".o")
    subprocess.run(["as", "-o", obj], input=f'.section .rodata\n.asciz "{module.name}"\n', text=True, check=True)
    subprocess.run(["ld", "-r", "--build-id", obj, "-o", module], check=True)


def read_module_build_id(module, note):
    subprocess.run(["objcopy", "-j", note.name, "-O", "binary", module, note], check=True)
    if not note.stat().st_size:
        raise ValueError(f"empty build ID in {module}")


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

    def test_activation_library_recovers_each_disk_publication_boundary(self):
        for phase in ("before swap", "after swap", "after depmod", "after configuration", "committed"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                for name in ("run", "sys/module", "live", "staged", "rollback/configuration"):
                    (root / name).mkdir(parents=True)
                helper = root / "activation.sh"
                source = (REPO / "tools/dma_retention_module.sh").read_text()
                helper.write_text(source.replace("/sys/", f"{root}/sys/").replace("/run/", f"{root}/run/"))
                (root / "live/old").touch()
                (root / "staged/new").touch()
                (root / "policy").write_text("old policy\n")
                setup = """
set -eu
. ./activation.sh
activation_configure_journal "$PWD/rollback"
activation_kernel_release=fixture
INSTALL_DIR="$PWD/live"
stage_dir="$PWD/staged"
journal_kind=disk
depmod() { printf "%s\\n" "$*" >> depmod.log; }
"""
                seed = setup + """
activation_begin_journal
[ "$1" != 'before swap' ] || kill -KILL "$$"
exchange_module_directories "$stage_dir" "$INSTALL_DIR"
[ "$1" != 'after swap' ] || kill -KILL "$$"
activation_refresh_dependencies
[ "$1" != 'after depmod' ] || kill -KILL "$$"
printf 'new policy\\n' | activation_write_configuration "$PWD/policy"
[ "$1" != 'after configuration' ] || kill -KILL "$$"
activation_commit
"""
                killed = subprocess.run(["sh", "-c", seed, "sh", phase], cwd=root, capture_output=True,
                                        text=True, timeout=15)
                self.assertEqual(killed.returncode, 0 if phase == "committed" else -9, killed.stderr)
                recover = setup + """
[ -e "$activation_pending" ] || exit 0
activation_read_journal
unexpected_live_operation() { echo 'unexpected live operation' >&2; return 1; }
activation_recover unexpected_live_operation unexpected_live_operation unexpected_live_operation
activation_commit
"""
                recovered = subprocess.run(["sh", "-c", recover], cwd=root, capture_output=True, text=True, timeout=15)
                self.assertEqual(recovered.returncode, 0, recovered.stderr)
                self.assertEqual((root / "live/new").exists(), phase == "committed")
                self.assertEqual((root / "live/old").exists(), phase != "committed")
                self.assertEqual((root / "policy").read_text(),
                                 "new policy\n" if phase == "committed" else "old policy\n")
                self.assertFalse((root / "run/nvdriver-activation.pending").exists())

    def test_activation_library_snapshots_the_bound_pci_function(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdf = "0000:01:00.0"
            original = root / "original"
            original.mkdir()
            replacement = root / "sys/bus/pci/devices" / bdf
            replacement.mkdir(parents=True)
            binding = root / "sys/bus/pci/drivers/nvidia_rs" / bdf
            binding.parent.mkdir(parents=True)
            binding.symlink_to(original)
            helper = root / "activation.sh"
            helper.write_text((REPO / "tools/dma_retention_module.sh").read_text()
                              .replace("/sys/", f"{root}/sys/"))
            command = ["/bin/sh", "-ec", ". ./activation.sh; activation_snapshot_bindings"]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = original.stat()
            self.assertEqual(result.stdout, f"{bdf} {saved.st_dev}:{saved.st_ino}\n")
            original.rmdir()
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_activation_library_loads_the_policy_validated_with_the_recorded_image(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            (workspace / "source.ko").write_text("original retention image\n")
            helper = REPO / "tools/dma_retention_module.sh"
            command = r'''
set -eu
. "$1"
configured_retention_policy() { printf '%s\n' "$live_policy"; }
prepare_dma_retention_with_policy() {
    printf '%s %s\n' "$1" "${3:-unset}"
    cat "$2"
}
live_policy=retained_dma_flr=
activation_preflight_retention "$PWD/record" "$PWD/source.ko"
printf 'rebuilt retention image\n' > source.ko
live_policy=retained_dma_flr=0000:01:00.0
activation_load_recorded_retention "$PWD/record"
'''
            proc = subprocess.run(["sh", "-c", command, "sh", str(helper)], cwd=workspace,
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.splitlines(), [
                "preflight retained_dma_flr=", "original retention image",
                "load retained_dma_flr=", "original retention image",
            ])

    def test_activation_library_stops_rollback_at_the_first_failed_phase(self):
        stages = ("files", "configuration", "verify", "teardown", "revalidate", "pair", "devices")
        for failure in ("foreign", *stages, "none"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                core = root / "sys/module/nvidia_rs/parameters"
                core.mkdir(parents=True)
                activation_id = "unrelated" if failure == "foreign" else "recorded"
                (core / "activation_id").write_text(activation_id + "\n")
                helper = root / "activation.sh"
                helper.write_text((REPO / "tools/dma_retention_module.sh").read_text()
                                  .replace("/sys/", f"{root}/sys/"))
                command = """
set -eu
. ./activation.sh
mkdir rollback
activation_configure_journal "$PWD/rollback"
journal_kind=activation
activation_id=recorded
legacy_restore_pending="$PWD/no-legacy-restore"
activation_previous_core_is_loaded() { return 1; }
phase() { echo "$1"; [ "$1" != "$failure" ]; }
verified=0
verify() {
    if [ "$verified" = 0 ]; then
        verified=1
        phase verify
    else
        phase revalidate
    fi
}
teardown() { phase teardown; }
activation_restore_files() { phase files; }
activation_restore_configuration() { phase configuration; }
activation_restore_snapshot() { phase pair; }
devices() { phase devices; }
failure=$1
activation_recover verify teardown devices
"""
                proc = subprocess.run(["sh", "-c", command, "sh", failure], cwd=root, capture_output=True,
                                      text=True, timeout=15)
                self.assertEqual(proc.returncode, int(failure != "none"), proc.stderr)
                count = len(stages) if failure == "none" else 3 if failure == "foreign" else stages.index(failure) + 1
                self.assertEqual(proc.stdout.splitlines(), list(stages[:count]))

    def test_activation_reloads_systemd_before_recovery_can_finish(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            configuration = root / "etc/systemd/system/service.d"
            configuration.mkdir(parents=True)
            unit = configuration / "override.conf"
            unit.write_text("original\n")
            helper = root / "activation.sh"
            helper.write_text((REPO / "tools/dma_retention_module.sh").read_text()
                              .replace("/etc/systemd/system/", f"{root}/etc/systemd/system/"))
            command = r'''
set -eu
. ./activation.sh
activation_configure_journal "$PWD/rollback"
journal_kind=disk
stage_dir=-
activation_pending="$PWD/pending"
touch "$activation_pending"
unit=$1
systemctl() {
    [ "$1" = daemon-reload ] && [ "$(cat "$unit")" = original ] || return 9
    [ -f manager-ready ]
}
printf 'replacement\n' | activation_write_configuration "$unit"
! activation_recover true true true
test -f "$activation_pending"
touch manager-ready
activation_recover true true true
activation_commit
test ! -e "$activation_pending"
'''
            proc = subprocess.run(["sh", "-c", command, "sh", str(unit)], cwd=root,
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(unit.read_text(), "original\n")

    def test_stage1_reverses_publication_if_the_owned_core_cannot_be_torn_down(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            core = root / "sys/module/nvidia_rs/parameters"
            core.mkdir(parents=True)
            (core / "activation_id").write_text("recorded\n")
            helper = root / "activation.sh"
            helper.write_text((REPO / "tools/dma_retention_module.sh").read_text()
                              .replace("/sys/", f"{root}/sys/"))
            command = """
set -eu
. ./activation.sh
mkdir rollback
activation_configure_journal "$PWD/rollback" stage1
journal_kind=activation
activation_id=recorded
activation_previous_core_is_loaded() { return 1; }
teardown() { echo teardown; return 73; }
activation_restore_files() { echo files; }
activation_restore_configuration() { echo configuration; }
activation_restore_snapshot() { echo pair; }
activation_recover true teardown true
"""
            proc = subprocess.run(["sh", "-c", command], cwd=root, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 73, proc.stderr)
            self.assertEqual(proc.stdout.splitlines(), ["files", "configuration", "teardown"])

    def test_activation_library_refuses_a_kmod_plan_that_inserts_a_different_image(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("nvidia_rs.ko", "nvidia_rs_dma_retention.ko", "other/nvidia_rs.ko"):
                image = root / name
                image.parent.mkdir(parents=True, exist_ok=True)
                image.touch()
            helper = REPO / "tools/dma_retention_module.sh"
            command = r'''
set -eu
. "$1"
modinfo() { printf '%s/%s.ko\n' "$PWD" "$2"; }
modprobe() { printf 'insmod %s/other/nvidia_rs.ko\n' "$PWD"; }
activation_verify_kmod_selection "$PWD"
'''
            proc = subprocess.run(["sh", "-c", command, "sh", str(helper)], cwd=root,
                                  capture_output=True, text=True, timeout=15)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("kmod plans to insert", proc.stderr)
            self.assertIn("other/nvidia_rs.ko", proc.stderr)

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

    def exercise_reload(self, aliases="nvidia-uvm", *, snapshot_status=0, display_failure=None,
                        retention_build=None, previous_core=False, persistenced=False,
                        persisted=False, bind_status=0, health_status=0, start_status=0,
                        verify_status=0, insmod_status=0, fresh=False, display_status=None,
                        restore_health_status=0, start_timeout=False, settle_status=0,
                        restore_state="live", unbind_status=0, pci_unbind_status=0, replacement_claims=0,
                        drm_status=None, selected_bound=True, previous_explicit=False,
                        lose_binding_under_lock=False, other_binding_during_unbind=False,
                        corrupt_installed_companion=False, quick_load=False,
                        module_args=(), probe_binds="target", replace_after_post=False, saved_target="*",
                        second_gpu=False, bound_after=None, install_pending=False,
                        keeps_snapshot=False,
                        loaded_companions=None,
                        load_state="loaded", activity=None, stop_status=0,
                        interrupt=None, foreign_after_interrupt=False, rebuild_retention=False, resume_bdf=None,
                        recovery_bdfs=()):
        if display_failure:
            module, _ = display_failure
            if module == "nvidia_rs_modeset":
                display_status = 0
            else:
                drm_status = 0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tools = root / "tools"
            tools.mkdir()
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (bin_dir / "objcopy").symlink_to(Path(shutil.which("objcopy")).resolve())
            (root / "dev").mkdir()
            (root / "sys/module").mkdir(parents=True)
            bdf = "0000:01:00.0"
            (root / "sys/bus/pci/devices" / bdf).mkdir(parents=True)
            if second_gpu:
                (root / "sys/bus/pci/devices/0000:02:00.0").mkdir()
            for device in recovery_bdfs:
                (root / "sys/bus/pci/devices" / device).mkdir(exist_ok=True)
            binding = root / "sys/bus/pci/drivers/nvidia_rs" / bdf
            if not fresh and selected_bound:
                binding.parent.mkdir(parents=True)
                binding.symlink_to(f"../../devices/{bdf}")
            params = root / "sys/module/nvidia_rs/parameters"
            if not fresh:
                params.mkdir(parents=True)
                (params / "uvm_sysfs_compat").write_text("Y\n")
                (params.parent / "initstate").write_text("live\n")
            if display_status is not None:
                modeset_params = root / "sys/module/nvidia_rs_modeset/parameters"
                modeset_params.mkdir(parents=True)
                for name, value in (("virtual_display", "Y"), ("virtual_heads", "2"), ("max_alloc_mb", "128")):
                    (modeset_params / name).write_text(value + "\n")
                (root / "nvidia_rs_modeset.ko").touch()
            if drm_status is not None:
                (root / "sys/module/nvidia_rs_drm").mkdir(parents=True)
                (root / "nvidia_rs_drm.ko").touch()
            write_module_with_build_id(root / "driver.ko")
            if not fresh and (previous_core or retention_build != "pins on unbind"):
                prior = root / ("saved/nvidia_rs.ko" if previous_explicit else "old/nvidia_rs.ko")
                prior.parent.mkdir()
                write_module_with_build_id(prior)
                note = params.parent / "notes/.note.gnu.build-id"
                note.parent.mkdir()
                read_module_build_id(prior, note)
                (params / "pci_target").write_text(saved_target + "\n")
                for name, value in (("sriov_reveal_armed", "N"), ("sriov_bdfs", "0000:01:00.0"),
                                    ("sriov_vfs", "4"), ("sriov_unhide_msix", "N")):
                    parameter = params / name
                    parameter.write_text(value + "\n")
                    parameter.chmod(0o444)
            for name, status in (("nvidia_rs_modeset", display_status), ("nvidia_rs_drm", drm_status)):
                if status is None:
                    continue
                module = root / f"{name}.ko"
                if previous_explicit:
                    module = prior.parent / module.name
                write_module_with_build_id(module)
                note = root / f"sys/module/{name}/notes/.note.gnu.build-id"
                note.parent.mkdir()
                read_module_build_id(module, note)
            if corrupt_installed_companion:
                (root / "old").mkdir(exist_ok=True)
                (root / "old/nvidia_rs_modeset.ko.xz").write_bytes(b"corrupt xz input")
            if persistenced or persisted:
                (root / "service-active").touch()
            retention_ko = root / "nvidia_rs_dma_retention.ko"
            if rebuild_retention:
                write_module_with_build_id(root / "rebuilt_retention.ko")
            if retention_build != "missing":
                write_module_with_build_id(retention_ko)
            if retention_build not in (None, "missing"):
                loaded = root / "sys/module/nvidia_rs_dma_retention"
                (loaded / "notes").mkdir(parents=True)
                note = loaded / "notes/.note.gnu.build-id"
                old_retention = retention_ko
                if retention_build != "matching":
                    old_retention = root / "old/nvidia_rs_dma_retention.ko"
                    old_retention.parent.mkdir(exist_ok=True)
                    distinct_image = root / "previous_retention.ko"
                    write_module_with_build_id(distinct_image)
                    shutil.copyfile(distinct_image, old_retention)
                read_module_build_id(old_retention, note)
                original_retention_id = note.read_bytes()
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
            if install_pending:
                (root / "run/nvdriver-activation.pending").touch()
            (tools / "dev_health.sh").write_text(
                'printf "health:%s\\n" "$1"\n'
                'printf "health:%s\\n" "$1" >> "$TEST_ROOT/services.log"\n'
                'if [ "$1" = pre ] && [ -e "$TEST_ROOT/inserted" ]; then\n'
                '  module="$TEST_ROOT/sys/module/nvidia_rs"\n'
                '  if [ "$TEST_RESTORE_STATE" = missing ]; then rm -r "$module";\n'
                '  else printf "%s\\n" "$TEST_RESTORE_STATE" > "$module/initstate"; fi\n'
                '  exit "$TEST_RESTORE_HEALTH_STATUS"\n'
                'fi\n'
                'if [ "$1" = post ] && [ "$TEST_REPLACE_AFTER_POST" = 1 ]; then\n'
                '  printf other > "$TEST_ROOT/sys/module/nvidia_rs/notes/.note.gnu.build-id"\n'
                'fi\n'
                '[ "$1" != post ] || exit "$TEST_HEALTH_STATUS"\n')
            source = (REPO / "tools/dev_reload.sh").read_text()
            start = source.index("wait_for_child() {")
            end = source.index("\n}", start) + 2
            source = source[:start] + 'wait_for_child() { wait "$1" || return 1; }' + source[end:]
            for name in ("sys", "proc", "dev"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            if display_failure:
                # Inject a wait result without unloading modules or delaying the test.
                source = source.replace("SAVED_ALIASES=\n",
                    'rmmod_wait() { echo "fixture-rmmod:$1" >&2; return "$TEST_DISPLAY_RC"; }\n'
                    'SAVED_ALIASES=\n', 1)
            if interrupt:
                checkpoint = ('if [ "$supports_activation_id" -eq 1 ]' if interrupt == "after unload"
                              else "PCI_TARGET=$(sudo cat")
                self.assertIn(checkpoint, source)
                source = source.replace(checkpoint, f'[ "${{TEST_INTERRUPT:-0}}" != 1 ] || kill -KILL "$$"\n{checkpoint}', 1)
            script = tools / "dev_reload.sh"
            script.write_text(source)
            flock = shutil.which("flock")
            if flock is None:
                self.skipTest("util-linux flock is required")
            commands = {
                "sudo": 'case "$1" in\n'
                '-n) shift; exec "$0" "$@" ;;\n'
                'rmmod|tee|systemctl|sh|insmod|timeout|cat|cmp|rm|test|grep|touch|mv) exec "$@" ;;\n'
                'bash) case "$3" in\n'
                '  --list-bound) printf "sudo:%s\\n" "$*" >&2; printf "%s\\n" "$TEST_ALIASES"; '
                'exit "$TEST_SNAPSHOT_STATUS" ;;\n'
                '  --bind) printf "%s\\n" "$*"; exit "$TEST_BIND_STATUS" ;;\n'
                '  --unbind) printf "%s\\n" "$*"; exit "$TEST_UNBIND_STATUS" ;;\n'
                '  *) exit 97 ;; esac ;;\n'
                'udevadm) flock -n "$TEST_ROOT/run/nvdriver-dma-retention.lock" true ||\n'
                '  touch "$TEST_ROOT/settle-held-lock"; exit "$TEST_SETTLE_STATUS" ;;\n'
                'esac\n',
                "flock": 'if [ "$1" = -x ] && [ "$TEST_LOSE_BINDING" = 1 ]; then\n'
                         '  "$TEST_FLOCK" "$@" || exit 1\n'
                         '  rm "$TEST_ROOT/sys/bus/pci/drivers/nvidia_rs/$NV_RS_DEV_RELOAD_BDF" || exit 1\n'
                         '  echo "lock:removed selected binding" >> "$TEST_ROOT/services.log"\n'
                         'else exec "$TEST_FLOCK" "$@"; fi\n',
                "insmod": 'if flock -n "$TEST_ROOT/run/nvdriver-dma-retention.lock" true; then exit 93; fi\n'
                          '( image=$1; shift; case "$image" in\n'
                          '  */replacement/nvidia_rs_dma_retention.ko) image=./nvidia_rs_dma_retention.ko ;;\n'
                          '  */replacement/driver.ko) image=driver.ko ;; esac;\n'
                          '  printf "insmod %s\\n" "$image${*:+ $*}" )\n'
                          'target=; for arg do\n'
                          '  case "$arg" in pci_target=*|pci-target=*) target=${arg#*=} ;; esac\n'
                          'done\n'
                          'probe() {\n'
                          '  [ -n "$TEST_PROBE_BINDS" ] || return 0\n'
                          '  for dev in "$TEST_ROOT"/sys/bus/pci/devices/*; do\n'
                          '    case "$TEST_PROBE_BINDS,$target," in all,*|*",*,"|*",${dev##*/},"*)\n'
                          '      mkdir -p "$TEST_ROOT/sys/bus/pci/drivers/nvidia_rs"; '
                          '      ln -sfn "$dev" "$TEST_ROOT/sys/bus/pci/drivers/nvidia_rs/${dev##*/}" ;; esac\n'
                          '  done\n'
                          '}\n'
                          'case "$1" in\n'
                          '*nvidia_rs_modeset.ko) [ "$TEST_DISPLAY_STATUS" -eq 0 ] || exit "$TEST_DISPLAY_STATUS"\n'
                          '  mkdir -p "$TEST_ROOT/sys/module/nvidia_rs_modeset" ;;\n'
                          '*nvidia_rs_drm.ko) [ "$TEST_DRM_STATUS" -eq 0 ] || exit "$TEST_DRM_STATUS"\n'
                          '  mkdir -p "$TEST_ROOT/sys/module/nvidia_rs_drm" ;;\n'
                          '*/nvidia_rs_dma_retention.ko)\n'
                          '  retention="$TEST_ROOT/sys/module/nvidia_rs_dma_retention"\n'
                          '  mkdir -p "$retention/notes" "$retention/holders"\n'
                          '  echo 0 > "$retention/refcnt"\n'
                          '  objcopy -j .note.gnu.build-id -O binary "$1" "$retention/notes/.note.gnu.build-id";;\n'
                          '*driver.ko)\n'
                          '  if [ "$TEST_INSMOD_STATUS" -ne 0 ]; then\n'
                          '    echo "$TEST_REPLACEMENT_CLAIMS" > "$TEST_ROOT/sys/module/nvidia_rs_dma_retention/refcnt"\n'
                          '    if [ -f "$TEST_ROOT/rebuilt_retention.ko" ]; then '
                          'cp "$TEST_ROOT/rebuilt_retention.ko" "$TEST_ROOT/nvidia_rs_dma_retention.ko"; fi\n'
                          '    exit "$TEST_INSMOD_STATUS"\n'
                          '  fi\n'
                          '  core="$TEST_ROOT/sys/module/nvidia_rs"\n'
                          '  mkdir "$core" && mkdir "$core/notes" && touch "$TEST_ROOT/inserted" || exit\n'
                          '  objcopy -j .note.gnu.build-id -O binary "$1" "$core/notes/.note.gnu.build-id"\n'
                          '  mkdir "$core/parameters" && printf "%s\\n" "$target" > "$core/parameters/pci_target"\n'
                          '  shift; for arg do case "$arg" in activation_id=*) '
                          'printf "%s\\n" "${arg#*=}" > "$core/parameters/activation_id";; esac; done\n'
                          '  probe ;;\n'
                          '*/nvidia_rs.ko)\n'
                          '  image=$1; shift\n'
                          '  core="$TEST_ROOT/sys/module/nvidia_rs"\n'
                          '  retention="$TEST_ROOT/sys/module/nvidia_rs_dma_retention"\n'
                          '  mkdir -p "$core/notes" "$core/parameters" || exit\n'
                          '  objcopy -j .note.gnu.build-id -O binary "$image" "$core/notes/.note.gnu.build-id"\n'
                          '  for arg do printf "%s\\n" "${arg#*=}" > "$core/parameters/${arg%%=*}"; done\n'
                          '  if [ -d "$retention" ]; then\n'
                          '    mkdir "$retention/holders/nvidia_rs"; echo 2 > "$retention/refcnt"\n'
                          '  fi; touch "$TEST_ROOT/inserted"; probe ;;\n'
                          'esac\n',
                "rmmod": 'if flock -n "$TEST_ROOT/run/nvdriver-dma-retention.lock" true; then exit 93; fi\n'
                         'printf "rmmod %s\\n" "$*"\n'
                         'module="$TEST_ROOT/sys/module/$1"\n'
                         'if [ "$1" = nvidia_rs ] && '
                         '[ -d "$TEST_ROOT/sys/bus/pci/drivers/nvidia_rs/0000:02:00.0" ]; then exit 1; fi\n'
                         'if [ -f "$module/refcnt" ]; then [ "$(cat "$module/refcnt")" = 0 ] || exit 1; fi\n'
                         'rm -r "$module"\n'
                         'if [ "$1" = nvidia_rs ]; then\n'
                         '  retention="$TEST_ROOT/sys/module/nvidia_rs_dma_retention"\n'
                         '  if [ -d "$retention/holders/nvidia_rs" ]; then\n'
                         '    rmdir "$retention/holders/nvidia_rs"\n'
                         '    echo "$(($(cat "$retention/refcnt") - 1))" > "$retention/refcnt"\n'
                         '  fi\n'
                         'fi\n',
                "tee": 'case "$1" in */run/nvdriver-activation.pending.*|*/restored-core-instance|*/module-installation) cat > "$1"; exit ;; esac\n'
                       'read -r bdf\n'
                       'printf "pci:%s %s\n" "${1##*/}" "$bdf" >> "$TEST_ROOT/services.log"\n'
                       'case "$1" in */unbind) '
                       '[ "$TEST_PCI_UNBIND_STATUS" -eq 0 ] || exit "$TEST_PCI_UNBIND_STATUS"; '
                       'rm "${1%/*}/$bdf" || exit 1; '
                       'if [ "$TEST_OTHER_BINDING" = 1 ]; then mkdir "${1%/*}/0000:02:00.0"; fi; '
                       'if [ "$TEST_PIN_ON_UNBIND" = 1 ]; then '
                       'echo 2 > "$TEST_ROOT/sys/module/nvidia_rs_dma_retention/refcnt"; fi;; '
                       '*/bind) exit 94;; esac\n',
                "modprobe": 'test "$*" = -c\n',
                "modinfo": 'case "$1" in\n'
                           '-n) for image in "$TEST_ROOT/old/$2.ko.xz" "$TEST_ROOT/old/$2.ko"; do '
                           'if [ -f "$image" ]; then echo "$image"; exit 0; fi; done; exit 1;;\n'
                           '-p) printf "uvm_sysfs_compat:bool\\n"; '
                           'if [ "${TEST_MODERN_CORE:-0}" = 1 ]; then printf "activation_id:string\\n"; fi ;;\n'
                           'esac\n',
                "mountpoint": '[ "$2" = "$TEST_ROOT/dev/nvidia-uvm" ]\n',
                "systemctl": 'printf "service:%s\\n" "$*" >> "$TEST_ROOT/services.log"\n'
                             'case "$1" in\n'
                             'show) case "$3" in\n'
                             '  LoadState) echo "$TEST_LOAD_STATE" ;;\n'
                             '  Job) echo 0 ;;\n'
                             '  ActiveState) if [ -n "$TEST_ACTIVITY" ]; then echo "$TEST_ACTIVITY";\n'
                             '    elif [ -e "$TEST_ROOT/service-active" ]; then echo active;\n'
                             '    else echo inactive; fi ;;\n'
                             '  *) exit 97 ;; esac ;;\n'
                             'is-active)\n'
                             '  if [ -e "$TEST_ROOT/restarted" ]; then exit "$TEST_VERIFY_STATUS"; fi\n'
                             '  test -e "$TEST_ROOT/service-active" ;;\n'
                             'stop)\n'
                             '  printf "service:stop\\n"\n'
                             '  [ "$TEST_STOP_STATUS" -eq 0 ] || exit "$TEST_STOP_STATUS"\n'
                             '  rm -f "$TEST_ROOT/service-active" ;;\n'
                             'start)\n'
                             '  printf "service:start\\n"\n'
                             '  [ "$TEST_START_STATUS" -eq 0 ] || exit "$TEST_START_STATUS"\n'
                             '  touch "$TEST_ROOT/service-active" "$TEST_ROOT/restarted" ;;\n'
                             'esac\n',
                "timeout": 'printf "timeout:%s %s %s\\n" "$1" "$2" "$4" >> "$TEST_ROOT/services.log"\n'
                           'if [ "$*" = "--kill-after=5s 30s systemctl stop nvidia-persistenced" ]; then\n'
                           '  shift 2; exec "$@"\n'
                           'fi\n'
                           '[ "$*" = "--kill-after=5s 30s systemctl start nvidia-persistenced" ] || exit 2\n'
                           'shift 2\n'
                           'if [ "$TEST_START_TIMEOUT" = 1 ]; then exit 124; fi\n'
                           'exec "$@"\n',
                "ls": "exit 0\n",
            }
            for name, body in commands.items():
                command = bin_dir / name
                command.write_text("#!/bin/sh\n" + body)
                command.chmod(0o755)
            tmp_dir = root / "tmp"
            tmp_dir.mkdir()
            env = dict(os.environ, PATH=f"{bin_dir}:{os.defpath}", TEST_ROOT=td, TMPDIR=str(tmp_dir),
                       NV_RS_DEV_RELOAD_BDF=bdf, TEST_FLOCK=flock,
                       TEST_BIND_STATUS=str(bind_status), TEST_HEALTH_STATUS=str(health_status),
                       TEST_INTERRUPT=str(int(interrupt is not None)), TEST_MODERN_CORE=str(int(interrupt is not None)),
                       TEST_UNBIND_STATUS=str(unbind_status), TEST_PCI_UNBIND_STATUS=str(pci_unbind_status),
                       TEST_START_STATUS=str(start_status), TEST_VERIFY_STATUS=str(verify_status),
                       TEST_INSMOD_STATUS=str(insmod_status), TEST_REPLACEMENT_CLAIMS=str(replacement_claims),
                       TEST_DISPLAY_STATUS=str(display_status or 0), TEST_DRM_STATUS=str(drm_status or 0),
                       TEST_PIN_ON_UNBIND=str(int(retention_build == "pins on unbind")),
                       TEST_LOSE_BINDING=str(int(lose_binding_under_lock)),
                       TEST_OTHER_BINDING=str(int(other_binding_during_unbind)),
                       TEST_PROBE_BINDS=probe_binds or "",
                       TEST_REPLACE_AFTER_POST=str(int(replace_after_post)),
                       NV_RS_DEV_RELOAD_PREVIOUS_KO=str(root / "saved/nvidia_rs.ko") if previous_explicit else "",
                       TEST_ALIASES=aliases, TEST_SNAPSHOT_STATUS=str(snapshot_status),
                       TEST_DISPLAY_RC=str(display_failure[1]) if display_failure else "",
                       TEST_RESTORE_HEALTH_STATUS=str(restore_health_status),
                       TEST_RESTORE_STATE=restore_state, TEST_LOAD_STATE=load_state,
                       TEST_ACTIVITY=activity or "",
                       TEST_STOP_STATUS=str(stop_status),
                       TEST_START_TIMEOUT=str(int(start_timeout)), TEST_SETTLE_STATUS=str(settle_status))
            if quick_load:
                script = tools / "load_nvdriver_module.sh"
            proc = subprocess.run(
                ["sh", str(script), "driver.ko", "uvm_sysfs_compat=0", *module_args],
                cwd=root if quick_load else None, env=env, capture_output=True, text=True, timeout=30,
            )
            if interrupt:
                self.assertEqual(proc.returncode, -9, proc.stdout + proc.stderr)
                pending = root / "run/nvdriver-activation.pending"
                self.assertTrue(pending.exists())
                if foreign_after_interrupt:
                    (params / "activation_id").write_text("independent\n")
                env.pop("TEST_INTERRUPT")
                if resume_bdf:
                    refused = subprocess.run(["sh", str(script), "driver.ko"], env=env,
                                             capture_output=True, text=True, timeout=30)
                    self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
                    self.assertIn(f"NV_RS_DEV_RELOAD_BDF={resume_bdf}", refused.stderr)
                    self.assertTrue(pending.exists())
                    env["NV_RS_DEV_RELOAD_BDF"] = resume_bdf
                    if recovery_bdfs:
                        env["NV_RS_DEV_RELOAD_RECOVERY_BDFS"] = resume_bdf
                        before = (root / "services.log").read_text()
                        partial = subprocess.run(["sh", str(script), "driver.ko"], env=env,
                                                 capture_output=True, text=True, timeout=30)
                        self.assertEqual(partial.returncode, 1, partial.stdout + partial.stderr)
                        self.assertIn("NV_RS_DEV_RELOAD_RECOVERY_BDFS", partial.stderr)
                        after = (root / "services.log").read_text()
                        self.assertTrue(after.startswith(before))
                        self.assertNotIn("pci:", after[len(before):])
                        self.assertNotIn("service:stop", after[len(before):])
                        for device in recovery_bdfs:
                            self.assertTrue((binding.parent / device).is_dir())
                        env["NV_RS_DEV_RELOAD_RECOVERY_BDFS"] = ",".join(recovery_bdfs)
                proc = subprocess.run(["sh", str(script), "driver.ko"], env=env,
                                      capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                if foreign_after_interrupt:
                    self.assertIn("was not activated by this development reload", proc.stderr)
                    self.assertNotIn("rmmod nvidia_rs", proc.stdout)
                    self.assertTrue(pending.exists())
                else:
                    self.assertIn("Previous driver activation restored", proc.stderr)
                    self.assertTrue(binding.is_dir())
                    self.assertFalse(pending.exists())
                    self.assertFalse(list(tmp_dir.iterdir()))
                return proc, ""
            if quick_load:
                loaded_retention = root / "sys/module/nvidia_rs_dma_retention"
                if retention_build:
                    self.assertEqual((loaded_retention / "notes/.note.gnu.build-id").read_bytes(),
                                     original_retention_id)
                else:
                    self.assertFalse(loaded_retention.exists())
                self.assertFalse(params.parent.exists())
                return proc, ""
            incomplete = (keeps_snapshot or (insmod_status and replacement_claims) or
                          (display_failure and display_failure[1] == 124) or bind_status or
                          other_binding_during_unbind or (selected_bound and not fresh and not probe_binds) or
                          start_status or verify_status or start_timeout or
                          restore_health_status or restore_state != "live" or display_status or drm_status or
                          replace_after_post or health_status or stop_status in (124, 137) or
                          (insmod_status and probe_binds == "all"))
            pending = root / "run/nvdriver-activation.pending"
            self.assertEqual(pending.is_file(), bool(incomplete or install_pending), proc.stderr)
            if incomplete:
                snapshot, = tmp_dir.iterdir()
                self.assertIn(f"Snapshot kept at {snapshot}", proc.stderr)
                self.assertTrue((snapshot / "module-installation").is_file())
                self.assertIn(str(snapshot), pending.read_text())
                snapshot_root = snapshot / "current"
                self.assertTrue(snapshot_root.is_symlink())
                self.assertTrue(snapshot_root.is_dir())
                if not fresh:
                    self.assertTrue((snapshot_root / "core-build-id").is_file())
                if retention_build == "unpinned":
                    self.assertEqual((snapshot_root / "nvidia_rs_dma_retention.ko").read_bytes(), old_retention.read_bytes())
                    self.assertEqual((snapshot_root / "retention-build-id").read_bytes(), original_retention_id)
                if fresh and not retention_build:
                    self.assertTrue((snapshot_root / "no-retention").is_file())
            else:
                self.assertFalse(list(tmp_dir.iterdir()), "reload left behind temporary files")
            if fresh and not retention_build and insmod_status:
                self.assertEqual((root / "sys/module/nvidia_rs_dma_retention").exists(), bool(replacement_claims))
            self.assertFalse((root / "settle-held-lock").exists(), "udev settled with the retention lock held")
            if bound_after is not None:
                drivers = root / "sys/bus/pci/drivers/nvidia_rs"
                bound = {path.name for path in drivers.iterdir()} if drivers.is_dir() else set()
                self.assertEqual(bound, set(bound_after))
            if loaded_companions is not None:
                self.assertEqual({name for name in ("nvidia_rs_modeset", "nvidia_rs_drm")
                                  if (root / "sys/module" / name).is_dir()}, set(loaded_companions))
            if retention_build == "pins on unbind" and selected_bound:
                self.assertEqual((root / "sys/module/nvidia_rs_dma_retention/refcnt").read_text(),
                                 f"{1 + previous_core}\n")
                self.assertTrue(params.parent.is_dir())
                self.assertEqual((root / "service-active").exists(),
                                 (persistenced or persisted) and not start_timeout)
            elif retention_build == "pinned":
                self.assertTrue(params.parent.is_dir())
                self.assertTrue(binding.is_dir())
                self.assertTrue((root / "service-active").exists())
            if other_binding_during_unbind:
                self.assertFalse(binding.is_dir())
                self.assertTrue((binding.parent / "0000:02:00.0").is_dir())
            if retention_build == "unpinned" and insmod_status:
                expected = original_retention_id
                if replacement_claims:
                    replacement_note = root / ".note.gnu.build-id"
                    read_module_build_id(retention_ko, replacement_note)
                    expected = replacement_note.read_bytes()
                self.assertEqual((loaded / "notes/.note.gnu.build-id").read_bytes(), expected)
            services = root / "services.log"
            calls = services.read_text() if services.exists() else ""
            self.assertNotIn("pci:bind", calls)
            return proc, calls

    def test_quick_load_failure_preserves_prior_retention(self):
        for retention_build in ("unpinned", "matching", None):
            with self.subTest(retention_build=retention_build):
                proc, _ = self.exercise_reload(fresh=True, retention_build=retention_build,
                                               insmod_status=1, quick_load=True)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                operations = [line for line in proc.stdout.splitlines() if line.startswith(("rmmod ", "insmod "))]
                if retention_build == "unpinned":
                    self.assertEqual(operations, [])
                elif retention_build == "matching":
                    self.assertEqual(operations, ["insmod driver.ko uvm_sysfs_compat=0"])
                else:
                    self.assertEqual(operations, ["insmod ./nvidia_rs_dma_retention.ko",
                                                  "insmod driver.ko uvm_sysfs_compat=0",
                                                  "rmmod nvidia_rs_dma_retention"])

    def test_staged_loader_refuses_while_an_install_activation_is_pending(self):
        proc, _ = self.exercise_reload(fresh=True, quick_load=True, install_pending=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("interrupted ./install.sh activation is pending", proc.stderr)
        self.assertNotIn("insmod ", proc.stdout)

    def test_dev_reload_keeps_builtin_uvm_discovery(self):
        for retention_build in (None, "matching"):
            with self.subTest(retention_build=retention_build):
                proc, calls = self.exercise_reload(retention_build=retention_build)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("stop nvidia-persistenced", calls)
                self.assertNotIn("start nvidia-persistenced", calls)
                self.assertIn("health:post", calls)
                loads = [line for line in proc.stdout.splitlines() if line.startswith("insmod ")]
                self.assertEqual(loads[:-1], [] if retention_build else ["insmod ./nvidia_rs_dma_retention.ko"])
                self.assertEqual([arg for arg in loads[-1].split() if arg.startswith("uvm_sysfs_compat=")],
                                 ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"])
                self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                self.assertIn("health:post", proc.stdout)

    def test_dev_reload_refuses_pinned_retention_from_another_build(self):
        proc, _ = self.exercise_reload(retention_build="pinned", persistenced=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("is deferred", proc.stderr)
        self.assertIn("nvidia_rs_dma_retention is pinned", proc.stderr)
        self.assertNotIn("bash tools/bind_dev_nodes.sh --unbind", proc.stdout)
        self.assertNotIn("rmmod nvidia_rs\n", proc.stdout)
        self.assertNotIn("rmmod nvidia_rs_dma_retention", proc.stdout)
        self.assertNotIn("insmod ./nvidia_rs_dma_retention.ko", proc.stdout)
        self.assertNotIn("insmod driver.ko", proc.stdout)

    def test_dev_reload_refuses_a_missing_retention_file_before_unbind(self):
        proc, _ = self.exercise_reload(retention_build="missing")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot read staged", proc.stderr)
        self.assertNotIn("--unbind", proc.stdout)
        self.assertNotIn("rmmod ", proc.stdout)

    def test_dev_reload_replaces_unpinned_retention_from_another_build(self):
        proc, _ = self.exercise_reload(retention_build="unpinned")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        commands = [line for line in proc.stdout.splitlines() if line.startswith(("rmmod ", "insmod "))]
        self.assertEqual(commands[:3], [
            "rmmod nvidia_rs", "rmmod nvidia_rs_dma_retention", "insmod ./nvidia_rs_dma_retention.ko",
        ])
        self.assertEqual(commands[3].split()[:2], ["insmod", "driver.ko"])

    def test_failed_core_insert_restores_unpinned_retention_and_saved_core(self):
        proc, _ = self.exercise_reload(retention_build="unpinned", insmod_status=87)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        commands = [line.split()[1] for line in proc.stdout.splitlines()
                    if line.startswith(("rmmod ", "insmod "))]
        self.assertEqual([Path(command).name for command in commands], [
            "nvidia_rs", "nvidia_rs_dma_retention", "nvidia_rs_dma_retention.ko", "driver.ko",
            "nvidia_rs_dma_retention", "nvidia_rs_dma_retention.ko", "nvidia_rs.ko",
        ])
        self.assertNotEqual(commands[2], commands[5])

    def test_rollback_uses_the_introduced_retention_after_the_checkout_is_rebuilt(self):
        proc, _ = self.exercise_reload(insmod_status=87, fresh=True, rebuild_retention=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("rmmod nvidia_rs_dma_retention", proc.stdout)
        self.assertNotIn("does not match the replacement image", proc.stderr)

    def test_reload_recovers_an_interrupted_generation(self):
        for phase, foreign in (("after unload", False), ("after load", False), ("after load", True)):
            with self.subTest(phase=phase, foreign=foreign):
                self.exercise_reload(interrupt=phase, foreign_after_interrupt=foreign, retention_build="matching")

    def test_failed_first_core_insert_restores_standalone_retention_if_unpinned(self):
        for claims in (0, 1):
            with self.subTest(claims=claims):
                proc, _ = self.exercise_reload(retention_build="unpinned", insmod_status=87, fresh=True,
                                               replacement_claims=claims)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertEqual(proc.stdout.count("rmmod nvidia_rs_dma_retention"), 1 if claims else 2)
                self.assertNotIn("previous nvidia_rs core restored", proc.stderr)

    def test_failed_first_core_insert_removes_only_unpinned_new_retention(self):
        for claims in (0, 1):
            with self.subTest(claims=claims):
                proc, _ = self.exercise_reload(insmod_status=87, fresh=True, replacement_claims=claims)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertEqual("rmmod nvidia_rs_dma_retention" in proc.stdout, not claims)
                self.assertEqual("zero reference count" in proc.stderr, bool(claims))

    def test_dev_reload_unbind_pins_retention_after_preflight(self):
        for previous_core, persistenced in ((True, True), (True, False), (False, True)):
            with self.subTest(previous_core=previous_core, persistenced=persistenced):
                proc, calls = self.exercise_reload(retention_build="pins on unbind", previous_core=previous_core,
                                                   persistenced=persistenced)
                self.assertEqual(calls.count("health:pre"), 1 + (previous_core and persistenced), calls)
                self.assertEqual("timeout:--kill-after=5s 30s start" in calls, previous_core and persistenced, calls)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertEqual("rmmod nvidia_rs\n" in proc.stdout, previous_core)
                self.assertNotIn("rmmod nvidia_rs_dma_retention", proc.stdout)
                self.assertNotIn("insmod ./nvidia_rs_dma_retention.ko", proc.stdout)
                self.assertNotIn("insmod driver.ko", proc.stdout)
                self.assertEqual("service:start" in proc.stdout, previous_core and persistenced)
                if previous_core:
                    core, = (line for line in proc.stdout.splitlines() if line.startswith("insmod "))
                    self.assertTrue(core.split()[1].endswith("/nvidia_rs.ko"))
                    self.assertIn("pci_target=0000:01:00.0", core.split())
                    self.assertNotIn("pci_target=*", core.split())
                    self.assertFalse(any(arg.startswith("sriov_reveal_armed=") for arg in core.split()))
                    self.assertIn("sriov_bdfs=0000:01:00.0", core.split())
                    self.assertIn("sriov_vfs=4", core.split())
                    self.assertIn("sriov_unhide_msix=N", core.split())
                    self.assertIn("previous nvidia_rs core restored", proc.stderr)
                    self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                else:
                    self.assertIn("does not expose the loaded nvidia_rs build ID", proc.stderr)
                    self.assertNotIn("service:stop", proc.stdout)

    def test_reload_rechecks_selected_binding_under_the_lock(self):
        proc, calls = self.exercise_reload(retention_build="matching", lose_binding_under_lock=True, persisted=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("is no longer bound", proc.stderr)
        self.assertEqual(calls, "lock:removed selected binding\n")
        self.assertNotIn("--unbind", proc.stdout)
        self.assertNotIn("rmmod", proc.stdout)

    def test_explicit_pci_target_moves_ownership_off_the_selected_gpu(self):
        for spelling in ("pci_target", "pci-target"):
            with self.subTest(spelling=spelling):
                proc, calls = self.exercise_reload(retention_build="matching", probe_binds="target", second_gpu=True,
                                                   module_args=(f"{spelling}=0000:02:00.0,0000:03:00.0",),
                                                   persisted=True, bound_after=("0000:02:00.0",))
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertNotIn("pci:bind", calls)
                self.assertIn("service:start nvidia-persistenced", calls)
                self.assertIn("health:post", calls)

    def test_interrupted_move_requires_authorizing_the_gpu_to_unbind(self):
        self.exercise_reload(retention_build="matching", probe_binds="target", second_gpu=True,
                             module_args=("pci_target=0000:02:00.0",), interrupt="after load",
                             resume_bdf="0000:02:00.0")

    def test_interrupted_move_requires_authorizing_every_replacement_gpu(self):
        targets = ("0000:02:00.0", "0000:03:00.0")
        self.exercise_reload(retention_build="matching", probe_binds="target", second_gpu=True,
                             module_args=("pci_target=" + ",".join(targets),), interrupt="after load",
                             resume_bdf=targets[0], recovery_bdfs=targets)

    def test_refuses_while_an_install_activation_is_pending(self):
        proc, calls = self.exercise_reload(retention_build="matching", persisted=True, install_pending=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("interrupted ./install.sh activation is pending", proc.stderr)
        self.assertNotIn("service:", calls)
        self.assertNotIn("pci:", calls)
        for action in ("--unbind", "rmmod ", "insmod "):
            self.assertNotIn(action, proc.stdout)

    def test_reports_failure_when_another_reload_replaced_the_core(self):
        proc, calls = self.exercise_reload(retention_build="matching", replace_after_post=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("health:post", calls)
        self.assertIn("the loaded nvidia_rs is no longer the core this reload activated", proc.stderr)

    def test_reloads_an_already_unbound_core_without_a_pci_write(self):
        proc, calls = self.exercise_reload(retention_build="matching", selected_bound=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("rmmod nvidia_rs", proc.stdout)
        self.assertNotIn("pci:", calls)

    def test_refused_core_removal_does_not_explicitly_rebind_or_restart_persistence(self):
        proc, calls = self.exercise_reload("nvidia12", retention_build="matching",
                                           other_binding_during_unbind=True,
                                           display_status=0, drm_status=0, persisted=True,
                                           loaded_companions=())
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual([line for line in calls.splitlines() if line.startswith("pci:")],
                         ["pci:unbind 0000:01:00.0"])
        self.assertIn("failed to restore the binding", proc.stderr)
        self.assertIn("rollback incomplete", proc.stderr)
        self.assertNotIn("nvidia_rs_modeset.ko", proc.stdout)
        self.assertNotIn("nvidia_rs_drm.ko", proc.stdout)
        self.assertNotIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
        self.assertNotIn("timeout:--kill-after=5s 30s start", calls)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_failed_companion_restore_keeps_aliases_and_skips_drm_without_modeset(self):
        for modeset, drm in ((1, 0), (0, 1)):
            with self.subTest(modeset=modeset, drm=drm):
                proc, _ = self.exercise_reload(retention_build="pins on unbind", previous_core=True,
                                               display_status=modeset, drm_status=drm, keeps_snapshot=True,
                                               loaded_companions=() if modeset else ("nvidia_rs_modeset",))
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn("nvidia_rs_modeset.ko", proc.stdout)
                self.assertEqual("nvidia_rs_drm.ko" in proc.stdout, modeset == 0)
                self.assertIn("--bind", proc.stdout)

    def test_rollback_uses_explicit_previous_image_and_restores_loaded_companions(self):
        proc, _ = self.exercise_reload(retention_build="pins on unbind", previous_core=True,
                                       previous_explicit=True, display_status=0, drm_status=0,
                                       corrupt_installed_companion=True,
                                       loaded_companions=("nvidia_rs_modeset", "nvidia_rs_drm"))
        self.assertEqual(proc.returncode, 1)
        actions = [line.split()[1] for line in proc.stdout.splitlines()
                   if line.startswith("insmod ")]
        self.assertEqual([Path(name).name for name in actions],
                         ["nvidia_rs.ko", "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko"])
        snapshot = Path(actions[0]).parent
        self.assertTrue(all(Path(name).parent.parent == snapshot for name in actions[1:]))
        self.assertIn("--bind", proc.stdout)

    def test_rollback_restores_exactly_the_previous_bindings(self):
        for saved_target, selected_bound in (("*", False), ("", False), ("*", True),
                                             ("0000:01:00.0,0000:02:00.0", True)):
            with self.subTest(saved_target=saved_target, selected_bound=selected_bound):
                owned = ("0000:01:00.0",) if selected_bound else ()
                proc, calls = self.exercise_reload(retention_build="matching", selected_bound=selected_bound,
                                                   insmod_status=1, saved_target=saved_target, persisted=True,
                                                   probe_binds="target", second_gpu=True, bound_after=owned)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn("previous nvidia_rs core restored", proc.stderr)
                self.assertNotIn("rollback incomplete", proc.stderr)
                self.assertEqual(calls.count("service:start nvidia-persistenced"), 1, calls)
                restore, = (line.split()[2:] for line in proc.stdout.splitlines()
                            if line.startswith("insmod ") and line.split()[1].endswith("/nvidia_rs.ko"))
                targets = [arg for arg in restore if arg.startswith("pci_target=")]
                self.assertEqual(targets, ["pci_target=0000:01:00.0" if selected_bound else "pci_target="])

    def test_rollback_reports_a_gpu_the_restored_core_claimed_beyond_the_snapshot(self):
        proc, calls = self.exercise_reload(retention_build="matching", insmod_status=1, persisted=True,
                                           probe_binds="all", second_gpu=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("rollback incomplete: the restored core also owns 0000:02:00.0", proc.stderr)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_rollback_preserves_journal_when_persistence_start_times_out(self):
        proc, calls = self.exercise_reload(retention_build="pins on unbind", previous_core=True,
                                           persisted=True, start_timeout=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("persistence start timed out", proc.stderr)
        self.assertEqual(calls.count("health:pre"), 2)
        self.assertEqual(calls.count("timeout:--kill-after=5s 30s start"), 1)
        self.assertNotIn("health:post", calls)

    def test_unbind_failure_restarts_original_persistence_before_core_replacement(self):
        for options in ({"unbind_status": 1}, {"pci_unbind_status": 1}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(retention_build="matching", persisted=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("failed", proc.stderr)
                self.assertNotIn("rmmod nvidia_rs", proc.stdout)
                self.assertEqual(calls.count("start nvidia-persistenced"), 1, calls)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s start"), 1, calls)

    def test_persistence_must_be_stoppable_before_teardown(self):
        for options in ({"load_state": "masked"}, {"load_state": "not-found"}, {"load_state": "error"},
                        {"activity": "activating"}, {"activity": "deactivating"},
                        {"stop_status": 1}, {"stop_status": 124}, {"stop_status": 137}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia-persistenced", proc.stderr)
                self.assertEqual(calls.count("service:stop nvidia-persistenced"), int("stop_status" in options))
                if "stop_status" in options:
                    self.assertIn("nvidia-persistenced was active", proc.stderr)
                    self.assertIn("Wait for the stop job to finish", proc.stderr)
                    self.assertIn("restore and verify the service before retrying", proc.stderr)
                else:
                    self.assertNotIn("was active", proc.stderr)
                for action in ("--unbind", "rmmod ", "insmod ", "service:start", "health:post"):
                    self.assertNotIn(action, proc.stdout + proc.stderr + calls)

    def test_absent_or_inactive_persistence_needs_no_service_change(self):
        for options in ({"load_state": "not-found"}, {"load_state": "masked"}, {}, {"activity": "failed"}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(**options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("service:stop", calls)
                self.assertNotIn("service:start", calls)

    def test_restores_original_persistence_after_core_load(self):
        for options, expected in (
            ({}, 0), ({"bind_status": 1}, 1), ({"display_status": 1}, 1),
            ({"health_status": 7}, 7),
            ({"start_status": 1}, 1), ({"verify_status": 1}, 1),
            ({"bind_status": 1, "start_status": 1}, 1),
        ):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, **options)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                self.assertEqual(calls.count("start nvidia-persistenced"), int(not options.get("bind_status")), calls)
                if not options.get("start_status") and not options.get("bind_status"):
                    self.assertEqual(calls.count("is-active --quiet nvidia-persistenced"), 1)
                if not any(options.get(key) for key in ("bind_status", "display_status", "start_status", "verify_status")):
                    self.assertLess(calls.index("start nvidia-persistenced"), calls.index("health:post"))
                else:
                    self.assertNotIn("health:post", calls)
                if (options.get("start_status") or options.get("verify_status")) and not options.get("bind_status"):
                    self.assertIn("failed to restore nvidia-persistenced", proc.stderr)

    def test_unsafe_replacement_does_not_restart_persistence(self):
        for options in ({}, {"display_status": 1}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, restore_health_status=1, **options)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(calls.count("health:pre"), 2, calls)
                self.assertNotIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)

    def test_persistence_needs_live_core_after_passive_check(self):
        for state, options in (("missing", {}), ("going", {}),
                               ("missing", {"display_status": 1}), ("coming", {"settle_status": 1})):
            with self.subTest(state=state, options=options):
                proc, calls = self.exercise_reload(persisted=True, restore_state=state, **options)
                self.assertNotIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia_rs is not live", proc.stderr)

    def test_persistence_start_timeout_stops_reload_without_gpu_probe(self):
        for options in ({}, {"display_status": 1}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, start_timeout=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 2, calls)
                self.assertEqual(calls.count("is-active --quiet nvidia-persistenced"), 0, calls)
                self.assertNotIn("health:post", calls)
                self.assertIn("systemd job may still be running", proc.stderr)

    def test_settle_failure_restores_persistence_before_reporting_exit_three(self):
        for options, expected in (({}, 3), ({"start_status": 1}, 1),
                                  ({"start_timeout": True}, 1), ({"bind_status": 1}, 1)):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload(persisted=True, settle_status=1, **options)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                starts = int(not options.get("bind_status"))
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 1 + starts, calls)
                if not options.get("start_timeout") and not options.get("bind_status"):
                    self.assertIn("start nvidia-persistenced", calls)
                self.assertNotIn("health:post", calls)

    def test_fresh_load_does_not_restart_persistence(self):
        proc, calls = self.exercise_reload(fresh=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_does_not_start_persistence_when_new_core_insertion_fails(self):
        proc, calls = self.exercise_reload(persisted=True, insmod_status=1, replacement_claims=1)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_failed_new_core_keeps_failure_after_restoring_matching_snapshot(self):
        proc, calls = self.exercise_reload("nvidia12", retention_build="matching", persisted=True,
                                           display_status=0, drm_status=0, insmod_status=1,
                                           bound_after=("0000:01:00.0",))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("previous nvidia_rs core restored", proc.stderr)
        self.assertIn("--bind --only nvidia12", proc.stdout)
        self.assertIn("nvidia_rs_modeset.ko", proc.stdout)
        self.assertIn("nvidia_rs_drm.ko", proc.stdout)
        self.assertNotIn("pci:bind", calls)
        self.assertIn("start nvidia-persistenced", calls)
        self.assertNotIn("health:post", calls)

    def test_reload_with_missing_selected_binding_does_not_restart_persistence(self):
        proc, calls = self.exercise_reload(retention_build="matching", persisted=True, probe_binds="")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("failed to restore the binding", proc.stderr)
        self.assertNotIn("pci:bind", calls)
        self.assertNotIn("start nvidia-persistenced", calls)

    def test_dev_reload_reports_settle_failure_after_alias_restore(self):
        for status in (1, 124):
            with self.subTest(status=status):
                proc, calls = self.exercise_reload(settle_status=status)
                self.assertEqual(proc.returncode, 3)
                self.assertIn("udev settle failed", proc.stderr)
                self.assertIn("bash tools/bind_dev_nodes.sh --bind", proc.stdout)
                self.assertNotIn("health:post", calls)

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
            env.pop("NV_CAPTURE_ROOT", None)
            env.pop("NV_CAPTURE_BUILD_DIR", None)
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
                    (root / "dev/nvidia0").touch()
                    if state is not None:
                        (root / "sys/module/nvidia").mkdir(parents=True)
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
                        'sh) printf "prepare-memory\\n"; exit 0 ;;\n'
                        'rm|rmmod) echo "cleanup:$*" ;;\n'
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
                    self.assertIn("prepare-memory", proc.stdout)
                    if state is None:
                        self.assertIn("cleanup:rm", proc.stdout)
                        self.assertIn(str(root / "dev/nvidia0"), proc.stdout)
                    else:
                        self.assertNotIn("cleanup:", proc.stdout)
                    self.assertEqual("misc-replay" in proc.stdout,
                                     reload_rc == 0 or (reload_rc == 3 and state == "live" and health_rc == 0))
                    self.assertEqual("health:pre" in proc.stdout, reload_rc == 3 and state == "live")
                    self.assertNotIn("health:post", proc.stdout)

    def test_snapshot_failure_stops_reload_before_teardown(self):
        for status in (1, 126):
            with self.subTest(status=status):
                proc, calls = self.exercise_reload("nvidia12", snapshot_status=status, persisted=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("cannot snapshot device aliases; no reload attempted", proc.stderr)
                self.assertIn("sudo:bash tools/bind_dev_nodes.sh --list-bound", proc.stderr)
                self.assertNotIn("service:", calls)
                for action in ("rmmod ", "insmod ", "--unbind"):
                    self.assertNotIn(action, proc.stdout + proc.stderr)

    def test_failed_unbind_restores_saved_aliases_without_unloading(self):
        proc, calls = self.exercise_reload("nvidiactl nvidia-uvm", unbind_status=1)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("bash tools/bind_dev_nodes.sh --bind --only nvidiactl nvidia-uvm", proc.stdout)
        self.assertNotIn("rmmod ", proc.stdout)
        self.assertNotIn("insmod ", proc.stdout)

    def test_failed_unbind_restores_persistence_without_unloading(self):
        for options in ({}, {"bind_status": 1}, {"start_status": 1},
                        {"verify_status": 1}, {"start_timeout": True}):
            with self.subTest(options=options):
                proc, calls = self.exercise_reload("nvidiactl nvidia-uvm",
                    unbind_status=1, persisted=True, **options)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("failed to unbind", proc.stderr)
                self.assertIn("bash tools/bind_dev_nodes.sh --bind --only", proc.stdout)
                self.assertNotIn("sudo:rmmod", proc.stderr)
                self.assertNotIn("sudo:insmod", proc.stderr)
                self.assertNotIn("health:post", calls)
                self.assertEqual(calls.count("timeout:--kill-after=5s 30s"), 2, calls)
                self.assertEqual(calls.count("health:pre"), 2, calls)
                if options.get("start_timeout"):
                    self.assertIn("systemd job may still be running", proc.stderr)
                    self.assertNotIn("is-active --quiet", calls)
                else:
                    self.assertEqual(calls.count("start nvidia-persistenced"), 1, calls)

    def test_display_timeout_does_not_restore_aliases_or_persistence(self):
        for module in ("nvidia_rs_modeset", "nvidia_rs_drm"):
            for status in (124, 1):
                with self.subTest(module=module, status=status):
                    proc, calls = self.exercise_reload("nvidia-modeset", persisted=True,
                                                       display_failure=(module, status))
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(f"fixture-rmmod:{module}", proc.stderr)
                    self.assertIn("service:stop nvidia-persistenced", calls)
                    self.assertNotIn("insmod ", proc.stdout)
                    output = proc.stdout + proc.stderr + calls
                    for action in ("--bind --only", "service:start nvidia-persistenced"):
                        if status == 124:
                            self.assertNotIn(action, output)
                        else:
                            self.assertIn(action, output)

    def test_reload_restores_only_saved_mounts_including_gpu_only(self):
        for aliases in ("", "nvidia12", "nvidia-uvm nvidia12 nvidia-modeset"):
            with self.subTest(aliases=aliases):
                proc, calls = self.exercise_reload(aliases)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                calls = [line for line in proc.stdout.splitlines()
                         if line.startswith("bash tools/bind_dev_nodes.sh")]
                expected = []
                if aliases:
                    expected.append(["bash", "tools/bind_dev_nodes.sh", "--unbind", "--only"] + aliases.split())
                    expected.append(["bash", "tools/bind_dev_nodes.sh", "--bind", "--only"] + aliases.split())
                self.assertEqual([line.split() for line in calls], expected)


class TestBindDevNodesArguments(unittest.TestCase):
    def run_script(self, args, uvm_entry=None, node_names=(), unbind_success=False,
                   foreign_mount_ns=False, extra_env=None, container_marker=False):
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
            source = source.replace("/.dockerenv", f"{root}/.dockerenv").replace(
                "/run/.containerenv", f"{root}/run/.containerenv")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            for name in ("nvidiactl", *node_names):
                (root / "dev" / name).touch()
            if container_marker:
                (root / ".dockerenv").touch()
            if foreign_mount_ns:
                for pid in ("1", "self"):
                    (root / "proc" / pid / "ns").mkdir(parents=True)
                    (root / "proc" / pid / "ns" / "mnt").touch()
            log = root / "commands.log"
            for name in ("mountpoint", "mount", "umount", "mknod", "chmod", "rm", "rmdir",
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
            env.pop("NV_RS_BIND_ALLOW_NONHOST_NS", None)
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            env.update(extra_env or {})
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
            ["--bind", "--only", "../nvidia0"], ["--unbind", "--only", "nvidia01"],
            ["--bind", "--only", "nvidia0", "nvidia0"], ["--list-bound", "--only"],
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

    def test_bind_refuses_a_foreign_mount_namespace(self):
        proc, calls = self.run_script(["--bind"], foreign_mount_ns=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("not in the host mount namespace", proc.stderr)
        self.assertEqual(calls, "")
        proc, _ = self.run_script(["--bind"], foreign_mount_ns=True,
                                  extra_env={"NV_RS_BIND_ALLOW_NONHOST_NS": "1"})
        self.assertNotIn("not in the host mount namespace", proc.stderr)

    def test_bind_refuses_a_container_marker(self):
        proc, calls = self.run_script(["--bind"], container_marker=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("not in the host mount namespace", proc.stderr)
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

    def test_bind_enforces_nvidia_caps_modes(self):
        bash = shutil.which("bash")
        if bash is None or not Path("/dev/null").is_char_device():
            self.skipTest("bash or /dev/null char device not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys/module/nvidia_rs", "proc", "bin"):
                (root / name).mkdir(parents=True)
            (root / "dev/nvidia-rs-rmapi-ctl").symlink_to("/dev/null")
            (root / "proc/devices").write_text(
                "Character devices:\n195 nvidia-ctl\n195 nvidia-gpu\n235 nvidia-caps\n"
                "Block devices:\n"
            )
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            log = root / "commands.log"
            for name in ("mknod", "chmod", "mountpoint", "mount", "umount", "rm", "mkdir"):
                cmd = root / "bin" / name
                status = 1 if name == "mountpoint" else 0
                cmd.write_text(
                    '#!/bin/sh\n'
                    'printf "%s\\n" "${0##*/} $*" >> "$NODE_COMMAND_LOG"\n'
                    f'exit {status}\n'
                )
                cmd.chmod(0o755)
            for name in ("grep", "awk", "stat"):
                real = shutil.which(name)
                if real is None:
                    self.skipTest(f"{name} not available")
                (root / "bin" / name).symlink_to(real)
            env = os.environ.copy()
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            proc = subprocess.run(
                [bash, str(script), "--bind"],
                env=env, capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = log.read_text().splitlines()
            caps = f"{root}/dev/nvidia-caps"
            self.assertIn(f"mknod -m 400 {caps}/nvidia-cap1 c 235 1", lines)
            self.assertIn(f"chmod 400 {caps}/nvidia-cap1", lines)
            self.assertIn(f"mknod -m 444 {caps}/nvidia-cap2 c 235 2", lines)
            self.assertIn(f"chmod 444 {caps}/nvidia-cap2", lines)
            self.assertIn(f"mknod -m 400 {caps}/nvidia-cap4323 c 235 4323", lines)
            self.assertIn(f"chmod 400 {caps}/nvidia-cap4323", lines)


class TestSelectedDeviceAliases(unittest.TestCase):
    def exercise(self, args, mounted=(), missing=(), foreign=(), caps=False,
                 symlink_sources=(), mount_error=0, unmount_error=False, vanish_after_ctl=False,
                 modeset_entry=None, stock_modules=(), stale=None, stale_fs="0:5", rdev=None):
        real_stat = shutil.which("stat")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys", "proc", "bin"):
                (root / name).mkdir()
            if modeset_entry is not None:
                modules = root / "sys/module"
                (modules / "nvidia_rs_modeset").mkdir(parents=True)
                if modeset_entry == "stock":
                    (modules / "nvidia_modeset").mkdir()
                else:
                    (modules / modeset_entry).mkdir(exist_ok=True)
                    (modules / "nvidia_modeset").symlink_to(modeset_entry)
            for name in stock_modules:
                (root / "sys/module" / name).mkdir(parents=True, exist_ok=True)
            (root / "proc/devices").write_text("Character devices:\n246 nvidia-caps\n" if caps else "")
            sources = {"nvidiactl": "nvidia-rs-rmapi-ctl", "nvidia12": "nvidia-rs-rmapi-gpu12",
                       "nvidia-uvm": "nvidia-rs-uvm", "nvidia-modeset": "nvidia-rs-modeset"}
            for alias, src in sources.items():
                if alias not in missing:
                    (root / "dev" / src).write_text("source")
                dest = root / "dev" / alias
                if alias in mounted and alias not in foreign and alias not in (stale or {}):
                    dest.hardlink_to(root / "dev" / src)
                else:
                    dest.write_text("unrelated")
                if alias in symlink_sources:
                    source_path = root / "dev" / src
                    actual = source_path.with_name(src + ".real")
                    source_path.rename(actual)
                    source_path.symlink_to(actual.name)
            (root / "dev/nvidia0-backup").write_text("unrelated")
            # Stale aliases: the mount on the alias names its root (source) as the kernel prints it.
            if stale is not None:
                lines = [f"22 1 0:5 / {root}/dev rw,nosuid shared:2 - devtmpfs udev rw"]
                # A tuple of roots gives several records at one alias, in that order (an overmount).
                records = [(alias, mount_root) for alias, roots in stale.items()
                           for mount_root in ((roots,) if isinstance(roots, str) else roots)]
                for mount_id, (alias, mount_root) in enumerate(records, 30):
                    lines.append(f"{mount_id} 22 {stale_fs} {mount_root} {root}/dev/{alias} "
                                 "rw,nosuid shared:2 - devtmpfs udev rw")
                (root / "proc/self").mkdir()
                (root / "proc/self/mountinfo").write_text("\n".join(lines) + "\n")
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            # Regular files stand in for devices; actual inode comparisons remain unchanged.
            source = source.replace(" -c ", " -f ")
            script = root / "bind.sh"
            script.write_text(source)
            for name in ("mountpoint", "mount", "umount", "mknod", "chmod"):
                command = root / "bin" / name
                command.write_text(
                    "#!/bin/sh\n"
                    'printf "%s\\n" "${0##*/} $*" >> "$TEST_ROOT/calls"\n'
                    'if [ "${0##*/}" = mountpoint ]; then\n'
                    '  [ "$TEST_MOUNT_ERROR" -eq 0 ] || exit "$TEST_MOUNT_ERROR"\n'
                    '  for path do :; done\n'
                    '  case " $TEST_MOUNTS " in *" ${path##*/} "*) exit 0;; *) exit 32;; esac\n'
                    'fi\n'
                    'if [ "${0##*/}" = umount ] && [ "$TEST_UNMOUNT_ERROR" = 1 ]; then exit 1; fi\n'
                    'if [ "$TEST_VANISH" = 1 ] && [ "$0" = "$TEST_ROOT/bin/mount" ]; then\n'
                    '  case "$*" in */dev/nvidiactl) rm -f "$TEST_ROOT/dev/nvidia-rs-rmapi-gpu12" "$TEST_ROOT/dev/nvidia-rs-modeset";; esac\n'
                    'fi\n'
                )
                command.chmod(0o755)
            if rdev:
                # Regular files all report device 0:0; rdev gives an alias another "%t:%T" for stat.
                cases = "".join(f'  {alias}) echo {value}; exit 0;;\n' for alias, value in rdev.items())
                (root / "bin/stat").write_text("#!/bin/sh\nfor path do :; done\ncase \"${path##*/}\" in\n"
                                               f"{cases}esac\nexec {real_stat} \"$@\"\n")
                (root / "bin/stat").chmod(0o755)
            env = dict(os.environ, PATH=f"{root}/bin:{os.defpath}", TEST_ROOT=td,
                       TEST_MOUNTS=" ".join(mounted), TEST_MOUNT_ERROR=str(mount_error),
                       TEST_UNMOUNT_ERROR=str(int(unmount_error)), TEST_VANISH=str(int(vanish_after_ctl)))
            proc = subprocess.run(["bash", str(script), *args], env=env,
                                  capture_output=True, text=True, timeout=5)
            log = root / "calls"
            return proc, log.read_text().splitlines() if log.exists() else []

    def test_snapshot_ignores_unmounted_and_noncanonical_names(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12", "nvidia-modeset", "nvidia0-backup"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(proc.stdout.split()), {"nvidia12", "nvidia-modeset"})
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_foreign_mount_before_mutation(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12",), foreign=("nvidia12",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_symlinked_source_even_with_matching_inode(self):
        proc, calls = self.exercise(["--list-bound"], mounted=("nvidia12",), symlink_sources=("nvidia12",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_lists_alias_whose_own_source_was_deleted(self):
        # A raw rmmod deletes /dev/nvidia-rs-uvm but leaves the bind mount; after a reload udev makes a new node.
        for missing in (("nvidia-uvm",), ()):
            with self.subTest(source_missing=bool(missing)):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",), missing=missing,
                                            stale={"nvidia-uvm": "/nvidia-rs-uvm//deleted"})
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout.split(), ["nvidia-uvm"])
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_still_refuses_other_deleted_or_live_sources(self):
        for mount_root, fs in (("/nvidia-rs-rmapi-gpu12//deleted", "0:5"), ("/nvidia-uvm//deleted", "0:5"),
                               ("/nvidia-rs-uvm", "0:5"), ("/nvidia-rs-uvm//deleted", "0:99")):
            with self.subTest(root=mount_root, fs=fs):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",),
                                            stale={"nvidia-uvm": mount_root}, stale_fs=fs)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("refusing unrelated mount", proc.stderr)
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_snapshot_refuses_stale_record_hidden_by_another_mount(self):
        # Two records at the alias (an unrelated mount over or under our deleted node's bind): ambiguous, refused.
        for roots in (("/nvidia-rs-uvm//deleted", "/nvidia-uvm"), ("/nvidia-uvm", "/nvidia-rs-uvm//deleted"),
                      ("/nvidia-rs-uvm//deleted", "/nvidia-rs-uvm//deleted")):
            with self.subTest(roots=roots):
                proc, calls = self.exercise(["--list-bound"], mounted=("nvidia-uvm",),
                                            stale={"nvidia-uvm": roots})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("refusing unrelated mount", proc.stderr)
                self.assertEqual(proc.stdout, "")
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_stale_alias_with_the_live_device_number_is_kept_on_bind(self):
        # The stale mount still opens the live device: --bind leaves it, so a failed rebind cannot drop the alias.
        stale = {"nvidia-uvm": "/nvidia-rs-uvm//deleted"}
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls), calls)

    def test_stale_alias_is_replaced_on_bind_and_dropped_on_unbind(self):
        stale = {"nvidia-uvm": "/nvidia-rs-uvm//deleted"}
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale,
                                    rdev={"nvidia-uvm": "c3:1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        mutations = [line for line in calls if not line.startswith("mountpoint ")]
        self.assertEqual(len(mutations), 2, calls)
        self.assertTrue(mutations[0].startswith("umount ") and mutations[0].endswith("/dev/nvidia-uvm"), calls)
        command, src, dst = mutations[1].rsplit(" ", 2)
        self.assertEqual(command, "mount --bind", calls)
        self.assertTrue(src.endswith("/dev/nvidia-rs-uvm") and dst.endswith("/dev/nvidia-uvm"), calls)
        # A deleted node of the same name on another filesystem is not ours: --bind refuses the unrelated mount.
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale,
                                    stale_fs="0:99")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls), calls)
        proc, calls = self.exercise(["--unbind", "--only", "nvidia-uvm"], mounted=("nvidia-uvm",), stale=stale)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(any(line.startswith("umount ") and line.endswith("/dev/nvidia-uvm") for line in calls),
                        calls)

    def test_snapshot_reports_mountpoint_errors_without_mutation(self):
        for status in (1, 126):
            with self.subTest(status=status):
                proc, calls = self.exercise(["--list-bound"], mount_error=status)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(f"mountpoint exit {status}", proc.stderr)
                self.assertTrue(all(line.startswith("mountpoint ") for line in calls))

    def test_verified_gpu_alias_mounts_the_pinned_node_and_rejects_a_replacement(self):
        real_stat = shutil.which("stat")
        if real_stat is None:
            self.skipTest("requires stat")
        cases = [
            ("new mount", "none"), ("new mount", "before bind"), ("new mount", "during mount"),
            ("new mount", "source replaced"),
            ("owned mount", "none"), ("owned mount", "reuse"), ("owned mount", "stale dev"),
            ("native node", "none"), ("native node", "reuse"),
        ]
        for kind, race in cases:
            with self.subTest(kind=kind, race=race), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bdf = "0000:01:00.0"
                device = root / "sys/bus/pci/devices" / bdf
                device.mkdir(parents=True)
                binding = root / "sys/bus/pci/drivers/nvidia_rs" / bdf
                binding.parent.mkdir(parents=True)
                binding.symlink_to(device)
                node = root / "sys/class/misc/nvidia-rs-rmapi-gpu12"
                node.mkdir(parents=True)
                (node / "device").symlink_to(device)
                (node / "dev").write_text("10:99\n" if race == "stale dev" else "0:0\n")
                source = root / "dev/nvidia-rs-rmapi-gpu12"
                source.parent.mkdir()
                source.write_text("original")
                alias = root / "dev/nvidia12"
                (root / "proc").mkdir()
                devices = root / "proc/devices"
                devices.write_text("195 nvidia-ctl\n195 nvidia-gpu\n" if kind == "native node" else "")
                existing = kind != "new mount"
                if existing:
                    alias.hardlink_to(source)
                pci, misc = device.stat(), node.stat()
                record = f"{bdf} {pci.st_dev}:{pci.st_ino} 12 {misc.st_dev}:{misc.st_ino} pci"
                if race == "before bind":
                    device.rename(device.with_name("original"))
                    device.mkdir()

                script = root / "bind.sh"
                code = (REPO / "tools/bind_dev_nodes.sh").read_text()
                for name in ("dev", "sys", "proc"):
                    code = code.replace(f"/{name}/", f"{root}/{name}/")
                code = code.replace("/.dockerenv", f"{root}/.dockerenv")
                code = code.replace("/run/.containerenv", f"{root}/run/.containerenv")
                code = code.replace(f"{root}/proc/self/fd/", "/proc/self/fd/")
                script.write_text(code.replace(" -c ", " -f ").replace("stat.S_ISCHR", "stat.S_ISREG"))
                tools = root / "bin"
                tools.mkdir()
                wrappers = {
                    "replace-device": 'mv "$TEST_DEVICE" "$TEST_DEVICE.old" && mkdir "$TEST_DEVICE"\n',
                    "mountpoint": r'''
[ "$TEST_KIND" = "owned mount" ] || exit 32
[ "$TEST_RACE" != reuse ] || replace-device || exit
''',
                    "stat": r'''
if [ "$TEST_KIND" = "native node" ] && [ "$2" = "%t:%T" ]; then
    [ "$TEST_RACE" != reuse ] || replace-device || exit
    printf 'c3:c\n'
else
    exec "$TEST_REAL_STAT" "$@"
fi
''',
                    "mknod": "exit 2\n",
                    "mount": r'''
[ "$1 $2" = "--no-canonicalize --bind" ] || exit 2
if [ "$TEST_RACE" = "during mount" ]; then
    replace-device || exit
fi
if [ "$TEST_RACE" = "during mount" ] || [ "$TEST_RACE" = "source replaced" ]; then
    mv "$TEST_SOURCE" "$TEST_SOURCE.old" || exit
    printf replacement > "$TEST_SOURCE" || exit
fi
ln -Lf -- "$3" "$4" || exit
if [ "$TEST_RACE" = "source replaced" ]; then
    ln -- "$4" "$TEST_MOUNTED"
fi
''',
                    "umount": 'printf "%s\\n" "$1" > "$TEST_LOG"; rm -f "$1"; touch "$1"\n',
                }
                for name, body in wrappers.items():
                    wrapper = tools / name
                    wrapper.write_text("#!/bin/sh\n" + body)
                    wrapper.chmod(0o755)
                log = root / "unmounted"
                mounted_source = root / "mounted-source"
                env = dict(os.environ, PATH=f"{tools}:{os.defpath}", TEST_KIND=kind, TEST_RACE=race,
                           TEST_DEVICE=str(device), TEST_SOURCE=str(source), TEST_LOG=str(log),
                           TEST_MOUNTED=str(mounted_source), TEST_REAL_STAT=real_stat)
                proc = subprocess.run(["bash", str(script), "--bind", "--only", "--gpu-binding", record],
                                      env=env, capture_output=True, text=True, timeout=10)
                if race == "none":
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertTrue(alias.samefile(source))
                else:
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    if race == "source replaced":
                        self.assertTrue(mounted_source.samefile(source.with_suffix(".old")))
                    elif race == "stale dev":
                        self.assertIn("no longer matches the verified GPU node", proc.stderr)
                    else:
                        self.assertIn("verified GPU binding", proc.stderr)
                    self.assertEqual(alias.exists(), existing)
                    if existing:
                        self.assertTrue(alias.samefile(source))
                    self.assertEqual(log.exists(), race in ("during mount", "source replaced"))

    def test_selection_limits_bind_and_unbind(self):
        for mode in ("--bind", "--unbind"):
            with self.subTest(mode=mode):
                mounted = ("nvidia12", "nvidia-uvm") if mode == "--unbind" else ()
                proc, calls = self.exercise([mode, "--only", "nvidia12"], mounted=mounted)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                mutations = [line for line in calls if not line.startswith("mountpoint ")]
                self.assertEqual(len(mutations), 1, calls)
                self.assertTrue(mutations[0].endswith("/dev/nvidia12"), calls)
                self.assertNotIn("/dev/nvidia-uvm", "\n".join(calls))

    def test_selective_unbind_checks_the_current_mount_source(self):
        proc, calls = self.exercise(["--unbind", "--only", "nvidia12"],
                                    mounted=("nvidia12",), foreign=("nvidia12",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing unrelated mount", proc.stderr)
        self.assertTrue(all(line.startswith("mountpoint ") for line in calls), calls)

    def test_selective_unbind_stops_at_first_failure(self):
        proc, calls = self.exercise(["--unbind", "--only", "nvidiactl", "nvidia-uvm"],
                                    mounted=("nvidiactl", "nvidia-uvm"), unmount_error=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any(line.startswith("umount ") and line.endswith("/dev/nvidiactl") for line in calls))
        self.assertNotIn("/dev/nvidia-uvm", "\n".join(calls))

    def test_missing_selected_source_does_not_skip_healthy_alias(self):
        proc, calls = self.exercise(["--bind", "--only", "nvidiactl", "nvidia12"], missing=("nvidiactl",))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot restore selected alias nvidiactl", proc.stderr)
        self.assertTrue(any(line.startswith("mount --bind ") and line.endswith("/dev/nvidia12")
                            for line in calls), calls)

    def test_selected_source_disappearing_after_preflight_is_failure(self):
        for alias in ("nvidia12", "nvidia-modeset"):
            with self.subTest(alias=alias):
                proc, calls = self.exercise(["--bind", "--only", "nvidiactl", alias],
                                            vanish_after_ctl=True)
                self.assertNotEqual(proc.returncode, 0, calls)
                self.assertTrue(any(line.startswith("mount --bind ") and
                                    line.endswith("/dev/nvidiactl") for line in calls), calls)
                self.assertFalse(any(line.startswith("mount --bind ") and
                                     line.endswith("/dev/" + alias) for line in calls), calls)

    def test_selection_preserves_legacy_capability_provisioning(self):
        for aliases, count in (([], 0), (["nvidia12"], 0), (["nvidia-modeset"], 0),
                               (["nvidiactl"], 3), (["nvidia-uvm"], 3)):
            with self.subTest(aliases=aliases):
                proc, calls = self.exercise(["--bind", "--only", *aliases], caps=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                created = [line for line in calls if line.startswith("mknod ")]
                self.assertEqual(len(created), count, calls)
                self.assertTrue(all("/dev/nvidia-caps/nvidia-cap" in line for line in created), calls)

    def test_empty_selection_leaves_standard_aliases_untouched(self):
        for mode in ("--bind", "--unbind"):
            proc, calls = self.exercise([mode, "--only"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(calls, [])

    def test_hybrid_drm_allows_only_compatible_selected_aliases(self):
        driver = ("nvidia_drm",)
        proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], stock_modules=driver)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(any(line.startswith("mount --bind ") and line.endswith("/dev/nvidia-uvm")
                            for line in calls), calls)
        for stock in ("nvidia", "nvidia_uvm"):
            proc, calls = self.exercise(["--bind", "--only", "nvidia-uvm"], stock_modules=(*driver, stock))
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(calls, [])
        proc, calls = self.exercise(["--bind", "--only", "nvidia-modeset"],
                                    stock_modules=driver, modeset_entry="stock")
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(any(line.startswith("mount --bind ") for line in calls))

    def test_modeset_sysfs_compat_allows_bind_while_stock_blocks(self):
        for args in (["--bind", "--only", "nvidia-modeset"], ["--bind"]):
            with self.subTest(args=args, modeset_entry="nvidia_rs_modeset"):
                proc, calls = self.exercise(args, modeset_entry="nvidia_rs_modeset")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(any(line.startswith("mount --bind ") and
                                    line.endswith("/dev/nvidia-modeset") for line in calls), calls)
        proc, calls = self.exercise(["--bind", "--only", "nvidia-modeset"], modeset_entry="stock")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot restore selected alias nvidia-modeset", proc.stderr)
        self.assertFalse(any(line.endswith("/dev/nvidia-modeset") for line in calls), calls)

        proc, calls = self.exercise(["--bind"], modeset_entry="stock")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(any(line.endswith("/dev/nvidia-modeset") for line in calls), calls)


class TestExtractGv100Firmware(unittest.TestCase):
    def test_all_rejects_conflicting_pack_and_manifest_paths_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for out, manifest in (("gp104-runtime.fw", "gv100.json"),
                                  ("custom.fw", "gp100.fw"), ("custom.fw", "custom.fw")):
                with self.subTest(out=out, manifest=manifest):
                    pack = root / out
                    pack.write_bytes(b"existing pack")
                    proc = subprocess.run(
                        [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                         "--family", "all", "--out", str(pack), "--manifest", str(root / manifest),
                         "--rm-object", str(root / "missing-object")],
                        capture_output=True, text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("output path conflict", proc.stderr)
                    self.assertEqual(pack.read_bytes(), b"existing pack")
                    self.assertEqual(list(root.iterdir()), [pack])
                    pack.unlink()

    def test_all_rejects_implied_output_alias_of_rm_source(self):
        for alias in ("direct", "symlink", "hardlink", "directory-symlink"):
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                implied = root / "gp104-runtime.fw"
                source = implied if alias == "direct" else root / "rm-object"
                source.write_bytes(b"source")
                if alias == "symlink":
                    implied.symlink_to(source)
                if alias == "hardlink":
                    implied.hardlink_to(source)
                if alias == "directory-symlink":
                    directory = root / "inputs"
                    directory.mkdir()
                    implied.symlink_to(directory, target_is_directory=True)
                    (directory / "rm").symlink_to(source)
                    source = implied / "rm"
                before = set(root.iterdir())
                proc = subprocess.run(
                    [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                     "--family", "all", "--out", str(root / "gv100.fw"),
                     "--manifest", str(root / "manifest.json"), "--rm-object", str(source)],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("output path conflict", proc.stderr)
                self.assertEqual(set(root.iterdir()), before)
                self.assertEqual(source.read_bytes(), b"source")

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
