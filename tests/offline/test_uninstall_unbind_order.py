"""Run the real uninstaller in private namespaces with no host devices/services.

Only shell ordering is tested. The fake operations do not establish that a GPU
can actually be unbound or that kernel references are released.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CORE = 'nvidia_rs'
MODULES = ['nvidia_rs_drm', 'nvidia_rs_modeset', 'nvidia_rs_peermem',
           'nvidia_rs_modeset_bridge', 'nvidia_rs_uvm_bridge', CORE]
HOOKS = r'''
lsmod() {
    if [ "$FAIL_INITIAL_LSMOD" = 1 ] && [ ! -e /work/lsmod-seen ]; then
        touch /work/lsmod-seen
        return 1
    fi
    cat /work/modules
}
systemctl() { return 0; }
mountpoint() { return 1; }
dkms() { return 0; }
sudo() {
    case "$1" in
        systemctl) printf 'service:%s\n' "$*" >> /work/events ;;
        fuser)
            if [ "$3" = /dev/null ]; then [ "$FUSER_MISSING" != 1 ]
            elif [ "$FUSER_STOCK_RM" = 1 ]; then
                for node in "${@:3}"; do
                    case "$node" in /dev/nvidiactl|'/dev/nvidia*') return 0 ;; esac
                done
                return 1
            elif [ "$FUSER_LATE" = 1 ]; then grep -q '^unbind:' /work/events
            else [ "$FUSER_BUSY" = 1 ]; fi ;;
        tee)
            local bdf; read -r bdf
            case "$2" in
                /sys/bus/pci/drivers/nvidia_rs/unbind)
                    printf 'unbind:%s\n' "$bdf" >> /work/events
                    [ "$FAIL_UNBIND" != 1 ] && [ "$FAIL_UNBIND" != "$bdf" ] ;;
                /sys/bus/pci/drivers/nvidia_rs/bind)
                    printf 'bind:%s\n' "$bdf" >> /work/events
                    [ "$FAIL_BIND" != 1 ] ;;
                *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
            esac ;;
        rmmod)
            printf 'rmmod:%s\n' "$2" >> /work/events
            [ "$FAIL_RMMOD" != "$2" ] ;;
        rm)
            case "$*" in
                "rm -f -- /dev/nvidia"[012]) command "$@" ;;
                *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
            esac ;;
        rmdir) return 0 ;;
        udevadm) return 0 ;;
        *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
    esac
}
'''

def sandbox_works():
    bwrap = shutil.which('bwrap')
    if not bwrap:
        return False
    # Hosts that block unprivileged user namespaces have bwrap but cannot use it.
    probe = subprocess.run([bwrap, '--unshare-all', '--ro-bind', '/usr', '/usr',
                            '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
                            '--symlink', 'usr/lib64', '/lib64', '/usr/bin/true'],
                           capture_output=True)
    return probe.returncode == 0

# An installed nvdriver lives under these paths; empty them so the script finds nothing to remove.
INSTALL_DIRS = [d for d in ('/usr/lib/modules', '/usr/local/sbin', '/usr/lib/firmware')
                if os.path.isdir(d)]

@unittest.skipUnless(sandbox_works(), 'requires bubblewrap and unprivileged user namespaces')
class UninstallUnbindOrder(unittest.TestCase):
    def exercise(self, modules=MODULES, devices=('0000:01:00.0', '0000:02:00.0'),
                 unload='1', fail_unbind='0', fail_rmmod='', dangling=False,
                 fuser_busy='0', fail_bind='0', fuser_missing='0', fuser_late='0',
                 stop_persistenced=None, fail_initial_lsmod='0', compat_chardev=None,
                 fuser_stock_rm='0', stock_state='Live', stock_bound=True,
                 check_placeholders=False):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            driver = work / 'sys/bus/pci/drivers/nvidia_rs'
            driver.mkdir(parents=True)
            (work / 'etc').mkdir()
            (work / 'proc-modules').write_text(
                f'nvidia 4096 0 - {stock_state} 0x0\n' if 'nvidia' in modules else '')
            if 'nvidia' in modules and stock_bound:
                (work / 'sys/bus/pci/drivers/nvidia/0000:04:00.0').mkdir(parents=True)
            if compat_chardev is not None:
                params = work / 'sys/module/nvidia_rs/parameters'
                params.mkdir(parents=True)
                (params / 'compat_chardev_major').write_text(compat_chardev + '\n')
            for bdf in devices:
                (driver / bdf).mkdir()
            # Similar-looking names and a stale symlink must not be unbound.
            (driver / 'module').mkdir()
            (driver / 'unbind').touch()
            if dangling:
                (driver / '0000:03:00.0').symlink_to('/missing-device')
            (work / 'modules').write_text(''.join(f'{m} 4096 2\n' for m in modules))
            (work / 'hooks.sh').write_text(HOOKS)
            (work / 'events').touch()
            shutil.copyfile(ROOT / 'uninstall.sh', work / 'uninstall.sh')
            entrypoint = '/work/uninstall.sh'
            if check_placeholders:
                (work / 'placeholder-case.sh').write_text(
                    'printf "keep me\n" > /dev/nvidia0\n'
                    ': > /dev/nvidia1\n'
                    'ln -s nvidia0 /dev/nvidia2\n'
                    'bash /work/uninstall.sh || exit $?\n'
                    '[ "$(cat /dev/nvidia0)" = "keep me" ] || exit 90\n'
                    '[ ! -e /dev/nvidia1 ] || exit 91\n'
                    '[ -L /dev/nvidia2 ] || exit 92\n')
                entrypoint = '/work/placeholder-case.sh'
            command = [shutil.which('bwrap'), '--unshare-all', '--die-with-parent',
                       '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr',
                       *[a for d in INSTALL_DIRS for a in ('--tmpfs', d)],
                       '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/sbin', '/sbin',
                       '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
                       '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
                       '--ro-bind', str(work / 'proc-modules'), '/proc/modules',
                       '--bind', str(work), '/work', '--ro-bind', str(work / 'sys'), '/sys',
                       '--ro-bind', str(work / 'etc'), '/etc', '--chdir', '/work',
                       '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
                       '--setenv', 'BASH_ENV', '/work/hooks.sh',
                       '--setenv', 'UNLOAD', unload,
                       '--setenv', 'FAIL_INITIAL_LSMOD', fail_initial_lsmod,
                       '--setenv', 'FAIL_UNBIND', fail_unbind,
                       '--setenv', 'FAIL_RMMOD', fail_rmmod,
                       '--setenv', 'FUSER_BUSY', fuser_busy,
                       '--setenv', 'FUSER_STOCK_RM', fuser_stock_rm,
                       '--setenv', 'FAIL_BIND', fail_bind,
                       '--setenv', 'FUSER_MISSING', fuser_missing,
                       '--setenv', 'FUSER_LATE', fuser_late,
                       '/bin/bash', entrypoint]
            proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
            events = (work / 'events').read_text().splitlines()
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse([e for e in events if e.startswith('unexpected:')], events)
            if stop_persistenced is not None:
                stops = events.count('service:systemctl stop nvidia-persistenced')
                self.assertEqual(stops, int(stop_persistenced), events)
            operations = [e for e in events if e.startswith(('unbind:', 'bind:', 'rmmod:'))]
            return operations, proc.stderr

    def test_cleanup_removes_only_empty_regular_placeholders(self):
        self.exercise(modules=[], devices=(), check_placeholders=True)

    def test_every_bound_gpu_is_unbound_before_core_removal(self):
        ops, _ = self.exercise()
        self.assertEqual(ops, [f'rmmod:{m}' for m in MODULES[:-1]] +
                         ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])

    def test_no_bound_gpu_still_removes_core(self):
        ops, _ = self.exercise(modules=[CORE], devices=())
        self.assertEqual(ops, ['rmmod:nvidia_rs'])

    def test_unload_opt_out_does_not_unbind_or_remove_modules(self):
        ops, _ = self.exercise(unload='0', stop_persistenced=False)
        self.assertEqual(ops, [])

    def test_absent_core_does_not_unbind_devices(self):
        ops, _ = self.exercise(modules=['nvidia_rs_drm', 'nvidia'])
        self.assertEqual(ops, ['rmmod:nvidia_rs_drm'])

    def test_stock_only_preserves_persistence_service(self):
        self.exercise(modules=['nvidia'], stop_persistenced=False)

    def test_coexistence_preserves_persistence_service(self):
        self.exercise(modules=[CORE, 'nvidia'], stop_persistenced=False)

    def test_coexistence_with_open_clients_leaves_gpus_bound(self):
        ops, stderr = self.exercise(modules=[CORE, 'nvidia'], fuser_busy='1',
                                    stop_persistenced=False)
        self.assertEqual(ops, [])
        self.assertIn('nvidia_rs has open clients', stderr)

    def test_stock_holder_does_not_block_private_nvdriver_unload(self):
        ops, stderr = self.exercise(modules=[CORE, 'nvidia'], devices=(),
                                    compat_chardev='N', fuser_stock_rm='1',
                                    stop_persistenced=False)
        self.assertEqual(ops, ['rmmod:nvidia_rs'])
        self.assertNotIn('nvidia_rs has open clients', stderr)

    def test_private_nvdriver_holder_still_blocks_mixed_driver_unload(self):
        ops, stderr = self.exercise(modules=[CORE, 'nvidia'], compat_chardev='N',
                                    fuser_busy='1', stop_persistenced=False)
        self.assertEqual(ops, [])
        self.assertIn('nvidia_rs has open clients', stderr)

    def test_mixed_driver_unload_keeps_broad_check_when_stock_ownership_is_unconfirmed(self):
        for state, bound in (('Loading', True), ('Live', False)):
            with self.subTest(state=state, bound=bound):
                ops, stderr = self.exercise(modules=[CORE, 'nvidia'], compat_chardev='N',
                                            fuser_stock_rm='1', stop_persistenced=False,
                                            stock_state=state, stock_bound=bound)
                self.assertEqual(ops, [])
                self.assertIn('nvidia_rs has open clients', stderr)

    def test_mixed_driver_unload_keeps_broad_check_when_compat_is_possible(self):
        for compat in ('Y', None):
            with self.subTest(compat=compat):
                ops, stderr = self.exercise(modules=[CORE, 'nvidia'], compat_chardev=compat,
                                            fuser_stock_rm='1', stop_persistenced=False)
                self.assertEqual(ops, [])
                self.assertIn('nvidia_rs has open clients', stderr)

    def test_nvdriver_only_stops_persistence_service(self):
        self.exercise(modules=[CORE, 'nvidia_uvm'], stop_persistenced=True)

    def test_initial_lsmod_failure_preserves_persistence_and_continues(self):
        ops, _ = self.exercise(modules=[CORE], devices=(), stop_persistenced=False,
                               fail_initial_lsmod='1')
        self.assertEqual(ops, ['rmmod:nvidia_rs'])

    def test_failed_unbind_still_attempts_remaining_devices_and_removal(self):
        ops, _ = self.exercise(modules=[CORE], fail_unbind='1')
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])

    def test_failed_removal_keeps_reference_count_diagnostic(self):
        ops, stderr = self.exercise(modules=[CORE], fail_rmmod=CORE)
        self.assertIn('rmmod:nvidia_rs', ops)
        self.assertIn('cat /sys/module/nvidia_rs/refcnt', stderr)

    def test_failed_removal_rebinds_the_unbound_gpus(self):
        ops, _ = self.exercise(modules=[CORE], fail_rmmod=CORE)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs',
                               'bind:0000:01:00.0', 'bind:0000:02:00.0'])

    def test_partial_unbind_rebinds_only_the_gpus_it_unbound(self):
        ops, _ = self.exercise(modules=[CORE], fail_unbind='0000:02:00.0', fail_rmmod=CORE)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs',
                               'bind:0000:01:00.0'])

    def test_failed_rebind_names_the_gpu_and_the_command(self):
        _, stderr = self.exercise(modules=[CORE], fail_rmmod=CORE, fail_bind='1')
        for bdf in ('0000:01:00.0', '0000:02:00.0'):
            self.assertIn(f'echo {bdf} | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind', stderr)

    def test_open_clients_leave_gpus_bound_and_core_loaded(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_busy='1')
        self.assertEqual(ops, [])
        self.assertIn('nvidia_rs has open clients', stderr)

    def test_missing_client_scanner_leaves_gpus_bound_and_core_loaded(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_missing='1')
        self.assertEqual(ops, [])
        self.assertIn('fuser is missing or cannot see open files', stderr)

    def test_client_opening_after_the_check_is_named(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_late='1')
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])
        self.assertIn('opened a GPU node during uninstall and has lost its GPU', stderr)

    def test_no_late_client_warning_without_one(self):
        _, stderr = self.exercise(modules=[CORE])
        self.assertNotIn('has lost its GPU', stderr)

    def test_dangling_device_entry_is_not_unbound(self):
        ops, _ = self.exercise(modules=[CORE], devices=('0000:01:00.0',), dangling=True)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'rmmod:nvidia_rs'])

if __name__ == '__main__':
    unittest.main()
