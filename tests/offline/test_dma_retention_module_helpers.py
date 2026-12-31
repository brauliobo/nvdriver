"""Offline unit tests for the sysfs/policy foundation helpers in tools/dma_retention_module.sh."""
import os, subprocess, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tools" / "dma_retention_module.sh"


class DmaRetentionModuleHelpersTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sysfs, self.bin_dir = self.tmp / "sys" / "module", self.tmp / "bin"
        for d in (self.sysfs, self.bin_dir):
            d.mkdir(parents=True)
        self.base_env = {
            **os.environ, "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "NVDRIVER_SYSFS_MODULE_ROOT": str(self.sysfs),
        }

    def tearDown(self):
        self._tmp.cleanup()

    def run_sh(self, script, extra_env=None):
        env = {**self.base_env, **(extra_env or {})}
        cmd = f'set -eu\n. "{HELPER}"\n{script}'
        return subprocess.run(["sh", "-c", cmd], env=env, text=True, capture_output=True)

    def write_stub(self, name, body):
        path = self.bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return path

    def test_sysfs_parameters_refcount_and_core_id(self):
        ret_mod = self.sysfs / "nvidia_rs_dma_retention"
        (ret_mod / "parameters").mkdir(parents=True)
        (ret_mod / "refcnt").write_text("0\n")
        (ret_mod / "parameters" / "retained_dma_flr").write_text("0000:b3:00.0\n")
        (ret_mod / "parameters" / "sriov_reveal_armed").write_text("1\n")
        (ret_mod / "parameters" / "null_param").write_text("(null)\n")
        core_mod = self.sysfs / "nvidia_rs" / "parameters"
        core_mod.mkdir(parents=True)
        (core_mod / "activation_id").write_text("deadbeef\n")

        snap = self.tmp / "snap"
        snap.mkdir()
        (snap / "parameter.stale").write_text("old\n")
        res = self.run_sh(
            f'retention_has_refcount 0 && activation_core_has_id deadbeef && '
            f'save_module_parameters nvidia_rs_dma_retention "{snap}" && '
            f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention && '
            f'with_saved_module_parameters "{snap}" "" "extra=1" printf "%s\\n"'
        )
        self.assertEqual((res.returncode, res.stdout.splitlines()), (0, ["retained_dma_flr=0000:b3:00.0", "extra=1"]), res.stderr)
        self.assertFalse((snap / "parameter.stale").exists())
        empty = self.tmp / "empty"; empty.mkdir()
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{empty}" unloaded_mod').returncode, 0)
        self.assertNotEqual(self.run_sh(f'save_module_parameters missing_mod "{snap}"').returncode, 0)
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{self.tmp}/no-snap" nvidia_rs_dma_retention').returncode, 0)
        self.assertEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:00:00.0"').returncode, 0)
        self.assertEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention "retained_dma_flr=0000:00:00.0" "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        (ret_mod / "parameters" / "retained_dma_flr").write_text("0000:00:00.0\n")
        self.assertNotEqual(self.run_sh(f'saved_module_parameters_match "{snap}" nvidia_rs_dma_retention').returncode, 0)
        self.write_stub("sudo", 'case "$*" in *secret*) exit 1;; esac; exec "$@"')
        (ret_mod / "parameters" / "secret").write_text("1\n")
        self.assertNotEqual(self.run_sh(f'activation_via_sudo=1 save_module_parameters nvidia_rs_dma_retention "{snap}"').returncode, 0)
        self.assertEqual(self.run_sh("retention_has_refcount 1").returncode, 2)
        self.assertEqual(self.run_sh("require_loaded_module_build_id nvidia_rs").returncode, 2)
        payload = self.tmp / "boot-payload"
        payload.write_text("# nvdriver desktop boot payload v1\n")
        self.assertEqual(self.run_sh(f'desktop_boot_uses_module_payload "{payload}"').returncode, 0)

    def test_configured_and_apply_retention_policy(self):
        self.write_stub("modprobe", 'echo "options nvidia-rs-dma-retention retained-dma-flr=\\"0000:b3:00.0\\""')
        res = self.run_sh("configured_retention_policy")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "retained_dma_flr=0000:b3:00.0"), res.stderr)
        for bad, msg in (("retained_dma_flr=not-a-bdf", "requires a PCI address"), ("retained_dma_flr=0000:b3:20.0", "requires a PCI address"), ("unknown_opt=1", "unsupported DMA retention option")):
            r = self.run_sh(f'configured_retention_policy "{bad}"')
            self.assertNotEqual(r.returncode, 0, bad); self.assertIn(msg, r.stderr)
        param = self.sysfs / "nvidia_rs_dma_retention" / "parameters" / "retained_dma_flr"
        param.parent.mkdir(parents=True)
        param.write_text("0000:b3:00.0\n")
        self.assertEqual(self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"').returncode, 0)
        for bad in ("other=1", "retained_dma_flr", "retained_dma_flr=invalid", "retained_dma_flr=0000:b3:20.0"):
            self.assertNotEqual(self.run_sh(f'apply_retention_policy "{bad}"').returncode, 0, bad)
        param.write_text("0000:00:00.0\n")
        sudo_log = self.tmp / "sudo.log"
        self.write_stub("sudo", f'printf "%s\\n" "$*" >> "{sudo_log}"; exec "$@"')
        changed = self.run_sh('activation_via_sudo=1 apply_retention_policy "retained_dma_flr=0000:b3:00.0"')
        self.assertEqual((changed.returncode, param.read_bytes().rstrip(b"\0")), (0, b"0000:b3:00.0"), changed.stderr)
        self.assertIn(f"tee {param}", sudo_log.read_text())
        param.write_text("0000:00:00.0\n")
        self.write_stub("tee", "cat >/dev/null")
        self.assertNotEqual(self.run_sh('apply_retention_policy "retained_dma_flr=0000:b3:00.0"').returncode, 0)


if __name__ == "__main__":
    unittest.main()
