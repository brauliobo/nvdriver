#!/usr/bin/env python3
"""Offline unit tests for benchmark, parity, arch-gate, and register-sampling tools."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    with mock.patch.object(sys, "path", [str(path.parent), *sys.path]):
        spec.loader.exec_module(mod)
    return mod


class TestArchGate(unittest.TestCase):
    def setUp(self):
        self.mod = _load_tool("arch_gate")

    def test_valid_gv100_and_blackwell_decode(self):
        res = self.mod.from_inventory({"000a00": "140100a1"}, expect_arch=0x14, forbid_impl=0xb)
        self.assertTrue(res["passed"])
        self.assertEqual(res["family"], "Volta")

    def test_rejects_bus_error_and_malformed_values(self):
        for bad in ("ffffffff", "00000000", "badf1234", "not-hex", "100000000"):
            res = self.mod.from_inventory({"000a00": bad})
            self.assertFalse(res["passed"], f"expected failure for {bad!r}")
            self.assertIn("reason", res)
        res = self.mod.from_inventory({"000a00": 123})
        self.assertFalse(res["passed"])

    def test_cli_handles_missing_and_corrupt_report(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/arch_gate.py"), "/nonexistent/report.json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        data = json.loads(proc.stdout)
        self.assertFalse(data["passed"])


class TestLlamaAndPerfBench(unittest.TestCase):
    def test_perf_bench_skips_missing_llama_cleanly(self):
        mod = _load_tool("perf_bench")
        with tempfile.TemporaryDirectory() as td:
            env = {
                "LLAMA_BENCH": str(Path(td) / "missing-bench"),
                "LLAMA_MODEL": str(Path(td) / "missing-model.gguf"),
                "LLAMA_REQUIRED": "",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                out = mod.bench_llama_cpp()
                self.assertIn("llama_skipped", out)

    def test_perf_bench_requires_both_requested_llama_workloads(self):
        mod = _load_tool("perf_bench")
        prompt = {"n_prompt": 512, "n_gen": 0, "avg_ts": 123.456}
        generation = {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.678}
        short_prompt = dict(prompt, n_prompt=64, avg_ts=99)
        short_generation = dict(generation, n_gen=16, avg_ts=88)
        asset = Path(__file__)
        with mock.patch.object(mod, "resolve_llama_paths", return_value=(asset, asset, "")), \
             mock.patch.object(mod.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps([generation, prompt, short_prompt, short_generation])
            self.assertEqual(mod.bench_llama_cpp(), {"llama_pp512_tps": 123.46, "llama_tg128_tps": 45.68})
            for rows in ([], [prompt], [generation], [short_prompt, short_generation]):
                with self.subTest(rows=rows):
                    run.return_value.stdout = json.dumps(rows)
                    with self.assertRaisesRegex(RuntimeError, "missing"):
                        mod.bench_llama_cpp()

    def test_perf_bench_resolves_relative_override_paths(self):
        mod = _load_tool("perf_bench")
        with mock.patch.dict(
            os.environ,
            {"LLAMA_BENCH": "./llama-bench", "LLAMA_MODEL": "./model.gguf"},
            clear=False,
        ):
            bin_path, model_path, _ = mod.resolve_llama_paths()
            self.assertTrue(bin_path.is_absolute())
            self.assertTrue(model_path.is_absolute())
            self.assertEqual(bin_path, Path("./llama-bench").resolve())
            self.assertEqual(model_path, Path("./model.gguf").resolve())

    def test_llama_parity_requires_cuda_model_offload(self):
        mod = _load_tool("llama_cpp_parity")
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "llama-completion"
            model = Path(td) / "model.gguf"
            binary.touch()
            model.touch()
            cuda = "load_tensors:        CUDA2 model buffer size =   68.25 MiB"
            offload = "load_tensors: offloaded 25/25 layers to GPU"
            for log, expected in (
                ("ggml_cuda_init: found 0 CUDA devices", False),
                ("load_tensors: offloaded 0/25 layers to GPU\n" + cuda, False),
                (offload + "\nload_tensors: CUDA_Host model buffer size = 68.25 MiB", False),
                (offload + "\nload_tensors: CUDA2 model buffer size = 0.00 MiB", False),
                (offload + "\n" + cuda, True),
            ):
                with self.subTest(log=log):
                    result = subprocess.CompletedProcess([], 0, "A complete deterministic answer.", log)
                    with (mock.patch.object(mod, "resolve_llama_paths", return_value=(binary, model, "")),
                          mock.patch.object(mod.subprocess, "run", return_value=result),
                          mock.patch("builtins.print") as output):
                        rc = mod.main()
                    self.assertEqual(rc, 0 if expected else 1)
                    self.assertIs(json.loads(output.call_args.args[0])["passed"], expected)

    def test_llama_parity_emits_json_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["LLAMA_COMPLETION"] = str(Path(td) / "missing-completion")
            env["LLAMA_MODEL"] = str(Path(td) / "missing-model.gguf")
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/llama_cpp_parity.py")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertFalse(payload["passed"])
            self.assertIn("not found", payload["error"])

    def test_sample_gpu_registers_validates_args(self):
        mod = _load_tool("sample_gpu_registers")
        with self.assertRaises(SystemExit):
            mod.parse_args(["--pci", "0000:01:00.0", "--seconds", "0"])
        with self.assertRaises(SystemExit):
            mod.parse_args(["--pci", "0000:01:00.0", "--distinct", "0"])
        args = mod.parse_args(["--pci", "0000:01:00.0", "--seconds", "1.5", "--distinct", "4"])
        self.assertEqual(args.distinct, 4)

    def test_syntax_clean_across_all_five_tools(self):
        for rel in (
            "tools/perf_bench.py",
            "tools/llama_cpp_parity.py",
            "tools/pytorch_nccl_cudnn_parity.py",
            "tools/arch_gate.py",
            "tools/sample_gpu_registers.py",
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(REPO / rel)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"py_compile failed for {rel}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
