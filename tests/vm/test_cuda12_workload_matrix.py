"""Exercise CUDA matrix verdicts in both Python modes with CPU-only libraries."""

import contextlib
import io
from pathlib import Path
from queue import Queue
import types
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "tools/vm/cuda12_workload_matrix.py"


class FakeLibrary:
    def __init__(self, status=0, product=0.0):
        self.status = status
        self.product = product
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == "cudaMemcpy" and args[-1] == 2:
                args[0][0] = self.product
            return self.status

        call.__name__ = name
        return call


def load_matrix(optimization):
    module = types.ModuleType("cuda12_workload_matrix")
    exec(compile(SCRIPT.read_bytes(), str(SCRIPT), "exec", optimize=optimization), module.__dict__)
    return module


class CudaMatrixTests(unittest.TestCase):
    def setUp(self):
        loader = patch("ctypes.CDLL")
        self.load_library = loader.start()
        self.addCleanup(loader.stop)

    def test_child_workers_stop_at_failed_cuda_calls(self):
        for optimization in (0, 1):
            with self.subTest(optimization=optimization):
                lib = FakeLibrary(status=37)
                self.load_library.return_value = lib
                matrix = load_matrix(optimization)
                q = Queue()
                matrix._mp_worker(0, q)
                matrix._ipc_child(bytes(64), bytes(64), q)
                self.assertTrue(q.get_nowait()[1].startswith("ERR"))
                self.assertEqual(q.get_nowait()[0], "ERR")
                self.assertEqual(lib.calls, ["cudaSetDevice", "cuInit"])

    def test_cublas_worker_validates_the_copied_product(self):
        for optimization in (0, 1):
            for product in (0.0, 256.0):
                with self.subTest(optimization=optimization, product=product):
                    self.load_library.return_value = FakeLibrary(product=product)
                    matrix = load_matrix(optimization)
                    q = Queue()
                    matrix._mp_worker(0, q)
                    result = q.get_nowait()
                    if product == 256.0:
                        self.assertEqual(result, (0, "OK", 256.0))
                    else:
                        self.assertIn("ERR", result[1])

    def test_matrix_reports_failed_api_calls_and_child_results(self):
        for optimization in (0, 1):
            with self.subTest(optimization=optimization):
                lib = FakeLibrary(status=37)
                lib.cudaSetDevice = lambda device: 0
                matrix = load_matrix(optimization)

                def find_lib(name):
                    if Path(name).name.startswith("libggml"):
                        raise OSError("optional GGML library unavailable")
                    return lib

                self.load_library.side_effect = find_lib
                processes = Mock()
                processes.Process.return_value.is_alive.return_value = False
                processes.Process.return_value.exitcode = 0
                processes.Queue.return_value.get.return_value = (0, "ERR:worker failed", 0.0)
                output = io.StringIO()
                with (
                    patch.object(matrix.multiprocessing, "get_context", return_value=processes),
                    contextlib.redirect_stdout(output),
                ):
                    self.assertEqual(matrix.main(), 1)
                report = output.getvalue()
                self.assertIn("WORKLOAD_FAIL cuda_malloc_async", report)
                self.assertIn("WORKLOAD_FAIL multiprocess_4x_cublas worker 0: ERR:worker failed", report)
                self.assertIn("WORKLOAD_FAIL ggml_cuda_and_nvml", report)
                self.assertNotIn("WORKLOAD_PASS", report)


if __name__ == "__main__":
    unittest.main()
