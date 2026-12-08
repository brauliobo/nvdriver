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


class IpcDriver:
    """CPU stand-in for a driver that stages both pageable HtoD transfers."""

    def __init__(self, *, producer_ready=False, fail=None):
        self.fail = fail
        self.calls = []
        self.producer = [0xBEEF0000 + i for i in range(1024)]
        self.pending_input = not producer_ready
        self.memory = self.producer.copy() if producer_ready else [0] * 1024
        self.staged = None

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == self.fail:
                return 37
            if name in ("cuCtxCreate_v2", "cuIpcOpenMemHandle_v2", "cuIpcOpenEventHandle"):
                args[0]._obj.value = 1
            elif name == "cuEventSynchronize" and self.pending_input:
                self.memory[:] = self.producer
                self.pending_input = False
            elif name == "cuMemcpyDtoH_v2":
                args[0][:] = self.memory
            elif name == "cuMemcpyHtoD_v2":
                self.staged = list(args[1])
            elif name == "cuCtxSynchronize":
                self.memory[:] = self.staged
                self.staged = None
            return 0

        call.__name__ = name
        return call


class CudaIpcOrderTests(unittest.TestCase):
    def run_child(self, driver, optimization):
        matrix = load_matrix(optimization)
        q = Queue()
        with patch.object(matrix, "_find_lib", return_value=driver):
            matrix._ipc_child(bytes(64), bytes(64), q)
        return q.get_nowait()

    def test_round_trip_waits_for_both_pageable_uploads(self):
        for optimization in (0, 1):
            for producer_ready in (False, True):
                with self.subTest(optimization=optimization, producer_ready=producer_ready):
                    driver = IpcDriver(producer_ready=producer_ready)
                    self.assertEqual(self.run_child(driver, optimization), ("OK", "mem_and_event_ipc_ok"))
                    self.assertEqual(driver.memory, [0xFEED0000 + i for i in range(1024)])
                    self.assertLess(
                        driver.calls.index("cuCtxSynchronize"), driver.calls.index("cuIpcCloseMemHandle")
                    )

    def test_failed_wait_cannot_touch_shared_data_and_releases_imports(self):
        for optimization in (0, 1):
            for fail in ("cuIpcOpenEventHandle", "cuEventSynchronize"):
                with self.subTest(optimization=optimization, fail=fail):
                    driver = IpcDriver(producer_ready=True, fail=fail)
                    self.assertEqual(self.run_child(driver, optimization), ("ERR", f"{fail}=37"))
                    self.assertNotIn("cuMemcpyDtoH_v2", driver.calls)
                    self.assertNotIn("cuMemcpyHtoD_v2", driver.calls)
                    self.assertIn("cuIpcCloseMemHandle", driver.calls)
                    self.assertEqual(
                        driver.calls.count("cuEventDestroy_v2"), int(fail == "cuEventSynchronize")
                    )
                    self.assertEqual(driver.calls[-1], "cuCtxDestroy_v2")

    def test_response_completion_error_reaches_parent(self):
        for optimization in (0, 1):
            with self.subTest(optimization=optimization):
                driver = IpcDriver(producer_ready=True, fail="cuCtxSynchronize")
                self.assertEqual(self.run_child(driver, optimization), ("ERR", "cuCtxSynchronize=37"))
                self.assertIn("cuIpcCloseMemHandle", driver.calls)
                self.assertIn("cuEventDestroy_v2", driver.calls)
                self.assertEqual(driver.calls[-1], "cuCtxDestroy_v2")


if __name__ == "__main__":
    unittest.main()
