"""CUDA driver transfer benchmark, callable without importing PyTorch."""
import ctypes as C
from contextlib import ExitStack, contextmanager
from functools import partial
import time

from cuda_driver_api import COPY_SIGNATURES, DEVICE_PTR, HOST_PTR, MEMORY_SIGNATURES, SIZE
from cuda_driver_api import bind as bind_entrypoints, call

MIB = 1024 * 1024


def bind(cuda, include_queued):
    signatures = {
        **MEMORY_SIGNATURES,
        "cuMemAllocHost_v2": (C.POINTER(HOST_PTR), SIZE),
        "cuMemFreeHost": (HOST_PTR,),
        "cuMemsetD32_v2": (DEVICE_PTR, C.c_uint32, SIZE),
        "cuMemcpyDtoD_v2": (DEVICE_PTR, DEVICE_PTR, SIZE),
    }
    if include_queued:
        signatures.update({
            "cuStreamCreate": (C.POINTER(HOST_PTR), C.c_uint),
            "cuStreamDestroy_v2": (HOST_PTR,),
            "cuStreamSynchronize": (HOST_PTR,),
            **{name + "Async_v2": (*args, HOST_PTR) for name, args in COPY_SIGNATURES.items()},
        })
    bind_entrypoints(cuda, signatures)


@contextmanager
def drained_scope(cuda, *owners):
    with ExitStack() as release:
        needs_drain = False

        def set_work_pending(pending):
            nonlocal needs_drain
            needs_drain = pending

        try:
            yield release, set_work_pending
        finally:
            if needs_drain:
                try:
                    call(cuda.cuCtxSynchronize)
                except BaseException:
                    # Queued work may still reference the allocations.
                    release.pop_all()
                    for owner in owners:
                        owner.pop_all()
                    raise


def measure(copy, synchronize, warmup, iterations, traffic_bytes):
    for _ in range(warmup):
        copy()
    synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        copy()
    synchronize()
    return round(traffic_bytes * iterations / (time.perf_counter() - started) / 1e9, 2)


def verify_device_words(cuda, address, size, expected):
    word = C.c_uint32()
    for offset in (0, size - C.sizeof(word)):
        call(cuda.cuMemcpyDtoH_v2, C.byref(word), address + offset, C.sizeof(word))
        if word.value != expected:
            raise RuntimeError("CUDA transfer produced incorrect device data")


def fill_device(cuda, device, value, size, owner):
    with drained_scope(cuda, owner) as (_, set_work_pending):
        set_work_pending(True)
        call(cuda.cuMemsetD32_v2, device, value, size // 4)
        call(cuda.cuCtxSynchronize)
        set_work_pending(False)


def bench_host_copies(cuda, device, host, size, set_work_pending, stream=None):
    C.memset(host, 0xA5, size)
    if stream is None:
        h2d = partial(call, cuda.cuMemcpyHtoD_v2, device, host, size)
        d2h = partial(call, cuda.cuMemcpyDtoH_v2, host, device, size)
        synchronize = partial(call, cuda.cuCtxSynchronize)
    else:
        h2d = partial(call, cuda.cuMemcpyHtoDAsync_v2, device, host, size, stream)
        d2h = partial(call, cuda.cuMemcpyDtoHAsync_v2, host, device, size, stream)
        synchronize = partial(call, cuda.cuStreamSynchronize, stream)
    set_work_pending(True)
    h2d_gbps = measure(h2d, synchronize, 2, 10, size)
    verify_device_words(cuda, device, size, 0xA5A5A5A5)
    C.memset(host, 0x5A, size)
    d2h_gbps = measure(d2h, synchronize, 2, 10, size)
    set_work_pending(False)
    for offset in (0, size - C.sizeof(C.c_uint32)):
        if C.c_uint32.from_address(host.value + offset).value != 0xA5A5A5A5:
            raise RuntimeError("CUDA transfer produced incorrect host data")
    return h2d_gbps, d2h_gbps


def bench_pcie_and_d2d(*, include_queued=False, d2d_bytes=512 * MIB, pcie_bytes=256 * MIB):
    """Measure transfers in the caller's current CUDA context.

    A failed context drain defers cleanup to process teardown, since queued
    work can still reference the allocations.
    """
    if not 4 <= pcie_bytes <= d2d_bytes <= SIZE(-1).value or d2d_bytes % 4 or pcie_bytes % 4:
        raise ValueError("transfer sizes must fit size_t and be multiples of four, with PCIe size at most D2D size")
    cuda = C.CDLL("libcuda.so.1")
    bind(cuda, include_queued)
    src, dst, host = DEVICE_PTR(), DEVICE_PTR(), HOST_PTR()
    with ExitStack() as release_source, ExitStack() as release_host:
        call(cuda.cuMemAlloc_v2, C.byref(src), d2d_bytes)
        release_source.callback(call, cuda.cuMemFree_v2, src)
        fill_device(cuda, src, 0x12345678, d2d_bytes, release_source)
        with ExitStack() as release_destination:
            call(cuda.cuMemAlloc_v2, C.byref(dst), d2d_bytes)
            release_destination.callback(call, cuda.cuMemFree_v2, dst)
            fill_device(cuda, dst, 0, d2d_bytes, release_destination)
            with drained_scope(cuda, release_source, release_destination) as (_, set_work_pending):
                set_work_pending(True)
                copy = partial(call, cuda.cuMemcpyDtoD_v2, dst, src, d2d_bytes)
                d2d = measure(copy, partial(call, cuda.cuCtxSynchronize), 3, 20, 2 * d2d_bytes)
                set_work_pending(False)
                verify_device_words(cuda, dst.value, d2d_bytes, 0x12345678)

        call(cuda.cuMemAllocHost_v2, C.byref(host), pcie_bytes)
        release_host.callback(call, cuda.cuMemFreeHost, host)
        with drained_scope(cuda, release_source, release_host) as (_, set_work_pending):
            h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending)
        report = {"hbm_d2d_gbps": d2d, "pcie_h2d_gbps": h2d, "pcie_d2h_gbps": d2h}

        if include_queued:
            # Reset only the device buffer so the queued H2D check detects no-op copies.
            fill_device(cuda, src, 0, pcie_bytes, release_source)
            with drained_scope(cuda, release_source, release_host) as (release, set_work_pending):
                stream = HOST_PTR()
                call(cuda.cuStreamCreate, C.byref(stream), 1)
                release.callback(call, cuda.cuStreamDestroy_v2, stream)
                h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending, stream)
                report.update(pcie_h2d_queued_gbps=h2d, pcie_d2h_queued_gbps=d2h)
        return report
