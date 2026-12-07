#!/usr/bin/env python3
"""Minimal CUDA driver-API workload: init, context, alloc, H2D, D2H, free, destroy.

Run under tools/ioctl_capture/capture_stock.sh so the ioctl sequence is recorded.
"""
from contextlib import ExitStack
import ctypes as C
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_driver_api import DEVICE_PTR, HOST_PTR, MEMORY_SIGNATURES, bind, call


def logged(function, *args):
    call(function, *args)
    print(f"{function.__name__}: 0", flush=True)


def _bind_cuda(cuda):
    bind(cuda, {
        **MEMORY_SIGNATURES,
        "cuInit": (C.c_uint,),
        "cuDeviceGet": (C.POINTER(C.c_int), C.c_int),
        "cuCtxCreate_v2": (C.POINTER(HOST_PTR), C.c_uint, C.c_int),
        "cuCtxDestroy_v2": (HOST_PTR,),
    })
    return cuda


def run(cuda):
    _bind_cuda(cuda)
    logged(cuda.cuInit, 0)
    device = C.c_int()
    logged(cuda.cuDeviceGet, C.byref(device), 0)
    context = HOST_PTR()
    pointer = DEVICE_PTR()
    with ExitStack() as release:
        call(cuda.cuCtxCreate_v2, C.byref(context), 0, device)
        release.callback(logged, cuda.cuCtxDestroy_v2, context)
        print("cuCtxCreate_v2: 0", flush=True)
        call(cuda.cuMemAlloc_v2, C.byref(pointer), 1 << 20)
        release.callback(logged, cuda.cuMemFree_v2, pointer)
        print("cuMemAlloc_v2: 0", flush=True)

        payload = bytes(range(256)) * 16
        received = C.create_string_buffer(len(payload))
        logged(cuda.cuMemcpyHtoD_v2, pointer, payload, len(payload))
        logged(cuda.cuMemcpyDtoH_v2, received, pointer, len(payload))
        logged(cuda.cuCtxSynchronize)
        matched = received.raw == payload
        print("roundtrip_match", matched, flush=True)
        if not matched:
            raise RuntimeError("CUDA round trip returned different bytes")


def main():
    try:
        run(C.CDLL("libcuda.so.1"))
    except (AttributeError, OSError, RuntimeError) as error:
        # ExitStack still attempts context teardown when an earlier step fails.
        chain = []
        while error is not None:
            chain.append(str(error))
            error = error.__context__
        print("\n".join(reversed(chain)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
