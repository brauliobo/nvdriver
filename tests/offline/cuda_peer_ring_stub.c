/* CPU implementation of the CUDA calls used by cuda_p2p_cyclic_read_stress. */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

int cuInit(unsigned flags) { return flags != 0; }
int cuDeviceGetCount(int *count) { *count = 2; return 0; }
int cuDeviceGet(int *device, int ordinal) { *device = ordinal; return 0; }
int cuCtxCreate_v2(void **ctx, unsigned flags, int device) {
    *ctx = (void *)(uintptr_t)(device + 1);
    return flags != 0;
}
int cuCtxSetCurrent(void *ctx) { return ctx == NULL; }
int cuCtxDestroy_v2(void *ctx) { return ctx == NULL; }
int cuCtxSynchronize(void) { return 0; }
int cuModuleLoadData(void **module, const void *source) { *module = (void *)source; return 0; }
int cuModuleGetFunction(void **function, void *module, const char *name) {
    *function = module;
    return strcmp(name, "p2p_cyclic_read") != 0;
}
int cuModuleUnload(void *module) { return module == NULL; }
int cuMemAlloc_v2(uint64_t *dev, size_t size) { *dev = (uintptr_t)calloc(1, size); return *dev == 0; }
int cuMemFree_v2(uint64_t dev) { free((void *)(uintptr_t)dev); return 0; }
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t n) { memcpy((void *)(uintptr_t)dst, src, n); return 0; }
int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t n) { memcpy(dst, (void *)(uintptr_t)src, n); return 0; }
int cuDeviceCanAccessPeer(int *can, int dev, int peer) {
    *can = dev != peer && (dev == 0 ? !getenv("MISSING_FORWARD_LINK") : !getenv("MISSING_RETURN_LINK"));
    return getenv("QUERY_ERROR") ? 101 : 0;
}
int cuCtxEnablePeerAccess(void *peer, unsigned flags) {
    return getenv("ENABLE_ERROR") ? 704 : (peer == NULL || flags != 0);
}
int cuCtxDisablePeerAccess(void *peer) { return peer == NULL; }
int cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                   unsigned bz, unsigned shared, void *stream, void **args, void **extra) {
    (void)fn; (void)gy; (void)gz; (void)by; (void)bz; (void)shared; (void)stream; (void)extra;
    const uint32_t *src = (const uint32_t *)(uintptr_t)*(uint64_t *)args[0];
    uint32_t *dst = (uint32_t *)(uintptr_t)*(uint64_t *)args[1];
    uint32_t mask = *(uint32_t *)args[2], n = *(uint32_t *)args[3];
    fprintf(stderr, "ring kernel launched\n");
    for (uint32_t i = 0; i < n && i < gx * bx; i++) dst[i] = src[i] ^ mask;
    return 0;
}
