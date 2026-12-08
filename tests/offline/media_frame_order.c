/* Feed software NV12 surfaces through the media workload's display callback. */
#define main media_probe_main
#include "../../tools/cuda_nvdec_nvenc_bitstream_parity.c"
#undef main

#define PITCH (FRAME_W + 32)
static uint8_t surface[PITCH * FRAME_H * 3 / 2];
static CUresult map_frame(CUvideodecoder dec, int index, unsigned long long *ptr, unsigned int *pitch,
                          CUVIDPROCPARAMS_L *params) {
    (void)dec; (void)index; (void)params;
    *ptr = (uintptr_t)surface;
    *pitch = PITCH;
    return 0;
}
static CUresult unmap_frame(CUvideodecoder dec, unsigned long long ptr) { (void)dec; (void)ptr; return 0; }
static CUresult read_surface(void *dst, unsigned long long src, size_t size) {
    memcpy(dst, (const void *)(uintptr_t)src, size);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    DecodeState state = {.dec = (void *)1, .p_mapFrame = map_frame, .p_unmapFrame = unmap_frame,
                         .width = FRAME_W, .height = FRAME_H};
    g_cuMemcpyDtoH = read_surface;
    CUVIDPARSERDISPINFO_L display = {.progressive_frame = 1};
    for (unsigned int i = 0; i < NUM_FRAMES; ++i) {
        memset(surface, 0x7f, sizeof(surface));
        if (strcmp(argv[1], "stdin") == 0) {
            for (unsigned int y = 0; y < FRAME_H * 3 / 2; ++y) {
                if (fread(surface + y * PITCH, 1, FRAME_W, stdin) != FRAME_W) return 2;
            }
        } else if (strcmp(argv[1], "flat") != 0) {
            unsigned int source = i;
            if (strcmp(argv[1], "repeat") == 0 && i == 2) source = 1;
            if (strcmp(argv[1], "swap") == 0 && (i == 1 || i == 2)) source = 3 - i;
            fill_synthetic_nv12(surface, PITCH, FRAME_W, FRAME_H, source);
        }
        if (!cb_display(&state, &display)) return 1;
    }
    return state.disp_count == NUM_FRAMES ? 0 : 2;
}
