/* CPU-only NVENC preset API for test_media_exact_device.py. */
#define main media_probe_main
#include "../../tools/cuda_nvdec_nvenc_bitstream_parity.c"
#undef main

static NVENCSTATUS open_encoder(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_L *params, void **encoder) {
    *encoder = params->device;
    return 0;
}

static NVENCSTATUS check_preset(void *encoder, NV_GUID codec, NV_GUID preset, NV_ENC_PRESET_CONFIG_L *cfg) {
    (void)encoder; (void)codec; (void)preset;
    /* NV_ENC_PRESET_CONFIG_VER and NV_ENC_CONFIG_VER from Video Codec SDK 11.1. */
    return cfg->version == 0xf104000bu && cfg->presetCfg.version == 0xf107000bu ? 0 : 15;
}

static NVENCSTATUS check_extended(void *enc, NV_GUID codec, NV_GUID preset, uint32_t tuning,
                                  NV_ENC_PRESET_CONFIG_L *cfg) {
    (void)tuning;
    return check_preset(enc, codec, preset, cfg);
}

static NVENCSTATUS stop_after_preset(void *encoder, NV_ENC_INITIALIZE_PARAMS_L *params) {
    (void)encoder; (void)params;
    return 8;
}

static NVENCSTATUS destroy_encoder(void *encoder) { (void)encoder; return 0; }

NVENCSTATUS NvEncodeAPICreateInstance(NV_ENCODE_API_FUNCTION_LIST_L *fl) {
    /* The probe checks the remaining slots before opening a session. */
    for (unsigned int i = 0; i < 40; ++i) fl->fn[i] = abort;
    fl->fn[FN_OPEN_ENCODE_SESSION_EX] = open_encoder;
    fl->fn[FN_INITIALIZE_ENCODER] = stop_after_preset;
    fl->fn[FN_DESTROY_ENCODER] = destroy_encoder;
    fl->fn[FN_GET_ENCODE_PRESET_CONFIG_EX] = getenv("LEGACY_PRESET") ? NULL : check_extended;
    fl->fn[FN_GET_ENCODE_PRESET_CONFIG] = getenv("LEGACY_PRESET") ? check_preset : NULL;
    return 0;
}
