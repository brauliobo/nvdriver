"""Exercise the media probe's actual selection path without a GPU or CUDA."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'tools/cuda_nvdec_nvenc_bitstream_parity.c'
STUB = r'''
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int cuInit(unsigned flags) { (void)flags; return 0; }
int cuDeviceGet(int *dev, int ordinal) {
    fprintf(stderr, "ordinal:%d\n", ordinal); *dev = 0; return 0;
}
#ifndef MISSING_BDF
int cuDeviceGetByPCIBusId(int *dev, const char *bdf) {
    fprintf(stderr, "requested:%s\n", bdf);
    if (getenv("FAIL_LOOKUP")) return 101;
    *dev = 7; return 0;
}
#endif
#ifndef MISSING_READBACK
int cuDeviceGetPCIBusId(char *buf, int len, int dev) {
    if (getenv("FAIL_READBACK")) return 101;
    const char *bdf = getenv("WRONG_READBACK") ? "0000:01:00.0" :
                      (dev == 7 ? "0000:0A:00.0" : "0000:01:00.0");
    snprintf(buf, len, "%s", bdf); return 0;
}
#endif
int cuDeviceGetName(char *buf, int len, int dev) {
    (void)dev; snprintf(buf, len, "mock GPU"); return 0;
}
int cuCtxCreate_v2(void **ctx, unsigned flags, int dev) {
    (void)flags; fprintf(stderr, "context:%d\n", dev);
    if (getenv("PRESET_TEST")) { *ctx = (void *)1; return 0; }
    return 999;
}
int cuCtxDestroy_v2(void *ctx) { (void)ctx; return 0; }
int cuMemcpyDtoH_v2(void *dst, unsigned long long src, size_t n) {
    (void)dst; (void)src; (void)n; abort();
}
'''


class MediaSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.bin = cls.root / 'probe'
        subprocess.run(['cc', '-O2', '-Wall', '-Wextra', '-Werror', str(SOURCE), '-ldl', '-o', str(cls.bin)], check=True)
        stub = cls.root / 'mock.c'
        stub.write_text(STUB)
        for name, defs in [('full', []), ('missing_lookup', ['-DMISSING_BDF']), ('missing_readback', ['-DMISSING_READBACK'])]:
            target = cls.root / name
            target.mkdir()
            subprocess.run(['cc', '-shared', '-fPIC', '-Wall', '-Wextra', '-Werror', *defs, str(stub), '-o', str(target / 'libcuda.so.1')], check=True)

    def invoke(self, *args, variant='full', flags=()):
        env = {**os.environ, 'LD_LIBRARY_PATH': str(self.root / variant)}
        for name in ('FAIL_LOOKUP', 'FAIL_READBACK', 'WRONG_READBACK'):
            env.pop(name, None)
        env.pop('LD_PRELOAD', None)
        for name in flags:
            env[name] = '1'
        return subprocess.run([str(self.bin), *args], env=env, capture_output=True, text=True, timeout=5)

    def test_decoder_sequence_matches_the_encoded_format(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "media-format"
            fixture = Path(__file__).with_name("media_bitstream_format.c")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-Wall", "-Wextra",
                            str(fixture), "-ldl", "-o", str(out)], check=True)
            result = subprocess.run([str(out)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_explicit_target_and_codec_order(self):
        for args in [('--pci-bdf', '0000:0a:00.0'), ('--hevc', '--pci-bdf', '0000:0a:00.0'), ('--pci-bdf', '0000:0a:00.0', '--hevc')]:
            with self.subTest(args=args):
                r = self.invoke(*args)
                self.assertEqual(r.returncode, 1)
                self.assertIn('requested:0000:0a:00.0', r.stderr)
                self.assertIn('context:7', r.stderr)
                self.assertNotIn('ordinal:', r.stderr)
                self.assertEqual(json.loads(r.stdout)['error'], 'cuda_init')

    def test_lookup_and_readback_fail_closed(self):
        for variant, flags in [('missing_lookup', ()), ('missing_readback', ()), ('full', ('FAIL_LOOKUP',)), ('full', ('FAIL_READBACK',)), ('full', ('WRONG_READBACK',))]:
            with self.subTest(variant=variant, flags=flags):
                r = self.invoke('--pci-bdf', '0000:0a:00.0', variant=variant, flags=flags)
                self.assertEqual(r.returncode, 1)
                self.assertEqual(json.loads(r.stdout)['error'], 'cuda_device_selection')
                self.assertNotIn('ordinal:', r.stderr)
                self.assertNotIn('context:', r.stderr)

    def test_nvenc_dimension_capabilities_match_the_sdk(self):
        # The numeric ABI is defined by NV_ENC_CAPS in nvEncodeAPI.h (Video Codec SDK 12.2).
        source = self.root / "dimension_ids.c"
        probe = ROOT / "tools/cuda_nvdec_nvenc_nvlink_parity.c"
        source.write_text(f"""#define main probe_main
#include "{probe}"
#undef main
int main(void) {{
    printf("%d %d %d %d", NV_ENC_CAPS_WIDTH_MIN, NV_ENC_CAPS_HEIGHT_MIN,
           NV_ENC_CAPS_WIDTH_MAX, NV_ENC_CAPS_HEIGHT_MAX);
    return 0;
}}
""")
        binary = self.root / "dimension_ids"
        subprocess.run(["cc", "-O2", str(source), "-ldl", "-o", str(binary)], check=True)
        self.assertEqual(subprocess.check_output([str(binary)], text=True), "45 46 16 17")

    def test_legacy_ordinal_compatibility(self):
        for args in [(), ('--hevc',)]:
            r = self.invoke(*args, variant='missing_readback')
            self.assertEqual(r.returncode, 1)
            self.assertIn('ordinal:0', r.stderr)
            self.assertIn('context:0', r.stderr)

    def test_invalid_args_fail_before_cuda(self):
        for args in [('--pci-bdf',), ('--pci-bdf', '00:01.0'), ('--pci-bdf', '0000:00:20.0'), ('--pci-bdf', '0000:00:01.8'), ('--pci-bdf', '0000:00:0g.0'), ('--hevc', '--hevc'), ('--pci-bdf', '0000:0a:00.0', '--pci-bdf', '0000:0a:00.0')]:
            with self.subTest(args=args):
                r = self.invoke(*args)
                self.assertEqual(r.returncode, 2)
                self.assertNotIn('ordinal:', r.stderr)
                self.assertNotIn('context:', r.stderr)
                self.assertNotIn('requested:', r.stderr)

    def test_sdk_11_1_preset_version_is_accepted_by_both_queries(self):
        lib = self.root / "full/libnvidia-encode.so.1"
        stub = Path(__file__).with_name("media_preset_stub.c")
        subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", str(stub),
                        "-ldl", "-o", str(lib)], check=True)
        (lib.parent / "libnvcuvid.so.1").symlink_to(lib.name)
        for flags in [("PRESET_TEST",), ("PRESET_TEST", "LEGACY_PRESET")]:
            with self.subTest(flags=flags):
                result = self.invoke(variant="full", flags=flags)
                report = json.loads(result.stdout)["nvenc"]
                self.assertEqual(report["preset_rc"], 0)
                self.assertEqual(report["init_rc"], 8)  # stub stops at encoder initialization

if __name__ == '__main__':
    unittest.main()
