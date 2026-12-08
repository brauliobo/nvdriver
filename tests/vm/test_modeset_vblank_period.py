"""Check the standalone modeset's delayed-work period with public DRM timings."""

import ctypes
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <stdint.h>
#include <stddef.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct nv_rs_kms_head_state { struct { u32 htotal, vtotal, pixel_clock_khz, flags; } mode; };
static unsigned int test_hz;
#define HZ test_hz
#define READ_ONCE(v) (v)
#define DRM_MODE_FLAG_INTERLACE (1U << 4)
#define DRM_MODE_FLAG_DBLSCAN (1U << 5)
#define max_t(t, a, b) ((t)(a) > (t)(b) ? (t)(a) : (t)(b))
#define msecs_to_jiffies(ms) (((ms) * HZ + 999UL) / 1000UL)
#define div_u64(n, d) ((n) / (d))
#define div64_u64(n, d) ((n) / (d))
"""
WRAPPER = """
unsigned long run(u32 hz, u32 htotal, u32 vtotal, u32 clock, u32 flags) {
    struct nv_rs_kms_head_state hs = {{htotal, vtotal, clock, flags}};
    test_hz = hz;
    return kms_vblank_delay_jiffies(&hs);
}
"""


class VblankPeriodTests(unittest.TestCase):
    def test_cta_fields_and_kernel_timer_resolution(self):
        source = SOURCE.read_text()
        start = source.index("static unsigned long kms_vblank_delay_jiffies(")
        end = source.index("\n}", start) + 2
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "period.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", lib], input=MOCK + source[start:end] + WRAPPER,
                           text=True, check=True)
            run = ctypes.CDLL(str(lib)).run
            run.argtypes = [ctypes.c_uint32] * 5
            run.restype = ctypes.c_ulong
            # CTA VIC 32, 33, 16, 5, 63, 1, plus double-scan and sub-tick periods.
            modes = [(2750, 1125, 74250, 0, 24), (2640, 1125, 74250, 0, 25),
                     (2200, 1125, 148500, 0, 60), (2200, 1125, 74250, 16, 60),
                     (2200, 1125, 297000, 0, 120), (800, 525, 25175, 0, Fraction(25175, 420)),
                     (2200, 1125, 148500, 32, 30), (1000, 1000, 1200000, 0, 1200)]
            for hz in (100, 250, 300, 1000):
                for h, v, clock, flags, refresh in modes:
                    with self.subTest(hz=hz, refresh=refresh, flags=flags):
                        expected = int(Fraction(hz, 1) / refresh + Fraction(1, 2))
                        self.assertEqual(run(hz, h, v, clock, flags), max(1, expected))
                for missing in [(0, 1125, 148500), (2200, 0, 148500), (2200, 1125, 0)]:
                    self.assertEqual(run(hz, *missing, 0), (16 * hz + 999) // 1000)
