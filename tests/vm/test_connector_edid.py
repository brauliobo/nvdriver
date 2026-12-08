"""Exercise the DRM connector's EDID reprobe callback with both kernel helper APIs."""

from pathlib import Path
import subprocess
import tempfile
import unittest


DRM_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MOCK = r"""
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
#define NV_RS_KMS_EDID_MAX_BYTES 256
#define GFP_KERNEL 0
struct nv_rs_drm_device { void *kms_dev; };
struct drm_connector { struct nv_rs_drm_device *dev; int blob; };
struct nv_rs_drm_connector { struct drm_connector base; struct { u32 dpy_id; } info; };
#define to_nv_conn(c) ((struct nv_rs_drm_connector *)(c))
#define to_nv_drm_dev(d) (d)

static int marker = 42, mode_count = 3, read_error, alloc_fails, preferred_fallback;
static u32 length = 128;
#define kzalloc(n, flags) (alloc_fails ? NULL : calloc(1, (n)))
#define kfree free
static int get_edid(void *dev, u32 id, u8 *buf, u32 capacity, u32 *len)
{
    *len = length;
    buf[0] = marker;
    return read_error;
}
static struct { int (*get_edid)(void *, u32, u8 *, u32, u32 *); } nv_kms = { get_edid };

#ifdef NV_RS_HAVE_DRM_EDID_READ_CUSTOM
struct drm_edid { u8 bytes[128]; };
static const struct drm_edid *drm_edid_read_custom(struct drm_connector *c,
        int (*read_block)(void *, u8 *, unsigned int, size_t), void *ctx)
{
    static struct drm_edid edid;
    return read_block(ctx, edid.bytes, 0, sizeof(edid.bytes)) ? NULL : &edid;
}
#define drm_edid_connector_update(c, e) ((c)->blob = (e) ? ((const struct drm_edid *)(e))->bytes[0] : 0)
#define drm_edid_connector_add_modes(c) mode_count
#define drm_edid_free(e) ((void)(e))
#else
struct edid { u8 bytes[128]; };
#define drm_connector_update_edid_property(c, e) ((c)->blob = (e) ? ((const struct edid *)(e))->bytes[0] : 0)
#define drm_add_edid_modes(c, e) mode_count
#endif
#define drm_add_modes_noedid(c, w, h) ((w) == 1920 && (h) == 1080 ? 2 : 0)
#define drm_set_preferred_mode(c, w, h) (preferred_fallback = (w) == 1920 && (h) == 1080)
"""

CASES = r"""
static void check(struct drm_connector *c, int modes, int blob, int fallback)
{
    preferred_fallback = 0;
    assert(nv_rs_conn_get_modes(c) == modes);
    assert(c->blob == blob);
    assert(preferred_fallback == fallback);
}

int main(void)
{
    struct nv_rs_drm_device dev = { .kms_dev = (void *)1 };
    struct nv_rs_drm_connector out = { .base.dev = &dev };
    struct drm_connector *c = &out.base;

    check(c, 3, 42, 0);
    read_error = -EIO;
    check(c, 2, 0, 1);
    read_error = 0;
    marker = 43;
    check(c, 3, 43, 0);
    length = 64;
    check(c, 2, 0, 1);
    length = 128;
    mode_count = 0; /* A real EDID may have no usable modes. */
    check(c, 2, 43, 1);
    alloc_fails = 1;
    check(c, 2, 0, 1);
    alloc_fails = 0;
    mode_count = 3;
    check(c, 3, 43, 0);
    dev.kms_dev = NULL;
    check(c, 2, 0, 1);
    return 0;
}
"""


class ConnectorEdidTest(unittest.TestCase):
    def test_reprobe(self):
        source = DRM_SOURCE.read_text()
        start = source.index("#ifdef NV_RS_HAVE_DRM_EDID_READ_CUSTOM\nstruct nv_rs_edid_ctx")
        end = source.index("\n}\n", source.index("static int nv_rs_conn_get_modes(", start)) + 3
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            for flags in ([], ["-DNV_RS_HAVE_DRM_EDID_READ_CUSTOM"]):
                with self.subTest(flags=flags):
                    subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", *flags,
                                    "-x", "c", "-", "-o", str(probe)],
                                   input=MOCK + source[start:end] + CASES, text=True, check=True)
                    subprocess.run([probe], cwd=tmp, check=True)


if __name__ == "__main__":
    unittest.main()
