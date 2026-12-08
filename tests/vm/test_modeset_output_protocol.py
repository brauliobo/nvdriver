"""Verify the standalone modeset's link selection against mocked OR_GET_INFO replies."""

from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
MOCK = r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;
enum { NV_RS_KMS_CONN_DP=1, NV_RS_KMS_CONN_HDMI=2, NV_RS_KMS_CONN_EDP=3, NV_RS_KMS_CONN_DVI=4 };
#define NV_KMS_H_DISP_COMMON 1
#define NV0073_CMD_SPECIFIC_OR_GET_INFO 0x0073028bU
struct nv_rs_kms_device { u32 h_client; };
static u32 protocol, query_rc, dp_calls, hdmi_calls, frl_calls;
static u32 kms_rm_control(u32 client, u32 object, u32 cmd, u8 *p, u32 len) {
    u32 sor_type = 2;
    assert(client && object && cmd == NV0073_CMD_SPECIFIC_OR_GET_INFO && len == 56);
    memcpy(p + 0x0c, &sor_type, 4);
    memcpy(p + 0x10, &protocol, 4);
    return query_rc;
}
#define kms_train_dp_link_gsp(...) (dp_calls++, true)
#define kms_enable_hdmi_gsp(...) ((void)hdmi_calls++)
#define kms_train_hdmi_frl_gsp(...) (frl_calls++, true)
'''
CASES = r'''
int main(void) {
    for (u32 port = NV_RS_KMS_CONN_DP; port <= NV_RS_KMS_CONN_EDP; port += 2) {
        const u32 wire[] = {1, 2, 5, 8, 9}; /* single/dual TMDS, then DP A and B */
        for (u32 i = 0; i < 5; i++) {
            protocol = wire[i]; dp_calls = hdmi_calls = frl_calls = 0;
            assert(setup_link(port, 148500000));
            assert(dp_calls == (i >= 3) && hdmi_calls == 0 && frl_calls == 0);
        }
    }
    protocol = 1; dp_calls = hdmi_calls = frl_calls = 0;
    assert(setup_link(NV_RS_KMS_CONN_HDMI, 148500000));
    assert(hdmi_calls == 1 && frl_calls == 0 && dp_calls == 0);
    assert(setup_link(NV_RS_KMS_CONN_HDMI, 800000000));
    assert(hdmi_calls == 2 && frl_calls == 1 && dp_calls == 0);
    assert(setup_link(NV_RS_KMS_CONN_DVI, 148500000) && dp_calls == 0);
    query_rc = 1;
    assert(setup_link(NV_RS_KMS_CONN_DP, 148500000) && dp_calls == 1);
}
'''


class OutputProtocolTests(unittest.TestCase):
    def test_selected_transport_controls_dp_training(self):
        source = SOURCE.read_text()
        def function(prefix):
            start = source.index(prefix)
            return source[start:source.index("\n}", start) + 2]
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_SOR_PROTO_"))
        start = source.index("sor_proto = kms_query_or_protocol_gsp(")
        end = source.index("if (!link_ok)", start)
        dispatch = r'''
static bool setup_link(u32 port, u64 tmds_hz) {
    struct nv_rs_kms_device device = {1}, *dev = &device;
    struct { u32 connector_type, dpy_id; } params = {port, 4}, *commit = &params;
    u32 sor_proto;
    bool link_ok = true;
''' + source[start:end] + "return link_ok; }"
        parts = (MOCK, defines, function("static u32 kms_sor_protocol_for_conn("),
                 function("static u32 kms_query_or_protocol_gsp("), dispatch, CASES)
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input="\n".join(parts), text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True)
