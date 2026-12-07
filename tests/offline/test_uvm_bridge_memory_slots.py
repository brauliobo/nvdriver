import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


BRIDGE = Path(__file__).resolve().parents[2] / "kernel-open/uvm_bridge/uvm_bridge.c"


class BridgeMemorySlotsTest(unittest.TestCase):
    def test_void_free_releases_all_bridge_slots(self):
        source = BRIDGE.read_text()
        items = (
            r"#define NV_RS_BRIDGE_MAX_MEM_ALLOCS[^\n]+",
            r"struct nv_rs_bridge_mem \{.*?\n\};",
            r"static struct nv_rs_bridge_mem g_bridge_mems\[.*?;",
            r"static int bridge_mem_insert\(.*?\n\}",
            r"static void bridge_mem_remove\(.*?\n\}",
            r"void nvUvmInterfaceMemoryFree\(.*?\n\}",
        )
        bridge = "\n".join(re.search(item, source, re.S).group() for item in items)
        fixture = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>

typedef uint64_t u64, UvmGpuPointer, uvmGpuAddressSpaceHandle;
#define h2u(x) (x)
#define mutex_lock(x) ((void)0)
#define mutex_unlock(x) ((void)0)

static unsigned frees;
static void nv_rs_uvm_iface_memory_free(u64 vas, u64 va)
{
    assert(vas == 1 && va != 0);
    ++frees;
}
static void kvfree(void *ptr) { free(ptr); }
static void free_pages_exact(void *ptr, size_t size) { assert(size); free(ptr); }
"""
        main = r"""
int main(void)
{
    for (int round = 0; round < 2; ++round) {
        for (u64 i = 1; i <= NV_RS_BRIDGE_MAX_MEM_ALLOCS; ++i) {
            void *ptr = malloc(1);
            assert(ptr && bridge_mem_insert(1, i, ptr, 1, false) == 0);
        }
        for (u64 i = 1; i <= NV_RS_BRIDGE_MAX_MEM_ALLOCS; ++i)
            nvUvmInterfaceMemoryFree(1, i);
    }
    assert(frees == 2 * NV_RS_BRIDGE_MAX_MEM_ALLOCS);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bridge-slots.c"
            binary = src.with_suffix("")
            src.write_text(fixture + bridge + main)
            subprocess.run(
                [os.environ.get("CC", "cc"), "-Wall", "-Wextra", "-Werror", src, "-o", binary],
                check=True,
            )
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    unittest.main()
