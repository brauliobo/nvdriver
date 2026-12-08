import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


BRIDGE = Path(__file__).resolve().parents[2] / "kernel-open/uvm_bridge/uvm_bridge.c"


class BridgeMemorySlotsTest(unittest.TestCase):
    def run_bridge_fixture(self, items, fixture, main):
        source = BRIDGE.read_text()
        bridge = "\n".join(re.search(item, source, re.S).group() for item in items)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bridge-slots.c"
            binary = src.with_suffix("")
            src.write_text(fixture + bridge + main)
            subprocess.run(
                [os.environ.get("CC", "cc"), "-Wall", "-Wextra", "-Werror", src, "-o", binary],
                check=True,
            )
            subprocess.run([binary], check=True)

    def test_void_free_releases_all_bridge_slots(self):
        items = (
            r"#define NV_RS_BRIDGE_MAX_MEM_ALLOCS[^\n]+",
            r"struct nv_rs_bridge_mem \{.*?\n\};",
            r"static struct nv_rs_bridge_mem g_bridge_mems\[.*?;",
            r"static int bridge_mem_insert\(.*?\n\}",
            r"static void bridge_mem_remove\(.*?\n\}",
            r"void nvUvmInterfaceMemoryFree\(.*?\n\}",
        )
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
        self.run_bridge_fixture(items, fixture, main)

    def test_channel_pages_are_freed_only_after_confirmed_teardown(self):
        items = (
            r"#define MAX_BRIDGE_GPUS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_DEVS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_VAS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_TSGS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_MEM_ALLOCS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_CHANNELS[^\n]+",
            r"struct nv_rs_bridge_gpu \{.*?static atomic_t g_pbdma_poll_active[^\n]+",
            r"static void bridge_handle_map_del\(.*?\n\}",
            r"static struct nv_rs_bridge_chan \*bridge_chan_reserve\(.*?\n\}",
            r"static void bridge_chan_free_pages\(.*?\n\}",
            r"static struct nv_rs_bridge_chan_pages bridge_chan_detach_locked\(.*?\n\}",
            r"static void bridge_chan_free\(.*?\n\}",
            r"static void bridge_chan_reclaim_unregistered\(.*?\n\}",
            r"static inline u64 h2u\([^\n]+",
            r"NV_STATUS nvUvmInterfaceSessionDestroy\(.*?\n\}",
            r"void nvUvmInterfaceDeviceDestroy\(.*?\n\}",
            r"void nvUvmInterfaceAddressSpaceDestroy\(.*?\n\}",
            r"void nvUvmInterfaceTsgDestroy\(.*?\n\}",
            r"void nvUvmInterfaceChannelDestroy\(.*?\n\}",
            r"static void __exit nv_rs_uvm_bridge_exit\(.*?\n\}",
        )
        fixture = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef uint32_t u32, NV_STATUS, NvNotification, NvProcessorUuid;
typedef uint8_t u8;
typedef void *uvmGpuSessionHandle, *uvmGpuDeviceHandle, *uvmGpuAddressSpaceHandle,
             *uvmGpuTsgHandle, *uvmGpuChannelHandle;
typedef int atomic_t;

#define NV_OK 0
#define NV_ERR_INVALID_STATE 0x40
#define ARRAY_SIZE(x) (sizeof(x) / sizeof(*(x)))
#define DEFINE_MUTEX(x) bool x
#define mutex_lock(x) do { assert(!*(x)); *(x) = true; } while (0)
#define mutex_unlock(x) do { assert(*(x)); *(x) = false; } while (0)
#define ATOMIC_INIT(x) (x)
#define atomic_set(x, value) (*(x) = (value))
#define cancel_delayed_work_sync(x) ((void)0)
#define UVM_TRACE(...) ((void)0)
#define __exit

static u64 live_handle;
static bool filter_failed;
static unsigned page_frees;
static unsigned filter_calls;

static void kvfree(void *ptr) { free(ptr); }
static void free_pages_exact(void *ptr, size_t size)
{
    assert(size == 4096 || size == 8192);
    ++page_frees;
    free(ptr);
}

static u32 nv_rs_uvm_iface_filter_live_channels(const u64 *handles, size_t count, u8 *live_out)
{
    ++filter_calls;
    if (filter_failed)
        return NV_ERR_INVALID_STATE;
    for (size_t i = 0; i < count; ++i) {
        assert(handles[i] != 0);
        live_out[i] = handles[i] == live_handle;
    }
    return NV_OK;
}

static u32 nv_rs_uvm_iface_channel_destroy(u64 channel)
{
    assert(channel == live_handle);
    return NV_ERR_INVALID_STATE;
}

static u32 retire_parent(u64 parent)
{
    assert(parent == 1);
    live_handle = 0;
    return NV_OK;
}

static u32 nv_rs_uvm_iface_tsg_destroy(u64 tsg) { return retire_parent(tsg); }
static u32 nv_rs_uvm_iface_address_space_destroy(u64 va) { return retire_parent(va); }
static void nv_rs_uvm_iface_device_destroy(u64 dev) { retire_parent(dev); }
static u32 nv_rs_uvm_iface_session_destroy(u64 session) { return retire_parent(session); }
"""
        main = r"""
static struct nv_rs_bridge_chan *publish_channel(u64 handle)
{
    struct nv_rs_bridge_chan *bc = bridge_chan_reserve();
    assert(bc && bc->used && bc->handle == 0);
    assert(!bc->pages.userd_cpu && !bc->pages.gpfifo_cpu);
    bc->pages = (struct nv_rs_bridge_chan_pages) {
        .userd_cpu   = malloc(4096),
        .userd_size  = 4096,
        .gpfifo_cpu  = malloc(8192),
        .gpfifo_size = 8192,
    };
    assert(bc->pages.userd_cpu && bc->pages.gpfifo_cpu);
    bc->handle = handle;
    return bc;
}

static void assert_slot_cleared(const struct nv_rs_bridge_chan *bc)
{
    assert(!bc->used && bc->handle == 0);
    assert(!bc->pages.userd_cpu && !bc->pages.gpfifo_cpu);
    assert(!bc->pages.userd_size && !bc->pages.gpfifo_size);
}

static void destroy_session(uvmGpuSessionHandle session)
{
    assert(nvUvmInterfaceSessionDestroy(session) == NV_OK);
}

int main(void)
{
    void (*const destroy_parent[])(void *) = {
        nvUvmInterfaceTsgDestroy,
        nvUvmInterfaceAddressSpaceDestroy,
        nvUvmInterfaceDeviceDestroy,
        destroy_session,
    };
    void *parent = (void *)(uintptr_t)1;

    for (size_t i = 0; i < ARRAY_SIZE(destroy_parent); ++i) {
        live_handle = 2;
        struct nv_rs_bridge_chan *bc = publish_channel(live_handle);
        struct nv_rs_bridge_chan_pages pages = bc->pages;
        page_frees = filter_calls = 0;

        nvUvmInterfaceChannelDestroy((void *)(uintptr_t)live_handle);
        assert(filter_calls == 1 && page_frees == 0);
        assert(bc->used && bc->handle == live_handle);
        assert(bc->pages.userd_cpu == pages.userd_cpu);
        assert(bc->pages.gpfifo_cpu == pages.gpfifo_cpu);

        destroy_parent[i](parent);
        assert(filter_calls == 2 && page_frees == 2);
        assert_slot_cleared(bc);
    }

    for (unsigned i = 0; i < 2; ++i) {
        live_handle = 2;
        filter_failed = i != 0;
        struct nv_rs_bridge_chan *live = publish_channel(live_handle);
        struct nv_rs_bridge_chan *reserved = bridge_chan_reserve();
        struct nv_rs_bridge_chan *dead = publish_channel(3);
        struct nv_rs_bridge_chan_pages live_pages = live->pages;
        struct nv_rs_bridge_chan_pages dead_pages = dead->pages;
        assert(reserved && reserved->used && reserved->handle == 0);
        page_frees = filter_calls = 0;

        nv_rs_uvm_bridge_exit();
        assert(filter_calls == 1);
        assert(page_frees == (filter_failed ? 0 : 2));
        assert_slot_cleared(live);
        assert_slot_cleared(reserved);
        assert_slot_cleared(dead);

        bridge_chan_free_pages(live_pages);
        if (filter_failed)
            bridge_chan_free_pages(dead_pages);
    }
}
"""
        self.run_bridge_fixture(items, fixture, main)


if __name__ == "__main__":
    unittest.main()
