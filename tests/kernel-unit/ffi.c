#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include "linux/types.h"

struct nv_rs_irq_ops;
struct nv_rs_extent;
struct nv_rs_pci;

void nv_rs_gsp_log(struct nv_rs_pci *pci, u32 stage, u32 a, u32 b)
{
    (void)pci;
    (void)stage;
    (void)a;
    (void)b;
}

static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;

size_t nv_rs_gpu_registry_lock(void)
{
    if (pthread_mutex_lock(&registry_lock))
        abort();
    return 0;
}

void nv_rs_gpu_registry_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&registry_lock))
        abort();
}

u64 nv_rs_clock_monotonic_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        abort();
    return (u64)now.tv_sec * 1000000000 + (u64)now.tv_nsec;
}

int nv_rs_uvm_alloc_pt_page(uint64_t *phys, void **cpu)
{
    *cpu = calloc(1, 4096);
    *phys = (uintptr_t)*cpu;
    return *cpu ? 0 : -ENOMEM;
}
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev, uint64_t *dma, void **cpu, bool *coherent)
{
    if (dev)
        abort();
    *coherent = false;
    return nv_rs_uvm_alloc_pt_page(dma, cpu);
}
void nv_rs_uvm_free_pt_page(void *cpu) { free(cpu); }
void nv_rs_uvm_write64_for_dev(void *dev, void *cpu, u64 dma, bool coherent, u32 offset, u64 val)
{
    if (dev || dma != (uintptr_t)cpu || coherent || offset > 4096 - sizeof(val))
        abort();
    *(u64 *)((unsigned char *)cpu + offset) = val;
}
void nv_rs_uvm_free_pt_page_for_dev(void *dev, void *cpu, uint64_t dma, bool coherent)
{
    (void)dev;
    (void)dma;
    (void)coherent;
    nv_rs_uvm_free_pt_page(cpu);
}
void *nv_rs_rmapi_kvzalloc(size_t bytes) { return calloc(1, bytes); }
void nv_rs_rmapi_kvfree(void *ptr) { free(ptr); }

void nv_rs_acpi_invalidate_gpu(u32) {}
void nv_rs_ga10x_error(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_events_enabled(void) { return false; }
void nv_rs_ga10x_note(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_route_trace(void) { return false; }
void nv_rs_ga10x_text(void *, const uint8_t *, u32, u32, u32, const uint8_t *, u32) {}
void nv_rs_gsp_falcon_stop_error(void *, u32) {}
void nv_rs_nvlink_hshub_log(u32, u32, u32, u32, u32, u32) {}
bool nv_rs_os_capable_admin(void) { return false; }
bool nv_rs_os_capable_nice(void) { return false; }
void nv_rs_os_sleep_us(u32) {}
u32 nv_rs_os_tgid(void) { return (u32)getpid(); }
int nv_rs_rmapi_engine_events(u32, u32) { return 0; }
void nv_rs_rmapi_engine_events_later(void) {}
void nv_rs_rmapi_file_post(u64) {}
bool nv_rs_rmapi_gp104_ce_config(u32, u32 *) { return false; }
u64 nv_rs_rmapi_os_ctl_fd_owner(int) { return 0; }
void nv_rs_rmapi_os_sleep_us(u32) {}
bool nv_rs_rmapi_userd_block_available(u32, u32, u64) { return false; }
void nv_rs_uvm_fault_poll_start(void) {}

#define UNEXPECTED_KERNEL_CALL(result, name, ...) \
    result name(__VA_ARGS__) \
    { \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_dev_put, void *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_current_tgid, void)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_current_start_time, void)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_current_uid, void)
UNEXPECTED_KERNEL_CALL(int, nv_rs_current_nice, void)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_current_has_desktop_cap, void)
UNEXPECTED_KERNEL_CALL(void, nv_rs_current_comm, uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_pci_is_disconnected, void *)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_pci_channel_online, void *)
struct pramin_fixture {
    u64 pde;
    int write_error;
    u32 writes;
    u32 read_error_at;
    u32 reads;
    bool retirement_tree;
    bool big_pt;
    bool flush_stuck;
    bool invalidate_error;
    u32 invalidate_count;
};

void nv_rs_pci_pramin_lock(void *pci)
{
    if (!pci)
        abort();
}

void nv_rs_pci_pramin_unlock(void *pci)
{
    if (!pci)
        abort();
}

int nv_rs_pci_pramin_read64(void *pci, u32 selector, u32 window, u32 offset, u64 *value)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture || selector != 0x1700)
        abort();
    if (fixture->reads++ == fixture->read_error_at)
        return -EIO;
    if (fixture->retirement_tree) {
        if (window == 0x1003 && offset == 0x700000)
            *value = fixture->big_pt ? (0x10001000 >> 4) | 4 : 0;
        else if (window >= 0x1000 && window <= 0x1003 &&
                 offset == (window == 0x1003 ? 0x700008 : 0x700000))
            *value = ((u64)(window + 1) << 12) | 4;
        else
            abort();
    } else if (window == 0x1000 && offset == 0x700098) {
        /* NV_RAMIN_SC_PDB_VALID of an instance block at base - 0x200: no subcontext */
        *value = 0;
    } else {
        if (window != 0x1000 || offset != 0x700000)
            abort();
        *value = fixture->pde;
    }
    return 0;
}

int nv_rs_pci_pramin_write64(void *pci, u32 selector, u32 window, u32 offset, u64 value)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture || selector != 0x1700 || window != 0x1000 || offset != 0x700000)
        abort();
    if (fixture->write_error)
        return fixture->write_error;
    fixture->pde = value;
    fixture->writes++;
    return 0;
}
int nv_rs_pci_pramin_zero(void *pci, u32 selector, u32 window, u32 offset, u32 count)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture || !fixture->retirement_tree || selector != 0x1700 ||
        window != 0x1004 || offset != 0x700000 || count != (fixture->big_pt ? 32 : 2))
        abort();
    if (fixture->write_error)
        return fixture->write_error;
    fixture->pde = 0;
    fixture->writes++;
    return 0;
}
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_fill32, void *, u64, u32, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_free, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_gr_reset, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
int nv_rs_ga10x_bar0_write_vram_ptes(void *pci, u64 offset, u64 phys, u64 step, u64 flags, u32 count)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture || !fixture->big_pt || offset != 0x701000 ||
        phys != 0x2000000 || step != 0x10000 || flags != 1 || count != 1)
        abort();
    fixture->pde = (phys >> 4) | flags;
    fixture->writes++;
    return 0;
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_ga10x_link_caps, void *, u32 *, u32 *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_arm, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_bind, void *, const struct nv_rs_irq_ops *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close_lost, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_quiesce, void *)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_os_cpu_clock, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rusd_schedule, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_map, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_read32, void *, u64, u32 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_fill32, void *, u64, u32, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_words, void *, u64, const u32 *, u32)
UNEXPECTED_KERNEL_CALL(void, put_pid, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_read64, void *, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_wc_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write64, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_vram_ptes, void *, u64, u64, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_write32, void *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_zero, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_pci_gpu_id, void *)
int nv_rs_pci_read32_irq(void *pci, u64 offset, u32 *value)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture)
        abort();
    switch (offset) {
    case 0x70000: *value = fixture->flush_stuck ? 1 : 0; break;
    case 0xb830b0: *value = 0; break;
    case 0x1700: *value = 0x1000; break;
    case 0x100cbc: *value = 0; break;
    case 0x700000: *value = (u32)fixture->pde; break;
    case 0x700004: *value = (u32)(fixture->pde >> 32); break;
    default: abort();
    }
    return 0;
}
// The GSP queue fixture only rings the command doorbell.
int nv_rs_pci_write32_irq(void *pci, u64 offset, u32 value)
{
    struct pramin_fixture *fixture = pci;
    if (!fixture) {
        if (offset != 0x110c00 || value)
            abort();
        return 0;
    }
    switch (offset) {
    case 0x70000: return value == 1 ? 0 : -EINVAL;
    case 0x100cb8:
    case 0x100cbc:
    case 0x100cec:
    case 0x100e68:
    case 0xb830a0:
    case 0xb830a4: return 0;
    case 0xb830b0:
        fixture->invalidate_count++;
        return fixture->invalidate_error ? -EIO : 0;
    default: abort();
    }
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_abandon_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_engine_events_now, void)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_add_context, int, u32, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_pages, u64, u64, bool, u32, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_rusd, u32, u64, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_flush_gpu_cache, void)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_free_pages, u64)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_rmapi_os_kernel_address, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u32, u32, u64, u64, u32, u32, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u64, u32, u64, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_register, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_va, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_video, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read, u32, u64, u64, uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u32_status, u32, u64, u64, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64_status, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_io, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_video, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_video_phys, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_write, u32, u64, u64, const uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_lock_user_pages, u64, u64, bool, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_doorbell, u32, u64, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_pascal_userd, u32, u64, u64, int, u64, u32, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_register, u32, u64, u64, bool, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video, u32, u64, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_scatter, u32, u64, const struct nv_rs_extent *, size_t, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_dma_batch, u32, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_match_offset, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_check_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_pin_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_mem_unpin_atomic, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_retained, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_retain_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unlock_user_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unmap_pascal_userd, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_user_map, u64, u64, u32, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_retire_pci_dma, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_hshub_update, void *, u32, u32, u32, u32)
bool nv_rs_runtime_gr_reset_in_flight(void *pci) { (void)pci; return false; }
UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_free_fault_ring, void *, void *, u64)
