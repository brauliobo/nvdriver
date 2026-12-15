"""Verify modeset DMA session-to-pdev pairing and PCI remove quiescence verdict propagation."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_EXPORTS = ROOT / "kernel-open/nvidia/modeset_iface_exports.c"
PCI_DRIVER = ROOT / "kernel-open/nvidia/pci_driver.c"
RMAPI_NODE = ROOT / "kernel-open/nvidia/rmapi_node.c"

HARNESS_PREFIX = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint64_t dma_addr_t;

struct device { int dummy; };
struct pci_dev {
    struct device dev;
    int id;
    int refcount;
};

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    struct list_head *prev = h->prev;
    prev->next = n; n->prev = prev; n->next = h; h->prev = n;
}
static inline void list_del(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev;
    e->next = e; e->prev = e;
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (list_empty(list)) return;
    struct list_head *first = list->next, *last = list->prev, *at = head->next;
    first->prev = head; head->next = first;
    last->next = at; at->prev = last;
    INIT_LIST_HEAD(list);
}
static inline void list_splice_tail(struct list_head *list, struct list_head *head) {
    if (list_empty(list)) return;
    struct list_head *first = list->next, *last = list->prev, *at = head->prev;
    first->prev = at; at->next = first;
    last->next = head; head->prev = last;
}
#define list_first_entry(ptr, type, member) \
    ((type *)((char *)(ptr)->next - offsetof(type, member)))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = (void *)((char *)(head)->next - offsetof(__typeof__(*(pos)), member)), \
         n = (void *)((char *)pos->member.next - offsetof(__typeof__(*(pos)), member)); \
         &pos->member != (head); \
         pos = n, n = (void *)((char *)n->member.next - offsetof(__typeof__(*(pos)), member)))

#define DEFINE_MUTEX(name) int name
#define NV_RS_KMS_MAX_GPUS 16U
#define mutex_lock(m) do { (void)(m); } while (0)
#define mutex_unlock(m) do { (void)(m); } while (0)
#define EXPORT_SYMBOL(sym)
#define GFP_KERNEL 0
#define __GFP_ZERO 0
#define PAGE_SIZE 4096ULL
#define PAGE_ALIGN(x) (((x) + PAGE_SIZE - 1ULL) & ~(PAGE_SIZE - 1ULL))
#define kzalloc(sz, flags) calloc(1, (sz))
#define kfree(p) free(p)
#define pr_info(...) do {} while (0)
#define pr_warn(...) do {} while (0)
#define pr_err(...) do {} while (0)

struct nv_rs_modeset_dma_buf {
    void *cpu_va;
    u64 dma_addr;
    u64 size;
    void *os_handle;
    bool retained;
};

struct nv_rs_rm_free_cmd {
    u32 op;
    u32 h_root;
    u32 h_old;
    u32 status;
};
#define NV_RS_RM_OP_FREE 1U

static struct pci_dev *pci_dev_get(struct pci_dev *p) { if (p) p->refcount++; return p; }
static void pci_dev_put(struct pci_dev *p) { if (p) { assert(p->refcount > 0); p->refcount--; } }

static void (*on_dma_alloc_hook)(struct device *dev);
static void (*on_dma_free_hook)(struct device *dev);
static int dma_freed_count;
static void *dma_alloc_coherent(struct device *dev, size_t sz, dma_addr_t *addr, int flags) {
    (void)flags;
    if (on_dma_alloc_hook)
        on_dma_alloc_hook(dev);
    *addr = 0x100000ULL;
    return calloc(1, sz);
}
static void dma_free_coherent(struct device *dev, size_t sz, void *va, dma_addr_t addr) {
    (void)sz; (void)addr;
    if (on_dma_free_hook)
        on_dma_free_hook(dev);
    dma_freed_count++;
    free(va);
}
static void nv_rs_modeset_op(void *sp, void *cmd_ptr) {
    struct nv_rs_rm_free_cmd *cmd = cmd_ptr;
    (void)sp;
    cmd->status = 0x59U; /* refused */
}

struct nv_rs_retained_dma;
struct nv_rs_modeset_dma_handle {
    struct pci_dev *pdev;
    void *cpu_va;
    dma_addr_t dma_addr;
    size_t size;
    u32 gpu_id;
    u64 session_id;
    struct nv_rs_retained_dma *park;
};
"""

HARNESS_MAIN = r"""
static struct pci_dev pdev_old = { .id = 1, .refcount = 1 };
static struct pci_dev pdev_new = { .id = 2, .refcount = 1 };
static const u32 TEST_GPU_ID = 0x00000100U;
static const u32 TEST_GPU_ID_2 = 0x00000200U;

static void race_remove_and_reprobe(struct device *dev) {
    (void)dev;
    /* Simulate old GPU removed with unconfirmed stop (MAY_WRITE) and replacement reprobed
     * at the same BDF during dma_alloc_coherent(). */
    nv_rs_modeset_dma_note_gpu_quiescence(TEST_GPU_ID, 100ULL, false);
    nv_rs_modeset_dma_note_gpu_probe(&pdev_new, TEST_GPU_ID, 200ULL);
    on_dma_alloc_hook = NULL;
}

static void race_publish_quiesced_during_reclaim(struct device *dev) {
    (void)dev;
    /* Simulate PCI teardown publishing a clean stop for session 500 after reclaim has already
     * taken the QUIESCED verdicts for the current pass (session 400). */
    nv_rs_modeset_dma_note_gpu_quiescence(TEST_GPU_ID_2, 500ULL, true);
    on_dma_free_hook = NULL;
}

int main(void) {
    struct nv_rs_modeset_dma_buf buf;
    struct nv_rs_modeset_dma_handle *h;

    /* 1. Probe old GPU (session 100), start alloc, and race remove+reprobe (session 200)
     *    before dma_alloc_coherent returns. The handle must keep pdev_old and session 100. */
    nv_rs_modeset_dma_note_gpu_probe(&pdev_old, TEST_GPU_ID, 100ULL);
    on_dma_alloc_hook = race_remove_and_reprobe;
    assert(nv_rs_modeset_dma_alloc(TEST_GPU_ID, 4096, &buf) == 0);
    h = (struct nv_rs_modeset_dma_handle *)buf.os_handle;
    assert(h->pdev == &pdev_old);
    assert(h->session_id == 100ULL);
    nv_rs_modeset_dma_park(&buf, TEST_GPU_ID, 0xc1d00001U);

    /* 2. Replacement GPU (session 200) stops cleanly -> QUIESCED for session 200 only.
     *    Reclaim MUST NOT free the parked buffer from session 100. */
    nv_rs_modeset_dma_note_gpu_quiescence(TEST_GPU_ID, 200ULL, true);
    assert(nv_rs_modeset_dma_reclaim(TEST_GPU_ID) == 0);
    assert(dma_freed_count == 0);

    /* 3. A third GPU (session 300) allocates, parks, and stops cleanly -> reclaim releases
     *    session 300's buffer while leaving session 100's buffer parked. */
    struct pci_dev pdev_third = { .id = 3, .refcount = 1 };
    nv_rs_modeset_dma_note_gpu_probe(&pdev_third, TEST_GPU_ID, 300ULL);
    assert(nv_rs_modeset_dma_alloc(TEST_GPU_ID, 4096, &buf) == 0);
    h = (struct nv_rs_modeset_dma_handle *)buf.os_handle;
    assert(h->pdev == &pdev_third);
    assert(h->session_id == 300ULL);
    nv_rs_modeset_dma_park(&buf, TEST_GPU_ID, 0xc1d00002U);
    nv_rs_modeset_dma_note_gpu_quiescence(TEST_GPU_ID, 300ULL, true);
    assert(nv_rs_modeset_dma_reclaim(TEST_GPU_ID) == 1);
    assert(dma_freed_count == 1);
    assert(pdev_third.refcount == 1);

    /* 4. A clean stop published concurrently for session 500 while reclaim is settling
     *    session 400 must NOT be discarded by the in-flight pass; it must survive for the next
     *    reclaim pass (and stop-confirmed check). */
    struct pci_dev pdev_s400 = { .id = 4, .refcount = 1 };
    struct pci_dev pdev_s500 = { .id = 5, .refcount = 1 };
    nv_rs_modeset_dma_note_gpu_probe(&pdev_s400, TEST_GPU_ID_2, 400ULL);
    assert(nv_rs_modeset_dma_alloc(TEST_GPU_ID_2, 4096, &buf) == 0);
    nv_rs_modeset_dma_park(&buf, TEST_GPU_ID_2, 0xc1d00004U);
    nv_rs_modeset_dma_note_gpu_quiescence(TEST_GPU_ID_2, 400ULL, true);

    nv_rs_modeset_dma_note_gpu_probe(&pdev_s500, TEST_GPU_ID_2, 500ULL);
    assert(nv_rs_modeset_dma_alloc(TEST_GPU_ID_2, 4096, &buf) == 0);
    nv_rs_modeset_dma_park(&buf, TEST_GPU_ID_2, 0xc1d00005U);

    on_dma_free_hook = race_publish_quiesced_during_reclaim;
    assert(nv_rs_modeset_dma_reclaim(TEST_GPU_ID_2) == 1);
    assert(on_dma_free_hook == NULL);
    assert(dma_freed_count == 2);
    assert(pdev_s400.refcount == 1);
    /* Session 500's QUIESCED verdict must still be intact after pass 1. */
    assert(nv_rs_modeset_dma_gpu_stop_confirmed(TEST_GPU_ID_2));
    /* Pass 2 consumes session 500's surviving verdict and frees its parked buffer. */
    assert(nv_rs_modeset_dma_reclaim(TEST_GPU_ID_2) == 1);
    assert(dma_freed_count == 3);
    assert(pdev_s500.refcount == 1);
    assert(!nv_rs_modeset_dma_gpu_stop_confirmed(TEST_GPU_ID_2));

    /* 5. Module drain still refuses to free session 100's buffer (MAY_WRITE). */
    nv_rs_modeset_dma_drain();
    assert(dma_freed_count == 3);
    assert(pdev_new.refcount == 1);
    return 0;
}
"""


class ModesetDmaSessionAndRemoveVerdictTests(unittest.TestCase):
    def test_alloc_records_session_atomically_with_pdev(self):
        src = MODESET_EXPORTS.read_text()
        start = src.index("int nv_rs_modeset_dma_alloc(u32 gpu_id")
        end = src.index("EXPORT_SYMBOL(nv_rs_modeset_dma_park);")
        snippet = src[start:end]
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "test_modeset_dma.c"
            bin_path = Path(tmp) / "test_modeset_dma"
            c_path.write_text(HARNESS_PREFIX + snippet + HARNESS_MAIN)
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(bin_path)],
                check=True,
            )
            subprocess.run([str(bin_path)], check=True)

    def test_pci_remove_propagates_rmapi_stop_outcome_to_quiescence_verdict(self):
        pci_src = PCI_DRIVER.read_text()
        rmapi_src = RMAPI_NODE.read_text()
        self.assertRegex(
            rmapi_src,
            r"stop_err\s*=\s*nv_rs_gpu_owner_runtime_stop_detail\(owner,\s*out_runtime_stopped\);",
        )
        self.assertRegex(
            pci_src,
            r"rmapi_stop_err\s*=\s*nv_rs_rmapi_node_gpu_remove\(pdev,\s*&rmapi_runtime_stopped\);",
        )
        self.assertRegex(
            pci_src,
            r"runtime_stopped\s*=\s*runtime_stopped\s*\|\|\s*rmapi_runtime_stopped;",
        )
        self.assertRegex(
            pci_src,
            r"else\s+if\s*\(owned_clean\s*\|\|\s*runtime_stopped\)\s*"
            r"nv_rs_modeset_dma_note_gpu_quiescence\(gpu_id,\s*session_id,\s*true\);",
        )


if __name__ == "__main__":
    unittest.main()
