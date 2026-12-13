import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]

FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef unsigned refcount_t;
typedef int wait_queue_head_t;
typedef unsigned kuid_t;
static kuid_t test_uid;
struct list_head { struct list_head *next, *prev; };
struct nv_rs_rmapi_file {
    struct list_head semsurf_events;
    refcount_t semsurf_event_refs;
    unsigned long events;
    wait_queue_head_t wait;
};

#define GFP_KERNEL 0
#define ERESTARTSYS EINTR
#define kmalloc(n, flags) malloc(n)
#define kfree free
#define kfree_rcu(ptr, member) free(ptr)
#define lockdep_assert_held(lock) assert(lock)
#define refcount_read(ref) (*(ref))
#define refcount_inc(ref) (++*(ref))
#define refcount_dec_and_test(ref) (--*(ref) == 0)
#define wake_up_interruptible(wait) ((void)(wait))
#define current_uid() test_uid
#define uid_eq(a, b) ((a) == (b))
#define LIST_HEAD(name) struct list_head name = { &name, &name }
#define list_for_each_entry(pos, head, member) \
    for (struct list_head *node = (head)->next; \
         node != (head) && ((pos) = (void *)((char *)node - __builtin_offsetof(__typeof__(*(pos)), member))); \
         node = node->next)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (struct list_head *_node = (head)->next, *_next = _node->next; \
         (void)(n), _node != (head) && ((pos) = (void *)((char *)_node - __builtin_offsetof(__typeof__(*(pos)), member))); \
         _node = _next, _next = _node->next)
#define list_empty(head) ((head)->next == (head))
#define list_first_entry_or_null(head, type, member) \
    (list_empty(head) ? NULL : (type *)((char *)(head)->next - __builtin_offsetof(type, member)))
#define u64_to_user_ptr(address) ((void *)(uintptr_t)(address))

static bool nv_rs_rmapi_lock;
static int mutex_lock_interruptible(bool *lock) { assert(!*lock); *lock = true; return 0; }
static void nv_rs_rmapi_node_unlock(void) { assert(nv_rs_rmapi_lock); nv_rs_rmapi_lock = false; }
static void list_add_tail(struct list_head *node, struct list_head *head)
{
    node->next = head;
    node->prev = head->prev;
    node->prev->next = head->prev = node;
}
static void list_add(struct list_head *node, struct list_head *head)
{
    list_add_tail(node, head->next);
}
static void list_del(struct list_head *node)
{
    node->prev->next = node->next;
    node->next->prev = node->prev;
}
static int copy_to_user(void *dst, const void *src, size_t size) { memcpy(dst, src, size); return 0; }
static bool test_and_clear_bit(unsigned bit, unsigned long *flags)
{
    bool set = *flags & (1ul << bit);
    *flags &= ~(1ul << bit);
    return set;
}
"""

CHECK = r"""
int main(void)
{
    struct nv_rs_rmapi_file files[6] = {0};
    const u32 error = 0x40;
    u64 unused;
    assert(mutex_lock_interruptible(&nv_rs_rmapi_lock) == 0);
    for (unsigned i = 0; i < 6; ++i) {
        files[i].semsurf_events.next = files[i].semsurf_events.prev = &files[i].semsurf_events;
        files[i].semsurf_event_refs = 1;
    }
    for (unsigned i = 0; i < 4; ++i) {
        test_uid = i + 1;
        for (unsigned j = 0; j < 128; ++j) {
            u64 owner = (uintptr_t)&files[i == 0 && j < 64 ? 5 : i];
            u64 reservation = nv_rs_rmapi_semsurf_event_reserve(owner);
            assert(reservation);
            if (i == 3 && j == 127)
                unused = reservation;
            else
                nv_rs_rmapi_semsurf_event_post(reservation, j + 1, j + 100, error);
        }
        assert(!nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[i]));
        assert(!nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[4]));
    }
    test_uid = 5;
    assert(!nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[4]));
    nv_rs_rmapi_semsurf_event_release(unused);
    unused = nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[4]);
    assert(unused);
    nv_rs_rmapi_semsurf_event_post(unused, 1, 1000, error);
    nv_rs_rmapi_node_unlock();
    const unsigned expected_counts[] = {64, 128, 128, 127, 1, 64};
    for (unsigned i = 0; i < 6; ++i) {
        unsigned expected = expected_counts[i];
        for (unsigned j = 0; j < expected; ++j) {
            struct nv_rs_unix_event record = {0};
            struct { u64 ptr; u32 more, status; } request = { .ptr = (uintptr_t)&record };
            assert(nv_rs_rmapi_get_event_data(&files[i], (u8 *)&request, sizeof(request)) == 0);
            assert(request.status == 0 && request.more == (j + 1 < expected));
            assert(record.handle == j + 1 + (i == 0 ? 64 : 0) && record.info32 == error);
        }
        assert(files[i].semsurf_event_refs == 1);
    }
    assert(nv_rs_semsurf_events_outstanding == 0);
    assert(list_empty(&nv_rs_semsurf_event_credits));

    /* Purging a freed OS-event registration retires its queued errors without touching
     * queued errors for a different registration (even on the same numeric descriptor). */
    assert(mutex_lock_interruptible(&nv_rs_rmapi_lock) == 0);
    u64 stale = nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[0]);
    u64 other = nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[0]);
    assert(stale && other);
    nv_rs_rmapi_semsurf_event_post(stale, 17, 1, error);
    nv_rs_rmapi_semsurf_event_post(other, 18, 2, error);
    nv_rs_rmapi_semsurf_event_purge((uintptr_t)&files[0], 1);
    u64 reused = nv_rs_rmapi_semsurf_event_reserve((uintptr_t)&files[0]);
    assert(reused);
    nv_rs_rmapi_semsurf_event_post(reused, 17, 3, error + 1);
    nv_rs_rmapi_node_unlock();

    struct nv_rs_unix_event record = {0};
    struct { u64 ptr; u32 more, status; } request = { .ptr = (uintptr_t)&record };
    assert(nv_rs_rmapi_get_event_data(&files[0], (u8 *)&request, sizeof(request)) == 0);
    assert(request.status == 0 && request.more == 1);
    assert(record.handle == 18 && record.info32 == error);
    assert(nv_rs_rmapi_get_event_data(&files[0], (u8 *)&request, sizeof(request)) == 0);
    assert(request.status == 0 && request.more == 0);
    assert(record.handle == 17 && record.info32 == error + 1);
    assert(files[0].semsurf_event_refs == 1);
    assert(nv_rs_semsurf_events_outstanding == 0);
    assert(list_empty(&nv_rs_semsurf_event_credits));
}
"""

if __name__ == "__main__":
    source = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()
    structures = source[source.index("struct nv_rs_unix_event {"):source.index("/* The opened file is the owner")]
    signatures = ("nv_rs_rmapi_context_put", "nv_rs_semsurf_event_free", "nv_rs_rmapi_get_event_data",
                  "nv_rs_rmapi_semsurf_event_reserve", "nv_rs_rmapi_semsurf_event_release",
                  "nv_rs_rmapi_semsurf_event_post", "nv_rs_rmapi_semsurf_event_purge")
    functions = [re.search(rf"(?m)^(?:static )?(?:void|int|u64) {name}\([^\n]*\)\n\{{[\s\S]*?\n\}}", source)[0]
                 for name in signatures]
    status = re.search(r"(?m)^#define NV_RS_STATUS_OBJECT_NOT_FOUND .*", source)[0]
    with tempfile.TemporaryDirectory() as work:
        fixture = Path(work) / "events.c"
        binary = Path(work) / "events"
        fixture.write_text("\n".join([FIXTURE, structures, status, *functions, CHECK]))
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", fixture, "-o", binary],
                       check=True)
        subprocess.run([binary], check=True, timeout=5)
    print("Semaphore limits across files and UIDs, unused release and FIFO drain passed")
