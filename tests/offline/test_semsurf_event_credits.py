import os
from pathlib import Path
import re
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"

FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;
typedef unsigned int refcount_t;
static bool fail_alloc;
struct list_head { struct list_head *next, *prev; };

#define GFP_KERNEL 0
#define kmalloc(size, flags) (fail_alloc ? NULL : malloc(size))
#define kfree free
#define lockdep_assert_held(lock) ((void)0)
#define wake_up_interruptible(wait) ((void)0)
#define refcount_inc(refs) (++*(refs))
#define refcount_dec_and_test(refs) (--*(refs) == 0)
#define ERESTARTSYS 512
#define mutex_lock_interruptible(lock) 0
#define mutex_unlock(lock) ((void)0)
#define u64_to_user_ptr(address) ((void *)(uintptr_t)(address))
#define list_empty(head) ((head)->next == (head))
#define list_first_entry_or_null(head, type, member) \
    (list_empty(head) ? NULL : (type *)((char *)(head)->next - offsetof(type, member)))

struct nv_rs_rmapi_file {
    struct list_head semsurf_events;
    refcount_t semsurf_event_refs;
    unsigned long events;
};

static bool test_and_clear_bit(unsigned int bit, unsigned long *value)
{
    unsigned long mask = 1UL << bit;
    bool set = (*value & mask) != 0;
    *value &= ~mask;
    return set;
}

static size_t copy_to_user(void *destination, const void *source, size_t size)
{
    if (!destination)
        return size;
    memcpy(destination, source, size);
    return 0;
}

static void list_del(struct list_head *entry)
{
    entry->prev->next = entry->next;
    entry->next->prev = entry->prev;
}

static void list_add_tail(struct list_head *entry, struct list_head *head)
{
    entry->prev = head->prev;
    entry->next = head;
    head->prev->next = entry;
    head->prev = entry;
}
"""

CHECKS = r"""
static void init(struct nv_rs_rmapi_file *file)
{
    file->semsurf_events.next = &file->semsurf_events;
    file->semsurf_events.prev = &file->semsurf_events;
    file->semsurf_event_refs = 1;
    file->events = 0;
}

static u64 reserve(struct nv_rs_rmapi_file *file)
{
    return nv_rs_rmapi_semsurf_event_reserve((u64)(unsigned long)file);
}

static void fill(struct nv_rs_rmapi_file *file, unsigned int count)
{
    for (unsigned int i = 0; i < count; i++) {
        u64 reservation = reserve(file);
        assert(reservation);
        nv_rs_rmapi_semsurf_event_post(reservation, i, 1);
    }
}

struct event_request {
    u64 address;
    u32 more;
    u32 status;
};

static struct nv_rs_unix_event drain_one(struct nv_rs_rmapi_file *file)
{
    struct nv_rs_unix_event data;
    struct event_request request = { .address = (uintptr_t)&data };
    assert(nv_rs_rmapi_get_event_data(file, (u8 *)&request, sizeof(request)) == 0);
    assert(request.status == 0);
    assert(request.more == !list_empty(&file->semsurf_events));
    return data;
}

static void check_event_data_copy_fault(void)
{
    struct nv_rs_rmapi_file file;
    struct event_request request = { .more = UINT32_MAX, .status = UINT32_MAX };
    init(&file);
    fill(&file, 2);

    assert(nv_rs_rmapi_get_event_data(&file, (u8 *)&request, sizeof(request)) == 0);
    assert(request.status == 0x1e);
    assert(request.more == 1);
    assert(file.semsurf_event_refs == 2);

    struct nv_rs_unix_event data = drain_one(&file);
    assert(data.handle == 1 && data.info32 == 1);
    assert(file.semsurf_event_refs == 1);
}

static void check_allocation_failure(void)
{
    struct nv_rs_rmapi_file file;
    init(&file);
    fill(&file, 1);
    fail_alloc = true;
    assert(!reserve(&file));
    assert(file.semsurf_event_refs == 2);
    fail_alloc = false;

    u64 pending = reserve(&file);
    assert(pending);
    nv_rs_rmapi_semsurf_event_release(pending);
    assert(file.semsurf_event_refs == 2);
    assert(drain_one(&file).handle == 0);
    assert(file.semsurf_event_refs == 1);
}

static void check_independent_backlog(void)
{
    struct nv_rs_rmapi_file backlog, independent;
    init(&backlog);
    init(&independent);
    fill(&backlog, 1024);
    fill(&independent, 1);
    drain_one(&independent);
    assert(independent.semsurf_event_refs == 1);
    for (u32 i = 0; i < 1024; ++i)
        assert(drain_one(&backlog).handle == i);
    assert(backlog.semsurf_event_refs == 1);
}

int main(void)
{
    check_event_data_copy_fault();
    check_independent_backlog();
    check_allocation_failure();
}
"""


def main():
    source = SOURCE.read_text()
    records = source[source.index("struct nv_rs_unix_event {"):source.index("/* The opened file")]
    names = (
        "nv_rs_rmapi_context_put",
        "nv_rs_semsurf_event_free",
        "nv_rs_rmapi_semsurf_event_reserve",
        "nv_rs_rmapi_semsurf_event_release",
        "nv_rs_rmapi_semsurf_event_post",
        "nv_rs_rmapi_get_event_data",
    )
    definitions = [
        re.search(rf"(?m)^(?:static )?(?:void|u64|int) {name}\([^\n]*\)\n\{{[\s\S]*?\n\}}", source)[0]
        for name in names
    ]
    statuses = re.findall(r"(?m)^#define NV_RS_STATUS_(?:INVALID_ADDRESS|OBJECT_NOT_FOUND) .+$", source)
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "fixture.c"
        binary = Path(tmp) / "fixture"
        fixture.write_text("\n".join([FIXTURE, records, *statuses, *definitions, CHECKS]))
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
             str(fixture), "-o", str(binary)],
            check=True,
        )
        subprocess.run([binary], check=True)
    print("Semaphore event FIFO isolation, allocation failure, release and payload-copy fault passed")


if __name__ == "__main__":
    main()
