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
typedef unsigned int kuid_t;
static kuid_t test_uid;
struct list_head { struct list_head *next, *prev; };

#define GFP_KERNEL 0
#define kmalloc(size, flags) malloc(size)
#define kfree free
#define lockdep_assert_held(lock) ((void)0)
#define wake_up_interruptible(wait) ((void)0)
#define refcount_read(refs) (*(refs))
#define refcount_inc(refs) (++*(refs))
#define refcount_dec_and_test(refs) (--*(refs) == 0)
#define current_uid() test_uid
#define uid_eq(a, b) ((a) == (b))
#define LIST_HEAD(name) struct list_head name = { &name, &name }
#define list_add(entry, head) list_add_tail(entry, (head)->next)
#define list_for_each_entry(pos, head, member) \
    for (struct list_head *node = (head)->next; \
         node != (head) && ((pos) = (void *)((char *)node - offsetof(__typeof__(*(pos)), member))); \
         node = node->next)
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
    assert(nv_rs_semsurf_events_outstanding == 1);

    struct nv_rs_unix_event data = drain_one(&file);
    assert(data.handle == 1 && data.info32 == 1);
    assert(nv_rs_semsurf_events_outstanding == 0);
}

static void check_uid_quota(void)
{
    struct nv_rs_rmapi_file full, independent;
    init(&full);
    init(&independent);
    test_uid = 1000;
    fill(&full, 128);
    assert(!reserve(&full));
    assert(!reserve(&independent));

    test_uid = 1001;
    assert(!reserve(&full));
    u64 pending = reserve(&independent);
    assert(pending);
    nv_rs_rmapi_semsurf_event_release(pending);

    drain_one(&full);
    test_uid = 1000;
    fill(&independent, 1);
    assert(!reserve(&independent));
    while (!list_empty(&full.semsurf_events))
        drain_one(&full);
    drain_one(&independent);
    assert(nv_rs_semsurf_events_outstanding == 0);
}

int main(void)
{
    check_event_data_copy_fault();
    check_uid_quota();
    struct nv_rs_rmapi_file backlog[4], new_files[128], overflow;
    for (unsigned int i = 0; i < 4; i++)
        init(&backlog[i]);
    for (unsigned int i = 0; i < 128; i++)
        init(&new_files[i]);
    init(&overflow);

    test_uid = 1000;
    fill(&backlog[0], 128);
    assert(!reserve(&backlog[0]));
    test_uid = 1001;
    fill(&backlog[1], 128);
    test_uid = 1002;
    fill(&backlog[2], 127);
    test_uid = 1003;
    fill(&backlog[3], 1);
    assert(!reserve(&backlog[3]));

    test_uid = 1004;
    for (unsigned int i = 0; i < 127; i++) {
        fill(&new_files[i], 1);
        assert(!reserve(&new_files[i]));
    }
    u64 pending = reserve(&new_files[127]);
    assert(pending);
    test_uid = 1005;
    assert(!reserve(&overflow));
    nv_rs_rmapi_semsurf_event_release(pending);
    fill(&overflow, 1);
    assert(!reserve(&new_files[127]));
    drain_one(&overflow);
    test_uid = 1004;
    fill(&new_files[127], 1);
    assert(!reserve(&overflow));

    for (unsigned int i = 0; i < 4; i++)
        while (backlog[i].semsurf_events.next != &backlog[i].semsurf_events)
            drain_one(&backlog[i]);
    for (unsigned int i = 0; i < 128; i++)
        drain_one(&new_files[i]);
    assert(nv_rs_semsurf_events_outstanding == 0);
    assert(list_empty(&nv_rs_semsurf_event_credits));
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
    print("Semaphore event credit reserve, per-file and per-UID limits, drain and payload-copy fault passed")


if __name__ == "__main__":
    main()
