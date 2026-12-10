import os
from pathlib import Path
import re
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"

FIXTURE = r"""
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;
typedef unsigned int refcount_t;
struct list_head { struct list_head *next, *prev; };

#define GFP_KERNEL 0
#define kmalloc(size, flags) malloc(size)
#define kfree free
#define lockdep_assert_held(lock) ((void)0)
#define wake_up_interruptible(wait) ((void)0)
#define refcount_read(refs) (*(refs))
#define refcount_inc(refs) (++*(refs))
#define refcount_dec_and_test(refs) (--*(refs) == 0)

struct nv_rs_rmapi_file {
    struct list_head semsurf_events;
    refcount_t semsurf_event_refs;
};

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

static void drain_one(struct nv_rs_rmapi_file *file)
{
    struct list_head *head = &file->semsurf_events;
    struct list_head *entry = head->next;
    assert(entry != head);
    head->next = entry->next;
    entry->next->prev = head;
    struct nv_rs_semsurf_event *event =
        (void *)((char *)entry - __builtin_offsetof(struct nv_rs_semsurf_event, link));
    nv_rs_semsurf_event_free(event);
}

int main(void)
{
    struct nv_rs_rmapi_file backlog[4], new_files[128], overflow;
    for (unsigned int i = 0; i < 4; i++)
        init(&backlog[i]);
    for (unsigned int i = 0; i < 128; i++)
        init(&new_files[i]);
    init(&overflow);

    fill(&backlog[0], 128);
    assert(!reserve(&backlog[0]));
    fill(&backlog[1], 128);
    fill(&backlog[2], 127);
    fill(&backlog[3], 1);
    assert(!reserve(&backlog[3]));

    for (unsigned int i = 0; i < 127; i++) {
        fill(&new_files[i], 1);
        assert(!reserve(&new_files[i]));
    }
    u64 pending = reserve(&new_files[127]);
    assert(pending && !reserve(&overflow));
    nv_rs_rmapi_semsurf_event_release(pending);
    fill(&overflow, 1);
    assert(!reserve(&new_files[127]));
    drain_one(&overflow);
    fill(&new_files[127], 1);
    assert(!reserve(&overflow));

    for (unsigned int i = 0; i < 4; i++)
        while (backlog[i].semsurf_events.next != &backlog[i].semsurf_events)
            drain_one(&backlog[i]);
    for (unsigned int i = 0; i < 128; i++)
        drain_one(&new_files[i]);
    assert(nv_rs_semsurf_events_outstanding == 0);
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
    )
    definitions = [
        re.search(rf"(?m)^(?:static )?(?:void|u64) {name}\([^\n]*\)\n\{{[\s\S]*?\n\}}", source)[0]
        for name in names
    ]
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "fixture.c"
        binary = Path(tmp) / "fixture"
        fixture.write_text("\n".join([FIXTURE, records, *definitions, CHECKS]))
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
             str(fixture), "-o", str(binary)],
            check=True,
        )
        subprocess.run([binary], check=True)
    print("Semaphore event credit reserve, per-file cap, release and drain passed")


if __name__ == "__main__":
    main()
