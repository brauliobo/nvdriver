// SPDX-License-Identifier: MIT
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef uint32_t u32;
typedef enum { BOOT_WAIT, RMAPI_WAIT } wait_queue_head_t;
static unsigned long jiffies;
static const wait_queue_head_t boot_wait = BOOT_WAIT, rmapi_wait = RMAPI_WAIT;
static struct {
    wait_queue_head_t queue;
    unsigned long tick;
    u32 state;
} release;
static unsigned int waits;
static u32 quarantine;

static void advance_to_wakeup(wait_queue_head_t queue, unsigned long expires)
{
    ++waits;
    if (release.queue == queue && release.tick <= expires) {
        jiffies = release.tick;
        quarantine = release.state;
    } else {
        jiffies = expires;
    }
}

#define time_before(a, b) ((long)((a) - (b)) < 0)
#define wait_event_timeout(queue, ready, remaining) \
    ((ready) || (advance_to_wakeup(queue, jiffies + (remaining)), (ready)))

#include "pci_aer.h"

struct nv_rs_pci { u32 gpu_id; };

u32 nv_rs_gpu_pm_quarantine_state_for_pci(u32 gpu_id, struct nv_rs_pci *lease, bool nonblocking)
{
    assert(nonblocking && gpu_id == lease->gpu_id);
    return quarantine;
}

int main(void)
{
    struct nv_rs_pci lease = { .gpu_id = 1 };
    wait_queue_head_t boot = boot_wait, rmapi = rmapi_wait;
    unsigned long deadline = 10;

    quarantine = NV_RS_PM_QUARANTINE_UNCONFIRMED;
    release.queue = RMAPI_WAIT;
    release.tick = 2;
    release.state = NV_RS_PM_QUARANTINE_NONE;
    for (unsigned int i = 0; i < 3; ++i) {
        assert(nv_rs_aer_wait_quarantine(lease.gpu_id, &lease, deadline, &boot, &rmapi) ==
               NV_RS_PM_QUARANTINE_NONE);
        assert(jiffies == release.tick && waits == i + 1);
        quarantine = NV_RS_PM_QUARANTINE_UNCONFIRMED;
        release.tick += 2;
    }

    release.tick = deadline;
    assert(nv_rs_aer_wait_quarantine(lease.gpu_id, &lease, deadline, &boot, &rmapi) ==
           NV_RS_PM_QUARANTINE_UNCONFIRMED);
    assert(jiffies == deadline && waits == 4);

    deadline += 10;
    quarantine = NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS;
    release.queue = BOOT_WAIT;
    release.tick = jiffies + 1;
    release.state = NV_RS_PM_QUARANTINE_PERMANENT;
    assert(nv_rs_aer_wait_quarantine(lease.gpu_id, &lease, deadline, &boot, &rmapi) ==
           NV_RS_PM_QUARANTINE_PERMANENT);
    assert(jiffies == release.tick && waits == 5);
    puts("PCI AER quarantine: 5 cases passed");
}
