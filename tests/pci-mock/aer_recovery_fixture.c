// SPDX-License-Identifier: MIT
#include <assert.h>
#include <errno.h>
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

struct completion {
    unsigned long complete_at;
    bool done;
};

static unsigned long wait_for_completion_timeout(struct completion *completion, unsigned long remaining)
{
    if (!completion->done) {
        unsigned long expires = jiffies + remaining;

        completion->done = completion->complete_at <= expires;
        jiffies = completion->done ? completion->complete_at : expires;
    }
    return completion->done;
}

#include "pci_aer.h"

struct nv_rs_pci { u32 gpu_id; };

u32 nv_rs_gpu_pm_quarantine_state_for_pci(u32 gpu_id, struct nv_rs_pci *lease, bool nonblocking)
{
    assert(nonblocking && gpu_id == lease->gpu_id);
    return quarantine;
}

typedef uint16_t u16;
typedef enum { pci_channel_io_normal, pci_channel_io_frozen, pci_channel_io_perm_failure } pci_channel_state_t;
typedef enum { PCI_ERS_RESULT_DISCONNECT, PCI_ERS_RESULT_NEED_RESET, PCI_ERS_RESULT_RECOVERED } pci_ers_result_t;

struct nv_rs_gpu_owner { bool bus_master; };
struct pci_dev { struct nv_rs_gpu_owner owner; };

static struct nv_rs_pci recovery_lease = { .gpu_id = 42 };
static struct pci_dev recovery_device;
static struct completion recovery_work;
static bool diagnostic_lock_available;
static unsigned int diagnostic_unlocks, recovery_queued, master_restores, lease_puts;
static wait_queue_head_t nv_rs_rmapi_unlock_wait = RMAPI_WAIT;

#define DECLARE_WAIT_QUEUE_HEAD(name) wait_queue_head_t name = BOOT_WAIT
#define wake_up_all(queue) ((void)(queue))
#define dev_err(...) ((void)0)
#define msecs_to_jiffies(ms) (ms)
#define jiffies_to_msecs(ticks) (ticks)
#define pci_get_drvdata(pdev) (&(pdev)->owner)
#define pci_clear_master(pdev) ((pdev)->owner.bus_master = false)
#define nv_rs_pdev_gpu_id(pdev) (recovery_lease.gpu_id)
#define nv_rs_gpu_owner_set_aer_recovering(owner, recovering) pci_clear_master(&(recovery_device))
#define nv_rs_gpu_owner_trylock_diagnostic_open(owner) (diagnostic_lock_available)
#define nv_rs_gpu_owner_unlock_diagnostic_open(owner) ((void)(owner), ++diagnostic_unlocks)
#define nv_rs_gpu_owner_runtime_stop_bounded(owner, timeout) ((void)(timeout), true)
#define nv_rs_gpu_owner_runtime_active(owner) false
#define nv_rs_gpu_owner_wait_diagnostic_open(owner, timeout) true
#define nv_rs_gpu_owner_pci_get(owner) (&recovery_lease)
#define nv_rs_pci_revoke_bus_master_for_suspend(lease) ((void)(lease))
#define nv_rs_pci_put(lease) (assert((lease) == &recovery_lease), ++lease_puts)
#define pci_enable_device_mem(pdev) (assert(!(pdev)->owner.bus_master), 0)
#define pci_disable_device(pdev) (assert(!(pdev)->owner.bus_master))
#define nv_rs_gpu_owner_state(owner) (owner)
#define nv_rs_gpu_pm_verify_alive(owner) (assert(owner), 0)
#define nv_rs_pci_is_suspend_dma_revoked(lease) false
#define nv_rs_pci_clear_suspend_dma_revoked(lease) false
#define nv_rs_pci_aer_restore_bus_master(lease) (++master_restores, recovery_device.owner.bus_master = true, 0)
#define nv_rs_rmapi_engine_events_later() ((void)0)

static int nv_rs_gpu_owner_aer_teardown(struct nv_rs_gpu_owner *owner, u32 gpu_id,
                                       unsigned long deadline, bool skip_teardown)
{
    assert(owner && gpu_id == recovery_lease.gpu_id);
    assert(skip_teardown && !recovery_device.owner.bus_master);
    ++recovery_queued;
    return nv_rs_aer_wait_teardown(&recovery_work, deadline) ? 0 : -ETIMEDOUT;
}

#include "aer_callbacks.inc"

static void test_aer_callbacks(void)
{
    for (unsigned int locked = 0; locked < 2; ++locked) {
        diagnostic_lock_available = locked;
        recovery_device.owner.bus_master = true;
        jiffies = 100;
        recovery_work = (struct completion){ .complete_at = 10200 };
        assert(nv_rs_aer_error_detected(&recovery_device, pci_channel_io_frozen) == PCI_ERS_RESULT_DISCONNECT);
        assert(jiffies == 10100 && !recovery_work.done && !recovery_device.owner.bus_master);
        assert(recovery_queued == locked + 1);
        assert(diagnostic_unlocks == locked);
    }
    puts("PCI AER skipped teardown: deadline enforced with and without the diagnostic lock");

    jiffies = 100;
    quarantine = NV_RS_PM_QUARANTINE_PERMANENT;
    recovery_device.owner.bus_master = true;
    lease_puts = 0;
    assert(nv_rs_aer_slot_reset(&recovery_device) == PCI_ERS_RESULT_DISCONNECT);
    assert(jiffies == 100 && !recovery_device.owner.bus_master && master_restores == 0 && lease_puts == 1);
    puts("PCI AER slot reset: permanent quarantine disconnects without waiting or restoring Bus Master");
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

    struct completion stalled = { .complete_at = 30 };
    jiffies = 10;
    assert(!nv_rs_aer_wait_teardown(&stalled, 20));
    assert(jiffies == 20 && !stalled.done);
    assert(!nv_rs_aer_wait_teardown(&stalled, 20));
    assert(jiffies == 20 && !stalled.done);

    struct completion at_deadline = { .complete_at = 20 };
    jiffies = 10;
    assert(!nv_rs_aer_wait_teardown(&at_deadline, 20));
    assert(jiffies == 20 && at_deadline.done);

    struct completion joined = { .complete_at = 14 };
    jiffies = 10;
    assert(nv_rs_aer_wait_teardown(&joined, 20));
    assert(jiffies == 14 && joined.done);
    puts("PCI AER teardown deadline: 4 cases passed");
    test_aer_callbacks();
}
