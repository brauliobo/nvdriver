// SPDX-License-Identifier: MIT
#ifndef NV_RS_PCI_AER_H
#define NV_RS_PCI_AER_H

#define NV_RS_PM_QUARANTINE_NONE             0u
#define NV_RS_PM_QUARANTINE_PERMANENT        2u
#define NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS 3u
#define NV_RS_PM_QUARANTINE_UNCONFIRMED      4u

static inline bool nv_rs_aer_wait_teardown(struct completion *done, unsigned long deadline)
{
    long remaining = deadline - jiffies;

    return remaining > 0 && wait_for_completion_timeout(done, remaining) &&
           time_before(jiffies, deadline);
}

struct nv_rs_pci;
extern u32 nv_rs_gpu_pm_quarantine_state_for_pci(u32 gpu_id, struct nv_rs_pci *lease, bool nonblocking);

static inline u32 nv_rs_aer_wait_quarantine(u32 gpu_id, struct nv_rs_pci *lease, unsigned long deadline,
                                            wait_queue_head_t *boot_wait, wait_queue_head_t *rmapi_wait)
{
    u32 state = NV_RS_PM_QUARANTINE_UNCONFIRMED;

    while (time_before(jiffies, deadline)) {
        long remaining;
        wait_queue_head_t *queue;
        u32 pending;

        state = nv_rs_gpu_pm_quarantine_state_for_pci(gpu_id, lease, true);
        if (state != NV_RS_PM_QUARANTINE_UNCONFIRMED && state != NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS)
            break;

        pending = state;
        queue = pending == NV_RS_PM_QUARANTINE_UNCONFIRMED ? rmapi_wait : boot_wait;
        remaining = deadline - jiffies;
        if (remaining <= 0 ||
            !wait_event_timeout(*queue,
                                (state = nv_rs_gpu_pm_quarantine_state_for_pci(gpu_id, lease, true)) != pending,
                                remaining))
            break;
        if (state != NV_RS_PM_QUARANTINE_UNCONFIRMED && state != NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS)
            break;
    }
    return time_before(jiffies, deadline) ? state : NV_RS_PM_QUARANTINE_UNCONFIRMED;
}

#endif
