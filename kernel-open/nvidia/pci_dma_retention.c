// SPDX-License-Identifier: MIT
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_DMA_HOST_FIXTURE)
#include <linux/device/bus.h>
#include <linux/dma-mapping.h>
#include <linux/dma-map-ops.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/slab.h>
#endif
#include "dma_adapter.h"
#include "dma_context_storage.h"

/* #1038: 32 runtime owners with four contexts each, plus 32 transient contexts.
 * The claim retention module owns the budget so it survives driver reloads. */
#define NV_RS_DMA_MAX_ABANDONED 160
static DEFINE_MUTEX(dma_budget_lock);
static unsigned int dma_slots;

bool nvdriver_pci_dma_reserve_slot(void)
{
    bool reserved;

    mutex_lock(&dma_budget_lock);
    reserved = dma_slots < NV_RS_DMA_MAX_ABANDONED;
    if (reserved)
        ++dma_slots;
    mutex_unlock(&dma_budget_lock);
    return reserved;
}

void nvdriver_pci_dma_return_slot(void)
{
    mutex_lock(&dma_budget_lock);
    --dma_slots;
    mutex_unlock(&dma_budget_lock);
}

unsigned int nvdriver_pci_dma_reserved_count(void)
{
    unsigned int count;

    mutex_lock(&dma_budget_lock);
    count = dma_slots;
    mutex_unlock(&dma_budget_lock);
    return count;
}

#ifndef NV_RS_DMA_HOST_FIXTURE
#include "pci_dma_retention.h"

static DEFINE_MUTEX(claim_lock);
static struct nv_rs_pci_claim *retained_claims;

static char retained_dma_flr[sizeof("0000:00:00.0")];
#ifndef NV_RS_PCI_HOST_FIXTURE
module_param_string(retained_dma_flr, retained_dma_flr, sizeof(retained_dma_flr), 0600);
MODULE_PARM_DESC(retained_dma_flr, "PCI address eligible for FLR on reopen when retained DMA cannot be drained");
#endif

static bool nv_rs_pci_flr_requested(struct pci_dev *pdev)
{
    bool enabled;

    kernel_param_lock(THIS_MODULE);
    enabled = retained_dma_flr[0] && !strcmp(retained_dma_flr, pci_name(pdev));
    kernel_param_unlock(THIS_MODULE);
    return enabled;
}

int nvdriver_pci_drain_dma(struct pci_dev *pdev)
{
    u16 command, status;

    if (!pci_is_pcie(pdev))
        return -ENODEV;
    pci_clear_master(pdev);
    if (nv_rs_pci_read_disabled_command(pdev, &command))
        return -EIO;
    if (!pci_wait_for_pending_transaction(pdev))
        return -ETIMEDOUT;
    if (pcie_capability_read_word(pdev, PCI_EXP_DEVSTA, &status) ||
        status == U16_MAX || (status & PCI_EXP_DEVSTA_TRPND))
        return -EIO;
    return 0;
}

void nvdriver_pci_reap_claim_dma(struct nv_rs_pci_claim *claim)
{
    nv_rs_dma_context_reap_abandoned(claim->dma);
    claim->dma = NULL;
}

static void nv_rs_pci_free_claim(struct nv_rs_pci_claim *claim)
{
    struct pci_dev *pdev = claim->pdev;

    if (claim->bar2) pci_iounmap(pdev, claim->bar2);
    if (claim->bar1_wc) iounmap(claim->bar1_wc);
    if (claim->bar1) pci_iounmap(pdev, claim->bar1);
    pci_iounmap(pdev, claim->bar0);
    pci_disable_device(pdev);
    pci_release_region(pdev, 0);
    if (claim->devinit_dma_retained)
        dev_info(&pdev->dev, "Devinit DMA cleanup complete; BAR0 released\n");
    pci_dev_put(pdev);
    kfree(claim);
}

static void nv_rs_pci_pin_claim(void)
{
#ifdef NV_RS_PCI_HOST_FIXTURE
    ++fixture_pci_claim_refs;
#else
    __module_get(THIS_MODULE);
#endif
}

static void nv_rs_pci_unpin_claim(void)
{
#ifdef NV_RS_PCI_HOST_FIXTURE
    --fixture_pci_claim_refs;
#else
    module_put(THIS_MODULE);
#endif
}

void nvdriver_pci_release_claim(struct nv_rs_pci_claim *claim)
{
    if (!claim->dma) {
        nv_rs_pci_free_claim(claim);
        return;
    }
    mutex_lock(&claim_lock);
    nv_rs_pci_pin_claim();
    if (claim->direct_dma)
        dev_warn(&claim->pdev->dev, "GSP DMA and BAR0 claim retained pending drain or disconnect\n");
    else
        dev_warn(&claim->pdev->dev, "GSP DMA and BAR0 claim quarantined; original binding DMA configuration required\n");
    claim->next = retained_claims;
    retained_claims = claim;
    mutex_unlock(&claim_lock);
}

static int nv_rs_pci_verify_flr(struct nv_rs_pci_claim *claim)
{
    struct pci_dev *pdev = claim->pdev;
    u32 id, boot;
    u16 command;
    int error;

    if (!pci_is_pcie(pdev) || !(pdev->devcap & PCI_EXP_DEVCAP_FLR) ||
        (pdev->dev_flags & PCI_DEV_FLAGS_NO_FLR_RESET))
        return -EOPNOTSUPP;
    if (nv_rs_pci_read_disabled_command(pdev, &command) || !(command & PCI_COMMAND_MEMORY))
        return -EIO;
#ifdef CONFIG_PCI_IOV
    if (pdev->is_physfn && pci_num_vf(pdev))
        return -EBUSY;
#endif
    error = nv_rs_pci_save_disabled_state(pdev);
    if (error)
        return error;
    error = pcie_flr(pdev);
    pci_restore_state(pdev);
    if (error)
        return error;

    if (pci_read_config_dword(pdev, PCI_VENDOR_ID, &id) ||
        id != ((u32)pdev->device << 16 | pdev->vendor) ||
        nv_rs_pci_read_disabled_command(pdev, &command) || !(command & PCI_COMMAND_MEMORY))
        return -EIO;
    boot = readl(claim->bar0);
    if (!boot || boot == U32_MAX || (boot & 0xfff00000) == 0xbad00000)
        return -EIO;
    return nvdriver_pci_drain_dma(pdev);
}

enum nv_rs_pci_claim_event {
    NV_RS_CLAIM_REOPEN,
    NV_RS_CLAIM_UNBOUND,
    NV_RS_CLAIM_DELETE,
};

static int nv_rs_pci_confirm_claim_idle(struct nv_rs_pci_claim *claim, enum nv_rs_pci_claim_event event)
{
    struct pci_dev *pdev = claim->pdev;
    struct device *dev = &pdev->dev;
    int error;

    if (claim->dma_ops != get_dma_ops(dev) || claim->dma_domain != iommu_get_domain_for_dev(dev) ||
        claim->dma_ranges != dev->dma_range_map) {
        dev_warn(dev, "Retained DMA cleanup refused: original DMA configuration unavailable. "
                 "If it cannot be restored, reboot is required to release the claim.\n");
        return -EBUSY;
    }
    if (pci_dev_is_disconnected(pdev))
        return 0;
    if (event != NV_RS_CLAIM_REOPEN && !(event == NV_RS_CLAIM_UNBOUND && claim->direct_dma))
        return -EBUSY;
    /* A bus-master drain or config/boot0 FLR check alone does not prove GSP firmware
     * has halted; keep the claim pinned whenever DMA allocations are still retained
     * until explicit firmware-halt proof is established (or the device disconnects). */
    if (claim->dma)
        return -EBUSY;
    error = nvdriver_pci_drain_dma(pdev);
    if (error && event == NV_RS_CLAIM_REOPEN && nv_rs_pci_flr_requested(pdev))
        error = nv_rs_pci_verify_flr(claim);
    return error;
}

static int nv_rs_pci_recover_claim(struct pci_dev *pdev, enum nv_rs_pci_claim_event event)
{
    struct nv_rs_pci_claim **link, *claim;
    int error = 0;

    mutex_lock(&claim_lock);
    for (link = &retained_claims; (claim = *link); link = &claim->next) {
        if (claim->pdev != pdev)
            continue;
        error = nv_rs_pci_confirm_claim_idle(claim, event);
        if (!error) {
            *link = claim->next;
            nvdriver_pci_reap_claim_dma(claim);
            dev_info(&pdev->dev, "Retained DMA cleanup complete; releasing BAR0\n");
            nv_rs_pci_free_claim(claim);
            nv_rs_pci_unpin_claim();
        }
        break;
    }
    mutex_unlock(&claim_lock);
    return error;
}

int nvdriver_pci_recover_claim(struct pci_dev *pdev)
{
    return nv_rs_pci_recover_claim(pdev, NV_RS_CLAIM_REOPEN);
}

static inline void nv_rs_pci_claim_bus_event(struct pci_dev *pdev, unsigned long event)
{
    if (event == BUS_NOTIFY_UNBOUND_DRIVER)
        nv_rs_pci_recover_claim(pdev, NV_RS_CLAIM_UNBOUND);
    else if (event == BUS_NOTIFY_DEL_DEVICE)
        nv_rs_pci_recover_claim(pdev, NV_RS_CLAIM_DELETE);
}

#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
EXPORT_SYMBOL_GPL(nvdriver_pci_dma_reserve_slot);
EXPORT_SYMBOL_GPL(nvdriver_pci_dma_return_slot);
EXPORT_SYMBOL_GPL(nvdriver_pci_dma_reserved_count);
EXPORT_SYMBOL_GPL(nvdriver_pci_drain_dma);
EXPORT_SYMBOL_GPL(nvdriver_pci_reap_claim_dma);
EXPORT_SYMBOL_GPL(nvdriver_pci_release_claim);
EXPORT_SYMBOL_GPL(nvdriver_pci_recover_claim);

static int nv_rs_pci_claim_notify(struct notifier_block *notifier, unsigned long event, void *data)
{
    nv_rs_pci_claim_bus_event(to_pci_dev(data), event);
    return NOTIFY_DONE;
}

static struct notifier_block claim_notifier = {
    .notifier_call = nv_rs_pci_claim_notify,
};

static int __init nv_rs_pci_claim_init(void)
{
    return bus_register_notifier(&pci_bus_type, &claim_notifier);
}

static void __exit nv_rs_pci_claim_exit(void)
{
    bus_unregister_notifier(&pci_bus_type, &claim_notifier);
}

module_init(nv_rs_pci_claim_init);
module_exit(nv_rs_pci_claim_exit);
MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("PCI GSP DMA claim retention across nvidia_rs unload");
#endif
#endif
