// SPDX-License-Identifier: MIT
#ifndef NV_RS_PCI_HOST_FIXTURE
#include <linux/device/bus.h>
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/slab.h>
#endif
#include "dma_context_storage.h"
#include "pci_dma_retention.h"

static DEFINE_MUTEX(claim_lock);
static struct nv_rs_pci_claim *retained_claims;

int nvdriver_pci_drain_dma(struct pci_dev *pdev)
{
    u16 command, status;

    if (!pci_is_pcie(pdev))
        return -ENODEV;
    pci_clear_master(pdev);
    if (pci_read_config_word(pdev, PCI_COMMAND, &command) ||
        command == U16_MAX || (command & PCI_COMMAND_MASTER))
        return -EIO;
    if (!pci_wait_for_pending_transaction(pdev))
        return -ETIMEDOUT;
    if (pcie_capability_read_word(pdev, PCI_EXP_DEVSTA, &status) ||
        status == U16_MAX || (status & PCI_EXP_DEVSTA_TRPND))
        return -EIO;
    return 0;
}

static void nv_rs_pci_free_claim(struct nv_rs_pci_claim *claim)
{
    struct pci_dev *pdev = claim->pdev;
    bool retained = claim->dma || claim->devinit_dma_retained;

    nv_rs_dma_context_reap_abandoned(claim->dma);
    if (claim->bar2) pci_iounmap(pdev, claim->bar2);
    if (claim->bar1_wc) iounmap(claim->bar1_wc);
    if (claim->bar1) pci_iounmap(pdev, claim->bar1);
    pci_iounmap(pdev, claim->bar0);
    pci_disable_device(pdev);
    pci_release_region(pdev, 0);
    if (retained)
        dev_info(&pdev->dev, "%s DMA cleanup complete; BAR0 released\n",
                 claim->devinit_dma_retained ? "Devinit" : "Retained");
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

void nvdriver_pci_release_claim(struct nv_rs_pci_claim *claim, bool drained)
{
    if (!claim->dma || drained) {
        nv_rs_pci_free_claim(claim);
        return;
    }
    mutex_lock(&claim_lock);
    if (!pci_dev_is_disconnected(claim->pdev)) {
        nv_rs_pci_pin_claim();
        dev_warn(&claim->pdev->dev, "GSP DMA and BAR0 claim retained pending drain or disconnect\n");
        claim->next = retained_claims;
        retained_claims = claim;
        mutex_unlock(&claim_lock);
        return;
    }
    mutex_unlock(&claim_lock);
    nv_rs_pci_free_claim(claim);
}

int nvdriver_pci_recover_claim(struct pci_dev *pdev)
{
    struct nv_rs_pci_claim **link, *claim;
    int error = 0;

    mutex_lock(&claim_lock);
    for (link = &retained_claims; (claim = *link); link = &claim->next) {
        if (claim->pdev != pdev)
            continue;
        if (!pci_dev_is_disconnected(pdev))
            error = nvdriver_pci_drain_dma(pdev);
        if (!error) {
            *link = claim->next;
            nv_rs_pci_free_claim(claim);
            nv_rs_pci_unpin_claim();
        }
        break;
    }
    mutex_unlock(&claim_lock);
    return error;
}

static inline void nv_rs_pci_claim_bus_event(struct pci_dev *pdev, unsigned long event)
{
    /* DEL_DEVICE still has the DMA domain used to allocate the backing. */
    if (event == BUS_NOTIFY_UNBOUND_DRIVER ||
        (event == BUS_NOTIFY_DEL_DEVICE && pci_dev_is_disconnected(pdev)))
        nvdriver_pci_recover_claim(pdev);
}

#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
EXPORT_SYMBOL_GPL(nvdriver_pci_drain_dma);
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
