/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_DMA_RETENTION_H
#define NV_RS_PCI_DMA_RETENTION_H

struct nv_rs_dma_context;
struct pci_dev;

struct nv_rs_pci_claim {
    struct pci_dev *pdev;
    struct nv_rs_pci_claim *next;
    struct nv_rs_dma_context *dma;
    void __iomem *bar0, *bar1, *bar1_wc, *bar2;
    char name[sizeof("nvidia_rs")];
    bool devinit_dma_retained;
};

int nvdriver_pci_drain_dma(struct pci_dev *pdev);
void nvdriver_pci_release_claim(struct nv_rs_pci_claim *claim, bool drained);
int nvdriver_pci_recover_claim(struct pci_dev *pdev);

#endif
