/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_DMA_CONTEXT_STORAGE_H
#define NV_RS_DMA_CONTEXT_STORAGE_H

#define NV_RS_DMA_SLOTS 64

struct nv_rs_dma_slot {
    u64 token, bytes, alignment;
    size_t allocated;
    void *cpu;
    dma_addr_t dma;
    bool mapped;
};

struct nv_rs_dma_context {
    struct device *device;
    struct nv_rs_pci *pci;
    bool pci_abandoned;
    struct nv_rs_dma_context *next_abandoned;
    struct mutex lock;
    u64 mask;
    struct nv_rs_dma_slot slots[NV_RS_DMA_SLOTS];
};

static inline unsigned int nv_rs_dma_release_context_allocations(struct nv_rs_dma_context *ctx)
{
    unsigned int i, count = 0;

    for (i = 0; i < NV_RS_DMA_SLOTS; ++i) {
        struct nv_rs_dma_slot *s = &ctx->slots[i];
        if (!s->cpu) continue;
        dma_free_coherent(ctx->device, s->allocated, s->cpu, s->dma);
        memset(s, 0, sizeof(*s));
        ++count;
    }
    return count;
}

static inline unsigned int nv_rs_dma_context_reap_abandoned(struct nv_rs_dma_context *ctx)
{
    unsigned int freed = 0;

    while (ctx) {
        struct nv_rs_dma_context *next = ctx->next_abandoned;

        freed += nv_rs_dma_release_context_allocations(ctx);
#ifndef NV_RS_DMA_HOST_FIXTURE
        mutex_destroy(&ctx->lock);
#endif
        kfree(ctx);
        ctx = next;
    }
    return freed;
}

#endif
