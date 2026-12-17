#define NV_RS_PCI_HOST_FIXTURE
#include "../../../kernel-open/nvidia/pci_adapter.c"
#include <stdio.h>
static struct pci_driver own={"nvidia_rs"},other={"nvidia"};
static unsigned int checks;
#define CHECK(v) do{assert(v);checks++;}while(0)
static struct pci_dev initial(void){struct pci_dev p={0};p.driver=&own;p.vendor=0x10de;p.class=0x030200;p.references=1;p.start=0x100000;p.length=sizeof mmio;p.flags=IORESOURCE_MEM;return p;}
static void clean(struct pci_dev*p){CHECK(p->references==1&&p->enables==0&&p->region==0&&p->mappings==0&&allocations==0);}
struct nv_rs_gpu_owner {
    struct nv_rs_pci *pci;
    struct mutex operation;
    struct nv_rs_gpu_owner *gpu;
    bool registered;
    unsigned int key;
    bool removed, open, base_released;
};
#define pr_err(...) ((void)0)
static void nv_rs_gpu_mark_removed(struct nv_rs_gpu_owner *owner) { owner->removed = true; }
static void nv_rs_gpu_owner_unregister_open(struct nv_rs_gpu_owner *owner) { owner->open = false; }
static int nv_rs_gpu_registry_retire(struct nv_rs_gpu_owner *owner, unsigned int *key)
{
    CHECK(owner->removed && !owner->open && key == &owner->key);
    return 0;
}
static void wait_operation(struct nv_rs_gpu_owner *owner) { mutex_lock(&owner->operation); }
static void unlock_operation(struct nv_rs_gpu_owner *owner) { mutex_unlock(&owner->operation); }
static int nv_rs_gpu_retry_gp100_hbm_restore(struct nv_rs_gpu_owner *owner)
{
    CHECK(owner->operation.held);
    return 0;
}
static int nv_rs_gpu_retry_gv100_p0_restore(struct nv_rs_gpu_owner *owner)
{
    CHECK(owner->operation.held);
    return 0;
}
static void nv_rs_gpu_release_driver(struct nv_rs_gpu_owner *owner)
{
    CHECK(owner->removed && !owner->operation.held && !owner->base_released);
    owner->base_released = true;
    nv_rs_pci_put(owner->pci);
}
#include "owner_remove.inc"

static void abandon_gsp_dma(struct pci_dev *p, struct nv_rs_pci *lease)
{
    struct nv_rs_dma_context *ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);

    CHECK(ctx && nvdriver_pci_dma_reserve_slot());
    ctx->retention_slot = true;
    ctx->device = &p->dev;
    ctx->pci_abandoned = true;
    ctx->slots[0].cpu = kzalloc(32, GFP_KERNEL);
    CHECK(ctx->slots[0].cpu);
    ctx->slots[0].dma = p->dev.dma_ops || p->dev.iommu ? 4096 : 0;
    CHECK(!nv_rs_pci_dma_acquire(lease, 32));
    CHECK(!nv_rs_pci_quiesce_retained_dma(lease));
    nv_rs_pci_abandon_dma_context(lease, ctx, &ctx->next_abandoned);
    CHECK(!ctx->next_abandoned && !fixture_pci_module_refs);
}

static void reclaim_iommu_dma_during_unbind(void)
{
    struct pci_dev p = initial();
    struct nv_rs_gpu_owner owner = { .gpu = &owner, .registered = true, .open = true };
    unsigned int master_clears;

    p.pcie = true;
    p.dev.dma_ops = &p;
    CHECK(!nv_rs_pci_open(&p, &owner.pci));
    abandon_gsp_dma(&p, owner.pci);
    CHECK(nv_rs_pci_get(owner.pci));
    p.dev.dma_pending = true;
    p.pending_timeouts = 1;
    p.dev.locked = true;
    master_clears = p.master_clears;
    nv_rs_gpu_owner_remove(&owner);
    CHECK(p.master_clears == master_clears + 2);
    CHECK(owner.base_released && allocations == 2 && !owner.pci->claim->dma);
    p.driver = NULL;
    p.dev.dma_ops = NULL;
    nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_UNBOUND_DRIVER);
    nv_rs_pci_put(owner.pci);
    CHECK(!retained_pci && !retained_claims && !fixture_pci_claim_refs);
    CHECK(!nvdriver_pci_dma_reserved_count());
    clean(&p);
}

enum translated_claim_trigger { DISCONNECT, REOPEN_DRAIN, VERIFIED_FLR };

static void recover_translated_claim(enum translated_claim_trigger trigger)
{
    struct pci_dev p = initial();
    struct nv_rs_pci *replacement;
    struct nv_rs_gpu_owner owner = { .gpu = &owner, .registered = true, .open = true };
    unsigned int master_clears;
    int warnings;

    p.pcie = true;
    p.dev.iommu = true;
    CHECK(!nv_rs_pci_open(&p, &owner.pci));
    abandon_gsp_dma(&p, owner.pci);
    p.dev.dma_pending = true;
    p.pending_timeout = true;
    p.dev.locked = true;
    master_clears = p.master_clears;
    nv_rs_gpu_owner_remove(&owner);
    CHECK(p.master_clears == master_clears + 2 && p.dev.dma_pending);
    CHECK(owner.base_released && allocations == 3 && fixture_pci_claim_refs == 1);

    p.driver = NULL;
    nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_UNBOUND_DRIVER);
    nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_DEL_DEVICE);
    CHECK(p.master_clears == master_clears + 2 && retained_claims && retained_claims->dma);

    p.driver = &own;
    p.dev.iommu = false;
    warnings = dev_warns;
    CHECK(nv_rs_pci_open(&p, &replacement) == -EBUSY && !replacement);
    CHECK(dev_warns == warnings + 1);
    p.dev.iommu = true;
    CHECK(nv_rs_pci_open(&p, &replacement) == -ETIMEDOUT && !replacement);
    CHECK(p.region && p.mappings && allocations == 3 && fixture_pci_claim_refs == 1);
    CHECK(nvdriver_pci_dma_reserved_count() == 1);

    switch (trigger) {
    case DISCONNECT:
        p.driver = NULL;
        p.disconnected = true;
        nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_DEL_DEVICE);
        break;
    case REOPEN_DRAIN:
        p.pending_timeout = false;
        CHECK(!nv_rs_pci_open(&p, &replacement));
        nv_rs_pci_put(replacement);
        break;
    case VERIFIED_FLR:
        p.devcap = PCI_EXP_DEVCAP_FLR;
        mmio[0] = 0x17000000;
        p.name = "0000:01:00.0";
        strcpy(retained_dma_flr, "0000:02:00.0");
        CHECK(nv_rs_pci_open(&p, &replacement) == -ETIMEDOUT && !replacement);
        CHECK(!p.flrs && retained_claims && fixture_pci_claim_refs == 1);
        strcpy(retained_dma_flr, p.name);
        p.save_corrupts_command = true;
        CHECK(nv_rs_pci_open(&p, &replacement) == -EIO && !replacement);
        CHECK(!p.flrs && !p.state_saved && retained_claims && fixture_pci_claim_refs == 1);
        p.save_corrupts_command = false;
        p.flr_error = -ETIMEDOUT;
        CHECK(nv_rs_pci_open(&p, &replacement) == -ETIMEDOUT && !replacement);
        CHECK(p.flrs == 1 && retained_claims && fixture_pci_claim_refs == 1);
        p.flr_error = 0;
        p.flr_write_refused = true;
        CHECK(nv_rs_pci_open(&p, &replacement) == -ETIMEDOUT && !replacement);
        CHECK(p.flrs == 2 && retained_claims && fixture_pci_claim_refs == 1);
        p.flr_write_refused = false;
        p.flr_config_bad = true;
        CHECK(nv_rs_pci_open(&p, &replacement) == -EIO && !replacement);
        CHECK(p.flrs == 3 && retained_claims && fixture_pci_claim_refs == 1);
        p.flr_config_bad = false;
        const u32 invalid_boot[] = { U32_MAX, 0, 0xbadf0000 };
        for (unsigned int i = 0; i < sizeof(invalid_boot) / sizeof(invalid_boot[0]); i++) {
            p.pending_timeout = true;
            mmio[0] = invalid_boot[i];
            CHECK(nv_rs_pci_open(&p, &replacement) == -EIO && !replacement);
            CHECK(p.flrs == 4 + i && retained_claims && fixture_pci_claim_refs == 1);
        }
        p.pending_timeout = true;
        mmio[0] = 0x17000000;
        CHECK(!nv_rs_pci_open(&p, &replacement));
        CHECK(p.flrs == 7 && !p.master);
        nv_rs_pci_put(replacement);
        retained_dma_flr[0] = 0;
        mmio[0] = 0;
        break;
    }
    CHECK(!retained_pci && !retained_claims && !fixture_pci_claim_refs);
    CHECK(!nvdriver_pci_dma_reserved_count());
    clean(&p);
}

static void retain_gsp_dma_through_failed_removal(bool disconnect, bool exiting)
{
    struct nv_rs_pci *replacement;
    struct pci_dev p = initial(), other = initial();
    struct nv_rs_gpu_owner owner = { .gpu = &owner, .registered = true, .open = true };
    unsigned int master_clears;

    p.pcie = true;
    CHECK(!nv_rs_pci_open(&p, &owner.pci));
    abandon_gsp_dma(&p, owner.pci);

    fixture_pci_module_going = exiting;
    p.pending_timeout = true;
    p.dev.locked = true;
    master_clears = p.master_clears;
    nv_rs_gpu_owner_remove(&owner);
    CHECK(p.master_clears == master_clears + 2);
    CHECK(owner.base_released && !retained_pci && !fixture_pci_module_refs);
    CHECK(p.region && p.mappings && allocations == 3 && fixture_pci_claim_refs == 1);
    p.driver = NULL;
    nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_UNBOUND_DRIVER);
    CHECK(p.master_clears == master_clears + 3);
    CHECK(p.region && p.mappings && allocations == 3 && fixture_pci_claim_refs == 1);

    p.driver = &own;
    master_clears = p.master_clears;
    fixture_pci_module_going = true;
    CHECK(nv_rs_pci_open(&p, &replacement) == -ENODEV && !replacement);
    CHECK(p.master_clears == master_clears);
    CHECK(!nvdriver_pci_recover_claim(&other) && p.master_clears == master_clears);
    if (disconnect) {
        p.driver = NULL;
        nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_DEL_DEVICE);
        CHECK(p.region && p.mappings && allocations == 3);
        p.disconnected = true;
        p.dev.iommu = true;
        nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_DEL_DEVICE);
        CHECK(p.region && p.mappings && allocations == 3 && fixture_pci_claim_refs == 1);
        p.dev.iommu = false;
        nv_rs_pci_claim_bus_event(&p, BUS_NOTIFY_DEL_DEVICE);
        CHECK(p.master_clears == master_clears);
    } else {
        fixture_pci_module_going = false;
        CHECK(nv_rs_pci_open(&p, &replacement) == -ETIMEDOUT && !replacement);
        CHECK(p.region && p.mappings && allocations == 3 && fixture_pci_claim_refs == 1);
        p.pending_timeout = false;
        CHECK(!nv_rs_pci_open(&p, &replacement));
        CHECK(!retained_claims && !fixture_pci_claim_refs && allocations == 2);
        nv_rs_pci_mark_removed(replacement);
        nv_rs_pci_put(replacement);
    }
    CHECK(!nvdriver_pci_dma_reserved_count());
    clean(&p);
    fixture_pci_module_going = false;
    CHECK(!p.master && !fixture_pci_module_refs && !fixture_pci_claim_refs);
}

static void record_call_unless_revoked(void *ctx){(*(unsigned int*)ctx)++;}
struct before_write_ctx {
    struct nv_rs_pci *lease;
    unsigned int *calls;
};
static void record_operational(void *raw)
{
    struct before_write_ctx *ctx = raw;
    assert(ctx->lease->access.held);
    record_call_unless_revoked(ctx->calls);
}

static void record_aer_publication(void *raw)
{
    struct before_write_ctx *ctx = raw;
    assert(ctx->lease->aer_publish_lock.held);
    record_operational(raw);
}

static void record_before_write(void *raw)
{
    assert(mmio[1] == 0);
    record_operational(raw);
}
static struct nv_rs_pci *aer_lease;
static void expect_early_aer_stop(struct pci_dev *pdev)
{
    assert(nv_rs_pci_is_aer_recovering(aer_lease));
    assert(!aer_lease->aer_publish_lock.held);
    assert(!aer_lease->access.held);
    unsigned int calls = 0;
    struct before_write_ctx ctx = { aer_lease, &calls };
    u32 cursor = 1;
    u32 head = mmio[1];
    u32 tail = mmio[2];
    assert(nv_rs_pci_store_queue_word(aer_lease, &cursor, 2, true) == -EIO && cursor == 1);
    assert(nv_rs_pci_write32_boot(aer_lease, 4, 2, record_aer_publication, &ctx, U64_MAX) == -EAGAIN);
    assert(nv_rs_pci_write32_pair_boot(aer_lease, 4, 2, 8, 2) == -EAGAIN);
    assert(!calls && mmio[1] == head && mmio[2] == tail);
    pdev->master_clear_hook = NULL;
}
int main(void){
 struct pci_dev p=initial();struct nv_rs_pci *lease=(void*)1;current=&p;(void)current;
 p.driver=&other;CHECK(nv_rs_pci_open(&p,&lease)==-EPERM&&lease==NULL);clean(&p);
 p=initial();p.class=0x030100;CHECK(nv_rs_pci_open(&p,&lease)==-ENODEV);clean(&p);
 p=initial();p.length=0xa00;CHECK(nv_rs_pci_open(&p,&lease)==-ENXIO);clean(&p);
 for(fail_at=1;fail_at<=5;fail_at++){p=initial();lease=(void*)1;CHECK(nv_rs_pci_open(&p,&lease)!=0&&lease==NULL);clean(&p);}fail_at=0;
 p=initial();CHECK(!nv_rs_pci_open(&p,&lease));CHECK(p.references==2&&p.region&&p.enables==1&&p.mappings==1);CHECK(p.dev.mask==UINT32_MAX);
 struct pci_dev second=initial();
 struct nv_rs_pci *second_lease=NULL;
 CHECK(!nv_rs_pci_open(&second,&second_lease));
 unsigned long first_flags=nv_rs_pci_timer_irq_lock(lease);
 CHECK(lease->timer_irq.held&&!second_lease->timer_irq.held);
 unsigned long fifo_flags=nv_rs_pci_fifo_irq_lock(lease);
 CHECK(lease->fifo_irq.held&&!second_lease->fifo_irq.held);
 nv_rs_pci_fifo_irq_unlock(lease,fifo_flags);
 CHECK(!lease->fifo_irq.held&&lease->timer_irq.held);
 unsigned long second_flags=nv_rs_pci_timer_irq_lock(second_lease);
 nv_rs_pci_timer_irq_unlock(lease,first_flags);
 CHECK(!lease->timer_irq.held&&second_lease->timer_irq.held);
 nv_rs_pci_timer_irq_unlock(second_lease,second_flags);
 CHECK(!second_lease->timer_irq.held);
 nv_rs_pci_put(second_lease);
 CHECK(second.references==1&&!second.enables&&!second.region&&!second.mappings&&allocations==2);
 u64 mapped=1,physical=2,extent=3;
 CHECK(!nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent));
 CHECK(mapped==(u64)(unsigned long)mmio&&physical==p.start&&extent==p.length);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(nv_rs_pci_bar0_info(lease,NULL,&physical,&extent)==-EINVAL);
 CHECK(nv_rs_pci_bar0_info(NULL,&mapped,&physical,&extent)==-EINVAL);
 p.disconnected=true;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);p.disconnected=false;
 /* Fresh Linux geometry must not be paired with an older CPU BAR0 mapping. */
 mapped=11;physical=22;extent=33;
 p.start+=0x100000;
 CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-EIO);
 CHECK(mapped==11&&physical==22&&extent==33);
 p.start-=0x100000;
 p.length-=4096;
 CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-EIO);
 CHECK(mapped==11&&physical==22&&extent==33);
 p.length+=4096;
 void *saved_bar0=lease->bar0;lease->bar0=NULL;
 CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-EIO);
 CHECK(mapped==11&&physical==22&&extent==33);
 lease->bar0=saved_bar0;
 CHECK(!nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent));
 CHECK(mapped==(u64)(unsigned long)mmio&&physical==p.start&&extent==p.length);
 CHECK(mmio_reads==0&&mmio_writes==0&&p.references==2&&p.mappings==1);
 /* Lookup never acquires resources or changes another driver's device. */
 struct pci_dev target=initial();target.driver=&other;target.domain=0x12345;target.bus=255;target.slot=31;target.function=7;lookup_device=&target;
 bool present=true;unsigned int queries=lookup_calls;
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);
 CHECK(target.references==1&&lookup_gets==1&&lookup_puts==1&&target.enables==0&&target.region==0&&target.mappings==0&&target.driver==&other);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,6,&present)&&!present);CHECK(lookup_calls==queries+2&&lookup_gets==1&&lookup_puts==1);
 target.disconnected=true;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&!present);CHECK(target.references==1&&lookup_gets==lookup_puts);target.disconnected=false;
 queries=lookup_calls;
 const u32 bad[][4]={{0x80000000u,0,0,0},{UINT32_MAX,0,0,0},{0,256,0,0},{0,0,32,0},{0,0,0,8}};
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++){present=true;CHECK(nv_rs_pci_function_present(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],&present)==-EINVAL&&!present);}
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_function_present(lease,0,0,0,0,NULL)==-EINVAL);CHECK(nv_rs_pci_function_present(NULL,0,0,0,0,&present)==-EINVAL&&!present);
 target.domain=INT_MAX;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);CHECK(target.references==1&&lookup_gets==lookup_puts);
 /* Config reads are separate from presence and preserve absent/error values. */
 u32 cfg=0;config_space[0xffc/4]=UINT32_MAX;
 CHECK(!nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0xffc,&cfg)&&cfg==UINT32_MAX);
 CHECK(target.references==1&&lookup_gets==lookup_puts&&config_reads==1);
 cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,6,0,&cfg)==-ENOENT&&cfg==0);
 target.disconnected=true;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-ENODEV&&cfg==0);target.disconnected=false;
 config_read_error=0x86;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-EIO&&cfg==0);config_read_error=0;
 CHECK(target.references==1&&lookup_gets==lookup_puts);
 queries=lookup_calls;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,1,&cfg)==-EINVAL);CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0x1000,&cfg)==-ERANGE);
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++)CHECK(nv_rs_pci_read_config32(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],0,&cfg)==-EINVAL);
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_read_config32(lease,0,0,0,0,0,NULL)==-EINVAL);
 CHECK(!mmio_reads&&!mmio_writes&&target.enables==0&&target.region==0&&target.mappings==0);
 /* Looking up our own owned device balances its extra temporary reference too. */
 lookup_device=&p;CHECK(!nv_rs_pci_function_present(lease,0,0,0,0,&present)&&present);CHECK(p.references==2);
 lookup_device=NULL;
 u32 v=0xabcdef;CHECK(nv_rs_pci_read32(lease,1,&v)==-EINVAL&&v==0xabcdef);CHECK(nv_rs_pci_read32(lease,sizeof mmio,&v)==-ERANGE);
 CHECK(!nv_rs_pci_write32(lease,4,0x12345678));CHECK(!nv_rs_pci_read32(lease,4,&v)&&v==0x12345678);CHECK(!nv_rs_pci_flush32(lease,4,&v));
 CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);CHECK(nv_rs_pci_dma_acquire(lease,32)==-EBUSY);CHECK(p.dev.mask==((1ULL<<48)-1));
 nv_rs_pci_dma_release(lease);CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);nv_rs_pci_dma_release(lease);CHECK(!nv_rs_pci_negotiate_dma(lease,32));
 CHECK(nv_rs_pci_negotiate_dma(lease,0)==-EINVAL);CHECK(nv_rs_pci_negotiate_dma(lease,65)==-EINVAL);
 /* Widening raises only the streaming mask: 32-bit leases, old and new, and the coherent mask stay. */
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,47));CHECK(p.dev.stream==((1ULL<<47)-1)&&p.dev.mask==UINT32_MAX);
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,40));CHECK(p.dev.stream==((1ULL<<47)-1));CHECK(nv_rs_pci_widen_dma(lease,65)==-EINVAL);
 /* One log line when the mask is raised; a refused raise keeps the mask and warns once per device. */
 CHECK(dev_infos==1&&dev_warns==0);fail_at=6;CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);fail_at=0;
 CHECK(dev_warns==1&&dev_infos==1&&p.dev.stream==((1ULL<<47)-1));
 nv_rs_pci_dma_release(lease);nv_rs_pci_dma_release(lease);
 p.pcie = true;
 CHECK(!nv_rs_pci_is_suspend_dma_revoked(NULL));
 nv_rs_pci_revoke_bus_master_for_suspend(NULL);
 CHECK(!nv_rs_pci_is_suspend_dma_revoked(lease));
 u64 generation = nv_rs_pci_suspend_dma_gen(lease);
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 nv_rs_pci_advance_suspend_dma_gen(lease);
 CHECK(nv_rs_pci_suspend_dma_gen(lease) == generation + 1);
 CHECK(!nv_rs_pci_is_suspend_dma_revoked(lease) && p.master);
 CHECK(nv_rs_pci_bus_master_disable_for_gen(lease, generation) == -ESTALE && p.master);
 aer_lease = lease;
 p.master_clear_hook = expect_early_aer_stop;
 nv_rs_pci_set_aer_recovering(lease, true);
 CHECK(!p.master_clear_hook && nv_rs_pci_is_aer_recovering(lease) && !p.master);
 unsigned int operational_calls = 0;
 struct before_write_ctx operational_ctx = { lease, &operational_calls };
 CHECK(!nv_rs_pci_is_suspend_dma_revoked(lease));
 CHECK(nv_rs_pci_call_while_operational(lease, record_aer_publication, &operational_ctx) == -EIO && operational_calls == 0);
 CHECK(nv_rs_pci_call_while_operational(lease, NULL, NULL) == -EIO);
 CHECK(!nv_rs_pci_call_unless_suspend_revoked(lease, NULL, NULL));
 u32 boot_slot = 1;
 CHECK(nv_rs_pci_store_u32_release_for_gen(lease, &boot_slot, 2, nv_rs_pci_suspend_dma_gen(lease)) == -EIO && boot_slot == 1);
 CHECK(nv_rs_pci_store_queue_word(lease, &boot_slot, 2, true) == -EIO && boot_slot == 1);
 CHECK(nv_rs_pci_write32_boot(lease, 4, 0xdeadbeef, record_aer_publication, &operational_ctx, U64_MAX) == -EAGAIN &&
       operational_calls == 0);
 CHECK(nv_rs_pci_bus_master(lease, true) == -EACCES && !p.master);
 CHECK(nv_rs_pci_write32_boot(lease, 4, 0xdeadbeef, NULL, NULL, U64_MAX) == -EAGAIN);
 CHECK(nv_rs_pci_write32_pair_boot(lease, 8, 0xdeadbeef, 4, 0x87654321) == -EAGAIN);
 CHECK(!nv_rs_pci_read32(lease, 8, &v) && v == 0);
 CHECK(!nv_rs_pci_read32(lease, 4, &v) && v == 0x12345678);
 CHECK(!nv_rs_pci_aer_restore_bus_master(lease) && p.master);
 nv_rs_pci_set_aer_recovering(lease, false);
 CHECK(!nv_rs_pci_is_aer_recovering(lease) && p.master);
 CHECK(!nv_rs_pci_call_while_operational(lease, record_aer_publication, &operational_ctx) && operational_calls == 1);
 CHECK(!nv_rs_pci_call_while_operational(lease, NULL, NULL));
 CHECK(!nv_rs_pci_write32_boot(lease, 4, 0x12345678, record_aer_publication, &operational_ctx, U64_MAX) &&
       operational_calls == 2);
 CHECK(nv_rs_pci_write32_pair_boot(lease, 8, 0xdeadbeef, sizeof mmio, 0x87654321) == -ERANGE);
 CHECK(!nv_rs_pci_read32(lease, 8, &v) && v == 0);
 CHECK(nv_rs_pci_write32_pair_boot(NULL, 8, 1, 12, 2) == -EINVAL);
 CHECK(nv_rs_pci_write32_pair_boot(lease, 9, 1, 12, 2) == -EINVAL);
 CHECK(nv_rs_pci_write32_pair_boot(lease, 8, 1, 13, 2) == -EINVAL);
 CHECK(!nv_rs_pci_write32_pair_boot(lease, 8, 0x12345678, 12, 0x87654321));
 CHECK(!nv_rs_pci_read32(lease, 8, &v) && v == 0x12345678);
 CHECK(!nv_rs_pci_read32(lease, 12, &v) && v == 0x87654321);
 CHECK(!nv_rs_pci_store_u32_release_for_gen(lease, &boot_slot, 2, nv_rs_pci_suspend_dma_gen(lease)) && boot_slot == 2);
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 generation++;
 nv_rs_pci_revoke_bus_master_for_suspend(lease);
 CHECK(nv_rs_pci_is_suspend_dma_revoked(lease) && !p.master);
 CHECK(nv_rs_pci_suspend_dma_gen(lease) == generation + 1);
 CHECK(nv_rs_pci_bus_master(lease, true) == -EACCES && !p.master);
 CHECK(!nv_rs_pci_bus_master(lease, false) && !p.master);
 CHECK(nv_rs_pci_write32_unless_suspend_revoked(NULL, 4, 0xdeadbeef) == -EINVAL);
 CHECK(nv_rs_pci_write32_unless_suspend_revoked(lease, 1, 0xdeadbeef) == -EINVAL);
 CHECK(nv_rs_pci_write32_unless_suspend_revoked(lease, 4, 0xdeadbeef) == -EIO);
 CHECK(!nv_rs_pci_read32(lease, 4, &v) && v == 0x12345678);
 unsigned int ready_calls = 0;
 struct before_write_ctx write_ctx = { lease, &ready_calls };
 u32 shared_wptr = 0x11223344u;
 CHECK(nv_rs_pci_call_unless_suspend_revoked(NULL, record_call_unless_revoked, &ready_calls) == -EINVAL && ready_calls == 0);
 CHECK(nv_rs_pci_call_unless_suspend_revoked(lease, record_call_unless_revoked, &ready_calls) == -EIO && ready_calls == 0);
 CHECK(nv_rs_pci_write32_after_unless_suspend_revoked(lease, 4, 1, record_before_write, &write_ctx, U64_MAX) == -EIO && ready_calls == 0);
 CHECK(nv_rs_pci_store_queue_word(NULL, &shared_wptr, 7, false) == -EINVAL && shared_wptr == 0x11223344u);
 CHECK(nv_rs_pci_store_queue_word(lease, NULL, 7, false) == -EINVAL);
 CHECK(nv_rs_pci_store_queue_word(lease, &shared_wptr, 7, false) == -EIO && shared_wptr == 0x11223344u);
 u32 slot_state = 1;
 CHECK(nv_rs_pci_store_u32_release_for_gen(lease, &slot_state, 2, generation + 1) == -EIO && slot_state == 1);
 CHECK(!nv_rs_pci_clear_suspend_dma_revoked(NULL));
 CHECK(nv_rs_pci_clear_suspend_dma_revoked(lease));
 CHECK(nv_rs_pci_suspend_dma_gen(lease) == generation + 2);
 CHECK(nv_rs_pci_store_u32_release_for_gen(lease, &slot_state, 2, generation) == -ESTALE && slot_state == 1);
 CHECK(!nv_rs_pci_store_u32_release_for_gen(lease, &slot_state, 2, generation + 2) && slot_state == 2);
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 unsigned int master_clears = p.master_clears;
 CHECK(nv_rs_pci_bus_master_disable_for_gen(lease, generation) == -ESTALE);
 CHECK(p.master && p.master_clears == master_clears);
 CHECK(!nv_rs_pci_bus_master_disable_for_gen(lease, generation + 2) && !p.master);
 CHECK(!nv_rs_pci_clear_suspend_dma_revoked(lease));
 CHECK(!nv_rs_pci_is_suspend_dma_revoked(lease));
 CHECK(!nv_rs_pci_call_unless_suspend_revoked(lease, record_call_unless_revoked, &ready_calls) && ready_calls == 1);
 CHECK(!nv_rs_pci_call_unless_suspend_revoked(lease, NULL, NULL));
 CHECK(!nv_rs_pci_store_queue_word(lease, &shared_wptr, 9, false) && shared_wptr == 9u);
 /* Runtime-PM disabled branch decision matrix: intentional disable takes noresume;
  * in-flight recovery retries once then returns -EAGAIN rather than noresume; stopping returns -ENODEV. */
 CHECK(nv_rs_pci_pm_runtime_disabled_action(false, false, false) == NV_RS_PM_DISABLED_NORESUME);
 CHECK(nv_rs_pci_pm_runtime_disabled_action(false, true, false) == NV_RS_PM_DISABLED_NORESUME);
 CHECK(nv_rs_pci_pm_runtime_disabled_action(true, false, false) == NV_RS_PM_DISABLED_RETRY);
 CHECK(nv_rs_pci_pm_runtime_disabled_action(true, true, false) == NV_RS_PM_DISABLED_EAGAIN);
 CHECK(nv_rs_pci_pm_runtime_disabled_action(false, false, true) == NV_RS_PM_DISABLED_ENODEV);
 CHECK(nv_rs_pci_pm_runtime_disabled_action(true, true, true) == NV_RS_PM_DISABLED_EAGAIN);
 CHECK(nv_rs_pci_write32_unless_suspend_revoked(lease, sizeof mmio, 0xdeadbeef) == -ERANGE);
 CHECK(nv_rs_pci_write32_after_unless_suspend_revoked(lease, sizeof mmio, 0xdeadbeef, record_before_write, &write_ctx, U64_MAX) == -ERANGE && ready_calls == 1);
 CHECK(!nv_rs_pci_write32_unless_suspend_revoked(lease, 4, 0));
 CHECK(!nv_rs_pci_write32_after_unless_suspend_revoked(lease, 4, 0x55aa1234, record_before_write, &write_ctx, U64_MAX) && ready_calls == 2);
 mock_now_ns = 10;
 mock_lock_ticks = 1;
 CHECK(nv_rs_pci_write32_boot(lease, 4, 0xdeadbeef, record_before_write, &write_ctx, 10) == -ETIMEDOUT &&
       ready_calls == 2 && mmio[1] == 0x55aa1234);
 CHECK(!nv_rs_pci_write32_boot(lease, 4, 0x55aa1234, record_aer_publication, &write_ctx, 12) &&
       ready_calls == 3);
 mock_lock_ticks = 0;
 CHECK(!nv_rs_pci_read32(lease, 4, &v) && v == 0x55aa1234);
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 CHECK(nv_rs_pci_save_state_master_disabled(&p)==-EIO&&!p.state_saved&&p.saves==0);
 CHECK(!nv_rs_pci_quiesce_dma(lease) && !p.master);
 CHECK(!nv_rs_pci_save_state_master_disabled(&p)&&p.state_saved&&p.saves==1);
 p.command_read_error=-EIO;
 CHECK(nv_rs_pci_save_state_master_disabled(&p)==-EIO&&!p.state_saved&&p.saves==1);
 p.command_read_error=0;
 p.save_corrupts_command = true;
 CHECK(nv_rs_pci_save_state_master_disabled(&p) == -EIO && !p.state_saved && p.saves == 2);
 p.save_corrupts_command = false;
 p.ignore_set_master = true;
 CHECK(nv_rs_pci_bus_master(lease, true) == -EIO && !p.master);
 p.ignore_set_master = false;
 p.command_read_error = -EIO;
 CHECK(nv_rs_pci_bus_master(lease, true) == -EIO && p.master);
 CHECK(nv_rs_pci_bus_master(lease, false) == -EIO && !p.master);
 p.command_read_error = 0;
 CHECK(!nv_rs_pci_bus_master(lease, false) && !p.master);
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 p.pending_timeout = true;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ETIMEDOUT);
 p.pending_timeout = false;
 p.device_status = PCI_EXP_DEVSTA_TRPND;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = U16_MAX;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = 0;
 p.device_status_read_error = -EIO;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status_read_error = 0;
 p.pcie = false;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ENODEV);
 p.disconnected = true;
 CHECK(nv_rs_pci_quiesce_dma(lease) == 0);
 p.disconnected = false;
 CHECK(!nv_rs_pci_bus_master(lease,true)&&p.master);CHECK(nv_rs_pci_get(lease));nv_rs_pci_mark_removed(lease);CHECK(nv_rs_pci_is_removed(lease));CHECK(nv_rs_pci_read32(lease,0,&v)==-ENODEV);CHECK(nv_rs_pci_write32(lease,0,0)==-ENODEV);CHECK(nv_rs_pci_write32_unless_suspend_revoked(lease,0,0)==-ENODEV);CHECK(nv_rs_pci_call_unless_suspend_revoked(lease,record_call_unless_revoked,&ready_calls)==-ENODEV&&ready_calls==3);CHECK(nv_rs_pci_store_queue_word(lease,&shared_wptr,13, false)==-ENODEV&&shared_wptr==9u);CHECK(nv_rs_pci_dma_acquire(lease,32)==-ENODEV);CHECK(nv_rs_pci_bus_master(lease,true)==-ENODEV);
 queries=lookup_calls;present=true;CHECK(nv_rs_pci_function_present(lease,0,0,0,0,&present)==-ENODEV&&!present&&lookup_calls==queries);
 mapped=11;physical=22;extent=33;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);
 CHECK(mapped==11&&physical==22&&extent==33);
 nv_rs_pci_put(lease);CHECK(p.references==2&&p.region==1);nv_rs_pci_put(lease);clean(&p);CHECK(!p.master);CHECK(warnings==0);
 /* Exercise the real remove and deferred-drain paths. */
 p=initial();p.pcie=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_retain_devinit_dma(lease);
 CHECK(fixture_pci_module_refs==1);
 p.pending_timeout=true;
 nv_rs_pci_mark_removed(lease);
 p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 p.pending_timeout=false;p.master=true;p.dev.locked=true;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.dev.locked=false;p.driver=&other;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.driver=NULL;
 CHECK(!nv_rs_pci_drain_removed_dma(lease)&&!p.master);
 /* A new driver can enable DMA before the drained owner's last put. */
 p.driver=&other;
 CHECK(!pci_enable_device_mem(&p));
 pci_set_master(&p);
 nv_rs_pci_put(lease);
 CHECK(p.master&&p.enables==1);
 pci_disable_device(&p);clean(&p);
 CHECK(fixture_pci_module_refs==0);

 /* A rebinding probe owns the device lock. It can drain the old binding
  * before BAR setup, even though the unbound worker cannot take that lock. */
 p=initial();p.pcie=true;p.pending_timeout=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_mark_removed(lease);
 p.dev.locked=true;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-ETIMEDOUT&&!second_lease);
 CHECK(fixture_pci_module_refs==1&&p.region==1&&p.mappings==1);
 p.pending_timeout=false;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN&&!second_lease);
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 CHECK(!nv_rs_pci_open(&p,&second_lease));
 nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);

 p=initial();p.pcie=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 CHECK(nv_rs_pci_get(lease));
 p.pending_timeout=true;
 CHECK(nv_rs_pci_quiesce_retained_dma(lease)==-ETIMEDOUT);
 nv_rs_pci_mark_removed(lease);
 nv_rs_pci_put(lease);
 CHECK(nv_rs_pci_open(&p,&second_lease)==-ETIMEDOUT&&!second_lease);
 CHECK(nv_rs_pci_quiesce_dma(lease)==-ENODEV);
 p.driver=NULL;
 CHECK(nv_rs_pci_quiesce_retained_dma(lease)==-ETIMEDOUT);
 CHECK(p.region==1&&p.references==2&&fixture_pci_module_refs==0);
 p.pending_timeout=false;p.driver=&other;p.master=true;
 CHECK(nv_rs_pci_quiesce_retained_dma(lease)==-EBUSY&&p.master);
 p.driver=NULL;
 CHECK(!nv_rs_pci_quiesce_retained_dma(lease)&&!p.master);
 nv_rs_pci_put(lease);
 clean(&p);CHECK(fixture_pci_module_refs==0);

 /* The DMA owner blocks unload from activation through drain or disconnect. */
 for (unsigned int recover = 0; recover < 2; recover++) {
     p=initial();p.pcie=true;
     CHECK(!nv_rs_pci_open(&p,&lease));
     CHECK(fixture_pci_module_refs==0);
     fixture_pci_module_going=true;
     CHECK(nv_rs_pci_bus_master(lease,true)==-ENODEV&&!p.master);
     fixture_pci_module_going=false;
     CHECK(!nv_rs_pci_bus_master(lease,true)&&p.master);
     CHECK(fixture_pci_module_refs==1);
     p.command_read_error=-EIO;
     CHECK(nv_rs_pci_bus_master(lease,true)==-EIO&&fixture_pci_module_refs==1);
     nv_rs_pci_retain_removed_dma(lease);
     nv_rs_pci_mark_removed(lease);
     p.driver=NULL;
     CHECK(nv_rs_pci_drain_removed_dma(lease)==-EIO);
     nv_rs_pci_put(lease);
     CHECK(p.region==1&&p.references==2&&p.mappings==1&&fixture_pci_module_refs==1);
     if (recover) {
         p.command_read_error=0;
         CHECK(!nv_rs_pci_drain_removed_dma(lease));
     } else {
         CHECK(nv_rs_pci_drain_removed_dma(lease)==-EIO);
         CHECK(p.region==1&&p.mappings==1);
         p.disconnected=true;
         CHECK(!nv_rs_pci_drain_removed_dma(lease));
     }
     CHECK(fixture_pci_module_refs==1);
     nv_rs_pci_put(lease);
     clean(&p);
     CHECK(fixture_pci_module_refs==0);
 }

 /* A permanent config error must keep the pin and mappings until disconnect. */
 p=initial();p.pcie=true;p.command_read_error=-EIO;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);nv_rs_pci_mark_removed(lease);p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EIO&&fixture_pci_module_refs==1);
 p.disconnected=true;
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 reclaim_iommu_dma_during_unbind();
 retain_gsp_dma_through_failed_removal(true, true);
 retain_gsp_dma_through_failed_removal(false, true);
 retain_gsp_dma_through_failed_removal(false, false);
 retain_gsp_dma_through_failed_removal(true, false);
 recover_translated_claim(DISCONNECT);
 recover_translated_claim(REOPEN_DRAIN);
 recover_translated_claim(VERIFIED_FLR);
 printf("{\"production_pci_mock_checks\":%u,\"physical_device_access\":false}\n",checks);return 0;
}
