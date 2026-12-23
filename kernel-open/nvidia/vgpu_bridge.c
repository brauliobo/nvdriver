// SPDX-License-Identifier: MIT
/*
 * Exported vGPU-GSP mediator bridge inside nvidia_rs.ko.
 *
 * Bridges the VFIO-PCI variant module (nvidia_rs_vfio_pci.ko) to the Rust
 * VgpuMediator (src/nvidia/src/vgpu_mediator.rs + kernel/vgpu_ffi.rs) with
 * mutex serialization and guest DMA/IRQ callbacks.
 */
#include <linux/device.h>
#include <linux/jiffies.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/printk.h>
#include <linux/workqueue.h>
#include "vgpu_bridge.h"

#if defined(NV_RS_HAVE_IOMMUFD_DEVICE_UNBIND) && IS_ENABLED(CONFIG_IOMMUFD)
#define NV_RS_VGPU_IOMMUFD 1
#include <linux/iommufd.h>
#endif

extern int nv_rs_vgpu_ffi_provision_vf(u32 pf_gpu_id, u32 gfid, u64 vram_bytes, const u32 *reservation);
extern int nv_rs_vgpu_ffi_unprovision_vf(u32 pf_gpu_id, u32 gfid, const u32 *reservation);
extern int nv_rs_vgpu_ffi_attach_vf(int vf_handle, u32 pf_gpu_id, u32 gfid, u64 vram_bytes,
				    u64 bar1_size_bytes, u32 boot42_override,
				    void *cb_ctx);
extern int nv_rs_vgpu_ffi_detach_vf(int vf_handle);
extern int nv_rs_vgpu_ffi_check_ioas_replacement(int vf_handle);
extern int nv_rs_vgpu_ffi_bar0_read(int vf_handle, u64 offset, u32 size,
				    u64 *val_out);
extern int nv_rs_vgpu_ffi_bar0_write(int vf_handle, u64 offset, u32 size,
				     u64 val);
extern int nv_rs_vgpu_ffi_handle_doorbell(int vf_handle, u32 token);
extern int nv_rs_vgpu_ffi_inject_irq(int vf_handle, u32 vector);
extern int nv_rs_vgpu_ffi_bar1_info(int vf_handle, u64 *offset_out,
				    u64 *size_out);

void *nv_rs_vgpu_kvzalloc(size_t size);
void nv_rs_vgpu_kvfree(void *ptr);
int nv_rs_vgpu_cb_dma_read(void *ctx_ptr, u64 gpa, u8 *dst, size_t len);
int nv_rs_vgpu_cb_dma_write(void *ctx_ptr, u64 gpa, const u8 *src, size_t len);
int nv_rs_vgpu_cb_prepare_setup_response(void *ctx_ptr, u64 gpa, size_t len, void **page);
void nv_rs_vgpu_cb_finish_setup_response(void *ctx_ptr, u64 gpa, void *page, const void *src, size_t len);
int nv_rs_vgpu_cb_fbmem_read(void *ctx_ptr, u64 bar2_off, u8 *dst, size_t len);
int nv_rs_vgpu_cb_fbmem_write(void *ctx_ptr, u64 bar2_off, const u8 *src, size_t len);
int nv_rs_vgpu_cb_hw_bar0_read32(void *ctx_ptr, u64 offset, u32 *val_out);
int nv_rs_vgpu_cb_hw_bar0_write32(void *ctx_ptr, u64 offset, u32 val);
void nv_rs_vgpu_cb_inject_irq(void *ctx_ptr, u32 vector);
void nv_rs_vgpu_log_event(u32 tag, u32 a, u32 b, u32 c);

/*
 * A VF record's steps. The record exists from the variant's probe to its removal,
 * or until nvidia_rs finishes a VF handed over to it, so every teardown step has an
 * owner, whether or not a mediator is attached. IDLE: no mediator, nothing to
 * retire. Leaving a step consumes what it retired: the mediator on leaving ATTACHED,
 * the PF framebuffer reservation on leaving PF_PENDING. A retry repeats only the
 * current step, so nothing is detached or unprovisioned twice. In FENCE_PENDING only
 * the VF's DMA fence (and its binding) is left.
 */
enum nv_rs_vgpu_step {
	NV_RS_VGPU_IDLE,
	NV_RS_VGPU_ATTACHED,
	NV_RS_VGPU_PF_PENDING,
	NV_RS_VGPU_FENCE_PENDING,
};

/*
 * One VF record, keyed by the VF's PF and GFID. Once the VFIO variant hands over a
 * VF before its teardown is done, in any step, the record also owns the VF: its
 * framebuffer reservation, its suppressed resets, its binding and the retry. The
 * variant module is then out of the loop.
 */
struct nv_rs_vgpu_cb_ctx {
	struct nv_rs_vgpu_host_callbacks ops;
	void *opaque;
	u32 pf_gpu_id;
	u32 gfid;
	u32 pf_reservation;
	enum nv_rs_vgpu_step step;
	bool retirement_inflight;
	int handle;
	struct pci_dev *retained_vf;
	struct iommufd_device *binding;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	bool no_flr_reset;
	unsigned int retry_ms;
	struct delayed_work retry;
};

#define NV_RS_VGPU_MAX_SLOTS 16
#define NV_RS_VGPU_RETRY_MIN_MS 100
#define NV_RS_VGPU_RETRY_MAX_MS 10000

static DEFINE_MUTEX(nv_rs_vgpu_lock);
static struct workqueue_struct *nv_rs_vgpu_retry_wq;
static void nv_rs_vgpu_retry_work(struct work_struct *work);
static struct nv_rs_vgpu_cb_ctx *nv_rs_vgpu_ctxs[NV_RS_VGPU_MAX_SLOTS];

void *nv_rs_vgpu_kvzalloc(size_t size)
{
	return kvzalloc(size, GFP_KERNEL);
}

void nv_rs_vgpu_kvfree(void *ptr)
{
	kvfree(ptr);
}

int nv_rs_vgpu_cb_dma_read(void *ctx_ptr, u64 gpa, u8 *dst, size_t len)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.read_guest_dma)
		return -EINVAL;
	return ctx->ops.read_guest_dma(ctx->opaque, gpa, dst, len);
}

int nv_rs_vgpu_cb_dma_write(void *ctx_ptr, u64 gpa, const u8 *src, size_t len)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.write_guest_dma)
		return -EINVAL;
	return ctx->ops.write_guest_dma(ctx->opaque, gpa, src, len);
}

int nv_rs_vgpu_cb_prepare_setup_response(void *ctx_ptr, u64 gpa, size_t len, void **page)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	return ctx->ops.prepare_setup_response(ctx->opaque, gpa, len, page);
}

void nv_rs_vgpu_cb_finish_setup_response(void *ctx_ptr, u64 gpa, void *page, const void *src, size_t len)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	ctx->ops.finish_setup_response(ctx->opaque, gpa, page, src, len);
}

int nv_rs_vgpu_cb_fbmem_read(void *ctx_ptr, u64 bar2_off, u8 *dst, size_t len)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.read_guest_fbmem)
		return -ENODEV;
	return ctx->ops.read_guest_fbmem(ctx->opaque, bar2_off, dst, len);
}

int nv_rs_vgpu_cb_fbmem_write(void *ctx_ptr, u64 bar2_off, const u8 *src, size_t len)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.write_guest_fbmem)
		return -ENODEV;
	return ctx->ops.write_guest_fbmem(ctx->opaque, bar2_off, src, len);
}

int nv_rs_vgpu_cb_hw_bar0_read32(void *ctx_ptr, u64 offset, u32 *val_out)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.hw_bar0_read32 || !val_out)
		return -ENODEV;
	return ctx->ops.hw_bar0_read32(ctx->opaque, offset, val_out);
}

int nv_rs_vgpu_cb_hw_bar0_write32(void *ctx_ptr, u64 offset, u32 val)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.hw_bar0_write32)
		return -ENODEV;
	return ctx->ops.hw_bar0_write32(ctx->opaque, offset, val);
}

void nv_rs_vgpu_cb_inject_irq(void *ctx_ptr, u32 vector)
{
	struct nv_rs_vgpu_cb_ctx *ctx = ctx_ptr;

	if (ctx && ctx->ops.inject_irq)
		ctx->ops.inject_irq(ctx->opaque, vector);
}

void nv_rs_vgpu_log_event(u32 tag, u32 a, u32 b, u32 c)
{
	pr_info_ratelimited("nvidia_rs: vgpu tag=%u a=0x%x b=0x%x c=0x%x\n",
			    tag, a, b, c);
}

/* VF requests need Bus Master Enable, so a clear BME read back fences the VF's DMA. */
int nv_rs_vgpu_fence_vf_dma(struct pci_dev *vf)
{
	u16 cmd;

	pci_clear_master(vf);
	if (pci_read_config_word(vf, PCI_COMMAND, &cmd) || cmd == U16_MAX || (cmd & PCI_COMMAND_MASTER)) {
		pci_err(vf, "nvidia_rs: could not confirm Bus Master disabled; VF DMA is not fenced\n");
		return -EIO;
	}
	return 0;
}
EXPORT_SYMBOL(nv_rs_vgpu_fence_vf_dma);

/* A VF exists only while its PF's VF Enable is set, so a clear VF Enable read back from the PF
 * contains it (an all-ones read from a PF that is gone keeps it set); otherwise the VF's own
 * Bus Master Enable must read back clear. Removing the VF's pci_dev changes neither, so both
 * are read from the hardware, through the pci_dev and bus the retained reference keeps alive. */
static int nv_rs_vgpu_contain_vf_dma(struct pci_dev *vf)
{
	struct pci_dev *pf = pci_physfn(vf);
	int pos = pci_find_ext_capability(pf, PCI_EXT_CAP_ID_SRIOV);
	u16 ctrl;

	if (pos && !pci_read_config_word(pf, pos + PCI_SRIOV_CTRL, &ctrl) && !(ctrl & PCI_SRIOV_CTRL_VFE))
		return 0;
	return nv_rs_vgpu_fence_vf_dma(vf);
}

/* Reset methods come back, and the old binding releases the VF's DMA ownership, under the
 * device lock while the slot still refuses the variant, so no probe can save the suppressed
 * reset methods as its own or take the VF before that binding is gone. */
static void nv_rs_vgpu_release_retained(struct nv_rs_vgpu_cb_ctx *ctx)
{
	struct pci_dev *vf = ctx->retained_vf;

	device_lock(&vf->dev);
	if (!vf->dev.driver) {
		memcpy(vf->reset_methods, ctx->reset_methods, sizeof(vf->reset_methods));
		if (!ctx->no_flr_reset)
			vf->dev_flags &= ~PCI_DEV_FLAGS_NO_FLR_RESET;
	}
#ifdef NV_RS_VGPU_IOMMUFD
	if (ctx->binding)
		iommufd_device_unbind(ctx->binding);
#endif
	mutex_lock(&nv_rs_vgpu_lock);
	nv_rs_vgpu_ctxs[ctx->handle] = NULL;
	mutex_unlock(&nv_rs_vgpu_lock);
	device_unlock(&vf->dev);
	pci_info(vf, "nvidia_rs: PF confirmed VF retirement; releasing the VF\n");
	pci_dev_put(vf);
	kfree(ctx);
	module_put(THIS_MODULE);
}

/* Leaves ATTACHED: the mediator is detached exactly once. */
static int nv_rs_vgpu_detach_mediator_locked(struct nv_rs_vgpu_cb_ctx *ctx)
{
	int rc;

	if (ctx->step != NV_RS_VGPU_ATTACHED)
		return 0;
	rc = nv_rs_vgpu_ffi_detach_vf(ctx->handle);
	if (!rc)
		ctx->step = NV_RS_VGPU_PF_PENDING;
	return rc;
}

/* Leaves PF_PENDING once the PF confirms the reservation retired; it is never
 * unprovisioned again. The caller is the slot's only owner: the variant with
 * retirement_inflight set, or the retry worker after takeover. */
static int nv_rs_vgpu_retire_pf(struct nv_rs_vgpu_cb_ctx *ctx)
{
	int rc;

	if (ctx->step != NV_RS_VGPU_PF_PENDING)
		return 0;
	rc = nv_rs_vgpu_ffi_unprovision_vf(ctx->pf_gpu_id, ctx->gfid, &ctx->pf_reservation);
	if (rc)
		return rc;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx->step = NV_RS_VGPU_FENCE_PENDING;
	mutex_unlock(&nv_rs_vgpu_lock);
	return 0;
}

static void nv_rs_vgpu_retry_work(struct work_struct *work)
{
	struct nv_rs_vgpu_cb_ctx *ctx =
		container_of(to_delayed_work(work), struct nv_rs_vgpu_cb_ctx, retry);

	if (nv_rs_vgpu_retire_pf(ctx) || nv_rs_vgpu_contain_vf_dma(ctx->retained_vf)) {
		ctx->retry_ms = min(2 * ctx->retry_ms, (unsigned int)NV_RS_VGPU_RETRY_MAX_MS);
		queue_delayed_work(nv_rs_vgpu_retry_wq, &ctx->retry, msecs_to_jiffies(ctx->retry_ms));
		return;
	}
	nv_rs_vgpu_release_retained(ctx);
}

/*
 * Takes over a VF whose variant driver is going away before its teardown is done, in
 * any step, with its detached IOMMUFD binding if it has one: the binding keeps the
 * VF in the IOMMU blocking domain until the VF is released. The retry continues from
 * the slot's current step, and the binding goes only once the VF's DMA is confirmed
 * contained in hardware, whether or not the VF is still registered; until then the
 * retry continues at its longest interval. The VF keeps its resets suppressed. Its
 * driver_override names only the variant, and the VF's record refuses a new
 * registration, so no driver binds the VF until the PF confirms retirement; this slot
 * retries that and then restores the saved reset methods.
 */
int nv_rs_vgpu_handoff_vf(int vf_handle, struct pci_dev *vf, const u8 *reset_methods, bool no_flr_reset,
			  struct iommufd_device *binding)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc = 0;

	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	if (!ctx || ctx->retirement_inflight || ctx->retained_vf) {
		rc = ctx ? -EBUSY : -ENODEV;
		goto unlock;
	}
	rc = nv_rs_vgpu_detach_mediator_locked(ctx);
	if (rc)
		goto unlock;
	if (ctx->step == NV_RS_VGPU_IDLE)
		ctx->step = NV_RS_VGPU_FENCE_PENDING;
	memset(&ctx->ops, 0, sizeof(ctx->ops));
	ctx->opaque = NULL;
	ctx->retained_vf = pci_dev_get(vf);
	ctx->binding = binding;
	memcpy(ctx->reset_methods, reset_methods, sizeof(ctx->reset_methods));
	ctx->no_flr_reset = no_flr_reset;
	ctx->retry_ms = NV_RS_VGPU_RETRY_MIN_MS;
	__module_get(THIS_MODULE);
	queue_delayed_work(nv_rs_vgpu_retry_wq, &ctx->retry, msecs_to_jiffies(ctx->retry_ms));
unlock:
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_handoff_vf);

/* Allocated before any VF can be attached, so taking a VF over never allocates. */
int nv_rs_vgpu_bridge_init(void)
{
	nv_rs_vgpu_retry_wq = alloc_workqueue("nv_rs_vgpu_retire", WQ_UNBOUND, 0);
	return nv_rs_vgpu_retry_wq ? 0 : -ENOMEM;
}

/* A retained VF pins nvidia_rs, so none is left here; this joins the last worker
 * after it has put its pin. */
void nv_rs_vgpu_bridge_exit(void)
{
	destroy_workqueue(nv_rs_vgpu_retry_wq);
}

/* Registers the record for a VF the variant binds: one per PF and GFID, refused while
 * an earlier record of that VF, a retained one included, still exists. */
int nv_rs_vgpu_register_vf(u32 pf_gpu_id, u32 gfid)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int handle = -1;
	int i;

	ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx)
		return -ENOMEM;
	ctx->pf_gpu_id = pf_gpu_id;
	ctx->gfid = gfid;
	INIT_DELAYED_WORK(&ctx->retry, nv_rs_vgpu_retry_work);

	mutex_lock(&nv_rs_vgpu_lock);
	for (i = 0; i < NV_RS_VGPU_MAX_SLOTS; i++) {
		struct nv_rs_vgpu_cb_ctx *existing = nv_rs_vgpu_ctxs[i];

		if (existing && existing->pf_gpu_id == pf_gpu_id && existing->gfid == gfid) {
			handle = -EBUSY;
			break;
		}
		if (!existing && handle == -1)
			handle = i;
	}
	if (handle >= 0) {
		ctx->handle = handle;
		nv_rs_vgpu_ctxs[handle] = ctx;
	}
	mutex_unlock(&nv_rs_vgpu_lock);
	if (handle < 0)
		kfree(ctx);
	return handle == -1 ? -EBUSY : handle;
}
EXPORT_SYMBOL(nv_rs_vgpu_register_vf);

/* Frees the record of an IDLE VF the variant is unbinding. */
int nv_rs_vgpu_unregister_vf(int vf_handle)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc = 0;

	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	if (!ctx)
		rc = -ENODEV;
	else if (ctx->step != NV_RS_VGPU_IDLE || ctx->retirement_inflight || ctx->retained_vf)
		rc = -EBUSY;
	else
		nv_rs_vgpu_ctxs[vf_handle] = NULL;
	mutex_unlock(&nv_rs_vgpu_lock);
	if (!rc)
		kfree(ctx);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_unregister_vf);

/* Provisions the VF and attaches its mediator to an IDLE record. A provisioning the
 * PF cannot undo leaves the record in PF_PENDING and sets *retire. */
int nv_rs_vgpu_attach_vf(int vf_handle, u64 vram_bytes, u64 bar1_size_bytes, u32 boot42_override,
			 const struct nv_rs_vgpu_host_callbacks *cbs, void *opaque, bool *retire)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc;

	*retire = false;
	if (!cbs || !cbs->read_guest_dma || !cbs->write_guest_dma ||
	    !cbs->prepare_setup_response || !cbs->finish_setup_response)
		return -EINVAL;
	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	rc = !ctx ? -ENODEV : ctx->step != NV_RS_VGPU_IDLE || ctx->retirement_inflight ? -EBUSY : 0;
	if (!rc) {
		ctx->ops = *cbs;
		ctx->opaque = opaque;
		ctx->retirement_inflight = true;
	}
	mutex_unlock(&nv_rs_vgpu_lock);
	if (rc)
		return rc;

	rc = nv_rs_vgpu_ffi_provision_vf(ctx->pf_gpu_id, ctx->gfid, vram_bytes, &ctx->pf_reservation);
	mutex_lock(&nv_rs_vgpu_lock);
	if (!rc) {
		rc = nv_rs_vgpu_ffi_attach_vf(vf_handle, ctx->pf_gpu_id, ctx->gfid, vram_bytes,
					      bar1_size_bytes, boot42_override, ctx);
		ctx->step = rc ? NV_RS_VGPU_PF_PENDING : NV_RS_VGPU_ATTACHED;
	} else if (rc == -EBUSY) {
		ctx->step = NV_RS_VGPU_PF_PENDING;
	}
	if (ctx->step != NV_RS_VGPU_PF_PENDING) {
		ctx->retirement_inflight = false;
		mutex_unlock(&nv_rs_vgpu_lock);
		return rc;
	}
	mutex_unlock(&nv_rs_vgpu_lock);

	if (nv_rs_vgpu_retire_pf(ctx))
		*retire = true;
	mutex_lock(&nv_rs_vgpu_lock);
	if (ctx->step == NV_RS_VGPU_FENCE_PENDING)
		ctx->step = NV_RS_VGPU_IDLE;
	ctx->retirement_inflight = false;
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_attach_vf);

/* Detaches the mediator and retires the PF reservation. On success the slot is in
 * FENCE_PENDING and stays the caller's until nv_rs_vgpu_release_vf() or a handoff. */
int nv_rs_vgpu_detach_vf(int vf_handle)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc;

	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	if (!ctx || ctx->retirement_inflight || ctx->retained_vf) {
		mutex_unlock(&nv_rs_vgpu_lock);
		return ctx ? -EBUSY : -ENODEV;
	}
	rc = nv_rs_vgpu_detach_mediator_locked(ctx);
	if (rc) {
		mutex_unlock(&nv_rs_vgpu_lock);
		return rc;
	}
	ctx->retirement_inflight = true;
	mutex_unlock(&nv_rs_vgpu_lock);

	rc = nv_rs_vgpu_retire_pf(ctx);
	mutex_lock(&nv_rs_vgpu_lock);
	ctx->retirement_inflight = false;
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_detach_vf);

/* Returns a record whose VF the caller fenced and unbound after PF retirement to IDLE. */
int nv_rs_vgpu_settle_vf(int vf_handle)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc = 0;

	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	if (!ctx)
		rc = -ENODEV;
	else if ((ctx->step != NV_RS_VGPU_FENCE_PENDING && ctx->step != NV_RS_VGPU_IDLE) ||
		 ctx->retirement_inflight || ctx->retained_vf)
		rc = -EBUSY;
	else
		ctx->step = NV_RS_VGPU_IDLE;
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_settle_vf);

int nv_rs_vgpu_check_ioas_replacement(int vf_handle)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_check_ioas_replacement(vf_handle);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_check_ioas_replacement);

int nv_rs_vgpu_bar0_read(int vf_handle, u64 offset, u32 size, u64 *val_out)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_bar0_read(vf_handle, offset, size, val_out);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_bar0_read);

int nv_rs_vgpu_bar0_write(int vf_handle, u64 offset, u32 size, u64 val)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_bar0_write(vf_handle, offset, size, val);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_bar0_write);

int nv_rs_vgpu_handle_doorbell(int vf_handle, u32 token)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_handle_doorbell(vf_handle, token);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_handle_doorbell);

int nv_rs_vgpu_inject_irq(int vf_handle, u32 vector)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_inject_irq(vf_handle, vector);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_inject_irq);

int nv_rs_vgpu_bar1_info(int vf_handle, u64 *offset_out, u64 *size_out)
{
	int rc;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_bar1_info(vf_handle, offset_out, size_out);
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_bar1_info);

#ifdef NV_RS_VGPU_IOMMUFD
#ifdef NV_RS_HAVE_MODULE_IMPORT_NS_STR
MODULE_IMPORT_NS("IOMMUFD");
#else
MODULE_IMPORT_NS(IOMMUFD);
#endif
#endif
