// SPDX-License-Identifier: MIT
/*
 * Exported vGPU-GSP mediator bridge inside nvidia_rs.ko.
 *
 * Bridges the VFIO-PCI variant module (nvidia_rs_vfio_pci.ko) to the Rust
 * VgpuMediator (src/nvidia/src/vgpu_mediator.rs + kernel/vgpu_ffi.rs) with
 * mutex serialization and guest DMA/IRQ callbacks.
 */
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/printk.h>
#include "vgpu_bridge.h"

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

struct nv_rs_vgpu_cb_ctx {
	struct nv_rs_vgpu_host_callbacks ops;
	void *opaque;
	u32 pf_gpu_id;
	u32 gfid;
	u32 pf_reservation;
	bool retiring;
	bool retirement_inflight;
};

#define NV_RS_VGPU_MAX_SLOTS 16

static DEFINE_MUTEX(nv_rs_vgpu_lock);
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

int nv_rs_vgpu_attach_vf(u32 pf_gpu_id, u32 gfid, u64 vram_bytes,
			 u64 bar1_size_bytes, u32 boot42_override,
			 const struct nv_rs_vgpu_host_callbacks *cbs,
			 void *opaque, int *pending_retirement)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	struct nv_rs_vgpu_cb_ctx *existing;
	int handle = -1;
	int i, rc;

	if (!pending_retirement)
		return -EINVAL;
	*pending_retirement = -1;
	if (!cbs || !cbs->read_guest_dma || !cbs->write_guest_dma ||
	    !cbs->prepare_setup_response || !cbs->finish_setup_response)
		return -EINVAL;

	ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx)
		return -ENOMEM;

	ctx->ops = *cbs;
	ctx->opaque = opaque;
	ctx->pf_gpu_id = pf_gpu_id;
	ctx->gfid = gfid;

	mutex_lock(&nv_rs_vgpu_lock);
	for (i = 0; i < NV_RS_VGPU_MAX_SLOTS; i++) {
		existing = nv_rs_vgpu_ctxs[i];
		if (existing && existing->pf_gpu_id == pf_gpu_id && existing->gfid == gfid) {
			mutex_unlock(&nv_rs_vgpu_lock);
			kfree(ctx);
			return -EBUSY;
		}
		if (!existing && handle < 0)
			handle = i;
	}
	if (handle < 0) {
		mutex_unlock(&nv_rs_vgpu_lock);
		kfree(ctx);
		return -EBUSY;
	}
	nv_rs_vgpu_ctxs[handle] = ctx;
	mutex_unlock(&nv_rs_vgpu_lock);

	rc = nv_rs_vgpu_ffi_provision_vf(pf_gpu_id, gfid, vram_bytes, &ctx->pf_reservation);
	if (rc == -EBUSY)
		goto retain_slot;
	if (rc)
		goto release_slot;

	mutex_lock(&nv_rs_vgpu_lock);
	rc = nv_rs_vgpu_ffi_attach_vf(handle, pf_gpu_id, gfid, vram_bytes,
				      bar1_size_bytes, boot42_override, ctx);
	mutex_unlock(&nv_rs_vgpu_lock);
	if (!rc)
		return handle;

	if (nv_rs_vgpu_ffi_unprovision_vf(pf_gpu_id, gfid, &ctx->pf_reservation))
		goto retain_slot;
release_slot:
	mutex_lock(&nv_rs_vgpu_lock);
	nv_rs_vgpu_ctxs[handle] = NULL;
	mutex_unlock(&nv_rs_vgpu_lock);
	kfree(ctx);
	return rc;

retain_slot:
	mutex_lock(&nv_rs_vgpu_lock);
	ctx->retiring = true;
	mutex_unlock(&nv_rs_vgpu_lock);
	*pending_retirement = handle;
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_attach_vf);

int nv_rs_vgpu_detach_vf(int vf_handle)
{
	struct nv_rs_vgpu_cb_ctx *ctx;
	int rc;

	if (vf_handle < 0 || vf_handle >= NV_RS_VGPU_MAX_SLOTS)
		return -ENODEV;
	mutex_lock(&nv_rs_vgpu_lock);
	ctx = nv_rs_vgpu_ctxs[vf_handle];
	if (!ctx) {
		rc = -ENODEV;
		goto unlock;
	}
	if (ctx->retirement_inflight) {
		rc = -EBUSY;
		goto unlock;
	}
	if (!ctx->retiring) {
		rc = nv_rs_vgpu_ffi_detach_vf(vf_handle);
		if (rc)
			goto unlock;
		ctx->retiring = true;
	}
	ctx->retirement_inflight = true;
	mutex_unlock(&nv_rs_vgpu_lock);

	rc = nv_rs_vgpu_ffi_unprovision_vf(ctx->pf_gpu_id, ctx->gfid, &ctx->pf_reservation);
	mutex_lock(&nv_rs_vgpu_lock);
	ctx->retirement_inflight = false;
	if (rc)
		goto unlock;
	nv_rs_vgpu_ctxs[vf_handle] = NULL;
	mutex_unlock(&nv_rs_vgpu_lock);
	kfree(ctx);
	return rc;

unlock:
	mutex_unlock(&nv_rs_vgpu_lock);
	return rc;
}
EXPORT_SYMBOL(nv_rs_vgpu_detach_vf);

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
