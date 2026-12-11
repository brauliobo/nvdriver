// SPDX-License-Identifier: MIT
/*
 * Exported vGPU-GSP mediator bridge inside nvidia_rs.ko.
 *
 * Bridges the VFIO-PCI variant module (nvidia_rs_vfio_pci.ko) to the Rust
 * VgpuMediator (src/nvidia/src/vgpu_mediator.rs + kernel/vgpu_ffi.rs) with
 * guest DMA/IRQ callbacks. The VFIO device serializes access to its session.
 */
#include <linux/module.h>
#include <linux/err.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/printk.h>
#include "vgpu_bridge.h"

extern int nv_rs_vgpu_ffi_attach_vf(u32 pf_gpu_id, u32 gfid,
				    const struct nv_rs_vgpu_profile *profile,
				    void *cb_ctx, void **session_out);
extern int nv_rs_vgpu_ffi_detach_vf(void *session);
extern int nv_rs_vgpu_ffi_check_ioas_replacement(void *session);
extern int nv_rs_vgpu_ffi_bar0_read(void *session, u64 offset, u32 size,
				    u64 *val_out);
extern int nv_rs_vgpu_ffi_bar0_write(void *session, u64 offset, u32 size,
				     u64 val);
extern int nv_rs_vgpu_ffi_handle_doorbell(void *session, u32 token);
extern int nv_rs_vgpu_ffi_inject_irq(void *session, u32 vector);
extern int nv_rs_vgpu_ffi_bar1_info(void *session, u64 *offset_out,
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

struct nv_rs_vgpu {
	struct nv_rs_vgpu_host_callbacks ops;
	void *opaque;
	void *session;
};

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
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.read_guest_dma)
		return -EINVAL;
	return ctx->ops.read_guest_dma(ctx->opaque, gpa, dst, len);
}

int nv_rs_vgpu_cb_dma_write(void *ctx_ptr, u64 gpa, const u8 *src, size_t len)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.write_guest_dma)
		return -EINVAL;
	return ctx->ops.write_guest_dma(ctx->opaque, gpa, src, len);
}

int nv_rs_vgpu_cb_prepare_setup_response(void *ctx_ptr, u64 gpa, size_t len, void **page)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	return ctx->ops.prepare_setup_response(ctx->opaque, gpa, len, page);
}

void nv_rs_vgpu_cb_finish_setup_response(void *ctx_ptr, u64 gpa, void *page, const void *src, size_t len)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	ctx->ops.finish_setup_response(ctx->opaque, gpa, page, src, len);
}

int nv_rs_vgpu_cb_fbmem_read(void *ctx_ptr, u64 bar2_off, u8 *dst, size_t len)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.read_guest_fbmem)
		return -ENODEV;
	return ctx->ops.read_guest_fbmem(ctx->opaque, bar2_off, dst, len);
}

int nv_rs_vgpu_cb_fbmem_write(void *ctx_ptr, u64 bar2_off, const u8 *src, size_t len)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.write_guest_fbmem)
		return -ENODEV;
	return ctx->ops.write_guest_fbmem(ctx->opaque, bar2_off, src, len);
}

int nv_rs_vgpu_cb_hw_bar0_read32(void *ctx_ptr, u64 offset, u32 *val_out)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.hw_bar0_read32 || !val_out)
		return -ENODEV;
	return ctx->ops.hw_bar0_read32(ctx->opaque, offset, val_out);
}

int nv_rs_vgpu_cb_hw_bar0_write32(void *ctx_ptr, u64 offset, u32 val)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (!ctx || !ctx->ops.hw_bar0_write32)
		return -ENODEV;
	return ctx->ops.hw_bar0_write32(ctx->opaque, offset, val);
}

void nv_rs_vgpu_cb_inject_irq(void *ctx_ptr, u32 vector)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (ctx && ctx->ops.inject_irq)
		ctx->ops.inject_irq(ctx->opaque, vector);
}

void nv_rs_vgpu_log_event(u32 tag, u32 a, u32 b, u32 c)
{
	pr_info_ratelimited("nvidia_rs: vgpu tag=%u a=0x%x b=0x%x c=0x%x\n",
			    tag, a, b, c);
}

struct nv_rs_vgpu *nv_rs_vgpu_attach_vf(u32 pf_gpu_id, u32 gfid,
				       const struct nv_rs_vgpu_profile *profile,
				       const struct nv_rs_vgpu_host_callbacks *cbs,
				       void *opaque, struct nv_rs_vgpu **pending)
{
	struct nv_rs_vgpu *vf;
	int ret;

	*pending = NULL;
	if (!cbs || !cbs->read_guest_dma || !cbs->write_guest_dma ||
	    !cbs->prepare_setup_response || !cbs->finish_setup_response)
		return ERR_PTR(-EINVAL);

	vf = kzalloc(sizeof(*vf), GFP_KERNEL);
	if (!vf)
		return ERR_PTR(-ENOMEM);

	vf->ops = *cbs;
	vf->opaque = opaque;
	ret = nv_rs_vgpu_ffi_attach_vf(pf_gpu_id, gfid, profile, vf, &vf->session);
	if (!ret)
		return vf;
	if (vf->session)
		*pending = vf;
	else
		kfree(vf);
	return ERR_PTR(ret);
}
EXPORT_SYMBOL(nv_rs_vgpu_attach_vf);

int nv_rs_vgpu_detach_vf(struct nv_rs_vgpu *vf)
{
	int ret = nv_rs_vgpu_ffi_detach_vf(vf->session);

	if (!ret)
		kfree(vf);
	return ret;
}
EXPORT_SYMBOL(nv_rs_vgpu_detach_vf);

int nv_rs_vgpu_check_ioas_replacement(struct nv_rs_vgpu *vf)
{
	return nv_rs_vgpu_ffi_check_ioas_replacement(vf->session);
}
EXPORT_SYMBOL(nv_rs_vgpu_check_ioas_replacement);

int nv_rs_vgpu_bar0_read(struct nv_rs_vgpu *vf, u64 offset, u32 size, u64 *val_out)
{
	return nv_rs_vgpu_ffi_bar0_read(vf->session, offset, size, val_out);
}
EXPORT_SYMBOL(nv_rs_vgpu_bar0_read);

int nv_rs_vgpu_bar0_write(struct nv_rs_vgpu *vf, u64 offset, u32 size, u64 val)
{
	return nv_rs_vgpu_ffi_bar0_write(vf->session, offset, size, val);
}
EXPORT_SYMBOL(nv_rs_vgpu_bar0_write);

int nv_rs_vgpu_handle_doorbell(struct nv_rs_vgpu *vf, u32 token)
{
	return nv_rs_vgpu_ffi_handle_doorbell(vf->session, token);
}
EXPORT_SYMBOL(nv_rs_vgpu_handle_doorbell);

int nv_rs_vgpu_inject_irq(struct nv_rs_vgpu *vf, u32 vector)
{
	return nv_rs_vgpu_ffi_inject_irq(vf->session, vector);
}
EXPORT_SYMBOL(nv_rs_vgpu_inject_irq);

int nv_rs_vgpu_bar1_info(struct nv_rs_vgpu *vf, u64 *offset_out, u64 *size_out)
{
	return nv_rs_vgpu_ffi_bar1_info(vf->session, offset_out, size_out);
}
EXPORT_SYMBOL(nv_rs_vgpu_bar1_info);
