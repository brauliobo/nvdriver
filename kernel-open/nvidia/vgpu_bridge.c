// SPDX-License-Identifier: MIT
/*
 * Exported vGPU-GSP mediator bridge inside nvidia_rs.ko.
 *
 * Bridges the VFIO-PCI variant module (nvidia_rs_vfio_pci.ko) to the Rust
 * VgpuMediator (src/nvidia/src/vgpu_mediator.rs + kernel/vgpu_ffi.rs) with
 * guest DMA/IRQ callbacks. The VFIO device serializes access to its session.
 */
#include <linux/device.h>
#include <linux/err.h>
#include <linux/jiffies.h>
#include <linux/list.h>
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

/*
 * A VF record's steps. The record exists from the variant's probe to its removal, or
 * until nvidia_rs finishes a VF handed over to it, so every teardown step has an
 * owner, whether or not a mediator is attached. IDLE: no lease, nothing to retire.
 * PF_PENDING: a Rust lease (mediator and PF framebuffer reservation) is held.
 * Leaving PF_PENDING consumes the lease: both are retired together and the lease is
 * freed, so session is NULL from then on. A retry repeats only the current step, so
 * a freed lease is never retired again. In FENCE_PENDING only the VF's DMA fence (and
 * its binding) is left.
 */
enum nv_rs_vgpu_step {
	NV_RS_VGPU_IDLE,
	NV_RS_VGPU_PF_PENDING,
	NV_RS_VGPU_FENCE_PENDING,
};

/*
 * One VF record, keyed by the VF's PF and GFID. Once the VFIO variant hands it over
 * before its teardown is done, in any step, it also owns the VF: its framebuffer
 * reservation, its suppressed resets, its binding and the retry. The variant module
 * is then out of the loop.
 */
struct nv_rs_vgpu {
	struct nv_rs_vgpu_host_callbacks ops;
	void *opaque;
	void *session;
	enum nv_rs_vgpu_step step;
	u32 pf_gpu_id;
	u32 gfid;
	struct list_head record;
	struct pci_dev *retained_vf;
	struct iommufd_device *binding;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	bool no_flr_reset;
	unsigned int retry_ms;
	struct delayed_work retry;
};

#define NV_RS_VGPU_RETRY_MIN_MS 100
#define NV_RS_VGPU_RETRY_MAX_MS 10000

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

	if (!ctx || !ctx->ops.prepare_setup_response || !ctx->ops.finish_setup_response || !page)
		return -EINVAL;
	return ctx->ops.prepare_setup_response(ctx->opaque, gpa, len, page);
}

void nv_rs_vgpu_cb_finish_setup_response(void *ctx_ptr, u64 gpa, void *page, const void *src, size_t len)
{
	struct nv_rs_vgpu *ctx = ctx_ptr;

	if (ctx && ctx->ops.finish_setup_response)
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
