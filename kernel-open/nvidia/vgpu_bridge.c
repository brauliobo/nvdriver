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
bool nv_rs_vgpu_trace(void);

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

static DEFINE_MUTEX(nv_rs_vgpu_records_lock);
static LIST_HEAD(nv_rs_vgpu_records);
static struct workqueue_struct *nv_rs_vgpu_retry_wq;
static void nv_rs_vgpu_retry_work(struct work_struct *work);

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

static bool vgpu_trace;
module_param(vgpu_trace, bool, 0644);
MODULE_PARM_DESC(vgpu_trace, "Log every vGPU mediator event and trace each VF doorbell submit (debug; default: 0)");

bool nv_rs_vgpu_trace(void)
{
	return READ_ONCE(vgpu_trace);
}

void nv_rs_vgpu_log_event(u32 tag, u32 a, u32 b, u32 c)
{
	if (nv_rs_vgpu_trace())
		pr_info("nvidia_rs: vgpu tag=%u a=0x%x b=0x%x c=0x%x\n", tag, a, b, c);
	else
		pr_info_ratelimited("nvidia_rs: vgpu tag=%u a=0x%x b=0x%x c=0x%x\n",
				    tag, a, b, c);
}

/* Registers the record for a VF the variant binds: one per PF and GFID, refused while
 * an earlier record of that VF, a retained one included, still exists. */
struct nv_rs_vgpu *nv_rs_vgpu_register_vf(u32 pf_gpu_id, u32 gfid)
{
	struct nv_rs_vgpu *vf, *existing;

	vf = kzalloc(sizeof(*vf), GFP_KERNEL);
	if (!vf)
		return ERR_PTR(-ENOMEM);
	vf->pf_gpu_id = pf_gpu_id;
	vf->gfid = gfid;
	INIT_DELAYED_WORK(&vf->retry, nv_rs_vgpu_retry_work);
	mutex_lock(&nv_rs_vgpu_records_lock);
	list_for_each_entry(existing, &nv_rs_vgpu_records, record) {
		if (existing->pf_gpu_id == pf_gpu_id && existing->gfid == gfid) {
			mutex_unlock(&nv_rs_vgpu_records_lock);
			kfree(vf);
			return ERR_PTR(-EBUSY);
		}
	}
	list_add(&vf->record, &nv_rs_vgpu_records);
	mutex_unlock(&nv_rs_vgpu_records_lock);
	return vf;
}
EXPORT_SYMBOL(nv_rs_vgpu_register_vf);

/* Frees the record of an IDLE VF the variant is unbinding. */
int nv_rs_vgpu_unregister_vf(struct nv_rs_vgpu *vf)
{
	if (vf->step != NV_RS_VGPU_IDLE)
		return -EBUSY;
	mutex_lock(&nv_rs_vgpu_records_lock);
	list_del(&vf->record);
	mutex_unlock(&nv_rs_vgpu_records_lock);
	kfree(vf);
	return 0;
}
EXPORT_SYMBOL(nv_rs_vgpu_unregister_vf);

/* Takes a lease for an IDLE record: the mediator and the PF reservation. A lease the
 * PF cannot release at once stays with the record in PF_PENDING and sets *retire. */
int nv_rs_vgpu_attach_vf(struct nv_rs_vgpu *vf, const struct nv_rs_vgpu_profile *profile,
			 const struct nv_rs_vgpu_host_callbacks *cbs, void *opaque, bool *retire)
{
	int ret;

	*retire = false;
	if (!cbs || !cbs->read_guest_dma || !cbs->write_guest_dma ||
	    !cbs->prepare_setup_response || !cbs->finish_setup_response)
		return -EINVAL;
	if (vf->step != NV_RS_VGPU_IDLE)
		return -EBUSY;
	vf->ops = *cbs;
	vf->opaque = opaque;
	ret = nv_rs_vgpu_ffi_attach_vf(vf->pf_gpu_id, vf->gfid, profile, vf, &vf->session);
	if (vf->session)
		vf->step = NV_RS_VGPU_PF_PENDING;
	*retire = ret && vf->session;
	return ret;
}
EXPORT_SYMBOL(nv_rs_vgpu_attach_vf);

/* Leaves PF_PENDING once the PF confirms the VF retired: the lease is consumed then. */
static int nv_rs_vgpu_retire_pf(struct nv_rs_vgpu *vf)
{
	int ret;

	if (vf->step != NV_RS_VGPU_PF_PENDING)
		return 0;
	ret = nv_rs_vgpu_ffi_detach_vf(vf->session);
	if (ret)
		return ret;
	vf->session = NULL;
	vf->step = NV_RS_VGPU_FENCE_PENDING;
	return 0;
}

/* Detaches the mediator and retires the PF reservation. On success the record is in
 * FENCE_PENDING (or stays IDLE) and stays the caller's until nv_rs_vgpu_settle_vf()
 * or a handoff. */
int nv_rs_vgpu_detach_vf(struct nv_rs_vgpu *vf)
{
	return nv_rs_vgpu_retire_pf(vf);
}
EXPORT_SYMBOL(nv_rs_vgpu_detach_vf);

/* Returns a record whose VF the caller fenced and unbound after PF retirement to IDLE. */
int nv_rs_vgpu_settle_vf(struct nv_rs_vgpu *vf)
{
	if (vf->step == NV_RS_VGPU_PF_PENDING)
		return -EBUSY;
	vf->step = NV_RS_VGPU_IDLE;
	return 0;
}
EXPORT_SYMBOL(nv_rs_vgpu_settle_vf);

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
 * device lock while the lease still refuses the variant, so no probe can save the suppressed
 * reset methods as its own or take the VF before that binding is gone. */
static void nv_rs_vgpu_release_retained(struct nv_rs_vgpu *vf)
{
	struct pci_dev *pdev = vf->retained_vf;

	device_lock(&pdev->dev);
	if (!pdev->dev.driver) {
		memcpy(pdev->reset_methods, vf->reset_methods, sizeof(pdev->reset_methods));
		if (!vf->no_flr_reset)
			pdev->dev_flags &= ~PCI_DEV_FLAGS_NO_FLR_RESET;
	}
#ifdef NV_RS_VGPU_IOMMUFD
	if (vf->binding)
		iommufd_device_unbind(vf->binding);
#endif
	mutex_lock(&nv_rs_vgpu_records_lock);
	list_del(&vf->record);
	mutex_unlock(&nv_rs_vgpu_records_lock);
	device_unlock(&pdev->dev);
	pci_info(pdev, "nvidia_rs: PF confirmed VF retirement; releasing the VF\n");
	pci_dev_put(pdev);
	kfree(vf);
	module_put(THIS_MODULE);
}

static void nv_rs_vgpu_retry_work(struct work_struct *work)
{
	struct nv_rs_vgpu *vf = container_of(to_delayed_work(work), struct nv_rs_vgpu, retry);

	if (nv_rs_vgpu_retire_pf(vf) || nv_rs_vgpu_contain_vf_dma(vf->retained_vf)) {
		vf->retry_ms = min(2 * vf->retry_ms, (unsigned int)NV_RS_VGPU_RETRY_MAX_MS);
		queue_delayed_work(nv_rs_vgpu_retry_wq, &vf->retry, msecs_to_jiffies(vf->retry_ms));
		return;
	}
	nv_rs_vgpu_release_retained(vf);
}

/*
 * Takes over a VF whose variant driver is going away before its teardown is done, in
 * any step, with its detached IOMMUFD binding if it has one: the binding keeps the
 * VF in the IOMMU blocking domain until the VF is released. The retry continues from
 * the VF's current step, and the binding goes only once the VF's DMA is confirmed
 * contained in hardware, whether or not the VF is still registered; until then the
 * retry continues at its longest interval. The VF keeps its resets suppressed. Its
 * driver_override names only the variant, and the VF's record refuses a new
 * registration, so no driver binds the VF until the PF confirms retirement; this record
 * retries that and then restores the saved reset methods.
 */
int nv_rs_vgpu_handoff_vf(struct nv_rs_vgpu *vf, struct pci_dev *pdev, const u8 *reset_methods, bool no_flr_reset,
			  struct iommufd_device *binding)
{
	mutex_lock(&nv_rs_vgpu_records_lock);
	if (vf->step == NV_RS_VGPU_IDLE)
		vf->step = NV_RS_VGPU_FENCE_PENDING;
	memset(&vf->ops, 0, sizeof(vf->ops));
	vf->opaque = NULL;
	vf->retained_vf = pci_dev_get(pdev);
	vf->binding = binding;
	memcpy(vf->reset_methods, reset_methods, sizeof(vf->reset_methods));
	vf->no_flr_reset = no_flr_reset;
	vf->retry_ms = NV_RS_VGPU_RETRY_MIN_MS;
	__module_get(THIS_MODULE);
	queue_delayed_work(nv_rs_vgpu_retry_wq, &vf->retry, msecs_to_jiffies(vf->retry_ms));
	mutex_unlock(&nv_rs_vgpu_records_lock);
	return 0;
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

#ifdef NV_RS_VGPU_IOMMUFD
#ifdef NV_RS_HAVE_MODULE_IMPORT_NS_STR
MODULE_IMPORT_NS("IOMMUFD");
#else
MODULE_IMPORT_NS(IOMMUFD);
#endif
#endif
