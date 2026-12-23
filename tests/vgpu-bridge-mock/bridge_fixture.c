/* Host fixture for the production vGPU bridge: VF takeover, its retry and release. */
#include "../../kernel-open/nvidia/vgpu_bridge.c"
#include <stdio.h>

static unsigned int checks, allocations, module_refs, queued, fail_workqueue, unprovisions;
static int unprovision_status, attach_status;
static bool check_inflight_on_unprovision, saw_inflight_on_unprovision;
static bool mediator_attached[NV_RS_VGPU_MAX_SLOTS], reservation_held[NV_RS_VGPU_MAX_SLOTS];
static struct workqueue_struct workqueue;
static struct delayed_work *pending;
static struct pci_dev pf_dev = {.vfs_enabled = true};
static struct pci_dev vf = {.physfn = &pf_dev};
static bool pf_gone;
#define SRIOV_POS 0x100
static int watched_handle = -1;
static bool watching = true;
static bool released_in_order;
static struct iommufd_device *watched_binding;
static const u8 saved_methods[PCI_NUM_RESET_METHODS] = {1, 2, 3};
#define CHECK(v) do { assert(v); checks++; } while (0)

void mutex_lock(struct mutex *m) { assert(!m->held); m->held = true; }

void mutex_unlock(struct mutex *m)
{
	assert(m->held);
	m->held = false;
	if (watching && watched_handle >= 0 && !nv_rs_vgpu_ctxs[watched_handle])
		released_in_order = vf.dev.locked && !memcmp(vf.reset_methods, saved_methods, sizeof(saved_methods)) &&
				    (!watched_binding || watched_binding->unbinds == 1);
}

void iommufd_device_unbind(struct iommufd_device *idev)
{
	assert(!idev->unbinds);
	if (watching && watched_handle >= 0)
		assert(vf.dev.locked && nv_rs_vgpu_ctxs[watched_handle]);
	idev->unbinds++;
}

void device_lock(struct device *dev) { assert(!dev->locked); dev->locked = true; }
void device_unlock(struct device *dev) { assert(dev->locked); dev->locked = false; }
struct pci_dev *pci_dev_get(struct pci_dev *pdev) { pdev->refs++; return pdev; }
void pci_dev_put(struct pci_dev *pdev) { assert(pdev->refs > 0); pdev->refs--; }
void pci_clear_master(struct pci_dev *pdev) { pdev->master = pdev->master_stuck; }

int pci_find_ext_capability(struct pci_dev *dev, int cap)
{
	assert(dev == &pf_dev && cap == PCI_EXT_CAP_ID_SRIOV);
	return SRIOV_POS;
}

int pci_read_config_word(struct pci_dev *pdev, int where, u16 *value)
{
	if (pdev == &pf_dev) {
		assert(where == SRIOV_POS + PCI_SRIOV_CTRL);
		*value = pf_gone ? U16_MAX : pdev->vfs_enabled ? PCI_SRIOV_CTRL_VFE : 0;
		return 0;
	}
	assert(pdev == &vf && where == PCI_COMMAND);
	*value = pdev->master ? PCI_COMMAND_MASTER : 0;
	return pdev->command_read_error;
}

struct workqueue_struct *alloc_workqueue(const char *name, unsigned int flags, int active)
{
	(void)name, (void)flags, (void)active;
	return fail_workqueue ? NULL : &workqueue;
}

void destroy_workqueue(struct workqueue_struct *wq) { assert(wq == &workqueue && !pending); }

bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long delay)
{
	(void)delay;
	assert(wq == &workqueue && !pending);
	pending = dw;
	queued++;
	return true;
}

static void run_pending(void)
{
	struct delayed_work *dw = pending;

	pending = NULL;
	dw->fn(&dw->work);
}

void *kzalloc(size_t size, int flags) { (void)flags; allocations++; return calloc(1, size); }
void kfree(const void *ptr) { free((void *)ptr); }
void *kvzalloc(size_t size, int flags) { return kzalloc(size, flags); }
void kvfree(const void *ptr) { kfree(ptr); }
void __module_get(void *module) { (void)module; module_refs++; }
void module_put(void *module) { (void)module; assert(module_refs); module_refs--; }

/* The reservation and the mediator model what nvidia_rs frees: retiring either twice is a use after free. */
static int handle_of(const u32 *reservation)
{
	for (int i = 0; i < NV_RS_VGPU_MAX_SLOTS; i++)
		if (nv_rs_vgpu_ctxs[i] && &nv_rs_vgpu_ctxs[i]->pf_reservation == reservation)
			return i;
	assert(0);
	return -1;
}
int nv_rs_vgpu_ffi_provision_vf(u32 pf, u32 gfid, u64 bytes, const u32 *reservation)
{
	(void)pf, (void)gfid, (void)bytes;
	reservation_held[handle_of(reservation)] = true;
	return 0;
}
int nv_rs_vgpu_ffi_unprovision_vf(u32 pf, u32 gfid, const u32 *reservation)
{
	int handle = handle_of(reservation);

	(void)pf, (void)gfid;
	assert(reservation_held[handle]);
	if (check_inflight_on_unprovision) {
		assert(nv_rs_vgpu_ctxs[handle]->retirement_inflight);
		assert(nv_rs_vgpu_detach_vf(handle) == -EBUSY);
		assert(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, NULL) == -EBUSY);
		assert(nv_rs_vgpu_unregister_vf(handle) == -EBUSY);
		saw_inflight_on_unprovision = true;
	}
	unprovisions++;
	if (!unprovision_status)
		reservation_held[handle] = false;
	return unprovision_status;
}
int nv_rs_vgpu_ffi_attach_vf(int handle, u32 pf, u32 gfid, u64 bytes, u64 bar1, u32 boot42, void *ctx)
{
	(void)pf, (void)gfid, (void)bytes, (void)bar1, (void)boot42, (void)ctx;
	if (attach_status)
		return attach_status;
	mediator_attached[handle] = true;
	return 0;
}
int nv_rs_vgpu_ffi_detach_vf(int handle)
{
	assert(mediator_attached[handle]);
	mediator_attached[handle] = false;
	return 0;
}
int nv_rs_vgpu_ffi_check_ioas_replacement(int handle) { (void)handle; return 0; }
int nv_rs_vgpu_ffi_bar0_read(int handle, u64 offset, u32 size, u64 *value)
{
	(void)handle, (void)offset, (void)size, (void)value;
	return 0;
}
int nv_rs_vgpu_ffi_bar0_write(int handle, u64 offset, u32 size, u64 value)
{
	(void)handle, (void)offset, (void)size, (void)value;
	return 0;
}
int nv_rs_vgpu_ffi_handle_doorbell(int handle, u32 token) { (void)handle, (void)token; return 0; }
int nv_rs_vgpu_ffi_inject_irq(int handle, u32 vector) { (void)handle, (void)vector; return 0; }
int nv_rs_vgpu_ffi_bar1_info(int handle, u64 *offset, u64 *size)
{
	(void)handle, (void)offset, (void)size;
	return 0;
}

static int read_dma(void *opaque, u64 gpa, void *dst, size_t len) { (void)opaque, (void)gpa, (void)dst, (void)len; return 0; }
static int write_dma(void *opaque, u64 gpa, const void *src, size_t len) { (void)opaque, (void)gpa, (void)src, (void)len; return 0; }
static int prepare(void *opaque, u64 gpa, size_t len, void **page) { (void)opaque, (void)gpa, (void)len, (void)page; return 0; }
static void finish(void *opaque, u64 gpa, void *page, const void *src, size_t len)
{
	(void)opaque, (void)gpa, (void)page, (void)src, (void)len;
}

static const struct nv_rs_vgpu_host_callbacks cbs = {
	.read_guest_dma = read_dma, .write_guest_dma = write_dma,
	.prepare_setup_response = prepare, .finish_setup_response = finish,
};
static const u32 pf = 0x0700, gfid = 1;

/* The variant's probe registers the VF's record; an open attaches its mediator. */
static int bind_and_attach(void)
{
	int handle = nv_rs_vgpu_register_vf(pf, gfid);
	bool retire;

	assert(handle >= 0);
	assert(nv_rs_vgpu_attach_vf(handle, 1u << 30, 0, 0, &cbs, NULL, &retire) == 0 && !retire);
	return handle;
}

static bool retained(void)
{
	for (int i = 0; i < NV_RS_VGPU_MAX_SLOTS; i++)
		if (nv_rs_vgpu_ctxs[i] && nv_rs_vgpu_ctxs[i]->retained_vf)
			return true;
	return false;
}

int main(void)
{
	int handle;

	fail_workqueue = 1;
	CHECK(nv_rs_vgpu_bridge_init() == -ENOMEM);
	fail_workqueue = 0;
	CHECK(nv_rs_vgpu_bridge_init() == 0);

	handle = bind_and_attach();
	vf.refs = 1;
	vf.master = true;
	vf.dev_flags = PCI_DEV_FLAGS_NO_FLR_RESET;

	/* Takeover allocates nothing and pins nvidia_rs while it holds the VF. */
	allocations = 0;
	unprovision_status = -EBUSY;
	struct iommufd_device binding = {0};

	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, &binding) == 0);
	CHECK(allocations == 0 && module_refs == 1 && vf.refs == 2 && pending);
	CHECK(retained());
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, NULL) == -EBUSY);

	/* Unconfirmed PF retirement, then an unconfirmed fence, keep the VF. */
	run_pending();
	CHECK(pending && module_refs == 1 && retained());
	unprovision_status = 0;
	vf.master_stuck = true;
	run_pending();
	CHECK(pending && module_refs == 1 && retained());
	vf.master_stuck = false;
	vf.command_read_error = -EIO;
	run_pending();
	CHECK(pending && module_refs == 1 && retained());
	CHECK(!memcmp(vf.reset_methods, (u8[PCI_NUM_RESET_METHODS]){0}, PCI_NUM_RESET_METHODS));
	CHECK(!binding.unbinds);

	/* Both confirmed: reset methods return and the old binding is released under the device lock before the
	 * slot clears, so a reprobe cannot pass the retirement gate while that binding still owns the VF's DMA. */
	vf.command_read_error = 0;
	watched_handle = handle;
	watched_binding = &binding;
	run_pending();
	CHECK(!pending && released_in_order && !vf.master && !vf.dev.locked);
	CHECK(!(vf.dev_flags & PCI_DEV_FLAGS_NO_FLR_RESET));
	CHECK(!retained() && module_refs == 0 && vf.refs == 1);
	CHECK(binding.unbinds == 1);

	/* A removed VF whose PF still has VF Enable set can master DMA: its binding stays until its own BME reads
	 * back clear, and a PF whose VF Enable cannot be read does not count as having disabled it. */
	handle = bind_and_attach();
	watching = false;
	binding.unbinds = 0;
	vf.master = true;
	vf.master_stuck = true;
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
	run_pending();
	CHECK(pending && retained() && !binding.unbinds);
	pf_gone = true;
	vf.master_stuck = false;
	vf.command_read_error = -ENODEV;
	run_pending();
	CHECK(pending && retained() && !binding.unbinds);
	pf_gone = false;
	vf.command_read_error = 0;
	run_pending();
	CHECK(!pending && !retained() && binding.unbinds == 1 && module_refs == 0 && vf.refs == 1);

	/* A VF whose PF has VF Enable clear (SR-IOV disabled) no longer exists: its config space does not answer,
	 * and the PF's VF Enable read back clear is what releases it. */
	handle = bind_and_attach();
	binding.unbinds = 0;
	vf.master = true;
	vf.master_stuck = true;
	vf.command_read_error = -ENODEV;
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
	run_pending();
	CHECK(pending && retained() && !binding.unbinds);
	pf_dev.vfs_enabled = false;
	run_pending();
	CHECK(!pending && !retained() && binding.unbinds == 1 && module_refs == 0 && vf.refs == 1);

	/* PF retirement confirmed, then the variant's fence failed: the slot stays in FENCE_PENDING under the
	 * variant's handle, and a removal hands it off with no mediator left. The retry only fences. */
	watching = false;
	pf_dev.vfs_enabled = true;
	vf.master_stuck = false;
	vf.command_read_error = 0;
	unprovision_status = 0;
	handle = bind_and_attach();
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0 && !mediator_attached[handle] && !reservation_held[handle]);
	CHECK(nv_rs_vgpu_ctxs[handle]->step == NV_RS_VGPU_FENCE_PENDING);
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0);
	CHECK(nv_rs_vgpu_register_vf(pf, gfid) == -EBUSY);
	unprovisions = 0;
	vf.master_stuck = true;
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
	run_pending();
	run_pending();
	CHECK(pending && unprovisions == 0 && retained());
	vf.master_stuck = false;
	binding.unbinds = 0;
	run_pending();
	CHECK(!pending && unprovisions == 0 && binding.unbinds == 1 && module_refs == 0 && !nv_rs_vgpu_ctxs[handle]);

	/* A PF retirement that fails and then succeeds is retired once; a later fence failure retries only the fence. */
	handle = bind_and_attach();
	unprovision_status = -EBUSY;
	unprovisions = 0;
	CHECK(nv_rs_vgpu_detach_vf(handle) == -EBUSY && !mediator_attached[handle]);
	CHECK(nv_rs_vgpu_settle_vf(handle) == -EBUSY && nv_rs_vgpu_unregister_vf(handle) == -EBUSY);
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, NULL) == 0);
	run_pending();
	unprovision_status = 0;
	vf.master_stuck = true;
	run_pending();
	run_pending();
	CHECK(pending && unprovisions == 3 && !reservation_held[handle]);
	vf.master_stuck = false;
	run_pending();
	CHECK(!pending && unprovisions == 3 && module_refs == 0 && !nv_rs_vgpu_ctxs[handle]);

	/* The variant settles a record it fenced itself after PF retirement, can attach again, and unregisters it
	 * only once it is IDLE. */
	handle = bind_and_attach();
	CHECK(nv_rs_vgpu_unregister_vf(handle) == -EBUSY);
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0 && nv_rs_vgpu_settle_vf(handle) == 0);
	CHECK(nv_rs_vgpu_ctxs[handle]->step == NV_RS_VGPU_IDLE);
	bool retire;
	CHECK(nv_rs_vgpu_attach_vf(handle, 1u << 30, 0, 0, &cbs, NULL, &retire) == 0 && mediator_attached[handle]);
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0 && nv_rs_vgpu_settle_vf(handle) == 0);
	CHECK(nv_rs_vgpu_unregister_vf(handle) == 0 && !nv_rs_vgpu_ctxs[handle]);
	CHECK(nv_rs_vgpu_unregister_vf(handle) == -ENODEV && nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, NULL) == -ENODEV);

	/* A cdev detach retired the mediator and the record is IDLE, but the binding's own fence then failed: the
	 * record still exists, so removal hands the binding over and nvidia_rs fences and unbinds it. */
	handle = bind_and_attach();
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0 && nv_rs_vgpu_settle_vf(handle) == 0);
	unprovisions = 0;
	vf.master_stuck = true;
	binding.unbinds = 0;
	CHECK(nv_rs_vgpu_handoff_vf(handle, &vf, saved_methods, false, &binding) == 0 && retained());
	CHECK(nv_rs_vgpu_ctxs[handle]->step == NV_RS_VGPU_FENCE_PENDING);
	run_pending();
	CHECK(pending && !binding.unbinds && retained());
	vf.master_stuck = false;
	run_pending();
	CHECK(!pending && unprovisions == 0 && binding.unbinds == 1 && module_refs == 0 && !nv_rs_vgpu_ctxs[handle]);

	/* Failed attach rolls back PF provisioning while retirement_inflight stays set so concurrent
	 * teardown/handoff/unregister cannot race with nv_rs_vgpu_retire_pf(). */
	handle = nv_rs_vgpu_register_vf(pf, gfid);
	CHECK(handle >= 0);
	attach_status = -EIO;
	unprovision_status = 0;
	check_inflight_on_unprovision = true;
	saw_inflight_on_unprovision = false;
	CHECK(nv_rs_vgpu_attach_vf(handle, 1u << 30, 0, 0, &cbs, NULL, &retire) == -EIO && !retire);
	CHECK(saw_inflight_on_unprovision && !nv_rs_vgpu_ctxs[handle]->retirement_inflight);
	CHECK(nv_rs_vgpu_ctxs[handle]->step == NV_RS_VGPU_IDLE && !reservation_held[handle]);
	unprovision_status = -EBUSY;
	saw_inflight_on_unprovision = false;
	CHECK(nv_rs_vgpu_attach_vf(handle, 1u << 30, 0, 0, &cbs, NULL, &retire) == -EIO && retire);
	CHECK(saw_inflight_on_unprovision && !nv_rs_vgpu_ctxs[handle]->retirement_inflight);
	CHECK(nv_rs_vgpu_ctxs[handle]->step == NV_RS_VGPU_PF_PENDING && reservation_held[handle]);
	check_inflight_on_unprovision = false;
	attach_status = 0;
	unprovision_status = 0;
	CHECK(nv_rs_vgpu_detach_vf(handle) == 0 && nv_rs_vgpu_settle_vf(handle) == 0);
	CHECK(nv_rs_vgpu_unregister_vf(handle) == 0 && !nv_rs_vgpu_ctxs[handle]);

	nv_rs_vgpu_bridge_exit();
	printf("{\"production_vgpu_bridge_checks\":%u,\"workqueue_allocations_at_takeover\":0}\n", checks);
	return 0;
}
