/* Host fixture for the production vGPU bridge: VF takeover, its retry and release. */
#include "../../kernel-open/nvidia/vgpu_bridge.c"
#include <stdio.h>

static unsigned int checks, allocations, module_refs, queued, fail_workqueue, detaches;
static int unprovision_status;
static struct workqueue_struct workqueue;
static struct delayed_work *pending;
static struct pci_dev pf_dev = {.vfs_enabled = true};
static struct pci_dev vf = {.physfn = &pf_dev};
static bool pf_gone;
#define SRIOV_POS 0x100
static bool watching;
static bool released_in_order;
static struct iommufd_device *watched_binding;
static const u8 saved_methods[PCI_NUM_RESET_METHODS] = {1, 2, 3};
#define CHECK(v) do { assert(v); checks++; } while (0)

void mutex_lock(struct mutex *m) { assert(!m->held); m->held = true; }

void mutex_unlock(struct mutex *m)
{
	assert(m->held);
	m->held = false;
	if (watching && nv_rs_vgpu_records.next == &nv_rs_vgpu_records)
		released_in_order = vf.dev.locked && !memcmp(vf.reset_methods, saved_methods, sizeof(saved_methods)) &&
				    (!watched_binding || watched_binding->unbinds == 1);
}

void iommufd_device_unbind(struct iommufd_device *idev)
{
	assert(!idev->unbinds);
	if (watching)
		assert(vf.dev.locked && !list_empty(&nv_rs_vgpu_records));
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

/* The lease models what nvidia_rs frees on a confirmed retirement: retiring it again is a use after free. */
static int session;
static bool lease_live;
int nv_rs_vgpu_ffi_attach_vf(u32 pf, u32 gfid, const struct nv_rs_vgpu_profile *profile, void *ctx, void **out)
{
	(void)pf, (void)gfid, (void)profile, (void)ctx;
	assert(!lease_live);
	lease_live = true;
	*out = &session;
	return 0;
}
int nv_rs_vgpu_ffi_detach_vf(void *s)
{
	assert(s == &session && lease_live);
	detaches++;
	if (!unprovision_status)
		lease_live = false;
	return unprovision_status;
}
int nv_rs_vgpu_ffi_check_ioas_replacement(void *s) { (void)s; return 0; }
int nv_rs_vgpu_ffi_bar0_read(void *s, u64 offset, u32 size, u64 *value) { (void)s, (void)offset, (void)size, (void)value; return 0; }
int nv_rs_vgpu_ffi_bar0_write(void *s, u64 offset, u32 size, u64 value) { (void)s, (void)offset, (void)size, (void)value; return 0; }
int nv_rs_vgpu_ffi_handle_doorbell(void *s, u32 token) { (void)s, (void)token; return 0; }
int nv_rs_vgpu_ffi_inject_irq(void *s, u32 vector) { (void)s, (void)vector; return 0; }
int nv_rs_vgpu_ffi_bar1_info(void *s, u64 *offset, u64 *size) { (void)s, (void)offset, (void)size; return 0; }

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
static const struct nv_rs_vgpu_profile profile = { .vram_bytes = 1u << 30 };
static const u32 pf = 0x0700, gfid = 1;

/* The variant's probe registers the VF's record; an open takes its lease. */
static struct nv_rs_vgpu *bind_and_attach(void)
{
	struct nv_rs_vgpu *record = nv_rs_vgpu_register_vf(pf, gfid);
	bool retire;

	assert(!IS_ERR(record));
	assert(nv_rs_vgpu_attach_vf(record, &profile, &cbs, NULL, &retire) == 0 && !retire);
	return record;
}

static bool retained(void)
{
	struct nv_rs_vgpu *record;

	list_for_each_entry(record, &nv_rs_vgpu_records, record)
		if (record->retained_vf)
			return true;
	return false;
}

int main(void)
{
	struct nv_rs_vgpu *lease;

	fail_workqueue = 1;
	CHECK(nv_rs_vgpu_bridge_init() == -ENOMEM);
	fail_workqueue = 0;
	CHECK(nv_rs_vgpu_bridge_init() == 0);

	lease = bind_and_attach();
	vf.refs = 1;
	vf.master = true;
	vf.dev_flags = PCI_DEV_FLAGS_NO_FLR_RESET;

	/* Takeover allocates nothing and pins nvidia_rs while it holds the VF. */
	allocations = 0;
	unprovision_status = -EBUSY;
	struct iommufd_device binding = {0};

	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, &binding) == 0);
	CHECK(allocations == 0 && module_refs == 1 && vf.refs == 2 && pending);
	CHECK(retained());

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
	watching = true;
	watched_binding = &binding;
	run_pending();
	CHECK(!pending && released_in_order && !vf.master && !vf.dev.locked);
	CHECK(!(vf.dev_flags & PCI_DEV_FLAGS_NO_FLR_RESET));
	CHECK(!retained() && module_refs == 0 && vf.refs == 1);
	CHECK(binding.unbinds == 1);

	/* A removed VF whose PF still has VF Enable set can master DMA: its binding stays until its own BME reads
	 * back clear, and a PF whose VF Enable cannot be read does not count as having disabled it. */
	lease = bind_and_attach();
	watching = false;
	binding.unbinds = 0;
	vf.master = true;
	vf.master_stuck = true;
	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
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
	lease = bind_and_attach();
	binding.unbinds = 0;
	vf.master = true;
	vf.master_stuck = true;
	vf.command_read_error = -ENODEV;
	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
	run_pending();
	CHECK(pending && retained() && !binding.unbinds);
	pf_dev.vfs_enabled = false;
	run_pending();
	CHECK(!pending && !retained() && binding.unbinds == 1 && module_refs == 0 && vf.refs == 1);

	/* PF retirement confirmed, then the variant's fence failed: the VF stays in FENCE_PENDING with its lease
	 * consumed, and a removal hands it over without one. The retry only fences. */
	pf_dev.vfs_enabled = true;
	vf.master_stuck = false;
	vf.command_read_error = 0;
	unprovision_status = 0;
	lease = bind_and_attach();
	CHECK(nv_rs_vgpu_detach_vf(lease) == 0 && !lease_live && !lease->session);
	CHECK(lease->step == NV_RS_VGPU_FENCE_PENDING && nv_rs_vgpu_detach_vf(lease) == 0);
	detaches = 0;
	vf.master_stuck = true;
	binding.unbinds = 0;
	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, &binding) == 0 && module_refs == 1);
	run_pending();
	run_pending();
	CHECK(pending && detaches == 0 && retained());
	vf.master_stuck = false;
	run_pending();
	CHECK(!pending && detaches == 0 && binding.unbinds == 1 && module_refs == 0 && !retained());

	/* A PF retirement that fails and then succeeds consumes the lease once; a later fence failure retries only
	 * the fence. */
	lease = bind_and_attach();
	unprovision_status = -EBUSY;
	detaches = 0;
	CHECK(nv_rs_vgpu_detach_vf(lease) == -EBUSY && lease_live);
	CHECK(nv_rs_vgpu_settle_vf(lease) == -EBUSY && nv_rs_vgpu_unregister_vf(lease) == -EBUSY);
	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, NULL) == 0);
	run_pending();
	unprovision_status = 0;
	vf.master_stuck = true;
	run_pending();
	run_pending();
	CHECK(pending && detaches == 3 && !lease_live);
	vf.master_stuck = false;
	run_pending();
	CHECK(!pending && detaches == 3 && module_refs == 0);

	/* The variant settles a record it fenced itself after PF retirement, can take a lease again, and
	 * unregisters the record only once it is IDLE. */
	lease = bind_and_attach();
	CHECK(nv_rs_vgpu_unregister_vf(lease) == -EBUSY);
	CHECK(nv_rs_vgpu_register_vf(pf, gfid) == ERR_PTR(-EBUSY));
	CHECK(nv_rs_vgpu_detach_vf(lease) == 0 && nv_rs_vgpu_settle_vf(lease) == 0 && !lease_live);
	bool retire;
	CHECK(nv_rs_vgpu_attach_vf(lease, &profile, &cbs, NULL, &retire) == 0 && lease_live);
	CHECK(nv_rs_vgpu_detach_vf(lease) == 0 && nv_rs_vgpu_settle_vf(lease) == 0);
	CHECK(nv_rs_vgpu_unregister_vf(lease) == 0 && list_empty(&nv_rs_vgpu_records));

	/* A cdev detach retired the lease and the record is IDLE, but the binding's own fence then failed: the
	 * record still exists, so removal hands the binding over and nvidia_rs fences and unbinds it. */
	lease = bind_and_attach();
	CHECK(nv_rs_vgpu_detach_vf(lease) == 0 && nv_rs_vgpu_settle_vf(lease) == 0);
	detaches = 0;
	vf.master_stuck = true;
	binding.unbinds = 0;
	CHECK(nv_rs_vgpu_handoff_vf(lease, &vf, saved_methods, false, &binding) == 0 && retained());
	CHECK(lease->step == NV_RS_VGPU_FENCE_PENDING);
	run_pending();
	CHECK(pending && !binding.unbinds && retained());
	vf.master_stuck = false;
	run_pending();
	CHECK(!pending && detaches == 0 && binding.unbinds == 1 && module_refs == 0 && list_empty(&nv_rs_vgpu_records));

	nv_rs_vgpu_bridge_exit();
	printf("{\"production_vgpu_bridge_checks\":%u,\"workqueue_allocations_at_takeover\":0}\n", checks);
	return 0;
}
