// SPDX-License-Identifier: GPL-2.0-only
/*
 * VFIO-PCI Variant Mediator for NVIDIA SR-IOV Virtual Functions.
 *
 * Binds to hardware SR-IOV VFs (via driver_override, pdev->is_virtfn == true)
 * using vfio_pci_core with .driver_managed_dma = true so IOMMU/DMA GPA
 * mappings are managed by VFIO/IOMMUFD while VF BAR0 is trapped and routed
 * through nvidia_rs.ko's VgpuMediator (VGPU_GSP_CTRL_BUF_V1 v2 + raw "VRPC").
 * BAR1 and BAR3 remain directly mappable via vfio_pci_core.
 */
#include <linux/device.h>
#include <linux/err.h>
#include <linux/eventfd.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/iommufd.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/log2.h>
#include <linux/module.h>
#include <linux/highmem.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/sched/signal.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/uaccess.h>
#include <linux/uuid.h>
#include <linux/version.h>
#include <linux/vfio.h>
#include <linux/vfio_pci_core.h>
#include <linux/workqueue.h>

#include "nv_rs_vgpu_bridge.h"

#define NV_RS_VFIO_DEFAULT_BOOT42 0x196000a1U /* AD106 A1 */

static unsigned int vgpu_boot42 = NV_RS_VFIO_DEFAULT_BOOT42;
module_param(vgpu_boot42, uint, 0644);
MODULE_PARM_DESC(vgpu_boot42,
		 "Emulated NV_PMC_BOOT_42 exposed on VF BAR0 (default 0x196000a1 AD106)");

static unsigned int vgpu_vram_mb;
module_param(vgpu_vram_mb, uint, 0644);
MODULE_PARM_DESC(vgpu_vram_mb, "Guest VRAM size in MiB (0 = auto from VF BAR1)");

struct nv_rs_vfio_profile_mb {
	unsigned int vram;
	unsigned int bar1;
	unsigned int plugin_heap;
	uuid_t generation;
};

#define NV_RS_VFIO_RETIRE_RETRY_MS 100

enum nv_rs_vfio_retire_action {
	NV_RS_VFIO_RETIRE_NONE,
	NV_RS_VFIO_RETIRE_MEDIATOR,
	NV_RS_VFIO_DETACH_IOAS,
	NV_RS_VFIO_UNBIND_IOMMUFD,
};

struct nv_rs_vfio_retirement {
	struct list_head entry;
	struct delayed_work work;
	struct iommufd_device *binding;
	struct nv_rs_vfio_vdev *vf;
	u32 pf_gpu_id;
	u32 gfid;
	struct nv_rs_vgpu *mediator;
	enum nv_rs_vfio_retire_action action;
};

static DEFINE_MUTEX(nv_rs_vfio_retirement_lock);
static LIST_HEAD(nv_rs_vfio_retirements);

static void nv_rs_vfio_retire_work(struct work_struct *work);
static int nv_rs_vfio_request_retirement_locked(struct nv_rs_vfio_vdev *nv_vdev,
						enum nv_rs_vfio_retire_action action);

struct nv_rs_vfio_vdev {
	struct vfio_pci_core_device core_vdev;
	struct mutex lock;
	struct mutex setup_response_lock;
	spinlock_t irq_lock;
	struct eventfd_ctx **irq_triggers;
	struct eventfd_ctx **irq_update;
	u32 irq_capacity;
	struct iommufd_access *guest_access;
	struct nv_rs_vfio_retirement *retirement;
	void __iomem *bar0_io;
	resource_size_t bar0_len;
	void __iomem *bar3_io;
	resource_size_t bar3_len;
	struct nv_rs_vgpu *vf;
	struct nv_rs_vgpu_profile active;
	u64 bar1_limit;
	struct nv_rs_vfio_profile_mb profile_mb;
	struct nv_rs_vfio_profile_mb active_profile;
	int irq_index;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	bool no_flr_reset;
};

static ssize_t vgpu_profile_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	struct nv_rs_vfio_profile_mb profile;

	mutex_lock(&nv_vdev->lock);
	profile = nv_vdev->profile_mb;
	mutex_unlock(&nv_vdev->lock);
	return sysfs_emit(buf, "%u %u %u %pUb\n", profile.vram, profile.bar1,
			  profile.plugin_heap, &profile.generation);
}

static ssize_t vgpu_profile_store(struct device *dev, struct device_attribute *attr,
				  const char *buf, size_t count)
{
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	struct nv_rs_vfio_profile_mb profile;
	char **fields;
	int n, ret = -EINVAL;

	fields = argv_split(GFP_KERNEL, buf, &n);
	if (!fields)
		return -ENOMEM;
	if (n == 4 && !kstrtouint(fields[0], 10, &profile.vram) &&
	    !kstrtouint(fields[1], 10, &profile.bar1) &&
	    !kstrtouint(fields[2], 10, &profile.plugin_heap) &&
	    strlen(fields[3]) == UUID_STRING_LEN && !uuid_parse(fields[3], &profile.generation) &&
	    !uuid_is_null(&profile.generation))
		ret = 0;
	argv_free(fields);
	if (ret)
		return ret;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->active.vram_bytes)
		ret = -EBUSY;
	else if ((profile.bar1 && (!is_power_of_2(profile.bar1) ||
		  ((u64)profile.bar1 << 20) > pci_resource_len(to_pci_dev(dev), 1))) ||
		 (profile.plugin_heap && profile.plugin_heap < 64))
		ret = -EINVAL;
	else
		nv_vdev->profile_mb = profile;
	mutex_unlock(&nv_vdev->lock);
	return ret ? (ssize_t)ret : (ssize_t)count;
}
static DEVICE_ATTR_RW(vgpu_profile);

static ssize_t vgpu_active_profile_show(struct device *dev, struct device_attribute *attr,
				       char *buf)
{
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	ssize_t ret = -ENODEV;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->active.vram_bytes && nv_vdev->vf) {
		const struct nv_rs_vfio_profile_mb *profile = &nv_vdev->active_profile;

		ret = sysfs_emit(buf, "%u %u %u %pUb\n", profile->vram, profile->bar1,
				 profile->plugin_heap, &profile->generation);
	}
	mutex_unlock(&nv_vdev->lock);
	return ret;
}
static DEVICE_ATTR_RO(vgpu_active_profile);

static struct attribute *nv_rs_vfio_attrs[] = {
	&dev_attr_vgpu_profile.attr,
	&dev_attr_vgpu_active_profile.attr,
	NULL,
};
ATTRIBUTE_GROUPS(nv_rs_vfio);

static int nv_rs_vfio_dma_rw(struct nv_rs_vfio_vdev *nv_vdev, u64 gpa,
			    void *buf, size_t len, bool write)
{
	lockdep_assert_held(&nv_vdev->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	if (nv_vdev->guest_access)
		return iommufd_access_rw(nv_vdev->guest_access, gpa, buf, len,
					write ? IOMMUFD_ACCESS_RW_WRITE : IOMMUFD_ACCESS_RW_READ);
#endif
	return vfio_dma_rw(&nv_vdev->core_vdev.vdev, gpa, buf, len, write);
}

static int nv_rs_vfio_dma_read(void *opaque, u64 gpa, void *dst, size_t len)
{
	return nv_rs_vfio_dma_rw(opaque, gpa, dst, len, false);
}

static int nv_rs_vfio_dma_write(void *opaque, u64 gpa, const void *src,
				size_t len)
{
	return nv_rs_vfio_dma_rw(opaque, gpa, (void *)src, len, true);
}

static int nv_rs_vfio_prepare_setup_response(void *opaque, u64 gpa, size_t len, void **cookie)
{
#if IS_ENABLED(CONFIG_IOMMUFD)
	struct nv_rs_vfio_vdev *nv_vdev = opaque;
	struct page *page;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (!nv_vdev->guest_access)
		return -EOPNOTSUPP;
	if (gpa > ULONG_MAX || !IS_ALIGNED(gpa, sizeof(u32)) ||
	    len < sizeof(u32) || len > PAGE_SIZE - offset_in_page(gpa))
		return -EINVAL;

	mutex_lock(&nv_vdev->setup_response_lock);
	ret = iommufd_access_pin_pages(nv_vdev->guest_access, gpa & PAGE_MASK, PAGE_SIZE,
				       &page, IOMMUFD_ACCESS_RW_WRITE);
	if (ret) {
		mutex_unlock(&nv_vdev->setup_response_lock);
		return ret;
	}
	*cookie = page;
	return 0;
#else
	return -EOPNOTSUPP;
#endif
}

static void nv_rs_vfio_finish_setup_response(void *opaque, u64 gpa, void *cookie, const void *src, size_t len)
{
#if IS_ENABLED(CONFIG_IOMMUFD)
	struct nv_rs_vfio_vdev *nv_vdev = opaque;
	struct page *page = cookie;

	lockdep_assert_held(&nv_vdev->lock);
	lockdep_assert_held(&nv_vdev->setup_response_lock);
	if (src) {
		void *mapping = kmap_local_page(page);
		u8 *dst = mapping + offset_in_page(gpa);
		__le32 response_id;

		memcpy(&response_id, src, sizeof(response_id));
		memcpy(dst + sizeof(response_id), src + sizeof(response_id), len - sizeof(response_id));
		smp_store_release((__le32 *)dst, response_id);
		kunmap_local(mapping);
		set_page_dirty_lock(page);
	}
	iommufd_access_unpin_pages(nv_vdev->guest_access, gpa & PAGE_MASK, PAGE_SIZE);
	mutex_unlock(&nv_vdev->setup_response_lock);
#endif
}

/* BAR3 copies go through VFIO's own accessors, as BAR0 does: each access holds
 * memory_lock and is refused while the VF is in D3hot or has memory decode off. */
static int nv_rs_vfio_bar3_copy(struct nv_rs_vfio_vdev *nv_vdev, u64 bar2_off, u8 *buf, size_t len,
				bool write)
{
	struct vfio_pci_core_device *vdev = &nv_vdev->core_vdev;
	size_t done = 0;
	int ret = 0;

	if (!nv_vdev->bar3_io || bar2_off + len < bar2_off || bar2_off + len > (u64)nv_vdev->bar3_len)
		return -EFAULT;
	while (!ret && done < len) {
		void __iomem *io = nv_vdev->bar3_io + bar2_off + done;

		if (!((bar2_off + done) & 3) && len - done >= 4) {
			u32 word = 0;

			if (write) {
				memcpy(&word, buf + done, 4);
				ret = vfio_pci_core_iowrite32(vdev, true, word, io);
			} else {
				ret = vfio_pci_core_ioread32(vdev, true, &word, io);
				if (!ret)
					memcpy(buf + done, &word, 4);
			}
			done += 4;
		} else {
			ret = write ? vfio_pci_core_iowrite8(vdev, true, buf[done], io)
				    : vfio_pci_core_ioread8(vdev, true, &buf[done], io);
			done += 1;
		}
	}
	return ret;
}

static int nv_rs_vfio_fbmem_read(void *opaque, u64 bar2_off, void *dst,
				 size_t len)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !dst)
		return -EINVAL;
	return nv_rs_vfio_bar3_copy(nv_vdev, bar2_off, dst, len, false);
}

static int nv_rs_vfio_fbmem_write(void *opaque, u64 bar2_off, const void *src,
				  size_t len)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !src)
		return -EINVAL;
	return nv_rs_vfio_bar3_copy(nv_vdev, bar2_off, (u8 *)src, len, true);
}

static int nv_rs_vfio_hw_bar0_read32(void *opaque, u64 offset, u32 *val_out)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !val_out)
		return -EINVAL;
	if (!nv_vdev->bar0_io || offset + 4 > (u64)nv_vdev->bar0_len)
		return -ENODEV;
	return vfio_pci_core_ioread32(&nv_vdev->core_vdev, true, val_out, nv_vdev->bar0_io + offset);
}

static int nv_rs_vfio_hw_bar0_write32(void *opaque, u64 offset, u32 val)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev)
		return -EINVAL;
	if (!nv_vdev->bar0_io || offset + 4 > (u64)nv_vdev->bar0_len)
		return -ENODEV;
	return vfio_pci_core_iowrite32(&nv_vdev->core_vdev, true, val, nv_vdev->bar0_io + offset);
}

static void nv_rs_vfio_inject_irq(void *opaque, u32 vector)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;
	struct eventfd_ctx *ctx = NULL;
	unsigned long flags;

	if (!nv_vdev)
		return;
	spin_lock_irqsave(&nv_vdev->irq_lock, flags);
	if (vector < nv_vdev->irq_capacity)
		ctx = nv_vdev->irq_triggers[vector];
	if (!ctx)
		ctx = nv_vdev->irq_triggers[0];
	if (ctx)
		eventfd_signal(ctx);
	spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
}

static const struct nv_rs_vgpu_host_callbacks nv_rs_vfio_host_cbs = {
	.read_guest_dma = nv_rs_vfio_dma_read,
	.write_guest_dma = nv_rs_vfio_dma_write,
	.prepare_setup_response = nv_rs_vfio_prepare_setup_response,
	.finish_setup_response = nv_rs_vfio_finish_setup_response,
	.read_guest_fbmem = nv_rs_vfio_fbmem_read,
	.write_guest_fbmem = nv_rs_vfio_fbmem_write,
	.hw_bar0_read32 = nv_rs_vfio_hw_bar0_read32,
	.hw_bar0_write32 = nv_rs_vfio_hw_bar0_write32,
	.inject_irq = nv_rs_vfio_inject_irq,
};

static void nv_rs_vfio_put_irq_contexts(struct eventfd_ctx **ctxs, u32 count)
{
	u32 i;

	for (i = 0; i < count; i++) {
		if (ctxs[i])
			eventfd_ctx_put(ctxs[i]);
		ctxs[i] = NULL;
	}
}

static void nv_rs_vfio_clear_irq_triggers(struct nv_rs_vfio_vdev *nv_vdev)
{
	unsigned long flags;
	size_t bytes = nv_vdev->irq_capacity * sizeof(*nv_vdev->irq_triggers);

	lockdep_assert_held(&nv_vdev->lock);
	spin_lock_irqsave(&nv_vdev->irq_lock, flags);
	memcpy(nv_vdev->irq_update, nv_vdev->irq_triggers, bytes);
	memset(nv_vdev->irq_triggers, 0, bytes);
	spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
	nv_vdev->irq_index = -1;
	nv_rs_vfio_put_irq_contexts(nv_vdev->irq_update, nv_vdev->irq_capacity);
}

static int nv_rs_vfio_init_dev(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	mutex_init(&nv_vdev->lock);
	mutex_init(&nv_vdev->setup_response_lock);
	spin_lock_init(&nv_vdev->irq_lock);
	nv_vdev->irq_index = -1;

	return vfio_pci_core_init_dev(core_vdev);
}

static void nv_rs_vfio_release_dev(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	kfree(nv_vdev->irq_triggers);
	kfree(nv_vdev->retirement);
	vfio_pci_core_release_dev(core_vdev);
}

static void nv_rs_vfio_disable_hw_reset(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;

	/*
	 * Never issue hardware PCIe FLR/PM/bus reset to an NVIDIA GA10x SR-IOV VF:
	 * hardware FLR on GA106 VFs hangs the VF ("not ready 65535ms after FLR"),
	 * stalls MMCFG reads in pci_restore_state(), and disrupts PF GSP-RM DMA.
	 * VF resets are handled purely in software by VgpuMediator.
	 */
	memcpy(nv_vdev->reset_methods, pdev->reset_methods, sizeof(pdev->reset_methods));
	nv_vdev->no_flr_reset = pdev->dev_flags & PCI_DEV_FLAGS_NO_FLR_RESET;
	memset(pdev->reset_methods, 0, sizeof(pdev->reset_methods));
	pdev->dev_flags |= PCI_DEV_FLAGS_NO_FLR_RESET;
}

static void nv_rs_vfio_restore_hw_reset(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;

	memcpy(pdev->reset_methods, nv_vdev->reset_methods, sizeof(pdev->reset_methods));
	if (!nv_vdev->no_flr_reset)
		pdev->dev_flags &= ~PCI_DEV_FLAGS_NO_FLR_RESET;
}

static u64 nv_rs_vfio_bar1_size(struct pci_dev *pdev)
{
	return pci_resource_len(pdev, 1) ?: 256ULL << 20;
}

static int nv_rs_vfio_attach_mediator_locked(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct nv_rs_vfio_retirement *owner = nv_vdev->retirement;
	bool retire;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (owner->action != NV_RS_VFIO_RETIRE_NONE || nv_vdev->vf)
		return -EBUSY;
	ret = nv_rs_vgpu_attach_vf(owner->mediator, &nv_vdev->active, &nv_rs_vfio_host_cbs, nv_vdev, &retire);
	if (!ret)
		nv_vdev->vf = owner->mediator;
	else if (retire)
		nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_RETIRE_MEDIATOR);
	return ret;
}

static int nv_rs_vfio_reattach_mediator(struct nv_rs_vfio_vdev *nv_vdev)
{
	int ret;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->retirement->action != NV_RS_VFIO_RETIRE_NONE) {
		ret = -EBUSY;
		goto unlock;
	}
#if IS_ENABLED(CONFIG_IOMMUFD)
	if (nv_vdev->core_vdev.vdev.iommufd_device && !nv_vdev->core_vdev.vdev.iommufd_attached) {
		ret = -EBUSY;
		goto unlock;
	}
#endif
	ret = nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_RETIRE_MEDIATOR);
	if (!ret)
		ret = nv_rs_vfio_attach_mediator_locked(nv_vdev);
unlock:
	mutex_unlock(&nv_vdev->lock);
	return ret;
}

static int nv_rs_vfio_open_device(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;
	unsigned int vram_mb;
	int ret;

	lockdep_assert_held(&core_vdev->dev_set->lock);
	mutex_lock(&nv_vdev->lock);
	ret = nv_vdev->retirement->action != NV_RS_VFIO_RETIRE_NONE ? -EBUSY : 0;
	mutex_unlock(&nv_vdev->lock);
	if (ret)
		return ret;
	ret = vfio_pci_core_enable(&nv_vdev->core_vdev);
	if (ret)
		return ret;
	nv_vdev->core_vdev.reset_works = false;

	nv_vdev->bar0_len = pci_resource_len(pdev, 0);
	nv_vdev->bar0_io = pci_iomap(pdev, 0, 0);
	if (!nv_vdev->bar0_io) {
		ret = -ENODEV;
		goto disable;
	}

	if (pci_resource_len(pdev, 3) > 0) {
		nv_vdev->bar3_len = pci_resource_len(pdev, 3);
		nv_vdev->bar3_io = ioremap(pci_resource_start(pdev, 3),
					   nv_vdev->bar3_len);
		if (!nv_vdev->bar3_io) {
			ret = -ENOMEM;
			goto unmap_bar0;
		}
	}

	mutex_lock(&nv_vdev->lock);
	vram_mb = nv_vdev->profile_mb.vram ?: READ_ONCE(vgpu_vram_mb);
	nv_vdev->bar1_limit = (u64)nv_vdev->profile_mb.bar1 << 20;
	nv_vdev->active = (struct nv_rs_vgpu_profile) {
		.vram_bytes = vram_mb ? (u64)vram_mb << 20 : nv_rs_vfio_bar1_size(pdev),
		.bar1_bytes = nv_vdev->bar1_limit ?: nv_rs_vfio_bar1_size(pdev),
		.plugin_heap_bytes = (u64)nv_vdev->profile_mb.plugin_heap << 20,
		.boot42 = READ_ONCE(vgpu_boot42),
	};
	ret = nv_rs_vfio_attach_mediator_locked(nv_vdev);
	if (ret)
		nv_vdev->active.vram_bytes = 0;
	else
		nv_vdev->active_profile = nv_vdev->profile_mb;
	mutex_unlock(&nv_vdev->lock);
	if (ret)
		goto unmap_bar3;

	vfio_pci_core_finish_enable(&nv_vdev->core_vdev);
	nv_vdev->core_vdev.bar_mmap_supported[VFIO_PCI_BAR0_REGION_INDEX] = false;
	return 0;

unmap_bar3:
	if (nv_vdev->bar3_io) {
		iounmap(nv_vdev->bar3_io);
		nv_vdev->bar3_io = NULL;
	}
unmap_bar0:
	nv_vdev->bar3_len = 0;
	pci_iounmap(pdev, nv_vdev->bar0_io);
	nv_vdev->bar0_io = NULL;
disable:
	nv_vdev->bar0_len = 0;
	vfio_pci_core_disable(&nv_vdev->core_vdev);
	return ret;
}

static void nv_rs_vfio_close_device(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	enum nv_rs_vfio_retire_action action = NV_RS_VFIO_RETIRE_MEDIATOR;
	bool retiring;

	mutex_lock(&nv_vdev->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	if (core_vdev->iommufd_device)
		action = NV_RS_VFIO_DETACH_IOAS;
#endif
	nv_rs_vfio_request_retirement_locked(nv_vdev, action);
	nv_vdev->active.vram_bytes = 0;
	nv_rs_vfio_clear_irq_triggers(nv_vdev);
	mutex_unlock(&nv_vdev->lock);

	if (nv_vdev->bar3_io) {
		iounmap(nv_vdev->bar3_io);
		nv_vdev->bar3_io = NULL;
		nv_vdev->bar3_len = 0;
	}
	if (nv_vdev->bar0_io) {
		pci_iounmap(nv_vdev->core_vdev.pdev, nv_vdev->bar0_io);
		nv_vdev->bar0_io = NULL;
		nv_vdev->bar0_len = 0;
	}

	vfio_pci_core_close_device(core_vdev);

	mutex_lock(&nv_vdev->lock);
	retiring = nv_vdev->retirement->action != NV_RS_VFIO_RETIRE_NONE;
	mutex_unlock(&nv_vdev->lock);
	if (retiring)
		nv_rs_vgpu_fence_vf_dma(nv_vdev->core_vdev.pdev);
}

#if IS_ENABLED(CONFIG_IOMMUFD)
static void nv_rs_vfio_access_unmap(void *data, unsigned long iova, unsigned long length)
{
	struct nv_rs_vfio_vdev *nv_vdev = data;

	mutex_lock(&nv_vdev->setup_response_lock);
	mutex_unlock(&nv_vdev->setup_response_lock);
}

static const struct iommufd_access_ops nv_rs_vfio_access_ops = {
	.needs_pin_pages = 1,
	.unmap = nv_rs_vfio_access_unmap,
};

static int nv_rs_vfio_attach_ioas(struct vfio_device *core_vdev, u32 *pt_id)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	struct iommufd_access *access;
	u32 access_id;
	bool restore_mediator;
	int ret;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->retirement->action != NV_RS_VFIO_RETIRE_NONE) {
		ret = -EBUSY;
		goto unlock;
	}
	if (core_vdev->iommufd_attached && nv_vdev->vf) {
		ret = nv_rs_vgpu_check_ioas_replacement(nv_vdev->vf);
		if (ret)
			goto unlock;
	}
	access = iommufd_access_create(vfio_iommufd_device_ictx(core_vdev),
				      &nv_rs_vfio_access_ops, nv_vdev, &access_id);
	if (IS_ERR(access)) {
		ret = PTR_ERR(access);
		goto unlock;
	}
	/*
	 * CPU access to guest memory needs an IOAS. An HWPT ID still attaches the
	 * physical device; iommufd exports no lookup of its backing IOAS.
	 */
	ret = iommufd_access_attach(access, *pt_id);
	if (ret == -ENOENT) {
		iommufd_access_destroy(access);
		access = NULL;
	} else if (ret) {
		goto destroy_access;
	}
	restore_mediator = !nv_vdev->vf;
	if (restore_mediator) {
		ret = nv_rs_vfio_attach_mediator_locked(nv_vdev);
		if (ret)
			goto destroy_access;
	}
	ret = vfio_iommufd_physical_attach_ioas(core_vdev, pt_id);
	if (ret) {
		if (restore_mediator)
			nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_RETIRE_MEDIATOR);
		goto destroy_access;
	}
	if (nv_vdev->guest_access)
		iommufd_access_destroy(nv_vdev->guest_access);
	nv_vdev->guest_access = access;
	goto unlock;

destroy_access:
	if (access)
		iommufd_access_destroy(access);
unlock:
	mutex_unlock(&nv_vdev->lock);
	return ret;
}

static int nv_rs_vfio_bind_iommufd(struct vfio_device *core_vdev,
				   struct iommufd_ctx *ictx, u32 *out_device_id)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	int ret;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->retirement->action != NV_RS_VFIO_RETIRE_NONE)
		ret = -EBUSY;
	else
		ret = vfio_iommufd_physical_bind(core_vdev, ictx, out_device_id);
	mutex_unlock(&nv_vdev->lock);
	return ret;
}

static void nv_rs_vfio_detach_ioas(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	mutex_lock(&nv_vdev->lock);
	nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_DETACH_IOAS);
	mutex_unlock(&nv_vdev->lock);
}

static void nv_rs_vfio_unbind_iommufd(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	mutex_lock(&nv_vdev->lock);
	nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_UNBIND_IOMMUFD);
	mutex_unlock(&nv_vdev->lock);
}

#endif

/* An owner that still holds its nvidia_rs record unregisters it (the record is IDLE). */
static void nv_rs_vfio_unregister_retirement(struct nv_rs_vfio_retirement *owner)
{
	if (owner->mediator && nv_rs_vgpu_unregister_vf(owner->mediator))
		pci_err(owner->vf->core_vdev.pdev, "nvidia_rs_vfio_pci: VF record still busy at unbind\n");
	mutex_lock(&nv_rs_vfio_retirement_lock);
	list_del_init(&owner->entry);
	mutex_unlock(&nv_rs_vfio_retirement_lock);
}

/* The VF's nvidia_rs record lives from here until removal unregisters it or hands it
 * over, so every teardown step, a binding-only one included, has an owner. */
static int nv_rs_vfio_register_retirement(struct nv_rs_vfio_vdev *nv_vdev, u32 pf_gpu_id, u32 gfid)
{
	struct nv_rs_vfio_retirement *entry, *owner;
	struct nv_rs_vgpu *record;

	owner = kzalloc(sizeof(*owner), GFP_KERNEL);
	if (!owner)
		return -ENOMEM;
	owner->vf = nv_vdev;
	owner->pf_gpu_id = pf_gpu_id;
	owner->gfid = gfid;
	INIT_DELAYED_WORK(&owner->work, nv_rs_vfio_retire_work);

	mutex_lock(&nv_rs_vfio_retirement_lock);
	list_for_each_entry(entry, &nv_rs_vfio_retirements, entry) {
		if (entry->pf_gpu_id == pf_gpu_id && entry->gfid == gfid) {
			mutex_unlock(&nv_rs_vfio_retirement_lock);
			kfree(owner);
			return -EBUSY;
		}
	}
	record = nv_rs_vgpu_register_vf(pf_gpu_id, gfid);
	if (IS_ERR(record)) {
		mutex_unlock(&nv_rs_vfio_retirement_lock);
		kfree(owner);
		return PTR_ERR(record);
	}
	owner->mediator = record;
	list_add(&owner->entry, &nv_rs_vfio_retirements);
	mutex_unlock(&nv_rs_vfio_retirement_lock);
	nv_vdev->retirement = owner;
	return 0;
}

static struct iommufd_device *nv_rs_vfio_binding(struct nv_rs_vfio_retirement *owner)
{
#if IS_ENABLED(CONFIG_IOMMUFD)
	return owner->binding;
#else
	return NULL;
#endif
}

static int nv_rs_vfio_retire_pf_locked(struct nv_rs_vfio_retirement *owner)
{
	struct nv_rs_vfio_vdev *nv_vdev = owner->vf;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (!owner->mediator)
		return 0;
	ret = nv_rs_vgpu_detach_vf(owner->mediator);
	if (ret)
		dev_warn_ratelimited(&nv_vdev->core_vdev.pdev->dev,
				     "VF mediator retirement is pending: %d\n", ret);
	return ret;
}

/* After PF retirement. Unbinding returns the VF to the DMA API domain, so Bus Master
 * must read back off first; otherwise the binding and the retirement stay for a retry.
 * The nvidia_rs VF is released last: until then a removal hands it over, whatever
 * step is left. */
static bool nv_rs_vfio_finish_retirement_locked(struct nv_rs_vfio_retirement *owner)
{
	struct nv_rs_vfio_vdev *nv_vdev = owner->vf;

	lockdep_assert_held(&nv_vdev->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	if (owner->binding) {
		if (nv_rs_vgpu_fence_vf_dma(nv_vdev->core_vdev.pdev))
			return false;
		iommufd_device_unbind(owner->binding);
		owner->binding = NULL;
	}
#endif
	if (nv_rs_vgpu_settle_vf(owner->mediator))
		return false;
	owner->action = NV_RS_VFIO_RETIRE_NONE;
	cancel_delayed_work(&owner->work);
	return true;
}

/* PF retirement is unconfirmed and the VF's Bus Master could not be confirmed off:
 * its detached binding keeps the VF in the IOMMU blocking domain for good, since
 * unbinding would return it to the DMA API domain. */
/* nvidia_rs took the VF over with its binding and unbinds it once it releases the VF. */
static void nv_rs_vfio_hand_over_binding_locked(struct nv_rs_vfio_retirement *owner)
{
	lockdep_assert_held(&owner->vf->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	owner->binding = NULL;
#endif
}

static void nv_rs_vfio_keep_blocking_binding_locked(struct nv_rs_vfio_retirement *owner)
{
	lockdep_assert_held(&owner->vf->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	if (owner->binding)
		pci_err(owner->vf->core_vdev.pdev,
			"nvidia_rs_vfio_pci: VF DMA is not fenced; keeping its IOMMU binding blocked\n");
	owner->binding = NULL;
#endif
}

/* The worker runs only while the variant is bound: removal cancels it and hands a
 * pending retirement to nvidia_rs, so the worker pins neither the module nor the VF.
 */
static void nv_rs_vfio_queue_retirement_locked(struct nv_rs_vfio_retirement *owner)
{
	lockdep_assert_held(&owner->vf->lock);
	schedule_delayed_work(&owner->work, msecs_to_jiffies(NV_RS_VFIO_RETIRE_RETRY_MS));
}

/* Physical detach and CPU-access destruction run under the VFIO callback locks.
 * The worker needs only nv_vdev->lock to finish PF retirement.
 */
static void nv_rs_vfio_take_backing_locked(struct nv_rs_vfio_retirement *owner)
{
#if IS_ENABLED(CONFIG_IOMMUFD)
	struct nv_rs_vfio_vdev *nv_vdev = owner->vf;
	struct vfio_device *core_vdev = &nv_vdev->core_vdev.vdev;

	lockdep_assert_held(&core_vdev->dev_set->lock);
	lockdep_assert_held(&nv_vdev->lock);
	if (core_vdev->iommufd_attached)
		vfio_iommufd_physical_detach_ioas(core_vdev);
	if (nv_vdev->guest_access) {
		iommufd_access_destroy(nv_vdev->guest_access);
		nv_vdev->guest_access = NULL;
	}
	if (owner->action == NV_RS_VFIO_UNBIND_IOMMUFD && core_vdev->iommufd_device) {
		owner->binding = core_vdev->iommufd_device;
		core_vdev->iommufd_device = NULL;
		ida_destroy(&core_vdev->pasids);
	}
#endif
}

static int nv_rs_vfio_request_retirement_locked(struct nv_rs_vfio_vdev *nv_vdev,
						enum nv_rs_vfio_retire_action action)
{
	struct nv_rs_vfio_retirement *owner = nv_vdev->retirement;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (owner->action == NV_RS_VFIO_RETIRE_NONE)
		nv_vdev->vf = NULL;
	if (action > owner->action) {
		owner->action = action;
		if (action >= NV_RS_VFIO_DETACH_IOAS)
			nv_rs_vfio_take_backing_locked(owner);
	}
	ret = nv_rs_vfio_retire_pf_locked(owner);
	if (ret || !nv_rs_vfio_finish_retirement_locked(owner))
		nv_rs_vfio_queue_retirement_locked(owner);
	return ret;
}

static void nv_rs_vfio_retire_work(struct work_struct *work)
{
	struct nv_rs_vfio_retirement *owner =
		container_of(to_delayed_work(work), struct nv_rs_vfio_retirement, work);
	struct nv_rs_vfio_vdev *nv_vdev = owner->vf;

	/* Only a retirement still pending is retried: one that a close or unbind already
	 * finished leaves nothing to do, even after a reopen attached a new mediator. */
	mutex_lock(&nv_vdev->lock);
	if (owner->action != NV_RS_VFIO_RETIRE_NONE &&
	    (nv_rs_vfio_retire_pf_locked(owner) || !nv_rs_vfio_finish_retirement_locked(owner)))
		nv_rs_vfio_queue_retirement_locked(owner);
	mutex_unlock(&nv_vdev->lock);
}

static bool nv_rs_vfio_virtual_irq(struct nv_rs_vfio_vdev *nv_vdev, u32 index)
{
	return index == VFIO_PCI_MSI_IRQ_INDEX &&
	       pci_msi_vec_count(nv_vdev->core_vdev.pdev) <= 0;
}

static int nv_rs_vfio_handle_set_irqs(struct nv_rs_vfio_vdev *nv_vdev,
				      unsigned long arg)
{
	struct vfio_irq_set hdr;
	unsigned long minsz;
	size_t data_size = 0;
	struct eventfd_ctx **updates = nv_vdev->irq_update;
	unsigned long flags;
	bool clear_all = false;
	bool update_range = false;
	bool virtual_mode;
	u32 count = 0;
	u32 i;
	int ret;

	u32 max_vecs = 1;

	lockdep_assert_held(&nv_vdev->lock);
	minsz = offsetofend(struct vfio_irq_set, count);
	if (copy_from_user(&hdr, (void __user *)arg, minsz))
		return -EFAULT;

	if (hdr.index == VFIO_PCI_MSI_IRQ_INDEX)
		max_vecs = max(1, pci_msi_vec_count(nv_vdev->core_vdev.pdev));
	else if (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX)
		max_vecs = max(1, pci_msix_vec_count(nv_vdev->core_vdev.pdev));
	max_vecs = min(max_vecs, nv_vdev->irq_capacity);

	ret = vfio_set_irqs_validate_and_prepare(&hdr, max_vecs,
						 VFIO_PCI_NUM_IRQS,
						 &data_size);
	if (ret)
		return ret;

	virtual_mode = nv_rs_vfio_virtual_irq(nv_vdev, hdr.index);
	if (hdr.index <= VFIO_PCI_MSIX_IRQ_INDEX &&
	    (hdr.flags & VFIO_IRQ_SET_ACTION_TRIGGER)) {
		if (nv_vdev->irq_index >= 0 && nv_vdev->irq_index != hdr.index)
			return -EINVAL;
		if ((hdr.flags & VFIO_IRQ_SET_DATA_NONE) && hdr.count == 0) {
			if (nv_vdev->irq_index != hdr.index || hdr.start)
				return -EINVAL;
			clear_all = true;
		} else if ((hdr.flags & VFIO_IRQ_SET_DATA_EVENTFD) &&
			   hdr.count >= 1) {
			count = hdr.count;
			for (i = 0; i < count; i++) {
				s32 fd = -1;

				if (copy_from_user(&fd,
						   (s32 __user *)(arg + minsz) + i,
						   sizeof(fd))) {
					ret = -EFAULT;
					goto err_put_new;
				}
				if (fd < -1) {
					ret = -EINVAL;
					goto err_put_new;
				}
				if (fd >= 0) {
					updates[i] = eventfd_ctx_fdget(fd);
					if (IS_ERR(updates[i])) {
						ret = PTR_ERR(updates[i]);
						updates[i] = NULL;
						goto err_put_new;
					}
				}
			}
			update_range = true;
		}
	}

	if (virtual_mode) {
		if (!clear_all && !update_range) {
			ret = -ENOTTY;
			goto err_put_new;
		}
		ret = 0;
	} else {
		ret = vfio_pci_core_ioctl(&nv_vdev->core_vdev.vdev, VFIO_DEVICE_SET_IRQS, arg);
		if (ret)
			goto err_core;
	}

	if (clear_all) {
		nv_rs_vfio_clear_irq_triggers(nv_vdev);
	} else if (update_range) {
		nv_vdev->irq_index = hdr.index;
		spin_lock_irqsave(&nv_vdev->irq_lock, flags);
		for (i = 0; i < count; i++)
			swap(updates[i], nv_vdev->irq_triggers[hdr.start + i]);
		spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
		nv_rs_vfio_put_irq_contexts(updates, count);
	}

	return ret;

err_put_new:
	nv_rs_vfio_put_irq_contexts(updates, count);
	return ret;

err_core:
	nv_rs_vfio_put_irq_contexts(updates, count);
	if (update_range) {
		/* The core may have dropped the old hardware triggers before it failed, so the
		 * mediated ones for this range no longer match it: drop them too. */
		spin_lock_irqsave(&nv_vdev->irq_lock, flags);
		for (i = 0; i < count; i++)
			swap(updates[i], nv_vdev->irq_triggers[hdr.start + i]);
		spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
		nv_rs_vfio_put_irq_contexts(updates, count);
	}
	return ret;
}

static long nv_rs_vfio_device_info(struct vfio_device *core_vdev, unsigned long arg)
{
	struct vfio_device_info __user *info = (void __user *)arg;
	u32 flags;
	long ret = vfio_pci_core_ioctl(core_vdev, VFIO_DEVICE_GET_INFO, arg);

	if (ret)
		return ret;
	if (get_user(flags, &info->flags))
		return -EFAULT;
	return put_user(flags | VFIO_DEVICE_FLAGS_RESET, &info->flags);
}

static bool nv_rs_vfio_capped_bar1_info(struct nv_rs_vfio_vdev *nv_vdev,
					struct vfio_region_info *info)
{
	u64 limit = nv_vdev->bar1_limit;

	if (info->index != VFIO_PCI_BAR1_REGION_INDEX || !limit ||
	    limit >= pci_resource_len(nv_vdev->core_vdev.pdev, 1))
		return false;

	info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
	if (nv_vdev->core_vdev.bar_mmap_supported[1] && nv_vdev->core_vdev.msix_bar != 1)
		info->flags |= VFIO_REGION_INFO_FLAG_MMAP;
	info->cap_offset = 0;
	info->size = limit;
	info->offset = VFIO_PCI_INDEX_TO_OFFSET(VFIO_PCI_BAR1_REGION_INDEX);
	return true;
}

#ifdef NV_RS_VFIO_GET_REGION_INFO_CAPS
static int nv_rs_vfio_region_info_caps(struct vfio_device *core_vdev,
				       struct vfio_region_info *info,
				       struct vfio_info_cap *caps)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	if (nv_rs_vfio_capped_bar1_info(nv_vdev, info))
		return 0;
	return vfio_pci_ioctl_get_region_info(core_vdev, info, caps);
}
#else
static long nv_rs_vfio_region_info(struct nv_rs_vfio_vdev *nv_vdev, unsigned long arg)
{
	struct vfio_region_info info;
	const size_t minsz = offsetofend(struct vfio_region_info, offset);

	if (copy_from_user(&info, (void __user *)arg, minsz))
		return -EFAULT;
	if (info.argsz < minsz)
		return -EINVAL;
	if (!nv_rs_vfio_capped_bar1_info(nv_vdev, &info))
		return vfio_pci_core_ioctl(&nv_vdev->core_vdev.vdev, VFIO_DEVICE_GET_REGION_INFO, arg);
	return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
}
#endif

static long nv_rs_vfio_ioctl(struct vfio_device *core_vdev, unsigned int cmd,
			     unsigned long arg)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	long ret;

	if (cmd == VFIO_DEVICE_RESET)
		return nv_rs_vfio_reattach_mediator(nv_vdev);

	if (cmd == VFIO_DEVICE_GET_INFO)
		return nv_rs_vfio_device_info(core_vdev, arg);

#ifndef NV_RS_VFIO_GET_REGION_INFO_CAPS
	if (cmd == VFIO_DEVICE_GET_REGION_INFO)
		return nv_rs_vfio_region_info(nv_vdev, arg);
#endif

	if (cmd == VFIO_DEVICE_SET_IRQS) {
		mutex_lock(&nv_vdev->lock);
		ret = nv_rs_vfio_handle_set_irqs(nv_vdev, arg);
		mutex_unlock(&nv_vdev->lock);
		return ret;
	}

	if (cmd == VFIO_DEVICE_IOEVENTFD)
		return -ENOTTY;

	if (cmd == VFIO_DEVICE_GET_IRQ_INFO) {
		struct vfio_irq_info info;
		unsigned long minsz = offsetofend(struct vfio_irq_info, count);
		long ret = vfio_pci_core_ioctl(core_vdev, cmd, arg);

		if (ret == 0 && copy_from_user(&info, (void __user *)arg, minsz) == 0) {
			if (!info.count && nv_rs_vfio_virtual_irq(nv_vdev, info.index)) {
				info.count = 1;
				info.flags = VFIO_IRQ_INFO_EVENTFD |
					     VFIO_IRQ_INFO_NORESIZE;
				if (copy_to_user((void __user *)arg, &info, minsz))
					return -EFAULT;
			}
		}
		return ret;
	}

	return vfio_pci_core_ioctl(core_vdev, cmd, arg);
}

static u32 nv_rs_vfio_bar0_width(loff_t off, size_t remaining)
{
	if (remaining >= 4 && !(off & 3))
		return 4;
	if (remaining >= 2 && !(off & 1))
		return 2;
	return 1;
}

static ssize_t nv_rs_vfio_bar0_read(struct nv_rs_vfio_vdev *nv_vdev,
				    char __user *buf, size_t count,
				    loff_t *ppos)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;
	resource_size_t bar_len = pci_resource_len(pdev, 0);
	loff_t off = *ppos & VFIO_PCI_OFFSET_MASK;
	size_t done = 0;

	if (!nv_vdev->vf)
		return -ENODEV;
	if (off < 0 || (u64)off >= (u64)bar_len)
		return -EINVAL;

	while (done < count && (u64)off < (u64)bar_len) {
		size_t rem = min_t(u64, count - done, bar_len - off);
		u32 width = nv_rs_vfio_bar0_width(off, rem);
		__le32 word;
		u64 val = 0;
		int rc;

		rc = nv_rs_vgpu_bar0_read(nv_vdev->vf, (u64)off, width,
					  &val);
		if (rc < 0)
			return done ? (ssize_t)done : rc;

		word = cpu_to_le32(val);
		if (copy_to_user(buf + done, &word, width))
			return done ? (ssize_t)done : -EFAULT;

		done += width;
		off += width;
		*ppos += width;
	}
	return (ssize_t)done;
}

static ssize_t nv_rs_vfio_bar0_write(struct nv_rs_vfio_vdev *nv_vdev,
				     const char __user *buf, size_t count,
				     loff_t *ppos)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;
	resource_size_t bar_len = pci_resource_len(pdev, 0);
	loff_t off = *ppos & VFIO_PCI_OFFSET_MASK;
	size_t done = 0;

	if (!nv_vdev->vf)
		return -ENODEV;
	if (off < 0 || (u64)off >= (u64)bar_len)
		return -EINVAL;

	while (done < count && (u64)off < (u64)bar_len) {
		size_t rem = min_t(u64, count - done, bar_len - off);
		u32 width = nv_rs_vfio_bar0_width(off, rem);
		__le32 word = 0;
		int rc;

		if (copy_from_user(&word, buf + done, width))
			return done ? (ssize_t)done : -EFAULT;

		rc = nv_rs_vgpu_bar0_write(nv_vdev->vf, (u64)off, width, le32_to_cpu(word));
		if (rc < 0)
			return done ? (ssize_t)done : rc;

		done += width;
		off += width;
		*ppos += width;
	}
	return (ssize_t)done;
}

static size_t nv_rs_vfio_region_count(const struct nv_rs_vfio_vdev *nv_vdev, u64 pos, size_t count)
{
	u64 offset = pos & VFIO_PCI_OFFSET_MASK;
	u64 limit = nv_vdev->bar1_limit;

	if (limit && VFIO_PCI_OFFSET_TO_INDEX(pos) == VFIO_PCI_BAR1_REGION_INDEX)
		return min_t(u64, count, limit - min(offset, limit));
	return count;
}

static ssize_t nv_rs_vfio_read(struct vfio_device *core_vdev, char __user *buf,
			       size_t count, loff_t *ppos)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	ssize_t ret;

	if (VFIO_PCI_OFFSET_TO_INDEX(*ppos) == VFIO_PCI_BAR0_REGION_INDEX) {
		mutex_lock(&nv_vdev->lock);
		ret = nv_rs_vfio_bar0_read(nv_vdev, buf, count, ppos);
		mutex_unlock(&nv_vdev->lock);
		return ret;
	}

	count = nv_rs_vfio_region_count(nv_vdev, *ppos, count);
	return count ? vfio_pci_core_read(core_vdev, buf, count, ppos) : 0;
}

static ssize_t nv_rs_vfio_write(struct vfio_device *core_vdev,
				const char __user *buf, size_t count,
				loff_t *ppos)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	ssize_t ret;

	if (VFIO_PCI_OFFSET_TO_INDEX(*ppos) == VFIO_PCI_BAR0_REGION_INDEX) {
		mutex_lock(&nv_vdev->lock);
		ret = nv_rs_vfio_bar0_write(nv_vdev, buf, count, ppos);
		mutex_unlock(&nv_vdev->lock);
		return ret;
	}

	count = nv_rs_vfio_region_count(nv_vdev, *ppos, count);
	return count ? vfio_pci_core_write(core_vdev, buf, count, ppos) : 0;
}

static int nv_rs_vfio_mmap(struct vfio_device *core_vdev,
			   struct vm_area_struct *vma)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	u64 pgoff_bytes = (u64)vma->vm_pgoff << PAGE_SHIFT;
	u64 index = VFIO_PCI_OFFSET_TO_INDEX(pgoff_bytes);
	size_t len = vma->vm_end - vma->vm_start;

	if (index == VFIO_PCI_BAR0_REGION_INDEX || nv_rs_vfio_region_count(nv_vdev, pgoff_bytes, len) < len)
		return -EINVAL;

	return vfio_pci_core_mmap(core_vdev, vma);
}

static const struct vfio_device_ops nv_rs_vfio_ops = {
	.name = "nvidia-rs-vfio-pci",
	.init = nv_rs_vfio_init_dev,
	.release = nv_rs_vfio_release_dev,
	.open_device = nv_rs_vfio_open_device,
	.close_device = nv_rs_vfio_close_device,
	.read = nv_rs_vfio_read,
	.write = nv_rs_vfio_write,
	.ioctl = nv_rs_vfio_ioctl,
#ifdef NV_RS_VFIO_GET_REGION_INFO_CAPS
	.get_region_info_caps = nv_rs_vfio_region_info_caps,
#endif
	.mmap = nv_rs_vfio_mmap,
	.request = vfio_pci_core_request,
	.match = vfio_pci_core_match,
	.match_token_uuid = vfio_pci_core_match_token_uuid,
#if IS_ENABLED(CONFIG_IOMMUFD)
	.bind_iommufd = nv_rs_vfio_bind_iommufd,
	.unbind_iommufd = nv_rs_vfio_unbind_iommufd,
	.attach_ioas = nv_rs_vfio_attach_ioas,
	.detach_ioas = nv_rs_vfio_detach_ioas,
#else
	.bind_iommufd = vfio_iommufd_physical_bind,
#endif
};

static int nv_rs_vfio_count_group_device(struct device *dev, void *count)
{
	(*(unsigned int *)count)++;
	return 0;
}

/* IOMMUFD and Type1 attach and detach a whole IOMMU group, so detaching a VF that
 * shares its group neither blocks its DMA nor keeps it blocked. */
static int nv_rs_vfio_require_own_group(struct pci_dev *pdev)
{
	struct iommu_group *group = iommu_group_get(&pdev->dev);
	unsigned int devices = 0;

	if (!group)
		return -ENODEV;
	iommu_group_for_each_dev(group, &devices, nv_rs_vfio_count_group_device);
	if (devices != 1)
		pci_err(pdev, "nvidia_rs_vfio_pci: VF shares IOMMU group %d with %u other device(s); a mediated VF needs a group of its own (ACS isolation)\n",
			iommu_group_id(group), devices - 1);
	iommu_group_put(group);
	return devices == 1 ? 0 : -EBUSY;
}

static int nv_rs_vfio_pci_probe(struct pci_dev *pdev,
				const struct pci_device_id *id)
{
	struct nv_rs_vfio_vdev *nv_vdev;
	struct pci_dev *pf;
	u32 pf_gpu_id;
	int vf_id;
	int ret;

	(void)id;
	/* Never bind a Physical Function; SR-IOV Virtual Functions only. */
	if (!pdev->is_virtfn)
		return -ENODEV;

	vf_id = pci_iov_vf_id(pdev);
	if (vf_id < 0)
		return vf_id;
	ret = nv_rs_vfio_require_own_group(pdev);
	if (ret)
		return ret;
	pf = pci_physfn(pdev);
	pf_gpu_id = (((u32)pci_domain_nr(pf->bus) & 0xffffU) << 16) |
		    ((u32)pf->bus->number << 8) | (u32)PCI_SLOT(pf->devfn);

	nv_vdev = vfio_alloc_device(nv_rs_vfio_vdev, core_vdev.vdev, &pdev->dev,
				    &nv_rs_vfio_ops);
	if (IS_ERR(nv_vdev))
		return PTR_ERR(nv_vdev);

	nv_vdev->irq_capacity = max3(1, pci_msi_vec_count(pdev), pci_msix_vec_count(pdev));
	nv_vdev->irq_triggers = kcalloc(2 * nv_vdev->irq_capacity, sizeof(*nv_vdev->irq_triggers), GFP_KERNEL);
	if (!nv_vdev->irq_triggers) {
		ret = -ENOMEM;
		goto put_device;
	}
	nv_vdev->irq_update = nv_vdev->irq_triggers + nv_vdev->irq_capacity;

	ret = nv_rs_vfio_register_retirement(nv_vdev, pf_gpu_id, (u32)vf_id + 1);
	if (ret)
		goto put_device;

	pci_set_drvdata(pdev, nv_vdev);
	nv_rs_vfio_disable_hw_reset(nv_vdev);

	ret = vfio_pci_core_register_device(&nv_vdev->core_vdev);
	if (ret) {
		nv_rs_vfio_restore_hw_reset(nv_vdev);
		pci_set_drvdata(pdev, NULL);
		nv_rs_vfio_unregister_retirement(nv_vdev->retirement);
		goto put_device;
	}

	dev_info(&pdev->dev,
		 "nvidia_rs_vfio_pci: bound SR-IOV VF (boot42=0x%08x)\n",
		 vgpu_boot42);
	return 0;

put_device:
	vfio_put_device(&nv_vdev->core_vdev.vdev);
	return ret;
}

static void nv_rs_vfio_pci_remove(struct pci_dev *pdev)
{
	struct nv_rs_vfio_vdev *nv_vdev = pci_get_drvdata(pdev);
	struct nv_rs_vfio_retirement *owner;
	struct vfio_device *core_vdev;
	int ret = 0;

	if (!nv_vdev)
		return;
	vfio_pci_core_unregister_device(&nv_vdev->core_vdev);
	pci_set_drvdata(pdev, NULL);
	core_vdev = &nv_vdev->core_vdev.vdev;
	owner = nv_vdev->retirement;
	mutex_lock(&core_vdev->dev_set->lock);
	mutex_lock(&nv_vdev->lock);
	nv_rs_vfio_request_retirement_locked(nv_vdev, NV_RS_VFIO_UNBIND_IOMMUFD);
	mutex_unlock(&nv_vdev->lock);
	mutex_unlock(&core_vdev->dev_set->lock);

	cancel_delayed_work_sync(&owner->work);
	mutex_lock(&nv_vdev->lock);
	if (owner->action != NV_RS_VFIO_RETIRE_NONE) {
		/* nvidia_rs keeps resets suppressed and the VF bound to nothing until the record's
		 * last teardown step, a binding-only fence included, is done. */
		ret = nv_rs_vgpu_handoff_vf(owner->mediator, pdev, nv_vdev->reset_methods,
					    nv_vdev->no_flr_reset, nv_rs_vfio_binding(owner));
		if (!ret) {
			nv_rs_vfio_hand_over_binding_locked(owner);
			owner->mediator = NULL;
		} else {
			pci_err(pdev, "nvidia_rs_vfio_pci: VF retirement handoff failed (%d); resets stay suppressed\n",
				ret);
			if (!nv_rs_vfio_finish_retirement_locked(owner))
				nv_rs_vfio_keep_blocking_binding_locked(owner);
		}
	} else {
		nv_rs_vfio_restore_hw_reset(nv_vdev);
	}
	mutex_unlock(&nv_vdev->lock);
	nv_rs_vfio_unregister_retirement(owner);
	vfio_put_device(core_vdev);
}

#ifdef VFIO_PCI_CORE_DEFINE_CALLBACKS
VFIO_PCI_CORE_DEFINE_CALLBACKS(nv_rs_vfio, struct nv_rs_vfio_vdev, core_vdev)

static const struct pci_error_handlers nv_rs_vfio_err_handlers = {
	.error_detected = nv_rs_vfio_aer_err_detected,
};
#endif

static const struct pci_device_id nv_rs_vfio_pci_table[] = {
	{ PCI_DRIVER_OVERRIDE_DEVICE_VFIO(PCI_VENDOR_ID_NVIDIA, PCI_ANY_ID) },
	{ 0 }
};
MODULE_DEVICE_TABLE(pci, nv_rs_vfio_pci_table);

static struct pci_driver nv_rs_vfio_pci_driver = {
	.name = "nvidia_rs_vfio_pci",
	.id_table = nv_rs_vfio_pci_table,
	.probe = nv_rs_vfio_pci_probe,
	.remove = nv_rs_vfio_pci_remove,
	.driver_managed_dma = true,
	.dev_groups = nv_rs_vfio_groups,
#ifdef VFIO_PCI_CORE_DEFINE_CALLBACKS
	.err_handler = &nv_rs_vfio_err_handlers,
	.driver = { .pm = &nv_rs_vfio_pm_ops },
#else
	.err_handler = &vfio_pci_core_err_handlers,
#endif
};

module_pci_driver(nv_rs_vfio_pci_driver);

MODULE_LICENSE("GPL");
#if IS_ENABLED(CONFIG_IOMMUFD)
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("IOMMUFD");
#else
MODULE_IMPORT_NS(IOMMUFD);
#endif
#endif
MODULE_AUTHOR("nvidia-driver-rs reconstruction project");
MODULE_DESCRIPTION("VFIO-PCI vGPU-GSP variant mediator for NVIDIA SR-IOV VFs");
