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
#include <linux/iommufd.h>
#include <linux/list.h>
#include <linux/log2.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/spinlock.h>
#include <linux/types.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/vfio.h>
#include <linux/vfio_pci_core.h>
#include <linux/workqueue.h>

#include "nv_rs_vgpu_bridge.h"

#define NV_RS_VFIO_DEFAULT_BOOT42 0x196000a1U /* AD106 A1 */
#define NV_RS_VFIO_MAX_IRQ_VECTORS 16U

static unsigned int vgpu_boot42 = NV_RS_VFIO_DEFAULT_BOOT42;
module_param(vgpu_boot42, uint, 0644);
MODULE_PARM_DESC(vgpu_boot42,
		 "Emulated NV_PMC_BOOT_42 exposed on VF BAR0 (default 0x196000a1 AD106)");

static unsigned int vgpu_vram_mb;
module_param(vgpu_vram_mb, uint, 0644);
MODULE_PARM_DESC(vgpu_vram_mb, "Guest VRAM size in MiB (0 = auto from VF BAR1)");

enum nv_rs_vgpu_profile_field {
	VGPU_VRAM_MB,
	VGPU_BAR1_MB,
	VGPU_PLUGIN_HEAP_MB,
	VGPU_PROFILE_FIELDS,
};

#if IS_ENABLED(CONFIG_IOMMUFD)
enum nv_rs_vfio_backing_release {
	NV_RS_VFIO_BACKING_LIVE,
	NV_RS_VFIO_DETACH_IOAS,
	NV_RS_VFIO_UNBIND_IOMMUFD,
};

static void nv_rs_vfio_retire_backing_work(struct work_struct *work);
#endif

struct nv_rs_vfio_vdev {
	struct vfio_pci_core_device core_vdev;
	struct mutex lock;
	spinlock_t irq_lock;
	struct eventfd_ctx *irq_triggers[NV_RS_VFIO_MAX_IRQ_VECTORS];
	struct iommufd_access *guest_access;
#if IS_ENABLED(CONFIG_IOMMUFD)
	struct list_head retained_entry;
	struct work_struct retire_backing_work;
	enum nv_rs_vfio_backing_release pending_backing_release;
#endif
	void __iomem *bar0_io;
	resource_size_t bar0_len;
	void __iomem *bar3_io;
	resource_size_t bar3_len;
	struct nv_rs_vgpu *vf;
	struct nv_rs_vgpu_profile active;
	u64 bar1_limit;
	unsigned int profile_mb[VGPU_PROFILE_FIELDS];
	int irq_index;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	bool no_flr_reset;
};

struct nv_rs_vgpu_profile_attr {
	struct device_attribute dev_attr;
	enum nv_rs_vgpu_profile_field field;
};

static ssize_t nv_rs_vgpu_profile_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct nv_rs_vgpu_profile_attr *setting = container_of(attr, struct nv_rs_vgpu_profile_attr, dev_attr);
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	unsigned int mb;

	mutex_lock(&nv_vdev->lock);
	mb = nv_vdev->profile_mb[setting->field];
	mutex_unlock(&nv_vdev->lock);
	return sysfs_emit(buf, "%u\n", mb);
}

static ssize_t nv_rs_vgpu_profile_store(struct device *dev, struct device_attribute *attr,
				       const char *buf, size_t count)
{
	struct nv_rs_vgpu_profile_attr *setting = container_of(attr, struct nv_rs_vgpu_profile_attr, dev_attr);
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	unsigned int mb;
	int ret;

	ret = kstrtouint(buf, 10, &mb);
	if (ret)
		return ret;
	if (setting->field == VGPU_BAR1_MB && mb &&
	    (!is_power_of_2(mb) || ((u64)mb << 20) > pci_resource_len(to_pci_dev(dev), 1)))
		return -EINVAL;
	if (setting->field == VGPU_PLUGIN_HEAP_MB && mb && mb < 64)
		return -EINVAL;

	mutex_lock(&nv_vdev->lock);
	if (nv_vdev->active.vram_bytes)
		ret = -EBUSY;
	else
		nv_vdev->profile_mb[setting->field] = mb;
	mutex_unlock(&nv_vdev->lock);
	return ret ? (ssize_t)ret : (ssize_t)count;
}

#define NV_RS_PROFILE_ATTR(name, value) \
	static struct nv_rs_vgpu_profile_attr nv_rs_profile_##name = { \
		.dev_attr = __ATTR(name, 0644, nv_rs_vgpu_profile_show, nv_rs_vgpu_profile_store), \
		.field = value, \
	}
NV_RS_PROFILE_ATTR(vgpu_vram_mb, VGPU_VRAM_MB);
NV_RS_PROFILE_ATTR(vgpu_bar1_mb, VGPU_BAR1_MB);
NV_RS_PROFILE_ATTR(vgpu_plugin_heap_mb, VGPU_PLUGIN_HEAP_MB);

static struct attribute *nv_rs_vfio_attrs[] = {
	&nv_rs_profile_vgpu_vram_mb.dev_attr.attr,
	&nv_rs_profile_vgpu_bar1_mb.dev_attr.attr,
	&nv_rs_profile_vgpu_plugin_heap_mb.dev_attr.attr,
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

static int nv_rs_vfio_fbmem_read(void *opaque, u64 bar2_off, void *dst,
				 size_t len)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !dst)
		return -EINVAL;
	if (!nv_vdev->bar3_io || bar2_off + len < bar2_off ||
	    bar2_off + len > (u64)nv_vdev->bar3_len)
		return -EFAULT;
	memcpy_fromio(dst, nv_vdev->bar3_io + bar2_off, len);
	return 0;
}

static int nv_rs_vfio_fbmem_write(void *opaque, u64 bar2_off, const void *src,
				  size_t len)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !src)
		return -EINVAL;
	if (!nv_vdev->bar3_io || bar2_off + len < bar2_off ||
	    bar2_off + len > (u64)nv_vdev->bar3_len)
		return -EFAULT;
	memcpy_toio(nv_vdev->bar3_io + bar2_off, src, len);
	return 0;
}

static int nv_rs_vfio_hw_bar0_read32(void *opaque, u64 offset, u32 *val_out)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev || !val_out)
		return -EINVAL;
	if (!nv_vdev->bar0_io || offset + 4 > (u64)nv_vdev->bar0_len)
		return -ENODEV;
	*val_out = ioread32(nv_vdev->bar0_io + offset);
	return 0;
}

static int nv_rs_vfio_hw_bar0_write32(void *opaque, u64 offset, u32 val)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;

	if (!nv_vdev)
		return -EINVAL;
	if (!nv_vdev->bar0_io || offset + 4 > (u64)nv_vdev->bar0_len)
		return -ENODEV;
	iowrite32(val, nv_vdev->bar0_io + offset);
	return 0;
}

static void nv_rs_vfio_inject_irq(void *opaque, u32 vector)
{
	struct nv_rs_vfio_vdev *nv_vdev = opaque;
	struct eventfd_ctx *ctx = NULL;
	unsigned long flags;

	if (!nv_vdev)
		return;
	spin_lock_irqsave(&nv_vdev->irq_lock, flags);
	if (vector < NV_RS_VFIO_MAX_IRQ_VECTORS)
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
	.read_guest_fbmem = nv_rs_vfio_fbmem_read,
	.write_guest_fbmem = nv_rs_vfio_fbmem_write,
	.hw_bar0_read32 = nv_rs_vfio_hw_bar0_read32,
	.hw_bar0_write32 = nv_rs_vfio_hw_bar0_write32,
	.inject_irq = nv_rs_vfio_inject_irq,
};

static void nv_rs_vfio_clear_irq_triggers(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct eventfd_ctx *old[NV_RS_VFIO_MAX_IRQ_VECTORS];
	unsigned long flags;
	u32 i;

	spin_lock_irqsave(&nv_vdev->irq_lock, flags);
	for (i = 0; i < NV_RS_VFIO_MAX_IRQ_VECTORS; i++) {
		old[i] = nv_vdev->irq_triggers[i];
		nv_vdev->irq_triggers[i] = NULL;
	}
	spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
	nv_vdev->irq_index = -1;

	for (i = 0; i < NV_RS_VFIO_MAX_IRQ_VECTORS; i++) {
		if (old[i])
			eventfd_ctx_put(old[i]);
	}
}

static int nv_rs_vfio_init_dev(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	u32 i;

	mutex_init(&nv_vdev->lock);
	spin_lock_init(&nv_vdev->irq_lock);
	nv_vdev->irq_index = -1;
#if IS_ENABLED(CONFIG_IOMMUFD)
	INIT_WORK(&nv_vdev->retire_backing_work, nv_rs_vfio_retire_backing_work);
#endif
	for (i = 0; i < NV_RS_VFIO_MAX_IRQ_VECTORS; i++)
		nv_vdev->irq_triggers[i] = NULL;

	return vfio_pci_core_init_dev(core_vdev);
}

static void nv_rs_vfio_release_dev(struct vfio_device *core_vdev)
{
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

static int nv_rs_vfio_attach_mediator(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;
	struct pci_dev *pf = pci_physfn(pdev);
	struct nv_rs_vgpu *vf;
	u32 pf_gpu_id;
	int vf_id;

	lockdep_assert_held(&nv_vdev->lock);
	vf_id = pci_iov_vf_id(pdev);
	if (vf_id < 0)
		return vf_id;
	pf_gpu_id = (((u32)pci_domain_nr(pf->bus) & 0xffffU) << 16) |
		    ((u32)pf->bus->number << 8) | (u32)PCI_SLOT(pf->devfn);

	vf = nv_rs_vgpu_attach_vf(pf_gpu_id, (u32)vf_id + 1, &nv_vdev->active,
				   &nv_rs_vfio_host_cbs, nv_vdev);
	if (IS_ERR(vf))
		return PTR_ERR(vf);
	nv_vdev->vf = vf;
	return 0;
}

static int nv_rs_vfio_detach_mediator(struct nv_rs_vfio_vdev *nv_vdev, bool release)
{
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (!nv_vdev->vf)
		return 0;
	ret = release ? nv_rs_vgpu_release_vf(nv_vdev->vf) : nv_rs_vgpu_detach_vf(nv_vdev->vf);
	if (ret)
		dev_warn_ratelimited(&nv_vdev->core_vdev.pdev->dev,
				     "VF mediator retirement is pending: %d\n", ret);
	if (!ret || release)
		nv_vdev->vf = NULL;
	return ret;
}

static int nv_rs_vfio_reset_mediator(struct nv_rs_vfio_vdev *nv_vdev)
{
	int ret;

	mutex_lock(&nv_vdev->lock);
	ret = nv_rs_vfio_detach_mediator(nv_vdev, false);
	if (!ret)
		ret = nv_rs_vfio_attach_mediator(nv_vdev);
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

#if IS_ENABLED(CONFIG_IOMMUFD)
	lockdep_assert_held(&core_vdev->dev_set->lock);
	if (nv_vdev->pending_backing_release != NV_RS_VFIO_BACKING_LIVE)
		return -EBUSY;
#endif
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
			goto unmap;
		}
	}

	mutex_lock(&nv_vdev->lock);
	vram_mb = nv_vdev->profile_mb[VGPU_VRAM_MB] ?: READ_ONCE(vgpu_vram_mb);
	nv_vdev->bar1_limit = (u64)nv_vdev->profile_mb[VGPU_BAR1_MB] << 20;
	nv_vdev->active = (struct nv_rs_vgpu_profile) {
		.vram_bytes = vram_mb ? (u64)vram_mb << 20 : nv_rs_vfio_bar1_size(pdev),
		.bar1_bytes = nv_vdev->bar1_limit ?: nv_rs_vfio_bar1_size(pdev),
		.plugin_heap_bytes = (u64)nv_vdev->profile_mb[VGPU_PLUGIN_HEAP_MB] << 20,
		.boot42 = READ_ONCE(vgpu_boot42),
	};
	ret = nv_rs_vfio_attach_mediator(nv_vdev);
	if (ret)
		nv_vdev->active.vram_bytes = 0;
	mutex_unlock(&nv_vdev->lock);
	if (ret)
		goto unmap;

	vfio_pci_core_finish_enable(&nv_vdev->core_vdev);
	nv_vdev->core_vdev.bar_mmap_supported[VFIO_PCI_BAR0_REGION_INDEX] = false;
	return 0;

unmap:
	if (nv_vdev->bar3_io)
		iounmap(nv_vdev->bar3_io);
	nv_vdev->bar3_io = NULL;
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
	bool release = true;
	int ret;

	mutex_lock(&nv_vdev->lock);
#if IS_ENABLED(CONFIG_IOMMUFD)
	release = !core_vdev->iommufd_device;
#endif
	ret = nv_rs_vfio_detach_mediator(nv_vdev, release);
	nv_vdev->active.vram_bytes = 0;
	mutex_unlock(&nv_vdev->lock);
	if (ret)
		dev_err(&nv_vdev->core_vdev.pdev->dev, "could not retire vGPU resources: %d\n", ret);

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

	nv_rs_vfio_clear_irq_triggers(nv_vdev);
	vfio_pci_core_close_device(core_vdev);
}

#if IS_ENABLED(CONFIG_IOMMUFD)
static DEFINE_MUTEX(nv_rs_vfio_retained_lock);
static LIST_HEAD(nv_rs_vfio_retained);

static int nv_rs_vfio_complete_backing_release_locked(struct nv_rs_vfio_vdev *nv_vdev);

static void nv_rs_vfio_access_unmap(void *data, unsigned long iova, unsigned long length)
{
}

static const struct iommufd_access_ops nv_rs_vfio_access_ops = {
	.unmap = nv_rs_vfio_access_unmap,
};

static void nv_rs_vfio_destroy_access(struct nv_rs_vfio_vdev *nv_vdev)
{
	if (nv_vdev->guest_access) {
		iommufd_access_destroy(nv_vdev->guest_access);
		nv_vdev->guest_access = NULL;
	}
}

static int nv_rs_vfio_attach_ioas(struct vfio_device *core_vdev, u32 *pt_id)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	struct iommufd_access *access;
	u32 access_id;
	bool restore_mediator;
	int ret;

	mutex_lock(&nv_vdev->lock);
	ret = nv_rs_vfio_complete_backing_release_locked(nv_vdev);
	if (ret)
		goto unlock;
	if (nv_vdev->guest_access) {
		ret = -EBUSY;
		goto unlock;
	}
	access = iommufd_access_create(vfio_iommufd_device_ictx(core_vdev),
				      &nv_rs_vfio_access_ops, nv_vdev, &access_id);
	if (IS_ERR(access)) {
		ret = PTR_ERR(access);
		goto unlock;
	}
	ret = iommufd_access_attach(access, *pt_id);
	if (ret)
		goto destroy_access;
	restore_mediator = !nv_vdev->vf;
	if (restore_mediator) {
		ret = nv_rs_vfio_attach_mediator(nv_vdev);
		if (ret)
			goto destroy_access;
	}
	ret = vfio_iommufd_physical_attach_ioas(core_vdev, pt_id);
	if (ret) {
		if (restore_mediator)
			nv_rs_vfio_detach_mediator(nv_vdev, true);
		goto destroy_access;
	}
	nv_vdev->guest_access = access;
	goto unlock;

destroy_access:
	iommufd_access_destroy(access);
unlock:
	mutex_unlock(&nv_vdev->lock);
	return ret;
}

static int nv_rs_vfio_release_backing_locked(struct nv_rs_vfio_vdev *nv_vdev,
					     enum nv_rs_vfio_backing_release release)
{
	struct vfio_device *core_vdev = &nv_vdev->core_vdev.vdev;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	ret = nv_rs_vfio_detach_mediator(nv_vdev, false);
	if (ret)
		return ret;
	if (release == NV_RS_VFIO_UNBIND_IOMMUFD)
		vfio_iommufd_physical_unbind(core_vdev);
	else
		vfio_iommufd_physical_detach_ioas(core_vdev);
	nv_rs_vfio_destroy_access(nv_vdev);
	return 0;
}

static int nv_rs_vfio_complete_backing_release_locked(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct pci_dev *pdev = nv_vdev->core_vdev.pdev;
	enum nv_rs_vfio_backing_release release = nv_vdev->pending_backing_release;
	int ret;

	lockdep_assert_held(&nv_vdev->lock);
	if (release == NV_RS_VFIO_BACKING_LIVE)
		return 0;
	ret = nv_rs_vfio_release_backing_locked(nv_vdev, release);
	if (!ret) {
		nv_vdev->pending_backing_release = NV_RS_VFIO_BACKING_LIVE;
		pci_dev_put(pdev);
		module_put(THIS_MODULE);
	}
	return ret;
}

static void nv_rs_vfio_request_backing_release_locked(struct nv_rs_vfio_vdev *nv_vdev,
						     enum nv_rs_vfio_backing_release release)
{
	lockdep_assert_held(&nv_vdev->lock);
	if (nv_vdev->pending_backing_release == NV_RS_VFIO_BACKING_LIVE) {
		__module_get(THIS_MODULE);
		pci_dev_get(nv_vdev->core_vdev.pdev);
	}
	if (release > nv_vdev->pending_backing_release)
		nv_vdev->pending_backing_release = release;
	if (nv_rs_vfio_complete_backing_release_locked(nv_vdev))
		schedule_work(&nv_vdev->retire_backing_work);
}

static int nv_rs_vfio_bind_iommufd(struct vfio_device *core_vdev,
				   struct iommufd_ctx *ictx, u32 *out_device_id)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);
	int ret;

	mutex_lock(&nv_vdev->lock);
	ret = nv_rs_vfio_complete_backing_release_locked(nv_vdev);
	if (!ret)
		ret = vfio_iommufd_physical_bind(core_vdev, ictx, out_device_id);
	mutex_unlock(&nv_vdev->lock);
	return ret;
}

static void nv_rs_vfio_detach_ioas(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	mutex_lock(&nv_vdev->lock);
	nv_rs_vfio_request_backing_release_locked(nv_vdev, NV_RS_VFIO_DETACH_IOAS);
	mutex_unlock(&nv_vdev->lock);
}

static void nv_rs_vfio_unbind_iommufd(struct vfio_device *core_vdev)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(core_vdev, struct nv_rs_vfio_vdev, core_vdev.vdev);

	mutex_lock(&nv_vdev->lock);
	nv_rs_vfio_request_backing_release_locked(nv_vdev, NV_RS_VFIO_UNBIND_IOMMUFD);
	mutex_unlock(&nv_vdev->lock);
}

static int nv_rs_vfio_retry_backing_release(struct nv_rs_vfio_vdev *nv_vdev)
{
	struct vfio_device *core_vdev = &nv_vdev->core_vdev.vdev;
	int ret;

	mutex_lock(&core_vdev->dev_set->lock);
	mutex_lock(&nv_vdev->lock);
	ret = nv_rs_vfio_complete_backing_release_locked(nv_vdev);
	mutex_unlock(&nv_vdev->lock);
	mutex_unlock(&core_vdev->dev_set->lock);
	return ret;
}

static void nv_rs_vfio_retire_backing_work(struct work_struct *work)
{
	struct nv_rs_vfio_vdev *nv_vdev =
		container_of(work, struct nv_rs_vfio_vdev, retire_backing_work);

	nv_rs_vfio_retry_backing_release(nv_vdev);
}

static int nv_rs_vfio_recover_removed(struct pci_dev *pdev)
{
	struct nv_rs_vfio_vdev *nv_vdev;
	struct nv_rs_vfio_vdev *retained = NULL;
	int ret;

	device_lock_assert(&pdev->dev);
	mutex_lock(&nv_rs_vfio_retained_lock);
	list_for_each_entry(nv_vdev, &nv_rs_vfio_retained, retained_entry) {
		if (nv_vdev->core_vdev.pdev == pdev) {
			retained = nv_vdev;
			break;
		}
	}
	mutex_unlock(&nv_rs_vfio_retained_lock);
	if (!retained)
		return 0;

	ret = nv_rs_vfio_retry_backing_release(retained);
	if (ret)
		return ret;

	mutex_lock(&nv_rs_vfio_retained_lock);
	list_del(&retained->retained_entry);
	mutex_unlock(&nv_rs_vfio_retained_lock);
	nv_rs_vfio_restore_hw_reset(retained);
	vfio_put_device(&retained->core_vdev.vdev);
	return 0;
}
#endif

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
	struct eventfd_ctx *new_ctxs[NV_RS_VFIO_MAX_IRQ_VECTORS] = { NULL };
	struct eventfd_ctx *old_ctxs[NV_RS_VFIO_MAX_IRQ_VECTORS] = { NULL };
	unsigned long flags;
	bool clear_all = false;
	bool update_range = false;
	bool virtual_mode;
	u32 i;
	int ret;

	u32 max_vecs = 1;

	lockdep_assert_held(&nv_vdev->lock);
	minsz = offsetofend(struct vfio_irq_set, count);
	if (copy_from_user(&hdr, (void __user *)arg, minsz))
		return -EFAULT;

	if (hdr.index == VFIO_PCI_MSIX_IRQ_INDEX) {
		int cnt = pci_msix_vec_count(nv_vdev->core_vdev.pdev);
		if (cnt > 1)
			max_vecs = (u32)cnt;
	}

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
			if (hdr.start >= NV_RS_VFIO_MAX_IRQ_VECTORS ||
			    hdr.count > NV_RS_VFIO_MAX_IRQ_VECTORS - hdr.start)
				return -EINVAL;
			for (i = 0; i < hdr.count; i++) {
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
					new_ctxs[i] = eventfd_ctx_fdget(fd);
					if (IS_ERR(new_ctxs[i])) {
						ret = PTR_ERR(new_ctxs[i]);
						new_ctxs[i] = NULL;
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
			goto err_put_new;
	}

	if (clear_all) {
		nv_rs_vfio_clear_irq_triggers(nv_vdev);
	} else if (update_range) {
		nv_vdev->irq_index = hdr.index;
		spin_lock_irqsave(&nv_vdev->irq_lock, flags);
		for (i = 0; i < hdr.count; i++) {
			old_ctxs[i] = nv_vdev->irq_triggers[hdr.start + i];
			nv_vdev->irq_triggers[hdr.start + i] = new_ctxs[i];
		}
		spin_unlock_irqrestore(&nv_vdev->irq_lock, flags);
		for (i = 0; i < hdr.count; i++) {
			if (old_ctxs[i])
				eventfd_ctx_put(old_ctxs[i]);
		}
	}

	return ret;

err_put_new:
	for (i = 0; i < NV_RS_VFIO_MAX_IRQ_VECTORS; i++) {
		if (new_ctxs[i])
			eventfd_ctx_put(new_ctxs[i]);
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
		return nv_rs_vfio_reset_mediator(nv_vdev);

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

static int nv_rs_vfio_pci_probe(struct pci_dev *pdev,
				const struct pci_device_id *id)
{
	struct nv_rs_vfio_vdev *nv_vdev;
	int ret;

	(void)id;
	/* Never bind a Physical Function; SR-IOV Virtual Functions only. */
	if (!pdev->is_virtfn)
		return -ENODEV;

#if IS_ENABLED(CONFIG_IOMMUFD)
	ret = nv_rs_vfio_recover_removed(pdev);
	if (ret)
		return ret;
#endif

	nv_vdev = vfio_alloc_device(nv_rs_vfio_vdev, core_vdev.vdev, &pdev->dev,
				    &nv_rs_vfio_ops);
	if (IS_ERR(nv_vdev))
		return PTR_ERR(nv_vdev);

	pci_set_drvdata(pdev, nv_vdev);
	nv_rs_vfio_disable_hw_reset(nv_vdev);

	ret = vfio_pci_core_register_device(&nv_vdev->core_vdev);
	if (ret) {
		nv_rs_vfio_restore_hw_reset(nv_vdev);
		pci_set_drvdata(pdev, NULL);
		vfio_put_device(&nv_vdev->core_vdev.vdev);
		return ret;
	}

	dev_info(&pdev->dev,
		 "nvidia_rs_vfio_pci: bound SR-IOV VF (boot42=0x%08x)\n",
		 vgpu_boot42);
	return 0;
}

static void nv_rs_vfio_pci_remove(struct pci_dev *pdev)
{
	struct nv_rs_vfio_vdev *nv_vdev = pci_get_drvdata(pdev);

	if (!nv_vdev)
		return;
	vfio_pci_core_unregister_device(&nv_vdev->core_vdev);
	pci_set_drvdata(pdev, NULL);
#if IS_ENABLED(CONFIG_IOMMUFD)
	cancel_work_sync(&nv_vdev->retire_backing_work);
	if (nv_rs_vfio_retry_backing_release(nv_vdev)) {
		mutex_lock(&nv_rs_vfio_retained_lock);
		list_add(&nv_vdev->retained_entry, &nv_rs_vfio_retained);
		mutex_unlock(&nv_rs_vfio_retained_lock);
		return;
	}
#endif
	nv_rs_vfio_restore_hw_reset(nv_vdev);
	vfio_put_device(&nv_vdev->core_vdev.vdev);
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
