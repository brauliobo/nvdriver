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
#include "nv_rs_vfio_irqs.h"
#include "nv_rs_vfio_retirement.h"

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
	bool irq_single_vector;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	bool no_flr_reset;
};

static ssize_t vgpu_profile_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct nv_rs_vfio_vdev *nv_vdev = dev_get_drvdata(dev);
	struct nv_rs_vfio_profile_mb profile;

	if (!nv_vdev)
		return -ENODEV;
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

	if (!nv_vdev)
		return -ENODEV;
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

	if (!nv_vdev)
		return -ENODEV;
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
static const struct attribute_group nv_rs_vfio_group = {
	.attrs = nv_rs_vfio_attrs,
};
static const struct attribute_group *nv_rs_vfio_groups[] __maybe_unused = {
	&nv_rs_vfio_group,
	NULL,
};
