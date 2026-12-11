/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef NV_RS_VFIO_IRQS_H
#define NV_RS_VFIO_IRQS_H

/*
 * vfio-pci-core's SET_IRQS copies the header and the eventfd array from userspace before it
 * changes any interrupt, and nothing after those copies returns -EFAULT, so -EFAULT is the one
 * failure that leaves the hardware triggers as they were. Any other failure may follow a partial
 * update of the range: vfio_msi_set_block() unsets the vectors it had already set.
 */
static inline bool nv_rs_vfio_core_irqs_unchanged(int ret)
{
	return ret == -EFAULT;
}

#endif
