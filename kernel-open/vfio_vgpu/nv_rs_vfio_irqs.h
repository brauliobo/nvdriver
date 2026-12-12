/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef NV_RS_VFIO_IRQS_H
#define NV_RS_VFIO_IRQS_H

/* A SET_IRQS request for an interrupt index, as vfio_pci_set_irqs_ioctl() and vfio_pci_set_msi_trigger() read it. */
enum nv_rs_vfio_irq_op {
	NV_RS_VFIO_IRQ_UNSUPPORTED, /* not exactly ACTION_TRIGGER: -ENOTTY before anything changes */
	NV_RS_VFIO_IRQ_DISABLE,     /* DATA_NONE with no vectors */
	NV_RS_VFIO_IRQ_EVENTFDS,    /* DATA_EVENTFD: register or unset each vector's eventfd */
	NV_RS_VFIO_IRQ_LOOPBACK,    /* DATA_NONE or DATA_BOOL over vectors: signal their registered eventfds */
};

static inline enum nv_rs_vfio_irq_op nv_rs_vfio_irq_op(u32 flags, u32 count)
{
	if ((flags & VFIO_IRQ_SET_ACTION_TYPE_MASK) != VFIO_IRQ_SET_ACTION_TRIGGER)
		return NV_RS_VFIO_IRQ_UNSUPPORTED;
	if (flags & VFIO_IRQ_SET_DATA_EVENTFD)
		return NV_RS_VFIO_IRQ_EVENTFDS;
	if ((flags & VFIO_IRQ_SET_DATA_NONE) && !count)
		return NV_RS_VFIO_IRQ_DISABLE;
	return NV_RS_VFIO_IRQ_LOOPBACK;
}

#endif
