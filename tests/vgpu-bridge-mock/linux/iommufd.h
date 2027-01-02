#ifndef NV_RS_HAVE_IOMMUFD_DEVICE_UNBIND
#error "linux/iommufd.h is included only where the compat probe found it"
#endif
#include "types.h"
#ifndef VGPU_BRIDGE_MOCK_IOMMUFD_H
#define VGPU_BRIDGE_MOCK_IOMMUFD_H
struct iommufd_device { int unbinds; };
void iommufd_device_unbind(struct iommufd_device *idev);
#endif
