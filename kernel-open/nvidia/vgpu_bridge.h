/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_VGPU_BRIDGE_H
#define NV_RS_VGPU_BRIDGE_H

#include <linux/types.h>

struct pci_dev;
struct iommufd_device;

struct nv_rs_vgpu_host_callbacks {
	int (*read_guest_dma)(void *opaque, u64 gpa, void *dst, size_t len);
	int (*write_guest_dma)(void *opaque, u64 gpa, const void *src, size_t len);
	int (*prepare_setup_response)(void *opaque, u64 gpa, size_t len, void **page);
	void (*finish_setup_response)(void *opaque, u64 gpa, void *page, const void *src, size_t len);
	int (*read_guest_fbmem)(void *opaque, u64 bar2_off, void *dst, size_t len);
	int (*write_guest_fbmem)(void *opaque, u64 bar2_off, const void *src, size_t len);
	int (*hw_bar0_read32)(void *opaque, u64 offset, u32 *val_out);
	int (*hw_bar0_write32)(void *opaque, u64 offset, u32 val);
	void (*inject_irq)(void *opaque, u32 vector);
};

int nv_rs_vgpu_register_vf(u32 pf_gpu_id, u32 gfid);
int nv_rs_vgpu_unregister_vf(int vf_handle);
int nv_rs_vgpu_attach_vf(int vf_handle, u64 vram_bytes, u64 bar1_size_bytes, u32 boot42_override,
			 const struct nv_rs_vgpu_host_callbacks *cbs, void *opaque, bool *retire);
int nv_rs_vgpu_detach_vf(int vf_handle);
int nv_rs_vgpu_settle_vf(int vf_handle);
int nv_rs_vgpu_handoff_vf(int vf_handle, struct pci_dev *vf, const u8 *reset_methods, bool no_flr_reset,
			  struct iommufd_device *binding);
int nv_rs_vgpu_fence_vf_dma(struct pci_dev *vf);
int nv_rs_vgpu_bridge_init(void);
void nv_rs_vgpu_bridge_exit(void);
int nv_rs_vgpu_check_ioas_replacement(int vf_handle);
int nv_rs_vgpu_bar0_read(int vf_handle, u64 offset, u32 size, u64 *val_out);
int nv_rs_vgpu_bar0_write(int vf_handle, u64 offset, u32 size, u64 val);
int nv_rs_vgpu_handle_doorbell(int vf_handle, u32 token);
int nv_rs_vgpu_inject_irq(int vf_handle, u32 vector);
int nv_rs_vgpu_bar1_info(int vf_handle, u64 *offset_out, u64 *size_out);

#endif /* NV_RS_VGPU_BRIDGE_H */
