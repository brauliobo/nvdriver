//! Kernel FFI bridge foundation for the vGPU-GSP mediator (`kernel-open/nvidia/vgpu_bridge.c`).
//!
//! Defines the ABI-matching profile layout, per-VF lease session pointers, setup-response token,
//! bus-width fallback, and BAR0 access width/alignment validator used by the vGPU FFI layer.
#![cfg_attr(not(test), allow(dead_code))]

use core::ffi::c_void;
use nv_rs_core::gpu::sriov_vgpu::Gfid;
use nv_rs_core::le::idx::{put_u32 as wr_u32, put_u64 as wr_u64};
use nv_rs_core::vgpu_mediator::{VgpuSession, VgpuStaticProfile};

pub(crate) const EINVAL: i32 = -22;
pub(crate) const ENOMEM: i32 = -12;
pub(crate) const EBUSY: i32 = -16;
pub(crate) const ENODEV: i32 = -19;

/// Layout-compatible mirror of `struct nv_rs_vgpu_profile` in `kernel-open/nvidia/vgpu_bridge.h`.
#[repr(C)]
pub struct VgpuLeaseProfile {
    pub(crate) vram_bytes: u64,
    pub(crate) bar1_bytes: u64,
    pub(crate) plugin_heap_bytes: u64,
    pub(crate) boot42: u32,
}

pub(crate) struct VgpuLeaseSession {
    pub(crate) blobs_ready: bool,
    pub(crate) pf_gpu_id: u32,
    pub(crate) gfid: Gfid,
    pub(crate) cb_ctx: *mut c_void,
    pub(crate) session: *mut VgpuSession,
    pub(crate) static_data: *mut u8,
    pub(crate) gr_static: *mut u8,
}

pub(crate) struct SetupResponse {
    pub(crate) gpa: u64,
    pub(crate) len: usize,
    pub(crate) page: *mut c_void,
}

#[inline]
pub(crate) fn fb_bus_width_or_default(profile: &VgpuStaticProfile) -> u32 {
    if profile.fb_bus_width != 0 {
        profile.fb_bus_width
    } else {
        192
    }
}

/// Validates VF BAR0 access alignment and width before touching any register:
/// - `size` must be `1`, `2`, `4`, or `8` bytes;
/// - `offset` must be naturally aligned to `size` (preventing dword-boundary crossings for
///   sub-dword accesses and unaligned multi-byte accesses);
/// - for `8`-byte accesses, `offset + 4` must not overflow.
#[inline]
pub(crate) fn validate_bar0_access(offset: u64, size: u32) -> Result<(), i32> {
    match size {
        1 => Ok(()),
        2 => ((offset & 1) == 0).then_some(()).ok_or(EINVAL),
        4 => ((offset & 3) == 0).then_some(()).ok_or(EINVAL),
        8 => ((offset & 7) == 0 && offset.checked_add(4).is_some())
            .then_some(())
            .ok_or(EINVAL),
        _ => Err(EINVAL),
    }
}

/// Copies `src[offset..]` into `out`, zero-padding past the end of `src` (or on offset overflow).
/// Uses `black_box` per byte so `no_std` kernel codegen never emits a `memcpy`/`memset` call.
pub(crate) fn copy_static_slice(src: &[u8], offset: u32, out: &mut [u8]) {
    let start = offset as usize;
    for (i, dst) in out.iter_mut().enumerate() {
        let byte = start
            .checked_add(i)
            .and_then(|idx| src.get(idx))
            .copied()
            .unwrap_or(0);
        *dst = core::hint::black_box(byte);
    }
}

/// Encodes the `0x30`-byte top-level escape payload for `NV_ESC_RM_ALLOC` (`0x2b`).
pub(crate) fn encode_rm_alloc_top(
    client: u32,
    parent: u32,
    object: u32,
    host_class: u32,
    params_len: u32,
) -> [u8; 0x30] {
    let mut top = [0u8; 0x30];
    wr_u32(&mut top, 0x00, client);
    wr_u32(&mut top, 0x04, parent);
    wr_u32(&mut top, 0x08, object);
    wr_u32(&mut top, 0x0c, host_class);
    wr_u32(&mut top, 0x20, params_len);
    top
}

/// Encodes the `0x10`-byte top-level escape payload for `NV_ESC_RM_FREE` (`0x29`).
pub(crate) fn encode_rm_free_top(client: u32, parent: u32, object: u32) -> [u8; 0x10] {
    let mut top = [0u8; 0x10];
    wr_u32(&mut top, 0x00, client);
    wr_u32(&mut top, 0x04, parent);
    wr_u32(&mut top, 0x08, object);
    top
}

/// Encodes the `0x20`-byte top-level escape payload for `NV_ESC_RM_CONTROL` (`0x2a`).
pub(crate) fn encode_rm_control_top(
    client: u32,
    object: u32,
    cmd: u32,
    params_len: u32,
) -> [u8; 0x20] {
    let mut top = [0u8; 0x20];
    wr_u32(&mut top, 0x00, client);
    wr_u32(&mut top, 0x04, object);
    wr_u32(&mut top, 0x08, cmd);
    wr_u32(&mut top, 0x18, params_len);
    top
}

/// Encodes the `0x1c`-byte top-level escape payload for `NV_ESC_RM_DUP_OBJECT` (`0x34`).
pub(crate) fn encode_rm_dup_object_top(
    client: u32,
    parent: u32,
    object: u32,
    client_src: u32,
    object_src: u32,
    flags: u32,
) -> [u8; 0x1c] {
    let mut top = [0u8; 0x1c];
    wr_u32(&mut top, 0x00, client);
    wr_u32(&mut top, 0x04, parent);
    wr_u32(&mut top, 0x08, object);
    wr_u32(&mut top, 0x0c, client_src);
    wr_u32(&mut top, 0x10, object_src);
    wr_u32(&mut top, 0x14, flags);
    top
}

/// Encodes the `0x30`-byte top-level escape payload for `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`).
pub(crate) fn encode_rm_unmap_memory_dma_top(
    client: u32,
    device: u32,
    dma: u32,
    memory: u32,
    flags: u32,
    dma_offset: u64,
    size: u64,
) -> [u8; 0x30] {
    let mut top = [0u8; 0x30];
    wr_u32(&mut top, 0x00, client);
    wr_u32(&mut top, 0x04, device);
    wr_u32(&mut top, 0x08, dma);
    wr_u32(&mut top, 0x0c, memory);
    wr_u32(&mut top, 0x10, flags);
    wr_u64(&mut top, 0x18, dma_offset);
    wr_u64(&mut top, 0x20, size);
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn vgpu_lease_profile_matches_c_abi_layout() {
        assert_eq!(offset_of!(VgpuLeaseProfile, vram_bytes), 0);
        assert_eq!(offset_of!(VgpuLeaseProfile, bar1_bytes), 8);
        assert_eq!(offset_of!(VgpuLeaseProfile, plugin_heap_bytes), 16);
        assert_eq!(offset_of!(VgpuLeaseProfile, boot42), 24);
        assert_eq!(size_of::<VgpuLeaseProfile>(), 32);
        assert_eq!(align_of::<VgpuLeaseProfile>(), 8);
    }

    #[test]
    fn fb_bus_width_falls_back_to_192_only_when_zero() {
        let mut profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        profile.fb_bus_width = 0;
        assert_eq!(fb_bus_width_or_default(&profile), 192);
        profile.fb_bus_width = 256;
        assert_eq!(fb_bus_width_or_default(&profile), 256);
    }

    #[test]
    fn validate_bar0_access_checks_widths_alignment_and_overflow() {
        for off in 0..8u64 {
            assert_eq!(validate_bar0_access(off, 1), Ok(()));
        }
        assert_eq!(validate_bar0_access(0x100, 2), Ok(()));
        assert_eq!(validate_bar0_access(0x102, 2), Ok(()));
        assert_eq!(validate_bar0_access(0x101, 2), Err(EINVAL));
        assert_eq!(validate_bar0_access(0x103, 2), Err(EINVAL));

        assert_eq!(validate_bar0_access(0x100, 4), Ok(()));
        assert_eq!(validate_bar0_access(0x102, 4), Err(EINVAL));

        assert_eq!(validate_bar0_access(0x100, 8), Ok(()));
        assert_eq!(validate_bar0_access(0x104, 8), Err(EINVAL));
        assert_eq!(validate_bar0_access(u64::MAX - 7, 8), Ok(()));
        assert_eq!(validate_bar0_access(u64::MAX - 3, 8), Err(EINVAL));

        for bad in [0, 3, 5, 6, 7, 16] {
            assert_eq!(validate_bar0_access(0, bad), Err(EINVAL));
        }
    }

    #[test]
    fn copy_static_slice_copies_in_range_and_zero_pads_tail_and_overflow() {
        let src = [0x11u8, 0x22, 0x33, 0x44];
        let mut out = [0xaau8; 5];
        copy_static_slice(&src, 1, &mut out);
        assert_eq!(out, [0x22, 0x33, 0x44, 0, 0]);
        copy_static_slice(&src, u32::MAX, &mut out);
        assert_eq!(out, [0, 0, 0, 0, 0]);
    }

    #[test]
    fn escape_top_encoders_place_fields_at_expected_wire_offsets() {
        use nv_rs_core::le::idx::{u32 as rd32, u64 as rd64};

        let alloc = encode_rm_alloc_top(0x11, 0x22, 0x33, 0x44, 0x55);
        assert_eq!((rd32(&alloc, 0x00), rd32(&alloc, 0x04), rd32(&alloc, 0x08), rd32(&alloc, 0x0c), rd32(&alloc, 0x20)), (0x11, 0x22, 0x33, 0x44, 0x55));
        assert_eq!((rd32(&alloc, 0x10), rd32(&alloc, 0x2c)), (0, 0));

        let free = encode_rm_free_top(0x11, 0x22, 0x33);
        assert_eq!((rd32(&free, 0x00), rd32(&free, 0x04), rd32(&free, 0x08), rd32(&free, 0x0c)), (0x11, 0x22, 0x33, 0));

        let ctrl = encode_rm_control_top(0x11, 0x22, 0x2080_0100, 0x80);
        assert_eq!((rd32(&ctrl, 0x00), rd32(&ctrl, 0x04), rd32(&ctrl, 0x08), rd32(&ctrl, 0x18)), (0x11, 0x22, 0x2080_0100, 0x80));

        let dup = encode_rm_dup_object_top(1, 2, 3, 4, 5, 6);
        assert_eq!((rd32(&dup, 0x00), rd32(&dup, 0x04), rd32(&dup, 0x08), rd32(&dup, 0x0c), rd32(&dup, 0x10), rd32(&dup, 0x14), rd32(&dup, 0x18)), (1, 2, 3, 4, 5, 6, 0));

        let unmap = encode_rm_unmap_memory_dma_top(1, 2, 3, 4, 5, 0x1122_3344_5566_7788, 0x2000);
        assert_eq!((rd32(&unmap, 0x00), rd32(&unmap, 0x04), rd32(&unmap, 0x08), rd32(&unmap, 0x0c), rd32(&unmap, 0x10)), (1, 2, 3, 4, 5));
        assert_eq!((rd64(&unmap, 0x18), rd64(&unmap, 0x20), rd64(&unmap, 0x28)), (0x1122_3344_5566_7788, 0x2000, 0));
    }
}
