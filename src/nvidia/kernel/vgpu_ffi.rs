//! Kernel FFI bridge foundation for the vGPU-GSP mediator (`kernel-open/nvidia/vgpu_bridge.c`).
//!
//! Defines the ABI-matching profile layout, per-VF lease session pointers, setup-response token,
//! bus-width fallback, and BAR0 access width/alignment validator used by the vGPU FFI layer.
#![cfg_attr(not(test), allow(dead_code))]

use core::ffi::c_void;
use nv_rs_core::gpu::sriov_vgpu::Gfid;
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
}
