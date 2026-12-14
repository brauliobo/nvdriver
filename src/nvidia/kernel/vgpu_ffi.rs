//! Kernel FFI bridge for the vGPU-GSP mediator (`kernel-open/nvidia/vgpu_bridge.c`).
//!
//! Manages per-VF `VgpuSession` instances on the kernel heap (`kvzalloc`/`kvfree`) and
//! dispatches trapped VF BAR0 reads/writes and doorbells through [`VgpuSession`] and
//! the physical GPU's GSP-RM session.

use crate::gsp_bringup::{VfEscapeOutcome, VfReservation};
use nv_rs_core::gpu::sriov_vgpu::Gfid;
use core::{ffi::c_void, mem, ptr};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::gsp_rpc::{MapMemoryDmaPayload, VfMapMemoryDma};
use nv_rs_core::le::idx::{put_u32 as wr_u32, put_u64 as wr_u64};
use nv_rs_core::vgpu_mediator::{
    rpc_result, VgpuHostBackend, VgpuSession, VgpuStaticProfile, VGPU_GR_STATIC_INFO_BYTES,
    VGPU_STATIC_DATA_BYTES,
};

const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const EBUSY: i32 = -16;
const ENODEV: i32 = -19;

unsafe extern "C" {
    fn nv_rs_vgpu_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_vgpu_kvfree(ptr: *mut c_void);
    fn nv_rs_vgpu_cb_dma_read(ctx: *mut c_void, gpa: u64, dst: *mut u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_dma_write(ctx: *mut c_void, gpa: u64, src: *const u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_prepare_setup_response(
        ctx: *mut c_void, gpa: u64, len: usize, page: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_vgpu_cb_finish_setup_response(
        ctx: *mut c_void, gpa: u64, page: *mut c_void, src: *const u8, len: usize,
    );
    fn nv_rs_vgpu_cb_fbmem_read(ctx: *mut c_void, bar2_off: u64, dst: *mut u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_fbmem_write(
        ctx: *mut c_void,
        bar2_off: u64,
        src: *const u8,
        len: usize,
    ) -> i32;
    fn nv_rs_vgpu_cb_hw_bar0_read32(ctx: *mut c_void, offset: u64, val_out: *mut u32) -> i32;
    fn nv_rs_vgpu_cb_hw_bar0_write32(ctx: *mut c_void, offset: u64, val: u32) -> i32;
    fn nv_rs_vgpu_cb_inject_irq(ctx: *mut c_void, vector: u32);
    fn nv_rs_vgpu_log_event(tag: u32, a: u32, b: u32, c: u32);
}

#[repr(C)]
pub struct VgpuLeaseProfile {
    vram_bytes: u64,
    bar1_bytes: u64,
    plugin_heap_bytes: u64,
    boot42: u32,
}

struct VgpuLease {
    reservation: VfReservation,
    mediator: VgpuLeaseSession,
}

struct VgpuLeaseSession {
    blobs_ready: bool,
    pf_gpu_id: u32,
    gfid: Gfid,
    cb_ctx: *mut c_void,
    session: *mut VgpuSession,
    static_data: *mut u8,
    gr_static: *mut u8,
}

fn forward_pf_escape(
    pf_gpu_id: u32,
    gfid: Gfid,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    match crate::gsp_bringup::forward_escape_gfid(pf_gpu_id, Some(gfid), escape, top, params)? {
        VfEscapeOutcome::Complete(st) => Some(st),
        VfEscapeOutcome::ControlAcceptedUnpublished => None,
    }
}

struct KernelVgpuBackend {
    pf_gpu_id: u32,
    gfid: Gfid,
    cb_ctx: *mut c_void,
    static_data: *mut u8,
    gr_static: *mut u8,
    blobs_ready: *mut bool,
}

impl KernelVgpuBackend {
    fn new(slot: &mut VgpuLeaseSession) -> Self {
        Self {
            pf_gpu_id: slot.pf_gpu_id,
            gfid: slot.gfid,
            cb_ctx: slot.cb_ctx,
            static_data: slot.static_data,
            gr_static: slot.gr_static,
            blobs_ready: ptr::addr_of_mut!(slot.blobs_ready),
        }
    }

    fn ensure_static_blobs(&mut self, profile: &VgpuStaticProfile) -> bool {
        if self.static_data.is_null() || self.gr_static.is_null() || self.blobs_ready.is_null() {
            return false;
        }
        if unsafe { *self.blobs_ready } {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let sd = unsafe {
                core::slice::from_raw_parts_mut(self.static_data, VGPU_STATIC_DATA_BYTES)
            };
            let gr = unsafe {
                core::slice::from_raw_parts_mut(self.gr_static, VGPU_GR_STATIC_INFO_BYTES)
            };
            let ok = crate::gsp_bringup::populate_vgpu_static_blobs(
                self.pf_gpu_id,
                profile.vram_bytes,
                &profile.name,
                fb_bus_width_or_default(profile),
                profile.fbp_mask,
                profile.l2_cache_bytes,
                sd,
                gr,
            );
            unsafe {
                *self.blobs_ready = ok;
                nv_rs_vgpu_log_event(4, u32::from(ok), self.pf_gpu_id, profile.vram_bytes as u32);
            }
            return ok;
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = profile;
            false
        }
    }
}

#[inline]
fn fb_bus_width_or_default(profile: &VgpuStaticProfile) -> u32 {
    if profile.fb_bus_width != 0 {
        profile.fb_bus_width
    } else {
        192
    }
}

struct SetupResponse {
    gpa: u64,
    len: usize,
    page: *mut c_void,
}

impl VgpuHostBackend for KernelVgpuBackend {
    type SetupResponse = SetupResponse;

    fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<SetupResponse, i32> {
        let mut page = ptr::null_mut();
        let rc = unsafe { nv_rs_vgpu_cb_prepare_setup_response(self.cb_ctx, gpa, len, &mut page) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(SetupResponse { gpa, len, page })
    }

    fn finish_setup_response(&mut self, prepared: SetupResponse, response: Option<&[u8]>) {
        let src = response.map_or(ptr::null(), <[u8]>::as_ptr);
        unsafe {
            nv_rs_vgpu_cb_finish_setup_response(self.cb_ctx, prepared.gpa, prepared.page, src, prepared.len);
        }
    }

    fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
        if dst.is_empty() {
            return Ok(());
        }
        let rc = unsafe { nv_rs_vgpu_cb_dma_read(self.cb_ctx, gpa, dst.as_mut_ptr(), dst.len()) };
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
        if src.is_empty() {
            return Ok(());
        }
        let rc = unsafe { nv_rs_vgpu_cb_dma_write(self.cb_ctx, gpa, src.as_ptr(), src.len()) };
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn read_guest_fbmem(&mut self, bar2_off: u64, dst: &mut [u8]) -> Result<(), i32> {
        if dst.is_empty() {
            return Ok(());
        }
        let rc =
            unsafe { nv_rs_vgpu_cb_fbmem_read(self.cb_ctx, bar2_off, dst.as_mut_ptr(), dst.len()) };
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn write_guest_fbmem(&mut self, bar2_off: u64, src: &[u8]) -> Result<(), i32> {
        if src.is_empty() {
            return Ok(());
        }
        let rc =
            unsafe { nv_rs_vgpu_cb_fbmem_write(self.cb_ctx, bar2_off, src.as_ptr(), src.len()) };
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn hw_bar0_read32(&mut self, offset: u64) -> Result<Option<u32>, i32> {
        let mut val = 0u32;
        let rc = unsafe { nv_rs_vgpu_cb_hw_bar0_read32(self.cb_ctx, offset, &mut val) };
        if rc == 0 {
            Ok(Some(val))
        } else {
            Err(rc)
        }
    }

    fn hw_bar0_write32(&mut self, offset: u64, val: u32) -> Result<(), i32> {
        #[cfg(not(nv_rs_edu_guest))]
        if offset == nv_rs_core::vgpu_mediator::bar0_reg::VF_USERMODE_DOORBELL {
            return crate::gsp_bringup::submit_vf_doorbell(self.pf_gpu_id, self.gfid, val, |token| {
                let rc = unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, offset, token) };
                if rc < 0 { Err(rc) } else { Ok(()) }
            });
        }
        let rc = unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, offset, val) };
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn inject_irq(&mut self, vector: u32) {
        unsafe { nv_rs_vgpu_cb_inject_irq(self.cb_ctx, vector) };
    }

    fn on_session_retire(&mut self, _gfid: u32, _had_unpublished_reply: bool) -> Result<(), i32> {
        if !crate::gsp_bringup::retire_vf_guest_session(self.pf_gpu_id, self.gfid) {
            return Err(EBUSY);
        }
        Ok(())
    }

    fn get_static_data(&mut self, profile: &VgpuStaticProfile, offset: u32, out: &mut [u8]) -> u32 {
        if !self.ensure_static_blobs(profile) {
            return rpc_result::NOT_SUPPORTED;
        }
        let sd = unsafe { core::slice::from_raw_parts(self.static_data, VGPU_STATIC_DATA_BYTES) };
        let start = offset as usize;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = core::hint::black_box(sd.get(start + i).copied().unwrap_or(0));
        }
        rpc_result::SUCCESS
    }

    fn get_consolidated_gr_static_info(
        &mut self,
        profile: &VgpuStaticProfile,
        offset: u32,
        out: &mut [u8],
    ) -> u32 {
        if !self.ensure_static_blobs(profile) {
            return rpc_result::NOT_SUPPORTED;
        }
        let gr = unsafe { core::slice::from_raw_parts(self.gr_static, VGPU_GR_STATIC_INFO_BYTES) };
        let start = offset as usize;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = core::hint::black_box(gr.get(start + i).copied().unwrap_or(0));
        }
        rpc_result::SUCCESS
    }

    fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        host_class: u32,
        params: &mut [u8],
    ) -> u32 {
        let mut top = [0u8; 0x30];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, parent);
        wr_u32(&mut top, 0x08, object);
        wr_u32(&mut top, 0x0c, host_class);
        wr_u32(&mut top, 0x20, params.len() as u32);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x2b, &mut top, params) {
            #[cfg(not(nv_rs_edu_guest))]
            crate::gsp_bringup::log_vgpu_gsp_trace(self.pf_gpu_id, 72, host_class, st.0);
            return st.0;
        }
        rpc_result::NOT_SUPPORTED
    }

    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> u32 {
        let mut top = [0u8; 0x10];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, parent);
        wr_u32(&mut top, 0x08, object);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x29, &mut top, &mut []) {
            return st.0;
        }
        rpc_result::NOT_SUPPORTED
    }

    fn rm_control(&mut self, client: u32, object: u32, cmd: u32, params: &mut [u8]) -> u32 {
        let mut top = [0u8; 0x20];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, object);
        wr_u32(&mut top, 0x08, cmd);
        wr_u32(&mut top, 0x18, params.len() as u32);
        let st = match crate::gsp_bringup::forward_escape_gfid(self.pf_gpu_id, Some(self.gfid), 0x2a, &mut top, params) {
            Some(VfEscapeOutcome::Complete(st)) => st.0,
            Some(VfEscapeOutcome::ControlAcceptedUnpublished) => rpc_result::SUCCESS,
            None => rpc_result::NOT_SUPPORTED,
        };
        #[cfg(not(nv_rs_edu_guest))]
        crate::gsp_bringup::log_vgpu_gsp_trace(self.pf_gpu_id, 73, cmd, st);
        st
    }

    fn control_publication_pending(&self) -> bool {
        crate::gsp_bringup::vf_control_publication_pending(self.pf_gpu_id, self.gfid)
    }

    fn vgpu_hws_command(&mut self, _header: u32, _payload: u32) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn channel_publication_pending(&self) -> bool {
        crate::gsp_bringup::vf_channel_publication_pending(self.pf_gpu_id, self.gfid)
    }

    fn complete_control_publication(&mut self) -> Result<(), i32> {
        crate::gsp_bringup::complete_vf_control_publication(self.pf_gpu_id, self.gfid)
    }

    fn take_retired_control_publication_invalid_address(&mut self) -> bool {
        crate::gsp_bringup::take_vf_retired_control_publication_invalid_address(
            self.pf_gpu_id,
            self.gfid,
        )
    }

    fn rm_dup_object(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        client_src: u32,
        object_src: u32,
        flags: u32,
    ) -> u32 {
        let mut top = [0u8; 0x1c];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, parent);
        wr_u32(&mut top, 0x08, object);
        wr_u32(&mut top, 0x0c, client_src);
        wr_u32(&mut top, 0x10, object_src);
        wr_u32(&mut top, 0x14, flags);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x34, &mut top, &mut []) {
            return st.0;
        }
        rpc_result::NOT_SUPPORTED
    }

    fn rm_map_memory_dma(
        &mut self,
        client: u32,
        device: u32,
        dma: u32,
        memory: u32,
        offset: u64,
        length: u64,
        flags: u32,
        kind_override: u32,
        dma_offset: &mut u64,
    ) -> u32 {
        let map = MapMemoryDmaPayload { client, device, dma, memory, offset, length, flags, dma_offset: *dma_offset };
        let (pf_gpu_id, gfid) = (self.pf_gpu_id, self.gfid);
        match (VfMapMemoryDma { map, kind_override }).exchange(dma_offset, |top| {
            forward_pf_escape(pf_gpu_id, gfid, 0x57, top, &mut [])
        }) {
            Ok(Some(st)) => st.0,
            Ok(None) => rpc_result::NOT_SUPPORTED,
            Err(_) => rpc_result::RPC_INVALID_MESSAGE_FORMAT,
        }
    }

    fn rm_unmap_memory_dma(
        &mut self,
        client: u32,
        device: u32,
        dma: u32,
        memory: u32,
        flags: u32,
        dma_offset: u64,
        size: u64,
    ) -> u32 {
        let mut top = [0u8; 0x30];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, device);
        wr_u32(&mut top, 0x08, dma);
        wr_u32(&mut top, 0x0c, memory);
        wr_u32(&mut top, 0x10, flags);
        wr_u64(&mut top, 0x18, dma_offset);
        wr_u64(&mut top, 0x20, size);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x58, &mut top, &mut []) {
            return st.0;
        }
        rpc_result::NOT_SUPPORTED
    }

    fn rm_alloc_memory(
        &mut self,
        client: u32,
        device: u32,
        memory: u32,
        host_class: u32,
        flags: u32,
        pte_adjust: u32,
        format: u32,
        length: u64,
        page_count: u32,
        page_granularity: u32,
        numa_node: i32,
        idr: u32,
        pte_bytes: &[u8],
    ) -> u32 {
        crate::gsp_bringup::vf_alloc_memory_gsp(
            self.pf_gpu_id,
            self.gfid,
            client,
            device,
            memory,
            host_class,
            flags,
            pte_adjust,
            format,
            length,
            page_count,
            page_granularity,
            numa_node,
            idr,
            pte_bytes,
        )
        .map_or(rpc_result::NOT_SUPPORTED, |st| st.0)
    }

    fn rm_idle_channels(&mut self, payload: &[u8]) -> u32 {
        crate::gsp_bringup::vf_idle_channels_gsp(self.pf_gpu_id, self.gfid, payload)
            .map_or(rpc_result::NOT_SUPPORTED, |st| st.0)
    }

    fn rm_alloc_channel_dma(
        &mut self,
        client: u32,
        device: u32,
        channel: u32,
        host_class: u32,
        _flags: u32,
        params_v1f_04: &mut [u8],
        chid_out: &mut u32,
    ) -> u32 {
        let Some((st, chid)) = crate::gsp_bringup::vf_alloc_channel_dma_gsp(
            self.pf_gpu_id,
            self.gfid,
            client,
            device,
            channel,
            host_class,
            *chid_out,
            params_v1f_04,
        ) else {
            return rpc_result::NOT_SUPPORTED;
        };
        if st == NvStatus::OK && *chid_out == u32::MAX {
            *chid_out = chid;
        }
        st.0
    }

    fn invalidate_tlb(&mut self, pdb_gpa: u64, reg_val: u32) -> u32 {
        crate::gsp_bringup::vf_invalidate_tlb_gsp(self.pf_gpu_id, self.gfid, pdb_gpa, reg_val)
            .map_or(rpc_result::NOT_SUPPORTED, |st| st.0)
    }
}

/// Allocates and attaches a VF mediator session. When provisioning fails with the VF's span still retiring on the
/// PF, the lease is kept without a session in `lease_out` so the caller can finish that retirement with detach.
/// # Safety
/// The caller serializes this lease, retains `cb_ctx` until detach, and passes a readable
/// profile and a writable `lease_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_attach_vf(
    pf_gpu_id: u32,
    gfid: u32,
    requested: &VgpuLeaseProfile,
    cb_ctx: *mut c_void,
    lease_out: *mut *mut c_void,
) -> i32 {
    let Some(gfid) = Gfid::new(gfid) else {
        return EINVAL;
    };
    if cb_ctx.is_null() || lease_out.is_null() {
        return EINVAL;
    }
    let raw = unsafe { nv_rs_vgpu_kvzalloc(mem::size_of::<VgpuSession>()) };
    if raw.is_null() {
        return ENOMEM;
    }
    let sd_ptr = unsafe { nv_rs_vgpu_kvzalloc(VGPU_STATIC_DATA_BYTES) }.cast::<u8>();
    if sd_ptr.is_null() {
        unsafe { nv_rs_vgpu_kvfree(raw) };
        return ENOMEM;
    }
    let gr_ptr = unsafe { nv_rs_vgpu_kvzalloc(VGPU_GR_STATIC_INFO_BYTES) }.cast::<u8>();
    if gr_ptr.is_null() {
        unsafe {
            nv_rs_vgpu_kvfree(sd_ptr.cast::<c_void>());
            nv_rs_vgpu_kvfree(raw);
        }
        return ENOMEM;
    }
    let lease = unsafe { nv_rs_vgpu_kvzalloc(mem::size_of::<VgpuLease>()) }.cast::<VgpuLease>();
    if lease.is_null() {
        unsafe {
            nv_rs_vgpu_kvfree(gr_ptr.cast());
            nv_rs_vgpu_kvfree(sd_ptr.cast());
            nv_rs_vgpu_kvfree(raw);
        }
        return ENOMEM;
    }
    let session_ptr = raw.cast::<VgpuSession>();
    // `nv_rs_vgpu_kvzalloc` returns zero-initialized storage; initialize fields in-place
    // so neither a 4 KiB stack temporary nor a GOT `memset` relocation is emitted.
    let boot42 = (requested.boot42 != 0).then_some(requested.boot42);
    let session = unsafe { &mut *session_ptr };
    session.init_in_place(gfid.get(), requested.vram_bytes, boot42, requested.bar1_bytes);
    unsafe {
        lease.write(VgpuLease {
            reservation: VfReservation::new(),
            mediator: VgpuLeaseSession {
                blobs_ready: false,
                pf_gpu_id,
                gfid,
                cb_ctx,
                session: session_ptr,
                static_data: sd_ptr,
                gr_static: gr_ptr,
            },
        });
    }
    let reservation = unsafe { &*ptr::addr_of!((*lease).reservation) };
    if let Err(err) = crate::gsp_bringup::provision_vf_vmmu(
        pf_gpu_id,
        gfid,
        session.profile.vram_bytes,
        requested.plugin_heap_bytes,
        reservation,
    ) {
        unsafe {
            free_session(&mut (*lease).mediator);
            if reservation.released() {
                nv_rs_vgpu_kvfree(lease.cast());
            } else {
                lease_out.write(lease.cast());
            }
        }
        return err;
    }
    unsafe { lease_out.write(lease.cast()) };
    0
}

unsafe fn free_session(slot: &mut VgpuLeaseSession) {
    unsafe {
        nv_rs_vgpu_kvfree(slot.static_data.cast());
        nv_rs_vgpu_kvfree(slot.gr_static.cast());
        nv_rs_vgpu_kvfree(slot.session.cast());
    }
    slot.static_data = ptr::null_mut();
    slot.gr_static = ptr::null_mut();
    slot.session = ptr::null_mut();
}

unsafe fn retire_lease(lease: *mut VgpuLease) -> bool {
    let slot = unsafe { &mut (*lease).mediator };
    unsafe { free_session(slot) };
    let reservation = unsafe { &*ptr::addr_of!((*lease).reservation) };
    crate::gsp_bringup::unprovision_vf_vmmu(slot.pf_gpu_id, slot.gfid, reservation)
}

/// Retires a lease and frees it, or keeps it without a session for a later retry when the PF cannot yet confirm
/// the VF's retirement.
/// # Safety
/// The caller owns the lease and has excluded concurrent accesses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_detach_vf(lease: *mut c_void) -> i32 {
    if !unsafe { retire_lease(lease.cast()) } {
        return EBUSY;
    }
    unsafe { nv_rs_vgpu_kvfree(lease) };
    0
}

unsafe fn live_lease(lease: *mut c_void) -> Option<&'static mut VgpuLeaseSession> {
    let slot = unsafe { &mut (*lease.cast::<VgpuLease>()).mediator };
    (!slot.session.is_null()).then_some(slot)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_check_ioas_replacement(lease: *mut c_void) -> i32 {
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    unsafe { &*slot.session }.check_ioas_replacement().err().unwrap_or(0)
}

/// Validates VF BAR0 access alignment and width before touching any register:
/// - `size` must be `1`, `2`, `4`, or `8` bytes;
/// - `offset` must be naturally aligned to `size` (preventing dword-boundary crossings for
///   sub-dword accesses and unaligned multi-byte accesses);
/// - for `8`-byte accesses, `offset + 4` must not overflow.
#[inline]
fn validate_bar0_access(offset: u64, size: u32) -> Result<(), i32> {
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

/// Traps a VF BAR0 read of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the VF's lease lock and passes a valid non-null `val_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_read(
    lease: *mut c_void,
    offset: u64,
    size: u32,
    val_out: *mut u64,
) -> i32 {
    if val_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    if let Err(rc) = validate_bar0_access(offset, size) {
        return rc;
    }
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    let mut read = |addr| session.bar0_read32_with_backend(addr, &mut backend).map(u64::from);
    let val = match size {
        1 | 2 | 4 => {
            let shift = (offset & 3) * 8;
            let mask = (1u64 << (size * 8)) - 1;
            read(offset & !3).map(|word| (word >> shift) & mask)
        }
        8 => read(offset).and_then(|lo| read(offset + 4).map(|hi| lo | (hi << 32))),
        _ => return EINVAL,
    };
    let val = match val {
        Ok(val) => val,
        Err(rc) => return rc,
    };
    unsafe { ptr::write(val_out, val) };
    0
}

/// Traps a VF BAR0 write of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the VF's lease lock and passes a live lease.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_write(
    lease: *mut c_void,
    offset: u64,
    size: u32,
    val: u64,
) -> i32 {
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    if let Err(rc) = validate_bar0_access(offset, size) {
        return rc;
    }
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    let prev_rpc_calls = session.stats.rpc_calls;
    let prev_setup = session.setup_complete;
    let res = match size {
        1 | 2 => {
            let aligned = offset & !3u64;
            let shift = ((offset & 3) * 8) as u32;
            let mask = if size == 1 { 0xffu32 } else { 0xffffu32 } << shift;
            session.bar0_write32_masked(aligned, (val as u32) << shift, mask, &mut backend)
        }
        4 => session.bar0_write32(offset, val as u32, &mut backend),
        8 => session
            .bar0_write32(offset, val as u32, &mut backend)
            .and_then(|()| session.bar0_write32(offset + 4, (val >> 32) as u32, &mut backend)),
        _ => Err(EINVAL),
    };
    if session.setup_complete != prev_setup {
        unsafe {
            nv_rs_vgpu_log_event(
                1,
                u32::from(session.setup_complete),
                session.msg_buf_aperture as u32,
                0,
            );
        }
    }
    if session.stats.rpc_calls != prev_rpc_calls {
        #[cfg(not(nv_rs_edu_guest))]
        if session.stats.last_rpc_function != 0 {
            crate::gsp_bringup::log_vgpu_gsp_trace(
                slot.pf_gpu_id,
                70,
                session.stats.last_rpc_function,
                session.stats.last_rpc_result,
            );
        }
        if session.stats.last_rpc_result != 0 {
            unsafe {
                nv_rs_vgpu_log_event(
                    2,
                    session.stats.last_rpc_function,
                    session.stats.last_rpc_sequence,
                    session.stats.last_rpc_result,
                );
            }
        }
    }
    match res {
        Ok(()) => 0,
        Err(e) => {
            unsafe {
                nv_rs_vgpu_log_event(3, offset as u32, 0, e as u32);
            }
            e
        }
    }
}

/// Invokes a doorbell token directly on a VF mediator session.
///
/// # Safety
/// Caller holds the VF's lease lock and passes a live lease.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_handle_doorbell(lease: *mut c_void, token: u32) -> i32 {
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    match session.handle_doorbell(token, &mut backend) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// Latches `vector` in the VF's virtual interrupt leaf and triggers host IRQ injection.
///
/// # Safety
/// Caller holds the VF's lease lock and passes a live lease.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_inject_irq(lease: *mut c_void, vector: u32) -> i32 {
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    session.inject_hw_vector(vector, &mut backend);
    0
}

/// Reports the VF's configured BAR1 offset & size.
///
/// # Safety
/// Caller holds the VF's lease lock and passes valid non-null output pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar1_info(
    lease: *mut c_void,
    offset_out: *mut u64,
    size_out: *mut u64,
) -> i32 {
    if offset_out.is_null() || size_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = (unsafe { live_lease(lease) }) else {
        return ENODEV;
    };
    let session = unsafe { &*slot.session };
    unsafe {
        ptr::write(offset_out, 0);
        ptr::write(size_out, session.profile.bar1_size_bytes);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::RpcHeader;
    use nv_rs_core::vgpu_mediator::{
        bar0_reg, doorbell_handle, vgpu_func, VgpuBufSize, VgpuGspBufAddr, VgpuGspCtrlBuf,
        VGPU_GSP_CTRL_BUF_V2_VERSION,
    };

    const GPU: u32 = 7;
    const CTRL: u64 = 0;
    const RESP: u64 = 0x1000;
    const SHM: u64 = 0x2000;
    const EVT: u64 = 0x3000;
    const MSG: u64 = 0x4000;
    const GUEST_BYTES: usize = 0x4000 + 0x20000;

    #[repr(C)]
    struct Guest {
        mem: *mut u8,
        len: usize,
    }

    /// Copies `bytes` into guest memory; no Rust reference to it outlives the copy, since the callbacks write it too.
    fn write_guest(guest: &Guest, at: u64, bytes: &[u8]) {
        assert!(at as usize + bytes.len() <= guest.len);
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), guest.mem.add(at as usize), bytes.len()) };
    }

    fn read_guest_u32(guest: &Guest, at: u64) -> u32 {
        let mut word = [0u8; 4];
        assert!(at as usize + 4 <= guest.len);
        unsafe { ptr::copy_nonoverlapping(guest.mem.add(at as usize), word.as_mut_ptr(), 4) };
        u32::from_le_bytes(word)
    }

    /// Writes `bytes` into guest memory, rings `value` on the doorbell through the production BAR0 entry (which
    /// builds a new backend for every access) and returns the guest's responseId.
    fn ring(lease: *mut c_void, guest: &Guest, at: u64, bytes: &[u8], request_id: Option<u32>, value: u32) -> u32 {
        write_guest(guest, at, bytes);
        if let Some(id) = request_id {
            write_guest(guest, CTRL + 4, &id.to_le_bytes());
        }
        let _ = unsafe { nv_rs_vgpu_ffi_bar0_write(lease, bar0_reg::VF_DOORBELL, 4, u64::from(value)) };
        read_guest_u32(guest, RESP)
    }

    fn request(function: u32, payload: usize, sequence: u32) -> [u8; RPC_HEADER + 16] {
        let mut frame = [0u8; RPC_HEADER + 16];
        RpcHeader::request(function, payload as u32, sequence, 1).encode(&mut frame[..RPC_HEADER]).unwrap();
        frame
    }

    const RPC_HEADER: usize = 32;

    /// A lease as attach builds it, for a VF whose PF reservation the test does not provision.
    fn lease(gfid: Gfid, cb_ctx: *mut c_void) -> *mut c_void {
        let session = unsafe { nv_rs_vgpu_kvzalloc(mem::size_of::<VgpuSession>()) }.cast::<VgpuSession>();
        unsafe { (&mut *session).init_in_place(gfid.get(), 256 << 20, None, 0) };
        let lease = unsafe { nv_rs_vgpu_kvzalloc(mem::size_of::<VgpuLease>()) }.cast::<VgpuLease>();
        let mediator = VgpuLeaseSession {
            blobs_ready: false,
            pf_gpu_id: GPU,
            gfid,
            cb_ctx,
            session,
            static_data: ptr::null_mut(),
            gr_static: ptr::null_mut(),
        };
        unsafe { lease.write(VgpuLease { reservation: VfReservation::new(), mediator }) };
        lease.cast()
    }

    #[test]
    fn a_nop_after_a_short_free_waits_for_the_pf_publication_across_fresh_backends() {
        let mut memory = std::vec![0u8; GUEST_BYTES];
        let mut guest = Guest { mem: memory.as_mut_ptr(), len: memory.len() };
        let ctx = (&raw mut guest).cast::<c_void>();
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gfid = Gfid::new(1).unwrap();
                let lease = lease(gfid, ctx);

                let mut ctrl = [0u8; 0x80];
                let buf = |gpa, size| VgpuGspBufAddr { raw_addr: VgpuGspBufAddr::encode_sysmem(gpa, size), bar2_offset: 0 };
                VgpuGspCtrlBuf {
                    version: VGPU_GSP_CTRL_BUF_V2_VERSION,
                    request_id: 1,
                    response_buf: buf(RESP, VgpuBufSize::Size4K),
                    msg_buf: buf(MSG, VgpuBufSize::Size128K),
                    shared_mem: buf(SHM, VgpuBufSize::Size4K),
                    event_buf: buf(EVT, VgpuBufSize::Size4K),
                    ..VgpuGspCtrlBuf::default()
                }
                .encode(&mut ctrl)
                .unwrap();
                write_guest(&guest, CTRL, &ctrl);
                let encoded = VgpuGspBufAddr::encode_sysmem(CTRL, VgpuBufSize::Size4K);
                unsafe {
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 4, encoded >> 32), 0);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 4, encoded & 0xffff_ffff), 0);
                }
                ring(lease, &guest, CTRL, &[], None, doorbell_handle::VF_RPC_SETUP);

                // The CONTROL GSP-RM accepted but could not publish leaves the PF slot's latch set.
                crate::gsp_bringup::hold_vf_control_publication_for_test(GPU, gfid, Some((0xc1d0_0001, 0xcaf0_0030)));
                let short_free = request(vgpu_func::FREE, 13, 2);
                let replied = ring(lease, &guest, MSG, &short_free[..RPC_HEADER + 13], Some(2), doorbell_handle::VF_RPC_MESSAGE);
                assert_eq!(replied, 2, "a refused FREE is a definite failure that waits for no publication");
                assert_ne!(read_guest_u32(&guest, MSG + 16), rpc_result::SUCCESS);
                let nop = request(vgpu_func::NOP, 0, 3);
                let replied = ring(lease, &guest, MSG, &nop[..RPC_HEADER], Some(3), doorbell_handle::VF_RPC_MESSAGE);
                assert_ne!(replied, 3, "a NOP dispatched while the PF still holds the publication");

                // Once the PF clears its latch, the same NOP goes through on yet another fresh backend.
                crate::gsp_bringup::hold_vf_control_publication_for_test(GPU, gfid, None);
                assert_eq!(ring(lease, &guest, MSG, &nop[..RPC_HEADER], Some(3), doorbell_handle::VF_RPC_MESSAGE), 3);
                unsafe {
                    free_session(&mut (*lease.cast::<VgpuLease>()).mediator);
                    nv_rs_vgpu_kvfree(lease);
                }
            });
        });
    }

    #[test]
    fn bar0_read_and_write_reject_unaligned_and_unsupported_widths_before_access() {
        let mut memory = std::vec![0u8; GUEST_BYTES];
        let mut guest = Guest { mem: memory.as_mut_ptr(), len: memory.len() };
        let ctx = (&raw mut guest).cast::<c_void>();
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let lease = lease(Gfid::new(1).unwrap(), ctx);
                let scratch0 = bar0_reg::VF_SCRATCH_GUEST_RPC_LO;
                unsafe {
                    // Seed scratch[0] and scratch[1] with known values via aligned 8-byte write.
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0, 8, 0x8877_6655_4433_2211), 0);

                    // Unaligned 2-byte (including dword-crossing offset+3), 4-byte, 8-byte, and
                    // invalid widths must be rejected with EINVAL without mutating registers.
                    let mut out = 0u64;
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 1, 2, &mut out), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 3, 2, &mut out), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 2, 4, &mut out), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 4, 8, &mut out), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0, 3, &mut out), EINVAL);

                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0 + 1, 2, 0xaaaa), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0 + 3, 2, 0xbbbb), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0 + 2, 4, 0xcccc_cccc), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0 + 4, 8, 0xdddd_dddd_dddd_dddd), EINVAL);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch0, 3, 0), EINVAL);

                    // Aligned 8-byte, 4-byte, 2-byte, and 1-byte reads still see the original untouched value.
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0, 8, &mut out), 0);
                    assert_eq!(out, 0x8877_6655_4433_2211);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 2, 2, &mut out), 0);
                    assert_eq!(out, 0x4433);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch0 + 3, 1, &mut out), 0);
                    assert_eq!(out, 0x44);

                    free_session(&mut (*lease.cast::<VgpuLease>()).mediator);
                    nv_rs_vgpu_kvfree(lease);
                }
            });
        });
    }

    #[test]
    fn hws_doorbell_returns_not_supported_and_marks_header_done() {
        let mut memory = std::vec![0u8; GUEST_BYTES];
        let mut guest = Guest { mem: memory.as_mut_ptr(), len: memory.len() };
        let ctx = (&raw mut guest).cast::<c_void>();
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let lease = lease(Gfid::new(1).unwrap(), ctx);
                let scratch4 = bar0_reg::VF_SCRATCH_VGPU_HWS_HEADER;
                let scratch5 = bar0_reg::VF_SCRATCH_VGPU_HWS_PAYLOAD;
                unsafe {
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch4, 4, 0x0000_0001), 0);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_write(lease, scratch5, 4, 0x1234_5678), 0);
                    assert_eq!(nv_rs_vgpu_ffi_handle_doorbell(lease, doorbell_handle::VF_VGPU_HWS), 0);

                    let mut hdr = 0u64;
                    let mut st = 0u64;
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch4, 4, &mut hdr), 0);
                    assert_eq!(nv_rs_vgpu_ffi_bar0_read(lease, scratch5, 4, &mut st), 0);
                    // Header STATUS bits 26:25 must be DONE (2), and scratch[5] must hold NOT_SUPPORTED.
                    assert_eq!((hdr as u32 >> 25) & 0x3, 0x2);
                    assert_eq!(st as u32, rpc_result::NOT_SUPPORTED);

                    free_session(&mut (*lease.cast::<VgpuLease>()).mediator);
                    nv_rs_vgpu_kvfree(lease);
                }
            });
        });
    }
}
