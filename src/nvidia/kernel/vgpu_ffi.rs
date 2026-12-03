//! Kernel FFI bridge for the vGPU-GSP mediator (`kernel-open/nvidia/vgpu_bridge.c`).
//!
//! Manages per-VF `VgpuSession` instances on the kernel heap (`kvzalloc`/`kvfree`) and
//! dispatches trapped VF BAR0 reads/writes and doorbells through [`VgpuSession`] and
//! either a live PF `GspRpcSession` (`gsp_bringup::forward_escape`) or a clean local
//! fallback when no live PF GSP session is attached.

use core::{ffi::c_void, mem, ptr};
use nv_rs_abi::NvStatus;
use nv_rs_core::vgpu_mediator::{
    rpc_result, VgpuHostBackend, VgpuSession, VgpuStaticProfile, VGPU_GR_STATIC_INFO_BYTES,
    VGPU_STATIC_DATA_BYTES,
};

const MAX_VGPU_VFS: usize = 16;
const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const ENODEV: i32 = -19;
const EBUSY: i32 = -16;

unsafe extern "C" {
    fn nv_rs_vgpu_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_vgpu_kvfree(ptr: *mut c_void);
    fn nv_rs_vgpu_cb_dma_read(ctx: *mut c_void, gpa: u64, dst: *mut u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_dma_write(ctx: *mut c_void, gpa: u64, src: *const u8, len: usize) -> i32;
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
struct VgpuSlot {
    in_use: bool,
    blobs_ready: bool,
    pf_gpu_id: u32,
    gfid: u32,
    cb_ctx: *mut c_void,
    session: *mut VgpuSession,
    static_data: *mut u8,
    gr_static: *mut u8,
}

impl VgpuSlot {
    const fn empty() -> Self {
        Self {
            in_use: false,
            blobs_ready: false,
            pf_gpu_id: 0,
            gfid: 0,
            cb_ctx: ptr::null_mut(),
            session: ptr::null_mut(),
            static_data: ptr::null_mut(),
            gr_static: ptr::null_mut(),
        }
    }
}

static mut VGPU_SLOTS: [VgpuSlot; MAX_VGPU_VFS] = [const { VgpuSlot::empty() }; MAX_VGPU_VFS];

/// Optional PF host-forwarding hook for Delegate A's `LiveGspSession` integration.
pub type PfForwardEscapeFn =
    fn(pf_gpu_id: u32, escape: u32, top: &mut [u8], params: &mut [u8]) -> Option<NvStatus>;

static mut CUSTOM_PF_FORWARD: Option<PfForwardEscapeFn> = None;

/// Registers (or clears with `None`) a custom PF GSP-RM escape forwarder for vGPU RPCs.
pub fn register_vgpu_host_backend(hook: Option<PfForwardEscapeFn>) {
    unsafe {
        *ptr::addr_of_mut!(CUSTOM_PF_FORWARD) = hook;
    }
}

fn forward_pf_escape(
    pf_gpu_id: u32,
    gfid: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    if let Some(hook) = unsafe { *ptr::addr_of!(CUSTOM_PF_FORWARD) } {
        if let Some(st) = hook(pf_gpu_id, escape, top, params) {
            return Some(st);
        }
    }
    #[cfg(not(nv_rs_edu_guest))]
    {
        if crate::gsp_bringup::has_session_for(pf_gpu_id) {
            return crate::gsp_bringup::forward_escape_gfid(
                pf_gpu_id,
                gfid,
                escape,
                true,
                top,
                params,
                &mut [],
            );
        }
    }
    let _ = gfid;
    None
}

struct KernelVgpuBackend {
    pf_gpu_id: u32,
    gfid: u32,
    cb_ctx: *mut c_void,
    static_data: *mut u8,
    gr_static: *mut u8,
    blobs_ready: *mut bool,
}

impl KernelVgpuBackend {
    fn new(slot: &mut VgpuSlot) -> Self {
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
            let vmmu_ok = crate::gsp_bringup::provision_vf_vmmu(
                self.pf_gpu_id,
                self.gfid,
                profile.vram_bytes,
            );
            if crate::gsp_bringup::has_session_for(self.pf_gpu_id) && !vmmu_ok {
                return false;
            }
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

impl VgpuHostBackend for KernelVgpuBackend {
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

    fn hw_bar0_read32(&mut self, offset: u64) -> Option<u32> {
        let mut val = 0u32;
        let rc = unsafe { nv_rs_vgpu_cb_hw_bar0_read32(self.cb_ctx, offset, &mut val) };
        if rc == 0 {
            Some(val)
        } else {
            None
        }
    }

    fn hw_bar0_write32(&mut self, offset: u64, val: u32) {
        #[cfg(not(nv_rs_edu_guest))]
        if offset == 0x0003_0090 {
            if let Some(vf_hw_token) =
                crate::gsp_bringup::prepare_vf_doorbell(self.pf_gpu_id, self.gfid, val)
            {
                let rc =
                    unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, 0x0003_0090, vf_hw_token) };
                crate::gsp_bringup::post_vf_doorbell_diag(
                    self.pf_gpu_id,
                    self.gfid,
                    val,
                    vf_hw_token,
                    rc == 0,
                );
                return;
            }
        }
        let _ = unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, offset, val) };
    }

    fn inject_irq(&mut self, vector: u32) {
        unsafe { nv_rs_vgpu_cb_inject_irq(self.cb_ctx, vector) };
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
        rpc_result::SUCCESS
    }

    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> u32 {
        let mut top = [0u8; 0x10];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, parent);
        wr_u32(&mut top, 0x08, object);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x29, &mut top, &mut []) {
            return st.0;
        }
        rpc_result::SUCCESS
    }

    fn rm_control(&mut self, client: u32, object: u32, cmd: u32, params: &mut [u8]) -> u32 {
        let mut top = [0u8; 0x20];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, object);
        wr_u32(&mut top, 0x08, cmd);
        wr_u32(&mut top, 0x18, params.len() as u32);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x2a, &mut top, params) {
            #[cfg(not(nv_rs_edu_guest))]
            crate::gsp_bringup::log_vgpu_gsp_trace(self.pf_gpu_id, 73, cmd, st.0);
            return st.0;
        }
        rpc_result::SUCCESS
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
        rpc_result::SUCCESS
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
        dma_offset: &mut u64,
    ) -> u32 {
        let mut top = [0u8; 0x40];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, device);
        wr_u32(&mut top, 0x08, dma);
        wr_u32(&mut top, 0x0c, memory);
        wr_u64(&mut top, 0x10, offset);
        wr_u64(&mut top, 0x18, length);
        wr_u32(&mut top, 0x20, flags);
        wr_u64(&mut top, 0x28, *dma_offset);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, self.gfid, 0x57, &mut top, &mut []) {
            *dma_offset = rd_u64(&top, 0x28);
            return st.0;
        }
        rpc_result::SUCCESS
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
        rpc_result::SUCCESS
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
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_bringup::has_session_for(self.pf_gpu_id) {
                if let Some(st) = crate::gsp_bringup::vf_alloc_memory_gsp(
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
                ) {
                    return st.0;
                }
            }
        }
        let _ = (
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
        );
        rpc_result::SUCCESS
    }

    fn rm_idle_channels(&mut self, payload: &[u8]) -> u32 {
        if payload.len() >= 24 {
            let flags = rd_u32(payload, 0x00);
            let timeout = rd_u32(payload, 0x04);
            let nchannels = rd_u32(payload, 0x08);
            if nchannels == 1 {
                let mut top = [0u8; 0x38];
                wr_u32(&mut top, 0x00, rd_u32(payload, 0x0c));
                wr_u32(&mut top, 0x04, rd_u32(payload, 0x10));
                wr_u32(&mut top, 0x08, rd_u32(payload, 0x14));
                wr_u32(&mut top, 0x0c, 1);
                wr_u32(&mut top, 0x28, flags);
                wr_u32(&mut top, 0x2c, timeout);
                if let Some(st) =
                    forward_pf_escape(self.pf_gpu_id, self.gfid, 0x41, &mut top, &mut [])
                {
                    return st.0;
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_bringup::has_session_for(self.pf_gpu_id) {
                if let Some(st) = crate::gsp_bringup::vf_idle_channels_gsp(self.pf_gpu_id, payload)
                {
                    return st.0;
                }
            }
        }
        rpc_result::SUCCESS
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
        #[cfg(not(nv_rs_edu_guest))]
        {
            let guest_chid = *chid_out;
            if crate::gsp_bringup::has_session_for(self.pf_gpu_id) {
                if let Some((st, chid)) = crate::gsp_bringup::vf_alloc_channel_dma_gsp(
                    self.pf_gpu_id,
                    self.gfid,
                    client,
                    device,
                    channel,
                    host_class,
                    guest_chid,
                    params_v1f_04,
                ) {
                    if *chid_out == u32::MAX {
                        *chid_out = chid;
                    }
                    return st.0;
                }
            }
        }
        let _ = (client, device, channel, host_class, params_v1f_04);
        *chid_out = 1;
        rpc_result::SUCCESS
    }

    fn invalidate_tlb(&mut self, pdb_gpa: u64, reg_val: u32) -> u32 {
        if (reg_val & 0x2) == 0 && pdb_gpa != 0 {
            let pdb_lo = (((pdb_gpa >> 12) as u32) & 0x0fff_ffff) << 4;
            let pdb_hi = ((pdb_gpa >> 40) & 0xf_ffff) as u32;
            let _ = unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, 0x30a0, pdb_lo) };
            let _ = unsafe { nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, 0x30a4, pdb_hi) };
        }
        let _ = unsafe {
            nv_rs_vgpu_cb_hw_bar0_write32(self.cb_ctx, 0x30b0, (reg_val & !0x2) | 0x8000_00c1)
        };
        for _ in 0..1000 {
            let mut v = 0u32;
            if unsafe { nv_rs_vgpu_cb_hw_bar0_read32(self.cb_ctx, 0x30b0, &mut v) } != 0
                || (v & 0x8000_0000) == 0
            {
                break;
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_bringup::has_session_for(self.pf_gpu_id) {
                if let Some(st) = crate::gsp_bringup::vf_invalidate_tlb_gsp(
                    self.pf_gpu_id,
                    self.gfid,
                    pdb_gpa,
                    reg_val,
                ) {
                    return st.0;
                }
            }
        }
        rpc_result::SUCCESS
    }
}

#[inline]
fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn wr_u32(out: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    out[off] = b[0];
    out[off + 1] = b[1];
    out[off + 2] = b[2];
    out[off + 3] = b[3];
}

#[inline]
#[allow(clippy::manual_memcpy)]
fn wr_u64(out: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    for i in 0..8 {
        out[off + i] = b[i];
    }
}

#[inline]
fn rd_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

unsafe fn slot_mut(vf_handle: i32) -> Option<&'static mut VgpuSlot> {
    if vf_handle < 0 || (vf_handle as usize) >= MAX_VGPU_VFS {
        return None;
    }
    let slots = unsafe { &mut *ptr::addr_of_mut!(VGPU_SLOTS) };
    let slot = &mut slots[vf_handle as usize];
    if slot.in_use && !slot.session.is_null() {
        Some(slot)
    } else {
        None
    }
}

/// Allocates and attaches a VF mediator session. Returns `vf_handle >= 0` or `-errno`.
///
/// # Safety
/// Caller serializes access via `vgpu_bridge.c` mutex and keeps `cb_ctx` valid until detach.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_attach_vf(
    pf_gpu_id: u32,
    gfid: u32,
    vram_bytes: u64,
    bar1_size_bytes: u64,
    boot42_override: u32,
    cb_ctx: *mut c_void,
) -> i32 {
    if cb_ctx.is_null() {
        return EINVAL;
    }
    let slots = unsafe { &mut *ptr::addr_of_mut!(VGPU_SLOTS) };
    let Some(idx) = slots.iter().position(|s| !s.in_use) else {
        return EBUSY;
    };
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
    let session_ptr = raw.cast::<VgpuSession>();
    // `nv_rs_vgpu_kvzalloc` returns zero-initialized storage; initialize fields in-place
    // so neither a 4 KiB stack temporary nor a GOT `memset` relocation is emitted.
    let profile = VgpuStaticProfile::ga106_vgpu(
        vram_bytes,
        if boot42_override != 0 {
            Some(boot42_override)
        } else {
            None
        },
    )
    .with_bar1_size(bar1_size_bytes);
    unsafe { (&mut *session_ptr).init_in_place(gfid, profile) };

    slots[idx] = VgpuSlot {
        in_use: true,
        blobs_ready: false,
        pf_gpu_id,
        gfid,
        cb_ctx,
        session: session_ptr,
        static_data: sd_ptr,
        gr_static: gr_ptr,
    };
    #[cfg(not(nv_rs_edu_guest))]
    {
        let vmmu_ok = crate::gsp_bringup::provision_vf_vmmu(pf_gpu_id, gfid, profile.vram_bytes);
        let mut backend = KernelVgpuBackend::new(&mut slots[idx]);
        let mut before = [0u8; 4];
        let _ = backend.read_guest_fbmem(0, &mut before);
        let b0 = u32::from_le_bytes(before);
        let mut after = 0u32;
        if b0 != 0xffff_ffff && (b0 & 0xfff0_0000) != 0xbad0_0000 {
            let pat = 0xa55a_1234u32.to_le_bytes();
            let _ = backend.write_guest_fbmem(0, &pat);
            let mut rb = [0u8; 4];
            let _ = backend.read_guest_fbmem(0, &mut rb);
            after = u32::from_le_bytes(rb);
            let _ = backend.write_guest_fbmem(0, &before);
        }
        unsafe { nv_rs_vgpu_log_event(7, u32::from(vmmu_ok), b0, after) };
    }
    idx as i32
}

/// Detaches and frees a VF mediator session, unprovisioning its VMMU mapping.
///
/// # Safety
/// Caller holds the vGPU bridge lock and passes a valid `vf_handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_detach_vf(vf_handle: i32) -> i32 {
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
        return ENODEV;
    };
    #[cfg(not(nv_rs_edu_guest))]
    {
        let _ = crate::gsp_bringup::unprovision_vf_vmmu(slot.pf_gpu_id, slot.gfid);
    }
    let ptr = slot.session.cast::<c_void>();
    let sd_ptr = slot.static_data.cast::<c_void>();
    let gr_ptr = slot.gr_static.cast::<c_void>();
    slot.in_use = false;
    slot.blobs_ready = false;
    slot.cb_ctx = ptr::null_mut();
    slot.session = ptr::null_mut();
    slot.static_data = ptr::null_mut();
    slot.gr_static = ptr::null_mut();
    unsafe {
        if !sd_ptr.is_null() {
            nv_rs_vgpu_kvfree(sd_ptr);
        }
        if !gr_ptr.is_null() {
            nv_rs_vgpu_kvfree(gr_ptr);
        }
        if !ptr.is_null() {
            nv_rs_vgpu_kvfree(ptr);
        }
    }
    0
}

/// Traps a VF BAR0 read of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the vGPU bridge lock and passes a valid non-null `val_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_read(
    vf_handle: i32,
    offset: u64,
    size: u32,
    val_out: *mut u64,
) -> i32 {
    if val_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
        return ENODEV;
    };
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    let val = match size {
        1 | 2 | 4 => {
            let aligned = offset & !3u64;
            let shift = ((offset & 3) * 8) as u32;
            let w = session.bar0_read32_with_backend(aligned, &mut backend);
            let mask = match size {
                1 => 0xffu64,
                2 => 0xffffu64,
                _ => 0xffff_ffffu64,
            };
            ((w as u64) >> shift) & mask
        }
        8 => {
            let lo = session.bar0_read32_with_backend(offset, &mut backend) as u64;
            let hi = session.bar0_read32_with_backend(offset + 4, &mut backend) as u64;
            lo | (hi << 32)
        }
        _ => return EINVAL,
    };
    unsafe { ptr::write(val_out, val) };
    0
}

/// Traps a VF BAR0 write of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the vGPU bridge lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_write(
    vf_handle: i32,
    offset: u64,
    size: u32,
    val: u64,
) -> i32 {
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
        return ENODEV;
    };
    let session = unsafe { &mut *slot.session };
    let mut backend = KernelVgpuBackend::new(slot);
    let prev_rpc_calls = session.stats.rpc_calls;
    let prev_setup = session.setup_complete;
    let res = match size {
        1 | 2 => {
            let aligned = offset & !3u64;
            let shift = ((offset & 3) * 8) as u32;
            let mask = if size == 1 { 0xffu32 } else { 0xffffu32 } << shift;
            let cur = session.bar0_read32(aligned);
            let next = (cur & !mask) | (((val as u32) << shift) & mask);
            session.bar0_write32(aligned, next, &mut backend)
        }
        4 => session.bar0_write32(offset, val as u32, &mut backend),
        8 => session
            .bar0_write32(offset, val as u32, &mut backend)
            .and_then(|()| session.bar0_write32(offset + 4, (val >> 32) as u32, &mut backend)),
        _ => Err(EINVAL),
    };
    if session.setup_complete != prev_setup || offset == 0x0000_0f48 {
        let hw_b2 = backend.hw_bar0_read32(0x0000_0f48).unwrap_or(0xdead_beef);
        let hw_bs = backend.hw_bar0_read32(0x0000_0f50).unwrap_or(0xdead_beef);
        let mut probe = [0u8; 8];
        let fb_rc = backend.read_guest_fbmem(0, &mut probe).err().unwrap_or(0);
        let w0 = u32::from_le_bytes([probe[0], probe[1], probe[2], probe[3]]);
        let w1 = u32::from_le_bytes([probe[4], probe[5], probe[6], probe[7]]);
        unsafe {
            if session.setup_complete != prev_setup {
                nv_rs_vgpu_log_event(
                    1,
                    u32::from(session.setup_complete),
                    session.msg_buf_aperture as u32,
                    session.msg_buf_bar2_offset as u32,
                );
            }
            nv_rs_vgpu_log_event(5, session.bar2_block, hw_b2, hw_bs);
            nv_rs_vgpu_log_event(6, fb_rc as u32, w0, w1);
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
                nv_rs_vgpu_log_event(3, offset as u32, val as u32, e as u32);
            }
            e
        }
    }
}

/// Invokes a doorbell token directly on a VF mediator session.
///
/// # Safety
/// Caller holds the vGPU bridge lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_handle_doorbell(vf_handle: i32, token: u32) -> i32 {
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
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
/// Caller holds the vGPU bridge lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_inject_irq(vf_handle: i32, vector: u32) -> i32 {
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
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
/// Caller holds the vGPU bridge lock and passes valid non-null output pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar1_info(
    vf_handle: i32,
    offset_out: *mut u64,
    size_out: *mut u64,
) -> i32 {
    if offset_out.is_null() || size_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = (unsafe { slot_mut(vf_handle) }) else {
        return ENODEV;
    };
    let session = unsafe { &*slot.session };
    unsafe {
        ptr::write(offset_out, 0);
        ptr::write(size_out, session.profile.bar1_size_bytes);
    }
    0
}
