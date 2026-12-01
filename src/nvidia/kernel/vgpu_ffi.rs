//! Kernel FFI bridge for the vGPU-GSP mediator (`kernel-open/nvidia/vgpu_bridge.c`).
//!
//! Manages per-VF `VgpuSession` instances on the kernel heap (`kvzalloc`/`kvfree`) and
//! dispatches trapped VF BAR0 reads/writes and doorbells through [`VgpuSession`] and
//! either a live PF `GspRpcSession` (`gsp_bringup::forward_escape`) or a clean local
//! fallback when no live PF GSP session is attached.

use core::{ffi::c_void, mem, ptr};
use nv_rs_abi::NvStatus;
use nv_rs_core::vgpu_mediator::{rpc_result, VgpuHostBackend, VgpuSession, VgpuStaticProfile};

const MAX_VGPU_VFS: usize = 16;
const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const ENODEV: i32 = -19;
const EBUSY: i32 = -16;

extern "C" {
    fn nv_rs_vgpu_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_vgpu_kvfree(ptr: *mut c_void);
    fn nv_rs_vgpu_cb_dma_read(ctx: *mut c_void, gpa: u64, dst: *mut u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_dma_write(ctx: *mut c_void, gpa: u64, src: *const u8, len: usize) -> i32;
    fn nv_rs_vgpu_cb_inject_irq(ctx: *mut c_void, vector: u32);
}

#[repr(C)]
struct VgpuSlot {
    in_use: bool,
    pf_gpu_id: u32,
    cb_ctx: *mut c_void,
    session: *mut VgpuSession,
}

impl VgpuSlot {
    const fn empty() -> Self {
        Self {
            in_use: false,
            pf_gpu_id: 0,
            cb_ctx: ptr::null_mut(),
            session: ptr::null_mut(),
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
            return crate::gsp_bringup::forward_escape(
                pf_gpu_id,
                escape,
                true,
                top,
                params,
                &mut [],
            );
        }
    }
    None
}

struct KernelVgpuBackend {
    pf_gpu_id: u32,
    cb_ctx: *mut c_void,
}

impl KernelVgpuBackend {
    fn new(pf_gpu_id: u32, cb_ctx: *mut c_void) -> Self {
        Self { pf_gpu_id, cb_ctx }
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

    fn inject_irq(&mut self, vector: u32) {
        unsafe { nv_rs_vgpu_cb_inject_irq(self.cb_ctx, vector) };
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
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, 0x2b, &mut top, params) {
            return st.0;
        }
        rpc_result::SUCCESS
    }

    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> u32 {
        let mut top = [0u8; 0x10];
        wr_u32(&mut top, 0x00, client);
        wr_u32(&mut top, 0x04, parent);
        wr_u32(&mut top, 0x08, object);
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, 0x29, &mut top, &mut []) {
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
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, 0x2a, &mut top, params) {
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
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, 0x34, &mut top, &mut []) {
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
        if let Some(st) = forward_pf_escape(self.pf_gpu_id, 0x57, &mut top, &mut []) {
            *dma_offset = rd_u64(&top, 0x28);
            return st.0;
        }
        rpc_result::SUCCESS
    }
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
    let slots = &mut *ptr::addr_of_mut!(VGPU_SLOTS);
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
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_attach_vf(
    pf_gpu_id: u32,
    gfid: u32,
    vram_bytes: u64,
    boot42_override: u32,
    cb_ctx: *mut c_void,
) -> i32 {
    if cb_ctx.is_null() {
        return EINVAL;
    }
    let slots = &mut *ptr::addr_of_mut!(VGPU_SLOTS);
    let Some(idx) = slots.iter().position(|s| !s.in_use) else {
        return EBUSY;
    };
    let raw = nv_rs_vgpu_kvzalloc(mem::size_of::<VgpuSession>());
    if raw.is_null() {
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
    );
    (&mut *session_ptr).init_in_place(gfid, profile);

    slots[idx] = VgpuSlot {
        in_use: true,
        pf_gpu_id,
        cb_ctx,
        session: session_ptr,
    };
    idx as i32
}

/// Detaches and frees a VF mediator session.
///
/// # Safety
/// Caller holds the vGPU bridge lock and passes a valid `vf_handle`.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_detach_vf(vf_handle: i32) -> i32 {
    let Some(slot) = slot_mut(vf_handle) else {
        return ENODEV;
    };
    let ptr = slot.session.cast::<c_void>();
    slot.in_use = false;
    slot.cb_ctx = ptr::null_mut();
    slot.session = ptr::null_mut();
    if !ptr.is_null() {
        nv_rs_vgpu_kvfree(ptr);
    }
    0
}

/// Traps a VF BAR0 read of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the vGPU bridge lock and passes a valid non-null `val_out`.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_read(
    vf_handle: i32,
    offset: u64,
    size: u32,
    val_out: *mut u64,
) -> i32 {
    if val_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = slot_mut(vf_handle) else {
        return ENODEV;
    };
    let session = &mut *slot.session;
    let val = match size {
        1 | 2 | 4 => {
            let aligned = offset & !3u64;
            let shift = ((offset & 3) * 8) as u32;
            let w = session.bar0_read32(aligned);
            let mask = match size {
                1 => 0xffu64,
                2 => 0xffffu64,
                _ => 0xffff_ffffu64,
            };
            ((w as u64) >> shift) & mask
        }
        8 => {
            let lo = session.bar0_read32(offset) as u64;
            let hi = session.bar0_read32(offset + 4) as u64;
            lo | (hi << 32)
        }
        _ => return EINVAL,
    };
    ptr::write(val_out, val);
    0
}

/// Traps a VF BAR0 write of `size` bytes (`1`, `2`, `4`, or `8`) at `offset`.
///
/// # Safety
/// Caller holds the vGPU bridge lock.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar0_write(
    vf_handle: i32,
    offset: u64,
    size: u32,
    val: u64,
) -> i32 {
    let Some(slot) = slot_mut(vf_handle) else {
        return ENODEV;
    };
    let session = &mut *slot.session;
    let mut backend = KernelVgpuBackend::new(slot.pf_gpu_id, slot.cb_ctx);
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
    match res {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// Invokes a doorbell token directly on a VF mediator session.
///
/// # Safety
/// Caller holds the vGPU bridge lock.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_handle_doorbell(vf_handle: i32, token: u32) -> i32 {
    let Some(slot) = slot_mut(vf_handle) else {
        return ENODEV;
    };
    let session = &mut *slot.session;
    let mut backend = KernelVgpuBackend::new(slot.pf_gpu_id, slot.cb_ctx);
    match session.handle_doorbell(token, &mut backend) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// Reports the VF's configured BAR1 offset & size.
///
/// # Safety
/// Caller holds the vGPU bridge lock and passes valid non-null output pointers.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_vgpu_ffi_bar1_info(
    vf_handle: i32,
    offset_out: *mut u64,
    size_out: *mut u64,
) -> i32 {
    if offset_out.is_null() || size_out.is_null() {
        return EINVAL;
    }
    let Some(slot) = slot_mut(vf_handle) else {
        return ENODEV;
    };
    let session = &*slot.session;
    ptr::write(offset_out, 0);
    ptr::write(size_out, session.profile.bar1_size_bytes);
    0
}
