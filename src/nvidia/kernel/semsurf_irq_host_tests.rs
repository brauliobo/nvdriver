//! IRQ-capable host fixture tests for `NV_SEMAPHORE_SURFACE` (`0x00da`) completion delivery.
//!
//! Exercises the full production path without bypassing `arm_pgraph_irq`, `ga10x_events`, or
//! `nv_rs_gpu_events`:
//! - `BIND_CHANNEL` (`0x00da_0002`) -> `LiveEngine` / `LiveEnginePool::register_semsurf_notify`
//!   -> real IRQ callback installation (`GV100_OPS` / `CHAIN_OPS` / `GA10X_OPS`) and `nv_rs_irq_arm`
//! - Simulated hardware non-stall IRQ ingress -> installed `ops.top` -> `ops.thread` -> `post()`
//!   -> `nv_rs_rmapi_engine_events` -> real `nv_rs_gpu_events` -> `semsurf_event_callback`
//!   -> waiter notification via `KernelOs` (`nv_rs_rmapi_file_post`)
//! - Final `UNBIND_CHANNEL` (`0x00da_0006`) -> `unregister_semsurf_notify` -> subsequent IRQ
//!   ingress enters `nv_rs_gpu_events` without waking waiters
//! - Failed IRQ setup / disabled events / unmapped slots / Maxwell & Pascal rejection with clean
//!   subscription rollback
//! - `on_gsp_gpu_teardown` retiring unsatisfied auto-update waiters & releasing atomic pins

use core::ffi::c_void;
use core::ptr;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::vec::Vec;

use crate::irq::{IrqCallbacks, WAKE_THREAD};
use crate::rmapi_engine::{set_cold_irq_handle, EngineArchMode, SEMSURF_ENGINE_NONSTALL_SLOT_MASK};
use crate::rmapi_node::memory_os::KernelOs;
use crate::rmapi_node::{
    on_gsp_gpu_teardown, test_live_engines_mut, test_rmapi_node_ptr, test_set_rmapi_node_ptr, Node,
};
use nv_rs_core::gpu::legacy_hal::chip::ChipId;
use nv_rs_core::rmapi::channel::Engine;
use nv_rs_core::rmapi::status;

#[derive(Clone, Copy)]
struct BoundIrq {
    ops: IrqCallbacks,
    ctx: usize,
    armed: bool,
    arm_count: u32,
    quiesce_count: u32,
}

struct MockHwState {
    live_pci_irq: bool,
    ga10x_events_enabled: bool,
    fail_irq_prepare: i32,
    fail_irq_bind: i32,
    fail_irq_arm: i32,
    regs: BTreeMap<(usize, u64), u32>,
    irqs: BTreeMap<usize, BoundIrq>,
    next_irq_handle: usize,
    engine_event_calls: Vec<(u32, u32)>,
    events_later_calls: u32,
    // Mock KernelOs backing store & telemetry
    next_token: u64,
    pages: BTreeMap<u64, Vec<u8>>,
    atomic_pins: BTreeMap<u64, usize>,
    posted_files: Vec<u64>,
    allocs: BTreeMap<usize, std::alloc::Layout>,
}

impl MockHwState {
    fn new() -> Self {
        Self {
            live_pci_irq: false,
            ga10x_events_enabled: true,
            fail_irq_prepare: 0,
            fail_irq_bind: 0,
            fail_irq_arm: 0,
            regs: BTreeMap::new(),
            irqs: BTreeMap::new(),
            next_irq_handle: 0x4000,
            engine_event_calls: Vec::new(),
            events_later_calls: 0,
            next_token: 1,
            pages: BTreeMap::new(),
            atomic_pins: BTreeMap::new(),
            posted_files: Vec::new(),
            allocs: BTreeMap::new(),
        }
    }

    fn reset(&mut self) {
        self.live_pci_irq = false;
        self.ga10x_events_enabled = true;
        self.fail_irq_prepare = 0;
        self.fail_irq_bind = 0;
        self.fail_irq_arm = 0;
        self.regs.clear();
        self.irqs.clear();
        self.next_irq_handle = 0x4000;
        self.engine_event_calls.clear();
        self.events_later_calls = 0;
        self.next_token = 1;
        self.pages.clear();
        self.atomic_pins.clear();
        self.posted_files.clear();
    }
}

static HW: OnceLock<Mutex<MockHwState>> = OnceLock::new();
static TEST_SERIAL: OnceLock<Mutex<()>> = OnceLock::new();

fn hw() -> &'static Mutex<MockHwState> {
    HW.get_or_init(|| Mutex::new(MockHwState::new()))
}

fn lock_test_serial() -> std::sync::MutexGuard<'static, ()> {
    TEST_SERIAL
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// ---- Mock C-ABI kernel bridges for host test execution ----

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_live_pci_irq() -> bool {
    hw().lock().unwrap().live_pci_irq
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_events_enabled() -> bool {
    hw().lock().unwrap().ga10x_events_enabled
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_irq_prepare(
    _pci: *mut c_void,
    _allowed: u32,
    _max_vectors: u32,
    ops: *const IrqCallbacks,
    ctx: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    let mut s = hw().lock().unwrap();
    if s.fail_irq_prepare != 0 {
        return s.fail_irq_prepare;
    }
    if ops.is_null() || out.is_null() {
        return -22;
    }
    let handle = s.next_irq_handle;
    s.next_irq_handle += 0x10;
    let cb = unsafe { *ops };
    s.irqs.insert(
        handle,
        BoundIrq {
            ops: cb,
            ctx: ctx as usize,
            armed: false,
            arm_count: 0,
            quiesce_count: 0,
        },
    );
    drop(s);
    let rc = unsafe { (cb.mask)(ctx) };
    if rc != 0 {
        hw().lock().unwrap().irqs.remove(&handle);
        return rc;
    }
    unsafe { *out = handle as *mut c_void };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_irq_bind(
    irq: *mut c_void,
    ops: *const IrqCallbacks,
    ctx: *mut c_void,
) -> i32 {
    if irq.is_null() || ops.is_null() {
        return -22;
    }
    let mut s = hw().lock().unwrap();
    if s.fail_irq_bind != 0 {
        return s.fail_irq_bind;
    }
    let key = irq as usize;
    if s.irqs.contains_key(&key) {
        return -16; // -EBUSY (matches irq_adapter.c when already bound)
    }
    let cb = unsafe { *ops };
    s.irqs.insert(
        key,
        BoundIrq {
            ops: cb,
            ctx: ctx as usize,
            armed: false,
            arm_count: 0,
            quiesce_count: 0,
        },
    );
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_irq_arm(irq: *mut c_void) -> i32 {
    if irq.is_null() {
        return -22;
    }
    let (cb, ctx) = {
        let mut s = hw().lock().unwrap();
        if s.fail_irq_arm != 0 {
            return s.fail_irq_arm;
        }
        let Some(entry) = s.irqs.get_mut(&(irq as usize)) else {
            return -22;
        };
        if entry.armed {
            return -16; // -EBUSY
        }
        (entry.ops, entry.ctx as *mut c_void)
    };
    let rc = unsafe { (cb.unmask)(ctx) };
    if rc != 0 {
        let _ = unsafe { (cb.mask)(ctx) };
        return rc;
    }
    let mut s = hw().lock().unwrap();
    if let Some(entry) = s.irqs.get_mut(&(irq as usize)) {
        entry.armed = true;
        entry.arm_count += 1;
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32 {
    if irq.is_null() {
        return -22;
    }
    let entry = {
        let mut s = hw().lock().unwrap();
        let Some(e) = s.irqs.get_mut(&(irq as usize)) else {
            return 0;
        };
        e.armed = false;
        e.quiesce_count += 1;
        (e.ops, e.ctx as *mut c_void)
    };
    unsafe { (entry.0.mask)(entry.1) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_irq_close(irq: *mut c_void) -> i32 {
    if irq.is_null() {
        return -22;
    }
    let entry = hw().lock().unwrap().irqs.remove(&(irq as usize));
    if let Some(e) = entry {
        let _ = unsafe { (e.ops.mask)(e.ctx as *mut c_void) };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32 {
    unsafe { nv_rs_pci_read32_irq(pci, offset, value) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32 {
    unsafe { nv_rs_pci_write32_irq(pci, offset, value) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_read32_irq(
    pci: *mut c_void,
    offset: u64,
    value: *mut u32,
) -> i32 {
    if pci.is_null() || value.is_null() {
        return -22;
    }
    let s = hw().lock().unwrap();
    let v = s.regs.get(&(pci as usize, offset)).copied().unwrap_or(0);
    unsafe { *value = v };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32 {
    if pci.is_null() {
        return -22;
    }
    let mut s = hw().lock().unwrap();
    let key = (pci as usize, offset);
    // Model hardware W1C / enable-set / enable-clear semantics for GV100 & GA10x interrupt regs.
    if offset == 0x40_0120
        || (0x10_4410..=0x10_4810).contains(&offset) && ((offset - 0x10_4410) % 0x80 == 0)
    {
        let cur = s.regs.get(&key).copied().unwrap_or(0);
        s.regs.insert(key, cur & !value);
    } else if (0xb8_1000..0xb8_1200).contains(&offset) {
        // GA10x INTR LEAF W1C clear
        let cur = s.regs.get(&key).copied().unwrap_or(0);
        s.regs.insert(key, cur & !value);
    } else if offset == 0x164 {
        // GV100 PMC_INTR_EN_SET_NONSTALL
        let cur = s.regs.get(&key).copied().unwrap_or(0);
        s.regs.insert(key, cur | value);
    } else if offset == 0x184 {
        // GV100 PMC_INTR_EN_CLEAR_NONSTALL
        let en_key = (pci as usize, 0x164);
        let cur = s.regs.get(&en_key).copied().unwrap_or(0);
        s.regs.insert(en_key, cur & !value);
        s.regs.insert(key, value);
    } else {
        s.regs.insert(key, value);
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_engine_events(gpu: u32, mask: u32) -> i32 {
    hw().lock().unwrap().engine_event_calls.push((gpu, mask));
    let node_ptr = unsafe { test_rmapi_node_ptr() };
    if node_ptr.is_null() {
        return 0;
    }
    // Call the REAL production `nv_rs_gpu_events` FFI entrypoint!
    unsafe { crate::gsp_route::nv_rs_gpu_events(node_ptr.cast(), gpu, mask) as i32 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_engine_events_later() {
    hw().lock().unwrap().events_later_calls += 1;
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_engine_events_now() {
    hw().lock().unwrap().events_later_calls += 1;
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_bringup_note(_pci: *mut c_void, _code: u32, _value: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_os_busy_us(_microseconds: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_os_schedule_tick() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_note(
    _pci: *mut c_void,
    _what: *const u8,
    _a: u64,
    _b: u64,
    _c: u64,
    _d: u64,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_error(
    _pci: *mut c_void,
    _what: *const u8,
    _a: u64,
    _b: u64,
    _c: u64,
    _d: u64,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_sleep_us(_microseconds: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_us(_microseconds: u32) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_kvzalloc(size: usize) -> *mut c_void {
    let sz = size.max(1);
    let layout = std::alloc::Layout::from_size_align(sz, 16).unwrap();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if !ptr.is_null() {
        hw().lock().unwrap().allocs.insert(ptr as usize, layout);
    }
    ptr.cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_kvfree(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let layout = hw().lock().unwrap().allocs.remove(&(ptr as usize));
    if let Some(layout) = layout {
        unsafe { std::alloc::dealloc(ptr.cast(), layout) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_alloc_pages(
    count: u64,
    page: u64,
    _contiguous: bool,
    _cache: u32,
    token: *mut u64,
) -> u32 {
    let mut s = hw().lock().unwrap();
    let tok = s.next_token;
    s.next_token += 1;
    let bytes = count.saturating_mul(page) as usize;
    s.pages.insert(tok, std::vec![0u8; bytes]);
    unsafe { *token = tok };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_free_pages(token: u64) {
    hw().lock().unwrap().pages.remove(&token);
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_retain_pages(_token: u64) -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_release_retained(_token: u64) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_lock_user_pages(
    _address: u64,
    _count: u64,
    _writable: bool,
    _token: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_unlock_user_pages(_token: u64) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_kernel_map(_token: u64, _size: u64) -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_kernel_address(_token: u64) -> u64 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_kernel_unmap(_token: u64) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_user_map(
    _token: u64,
    _page_index: u64,
    _page_offset: u32,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_match_offset(
    _token: u64,
    _address: u64,
    _page_index: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_add_context(
    _descriptor: i32,
    _protection: u32,
    _token: u64,
    _page_index: u64,
    _caching: u32,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_map_register(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _write_only: bool,
    _descriptor: i32,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_map_doorbell(
    _gpu: u32,
    _offset: u64,
    _length: u64,
    _descriptor: i32,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_map_video(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _descriptor: i32,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_map_video_scatter(
    _gpu_id: u32,
    _bar1_base: u64,
    _extents: *const nv_rs_core::rmapi::memory::Extent,
    _count: usize,
    _descriptor: i32,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_map_va(
    _token: u64,
    _offset: u64,
    _length: u64,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_map_register(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_map_video(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _address: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_kernel_unmap_video(_address: u64) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_video_phys(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _phys_out: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_read_u64(
    token: u64,
    offset: u64,
    val_out: *mut u64,
) -> u32 {
    unsafe { nv_rs_rmapi_os_kernel_read_u64_status(0, token, offset, val_out) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_read_u64_status(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    val_out: *mut u64,
) -> u32 {
    let s = hw().lock().unwrap();
    let Some(buf) = s.pages.get(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    let Some(slice) = buf.get(off..off + 8) else {
        return status::INVALID_ARGUMENT.0;
    };
    unsafe { *val_out = u64::from_le_bytes(slice.try_into().unwrap()) };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_read_u32_status(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    val_out: *mut u32,
) -> u32 {
    let s = hw().lock().unwrap();
    let Some(buf) = s.pages.get(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    let Some(slice) = buf.get(off..off + 4) else {
        return status::INVALID_ARGUMENT.0;
    };
    unsafe { *val_out = u32::from_le_bytes(slice.try_into().unwrap()) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_kernel_unmap_io(_address: u64) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_map_pascal_userd(
    _gpu_id: u32,
    _offset: u64,
    _length: u64,
    _descriptor: i32,
    _owner: u64,
    _block: u32,
    _address: *mut u64,
    _cookie: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_unmap_pascal_userd(_cookie: u64) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_write(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    bytes: *const u8,
    length: usize,
) -> u32 {
    let mut s = hw().lock().unwrap();
    let Some(buf) = s.pages.get_mut(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    if off.checked_add(length).is_none_or(|end| end > buf.len()) {
        return status::INVALID_ARGUMENT.0;
    }
    let src = unsafe { core::slice::from_raw_parts(bytes, length) };
    buf[off..off + length].copy_from_slice(src);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_read(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    bytes: *mut u8,
    length: usize,
) -> u32 {
    let s = hw().lock().unwrap();
    let Some(buf) = s.pages.get(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    if off.checked_add(length).is_none_or(|end| end > buf.len()) {
        return status::INVALID_ARGUMENT.0;
    }
    let dst = unsafe { core::slice::from_raw_parts_mut(bytes, length) };
    dst.copy_from_slice(&buf[off..off + length]);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_mem_check_atomic(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    length: u64,
) -> u32 {
    let s = hw().lock().unwrap();
    let Some(buf) = s.pages.get(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    if (offset as usize)
        .checked_add(length as usize)
        .is_none_or(|end| end > buf.len())
    {
        return status::INVALID_ARGUMENT.0;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_mem_pin_atomic(
    gpu_id: u32,
    token: u64,
    offset: u64,
    length: u64,
) -> u32 {
    let st = nv_rs_rmapi_os_mem_check_atomic(gpu_id, token, offset, length);
    if st != 0 {
        return st;
    }
    let mut s = hw().lock().unwrap();
    *s.atomic_pins.entry(token).or_insert(0) += 1;
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_mem_unpin_atomic(token: u64) {
    let mut s = hw().lock().unwrap();
    if let Some(cnt) = s.atomic_pins.get_mut(&token) {
        *cnt = cnt.saturating_sub(1);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_cmpxchg_u64(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    expected: u64,
    desired: u64,
    prev_out: *mut u64,
) -> u32 {
    let mut s = hw().lock().unwrap();
    let Some(buf) = s.pages.get_mut(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    if off + 8 > buf.len() {
        return status::INVALID_ARGUMENT.0;
    }
    let cur = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
    if cur == expected {
        buf[off..off + 8].copy_from_slice(&desired.to_le_bytes());
    }
    unsafe { *prev_out = cur };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_kernel_cmpxchg_u32(
    _gpu_id: u32,
    token: u64,
    offset: u64,
    expected: u32,
    desired: u32,
    prev_out: *mut u32,
) -> u32 {
    let mut s = hw().lock().unwrap();
    let Some(buf) = s.pages.get_mut(&token) else {
        return status::OBJECT_NOT_FOUND.0;
    };
    let off = offset as usize;
    if off + 4 > buf.len() {
        return status::INVALID_ARGUMENT.0;
    }
    let cur = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    if cur == expected {
        buf[off..off + 4].copy_from_slice(&desired.to_le_bytes());
    }
    unsafe { *prev_out = cur };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_page_dma(
    _gpu_id: u32,
    _token: u64,
    _page_index: u64,
    _dma_out: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_flush_gpu_cache() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_ctl_fd_owner(_descriptor: i32) -> u64 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_pages_uc(_pages: *mut c_void, _count: u64) -> bool {
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_os_pages_wb(_pages: *mut c_void, _count: u64) -> bool {
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_file_post(owner: u64) {
    hw().lock().unwrap().posted_files.push(owner);
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_userd_block_available(_gpu: u32, _block: u32, _owner: u64) -> bool {
    false
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_map(_pci: *mut c_void, _offset: u64, _bytes: u64) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_unmap(_pci: *mut c_void) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_bar1_read32(
    _pci: *mut c_void,
    _offset: u64,
    _value: *mut u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_write32(_pci: *mut c_void, _offset: u64, _value: u32) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_bar1_bytes(_pci: *mut c_void, _bytes: *mut u64) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_alloc_fault_ring(
    _gpu_id: u32,
    _dma_out: *mut u64,
    _cpu_out: *mut *mut c_void,
    _dev_out: *mut *mut c_void,
    _entries_out: *mut u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_free_fault_ring(
    _dev_ptr: *mut c_void,
    _cpu_ptr: *mut c_void,
    _dma_addr: u64,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_fault_poll_start() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_fault_poll_stop() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_runtime_request_gr_reset(_pci: *mut c_void) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_runtime_request_hshub_update(
    _pci: *mut c_void,
    _cfg0: u32,
    _cfg1: u32,
    _cfg2: u32,
    _cfg6: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvlink_link_log(
    _gpu_a: u32,
    _link_a: u32,
    _gpu_b: u32,
    _link_b: u32,
    _state_a: u32,
    _state_b: u32,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_nvlink_hshub_log(
    _gpu_id: u32,
    _peer_id: u32,
    _link_mask: u32,
    _cfg0: u32,
    _cfg1: u32,
    _cfg2: u32,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_gsp_enabled() -> bool {
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_gpu_id(_pci: *mut c_void) -> u32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_dsn(_pci: *mut c_void) -> u64 {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_ga10x_pci_info(
    _pci: *mut c_void,
    _info: *mut crate::ga10x_gsp::PciInfo,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_ga10x_link_caps(_pci: *mut c_void, _gpu: *mut u32, _root: *mut u32) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_runtime_park(_pci: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rm_api_lock() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rm_api_unlock() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_node_lock() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_node_unlock() {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_clock_monotonic_ns() -> u64 {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void {
    unsafe { nv_rs_rmapi_kvzalloc(bytes) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_clock_store_free(ptr: *mut c_void) -> i32 {
    unsafe { nv_rs_rmapi_kvfree(ptr) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_dma_context_leaked(_ctx: *mut c_void) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_read(
    _ctx: *mut c_void,
    _backing: *const c_void,
    _offset: u64,
    _dst: *mut u8,
    _bytes: u64,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_write(
    _ctx: *mut c_void,
    _backing: *const c_void,
    _offset: u64,
    _src: *const u8,
    _bytes: u64,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_read_word(
    _ctx: *mut c_void,
    _b: *const c_void,
    _m: *const c_void,
    _offset: u64,
    _value: *mut u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_write_word(
    _ctx: *mut c_void,
    _b: *const c_void,
    _m: *const c_void,
    _offset: u64,
    _value: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_bar0_fill32(
    _pci: *mut c_void,
    _offset: u64,
    _value: u32,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_bar0_write_vram_ptes(
    _pci: *mut c_void,
    _offset: u64,
    _phys_start: u64,
    _step_bytes: u64,
    _flags: u64,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_ga10x_bar0_write_sysmem_ptes(
    _pci: *mut c_void,
    _offset: u64,
    _dmas: *const u64,
    _flags: u64,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_route_trace() -> bool {
    false
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_ga10x_text(
    _pci: *mut c_void,
    _what: *const u8,
    _a: u32,
    _b: u32,
    _c: u32,
    _text: *const u8,
    _len: u32,
) {
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_os_sleep_us(_us: u32) {}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_zero(_pci: *mut c_void, _offset: u64, _bytes: u64) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_wc_fill32(
    _pci: *mut c_void,
    _rel_off: u64,
    _value: u32,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_bar1_wc_read64(
    _pci: *mut c_void,
    _rel_off: u64,
    _value: *mut u64,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_wc_write64(_pci: *mut c_void, _rel_off: u64, _value: u64) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pci_bar1_wc_write_vram_ptes(
    _pci: *mut c_void,
    _rel_off: u64,
    _phys_start: u64,
    _step_bytes: u64,
    _flags: u64,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_pci_bar1_wc_write_sysmem_ptes(
    _pci: *mut c_void,
    _rel_off: u64,
    _dmas: *const u64,
    _flags: u64,
    _count: u32,
) -> i32 {
    -19
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_os_page_dma_batch(
    _gpu_id: u32,
    _token: u64,
    _start_page: u64,
    _count: u64,
    _dmas_out: *mut u64,
) -> u32 {
    status::NOT_SUPPORTED.0
}

// ---- Test helpers ----

fn make_gpu(minor: u32, gpu_id: u32, boot0: u32, dev_id: u16) -> nv_rs_core::rmapi::system::Gpu {
    nv_rs_core::rmapi::system::Gpu {
        card: nv_rs_abi::CardInfo {
            valid: 0,
            pci_info: nv_rs_abi::PciInfo {
                domain: 0,
                bus: ((gpu_id >> 8) & 0xff) as u8,
                slot: (gpu_id & 0xff) as u8,
                function: 0,
                vendor_id: 0x10de,
                device_id: dev_id,
            },
            gpu_id,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x4_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(nv_rs_core::rmapi::gpu::GpuFacts::new(
            boot0,
            (u32::from(dev_id) << 16) | 0x10de,
            0x1249_10de,
            0xa1,
        )),
        opens: 0,
    }
}

fn exec_rm_escape(
    node: &mut Node,
    eng: &mut dyn Engine,
    caller: nv_rs_core::rmapi::server::Caller,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> u32 {
    let call = nv_rs_core::rmapi::node::Call {
        caller,
        escape,
        control_node: true,
    };
    let mut writes = nv_rs_core::rmapi::client::UserWrites::default();
    let rc = match node.prepare(&call, top) {
        nv_rs_core::rmapi::node::Step::Finish(rc) => rc,
        nv_rs_core::rmapi::node::Step::Copy { len, .. } => node.execute_full(
            &mut KernelOs,
            eng,
            &call,
            top,
            &mut params[..len],
            &mut [],
            &mut writes,
        ),
    };
    assert_eq!(rc, 0);
    match escape {
        nv_rs_core::rmapi::escape::RM_ALLOC => u32::from_le_bytes(top[40..44].try_into().unwrap()),
        nv_rs_core::rmapi::escape::RM_CONTROL => {
            u32::from_le_bytes(top[28..32].try_into().unwrap())
        }
        0xce => u32::from_le_bytes(top[12..16].try_into().unwrap()),
        _ => 0,
    }
}

fn alloc_obj(
    node: &mut Node,
    eng: &mut dyn Engine,
    caller: nv_rs_core::rmapi::server::Caller,
    client: u32,
    parent: u32,
    handle: u32,
    class: u32,
    params: &mut [u8],
) -> (u32, u32) {
    let mut top = [0u8; 0x30];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&parent.to_le_bytes());
    top[8..12].copy_from_slice(&handle.to_le_bytes());
    top[12..16].copy_from_slice(&class.to_le_bytes());
    if !params.is_empty() {
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    }
    let st = exec_rm_escape(
        node,
        eng,
        caller,
        nv_rs_core::rmapi::escape::RM_ALLOC,
        &mut top,
        params,
    );
    let out_h = u32::from_le_bytes(top[8..12].try_into().unwrap());
    (st, out_h)
}

fn rm_ctrl(
    node: &mut Node,
    eng: &mut dyn Engine,
    caller: nv_rs_core::rmapi::server::Caller,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> u32 {
    let mut top = [0u8; 32];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&object.to_le_bytes());
    top[8..12].copy_from_slice(&cmd.to_le_bytes());
    if !params.is_empty() {
        top[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    }
    exec_rm_escape(
        node,
        eng,
        caller,
        nv_rs_core::rmapi::escape::RM_CONTROL,
        &mut top,
        params,
    )
}

fn write_mem_u64(token: u64, offset: usize, val: u64) {
    let mut s = hw().lock().unwrap();
    let buf = s.pages.get_mut(&token).expect("valid sysmem token");
    buf[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
}

fn active_atomic_pins(token: u64) -> usize {
    hw().lock()
        .unwrap()
        .atomic_pins
        .get(&token)
        .copied()
        .unwrap_or(0)
}

/// Programs a GV100 `NV_PTOP_DEVICE_INFO` table (`0x22700..`) with GR0 (`intr = gr_bit`) and
/// each `(ce_inst, intr_bit)` in `ces`.
fn program_gv100_ptop(pci: *mut c_void, gr_bit: u32, ces: &[(u32, u32)]) {
    let mut s = hw().lock().unwrap();
    let p = pci as usize;
    let mut i = 0u64;
    // GR0: kind=0 (type=3, chained), data with intr=gr_bit (type=2, terminal)
    s.regs
        .insert((p, 0x2_2700 + 4 * i), 0x8000_0000 | 3 | (0 << 2));
    i += 1;
    s.regs
        .insert((p, 0x2_2700 + 4 * i), 2 | 8 | ((gr_bit & 0x1f) << 15));
    i += 1;
    for &(inst, bit) in ces {
        // CE: kind=0x13 (type=3, chained), inst (type=1, chained), intr (type=2, terminal)
        s.regs
            .insert((p, 0x2_2700 + 4 * i), 0x8000_0000 | 3 | (0x13 << 2));
        i += 1;
        s.regs.insert(
            (p, 0x2_2700 + 4 * i),
            0x8000_0000 | 1 | ((inst & 0xf) << 26),
        );
        i += 1;
        s.regs
            .insert((p, 0x2_2700 + 4 * i), 2 | 8 | ((bit & 0x1f) << 15));
        i += 1;
    }
}

/// Simulates a hardware IRQ firing on `irq_handle`: runs installed `ops.top` and (when
/// `WAKE_THREAD`) runs installed `ops.thread`.
fn fire_mock_irq(irq_handle: *mut c_void) -> u32 {
    let (cb, ctx, armed) = {
        let s = hw().lock().unwrap();
        let entry = s
            .irqs
            .get(&(irq_handle as usize))
            .copied()
            .expect("IRQ handle must be bound");
        (entry.ops, entry.ctx as *mut c_void, entry.armed)
    };
    assert!(armed, "IRQ handle must be armed before firing");
    let top_res = unsafe { (cb.top)(ctx, 0) };
    if top_res == WAKE_THREAD {
        unsafe { (cb.thread)(ctx, 0) };
    }
    top_res
}

fn setup_live_node_with_semsurf(
    gpu_id: u32,
    boot0: u32,
    dev_id: u16,
) -> (
    std::boxed::Box<Node>,
    nv_rs_core::rmapi::server::Caller,
    u32,
    u32,
    u32,
    u32,
    u64,
    u32,
) {
    use nv_rs_core::rmapi::channel::NoEngine;
    use nv_rs_core::rmapi::gpu::{CLASS_DEVICE, CLASS_SEMAPHORE_SURFACE, CLASS_SUBDEVICE};
    use nv_rs_core::rmapi::memory::{Backing, CLASS_SYSTEM, PARAMS as MEM_PARAMS};

    let mut node = std::boxed::Box::new(Node::new());
    node.gpus.add(make_gpu(0, gpu_id, boot0, dev_id)).unwrap();
    node.gpu_open(0).unwrap();
    let caller = nv_rs_core::rmapi::server::Caller {
        owner: 0x7777,
        pid: 42,
        admin: true,
        gpu_access: 1,
        pinned: false,
    };
    let mut no_eng = NoEngine;
    let (st, cl) = alloc_obj(&mut node, &mut no_eng, caller, 0, 0, 0, 0, &mut []);
    assert_eq!(st, 0);

    let mut dev_p = [0u8; 56];
    dev_p[4..8].copy_from_slice(&cl.to_le_bytes());
    let (st, dev) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller,
        cl,
        cl,
        0x0001_0001,
        CLASS_DEVICE,
        &mut dev_p,
    );
    assert_eq!(st, 0);

    let mut sub_p = [0u8; 4];
    let (st, sub) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller,
        cl,
        dev,
        0x0002_0001,
        CLASS_SUBDEVICE,
        &mut sub_p,
    );
    assert_eq!(st, 0);

    let mut mem_p = [0u8; MEM_PARAMS];
    mem_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    mem_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes()); // LOCATION_PCI
    mem_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
    let h_mem = 0x3e01u32;
    let (st, _) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller,
        cl,
        dev,
        h_mem,
        CLASS_SYSTEM,
        &mut mem_p,
    );
    assert_eq!(st, 0);
    let mem_tok = match node.classes.memory.find(cl, h_mem).unwrap().backing {
        Backing::System { pages, .. } => pages,
        _ => panic!("expected system memory backing"),
    };

    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&h_mem.to_le_bytes());
    let h_ss = 0xda01u32;
    let (st, _) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller,
        cl,
        sub,
        h_ss,
        CLASS_SEMAPHORE_SURFACE,
        &mut ss_p,
    );
    assert_eq!(st, 0);

    let ev_fd = 99u32;
    let mut ev_top = [0u8; 16];
    ev_top[0..4].copy_from_slice(&cl.to_le_bytes());
    ev_top[4..8].copy_from_slice(&dev.to_le_bytes());
    ev_top[8..12].copy_from_slice(&ev_fd.to_le_bytes());
    assert_eq!(
        exec_rm_escape(&mut node, &mut no_eng, caller, 0xce, &mut ev_top, &mut []),
        0
    );

    let (ch1, ch2) = (0x6f01u32, 0x6f02u32);
    assert_eq!(
        node.classes.insert_gsp_placeholder(cl, ch1, dev, 0xc36f),
        status::OK
    );
    assert_eq!(
        node.classes.insert_gsp_placeholder(cl, ch2, dev, 0xc36f),
        status::OK
    );

    (node, caller, cl, h_ss, ch1, ch2, mem_tok, ev_fd)
}

#[test]
fn gv100_bind_irq_ingress_nv_rs_gpu_events_waiter_wakeup_unbind_and_rollback() {
    let _guard = lock_test_serial();
    hw().lock().unwrap().reset();

    let gpu_id = 0xb300u32;
    let mock_pci = 0x1000_b300usize as *mut c_void;
    let mock_irq = 0x2000_b300usize as *mut c_void;

    let (mut node, caller, cl, h_ss, ch1, ch2, mem_tok, ev_fd) =
        setup_live_node_with_semsurf(gpu_id, 0x1400_00a1, 0x1db5);
    unsafe { test_set_rmapi_node_ptr(&mut *node) };

    let pool = unsafe { test_live_engines_mut() };
    pool.clear_and_free();
    {
        let eng = pool.test_engine_mut(0);
        eng.active = true;
        eng.gpu_id = gpu_id;
        eng.arch_mode = EngineArchMode::VoltaGv100;
        eng.pci = mock_pci;
    }

    // Program GV100 PTOP with GR0 (PMC non-stall bit 12) and CE0 (PMC non-stall bit 22).
    program_gv100_ptop(mock_pci, 12, &[(0, 22)]);

    // 1. Missing cold IRQ handle -> BIND_CHANNEL MUST fail and roll back subscription.
    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x0cu32.to_le_bytes()); // GR0
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 0);

    // Register cold IRQ handle, but inject `nv_rs_irq_arm` failure (-EIO).
    set_cold_irq_handle(mock_pci, mock_irq);
    hw().lock().unwrap().fail_irq_arm = -5;
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 0);
    assert!(pool.test_engine_mut(0).irq_handle.is_null());

    // 2. Allow IRQ arm to succeed: BIND_CHANNEL ch1 -> [0x0c (GR0), 0x17 (CE0)] installs
    //    `GV100_OPS` via `arm_pgraph_irq` -> `gv100_alone` and enables PMC non-stall bits 12|22.
    hw().lock().unwrap().fail_irq_arm = 0;
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x0cu32.to_le_bytes()); // GR0 (slot 0)
    bind[12..16].copy_from_slice(&0x17u32.to_le_bytes()); // CE0 (slot 1)
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::OK.0
    );
    assert_eq!(pool.test_engine_mut(0).irq_handle, mock_irq);
    assert_eq!(
        pool.semsurf_subscribed_slot_mask(gpu_id),
        (1u32 << 0) | (1u32 << 1)
    );
    assert_eq!(
        hw().lock()
            .unwrap()
            .regs
            .get(&(mock_pci as usize, 0x164))
            .copied(),
        Some((1u32 << 12) | (1u32 << 22)),
        "gv100_alone unmask_hw must enable GR0|CE0 non-stall PMC bits"
    );

    // Unmapped CE5 (0x1c -> slot 6, absent in PTOP) and out-of-range CE9 (0x20 -> slot 10)
    // MUST be rejected with NOT_SUPPORTED and leave existing subscriptions unchanged.
    bind[0..4].copy_from_slice(&ch2.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x1cu32.to_le_bytes()); // CE5
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::NOT_SUPPORTED.0
    );
    bind[8..12].copy_from_slice(&0x20u32.to_le_bytes()); // CE9
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        pool.semsurf_subscribed_slot_mask(gpu_id),
        (1u32 << 0) | (1u32 << 1)
    );

    // 3. Register waiter (wait_val = 42) and advance semaphore counter to 42.
    let mut wait_p = [0u8; 32];
    wait_p[8..16].copy_from_slice(&42u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&u64::from(ev_fd).to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0003, &mut wait_p),
        status::OK.0
    );
    write_mem_u64(mem_tok, 0, 42);

    // 4. Simulate hardware CE0 non-stall IRQ ingress:
    //    `PMC_INTR_NONSTALL (0x104) = 1 << 22`, `CE0_INTR_STATUS (0x104410) = 2`.
    //    `gv100_top` clears `0x104410`, re-arms MSI `0x88704`, queues slot 1, returns WAKE_THREAD;
    //    `gv100_thread` -> `post()` -> `nv_rs_rmapi_engine_events` -> real `nv_rs_gpu_events`
    //    -> `semsurf_event_callback` -> wakes waiter (`nv_rs_rmapi_file_post(caller.owner)`).
    {
        let mut s = hw().lock().unwrap();
        s.regs.insert((mock_pci as usize, 0x104), 1u32 << 22);
        s.regs.insert((mock_pci as usize, 0x10_4410), 2);
    }
    assert_eq!(fire_mock_irq(mock_irq), WAKE_THREAD);
    {
        let s = hw().lock().unwrap();
        assert_eq!(
            s.regs.get(&(mock_pci as usize, 0x10_4410)).copied(),
            Some(0)
        );
        assert_eq!(s.engine_event_calls, std::vec![(gpu_id, 1u32 << 1)]);
        assert_eq!(s.posted_files, std::vec![caller.owner]);
    }
    assert!(!node.classes.has_semsurf_waiters());

    // 5. Final UNBIND_CHANNEL (`0x00da_0006`) for ch1 clears all subscriptions.
    //    Subsequent CE0+GR0 hardware IRQ ingress STILL enters `nv_rs_gpu_events`,
    //    but MUST NOT wake a newly registered waiter.
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x0cu32.to_le_bytes());
    bind[12..16].copy_from_slice(&0x17u32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0006, &mut bind),
        status::OK.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 0);

    hw().lock().unwrap().posted_files.clear();
    hw().lock().unwrap().engine_event_calls.clear();
    wait_p[8..16].copy_from_slice(&100u64.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0003, &mut wait_p),
        status::OK.0
    );
    write_mem_u64(mem_tok, 0, 100);
    {
        let mut s = hw().lock().unwrap();
        s.regs
            .insert((mock_pci as usize, 0x104), (1u32 << 12) | (1u32 << 22));
        s.regs.insert((mock_pci as usize, 0x40_0120), 2);
        s.regs.insert((mock_pci as usize, 0x10_4410), 2);
    }
    assert_eq!(fire_mock_irq(mock_irq), WAKE_THREAD);
    {
        let s = hw().lock().unwrap();
        assert_eq!(
            s.engine_event_calls,
            std::vec![(gpu_id, (1u32 << 0) | (1u32 << 1))]
        );
        assert!(
            s.posted_files.is_empty(),
            "post-unbind IRQ ingress must not wake semsurf waiters"
        );
    }
    assert!(node.classes.has_semsurf_waiters());

    // Cleanup GV100 IRQ owner state.
    pool.test_engine_mut(0).disarm_pgraph_irq();
    crate::ga10x_events::gv100_owner_closed(mock_irq);
    set_cold_irq_handle(mock_pci, ptr::null_mut());
    pool.clear_and_free();
    unsafe { test_set_rmapi_node_ptr(ptr::null_mut()) };
}

#[test]
fn gv100_chain_disabled_events_rollback_and_maxwell_pascal_rejection() {
    let _guard = lock_test_serial();
    hw().lock().unwrap().reset();

    let gpu_id = 0xb400u32;
    let mock_pci = 0x1000_b400usize as *mut c_void;
    let mock_irq = 0x2000_b400usize as *mut c_void;

    let (mut node, caller, cl, h_ss, ch1, _ch2, mem_tok, ev_fd) =
        setup_live_node_with_semsurf(gpu_id, 0x1400_00a1, 0x1db5);
    unsafe { test_set_rmapi_node_ptr(&mut *node) };

    let pool = unsafe { test_live_engines_mut() };
    pool.clear_and_free();
    {
        let eng = pool.test_engine_mut(0);
        eng.active = true;
        eng.gpu_id = gpu_id;
        eng.pci = mock_pci;
    }

    // 1. Maxwell (GM204) and Pascal (GP100): MUST reject CE, GR0, and HostAll with both
    //    `live_pci_irq=false` and `live_pci_irq=true` (no non-stall path into `nv_rs_gpu_events`).
    for arch in [
        EngineArchMode::Maxwell(ChipId::Gm204),
        EngineArchMode::Pascal(ChipId::Gp100),
    ] {
        pool.test_engine_mut(0).arch_mode = arch;
        for live_irq in [false, true] {
            hw().lock().unwrap().live_pci_irq = live_irq;
            for idx in [0x17u32, 0x0c, 0x23] {
                let mut bind = [0u8; 40];
                bind[0..4].copy_from_slice(&ch1.to_le_bytes());
                bind[4..8].copy_from_slice(&1u32.to_le_bytes());
                bind[8..12].copy_from_slice(&idx.to_le_bytes());
                assert_eq!(
                    rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
                    status::NOT_SUPPORTED.0,
                    "arch={arch:?} live_irq={live_irq} idx={idx:#x} must be rejected"
                );
                assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 0);
            }
        }
    }

    // 2. GV100 with `live_pci_irq=true` and `ga10x_events_enabled=false`:
    //    `gv100_chain` falls back to PGRAPH-only `LIVE_IRQ_OPS`, so non-stall completion
    //    interrupts are NOT installed. `BIND_CHANNEL` MUST reject and roll back!
    pool.test_engine_mut(0).arch_mode = EngineArchMode::VoltaGv100;
    program_gv100_ptop(mock_pci, 12, &[(0, 22)]);
    set_cold_irq_handle(mock_pci, mock_irq);
    {
        let mut s = hw().lock().unwrap();
        s.live_pci_irq = true;
        s.ga10x_events_enabled = false;
    }
    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x0cu32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 0);

    // 3. Re-bind with a fresh IRQ owner and `live_pci_irq=true` + `ga10x_events_enabled=true`:
    //    `gv100_chain` wraps `LIVE_IRQ_OPS` with `CHAIN_OPS`, and GR0 non-stall IRQ wakes waiter.
    pool.test_engine_mut(0).disarm_pgraph_irq();
    let mock_irq2 = 0x2000_b408usize as *mut c_void;
    set_cold_irq_handle(mock_pci, mock_irq2);
    hw().lock().unwrap().ga10x_events_enabled = true;
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0002, &mut bind),
        status::OK.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_id), 1u32 << 0);

    let mut wait_p = [0u8; 32];
    wait_p[8..16].copy_from_slice(&7u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&u64::from(ev_fd).to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss, 0x00da_0003, &mut wait_p),
        status::OK.0
    );
    write_mem_u64(mem_tok, 0, 7);
    {
        let mut s = hw().lock().unwrap();
        s.regs.insert((mock_pci as usize, 0x104), 1u32 << 12);
        s.regs.insert((mock_pci as usize, 0x40_0120), 2);
    }
    assert_eq!(fire_mock_irq(mock_irq2), WAKE_THREAD);
    assert_eq!(hw().lock().unwrap().posted_files, std::vec![caller.owner]);
    assert!(!node.classes.has_semsurf_waiters());

    pool.test_engine_mut(0).disarm_pgraph_irq();
    crate::ga10x_events::gv100_owner_closed(mock_irq);
    crate::ga10x_events::gv100_owner_closed(mock_irq2);
    set_cold_irq_handle(mock_pci, ptr::null_mut());
    pool.clear_and_free();
    unsafe { test_set_rmapi_node_ptr(ptr::null_mut()) };
}

#[test]
fn ga10x_bind_irq_ingress_nv_rs_gpu_events_unbind_and_teardown_waiter_retirement() {
    let _guard = lock_test_serial();
    hw().lock().unwrap().reset();

    let gpu_a = 0x111bu32;
    let gpu_b = 0x222cu32;
    let pci_a = 0x1000_111busize as *mut c_void;

    let (mut node, caller, cl, h_ss_a, ch1, ch2, mem_tok_a, ev_fd) =
        setup_live_node_with_semsurf(gpu_a, 0x1760_00a1, 0x2504);
    // Add second GPU (gpu_b) to verify `on_gsp_gpu_teardown(gpu_a)` leaves GPU B intact.
    node.gpus
        .add(make_gpu(1, gpu_b, 0x1760_00a1, 0x2504))
        .unwrap();
    node.gpu_open(1).unwrap();
    let mut caller_b = caller;
    caller_b.gpu_access = 3;
    let mut dev_b_p = [0u8; 56];
    dev_b_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    dev_b_p[4..8].copy_from_slice(&cl.to_le_bytes());
    let mut no_eng = nv_rs_core::rmapi::channel::NoEngine;
    let (st, dev_b) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller_b,
        cl,
        cl,
        0x0001_0002,
        nv_rs_core::rmapi::gpu::CLASS_DEVICE,
        &mut dev_b_p,
    );
    assert_eq!(st, 0);
    let mut sub_b_p = [0u8; 4];
    let (st, sub_b) = alloc_obj(
        &mut node,
        &mut no_eng,
        caller_b,
        cl,
        dev_b,
        0x0002_0002,
        nv_rs_core::rmapi::gpu::CLASS_SUBDEVICE,
        &mut sub_b_p,
    );
    assert_eq!(st, 0);
    let mut mem_b_p = [0u8; nv_rs_core::rmapi::memory::PARAMS];
    mem_b_p[0..4].copy_from_slice(&0x1235u32.to_le_bytes());
    mem_b_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
    mem_b_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
    let h_mem_b = 0x3e02u32;
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut no_eng,
            caller_b,
            cl,
            dev_b,
            h_mem_b,
            nv_rs_core::rmapi::memory::CLASS_SYSTEM,
            &mut mem_b_p,
        )
        .0,
        0
    );
    let mem_tok_b = match node.classes.memory.find(cl, h_mem_b).unwrap().backing {
        nv_rs_core::rmapi::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing B"),
    };
    let mut ss_b_p = [0u8; 16];
    ss_b_p[0..4].copy_from_slice(&h_mem_b.to_le_bytes());
    let h_ss_b = 0xda02u32;
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut no_eng,
            caller_b,
            cl,
            sub_b,
            h_ss_b,
            nv_rs_core::rmapi::gpu::CLASS_SEMAPHORE_SURFACE,
            &mut ss_b_p,
        )
        .0,
        0
    );

    unsafe { test_set_rmapi_node_ptr(&mut *node) };
    let pool = unsafe { test_live_engines_mut() };
    pool.clear_and_free();

    // 1. Before any GA10x GPU is published, LiveEnginePool MUST reject BIND_CHANNEL.
    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x17u32.to_le_bytes()); // CE0
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );

    // 2. Publish GA10x GPU A with GR0 (vec=64, leaf=2, bit=0) and CE0 (vec=65, leaf=2, bit=1),
    //    first WITHOUT an IRQ handle (simulating events disabled at setup) -> must fail cleanly.
    let g = crate::ga10x::test_install_gpu(gpu_a, pci_a);
    crate::ga10x_events::test_prepare_ga10x_events(g, &[(0, 64), (1, 65)], false).unwrap();
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_a), 0);

    // 3. Prepare GA10x IRQ (`GA10X_OPS`), test unmapped slot (CE5) rejection & failed arm rollback.
    crate::ga10x_events::test_prepare_ga10x_events(g, &[(0, 64), (1, 65)], true).unwrap();
    let ga10x_irq = hw().lock().unwrap().irqs.keys().copied().next().unwrap() as *mut c_void;

    bind[8..12].copy_from_slice(&0x1cu32.to_le_bytes()); // CE5 (unmapped)
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_a), 0);

    hw().lock().unwrap().fail_irq_arm = -5;
    bind[8..12].copy_from_slice(&0x17u32.to_le_bytes()); // CE0
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::INVALID_STATE.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_a), 0);

    // 4. Successful GA10x BIND_CHANNEL ch1 -> [0x23 (HostAll)] and ch2 -> [0x17 (CE0)]:
    //    arms `GA10X_OPS` (leaf 2 enable `0xb8_1208` = 0x3, top enable `0xb8_1608` = 0x2).
    hw().lock().unwrap().fail_irq_arm = 0;
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[8..12].copy_from_slice(&0x23u32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::OK.0
    );
    assert_eq!(
        pool.semsurf_subscribed_slot_mask(gpu_a),
        SEMSURF_ENGINE_NONSTALL_SLOT_MASK
    );
    bind[0..4].copy_from_slice(&ch2.to_le_bytes());
    bind[8..12].copy_from_slice(&0x17u32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0002, &mut bind),
        status::OK.0
    );
    assert_eq!(
        hw().lock()
            .unwrap()
            .regs
            .get(&(pci_a as usize, 0xb8_1200 + 4 * 2))
            .copied(),
        Some(0x3)
    );

    // 5. Register waiter on GPU A, advance counter, simulate GA10x CE0 leaf IRQ (`0xb8_1008 = 2`):
    //    `ga10x_top` -> `ga10x_thread` -> `post()` -> `nv_rs_rmapi_engine_events`
    //    -> real `nv_rs_gpu_events` -> wakes waiter!
    let mut wait_p = [0u8; 32];
    wait_p[8..16].copy_from_slice(&55u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&u64::from(ev_fd).to_le_bytes());
    assert_eq!(
        rm_ctrl(
            &mut node,
            pool,
            caller,
            cl,
            h_ss_a,
            0x00da_0003,
            &mut wait_p
        ),
        status::OK.0
    );
    write_mem_u64(mem_tok_a, 0, 55);
    hw().lock()
        .unwrap()
        .regs
        .insert((pci_a as usize, 0xb8_1000 + 4 * 2), 1u32 << 1); // vec 65 = CE0 (slot 1)
    assert_eq!(fire_mock_irq(ga10x_irq), WAKE_THREAD);
    {
        let s = hw().lock().unwrap();
        assert_eq!(s.engine_event_calls, std::vec![(gpu_a, 1u32 << 1)]);
        assert_eq!(s.posted_files, std::vec![caller.owner]);
    }
    assert!(!node.classes.has_semsurf_waiters());

    // 6. Unbind ch1 (HostAll) then ch2 (CE0): subsequent CE0 IRQ MUST NOT wake new waiter.
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[8..12].copy_from_slice(&0x23u32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0006, &mut bind),
        status::OK.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_a), 1u32 << 1);
    bind[0..4].copy_from_slice(&ch2.to_le_bytes());
    bind[8..12].copy_from_slice(&0x17u32.to_le_bytes());
    assert_eq!(
        rm_ctrl(&mut node, pool, caller, cl, h_ss_a, 0x00da_0006, &mut bind),
        status::OK.0
    );
    assert_eq!(pool.semsurf_subscribed_slot_mask(gpu_a), 0);

    hw().lock().unwrap().posted_files.clear();
    wait_p[8..16].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(
        rm_ctrl(
            &mut node,
            pool,
            caller,
            cl,
            h_ss_a,
            0x00da_0003,
            &mut wait_p
        ),
        status::OK.0
    );
    write_mem_u64(mem_tok_a, 0, 99);
    hw().lock()
        .unwrap()
        .regs
        .insert((pci_a as usize, 0xb8_1000 + 4 * 2), 1u32 << 1);
    assert_eq!(fire_mock_irq(ga10x_irq), WAKE_THREAD);
    assert!(hw().lock().unwrap().posted_files.is_empty());

    // 7. Register unsatisfied auto-update waiters (holding atomic backing pins) on BOTH
    //    GPU A and GPU B, then invoke production `on_gsp_gpu_teardown(gpu_a)`:
    //    GPU A's waiter & atomic pin are retired while GPU B's waiter & pin stay intact!
    let mut auto_p = [0u8; 32];
    auto_p[8..16].copy_from_slice(&200u64.to_le_bytes());
    auto_p[16..24].copy_from_slice(&201u64.to_le_bytes());
    assert_eq!(
        rm_ctrl(
            &mut node,
            pool,
            caller,
            cl,
            h_ss_a,
            0x00da_0003,
            &mut auto_p
        ),
        status::OK.0
    );
    assert_eq!(
        rm_ctrl(
            &mut node,
            pool,
            caller_b,
            cl,
            h_ss_b,
            0x00da_0003,
            &mut auto_p
        ),
        status::OK.0
    );
    assert_eq!(active_atomic_pins(mem_tok_a), 1);
    assert_eq!(active_atomic_pins(mem_tok_b), 1);

    unsafe { on_gsp_gpu_teardown(gpu_a) };
    assert_eq!(
        active_atomic_pins(mem_tok_a),
        0,
        "on_gsp_gpu_teardown(gpu_a) must retire GPU A auto-update waiter and release its atomic pin"
    );
    assert_eq!(
        active_atomic_pins(mem_tok_b),
        1,
        "on_gsp_gpu_teardown(gpu_a) must leave surviving GPU B waiter and atomic pin untouched"
    );
    assert!(node.classes.has_semsurf_waiters());

    // Cleanup GA10x test slot & global state.
    crate::ga10x::test_remove_gpu(gpu_a);
    pool.clear_and_free();
    unsafe { test_set_rmapi_node_ptr(ptr::null_mut()) };
}
