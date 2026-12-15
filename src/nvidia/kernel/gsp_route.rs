//! Per-GPU routing of RM escapes for GA10x GPUs run by GSP-RM (`ga10x.rs`), as NVIDIA's split RM does it.
//!
//! Every escape goes to nvdriver's own server (`Node`) first. Devices (0x80) and subdevices (0x2080) made on a GA10x
//! GPU are mirrored into its GSP-RM with the same client / object handles (the client itself is created there on
//! first use per GPU, as NVIDIA's kernel side does for its `RS_FLAGS_ALLOC_RPC_TO_PHYS_RM` classes), and so are the
//! objects that only GSP-RM can run (channel groups, context shares, channels, compute and copy objects, events, the
//! debugger, BinaryApi): those get their kernel-side parts from `ga10x_objects.rs`. Controls aimed at a mirrored
//! object go to GSP-RM after the checks NVIDIA's kernel side makes before it routes one (`rmControlValidateClient
//! PrivilegeAccess`, `serverControl_ValidateCookie`: INTERNAL controls refused, PRIVILEGED ones for root only,
//! controls marked neither NON_PRIVILEGED nor PRIVILEGED kernel-only; the parameter size; the caller owns the
//! client); the controls that are the kernel side's own are answered here; when GSP-RM refuses one, nvdriver's own
//! answer is used. Frees and file closes are mirrored. All entry points run under the RM API node's lock.
use crate::ga10x::{self, Ga10xGpu, is_ga10x_ambiguous_staged};
use crate::ga10x_objects as objs;
use crate::rmapi_node::Node;
use nv_rs_core::gpu::cpu_rm_info;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::rmapi::channel::Engine;
use nv_rs_core::rmapi::mem_mapper::{
    classify_mm_map_result, pump_mapper_slots, MemMapperNode, MemMapperQueue,
};
use nv_rs_core::rmapi::memory::{Backing, OsMemory};
use nv_rs_core::rmapi::pid_info as pi;
use nv_rs_core::rmapi::rusd;

unsafe extern "C" {
    fn nv_rs_ga10x_note(
        pci: *mut core::ffi::c_void,
        what: *const u8,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
    );
    fn nv_rs_ga10x_route_trace() -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_capable_nice() -> bool;
    fn nv_rs_current_uid() -> u32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma: *mut u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rusd_schedule(ms: u32);
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_file_post(owner: u64);
    #[cfg(not(test))]
    fn nv_rs_hwmon_update_sample(
        gpu_id: u32,
        sample: *const nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
    );
    #[cfg(not(test))]
    fn nv_rs_unlock_nvenc_sessions() -> bool;
    #[cfg(not(test))]
    fn nv_rs_disable_cuda_p2() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_invalidate();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_sync(
        entries: *const FastNonstallEntry,
        count: u32,
        gpus: *const FastNonstallGpu,
        gpu_count: u32,
        has_async: bool,
        overflow: bool,
    );
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_nonstall_fast_take_unposted(gpu_id: u32, mask: u32) -> u32;
}

#[inline]
pub(crate) fn unlock_nvenc_sessions() -> bool {
    #[cfg(not(test))]
    unsafe {
        nv_rs_unlock_nvenc_sessions()
    }
    #[cfg(test)]
    {
        true
    }
}

#[inline]
fn disable_cuda_p2() -> bool {
    #[cfg(not(test))]
    unsafe {
        nv_rs_disable_cuda_p2()
    }
    #[cfg(test)]
    {
        false
    }
}

const CLASS_ROOT: u32 = 0;
const ST_BUSY_RETRY: u32 = 0x03;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_CLIENT: u32 = nv_rs_core::rmapi::status::INVALID_CLIENT.0;
const ST_INVALID_OBJECT_HANDLE: u32 = nv_rs_core::rmapi::status::INVALID_OBJECT_HANDLE.0;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
const ST_INVALID_PARAM_STRUCT: u32 = 0x3a;
const ST_NO_MEMORY: u32 = 0x51;
const ST_TIMEOUT: u32 = 0x65;

/// Confirmed GA10x PTE retirements performed during the current escape's `pre` hook (`0x58`
/// explicit unmap), consumed by `LiveEnginePool`'s unmap callbacks and cleared on every escape
/// entry/exit (`pre`, `post`, `post_forwarded_free`) so no confirmation can ever leak across
/// escapes.
const PRE_UNMAPPED_DMA_CAP: usize = 8;
static mut PRE_UNMAPPED_DMA: [(u32, u64, u64, u64, u64); PRE_UNMAPPED_DMA_CAP] =
    [(0, 0, 0, 0, 0); PRE_UNMAPPED_DMA_CAP];
static mut PRE_UNMAPPED_DMA_LEN: usize = 0;

pub(crate) fn clear_pre_unmapped_dma() {
    unsafe {
        PRE_UNMAPPED_DMA_LEN = 0;
    }
}

fn record_pre_unmapped_dma(gpu: u32, root: u64, space_id: u64, va: u64, size: u64) {
    if root == 0 {
        return;
    }
    unsafe {
        let len = PRE_UNMAPPED_DMA_LEN;
        if len < PRE_UNMAPPED_DMA_CAP {
            PRE_UNMAPPED_DMA[len] = (gpu, root, space_id, va, size);
            PRE_UNMAPPED_DMA_LEN = len + 1;
        }
    }
}

pub(crate) fn take_pre_unmapped_dma(
    gpu: u32,
    root: u64,
    space_id: u64,
    va: u64,
    size: u64,
) -> bool {
    if root == 0 {
        return false;
    }
    unsafe {
        let len = PRE_UNMAPPED_DMA_LEN;
        for i in 0..len {
            let (rgpu, rroot, rsid, rva, rsize) = PRE_UNMAPPED_DMA[i];
            if rgpu == gpu && rroot == root && rsid == space_id && rva == va && rsize == size {
                PRE_UNMAPPED_DMA[i] = PRE_UNMAPPED_DMA[len - 1];
                PRE_UNMAPPED_DMA_LEN = len - 1;
                return true;
            }
        }
        false
    }
}

const RMCTRL_PRIVILEGED: u32 = 0x4;
const RMCTRL_NON_PRIVILEGED: u32 = 0x8;
const RMCTRL_INTERNAL: u32 = 0x80;

/// Synthetic owner token used by kernel-mode RMAPI callers (`nvidia_rs_modeset.ko`).
pub(crate) use nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER;

/// Multi-generation GSP-RM channel (GPFIFO) classes (Turing through Blackwell).
#[inline]
fn is_gsp_channel_class(class: u32) -> bool {
    matches!(class, 0xc46f | 0xc56f | 0xc86f | 0xc96f | 0xca6f)
}

/// Multi-generation GSP-RM GR compute / 3D / 2D / I2M classes (Turing through Blackwell).
#[inline]
fn is_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0x902d
            | 0xa140
            | 0xcd40
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

/// Multi-generation GSP-RM copy engine classes (Turing through Blackwell).
#[inline]
fn is_gsp_copy_class(class: u32) -> bool {
    matches!(class, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5)
}

/// Desktop 2D / inline-to-memory / DispSw graphics channel subchannel classes.
#[inline]
fn is_gsp_2d_i2m_class(class: u32) -> bool {
    matches!(class, 0x902d | 0x9072 | 0xa040 | 0xa140)
}

/// Display RM classes (DispCommon `0x0073`, NvDisplay `*70`, DispSfUser `*71`,
/// DispCapabilities `*73`, Core/Window/WindowImm/CursorImm channels, DispSw, AnyChannel).
#[inline]
fn is_gsp_display_class(class: u32) -> bool {
    nv_rs_core::gpu::display::DisplayProfile::is_display_rm_class(class)
}

/// ZBC clear table (`0x9096`) lives in GSP-RM; `0x00da` (SemaphoreSurface), `0x00e0`
/// (MemoryExport), and `0x00fe` (MemoryMapper) are host-side in 580.178.04 open-RM.
#[inline]
fn is_gsp_sync_export_class(class: u32) -> bool {
    class == 0x9096
}

#[inline]
fn is_gsp_media_class(class: u32) -> bool {
    fw::is_gsp_media_class(class)
}

pub(crate) fn trace(what: &'static [u8], a: u32, b: u32, c: u32, d: u32) {
    unsafe {
        if nv_rs_ga10x_route_trace() {
            nv_rs_ga10x_note(
                core::ptr::null_mut(),
                what.as_ptr(),
                u64::from(a),
                u64::from(b),
                u64::from(c),
                u64::from(d),
            );
        }
    }
}

/// Same printer as [`trace`], without the route-trace switch, so a hardware run
/// that already has `runtime_engines` shows the media lines.
pub(crate) fn hw_note64(what: &'static [u8], a: u64, b: u64, c: u64, d: u64) {
    unsafe { nv_rs_ga10x_note(core::ptr::null_mut(), what.as_ptr(), a, b, c, d) }
}
fn err(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(e) => 0x8000_0000 | e as u32,
    }
}

/// An escape's status for a transport failure.
fn status(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(_) => ST_INVALID_STATE,
    }
}

#[derive(Clone, Copy)]
struct Mirror {
    used: bool,
    gpu: u32,
    owner: u64,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    /// Cached `NV2080_ENGINE_TYPE` for channel descendants (`0x906f_0101`), 0 = unknown/SW.
    engine_id: u32,
    /// Allocation parameters discriminant `(w0 << 32) | w1` for channel descendants whose
    /// `engine_id` depends on creation params (e.g. CE/NVDEC/NVENC instance).
    descendant_alloc_key: u64,
    /// Per-Device `NV0080_CTRL_CMD_PERF_CUDA_LIMIT_SET_CONTROL` (`0x0080_1909`) refcount.
    cuda_limit_refcnt: u32,
    /// True once an ambiguous/timed-out `0x0080_1909` RPC left GSP-RM's refcount unknown;
    /// disables local short-circuiting so subsequent calls forward directly to GSP-RM.
    cuda_limit_desynced: bool,
    /// The retired tree of a device whose GSP-RM FREE is unconfirmed, on that device and every mirror below it: hidden
    /// from lookups and kept, with the device's identity, for the FREE's retry.
    /// Also used on a `CLASS_ROOT` mirror when `free_client` fails to confirm the firmware FREE and `PENDING_ROOTS` is
    /// full, keeping the root non-live (`find_root` ignores it) while still reachable for retry, close, and `sync_gpu`.
    retired: Option<RetiredTree>,
    /// True once `close` gave up retrying a retired `CLASS_ROOT` mirror (analogous to `PendingRoot::orphaned`).
    root_orphaned: bool,
    /// Number of deferred retry attempts made for this orphaned retired root.
    root_deferred_retries: u8,
    /// Intrusive hash-chain next slot (`0` = end, else `slot_index + 1`) for `class != CLASS_ROOT`.
    next: u16,
    /// Monotonic non-zero mirror instance ID assigned when recorded in `MIRRORS`.
    /// Disambiguates a live object from a retired mirror that shares the same numeric handles.
    instance_id: u64,
}

impl Mirror {
    /// A device (`0x80`).
    fn is_device(&self) -> bool {
        self.class == 0x80
    }
    /// A device of `gpu`.
    fn is_device_of(&self, gpu: u32) -> bool {
        self.used && self.gpu == gpu && self.is_device()
    }
}

/// A device tree whose GSP-RM FREE is unconfirmed: the GPU whose session holds it and the generation of the FREE that
/// left it. Its handles can name other objects again, in a reassigned client and on any GPU, so its mirrors are found
/// by this identity and never by handle alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RetiredTree {
    gpu: u32,
    generation: u32,
}

static RETIRED_GENERATION: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static MIRROR_INSTANCE_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

impl RetiredTree {
    fn next(gpu: u32) -> Self {
        Self { gpu, generation: RETIRED_GENERATION.fetch_add(1, core::sync::atomic::Ordering::Relaxed) }
    }
}

const EMPTY: Mirror = Mirror {
    used: false,
    gpu: 0,
    owner: 0,
    client: 0,
    parent: 0,
    object: 0,
    class: 0,
    engine_id: 0,
    descendant_alloc_key: 0,
    cuda_limit_refcnt: 0,
    cuda_limit_desynced: false,
    retired: None,
    root_orphaned: false,
    root_deferred_retries: 0,
    next: 0,
    instance_id: 0,
};

#[derive(Clone, Copy)]
struct DescendantEngineEntry {
    used: bool,
    gpu: u32,
    class: u32,
    parent_engine: u32,
    engine_id: u32,
    alloc_key: u64,
}

const EMPTY_DESCENDANT_ENGINE: DescendantEngineEntry = DescendantEngineEntry {
    used: false,
    gpu: 0,
    class: 0,
    parent_engine: 0,
    engine_id: 0,
    alloc_key: 0,
};
const DESCENDANT_ENGINE_CAP: usize = 64;
static mut DESCENDANT_ENGINE_CACHE: [DescendantEngineEntry; DESCENDANT_ENGINE_CAP] =
    [EMPTY_DESCENDANT_ENGINE; DESCENDANT_ENGINE_CAP];
static mut DESCENDANT_ENGINE_NEXT: usize = 0;

#[inline]
fn descendant_alloc_key(class: u32, params: &[u8]) -> u64 {
    if class == 0x9072 || is_gsp_gr_class(class) || class == 0xa040 {
        return 0;
    }
    let w0 = if params.len() >= 4 { rd(params, 0) } else { 0 };
    let w1 = if params.len() >= 8 { rd(params, 4) } else { 0 };
    (u64::from(w0) << 32) | u64::from(w1)
}

fn descendant_engine_cache_get(gpu: u32, class: u32, parent_engine: u32, alloc_key: u64) -> u32 {
    let entries = unsafe { &*core::ptr::addr_of!(DESCENDANT_ENGINE_CACHE) };
    for e in entries {
        if e.used
            && e.gpu == gpu
            && e.class == class
            && e.parent_engine == parent_engine
            && e.alloc_key == alloc_key
        {
            return e.engine_id;
        }
    }
    0
}

fn descendant_engine_cache_put(
    gpu: u32,
    class: u32,
    parent_engine: u32,
    alloc_key: u64,
    engine_id: u32,
) {
    if engine_id == 0 || class == 0x9072 {
        return;
    }
    let entries = unsafe { &mut *core::ptr::addr_of_mut!(DESCENDANT_ENGINE_CACHE) };
    let mut free_idx = None;
    for (i, e) in entries.iter_mut().enumerate() {
        if e.used
            && e.gpu == gpu
            && e.class == class
            && e.parent_engine == parent_engine
            && e.alloc_key == alloc_key
        {
            e.engine_id = engine_id;
            return;
        }
        if !e.used && free_idx.is_none() {
            free_idx = Some(i);
        }
    }
    let idx = free_idx.unwrap_or_else(|| unsafe {
        let i = DESCENDANT_ENGINE_NEXT % DESCENDANT_ENGINE_CAP;
        DESCENDANT_ENGINE_NEXT = (i + 1) % DESCENDANT_ENGINE_CAP;
        i
    });
    entries[idx] = DescendantEngineEntry {
        used: true,
        gpu,
        class,
        parent_engine,
        engine_id,
        alloc_key,
    };
}

fn resolve_descendant_engine_id(
    g: &mut Ga10xGpu,
    gpu: u32,
    client: u32,
    parent: u32,
    class: u32,
    params: &[u8],
) -> (u32, u64) {
    let alloc_key = descendant_alloc_key(class, params);
    if class == 0x9072 {
        return (0, alloc_key);
    }
    let parent_engine = objs::channel_engine(g, client, parent).unwrap_or(0);
    let static_id = if is_gsp_gr_class(class) || class == 0xa040 {
        if (1..=8).contains(&parent_engine) {
            parent_engine
        } else {
            1
        }
    } else if is_gsp_copy_class(class) {
        if params.len() >= 8 && rd(params, 0) == 1 && rd(params, 4) != 0 {
            rd(params, 4)
        } else if (9..=28).contains(&parent_engine) {
            parent_engine
        } else {
            0
        }
    } else {
        0
    };
    let engine_id = if static_id != 0 {
        static_id
    } else if parent_engine != 0 {
        descendant_engine_cache_get(gpu, class, parent_engine, alloc_key)
    } else {
        0
    };
    (engine_id, alloc_key)
}

#[inline]
fn write_class_engine_id(params: &mut [u8], object: u32, class: u32, engine: u32) {
    if params.len() >= 16 {
        wr(params, 0, object);
        wr(params, 4, class & 0xffff);
        wr(params, 8, class);
        wr(params, 12, engine);
    }
}

const SKYLINE_MAX_BYTES: usize = 704;
const SKYLINE_CACHE_CAP: usize = 8;

#[derive(Clone, Copy)]
struct SkylineCacheEntry {
    valid: bool,
    gpu: u32,
    len: u16,
    data: [u8; SKYLINE_MAX_BYTES],
}

const EMPTY_SKYLINE: SkylineCacheEntry = SkylineCacheEntry {
    valid: false,
    gpu: 0,
    len: 0,
    data: [0; SKYLINE_MAX_BYTES],
};
static mut SKYLINE_CACHE: [SkylineCacheEntry; SKYLINE_CACHE_CAP] =
    [EMPTY_SKYLINE; SKYLINE_CACHE_CAP];

#[inline(never)]
fn skyline_cache_get(gpu: u32, dst: &mut [u8]) -> bool {
    let entries = unsafe { &*core::ptr::addr_of!(SKYLINE_CACHE) };
    for e in entries {
        if e.valid && e.gpu == gpu && dst.len() == e.len as usize {
            fw::copy(dst, &e.data[..dst.len()]);
            return true;
        }
    }
    false
}

#[inline(never)]
fn skyline_cache_put(gpu: u32, src: &[u8]) {
    if src.len() > SKYLINE_MAX_BYTES {
        return;
    }
    let entries = unsafe { &mut *core::ptr::addr_of_mut!(SKYLINE_CACHE) };
    let mut free_idx = None;
    for (i, e) in entries.iter_mut().enumerate() {
        if e.valid && e.gpu == gpu {
            e.len = src.len() as u16;
            fw::copy(&mut e.data[..src.len()], src);
            return;
        }
        if !e.valid && free_idx.is_none() {
            free_idx = Some(i);
        }
    }
    if let Some(i) = free_idx {
        entries[i].valid = true;
        entries[i].gpu = gpu;
        entries[i].len = src.len() as u16;
        fw::copy(&mut entries[i].data[..src.len()], src);
    }
}

fn purge_route_caches_gpu(gpu: u32) {
    let desc = unsafe { &mut *core::ptr::addr_of_mut!(DESCENDANT_ENGINE_CACHE) };
    for e in desc.iter_mut() {
        if e.used && e.gpu == gpu {
            e.used = false;
        }
    }
    let sky = unsafe { &mut *core::ptr::addr_of_mut!(SKYLINE_CACHE) };
    for e in sky.iter_mut() {
        if e.valid && e.gpu == gpu {
            e.valid = false;
        }
    }
}
const MIRROR_BUCKETS_LEN: usize = 2048;
/// A CUDA context takes 54, and all GPUs share the table: enough for two GPUs with as many contexts as
/// `ga10x_objects` has channel groups for (85 each, 9,180 mirrors).
const MAX_MIRRORS: usize = 16384;
/// Per-owner quota for non-kernel files so one unprivileged client cannot exhaust the
/// entire global mirror table and starve other clients on GSP-RM.
const MAX_MIRRORS_PER_OWNER: usize = MAX_MIRRORS / 2;
// hash chains store `slot_index + 1` in a u16
const _: () = assert!(MAX_MIRRORS < u16::MAX as usize);
static mut MIRRORS: [Mirror; MAX_MIRRORS] = [EMPTY; MAX_MIRRORS];
/// Hash buckets for non-root mirrors (`0` = empty, else `slot_index + 1`).
static mut MIRROR_BUCKETS: [u16; MIRROR_BUCKETS_LEN] = [0; MIRROR_BUCKETS_LEN];
static mut MIRROR_HI: usize = 0;

static GPU_NICE_FULL_NOTED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn table() -> &'static mut [Mirror; MAX_MIRRORS] {
    assert_mirror_table_serialized();
    #[cfg(test)]
    TABLE_MUT_BORROWS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    unsafe { &mut *core::ptr::addr_of_mut!(MIRRORS) }
}

/// The mirror table for reading, without a mutable borrow (all callers hold the RM API node's lock).
fn mirrors() -> &'static [Mirror; MAX_MIRRORS] {
    assert_mirror_table_serialized();
    unsafe { &*core::ptr::addr_of!(MIRRORS) }
}

#[cfg(test)]
static TABLE_MUT_BORROWS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Tests reach the global mirror table only while they hold the lock every such test shares.
#[inline(always)]
fn assert_mirror_table_serialized() {
    #[cfg(test)]
    assert!(crate::gsp_bringup::test_quarantine_held(), "a test reached the GSP-RM mirror table without test_quarantine_lock()");
}

fn mirror_buckets() -> &'static mut [u16; MIRROR_BUCKETS_LEN] {
    unsafe { &mut *core::ptr::addr_of_mut!(MIRROR_BUCKETS) }
}

/// The hash buckets for reading, without a mutable borrow.
fn mirror_bucket_heads() -> &'static [u16; MIRROR_BUCKETS_LEN] {
    unsafe { &*core::ptr::addr_of!(MIRROR_BUCKETS) }
}

#[inline]
fn mirror_hi() -> usize {
    unsafe { core::ptr::read(core::ptr::addr_of!(MIRROR_HI)) }
}

#[inline]
fn set_mirror_hi(hi: usize) {
    unsafe { core::ptr::write(core::ptr::addr_of_mut!(MIRROR_HI), hi) };
}

#[inline]
fn mirror_bucket_idx(client: u32, object: u32) -> usize {
    let h = client.wrapping_mul(0x9e37_79b1) ^ object.wrapping_mul(0x85eb_ca77);
    ((h ^ (h >> 11)) as usize) & (MIRROR_BUCKETS_LEN - 1)
}

fn clear_mirror_slot(idx: usize) {
    let t = table();
    let e = t[idx];
    if !e.used {
        return;
    }
    if e.class != CLASS_ROOT {
        let b = mirror_bucket_idx(e.client, e.object);
        let target = (idx + 1) as u16;
        let buckets = mirror_buckets();
        if buckets[b] == target {
            buckets[b] = e.next;
        } else {
            let mut cur = buckets[b];
            while cur != 0 {
                let ci = (cur - 1) as usize;
                let nxt = t[ci].next;
                if nxt == target {
                    t[ci].next = e.next;
                    break;
                }
                cur = nxt;
            }
        }
    }
    t[idx].used = false;
    t[idx].next = 0;
    let mut hi = mirror_hi();
    while hi > 0 && !t[hi - 1].used {
        hi -= 1;
    }
    set_mirror_hi(hi);
}

fn rd(b: &[u8], off: usize) -> u32 {
    fw::rd32(b, off).unwrap_or(0)
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from(rd(b, off)) | (u64::from(rd(b, off + 4)) << 32)
}

fn wr(b: &mut [u8], off: usize, v: u32) {
    let _ = fw::wr32(b, off, v);
}

/// Host-side `NV_MEMORY_MAPPER` (`0x00fe`) instance state, matching 580.196.07
/// `memmapperConstruct_IMPL` (`0x250830`), `memmapperCtrlCmdSubmitOperations_IMPL` (`0x250f60`),
/// `memmapperCtrlCmdResizeQueue_IMPL` (`0x251360`), and `memoryMapperWorker` (`0x24fdf0`).
/// Operations blocked on an unsatisfied `SEMAPHORE_WAIT` (`type == 3`) are queued in a `.bss`
/// FIFO pool and pumped asynchronously from GPU interrupts, `0x00da_0004` signals, and event
/// retries — never sleeping while holding `nv_rs_rmapi_lock`.
#[derive(Clone, Copy)]
struct MemMapper {
    used: bool,
    gpu: u32,
    owner: u64,
    /// Uid of the task that allocated the mapper (quota key).
    uid: u32,
    client: u32,
    parent: u32,
    object: u32,
    h_device: u32,
    h_semsurf: u32,
    semsurf_instance: u64,
    notification: MemMapperNotification,
    notification_pending: bool,
    queue: MemMapperQueue,
}

#[derive(Clone, Copy)]
struct MemMapperNotification {
    handle: u32,
    instance: u64,
    offset: u64,
}

impl MemMapper {
    fn publish_failure(&mut self, write: impl FnOnce(MemMapperNotification, u32) -> u32) {
        if self.notification_pending {
            self.notification_pending =
                write(self.notification, self.queue.failed_status) == ST_BUSY_RETRY;
        }
    }
}

const EMPTY_MEM_MAPPER: MemMapper = MemMapper {
    used: false,
    gpu: 0,
    owner: 0,
    uid: 0,
    client: 0,
    parent: 0,
    object: 0,
    h_device: 0,
    h_semsurf: 0,
    semsurf_instance: 0,
    notification: MemMapperNotification {
        handle: 0,
        instance: 0,
        offset: 0,
    },
    notification_pending: false,
    queue: MemMapperQueue::EMPTY,
};
const MAX_MEM_MAPPERS: usize = 128;
const MAX_MM_PENDING: usize = 4096;
const MAX_MM_OPS_PER_DRAIN: usize = 64;
static mut MEM_MAPPERS: [MemMapper; MAX_MEM_MAPPERS] = [EMPTY_MEM_MAPPER; MAX_MEM_MAPPERS];
static mut MM_POOL: [MemMapperNode; MAX_MM_PENDING] = [MemMapperNode::EMPTY; MAX_MM_PENDING];

static mut MM_PENDING_COUNT: u32 = 0;
static mut MM_PUMP_CURSOR: usize = 0;

fn mem_mappers() -> &'static mut [MemMapper; MAX_MEM_MAPPERS] {
    unsafe { &mut *core::ptr::addr_of_mut!(MEM_MAPPERS) }
}

fn mm_pool() -> &'static mut [MemMapperNode; MAX_MM_PENDING] {
    unsafe { &mut *core::ptr::addr_of_mut!(MM_POOL) }
}

fn mm_pending_count() -> &'static mut u32 {
    unsafe { &mut *core::ptr::addr_of_mut!(MM_PENDING_COUNT) }
}

/// Mapper slots (`nodes` false) or queued operation nodes (`nodes` true) that `uid` holds.
/// Kernel (modeset) mappers are not counted. The key is the uid, not the file: one user who
/// opens many files still gets one share.
fn mm_uid_used(uid: u32, nodes: bool) -> usize {
    mem_mappers()
        .iter()
        .filter(|m| m.used && m.uid == uid && m.owner != KERNEL_MODESET_OWNER)
        .map(|m| if nodes { m.queue.q_len as usize } else { 1 })
        .sum()
}

fn mm_push(idx: usize, op: MemMapperNode) -> bool {
    // One user may not take the whole global pool from the other tenants. The stored uid
    // is used: the pump can run in another task's context.
    let (owner, uid) = (mem_mappers()[idx].owner, mem_mappers()[idx].uid);
    if !nv_rs_core::rmapi::memory::mem_mapper_owner_may_take(
        mm_uid_used(uid, true),
        MAX_MM_PENDING,
        owner == KERNEL_MODESET_OWNER,
    ) {
        return false;
    }
    mem_mappers()[idx]
        .queue
        .push(mm_pool(), mm_pending_count(), op)
}

fn mm_clear_queue(idx: usize) {
    mem_mappers()[idx]
        .queue
        .clear(mm_pool(), mm_pending_count());
}

fn drop_mem_mapper(client: u32, object: u32) {
    for i in 0..MAX_MEM_MAPPERS {
        let mm = mem_mappers()[i];
        if mm.used
            && mm.client == client
            && (mm.object == object
                || mm.parent == object
                || mm.h_device == object
                || mm.notification.handle == object)
        {
            mm_clear_queue(i);
            mem_mappers()[i] = EMPTY_MEM_MAPPER;
        }
    }
}

/// How many times `close()` re-issues the free for one client before it gives the root mirror up.
const CLOSE_FREE_TRIES: usize = 3;

fn drop_mem_mapper_client(client: u32, owner: u64) {
    for i in 0..MAX_MEM_MAPPERS {
        let mm = mem_mappers()[i];
        // Same per-file naming as the root mirror: this tears down the DMA mappings the firmware may
        // still be writing through, so only the owner of the mapper may release it.
        if mm.used && mm.client == client && mm.owner == owner {
            mm_clear_queue(i);
            mem_mappers()[i] = EMPTY_MEM_MAPPER;
        }
    }
}

/// Parameter scratch for the GSP-side copies (all callers hold the RM API node's lock).
static mut SCRATCH: [u8; 4096] = [0; 4096];

fn scratch(len: usize) -> &'static mut [u8] {
    let b = unsafe { &mut *core::ptr::addr_of_mut!(SCRATCH) };
    let b = &mut b[..len.min(4096)];
    fw::zero(b);
    b
}

fn direct_sched_status(reply: Result<u32, (i32, bool)>) -> Option<u32> {
    match reply {
        Ok(ST_NOT_SUPPORTED) | Err((_, false)) => None,
        Err((_, true)) => Some(ST_INVALID_STATE),
        Ok(status) => Some(status),
    }
}

fn interleave_staged_error_status(table_nice: bool, reply: Result<u32, (i32, bool)>) -> u32 {
    let raw = match reply {
        Ok(st) => st,
        Err((e, _)) if e == crate::ga10x_gsp::ETIMEDOUT => ST_TIMEOUT,
        Err(_) => ST_INVALID_STATE,
    };
    nv_rs_core::gpu_nice::interleave_rpc_error_status(table_nice, nv_rs_abi::NvStatus(raw)).0
}

#[inline]
fn classify_ga10x_interleave_result(
    r: Result<u32, (i32, bool)>,
) -> (nv_rs_core::gpu_nice::SchedSyncOutcome, bool) {
    use nv_rs_core::gpu_nice::SchedSyncOutcome;
    match r {
        Ok(0) => (SchedSyncOutcome::Applied, false),
        Ok(0x65) => (SchedSyncOutcome::PartialUnknown, true),
        Ok(_) => (SchedSyncOutcome::UnchangedFailed, false),
        Err((e, published)) => {
            if e == crate::ga10x_gsp::ETIMEDOUT {
                (
                    if published {
                        SchedSyncOutcome::PartialUnknown
                    } else {
                        SchedSyncOutcome::UnchangedFailed
                    },
                    true,
                )
            } else if published {
                (SchedSyncOutcome::PartialUnknown, false)
            } else {
                (SchedSyncOutcome::UnchangedFailed, false)
            }
        }
    }
}

#[inline]
fn classify_ga10x_preempt_result(
    r: Result<u32, (i32, bool)>,
) -> (nv_rs_core::gpu_nice::PreemptSyncOutcome, bool) {
    use nv_rs_core::gpu_nice::PreemptSyncOutcome;
    match r {
        Ok(0) => (PreemptSyncOutcome::Applied, false),
        Ok(0x65) | Err((_, true)) => (PreemptSyncOutcome::AmbiguousTimeout, true),
        Ok(_) | Err((_, false)) => (PreemptSyncOutcome::Rejected, false),
    }
}

/// Returns `true` when `handle` is still a live `0x2080` subdevice mirror for `(client, gpu)`.
pub(crate) fn is_live_subdevice(client: u32, gpu: u32, handle: u32) -> bool {
    handle != 0 && find(client, handle).is_some_and(|m| m.class == 0x2080 && m.gpu == gpu)
}

/// Every mirror a scan may answer with. Retired trees (a device whose FREE is unconfirmed, and its subtree) are kept
/// only for that FREE's retry and its release, which find them by their identity.
fn live_mirrors() -> impl Iterator<Item = &'static Mirror> + Clone {
    mirrors()[..mirror_hi()].iter().filter(|m| m.used && m.retired.is_none())
}

/// Slot index of a live mirrored object (not a client root, not retired) via O(1) hash lookup.
fn find_slot(client: u32, object: u32) -> Option<usize> {
    slot_of(client, object, None)
}

/// Every mirror (not a client root) of `object` of `client`, live and retired, with its slot: its hash bucket alone.
fn mirrors_of(client: u32, object: u32) -> impl Iterator<Item = (usize, Mirror)> {
    let t = mirrors();
    let mut cur = mirror_bucket_heads()[mirror_bucket_idx(client, object)];
    core::iter::from_fn(move || {
        let idx = usize::from(cur.checked_sub(1)?);
        cur = t[idx].next;
        Some((idx, t[idx]))
    })
    .filter(move |(_, m)| m.used && m.client == client && m.object == object && m.class != CLASS_ROOT)
}

/// Slot index of a mirrored object (not a client root) that is live (`tree` `None`) or in retired tree `tree`. A
/// handle names at most one live mirror, and at most one in each retired tree.
fn slot_of(client: u32, object: u32, tree: Option<RetiredTree>) -> Option<usize> {
    mirrors_of(client, object).find(|(_, m)| m.retired == tree).map(|(idx, _)| idx)
}

/// A mirrored object (not a client root) via O(1) hash lookup.
fn find(client: u32, object: u32) -> Option<Mirror> {
    find_slot(client, object).map(|idx| mirrors()[idx])
}

fn find_root(gpu: u32, client: u32) -> Option<Mirror> {
    let hi = mirror_hi();
    mirrors()[..hi]
        .iter()
        .find(|m| {
            m.used
                && m.class == CLASS_ROOT
                && m.retired.is_none()
                && m.gpu == gpu
                && m.client == client
        })
        .copied()
}

fn find_retired_root(gpu: u32, client: u32) -> Option<usize> {
    let hi = mirror_hi();
    mirrors()[..hi].iter().position(|m| {
        m.used
            && m.class == CLASS_ROOT
            && m.retired.is_some()
            && m.gpu == gpu
            && m.client == client
    })
}

fn find_owned_retired_root_any(client: u32, owner: u64) -> Option<usize> {
    let hi = mirror_hi();
    mirrors()[..hi].iter().position(|m| {
        m.used
            && m.class == CLASS_ROOT
            && m.retired.is_some()
            && !m.root_orphaned
            && m.client == client
            && m.owner == owner
    })
}

fn has_mirror_capacity_for_owner(owner: u64) -> bool {
    let t = table();
    if owner != 0 && owner != nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER {
        let mut owned = 0usize;
        let hi = mirror_hi();
        for e in &t[..hi] {
            if e.used && e.owner == owner {
                owned += 1;
                if owned >= MAX_MIRRORS_PER_OWNER {
                    return false;
                }
            }
        }
    }
    t.iter().any(|e| !e.used)
}

fn add(m: Mirror) -> bool {
    if !has_mirror_capacity_for_owner(m.owner) {
        return false;
    }
    let t = table();
    let Some(idx) = t.iter().position(|e| !e.used) else {
        return false;
    };
    let next = if m.class != CLASS_ROOT {
        let b = mirror_bucket_idx(m.client, m.object);
        let buckets = mirror_buckets();
        let prev = buckets[b];
        buckets[b] = (idx + 1) as u16;
        prev
    } else {
        0
    };
    let instance_id = if m.instance_id != 0 {
        m.instance_id
    } else {
        MIRROR_INSTANCE_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
    };
    t[idx] = Mirror {
        used: true,
        next,
        instance_id,
        ..m
    };
    if idx + 1 > mirror_hi() {
        set_mirror_hi(idx + 1);
    }
    true
}

#[inline]
fn rm_free_confirmed(r: Result<u32, i32>) -> bool {
    matches!(r, Ok(0 | objs::ST_OBJECT_NOT_FOUND))
}

/// A client-root FREE reply that confirms the root is absent in GSP-RM: `OK`, `OBJECT_NOT_FOUND`,
/// or `INVALID_CLIENT` (never created or already gone). Timeouts and all other unconfirmed
/// statuses keep the pending root for later retry.
#[inline]
fn pending_root_free_confirmed(r: Result<u32, i32>) -> bool {
    rm_free_confirmed(r) || r == Ok(nv_rs_core::rmapi::status::INVALID_CLIENT.0)
}

/// Records a new GSP-RM object; with the table full it is freed in GSP-RM again and the escape fails.
fn record(g: &mut Ga10xGpu, m: Mirror) -> Result<(), u32> {
    if add(m) {
        return Ok(());
    }
    if rm_free_confirmed(g.rm_free(m.client, m.parent, m.object)) {
        objs::obj_free(g, m.client, m.object);
    }
    Err(ST_NO_MEMORY)
}

#[inline]
fn drop_mirror_slot(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    mut g: Option<&mut Ga10xGpu>,
    release_fw: bool,
    slot: usize,
    client: u32,
    e: Mirror,
) {
    if e.retired.is_none() {
        forget_host_state(gpu_nice, g.as_deref_mut(), client, &e);
    }
    end_mirror_slot(g, release_fw, slot, client, e);
}

/// Clears mirror `slot` of `client`; its kernel-side state goes when GSP-RM freed the object (`release_fw`), and its
/// VA spaces are kept for recovery otherwise.
fn end_mirror_slot(g: Option<&mut Ga10xGpu>, release_fw: bool, slot: usize, client: u32, e: Mirror) {
    clear_mirror_slot(slot);
    if let Some(g) = g {
        if release_fw {
            objs::obj_free(g, client, e.object);
        } else {
            objs::mark_vas_retained(g, client, e.object);
        }
    }
}

/// Drops the host-only state of `e` of `client`, which GSP-RM never uses and which is keyed by handle: its scheduling
/// as a channel group, a channel or a subdevice, a subdevice's NVENC overflow slots and compute-mode reservation, and
/// the cached ZBC table a ZBC object changed.
fn forget_host_state(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: Option<&mut Ga10xGpu>,
    client: u32,
    e: &Mirror,
) {
    if e.class == 0xa06c || is_gsp_channel_class(e.class) || e.class == 0x2080 {
        gpu_nice.remove_object(client, e.object);
    }
    let Some(g) = g else { return };
    if e.class == 0x2080 {
        g.clear_nvenc_overflow_object(client, e.object);
        if g.compute_mode_res_client == client {
            g.compute_mode_res_client = 0;
        }
    } else if e.class == 0x9096 && g.zbc_mutated {
        g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
    }
    // An event GSP-RM posted before its free must not wake a later event of the client with the same handle
    // (posts match by `(client, hEvent)`; a handle names one object of a client, so only an event's can match).
    g.purge_gsp_posted_events(client, Some(e.object));
}

#[inline]
fn try_unlock_nvenc_acquire(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &[u8],
) -> bool {
    cmd == 0x2080_8163
        && class == 0x2080
        && params.len() == 4
        && rd(params, 0) == 0
        && unlock_nvenc_sessions()
        && g.acquire_nvenc_overflow(client, object)
}

/// Drops live `object` of `client` on `gpu` and every live mirror below it, and nothing else of the client.
/// Host-side NVENC overflow entries for dropped `0x2080` mirrors are always cleared when `g` is
/// present; firmware-owned kernel-side state goes via `objs::obj_free` only when `release_fw` is
/// `true` (GSP-RM confirmed the free).
fn drop_subtree(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: Option<&mut Ga10xGpu>,
    release_fw: bool,
    gpu: u32,
    client: u32,
    object: u32,
) {
    drop_tree(gpu_nice, g, release_fw, Mirror { gpu, client, object, ..EMPTY });
}

/// [`drop_subtree`] of `top` within its own tree: live, or the retired tree it belongs to.
#[inline(never)]
fn drop_tree(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: Option<&mut Ga10xGpu>,
    release_fw: bool,
    top: Mirror,
) {
    let mut g = g;
    each_deepest_first(top, |i, e| drop_mirror_slot(gpu_nice, g.as_deref_mut(), release_fw, i, top.client, e));
}

/// Calls `f` on every mirror below `top` in `top`'s own tree (live, or its retired tree), deepest first, and then on
/// `top`. A call may change the slot it is given: each mirror's parent links are read before any mirror above it.
fn each_deepest_first(top: Mirror, mut f: impl FnMut(usize, Mirror)) {
    let below = |e: &Mirror| {
        e.used && e.gpu == top.gpu && e.client == top.client && e.class != CLASS_ROOT && e.retired == top.retired
    };
    let deepest = mirrors()[..mirror_hi()]
        .iter()
        .filter(|e| below(e))
        .filter_map(|e| depth_below(top.client, top.object, e))
        .max()
        .unwrap_or(0);
    for depth in (1..=deepest).rev() {
        for i in 0..mirror_hi() {
            let e = table()[i];
            if below(&e) && depth_below(top.client, top.object, &e) == Some(depth) {
                f(i, e);
            }
        }
    }
    for i in 0..mirror_hi() {
        let e = table()[i];
        if below(&e) && e.object == top.object {
            f(i, e);
        }
    }
}

/// How many parent links lead from `e` up to `object`, when `e` is below it. Each parent is resolved in `e`'s own
/// tree, so a handle another tree reuses never joins the chain.
fn depth_below(client: u32, object: u32, e: &Mirror) -> Option<usize> {
    let mut parent = e.parent;
    for depth in 1..=MAX_SUBTREE_DEPTH {
        if parent == object {
            return Some(depth);
        }
        parent = mirrors()[slot_of(client, parent, e.retired)?].parent;
    }
    None
}

/// Deeper than any RM object hierarchy (client, device, subdevice, channel group, channel, engine object, event).
const MAX_SUBTREE_DEPTH: usize = 16;

/// A client whose GSP-RM FREE was not confirmed: every remaining live device tree is marked retiring
/// (preserving its saved identity for independent retry at the GPU's last close), and every other
/// live mirror of `(gpu, client)` is dropped. When `keep_retired_root` is `false` (the root was
/// recorded in `PendingRoot`), `CLASS_ROOT` is dropped too; when `keep_retired_root` is `true`
/// (`PendingRoot` was full), `CLASS_ROOT` is marked retired in place so it stays out of `find_root`
/// while remaining reachable for retry, close, and `sync_gpu`.
fn drop_client_keeping_retiring(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    g: &mut Ga10xGpu,
    gpu: u32,
    client: u32,
    keep_retired_root: bool,
) {
    // One pass: each slot is visited once, so a `mark_retiring` that makes no change cannot spin.
    for i in 0..mirror_hi() {
        let dev = mirrors()[i];
        if dev.used && dev.gpu == gpu && dev.client == client && dev.is_device() && dev.retired.is_none() {
            mark_retiring(gpu_nice, Some(&mut *g), dev);
        }
    }
    for i in 0..mirror_hi() {
        let e = table()[i];
        if e.used
            && e.gpu == gpu
            && e.client == client
            && e.retired.is_none()
        {
            if keep_retired_root && e.class == CLASS_ROOT {
                table()[i].retired = Some(RetiredTree::next(gpu));
                table()[i].root_orphaned = false;
                table()[i].root_deferred_retries = 0;
            } else {
                clear_mirror_slot(i);
            }
        }
    }
}

fn drop_client(gpu: u32, client: u32) {
    clear_pending_root_for(gpu, client);
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.gpu == gpu && e.client == client {
            clear_mirror_slot(i);
        }
    }
}

/// A client root whose GSP-RM ALLOC reply was ambiguous (e.g., short reply or post-publish timeout)
/// or whose `free_client` FREE was not confirmed. Never authorizes live device use (`find_root` never
/// returns it), but reserves the handle and keeps the root reachable from `ensure_client`,
/// `free_client`, `close`, and `sync_gpu` until a confirmed FREE or a complete successful ALLOC
/// clears it.
#[derive(Clone, Copy)]
struct PendingRoot {
    used: bool,
    gpu: u32,
    client: u32,
    owner: u64,
    orphaned: bool,
    /// `true` when recorded from an unconfirmed `free_client` (the caller asked to free this root
    /// and any retired device trees on `(gpu, client)` belong to the same client); `false` when
    /// recorded from an ambiguous `ensure_client` ALLOC (where retired trees may belong to an
    /// earlier client).
    from_free: bool,
    /// Number of deferred retry attempts made for this orphaned pending root.
    deferred_retries: u8,
}

const EMPTY_PENDING_ROOT: PendingRoot = PendingRoot {
    used: false,
    gpu: 0,
    client: 0,
    owner: 0,
    orphaned: false,
    from_free: false,
    deferred_retries: 0,
};
const MAX_PENDING_ROOTS_PER_GPU: usize = 64;
const PENDING_ROOTS_CAP: usize = MAX_PENDING_ROOTS_PER_GPU * ga10x::MAX_GPUS;
static mut PENDING_ROOTS: [PendingRoot; PENDING_ROOTS_CAP] = [EMPTY_PENDING_ROOT; PENDING_ROOTS_CAP];

fn pending_roots() -> &'static mut [PendingRoot; PENDING_ROOTS_CAP] {
    unsafe { &mut *core::ptr::addr_of_mut!(PENDING_ROOTS) }
}

fn find_pending_root(gpu: u32, client: u32) -> Option<usize> {
    pending_roots()
        .iter()
        .position(|e| e.used && e.gpu == gpu && e.client == client)
}

fn find_owned_pending_root_any(client: u32, owner: u64) -> Option<usize> {
    pending_roots()
        .iter()
        .position(|e| e.used && !e.orphaned && e.client == client && e.owner == owner)
}

fn has_pending_root_slot(gpu: u32, client: u32) -> bool {
    let tbl = pending_roots();
    let mut gpu_used = 0usize;
    let mut has_free = false;
    for e in tbl.iter() {
        if e.used {
            if e.gpu == gpu {
                if e.client == client {
                    return true;
                }
                gpu_used += 1;
            }
        } else {
            has_free = true;
        }
    }
    has_free && gpu_used < MAX_PENDING_ROOTS_PER_GPU
}

fn has_fresh_pending_root_slot(gpu: u32) -> bool {
    let tbl = pending_roots();
    let mut gpu_used = 0usize;
    let mut has_free = false;
    for e in tbl.iter() {
        if e.used {
            if e.gpu == gpu {
                gpu_used += 1;
            }
        } else {
            has_free = true;
        }
    }
    has_free && gpu_used < MAX_PENDING_ROOTS_PER_GPU
}

fn record_pending_root(gpu: u32, client: u32, owner: u64, from_free: bool) -> bool {
    let tbl = pending_roots();
    let mut gpu_used = 0usize;
    let mut free_idx = None;
    for (idx, e) in tbl.iter().enumerate() {
        if e.used {
            if e.gpu == gpu {
                if e.client == client {
                    tbl[idx].owner = owner;
                    tbl[idx].orphaned = false;
                    tbl[idx].from_free = from_free;
                    tbl[idx].deferred_retries = 0;
                    return true;
                }
                gpu_used += 1;
            }
        } else if free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx.filter(|_| gpu_used < MAX_PENDING_ROOTS_PER_GPU) {
        tbl[idx] = PendingRoot {
            used: true,
            gpu,
            client,
            owner,
            orphaned: false,
            from_free,
            deferred_retries: 0,
        };
        return true;
    }
    trace(
        b"pending root table full: root untracked (gpu, client, from_free)\0",
        gpu,
        client,
        from_free as u32,
        0,
    );
    false
}

fn clear_pending_root(idx: usize) {
    pending_roots()[idx] = EMPTY_PENDING_ROOT;
}

pub(crate) fn clear_pending_root_for(gpu: u32, client: u32) {
    if let Some(idx) = find_pending_root(gpu, client) {
        clear_pending_root(idx);
    }
    while let Some(slot) = find_retired_root(gpu, client) {
        clear_mirror_slot(slot);
    }
}

fn clear_pending_roots_gpu(gpu: u32) {
    for e in pending_roots().iter_mut() {
        if e.used && e.gpu == gpu {
            *e = EMPTY_PENDING_ROOT;
        }
    }
}

/// Forgets every mirror of `gpu` (its GSP-RM session ended).
///
/// When called while holding `&mut Node`, pass `Some(&mut node.gpu_nice)` so `RMAPI_NODE_PTR`
/// is not aliased; pass `None` only when no `Node` borrow is active.
pub(crate) fn forget_gpu(gpu: u32, gpu_nice: Option<&mut nv_rs_core::gpu_nice::GpuNiceTable>) {
    purge_deferred_kcbs_gpu(gpu);
    purge_route_caches_gpu(gpu);
    clear_pending_roots_gpu(gpu);
    clear_deferred_root_retry(gpu);
    clear_deferred_root_probe_cooldown(gpu);
    clear_sync_gpu_device_cursor(gpu);
    for i in 0..MAX_MEM_MAPPERS {
        let mm = mem_mappers()[i];
        if mm.used && mm.gpu == gpu {
            mm_clear_queue(i);
            mem_mappers()[i] = EMPTY_MEM_MAPPER;
        }
    }
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.gpu == gpu {
            clear_mirror_slot(i);
        }
    }
    match gpu_nice {
        Some(tbl) => tbl.remove_gpu(gpu),
        None => unsafe { crate::rmapi_node::on_gsp_gpu_teardown(gpu) },
    }
}
#[inline(never)]
fn ensure_client(g: &mut Ga10xGpu, client: u32, owner: u64) -> bool {
    if let Some(root) = find_root(g.gpu_id, client) {
        // A root whose firmware free was refused keeps its mirror after the native object is gone,
        // and native RM is free to hand the same number to another file.  Approving the new file's
        // device allocation from that mirror alone would submit it under the old firmware identity.
        // Only the owner that the mirror records may continue it.
        return root.owner == owner;
    }
    if g.vf.owns_client_handle(client) {
        return false;
    }
    if let Some(idx) = find_pending_root(g.gpu_id, client) {
        let pr = pending_roots()[idx];
        if !pr.orphaned && pr.owner != owner {
            return false;
        }
        if pr.from_free || !has_retired_trees_of(g.gpu_id, client) {
            let free_r = g.rm_free(client, 0, client);
            if !pending_root_free_confirmed(free_r) {
                if is_root_free_timeout(free_r) {
                    clear_deferred_rusd_confirmed_recovery(g.gpu_id);
                }
                return false;
            }
            objs::client_free(g, client);
            if pr.from_free {
                drop_client(g.gpu_id, client);
                notify_retired_backing_release();
            } else {
                clear_pending_root(idx);
            }
        }
        // When retired device trees still hold this client number on an ambiguous ALLOC, do not
        // free the root by handle alone while the old root's identity is uncertain; fall through
        // to `rm_alloc_staged`, which only succeeds and releases the retired trees if firmware has
        // no live root.
    }
    if let Some(slot) = find_retired_root(g.gpu_id, client) {
        let rr = mirrors()[slot];
        if !rr.root_orphaned && rr.owner != owner {
            return false;
        }
        let free_r = g.rm_free(client, 0, client);
        if !pending_root_free_confirmed(free_r) {
            if is_root_free_timeout(free_r) {
                clear_deferred_rusd_confirmed_recovery(g.gpu_id);
            }
            return false;
        }
        objs::client_free(g, client);
        drop_client(g.gpu_id, client);
        notify_retired_backing_release();
    }
    // Fail closed before issuing `rm_alloc_staged` if the pending-root table has no slot to
    // track a potential ambiguous reply for `(g.gpu_id, client)`. If the GPU is disarmed after a
    // stall cutoff and still holds orphaned roots, request a rate-limited single-pass probe so
    // firmware recovery can reclaim slots without waiting for an unrelated close.
    if !has_pending_root_slot(g.gpu_id, client) {
        if has_deferred_retryable_orphaned_pending_root_for(g, g.gpu_id, None)
            && arm_deferred_root_retry_probe(g.gpu_id)
        {
            crate::uvm_interface_ffi::schedule_retirement_retry(true);
        }
        trace(
            b"pending root table full: refusing root alloc (gpu, client)\0",
            g.gpu_id,
            client,
            0,
            0,
        );
        return false;
    }
    // Check both per-owner quota and global mirror capacity before allocating the
    // firmware root so a rejected mirror can never orphan an untracked root on GSP-RM.
    if !has_mirror_capacity_for_owner(owner) {
        return false;
    }
    // NV0000_ALLOC_PARAMETERS: hClient, processID, processName[100], pOsPidInfo (8-aligned): 120 bytes
    let p = scratch(120);
    wr(p, 0, client);
    wr(p, 4, u32::MAX);
    fw::copy(&mut p[8..17], b"nvidia_rs");
    let r = g.rm_alloc_staged(client, 0, client, CLASS_ROOT, p);
    trace(
        b"alloc client (client, status)\0",
        client,
        client,
        CLASS_ROOT,
        err(r.map_err(|(e, _)| e)),
    );
    if r != Ok(0) {
        if ga10x::is_ga10x_ambiguous_staged(r) {
            if !has_retired_trees_of(g.gpu_id, client) {
                let free_r = g.rm_free(client, 0, client);
                if pending_root_free_confirmed(free_r) {
                    objs::client_free(g, client);
                    clear_pending_root_for(g.gpu_id, client);
                } else {
                    if is_root_free_timeout(free_r) {
                        clear_deferred_rusd_confirmed_recovery(g.gpu_id);
                    }
                    let _ = record_pending_root(g.gpu_id, client, owner, false);
                }
            } else {
                let _ = record_pending_root(g.gpu_id, client, owner, false);
            }
        }
        return false;
    }
    clear_pending_root_for(g.gpu_id, client);
    release_retired_trees_of(g, client);
    let root = Mirror {
        used: true,
        gpu: g.gpu_id,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        retired: None,
        root_orphaned: false,
        root_deferred_retries: 0,
        next: 0,
        instance_id: 0,
    };
    if add(root) {
        return true;
    }
    let free_r = g.rm_free(client, 0, client);
    if !pending_root_free_confirmed(free_r) {
        if is_root_free_timeout(free_r) {
            clear_deferred_rusd_confirmed_recovery(g.gpu_id);
        }
        let _ = record_pending_root(g.gpu_id, client, owner, false);
    }
    false
}

pub(crate) fn mirrored_client_exists(gpu_id: u32, client: u32) -> bool {
    find_root(gpu_id, client).is_some()
        || find_pending_root(gpu_id, client).is_some()
        || find_retired_root(gpu_id, client).is_some()
}

/// The 615+ RM's two table-less forwards (`rmapi::abi`): a GSS-legacy command (bit 15; `RmGssLegacyRpcCmd`, ahead of
/// any table) and any command on a BinaryApi object (`binapiControl_IMPL`). `Some(status)`: the answer, GSP-RM's or a
/// check's; never nvdriver's own 580 bodies. A block larger than the multi-record scratch limit is NOT_SUPPORTED.
/// `None`: neither rule applies.
#[inline(never)]
fn pass_through_gmc(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    use nv_rs_core::rmapi::abi;
    let admin = || unsafe { nv_rs_os_capable_admin() };
    let len = params.len() as u32;
    let checked = if abi::gss_legacy(abi::Abi::Gmc, cmd) {
        abi::gss_legacy_check(cmd, len, len != 0, admin())
    } else if let Some(privileged) = abi::binary_api(abi::Abi::Gmc, class) {
        if cmd & 0x3fff == 0 {
            return Some(0); // RMCTRL_IS_NULL_CMD: NV_OK before anything else
        }
        if privileged && !admin() {
            Err(ST_INSUFFICIENT_PERMISSIONS)
        } else {
            Ok(())
        }
    } else {
        return None;
    };
    // the largest block a GMC GSP_RM_CONTROL RPC carries across CONTINUATION_RECORDs inside SCRATCH_BYTES
    let max_payload = (nv_rs_core::gpu::gsp_gmc::gmc::max_rpc_size() as usize)
        .saturating_sub(nv_rs_core::gpu::gsp_rpc::RPC_HEADER_BYTES);
    let max_rpc = max_payload
        .saturating_mul(nv_rs_core::gpu::ga10x_gsp::RPC_LARGE_MAX_RECORDS)
        .min(crate::ga10x::SCRATCH_BYTES);
    let max_params = max_rpc.saturating_sub(nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES);
    let st = match checked {
        Err(st) => st,
        Ok(()) if params.len() > max_params => ST_NOT_SUPPORTED,
        Ok(()) => {
            if (class == 0x2080
                && cmd == 0x2080_8159
                && g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None))
                || g.rm_ctrl_cache.try_get(class, cmd, params)
            {
                return Some(0);
            }
            let cache_key_before = g.rm_ctrl_cache.pre_key(class, cmd, params);
            match g.rm_control_with_copyback(client, object, cmd, params) {
                Ok((0, false)) if !params.is_empty() => ST_INVALID_STATE,
                Ok((st, copied)) => {
                    if st == 0 && copied {
                        g.rm_ctrl_cache.store_info(class, cmd, params);
                        g.rm_ctrl_cache.store(class, cmd, cache_key_before, params);
                    }
                    st
                }
                Err(_) => ST_INVALID_STATE,
            }
        }
    };
    trace(
        b"gmc pass-through to GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        len,
        st,
    );
    Some(st)
}

/// `deviceCtrlCmdGpuGetClasslistV2_IMPL` of the 615 CPU-RM on an AD10x: `numClasses` (+0) and `classList[200]` (+4) from
/// the chip's class database, the engines being those GSP-RM reported (FIFO device info, static-info engine caps).
/// `None`: not an AD10x (the caller forwards as before).
#[inline(never)]
fn class_list_gmc(g: &Ga10xGpu, params: &mut [u8]) -> Option<u32> {
    use nv_rs_core::gpu::class_list_gmc::{local_class_db, class_list_into, CLASSLIST_MAX};
    let id = g.boot_id();
    if params.len() < 4 + 4 * CLASSLIST_MAX {
        return None;
    }
    let db = local_class_db(nv_rs_core::profile::current(), id.architecture, id.implementation)?;
    let seen = g.engine_topology();
    let (count, st) = match class_list_into(db, &seen, CLASSLIST_MAX, |i, class| {
        wr(params, 4 + 4 * i, class)
    }) {
        Ok(n) => (n, 0),
        Err(n) => (n, ST_INVALID_PARAM_STRUCT),
    };
    wr(params, 0, count as u32);
    Some(st)
}

/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (804 B) for every path that builds it (the control itself and its v1 form):
/// under 615 the CPU-RM's own answer ([`class_list_gmc`]), otherwise GSP-RM's.
fn class_list_v2(g: &mut Ga10xGpu, client: u32, object: u32, v2: &mut [u8]) -> Result<u32, i32> {
    if g.gmc() {
        if let Some(st) = class_list_gmc(g, v2) {
            return Ok(st);
        }
    }
    g.rm_control(client, object, 0x0080_0292, v2)
}

/// GSP-RM's reply to `NV2080_CTRL_CMD_BUS_GET_INFO_V2` / `NV2080_CTRL_CMD_GPU_GET_INFO_V2` completed with the entries
/// NVIDIA's kernel-side RM answers itself ([`cpu_rm_info`]: link capabilities, DMA flags, dma-buf capability), for
/// either GSP-RM release. Every path that sends these controls (the controls themselves, their v1 forms and the R620
/// translation) answers through here.
fn answer_cpu_rm_entries(g: &Ga10xGpu, cmd: u32, v2: &mut [u8]) {
    if v2.len() < 4 {
        return;
    }
    let n = (rd(v2, 0) as usize).min((v2.len() - 4) / 8);
    match cmd {
        0x2080_1823 => {
            cpu_rm_info::patch_bus_info_list(v2, 4, n, g.boot_id().arch_family(), || g.link_caps())
        }
        0x2080_0102 => cpu_rm_info::patch_gpu_info_list(v2, 4, n),
        _ => {}
    }
}

#[inline]
fn tail_route_is_default(params: &[u8], min_len: usize) -> bool {
    params.len() >= min_len && params[params.len() - 16..].iter().all(|&b| b == 0)
}

/// Resolves an inline `GET_INFO` parameter block from `g.rm_ctrl_cache` + host-side CPU-RM
/// handlers (`cpu_rm_info` / `patch_fb_info_v2_heap`) without hitting GSP-RM.
fn try_get_info_cached(g: &mut Ga10xGpu, class: u32, cmd: u32, params: &mut [u8]) -> bool {
    match cmd {
        0x2080_1823 => {
            let mut caps = None;
            let pci = g.pci;
            let family = g.boot_id().arch_family();
            g.rm_ctrl_cache.try_get_info(class, cmd, params, |idx| {
                let c = if cpu_rm_info::bus_info_needs_link_caps(idx) {
                    *caps.get_or_insert_with(|| crate::ga10x::Ga10xGpu::link_caps_for_pci(pci))
                } else {
                    cpu_rm_info::LinkCaps::default()
                };
                cpu_rm_info::bus_info(idx, c)
                    .or_else(|| cpu_rm_info::bus_gart_info(idx, family))
            })
        }
        0x2080_0102 => g
            .rm_ctrl_cache
            .try_get_info(class, cmd, params, cpu_rm_info::gpu_info),
        0x2080_1228 => {
            tail_route_is_default(params, 20)
                && g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None)
        }
        0x2080_1303 => g.rm_ctrl_cache.try_get_info(class, cmd, params, |idx| {
            matches!(idx, 0x09 | 0x12 | 0x16).then_some(0)
        }),
        0x2080_0810 | 0x2080_1109 => g.rm_ctrl_cache.try_get_info(class, cmd, params, |_| None),
        _ => false,
    }
}

/// Executes `0x2080_1228` (`NV2080_CTRL_CMD_GR_GET_INFO_V2`), using `g.rm_ctrl_cache`
/// when `default_route` (`grRouteInfo == 0`) holds and storing full replies back into cache.
#[inline(never)]
fn gr_info_v2_cached(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    default_route: bool,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if default_route && try_get_info_cached(g, 0x2080, 0x2080_1228, v2) {
        return Ok(0);
    }
    let res = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_1228, v2));
    if res == Ok(0) && default_route {
        g.rm_ctrl_cache.store_info(0x2080, 0x2080_1228, v2);
    }
    res
}

/// An inline info-list control to GSP-RM, its reply completed by [`answer_cpu_rm_entries`]. A success whose reply
/// does not carry the whole parameter block is answered with `NV_ERR_INVALID_STATE`: `v2` then still holds the
/// request, and its data fields would go back to the caller as GSP-RM's answer.
fn info_v2(
    g: &mut Ga10xGpu,
    class: u32,
    client: u32,
    object: u32,
    cmd: u32,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if try_get_info_cached(g, class, cmd, v2) {
        return Ok(0);
    }
    let r = match g.rm_control_with_copyback(client, object, cmd, v2) {
        Ok((0, false)) => Ok(ST_INVALID_STATE),
        Ok((st, copied)) => {
            if st == 0 && copied {
                answer_cpu_rm_entries(g, cmd, v2);
                g.rm_ctrl_cache.store_info(class, cmd, v2);
            }
            Ok(st)
        }
        Err(e) => Err(e),
    };
    r
}

/// Executes `0x2080_0170` (`NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`), serving from `g.rm_ctrl_cache`
/// when warm and filtering/caching only after a complete copyback (`Ok((0, true))`).
#[inline(never)]
fn gpu_engines_v2_cached(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    v2: &mut [u8],
) -> Result<u32, i32> {
    if g.rm_ctrl_cache.try_get(0x2080, 0x2080_0170, v2) {
        return Ok(0);
    }
    let st = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_0170, v2))?;
    if st == 0 {
        objs::kernel_view(g, 0x2080_0170, v2);
        g.rm_ctrl_cache.store(0x2080, 0x2080_0170, None, v2);
    }
    Ok(st)
}

/// Host-side `KernelWatchdog` controls (`0x2080_2205`, `0x2080_2209..=0x2080_220c`, `0x2080_2210`):
/// handled 100% by CPU-RM `ControlNode`, never forwarded to GSP-RM or `gsp_bringup`.
pub(crate) fn is_host_watchdog_control(cmd: u32) -> bool {
    nv_rs_core::rmapi::providers::kernel_rc::is_host_watchdog_control(cmd)
}

#[inline]
fn sync_compute_mode_rules(g: &mut Ga10xGpu, params: &[u8]) {
    if params.len() >= 4 {
        let rules = rd(params, 0);
        if rules < 4 {
            g.compute_mode_rules = rules;
            g.rm_ctrl_cache.invalidate_whole(0x2080_0131);
        }
    }
}

#[inline]
fn reconcile_cuda_limit(
    rollback: Option<(usize, u32)>,
    r: Result<(u32, bool), (i32, bool)>,
) {
    let Some((slot, prev)) = rollback else {
        return;
    };
    if matches!(r, Err((_, true)) | Ok((0x65, _))) {
        table()[slot].cuda_limit_desynced = true;
    } else {
        table()[slot].cuda_limit_refcnt = prev;
    }
}

/// Synchronizes `Mirror::cuda_limit_refcnt` when `0x0080_1909` (`CUDA_LIMIT_SET_CONTROL`)
/// fell back to native CPU-RM (`GpuProps::cuda_limit_refs`) and succeeded.
#[inline]
fn reconcile_cuda_limit_native_fallback(client: u32, object: u32, enable: u8) {
    if let Some(slot) = find_slot(client, object)
        && table()[slot].is_device()
        && !table()[slot].cuda_limit_desynced
    {
        let cur = table()[slot].cuda_limit_refcnt;
        table()[slot].cuda_limit_refcnt = if enable != 0 {
            cur.saturating_add(1)
        } else {
            cur.saturating_sub(1)
        };
    }
}

/// The parameter size GSP-RM takes for `cmd`: the active interface's table entry, which is the booted GSP-RM's
/// (`rmapi::abi`: 580.178.04 or 615.71.09). The inline V2 controls built from v1 lists are sized from here (0: not in
/// the table, so no entry fits).
fn gsp_param_size(cmd: u32) -> usize {
    nv_rs_core::rmapi::server::control_info(cmd).map_or(0, |m| m.param_size as usize)
}

/// `NV2080_CTRL_GR_GET_INFO_V2_PARAMS` of the booted GSP-RM: `(entries, grRouteInfo offset, bytes)`, from
/// [`gsp_param_size`]: `grInfoListSize`, `grInfoList[]` and the 8-aligned 16-byte route info at the end (580: 58,
/// +472, 488; 615: 63, +512, 528).
fn gr_info_v2_layout() -> (usize, usize, usize) {
    let bytes = gsp_param_size(0x2080_1228);
    (
        bytes.saturating_sub(20) / 8,
        bytes.saturating_sub(16),
        bytes,
    )
}

/// NVIDIA's kernel-side checks for a control before it goes to GSP-RM. `Err(status)` to answer with.
#[inline(never)]
fn validate(
    cmd: u32,
    params_len: usize,
    kernel_caller: bool,
    allow_nice_boost: bool,
) -> Result<(), u32> {
    let Some(m) = nv_rs_core::rmapi::server::control_info(cmd) else {
        return Err(ST_NOT_SUPPORTED);
    };
    if m.param_size as usize != params_len
        && !nv_rs_core::rmapi::server::extra_control_size_matches(cmd, params_len as u32)
    {
        return Err(ST_INVALID_ARGUMENT);
    }
    if kernel_caller {
        return Ok(());
    }
    if m.flags & RMCTRL_INTERNAL != 0 {
        return Err(ST_NOT_SUPPORTED);
    }
    let admin = unsafe { nv_rs_os_capable_admin() };
    if nv_rs_core::rmapi::abi::gss_legacy_privileged(cmd) && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if m.flags & RMCTRL_PRIVILEGED != 0
        && !admin
        && !nv_rs_core::rmapi::server::unprivileged_since_r615(cmd)
    {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    // Stock RM runs with the resource server's access rights on (`serverConstruct`: bRsAccessEnabled), so the
    // PRIVILEGED_IF_RS_ACCESS_DISABLED flag (0x20) never applies; the control's access right is checked instead
    // (`rsAccessCheckRights`). The only right in 580.178.04's table is RS_ACCESS_NICE (mask 0x2), on five controls:
    // SET_INTERLEAVE_LEVEL of groups and channels and RUNLIST_SET_SCHED_POLICY (these carry 0x20), MAKE_REALTIME
    // and RESTART_RUNLIST. RM grants it to admin callers only (`g_rsAccessMetadata`: ALLOW_PRIVILEGED, checked at
    // every use) — except when `gpu_desktop_boost` permits an allowlisted compositor to request `HIGH` interleave.
    if m.access_right != 0 && !admin && !allow_nice_boost {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if m.flags & (RMCTRL_NON_PRIVILEGED | RMCTRL_PRIVILEGED | RMCTRL_INTERNAL) == 0 {
        return Err(ST_INSUFFICIENT_PERMISSIONS); // kernel-only
    }
    Ok(())
}

/// An escape the native path accepts (its size, its node): only such a request may act before native execution.
fn accepted_escape(escape: u32, top: &[u8], control_node: bool) -> bool {
    let class = if escape == 0x2b && top.len() >= 16 { rd(top, 12) } else { 0 };
    matches!(
        nv_rs_core::rmapi::escape::route(escape, top.len(), control_node, class),
        nv_rs_core::rmapi::escape::Route::Accept { .. }
    )
}

fn owns_client(node: &Node, owner: u64, client: u32) -> bool {
    node.server.client_owner(client) == Some(owner)
        || find_owned_root_any(client, owner).is_some()
        || find_owned_pending_root_any(client, owner).is_some()
        || find_owned_retired_root_any(client, owner).is_some()
}

/// The GPU selected by a live `parent` handle of `client`, if `parent` resolves to a GPU-bound
/// live mirror, native class entry, or RUSD object. Returns `None` for the client root (`parent ==
/// 0 || parent == client`) or when `parent` does not resolve to any live GPU-bound object.
fn live_parent_gpu(node: &Node, client: u32, parent: u32) -> Option<u32> {
    if parent == 0 || parent == client {
        return None;
    }
    find(client, parent)
        .map(|m| m.gpu)
        .or_else(|| {
            node.classes
                .find(client, parent)
                .filter(|en| en.gpu_id != 0)
                .map(|en| en.gpu_id)
        })
        .or_else(|| node.classes.rusd.object_gpu(client, parent))
}

static RETAINED_TSG_RETRY_CURSOR: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

fn reconcile_retained_tsg(
    owner: u64,
    client: u32,
    object: u32,
    target_gpu: Option<u32>,
) -> Option<u32> {
    if let Some(gpu_id) = target_gpu {
        let g = ga10x::get(gpu_id)?;
        if !find_root(gpu_id, client).is_some_and(|root| root.owner == owner) {
            return None;
        }
        let r = objs::retry_tsg_free(g, client, object)?;
        if is_root_free_timeout(r) {
            clear_deferred_rusd_confirmed_recovery(gpu_id);
            return Some(ST_TIMEOUT);
        }
        return Some(status(r));
    }
    let mut active = [0u32; ga10x::MAX_GPUS];
    let mut count = 0usize;
    ga10x::each_active(|g| {
        if count < active.len() {
            active[count] = g.gpu_id;
            count += 1;
        }
    });
    if count == 0 {
        return None;
    }
    let start = RETAINED_TSG_RETRY_CURSOR.load(core::sync::atomic::Ordering::Relaxed) % count;
    let mut result = None;
    for offset in 0..count {
        let idx = (start + offset) % count;
        let gpu_id = active[idx];
        let Some(g) = ga10x::get(gpu_id) else {
            continue;
        };
        if !find_root(gpu_id, client).is_some_and(|root| root.owner == owner) {
            continue;
        }
        let Some(r) = objs::retry_tsg_free(g, client, object) else {
            continue;
        };
        let is_timeout = is_root_free_timeout(r);
        let st = if is_timeout { ST_TIMEOUT } else { status(r) };
        if result.is_none() || (result == Some(0) && st != 0) || is_timeout {
            result = Some(st);
        }
        if is_timeout {
            clear_deferred_rusd_confirmed_recovery(gpu_id);
            RETAINED_TSG_RETRY_CURSOR
                .store((idx + 1) % count, core::sync::atomic::Ordering::Relaxed);
            break;
        }
    }
    result
}

/// Before native execution: a control aimed at a mirrored object goes to GSP-RM, or is answered here when it is the
/// kernel side's own. `Some(ioctl result)` when handled.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pre(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: u64,
    control_node: bool,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    clear_pre_unmapped_dma();
    if escape == 0x29 && top.len() >= 16 {
        // NVOS00: hRoot, hObjectParent, hObjectOld, status
        let (client, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
        let caller_owns_client = owns_client(node, owner, client);
        let accepted = accepted_escape(escape, top, control_node);
        let parent_gpu = live_parent_gpu(node, client, parent);
        if accepted
            && caller_owns_client
            && node.classes.find(client, object).is_none()
            && node.classes.rusd.object_gpu(client, object).is_none()
            && let Some(st) = retry_retired(&mut node.gpu_nice, || {
                retired_devices_holding(client, object).find(|m| {
                    m.owner == owner
                        && m.object == object
                        && parent_gpu.is_none_or(|gpu| m.gpu == gpu)
                })
            })
        {
            wr(top, 12, st);
            return Some(0);
        }
        if let Some(st) = pre_free(node, owner, client, parent, object) {
            wr(top, 12, st);
            return Some(0);
        }
        // only an RM_FREE the native path accepts (size, node)
        if accepted {
            if object != client
                && caller_owns_client
                && find(client, object).is_none()
                && node.classes.find(client, object).is_none()
                && node.classes.rusd.object_gpu(client, object).is_none()
                && let Some(st) = reconcile_retained_tsg(owner, client, object, parent_gpu)
            {
                wr(top, 12, st);
                return Some(0);
            }
            free_channel_groups_first(
                node,
                engine,
                Some(owner),
                client,
                object,
                &mut FailedGpus::default(),
            );
        }
        return None;
    }
    // NV_ESC_RM_VID_HEAP_CONTROL FREE / HW_FREE free like NV_ESC_RM_FREE: same hooks.
    if escape == 0x4a {
        if let Some(object) = nv_rs_core::rmapi::node::vid_heap_free_handle(top) {
            // NVOS32: hRoot, hObjectParent (the device), status at +0x14
            let client = rd(top, 0);
            if let Some(st) = pre_free(node, owner, client, rd(top, 4), object) {
                wr(top, 0x14, st);
                return Some(0);
            }
        }
        return None;
    }
    if escape == 0x58 && top.len() >= 0x30 {
        if let Some(st) = pre_unmap_memory_dma(node, owner, top) {
            wr(top, 0x28, st);
            return Some(0);
        }
        return None;
    }
    if escape == 0x59 && top.len() >= 0x10 {
        // NV_ESC_RM_BIND_CONTEXT_DMA (NVOS49): +0x00 hClient, +0x04 hChannel, +0x08 hCtxDma, +0x0c status.
        // Intercept here for host-side `0x0002` ContextDma on live GSP-RM GPUs because NvDisplay
        // channels are stored as `Kind::Memory` in `Node` (not `Kind::Channel`), so letting
        // `Node::execute_full` run first would fail with `NV_ERR_INVALID_OBJECT_HANDLE` (0x22)
        // before `post_bind_ctxdma` ever runs.
        let (h_client, h_channel, h_ctxdma) = (rd(top, 0), rd(top, 4), rd(top, 8));
        if h_channel != 0 {
            if let Some(en) = node.classes.find(h_client, h_ctxdma) {
                if en.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma
                    && find_root(en.gpu_id, h_client).is_some_and(|r| r.owner == owner)
                    && disp_channel_num(node, h_client, h_channel).is_some()
                {
                    if let Some(g) = ga10x::get(en.gpu_id) {
                        let st =
                            disp_instmem_bind(g, node, en.gpu_id, h_client, h_ctxdma, h_channel);
                        wr(top, 0x0c, st);
                        return Some(0);
                    }
                }
            }
        }
        return None;
    }
    if escape != 0x2a || top.len() < 32 {
        return None;
    }
    let (client, object, cmd) = (rd(top, 0), rd(top, 4), rd(top, 8));
    // Host-side Display Context DMA instance memory controls (580.196.07
    // `ctxdmaCtrlCmd{Bind,Unbind,Update}Contextdma_IMPL` -> `instmem{Bind,Unbind,Update}ContextDma_IMPL`):
    // `0x0002` (`NV01_CONTEXT_DMA`) lives 100% host-side in open-RM and is not mirrored on GSP-RM.
    if matches!(cmd, 0x0002_0101..=0x0002_0103) {
        if let Some(en) = node.classes.find(client, object) {
            if en.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma
                && find_root(en.gpu_id, client).is_some_and(|r| r.owner == owner)
            {
                if let Some(g) = ga10x::get(en.gpu_id) {
                    let st = match cmd {
                        0x0002_0102 if params.len() >= 4 => {
                            disp_instmem_bind(g, node, en.gpu_id, client, object, rd(params, 0))
                        }
                        0x0002_0103 if params.len() >= 4 => {
                            disp_instmem_unbind(g, node, client, object, rd(params, 0))
                        }
                        0x0002_0101 if owner != KERNEL_MODESET_OWNER => ST_INSUFFICIENT_PERMISSIONS,
                        0x0002_0101 if params.len() >= 36 => {
                            disp_instmem_update(g, client, object, params)
                        }
                        _ => ST_INVALID_ARGUMENT,
                    };
                    wr(top, 28, st);
                    return Some(0);
                }
            }
        }
    }
    // Host-side `NV_MEMORY_MAPPER` (`0x00fe`, 580.196.07 `memmapperCtrlCmdSubmitOperations_IMPL`
    // `0x00fe_0101` and `memmapperCtrlCmdResizeQueue_IMPL` `0x00fe_0102`): executes batched
    // sparse MAP/UNMAP + `0x00da` semaphore wait/signal operations against GA10x page tables.
    if matches!(cmd, 0x00fe_0101 | 0x00fe_0102) {
        if let Some(st) = handle_mem_mapper_ctrl(node, engine, owner, client, object, cmd, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    // RM User Shared Data: `0xde` objects are nvdriver's (they map the GPU's buffer), their controls the kernel-side
    // RM's (`rmapi::rusd`)
    if matches!(
        cmd,
        rusd::CMD_REQUEST_DATA_POLL | rusd::CMD_REQUEST_POLL_INTERVAL
    ) {
        if let Some(st) = rusd_control(node, owner, client, object, cmd, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    let m = find(client, object)?;
    // the caller must own the client (nvdriver's server answers otherwise)
    if find_root(m.gpu, client).is_none_or(|r| r.owner != owner) {
        trace(
            b"control on another file's client: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    // Opt-in: ignore CUDA Force-P2 memory downclock (`NV0080_CTRL_CMD_PERF_CUDA_LIMIT_SET_CONTROL`,
    // `0x0080_1909`) so GDDR6/GDDR6X cards stay at full P0 memory clocks during CUDA compute.
    let mut cuda_limit_rollback: Option<(usize, u32)> = None;
    if cmd == 0x0080_1909 && m.is_device() && params.len() == 1 {
        if disable_cuda_p2() {
            wr(top, 28, 0);
            return Some(0);
        }
        // `kperfCudaLimitCtrlCmdSetControl` (`kern_cuda_limit.c:116-136`): refcounts
        // `nCudaLimitRefCnt` on `Device` and skips the GSP-RM RPC unless `0 <-> 1`.
        if let Some(slot) = find_slot(client, object) {
            if !table()[slot].cuda_limit_desynced {
                let prev = table()[slot].cuda_limit_refcnt;
                let next = if params[0] != 0 {
                    prev.saturating_add(1)
                } else if prev > 0 {
                    prev - 1
                } else {
                    wr(top, 28, nv_rs_core::rmapi::status::INVALID_REQUEST.0);
                    return Some(0);
                };
                table()[slot].cuda_limit_refcnt = next;
                if (prev != 0) == (next != 0) {
                    wr(top, 28, 0);
                    return Some(0);
                }
                cuda_limit_rollback = Some((slot, prev));
            }
        }
    }
    // Consume any host-tracked NVENC overflow lock (`0x2080_8164`, kind 0) before forwarding
    // release to GSP-RM so GSP-RM's slot count stays balanced.
    if cmd == 0x2080_8164
        && m.class == 0x2080
        && params.len() == 4
        && rd(params, 0) == 0
        && g.release_nvenc_overflow(client, object)
    {
        wr(top, 28, 0);
        return Some(0);
    }
    // the host-only controls below (`gsp_host_side_control`) stay on nvdriver's host Node on the GMCAPI path too:
    // 0x2080_8165 has bit 15 set, so the GSS-legacy rule of `pass_through_gmc` would otherwise send it to GSP-RM
    if g.gmc() && !nv_rs_core::rmapi::server::gsp_host_side_control(cmd) {
        if let Some(mut st) = pass_through_gmc(g, m.class, client, object, cmd, params) {
            if st == 0x69 && try_unlock_nvenc_acquire(g, m.class, client, object, cmd, params) {
                st = 0;
            }
            wr(top, 28, st);
            return Some(0);
        }
    }
    // Deprecated v1 NV2080_CTRL_CMD_FB_GET_INFO (0x2080_1301): not in NVOC_EXPORTED_METHOD_DEF;
    // translate its nested { index, data } list through GSP-RM 0x2080_1303 (FB_GET_INFO_V2)
    // and patch client-VRAM heap accounting identically to V2.
    if cmd == 0x2080_1301 && m.class == 0x2080 && params.len() == 16 {
        return fb_get_info_v1_gsp(g, node, m.gpu, client, object, top, params, nested);
    }
    // Deprecated v1 NV0080_CTRL_CMD_GPU_GET_CLASSLIST (0x0080_0201): its classList pointer
    // lives in `nested`; translate through GSP-RM 0x0080_0292 (GET_CLASSLIST_V2) so
    // stock nvidia-modeset.ko and userspace see real Turing–Blackwell display & 3D classes.
    if cmd == 0x0080_0201 && m.is_device() && params.len() >= 16 {
        return class_list_v1_gsp(g, client, object, top, params, nested);
    }
    // Deprecated v1 GET_CAPS pointer controls on Device (0x80): NEVER forward raw user pointers
    // into GSP-RM (which would panic GSP RISC-V); translate through their inline V2 counterparts.
    if m.is_device()
        && params.len() == 16
        && matches!(cmd, 0x0080_1102 | 0x0080_1301 | 0x0080_1701 | 0x0080_1b01)
    {
        return dev_get_caps_v1_gsp(g, client, object, cmd, top, params, nested);
    }
    // Deprecated v1 NV0080_CTRL_CMD_GR_GET_INFO (0x0080_1104): translate through GSP-RM
    // 0x2080_1228 (GR_GET_INFO_V2) on the client's subdevice (or internal subdevice).
    if cmd == 0x0080_1104 && m.is_device() && params.len() == 16 {
        let (sc, so) = match subdevice_of(client, m.gpu) {
            Some(sub) => (client, sub),
            None => (g.mem.info.client, g.mem.info.subdevice),
        };
        return dev_gr_get_info_v1_gsp(g, sc, so, top, params, nested);
    }
    // Deprecated v1 NV2080_CTRL_CMD_GPU_GET_ENGINES (0x2080_0123): translate through GSP-RM
    // 0x2080_0170 (GPU_GET_ENGINES_V2) + kernel_view filtering.
    if cmd == 0x2080_0123 && m.class == 0x2080 && params.len() == 16 {
        return gpu_get_engines_v1_gsp(g, client, object, top, params, nested);
    }
    // Deprecated v1 NV2080_CTRL_CMD_BUS_GET_INFO (0x2080_1802): translate through GSP-RM
    // 0x2080_1823 (BUS_GET_INFO_V2, 420 B); required by stock nvidia-modeset.ko on GA102.
    if cmd == 0x2080_1802 && m.class == 0x2080 && params.len() == 16 {
        return bus_get_info_v1_gsp(g, client, object, top, params, nested);
    }
    // Belt-and-suspenders: never send remaining v1 pointer controls raw to GSP-RM even when
    // `nested` is empty (e.g. null-pointer / zero-count probe). Also keep host-only `_nv057857rm`
    // (`0x2080_8165`) on host `Node` so GSP-RM does not log spurious `0x57` refusals.
    // NV0080_CTRL_CMD_HOST_GET_CAPS_V2 (`0x0080_1402`, flags 0x518: not ROUTE_TO_PHYSICAL) is the CPU-RM's own
    // (`deviceCtrlCmdHostGetCapsV2_IMPL` -> `kbusGetDeviceCaps`, identical in 580 and 615): the host bridge and the
    // chipset's IO coherence, which GSP-RM does not see (it set EXPLICIT_CACHE_FLUSH_REQD, trial 615-9); nvdriver's
    // native `providers::kernel_bus::host_caps` answers, as for the v1 form.
    // `0x2080_183c` (BUS_GET_PCI_INFO_V2) is newer than the 580.178.04 export table; it has a
    // synthetic descriptor for the pre-GSP path only, so keep it on host `Node` here as before.
    // CPU-RM's compute policy query (`0x2080_0195`) stays here too: GSP-RM refuses it with
    // `0x57`, and cuInit then returns 100.
    if nv_rs_core::rmapi::server::gsp_host_side_control(cmd) {
        return None;
    }
    let kernel_caller = owner == KERNEL_MODESET_OWNER;
    let has_nice_cap = unsafe { nv_rs_os_capable_admin() || nv_rs_os_capable_nice() };
    let allow_nice_boost = matches!(cmd, 0xa06c_0107 | 0xa06f_0109)
        && (has_nice_cap
            || (node.gpu_nice.config().desktop_boost
                && params.len() >= 4
                && rd(params, 0) == 2
                && crate::rmapi_node::on_can_unpriv_high_interleave(&node.gpu_nice)));
    if let Err(st) = validate(cmd, params.len(), kernel_caller, allow_nice_boost) {
        if st == ST_NOT_SUPPORTED && nv_rs_core::rmapi::server::control_info(cmd).is_none() {
            trace(
                b"control unknown to the tables: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            return None; // a command the tables do not know: nvdriver's own answer
        }
        wr(top, 28, st);
        trace(
            b"control refused (object, command, status)\0",
            object,
            cmd,
            st,
            0,
        );
        return Some(0);
    }
    match cmd {
        // NV2080_CTRL_CMD_RUSD_GET_SUPPORTED_FEATURES (flags 0x10b, not ROUTE_TO_PHYSICAL): the kernel-side RM's
        // `subdeviceCtrlCmdRusdGetSupportedFeatures_IMPL`, NON_POLLING | POLLING for a bare-metal GSP client. Answered
        // where the GPU has a buffer; GSP-RM's own answer describes GSP-RM, not the client side. A buffer GSP-RM did
        // not take (INIT_USER_SHARED_DATA failed) is never written: no feature then, so readers use the controls.
        c if c == rusd::cmd_get_supported_features()
            && g.gmc()
            && m.class == 0x2080
            && node.classes.rusd.buffer(m.gpu).is_some() =>
        {
            let features = if g.rusd_linked {
                rusd::FEATURES_GSP_CLIENT
            } else {
                0
            };
            wr(params, 0, features);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES (4 B): `deviceCtrlCmdGpuGetNumSubdevices_IMPL`
        // (`ogkm-620.73.04/.../device_ctrl.c:99-108`, flags 0x40b, no ROUTE_TO_PHYSICAL): always 1.
        0x0080_0280 if m.class == 0x80 && params.len() >= 4 => {
            wr(params, 0, 1);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 under 615: CPU-RM's own answer from its class database (stock does not
        // ask GSP-RM, whose list differs: `nv_rs_core::gpu::class_list_gmc`)
        0x0080_0292 if g.gmc() && m.is_device() => {
            if let Some(st) = class_list_gmc(g, params) {
                wr(top, 28, st);
                trace(
                    b"kernel-side: class list of the profile (count, status)\0",
                    rd(params, 0),
                    st,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_GPU_GET_PIDS, NV2080_CTRL_CMD_GPU_GET_PID_INFO (NVML's process list): the kernel side's own.
        // GSP-RM knows no processes and answers NOT_SUPPORTED.
        pi::CMD_GET_PIDS if m.class == 0x2080 => {
            let (id_type, id) = (rd(params, 0), rd(params, 4));
            let st = get_pids(node, m.gpu, params);
            wr(top, 28, st);
            trace(
                b"kernel-side: GET_PIDS (idType, id, processes, status)\0",
                id_type,
                id,
                rd(params, 8),
                st,
            );
            return Some(0);
        }
        pi::CMD_GET_PID_INFO if m.class == 0x2080 => {
            let st = get_pid_info(node, m.gpu, params);
            wr(top, 28, st);
            trace(
                b"kernel-side: GET_PID_INFO (entries, first pid, its result, status)\0",
                rd(params, 0),
                rd(params, 8),
                rd(params, 16),
                st,
            );
            return Some(0);
        }
        // NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
        0xc36f_0108 if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            if let Some(token) = objs::work_submit_token(g, client, object) {
                wr(params, 0, token);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: work submit token (channel, token)\0",
                    object,
                    token,
                    0,
                    0,
                );
                return Some(0);
            }
            trace(
                b"kernel-side: no work submit token (channel)\0",
                object,
                0,
                0,
                0,
            );
        }
        // NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX (`0xc36f_010a`, 4 B):
        // host-side on GSP-RM (`kchannelCtrlCmdGpfifoSetWorkSubmitTokenNotifIndex_IMPL`).
        0xc36f_010a if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            let idx = rd(params, 0);
            let st = objs::set_work_submit_token_notif_index(g, client, object, idx);
            wr(top, 28, st);
            trace(
                b"kernel-side: set work submit token notif index (channel, index, status)\0",
                object,
                idx,
                st,
                0,
            );
            return Some(0);
        }
        // NV906F_CTRL_CMD_GET_CLASS_ENGINEID (16 bytes): `kchannelCtrlCmdGetClassEngineid_IMPL`
        // (`kernel_channel.c:2946-2995`) + `kchannelGetClassEngineID_GM107`.
        0x906f_0101 if is_gsp_channel_class(m.class) && params.len() >= 16 => {
            let h_obj = rd(params, 0);
            if h_obj == 0 {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            }
            if h_obj == client {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let Some(child) = find(client, h_obj) else {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            };
            if child.parent != object {
                wr(top, 28, nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0);
                return Some(0);
            }
            if child.class != 0x9072 {
                let eff_engine_id = if child.engine_id != 0 {
                    child.engine_id
                } else {
                    let parent_engine = objs::channel_engine(g, client, object).unwrap_or(0);
                    let cached = if parent_engine != 0 {
                        descendant_engine_cache_get(
                            m.gpu,
                            child.class,
                            parent_engine,
                            child.descendant_alloc_key,
                        )
                    } else {
                        0
                    };
                    if cached != 0
                        && let Some(c_slot) = find_slot(client, h_obj)
                    {
                        table()[c_slot].engine_id = cached;
                    }
                    cached
                };
                if eff_engine_id != 0 {
                    write_class_engine_id(params, h_obj, child.class, eff_engine_id);
                    wr(top, 28, 0);
                    return Some(0);
                }
            }
        }
        // NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO (4 B): `subdeviceCtrlCmdGpuGetSimulationInfo_IMPL`
        // (`ogkm-620.73.04/.../subdevice_ctrl_gpu_kernel.c:1393-1413`, flags 0x40b): always NONE (0) on silicon.
        0x2080_0119 if m.class == 0x2080 && params.len() >= 4 => {
            wr(params, 0, 0);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_ID (4 bytes): `subdeviceCtrlCmdGpuGetId_IMPL` returns `gpuId`.
        0x2080_0142 if m.class == 0x2080 && params.len() >= 4 => {
            wr(params, 0, g.gpu_id);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE (4 bytes): 1 = idle, 2 = reserved.
        0x2080_0128 if m.class == 0x2080 && params.len() >= 4 => {
            wr(
                params,
                0,
                if g.compute_mode_res_client == 0 { 1 } else { 2 },
            );
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_ACQUIRE_COMPUTE_MODE_RESERVATION (0 bytes):
        // `subdeviceCtrlCmdGpuAcquireComputeModeReservation_IMPL` (`subdevice_ctrl_gpu_kernel.c:2190-2257`).
        0x2080_0145 if m.class == 0x2080 => {
            let st = match g.compute_mode_rules {
                0 => {
                    g.compute_mode_res_client = client;
                    0
                }
                1 | 3 if g.compute_mode_res_client == 0 => {
                    g.compute_mode_res_client = client;
                    0
                }
                _ => nv_rs_core::rmapi::status::STATE_IN_USE.0,
            };
            wr(top, 28, st);
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_RELEASE_COMPUTE_MODE_RESERVATION (0 bytes):
        // `subdeviceReleaseComputeModeReservation_IMPL` (`subdevice.c:450-478`).
        0x2080_0146 if m.class == 0x2080 => {
            let st = if g.compute_mode_res_client == client {
                g.compute_mode_res_client = 0;
                0
            } else {
                nv_rs_core::rmapi::status::STATE_IN_USE.0
            };
            wr(top, 28, st);
            return Some(0);
        }
        // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST: the ChIDs of the listed channels (nvdriver's adapter gives the handle
        // list as nested words and takes the ChIDs back in place); GA10x channels are the kernel side's
        0x0080_170d if m.is_device() && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count == 0 || nested.len() < count * 4 {
                trace(
                    b"channel list: no nested handles (count, nested bytes)\0",
                    count as u32,
                    nested.len() as u32,
                    0,
                    0,
                );
                return None;
            }
            for i in 0..count {
                let h = rd(nested, 4 * i);
                wr(
                    nested,
                    4 * i,
                    objs::channel_chid(g, client, h).unwrap_or(u32::MAX),
                );
            }
            wr(top, 28, 0);
            trace(
                b"kernel-side: channel list (count, first ChID)\0",
                count as u32,
                rd(nested, 0),
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE: the sum of the channel's context buffers
        0x2080_1218 if params.len() >= 16 => {
            let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
            if let Some((_, _, n)) =
                objs::channel_info(g, client, rd(params, 0), &mut ids, &mut pa, &mut size)
            {
                let total: u64 = size[..n].iter().sum();
                wr(params, 8, total as u32);
                wr(params, 12, (total >> 32) as u32);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: context buffer size (channel, bytes)\0",
                    rd(params, 0),
                    total as u32,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_CE_GET_CAPS_V2 (0x20802a03, 8 B: ceEngineType at +0, capsTbl[4] at +4):
        // GSP-RM serves CE_GET_ALL_CAPS (0x20802a0a, 136 B); translate through it + objs::kernel_view
        // so exposed CEs report exact 580.178.04 `subdeviceCtrlCmdCeGetCapsV2_IMPL` caps.
        0x2080_2a03 if m.class == 0x2080 && params.len() >= 6 => {
            return ce_get_caps_v2_gsp(g, client, object, top, params);
        }
        // Host-side Display Context DMA instance memory controls (580.178.04
        // `ctxdmaCtrlCmd{Bind,Unbind,Update}Contextdma_IMPL` -> `instmem{Bind,Unbind,Update}ContextDma_IMPL`):
        // GSP-RM does not own the 64 KiB display instance memory hash table (`0x2080_0a49`).
        0x0002_0102 if m.class == 0x0002 && params.len() >= 4 => {
            let h_channel = rd(params, 0);
            let st = disp_instmem_bind(g, node, m.gpu, client, object, h_channel);
            wr(top, 28, st);
            return Some(0);
        }
        0x0002_0103 if m.class == 0x0002 && params.len() >= 4 => {
            let h_channel = rd(params, 0);
            let st = disp_instmem_unbind(g, node, client, object, h_channel);
            wr(top, 28, st);
            return Some(0);
        }
        0x0002_0101 if m.class == 0x0002 && params.len() >= 36 => {
            let st = disp_instmem_update(g, client, object, params);
            wr(top, 28, st);
            return Some(0);
        }
        // Host-side OS_UNIX controls (580.178.04 `subdeviceCtrlCmdOsUnix*` / `deviceCtrlCmdOsUnix*`):
        // never handled by GSP-RM; answer directly on the host matching exact 580.178.04 status rules.
        0x2080_3d01 | 0x2080_3d02 if params.len() >= 4 => {
            let st = if matches!(rd(params, 0), 1 | 2) {
                0
            } else {
                ST_INVALID_ARGUMENT
            };
            wr(top, 28, st);
            return Some(0);
        }
        0x2080_3d03 | 0x2080_3d07 => {
            wr(top, 28, 0);
            return Some(0);
        }
        0x2080_3d08 if !params.is_empty() => {
            params[0] = 0;
            wr(top, 28, 0);
            return Some(0);
        }
        0x0080_1e01 if params.len() >= 4 => {
            let st = if matches!(rd(params, 0), 1..=3) {
                0
            } else {
                ST_INVALID_ARGUMENT
            };
            wr(top, 28, st);
            return Some(0);
        }
        0x0080_1e02 if params.len() >= 32 => {
            for b in params.iter_mut().take(32) {
                *b = 0;
            }
            wr(top, 28, 0);
            return Some(0);
        }
        // Host-side KernelWatchdog controls (`ogkm-620.73.04/src/nvidia/src/kernel/gpu/gr/kernel_watchdog.c:245-569`,
        // `kernel_watchdog_ctrl.c:89-160`, `g_subdevice_nvoc.c:11648-11746`): flags 0x8/0x18/0x118 (no ROUTE_TO_PHYSICAL);
        // handled 100% by CPU-RM `ControlNode`, never forwarded to GSP-RM.
        cmd if m.class == 0x2080 && is_host_watchdog_control(cmd) => {
            return None;
        }
        // NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION (20 B: event @ +0, action @ +4):
        // when `event` is a host-side non-stall engine notifier (`NV01_EVENT_NONSTALL_INTR`,
        // `eventConstruct_IMPL` `0x327d50`), handle locally without forwarding to GSP-RM
        // (which has no mirror of non-stall subdevice events and would return `0x40`).
        0x2080_0301 if m.class == 0x2080 && params.len() >= 8 => {
            let ev_idx = rd(params, 0);
            let action = rd(params, 4);
            if nv_rs_core::rmapi::event::nonstall_engine_exists(ev_idx)
                && node.classes.events.events.iter().flatten().any(|e| {
                    e.nonstall
                        && e.client == client
                        && e.source == object
                        && (e.notify_index & 0xffff) == ev_idx
                })
            {
                let st = if action <= 2 {
                    invalidate_fast_nonstall_table();
                    set_nonstall_action(client, g.gpu_id, object, ev_idx, action);
                    sync_fast_nonstall_table(node);
                    if action != 0 {
                        crate::ga10x_events::arm(g);
                    }
                    0
                } else {
                    ST_INVALID_ARGUMENT
                };
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_EVENT_SET_TRIGGER_FIFO (4 B: hEvent @ +0): 100% host-side in 580.196.07
        // (`subdeviceCtrlCmdEventSetTriggerFifo_IMPL` `0x2c2320` -> `engineNonStallIntrNotifyEvent`
        // for `MC_ENGINE_IDX_FIFO` / `NV2080_NOTIFIERS_FIFO_EVENT_MTHD = 35`), avoiding ~110 GSP-RM
        // RPCs/sec during Vulkan gameplay.
        0x2080_0308 if m.class == 0x2080 && params.len() >= 4 => {
            let h_event = rd(params, 0);
            let events = &node.classes.events;
            let mut kcb_ring_full = false;
            for e in events.events.iter().flatten() {
                if !e.nonstall || e.gpu_id != m.gpu {
                    continue;
                }
                if (e.notify_index & 0xffff) != 35 {
                    continue;
                }
                if h_event != 0 && (e.client != client || e.handle != h_event) {
                    continue;
                }
                if e.callback_fn != 0 {
                    let cb = crate::ga10x_events::PendingKernelCb {
                        client: e.client,
                        class: e.class,
                        h_event: e.handle,
                        data: 0,
                        status: 0,
                        callback_fn: e.callback_fn,
                        callback_arg: e.callback_arg,
                        ev_data: [0, 0],
                        ev_data_words: 0,
                    };
                    let _ = queue_or_defer_kcb(g, m.gpu, cb, &mut kcb_ring_full);
                } else if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
                    unsafe { nv_rs_rmapi_file_post(os.file) };
                }
            }
            if kcb_ring_full {
                unsafe extern "C" {
                    fn nv_rs_rmapi_engine_events_later();
                }
                unsafe { nv_rs_rmapi_engine_events_later() };
            }
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_FB_GET_INFO_V2 (`0x2080_1303`): when every requested index is a host-
        // managed VRAM heap metric (`0x09` HEAP_SIZE, `0x12` LARGEST_FREE_REGION, `0x16` HEAP_FREE),
        // answer directly on the host without a GSP-RM RPC.
        0x2080_1303 if m.class == 0x2080 && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count > 0
                && count <= 128
                && params.len() >= 4 + count * 8
                && (0..count).all(|i| matches!(rd(params, 4 + i * 8), 0x09 | 0x12 | 0x16))
            {
                let st = patch_fb_info_v2_heap(g, node, m.gpu, params)
                    .err()
                    .unwrap_or(0);
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_TIMER_GET_TIME (16 B: u64 time_nsec @ +0): host-side BAR0 PTIMER read
        // (`subdeviceCtrlCmdTimerGetTime_IMPL` -> `tmrGetCurrentTime_IMPL`), avoiding GSP-RM RPCs.
        0x2080_0401 if params.len() >= 8 => {
            let t = objs::ptimer(g);
            let _ = fw::wr64(params, 0, t);
            wr(top, 28, 0);
            return Some(0);
        }
        // NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: GSP-RM cannot read the CPU's clocks
        0x2080_0406 => {
            if let Some(st) = objs::time_correlation(g, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_PERF_BOOST (0x2080200a): CPU-RM control (no ROUTE_TO_PHYSICAL flag).
        // OpenRM's `kperfBoostSet_IMPL` translates it to `INTERNAL_PERF_BOOST_SET_2X` (0x20800a9a)
        // on the caller's own (client, subdevice) so GSP-RM tracks per-client boosts independently.
        // Return GSP-RM's status directly rather than falling back to the software no-op stub.
        fw::CMD_PERF_BOOST if m.class == 0x2080 => {
            let req = scratch(fw::LEN_INTERNAL_PERF_BOOST_SET_2X);
            let (flags, duration) = match fw::translate_perf_boost_2x(params, req) {
                Ok(v) => v,
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            };
            let r = g.rm_control(client, object, fw::CMD_INTERNAL_PERF_BOOST_SET_2X, req);
            let st = status(r);
            trace(
                b"control PERF_BOOST -> 0x20800a9a (object, flags, duration, status)\0",
                object,
                flags,
                duration,
                st,
            );
            wr(top, 28, st);
            return Some(0);
        }
        // NV2080_CTRL_CMD_BIOS_GET_INFO: deprecated v1 (`{ count; NvP64 list; }`), converted per
        // stock `CONVERT_TO_V2` (`rmapi_deprecated_control.c:568@580, :553@620`) to a single
        // `BIOS_GET_INFO_V2` (`0x2080_0810`: count, 15 inline `{ index, data }`, 124 bytes).
        // `count > 15` returns `OUT_OF_RANGE`; `count == 0` passes on to V2 without a list.
        0x2080_0802 if m.class == 0x2080 && params.len() >= 16 => {
            let Some(n) = v1_info_list_or_reply(
                top,
                params,
                nested,
                nv_rs_core::rmapi::gpu::BIOS_INFO_MAX_SIZE,
                true,
            ) else {
                return Some(0);
            };
            let v2 = scratch(124);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            let r = if try_get_info_cached(g, m.class, 0x2080_0810, v2) {
                Ok(0)
            } else {
                match g.rm_control_with_copyback(client, object, 0x2080_0810, v2) {
                    Ok((0, true)) => {
                        g.rm_ctrl_cache.store_info(m.class, 0x2080_0810, v2);
                        Ok(0)
                    }
                    Ok((0, false)) => Ok(ST_INVALID_STATE),
                    Ok((st, _)) => Ok(st),
                    Err(e) => Err(e),
                }
            };
            match r {
                Ok(0) => {
                    for i in 0..n {
                        wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                    }
                    wr(top, 28, 0);
                }
                Ok(ST_NOT_SUPPORTED) | Err(_) => return None,
                other => {
                    wr(top, 28, status(other));
                }
            }
            trace(
                b"control BIOS_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_INFO: its list is behind a user pointer (nested); GSP-RM gets GR_GET_INFO_V2
        // (0x20801228: count, inline { index, data }, route info: [`gr_info_v2_layout`]). Under 615 the caller's list
        // is GSP-RM's (63 entries, indices 0x00..=0x3e): one RPC.
        0x2080_1201 if m.class == 0x2080 && params.len() >= 32 && g.gmc() => {
            let n = rd(params, 0) as usize;
            let (max, route, bytes) = gr_info_v2_layout();
            if n > max || nested.len() < n * 8 {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let v2 = scratch(bytes);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            fw::copy(&mut v2[route..route + 16], &params[16..32]);
            let default_route = params[16..32].iter().all(|&b| b == 0);
            let r = gr_info_v2_cached(g, client, object, default_route, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        // Under 580 GSP-RM, R620 620.73.04 accepts up to 63 entries (indices 0x00..=0x3e); indices <= 0x39 are batched
        // to R580 GSP-RM and R620-only indices 0x3a..=0x3e are answered locally as 0.
        0x2080_1201 if m.class == 0x2080 && params.len() >= 32 => {
            use nv_rs_core::rmapi::r620_translate as r620;
            let n = rd(params, 0) as usize;
            let plan = match r620::gr_info_plan(n, nested) {
                Ok(p) => p,
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            };
            let total_fwd = plan.forwarded_len as usize;
            let mut start = 0usize;
            while start < total_fwd {
                let end = (start + r620::GR_INFO_MAX_580).min(total_fwd);
                let v2 = scratch(r620::SIZE_580_GR_INFO_V2);
                r620::gr_info_encode_batch(&plan, start, end, nested, &params[16..32], v2);
                // Decode only a complete 488-byte reply: `rm_control` returns `Ok(0)` without
                // replacing `v2` on a short copyback, which would decode the zeroed request.
                let r =
                    require_copyback(g.rm_control_with_copyback(client, object, 0x2080_1228, v2));
                if r != Ok(0) {
                    let st = status(r);
                    wr(top, 28, st);
                    trace(
                        b"control GR_GET_INFO (object, count, status)\0",
                        object,
                        n as u32,
                        st,
                        0,
                    );
                    return Some(0);
                }
                r620::gr_info_decode_batch(&plan, start, end, v2, nested);
                start = end;
            }
            r620::gr_info_fill_r620_only(&plan, nested);
            wr(top, 28, 0);
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_INFO (0x20800101): embedded user pointer `gpuInfoList`.
        // Translate to inline V2 (`0x20800102`: 564 bytes on 580, 580 on 615, 588 on 620).
        0x2080_0101 if m.class == 0x2080 && params.len() >= 16 => {
            let bytes = gsp_param_size(0x2080_0102);
            let max = bytes.saturating_sub(4) / 8;
            let Some(n) = v1_info_list_or_reply(top, params, nested, max, false) else {
                return Some(0);
            };
            let v2 = scratch(bytes);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            let r = info_v2(g, m.class, client, object, 0x2080_0102, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            return Some(0);
        }
        // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST (0x20800124): embedded user pointer `classList`.
        // Never forward raw userspace pointers to GSP-RM; answer via kernel-side fallback.
        0x2080_0124 => return None,
        0xa06c_0103 if params.len() >= 8 => {
            let written_us = u64::from(rd(params, 0)) | (u64::from(rd(params, 4)) << 32);
            let p = scratch(8);
            fw::copy(p, &params[..8]);
            let reply = g.rm_control_staged(client, object, cmd, p);
            if is_ga10x_ambiguous_staged(reply) {
                node.gpu_nice.invalidate_tsg_timeslice_by_obj(client, object, Some(written_us));
            }
            let st = direct_sched_status(reply)?;
            if st == 0 {
                node.gpu_nice.reconcile_direct_timeslice_write(client, object, written_us);
                crate::rmapi_node::drain_gpu_nice_sync_node(node);
            }
            wr(top, 28, st);
            return Some(0);
        }
        // SET_INTERLEAVE_LEVEL of a group or channel:
        // - Under 580.178.04 / 615.71.09 (`interleave_table_requires_nice == true`), stock CPU-RM sends the control
        //   to GSP-RM first and returns `NV_ERR_NOT_SUPPORTED` for any non-OK RPC status
        //   (`NV_CHECK_OR_RETURN(LEVEL_INFO, status == NV_OK, NV_ERR_NOT_SUPPORTED)` in
        //   `kchangrpapiCtrlCmdSetInterleaveLevel_IMPL` / `kchannelCtrlCmdSetInterleaveLevel_IMPL`), so GSP-RM's
        //   `INVALID_ARGUMENT` for `level > 2` reaches the caller as `NOT_SUPPORTED`.
        // - Under 620.73.04+ (`interleave_table_requires_nice == false`), CPU-RM calls
        //   `kfifoValidateInterleaveLevelAccess_IMPL` (`kernel_fifo.c:4408-4449`) before the RPC — returning
        //   `NV_ERR_INVALID_ARGUMENT` for `level > 2` and `NV_ERR_INSUFFICIENT_PERMISSIONS` for `HIGH` without
        //   `RS_ACCESS_NICE` — and propagates the RPC status directly via `NV_CHECK_OK_OR_RETURN(LEVEL_INFO, status)`.
        0xa06c_0107 | 0xa06f_0109 if params.len() >= 4 => {
            let req_level = rd(params, 0);
            let table_nice = nv_rs_core::gpu_nice::interleave_table_requires_nice(cmd);
            if req_level > 2 {
                wr(
                    top,
                    28,
                    nv_rs_core::gpu_nice::interleave_invalid_level_status(table_nice).0,
                );
                return Some(0);
            }
            let can_unpriv_high = crate::rmapi_node::on_can_unpriv_high_interleave(&node.gpu_nice);
            let eff_level = crate::rmapi_node::on_interleave_request(
                &mut node.gpu_nice,
                client,
                object,
                req_level,
                has_nice_cap,
            )
            .unwrap_or(req_level);
            if !nv_rs_core::gpu_nice::interleave_level_permitted(
                table_nice,
                req_level,
                eff_level,
                has_nice_cap,
                can_unpriv_high,
            ) {
                wr(top, 28, ST_INSUFFICIENT_PERMISSIONS);
                return Some(0);
            }
            let p = scratch(4);
            wr(p, 0, eff_level);
            let eff_lvl = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(eff_level);
            let r = g.rm_control_staged(client, object, cmd, p);
            if r == Ok(0) {
                if let Some(lvl) = eff_lvl {
                    node.gpu_nice
                        .reconcile_direct_interleave_write(client, object, lvl);
                }
                crate::rmapi_node::drain_gpu_nice_sync_node(node);
                wr(top, 28, 0);
            } else {
                if is_ga10x_ambiguous_staged(r) {
                    node.gpu_nice.invalidate_tsg_by_obj(client, object, eff_lvl);
                }
                wr(top, 28, interleave_staged_error_status(table_nice, r));
            }
            return Some(0);
        }
        0x2080_1210 if params.len() >= 32 => {
            let flags = rd(params, 0);
            let h_channel = rd(params, 4);
            let gfxp_mode = rd(params, 8);
            let cilp_mode = rd(params, 12);
            let p = scratch(32);
            fw::copy(p, &params[..32]);
            let reply = g.rm_control_staged(client, object, cmd, p);
            if is_ga10x_ambiguous_staged(reply) {
                use nv_rs_core::gpu_nice::ChannelModeWriteResult;
                let gfx_res = ((flags & 2) != 0).then_some(ChannelModeWriteResult::Unknown);
                let compute_res = ((flags & 1) != 0).then_some(ChannelModeWriteResult::Unknown);
                node.gpu_nice.record_channel_preempt_result(client, h_channel, gfx_res, compute_res);
            }
            let st = direct_sched_status(reply)?;
            if st == 0 {
                fw::copy(&mut params[..32], p);
                let (obs_gfx, obs_compute) =
                    nv_rs_core::gpu_nice::direct_ctxsw_preempt_observation(flags, gfxp_mode, cilp_mode);
                node.gpu_nice.observe_channel_preempt_ioctl(client, h_channel, obs_gfx, obs_compute);
            }
            wr(top, 28, st);
            return Some(0);
        }
        _ => {}
    }
    let abi = if g.gmc() {
        nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R620
    } else {
        nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R580
    };
    // A flat block would carry the caller's NvP64 into GSP-RM as a GSP-side pointer.
    if !nv_rs_core::gpu::gsp_pointer_controls::ga10x_route_forwards_flat(cmd, nested.is_empty())
        || nv_rs_core::gpu::gsp_pointer_controls::holds_user_pointer(abi, cmd)
    {
        trace(
            b"control with user pointers: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None; // other controls with user pointers: nvdriver's own
    }
    // the R620 translations target 580 GSP-RM; 615 GSP-RM takes the 615 interface's own sizes
    if !g.gmc() {
        if nv_rs_core::rmapi::r620_translate::is_unsupported_r620_control_on_580(cmd, params.len())
        {
            wr(top, 28, ST_NOT_SUPPORTED);
            return Some(0);
        }
        if let Some(target_len) =
            nv_rs_core::rmapi::r620_translate::target_580_size(cmd, params.len())
        {
            return forward_r620_resized_gsp(g, client, object, cmd, target_len, top, params);
        }
    }
    if cmd == 0x2080_121b
        && m.class == 0x2080
        && tail_route_is_default(params, 20)
        && g.gr_sm_order_cached
        && params.len() == g.gr_sm_order_len as usize
    {
        fw::copy(params, &g.gr_sm_order_buf[..params.len()]);
        wr(top, 28, 0);
        return Some(0);
    }
    if cmd == 0x2080_019f && m.class == 0x2080 && skyline_cache_get(m.gpu, params) {
        wr(top, 28, 0);
        return Some(0);
    }
    if g.rm_ctrl_cache.try_get(m.class, cmd, params) {
        wr(top, 28, 0);
        return Some(0);
    }
    if try_get_info_cached(g, m.class, cmd, params) {
        if cmd == 0x2080_1303 && params.len() >= 4 {
            if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        wr(top, 28, 0);
        return Some(0);
    }
    if m.class == 0x9096
        && matches!(
            cmd,
            0x9096_0101 | 0x9096_0102 | 0x9096_0104 | 0x9096_0105
        )
    {
        g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
        g.zbc_mutated = true;
    }
    let cache_key_before = g.rm_ctrl_cache.pre_key(m.class, cmd, params);
    let r = g.rm_control_with_copyback_staged(client, object, cmd, params);
    // Remove artificial GeForce 8-session concurrent NVENC limit (`0x2080_8163`, kind 0) when
    // GSP-RM rejects session 9+ with `0x69`, preserving staged fallback for all other outcomes.
    // On `0x69`, GSP-RM does not copy the 4-byte input param back (`copied == false`), so return
    // `NV_OK` directly rather than passing `(0, false)` into `route_control_copyback`.
    if matches!(r, Ok((0x69, _)))
        && try_unlock_nvenc_acquire(g, m.class, client, object, cmd, params)
    {
        trace(
            b"control -> GSP-RM (object, command, size, status)\0",
            object,
            cmd,
            params.len() as u32,
            0,
        );
        wr(top, 28, 0);
        return Some(0);
    }
    trace(
        b"control -> GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        params.len() as u32,
        err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
    );
    // The info lists whose entries are completed below require a reply so the request's data fields
    // cannot be returned as GSP-RM's answer (as `info_v2`).
    if matches!(r, Ok((0, false))) && matches!(cmd, 0x2080_1823 | 0x2080_0102) {
        reconcile_cuda_limit(cuda_limit_rollback, r);
        wr(top, 28, ST_INVALID_STATE);
        return Some(0);
    }
    // Hardware PMGR power policy/monitor controls (0x2080_a610..=0x2080_a61f, excluding
    // 0x2080_a613 which can use CPU-RM's recorded live-power responder) must never fall back
    // from GSP-RM's NOT_SUPPORTED to CPU-RM's hardcoded GV100 300 W defaults.
    if matches!(r, Ok((ST_NOT_SUPPORTED, _)))
        && (0x2080_a610..=0x2080_a61f).contains(&cmd)
        && cmd != 0x2080_a613
    {
        reconcile_cuda_limit(cuda_limit_rollback, r);
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    let copied_back = match fw::route_control_copyback(r, params.len()) {
        Some(Ok(copied)) => copied,
        Some(Err(st)) => {
            reconcile_cuda_limit(cuda_limit_rollback, r);
            wr(top, 28, st);
            return Some(0);
        }
        None => {
            reconcile_cuda_limit(cuda_limit_rollback, r);
            return None;
        }
    };
    if cmd == 0x2080_0130 && m.class == 0x2080 {
        sync_compute_mode_rules(g, params);
    }
    // the hwmon parsers read 580.178.04 reply layouts (0x2080a613 grew from 16916 to 79936 bytes in 615): in 615
    // mode the replies go to the caller untouched and nothing is mirrored into hwmon
    let mirror_hwmon = copied_back && !g.gmc();
    if cmd == 0x2080_0170 || cmd == 0x2080_2a0a {
        // answers NVIDIA's kernel side shapes from GSP-RM's (the engines it exposes, CE roles)
        objs::kernel_view(g, cmd, params);
    } else if cmd == 0x2080_1303 && params.len() >= 4 {
        // NV2080_CTRL_CMD_FB_GET_INFO_V2: client VRAM lives in the kernel-side heap
        // (`subdeviceCtrlCmdFbGetInfoV2_IMPL` 0x273ea0 / 0x274748), so HEAP_SIZE (0x09),
        // LARGEST_FREE_REGION_SIZE_KB (0x12), and HEAP_FREE (0x16) must come from
        // `Node`'s VRAM allocator.
        if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
            wr(top, 28, st);
            return Some(0);
        }
    } else if cmd == 0x0080_1307 && params.len() >= 3 {
        patch_fb_caps_gsp(params);
    } else if mirror_hwmon
        && matches!(
            cmd,
            0x2080_0513 | 0x2080_8546 | 0x2080_9004 | 0x2080_a097 | 0x2080_a613 | 0x2080_a61f
        )
    {
        sync_hwmon_from_gsp_reply(node, m.gpu, cmd, params);
    }
    // Zero-extra-RPC hwmon mirroring: forward any telemetry reply already fetched by NVML
    // (only when GSP-RM actually copied reply bytes back into `params`).
    if mirror_hwmon {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        if cmd == ht::CMD_THERMAL_CHANNEL_GET_INFO {
            if let Some(ch) = ht::parse_thermal_channel_info(params) {
                g.record_hwmon_therm_ch(ch);
            }
        } else if cmd == ht::CMD_VOLT_RAILS_GET_INFO {
            if let Some((mask, idx)) = ht::parse_volt_rails_info(params) {
                g.record_hwmon_volt_rail(mask, idx);
            }
        }
        let mut sample = ht::HwmonSample::default();
        if ht::mirror_control_reply_with_volt(
            cmd,
            params,
            g.primary_hwmon_therm_ch(),
            g.primary_hwmon_volt_rail(),
            &mut sample,
        ) {
            #[cfg(not(test))]
            unsafe {
                nv_rs_hwmon_update_sample(m.gpu, &sample);
            }
            let _ = (m.gpu, sample);
        }
    }
    if copied_back {
        answer_cpu_rm_entries(g, cmd, params);
        if cmd != 0x2080_1228 || tail_route_is_default(params, 20) {
            g.rm_ctrl_cache.store_info(m.class, cmd, params);
        }
        g.rm_ctrl_cache
            .store(m.class, cmd, cache_key_before, params);
        if cmd == 0x2080_019f && m.class == 0x2080 {
            skyline_cache_put(m.gpu, params);
        }
        if cmd == 0x2080_121b
            && m.class == 0x2080
            && tail_route_is_default(params, 20)
            && params.len() <= g.gr_sm_order_buf.len()
        {
            g.gr_sm_order_len = params.len() as u16;
            fw::copy(&mut g.gr_sm_order_buf[..params.len()], params);
            g.gr_sm_order_cached = true;
        }
        if cmd == 0x906f_0101 && is_gsp_channel_class(m.class) && params.len() >= 16 {
            let h_obj = rd(params, 0);
            if let Some(c_slot) = find_slot(client, h_obj) {
                let child = table()[c_slot];
                let eid = rd(params, 12);
                if child.class != 0x9072 && rd(params, 4) == (child.class & 0xffff) && eid != 0 {
                    table()[c_slot].engine_id = eid;
                    let parent_engine = objs::channel_engine(g, client, object).unwrap_or(0);
                    if parent_engine != 0 {
                        descendant_engine_cache_put(
                            m.gpu,
                            child.class,
                            parent_engine,
                            child.descendant_alloc_key,
                            eid,
                        );
                    }
                }
            }
        }
    }
    wr(top, 28, 0);
    Some(0)
}

/// Translates R620-sized RM controls accepted by `validate()` into R580 parameter layouts
/// inside `g.scratch` before forwarding them to R580 GSP-RM (`ga10x_gsp=1`), then expands
/// the reply back into the caller's R620 buffer.
#[inline(never)]
fn forward_r620_resized_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    target_len: usize,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<i32> {
    use nv_rs_core::rmapi::r620_translate as r620;
    if cmd == r620::CMD_GPU_GET_INFO_V2 {
        let plan = match r620::gpu_info_v2_plan(params) {
            Ok(p) => p,
            Err(st) => {
                wr(top, 28, st);
                return Some(0);
            }
        };
        let total_fwd = plan.forwarded_len as usize;
        let mut start = 0usize;
        while start < total_fwd {
            let end = (start + r620::GPU_INFO_V2_MAX_580).min(total_fwd);
            let r = g.rm_control_in_scratch(client, object, cmd, target_len, |v580| {
                r620::gpu_info_v2_encode_batch(&plan, start, end, params, v580);
                Ok(())
            });
            trace(
                b"control -> GSP-RM R620->580 (object, command, size, status)\0",
                object,
                cmd,
                target_len as u32,
                err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
            );
            let reply = r.map_err(|(e, published)| (e, published || start != 0));
            match fw::route_control_reply(reply)? {
                Ok(v580) => {
                    r620::gpu_info_v2_decode_batch(&plan, start, end, v580, params);
                }
                Err(st) => {
                    wr(top, 28, st);
                    return Some(0);
                }
            }
            start = end;
        }
        r620::gpu_info_v2_fill_r620_only(&plan, params);
        answer_cpu_rm_entries(g, cmd, params);
        wr(top, 28, 0);
        return Some(0);
    }

    let r = g.rm_control_in_scratch(client, object, cmd, target_len, |v580| {
        r620::encode_single_req(cmd, params, v580)
    });
    trace(
        b"control -> GSP-RM R620->580 (object, command, size, status)\0",
        object,
        cmd,
        target_len as u32,
        err(r.map(|(st, _)| st).map_err(|(e, _)| e)),
    );
    let st = match fw::route_control_reply(r) {
        Some(Ok(v580)) => match r620::decode_single_reply(cmd, v580, params) {
            Ok(()) => 0,
            Err(st) => st,
        },
        Some(Err(st)) => st,
        None => {
            // Only fall back to native handlers that explicitly understand R620 buffer layouts.
            if matches!(
                cmd,
                r620::CMD_GPU_GET_NAME_STRING | r620::CMD_GR_GET_GLOBAL_SM_ORDER
            ) {
                return None;
            }
            ST_NOT_SUPPORTED
        }
    };
    wr(top, 28, st);
    Some(0)
}

/// Translates `NV2080_CTRL_CMD_CE_GET_CAPS_V2` (`0x2080_2a03`, 8 B: `ceEngineType` at `+0`,
/// `capsTbl[4]` at `+4`) via GSP-RM `0x2080_2a0a` (`CE_GET_ALL_CAPS`, 136 B) + `objs::kernel_view`.
/// Verified against 580.178.04 `_nv057482rm`/`_nv057483rm`: COPY0..COPY9 (`9..19`) check the
/// `present` bitmask at `+0x80`; absent or out-of-range engines zero `capsTbl` and return `ST_NOT_SUPPORTED`.
#[inline(never)]
fn ce_get_caps_v2_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<i32> {
    let eng = rd(params, 0);
    let caps_end = params.len().min(8);
    if !(9..19).contains(&eng) {
        for b in &mut params[4..caps_end] {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    let idx = (eng - 9) as usize;
    let all = scratch(0x88);
    if !g.rm_ctrl_cache.try_get(0x2080, 0x2080_2a0a, all) {
        let r = require_copyback(g.rm_control_with_copyback(client, object, 0x2080_2a0a, all));
        if r != Ok(0) {
            wr(top, 28, status(r));
            return Some(0);
        }
        objs::kernel_view(g, 0x2080_2a0a, all);
        g.rm_ctrl_cache.store(0x2080, 0x2080_2a0a, None, all);
    }
    let present = u64::from(rd(all, 0x80)) | (u64::from(rd(all, 0x84)) << 32);
    if present & (1u64 << idx) == 0 {
        for b in &mut params[4..caps_end] {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        wr(top, 28, ST_NOT_SUPPORTED);
        return Some(0);
    }
    params[4] = all[2 * idx];
    params[5] = all[2 * idx + 1];
    for b in &mut params[6..caps_end] {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    wr(top, 28, 0);
    trace(
        b"control CE_GET_CAPS_V2 via 2a0a (eng, cap0, cap1)\0",
        eng,
        u32::from(params[4]),
        u32::from(params[5]),
        0,
    );
    Some(0)
}

/// Translates deprecated v1 `NV2080_CTRL_CMD_FB_GET_INFO` (`0x2080_1301`, 16 B + nested
/// `{ index, data }[count]`) through GSP-RM `0x2080_1303` (`FB_GET_INFO_V2`, 1028 B) and
/// applies `patch_fb_info_v2_heap` for client-side VRAM accounting.
/// Validates a v1 `{ count, listPtr }` header via [`v1_info_list_count`] /
/// [`v1_info_list_nonzero_count`], writing the RM error status to `top` on failure.
#[inline(never)]
fn v1_info_list_or_reply(
    top: &mut [u8],
    params: &[u8],
    nested: &[u8],
    max: usize,
    allow_zero: bool,
) -> Option<usize> {
    let res = if allow_zero {
        nv_rs_core::rmapi::gpu::v1_info_list_count(params, nested, max)
    } else {
        nv_rs_core::rmapi::gpu::v1_info_list_nonzero_count(params, nested, max)
    };
    match res {
        Ok(n) => Some(n),
        Err(st) => {
            wr(top, 28, st.0);
            None
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fb_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let Some(n) = v1_info_list_or_reply(
        top,
        params,
        nested,
        nv_rs_core::rmapi::gpu::FB_INFO_MAX_LIST_SIZE,
        false,
    ) else {
        return Some(0);
    };
    let v2 = scratch(1028);
    wr(v2, 0, n as u32);
    for i in 0..n {
        let idx = rd(nested, i * 8);
        wr(v2, 4 + i * 8, idx);
    }
    if !try_get_info_cached(g, 0x2080, 0x2080_1303, v2) {
        match g.rm_control_with_copyback(client, object, 0x2080_1303, v2) {
            Ok((0, true)) => {
                g.rm_ctrl_cache.store_info(0x2080, 0x2080_1303, v2);
            }
            Ok((0, false)) => {
                wr(top, 28, ST_INVALID_STATE);
                return Some(0);
            }
            _ => return None,
        }
    }
    if let Err(st) = patch_fb_info_v2_heap(g, node, gpu_id, v2) {
        wr(top, 28, st);
        return Some(0);
    }
    for i in 0..n {
        wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
    }
    wr(top, 28, 0);
    trace(
        b"control FB_GET_INFO v1->v2 (object, count, status)\0",
        object,
        n as u32,
        0,
        0,
    );
    Some(0)
}

/// Translates v1 `NV0080_CTRL_CMD_GPU_GET_CLASSLIST` (`0x0080_0201`, 16 B + nested `u32[]`)
/// through GSP-RM `0x0080_0292` (`GET_CLASSLIST_V2`, 804 B inline).
#[inline(never)]
fn class_list_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let v2 = scratch(804);
    let r = class_list_v2(g, client, object, v2);
    if r != Ok(0) {
        return None;
    }
    let total = (rd(v2, 0) as usize).min(200);
    let list_ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if list_ptr == 0 {
        wr(params, 0, total as u32);
        wr(top, 28, 0);
    } else {
        let cap = rd(params, 0) as usize;
        let max_n = cap.min(nested.len() / 4);
        let copy_n = total.min(max_n);
        for i in 0..copy_n {
            wr(nested, i * 4, rd(v2, 4 + i * 4));
        }
        if total > max_n {
            wr(top, 28, ST_INVALID_PARAM_STRUCT);
        } else {
            wr(params, 0, total as u32);
            wr(top, 28, 0);
        }
    }
    trace(
        b"control GET_CLASSLIST v1->v2 (object, count, has_list)\0",
        object,
        total as u32,
        u32::from(list_ptr != 0),
        0,
    );
    Some(0)
}

/// Patches `NV0080_CTRL_FB_CAPS` (`0x0080_1301` / `0x0080_1307`, 3 B) to match stock 580.196.07
/// host `memmgrGetDeviceCaps` (`nv-kernel.o_binary` `0x2570d0` / `0x257197..0x2571a0`):
/// GSP-RM does not own the host PMA scrubber (`PDB_PROP_MEMMGR_SCRUB_ON_FREE_ENABLED` at
/// `MemoryManager + 0x470`, enabled by default on GP100+/TU102+/GA102+), so its `0x0080_1307`
/// reply omits `capsTbl[2] & 0x02` (`NV0080_CTRL_FB_CAPS_VIDMEM_ALLOCS_ARE_CLEARED`).
/// Without that bit, `libnvidia-eglcore.so` falls back to a legacy userspace `NV902D`
/// `A8R8G8B8` solid-fill scrub inside `vkAllocateMemory` on 32-bit block-linear allocations,
/// which triggers `Xid 13: 2D KIND Violation` on dedicated `VK_FORMAT_D24_UNORM_S8_UINT`
/// (`NV_MMU_PTE_KIND_S8Z24 = 0x03`).
fn patch_fb_caps_gsp(caps: &mut [u8]) {
    if caps.len() >= 3 {
        caps[2] |= 0x02;
    }
}

/// Translates v1 `NV0080_CTRL_CMD_{GR,FB,FIFO,HOST}_GET_CAPS` (`0x0080_1102`, `0x0080_1301`,
/// `0x0080_1701`, `0x0080_1b01`, 16 B + nested `u8[capsTblSize]`) through their inline GSP-RM
/// V2 counterparts (`0x0080_1109` 48 B, `0x0080_1307` 3 B, `0x0080_1713` 2 B, `0x0080_1b02` 12 B).
#[inline(never)]
fn dev_get_caps_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let (v2_cmd, v2_len, tbl_len) = match cmd {
        0x0080_1102 => (0x0080_1109u32, 48usize, 23usize),
        0x0080_1301 => (0x0080_1307u32, 3usize, 3usize),
        0x0080_1701 => (0x0080_1713u32, 2usize, 2usize),
        0x0080_1b01 => (0x0080_1b02u32, 12usize, 8usize),
        _ => return None,
    };
    let req_len = rd(params, 0) as usize;
    let ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if ptr == 0 || req_len == 0 || nested.len() < req_len {
        wr(top, 28, ST_INVALID_ARGUMENT);
        return Some(0);
    }
    let v2 = scratch(v2_len);
    if !g.rm_ctrl_cache.try_get(0x0080, v2_cmd, v2) {
        let r = require_copyback(g.rm_control_with_copyback(client, object, v2_cmd, v2));
        trace(
            b"control GET_CAPS v1->v2 (v1, v2, req_len, status)\0",
            cmd,
            v2_cmd,
            req_len as u32,
            err(r),
        );
        if r != Ok(0) {
            wr(top, 28, status(r));
            return Some(0);
        }
        if cmd == 0x0080_1301 {
            patch_fb_caps_gsp(v2);
        }
        g.rm_ctrl_cache.store(0x0080, v2_cmd, None, v2);
    }
    fw::zero(&mut nested[..req_len]);
    let copy_n = req_len.min(tbl_len);
    fw::copy(&mut nested[..copy_n], &v2[..copy_n]);
    wr(top, 28, 0);
    Some(0)
}

/// Translates v1 `NV0080_CTRL_CMD_GR_GET_INFO` (`0x0080_1104`, 16 B + nested `{index, data}[n]`)
/// through GSP-RM `0x2080_1228` (`NV2080_CTRL_CMD_GR_GET_INFO_V2`, [`gr_info_v2_layout`]).
#[inline(never)]
fn dev_gr_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    sub_client: u32,
    sub_object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let n = rd(params, 0) as usize;
    let (max, _, bytes) = gr_info_v2_layout();
    if n == 0 || n > max || nested.len() < n * 8 {
        wr(top, 28, ST_INVALID_ARGUMENT);
        return Some(0);
    }
    let v2 = scratch(bytes);
    wr(v2, 0, n as u32);
    for i in 0..n {
        wr(v2, 4 + i * 8, rd(nested, i * 8));
    }
    let r = gr_info_v2_cached(g, sub_client, sub_object, true, v2);
    if r == Ok(0) {
        for i in 0..n {
            wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
        }
    }
    wr(top, 28, status(r));
    trace(
        b"control DEV_GR_GET_INFO v1->v2 (sub, count, status)\0",
        sub_object,
        n as u32,
        status(r),
        0,
    );
    Some(0)
}

/// Translates v1 `NV2080_CTRL_CMD_GPU_GET_ENGINES` (`0x2080_0123`, 16 B + optional `u32[n]`)
/// through GSP-RM `0x2080_0170` (`GPU_GET_ENGINES_V2`, 340 B) + `objs::kernel_view`.
#[inline(never)]
fn gpu_get_engines_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let v2 = scratch(340);
    let r = gpu_engines_v2_cached(g, client, object, v2);
    if r != Ok(0) {
        wr(top, 28, status(r));
        return Some(0);
    }
    let total = (rd(v2, 0) as usize).min(84);
    let ptr = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
    if ptr == 0 {
        wr(params, 0, total as u32);
        wr(top, 28, 0);
    } else {
        let cap = rd(params, 0) as usize;
        let max_n = cap.min(nested.len() / 4);
        let copy_n = total.min(max_n);
        for i in 0..copy_n {
            wr(nested, i * 4, rd(v2, 4 + i * 4));
        }
        wr(params, 0, copy_n as u32);
        wr(top, 28, if total > max_n { 0x3a } else { 0 });
    }
    trace(
        b"control GPU_GET_ENGINES v1->v2 (object, count, has_list)\0",
        object,
        total as u32,
        u32::from(ptr != 0),
        0,
    );
    Some(0)
}

/// Translates v1 `NV2080_CTRL_CMD_BUS_GET_INFO` (`0x2080_1802`, 16 B + nested `{index, data}[n]`)
/// through GSP-RM `0x2080_1823` (`NV2080_CTRL_CMD_BUS_GET_INFO_V2`, 420 B).
#[inline(never)]
fn bus_get_info_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &[u8],
    nested: &mut [u8],
) -> Option<i32> {
    let Some(n) = v1_info_list_or_reply(
        top,
        params,
        nested,
        nv_rs_core::rmapi::gpu::BUS_INFO_MAX_LIST_SIZE,
        false,
    ) else {
        return Some(0);
    };
    let v2 = scratch(420);
    wr(v2, 0, n as u32);
    for i in 0..n {
        wr(v2, 4 + i * 8, rd(nested, i * 8));
    }
    let r = info_v2(g, 0x2080, client, object, 0x2080_1823, v2);
    if matches!(r, Err(_) | Ok(ST_NOT_SUPPORTED)) {
        return None;
    }
    if r == Ok(0) {
        for i in 0..n {
            wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
        }
    }
    wr(top, 28, status(r));
    trace(
        b"control BUS_GET_INFO v1->v2 (object, count, status)\0",
        object,
        n as u32,
        status(r),
        0,
    );
    Some(0)
}

/// A global TGID in the calling task's PID namespace; 0 when it cannot see it.
fn ns_pid(pid: u32) -> u32 {
    use nv_rs_core::rmapi::memory::OsMemory;
    crate::rmapi_node::memory_os::KernelOs.caller_ns_pid(pid)
}

/// `NV2080_CTRL_CMD_GPU_GET_PIDS`: the processes whose clients hold the asked object on this GPU
/// (`gpuGetProcWithObject_IMPL`). The mirrors are the objects user clients have on it: a subdevice for
/// `NV20_SUBDEVICE_0`, else an object of the asked class under one of the GPU's channels (a `ChannelDescendant`).
#[inline(never)]
fn get_pids(node: &Node, gpu: u32, params: &mut [u8]) -> u32 {
    let query = match pi::pid_query(params) {
        Ok(q) => q,
        Err(st) => return st.0,
    };
    let mut count = 0;
    let live = live_mirrors();
    for m in live.clone() {
        if m.gpu != gpu {
            continue;
        }
        let holds = match query {
            pi::PidQuery::Subdevice => m.class == 0x2080,
            pi::PidQuery::ChannelObject(class) => {
                m.class == class
                    && live.clone().any(|p| {
                        p.client == m.client
                            && p.object == m.parent
                            && is_gsp_channel_class(p.class)
                    })
            }
            pi::PidQuery::Nothing => false,
        };
        if holds {
            // The caller's PID namespace view, as on the native path (node.rs).
            let pid = ns_pid(node.server.client_pid(m.client).unwrap_or(0));
            count = pi::pids_add(params, count, pid);
            if count == pi::GET_PIDS_MAX {
                break;
            }
        }
    }
    pi::pids_finish(params, count);
    0
}

/// `NV2080_CTRL_CMD_GPU_GET_PID_INFO`: the video memory the clients of the asked processes hold on this GPU
/// (`gpuFindClientInfoWithPidIterator_IMPL`, `_gpuCollectMemInfo`), from `Node`'s memory objects.
#[inline(never)]
fn get_pid_info(node: &mut Node, gpu: u32, params: &mut [u8]) -> u32 {
    let count = match pi::pid_info_begin(params) {
        Ok(n) => n,
        Err(st) => return st.0,
    };
    let server = &node.server;
    let r = node
        .classes
        .memory
        .video_usage(gpu, |client, bytes, share| {
            let pid = ns_pid(server.client_pid(client).unwrap_or(0));
            pi::pid_info_add(params, count, pid, bytes, share);
        });
    match r {
        Ok(()) => 0,
        Err(st) => st.0,
    }
}

/// Mirrors live GSP-RM thermal, power, clock, utilization, and limit replies into `GpuFacts`
/// and Linux `/sys/class/hwmon` without issuing extra RPCs. Publishes ONLY the fields decoded
/// from the current reply via a field-masked `HwmonSample` so partial replies (such as clocks)
/// never republish stale cached fields or touch unrelated hwmon sensors.
#[inline(never)]
fn sync_hwmon_from_gsp_reply(node: &mut Node, gpu_id: u32, cmd: u32, params: &[u8]) {
    use nv_rs_core::gpu::hwmon_telemetry as ht;
    use nv_rs_core::rmapi::nvml_ctrl;
    let mut sample = ht::HwmonSample::default();
    match cmd {
        0x2080_a61f => {
            if let Some(mw) = nvml_ctrl::parse_pmgr_pwr_limit_mw(params) {
                sample.power_cap_uw = u64::from(mw) * 1000;
                sample.valid_mask |= ht::VALID_POWER_CAP;
            }
        }
        0x2080_8546 => {
            if let Some((ev, temp_c)) = nvml_ctrl::parse_thermal_event_temp_c(params) {
                match ev {
                    0x0d => {
                        sample.temp_max_mc = (temp_c as i32).saturating_mul(1000);
                        sample.valid_mask |= ht::VALID_TEMP_MAX;
                    }
                    0x16 => {
                        sample.temp_crit_mc = (temp_c as i32).saturating_mul(1000);
                        sample.valid_mask |= ht::VALID_TEMP_CRIT;
                    }
                    _ => {}
                }
            }
        }
        0x2080_0513 => {
            if let Some(c) = nvml_ctrl::parse_thermal_system_execute_v2_temp_c(params) {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.temp_celsius = c as i32;
                }
                if (1..=150).contains(&c) {
                    sample.temp_mc = (c as i32) * 1000;
                    sample.valid_mask |= ht::VALID_TEMP;
                }
            }
        }
        0x2080_a613 => {
            if let Some(mw) = nvml_ctrl::parse_pmgr_pwr_monitor_mw(params) {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_power_mw = mw;
                }
                if mw > 0 {
                    sample.power_uw = u64::from(mw) * 1000;
                    sample.valid_mask |= ht::VALID_POWER;
                }
            }
        }
        0x2080_9004 => {
            let (gpc, mclk) = nvml_ctrl::parse_clk_info_v2_khz(params);
            if let Some(khz) = gpc {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_gpc_khz = khz;
                }
                if khz >= 1000 {
                    sample.gpc_mhz = khz / 1000;
                    sample.valid_mask |= ht::VALID_GPC_CLK;
                }
            }
            if let Some(khz) = mclk {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_mclk_khz = khz;
                    f.live_mclk_observed = true;
                }
                if khz >= 1000 {
                    sample.mem_mhz = khz / 1000;
                    sample.valid_mask |= ht::VALID_MEM_CLK;
                }
            }
        }
        0x2080_a097 => {
            let (gpu_pct, mem_pct) = nvml_ctrl::parse_perf_util_v2_pct(params);
            if let Some(pct) = gpu_pct {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_gpu_util_pct = pct;
                }
                sample.gpu_util_pct = pct.min(100);
                sample.valid_mask |= ht::VALID_GPU_UTIL;
            }
            if let Some(pct) = mem_pct {
                if let Some(f) = node.gpus.facts_mut(gpu_id) {
                    f.live_mem_util_pct = pct;
                }
                sample.mem_util_pct = pct.min(100);
                sample.valid_mask |= ht::VALID_MEM_UTIL;
            }
        }
        _ => {}
    }
    if sample.valid_mask != 0 {
        #[cfg(not(test))]
        unsafe {
            nv_rs_hwmon_update_sample(gpu_id, &sample);
        }
        let _ = (gpu_id, sample);
    }
}

/// Overrides client-VRAM indices (`RAM_SIZE` 0x07 and `TOTAL_RAM_SIZE` 0x08 when capped,
/// `HEAP_SIZE` 0x09, `LARGEST_FREE_REGION_SIZE_KB` 0x12, `HEAP_FREE` 0x16) in a `0x2080_1303`
/// (`NV2080_CTRL_CMD_FB_GET_INFO_V2`) reply using the kernel-side client heap
/// `[client_base, client_last]`, effective `vram_limit_bytes`, and `Node`'s live video-memory accounting.
#[inline(never)]
fn patch_fb_info_v2_heap(
    g: &Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    params: &mut [u8],
) -> Result<(), u32> {
    let count = (rd(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return Ok(());
    }
    let mut needs_ram = false;
    let mut needs_total = false;
    let mut needs_free = false;
    let mut needs_largest_free = false;
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x07 | 0x08 if g.mem.vram_limit_bytes != 0 => needs_ram = true,
            0x09 => needs_total = true,
            0x12 => needs_largest_free = true,
            0x16 => needs_free = true,
            _ => {}
        }
    }
    if !needs_ram && !needs_total && !needs_free && !needs_largest_free {
        return Ok(());
    }
    let region = nv_rs_core::rmapi::memory::Extent {
        base: g.mem.client_base,
        last: g.mem.client_last,
    };
    let total = if region.base <= region.last {
        region.last.saturating_sub(region.base).saturating_add(1)
    } else {
        0
    };
    let (free, largest_free) = if needs_free || needs_largest_free {
        let (used, largest_free) = node
            .classes
            .memory
            .video_heap_stats(gpu_id, region)
            .map_err(|st| st.0)?;
        (total.saturating_sub(used), largest_free)
    } else {
        (0, 0)
    };
    // HEAP_SIZE: the stock CPU-RM's PMA total for GSP-RM's region table (CUDA's total memory) where the boot decoded
    // one (615: `Ga10xMem::pma_total`; 0 otherwise). The kernel-side pool counts as in use, as the stock RM's own
    // PMA allocations do: HEAP_FREE stays what the client allocator can still hand out. A VRAM limit (`vram_limit_mb`)
    // caps it as it caps RAM_SIZE and the client region.
    let pma_total = match g.mem.vram_limit_bytes {
        0 => g.mem.pma_total(),
        limit => g.mem.pma_total().min(limit),
    };
    nv_rs_core::rmapi::gpu::patch_fb_info_v2_gsp_reply(
        params,
        g.mem.vram_limit_bytes,
        total.max(pma_total),
        free,
        largest_free,
    );
    Ok(())
}

/// Cleans up display instance-memory bindings and host modeset records when a `0x29`
/// (`RM_FREE`) escape is forwarded directly to GSP-RM via `gsp_bringup::forward_escape`
/// (which returns before `gsp_route::post`). Runs only when the forwarded free succeeded.
#[inline(never)]
pub(crate) fn post_forwarded_free(gpu_id: u32, top: &[u8]) {
    clear_pre_unmapped_dma();
    if top.len() < 16 || rd(top, 12) != 0 {
        return;
    }
    let (root, object) = (rd(top, 0), rd(top, 8));
    if object == root {
        if let Some(g) = ga10x::get(gpu_id) {
            disp_instmem_unbind_client(g, root);
        }
        purge_modeset_client(Some(gpu_id), root);
    } else if let Some(g) = ga10x::get(gpu_id) {
        disp_instmem_unbind_all(g, root, object);
        purge_and_unbind_modeset(Some(g), Some(gpu_id), root, object);
    } else {
        purge_and_unbind_modeset(None, Some(gpu_id), root, object);
    }
}

/// After a successful native execution: device / subdevice allocations and frees mirrored into GSP-RM, and the
/// GSP-RM objects of a GA10x GPU given their kernel-side parts. A GSP-RM failure is returned in the escape's status.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn post(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    owner: u64,
    value: i32,
) {
    // RUSD objects freed by this escape (or before it) drop out of what GSP-RM polls
    rusd_reconcile(node);
    // mapped 620 shadows of GSP-RM 580 buffers are kept current by the node's RUSD work
    let ms = rusd_shadow_interval(node);
    if ms != 0 {
        unsafe { nv_rs_rusd_schedule(ms) };
    }
    if value != 0 {
        node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
        clear_pre_unmapped_dma();
        return;
    }
    match escape {
        0x2a if top.len() >= 32 => {
            let cmd = rd(top, 8);
            let st = rd(top, 28);
            if cmd == 0x0080_1909 && st == 0 && params.len() == 1 && !disable_cuda_p2() {
                let (client, object) = (rd(top, 0), rd(top, 4));
                reconcile_cuda_limit_native_fallback(client, object, params[0]);
            }
            if cmd == 0x2080_0130 && st == 0 {
                let (client, object) = (rd(top, 0), rd(top, 4));
                if let Some(m) = find(client, object)
                    && m.class == 0x2080
                    && let Some(g) = ga10x::get(m.gpu)
                {
                    sync_compute_mode_rules(g, params);
                }
            }
            if matches!(cmd, 0x00da_0003 | 0x00da_0004) && matches!(st, 0 | 0x7b) {
                let (client, object) = (rd(top, 0), rd(top, 4));
                if let Some(en) = node.classes.find(client, object) {
                    if let Some(g) = ga10x::get(en.gpu_id) {
                        crate::ga10x_events::arm(g);
                    }
                }
                let mut remaining = MAX_MM_OPS_PER_DRAIN;
                let (fired_any, still_waiting) =
                    poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining);
                // Userspace `nv_rs_rmapi_ioctl` drains `kcb_ring` synchronously right after
                // releasing `nv_rs_rmapi_lock` (<1 us). Kernel modeset callers (`nvidia-modeset.ko`)
                // may hold `nvkms_lock` across `nv_rs_modeset_op`, so dispatch `fired_any` via a
                // 0-delay workqueue item instead of re-entering `nvidia-modeset.ko` synchronously.
                if fired_any && owner == KERNEL_MODESET_OWNER {
                    unsafe extern "C" {
                        fn nv_rs_rmapi_engine_events_now();
                    }
                    unsafe { nv_rs_rmapi_engine_events_now() };
                } else if still_waiting {
                    unsafe extern "C" {
                        fn nv_rs_rmapi_engine_events_later();
                    }
                    unsafe { nv_rs_rmapi_engine_events_later() };
                }
            } else if cmd == 0x00da_0002 && st == 0 && params.len() >= 8 && rd(params, 4) > 0 {
                // NV_SEMAPHORE_SURFACE_CTRL_CMD_BIND_CHANNEL (0x00da_0002): arm non-stall engine
                // interrupts on the channel's GA10x GPU when notifyIndices are bound.
                let client = rd(top, 0);
                let h_channel = rd(params, 0);
                if let Some(ch) = find(client, h_channel) {
                    if let Some(g) = ga10x::get(ch.gpu) {
                        crate::ga10x_events::arm(g);
                    }
                }
            }
        }
        0x2b if top.len() >= 0x20 => {
            let st_off = if top.len() >= 0x30 { 40 } else { 28 };
            if rd(top, st_off) != 0 {
                return;
            }
            let (client, parent, object, class) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
            if let Some(st) = post_alloc(node, client, parent, object, class, params, owner) {
                if st != 0 {
                    node.drop_failed_alloc(os, owner, client, object);
                    wr(top, st_off, st);
                }
            }
        }
        0x29 if top.len() >= 16 => {
            let (root, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
            let st = rd(top, 12);
            if st != 0 {
                // A retained root is the only case where this escape still has work: `free_client`
                // keeps the `CLASS_ROOT` mirror when the firmware does not confirm the free, and a
                // retry gets either `INVALID_OBJECT_HANDLE` (native object gone) or `INVALID_CLIENT`
                // (another file reused the native client number, #1515). Returning here would leave
                // that mirror, the host-side records it scopes, and the firmware's own root behind
                // for good, so the free is retried scoped strictly to `owner`.
                if (st == ST_INVALID_OBJECT_HANDLE || st == ST_INVALID_CLIENT)
                    && object == root
                    && (find_owned_root_any(root, owner).is_some()
                        || find_owned_pending_root_any(root, owner).is_some()
                        || find_owned_retired_root_any(root, owner).is_some())
                {
                    // A zero now means the firmware client really was released, while a
                    // non-zero keeps the failure reported. The retry may succeed over the
                    // earlier native failure, and a stale non-zero would make the caller
                    // park the DMA buffers of a client whose mirror this free just dropped,
                    // with nothing left that could free them later.
                    wr(top, 12, free_client(&mut node.gpu_nice, root, owner));
                }
                clear_pre_unmapped_dma();
                return;
            }
            if object == root {
                // Authorize by the file that asked for this free, not by a mirror found by number.
                // A retained mirror of another file can hold the same number, and taking its owner
                // would run the firmware and scheduler cleanup for that other client while leaving
                // the caller's own records behind.  The escape already authenticated the caller.
                let st = free_client(&mut node.gpu_nice, root, owner);
                // The status word is what the caller reads to decide whether the firmware released
                // the client: a discarded failure would let the display code free DMA buffers the
                // firmware may still own, and leaving a zero there would claim a success the free
                // did not report.
                if st != 0 {
                    wr(top, 12, st);
                }
            } else {
                let device = find(root, object).is_some_and(|m| m.is_device());
                if let Some(r) = rm_free_object(&mut node.gpu_nice, root, parent, object, true)
                    && device
                {
                    wr(top, 12, status(r));
                }
            }
            clear_pre_unmapped_dma();
        }
        0x34 if top.len() >= 28 => {
            if rd(top, 24) == 0 {
                if let Some(st) = post_dup_object(node, os, top, owner) {
                    if st != 0 {
                        wr(top, 24, st);
                    }
                }
            }
        }
        // NV_ESC_RM_ALLOC_CONTEXT_DMA2 (`0x54`): 100% host-side in 580.196.07 (`ctxdmaConstruct_IMPL`);
        // display channels reference `0x0002` solely through host-managed `disp_instmem_pa` and
        // `0x2080_0a58` (`kdispSetPushBufferParamsToPhysical_IMPL`), avoiding per-frame GSP RPCs.
        0x54 => {}
        0x59 if top.len() >= 0x10 => {
            if rd(top, 0x0c) == 0 {
                if let Some(st) = post_bind_ctxdma(node, top) {
                    if st != 0 {
                        wr(top, 0x0c, st);
                    }
                }
            }
        }
        0x4a if top.len() >= 0xb8 => {
            if rd(top, 0x14) == 0 {
                if let Some(object) = nv_rs_core::rmapi::node::vid_heap_free_handle(top) {
                    // NVOS32 +0x04 is the device, not the object's parent: use the mirror's.
                    let root = rd(top, 0);
                    if let Some(m) = find(root, object) {
                        rm_free_object(&mut node.gpu_nice, root, m.parent, object, true);
                    }
                }
            }
            if rd(top, 8) == 2 && rd(top, 0x14) == 0 {
                let (client, parent, h_mem) = (rd(top, 0), rd(top, 4), rd(top, 0x2c));
                if let Some(st) = post_alloc_virtual_sparse(node, client, parent, h_mem) {
                    if st != 0 {
                        wr(top, 0x14, st);
                    }
                }
            }
        }
        0x57 if top.len() >= 0x40 => {
            if rd(top, 0x38) == 0 {
                if let Some(st) = post_map_memory_dma(node, os, engine, top) {
                    if st != 0 {
                        wr(top, 0x38, st);
                    }
                }
            }
        }
        0x58 if top.len() >= 0x30 => {
            // GA10x `NV_ESC_RM_UNMAP_MEMORY_DMA` is handled in `pre` (`pre_unmap_memory_dma`)
            // so partial-unmap demotion failures preserve the mapping record and backing.
            clear_pre_unmapped_dma();
        }
        _ => {}
    }
    node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
    clear_pre_unmapped_dma();
}

/// Mirrors `NV_ESC_RM_DUP_OBJECT` (`0x34`) into GSP-RM when the source object is mirrored
/// on a GA10x GPU, and shares kernel-managed `0x90f1` page-table roots via `objs::vas_dup`.
#[inline(never)]
fn post_dup_object(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    top: &[u8],
    owner: u64,
) -> Option<u32> {
    let dst_client = rd(top, 0);
    let dst_parent = rd(top, 4);
    let dst_handle = rd(top, 8);
    let src_client = rd(top, 12);
    let src_handle = rd(top, 16);
    let flags = rd(top, 20);
    let src_m = find(src_client, src_handle)?;
    // Reject a destination handle that already has a live mirror for `dst_client` before
    // `rm_dup_object`. Native RM already validated that `(dst_client, dst_handle)` did not exist
    // natively before this DUP succeeded, so reaching here means the mirror is firmware-only and
    // the native destination resource just created by this DUP must be rolled back while keeping
    // the existing firmware mirror intact.
    if find(dst_client, dst_handle).is_some() {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0);
    }
    if let Some(st) = retry_retired(&mut node.gpu_nice, || {
        owned_retired_device(owner, Some(src_m.gpu), dst_client, dst_handle)
    }) && st != 0
    {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(st);
    }
    if let Some(par) = find(dst_client, dst_parent) {
        if src_m.gpu != par.gpu {
            node.drop_failed_alloc(os, owner, dst_client, dst_handle);
            return Some(ST_INVALID_ARGUMENT);
        }
    }
    let Some(g) = ga10x::get(src_m.gpu) else {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_INVALID_STATE);
    };
    let need = 1 + usize::from(find_root(src_m.gpu, dst_client).is_none());
    if !has_mirror_slots(need) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_NO_MEMORY);
    }
    if !ensure_client(g, dst_client, owner) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_INVALID_STATE);
    }
    let r = g.rm_dup_object(
        dst_client, dst_parent, dst_handle, src_client, src_handle, flags,
    );
    trace(
        b"dup -> GSP (dst_client, dst_handle, class, status)\0",
        dst_client,
        dst_handle,
        src_m.class,
        err(r),
    );
    if r != Ok(0) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(status(r));
    }
    let m = Mirror {
        used: true,
        gpu: src_m.gpu,
        owner,
        client: dst_client,
        parent: dst_parent,
        object: dst_handle,
        class: src_m.class,
        engine_id: src_m.engine_id,
        descendant_alloc_key: src_m.descendant_alloc_key,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        retired: None,
        root_orphaned: false,
        root_deferred_retries: 0,
        next: 0,
        instance_id: 0,
    };
    if let Err(st) = record(g, m) {
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(st);
    }
    if src_m.class == 0x90f1
        && objs::vas_dup(g, src_client, src_handle, dst_client, dst_parent, dst_handle).is_err()
    {
        let freed = rm_free_confirmed(g.rm_free(dst_client, dst_parent, dst_handle));
        drop_subtree(
            &mut node.gpu_nice,
            Some(g),
            freed,
            src_m.gpu,
            dst_client,
            dst_handle,
        );
        node.drop_failed_alloc(os, owner, dst_client, dst_handle);
        return Some(ST_NO_MEMORY);
    }
    Some(0)
}

/// Handles `NV_ESC_RM_BIND_CONTEXT_DMA` (`0x59`) into the host-side display instance memory
/// hash table (`disp_instmem_pa`) for any host-side `0x0002` `ContextDma` on a GA10x GPU.
#[inline(never)]
fn post_bind_ctxdma(node: &Node, top: &[u8]) -> Option<u32> {
    let h_client = rd(top, 0);
    let h_channel = rd(top, 4);
    let h_ctxdma = rd(top, 8);
    let gpu_id = node
        .classes
        .find(h_client, h_ctxdma)
        .filter(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma)
        .map(|e| e.gpu_id)
        .or_else(|| find(h_client, h_ctxdma).map(|m| m.gpu))?;
    let g = ga10x::get(gpu_id)?;
    if disp_channel_num(node, h_client, h_channel).is_none() {
        return Some(0);
    }
    Some(disp_instmem_bind(
        g, node, gpu_id, h_client, h_ctxdma, h_channel,
    ))
}

type Ga10xMapSpaceBinding = (u64, u64, Option<u32>);

struct Ga10xDmaMap {
    binding: Ga10xMapSpaceBinding,
    mem: nv_rs_core::rmapi::memory::Object,
    va: u64,
    aligned_off: u64,
    map_len: u64,
    span: u64,
    dma_pte_kind: u8,
    dma_sparse: bool,
    space: u32,
    /// The backing refuses writable PTEs (read-only pinned user pages).
    access_ro: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_ga10x_dma_map(
    node: &Node,
    g: &mut Ga10xGpu,
    map_gpu: u32,
    client: u32,
    raw_dev: u32,
    h_dma: u32,
    h_mem: u32,
    mem_offset: u64,
    req_len: u64,
    flags: u32,
    raw_va: u64,
    committed_size: Option<u64>,
) -> Result<Option<Ga10xDmaMap>, (u32, Option<Ga10xMapSpaceBinding>)> {
    let (resolved_mem, ctx_off) = node.classes.resolve_memory_with_offset(client, h_mem);
    let Some(mem_offset) = mem_offset.checked_add(ctx_off) else {
        return Err((ST_INVALID_ARGUMENT, None));
    };
    let Some(mem) = node
        .classes
        .memory
        .find(client, resolved_mem)
        .or_else(|| node.compute_mmio_object(client, h_mem, resolved_mem, Some(map_gpu)))
    else {
        return Err((ST_INVALID_ARGUMENT, None));
    };
    // Virtual ranges and video offsets belong to the GPU that owns them.
    let dma_gpu_ok = node
        .classes
        .memory
        .find(client, h_dma)
        .is_none_or(|v| nv_rs_core::rmapi::memory::usable_on_gpu(&v, g.gpu_id));
    if !dma_gpu_ok
        || (matches!(mem.backing, nv_rs_core::rmapi::memory::Backing::Video { .. })
            && !nv_rs_core::rmapi::memory::usable_on_gpu(&mem, g.gpu_id))
    {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    if mem_offset > mem.size {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    // Read-only pinned user pages never get writable PTEs (both 0x57 post and the 0x00fe MAP op).
    // The per-backing `resolve_mapping_pte_attrs` below gives the same ACCESS decision; this call
    // refuses a writable map of DEVICE_READ_ONLY pages before any PTE is written.
    let access_ro = nv_rs_core::rmapi::memory::dma_map_read_only(&mem.backing, flags)
        .map_err(|st| (st.0, None))?;
    let page_off = mem_offset & 0xfff;
    let aligned_off = mem_offset & !0xfff;
    if (raw_va & 0xfff) != 0 && (raw_va & 0xfff) != page_off {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    let va = raw_va & !0xfff;
    if (flags & 0x0008_0008) == 0x0008_0008 {
        return Err((ST_INVALID_ARGUMENT, None));
    }
    let (explicit_vas, virt_range, dma_pte_kind, dma_sparse) =
        match node.classes.memory.find(client, h_dma).map(|m| m.backing) {
            Some(nv_rs_core::rmapi::memory::Backing::Virtual {
                space,
                range,
                pte_kind,
                sparse,
                ..
            }) => (
                if space != 0 && objs::vas_root(g, client, space).is_some() {
                    Some(space)
                } else {
                    None
                },
                range,
                pte_kind,
                sparse,
            ),
            _ => (None, None, 0, false),
        };
    let (space, dev_default_handle) = match explicit_vas {
        Some(s) => (s, None),
        None => {
            if let Some(dev) = find(client, raw_dev) {
                let device = if dev.class == 0x2080 {
                    dev.parent
                } else {
                    raw_dev
                };
                let dev_space_id = node.classes.device_default_space_id(client, device);
                match objs::ensure_device_vas_kernel_side(g, client, device, dev_space_id) {
                    Ok((0, _)) => (device, Some(device)),
                    Ok((st, _)) => return Err((st, None)),
                    Err(e) => return Err((status(Err(e)), None)),
                }
            } else {
                (0, None)
            }
        }
    };
    let Some((root, space_id)) = objs::vas_root_and_space_id(g, client, space) else {
        return Ok(None);
    };
    let binding = (root, space_id, dev_default_handle);
    let avail = mem.size - mem_offset;
    let raw_len = if let Some(range) = virt_range {
        let Some(va_adj) = va.checked_add(page_off) else {
            return Err((ST_INVALID_ARGUMENT, Some(binding)));
        };
        if va_adj > range.last {
            return Err((ST_INVALID_ARGUMENT, Some(binding)));
        }
        let range_avail = range.last.saturating_sub(va_adj).saturating_add(1);
        if req_len != 0 {
            req_len.min(avail).min(range_avail)
        } else {
            avail.min(range_avail)
        }
    } else if req_len != 0 {
        req_len.min(avail)
    } else {
        avail
    };
    // System and user-page backings hold whole pages, so a sub-page object (the 0xc70-byte RUSD buffer) still
    // maps its last page; video ranges stay inside the object's own bytes.
    let backing_end = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video { .. } => mem.size,
        _ => mem.size.div_ceil(0x1000).saturating_mul(0x1000),
    };
    let mut map_len = page_off
        .saturating_add(raw_len)
        .div_ceil(0x1000)
        .saturating_mul(0x1000)
        .min(backing_end.saturating_sub(aligned_off));
    if let Some(committed) = committed_size {
        map_len = map_len.min(committed);
    }
    if map_len < 0x1000 {
        return Ok(None);
    }
    let pages = if matches!(mem.backing, Backing::Video { .. })
        && !nv_rs_core::rmapi::memory::backing_is_empty(mem.backing)
    {
        map_len.div_ceil(0x1000)
    } else {
        map_len >> 12
    };
    let span = pages
        .checked_mul(0x1000)
        .ok_or((ST_INVALID_ARGUMENT, Some(binding)))?;
    let Some(va_end_excl) = va.checked_add(span.max(map_len)) else {
        return Err((ST_INVALID_ARGUMENT, Some(binding)));
    };
    // Never allow user DMA mappings to overwrite kernel-reserved GR context-buffer PTEs.
    if map_len != 0 && va <= objs::KERNEL_CTX_VA_END && va_end_excl > objs::KERNEL_CTX_VA_START {
        return Err((ST_INVALID_ARGUMENT, Some(binding)));
    }
    Ok(Some(Ga10xDmaMap {
        binding,
        mem,
        va,
        aligned_off,
        map_len,
        span,
        dma_pte_kind,
        dma_sparse,
        space,
        access_ro,
    }))
}

/// The PTE kind `g`'s MMU accepts for `kind`: GB20x maps only PITCH and GENERIC_MEMORY kinds
/// (`memmgrGetUncompressedKind_GB202`), so Z/S kinds from a Turing-style surface become GMK there.
#[inline]
fn gpu_pte_kind(g: &Ga10xGpu, kind: u8) -> u8 {
    if g.gmk_only_kinds() {
        nv_rs_core::rmapi::memory::gmk_only_kind(kind)
    } else {
        kind
    }
}

/// Publishes the prepared mapping only after FB flush and TLB invalidation. On failure,
/// reports the touched prefix and whether its rollback was confirmed.
#[inline(never)]
fn map_dma_ga10x(
    node: &Node,
    g: &mut Ga10xGpu,
    map: &Ga10xDmaMap,
    h_mem: u32,
    flags: u32,
    kind_override: u32,
) -> Result<bool, (u32, u64, bool)> {
    let Ga10xDmaMap {
        binding: (root, _, _),
        mem,
        va,
        aligned_off,
        map_len,
        dma_pte_kind,
        dma_sparse,
        space,
        access_ro,
        ..
    } = *map;
    let pages_n = map_len >> 12;
    let mut mapped_pages = 0u64;
    let mut written_pages = 0u64;
    let res: Result<(), u32> = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video { pte_kind, .. } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    false,
                    true,
                    pte_kind,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            let empty_backing = nv_rs_core::rmapi::memory::backing_is_empty(mem.backing);
            // An empty backing names no frames, so its only valid PTE is the SMSKED_MESSAGE kind
            // whose address the GPU ignores. An explicit or virtual kind override that resolves
            // to any other kind would map physical VRAM page 0, which the caller does not own.
            if empty_backing
                && !nv_rs_core::rmapi::memory::empty_backing_kind_ok(
                    true,
                    flags,
                    kind_override,
                    pte_kind,
                    dma_pte_kind,
                )
            {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            }
            // A compute object's MMIO page owns no frames: one SMSKED_MESSAGE PTE whose address
            // the GPU ignores (`kgrobjSetComputeMmio` describes it at `chid * 4 KiB`).
            let visit_res = if empty_backing {
                match g
                    .mem
                    .map4k_range_vram_flags_tracked(root, va, 0, pages_n, kind, read_only, volatile)
                {
                    Ok(()) => {
                        written_pages = pages_n;
                        Ok(())
                    }
                    Err((_, partial)) => {
                        written_pages = partial;
                        Err(nv_rs_abi::NvStatus(ST_NO_MEMORY))
                    }
                }
            } else {
                node.classes.memory.visit_video_range(
                    &mem,
                    aligned_off,
                    map_len,
                    |delta, phys, chunk| {
                        if (delta & 0xfff) != 0 || (phys & 0xfff) != 0 {
                            return Err(nv_rs_abi::NvStatus(ST_INVALID_ARGUMENT));
                        }
                        let chunk_pages = chunk.div_ceil(0x1000);
                        if let Err((_, partial)) = g.mem.map4k_range_vram_flags_tracked(
                            root,
                            va + delta,
                            phys,
                            chunk_pages,
                            kind,
                            read_only,
                            volatile,
                        ) {
                            written_pages = mapped_pages.saturating_add(partial);
                            return Err(nv_rs_abi::NvStatus(ST_NO_MEMORY));
                        }
                        mapped_pages = mapped_pages.saturating_add(chunk_pages);
                        written_pages = mapped_pages;
                        Ok(())
                    },
                )
            };
            visit_res.map_err(|st| st.0)
        }
        nv_rs_core::rmapi::memory::Backing::System {
            pages,
            gpu_cacheable,
            shared,
            pte_kind,
            ..
        } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    true,
                    gpu_cacheable,
                    pte_kind,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            // shared pages and a GPU's RUSD buffer (written by GSP-RM, read by every 0xde object) map read-only
            let eff_ro =
                read_only || shared || access_ro || node.classes.rusd.is_buffer(mem.gpu, pages);
            let start_pg = aligned_off >> 12;
            let mut batch = core::mem::MaybeUninit::<[u64; 64]>::uninit();
            let mut r = Ok(());
            while mapped_pages < pages_n {
                let n = (pages_n - mapped_pages).min(64);
                let ptr = batch.as_mut_ptr().cast::<u64>();
                let dma_rc = unsafe {
                    nv_rs_rmapi_os_page_dma_batch(g.gpu_id, pages, start_pg + mapped_pages, n, ptr)
                };
                if dma_rc != 0 {
                    r = Err(if dma_rc == ST_BUSY_RETRY {
                        ST_BUSY_RETRY
                    } else {
                        ST_INVALID_STATE
                    });
                    break;
                }
                let dmas = unsafe { core::slice::from_raw_parts(ptr, n as usize) };
                if let Err((_, partial)) = g.mem.map4k_range_sysmem_flags_tracked(
                    root,
                    va + (mapped_pages << 12),
                    dmas,
                    kind,
                    eff_ro,
                    volatile,
                ) {
                    written_pages = mapped_pages.saturating_add(partial);
                    r = Err(ST_NO_MEMORY);
                    break;
                }
                mapped_pages += n;
                written_pages = mapped_pages;
            }
            r
        }
        nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => {
            let Ok((kind, read_only, volatile)) =
                nv_rs_core::rmapi::memory::resolve_mapping_pte_attrs(
                    true,
                    flags,
                    kind_override,
                    true,
                    false,
                    0,
                    dma_pte_kind,
                )
            else {
                return Err((ST_INVALID_ARGUMENT, 0, true));
            };
            let kind = gpu_pte_kind(g, kind);
            let start_pg = aligned_off >> 12;
            let mut batch = core::mem::MaybeUninit::<[u64; 64]>::uninit();
            let mut r = Ok(());
            while mapped_pages < pages_n {
                let n = (pages_n - mapped_pages).min(64);
                let ptr = batch.as_mut_ptr().cast::<u64>();
                let dma_rc = unsafe {
                    nv_rs_rmapi_os_page_dma_batch(g.gpu_id, pages, start_pg + mapped_pages, n, ptr)
                };
                if dma_rc != 0 {
                    r = Err(if dma_rc == ST_BUSY_RETRY {
                        ST_BUSY_RETRY
                    } else {
                        ST_INVALID_STATE
                    });
                    break;
                }
                let dmas = unsafe { core::slice::from_raw_parts(ptr, n as usize) };
                if let Err((_, partial)) = g.mem.map4k_range_sysmem_flags_tracked(
                    root,
                    va + (mapped_pages << 12),
                    dmas,
                    kind,
                    read_only || access_ro,
                    volatile,
                ) {
                    written_pages = mapped_pages.saturating_add(partial);
                    r = Err(ST_NO_MEMORY);
                    break;
                }
                mapped_pages += n;
                written_pages = mapped_pages;
            }
            r
        }
        _ => return Ok(false),
    };
    if let Err(st) = res.and_then(|()| sync_dma_vas(g, root)) {
        let rollback_confirmed = written_pages == 0 || {
            let unmap = g.mem.unmap4k_range_opt(root, va, written_pages, dma_sparse);
            let sync = sync_dma_vas(g, root);
            unmap.is_ok() && sync.is_ok()
        };
        return Err((st, written_pages << 12, rollback_confirmed));
    }
    trace(
        b"map_dma -> GA10x PT (mem, va_page, pages, space)\0",
        h_mem,
        (va >> 12) as u32,
        pages_n as u32,
        space,
    );
    Ok(true)
}

fn sync_dev_dir(node: &mut Node, client: u32, binding: Ga10xMapSpaceBinding) {
    let (root, _, dev_default_handle) = binding;
    if let Some(dev_h) = dev_default_handle {
        let _ = node.classes.set_device_default_directory(
            client,
            dev_h,
            Some(nv_rs_core::rmapi::channel::PageDir {
                address: root,
                entries: 512,
                sysmem: false,
            }),
        );
    }
}

/// Before nvdriver frees `client`'s `object` (NV_ESC_RM_FREE, or VID_HEAP_CONTROL FREE / HW_FREE): free a host-only
/// modeset ContextDma here, free the GA10x channels that use the object, and unmap a sparse virtual range.
/// `Some(status)`: the free is answered here with it.
#[inline(never)]
fn pre_free(node: &mut Node, owner: u64, client: u32, parent: u32, object: u32) -> Option<u32> {
    // Only handle host-only modeset ContextDma objects here (objects that have no
    // GSP mirror and no `node.classes` entry). For mirrored or `node.classes` objects
    // (including backing memory and devices), defer modeset cleanup and display instmem
    // unbinding to `post` so a rejected free leaves live bindings intact.
    let caller_owns_client = owns_client(node, owner, client);
    if object != client
        && caller_owns_client
        && find(client, object).is_none()
        && node.classes.find(client, object).is_none()
        && remove_host_only_modeset_ctx(client, object, owner)
    {
        return Some(0);
    }
    if object == client || find(client, object).is_some() {
        return None;
    }
    if let Some(st) = free_memory_users(&mut node.gpu_nice, client, owner, object) {
        return Some(st);
    }
    pre_free_virtual_sparse(node, client, parent, object, owner)
}


#[inline(never)]
fn post_map_memory_dma(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
    top: &[u8],
) -> Option<u32> {
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let h_mem = rd(top, 12);
    let mem_offset = rd64(top, 0x10);
    let req_len = rd64(top, 0x18);
    let flags = rd(top, 0x20);
    let kind_override = rd(top, 0x28);
    let raw_va = rd64(top, 0x30);
    let pending = node.pending_post_dma_map_info();
    let has_pending = pending.is_some();
    let (resolved_mem, _) = node.classes.resolve_memory_with_offset(client, h_mem);
    let Some(mem) = node.classes.memory.find(client, resolved_mem).or_else(|| {
        node.compute_mmio_object(client, h_mem, resolved_mem, pending.map(|(gpu, _)| gpu))
    }) else {
        node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
        return if has_pending {
            Some(ST_INVALID_STATE)
        } else {
            None
        };
    };
    // Select the GA10x handle using the mapping GPU (the DMA object's GPU / staged record GPU),
    // never `mem.gpu`, so cross-GPU sysmem maps into a GA10x VAS write PTEs on the mapping GPU
    // and never commit a staged record without confirmed PTE installation.
    let map_gpu = pending
        .map(|(gpu, _)| gpu)
        .or_else(|| {
            node.classes
                .memory
                .find(client, h_dma)
                .and_then(|m| (m.gpu != 0).then_some(m.gpu))
        })
        .or_else(|| {
            node.classes
                .ancestor_device(client, h_dma)
                .and_then(|d| (d.gpu_id != 0).then_some(d.gpu_id))
        })
        .or_else(|| {
            node.classes
                .find(client, raw_dev)
                .and_then(|e| (e.gpu_id != 0).then_some(e.gpu_id))
        })
        .unwrap_or(mem.gpu);
    let Some(g) = ga10x::get(map_gpu) else {
        if has_pending {
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            return Some(ST_INVALID_STATE);
        }
        return None;
    };
    let committed_size = pending.map(|(_, size)| size);
    let prepared = prepare_ga10x_dma_map(
        node,
        g,
        map_gpu,
        client,
        raw_dev,
        h_dma,
        h_mem,
        mem_offset,
        req_len,
        flags,
        raw_va,
        committed_size,
    );
    let map = match prepared {
        Ok(Some(map)) => map,
        Ok(None) => {
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            return Some(if has_pending { ST_INVALID_STATE } else { 0 });
        }
        Err((st, binding)) => {
            let (root, space_id) = binding.map_or((0, 0), |b| {
                sync_dev_dir(node, client, b);
                (b.0, b.1)
            });
            node.abort_pending_post_dma_map(os, engine, root, space_id, false, true);
            return Some(st);
        }
    };
    let (root, space_id, _) = map.binding;
    match map_dma_ga10x(node, g, &map, h_mem, flags, kind_override) {
        Ok(true) => {
            if map.binding.2.is_some() {
                let last = map.va + map.map_len - 0x1000;
                let (lv, e, _) = g.mem.probe4k(root, map.va);
                let (lv_last, e_last, _) = g.mem.probe4k(root, last);
                hw_note64(
                    b"map-dma walk (root, va|levels, pte, mapped len)\0",
                    root,
                    map.va | u64::from(lv),
                    e,
                    map.map_len,
                );
                hw_note64(
                    b"map-dma walk last (object size, last va|levels, pte, asked len)\0",
                    map.mem.size,
                    last | u64::from(lv_last),
                    e_last,
                    req_len,
                );
            }
            sync_dev_dir(node, client, map.binding);
            if let Some(st) = node.commit_pending_post_dma_map(os, engine, root, space_id) {
                Some(st.0)
            } else {
                node.classes
                    .bind_dma_map_space(client, h_dma, h_mem, map.va, root, space_id);
                Some(0)
            }
        }
        Ok(false) => {
            hw_note64(
                b"map-dma backing has no frames, no PTEs (client:dev, hDma:hMem, va, len)\0",
                u64::from(client) << 32 | u64::from(raw_dev),
                u64::from(h_dma) << 32 | u64::from(h_mem),
                map.va,
                map.map_len,
            );
            node.abort_pending_post_dma_map(os, engine, 0, 0, false, true);
            Some(if has_pending { ST_INVALID_STATE } else { 0 })
        }
        Err((st, touched_bytes, rollback_confirmed)) => {
            sync_dev_dir(node, client, map.binding);
            node.abort_pending_post_dma_map(
                os,
                engine,
                root,
                space_id,
                touched_bytes != 0,
                rollback_confirmed,
            );
            Some(st)
        }
    }
}

struct Ga10xDmaUnmap {
    root: u64,
    space_id: u64,
    va: u64,
    end: u64,
    sparse: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_ga10x_dma_unmap(
    node: &Node,
    g: &Ga10xGpu,
    client: u32,
    raw_dev: u32,
    h_dma: u32,
    h_mem: u32,
    raw_va: u64,
    req_sz: u64,
) -> Option<Ga10xDmaUnmap> {
    let page_off = raw_va & 0xfff;
    let va = raw_va & !0xfff;
    let dma_obj = node.classes.memory.find(client, h_dma);
    let mem_obj = if h_mem != 0 {
        let resolved = node.classes.resolve_memory_handle(client, h_mem);
        node.classes.memory.find(client, resolved)
    } else {
        None
    };
    let dev_mirror = find(client, raw_dev);
    let (explicit_space, range_sz, dma_sparse) = match dma_obj.map(|m| m.backing) {
        Some(nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range,
            sparse,
            ..
        }) => (
            space,
            range.map_or(0, |r| r.last.saturating_sub(r.base).saturating_add(1)),
            sparse,
        ),
        _ => (0, 0, false),
    };
    let space = if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
        explicit_space
    } else if let Some(dev) = dev_mirror {
        if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_dev
        }
    } else {
        explicit_space
    };
    let (root, space_id) = objs::vas_root_and_space_id(g, client, space)?;
    let sz = if req_sz != 0 {
        page_off.saturating_add(req_sz)
    } else if let Some(m) = mem_obj {
        m.size
    } else if node.classes.memory.last_unmap_dma_size != 0 {
        node.classes.memory.last_unmap_dma_size
    } else {
        range_sz
    };
    let va_end_excl = va.checked_add(sz)?;
    if sz == 0 || (va <= objs::KERNEL_CTX_VA_END && va_end_excl > objs::KERNEL_CTX_VA_START) {
        return None;
    }
    Some(Ga10xDmaUnmap {
        root,
        space_id,
        va,
        end: va_end_excl,
        sparse: dma_sparse,
    })
}

#[inline(never)]
fn unmap_dma_ga10x_no_flush(g: &mut Ga10xGpu, unmap: &Ga10xDmaUnmap) -> Result<(), i32> {
    const MAX_UNMAP_CHUNK: u64 = 0x10_0000;
    let total_pages = (unmap.end - unmap.va).div_ceil(0x1000);
    let mut done = 0u64;
    while done < total_pages {
        let chunk = (total_pages - done).min(MAX_UNMAP_CHUNK);
        let cur_va = unmap.va + (done << 12);
        g.mem
            .unmap4k_range_opt(unmap.root, cur_va, chunk, unmap.sparse)?;
        done += chunk;
    }
    Ok(())
}

/// Unmaps `hMemory` pages from the GA10x kernel-managed `0x90f1` VA space (or implicit device
/// default VAS) BEFORE `Node` removes the mapping record on `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`).
/// Returns `Some(status)` to fail the escape early (preserving the mapping record and backing)
/// if partial-unmap page-table demotion fails.
#[inline(never)]
fn pre_unmap_memory_dma(node: &Node, owner: u64, top: &[u8]) -> Option<u32> {
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let h_mem = rd(top, 12);
    let raw_va = rd64(top, 0x18);
    let req_sz = rd64(top, 0x20);
    let dma_obj = node.classes.memory.find(client, h_dma);
    let resolved_mem = if h_mem != 0 {
        node.classes.resolve_memory_handle(client, h_mem)
    } else {
        0
    };
    let mem_obj = if resolved_mem != 0 {
        node.classes.memory.find(client, resolved_mem)
    } else {
        None
    };
    let dev_mirror = find(client, raw_dev);
    let gpu = dma_obj
        .or(mem_obj)
        .map(|m| m.gpu)
        .or_else(|| dev_mirror.map(|d| d.gpu))?;
    if find_root(gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    let g = ga10x::get(gpu)?;
    let page_off = raw_va & 0xfff;
    let va_aligned = raw_va & !0xfff;
    // Look up the live `DmaMapping` before `Node` removes it so `req_sz == 0` uses the exact
    // recorded `mapped_size` and interior partial unmaps (which `Node` rejects) do not touch PTEs.
    let Some(dm) = node.classes.memory.dma_mappings.iter().flatten().find(|m| {
        m.client == client && m.dma == h_dma && m.memory == h_mem && m.base == va_aligned
    }) else {
        return None;
    };
    // Match `Node::unmap_memory_dma` + `take_dma_va`: full `mapped_size` when `req_sz == 0`,
    // otherwise checked page-rounded `page_off + req_sz` capped at `mapped_size`. Passing
    // `va_aligned` ensures `prepare_ga10x_dma_unmap` sees `page_off == 0` and does not add
    // `page_off` twice.
    let effective_sz = if req_sz == 0 {
        dm.mapped_size
    } else {
        let Some(span) = page_off.checked_add(req_sz) else {
            return Some(ST_INVALID_ARGUMENT);
        };
        let Some(aligned) = span.div_ceil(0x1000).checked_mul(0x1000) else {
            return Some(ST_INVALID_ARGUMENT);
        };
        aligned.min(dm.mapped_size)
    };
    let space_id = node
        .classes
        .find_dma_map(client, h_dma, h_mem, va_aligned)
        .map_or(0, |r| r.space_id);
    let unmap = prepare_ga10x_dma_unmap(
        node,
        g,
        client,
        raw_dev,
        h_dma,
        h_mem,
        va_aligned,
        effective_sz,
    )?;
    if unmap_dma_ga10x_no_flush(g, &unmap).is_err() {
        let _ = g.mem.fb_flush();
        let _ = g.mem.tlb_invalidate(unmap.root);
        return Some(ST_NO_MEMORY);
    }
    if g.mem.fb_flush().is_err() || g.mem.tlb_invalidate(unmap.root).is_err() {
        return Some(ST_TIMEOUT);
    }
    record_pre_unmapped_dma(gpu, unmap.root, space_id, va_aligned, effective_sz);
    None
}

/// Records a host-side `NV_MEMORY_MAPPER` (`0x00fe`) instance allocated under a GA10x subdevice
/// (`memmapperConstruct_IMPL` `0x250830`: `+0x00` `hSemaphoreSurface`, `+0x04` `maxQueueSize`,
/// `+0x08` `hNotificationMemory`, `+0x10` `notificationOffset`).
#[inline(never)]
fn post_alloc_mem_mapper(
    node: &Node,
    client: u32,
    parent: u32,
    object: u32,
    params: &[u8],
    owner: u64,
) -> Option<u32> {
    let par = find(client, parent)?;
    if params.len() < 24 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let h_semsurf = rd(params, 0);
    let max_queue_size = rd(params, 4);
    let handle = rd(params, 8);
    let offset = rd64(params, 16);
    if max_queue_size == 0
        || mem_mapper_semsurf(node, client, h_semsurf).is_none()
        || offset & 3 != 0
    {
        return Some(ST_INVALID_ARGUMENT);
    }
    let Some(semsurf_instance) = node.server.resource_instance_id(client, h_semsurf) else {
        return Some(ST_INVALID_OBJECT_HANDLE);
    };
    let Some(instance) = node.server.resource_instance_id(client, handle) else {
        return Some(ST_INVALID_OBJECT_HANDLE);
    };
    let Some(memory) = node.classes.memory.find(client, handle) else {
        return Some(ST_INVALID_ARGUMENT);
    };
    if offset.checked_add(4).is_none_or(|end| end > memory.size)
        || !matches!(
            memory.backing,
            Backing::System { .. }
                | Backing::UserPages { writable: true, .. }
                | Backing::Video { .. }
        )
    {
        return Some(ST_INVALID_ARGUMENT);
    }
    let notification = MemMapperNotification {
        handle,
        instance,
        offset,
    };
    let h_device = if par.class == 0x2080 {
        par.parent
    } else {
        parent
    };
    // One user may not take every mapper slot from the other tenants. The alloc runs in
    // the caller's ioctl, so the current uid is the caller's.
    let uid = unsafe { nv_rs_current_uid() };
    if !nv_rs_core::rmapi::memory::mem_mapper_owner_may_take(
        mm_uid_used(uid, false),
        MAX_MEM_MAPPERS,
        owner == KERNEL_MODESET_OWNER,
    ) {
        return Some(ST_NO_MEMORY);
    }
    let Some(slot) = mem_mappers().iter_mut().find(|m| !m.used) else {
        return Some(ST_NO_MEMORY);
    };
    *slot = MemMapper {
        used: true,
        gpu: par.gpu,
        owner,
        uid,
        client,
        parent,
        object,
        h_device,
        h_semsurf,
        semsurf_instance,
        notification,
        notification_pending: false,
        queue: MemMapperQueue::with_max_size(max_queue_size),
    };
    trace(
        b"alloc mem_mapper 0x00fe (client, obj, semsurf, qsz)\0",
        client,
        object,
        h_semsurf,
        max_queue_size,
    );
    Some(0)
}

#[inline(never)]
fn sync_dma_vas(g: &Ga10xGpu, root: u64) -> Result<(), u32> {
    g.mem
        .fb_flush()
        .and_then(|()| g.mem.tlb_invalidate(root))
        .map_err(|_| ST_TIMEOUT)
}

/// Resolves the `NV_SEMAPHORE_SURFACE` backing record and slot count for a `MemMapper`.
#[inline(never)]
fn mem_mapper_semsurf(
    node: &Node,
    client: u32,
    h_semsurf: u32,
) -> Option<(nv_rs_core::rmapi::gpu::SemSurfEntry, u64)> {
    let en = node.classes.find(client, h_semsurf)?;
    if en.kind != nv_rs_core::rmapi::gpu::Kind::SemaphoreSurface {
        return None;
    }
    let rec = node.classes.find_semsurf(en.instance)?;
    let slots = node.classes.semsurf_slot_count(&rec)?;
    Some((rec, slots))
}

#[inline]
fn decode_mm_op(params: &[u8], off: usize) -> MemMapperNode {
    let raw_type = rd(params, off);
    match raw_type {
        1 => MemMapperNode {
            used: true,
            op_type: 1,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: rd(params, off + 0x18),
            dma_flags: rd(params, off + 0x30) | 0x8000,
            kind_override: rd(params, off + 0x34),
            virt_off: rd64(params, off + 0x10),
            phys_off: rd64(params, off + 0x20),
            size: rd64(params, off + 0x28),
            ..MemMapperNode::EMPTY
        },
        2 => MemMapperNode {
            used: true,
            op_type: 2,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: 0,
            dma_flags: rd(params, off + 0x20),
            kind_override: 0,
            virt_off: rd64(params, off + 0x10),
            phys_off: 0,
            size: rd64(params, off + 0x18),
            ..MemMapperNode::EMPTY
        },
        3 | 4 => MemMapperNode {
            used: true,
            op_type: raw_type as u8,
            next: 0,
            h_virt: rd(params, off + 0x08),
            h_phys: 0,
            dma_flags: 0,
            kind_override: 0,
            virt_off: rd64(params, off + 0x10),
            phys_off: 0,
            size: 0,
            ..MemMapperNode::EMPTY
        },
        _ => MemMapperNode::EMPTY,
    }
}

fn verify_mem_mapper_op(node: &Node, mm: MemMapper, op: &MemMapperNode) -> Result<(), u32> {
    if matches!(op.op_type, 3 | 4)
        && node.server.resource_instance_id(mm.client, mm.h_semsurf) != Some(mm.semsurf_instance)
    {
        return Err(ST_INVALID_OBJECT_HANDLE);
    }
    node.classes
        .verify_mem_mapper_op(mm.client, mm.h_semsurf, op)
        .map_err(|st| st.0)
}

#[inline(never)]
fn exec_mm_map(
    node: &mut Node,
    engine: &mut dyn Engine,
    mm: MemMapper,
    op: &MemMapperNode,
) -> Result<bool, u32> {
    let Some(Backing::Virtual {
        range: Some(ext), ..
    }) = node
        .classes
        .memory
        .find(mm.client, op.h_virt)
        .map(|m| m.backing)
    else {
        return Err(ST_INVALID_ARGUMENT);
    };
    if op.size == 0 || (op.virt_off & 0xfff) != 0 || (op.size & 0xfff) != 0 {
        return Err(ST_INVALID_ARGUMENT);
    }
    let (resolved_phys, ctx_off) = node
        .classes
        .resolve_memory_with_offset(mm.client, op.h_phys);
    let eff_phys_off = op
        .phys_off
        .checked_add(ctx_off)
        .ok_or(ST_INVALID_ARGUMENT)?;
    let phys = node
        .classes
        .memory
        .find(mm.client, resolved_phys)
        .ok_or(ST_INVALID_ARGUMENT)?;
    if eff_phys_off > phys.size || op.size > phys.size - eff_phys_off {
        return Err(ST_INVALID_ARGUMENT);
    }
    let span = (eff_phys_off & 0xfff)
        .checked_add(op.size)
        .and_then(|s| s.div_ceil(0x1000).checked_mul(0x1000))
        .ok_or(ST_INVALID_ARGUMENT)?;
    let va = ext
        .base
        .checked_add(op.virt_off)
        .ok_or(ST_INVALID_ARGUMENT)?;
    if va.checked_add(span - 1).is_none_or(|end| end > ext.last) {
        return Err(ST_INVALID_ARGUMENT);
    }

    let g = ga10x::get(mm.gpu).ok_or(ST_INVALID_STATE)?;
    let map = match prepare_ga10x_dma_map(
        node,
        g,
        mm.gpu,
        mm.client,
        mm.h_device,
        op.h_virt,
        op.h_phys,
        op.phys_off,
        op.size,
        op.dma_flags,
        va,
        None,
    ) {
        Ok(Some(map)) => map,
        Ok(None) => return Ok(true),
        Err((st, binding)) => {
            if let Some(binding) = binding {
                sync_dev_dir(node, mm.client, binding);
            }
            return classify_mm_map_result(Err((nv_rs_abi::NvStatus(st), true)));
        }
    };
    let (root, space_id, _) = map.binding;
    sync_dev_dir(node, mm.client, map.binding);
    let os = &mut crate::rmapi_node::memory_os::KernelOs;
    let pin = match node.admit_mem_mapper_dma_map(
        os,
        engine,
        mm.client,
        op.h_virt,
        mm.gpu,
        root,
        space_id,
        map.va,
        map.span,
        map.mem.gpu,
        map.mem.size,
        map.mem.backing,
    ) {
        Ok(pin) => pin,
        Err(st) => return classify_mm_map_result(Err((st, true))),
    };
    let outcome = ga10x::get(mm.gpu)
        .ok_or((ST_INVALID_STATE, 0, true))
        .and_then(|g| map_dma_ga10x(node, g, &map, op.h_phys, op.dma_flags, op.kind_override))
        .and_then(|mapped| {
            if mapped {
                Ok(())
            } else {
                Err((ST_INVALID_ARGUMENT, 0, true))
            }
        })
        .map_err(|(st, touched, confirmed)| (nv_rs_abi::NvStatus(st), touched, confirmed));
    node.complete_mem_mapper_dma_map(os, engine, pin, map.dma_sparse, outcome)
}

/// Executes one decoded `MemMapperNode` without blocking the RM API node lock.
#[inline(never)]
fn exec_mm_op(
    node: &mut Node,
    engine: &mut dyn Engine,
    mm: MemMapper,
    op: &MemMapperNode,
    signaled: &mut bool,
) -> Result<bool, u32> {
    verify_mem_mapper_op(node, mm, op)?;
    if op.op_type == 1 {
        let result = exec_mm_map(node, engine, mm, op);
        if matches!(result, Ok(false)) {
            if let Some(g) = ga10x::get(mm.gpu) {
                crate::ga10x_events::arm(g);
            }
        }
        return result;
    }
    let g = ga10x::get(mm.gpu).ok_or(ST_INVALID_STATE)?;
    match op.op_type {
        // 2: UNMAP
        2 => {
            let ext = match node
                .classes
                .memory
                .find(mm.client, op.h_virt)
                .map(|m| m.backing)
            {
                Some(nv_rs_core::rmapi::memory::Backing::Virtual {
                    range: Some(ext), ..
                }) => ext,
                _ => return Err(ST_INVALID_ARGUMENT),
            };
            if op.size == 0 || (op.virt_off & 0xfff) != 0 || (op.size & 0xfff) != 0 {
                return Err(ST_INVALID_ARGUMENT);
            }
            let Some(va) = ext.base.checked_add(op.virt_off) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            let Some(end_incl) = va.checked_add(op.size - 1) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if va < ext.base || end_incl > ext.last {
                return Err(ST_INVALID_ARGUMENT);
            }
            let Some(unmap) =
                prepare_ga10x_dma_unmap(node, g, mm.client, mm.h_device, op.h_virt, 0, va, op.size)
            else {
                return Ok(true);
            };
            // Live RMAPI DMA mappings must be unmapped via NV04_UNMAP_MEMORY_DMA.
            node.check_mem_mapper_dma_ownership(
                mm.client,
                op.h_virt,
                mm.gpu,
                unmap.root,
                unmap.space_id,
                unmap.va..unmap.end,
            )
            .map_err(|st| st.0)?;
            let result = unmap_dma_ga10x_no_flush(g, &unmap);
            sync_dma_vas(g, unmap.root)?;
            result.map_err(|_| ST_NO_MEMORY)?;
            Ok(true)
        }
        // 3: SEMAPHORE_WAIT (non-blocking check; lowers monitoredFenceThreshold on block)
        3 => {
            let sem_idx = u64::from(op.h_virt);
            let wait_val = op.virt_off;
            let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if sem_idx >= slots {
                return Err(ST_INVALID_ARGUMENT);
            }
            let mut cur = match node.classes.read_semsurf_value(
                &rec,
                sem_idx,
                &mut crate::rmapi_node::memory_os::KernelOs,
            ) {
                Ok(v) => v,
                Err(st) if st == nv_rs_core::rmapi::status::BUSY_RETRY => {
                    crate::ga10x_events::arm(g);
                    return Ok(false);
                }
                Err(_) => 0,
            };
            if cur < wait_val {
                // Lower Ampere+ monitoredFenceThreshold (+0x10) so the GPU immediately raises
                // a non-stall IRQ when it writes >= wait_val, then re-read cur to close any race.
                let st = node.classes.lower_semsurf_threshold(
                    &rec,
                    sem_idx,
                    wait_val,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                );
                if st != nv_rs_core::rmapi::status::OK {
                    return Err(st.0);
                }
                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                cur = match node.classes.read_semsurf_value(
                    &rec,
                    sem_idx,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                ) {
                    Ok(v) => v,
                    Err(st) if st == nv_rs_core::rmapi::status::BUSY_RETRY => {
                        crate::ga10x_events::arm(g);
                        return Ok(false);
                    }
                    Err(_) => 0,
                };
            }
            if cur >= wait_val {
                node.classes.update_semsurf_threshold(
                    &rec,
                    sem_idx,
                    &mut crate::rmapi_node::memory_os::KernelOs,
                );
                Ok(true)
            } else {
                crate::ga10x_events::arm(g);
                Ok(false)
            }
        }
        // 4: SEMAPHORE_SIGNAL
        4 => {
            let sem_idx = u64::from(op.h_virt);
            let sig_val = op.virt_off;
            let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) else {
                return Err(ST_INVALID_ARGUMENT);
            };
            if sem_idx >= slots {
                return Err(ST_INVALID_ARGUMENT);
            }
            if let Err(st) = node.classes.write_semsurf_value(
                &rec,
                sem_idx,
                sig_val,
                &mut crate::rmapi_node::memory_os::KernelOs,
            ) {
                return Err(if st == nv_rs_core::rmapi::status::BUSY_RETRY {
                    ST_BUSY_RETRY
                } else {
                    ST_INVALID_STATE
                });
            }
            crate::ga10x_events::arm(g);
            *signaled = true;
            Ok(true)
        }
        _ => Err(ST_INVALID_ARGUMENT),
    }
}

/// Drains ready queued operations on `MEM_MAPPERS[idx]`. Returns `(signaled_any, still_pending)`.
#[inline(never)]
fn pump_mem_mapper(
    node: &mut Node,
    engine: &mut dyn Engine,
    idx: usize,
    remaining: &mut usize,
) -> (bool, bool) {
    let mm = mem_mappers()[idx];
    if !mm.used {
        return (false, false);
    }
    if mm.queue.q_head == 0 {
        return (false, publish_mem_mapper_failure(node, idx));
    }
    if ga10x::get(mm.gpu).is_none() {
        return (false, false);
    }
    let mut signaled = false;
    let pending = drain_mem_mapper(idx, remaining, |op| {
        exec_mm_op(node, engine, mm, op, &mut signaled)
    });
    (signaled, publish_mem_mapper_failure(node, idx) || pending)
}

fn drain_mem_mapper(
    idx: usize,
    remaining: &mut usize,
    mut exec: impl FnMut(&MemMapperNode) -> Result<bool, u32>,
) -> bool {
    while *remaining != 0 {
        let Some(&op) = mem_mappers()[idx].queue.peek(mm_pool()) else {
            break;
        };
        *remaining -= 1;
        let result = match exec(&op) {
            Err(ST_BUSY_RETRY) => Ok(false),
            other => other,
        };
        let mm = &mut mem_mappers()[idx];
        if !mm
            .queue
            .apply_op_outcome(mm_pool(), mm_pending_count(), result)
        {
            mm.notification_pending |= mm.queue.failed_status != 0;
            break;
        }
    }
    mem_mappers()[idx].queue.q_head != 0
}

fn fail_mem_mapper(idx: usize, status: u32) {
    let mm = &mut mem_mappers()[idx];
    mm.queue.failed_status = status;
    mm.notification_pending = true;
    mm_clear_queue(idx);
}

#[inline(never)]
fn publish_mem_mapper_failure(node: &Node, idx: usize) -> bool {
    let mm = &mut mem_mappers()[idx];
    let client = mm.client;
    let object = mm.object;
    mm.publish_failure(|notification, status| {
        let st = write_mem_mapper_status(node, client, notification, status);
        if st != 0 && st != ST_BUSY_RETRY {
            trace(
                b"mem_mapper failure notification (client, obj, failure, status)\0",
                client,
                object,
                status,
                st,
            );
        }
        st
    });
    mm.notification_pending
}

fn write_mem_mapper_status(
    node: &Node,
    client: u32,
    notification: MemMapperNotification,
    status: u32,
) -> u32 {
    let MemMapperNotification {
        handle,
        instance,
        offset,
    } = notification;
    if node.server.resource_instance_id(client, handle) != Some(instance) {
        return ST_INVALID_OBJECT_HANDLE;
    }
    let Some(memory) = node.classes.memory.find(client, handle) else {
        return ST_INVALID_OBJECT_HANDLE;
    };
    match memory.backing {
        Backing::System { pages, .. }
        | Backing::UserPages {
            pages,
            writable: true,
            ..
        } => {
            crate::rmapi_node::memory_os::KernelOs
                .kernel_write(memory.gpu, pages, offset, &status.to_le_bytes())
                .0
        }
        Backing::Video { .. } => {
            let Some((address, 4..)) = node.classes.memory.video_phys_at(&memory, offset) else {
                return ST_INVALID_STATE;
            };
            let Some(g) = ga10x::get(memory.gpu) else {
                return ST_INVALID_STATE;
            };
            g.mem.wr32(address, status);
            g.mem.rd32(address);
            0
        }
        _ => ST_INVALID_STATE,
    }
}

/// Pumps all `NV_MEMORY_MAPPER` instances with queued operations. Returns `(signaled_any, any_pending)`.
#[inline(never)]
fn pump_all_mem_mappers(
    node: &mut Node,
    engine: &mut dyn Engine,
    gpu_filter: Option<u32>,
    remaining: &mut usize,
) -> (bool, bool) {
    let mut next_slot = match gpu_filter {
        Some(id) => ga10x::get(id).map_or(0, |gpu| gpu.mem_mapper_next_slot),
        None => unsafe { MM_PUMP_CURSOR },
    };
    let result = pump_mapper_slots(
        &mut next_slot,
        MAX_MEM_MAPPERS,
        remaining,
        |slot, remaining| {
            let mm = mem_mappers()[slot];
            if !mm.used || (mm.queue.q_head == 0 && !mm.notification_pending) {
                return (false, false);
            }
            if gpu_filter.is_some_and(|id| id != mm.gpu) {
                return (false, true);
            }
            pump_mem_mapper(node, engine, slot, remaining)
        },
    );
    match gpu_filter {
        Some(id) => {
            if let Some(gpu) = ga10x::get(id) {
                gpu.mem_mapper_next_slot = next_slot;
            }
        }
        None => unsafe { MM_PUMP_CURSOR = next_slot },
    }
    result
}

/// Handles host-side `NV_MEMORY_MAPPER` (`0x00fe`) controls:
/// - `0x00fe_0102` (`NV00FE_CTRL_CMD_RESIZE_QUEUE`, 4 B)
/// - `0x00fe_0101` (`NV00FE_CTRL_CMD_SUBMIT_OPERATIONS`, 229,392 B = `0x3_8010`)
#[inline(never)]
fn handle_mem_mapper_ctrl(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: u64,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    let idx = mem_mappers()
        .iter()
        .position(|m| m.used && m.client == client && m.object == object)?;
    let mm = mem_mappers()[idx];
    if mm.owner != owner {
        return None;
    }
    if cmd == 0x00fe_0102 {
        if params.len() < 4 {
            return Some(ST_INVALID_ARGUMENT);
        }
        let new_sz = rd(params, 0);
        if new_sz == 0 {
            return Some(ST_INVALID_ARGUMENT);
        }
        mem_mappers()[idx].queue.max_queue_size = new_sz;
        return Some(0);
    }
    // 0x00fe_0101: NV00FE_CTRL_CMD_SUBMIT_OPERATIONS
    // +0x00000: operationsCount (u32, <= 0x1000)
    // +0x00008: operations[4096] (stride 0x38 = 56 bytes)
    // +0x38008: operationsProcessedCount (u32, output)
    if params.len() < 0x3_800c {
        return Some(ST_INVALID_ARGUMENT);
    }
    let ops_count = rd(params, 0);
    if ops_count > 0x1000 {
        return Some(ST_INVALID_ARGUMENT);
    }
    // Drain any previously queued ops that are now ready before processing this batch.
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    let (mut signaled_any, mut queueing) = pump_mem_mapper(node, engine, idx, &mut remaining);
    if mem_mappers()[idx].queue.failed_status != 0 {
        let st = mem_mappers()[idx].queue.failed_status;
        wr(params, 0x3_8008, 0);
        return Some(st);
    }
    ga10x::get(mm.gpu)?;
    let mut processed: u32 = 0;
    let mut ret_st: u32 = 0;
    for i in 0..(ops_count as usize) {
        let off = 8 + i * 56;
        let mut op = decode_mm_op(params, off);
        if op.op_type == 0 {
            ret_st = ST_INVALID_ARGUMENT;
            break;
        }
        node.classes
            .stamp_mem_mapper_op(mm.client, mm.h_semsurf, &mut op);
        queueing |= remaining == 0;
        if queueing {
            if let Err(st) = verify_mem_mapper_op(node, mm, &op) {
                ret_st = st;
                break;
            }
            if !mm_push(idx, op) {
                ret_st = ST_NO_MEMORY;
                break;
            }
            processed += 1;
            continue;
        }
        remaining -= 1;
        match exec_mm_op(node, engine, mm, &op, &mut signaled_any) {
            Ok(true) => {
                processed += 1;
            }
            Ok(false) => {
                if !mm_push(idx, op) {
                    ret_st = ST_NO_MEMORY;
                    break;
                }
                queueing = true;
                processed += 1;
            }
            Err(st) => {
                ret_st = st;
                break;
            }
        }
    }
    wr(params, 0x3_8008, processed);
    if signaled_any || queueing {
        let (fired_any, still_waiting) =
            poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining);
        if fired_any && owner == KERNEL_MODESET_OWNER {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_now();
            }
            unsafe { nv_rs_rmapi_engine_events_now() };
        } else if still_waiting {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            unsafe { nv_rs_rmapi_engine_events_later() };
        }
    }
    trace(
        b"mem_mapper submit 0x00fe0101 (obj, ops, processed, st)\0",
        object,
        ops_count,
        processed,
        ret_st,
    );
    Some(ret_st)
}

/// Sparsifies the GPU page tables covering a newly allocated `FLAG_SPARSE` virtual range
/// (`NVOS32_ALLOC_FLAGS_SPARSE`, `0x50a0` via `RM_ALLOC` or `VID_HEAP` `ALLOC_SIZE`).
#[inline(never)]
fn post_alloc_virtual_sparse(
    node: &mut Node,
    client: u32,
    raw_parent: u32,
    handle: u32,
) -> Option<u32> {
    let mem = node.classes.memory.find(client, handle)?;
    let (explicit_space, range) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range: Some(ext),
            sparse: true,
            ..
        } => (space, ext),
        _ => return None,
    };
    let g = ga10x::get(mem.gpu)?;
    let (space, dev_default_handle) =
        if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
            (explicit_space, None)
        } else if let Some(dev) = find(client, raw_parent) {
            let device = if dev.class == 0x2080 {
                dev.parent
            } else {
                raw_parent
            };
            let dev_space_id = node.classes.device_default_space_id(client, device);
            match objs::ensure_device_vas_kernel_side(g, client, device, dev_space_id) {
                Ok((0, _)) => (device, Some(device)),
                Ok((st, _)) => return Some(st),
                Err(e) => return Some(status(Err(e))),
            }
        } else {
            (explicit_space, None)
        };
    let root = objs::vas_root(g, client, space)?;
    if let Some(dev_h) = dev_default_handle {
        let _ = node.classes.set_device_default_directory(
            client,
            dev_h,
            Some(nv_rs_core::rmapi::channel::PageDir {
                address: root,
                entries: 512,
                sysmem: false,
            }),
        );
    }
    let len = range.last.saturating_sub(range.base).saturating_add(1);
    if g.mem.sparsify_range(root, range.base, len).is_err() {
        return Some(ST_NO_MEMORY);
    }
    let _ = g.mem.fb_flush();
    let _ = g.mem.tlb_invalidate(root);
    trace(
        b"sparse virtual alloc -> GA10x PT (handle, va_hi, pages, space)\0",
        handle,
        (range.base >> 32) as u32,
        (len >> 12) as u32,
        space,
    );
    Some(0)
}

/// Clears sparse PDE/PTE entries back to `0` (`INVALID`) before freeing a `FLAG_SPARSE`
/// `0x50a0` virtual range on a GA10x GPU. Returns `Some(ST_NO_MEMORY)` if splitting a partial
/// sparse PDE/PTE fails so the caller preserves the reservation and can retry.
#[inline(never)]
fn pre_free_virtual_sparse(
    node: &Node,
    client: u32,
    raw_parent: u32,
    handle: u32,
    owner: u64,
) -> Option<u32> {
    let mem = node.classes.memory.find(client, handle)?;
    let (explicit_space, range) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Virtual {
            space,
            range: Some(ext),
            sparse: true,
            ..
        } => (space, ext),
        _ => return None,
    };
    if find_root(mem.gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    let g = ga10x::get(mem.gpu)?;
    let space = if explicit_space != 0 && objs::vas_root(g, client, explicit_space).is_some() {
        explicit_space
    } else if let Some(dev) = find(client, raw_parent) {
        if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_parent
        }
    } else {
        explicit_space
    };
    let (root, vas_space_id) = objs::vas_root_and_space_id(g, client, space)?;
    let node_space_id = node
        .classes
        .resolve_space_id(client, explicit_space, raw_parent, handle);
    if node
        .classes
        .has_other_sparse_virtual_ref(
            client,
            handle,
            mem.gpu,
            explicit_space,
            root,
            node_space_id,
            range,
            mem.duped,
        )
        .is_some()
    {
        return None;
    }
    let receipt_space_id = if vas_space_id != 0 {
        vas_space_id
    } else {
        node_space_id
    };
    let len = range.last.saturating_sub(range.base).saturating_add(1);
    let res = g.mem.unsparsify_range(root, range.base, len);
    let flush_ok = g.mem.fb_flush().is_ok();
    let tlb_ok = g.mem.tlb_invalidate(root).is_ok();
    if res.is_err() {
        Some(ST_NO_MEMORY)
    } else {
        if flush_ok && tlb_ok {
            record_pre_unmapped_dma(mem.gpu, root, receipt_space_id, range.base, len);
        }
        None
    }
}

/// The classes that live in GSP-RM on Turing–Blackwell GPUs (nvdriver keeps a placeholder for the handle).
fn gsp_only(class: u32) -> bool {
    matches!(class, 0xa06c | 0x9067 | 0x9072 | 0x2081 | 0x9096)
        || is_gsp_channel_class(class)
        || is_gsp_gr_class(class)
        || is_gsp_copy_class(class)
        || is_gsp_2d_i2m_class(class)
        || is_gsp_display_class(class)
        || is_gsp_sync_export_class(class)
        || is_gsp_media_class(class)
}

/// Whether `post_alloc` creates a firmware object for `(class, par_mirror, params)` and therefore
/// must retry any retired device tree whose handle collides with `object`. Host-only allocations
/// (`NV_MEMORY_MAPPER`, `NV50_MEMORY_VIRTUAL`, `NV01_CONTEXT_DMA`, RUSD, non-stall subdevice
/// events, and unmirrored classes) do not allocate a firmware handle.
fn post_alloc_creates_firmware_object(
    class: u32,
    par_mirror: Option<Mirror>,
    params: &[u8],
) -> bool {
    let is_host_only_event = matches!(class, 0x05 | 0x78 | 0x79 | 0x7e)
        && par_mirror.is_some_and(|m| m.class == 0x2080)
        && params.len() >= 16
        && (rd(params, 12) & 0x0800_0000) != 0;
    match class {
        0x80 | 0x2080 | 0x90f1 => true,
        c if matches!(c, 0xa06c | 0x9067 | 0x9072)
            || is_gsp_channel_class(c)
            || is_gsp_gr_class(c)
            || is_gsp_copy_class(c)
            || is_gsp_2d_i2m_class(c)
            || is_gsp_media_class(c) =>
        {
            true
        }
        0x05 | 0x78 | 0x79 | 0x7e | 0x83de => !is_host_only_event,
        c if c == 0x2081
            || c == 0xa080
            || is_gsp_display_class(c)
            || is_gsp_sync_export_class(c) =>
        {
            true
        }
        _ => false,
    }
}

/// The mirror of an allocation; `Some(status)` when it concerned a GA10x GPU (non-zero: the escape fails).
#[inline(never)]
fn post_alloc(
    node: &mut Node,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
    owner: u64,
) -> Option<u32> {
    let par_mirror = (class != 0x80).then(|| find(client, parent)).flatten();
    let dst_gpu = if class == 0x80 {
        node.classes.find(client, object).map(|c| c.gpu_id)
    } else {
        par_mirror.map(|m| m.gpu)
    };
    if post_alloc_creates_firmware_object(class, par_mirror, params)
        && let Some(gpu) = dst_gpu
        && let Some(st) = retry_retired(&mut node.gpu_nice, || {
            owned_retired_device(owner, Some(gpu), client, object)
        })
        && st != 0
    {
        return Some(st);
    }
    let mirror = |gpu: u32| Mirror {
        used: true,
        gpu,
        owner,
        client,
        parent,
        object,
        class,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        retired: None,
        root_orphaned: false,
        root_deferred_retries: 0,
        next: 0,
        instance_id: 0,
    };
    match class {
        0x80 => {
            let gpu = node.classes.find(client, object)?.gpu_id;
            let g = ga10x::get(gpu)?;
            let need = 1 + usize::from(find_root(gpu, client).is_none());
            if !has_mirror_slots(need) {
                return Some(ST_NO_MEMORY);
            }
            if !ensure_client(g, client, owner) {
                return Some(ST_INVALID_STATE);
            }
            // NV0080_ALLOC_PARAMETERS (56 bytes): GSP-RM has one device (deviceId = 0).
            // Preserve hClientShare when it refers to this client or another client already
            // mirrored on this GPU (e.g. NVENC/NVDEC self-share `hClientShare == client` for
            // a per-device default VA space, matching `deviceConstruct_IMPL`).
            let p = scratch(56);
            fw::copy(p, params);
            wr(p, 0, 0);
            let h_share = rd(p, 4);
            if h_share != 0 && h_share != client && find_root(gpu, h_share).is_none() {
                wr(p, 4, 0);
            }
            let (h_tgt_cli, h_tgt_dev) = (rd(p, 8), rd(p, 12));
            if h_tgt_cli != 0 && !find(h_tgt_cli, h_tgt_dev).is_some_and(|m| m.gpu == gpu) {
                wr(p, 8, 0);
                wr(p, 12, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc device (client, hClientShare, flags, vaMode)\0",
                client,
                rd(params, 4),
                rd(params, 16),
                rd(params, 48),
            );
            trace(
                b"alloc device (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(gpu)).err().unwrap_or(0))
        }
        0x2080 => {
            let dev = find(client, parent)?;
            let g = ga10x::get(dev.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let p = scratch(4); // NV2080_ALLOC_PARAMETERS: subDeviceId 0
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc subdevice (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(dev.gpu)).err().unwrap_or(0))
        }
        // FERMI_VASPACE_A: forwarded with the user's parameters (NV_VASPACE_ALLOCATION_PARAMETERS, 0x38 bytes). One
        // UVM will own (flags IS_EXTERNALLY_OWNED 0x8) gets its page directory from UVM later
        // (NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY); any other gets the kernel side's, with GSP-RM's reserved range.
        0x90f1 => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let p = scratch(0x38);
            let n = params.len().min(0x38);
            fw::copy(&mut p[..n], &params[..n]);
            let flags = rd(p, 4);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc VA space (client, object, flags, status)\0",
                client,
                object,
                flags,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            if let Err(st) = record(g, mirror(par.gpu)) {
                return Some(st);
            }
            if flags & 0x8 == 0 {
                let space_id = node.classes.space_id_of(client, object);
                let k = objs::vas_kernel_side(g, client, parent, object, space_id);
                trace(
                    b"VA space directories (object, root, status)\0",
                    object,
                    k.map_or(0, |(_, root)| (root >> 12) as u32),
                    err(k.map(|(st, _)| st)),
                    0,
                );
                if k.map(|(st, _)| st) != Ok(0) {
                    // Only release kernel-side VA tables if GSP-RM confirmed freeing the VA space;
                    // otherwise keep any retained PD root until client free / GPU stop.
                    let freed = rm_free_confirmed(g.rm_free(client, parent, object));
                    drop_subtree(&mut node.gpu_nice, Some(g), freed, par.gpu, client, object);
                    return Some(status(k.map(|(st, _)| st)).max(ST_INVALID_STATE));
                }
                if let Ok((0, root)) = k {
                    if root != 0 {
                        let _ = node.classes.set_split_vas_directory(
                            client,
                            object,
                            Some(nv_rs_core::rmapi::channel::PageDir {
                                address: root,
                                entries: 512,
                                sysmem: false,
                            }),
                        );
                    }
                }
            }
            Some(0)
        }
        // Channel group, context share, channel, compute/3D/2D/I2M, copy, SW display, and video/media objects:
        // GSP-RM's, with the kernel-side parts.
        c if matches!(c, 0xa06c | 0x9067 | 0x9072)
            || is_gsp_channel_class(c)
            || is_gsp_gr_class(c)
            || is_gsp_copy_class(c)
            || is_gsp_2d_i2m_class(c)
            || is_gsp_media_class(c) =>
        {
            let Some(par) = find(client, parent) else {
                // a GSP-RM placeholder without a GSP-RM parent: refuse it rather than leave a handle with no object
                return node
                    .classes
                    .find(client, object)
                    .filter(|e| ga10x::is_ga10x(e.gpu_id))
                    .map(|_| ST_INVALID_STATE);
            };
            if class == 0xa06c
                && let Some(st) = reconcile_retained_tsg(owner, client, object, Some(par.gpu))
                && st != 0
            {
                return Some(st);
            }
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            // An R620+ userspace sends a 376-byte `NV_CHANNEL_ALLOC_PARAMS` (`hHandleVASpace` at +0x20);
            // toward 580 GSP-RM the kernel-side channel path reads the R580 layout, so translate it first.
            // 615's struct has the same size and is GSP-RM's own (`objs::channel_layout`).
            let r620_alloc = !g.gmc()
                && is_gsp_channel_class(class)
                && params.len() == nv_rs_core::rmapi::r620_translate::SIZE_620_CHANNEL_ALLOC;
            if is_gsp_channel_class(class) {
                trace(
                    b"channel alloc params (bytes, R620 struct, userspace major, +0x20)\0",
                    params.len() as u32,
                    u32::from(r620_alloc),
                    node.negotiated_major(owner).unwrap_or(0),
                    rd(params, 0x20),
                );
                trace(
                    b"channel alloc params (+0x24, +0x40, +0x44, +0x48)\0",
                    rd(params, 0x24),
                    rd(params, 0x40),
                    rd(params, 0x44),
                    rd(params, 0x48),
                );
            }
            if r620_alloc {
                if nv_rs_core::rmapi::r620_translate::channel_alloc_r620_to_580(params, p).is_err()
                {
                    return Some(ST_INVALID_ARGUMENT);
                }
            } else {
                fw::copy(p, &params[..len]);
            }
            let r = if class == 0xa06c {
                objs::tsg_alloc(g, client, parent, object, p)
            } else if class == 0x9067 {
                objs::ctxshare_alloc(g, client, parent, object, p)
            } else if is_gsp_channel_class(class) {
                channel(node, g, client, parent, object, class, p)
            } else if is_gsp_gr_class(class) || matches!(class, 0x902d | 0xa040 | 0xa140) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::gr_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else if is_gsp_media_class(class) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::media_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else {
                g.rm_alloc(client, parent, object, class, p)
            };
            trace(
                b"alloc (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            // back to the caller: the context share's subcontext id, a channel's ChID only (the kernel-side fields
            // of NV_CHANNEL_ALLOC_PARAMS stay ours, as with NVIDIA's kernel side)
            if is_gsp_channel_class(class) {
                let from = objs::channel_layout(g).cid;
                let at = if r620_alloc {
                    nv_rs_core::rmapi::r620_translate::CHANNEL_620_CID
                } else {
                    from
                };
                if params.len() >= at + 4 {
                    wr(params, at, rd(p, from));
                }
                if let Some(dev) = node.classes.ancestor_device(client, object) {
                    if let Some(root) = objs::vas_root(g, client, dev.handle) {
                        objs::bind_vas_space_id(g, client, dev.handle, dev.default_space_id);
                        let _ = node.classes.set_device_default_directory(
                            client,
                            dev.handle,
                            Some(nv_rs_core::rmapi::channel::PageDir {
                                address: root,
                                entries: 512,
                                sysmem: false,
                            }),
                        );
                    }
                }
            } else if class == 0x9067 {
                wr(params, 8, rd(p, 8));
            }
            let (engine_id, alloc_key) =
                resolve_descendant_engine_id(g, par.gpu, client, parent, class, params);
            let mut m = mirror(par.gpu);
            m.engine_id = engine_id;
            m.descendant_alloc_key = alloc_key;
            if let Err(st) = record(g, m) {
                return Some(st);
            }
            if class == 0xa06c {
                let eng_type = if params.len() >= 16 {
                    rd(params, 12)
                } else {
                    1
                };
                if let Some(policy) =
                    crate::rmapi_node::on_tsg_alloc(node, par.gpu, client, object, eng_type)
                {
                    // GFXP and CILP need preemption context buffers that gr_object_alloc never promotes (CUDA
                    // gets MAIN, PM, PATCH); with them set, GSP-RM refused the group's next compute object with
                    // NV_ERR_INSUFFICIENT_RESOURCES and every CUDA context failed on a TU104.
                    node.gpu_nice
                        .set_tsg_channel_preempt_supported(client, object, false);
                    let (sched_outcome, _, _) =
                        apply_tsg_policy_ga10x(g, client, object, &policy, true, false, false);
                    if sched_outcome == nv_rs_core::gpu_nice::SchedSyncOutcome::Applied {
                        node.gpu_nice.confirm_tsg_applied(client, object, policy);
                    } else if sched_outcome
                        == nv_rs_core::gpu_nice::SchedSyncOutcome::PartialUnknown
                    {
                        node.gpu_nice
                            .mark_tsg_partial_unknown(client, object, policy);
                    } else {
                        node.gpu_nice.mark_tsg_needs_sync(client, object);
                    }
                } else if !GPU_NICE_FULL_NOTED.swap(true, core::sync::atomic::Ordering::Relaxed) {
                    // gpu_nice is full (more processes than it tracks, or several busy GPUs): the group keeps
                    // GSP-RM's default schedule, as with the stock driver. ponytail: said once per load
                    crate::ga10x_gsp::note(
                        g.pci,
                        b"gpu_nice: no room to track a channel group, it keeps the default schedule (client, object)\0",
                        u64::from(client),
                        u64::from(object),
                        0,
                        0,
                    );
                }
            } else if is_gsp_channel_class(class) && par.class == 0xa06c {
                let _ = crate::rmapi_node::on_channel_alloc(
                    &mut node.gpu_nice,
                    client,
                    parent,
                    object,
                    false,
                );
            } else if is_gsp_gr_class(class) {
                if let Some(tsg) = g.objs.channel_tsg(client, parent) {
                    if tsg != 0 {
                        let is_compute = (class & 0xff) == 0xc0;
                        if let Some((subdev, _, _)) = node
                            .gpu_nice
                            .attach_gr_object(client, tsg, parent, is_compute)
                        {
                            if subdev == 0
                                || (!node.classes.find(client, subdev).is_some_and(|e| {
                                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice
                                        && e.gpu_id == par.gpu
                                }) && !is_live_subdevice(client, par.gpu, subdev))
                            {
                                let resolved = node
                                    .classes
                                    .first_subdevice_for_gpu(client, Some(par.gpu))
                                    .or_else(|| subdevice_of(client, par.gpu))
                                    .filter(|&s| s != 0)
                                    .unwrap_or(0);
                                node.gpu_nice.set_tsg_subdevice(client, tsg, resolved);
                            }
                        }
                    }
                }
            }
            Some(0)
        }
        // Events (NV01_EVENT 0x05, NV01_EVENT_OS_EVENT 0x79, KERNEL_CALLBACK 0x78/0x7e) and the
        // debugger (GT200_DEBUGGER) below GSP-RM objects: forwarded as NVIDIA's kernel side does
        // (an event's OS-event / callback pointer stays kernel-side: data 0). `NV01_EVENT` (0x05)
        // names its concrete event class (typically 0x79) in `params[8..12]`. An event GSP-RM
        // refuses keeps nvdriver's own answer.
        0x05 | 0x78 | 0x79 | 0x7e | 0x83de => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            let is_event = class != 0x83de;
            let eff_class = if class == 0x05 && params.len() >= 12 {
                let inner = rd(params, 8);
                if inner != 0 {
                    inner
                } else {
                    0x79
                }
            } else {
                class
            };
            // 580.196.07 `eventConstruct_IMPL` (`0x327d50..0x327d7c`): on GSP-client GPUs,
            // non-stall Subdevice events (`NV01_EVENT_NONSTALL_INTR`, `0x0800_0000`, e.g. GR0,
            // CE, video, and `FIFO_EVENT_MTHD` `0x23`) are 100% host-side and NEVER send an
            // RPC to GSP-RM. Skipping GSP-RM eliminates ~400 sync alloc/free RPCs/sec in Vulkan.
            let is_subdev_nonstall = is_event
                && par.class == 0x2080
                && params.len() >= 16
                && (rd(params, 12) & 0x0800_0000) != 0;
            // Every event arms the GPU's event IRQ, not only non-stall and display ones: GSP-RM
            // posts forwarded events back as `EVENT_POST_EVENT`, read from the MSGQ by the IRQ's
            // GSP slot or the deferred retry, which skips GPUs whose events are off.
            if is_event {
                crate::ga10x_events::arm(g);
            }
            if is_subdev_nonstall {
                return Some(0);
            }
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            if is_event && len >= 0x18 {
                if rd(p, 4) == 0 {
                    wr(p, 4, parent);
                }
                wr(p, 0x10, 0);
                wr(p, 0x14, 0);
                // As NVIDIA's GSP client does (`NV_RM_RPC_ALLOC_EVENT` on FW clients, 580.196.07
                // through 621.73.04): with `NV01_EVENT_CLIENT_RM` GSP-RM posts the event back to the
                // client RM as `EVENT_POST_EVENT` (hClient, hEvent; `_kgspRpcPostEvent`), which the
                // posted-event path delivers. Without it the compute object's SM-exception notifiers
                // never reach libcuda, and a CUDA trap, breakpoint or misaligned-address fault leaves
                // it waiting forever.
                wr(p, 0x0c, rd(p, 0x0c) | nv_rs_core::rmapi::event::FLAG_CLIENT_RM);
            }
            let r = g.rm_alloc(client, parent, object, eff_class, p);
            trace(
                b"alloc event / debugger (client, object, class, status)\0",
                client,
                object,
                eff_class,
                err(r),
            );
            if r != Ok(0) {
                return Some(if is_event { 0 } else { status(r) });
            }
            Some(
                record(
                    g,
                    Mirror {
                        class: eff_class,
                        ..mirror(par.gpu)
                    },
                )
                .err()
                .unwrap_or(0),
            )
        }
        // NV50_MEMORY_VIRTUAL (`0x50a0`): host-side in Node; sparsify GA10x page tables
        // immediately when `NVOS32_ALLOC_FLAGS_SPARSE` (`0x0400_0000`) is set.
        0x50a0 => post_alloc_virtual_sparse(node, client, parent, object),
        // NV_MEMORY_MAPPER (`0x00fe`): 100% host-side in 580.196.07 (`memmapperConstruct_IMPL`).
        0x00fe => post_alloc_mem_mapper(node, client, parent, object, params, owner),
        // NV01_CONTEXT_DMA (`0x0002`): 100% host-side in 580.196.07 (`ctxdmaConstruct_IMPL`);
        // managed directly in `Node` + `disp_instmem_pa` with zero GSP-RM round-trips.
        0x0002 => None,
        // pure GSP-side objects below a mirrored device / subdevice / display:
        // NV2081_BINAPI, KEPLER_DEVICE_VGPU (0xa080, Open-IOV / VGX vGPU config),
        // Display RM classes (0x0073 DispCommon, NvDisplay *70, DispSfUser *71,
        // DispCapabilities *73, Core/Window/WindowImm/CursorImm channels, DispSw, AnyChannel),
        // and ZBC (0x9096).
        c if c == 0x2081 || c == 0xa080 || is_gsp_display_class(c) || is_gsp_sync_export_class(c) => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            if !has_mirror_slots(1) {
                return Some(ST_NO_MEMORY);
            }
            if is_disp_channel_class(class) {
                let pb_st = set_disp_channel_pushbuf(g, node, par.gpu, client, class, params);
                trace(
                    b"disp channel pushbuf 0x20800a58 (class, inst, status)\0",
                    class,
                    if params.len() >= 4 { rd(params, 0) } else { 0 },
                    pb_st,
                    0,
                );
                if pb_st != 0 {
                    return Some(if pb_st == 0xffff {
                        ST_INVALID_STATE
                    } else {
                        pb_st
                    });
                }
            }
            let len = params.len().min(1024);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc display/sync/binapi (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            fw::copy(&mut params[..len], p);
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // `0xde` on a GPU with an RUSD buffer: the allocation's `polledDataMask` (`NV00DE_ALLOC_PARAMETERS`)
        rusd::CLASS => {
            let gpu = node.classes.rusd.object_gpu(client, object)?;
            let mask = if params.len() >= 8 {
                rd64(params, 0)
            } else {
                0
            };
            let st = node
                .classes
                .rusd
                .alloc_poll(client, object, mask, rusd_send);
            trace(
                b"RUSD object (client, object, mask lo, status)\0",
                client,
                object,
                mask as u32,
                st.0,
            );
            rusd_refresh_gpu(node, gpu);
            Some(st.0)
        }
        c if gsp_only(c) => None,
        _ => None,
    }
}

/// Before nvdriver frees `client`'s object `object` (not a GSP-RM one): a GA10x channel that uses it as USERD or
/// error notifier is freed first, in GSP-RM and here, as stock RM frees a channel with its error notifier
/// (`refAddDependant`): GSP-RM must never keep the address of frames that go back to the allocator. `Some(status)`:
/// GSP-RM refused a channel's free; the free of the memory fails with it, and its frames stay. Only on the GPUs where
/// the caller (`owner`, the file) owns `client`: this runs before nvdriver's own checks, so another file's client is
/// left to them.
#[inline(never)]
fn free_memory_users(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    owner: u64,
    object: u32,
) -> Option<u32> {
    let mut gpus = [u32::MAX; 8];
    let mut n = 0;
    for m in table()[..mirror_hi()].iter() {
        if m.used
            && m.class == CLASS_ROOT
            && m.retired.is_none()
            && m.client == client
            && m.owner == owner
            && n < gpus.len()
        {
            gpus[n] = m.gpu;
            n += 1;
        }
    }
    for &gpu in &gpus[..n] {
        let Some(g) = ga10x::get(gpu) else { continue };
        while let Some((chan, tsg)) = objs::channel_using_memory(g, client, object) {
            let r = g.rm_free(client, tsg, chan);
            trace(
                b"free channel before its memory (channel, memory, status)\0",
                chan,
                object,
                err(r),
                0,
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            drop_subtree(gpu_nice, Some(&mut *g), true, gpu, client, chan);
            objs::obj_free(g, client, chan);
        }
    }
    None
}

/// The kernel side of an `RM_FREE` of `object` (not a client) below `parent`: its callbacks and memory mappers go, and
/// GSP-RM frees it if it is mirrored. Then its mirrors go, and its kernel-side state once GSP-RM confirmed; a device
/// whose FREE has no confirmed answer becomes retiring with its subtree, and otherwise after a refusal or an RPC error
/// the mirrors stay unless `drop_on_failure`. A mirror whose GPU is gone just goes. Returns GSP-RM's answer; `None`
/// when no free went to GSP-RM.
#[inline(never)]
fn rm_free_object(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    root: u32,
    parent: u32,
    object: u32,
    drop_on_failure: bool,
) -> Option<Result<u32, i32>> {
    // Cancel any queued or in-flight `0x78`/`0x7e` callbacks for this object before
    // returning to the caller.
    purge_deferred_kcbs(root, object);
    ga10x::each_active(|g| {
        g.ev.cancel_kernel_cb(root, object);
    });
    // host-side state keyed by `object`: `NV01_CONTEXT_DMA` (`0x0002`) and `NV_MEMORY_MAPPER` (`0x00fe`) live
    // host-side in 580.196.07
    drop_mem_mapper(root, object);
    let Some(m) = find(root, object) else {
        ga10x::each_active(|g| {
            disp_instmem_unbind_all(g, root, object);
        });
        purge_and_unbind_modeset(None, None, root, object);
        return None;
    };
    let Some(g) = ga10x::get(m.gpu) else {
        drop_subtree(gpu_nice, None, false, m.gpu, root, object);
        return None;
    };
    if m.is_device() {
        return Some(free_device(gpu_nice, g, m));
    }
    let r = g.rm_free(root, parent, object);
    trace(
        b"free (client, object, class, status)\0",
        root,
        object,
        m.class,
        err(r),
    );
    if r == Ok(0) {
        release_freed(gpu_nice, g, m);
    } else {
        if is_root_free_timeout(r) {
            clear_deferred_rusd_confirmed_recovery(m.gpu);
        }
        if drop_on_failure {
            // kernel-side state (and memory) goes only once GSP-RM freed the object; after a failure GSP-RM may still use
            // it, so that stays (a leak, not a reuse)
            drop_subtree(gpu_nice, Some(g), false, m.gpu, root, object);
        }
    }
    Some(r)
}

/// GSP-RM freed `m`: its bindings, its subtree (in `m`'s own tree) with its kernel-side state, and a device's channel
/// groups go.
fn release_freed(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, g: &mut Ga10xGpu, m: Mirror) {
    release_tree(g, m, |g, i, e| drop_mirror_slot(gpu_nice, Some(g), true, i, m.client, e));
}

/// Unbinds `m`, ends each mirror of its tree with `drop`, deepest first, and frees a device's channel groups.
fn release_tree(g: &mut Ga10xGpu, m: Mirror, mut drop: impl FnMut(&mut Ga10xGpu, usize, Mirror)) {
    disp_instmem_unbind_all(g, m.client, m.object);
    purge_and_unbind_modeset(Some(g), Some(m.gpu), m.client, m.object);
    each_deepest_first(m, |i, e| drop(g, i, e));
    if m.is_device() {
        objs::device_tsgs_free(g, m.client, m.object);
    }
}

/// Whether any retired device tree of `client` on `gpu` is still held.
fn has_retired_trees_of(gpu: u32, client: u32) -> bool {
    mirrors()[..mirror_hi()]
        .iter()
        .any(|m| m.used && m.gpu == gpu && m.client == client && m.class != CLASS_ROOT && m.retired.is_some())
}

/// GSP-RM created client `client` of `g` anew, which it refuses while a client of that handle exists, so the client
/// of each retired tree of `client` on `g` is gone with all its objects. Those trees go with their kernel-side state
/// before a new object takes any of their handles; their host-only state went at their retirement. Any remaining
/// kernel-side `objs` state for the old `client` (e.g., device TSGs retained after a terminal `INVALID_STATE` refusal
/// of `free_device` whose mirrors were already cleared) is also released via `objs::client_free`.
pub(crate) fn release_retired_trees_of(g: &mut Ga10xGpu, client: u32) {
    let gpu = g.gpu_id;
    let retired = |m: &&Mirror| m.used && m.gpu == gpu && m.client == client && m.retired.is_some() && m.is_device();
    while let Some(m) = mirrors()[..mirror_hi()].iter().find(retired).copied() {
        release_tree(g, m, |g, i, e| end_mirror_slot(Some(g), true, i, client, e));
    }
    objs::client_free(g, client);
    notify_retired_backing_release();
}

/// A first device FREE that reached GSP-RM without a confirmed answer: its device stays, retired.
fn leaves_retired(r: Result<u32, i32>) -> bool {
    matches!(r, Err(_) | Ok(ST_TIMEOUT))
}

/// Live device `m`'s first FREE reached GSP-RM without a confirmed answer: the device and every live mirror below it
/// become one new retired tree. Their native objects are gone, so their host-only state goes now, while their handles
/// still name them alone: a client reusing the handles may name other objects with them before the tree is released.
fn mark_retiring(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, g: Option<&mut Ga10xGpu>, m: Mirror) {
    if m.retired.is_some() || slot_of(m.client, m.object, None).is_none_or(|i| table()[i].gpu != m.gpu) {
        return;
    }
    let tree = Some(RetiredTree::next(m.gpu));
    let mut g = g;
    each_deepest_first(m, |i, e| {
        forget_host_state(gpu_nice, g.as_deref_mut(), m.client, &e);
        table()[i].retired = tree;
    });
}

/// The device of retired tree `tree`.
fn retired_device(tree: RetiredTree) -> Option<Mirror> {
    mirrors()[..mirror_hi()].iter().find(|m| m.used && m.retired == Some(tree) && m.is_device()).copied()
}

/// The devices of the retired trees that hold `object` of `client`.
fn retired_devices_holding(client: u32, object: u32) -> impl Iterator<Item = Mirror> {
    mirrors_of(client, object).filter_map(|(_, m)| retired_device(m.retired?))
}

/// The device of a retired tree `owner`'s file allocated that holds `object` of `client` (optionally scoped to `gpu`):
/// a client handle the server reassigned to another file names a different client, which must not retry the retired
/// one's FREE, and a retired tree on another GPU does not occupy the destination GPU's handle namespace.
fn owned_retired_device(owner: u64, gpu: Option<u32>, client: u32, object: u32) -> Option<Mirror> {
    retired_devices_holding(client, object)
        .find(|m| m.owner == owner && gpu.is_none_or(|id| m.gpu == id))
}

/// GSP-RM's FREE of device `m`, whose native object is gone. Every answer ends the device's tree, as stock
/// `clientFreeResource` frees the resource whatever its FREE RPC returned: answered gone (freed, or not found, as after
/// an unconfirmed attempt), the tree goes with its kernel-side state; refused, its mirrors go and the kernel-side state
/// GSP-RM may still use stays until GSP-RM confirms the client is gone (`free_client` -> `objs::client_free`, client
/// recreation via `release_retired_trees_of` -> `objs::client_free`, or GPU teardown via `objs::release_all`). Only a
/// FREE without a definite answer retires the tree with its saved identity, for a retry. Returns GSP-RM's answer, as
/// stock does.
fn free_device(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, g: &mut Ga10xGpu, m: Mirror) -> Result<u32, i32> {
    let r = g.rm_free_confirmed(m.client, m.parent, m.object).map_err(|(error, _)| error);
    trace(b"free device (client, object, retry, status)\0", m.client, m.object, m.retired.is_some() as u32, err(r));
    if r.is_ok_and(gone_from_gsp_rm) {
        release_freed(gpu_nice, g, m);
    } else if leaves_retired(r) {
        if is_root_free_timeout(r) {
            clear_deferred_rusd_confirmed_recovery(m.gpu);
        }
        mark_retiring(gpu_nice, Some(g), m);
    } else {
        drop_tree(gpu_nice, Some(g), false, m);
    }
    r
}

/// A FREE answer that leaves the object absent from GSP-RM: freed now, or already gone with its parent or client.
fn gone_from_gsp_rm(st: u32) -> bool {
    [0, ST_INVALID_OBJECT_HANDLE, objs::ST_OBJECT_NOT_FOUND, nv_rs_core::rmapi::status::INVALID_CLIENT.0].contains(&st)
}

struct RetiredFreeOutcome {
    status: u32,
    confirmed_release: bool,
    tree_ended: bool,
}

/// The FREE of retired device `m` again, with its saved identity. Returns status 0 once its tree is gone from GSP-RM,
/// else the status, together with whether GSP-RM confirmed the release and whether the retired tree ended.
fn retry_device_free(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, m: Mirror) -> RetiredFreeOutcome {
    let Some(g) = ga10x::get(m.gpu) else {
        drop_tree(gpu_nice, None, false, m);
        return RetiredFreeOutcome {
            status: 0,
            confirmed_release: true,
            tree_ended: true,
        };
    };
    match free_device(gpu_nice, g, m) {
        Ok(st) if gone_from_gsp_rm(st) => RetiredFreeOutcome {
            status: 0,
            confirmed_release: true,
            tree_ended: true,
        },
        r => RetiredFreeOutcome {
            status: status(r),
            confirmed_release: false,
            tree_ended: !leaves_retired(r),
        },
    }
}

/// Whether ending a retired device tree of `(gpu, client)` removed the last retired tree blocking an eligible
/// orphaned pending root of that client.
fn has_unblocked_deferred_orphaned_pending_root_on(g: &Ga10xGpu, gpu: u32, client: u32) -> bool {
    if has_retired_trees_of(gpu, client) {
        return false;
    }
    if g.vf.owns_client_handle(client) {
        return false;
    }
    for idx in 0..PENDING_ROOTS_CAP {
        let pr = pending_roots()[idx];
        if pr.used
            && pr.orphaned
            && pr.gpu == gpu
            && pr.client == client
            && !pr.from_free
            && pr.deferred_retries < DEFERRED_ROOT_RETRY_MAX
        {
            return true;
        }
    }
    false
}

/// Whether ending a retired device tree of `(gpu, client)` removed the last retired tree blocking an eligible
/// orphaned pending root of that client.
fn has_unblocked_deferred_orphaned_pending_root_for(gpu: u32, client: u32) -> bool {
    let Some(g) = ga10x::get(gpu) else {
        return false;
    };
    has_unblocked_deferred_orphaned_pending_root_on(g, gpu, client)
}

#[inline]
fn notify_retired_backing_release() {
    #[cfg(all(not(nv_rs_edu_guest), any(test, not(feature = "host"))))]
    crate::uvm_interface_ffi::notify_backing_retirement();
}

/// The FREE of each retired device `next` names, with its saved identity, until one stays unconfirmed. Returns that
/// status, 0 once every one was confirmed, or `None` when `next` named none.
fn retry_retired(gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable, next: impl Fn() -> Option<Mirror>) -> Option<u32> {
    let mut device = next()?;
    let mut any_confirmed_release = false;
    let mut unblocked_root_gpus = TimedOutGpus::new();
    loop {
        let gpu = device.gpu;
        let client = device.client;
        let outcome = retry_device_free(gpu_nice, device);
        if outcome.confirmed_release {
            any_confirmed_release = true;
        }
        if outcome.tree_ended && has_unblocked_deferred_orphaned_pending_root_for(gpu, client) {
            unblocked_root_gpus.insert(gpu);
        }
        match next() {
            Some(again) if outcome.status == 0 => device = again,
            _ => {
                if any_confirmed_release {
                    notify_retired_backing_release();
                }
                if unblocked_root_gpus.len > 0 {
                    let mut schedule_retry = false;
                    for &gpu in &unblocked_root_gpus.gpus[..unblocked_root_gpus.len] {
                        let armed = if deferred_root_cooldown_active(gpu) {
                            let ready_at_ns = deferred_root_probe_cooldown_for(gpu)
                                .and_then(|cd| cd.disarmed_at_ns)
                                .map_or(0, |t| t.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS));
                            arm_deferred_root_retry_after(gpu, ready_at_ns)
                        } else {
                            arm_deferred_root_retry(gpu)
                        };
                        if armed {
                            schedule_retry = true;
                        }
                    }
                    if schedule_retry {
                        crate::uvm_interface_ffi::schedule_retirement_retry(true);
                    }
                }
                return Some(outcome.status);
            }
        }
    }
}

/// The GPUs that answered an early free ([`free_channel_groups_first`]) with an RPC error: they get no more. Only a
/// published GPU can answer, and at most [`ga10x::MAX_GPUS`] are published, so the set cannot fill.
#[derive(Default)]
struct FailedGpus([Option<u32>; ga10x::MAX_GPUS]);

impl FailedGpus {
    fn contains(&self, gpu: u32) -> bool {
        self.0.contains(&Some(gpu))
    }

    fn insert(&mut self, gpu: u32) {
        if let Some(slot) = self.0.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(gpu);
        }
    }
}

/// Before an `RM_FREE` of a device (`object`, a GSP-RM `0x80`) or of a whole client (`object == client`): each
/// device's topmost channel groups and channels are freed in GSP-RM first, in pending-free-list order, where stock RM
/// sends each object's free as it destroys it (`serverFreeResourceRpcUnderLock`). Otherwise nvdriver's walk unmaps
/// their memory before GSP-RM hears of the free. One free per topmost group or channel (GSP-RM frees what is below);
/// invalidated dependants outside the subtree are left to the walk. A refused free keeps its mirror for the device
/// free and the walk goes on, as stock asserts the status and continues (`clientFreeResource`); after an RPC error
/// the GPU goes into `failed` (the caller keeps it across devices) and gets no more. `owner`: the file of the
/// `RM_FREE` (another file's client: none); `None` for the last release of the GPU.
#[inline(never)]
fn free_channel_groups_first(
    node: &mut Node,
    engine: &mut dyn Engine,
    owner: Option<u64>,
    client: u32,
    object: u32,
    failed: &mut FailedGpus,
) {
    if object != client && find(client, object).is_none_or(|m| !m.is_device()) {
        return;
    }
    if object == client && find_root_by_client(client).is_none() {
        return;
    }
    let bound = nv_rs_core::rmapi::gpu::Bound {
        classes: &mut node.classes,
        gpus: &mut node.gpus,
        os: &mut crate::rmapi_node::memory_os::KernelOs,
        engine,
        nested: &mut [],
    };
    let roots = node
        .server
        .high_priority_free_roots(owner, client, object, &bound);
    for &handle in roots.as_slice() {
        // host-side objects are the native walk's alone
        let Some(m) = find(client, handle) else {
            continue;
        };
        if !failed.contains(m.gpu)
            && matches!(
                rm_free_object(&mut node.gpu_nice, client, m.parent, handle, false),
                Some(Err(_))
            )
        {
            failed.insert(m.gpu);
        }
    }
}

/// Before the last release of `gpu`'s device node, which frees every device of the GPU: [`free_channel_groups_first`]
/// for each of them, until an RPC error.
#[inline(never)]
pub(crate) fn free_channel_groups_of_gpu(node: &mut Node, engine: &mut dyn Engine, gpu: u32) {
    if ga10x::get(gpu).is_none() {
        return;
    }
    let mut failed = FailedGpus::default();
    for i in 0..mirror_hi() {
        let m = table()[i];
        if failed.contains(gpu) {
            break;
        }
        if m.is_device_of(gpu) {
            free_channel_groups_first(node, &mut *engine, None, m.client, m.object, &mut failed);
        }
    }
}

/// `AMPERE_CHANNEL_GPFIFO_A`: USERD = hUserdMemory[0] + userdOffset[0] (+0x20 / +0x40 on 580, +0x24 / +0x48 on 615:
/// [`objs::channel_layout`]), which must be video memory with the 512-byte USERD inside it; the error notifier =
/// hObjectError (+0), its first system-memory page. 615's `kchannelConstruct_IMPL` first refuses a nonzero
/// `subDeviceId` that is not one-hot within `NVA06F_DMA_SUBDEVICE_MASK` (INVALID_ARGUMENT).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn channel(
    node: &mut Node,
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> Result<u32, i32> {
    let l = objs::channel_layout(g);
    if p.len() < l.user_end {
        trace(
            b"channel refused: params short (bytes, user_end)\0",
            p.len() as u32,
            l.user_end as u32,
            0,
            0,
        );
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.gmc() && !nv_rs_core::gpu::gsp_gmc::rm_layout::sub_device_id_valid(rd(p, l.sub_device_id))
    {
        trace(
            b"channel refused: subDeviceId\0",
            rd(p, l.sub_device_id),
            0,
            0,
            0,
        );
        return Ok(ST_INVALID_ARGUMENT);
    }
    let userd_off = rd64(p, l.userd_offset);
    let userd_raw = rd(p, l.h_userd_memory);
    let userd_h = node.classes.resolve_memory_handle(client, userd_raw);
    wr(p, l.h_userd_memory, userd_h);
    let userd = node.classes.memory.find(client, userd_h).map(|m| m.backing);
    let userd_pa = match userd {
        Some(nv_rs_core::rmapi::memory::Backing::Video {
            offset,
            bytes,
            scatter_id: 0,
            ..
        }) if userd_off.checked_add(0x200).is_some_and(|end| end <= bytes) => offset + userd_off,
        other => {
            // kind: 0 no memory object, 1 video, 2 register, 3 system, 4 virtual, 5 other
            let (kind, bytes, scatter) = match other {
                None => (0, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::Video {
                    bytes, scatter_id, ..
                }) => (1, bytes, scatter_id),
                Some(nv_rs_core::rmapi::memory::Backing::Register { .. }) => (2, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::System { .. }) => (3, 0, 0),
                Some(nv_rs_core::rmapi::memory::Backing::Virtual { .. }) => (4, 0, 0),
                Some(_) => (5, 0, 0),
            };
            trace(
                b"channel refused: USERD (hUserdMemory, resolved, kind, scatter)\0",
                userd_raw,
                userd_h,
                kind,
                scatter,
            );
            trace(
                b"channel refused: USERD (bytes lo, bytes hi, offset lo, offset hi)\0",
                bytes as u32,
                (bytes >> 32) as u32,
                userd_off as u32,
                (userd_off >> 32) as u32,
            );
            return Ok(ST_INVALID_ARGUMENT);
        }
    };
    let (mut err_pa, mut err_token, mut err_off, mut err_size, mut err_vram, mut err_mem) =
        (0u64, 0u64, 0u64, 0u64, false, 0u32);
    let raw_err = rd(p, 0);
    if raw_err != 0 {
        // hObjectError may be a Memory handle directly OR a ContextDma (0x2) wrapping a Memory handle + offset.
        let (resolved_err, ctx_off) = node.classes.resolve_memory_with_offset(client, raw_err);
        let ctx_limit_bytes = node
            .classes
            .find(client, raw_err)
            .filter(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma && e.ctxdma_limit != 0)
            .map_or(0, |e| e.ctxdma_limit.saturating_add(1));
        if resolved_err != 0 {
            wr(p, 0, resolved_err);
            if let Some(m) = node.classes.memory.find(client, resolved_err) {
                match m.backing {
                    nv_rs_core::rmapi::memory::Backing::System { pages, .. }
                        if ctx_off < m.size =>
                    {
                        let page_idx = ctx_off >> 12;
                        let page_off = ctx_off & 0xfff;
                        let avail = m.size - ctx_off;
                        if unsafe {
                            nv_rs_rmapi_os_page_dma(g.gpu_id, pages, page_idx, &mut err_pa)
                        } == 0
                        {
                            err_pa = err_pa.saturating_add(page_off);
                            err_token = pages;
                            err_size = if ctx_limit_bytes != 0 {
                                ctx_limit_bytes.min(avail)
                            } else {
                                avail
                            };
                            err_mem = resolved_err;
                            err_off = ctx_off;
                        } else {
                            err_pa = 0;
                            err_off = 0;
                            err_size = 0;
                        }
                    }
                    nv_rs_core::rmapi::memory::Backing::Video { offset, bytes, .. }
                        if ctx_off < bytes =>
                    {
                        if let Some(pa) = offset.checked_add(ctx_off) {
                            let avail = bytes - ctx_off;
                            err_pa = pa;
                            err_size = if ctx_limit_bytes != 0 {
                                ctx_limit_bytes.min(avail)
                            } else {
                                avail
                            };
                            err_vram = true;
                            err_mem = resolved_err;
                            err_off = ctx_off;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    trace(
        b"channel memory (USERD, error notifier)\0",
        userd_pa as u32,
        (userd_pa >> 32) as u32,
        err_pa as u32,
        (err_pa >> 32) as u32,
    );
    let dev_space_id = node.classes.device_default_space_id(client, parent);
    objs::channel_alloc(
        g,
        client,
        parent,
        object,
        class,
        p,
        userd_pa,
        err_pa,
        err_token,
        err_off,
        err_size,
        err_vram,
        err_mem,
        dev_space_id,
    )
}

/// Display DMA/PIO channel classes requiring `0x2080_0a58` (`INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER`)
/// before `GSP_RM_ALLOC` (`kdispSetPushBufferParamsToPhysical_IMPL`, `0x1a5d10`).
#[inline]
fn is_disp_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xc37d
            | 0xc57d
            | 0xc67d
            | 0xc77d
            | 0xc97d
            | 0xca7d
            | 0xcb7d
            | 0xc37e
            | 0xc57e
            | 0xc67e
            | 0xc97e
            | 0xca7e
            | 0xcb7e
            | 0xc37b
            | 0xc57b
            | 0xc67b
            | 0xc97b
            | 0xca7b
            | 0xcb7b
            | 0xc37a
            | 0xc57a
            | 0xc67a
            | 0xc97a
            | 0xca7a
            | 0xcb7a
    )
}

#[inline]
fn is_disp_dma_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xc37d
            | 0xc57d
            | 0xc67d
            | 0xc77d
            | 0xc97d
            | 0xca7d
            | 0xcb7d
            | 0xc37e
            | 0xc57e
            | 0xc67e
            | 0xc97e
            | 0xca7e
            | 0xcb7e
            | 0xc37b
            | 0xc57b
            | 0xc67b
            | 0xc97b
            | 0xca7b
            | 0xcb7b
    )
}

/// Sends `NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER` (`0x2080_0a58`, 56 B) matching
/// 580.178.04 `kdispSetPushBufferParamsToPhysical_IMPL` (`0x1a5d10`) and
/// `kdispGetPBTargetAperture_v03_00` (`0x1a2d10`).
const MAX_NONSTALL_ACTIONS: usize = 128;

#[derive(Clone, Copy)]
struct NonstallAction {
    used: bool,
    /// GPU the client was authorized on. A client handle is a per-file name, so the same number can
    /// belong to another session on another GPU; the record must carry the instance it was made for.
    gpu: u32,
    client: u32,
    source: u32,
    ev_idx: u32,
    action: u32,
}

const EMPTY_NONSTALL_ACTION: NonstallAction = NonstallAction {
    used: false,
    gpu: 0,
    client: 0,
    source: 0,
    ev_idx: 0,
    action: 0,
};

static mut NONSTALL_ACTIONS: [NonstallAction; MAX_NONSTALL_ACTIONS] =
    [EMPTY_NONSTALL_ACTION; MAX_NONSTALL_ACTIONS];

static NONSTALL_ACTION_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static LAST_FAST_EV_GEN: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(u64::MAX);
static LAST_FAST_ACT_GEN: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(u64::MAX);
static LAST_FAST_ASYNC: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(u32::MAX);

const FAST_NONSTALL_MAX: usize = 64;
const FAST_NONSTALL_MAX_GPUS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct FastNonstallEntry {
    gpu_id: u32,
    slot_mask: u32,
    owner: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastNonstallGpu {
    gpu_id: u32,
    fallback_mask: u32,
}

static mut FAST_NONSTALL_ENTRIES: [FastNonstallEntry; FAST_NONSTALL_MAX] = [FastNonstallEntry {
    gpu_id: 0,
    slot_mask: 0,
    owner: 0,
}; FAST_NONSTALL_MAX];
static mut FAST_NONSTALL_GPUS: [FastNonstallGpu; FAST_NONSTALL_MAX_GPUS] = [FastNonstallGpu {
    gpu_id: 0,
    fallback_mask: 0,
}; FAST_NONSTALL_MAX_GPUS];

fn set_nonstall_action(client: u32, gpu: u32, source: u32, ev_idx: u32, action: u32) {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    if let Some(slot) = table
        .iter_mut()
        .find(|e| {
            e.used
                && e.gpu == gpu
                && e.client == client
                && e.source == source
                && e.ev_idx == ev_idx
        })
    {
        if slot.action != action {
            slot.action = action;
            NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    if let Some(slot) = table.iter_mut().find(|e| !e.used) {
        *slot = NonstallAction {
            used: true,
            gpu,
            client,
            source,
            ev_idx,
            action,
        };
        NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

fn nonstall_action(gpu: u32, client: u32, source: u32, ev_idx: u32) -> u32 {
    let table = unsafe { &*core::ptr::addr_of!(NONSTALL_ACTIONS) };
    table
        .iter()
        .find(|e| {
            e.used
                && e.gpu == gpu
                && e.client == client
                && e.source == source
                && e.ev_idx == ev_idx
        })
        .map_or(2, |e| e.action)
}

/// Drops the nonstall action records of `client`, but only on the GPUs this session was authorized
/// on. The handle alone is not an identity: after it is reused by a session on another GPU, clearing
/// by number would wipe that session's records while leaving its firmware state untouched.
fn clear_nonstall_actions_client(client: u32, authorized: &[u32]) {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    let mut changed = false;
    for e in table.iter_mut() {
        if e.used && e.client == client && authorized.contains(&e.gpu) {
            *e = EMPTY_NONSTALL_ACTION;
            changed = true;
        }
    }
    if changed {
        NONSTALL_ACTION_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

/// Marks the C hardirq nonstall fast-post snapshot temporarily not-ready while Rust
/// event/action/async-waiter state is about to be mutated under `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline]
pub(crate) fn invalidate_fast_nonstall_table() {
    LAST_FAST_EV_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    unsafe { nv_rs_rmapi_nonstall_fast_invalidate() };
}

/// Returns the `Events` slot bitmask matched by an active non-stall event, or `None` when
/// disabled by `nonstall_action` or unmapped.
fn active_nonstall_slot_mask(e: &nv_rs_core::rmapi::event::Event) -> Option<u32> {
    if !e.nonstall {
        return None;
    }
    let nidx = e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK;
    if nonstall_action(e.gpu_id, e.client, e.source, nidx) == 0 {
        return None;
    }
    // 580.196.07 `intrServiceNotificationRecords_IMPL` (`0x22d339..0x22d36d`): on Turing+
    // (`bDefaultNonstallNotify == true`), every engine non-stall interrupt also notifies
    // `NV2080_ENGINE_TYPE_HOST` (`NV2080_NOTIFIERS_FIFO_EVENT_MTHD`, `0x23`).
    if nidx == 0x23 {
        Some(!((1u32 << crate::ga10x_events::SLOT_GSP) | (1u32 << crate::ga10x_events::SLOT_DISP)))
    } else {
        crate::ga10x_events::slot_of_notifier(nidx).map(|slot| 1u32 << slot)
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn has_async_waiters(node: &Node) -> bool {
    node.classes.has_semsurf_waiters() || mem_mappers().iter().any(|m| m.used)
}

/// Builds the hardirq non-stall fast-post table (`entries[..entry_count]` for OS-events and
/// `gpus[..gpu_count]` for KCB `fallback_mask`s) without disabling hardirq OS-event posting
/// when async SEMSURF/MemMapper waiters are active.
#[cfg(not(nv_rs_edu_guest))]
fn build_fast_nonstall_table(
    node: &Node,
    entries: &mut [FastNonstallEntry; FAST_NONSTALL_MAX],
    gpus: &mut [FastNonstallGpu; FAST_NONSTALL_MAX_GPUS],
) -> (usize, usize, bool, bool) {
    let has_async = has_async_waiters(node);
    let mut entry_count = 0usize;
    let mut gpu_count = 0usize;
    let mut overflow = false;

    for e in node.classes.events.events.iter().flatten() {
        let Some(slot_mask) = active_nonstall_slot_mask(e) else {
            continue;
        };
        if e.callback_fn != 0 {
            let gpu_idx = if let Some(pos) = gpus[..gpu_count]
                .iter()
                .position(|g| g.gpu_id == e.gpu_id)
            {
                pos
            } else if gpu_count < FAST_NONSTALL_MAX_GPUS {
                gpus[gpu_count] = FastNonstallGpu {
                    gpu_id: e.gpu_id,
                    fallback_mask: 0,
                };
                let pos = gpu_count;
                gpu_count += 1;
                pos
            } else {
                overflow = true;
                break;
            };
            gpus[gpu_idx].fallback_mask |= slot_mask;
        } else if let Some(os) = node
            .classes
            .events
            .os
            .iter()
            .flatten()
            .find(|o| o.serial == e.record)
        {
            if let Some(existing) = entries[..entry_count]
                .iter_mut()
                .find(|ent| ent.gpu_id == e.gpu_id && ent.owner == os.file)
            {
                existing.slot_mask |= slot_mask;
            } else if entry_count < FAST_NONSTALL_MAX {
                entries[entry_count] = FastNonstallEntry {
                    gpu_id: e.gpu_id,
                    slot_mask,
                    owner: os.file,
                };
                entry_count += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    (entry_count, gpu_count, has_async, overflow)
}

/// Rebuilds the C hardirq nonstall fast-post table whenever events, `NONSTALL_ACTIONS`,
/// or active async SEMSURF/MemMapper waiters change. Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn sync_fast_nonstall_table(node: &Node) {
    use core::sync::atomic::Ordering;

    let ev_gen = node.classes.events.generation;
    let act_gen = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
    let has_async = u32::from(has_async_waiters(node));
    if LAST_FAST_EV_GEN.load(Ordering::Relaxed) == ev_gen
        && LAST_FAST_ACT_GEN.load(Ordering::Relaxed) == act_gen
        && LAST_FAST_ASYNC.load(Ordering::Relaxed) == has_async
    {
        return;
    }
    LAST_FAST_EV_GEN.store(ev_gen, Ordering::Relaxed);
    LAST_FAST_ACT_GEN.store(act_gen, Ordering::Relaxed);
    LAST_FAST_ASYNC.store(has_async, Ordering::Relaxed);

    let entries = unsafe { &mut *core::ptr::addr_of_mut!(FAST_NONSTALL_ENTRIES) };
    let gpus = unsafe { &mut *core::ptr::addr_of_mut!(FAST_NONSTALL_GPUS) };
    let (entry_count, gpu_count, has_async_bool, overflow) =
        build_fast_nonstall_table(node, entries, gpus);

    unsafe {
        nv_rs_rmapi_nonstall_fast_sync(
            entries.as_ptr(),
            entry_count as u32,
            gpus.as_ptr(),
            gpu_count as u32,
            has_async_bool,
            overflow,
        );
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn take_unposted_nonstall_os_mask(gpu: u32, engine_nonstall_mask: u32) -> u32 {
    if engine_nonstall_mask == 0 {
        return 0;
    }
    unsafe { nv_rs_rmapi_nonstall_fast_take_unposted(gpu, engine_nonstall_mask) }
}

#[cfg(nv_rs_edu_guest)]
#[inline]
fn take_unposted_nonstall_os_mask(_gpu: u32, engine_nonstall_mask: u32) -> u32 {
    engine_nonstall_mask
}

const DEFERRED_KCB_CAP: usize = 256;

#[derive(Clone, Copy)]
struct DeferredKernelCb {
    used: bool,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
}

const EMPTY_DEFERRED_KCB: DeferredKernelCb = DeferredKernelCb {
    used: false,
    gpu: 0,
    cb: crate::ga10x_events::PendingKernelCb {
        client: 0,
        class: 0,
        h_event: 0,
        data: 0,
        status: 0,
        callback_fn: 0,
        callback_arg: 0,
        ev_data: [0, 0],
        ev_data_words: 0,
    },
};

static mut DEFERRED_KCBS: [DeferredKernelCb; DEFERRED_KCB_CAP] =
    [EMPTY_DEFERRED_KCB; DEFERRED_KCB_CAP];

/// True if any deferred kernel callbacks are waiting for `gpu`.
pub(crate) fn has_deferred_kcbs(gpu: u32) -> bool {
    let buf = unsafe { &*core::ptr::addr_of!(DEFERRED_KCBS) };
    buf.iter().any(|s| s.used && s.gpu == gpu)
}

/// Drops deferred kernel callbacks for `(client, h_event)` (or all for `client` if `h_event == 0`).
fn purge_deferred_kcbs(client: u32, h_event: u32) {
    purge_deferred_kcbs_scoped(client, h_event, None);
}

/// Same, optionally restricted to the GPUs the session was authorized on. `None` keeps the whole
/// table in scope, which is right for a live owner; a retry under a stale owner must pass the
/// authorized set, because by then the handle may name another session on another GPU.
fn purge_deferred_kcbs_scoped(client: u32, h_event: u32, authorized: Option<&[u32]>) {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
    for slot in buf.iter_mut() {
        if !slot.used || slot.cb.client != client {
            continue;
        }
        if h_event != 0 && slot.cb.h_event != h_event {
            continue;
        }
        if let Some(authorized) = authorized {
            if !authorized.contains(&slot.gpu) {
                continue;
            }
        }
        slot.used = false;
    }
}

/// Drops all deferred kernel callbacks for `gpu` on GPU teardown.
fn purge_deferred_kcbs_gpu(gpu: u32) {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
    for slot in buf.iter_mut() {
        if slot.used && slot.gpu == gpu {
            slot.used = false;
        }
    }
}

/// Attempts to flush deferred kernel callbacks for `gpu` into `g.ev.kcb_ring`.
/// Returns `true` if all deferred callbacks for `gpu` were queued, or `false` if the ring filled.
fn flush_deferred_kcbs(g: &crate::ga10x::Ga10xGpu, gpu: u32) -> bool {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
    for slot in buf.iter_mut() {
        if slot.used && slot.gpu == gpu {
            if g.ev.queue_kernel_cb(slot.cb) {
                slot.used = false;
            } else {
                return false;
            }
        }
    }
    true
}

fn defer_kcb(gpu: u32, cb: crate::ga10x_events::PendingKernelCb) -> bool {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_KCBS) };
    // Coalesce an identical pending entry so repeated interrupts do not exhaust `DEFERRED_KCBS`.
    for slot in buf.iter() {
        if slot.used
            && slot.gpu == gpu
            && slot.cb.client == cb.client
            && slot.cb.class == cb.class
            && slot.cb.h_event == cb.h_event
            && slot.cb.data == cb.data
            && slot.cb.status == cb.status
            && slot.cb.callback_fn == cb.callback_fn
            && slot.cb.callback_arg == cb.callback_arg
            && slot.cb.ev_data == cb.ev_data
            && slot.cb.ev_data_words == cb.ev_data_words
        {
            return true;
        }
    }
    if let Some(slot) = buf.iter_mut().find(|s| !s.used) {
        *slot = DeferredKernelCb {
            used: true,
            gpu,
            cb,
        };
        true
    } else {
        false
    }
}

/// Queues `cb` into `g.ev.kcb_ring`, falling back to `DEFERRED_KCBS` when the ring is full.
/// Sets `*kcb_ring_full = true` whenever deferral was needed; returns `false` only if
/// `DEFERRED_KCBS` is also full so the caller can preserve/re-queue the triggering event source.
fn queue_or_defer_kcb(
    g: &crate::ga10x::Ga10xGpu,
    gpu: u32,
    cb: crate::ga10x_events::PendingKernelCb,
    kcb_ring_full: &mut bool,
) -> bool {
    if !*kcb_ring_full && g.ev.queue_kernel_cb(cb) {
        return true;
    }
    *kcb_ring_full = true;
    defer_kcb(gpu, cb)
}

/// Verifies that `[offset .. offset + span)` of a `Backing::System` allocation is DMA-contiguous
/// on `gpu_id`, returning the starting DMA address or `Err(ST_INVALID_ARGUMENT)` if non-contiguous.
#[inline(never)]
fn sysmem_contiguous_dma(
    gpu_id: u32,
    pages: u64,
    contiguous: bool,
    offset: u64,
    span: u64,
) -> Result<u64, u32> {
    if span == 0 {
        return Err(ST_INVALID_ARGUMENT);
    }
    let start_pg = offset >> 12;
    let end_pg = offset.checked_add(span - 1).ok_or(ST_INVALID_ARGUMENT)? >> 12;
    let mut first_dma = 0u64;
    if unsafe { nv_rs_rmapi_os_page_dma(gpu_id, pages, start_pg, &mut first_dma) } != 0
        || first_dma == 0
    {
        return Err(ST_INVALID_STATE);
    }
    if end_pg > start_pg && !contiguous {
        let mut prev = first_dma;
        for pg in (start_pg + 1)..=end_pg {
            let mut dma = 0u64;
            if unsafe { nv_rs_rmapi_os_page_dma(gpu_id, pages, pg, &mut dma) } != 0
                || dma != prev.saturating_add(0x1000)
            {
                return Err(ST_INVALID_ARGUMENT);
            }
            prev = dma;
        }
    }
    first_dma
        .checked_add(offset & 0xfff)
        .ok_or(ST_INVALID_ARGUMENT)
}

#[inline(never)]
fn set_disp_channel_pushbuf(
    g: &mut Ga10xGpu,
    node: &Node,
    gpu_id: u32,
    client: u32,
    class: u32,
    params: &[u8],
) -> u32 {
    let mut pb = [0u8; 56];
    let ch_inst = if params.len() >= 4 { rd(params, 0) } else { 0 };
    wr(&mut pb, 0x1c, class);
    wr(&mut pb, 0x20, ch_inst);
    if is_disp_dma_channel_class(class) && params.len() >= 8 {
        let h_ctxdma = rd(params, 4);
        let pb_size = if params.len() >= 0x20 {
            rd(params, 0x1c)
        } else {
            0
        };
        let subdev_id = if params.len() >= 0x24 {
            rd(params, 0x20)
        } else {
            0
        };
        wr(&mut pb, 0x2c, pb_size);
        wr(&mut pb, 0x30, subdev_id);
        let ctx_entry = node.classes.find(client, h_ctxdma);
        let h_mem = ctx_entry.map_or(0, |e| e.instance);
        let ctx_offset = ctx_entry.map_or(0, |e| e.ctxdma_offset);
        let ctx_limit = ctx_entry.map_or(0, |e| e.ctxdma_limit);
        let pb_desc: Option<(u32, u64, u64, u32)> =
            if let Some(mem) = node.classes.memory.find(client, h_mem) {
                match mem.backing {
                    nv_rs_core::rmapi::memory::Backing::System {
                        pages, contiguous, ..
                    } => {
                        if mem.size == 0 || ctx_offset >= mem.size {
                            return ST_INVALID_ARGUMENT;
                        }
                        let remaining = mem.size - ctx_offset;
                        let max_lim = remaining - 1;
                        if ctx_limit > max_lim {
                            return ST_INVALID_ARGUMENT;
                        }
                        let lim = if ctx_limit != 0 { ctx_limit } else { max_lim };
                        let phys = match sysmem_contiguous_dma(
                            gpu_id,
                            pages,
                            contiguous,
                            ctx_offset,
                            lim.saturating_add(1),
                        ) {
                            Ok(p) => p,
                            Err(st) => return st,
                        };
                        // Host sysmem pages in `rmapi_node.c` are mapped WB (`PAGE_KERNEL`), so the
                        // Display FE MUST use snooped coherent PCIe reads (`snoop=1`, `aperture=3`).
                        Some((1u32, phys, lim, 1u32))
                    }
                    nv_rs_core::rmapi::memory::Backing::Video {
                        offset,
                        bytes,
                        scatter_id,
                        ..
                    } => {
                        if scatter_id != 0 || bytes == 0 || ctx_offset >= bytes {
                            return ST_INVALID_ARGUMENT;
                        }
                        let remaining = bytes - ctx_offset;
                        let max_lim = remaining - 1;
                        if ctx_limit > max_lim {
                            return ST_INVALID_ARGUMENT;
                        }
                        let lim = if ctx_limit != 0 { ctx_limit } else { max_lim };
                        let Some(phys) = offset.checked_add(ctx_offset) else {
                            return ST_INVALID_ARGUMENT;
                        };
                        Some((2u32, phys, lim, 0u32))
                    }
                    _ => return ST_INVALID_STATE,
                }
            } else if let Some(res) = lookup_modeset_ctxdma(gpu_id, client, h_ctxdma) {
                let (is_vidmem, phys_addr, limit, _pte_kind, _flags) = match res {
                    Ok(v) => v,
                    Err(st) => return st,
                };
                if is_vidmem {
                    Some((2u32, phys_addr, limit, 0u32))
                } else {
                    Some((1u32, phys_addr, limit, 1u32))
                }
            } else {
                None
            };
        if let Some((addr_space, phys_addr, limit, snoop)) = pb_desc {
            let aperture = if addr_space == 1 && snoop != 0 {
                3u32
            } else if addr_space == 1 {
                2u32
            } else {
                1u32
            };
            wr(&mut pb, 0x00, addr_space);
            let _ = fw::wr64(&mut pb, 0x08, phys_addr);
            let _ = fw::wr64(&mut pb, 0x10, limit);
            wr(&mut pb, 0x18, snoop);
            pb[0x24] = 1; // valid = true
            wr(&mut pb, 0x28, aperture);
            trace(
                b"disp pb detail (pa_lo, pa_hi, ctxdma, mem)\0",
                phys_addr as u32,
                (phys_addr >> 32) as u32,
                h_ctxdma,
                h_mem,
            );
        }
    }
    match g.internal_control(0x2080_0a58, &mut pb) {
        Ok(()) => 0,
        Err(_) => 0xffff,
    }
}

/// Resolves a display channel handle (`h_channel`) into the v03_00 hardware channel number
/// (`kdispGetChannelNum_v03_00`, `0x1a2810`): Core = `0`, Window `w` = `1 + w`,
/// WindowImm `w` = `0x21 + w`, CursorImm `h` = `0x49 + h`, NvDisplay / DispAny = `0x7f`.
fn disp_channel_num(node: &Node, client: u32, h_channel: u32) -> Option<u32> {
    if h_channel == 0 {
        return Some(0x7f);
    }
    let cls = find(client, h_channel)?.class;
    let inst = node
        .classes
        .find(client, h_channel)
        .map_or(0, |e| e.instance);
    if matches!(
        cls,
        0xc370 | 0xc570 | 0xc670 | 0xc770 | 0xc970 | 0xca70 | 0xcb70
    ) {
        return Some(0x7f);
    }
    use nv_rs_core::gpu::display::display_channels::{nvdisp_v0300_channel_num, DispChannelClass};
    let dc = DispChannelClass::from_rm_class(cls).ok()?;
    nvdisp_v0300_channel_num(dc, inst, 0xff, 0xffff_ffff).ok()
}

/// Computes the 10-bit Display Instance Memory hash table index matching 580.178.04
/// `instmemHashFunc_v03_00` (`0x1a9f80`).
#[inline]
fn disp_instmem_hash(client: u32, h_ctxdma: u32, chn_num: u32) -> u32 {
    let d = ((client << 2) & 0x3fc) | (h_ctxdma >> 30);
    let c = ((chn_num << 6) & 0x3c0) | ((client >> 8) & 0x3f);
    let r8_hi = (chn_num >> 4) & 7;
    let x = ((h_ctxdma >> 20) ^ (h_ctxdma >> 10) ^ h_ctxdma) & 0x3ff;
    (c ^ d ^ r8_hi ^ x) & 0x3ff
}

/// Binds an `NV01_CONTEXT_DMA` (`h_ctxdma`) to a display channel (`h_channel`) in the 64 KiB
/// VRAM display instance memory (`disp_instmem_pa`, registered via `0x2080_0a49`), matching
/// 580.178.04 `instmemBindContextDma_IMPL` / `instmemCommitContextDma_v03_00` (`0x1aa030`).
#[inline(never)]
fn disp_instmem_bind(
    g: &mut Ga10xGpu,
    node: &Node,
    gpu_id: u32,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return ST_NOT_SUPPORTED;
    }
    let Some(chn_num) = disp_channel_num(node, client, h_channel) else {
        trace(
            b"disp bind: unknown channel (client, ctxdma, chan)\0",
            client,
            h_ctxdma,
            h_channel,
            0,
        );
        return ST_INVALID_ARGUMENT;
    };
    // Already bound to this channel -> idempotent OK.
    if g.disp_binds
        .iter()
        .any(|b| b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num)
    {
        return 0;
    }
    let Some(entry) = node.classes.find(client, h_ctxdma) else {
        return ST_INVALID_ARGUMENT;
    };
    let h_mem = entry.instance;
    let ctxdma_flags = entry.ctxdma_flags;
    let ctxdma_offset = entry.ctxdma_offset;
    let ctxdma_limit = entry.ctxdma_limit;
    let Some(mem) = node.classes.memory.find(client, h_mem) else {
        return ST_INVALID_ARGUMENT;
    };
    // Only memory of this GPU and a display channel of this GPU: another GPU's video
    // offset would point this display engine at this GPU's VRAM at that offset.
    let chan_gpu_ok = h_channel == 0 || find(client, h_channel).is_some_and(|c| c.gpu == gpu_id);
    if !nv_rs_core::rmapi::memory::usable_on_gpu(&mem, gpu_id) || !chan_gpu_ok {
        return ST_INVALID_ARGUMENT;
    }
    // Match 580.196.07 `instmemCommitContextDma_v03_00` (0x1aa1c5..0x1aa3c7):
    // - (flags >> 16) & 3: 1 = force BLOCK_LINEAR, 2 = force PITCH, 0 = auto from PTE kind, 3 = INVALID_STATE.
    // - (flags & 3) == 1: READ_ONLY (clears w0 bit 2).
    let kind_mode = (ctxdma_flags >> 16) & 3;
    if kind_mode == 3 {
        return ST_INVALID_STATE;
    }
    let read_only = (ctxdma_flags & 3) == 1;
    let (phys_addr, limit, target, block_linear) = match mem.backing {
        nv_rs_core::rmapi::memory::Backing::Video {
            offset,
            bytes,
            pte_kind,
            scatter_id,
            ..
        } => {
            if scatter_id != 0 {
                // NV_DISP ISO ContextDma hardware descriptors accept only a single contiguous
                // [base, end] physical range; refuse scattered VRAM so NVKMS/compositor stays
                // on GPU-MMU compositing instead of scanning out discontiguous memory.
                trace(
                    b"disp bind: non-contiguous vidmem refused (client, ctxdma, mem, scatter)\0",
                    client,
                    h_ctxdma,
                    h_mem,
                    scatter_id,
                );
                return ST_INVALID_ARGUMENT;
            }
            if ctxdma_offset >= bytes {
                return ST_INVALID_ARGUMENT;
            }
            let phys = offset.saturating_add(ctxdma_offset);
            if (phys & 0xfff) != 0 {
                // Match `dispchnBindCtx_IMPL` (0x1a5c1d..0x1a5cb2): ISO ctx dmas must be 4K aligned.
                return 0x37; // NV_ERR_INVALID_OBJECT_BUFFER
            }
            let avail = bytes - ctxdma_offset;
            let lim = if ctxdma_limit != 0 {
                ctxdma_limit.min(avail.saturating_sub(1))
            } else {
                avail.saturating_sub(1)
            };
            let bl = match kind_mode {
                1 => true,
                2 => false,
                _ => pte_kind != 0,
            };
            (phys, lim, 0x1u32, bl)
        }
        nv_rs_core::rmapi::memory::Backing::System {
            pages, contiguous, ..
        } => {
            if mem.size == 0 || ctxdma_offset >= mem.size {
                return ST_INVALID_ARGUMENT;
            }
            let avail = mem.size - ctxdma_offset;
            let max_lim = avail - 1;
            let lim = if ctxdma_limit != 0 {
                ctxdma_limit.min(max_lim)
            } else {
                max_lim
            };
            let phys = match sysmem_contiguous_dma(
                gpu_id,
                pages,
                contiguous,
                ctxdma_offset,
                lim.saturating_add(1),
            ) {
                Ok(p) => p,
                Err(st) => return st,
            };
            if (phys & 0xfff) != 0 {
                return 0x37;
            }
            let bl = kind_mode == 1;
            // Host sysmem pages are WB (`PAGE_KERNEL`), so always program `SYS_COH` (`0x3`).
            (phys, lim, 0x3u32, bl)
        }
        _ => return ST_INVALID_ARGUMENT,
    };
    disp_instmem_bind_raw(
        g,
        client,
        h_ctxdma,
        h_channel,
        chn_num,
        phys_addr,
        limit,
        target,
        block_linear,
        read_only,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn disp_instmem_bind_raw(
    g: &mut Ga10xGpu,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
    chn_num: u32,
    phys_addr: u64,
    limit: u64,
    target: u32,
    block_linear: bool,
    read_only: bool,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return ST_NOT_SUPPORTED;
    }
    let hi = usize::from(g.disp_binds_hi);
    if g.disp_binds[..hi]
        .iter()
        .any(|b| b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num)
    {
        return 0;
    }
    // Reuse existing descriptor slot if this ctxdma is already committed for another channel.
    let existing_idx = g.disp_binds[..hi]
        .iter()
        .find(|b| b.used && b.client == client && b.ctxdma == h_ctxdma)
        .map(|b| b.inst_32b_idx);
    let inst_32b_idx = if let Some(idx) = existing_idx {
        idx
    } else {
        let mut cand = g.disp_next_inst_idx.max(0x100);
        let mut found = None;
        for _ in 0..0x700u16 {
            if cand >= 0x800 {
                cand = 0x100;
            }
            let c = usize::from(cand);
            if (g.disp_inst_used[c >> 6] & (1u64 << (c & 63))) == 0 {
                found = Some(cand);
                break;
            }
            cand = cand.wrapping_add(1);
        }
        let Some(idx) = found else {
            return ST_NO_MEMORY;
        };
        g.disp_next_inst_idx = if idx + 1 >= 0x800 { 0x100 } else { idx + 1 };
        // Commit 5-dword descriptor at disp_instmem_pa + (idx << 5) (`instmemCommitContextDma_v03_00`).
        let desc_pa = g.disp_instmem_pa + (u64::from(idx) << 5);
        let end = phys_addr.saturating_add(limit);
        let w0 =
            target | if !read_only { 0x4 } else { 0 } | if block_linear { 0x10_0000 } else { 0 };
        let w1 = (phys_addr >> 8) as u32;
        let w2 = (phys_addr >> 40) as u32;
        let w3 = (end >> 8) as u32;
        let w4 = (end >> 40) as u32;
        g.mem.wr32_words(desc_pa, &[w0, w1, w2, w3, w4]);
        idx
    };
    // Find a free tracking slot in g.disp_binds.
    let Some(bind_slot) = g.disp_binds.iter().position(|b| !b.used) else {
        return ST_NO_MEMORY;
    };
    // O(1) linear probe of the 1024-entry hash table via `disp_hash_used` bitmask.
    let base_hash = disp_instmem_hash(client, h_ctxdma, chn_num);
    let mut hash_slot = None;
    for probe in 0..1024u32 {
        let s = ((base_hash + probe) & 0x3ff) as usize;
        if (g.disp_hash_used[s >> 6] & (1u64 << (s & 63))) == 0 {
            hash_slot = Some(s as u32);
            break;
        }
    }
    let Some(slot) = hash_slot else {
        return ST_NO_MEMORY;
    };
    let word1 =
        (client & 0x3fff) | ((u32::from(inst_32b_idx) << 14) & 0x01ff_c000) | (chn_num << 25);
    let ht_pa = g.disp_instmem_pa + u64::from(slot) * 8;
    g.mem.wr32_words(ht_pa, &[h_ctxdma, word1]);
    let _ = g.mem.fb_flush();
    let iu = usize::from(inst_32b_idx);
    g.disp_inst_used[iu >> 6] |= 1u64 << (iu & 63);
    let hs = slot as usize;
    g.disp_hash_used[hs >> 6] |= 1u64 << (hs & 63);
    g.disp_binds[bind_slot] = crate::ga10x::DispInstBind {
        used: true,
        client,
        ctxdma: h_ctxdma,
        chn_num,
        hash_slot: slot as u16,
        inst_32b_idx,
    };
    if bind_slot + 1 > usize::from(g.disp_binds_hi) {
        g.disp_binds_hi = (bind_slot + 1) as u16;
    }
    trace(
        b"disp instmem bind (ctxdma, chan, chn_num, slot)\0",
        h_ctxdma,
        h_channel,
        chn_num,
        slot,
    );
    0
}

fn clear_disp_bind_slot(g: &mut Ga10xGpu, i: usize) {
    let b = g.disp_binds[i];
    if !b.used {
        return;
    }
    let ht_pa = g.disp_instmem_pa + u64::from(b.hash_slot) * 8;
    g.mem.wr32_words(ht_pa, &[0, 0]);
    let hs = usize::from(b.hash_slot);
    g.disp_hash_used[hs >> 6] &= !(1u64 << (hs & 63));
    g.disp_binds[i].used = false;
    let mut hi = usize::from(g.disp_binds_hi);
    while hi > 0 && !g.disp_binds[hi - 1].used {
        hi -= 1;
    }
    g.disp_binds_hi = hi as u16;
    if !g.disp_binds[..hi]
        .iter()
        .any(|o| o.used && o.inst_32b_idx == b.inst_32b_idx)
    {
        let iu = usize::from(b.inst_32b_idx);
        g.disp_inst_used[iu >> 6] &= !(1u64 << (iu & 63));
    }
}

/// Unbinds `h_ctxdma` from `h_channel` in `disp_instmem_pa` (`0x0002_0103`).
#[inline(never)]
fn disp_instmem_unbind(
    g: &mut Ga10xGpu,
    node: &Node,
    client: u32,
    h_ctxdma: u32,
    h_channel: u32,
) -> u32 {
    if g.disp_instmem_pa == 0 {
        return 0;
    }
    let Some(chn_num) = disp_channel_num(node, client, h_channel) else {
        return ST_INVALID_ARGUMENT;
    };
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client && b.ctxdma == h_ctxdma && b.chn_num == chn_num {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.mem.fb_flush();
    }
    0
}

/// Unbinds all hash entries for `(client, h_ctxdma)` on `0x0002` free.
#[inline(never)]
fn disp_instmem_unbind_all(g: &mut Ga10xGpu, client: u32, h_ctxdma: u32) {
    if g.disp_instmem_pa == 0 {
        return;
    }
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client && b.ctxdma == h_ctxdma {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.mem.fb_flush();
    }
}

/// Unbinds all hash entries for `client` on client teardown.
#[inline(never)]
fn disp_instmem_unbind_client(g: &mut Ga10xGpu, client: u32) {
    if g.disp_instmem_pa == 0 {
        return;
    }
    let mut cleared = false;
    let hi = usize::from(g.disp_binds_hi);
    for i in 0..hi {
        let b = g.disp_binds[i];
        if b.used && b.client == client {
            clear_disp_bind_slot(g, i);
            cleared = true;
        }
    }
    if cleared {
        let _ = g.mem.fb_flush();
    }
}

/// Updates an existing `NV01_CONTEXT_DMA` descriptor in `disp_instmem_pa` (`0x0002_0101`).
#[inline(never)]
fn disp_instmem_update(g: &mut Ga10xGpu, client: u32, h_ctxdma: u32, params: &[u8]) -> u32 {
    if g.disp_instmem_pa == 0 {
        return 0;
    }
    let embedded_h = rd(params, 0x14);
    if embedded_h != 0 && embedded_h != h_ctxdma {
        return ST_INVALID_ARGUMENT;
    }
    let hi = usize::from(g.disp_binds_hi);
    let Some(idx) = g.disp_binds[..hi]
        .iter()
        .find(|b| b.used && b.client == client && b.ctxdma == h_ctxdma)
        .map(|b| b.inst_32b_idx)
    else {
        return 0;
    };
    let flags = rd(params, 0x20);
    let desc_pa = g.disp_instmem_pa + (u64::from(idx) << 5);
    let old_base =
        (u64::from(g.mem.rd32(desc_pa + 4)) << 8) | (u64::from(g.mem.rd32(desc_pa + 8)) << 40);
    let old_end =
        (u64::from(g.mem.rd32(desc_pa + 12)) << 8) | (u64::from(g.mem.rd32(desc_pa + 16)) << 40);
    let mut base = old_base;
    let mut end = old_end;
    if flags & 1 != 0 {
        base = u64::from(rd(params, 0)) | (u64::from(rd(params, 4)) << 32);
        if flags & 2 == 0 {
            let rel_lim = old_end.saturating_sub(old_base);
            end = base.saturating_add(rel_lim);
        }
    }
    if flags & 2 != 0 {
        let lim = u64::from(rd(params, 8)) | (u64::from(rd(params, 12)) << 32);
        end = base.saturating_add(lim);
    }
    g.mem.wr32_words(
        desc_pa + 4,
        &[
            (base >> 8) as u32,
            (base >> 40) as u32,
            (end >> 8) as u32,
            (end >> 40) as u32,
        ],
    );
    let _ = g.mem.fb_flush();
    0
}

fn subdevice_of(client: u32, gpu: u32) -> Option<u32> {
    live_mirrors().find(|m| m.client == client && m.class == 0x2080 && m.gpu == gpu).map(|m| m.object)
}

pub(crate) fn subdevice_of_for_gpu(client: u32, gpu: u32) -> Option<u32> {
    subdevice_of(client, gpu)
}

#[inline(never)]
pub(crate) fn cancel_kernel_event(gpu: u32, client: u32, handle: u32) {
    purge_deferred_kcbs(client, handle);
    if let Some(g) = ga10x::get(gpu) {
        g.ev.cancel_kernel_cb(client, handle);
    } else {
        ga10x::each_active(|g| {
            g.ev.cancel_kernel_cb(client, handle);
        });
    }
}
#[inline(never)]
/// Forgets every root mirror of `client` under `owner` without touching the firmware.
fn forget_client(client: u32, owner: u64) {
    let hi = mirror_hi();
    for i in 0..hi {
        let e = table()[i];
        if e.used && e.client == client && e.owner == owner && e.retired.is_none() {
            clear_mirror_slot(i);
        }
    }
}

/// The GPUs whose root mirror authorizes work on `client` for `owner`.
///
/// Handles are per-file names, not identities: two processes can own a root with the same value,
/// and a client freed by numeric handle travels to every GPU session that mirrors it.  Only the
/// caller's own mirror authorizes the free, so the mirror is filtered by owner here rather than
/// trusted by the handle alone.  The scope must be read while the mirrors still exist: the close
/// failure path forgets them, and after that no owner-scoped cleanup can name this client again.
fn authorized_gpus(client: u32, owner: u64) -> ([u32; 8], usize) {
    let mut a = [0u32; 8];
    let mut n = 0;
    for m in table().iter() {
        if m.used
            && m.class == CLASS_ROOT
            && m.retired.is_none()
            && m.client == client
            && m.owner == owner
            && n < 8
        {
            a[n] = m.gpu;
            n += 1;
        }
    }
    (a, n)
}

pub(crate) struct TimedOutGpus {
    gpus: [u32; ga10x::MAX_GPUS],
    len: usize,
}

impl TimedOutGpus {
    fn new() -> Self {
        Self {
            gpus: [0u32; ga10x::MAX_GPUS],
            len: 0,
        }
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.gpus[..self.len]
    }

    fn contains(&self, gpu: u32) -> bool {
        self.gpus[..self.len].contains(&gpu)
    }

    fn insert(&mut self, gpu: u32) {
        if !self.contains(gpu) && self.len < self.gpus.len() {
            self.gpus[self.len] = gpu;
            self.len += 1;
        }
    }
}

fn is_root_free_timeout(r: Result<u32, i32>) -> bool {
    matches!(r, Err(crate::ga10x_gsp::ETIMEDOUT) | Ok(ST_TIMEOUT))
}

fn record_timeout_gpu(timed_out: &mut Option<&mut TimedOutGpus>, gpu: u32, r: Result<u32, i32>) {
    if !is_root_free_timeout(r) {
        return;
    }
    clear_deferred_rusd_confirmed_recovery(gpu);
    if let Some(to) = timed_out.as_deref_mut() {
        to.insert(gpu);
    }
}

#[inline(never)]
fn free_client(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    owner: u64,
) -> u32 {
    free_client_inner(gpu_nice, client, owner, None).0
}

#[inline(never)]
fn free_client_inner(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    owner: u64,
    mut timed_out: Option<&mut TimedOutGpus>,
) -> (u32, bool) {
    let (authorized, nauth) = authorized_gpus(client, owner);
    let authorized = &authorized[..nauth];
    // Every host-side cleanup below runs on the same authorization: after a handle is reused by a
    // session on another GPU, an unscoped purge would wipe that session's records and still leave
    // its firmware root bound.
    purge_deferred_kcbs_scoped(client, 0, Some(authorized));
    for &gpu in authorized {
        if let Some(g) = ga10x::get(gpu) {
            g.ev.cancel_kernel_cb(client, 0);
        }
    }
    drop_mem_mapper_client(client, owner);
    clear_nonstall_actions_client(client, authorized);
    #[cfg(test)]
    run_test_close_hook(client, true);
    let mut status = 0u32;
    let mut attempted_rpc = false;
    // A mixed result must not keep the scheduler records of the GPUs that did confirm the free: their
    // root mirror is already dropped, so no retry will ever come back for them, and the records would
    // sit there for the life of the driver.
    let mut cleared = [0u32; 8];
    let mut ncleared = 0;
    for &gpu in authorized {
        if let Some(g) = ga10x::get(gpu) {
            g.clear_nvenc_overflow_client(client);
            if g.compute_mode_res_client == client {
                g.compute_mode_res_client = 0;
            }
            if g.zbc_mutated {
                g.rm_ctrl_cache.invalidate_keyed(0x9096_0107);
            }
            disp_instmem_unbind_client(g, client);
            purge_modeset_client(Some(gpu), client);
            if timed_out.as_deref().is_some_and(|to| to.contains(gpu)) {
                let recorded = record_pending_root(gpu, client, owner, true);
                drop_client_keeping_retiring(gpu_nice, g, gpu, client, !recorded);
                if status == 0 {
                    status = ST_TIMEOUT;
                }
                continue;
            }
            attempted_rpc = true;
            let r = g.rm_free(client, 0, client);
            trace(
                b"free client (client, gpu, status)\0",
                client,
                gpu,
                err(r),
                0,
            );
            if pending_root_free_confirmed(r) {
                objs::client_free(g, client);
                // the client's events posted before the free must not wake a later client with the same handle
                g.purge_gsp_posted_events(client, None);
                // GSP-RM confirmed the free: the root mirror is dead state now. Confirmation
                // includes OBJECT_NOT_FOUND and INVALID_CLIENT, because a retried free whose
                // earlier reply was lost finds the client already gone -- the same status the
                // reclaimer and the KMS teardown accept as a release.
                drop_client(gpu, client);
                if ncleared < cleared.len() {
                    cleared[ncleared] = gpu;
                    ncleared += 1;
                }
            } else {
                record_timeout_gpu(&mut timed_out, gpu, r);
                // Move the unconfirmed root FREE out of the live mirror table into `PendingRoot`
                // (so a same-owner reuse reconciles the pending FREE instead of skipping root ALLOC)
                // and retire every remaining live device for independent retry at the GPU's last
                // close. If `PendingRoot` is full, keep the `CLASS_ROOT` mirror retired in place so
                // it stays non-live while remaining reachable for retry, close, and `sync_gpu`.
                let recorded = record_pending_root(gpu, client, owner, true);
                drop_client_keeping_retiring(gpu_nice, g, gpu, client, !recorded);
                if status == 0 {
                    status = err(r);
                }
            }
        } else {
            // No live GSP-RM session for this GPU, so nothing can be freed any more; drop the stale
            // mirror instead of retrying forever, and report that as a failure: "no session" is not
            // the firmware confirming the free.
            if status == 0 {
                status = ST_INVALID_STATE;
            }
            drop_client(gpu, client);
            if ncleared < cleared.len() {
                cleared[ncleared] = gpu;
                ncleared += 1;
            }
        }
    }
    if ncleared > 0 {
        // Scoped like the firmware free above: a handle another session reuses on another GPU keeps
        // its scheduler records, and a GPU whose free was refused keeps them for the retry.
        gpu_nice.remove_client_scoped(client, Some(&cleared[..ncleared]));
    }
    for idx in 0..PENDING_ROOTS_CAP {
        let pr = pending_roots()[idx];
        if !pr.used || pr.orphaned || pr.client != client || pr.owner != owner {
            continue;
        }
        if authorized.contains(&pr.gpu) {
            continue;
        }
        if !pr.from_free && has_retired_trees_of(pr.gpu, client) {
            if timed_out.is_some() {
                pending_roots()[idx].orphaned = true;
            }
            if status == 0 {
                status = ST_BUSY_RETRY;
            }
            continue;
        }
        if let Some(g) = ga10x::get(pr.gpu) {
            if g.vf.owns_client_handle(client) {
                continue;
            }
            if timed_out.as_deref().is_some_and(|to| to.contains(pr.gpu)) {
                if status == 0 {
                    status = ST_TIMEOUT;
                }
                continue;
            }
            attempted_rpc = true;
            let r = g.rm_free(client, 0, client);
            if pending_root_free_confirmed(r) {
                objs::client_free(g, client);
                if pr.from_free {
                    drop_client(pr.gpu, client);
                    notify_retired_backing_release();
                    gpu_nice.remove_client_scoped(client, Some(&[pr.gpu]));
                } else {
                    clear_pending_root(idx);
                }
            } else {
                record_timeout_gpu(&mut timed_out, pr.gpu, r);
                if status == 0 {
                    status = err(r);
                }
            }
        } else {
            if pr.from_free {
                drop_client(pr.gpu, client);
                gpu_nice.remove_client_scoped(client, Some(&[pr.gpu]));
                if status == 0 {
                    status = ST_INVALID_STATE;
                }
            } else {
                clear_pending_root(idx);
            }
        }
    }
    for i in 0..mirror_hi() {
        let rr = table()[i];
        if !rr.used
            || rr.class != CLASS_ROOT
            || rr.retired.is_none()
            || rr.root_orphaned
            || rr.client != client
            || rr.owner != owner
        {
            continue;
        }
        if authorized.contains(&rr.gpu) {
            continue;
        }
        if let Some(g) = ga10x::get(rr.gpu) {
            if g.vf.owns_client_handle(client) {
                continue;
            }
            if timed_out.as_deref().is_some_and(|to| to.contains(rr.gpu)) {
                if status == 0 {
                    status = ST_TIMEOUT;
                }
                continue;
            }
            attempted_rpc = true;
            let r = g.rm_free(client, 0, client);
            if pending_root_free_confirmed(r) {
                objs::client_free(g, client);
                drop_client(rr.gpu, client);
                notify_retired_backing_release();
                gpu_nice.remove_client_scoped(client, Some(&[rr.gpu]));
            } else {
                record_timeout_gpu(&mut timed_out, rr.gpu, r);
                if record_pending_root(rr.gpu, client, owner, true) {
                    clear_mirror_slot(i);
                }
                if status == 0 {
                    status = err(r);
                }
            }
        } else {
            drop_client(rr.gpu, client);
            gpu_nice.remove_client_scoped(client, Some(&[rr.gpu]));
            if status == 0 {
                status = ST_INVALID_STATE;
            }
        }
    }
    (status, attempted_rpc)
}

#[inline(never)]
fn apply_tsg_policy_ga10x(
    g: &mut Ga10xGpu,
    client: u32,
    tsg_handle: u32,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    sched_now: bool,
    preempt_now: bool,
    preempt_wait: bool,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let is_timeout = |r: Result<u32, i32>| matches!(r, Err(crate::ga10x_gsp::ETIMEDOUT) | Ok(0x65));
    let mut sched_outcome = SchedSyncOutcome::Applied;
    if sched_now {
        let mut il = (policy.interleave as u32).to_le_bytes();
        let r_il = g.rm_control_staged(
            client,
            tsg_handle,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut il,
        );
        if r_il != Ok(0) {
            trace(
                b"gpu_nice SET_INTERLEAVE err (tsg, status)\0",
                tsg_handle,
                err(r_il.map_err(|(e, _)| e)),
                0,
                0,
            );
            let (outcome, timed_out) = classify_ga10x_interleave_result(r_il);
            if timed_out {
                return (
                    outcome,
                    if preempt_now {
                        PreemptSyncOutcome::Rejected
                    } else {
                        PreemptSyncOutcome::Applied
                    },
                    true,
                );
            }
            sched_outcome = outcome;
        } else {
            let mut ts = policy.timeslice_us.to_le_bytes();
            let r_ts = g.rm_control(
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
                &mut ts,
            );
            if r_ts != Ok(0) {
                trace(
                    b"gpu_nice SET_TIMESLICE err (tsg, status)\0",
                    tsg_handle,
                    err(r_ts),
                    0,
                    0,
                );
                if is_timeout(r_ts) {
                    return (
                        SchedSyncOutcome::PartialUnknown,
                        if preempt_now {
                            PreemptSyncOutcome::Rejected
                        } else {
                            PreemptSyncOutcome::Applied
                        },
                        true,
                    );
                }
                sched_outcome = SchedSyncOutcome::PartialUnknown;
            }
        }
    }

    let mut preempt_outcome = PreemptSyncOutcome::Applied;
    if preempt_now {
        if sched_outcome != SchedSyncOutcome::Applied {
            preempt_outcome = PreemptSyncOutcome::Rejected;
        } else {
            let mut pr = [0u8; 8];
            if preempt_wait {
                pr[0] = 1; // bWait = NV_TRUE
                pr[1] = 1; // bManualTimeout = NV_TRUE
                wr(&mut pr, 4, 5_000);
            }
            let r_pr = g.rm_control_staged(
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
                &mut pr,
            );
            if r_pr != Ok(0) {
                trace(
                    b"gpu_nice PREEMPT err (tsg, status)\0",
                    tsg_handle,
                    err(r_pr.map_err(|(e, _)| e)),
                    0,
                    0,
                );
                let (po, ambiguous) = classify_ga10x_preempt_result(r_pr);
                if ambiguous {
                    return (sched_outcome, po, true);
                }
                preempt_outcome = po;
            }
        }
    }
    (sched_outcome, preempt_outcome, false)
}

/// Applies a pending `gpu_nice` TSG scheduling update onto an active GA10x+ GSP-RM session.
/// Caller holds `nv_rs_rmapi_lock`. Returns `(sched_outcome, preempt_outcome, channels_ok, timed_out)`.
#[inline(never)]
pub(crate) fn apply_gpu_nice_sync(
    action: &nv_rs_core::gpu_nice::TsgSyncAction,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let Some(g) = ga10x::get(action.gpu_id) else {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    };
    if find(action.client, action.handle).is_none() {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    }
    let (sched_outcome, preempt_outcome, timed_out) = if action.sched_now || action.preempt_now {
        apply_tsg_policy_ga10x(
            g,
            action.client,
            action.handle,
            &action.policy,
            action.sched_now,
            action.preempt_now,
            action.preempt_wait,
        )
    } else {
        (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            false,
        )
    };
    (sched_outcome, preempt_outcome, true, timed_out)
}

#[cfg(test)]
static TEST_CLOSE_HOOK: std::sync::Mutex<Option<fn(u32, bool)>> = std::sync::Mutex::new(None);

#[cfg(test)]
fn run_test_close_hook(client: u32, after_action_clear: bool) {
    let hook = *TEST_CLOSE_HOOK.lock().unwrap();
    if let Some(f) = hook {
        f(client, after_action_clear);
    }
}

#[cfg(test)]
pub(crate) fn test_set_close_hook(hook: Option<fn(u32, bool)>) {
    *TEST_CLOSE_HOOK.lock().unwrap() = hook;
}

#[cfg(test)]
pub(crate) fn test_seed_client_root_and_action(
    gpu: u32,
    client: u32,
    owner: u64,
    source: u32,
    ev_idx: u32,
    action: u32,
) {
    assert!(add(Mirror {
        used: true,
        gpu,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
        engine_id: 0,
        descendant_alloc_key: 0,
        cuda_limit_refcnt: 0,
        cuda_limit_desynced: false,
        retired: None,
        root_orphaned: false,
        root_deferred_retries: 0,
        next: 0,
        instance_id: 0,
    }));
    set_nonstall_action(client, gpu, source, ev_idx, action);
}

#[cfg(test)]
pub(crate) fn test_has_nonstall_action(client: u32, source: u32, ev_idx: u32) -> bool {
    let table = unsafe { &*core::ptr::addr_of!(NONSTALL_ACTIONS) };
    table
        .iter()
        .any(|e| e.used && e.client == client && e.source == source && e.ev_idx == ev_idx)
}

#[cfg(test)]
pub(crate) fn test_clear_fast_nonstall_state() {
    let actions = unsafe { &mut *core::ptr::addr_of_mut!(NONSTALL_ACTIONS) };
    for e in actions.iter_mut() {
        *e = EMPTY_NONSTALL_ACTION;
    }
    LAST_FAST_EV_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    LAST_FAST_ACT_GEN.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    LAST_FAST_ASYNC.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_retire_device(gpu: u32, client: u32, device: u32) {
    assert!(add(Mirror { gpu, client, parent: client, object: device, class: 0x80, ..EMPTY }));
    table()[slot_of(client, device, None).unwrap()].retired = Some(RetiredTree::next(gpu));
}

#[cfg(test)]
pub(crate) fn test_holds_retired(client: u32, object: u32) -> bool {
    retired_devices_holding(client, object).next().is_some()
}

#[cfg(test)]
pub(crate) fn test_record_pending_root(gpu: u32, client: u32, owner: u64, from_free: bool) -> bool {
    record_pending_root(gpu, client, owner, from_free)
}

#[cfg(test)]
pub(crate) fn test_clear_pending_roots_for_gpu(gpu: u32) {
    for idx in 0..PENDING_ROOTS_CAP {
        if pending_roots()[idx].used && pending_roots()[idx].gpu == gpu {
            clear_pending_root(idx);
        }
    }
}

#[cfg(test)]
pub(crate) fn test_seed_retired_root(gpu: u32, client: u32, owner: u64) -> bool {
    add(Mirror {
        gpu,
        owner,
        client,
        object: client,
        class: CLASS_ROOT,
        retired: Some(RetiredTree::next(gpu)),
        ..EMPTY
    })
}

#[cfg(test)]
pub(crate) fn test_clear_client_mirrors(client: u32) {
    tests::clear_client_mirrors(client);
}

/// Bounded per-GPU deferred retry budget for orphaned pending/retired roots left behind when
/// synchronous `close` stops at a firmware timeout.
const DEFERRED_ROOT_RETRY_MAX: u8 = 8;
/// Minimum monotonic interval between quota-blocked single-pass recovery probes after a GPU
/// disarms with orphaned roots still present.
const DEFERRED_ROOT_PROBE_COOLDOWN_NS: u64 = 5_000_000_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FollowupTurn {
    Normal,
    OverflowFirst,
    OverflowAlternating,
    PendingNext,
    PendingNextIfQuotaFull,
}

#[derive(Clone, Copy)]
struct DeferredRootRetry {
    used: bool,
    gpu: u32,
    remaining: u8,
    consecutive_timeouts: u8,
    cursor: usize,
    overflow_cursor: Option<usize>,
    mixed_wrapped_to_pending: bool,
    probe: bool,
    cancel_on_quota_open: bool,
    not_before_ns: u64,
    delayed_continuation: bool,
    follow_up_after_cutoff: bool,
    cutoff_followup: bool,
    followup_probed: bool,
    followup_turn: FollowupTurn,
}

const EMPTY_DEFERRED_ROOT_RETRY: DeferredRootRetry = DeferredRootRetry {
    used: false,
    gpu: 0,
    remaining: 0,
    consecutive_timeouts: 0,
    cursor: 0,
    overflow_cursor: None,
    mixed_wrapped_to_pending: false,
    probe: false,
    cancel_on_quota_open: false,
    not_before_ns: 0,
    delayed_continuation: false,
    follow_up_after_cutoff: false,
    cutoff_followup: false,
    followup_probed: false,
    followup_turn: FollowupTurn::Normal,
};

#[derive(Clone, Copy)]
struct DeferredRootProbeCooldown {
    used: bool,
    gpu: u32,
    disarmed_at_ns: Option<u64>,
    cursor: Option<usize>,
    probe_cursor: Option<usize>,
}

const EMPTY_DEFERRED_ROOT_PROBE_COOLDOWN: DeferredRootProbeCooldown = DeferredRootProbeCooldown {
    used: false,
    gpu: 0,
    disarmed_at_ns: None,
    cursor: None,
    probe_cursor: None,
};

static mut DEFERRED_ROOT_RETRIES: [DeferredRootRetry; ga10x::MAX_GPUS] =
    [EMPTY_DEFERRED_ROOT_RETRY; ga10x::MAX_GPUS];
static mut DEFERRED_ROOT_PROBE_COOLDOWNS: [DeferredRootProbeCooldown; ga10x::MAX_GPUS] =
    [EMPTY_DEFERRED_ROOT_PROBE_COOLDOWN; ga10x::MAX_GPUS];
static mut DEFERRED_ROOT_RETRY_GPU_CURSOR: usize = 0;
static DEFERRED_ROOT_RETRY_ARMED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
static TEST_DEFERRED_ROOT_NOW_NS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

#[inline]
fn deferred_root_now_ns() -> u64 {
    #[cfg(test)]
    {
        let v = TEST_DEFERRED_ROOT_NOW_NS.load(core::sync::atomic::Ordering::Relaxed);
        if v != 0 {
            return v;
        }
    }
    crate::ga10x_gsp::now_ns()
}

#[cfg(test)]
fn set_test_deferred_root_now_ns(ns: u64) {
    TEST_DEFERRED_ROOT_NOW_NS.store(ns, core::sync::atomic::Ordering::Relaxed);
}

fn record_deferred_root_cooldown(
    gpu: u32,
    disarmed_at_ns: Option<u64>,
    cursor: Option<usize>,
    is_probe: bool,
) {
    let cooldowns = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    let mut free_idx = None;
    for (idx, entry) in cooldowns.iter_mut().enumerate() {
        if entry.used && entry.gpu == gpu {
            entry.disarmed_at_ns = disarmed_at_ns;
            if let Some(cursor) = cursor {
                if is_probe {
                    entry.probe_cursor = Some(cursor);
                } else {
                    entry.cursor = Some(cursor);
                }
            }
            return;
        }
        if !entry.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if (disarmed_at_ns.is_some() || cursor.is_some())
        && let Some(idx) = free_idx
    {
        cooldowns[idx] = DeferredRootProbeCooldown {
            used: true,
            gpu,
            disarmed_at_ns,
            cursor: if is_probe { None } else { cursor },
            probe_cursor: if is_probe { cursor } else { None },
        };
    }
}

#[cfg(test)]
fn record_deferred_root_probe_cooldown(gpu: u32, disarmed_at_ns: Option<u64>, cursor: usize) {
    record_deferred_root_cooldown(gpu, disarmed_at_ns, Some(cursor), false);
}

fn clear_deferred_root_probe_cooldown(gpu: u32) {
    let cooldowns = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    for entry in cooldowns.iter_mut() {
        if entry.used && entry.gpu == gpu {
            *entry = EMPTY_DEFERRED_ROOT_PROBE_COOLDOWN;
        }
    }
}

fn deferred_root_probe_cooldown_for(gpu: u32) -> Option<DeferredRootProbeCooldown> {
    let cooldowns = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    cooldowns.iter().copied().find(|e| e.used && e.gpu == gpu)
}

fn deferred_root_retry_for(gpu: u32) -> Option<DeferredRootRetry> {
    let slots = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) };
    slots.iter().copied().find(|s| s.used && s.gpu == gpu)
}

fn deferred_root_cooldown_active(gpu: u32) -> bool {
    let now = deferred_root_now_ns();
    deferred_root_probe_cooldown_for(gpu).is_some_and(|cd| {
        cd.disarmed_at_ns.is_some_and(|disarmed_at_ns| {
            now.saturating_sub(disarmed_at_ns) < DEFERRED_ROOT_PROBE_COOLDOWN_NS
        })
    })
}

fn deferred_root_cursor(gpu: u32) -> usize {
    let slots = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) };
    if let Some(slot) = slots.iter().find(|s| s.used && s.gpu == gpu && !s.probe) {
        return slot.cursor;
    }
    if let Some(cd) = deferred_root_probe_cooldown_for(gpu) {
        if let Some(cursor) = cd.cursor {
            return cursor;
        }
        if let Some(slot) = slots.iter().find(|s| s.used && s.gpu == gpu) {
            return slot.cursor;
        }
        if let Some(probe_cursor) = cd.probe_cursor {
            return probe_cursor;
        }
    }
    slots
        .iter()
        .find(|s| s.used && s.gpu == gpu)
        .map_or(0, |s| s.cursor)
}

fn set_deferred_root_cursor(gpu: u32, cursor: usize) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu && !slot.probe {
            slot.cursor = cursor;
            slot.mixed_wrapped_to_pending = false;
        }
    }
    let cooldowns = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    let mut free_idx = None;
    for (idx, entry) in cooldowns.iter_mut().enumerate() {
        if entry.used && entry.gpu == gpu {
            entry.cursor = Some(cursor);
            return;
        }
        if !entry.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx {
        cooldowns[idx] = DeferredRootProbeCooldown {
            used: true,
            gpu,
            disarmed_at_ns: None,
            cursor: Some(cursor),
            probe_cursor: None,
        };
    }
}

fn set_deferred_root_probe_cursor(gpu: u32, cursor: usize) {
    let cooldowns = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    let mut free_idx = None;
    for (idx, entry) in cooldowns.iter_mut().enumerate() {
        if entry.used && entry.gpu == gpu {
            entry.probe_cursor = Some(cursor);
            return;
        }
        if !entry.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx {
        cooldowns[idx] = DeferredRootProbeCooldown {
            used: true,
            gpu,
            disarmed_at_ns: None,
            cursor: None,
            probe_cursor: Some(cursor),
        };
    }
}

fn set_deferred_root_probe_slot_cursor(gpu: u32, cursor: usize) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu && slot.probe {
            slot.cursor = cursor;
        }
    }
}

fn set_deferred_root_overflow_cursor(gpu: u32, cursor: usize) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu && !slot.probe {
            slot.overflow_cursor = Some(cursor);
        }
    }
}

fn clear_deferred_root_probe_quota_cancel(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            slot.cancel_on_quota_open = false;
        }
    }
}

fn refresh_deferred_root_retry_armed(slots: &[DeferredRootRetry; ga10x::MAX_GPUS]) -> bool {
    let any = slots.iter().any(|slot| slot.used);
    DEFERRED_ROOT_RETRY_ARMED.store(any, core::sync::atomic::Ordering::Release);
    any
}

fn reset_deferred_root_retry_counts(gpu: u32) {
    for idx in 0..PENDING_ROOTS_CAP {
        let pr = pending_roots()[idx];
        if pr.used && pr.gpu == gpu {
            pending_roots()[idx].deferred_retries = 0;
        }
    }
    for i in 0..mirror_hi() {
        let rr = table()[i];
        if rr.used && rr.class == CLASS_ROOT && rr.retired.is_some() && rr.gpu == gpu {
            table()[i].root_deferred_retries = 0;
        }
    }
}

fn arm_deferred_root_retry(gpu: u32) -> bool {
    arm_deferred_root_retry_with_followup(gpu, false)
}

fn arm_deferred_root_retry_with_followup(gpu: u32, allow_followup: bool) -> bool {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    let mut free_idx = None;
    for (idx, slot) in slots.iter_mut().enumerate() {
        if slot.used && slot.gpu == gpu {
            if slot.cutoff_followup {
                // Keep a post-cutoff follow-up on its five-second cooldown and untried-only scope;
                // newly orphaned roots already have 0 attempts and will run once the deadline passes.
            } else if slot.probe || slot.not_before_ns != 0 {
                let preserve_followup = slot.follow_up_after_cutoff;
                let cursor = if slot.probe {
                    deferred_root_probe_cooldown_for(gpu)
                        .and_then(|cd| cd.cursor)
                        .unwrap_or(slot.cursor)
                } else {
                    slot.cursor
                };
                *slot = DeferredRootRetry {
                    used: true,
                    gpu,
                    remaining: DEFERRED_ROOT_RETRY_MAX,
                    consecutive_timeouts: 0,
                    cursor,
                    overflow_cursor: None,
                    mixed_wrapped_to_pending: false,
                    probe: false,
                    cancel_on_quota_open: false,
                    not_before_ns: 0,
                    delayed_continuation: false,
                    follow_up_after_cutoff: preserve_followup,
                    cutoff_followup: false,
                    followup_probed: false,
                    followup_turn: FollowupTurn::Normal,
                };
                reset_deferred_root_retry_counts(gpu);
            } else if allow_followup && has_deferred_retryable_orphaned_root(gpu, true) {
                // Preserve the active timeout cutoff without resetting the running window,
                // but ensure newly orphaned untried roots skipped by that cutoff still get a
                // bounded post-cooldown follow-up attempt.
                slot.follow_up_after_cutoff = true;
            }
            DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
            return true;
        }
        if !slot.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx {
        let cursor = deferred_root_probe_cooldown_for(gpu)
            .and_then(|cd| cd.cursor.or(cd.probe_cursor))
            .unwrap_or(0);
        slots[idx] = DeferredRootRetry {
            used: true,
            gpu,
            remaining: DEFERRED_ROOT_RETRY_MAX,
            consecutive_timeouts: 0,
            cursor,
            overflow_cursor: None,
            mixed_wrapped_to_pending: false,
            probe: false,
            cancel_on_quota_open: false,
            not_before_ns: 0,
            delayed_continuation: false,
            follow_up_after_cutoff: false,
            cutoff_followup: false,
            followup_probed: false,
            followup_turn: FollowupTurn::Normal,
        };
        reset_deferred_root_retry_counts(gpu);
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

/// Arms a bounded deferred retry continuation that stays quiescent until `not_before_ns`
/// (e.g., cooldown expiry after a confirmed device FREE unblocks an orphaned root during a
/// stall cooldown). Preserves existing per-root retry counts and cooldown timestamps.
fn arm_deferred_root_retry_after(gpu: u32, not_before_ns: u64) -> bool {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    let mut free_idx = None;
    for (idx, slot) in slots.iter_mut().enumerate() {
        if slot.used && slot.gpu == gpu {
            DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
            return true;
        }
        if !slot.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx {
        let cursor = deferred_root_probe_cooldown_for(gpu)
            .and_then(|cd| cd.cursor.or(cd.probe_cursor))
            .unwrap_or(0);
        slots[idx] = DeferredRootRetry {
            used: true,
            gpu,
            remaining: DEFERRED_ROOT_RETRY_MAX,
            consecutive_timeouts: 0,
            cursor,
            overflow_cursor: None,
            mixed_wrapped_to_pending: false,
            probe: false,
            cancel_on_quota_open: false,
            not_before_ns,
            delayed_continuation: not_before_ns != 0,
            follow_up_after_cutoff: false,
            cutoff_followup: false,
            followup_probed: false,
            followup_turn: FollowupTurn::Normal,
        };
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

fn deferred_root_probe_cursor(cooldown: Option<DeferredRootProbeCooldown>) -> usize {
    cooldown.map_or(0, |cd| {
        if let Some(probe_cursor) = cd.probe_cursor {
            probe_cursor
        } else if let Some(normal_cursor) = cd.cursor
            && normal_cursor < PENDING_ROOTS_CAP
        {
            normal_cursor
        } else {
            0
        }
    })
}

fn make_cutoff_followup_slot(
    gpu: u32,
    cursor: usize,
    not_before_ns: u64,
    followup_probed: bool,
) -> DeferredRootRetry {
    DeferredRootRetry {
        used: true,
        gpu,
        remaining: 0,
        consecutive_timeouts: 0,
        cursor,
        overflow_cursor: None,
        mixed_wrapped_to_pending: false,
        probe: false,
        cancel_on_quota_open: false,
        not_before_ns,
        delayed_continuation: true,
        follow_up_after_cutoff: false,
        cutoff_followup: true,
        followup_probed,
        followup_turn: if followup_probed {
            FollowupTurn::OverflowFirst
        } else {
            FollowupTurn::Normal
        },
    }
}

/// Arms a rate-limited, single-pass bounded probe for a disarmed GPU whose pending-root quota is
/// full of orphaned roots. Returns `true` only when a fresh probe slot was armed and the caller
/// should schedule the retirement worker.
fn arm_deferred_root_retry_probe(gpu: u32) -> bool {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    let mut existing_followup_idx = None;
    let mut free_idx = None;
    for (idx, slot) in slots.iter().enumerate() {
        if slot.used && slot.gpu == gpu {
            if slot.cutoff_followup && !slot.followup_probed {
                existing_followup_idx = Some(idx);
                break;
            }
            // Already armed: preserve its active timeout streak, remaining budget, and counts.
            return false;
        }
        if !slot.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    let Some(idx) = existing_followup_idx.or(free_idx) else {
        return false;
    };
    let now = deferred_root_now_ns();
    if existing_followup_idx.is_some()
        && slots[idx].not_before_ns != 0
        && now < slots[idx].not_before_ns
    {
        return false;
    }
    let cooldown = deferred_root_probe_cooldown_for(gpu);
    if let Some(cd) = cooldown
        && let Some(disarmed_at_ns) = cd.disarmed_at_ns
        && now.saturating_sub(disarmed_at_ns) < DEFERRED_ROOT_PROBE_COOLDOWN_NS
    {
        return false;
    }
    let preserve_followup = existing_followup_idx.is_some();
    let probe_cursor = deferred_root_probe_cursor(cooldown);
    slots[idx] = DeferredRootRetry {
        used: true,
        gpu,
        remaining: 1,
        consecutive_timeouts: DEFERRED_ROOT_RETRY_MAX - 1,
        cursor: probe_cursor,
        overflow_cursor: None,
        mixed_wrapped_to_pending: false,
        probe: true,
        cancel_on_quota_open: true,
        not_before_ns: 0,
        delayed_continuation: false,
        follow_up_after_cutoff: preserve_followup,
        cutoff_followup: false,
        followup_probed: false,
        followup_turn: FollowupTurn::Normal,
    };
    if !preserve_followup {
        reset_deferred_root_retry_counts(gpu);
    }
    DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
    true
}

fn clear_deferred_root_retry(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            *slot = EMPTY_DEFERRED_ROOT_RETRY;
        }
    }
    refresh_deferred_root_retry_armed(slots);
}

#[cfg(test)]
fn clear_all_deferred_root_retries() {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    for slot in slots.iter_mut() {
        *slot = EMPTY_DEFERRED_ROOT_RETRY;
    }
    let cooldowns = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_PROBE_COOLDOWNS) };
    for entry in cooldowns.iter_mut() {
        *entry = EMPTY_DEFERRED_ROOT_PROBE_COOLDOWN;
    }
    unsafe {
        *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRY_GPU_CURSOR) = 0;
    }
    set_test_deferred_root_now_ns(0);
    DEFERRED_ROOT_RETRY_ARMED.store(false, core::sync::atomic::Ordering::Release);
    clear_all_deferred_rusd_reconciles();
}

const DEFERRED_RUSD_RECONCILE_MAX_ATTEMPTS: u8 = rusd::RECONCILE_RETRIES;

#[derive(Clone, Copy)]
struct DeferredRusdReconcile {
    used: bool,
    gpu: u32,
    attempts: u8,
    confirmed_recovery: bool,
}

const EMPTY_DEFERRED_RUSD_RECONCILE: DeferredRusdReconcile = DeferredRusdReconcile {
    used: false,
    gpu: 0,
    attempts: 0,
    confirmed_recovery: false,
};

static mut DEFERRED_RUSD_RECONCILES: [DeferredRusdReconcile; ga10x::MAX_GPUS] =
    [EMPTY_DEFERRED_RUSD_RECONCILE; ga10x::MAX_GPUS];
static mut DEFERRED_RUSD_RECONCILE_GPU_CURSOR: usize = 0;
static mut DEFERRED_WORKER_PREFER_RUSD: bool = false;
static DEFERRED_RUSD_RECONCILE_ARMED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn refresh_deferred_rusd_reconcile_armed(
    slots: &[DeferredRusdReconcile; ga10x::MAX_GPUS],
) -> bool {
    let any = slots.iter().any(|slot| slot.used);
    DEFERRED_RUSD_RECONCILE_ARMED.store(any, core::sync::atomic::Ordering::Release);
    any
}

fn arm_deferred_rusd_reconcile(gpu: u32) -> bool {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    let mut free_idx = None;
    for (idx, slot) in slots.iter_mut().enumerate() {
        if slot.used && slot.gpu == gpu {
            slot.attempts = 0;
            slot.confirmed_recovery = false;
            DEFERRED_RUSD_RECONCILE_ARMED.store(true, core::sync::atomic::Ordering::Release);
            return true;
        }
        if !slot.used && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    if let Some(idx) = free_idx {
        slots[idx] = DeferredRusdReconcile {
            used: true,
            gpu,
            attempts: 0,
            confirmed_recovery: false,
        };
        DEFERRED_RUSD_RECONCILE_ARMED.store(true, core::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

fn mark_deferred_rusd_confirmed_recovery(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            slot.confirmed_recovery = true;
            break;
        }
    }
}

fn clear_deferred_rusd_confirmed_recovery(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            slot.confirmed_recovery = false;
            break;
        }
    }
}

fn clear_deferred_rusd_reconcile(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            *slot = EMPTY_DEFERRED_RUSD_RECONCILE;
        }
    }
    refresh_deferred_rusd_reconcile_armed(slots);
}

fn clear_all_deferred_rusd_reconciles() {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    for slot in slots.iter_mut() {
        *slot = EMPTY_DEFERRED_RUSD_RECONCILE;
    }
    unsafe {
        *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILE_GPU_CURSOR) = 0;
        *core::ptr::addr_of_mut!(DEFERRED_WORKER_PREFER_RUSD) = false;
    }
    DEFERRED_RUSD_RECONCILE_ARMED.store(false, core::sync::atomic::Ordering::Release);
}

fn prune_clean_deferred_rusd_reconciles(node: &Node) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    for slot in slots.iter_mut() {
        if slot.used && !node.classes.rusd.needs_reconcile_gpu(slot.gpu) {
            *slot = EMPTY_DEFERRED_RUSD_RECONCILE;
        }
    }
    refresh_deferred_rusd_reconcile_armed(slots);
}

fn schedule_deferred_rusd_reconcile(node: &Node, gpus: &[u32]) {
    let mut armed_any = false;
    for &gpu in gpus {
        if node.classes.rusd.needs_reconcile_gpu(gpu) && arm_deferred_rusd_reconcile(gpu) {
            armed_any = true;
        }
    }
    if armed_any {
        crate::uvm_interface_ffi::schedule_retirement_retry(true);
    }
}

#[inline(never)]
fn retry_deferred_rusd_reconciles_locked(node: Option<&mut Node>) -> (bool, bool) {
    let Some(node) = node else {
        clear_all_deferred_rusd_reconciles();
        return (false, false);
    };
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILES) };
    let gpu_cursor = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_RUSD_RECONCILE_GPU_CURSOR) };
    let start = *gpu_cursor % ga10x::MAX_GPUS;
    let mut did_rpc = false;
    for step in 0..ga10x::MAX_GPUS {
        let idx = (start + step) % ga10x::MAX_GPUS;
        if !slots[idx].used {
            continue;
        }
        let gpu = slots[idx].gpu;
        if ga10x::get(gpu).is_none() || !node.classes.rusd.needs_reconcile_gpu(gpu) {
            slots[idx] = EMPTY_DEFERRED_RUSD_RECONCILE;
            continue;
        }
        if !slots[idx].confirmed_recovery
            && (deferred_root_retry_for(gpu).is_some() || deferred_root_cooldown_active(gpu))
        {
            continue;
        }
        slots[idx].confirmed_recovery = false;
        node.classes.rusd.reconcile_gpu_deferred(gpu, rusd_send);
        did_rpc = true;
        if !node.classes.rusd.needs_reconcile_gpu(gpu) {
            slots[idx] = EMPTY_DEFERRED_RUSD_RECONCILE;
        } else {
            slots[idx].attempts = slots[idx].attempts.saturating_add(1);
            if slots[idx].attempts >= DEFERRED_RUSD_RECONCILE_MAX_ATTEMPTS {
                slots[idx] = EMPTY_DEFERRED_RUSD_RECONCILE;
            }
        }
        *gpu_cursor = (idx + 1) % ga10x::MAX_GPUS;
        break;
    }
    (refresh_deferred_rusd_reconcile_armed(slots), did_rpc)
}

fn has_deferred_retryable_orphaned_pending_root_for(
    g: &Ga10xGpu,
    gpu: u32,
    max_retries: Option<u8>,
) -> bool {
    for idx in 0..PENDING_ROOTS_CAP {
        let pr = pending_roots()[idx];
        if pr.used
            && pr.orphaned
            && pr.gpu == gpu
            && max_retries.is_none_or(|limit| pr.deferred_retries < limit)
            && (pr.from_free || !has_retired_trees_of(gpu, pr.client))
            && !g.vf.owns_client_handle(pr.client)
        {
            return true;
        }
    }
    false
}

fn has_deferred_retryable_orphaned_overflow_root_for(
    g: &Ga10xGpu,
    gpu: u32,
    max_retries: Option<u8>,
) -> bool {
    for i in 0..mirror_hi() {
        let rr = table()[i];
        if rr.used
            && rr.class == CLASS_ROOT
            && rr.retired.is_some()
            && rr.root_orphaned
            && rr.gpu == gpu
            && max_retries.is_none_or(|limit| rr.root_deferred_retries < limit)
            && !g.vf.owns_client_handle(rr.client)
        {
            return true;
        }
    }
    false
}

fn has_deferred_retryable_orphaned_root_for(
    g: &Ga10xGpu,
    gpu: u32,
    max_retries: Option<u8>,
) -> bool {
    has_deferred_retryable_orphaned_pending_root_for(g, gpu, max_retries)
        || has_deferred_retryable_orphaned_overflow_root_for(g, gpu, max_retries)
}

fn has_deferred_retryable_orphaned_root(gpu: u32, only_untried: bool) -> bool {
    let Some(g) = ga10x::get(gpu) else {
        return false;
    };
    let max_retries = if only_untried {
        1
    } else {
        DEFERRED_ROOT_RETRY_MAX
    };
    has_deferred_retryable_orphaned_root_for(g, gpu, Some(max_retries))
}

fn has_retryable_orphaned_root(gpu: u32) -> bool {
    has_deferred_retryable_orphaned_root(gpu, false)
}

fn next_eligible_pending_root_pos(
    g: &Ga10xGpu,
    gpu: u32,
    cursor: usize,
    max_retries: Option<u8>,
) -> Option<usize> {
    let start = if cursor >= PENDING_ROOTS_CAP { 0 } else { cursor };
    for step in 0..PENDING_ROOTS_CAP {
        let idx = (start + step) % PENDING_ROOTS_CAP;
        let pr = pending_roots()[idx];
        if pr.used
            && pr.orphaned
            && pr.gpu == gpu
            && max_retries.is_none_or(|limit| pr.deferred_retries < limit)
            && (pr.from_free || !has_retired_trees_of(gpu, pr.client))
            && !g.vf.owns_client_handle(pr.client)
        {
            return Some(idx);
        }
    }
    None
}

fn next_eligible_overflow_root_pos(
    g: &Ga10xGpu,
    gpu: u32,
    cursor: usize,
    max_retries: Option<u8>,
) -> Option<usize> {
    let hi = mirror_hi();
    if hi == 0 {
        return None;
    }
    let start_offset = if cursor >= PENDING_ROOTS_CAP && cursor < PENDING_ROOTS_CAP + hi {
        cursor - PENDING_ROOTS_CAP
    } else {
        0
    };
    for step in 0..hi {
        let i = (start_offset + step) % hi;
        let rr = table()[i];
        if rr.used
            && rr.class == CLASS_ROOT
            && rr.retired.is_some()
            && rr.root_orphaned
            && rr.gpu == gpu
            && max_retries.is_none_or(|limit| rr.root_deferred_retries < limit)
            && !g.vf.owns_client_handle(rr.client)
        {
            return Some(PENDING_ROOTS_CAP + i);
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrphanRootSweepScope {
    All,
    PendingOnly,
    OverflowOnly,
}

#[inline(never)]
fn sweep_orphaned_roots(
    g: &mut Ga10xGpu,
    gpu: u32,
    mut gpu_nice: Option<&mut nv_rs_core::gpu_nice::GpuNiceTable>,
    cursor: &mut usize,
    max_retries: Option<u8>,
    scope: OrphanRootSweepScope,
) -> (bool, bool, Option<usize>, bool) {
    let hi = if scope == OrphanRootSweepScope::PendingOnly {
        0
    } else {
        mirror_hi()
    };
    let total = PENDING_ROOTS_CAP + hi;
    if total == 0 || (scope == OrphanRootSweepScope::OverflowOnly && hi == 0) {
        return (false, false, None, false);
    }
    let (range_base, range_len) = if scope == OrphanRootSweepScope::OverflowOnly {
        (PENDING_ROOTS_CAP, hi)
    } else {
        (0, total)
    };
    let start_offset = if *cursor >= range_base && *cursor < range_base + range_len {
        *cursor - range_base
    } else {
        0
    };
    let norm_start = range_base + start_offset;
    let mut released = false;
    let mut stopped = false;
    let mut attempted_pos = None;
    for step in 0..range_len {
        let pos = range_base + ((start_offset + step) % range_len);
        if pos < PENDING_ROOTS_CAP {
            let idx = pos;
            let pr = pending_roots()[idx];
            if pr.used
                && pr.orphaned
                && pr.gpu == gpu
                && max_retries.is_none_or(|limit| pr.deferred_retries < limit)
                && (pr.from_free || !has_retired_trees_of(gpu, pr.client))
                && !g.vf.owns_client_handle(pr.client)
            {
                attempted_pos = Some(pos);
                let r = g.rm_free(pr.client, 0, pr.client);
                if pending_root_free_confirmed(r) {
                    objs::client_free(g, pr.client);
                    if pr.from_free {
                        drop_client(gpu, pr.client);
                        if let Some(gn) = gpu_nice.as_deref_mut() {
                            gn.remove_client_scoped(pr.client, Some(&[gpu]));
                        }
                    } else {
                        clear_pending_root(idx);
                    }
                    released = true;
                } else {
                    if max_retries.is_some() {
                        pending_roots()[idx].deferred_retries =
                            pr.deferred_retries.saturating_add(1);
                    }
                    if is_root_free_timeout(r) {
                        stopped = true;
                    }
                }
                break;
            }
        } else {
            let i = pos - PENDING_ROOTS_CAP;
            let rr = table()[i];
            if rr.used
                && rr.class == CLASS_ROOT
                && rr.retired.is_some()
                && rr.root_orphaned
                && rr.gpu == gpu
                && max_retries.is_none_or(|limit| rr.root_deferred_retries < limit)
                && !g.vf.owns_client_handle(rr.client)
            {
                attempted_pos = Some(pos);
                let r = g.rm_free(rr.client, 0, rr.client);
                if pending_root_free_confirmed(r) {
                    objs::client_free(g, rr.client);
                    drop_client(gpu, rr.client);
                    if let Some(gn) = gpu_nice.as_deref_mut() {
                        gn.remove_client_scoped(rr.client, Some(&[gpu]));
                    }
                    released = true;
                } else {
                    if max_retries.is_some() {
                        table()[i].root_deferred_retries =
                            rr.root_deferred_retries.saturating_add(1);
                    }
                    if is_root_free_timeout(r) {
                        stopped = true;
                    }
                }
                break;
            }
        }
    }
    let next_cursor = if let Some(pos) = attempted_pos {
        let post_hi = if scope == OrphanRootSweepScope::PendingOnly {
            0
        } else {
            mirror_hi()
        };
        let post_range_len = if scope == OrphanRootSweepScope::OverflowOnly {
            post_hi
        } else {
            PENDING_ROOTS_CAP + post_hi
        };
        let next_offset = (pos - range_base) + 1;
        if next_offset < post_range_len {
            range_base + next_offset
        } else {
            range_base
        }
    } else {
        norm_start
    };
    let wrapped = attempted_pos.is_some() && next_cursor <= norm_start;
    *cursor = next_cursor;
    (released, stopped, attempted_pos, wrapped)
}

#[inline(never)]
fn retry_orphaned_roots_inner(
    mut gpu_nice: Option<&mut nv_rs_core::gpu_nice::GpuNiceTable>,
) -> (bool, Option<u32>, bool) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
    let gpu_cursor = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRY_GPU_CURSOR) };
    let start = *gpu_cursor % ga10x::MAX_GPUS;
    let mut released_any = false;
    let mut released_gpu = None;
    let mut did_rpc = false;
    for step in 0..ga10x::MAX_GPUS {
        let idx = (start + step) % ga10x::MAX_GPUS;
        if !slots[idx].used {
            continue;
        }
        let gpu = slots[idx].gpu;
        let is_probe = slots[idx].probe;
        let only_untried = slots[idx].remaining == 0;
        let Some(g) = ga10x::get(gpu) else {
            clear_deferred_root_probe_cooldown(gpu);
            slots[idx] = EMPTY_DEFERRED_ROOT_RETRY;
            continue;
        };
        if is_probe && slots[idx].cancel_on_quota_open && has_fresh_pending_root_slot(gpu) {
            // A pending-root slot opened before the worker ran; cancel this quota-only probe
            // without sending an unnecessary firmware FREE, starting a cooldown, or creating
            // probe cursor history.
            let restore_followup = slots[idx].follow_up_after_cutoff
                && has_deferred_retryable_orphaned_root_for(g, gpu, Some(1));
            if has_deferred_retryable_orphaned_root_for(g, gpu, None) {
                record_deferred_root_cooldown(gpu, None, None, true);
            } else {
                clear_deferred_root_probe_cooldown(gpu);
            }
            if restore_followup {
                let followup_cursor = deferred_root_probe_cooldown_for(gpu)
                    .and_then(|cd| cd.cursor)
                    .unwrap_or(0);
                slots[idx] = make_cutoff_followup_slot(gpu, followup_cursor, 0, false);
            } else {
                slots[idx] = EMPTY_DEFERRED_ROOT_RETRY;
            }
            continue;
        }
        let entry_max = if is_probe && slots[idx].follow_up_after_cutoff {
            None
        } else if only_untried {
            Some(1)
        } else {
            Some(DEFERRED_ROOT_RETRY_MAX)
        };
        let has_eligible = if is_probe {
            has_deferred_retryable_orphaned_pending_root_for(g, gpu, entry_max)
        } else {
            has_deferred_retryable_orphaned_root_for(g, gpu, entry_max)
        };
        if !has_eligible {
            let restore_followup = is_probe
                && slots[idx].follow_up_after_cutoff
                && has_deferred_retryable_orphaned_root_for(g, gpu, Some(1));
            if has_deferred_retryable_orphaned_root_for(g, gpu, None) {
                let disarmed_at = if slots[idx].not_before_ns != 0
                    || slots[idx].delayed_continuation
                {
                    // Canceling a delayed continuation without issuing any firmware FREE must
                    // preserve the original cooldown deadline rather than restarting it.
                    deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.disarmed_at_ns)
                } else if restore_followup {
                    None
                } else {
                    Some(deferred_root_now_ns())
                };
                let save_cursor = if is_probe {
                    None
                } else {
                    Some(slots[idx].cursor)
                };
                record_deferred_root_cooldown(gpu, disarmed_at, save_cursor, is_probe);
            } else {
                clear_deferred_root_probe_cooldown(gpu);
            }
            if restore_followup {
                let followup_cursor = deferred_root_probe_cooldown_for(gpu)
                    .and_then(|cd| cd.cursor)
                    .unwrap_or(0);
                slots[idx] = make_cutoff_followup_slot(gpu, followup_cursor, 0, false);
            } else {
                slots[idx] = EMPTY_DEFERRED_ROOT_RETRY;
            }
            continue;
        }
        if slots[idx].not_before_ns != 0 {
            if deferred_root_now_ns() < slots[idx].not_before_ns {
                continue;
            }
            slots[idx].not_before_ns = 0;
        }
        // When the pending-root table is full at cooldown expiry, give a single pending-slot probe
        // priority over an overflow cutoff follow-up so a stalling overflow FREE cannot delay
        // quota recovery by another cooldown; mark `followup_probed` so a failed probe yields to
        // the preserved overflow follow-up on the next due pass instead of re-arming indefinitely.
        if slots[idx].cutoff_followup
            && !slots[idx].followup_probed
            && !has_fresh_pending_root_slot(gpu)
            && has_deferred_retryable_orphaned_pending_root_for(g, gpu, None)
        {
            let followup_cursor = slots[idx].cursor;
            let mut probe_cursor = deferred_root_probe_cursor(deferred_root_probe_cooldown_for(gpu));
            let (released, stopped, attempted_pos, _) = sweep_orphaned_roots(
                g,
                gpu,
                gpu_nice.as_deref_mut(),
                &mut probe_cursor,
                None,
                OrphanRootSweepScope::PendingOnly,
            );
            did_rpc |= attempted_pos.is_some();
            if stopped {
                clear_deferred_rusd_confirmed_recovery(gpu);
            }
            if !released
                && let Some(pos) = attempted_pos
                && pos < PENDING_ROOTS_CAP
            {
                pending_roots()[pos].deferred_retries =
                    pending_roots()[pos].deferred_retries.saturating_add(1);
            }
            released_any |= released;
            if released {
                released_gpu = Some(gpu);
            }
            let now = deferred_root_now_ns();
            if has_deferred_retryable_orphaned_root_for(g, gpu, None) {
                let cooldown_at = if released { None } else { Some(now) };
                record_deferred_root_cooldown(gpu, cooldown_at, Some(probe_cursor), true);
            } else {
                clear_deferred_root_probe_cooldown(gpu);
            }
            if has_deferred_retryable_orphaned_root_for(g, gpu, Some(1)) {
                let next_not_before = if released {
                    0
                } else {
                    now.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS)
                };
                slots[idx] =
                    make_cutoff_followup_slot(gpu, followup_cursor, next_not_before, true);
            } else {
                slots[idx] = EMPTY_DEFERRED_ROOT_RETRY;
            }
            *gpu_cursor = (idx + 1) % ga10x::MAX_GPUS;
            break;
        }
        let was_delayed = slots[idx].delayed_continuation;
        let saved_cursor = slots[idx].cursor;
        let saved_overflow_cursor = slots[idx].overflow_cursor;
        let mut handoff_cursor = None;
        let scope = if is_probe {
            OrphanRootSweepScope::PendingOnly
        } else if slots[idx].cutoff_followup {
            match slots[idx].followup_turn {
                FollowupTurn::OverflowFirst
                    if has_deferred_retryable_orphaned_overflow_root_for(g, gpu, entry_max) =>
                {
                    // After a pending-only priority probe yields to the preserved cutoff follow-up,
                    // give an eligible overflow root the first attempt, then yield the next pass
                    // to pending roots so repeated overflow timeouts cannot exhaust the follow-up
                    // before untried pending roots get a turn.
                    slots[idx].followup_turn = FollowupTurn::PendingNext;
                    OrphanRootSweepScope::OverflowOnly
                }
                FollowupTurn::OverflowAlternating
                    if !has_fresh_pending_root_slot(gpu)
                        && has_deferred_retryable_orphaned_overflow_root_for(g, gpu, entry_max) =>
                {
                    slots[idx].followup_turn = FollowupTurn::PendingNextIfQuotaFull;
                    OrphanRootSweepScope::OverflowOnly
                }
                FollowupTurn::PendingNext
                    if has_deferred_retryable_orphaned_pending_root_for(g, gpu, entry_max) =>
                {
                    slots[idx].followup_turn = FollowupTurn::Normal;
                    OrphanRootSweepScope::PendingOnly
                }
                FollowupTurn::PendingNextIfQuotaFull
                    if !has_fresh_pending_root_slot(gpu)
                        && has_deferred_retryable_orphaned_pending_root_for(g, gpu, entry_max) =>
                {
                    slots[idx].followup_turn = FollowupTurn::Normal;
                    OrphanRootSweepScope::PendingOnly
                }
                FollowupTurn::PendingNextIfQuotaFull
                    if has_fresh_pending_root_slot(gpu)
                        && has_deferred_retryable_orphaned_overflow_root_for(g, gpu, entry_max) =>
                {
                    // The extra alternating pending turn was canceled because pending-root quota
                    // opened; resolve the next eligible overflow root in overflow order before
                    // resuming the mixed sweep so an ineligible saved overflow slot cannot wrap
                    // into pending ahead of an earlier overflow root.
                    slots[idx].followup_turn = FollowupTurn::Normal;
                    handoff_cursor = next_eligible_overflow_root_pos(
                        g,
                        gpu,
                        saved_overflow_cursor.unwrap_or(saved_cursor),
                        entry_max,
                    );
                    OrphanRootSweepScope::All
                }
                _ => {
                    slots[idx].followup_turn = FollowupTurn::Normal;
                    OrphanRootSweepScope::All
                }
            }
        } else {
            OrphanRootSweepScope::All
        };
        let probe_target = if !is_probe
            && slots[idx].cutoff_followup
            && scope == OrphanRootSweepScope::All
        {
            let probe_cursor = deferred_root_probe_cursor(deferred_root_probe_cooldown_for(gpu));
            next_eligible_pending_root_pos(g, gpu, probe_cursor, None)
        } else {
            None
        };
        let mut root_cursor = if !is_probe && scope == OrphanRootSweepScope::PendingOnly {
            deferred_root_probe_cursor(deferred_root_probe_cooldown_for(gpu))
        } else if scope == OrphanRootSweepScope::OverflowOnly {
            saved_overflow_cursor.unwrap_or(saved_cursor)
        } else {
            handoff_cursor.unwrap_or(saved_cursor)
        };
        let (released, stopped, attempted_pos, wrapped) = sweep_orphaned_roots(
            g,
            gpu,
            gpu_nice.as_deref_mut(),
            &mut root_cursor,
            entry_max,
            scope,
        );
        did_rpc |= attempted_pos.is_some();
        if !released
            && entry_max.is_none()
            && let Some(pos) = attempted_pos
            && pos < PENDING_ROOTS_CAP
        {
            pending_roots()[pos].deferred_retries =
                pending_roots()[pos].deferred_retries.saturating_add(1);
        }
        if scope == OrphanRootSweepScope::OverflowOnly {
            slots[idx].overflow_cursor = Some(root_cursor);
            if saved_cursor >= PENDING_ROOTS_CAP && attempted_pos.is_some() {
                if wrapped {
                    // The overflow-only sweep crossed the end of the mixed table: keep
                    // `overflow_cursor` wrapped in the overflow range, move the mixed cursor
                    // into the pending range, and let the next `PendingNext` turn advance it.
                    slots[idx].cursor = 0;
                    slots[idx].mixed_wrapped_to_pending = true;
                } else {
                    slots[idx].cursor = root_cursor;
                    slots[idx].mixed_wrapped_to_pending = false;
                }
            }
        } else if !is_probe && scope == OrphanRootSweepScope::PendingOnly {
            if let Some(pos) = attempted_pos
                && pos < PENDING_ROOTS_CAP
                && slots[idx].mixed_wrapped_to_pending
            {
                let post_total = PENDING_ROOTS_CAP + mirror_hi();
                slots[idx].cursor = if pos + 1 < post_total { pos + 1 } else { 0 };
                slots[idx].mixed_wrapped_to_pending = false;
            }
        } else {
            slots[idx].cursor = root_cursor;
            if !is_probe {
                slots[idx].overflow_cursor = None;
                slots[idx].mixed_wrapped_to_pending = false;
            }
        }
        if !is_probe
            && let Some(pos) = attempted_pos
            && pos < PENDING_ROOTS_CAP
        {
            if scope == OrphanRootSweepScope::PendingOnly || probe_target == Some(pos) {
                set_deferred_root_probe_cursor(gpu, (pos + 1) % PENDING_ROOTS_CAP);
            }
            if scope == OrphanRootSweepScope::PendingOnly
                && slots[idx].cutoff_followup
                && !released
                && !has_fresh_pending_root_slot(gpu)
            {
                slots[idx].followup_turn = FollowupTurn::OverflowAlternating;
            }
        }
        released_any |= released;
        if released {
            released_gpu = Some(gpu);
        }
        if !released {
            slots[idx].remaining = slots[idx].remaining.saturating_sub(1);
        }
        if released || !stopped {
            slots[idx].consecutive_timeouts = 0;
        } else {
            clear_deferred_rusd_confirmed_recovery(gpu);
            slots[idx].consecutive_timeouts =
                slots[idx].consecutive_timeouts.saturating_add(1);
        }
        let next_max = if slots[idx].remaining == 0 {
            Some(1)
        } else {
            Some(DEFERRED_ROOT_RETRY_MAX)
        };
        if is_probe
            || slots[idx].consecutive_timeouts >= DEFERRED_ROOT_RETRY_MAX
            || !has_deferred_retryable_orphaned_root_for(g, gpu, next_max)
        {
            let hit_cutoff = !is_probe && slots[idx].consecutive_timeouts >= DEFERRED_ROOT_RETRY_MAX;
            let preserve_probe_followup = is_probe
                && slots[idx].follow_up_after_cutoff
                && has_deferred_retryable_orphaned_root_for(g, gpu, Some(1));
            let carry_followup = hit_cutoff
                && slots[idx].follow_up_after_cutoff
                && has_deferred_retryable_orphaned_root_for(g, gpu, Some(1));
            let now = deferred_root_now_ns();
            if slots[idx].consecutive_timeouts >= DEFERRED_ROOT_RETRY_MAX
                || has_deferred_retryable_orphaned_root_for(g, gpu, None)
            {
                let cooldown_at = if is_probe && released {
                    None
                } else if was_delayed && released && !stopped {
                    // A delayed continuation that freed its last eligible root without stalling
                    // must not restart the stall cooldown solely because an older root is capped.
                    deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.disarmed_at_ns)
                } else {
                    Some(now)
                };
                record_deferred_root_cooldown(
                    gpu,
                    cooldown_at,
                    Some(slots[idx].cursor),
                    is_probe,
                );
            } else {
                clear_deferred_root_probe_cooldown(gpu);
            }
            if preserve_probe_followup {
                let followup_cursor = deferred_root_probe_cooldown_for(gpu)
                    .and_then(|cd| cd.cursor)
                    .unwrap_or(0);
                let next_not_before = if released {
                    0
                } else {
                    now.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS)
                };
                slots[idx] =
                    make_cutoff_followup_slot(gpu, followup_cursor, next_not_before, true);
            } else if carry_followup {
                slots[idx] = make_cutoff_followup_slot(
                    gpu,
                    slots[idx].cursor,
                    now.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS),
                    false,
                );
            } else {
                slots[idx] = EMPTY_DEFERRED_ROOT_RETRY;
            }
        }
        // Sweep at most one armed GPU per lock acquisition so a slow/unresponsive GPU
        // cannot hold `nv_rs_rmapi_lock` across multiple GPUs.
        *gpu_cursor = (idx + 1) % ga10x::MAX_GPUS;
        break;
    }
    if released_any {
        notify_retired_backing_release();
    }
    (refresh_deferred_root_retry_armed(slots), released_gpu, did_rpc)
}

#[cfg(test)]
#[inline(never)]
fn retry_orphaned_roots_locked(
    gpu_nice: Option<&mut nv_rs_core::gpu_nice::GpuNiceTable>,
) -> bool {
    retry_orphaned_roots_inner(gpu_nice).0
}

#[inline(never)]
fn retry_orphaned_roots_with_node_locked(mut node: Option<&mut Node>) -> bool {
    // Perform at most one firmware RPC per `nv_rs_rmapi_lock` acquisition across both deferred
    // orphaned-root FREE and deferred RUSD `SET_DATA_POLL` queues, alternating priority when an
    // RPC is issued so repeated root timeouts cannot starve queued RUSD work.
    let prefer_rusd = unsafe { *core::ptr::addr_of!(DEFERRED_WORKER_PREFER_RUSD) };
    let mut rusd_checked = false;
    if prefer_rusd && DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire) {
        let (rusd_pending, rusd_did_rpc) =
            retry_deferred_rusd_reconciles_locked(node.as_deref_mut());
        rusd_checked = true;
        if rusd_did_rpc {
            unsafe { *core::ptr::addr_of_mut!(DEFERRED_WORKER_PREFER_RUSD) = false };
            return DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire)
                || rusd_pending;
        }
    }
    let (roots_pending, released_gpu, roots_did_rpc) =
        retry_orphaned_roots_inner(node.as_deref_mut().map(|n| &mut n.gpu_nice));
    if let Some(gpu) = released_gpu {
        mark_deferred_rusd_confirmed_recovery(gpu);
    }
    if roots_did_rpc {
        unsafe { *core::ptr::addr_of_mut!(DEFERRED_WORKER_PREFER_RUSD) = true };
        return roots_pending
            || DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire);
    }
    let rusd_pending = if !rusd_checked
        && DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire)
    {
        let (pending, rusd_did_rpc) = retry_deferred_rusd_reconciles_locked(node);
        if rusd_did_rpc {
            unsafe { *core::ptr::addr_of_mut!(DEFERRED_WORKER_PREFER_RUSD) = false };
        }
        pending
    } else {
        DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire)
    };
    roots_pending || rusd_pending
}

/// Runs one bounded deferred retirement pass for orphaned pending/retired roots left behind by a
/// synchronous `close` timeout, and retries any deferred RUSD poll-mask reconciliation once the
/// timed-out GPU recovers. Returns `true` when another delayed pass should be scheduled.
#[inline(never)]
pub(crate) fn retry_orphaned_roots() -> bool {
    if !DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire)
        && !DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire)
    {
        return false;
    }
    crate::rmapi_node::with_locked_node(retry_orphaned_roots_with_node_locked)
}

/// A file was released: its clients go, in GSP-RM too.
#[inline(never)]
pub(crate) fn close(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    owner: u64,
) -> TimedOutGpus {
    let mut timed_out_gpus = TimedOutGpus::new();
    let mut unresolved_gpus = TimedOutGpus::new();
    while let Some(c) = table()
        .iter()
        .find(|e| e.used && e.class == CLASS_ROOT && e.retired.is_none() && e.owner == owner)
        .map(|e| e.client)
    {
        // One hook per client, not per attempt: it injects the interrupt that arrives
        // before this client's routing is touched, and a retry is the same teardown.
        #[cfg(test)]
        run_test_close_hook(c, false);
        let mut status = 0u32;
        for _ in 0..CLOSE_FREE_TRIES {
            let (st, attempted_rpc) =
                free_client_inner(gpu_nice, c, owner, Some(&mut timed_out_gpus));
            status = st;
            // `free_client_inner` keeps root/pending/retired mirrors only when a retry still has
            // something to free: firmware refusing the free leaves them, while a confirmed free
            // and an absent session drop them. Without any mirror (or if no RPC was attempted),
            // a retry can only repeat the host-side cleanup and report the same failure.
            if status == 0
                || !attempted_rpc
                || (find_owned_root_any(c, owner).is_none()
                    && find_owned_pending_root_any(c, owner).is_none()
                    && find_owned_retired_root_any(c, owner).is_none())
            {
                break;
            }
        }
        if status != 0 {
            trace(b"close: client free failed (client, status)\0", c, status, 0, 0);
            // The scope must be read before the mirrors go: once they are forgotten no
            // owner-scoped cleanup can name this client again, and the scheduler records it may
            // have left behind would then occupy their slots for the life of the machine.
            let (authorized, nauth) = authorized_gpus(c, owner);
            forget_client(c, owner);
            // The TSGs stay behind only when the firmware refused the free; a handle another
            // session reuses on another GPU keeps its records.
            gpu_nice.remove_client_scoped(c, Some(&authorized[..nauth]));
            for idx in 0..PENDING_ROOTS_CAP {
                let pr = pending_roots()[idx];
                if pr.used && !pr.orphaned && pr.client == c && pr.owner == owner {
                    pending_roots()[idx].orphaned = true;
                    unresolved_gpus.insert(pr.gpu);
                    gpu_nice.remove_client_scoped(c, Some(&[pr.gpu]));
                }
            }
            for i in 0..mirror_hi() {
                let rr = table()[i];
                if rr.used
                    && rr.class == CLASS_ROOT
                    && rr.retired.is_some()
                    && !rr.root_orphaned
                    && rr.client == c
                    && rr.owner == owner
                {
                    table()[i].root_orphaned = true;
                    unresolved_gpus.insert(rr.gpu);
                    gpu_nice.remove_client_scoped(c, Some(&[rr.gpu]));
                }
            }
        }
    }
    for idx in 0..PENDING_ROOTS_CAP {
        let pr = pending_roots()[idx];
        if !pr.used || pr.orphaned || pr.owner != owner {
            continue;
        }
        if !pr.from_free && has_retired_trees_of(pr.gpu, pr.client) {
            pending_roots()[idx].orphaned = true;
            unresolved_gpus.insert(pr.gpu);
            continue;
        }
        let Some(g) = ga10x::get(pr.gpu) else {
            if pr.from_free {
                drop_client(pr.gpu, pr.client);
                gpu_nice.remove_client_scoped(pr.client, Some(&[pr.gpu]));
            } else {
                clear_pending_root(idx);
            }
            continue;
        };
        if g.vf.owns_client_handle(pr.client) {
            continue;
        }
        if timed_out_gpus.contains(pr.gpu) {
            pending_roots()[idx].orphaned = true;
            unresolved_gpus.insert(pr.gpu);
            if pr.from_free {
                gpu_nice.remove_client_scoped(pr.client, Some(&[pr.gpu]));
            }
            continue;
        }
        let r = g.rm_free(pr.client, 0, pr.client);
        if pending_root_free_confirmed(r) {
            objs::client_free(g, pr.client);
            if pr.from_free {
                drop_client(pr.gpu, pr.client);
                notify_retired_backing_release();
                gpu_nice.remove_client_scoped(pr.client, Some(&[pr.gpu]));
            } else {
                clear_pending_root(idx);
            }
        } else {
            if is_root_free_timeout(r) {
                timed_out_gpus.insert(pr.gpu);
            }
            pending_roots()[idx].orphaned = true;
            unresolved_gpus.insert(pr.gpu);
            if pr.from_free {
                gpu_nice.remove_client_scoped(pr.client, Some(&[pr.gpu]));
            }
        }
    }
    for i in 0..mirror_hi() {
        let rr = table()[i];
        if !rr.used
            || rr.class != CLASS_ROOT
            || rr.retired.is_none()
            || rr.root_orphaned
            || rr.owner != owner
        {
            continue;
        }
        let Some(g) = ga10x::get(rr.gpu) else {
            drop_client(rr.gpu, rr.client);
            gpu_nice.remove_client_scoped(rr.client, Some(&[rr.gpu]));
            continue;
        };
        if g.vf.owns_client_handle(rr.client) {
            continue;
        }
        if timed_out_gpus.contains(rr.gpu) {
            table()[i].root_orphaned = true;
            unresolved_gpus.insert(rr.gpu);
            gpu_nice.remove_client_scoped(rr.client, Some(&[rr.gpu]));
            continue;
        }
        let r = g.rm_free(rr.client, 0, rr.client);
        if pending_root_free_confirmed(r) {
            objs::client_free(g, rr.client);
            drop_client(rr.gpu, rr.client);
            notify_retired_backing_release();
            gpu_nice.remove_client_scoped(rr.client, Some(&[rr.gpu]));
        } else {
            if is_root_free_timeout(r) {
                timed_out_gpus.insert(rr.gpu);
            }
            table()[i].root_orphaned = true;
            unresolved_gpus.insert(rr.gpu);
            gpu_nice.remove_client_scoped(rr.client, Some(&[rr.gpu]));
        }
    }
    let mut schedule_retry = false;
    for &gpu in &unresolved_gpus.gpus[..unresolved_gpus.len] {
        if has_retryable_orphaned_root(gpu) && arm_deferred_root_retry_with_followup(gpu, true) {
            schedule_retry = true;
        }
    }
    for &gpu in &timed_out_gpus.gpus[..timed_out_gpus.len] {
        clear_deferred_rusd_confirmed_recovery(gpu);
        if !unresolved_gpus.contains(gpu)
            && has_retryable_orphaned_root(gpu)
            && arm_deferred_root_retry_with_followup(gpu, true)
        {
            schedule_retry = true;
        }
    }
    if schedule_retry {
        crate::uvm_interface_ffi::schedule_retirement_retry(true);
    }
    timed_out_gpus
}

#[derive(Clone, Copy)]
struct SyncGpuDeviceCursor {
    used: bool,
    gpu: u32,
    cursor: usize,
}

const EMPTY_SYNC_GPU_DEVICE_CURSOR: SyncGpuDeviceCursor = SyncGpuDeviceCursor {
    used: false,
    gpu: 0,
    cursor: 0,
};

static mut SYNC_GPU_DEVICE_CURSORS: [SyncGpuDeviceCursor; ga10x::MAX_GPUS] =
    [EMPTY_SYNC_GPU_DEVICE_CURSOR; ga10x::MAX_GPUS];

fn sync_gpu_device_cursor(gpu: u32) -> usize {
    let slots = unsafe { &*core::ptr::addr_of!(SYNC_GPU_DEVICE_CURSORS) };
    slots
        .iter()
        .find(|s| s.used && s.gpu == gpu)
        .map_or(0, |s| s.cursor)
}

fn set_sync_gpu_device_cursor(gpu: u32, cursor: usize) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(SYNC_GPU_DEVICE_CURSORS) };
    if let Some(slot) = slots.iter_mut().find(|s| s.used && s.gpu == gpu) {
        slot.cursor = cursor;
        return;
    }
    if let Some(slot) = slots.iter_mut().find(|s| !s.used) {
        *slot = SyncGpuDeviceCursor {
            used: true,
            gpu,
            cursor,
        };
    }
}

fn clear_sync_gpu_device_cursor(gpu: u32) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(SYNC_GPU_DEVICE_CURSORS) };
    for slot in slots.iter_mut() {
        if slot.used && slot.gpu == gpu {
            *slot = EMPTY_SYNC_GPU_DEVICE_CURSOR;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyncGpuOutcome {
    pub(crate) released: bool,
    pub(crate) timed_out: bool,
}

/// The last device-file close of `gpu` (`gpu_release_with`): the mirrors of the objects nvdriver destroyed on its own
/// go, so a client reopening the GPU can use the same handles again, and every retired tree of the GPU gets its FREE
/// retried. A retired device's native object is already gone, so a native object under a reused handle never holds
/// back its retry. Returns whether a device/root tree GSP-RM confirmed freed went with its kernel-side state and
/// whether any synchronous FREE timed out on this GPU.
#[cfg(test)]
#[inline(never)]
pub(crate) fn sync_gpu(node: &mut Node, gpu: u32) -> SyncGpuOutcome {
    sync_gpu_with_timeout_exclusion(node, gpu, false)
}

/// Like [`sync_gpu`], carrying whether `gpu` already timed out during the same file-close
/// sequence (`already_timed_out`). When true, skips synchronous device/root FREE RPCs under
/// `nv_rs_rmapi_lock`, retires any remaining orphaned device mirrors locally, preserves
/// deferred root retry scheduling, and reports `timed_out: true` so RUSD reconciliation defers.
#[inline(never)]
pub(crate) fn sync_gpu_with_timeout_exclusion(
    node: &mut Node,
    gpu: u32,
    already_timed_out: bool,
) -> SyncGpuOutcome {
    let Some(g) = ga10x::get(gpu) else {
        return SyncGpuOutcome {
            released: false,
            timed_out: false,
        };
    };
    let mut released = false;
    let mut devices_released = false;
    let mut root_unblocked = false;
    let mut stopped = already_timed_out;
    let mut next_cursor_on_timeout: Option<usize> = None;
    let hi = mirror_hi();
    if hi == 0 {
        clear_sync_gpu_device_cursor(gpu);
    } else {
        let saved = sync_gpu_device_cursor(gpu);
        let start = if saved < hi { saved } else { 0 };
        for step in 0..hi {
            let i = (start + step) % hi;
            let m = table()[i];
            if m.is_device_of(gpu)
                && (m.retired.is_some() || node.classes.find(m.client, m.object).is_none())
            {
                if stopped {
                    // GSP-RM stopped answering: retire the remaining orphaned device without an RPC
                    // so owner-triggered ALLOC/DUP/FREE and the next last close can retry it.
                    mark_retiring(&mut node.gpu_nice, Some(&mut *g), m);
                    continue;
                }
                let r = free_device(&mut node.gpu_nice, g, m);
                let freed_dev = r.is_ok_and(gone_from_gsp_rm);
                devices_released |= freed_dev;
                released |= freed_dev;
                if m.retired.is_some()
                    && !freed_dev
                    && !leaves_retired(r)
                    && has_unblocked_deferred_orphaned_pending_root_on(g, gpu, m.client)
                {
                    root_unblocked = true;
                }
                if matches!(r, Err(crate::ga10x_gsp::ETIMEDOUT) | Ok(ST_TIMEOUT)) {
                    stopped = true;
                    next_cursor_on_timeout = Some((i + 1) % hi);
                }
            }
        }
        if let Some(next) = next_cursor_on_timeout {
            set_sync_gpu_device_cursor(gpu, next);
        } else if !already_timed_out {
            clear_sync_gpu_device_cursor(gpu);
        }
    }
    let queued_probe_target = deferred_root_retry_for(gpu).and_then(|slot| {
        if slot.probe {
            let entry_max = if slot.follow_up_after_cutoff {
                None
            } else {
                Some(DEFERRED_ROOT_RETRY_MAX)
            };
            next_eligible_pending_root_pos(g, gpu, slot.cursor, entry_max)
        } else {
            None
        }
    });
    let queued_followup_pending_target = deferred_root_retry_for(gpu).and_then(|slot| {
        if slot.cutoff_followup
            && (slot.followup_turn == FollowupTurn::PendingNext
                || (slot.followup_turn == FollowupTurn::PendingNextIfQuotaFull
                    && !has_fresh_pending_root_slot(gpu)))
        {
            let entry_max = if slot.remaining == 0 {
                Some(1)
            } else {
                Some(DEFERRED_ROOT_RETRY_MAX)
            };
            let probe_cursor = deferred_root_probe_cursor(deferred_root_probe_cooldown_for(gpu));
            next_eligible_pending_root_pos(g, gpu, probe_cursor, entry_max)
        } else {
            None
        }
    });
    let queued_followup_overflow_target = deferred_root_retry_for(gpu).and_then(|slot| {
        if !slot.probe && slot.cutoff_followup {
            let overflow_cursor = slot.overflow_cursor?;
            let entry_max = if slot.remaining == 0 {
                Some(1)
            } else {
                Some(DEFERRED_ROOT_RETRY_MAX)
            };
            next_eligible_overflow_root_pos(g, gpu, overflow_cursor, entry_max)
        } else {
            None
        }
    });
    let mut root_cursor = deferred_root_cursor(gpu);
    let mut roots_released = false;
    let mut swept_pos = None;
    let swept_roots = !stopped;
    if swept_roots {
        let (freed_root, roots_stopped, attempted_pos, _) = sweep_orphaned_roots(
            g,
            gpu,
            Some(&mut node.gpu_nice),
            &mut root_cursor,
            None,
            OrphanRootSweepScope::All,
        );
        roots_released = freed_root;
        released |= roots_released;
        stopped |= roots_stopped;
        swept_pos = attempted_pos;
    }
    if stopped {
        clear_deferred_rusd_confirmed_recovery(gpu);
    }
    let retry_limit = if roots_released {
        None
    } else {
        Some(DEFERRED_ROOT_RETRY_MAX)
    };
    if has_deferred_retryable_orphaned_root_for(g, gpu, retry_limit) {
        let active_slot = deferred_root_retry_for(gpu);
        if roots_released {
            let active_window_covers_survivor = active_slot.is_some_and(|slot| {
                !slot.probe
                    && slot.not_before_ns == 0
                    && slot.remaining > 0
                    && has_deferred_retryable_orphaned_root_for(
                        g,
                        gpu,
                        Some(DEFERRED_ROOT_RETRY_MAX),
                    )
            });
            if !active_window_covers_survivor {
                clear_deferred_root_retry(gpu);
            }
            let armed = arm_deferred_root_retry(gpu);
            set_deferred_root_cursor(gpu, root_cursor);
            if armed {
                crate::uvm_interface_ffi::schedule_retirement_retry(true);
            }
        } else if let Some(slot) = active_slot {
            if slot.not_before_ns == 0
                && (!slot.probe
                    || devices_released
                    || root_unblocked
                    || has_fresh_pending_root_slot(gpu)
                    || has_deferred_retryable_orphaned_overflow_root_for(g, gpu, retry_limit))
            {
                let _ = arm_deferred_root_retry(gpu);
                if swept_roots {
                    set_deferred_root_cursor(gpu, root_cursor);
                    if let Some(pos) = swept_pos {
                        if queued_followup_pending_target == Some(pos) {
                            set_deferred_root_probe_cursor(gpu, (pos + 1) % PENDING_ROOTS_CAP);
                        }
                        if queued_followup_overflow_target == Some(pos) {
                            let hi = mirror_hi();
                            if hi > 0 && pos >= PENDING_ROOTS_CAP {
                                set_deferred_root_overflow_cursor(
                                    gpu,
                                    PENDING_ROOTS_CAP + ((pos - PENDING_ROOTS_CAP + 1) % hi),
                                );
                            }
                        }
                    }
                }
            } else if slot.probe {
                // Keep the single-pass probe bound, but keep this queued recovery independent of
                // later quota relief so opening a pending-root slot cannot drop last-close work.
                clear_deferred_root_probe_quota_cancel(gpu);
                if swept_roots {
                    set_deferred_root_cursor(gpu, root_cursor);
                    if let Some(pos) = swept_pos
                        && queued_probe_target == Some(pos)
                    {
                        set_deferred_root_probe_slot_cursor(gpu, (pos + 1) % PENDING_ROOTS_CAP);
                    }
                }
            } else if swept_roots {
                set_deferred_root_cursor(gpu, root_cursor);
                if let Some(pos) = swept_pos {
                    if queued_followup_pending_target == Some(pos) {
                        set_deferred_root_probe_cursor(gpu, (pos + 1) % PENDING_ROOTS_CAP);
                    }
                    if queued_followup_overflow_target == Some(pos) {
                        let hi = mirror_hi();
                        if hi > 0 && pos >= PENDING_ROOTS_CAP {
                            set_deferred_root_overflow_cursor(
                                gpu,
                                PENDING_ROOTS_CAP + ((pos - PENDING_ROOTS_CAP + 1) % hi),
                            );
                        }
                    }
                }
            }
            crate::uvm_interface_ffi::schedule_retirement_retry(true);
        } else if deferred_root_cooldown_active(gpu) {
            if devices_released || root_unblocked {
                let ready_at_ns = deferred_root_probe_cooldown_for(gpu)
                    .and_then(|cd| cd.disarmed_at_ns)
                    .map_or(0, |t| t.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS));
                let armed = arm_deferred_root_retry_after(gpu, ready_at_ns);
                if swept_roots {
                    set_deferred_root_cursor(gpu, root_cursor);
                }
                if armed {
                    crate::uvm_interface_ffi::schedule_retirement_retry(true);
                }
            } else if swept_roots {
                set_deferred_root_cursor(gpu, root_cursor);
            }
        } else {
            let armed = arm_deferred_root_retry(gpu);
            if swept_roots {
                set_deferred_root_cursor(gpu, root_cursor);
            }
            if armed {
                crate::uvm_interface_ffi::schedule_retirement_retry(true);
            }
        }
    } else {
        clear_deferred_root_retry(gpu);
        if has_deferred_retryable_orphaned_root_for(g, gpu, None) {
            if swept_roots {
                set_deferred_root_cursor(gpu, root_cursor);
            }
        } else {
            clear_deferred_root_probe_cooldown(gpu);
        }
    }
    SyncGpuOutcome {
        released,
        timed_out: stopped,
    }
}

// ---- RM events (GA10x and GV100) ----

/// Evaluates active `0x00da` semaphore surface waiters under `nv_rs_rmapi_lock`, queuing any
/// satisfied kernel callbacks (`NVOS10_EVENT_KERNEL_CALLBACK_EX`) onto the GPU's deferred ring
/// and posting any satisfied userspace OS-event FDs. Returns `(fired_any, still_waiting)`.
#[inline(never)]
fn poll_semsurf_waiters_and_queue(
    node: &mut Node,
    engine: &mut dyn Engine,
    gpu_filter: Option<u32>,
    remaining: &mut usize,
) -> (bool, bool) {
    let mut fired_any = false;
    let mut mm_pending = false;
    for _pass in 0..8 {
        let (mm_sig, pend) = pump_all_mem_mappers(node, engine, gpu_filter, remaining);
        mm_pending = pend;
        let mut pass_fired = false;
        loop {
            let mut min_free = 8usize;
            ga10x::each_active(|g| {
                if gpu_filter.is_none_or(|id| id == g.gpu_id) {
                    min_free = min_free.min(g.ev.kcb_free_slots());
                }
            });
            if min_free == 0 {
                break;
            }
            let mut batch = [nv_rs_core::rmapi::gpu::FiredSemWaiter::default(); 8];
            let cap = min_free.min(batch.len());
            let n = node.classes.poll_semsurf_waiters(
                gpu_filter,
                &mut crate::rmapi_node::memory_os::KernelOs,
                &mut batch[..cap],
            );
            if n == 0 {
                break;
            }
            fired_any = true;
            pass_fired = true;
            for f in &batch[..n] {
                if f.callback_fn != 0 {
                    if let Some(g) = ga10x::get(f.gpu) {
                        let _ = g.ev.queue_kernel_cb(crate::ga10x_events::PendingKernelCb {
                            client: f.client,
                            class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX,
                            h_event: f.handle,
                            data: 0,
                            status: 0,
                            callback_fn: f.callback_fn,
                            callback_arg: f.callback_arg,
                            ev_data: [0, 0],
                            ev_data_words: 0,
                        });
                    }
                } else if f.os_file != 0 {
                    unsafe { nv_rs_rmapi_file_post(f.os_file) };
                }
            }
            if n < cap {
                break;
            }
        }
        if !mm_sig && !pass_fired {
            break;
        }
    }
    if mm_pending {
        mm_pending = rearm_mem_mapper_thresholds(node);
    }
    (fired_any, node.classes.has_semsurf_waiters() || mm_pending)
}

#[inline(never)]
fn rearm_mem_mapper_thresholds(node: &mut Node) -> bool {
    let mut pending = false;
    for i in 0..MAX_MEM_MAPPERS {
        let mm = mem_mappers()[i];
        if !mm.used || (mm.queue.q_head == 0 && !mm.notification_pending) {
            continue;
        }
        if mm.queue.q_head == 0 {
            pending = true;
            continue;
        }
        let Some(&op) = mm.queue.peek(mm_pool()) else {
            continue;
        };
        if op.op_type == 3 {
            if let Err(st) = verify_mem_mapper_op(node, mm, &op) {
                fail_mem_mapper(i, st);
                pending |= publish_mem_mapper_failure(node, i);
                continue;
            }
            if let Some((rec, slots)) = mem_mapper_semsurf(node, mm.client, mm.h_semsurf) {
                let sem_idx = u64::from(op.h_virt);
                if sem_idx < slots {
                    let st = node.classes.lower_semsurf_threshold(
                        &rec,
                        sem_idx,
                        op.virt_off,
                        &mut crate::rmapi_node::memory_os::KernelOs,
                    );
                    if st != nv_rs_core::rmapi::status::OK && st.0 != ST_BUSY_RETRY {
                        fail_mem_mapper(i, st.0);
                        pending |= publish_mem_mapper_failure(node, i);
                        continue;
                    }
                }
            }
        }
        pending = true;
    }
    pending
}

/// The deferred retry of RM events (rmapi_node.c's work item, under the RM API node's lock): what the IRQ threads
/// could not post because the node stayed busy is posted now. Snapshots any pending modeset IRQ work into
/// `modeset_out[..modeset_cap]` for dispatch after `nv_rs_rmapi_lock` is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_retry(
    node: *mut core::ffi::c_void,
    modeset_out: *mut crate::ga10x_events::PendingModeset,
    modeset_cap: u32,
) -> u32 {
    let out_slice = if !modeset_out.is_null() && modeset_cap != 0 {
        unsafe { core::slice::from_raw_parts_mut(modeset_out, modeset_cap as usize) }
    } else {
        &mut []
    };
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    let still_waiting = if !node.is_null() {
        let node = unsafe { &mut *(node as *mut Node) };
        node.classes
            .channels
            .retry_xid_notifications(&mut crate::rmapi_node::memory_os::KernelOs);
        let (_, waiting) = unsafe {
            crate::rmapi_node::with_live_engines_locked(|engine| {
                poll_semsurf_waiters_and_queue(node, engine, None, &mut remaining)
            })
        };
        #[cfg(not(nv_rs_edu_guest))]
        sync_fast_nonstall_table(node);
        waiting
    } else {
        false
    };
    let count = crate::ga10x_events::retry(
        |gpu, mask| {
            unsafe { gpu_events(node, gpu, mask, &mut remaining) };
        },
        out_slice,
    ) as u32;
    if still_waiting {
        unsafe extern "C" {
            fn nv_rs_rmapi_engine_events_later();
        }
        unsafe { nv_rs_rmapi_engine_events_later() };
    }
    count
}

/// Dispatches any deferred `0x78`/`0x7e` kernel callbacks queued while holding `nv_rs_rmapi_lock`
/// (e.g. immediately satisfied `NV_SEMAPHORE_SURFACE` waiters).
///
/// # Safety
/// Caller MUST NOT hold `nv_rs_rmapi_lock`, `nv_rs_rm_api_lock`, or `nvidia-modeset.ko` locks.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_dispatch_pending_kcbs() {
    ga10x::each_active(|g| {
        if g.ev.has_pending_kcb() {
            g.ev.dispatch_kernel_cbs();
        }
    });
}

/// Dispatches snapshotted modeset VBLANK/hotplug work outside `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_dispatch_modeset(
    modeset: *const crate::ga10x_events::PendingModeset,
    count: u32,
) {
    if modeset.is_null() || count == 0 {
        return;
    }
    let slice = unsafe { core::slice::from_raw_parts(modeset, count as usize) };
    for &pm in slice {
        crate::ga10x_events::dispatch_one_modeset(pm);
    }
}

/// The interrupts of nvdriver's GPU `gpu` whose slots are in `mask` happened:
/// - Non-stall engine slots (GR0, CE0..9): every OS-event file registered for one of them on a subdevice of `gpu` is
///   posted (`engineNonStallIntrNotify` -> `nv_post_event`: dataless, the file's poll reports it).
/// - GSP stall slot (`SLOT_GSP`): drains GSP-RM's async MSGQ (`EVENT_POST_EVENT` `0x1003`), queuing hotplug masks
///   for post-lock modeset dispatch and waking matching RM OS-event FDs.
/// Returns the number of non-stall events registered on the GPU for any slot. Runs under the RM API node's lock
/// (`rmapi_node.c` `nv_rs_rmapi_engine_events`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
) -> u32 {
    let mut remaining = MAX_MM_OPS_PER_DRAIN;
    unsafe { gpu_events(node, gpu, mask, &mut remaining) }
}

unsafe fn gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
    remaining: &mut usize,
) -> u32 {
    unsafe {
        if node.is_null() {
            return 0;
        }
        let node = &mut *(node as *mut Node);
        let (_, still_waiting) = crate::rmapi_node::with_live_engines_locked(|engine| {
            poll_semsurf_waiters_and_queue(node, engine, Some(gpu), remaining)
        });
        #[cfg(not(nv_rs_edu_guest))]
        sync_fast_nonstall_table(node);
        if still_waiting {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            nv_rs_rmapi_engine_events_later();
        }
        let events = &node.classes.events;
        let mut kcb_ring_full = false;
        if let Some(g) = ga10x::get(gpu) {
            if mask & (1 << crate::ga10x_events::SLOT_GSP) != 0 {
                let _ = g.drain_gsp_msgq();
            }
            kcb_ring_full = !flush_deferred_kcbs(g, gpu);
            while !kcb_ring_full {
                let Some(pe) = g.take_gsp_posted_event() else {
                    break;
                };
                let idx = pe.notify_index & 0xffff;
                // NV2080_NOTIFIERS_HOTPLUG (0x70) or explicit plug/unplug display masks.
                if idx == 0x70 || pe.plug_mask != 0 || pe.unplug_mask != 0 {
                    g.ev.queue_hotplug(pe.plug_mask, pe.unplug_mask);
                }
                let _ = (pe.data, pe.info16, pe.notify_list);
                for e in events.events.iter().flatten() {
                    // `gpu`'s GSP-RM posted the record, so only an event on `gpu` is its target. The same
                    // (hClient, hEvent) can name another owner's event on another GPU: a client whose free
                    // this GSP-RM refused keeps its firmware events (and their posts) after `close` forgets
                    // it, and its handles are free for reuse.
                    let on_gpu = e.gpu_id == gpu && e.client == pe.client;
                    let exact = on_gpu && pe.event != 0 && e.handle == pe.event;
                    let by_idx = on_gpu && pe.event == 0 && (e.notify_index & 0xffff) == idx;
                    if exact || by_idx {
                        if e.callback_fn != 0 {
                            let ev_words = if pe.plug_mask != 0 || pe.unplug_mask != 0 {
                                2
                            } else {
                                0
                            };
                            let cb = crate::ga10x_events::PendingKernelCb {
                                client: e.client,
                                class: e.class,
                                h_event: e.handle,
                                data: pe.data,
                                status: pe.status,
                                callback_fn: e.callback_fn,
                                callback_arg: e.callback_arg,
                                ev_data: [pe.plug_mask, pe.unplug_mask],
                                ev_data_words: ev_words,
                            };
                            if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                crate::ga10x_gsp::error(
                                    g.pci,
                                    b"kcb: deferred table full (gpu, client, event, status)\0",
                                    u64::from(gpu),
                                    u64::from(e.client),
                                    u64::from(e.handle),
                                    u64::from(pe.status),
                                );
                            }
                        } else if let Some(os) =
                            events.os.iter().flatten().find(|o| o.serial == e.record)
                        {
                            nv_rs_rmapi_file_post(os.file);
                        }
                    }
                }
            }
            if mask & (1 << crate::ga10x_events::SLOT_DISP) != 0 {
                let awaken_win = g.ev.take_awaken_win();
                let awaken_core = g.ev.take_awaken_core();
                let win_sem = g.ev.take_win_sem();
                let mut rg_sem = [0u32; 4];
                let mut any_rg_sem = false;
                for head in 0..4 {
                    rg_sem[head] = g.ev.take_rg_sem(head);
                    if rg_sem[head] != 0 {
                        any_rg_sem = true;
                    }
                }
                if awaken_win != 0 || awaken_core != 0 || win_sem != 0 || any_rg_sem {
                    let mut requeue_disp = false;
                    for e in events.events.iter().flatten() {
                        let nidx = e.notify_index & 0xffff;
                        if e.gpu_id != gpu || nidx > 2 {
                            continue;
                        }
                        let Some(m_src) = find(e.client, e.source) else {
                            continue;
                        };
                        if m_src.gpu != gpu {
                            continue;
                        }
                        let src_inst = node
                            .classes
                            .find(e.client, e.source)
                            .map_or(0, |en| en.instance);
                        let is_win = matches!(
                            m_src.class,
                            0xc37e | 0xc57e | 0xc67e | 0xc97e | 0xca7e | 0xcb7e
                        );
                        let is_core = matches!(
                            m_src.class,
                            0xc37d | 0xc57d | 0xc67d | 0xc77d | 0xc97d | 0xca7d | 0xcb7d
                        );
                        let is_disp_obj = matches!(
                            m_src.class,
                            0xc370 | 0xc570 | 0xc670 | 0xc770 | 0xc970 | 0xca70 | 0xcb70
                        );
                        let win_hit =
                            is_win && src_inst < 32 && (awaken_win & (1 << src_inst)) != 0;
                        let core_hit = is_core && awaken_core != 0;
                        let awaken_hit = nidx == 0 && (win_hit || core_hit);
                        if awaken_hit {
                            if e.callback_fn != 0 {
                                let cb = crate::ga10x_events::PendingKernelCb {
                                    client: e.client,
                                    class: e.class,
                                    h_event: e.handle,
                                    data: 0,
                                    status: 0,
                                    callback_fn: e.callback_fn,
                                    callback_arg: e.callback_arg,
                                    ev_data: [0, 0],
                                    ev_data_words: 0,
                                };
                                if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                    if win_hit {
                                        g.ev.requeue_awaken_win(1 << src_inst);
                                    }
                                    if core_hit {
                                        g.ev.requeue_awaken_core(awaken_core);
                                    }
                                    requeue_disp = true;
                                }
                            } else if let Some(os) =
                                events.os.iter().flatten().find(|o| o.serial == e.record)
                            {
                                nv_rs_rmapi_file_post(os.file);
                            }
                        }
                        if is_disp_obj && win_sem != 0 && nidx == 2 {
                            if e.callback_fn != 0 {
                                let cb = crate::ga10x_events::PendingKernelCb {
                                    client: e.client,
                                    class: e.class,
                                    h_event: e.handle,
                                    data: 0,
                                    status: 0,
                                    callback_fn: e.callback_fn,
                                    callback_arg: e.callback_arg,
                                    ev_data: [win_sem, 0],
                                    ev_data_words: 1,
                                };
                                if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                    g.ev.requeue_win_sem(win_sem);
                                    requeue_disp = true;
                                }
                            } else if let Some(os) =
                                events.os.iter().flatten().find(|o| o.serial == e.record)
                            {
                                nv_rs_rmapi_file_post(os.file);
                            }
                        }
                        if is_disp_obj && any_rg_sem && nidx == 1 {
                            for (head, &sem_bits) in rg_sem.iter().enumerate() {
                                if sem_bits == 0 {
                                    continue;
                                }
                                for sem_idx in 0..6u32 {
                                    if (sem_bits & (1 << sem_idx)) == 0 {
                                        continue;
                                    }
                                    if e.callback_fn != 0 {
                                        let cb = crate::ga10x_events::PendingKernelCb {
                                            client: e.client,
                                            class: e.class,
                                            h_event: e.handle,
                                            data: 0,
                                            status: 0,
                                            callback_fn: e.callback_fn,
                                            callback_arg: e.callback_arg,
                                            ev_data: [head as u32, sem_idx],
                                            ev_data_words: 2,
                                        };
                                        if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                                            g.ev.requeue_rg_sem(head, 1 << sem_idx);
                                            requeue_disp = true;
                                        }
                                    } else if let Some(os) =
                                        events.os.iter().flatten().find(|o| o.serial == e.record)
                                    {
                                        nv_rs_rmapi_file_post(os.file);
                                    }
                                }
                            }
                        }
                    }
                    if requeue_disp {
                        g.ev.requeue_pending(1 << crate::ga10x_events::SLOT_DISP);
                    }
                }
            }
        }
        let engine_nonstall_mask = mask
            & !((1u32 << crate::ga10x_events::SLOT_GSP) | (1u32 << crate::ga10x_events::SLOT_DISP));
        let unposted_os_mask = take_unposted_nonstall_os_mask(gpu, engine_nonstall_mask);
        let mut registered = 0u32;
        for e in events.events.iter().flatten() {
            if e.gpu_id != gpu {
                continue;
            }
            let Some(slot_mask) = active_nonstall_slot_mask(e) else {
                continue;
            };
            registered += 1;
            let fired_bits = mask & slot_mask;
            if fired_bits == 0 {
                continue;
            }
            if e.callback_fn != 0 {
                if let Some(g) = ga10x::get(gpu) {
                    let cb = crate::ga10x_events::PendingKernelCb {
                        client: e.client,
                        class: e.class,
                        h_event: e.handle,
                        data: 0,
                        status: 0,
                        callback_fn: e.callback_fn,
                        callback_arg: e.callback_arg,
                        ev_data: [0, 0],
                        ev_data_words: 0,
                    };
                    if !queue_or_defer_kcb(g, gpu, cb, &mut kcb_ring_full) {
                        g.ev.requeue_pending(fired_bits);
                    }
                }
            } else if (fired_bits & unposted_os_mask) != 0 {
                if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
                    nv_rs_rmapi_file_post(os.file);
                }
            }
        }
        if kcb_ring_full {
            unsafe extern "C" {
                fn nv_rs_rmapi_engine_events_later();
            }
            nv_rs_rmapi_engine_events_later();
        }
        registered
    }
}

// ---- for nvdriver's UVM node (/dev/nvidia-rs-uvm) on a GA10x GPU ----

#[inline]
fn mirror_matches_channel_identity(m: &Mirror, gpu_id: Option<u32>, instance_id: u64) -> bool {
    gpu_id.is_none_or(|gpu| m.gpu == gpu) && (instance_id == 0 || m.instance_id == instance_id)
}

/// UVM stops a channel (`stop_channel_context`, before it unmaps the channel's buffers): a GA10x channel lives in
/// GSP-RM, so the stop and the eviction of its GR context go there. `None`: not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_stop_channel(
    client: u32,
    handle: u32,
    gpu_id: Option<u32>,
    instance_id: u64,
    immediate: bool,
) -> Option<nv_rs_core::uvm::channel_stop::ChannelStop> {
    use nv_rs_core::uvm::channel_stop::ChannelStop;
    // A retired channel mirror belongs to a device whose FREE was unconfirmed: GSP-RM may still
    // run that channel even though live lookups hide retired mirrors. Keep the stop unconfirmed
    // only for a retired mirror matching the registered channel's GPU and RM instance identity, so
    // an unrelated retired channel (on another GPU or an earlier handle instance) cannot poison a
    // confirmed stop of a live channel.
    let has_retired_channel = mirrors_of(client, handle).any(|(_, m)| {
        m.retired.is_some()
            && is_gsp_channel_class(m.class)
            && mirror_matches_channel_identity(&m, gpu_id, instance_id)
    });
    if let Some(m) = find(client, handle).filter(|m| {
        is_gsp_channel_class(m.class) && mirror_matches_channel_identity(m, gpu_id, instance_id)
    }) && let Some(g) = ga10x::get(m.gpu)
    {
        let sub = subdevice_of(client, m.gpu).unwrap_or(0);
        let stop = objs::stop_channel(g, client, sub, handle, immediate);
        return Some(if has_retired_channel {
            ChannelStop::Unconfirmed
        } else {
            stop
        });
    }
    if has_retired_channel {
        return Some(ChannelStop::Unconfirmed);
    }
    None
}

/// True when `gpu` is a Turing–Blackwell GPU run by GSP-RM.
pub(crate) fn ga10x_gpu(gpu: u32) -> bool {
    ga10x::is_ga10x(gpu) || crate::gsp_bringup::has_active_session(gpu)
}

/// True when `root` is a live kernel-managed VA-space PD3 root owned by GA10x GPU `gpu`.
pub(crate) fn ga10x_has_vas_root(gpu: u32, root: u64) -> bool {
    if root == 0 {
        return false;
    }
    ga10x::get(gpu).is_some_and(|g| objs::has_vas_root(g, root))
}

/// True when the specific GA10x address space `(gpu, root, space_id)` may still have active
/// page-table entries or unretired TLB state. Returns `false` once the owning VA space has been
/// confirmed torn down and flushed/invalidated by `vas_release` (even if `root` was later
/// recycled for another client under a new `space_id`).
pub(crate) fn ga10x_space_active(gpu: u32, root: u64, space_id: u64) -> bool {
    let Some(g) = ga10x::get(gpu) else {
        return crate::gsp_bringup::has_active_session(gpu);
    };
    if root == 0 {
        return objs::has_any_device_default_vas(g);
    }
    objs::has_vas_root_for_space(g, root, space_id)
        || objs::is_vas_space_unretired(g, root, space_id)
}

pub(crate) fn ga10x_space_retired(gpu: u32, root: u64, space_id: u64) -> bool {
    ga10x::get(gpu).is_some_and(|g| objs::has_retired_vas(g, root, space_id))
}

/// Retires `[va, va + size)` from a GA10x kernel-managed PD3 `root` bound to `space_id` and
/// flushes FB + TLB (optionally restoring `SPARSE_PTE` when `restore_sparse` is true).
/// Returns `None` if `gpu` is not an active GA10x GPU owning `(root, space_id)` (never touching
/// a recycled root owned by a different client's `space_id`). If `(root, space_id)` was
/// quarantined after a failed `vas_release` invalidation, retries FB flush + TLB invalidation.
pub(crate) fn ga10x_unmap_root(
    gpu: u32,
    root: u64,
    space_id: u64,
    va: u64,
    size: u64,
    restore_sparse: bool,
) -> Option<nv_rs_abi::NvStatus> {
    if root == 0 || size == 0 {
        return None;
    }
    let g = ga10x::get(gpu)?;
    if objs::has_vas_root_for_space(g, root, space_id) {
        if !restore_sparse {
            // Final teardown/invalidation (including sparse reservation retirement when
            // `pre_free_virtual_sparse` was bypassed): clear any sparse PD1/PD0 directory entries
            // as well as 2 MiB / 64 KiB / 4 KiB leaf PTEs covering `[va, va + size)`.
            if g.mem.unsparsify_range(root, va, size).is_err() {
                let _ = g.mem.fb_flush();
                let _ = g.mem.tlb_invalidate(root);
                return Some(nv_rs_core::rmapi::status::NO_MEMORY);
            }
        } else {
            let total_pages = size.div_ceil(0x1000);
            const MAX_UNMAP_CHUNK: u64 = 0x10_0000;
            let mut done = 0u64;
            while done < total_pages {
                let chunk = (total_pages - done).min(MAX_UNMAP_CHUNK);
                let cur_va = va + (done << 12);
                if g.mem.unmap4k_range_opt(root, cur_va, chunk, true).is_err() {
                    let _ = g.mem.fb_flush();
                    let _ = g.mem.tlb_invalidate(root);
                    return Some(nv_rs_core::rmapi::status::NO_MEMORY);
                }
                done += chunk;
            }
        }
        if g.mem.fb_flush().is_err() || g.mem.tlb_invalidate(root).is_err() {
            return Some(nv_rs_core::rmapi::status::TIMEOUT);
        }
        return Some(nv_rs_core::rmapi::status::OK);
    }
    if let Some(retired) = objs::retry_unretired_vas(g, root, space_id) {
        return Some(if retired {
            nv_rs_core::rmapi::status::OK
        } else {
            nv_rs_core::rmapi::status::TIMEOUT
        });
    }
    None
}

/// Handles `LiveEnginePool::unmap_default_vram_checked` for a GA10x GPU when `space_pdb == 0`.
/// Every live GA10x default-VAS mapping binds its `(root, space_id)` in `post_map_memory_dma`
/// and routes through `ga10x_unmap_root`; this confirms `OK` when no device default VA spaces
/// exist (or after retiring any quarantined VAS) and fails closed otherwise.
pub(crate) fn ga10x_unmap_default_root(
    gpu: u32,
    _va: u64,
    size: u64,
    _restore_sparse: bool,
) -> Option<nv_rs_abi::NvStatus> {
    if size == 0 {
        return Some(nv_rs_core::rmapi::status::OK);
    }
    let Some(g) = ga10x::get(gpu) else {
        if !crate::gsp_bringup::has_active_session(gpu) {
            return Some(nv_rs_core::rmapi::status::OK);
        }
        return None;
    };
    if !objs::has_any_device_default_vas(g) {
        return Some(nv_rs_core::rmapi::status::OK);
    }
    if let Some(retired) = objs::retry_unretired_vas(g, 0, 0) {
        if retired && !objs::has_any_device_default_vas(g) {
            return Some(nv_rs_core::rmapi::status::OK);
        }
        if !retired {
            return Some(nv_rs_core::rmapi::status::TIMEOUT);
        }
    }
    None
}

/// A leaf PTE for a GA10x GPU: the Volta kinds UVM uses mapped to Ampere's (GENERIC_16BX2 0xfe -> GENERIC_MEMORY 0x06,
/// SMSKED_MESSAGE 0xca -> 0x0f; NVIDIA's Ampere `dev_mmu.h`), and from Hopper on (`v3`, [`mmu_v3`]) in MMU format
/// version 3. It reads no GPU state: the UVM page tree, also under `.mmap` without the RM API lock, passes what it
/// learned of the GPU ([`ga10x_gpu`]) when it was made.
pub(crate) fn ga10x_kind(pte: u64, v3: bool) -> u64 {
    if pte & 1 == 0 {
        return pte;
    }
    let kind = match (pte >> 56) & 0xff {
        0xfe => 0x06,
        0xca => 0x0f,
        k => k,
    };
    let pte = (pte & !(0xffu64 << 56)) | (kind << 56);
    if v3 {
        nv_rs_core::uvm::mmu_v3::from_v2_pte(pte)
    } else {
        pte
    }
}

/// Whether `gpu` is run by GSP-RM and its page tables are MMU format version 3 (Hopper and later).
pub(crate) fn mmu_v3(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| g.mem.v3)
}

/// Where the doorbell page is in `gpu`'s BAR1. `None`: only in BAR0 (before Hopper).
pub(crate) fn bar1_doorbell(gpu: u32) -> Option<u64> {
    ga10x::get(gpu)
        .map(|g| g.mem.bar1_doorbell)
        .filter(|d| *d != 0)
}

/// Zeroes newly allocated video memory of a GA10x GPU. `None`: not one.
pub(crate) fn zero_video(gpu: u32, phys: u64, bytes: u64) -> Option<bool> {
    ga10x::get(gpu).map(|g| crate::ga10x_scrub::zero_vram(g, phys, bytes).is_ok())
}

/// CE scrubber is up and may own scrub-on-free. `false` for a non-GA10x gpu.
pub(crate) fn scrub_active(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::is_active(g))
}

pub(crate) fn scrub_submit(gpu: u32, base: u64, bytes: u64) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::submit_range(g, base, bytes).is_ok())
}

/// CPU-zero of a range the CE did not finish. `None`: not a GSP-RM gpu.
pub(crate) fn scrub_sync_zero(gpu: u32, phys: u64, bytes: u64) -> Option<bool> {
    ga10x::get(gpu).map(|g| crate::ga10x_scrub::sync_zero_vram(g, phys, bytes).is_ok())
}

/// New scrub channel after a clean stop. False when the old client is still live.
pub(crate) fn scrub_rearm(gpu: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::rearm(g))
}

/// Semaphore value after draining the GSP queue. `None` when the channel is not active,
/// the read failed, or an RC is pending. `None` is not seq 0.
pub(crate) fn scrub_sample(gpu: u32) -> Option<u32> {
    ga10x::get(gpu).and_then(|g| crate::ga10x_scrub::sample(g))
}

/// `Some(clean)` when a scrub-channel fault or an earlier retire still needs the RM node.
pub(crate) fn scrub_take_fault(gpu: u32) -> Option<bool> {
    ga10x::get(gpu).and_then(|g| crate::ga10x_scrub::take_fault(g))
}

pub(crate) fn scrub_retired_clean(gpu: u32) -> bool {
    ga10x::get(gpu)
        .map(|g| crate::ga10x_scrub::retired_clean(g))
        .unwrap_or(true)
}

pub(crate) fn scrub_wait(gpu: u32, seq: u32) -> bool {
    ga10x::get(gpu).is_some_and(|g| crate::ga10x_scrub::wait(g, seq).is_ok())
}

pub(crate) fn scrub_chunks() -> usize {
    crate::ga10x_scrub::noted_len()
}

pub(crate) fn scrub_chunk(index: usize) -> (u64, u64, u32) {
    crate::ga10x_scrub::noted_chunk(index)
}

pub(crate) fn scrub_retire(gpu: u32) {
    if let Some(g) = ga10x::get(gpu) {
        crate::ga10x_scrub::fail(g);
    }
}

/// TLB invalidate of a GA10x GPU (all PDBs), after the posted BAR1 writes of video memory page tables are drained.
/// `None`: not one; `Some(false)`: the flush or the invalidate timed out.
pub(crate) fn ga10x_flush(gpu: u32) -> Option<bool> {
    let g = ga10x::get(gpu)?;
    let ok = g.mem.fb_flush().is_ok() & g.mem.tlb_invalidate(0).is_ok();
    if !ok {
        crate::ga10x_gsp::error(g.pci, b"FB flush or TLB invalidate timed out\0", 0, 0, 0, 0);
    }
    Some(ok)
}

/// Flushes MMU TLBs on every active GSP-RM GPU (for broadcast `gpu_id == 0` flushes on
/// pure GSP-RM or mixed Pre-GSP + GSP-RM hosts, #127). Returns whether there was such a GPU
/// and whether every invalidate completed.
pub(crate) fn ga10x_flush_all() -> (bool, bool) {
    let mut issued = false;
    let mut completed = true;
    ga10x::each_active(|g| {
        issued = true;
        if !(g.mem.fb_flush().is_ok() & g.mem.tlb_invalidate(0).is_ok()) {
            completed = false;
            crate::ga10x_gsp::error(g.pci, b"FB flush or TLB invalidate timed out\0", 0, 0, 0, 0);
        }
    });
    (issued, completed)
}

pub(crate) fn ga10x_page_directory_target(client: u32, vas: u32) -> Option<(u32, u32)> {
    let m = find(client, vas)?;
    if m.class != 0x90f1 {
        return None;
    }
    let parent = find(client, m.parent)?;
    let device = if parent.class == 0x2080 { parent.parent } else { parent.object };
    Some((m.gpu, device))
}

pub(crate) use crate::ga10x_mem::PtWindow;

/// A zeroed 4 KiB UVM page table in `gpu`'s kernel-side video memory ([`nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem`]),
/// the [`uvm_pt_generation`] of the allocator it came from, and the BAR1 window the tree writes it through
/// ([`uvm_pt_wr64`], also under `.mmap` without this lock). `None`: `option_sys`, not a GA10x GPU, no BAR1
/// write-combined window, or past half the area. The caller holds the RM API node's lock.
pub(crate) fn uvm_pt_alloc(gpu: u32, option_sys: bool) -> Option<(u64, u32, PtWindow)> {
    let g = ga10x::get(gpu)?;
    let area = g.mem.int_top - g.mem.int_floor;
    let window = g.mem.pt_window();
    if !nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem(option_sys, window.is_some(), g.mem.int_used, area) {
        return None;
    }
    Some((g.mem.alloc(0x1000, 0x1000)?, g.mem.generation, window?))
}

/// The generation of `gpu`'s kernel-side video memory allocator; `None`: it has none now. The caller holds the RM
/// API node's lock (a GA10x GPU is freed only under it).
pub(crate) fn uvm_pt_generation(gpu: u32) -> Option<u32> {
    ga10x::get(gpu).map(|g| g.mem.generation)
}

/// Returns a table of [`uvm_pt_alloc`] to the allocator of the current [`uvm_pt_generation`]. The caller holds the RM
/// API node's lock.
pub(crate) fn uvm_pt_free(gpu: u32, pa: u64) {
    if let Some(g) = ga10x::get(gpu) {
        g.mem.free(pa, 0x1000);
    }
}

/// One entry of a table of [`uvm_pt_alloc`] through `window`, which reads no GA10x state. The caller holds the UVM
/// lock and the window is still mapped: the tree has not lost its video memory (`uvm_node::nv_rs_uvm_vid_area_lost`
/// runs under that lock before the allocator's `fini`). False: not written (`pa` outside the window, or the write
/// failed).
pub(crate) fn uvm_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
    window.wr64(pa, v)
}

/// One entry of a table of [`uvm_pt_alloc`] through `window`, the read beside [`uvm_pt_wr64`]. `None`: `pa` is
/// outside the window, or the BAR1 read failed. A failed read is not a zero entry.
pub(crate) fn uvm_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
    window.rd64(pa)
}

/// The UVM page directory of an externally owned VA space of a GA10x GPU: SET_PAGE_DIRECTORY (root, its
/// entries, aperture) or UNSET_PAGE_DIRECTORY in GSP-RM, on the device above the space. `None`: not one.
#[inline(never)]
pub(crate) fn ga10x_page_directory(
    client: u32,
    vas: u32,
    root: Option<u64>,
    sysmem: bool,
) -> Option<Result<u32, (i32, bool)>> {
    let (gpu, device) = ga10x_page_directory_target(client, vas)?;
    let g = ga10x::get(gpu)?;
    let r = match root {
        Some(r) => {
            static NOTES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            let st = objs::set_page_directory(g, client, device, vas, r, sysmem);
            let n = NOTES.fetch_add(1, core::sync::atomic::Ordering::Relaxed).wrapping_add(1);
            if !matches!(st, Ok(0)) || nv_rs_core::uvm::mmu_v2::rate_limited_note(n) {
                crate::ga10x_gsp::note(
                    g.pci,
                    b"UVM page directory (VA space, root, sysmem, status)\0",
                    u64::from(vas),
                    r,
                    u64::from(sysmem),
                    u64::from(err(st.map_err(|(errno, _)| errno))),
                );
            }
            st
        }
        None => objs::unset_page_directory(g, client, device, vas),
    };
    trace(
        b"page directory (VA space, set, root, status)\0",
        vas,
        u32::from(root.is_some()),
        (root.unwrap_or(0) >> 12) as u32,
        err(r.map_err(|(errno, _)| errno)),
    );
    Some(r)
}

/// Resolves the live GSP-RM channel's `(gpu_id, instance_id)` when `(client, object)` is a live
/// GA10x channel mirror matching `expected_gpu`.
pub(crate) fn ga10x_channel_identity(
    expected_gpu: Option<u32>,
    client: u32,
    object: u32,
) -> Option<(u32, u64)> {
    let m = find(client, object)?;
    if !is_gsp_channel_class(m.class) || expected_gpu.is_some_and(|gpu| m.gpu != gpu) {
        return None;
    }
    Some((m.gpu, m.instance_id))
}

/// UVM_REGISTER_CHANNEL on a GA10x channel, out of line (keeps nvdriver's generic frame small): fills `out` with
/// the channel's runlist, group and context buffers; false when the channel is not a GA10x one.
#[inline(never)]
pub(crate) fn ga10x_retain_into(
    expected_gpu: Option<u32>,
    client: u32,
    object: u32,
    out: &mut nv_rs_core::uvm::va_space::ChannelInfo,
) -> bool {
    let Some(m) = find(client, object) else {
        return false;
    };
    if !is_gsp_channel_class(m.class) || expected_gpu.is_some_and(|gpu| m.gpu != gpu) {
        return false;
    }
    let Some(g) = ga10x::get(m.gpu) else {
        return false;
    };
    let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
    let Some((runlist, tsg, n)) =
        objs::channel_info(g, client, object, &mut ids, &mut pa, &mut size)
    else {
        return false;
    };
    out.token = (u64::from(client) << 32) | u64::from(object);
    out.gpu_id = Some(m.gpu);
    out.instance_id = m.instance_id;
    out.runlist_id = runlist;
    out.tsg = Some(tsg);
    let n = n.min(out.resources.len());
    for i in 0..n {
        out.resources[i] = nv_rs_core::uvm::va_space::ChannelResource {
            id: ids[i],
            descriptor: pa[i],
            alignment: 4096,
            size: size[i],
            page_size: 4096,
        };
    }
    out.resource_count = n;
    trace(
        b"UVM retain channel (channel, runlist, group, buffers)\0",
        object,
        runlist,
        tsg,
        n as u32,
    );
    true
}

/// The binding of a GA10x channel's context buffers at the VAs UVM chose: PROMOTE_CTX with VAs in GSP-RM. `None`:
/// not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_bind(client: u32, handle: u32, resources: &[(u32, u64)]) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    if resources.is_empty() {
        // a channel without a GR context (copy engines): nothing to bind (NVIDIA's UVM sends no PROMOTE_CTX either)
        return Some(0);
    }
    let sub = subdevice_of(client, m.gpu)?;
    let (mut ids, mut vas) = ([0u32; 16], [0u64; 16]);
    let n = resources.len().min(16);
    for i in 0..n {
        ids[i] = resources[i].0;
        vas[i] = resources[i].1;
    }
    let st = status(objs::bind_channel(
        g,
        client,
        sub,
        handle,
        &ids[..n],
        &vas[..n],
    ));
    trace(
        b"UVM bind channel (channel, buffers, main VA, status)\0",
        handle,
        n as u32,
        (vas[0] >> 12) as u32,
        st,
    );
    Some(st)
}

/// P2P between GPUs one of which is a GA10x: the bus address of `owner`'s video memory at `vram_off` (`len` bytes)
/// through its BAR1 identity window (the GA10x one maps all of VRAM; a V100's nvdriver window as far as
/// `bar1_identity_bytes` says). The mapping GPU's PTEs then point there with the system-memory aperture: a PCIe write
/// to the peer's BAR (no mailbox, nothing asked of GSP-RM). `None`: not such a pair, or outside the window.
#[inline(never)]
pub(crate) fn ga10x_peer_bar1(local: u32, owner: u32, vram_off: u64, len: u64) -> Option<u64> {
    if !ga10x_gpu(local) && !ga10x_gpu(owner) {
        return None;
    }
    if !unsafe { crate::rmapi_node::pcie_p2p_allowed(local, owner) } {
        return None;
    }
    let end = vram_off.checked_add(len)?;
    if let Some(g) = ga10x::get(owner) {
        if end > g.mem.bar1_mapped {
            return None;
        }
        return Some(g.mem.bar1_phys + vram_off);
    }
    if end > crate::rmapi_node::bar1_identity_bytes(owner) {
        return None;
    }
    unsafe { crate::rmapi_node::bar1_p2p_bus_base(owner) }.map(|b| b + vram_off)
}

// ---- for nvidia_rs_modeset.ko (display scanout / pushbuffer memory & CtxDMA) ----

// A display buffer and its ContextDma are identified by the GPU they were registered on as well as by the
// client number: a number is only unique within one GSP-RM session, and a client whose free was refused
// keeps its records while the number can already belong to a file on another GPU.
#[derive(Clone, Copy)]
struct ModesetMemRec {
    used: bool,
    gpu: u32,
    client: u32,
    h_device: u32,
    h_mem: u32,
    is_vidmem: bool,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
}

impl ModesetMemRec {
    const EMPTY: Self = Self {
        used: false,
        gpu: 0,
        client: 0,
        h_device: 0,
        h_mem: 0,
        is_vidmem: false,
        phys_addr: 0,
        size: 0,
        pte_kind: 0,
    };
}

#[derive(Clone, Copy)]
struct ModesetCtxRec {
    used: bool,
    gpu: u32,
    client: u32,
    h_device: u32,
    h_ctxdma: u32,
    h_mem: u32,
    flags: u32,
    offset: u64,
    limit: u64,
}

impl ModesetCtxRec {
    const EMPTY: Self = Self {
        used: false,
        gpu: 0,
        client: 0,
        h_device: 0,
        h_ctxdma: 0,
        h_mem: 0,
        flags: 0,
        offset: 0,
        limit: 0,
    };
}

static mut MODESET_MEMS: [ModesetMemRec; 128] = [ModesetMemRec::EMPTY; 128];
static mut MODESET_CTXS: [ModesetCtxRec; 128] = [ModesetCtxRec::EMPTY; 128];

fn has_mirror_slots(need: usize) -> bool {
    let mut free = 0usize;
    for e in table().iter() {
        if !e.used {
            free += 1;
            if free >= need {
                return true;
            }
        }
    }
    false
}

fn has_mirror_capacity() -> bool {
    has_mirror_slots(1)
}

fn has_modeset_mem_capacity(gpu: u32, client: u32, h_mem: u32) -> bool {
    unsafe {
        let tbl = &*core::ptr::addr_of!(MODESET_MEMS);
        tbl.iter().any(|m| {
            !m.used || (m.gpu == gpu && m.client == client && m.h_mem == h_mem)
        })
    }
}

fn has_modeset_ctx_capacity(gpu: u32, client: u32, h_ctxdma: u32) -> bool {
    unsafe {
        let tbl = &*core::ptr::addr_of!(MODESET_CTXS);
        tbl.iter().any(|c| {
            !c.used || (c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)
        })
    }
}

/// Whether this GPU already has backing for the client's memory object. The client and memory
/// numbers only identify an allocation inside one GSP-RM session, so a record made for another GPU
/// says nothing about this one: allocation uses this predicate to decide whether it must register
/// the backing, and bind resolves the record through the same three fields.
fn has_modeset_mem(gpu: u32, client: u32, h_mem: u32) -> bool {
    unsafe {
        (*core::ptr::addr_of!(MODESET_MEMS))
            .iter()
            .any(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == h_mem)
    }
}

#[allow(clippy::too_many_arguments)]
fn record_modeset_mem(
    gpu: u32,
    client: u32,
    h_device: u32,
    h_mem: u32,
    is_vidmem: bool,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
) -> bool {
    unsafe {
        let tbl = &mut *core::ptr::addr_of_mut!(MODESET_MEMS);
        let idx = tbl
            .iter()
            .position(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == h_mem)
            .or_else(|| tbl.iter().position(|m| !m.used));
        if let Some(i) = idx {
            tbl[i] = ModesetMemRec {
                used: true,
                gpu,
                client,
                h_device,
                h_mem,
                is_vidmem,
                phys_addr,
                size,
                pte_kind,
            };
            true
        } else {
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_modeset_ctx(
    gpu: u32,
    client: u32,
    h_device: u32,
    h_ctxdma: u32,
    h_mem: u32,
    flags: u32,
    offset: u64,
    limit: u64,
) -> bool {
    unsafe {
        let tbl = &mut *core::ptr::addr_of_mut!(MODESET_CTXS);
        let idx = tbl
            .iter()
            .position(|c| c.used && c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)
            .or_else(|| tbl.iter().position(|c| !c.used));
        if let Some(i) = idx {
            tbl[i] = ModesetCtxRec {
                used: true,
                gpu,
                client,
                h_device,
                h_ctxdma,
                h_mem,
                flags,
                offset,
                limit,
            };
            true
        } else {
            false
        }
    }
}

fn lookup_modeset_ctxdma(
    gpu: u32,
    client: u32,
    h_ctxdma: u32,
) -> Option<Result<(bool, u64, u64, u32, u32), u32>> {
    unsafe {
        let ctxs = &*core::ptr::addr_of!(MODESET_CTXS);
        let mems = &*core::ptr::addr_of!(MODESET_MEMS);
        let c = ctxs
            .iter()
            .find(|c| c.used && c.gpu == gpu && c.client == client && c.h_ctxdma == h_ctxdma)?;
        let m = mems
            .iter()
            .find(|m| m.used && m.gpu == gpu && m.client == client && m.h_mem == c.h_mem)?;
        if m.size == 0 || c.offset >= m.size {
            return Some(Err(ST_INVALID_ARGUMENT));
        }
        let remaining = m.size - c.offset;
        let max_lim = remaining - 1;
        if c.limit > max_lim {
            return Some(Err(ST_INVALID_ARGUMENT));
        }
        let Some(phys) = m.phys_addr.checked_add(c.offset) else {
            return Some(Err(ST_INVALID_ARGUMENT));
        };
        let lim = if c.limit != 0 { c.limit } else { max_lim };
        Some(Ok((m.is_vidmem, phys, lim, m.pte_kind, c.flags)))
    }
}

fn remove_host_only_modeset_ctx(client: u32, object: u32, owner: u64) -> bool {
    let (authorized, nauth) = authorized_gpus(client, owner);
    let authorized = &authorized[..nauth];
    let mut removed = false;
    unsafe {
        for c in (*core::ptr::addr_of_mut!(MODESET_CTXS)).iter_mut() {
            if c.used && c.client == client && c.h_ctxdma == object && authorized.contains(&c.gpu)
            {
                let gpu = c.gpu;
                c.used = false;
                removed = true;
                if let Some(g) = ga10x::get(gpu) {
                    disp_instmem_unbind_all(g, client, object);
                }
            }
        }
    }
    removed
}

/// Purges modeset bookkeeping for `object` (a ContextDma, backing memory, or owning device
/// handle) scoped to `gpu_id` (when known) and unbinds every cleared ContextDma from its
/// owning GPU's display instance memory.
fn purge_and_unbind_modeset(
    g: Option<&mut Ga10xGpu>,
    gpu_id: Option<u32>,
    client: u32,
    object: u32,
) {
    let target_gpu = gpu_id.or_else(|| g.as_ref().map(|gpu| gpu.gpu_id));
    let mut g = g;
    unsafe {
        let mems = &mut *core::ptr::addr_of_mut!(MODESET_MEMS);
        let ctxs = &mut *core::ptr::addr_of_mut!(MODESET_CTXS);
        // Clear any memory entries matching `object` directly or owned by device `object` on `target_gpu`.
        for m in mems.iter_mut() {
            if m.used
                && target_gpu.is_none_or(|id| m.gpu == id)
                && m.client == client
                && (m.h_mem == object || m.h_device == object)
            {
                let m_gpu = m.gpu;
                let freed_mem = m.h_mem;
                m.used = false;
                for c in ctxs.iter_mut() {
                    if c.used && c.gpu == m_gpu && c.client == client && c.h_mem == freed_mem {
                        let h_ctx = c.h_ctxdma;
                        c.used = false;
                        if let Some(gpu) = g.as_deref_mut() {
                            if gpu.gpu_id == m_gpu {
                                disp_instmem_unbind_all(gpu, client, h_ctx);
                            }
                        } else if let Some(gpu) = ga10x::get(m_gpu) {
                            disp_instmem_unbind_all(gpu, client, h_ctx);
                        }
                    }
                }
            }
        }
        // Clear any ContextDma entries matching `object` directly or owned by device `object` on `target_gpu`.
        for c in ctxs.iter_mut() {
            if c.used
                && target_gpu.is_none_or(|id| c.gpu == id)
                && c.client == client
                && (c.h_ctxdma == object || c.h_device == object)
            {
                let c_gpu = c.gpu;
                let h_ctx = c.h_ctxdma;
                c.used = false;
                if let Some(gpu) = g.as_deref_mut() {
                    if gpu.gpu_id == c_gpu {
                        disp_instmem_unbind_all(gpu, client, h_ctx);
                    }
                } else if let Some(gpu) = ga10x::get(c_gpu) {
                    disp_instmem_unbind_all(gpu, client, h_ctx);
                }
            }
        }
    }
}

fn find_root_by_client(client: u32) -> Option<Mirror> {
    unsafe {
        (*core::ptr::addr_of!(MIRRORS))
            .iter()
            .copied()
            .find(|m| m.used && m.retired.is_none() && m.client == client && m.object == client)
    }
}

/// The root mirror that `client`'s number still has for `owner`, on whichever GPU holds it.
///
/// A mirror outlives its native object when the firmware refuses the free, and the number can be live in
/// another session meanwhile, so a lookup by number alone can select a root that is not the caller's.
/// `free_client()` scopes its work by the same owner, so this only decides whether the retry has anything
/// of the caller's to act on.
fn find_owned_root_any(client: u32, owner: u64) -> Option<Mirror> {
    unsafe {
        (*core::ptr::addr_of!(MIRRORS)).iter().copied().find(|m| {
            m.used
                && m.class == CLASS_ROOT
                && m.retired.is_none()
                && m.client == client
                && m.object == client
                && m.owner == owner
        })
    }
}

/// Drops the display bookkeeping of `client`, scoped to `gpu_id` when known. Scoping it to the GPU
/// keeps a close from clearing the records of a live session on another GPU that happens to hold
/// the same client number.
fn purge_modeset_client(gpu_id: Option<u32>, client: u32) {
    unsafe {
        for m in (*core::ptr::addr_of_mut!(MODESET_MEMS)).iter_mut() {
            if m.used && gpu_id.is_none_or(|id| m.gpu == id) && m.client == client {
                m.used = false;
            }
        }
        for c in (*core::ptr::addr_of_mut!(MODESET_CTXS)).iter_mut() {
            if c.used && gpu_id.is_none_or(|id| c.gpu == id) && c.client == client {
                c.used = false;
            }
        }
    }
}

/// Registers a kernel-side VRAM or DMA-coherent display buffer handle with GSP-RM on `gpu_id`.
///
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock`
/// order). Returns `0` (`NV_OK`) on success, or `0x56` (`NV_ERR_NOT_SUPPORTED`) when `gpu_id`
/// does not have an active GSP-RM session.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn modeset_gsp_detach_pushbuf(gpu_id: u32, h_client: u32, class: u32, inst: u32) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || class == 0 || !is_disp_channel_class(class) {
        return ST_INVALID_ARGUMENT;
    }
    let mut pb = [0u8; 56];
    wr(&mut pb, 0x1c, class);
    wr(&mut pb, 0x20, inst);
    // The 580 ABI carries the display subdevice instance in the last dword; nouveau always uses BIT(0).
    wr(&mut pb, 0x30, 1);
    pb[0x24] = if (class & 0xff) != 0x7a { 1 } else { 0 };
    // The firmware's own status, not a collapsed 0xffff: the teardown log has to show whether GSP-RM
    // refused the detach or the control never reached it (`0x8000_0000 | errno` from `err()`).
    let rc = err(g.internal_control_status(0x2080_0a58, &mut pb));
    trace(
        b"modeset gsp detach_pushbuf (class, inst, client, status)\0",
        class,
        inst,
        h_client,
        rc,
    );
    rc
}

pub(crate) fn modeset_gsp_register_mem(
    gpu_id: u32,
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    h_class: u32,
    phys_addr: u64,
    size: u64,
    pte_kind: u32,
    flags: u32,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_device == 0 || h_memory == 0 || size == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if !ensure_client(g, h_client, KERNEL_MODESET_OWNER) {
        return ST_INVALID_STATE;
    }
    // Map standard RM memory classes (`0x0040` / `0x003e`) to GSP-RM's `NV01_MEMORY_LIST_FBMEM`
    // (`0x0082`, LOCATION_VIDMEM 0x200) / `NV01_MEMORY_LIST_SYSTEM` (`0x0081`, LOCATION_PCI 0x0)
    // matching 580.178.04 `memRegisterWithGsp_IMPL` + `RmDeprecatedConvertOs32ToOs02Flags`.
    let (rm_class, location, loc_flags) = match h_class {
        0 | 0x0040 | 0x0082 => (0x0082u32, 0u32, 0x4000_0200u32), // VIDMEM
        0x003e | 0x0081 => (0x0081u32, 1u32, 0x4000_1000u32),     // PCI / SYSMEM (cached)
        other => (other, 0u32, 0x4000_0200u32),
    };
    if find(h_client, h_memory).is_some() {
        if !record_modeset_mem(
            gpu_id,
            h_client,
            h_device,
            h_memory,
            rm_class == 0x0082,
            phys_addr,
            size,
            pte_kind,
        ) {
            return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
        }
        return 0;
    }
    if !has_modeset_mem_capacity(gpu_id, h_client, h_memory) || !has_mirror_capacity() {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    let hdr = nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader {
        client: h_client,
        device: h_device,
        memory: h_memory,
        class: rm_class,
        flags: flags | loc_flags,
        pte_adjust: (phys_addr & 0xfff) as u32,
        format: pte_kind,
        length: size,
        page_count: 1,
    };
    let mut r = g.rm_alloc_memory_contiguous(&hdr, phys_addr);
    if r != Ok(0) {
        let p = scratch(128);
        wr(p, 0x00, h_client);
        wr(p, 0x04, 0);
        // FLAG_FIXED (0x10) | FLAG_MAP_NOT_REQUIRED (0x8000), clearing FLAG_VIRTUAL (0x8_0000).
        wr(p, 0x08, (flags & !0x0008_0000) | 0x0000_8010);
        // PHYSICALITY_CONTIGUOUS (2 << 27) | LOCATION (location << 25) | PAGE_SIZE_BIG/64K (2 << 23).
        wr(p, 0x18, (2u32 << 27) | (location << 25) | (2u32 << 23));
        wr(p, 0x20, pte_kind);
        let _ = fw::wr64(p, 0x40, size);
        let _ = fw::wr64(p, 0x48, 0x1_0000);
        let _ = fw::wr64(p, 0x50, phys_addr);
        let _ = fw::wr64(p, 0x58, size.saturating_sub(1));
        r = g.rm_alloc(h_client, h_device, h_memory, rm_class, p);
    }
    trace(
        b"modeset gsp register_mem (client, mem, class, status)\0",
        h_client,
        h_memory,
        rm_class,
        err(r),
    );
    if r != Ok(0) {
        return status(r);
    }
    if !record_modeset_mem(
        gpu_id,
        h_client,
        h_device,
        h_memory,
        rm_class == 0x0082,
        phys_addr,
        size,
        pte_kind,
    ) {
        let _ = g.rm_free(h_client, h_device, h_memory);
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    record(
        g,
        Mirror {
            used: true,
            gpu: gpu_id,
            owner: KERNEL_MODESET_OWNER,
            client: h_client,
            parent: h_device,
            object: h_memory,
            class: rm_class,
            engine_id: 0,
            descendant_alloc_key: 0,
            cuda_limit_refcnt: 0,
            cuda_limit_desynced: false,
            retired: None,
            root_orphaned: false,
            root_deferred_retries: 0,
            next: 0,
            instance_id: 0,
        },
    )
    .err()
    .unwrap_or(0)
}

/// Allocates an `NV01_CONTEXT_DMA` (`0x0002`) object on GSP-RM matching 580.178.04
/// `RmDeprecatedAllocContextDma` (`GSP_RM_ALLOC` with 32-byte `NV_CONTEXT_DMA_ALLOCATION_PARAMS`).
///
/// Caller holds `nv_rs_rmapi_lock`. Returns `0` (`NV_OK`) on success or `0x56`
/// (`NV_ERR_NOT_SUPPORTED`) when `gpu_id` does not have an active GSP-RM session.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn modeset_gsp_alloc_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_device: u32,
    h_subdevice: u32,
    h_ctxdma: u32,
    h_memory: u32,
    flags: u32,
    offset: u64,
    limit: u64,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_device == 0 || h_ctxdma == 0 || h_memory == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if !ensure_client(g, h_client, KERNEL_MODESET_OWNER) {
        return ST_INVALID_STATE;
    }
    // `NV01_CONTEXT_DMA` (`0x0002`) is 100% host-side in 580.x open-RM (`ctxdmaConstruct_IMPL`);
    // never forward `0x0002` to 580 GSP-RM (which rejects it on Ada/Blackwell/Ampere firmware).
    // Recording host-side regardless of `g.disp_instmem_pa` ensures `set_disp_channel_pushbuf`
    // (`0x2080_0a58`) always resolves `hObjectBuffer` on Blackwell CA (`0xca7d`/`0xca7e`) even
    // when display instance memory hash binding is unused.
    let _ = (g, h_subdevice);
    if !has_modeset_ctx_capacity(gpu_id, h_client, h_ctxdma) {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    let mut has_mem = has_modeset_mem(gpu_id, h_client, h_memory);
    if !has_mem {
        let mut info = crate::modeset_ffi::NvRsModesetVramAlloc::default();
        if unsafe { crate::rmapi_node::query_modeset_rm_mem(h_client, h_memory, &mut info) } == 0
            && info.size != 0
        {
            if !record_modeset_mem(
                gpu_id,
                h_client,
                h_device,
                h_memory,
                true,
                info.vram_offset,
                info.size,
                u32::from(info.pte_kind),
            ) {
                return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
            }
            has_mem = true;
        }
    }
    if !has_mem {
        return nv_rs_core::rmapi::status::INVALID_OBJECT_HANDLE.0;
    }
    if !record_modeset_ctx(
        gpu_id,
        h_client,
        h_device,
        h_ctxdma,
        h_memory,
        flags,
        offset,
        limit,
    ) {
        return nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES.0;
    }
    0
}

/// Binds an allocated `NV01_CONTEXT_DMA` (`h_ctxdma`) to display channel `h_channel` on GSP-RM
/// matching 580.178.04 `RmDeprecatedBindContextDma` (`GSP_RM_CONTROL`
/// `NV0002_CTRL_CMD_BIND_CONTEXTDMA` = `0x0002_0102`, 4-byte `hChannel` payload).
///
/// Caller holds `nv_rs_rmapi_lock`. Returns `0` (`NV_OK`) on success or `0x56`
/// (`NV_ERR_NOT_SUPPORTED`) when `gpu_id` does not have an active GSP-RM session.
#[inline(never)]
pub(crate) fn modeset_gsp_bind_ctxdma(
    gpu_id: u32,
    h_client: u32,
    h_channel: u32,
    h_ctxdma: u32,
) -> u32 {
    let Some(g) = ga10x::get(gpu_id) else {
        return ST_NOT_SUPPORTED;
    };
    if h_client == 0 || h_channel == 0 || h_ctxdma == 0 {
        return ST_INVALID_ARGUMENT;
    }
    if g.disp_instmem_pa != 0 {
        if let Some(res) = lookup_modeset_ctxdma(gpu_id, h_client, h_ctxdma) {
            let (is_vidmem, phys_addr, limit, pte_kind, ctxdma_flags) = match res {
                Ok(v) => v,
                Err(st) => return st,
            };
            if let Some(m) = find(h_client, h_channel) {
                let inst = unsafe { crate::rmapi_node::lookup_class_instance(h_client, h_channel) };
                use nv_rs_core::gpu::display::display_channels::{
                    nvdisp_v0300_channel_num, DispChannelClass,
                };
                if let Ok(dc) = DispChannelClass::from_rm_class(m.class) {
                    if let Ok(chn_num) = nvdisp_v0300_channel_num(dc, inst, 0xff, 0xffff_ffff) {
                        if (phys_addr & 0xfff) != 0 {
                            return 0x37;
                        }
                        let kind_mode = (ctxdma_flags >> 16) & 3;
                        if kind_mode == 3 {
                            return ST_INVALID_STATE;
                        }
                        let read_only = (ctxdma_flags & 3) == 1;
                        let target = if is_vidmem { 0x1u32 } else { 0x3u32 };
                        let block_linear = match kind_mode {
                            1 => true,
                            2 => false,
                            _ => is_vidmem && pte_kind != 0,
                        };
                        return disp_instmem_bind_raw(
                            g,
                            h_client,
                            h_ctxdma,
                            h_channel,
                            chn_num,
                            phys_addr,
                            limit,
                            target,
                            block_linear,
                            read_only,
                        );
                    }
                }
            }
        }
    }
    // Fallback for non-instmem channels.
    let p = scratch(4);
    wr(p, 0x00, h_channel);
    let r = g.rm_control(h_client, h_ctxdma, 0x0002_0102, p);
    trace(
        b"modeset gsp bind_ctxdma (client, ctxdma, chan, status)\0",
        h_client,
        h_ctxdma,
        h_channel,
        err(r),
    );
    status(r)
}

/// `gpuCreateRusdMemory_IMPL` for a GA10x GPU just booted: the RM API node's buffer for the GPU (made at the first
/// boot, kept across GSP-RM restarts), handed to GSP-RM (`gpuRusdInitPhysical_KERNEL`, 0x2080_0afe with the page's
/// DMA address, `memdescGetPhysAddr(AT_GPU)`), then the initial poll request. Failures are logged and leave the GPU
/// without RUSD data, as the stock init path ignores them. Under GSP-RM 580 the buffer is a shadow one
/// (`rusd::SHADOW_PAGES`): GSP-RM gets the address `rusd::SHADOW_GSP_OFFSET` bytes in and writes the 580 layout
/// there (`_gpushareddataInitGsp` and `_gpushareddataInitPollingFrequency` of 580.178.04, the same two controls).
#[inline(never)]
pub(crate) fn rusd_link(
    node: &mut Node,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    g: &mut Ga10xGpu,
) {
    if g.rusd_linked {
        return;
    }
    let gpu = g.gpu_id;
    let shadow = !g.gmc();
    let b = match node.rusd_buffer(os, gpu, g.mem.info.is_tesla, shadow) {
        Ok(b) => b,
        Err(st) => {
            trace(b"RUSD buffer not made (status)\0", st.0, 0, 0, 0);
            return;
        }
    };
    let mut dma = 0u64;
    if unsafe { nv_rs_rmapi_os_page_dma(gpu, b.pages, 0, &mut dma) } != 0 || dma == 0 {
        trace(b"RUSD buffer has no DMA address\0", 0, 0, 0, 0);
        return;
    }
    // a byte offset, not page 1: on a 64 KiB-page kernel page 1 is not where `rusd::refresh_shadow` reads
    if shadow {
        dma = rusd::shadow_gsp_dma(dma);
    }
    let mut p = rusd::init_params(true, dma);
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let r = g.rm_control(c, s, rusd::cmd_init_user_shared_data(), &mut p);
    g.rusd_linked = r == Ok(0);
    crate::ga10x_gsp::note(
        g.pci,
        b"RUSD buffer linked (DMA address, status, default poll interval ms, 620 shadow)\0",
        dma,
        u64::from(err(r)),
        u64::from(b.default_interval_ms),
        u64::from(shadow),
    );
    // a GSP-RM without the buffer gets no poll requests (nothing would be written for them); the buffer stays
    // reserved and the next boot links it again (rusd_linked stays false)
    if !g.rusd_linked {
        return;
    }
    // through `g`, which this path already holds: a lookup (`rusd_send`) would make a second `&mut` to it. GSP-RM
    // 580 is told the interval once, in this first request (`_gpushareddataInitPollingFrequency`)
    let mut first = true;
    let _ = node.classes.rusd.link(gpu, |_, req| {
        let with_interval = core::mem::take(&mut first) || !shadow;
        rusd_send_on(g, req, with_interval)
    });
    rusd_refresh_gpu(node, gpu);
}

/// The SET_DATA_POLL RPC of `rmapi::rusd` (`_gpushareddataSendDataPollRpc`) on GSP-RM's internal subdevice.
fn rusd_send(gpu: u32, req: rusd::PollRequest) -> nv_rs_abi::NvStatus {
    let Some(g) = ga10x::get(gpu) else {
        return nv_rs_abi::NvStatus(ST_INVALID_STATE);
    };
    let with_interval = g.gmc();
    rusd_send_on(g, req, with_interval)
}

/// [`rusd_send`] on a GPU the caller already holds. Without `with_interval` the request carries `pollFrequencyMs`
/// 0, as 580.178.04's `_gpushareddataSendDataPollRpc` sends every request after the first.
fn rusd_send_on(
    g: &mut Ga10xGpu,
    req: rusd::PollRequest,
    with_interval: bool,
) -> nv_rs_abi::NvStatus {
    // a GSP-RM without the buffer (INIT refused, or not linked again yet) gets no poll requests: refused, so the
    // table's confirmed state stays as it was and the next `rusd_link` sends the objects' aggregate
    if !g.rusd_linked {
        return nv_rs_abi::NvStatus(ST_INVALID_STATE);
    }
    let sent = rusd::PollRequest {
        mask: req.mask,
        interval_ms: if with_interval { req.interval_ms } else { 0 },
    };
    let mut p = rusd::set_data_poll_params(sent);
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let r = g.rm_control(c, s, rusd::cmd_set_data_poll(), &mut p);
    trace(
        b"RUSD SET_DATA_POLL (mask lo, mask hi, interval ms, status)\0",
        sent.mask as u32,
        (sent.mask >> 32) as u32,
        sent.interval_ms,
        err(r),
    );
    match r {
        Ok(st) => nv_rs_abi::NvStatus(st),
        // the transport failed: GSP-RM may have applied the request without our seeing its answer
        Err(_) => rusd::UNCONFIRMED,
    }
}

/// The poll update of `0xde` objects freed since the last call (their destructors' `_handlePollMaskHelper`).
pub(crate) fn rusd_reconcile(node: &mut Node) {
    rusd_reconcile_except(node, &[]);
}

/// Same as [`rusd_reconcile`], skipping any dirty buffer whose GPU is in `skip_gpus` so a GPU
/// that already timed out during this close does not incur another synchronous `SET_DATA_POLL` RPC.
/// Any skipped GPU whose buffer is dirty is queued for bounded deferred reconciliation outside the
/// timed-out close.
pub(crate) fn rusd_reconcile_except(node: &mut Node, skip_gpus: &[u32]) {
    if node.classes.rusd.needs_reconcile() {
        node.classes.rusd.reconcile_except(skip_gpus, rusd_send);
    }
    prune_clean_deferred_rusd_reconciles(node);
    schedule_deferred_rusd_reconcile(node, skip_gpus);
}

/// Reconciles only `gpu`'s dirty RUSD buffer, leaving other GPUs' dirty buffers untouched.
pub(crate) fn rusd_reconcile_gpu(node: &mut Node, gpu: u32) {
    if node.classes.rusd.needs_reconcile_gpu(gpu) {
        node.classes.rusd.reconcile_gpu(gpu, rusd_send);
    }
    if !node.classes.rusd.needs_reconcile_gpu(gpu) {
        clear_deferred_rusd_reconcile(gpu);
    }
}

/// Reconciles `gpu`'s RUSD buffer during `nv_rs_rmapi_gpu_release`, or schedules a bounded
/// per-GPU deferred retry when `sync_gpu` timed out, without polling any unrelated GPU.
pub(crate) fn rusd_reconcile_released_gpu(node: &mut Node, gpu: u32, timed_out: bool) {
    if timed_out {
        schedule_deferred_rusd_reconcile(node, &[gpu]);
    } else {
        rusd_reconcile_gpu(node, gpu);
    }
}

/// `0xde0001` / `0xde0002` on a `0xde` object that maps a GPU's buffer, with the size and rights checks of every
/// control (`validate`); `None` for any other object (nvdriver's server answers).
fn rusd_control(
    node: &mut Node,
    owner: u64,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Option<u32> {
    let gpu = node.classes.rusd.object_gpu(client, object)?;
    if find_root(gpu, client).is_none_or(|r| r.owner != owner) {
        return None;
    }
    if let Err(st) = validate(cmd, params.len(), owner == KERNEL_MODESET_OWNER, false) {
        return Some(st);
    }
    let st = if cmd == rusd::CMD_REQUEST_DATA_POLL {
        node.classes
            .rusd
            .request_data_poll(client, object, rd64(params, 0), rusd_send)
    } else {
        node.classes
            .rusd
            .request_poll_interval(client, object, rd(params, 0), rusd_send)
    };
    trace(
        b"RUSD control (object, command, argument, status)\0",
        object,
        cmd,
        rd(params, 0),
        st.0,
    );
    rusd_refresh_gpu(node, gpu);
    Some(st.0)
}

/// The shadow buffer of `gpu`, if any, brought up to date with what GSP-RM 580 wrote (`rusd::refresh_shadow`).
fn rusd_refresh_gpu(node: &mut Node, gpu: u32) {
    let Some(b) = node.classes.rusd.buffer(gpu).filter(|b| b.shadow) else {
        return;
    };
    let base = unsafe { nv_rs_rmapi_os_kernel_address(b.pages) } as usize;
    if base == 0 {
        return;
    }
    let mut io = ShadowPages(base);
    let n = rusd::refresh_shadow(&mut io);
    if n != 0 {
        // what the power and thermal readers see: the shadow's avgPowerUsage, instPowerUsage, powerPolicyStatus and
        // temperatures[GPU] timestamps after the copy
        let ts = |offset| rusd::ShadowIo::load(&io, offset) as u32;
        trace(
            b"RUSD shadow refresh (gpu, blocks copied, gpu temp ts lo, power policy ts lo)\0",
            gpu,
            n,
            ts(2312),
            ts(2520),
        );
        trace(
            b"RUSD shadow refresh (gpu, avg power ts lo, inst power ts lo)\0",
            gpu,
            ts(2472),
            ts(2496),
            0,
        );
    }
}

/// The shortest poll interval (ms) of the shadows some `0xde` object maps; 0 for none.
fn rusd_shadow_interval(node: &Node) -> u32 {
    node.classes
        .rusd
        .mapped_shadows()
        .map(|b| b.interval_ms.max(1))
        .min()
        .unwrap_or(0)
}

/// [`rusd_refresh_gpu`] for every shadow some `0xde` object maps; returns when to call it again (ms), 0 when no
/// shadow is mapped. The caller holds the RM API node's lock.
pub(crate) fn rusd_refresh(node: &mut Node) -> u32 {
    let mut i = 0;
    loop {
        let Some(b) = node.classes.rusd.mapped_shadows().nth(i) else {
            break;
        };
        rusd_refresh_gpu(node, b.gpu);
        i += 1;
    }
    rusd_shadow_interval(node)
}

/// A shadow buffer's kernel mapping (`rusd::SHADOW_PAGES` pages of one coherent DMA range, `alloc_shared_data`).
struct ShadowPages(usize);

const SHADOW_BYTES: usize = rusd::SHADOW_PAGES as usize * 0x1000;

impl rusd::ShadowIo for ShadowPages {
    fn load(&self, offset: usize) -> u64 {
        if offset > SHADOW_BYTES - 8 || offset % 8 != 0 {
            return 0;
        }
        // SAFETY: an aligned word of the buffer's kernel mapping, which lives while the buffer is in the table (the
        // caller holds the RM API node's lock); GSP-RM writes the source concurrently, hence volatile
        unsafe { core::ptr::read_volatile((self.0 + offset) as *const u64) }
    }
    fn store(&mut self, offset: usize, value: u64) {
        if offset > SHADOW_BYTES - 8 || offset % 8 != 0 {
            return;
        }
        // SAFETY: as for `load`; userspace reads the shadow concurrently, hence volatile
        unsafe { core::ptr::write_volatile((self.0 + offset) as *mut u64, value) }
    }
}

/// Turns a `rm_control_with_copyback` result into an RM status only when a `status == 0`
/// reply actually copied back the full parameter buffer; a short copyback returns
/// `ST_INVALID_STATE` so callers never decode stale/zeroed request bytes.
fn require_copyback(r: Result<(u32, bool), i32>) -> Result<u32, i32> {
    match r {
        Ok((0, true)) => Ok(0),
        Ok((0, false)) => Ok(ST_INVALID_STATE),
        Ok((st, _)) => Ok(st),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any mirror, live or in a retired tree, of `object` of `client`.
    fn held(client: u32, object: u32) -> Option<usize> {
        mirrors()[..mirror_hi()]
            .iter()
            .position(|m| m.used && m.client == client && m.object == object && m.class != CLASS_ROOT)
    }
    use crate::ga10x_gsp::{ENODEV, ETIMEDOUT};
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};

    #[test]
    fn mapper_rejects_reused_operands_and_notifies_without_another_submit() {
        use nv_rs_core::rmapi::{
            server::{Alloc, Caller, NoObjects},
            status,
        };

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let client = 1;
        let mut node = Node::new();
        let caller = Caller {
            owner: 1,
            pid: 0,
            admin: false,
            gpu_access: 0,
            pinned: false,
        };
        let mut alloc = Alloc {
            root: client,
            parent: 0,
            new: client,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            node.server
                .alloc(&caller, &mut alloc, false, &mut [], &mut NoObjects),
            status::OK
        );

        let idx = 0;
        for (op_type, operand) in [(1, 2), (1, 3), (2, 2), (3, 4), (4, 4)] {
            let (mut h_virt, mut h_phys, mut h_semsurf) = (2, 3, 4);
            for (handle, class) in [
                (&mut h_virt, 0x70),
                (&mut h_phys, 0x3e),
                (&mut h_semsurf, 0xda),
            ] {
                node.server
                    .alloc_internal_resource(client, client, handle, class)
                    .unwrap();
            }
            let mm = MemMapper {
                client,
                h_semsurf,
                semsurf_instance: node.server.resource_instance_id(client, h_semsurf).unwrap(),
                queue: MemMapperQueue::with_max_size(2),
                notification: MemMapperNotification {
                    handle: 5,
                    instance: 9,
                    offset: 8,
                },
                ..EMPTY_MEM_MAPPER
            };
            mem_mappers()[idx] = mm;
            let mut op = MemMapperNode {
                op_type,
                h_virt: if op_type <= 2 { h_virt } else { 0 },
                h_phys,
                ..MemMapperNode::EMPTY
            };
            let memory_object = |handle| nv_rs_core::rmapi::memory::Object {
                client,
                handle,
                gpu: 0,
                size: 0x1000,
                backing: Backing::Virtual {
                    space: 0,
                    range: None,
                    pte_kind: 0,
                    page_size: 0x1000,
                    sparse: false,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            };
            if op_type <= 2 {
                node.classes.memory.insert(memory_object(h_virt)).unwrap();
                node.classes.memory.insert(memory_object(h_phys)).unwrap();
                node.classes.stamp_mem_mapper_op(client, h_semsurf, &mut op);
            }
            assert!(mm_push(idx, op));
            assert!(mm_push(
                idx,
                MemMapperNode {
                    op_type: 4,
                    ..MemMapperNode::EMPTY
                }
            ));

            let mut remaining = MAX_MM_OPS_PER_DRAIN;
            assert!(drain_mem_mapper(idx, &mut remaining, |op| {
                verify_mem_mapper_op(&node, mm, op)?;
                Err(ST_BUSY_RETRY)
            }));
            assert!(!mem_mappers()[idx].notification_pending);
            assert!(node.server.free_object(client, operand, &mut NoObjects));
            let mut reused = operand;
            let class = [0x70, 0x3e, 0xda][(operand - 2) as usize];
            node.server
                .alloc_internal_resource(client, client, &mut reused, class)
                .unwrap();
            assert_eq!(reused, operand);
            let expected = if op_type <= 2 {
                node.classes.memory.remove(client, operand).unwrap();
                node.classes.memory.insert(memory_object(operand)).unwrap();
                status::OBJECT_NOT_FOUND
            } else {
                status::INVALID_OBJECT_HANDLE
            };
            let mut replayed = 0;
            assert!(!drain_mem_mapper(idx, &mut remaining, |op| {
                replayed += 1;
                assert_eq!(op.op_type, op_type);
                verify_mem_mapper_op(&node, mm, op)?;
                panic!("replayed an operation after its operand was replaced");
            }));
            assert_eq!(replayed, 1);

            let mm = &mut mem_mappers()[idx];
            let mut notifier = [0u8; 16];
            mm.publish_failure(|_, _| ST_BUSY_RETRY);
            assert!(mm.notification_pending);
            mm.publish_failure(|notification, status| {
                assert_eq!((notification.handle, notification.instance), (5, 9));
                let offset = notification.offset as usize;
                notifier[offset..offset + 4].copy_from_slice(&status.to_le_bytes());
                0
            });
            mm.publish_failure(|_, _| panic!("published the same failure twice"));
            assert_eq!(&notifier[8..12], &expected.0.to_le_bytes());
            assert_eq!(mm.queue.failed_status, expected.0);
            assert_eq!(mm.queue.q_len, 0);
            if op_type <= 2 {
                node.classes.memory.remove(client, h_virt).unwrap();
                node.classes.memory.remove(client, h_phys).unwrap();
            }
            for handle in [h_virt, h_phys, h_semsurf] {
                assert!(node.server.free_object(client, handle, &mut NoObjects));
            }
        }
        mem_mappers()[idx].queue = MemMapperQueue::with_max_size(MAX_MM_OPS_PER_DRAIN as u32 + 1);
        for n in 0..=MAX_MM_OPS_PER_DRAIN {
            assert!(mm_push(
                idx,
                MemMapperNode {
                    op_type: 4,
                    virt_off: n as u64,
                    ..MemMapperNode::EMPTY
                }
            ));
        }
        let mut remaining = MAX_MM_OPS_PER_DRAIN;
        let mut executed = 0;
        assert!(drain_mem_mapper(idx, &mut remaining, |op| {
            assert_eq!(op.virt_off, executed);
            executed += 1;
            Ok(true)
        }));
        assert_eq!(executed, MAX_MM_OPS_PER_DRAIN as u64);
        assert_eq!(remaining, 0);
        assert_eq!(mem_mappers()[idx].queue.q_len, 1);

        remaining = MAX_MM_OPS_PER_DRAIN;
        assert!(!drain_mem_mapper(idx, &mut remaining, |op| {
            assert_eq!(op.virt_off, executed);
            Ok(true)
        }));
        assert_eq!(remaining, MAX_MM_OPS_PER_DRAIN - 1);
        assert_eq!(*mm_pending_count(), 0);
        mem_mappers()[idx] = EMPTY_MEM_MAPPER;
    }

    #[test]
    fn require_copyback_rejects_short_zero_status_reply() {
        assert_eq!(require_copyback(Ok((0, true))), Ok(0));
        assert_eq!(require_copyback(Ok((0, false))), Ok(ST_INVALID_STATE));
        assert_eq!(
            require_copyback(Ok((ST_INVALID_ARGUMENT, false))),
            Ok(ST_INVALID_ARGUMENT)
        );
        assert_eq!(
            require_copyback(Ok((ST_NOT_SUPPORTED, true))),
            Ok(ST_NOT_SUPPORTED)
        );
        assert_eq!(require_copyback(Err(ETIMEDOUT)), Err(ETIMEDOUT));
    }

    #[test]
    fn free_reconciles_a_pf_tsg_before_a_mirror_exists() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};
        use nv_rs_core::rmapi::{channel::NoEngine, status};

        let (gpu, owner, client, parent, object) = (7, 1, 2, 3, 4);
        let mut method = [0; RM_CONTROL_HEADER_BYTES + 4];
        wr(&mut method, RM_CONTROL_HEADER_BYTES, 4096);
        let replies = [
            (func::GSP_RM_CONTROL, 0, &method[..]),
            (func::GSP_RM_ALLOC, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::INVALID_OBJECT_HANDLE.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: parent, class: 0x80, ..EMPTY }));
                assert_eq!(post_alloc(&mut node, client, parent, object, 0xa06c, &mut [0; 16], owner), Some(status::TIMEOUT.0));
                assert!(find(client, object).is_none());
                assert!(ga10x::get(gpu).unwrap().objs.vf_tsg_free_pending(client, object));

                let mut top = [0; 16];
                wr(&mut top, 0, client);
                wr(&mut top, 8, object);
                assert_eq!(pre(&mut node, &mut NoEngine, owner + 1, true, 0x29, &mut top, &mut [], &mut []), None);
                assert_eq!(pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut []), Some(0));
                assert_eq!(rd(&top, 12), status::OK.0);
                assert!(!ga10x::get(gpu).unwrap().objs.vf_tsg_free_pending(client, object));
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn a_device_free_without_a_confirmed_answer_stays_retiring_until_gsp_rm_confirms_it() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{channel::NoEngine, status};

        let (gpu, owner, client, device, subdevice) = (7, 1, 2, 3, 4);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::INVALID_OBJECT_HANDLE.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));

                let mut free = [0; 16];
                for (off, value) in [(0, client), (4, client), (8, device)] {
                    wr(&mut free, off, value);
                }
                post(&mut node, &mut nv_rs_core::rmapi::memory::NoOs, &mut NoEngine, 0x29, &mut free, &mut [], owner, 0);
                assert_eq!(rd(&free, 12), ST_INVALID_STATE);
                assert!(find(client, device).is_none() && find(client, subdevice).is_none());
                assert_eq!(retired_devices_holding(client, subdevice).next().map(|m| m.object), Some(device));

                let mut alloc = [0; 0x30];
                for (off, value) in [(0, client), (4, device), (8, subdevice), (12, 0x2080)] {
                    wr(&mut alloc, off, value);
                }
                // An ALLOC below the retiring device is validated natively first: its parent is gone, as in stock.
                assert_eq!(pre(&mut node, &mut NoEngine, owner, true, 0x2b, &mut alloc, &mut [], &mut []), None);
                wr(&mut alloc, 40, status::OBJECT_NOT_FOUND.0);
                post(&mut node, &mut nv_rs_core::rmapi::memory::NoOs, &mut NoEngine, 0x2b, &mut alloc, &mut [], owner, 0);
                assert_eq!(rd(&alloc, 40), status::OBJECT_NOT_FOUND.0);
                assert!(retired_devices_holding(client, device).next().is_some());

                wr(&mut free, 12, 0);
                let mut oversized = [0; 20];
                oversized[..16].copy_from_slice(&free);
                assert_eq!(pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut oversized, &mut [], &mut []), None);
                assert!(retired_devices_holding(client, device).next().is_some());
                assert_eq!(pre(&mut node, &mut NoEngine, owner + 1, true, 0x29, &mut free, &mut [], &mut []), None);
                assert_eq!(pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut free, &mut [], &mut []), Some(0));
                assert_eq!(rd(&free, 12), status::OK.0);
                assert!(held(client, device).is_none() && held(client, subdevice).is_none());
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn an_assigned_handle_a_retiring_device_holds_waits_for_that_free() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client, device, subdevice, new_device) = (7, 1, 2, 3, 4, 5);
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 4];
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
            (func::GSP_RM_ALLOC, 0, &alloc_reply[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: new_device, class: 0x80, ..EMPTY }));
                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));

                // The native path hands out the old subdevice's handle again: the device's FREE is retried first.
                let alloc = |node: &mut Node| post_alloc(node, client, new_device, subdevice, 0x2080, &mut [0; 4], owner);
                assert_eq!(alloc(&mut node), Some(status::TIMEOUT.0));
                assert!(retired_devices_holding(client, subdevice).next().is_some());
                assert_eq!(alloc(&mut node), Some(0));
                assert_eq!(find(client, subdevice).map(|m| m.parent), Some(new_device));
                assert!(held(client, device).is_none());
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn the_escape_check_routes_an_allocation_by_its_class() {
        let mut top = [0; 0x30];
        wr(&mut top, 12, 0x79);
        assert!(accepted_escape(0x2b, &top, false));
        wr(&mut top, 12, 0x41);
        assert!(!accepted_escape(0x2b, &top, false));
        assert!(accepted_escape(0x29, &[0; 16], true));
        assert!(!accepted_escape(0x29, &[0; 20], true));
    }

    #[test]
    fn a_client_free_without_confirmation_keeps_its_retiring_devices_for_the_last_close() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client, device, subdevice, other_dev, root_mem) = (7, 1, 2, 3, 4, 5, 6);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::INVALID_CLIENT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: other_dev, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: root_mem, class: 0x3e, ..EMPTY }));
                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));

                assert_eq!(free_client(&mut node.gpu_nice, client, owner), status::TIMEOUT.0);
                // Non-device root-parented mirror is dropped; the unconfirmed root moves to
                // `PendingRoot` (out of the live allocation path), and both devices remain
                // retiring for independent retry.
                assert!(
                    find_root(gpu, client).is_none()
                        && find_pending_root(gpu, client).is_some()
                        && held(client, root_mem).is_none()
                );
                assert_eq!(retired_devices_holding(client, subdevice).next().map(|m| m.object), Some(device));
                assert_eq!(retired_devices_holding(client, other_dev).next().map(|m| m.object), Some(other_dev));
                assert_eq!(owned_retired_device(owner, Some(gpu), client, subdevice).map(|m| m.object), Some(device));
                assert_eq!(owned_retired_device(owner, Some(gpu), client, other_dev).map(|m| m.object), Some(other_dev));
                assert!(owned_retired_device(owner + 1, Some(gpu), client, device).is_none());

                sync_gpu(&mut node, gpu);
                assert!(held(client, device).is_none() && held(client, subdevice).is_none() && held(client, other_dev).is_none());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn a_confirmed_device_free_releases_only_that_device() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client) = (7, 1, 2);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_sync_gpu_device_cursor(gpu);
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                for (device, subdevice) in [(3, 4), (5, 6)] {
                    assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                    assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                    assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));
                }
                free_client(&mut node.gpu_nice, client, owner);

                // Only device 3's FREE is confirmed: device 5 and its subdevice keep their retirement records.
                sync_gpu(&mut node, gpu);
                assert!(held(client, 3).is_none() && held(client, 4).is_none());
                assert_eq!(retired_devices_holding(client, 6).next().map(|m| m.object), Some(5));
                drop_client(gpu, client);
                clear_sync_gpu_device_cursor(gpu);
            });
        });
    }

    #[test]
    fn a_duplicate_into_a_handle_a_retiring_device_holds_waits_for_that_free() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{memory::NoOs, status};

        let (gpu, owner, client, device, subdevice, source) = (7, 1, 2, 3, 4, 9);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
            (func::DUP_OBJECT, 0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: source, class: 0x3e, ..EMPTY }));
                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));

                let mut top = [0; 28];
                for (off, value) in [(0, client), (4, client), (8, subdevice), (12, client), (16, source)] {
                    wr(&mut top, off, value);
                }
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner), Some(status::TIMEOUT.0));
                assert!(retired_devices_holding(client, subdevice).next().is_some());
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner), Some(0));
                assert!(held(client, device).is_none());
                assert_eq!(find(client, subdevice).map(|m| m.class), Some(0x3e));
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn a_duplicate_into_another_files_retiring_handle_leaves_that_free_to_its_owner() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{memory::NoOs, status};

        let (gpu, owner, client, device, subdevice, source, host_only, foreign) = (7, 1, 2, 3, 4, 9, 10, 11);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
            (func::DUP_OBJECT, 0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: source, class: 0x3e, ..EMPTY }));
                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));
                assert!(add(Mirror { gpu: gpu + 1, owner, client, parent: client, object: foreign, class: 0x3e, ..EMPTY }));

                let mut top = [0; 28];
                for (off, value) in [(0, client), (4, client), (8, subdevice), (12, client), (16, host_only)] {
                    wr(&mut top, off, value);
                }
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner), None);
                wr(&mut top, 16, foreign);
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner + 1), Some(ST_INVALID_STATE));
                assert_eq!(retired_devices_holding(client, subdevice).next().map(|m| m.object), Some(device));
                wr(&mut top, 16, source);
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner), Some(status::TIMEOUT.0));
                assert_eq!(post_dup_object(&mut node, &mut NoOs, &top, owner), Some(0));
                assert!(retired_devices_holding(client, subdevice).next().is_none());
                drop_client(gpu, client);
                drop_client(gpu + 1, client);
            });
        });
    }

    #[test]
    fn a_live_mirror_under_a_reassigned_handle_leaves_the_earlier_retirement_visible() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let (owner, client, device) = (1, 0xc1d0_0033, 3);
        drop_client(7, client);
        drop_client(8, client);
        let mut node = Node::new();
        assert!(add(Mirror { gpu: 7, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
        mark_retiring(&mut node.gpu_nice, None, find(client, device).unwrap());
        assert!(add(Mirror { gpu: 8, owner: owner + 1, client, parent: client, object: device, class: 0x80, ..EMPTY }));
        assert_eq!(find(client, device).map(|m| (m.gpu, m.owner)), Some((8, owner + 1)));
        assert_eq!(retired_devices_holding(client, device).next().map(|m| (m.gpu, m.owner)), Some((7, owner)));
        assert!(owned_retired_device(owner + 1, Some(7), client, device).is_none());
        for i in 0..mirror_hi() {
            if table()[i].client == client {
                clear_mirror_slot(i);
            }
        }
    }

    #[test]
    fn the_last_close_retries_a_retirement_whose_handle_another_file_reallocated() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client, device) = (7, 1, 0xc1d0_0034, 3);
        let replies = [(func::FREE, 0, &[0; 16][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                mark_retiring(&mut node.gpu_nice, None, find(client, device).unwrap());
                assert!(add(Mirror { gpu: 8, owner: owner + 1, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                let _ = node.classes.insert_gsp_placeholder(client, device, client, 0x80);
                assert!(node.classes.find(client, device).is_some());

                sync_gpu(&mut node, gpu);
                assert!(retired_devices_holding(client, device).next().is_none());
                assert_eq!(find(client, device).map(|m| (m.gpu, m.owner)), Some((8, owner + 1)));
                drop_client(8, client);
            });
        });
    }

    fn add_device_tree(gpu: u32, owner: u64, client: u32, [device, subdevice, channel]: [u32; 3]) {
        assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
        assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
        assert!(add(Mirror { gpu, owner, client, parent: subdevice, object: channel, class: 0xa06c, ..EMPTY }));
    }

    pub(super) fn clear_client_mirrors(client: u32) {
        for i in 0..mirror_hi() {
            if table()[i].client == client {
                clear_mirror_slot(i);
            }
        }
        for e in pending_roots().iter_mut() {
            if e.used && e.client == client {
                *e = EMPTY_PENDING_ROOT;
            }
        }
    }

    /// Schedules channel group `group` of `client` on `gpu`, with channel 9 in it.
    fn schedule_group(node: &mut Node, gpu: u32, client: u32, group: u32) {
        node.gpu_nice.register_tsg(6, 7, 1000, b"worker", false, 0, gpu, client, group, 0, nv_rs_core::rmapi::channel::ENGINE_GR0).unwrap();
        node.gpu_nice.attach_channel(client, group, 9, false).unwrap();
    }

    /// The live mirrors of `objects`, as `(gpu, owner)`.
    fn live_owners(client: u32, objects: &[u32]) -> std::vec::Vec<Option<(u32, u64)>> {
        objects.iter().map(|&object| find(client, object).map(|m| (m.gpu, m.owner))).collect()
    }

    /// Another file's client reuses every handle of a retired tree, on another GPU and on the same one. A retry GSP-RM
    /// times out, a second device of the reusing file retiring, and the retry GSP-RM confirms each touch only the tree
    /// they belong to, in its mirrors and in its scheduling.
    #[test]
    fn a_retired_tree_keeps_its_identity_whatever_reuses_its_handles() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client, other) = (7, 1, 0xc1d0_0035, 2);
        let handles = [3, 4, 5];
        let replies = [(func::FREE, status::TIMEOUT.0, &[][..]), (func::FREE, 0, &[0; 16][..])];
        for reuse_gpu in [8, gpu] {
            crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    add_device_tree(gpu, owner, client, handles);
                    schedule_group(&mut node, gpu, client, 5);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                    assert_eq!(node.gpu_nice.tsg_for_channel(client, 9), None);
                    let old = retired_devices_holding(client, 5).next().unwrap();
                    add_device_tree(reuse_gpu, other, client, handles);
                    schedule_group(&mut node, reuse_gpu, client, 5);
                    let _ = node.classes.insert_gsp_placeholder(client, 3, client, 0x80);
                    let reused = [Some((reuse_gpu, other)); 3];

                    sync_gpu(&mut node, gpu);
                    assert_eq!(retired_devices_holding(client, 5).collect::<std::vec::Vec<_>>().len(), 1);
                    assert_eq!(retired_devices_holding(client, 5).next().map(|m| m.retired), Some(old.retired));
                    assert_eq!(live_owners(client, &handles), reused);
                    mark_retiring(&mut node.gpu_nice, None, old);
                    assert_eq!(live_owners(client, &handles), reused);

                    add_device_tree(reuse_gpu, other, client, [6, 7, 8]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());
                    assert_eq!(live_owners(client, &handles), reused);
                    assert!(retired_devices_holding(client, 8).all(|m| m.object == 6 && m.gpu == reuse_gpu));

                    assert_eq!(retry_retired(&mut node.gpu_nice, || owned_retired_device(owner, Some(gpu), client, 4)), Some(0));
                    assert!(retired_devices_holding(client, 5).next().is_none());
                    assert_eq!(live_owners(client, &handles), reused);
                    assert_eq!(node.gpu_nice.tsg_for_channel(client, 9), Some((reuse_gpu, 5)));
                    assert!(retired_devices_holding(client, 8).next().is_some_and(|m| m.object == 6));
                    clear_client_mirrors(client);
                });
            });
        }
    }

    /// Stock `clientFreeResource` frees the resource whatever its FREE RPC answered. A device GSP-RM no longer has
    /// goes at its first FREE with its kernel-side state, one GSP-RM refused goes without it, and only one without a
    /// definite answer stays, retired.
    #[test]
    fn a_first_device_free_ends_its_tree_on_any_definite_answer() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0039);
        for (answer, kernel_side_left, retired) in
            [(objs::ST_OBJECT_NOT_FOUND, 0, false), (ST_INVALID_STATE, 1, false), (ST_TIMEOUT, 1, true)]
        {
            let replies = [(func::FREE, answer, &[][..])];
            crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    add_device_tree(gpu, owner, client, [3, 4, 5]);
                    ga10x::get(gpu).unwrap().objs.test_seed_chan(0, client, 4, 5, 8);

                    assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, 3, true), Some(Ok(answer)));
                    assert!(find(client, 3).is_none() && find(client, 5).is_none());
                    assert_eq!(retired_devices_holding(client, 5).next().is_some(), retired);
                    assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_chan(client, 5), kernel_side_left);
                    clear_client_mirrors(client);
                });
            });
        }
    }

    /// A retired tree's handles name nothing new on its GPU while its client exists in GSP-RM: GSP-RM refuses a second
    /// client of that handle, and the owner's allocations and duplications retry the tree's FREE first. Once GSP-RM
    /// creates the client anew, the old one is gone with the tree, which goes then with its kernel-side state, so the
    /// new client's objects under the same handles keep theirs and the last close retries nothing.
    #[test]
    fn a_new_client_under_a_retired_trees_handle_releases_that_tree_first() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client) = (7, 1, 0xc1d0_003a);
        let created = [0; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            (func::GSP_RM_ALLOC, status::INSERT_DUPLICATE_NAME.0, &[][..]),
            (func::GSP_RM_ALLOC, 0, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                let chans = || ga10x::get(gpu).unwrap().objs.test_count_chan(client, 5);
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                ga10x::get(gpu).unwrap().objs.test_seed_chan(0, client, 4, 5, 8);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());

                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert!(retired_devices_holding(client, 5).next().is_some());
                assert_eq!(chans(), 1);

                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert!(retired_devices_holding(client, 5).next().is_none());
                assert_eq!(chans(), 0);

                add_device_tree(gpu, owner + 1, client, [3, 4, 5]);
                ga10x::get(gpu).unwrap().objs.test_seed_chan(1, client, 4, 5, 9);
                let _ = node.classes.insert_gsp_placeholder(client, 3, client, 0x80);
                assert!(!sync_gpu(&mut node, gpu).released);
                assert_eq!(chans(), 1);
                assert_eq!(live_owners(client, &[3, 4, 5]), [Some((gpu, owner + 1)); 3]);
                clear_client_mirrors(client);
            });
        });
    }

    /// A retry ends the retired tree on any definite answer, as a first FREE does: answered gone, it reports the tree
    /// freed. Only a retry without a definite answer leaves the tree retired.
    #[test]
    fn a_retried_device_free_ends_its_tree_on_any_definite_answer() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0037);
        for (answer, reported, retired) in [
            (objs::ST_OBJECT_NOT_FOUND, 0, false),
            (ST_INVALID_OBJECT_HANDLE, 0, false),
            (ST_INVALID_STATE, ST_INVALID_STATE, false),
            (ST_TIMEOUT, ST_TIMEOUT, true),
        ] {
            let replies = [(func::FREE, answer, &[][..])];
            crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    add_device_tree(gpu, owner, client, [3, 4, 5]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());

                    let st = retry_retired(&mut node.gpu_nice, || owned_retired_device(owner, Some(gpu), client, 5));
                    assert_eq!(st, Some(reported));
                    assert_eq!(retired_devices_holding(client, 5).next().is_some(), retired);
                    let left = mirrors()[..mirror_hi()].iter().filter(|m| m.used && m.client == client).count();
                    assert_eq!(left, if retired { 3 } else { 0 });
                    clear_client_mirrors(client);
                });
            });
        }
    }

    /// A retiring subdevice's native object is gone, so its compute-mode reservation goes with its retirement and not
    /// with the FREE GSP-RM has yet to confirm.
    #[test]
    fn a_retiring_subdevice_releases_its_compute_mode_reservation() {
        let (gpu, owner, client) = (7, 1, 0xc1d0_0038);
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                let g = ga10x::get(gpu).unwrap();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                g.compute_mode_res_client = client;
                mark_retiring(&mut node.gpu_nice, Some(g), find(client, 3).unwrap());
                assert_eq!(ga10x::get(gpu).unwrap().compute_mode_res_client, 0);
                clear_client_mirrors(client);
            });
        });
    }

    /// Two retired trees of a reused client handle share their lower handles under different devices: releasing one
    /// resolves each parent in its own tree, so its grandchild goes and the other tree stays whole.
    #[test]
    fn releasing_a_retired_tree_resolves_parents_in_that_tree() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0036);
        let replies = [(func::FREE, 0, &[0; 16][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                add_device_tree(8, owner + 1, client, [6, 4, 5]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());

                sync_gpu(&mut node, gpu);
                assert!(retired_devices_holding(client, 5).all(|m| m.object == 6));
                assert_eq!(mirrors()[..mirror_hi()].iter().filter(|m| m.used && m.client == client).count(), 3);
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn mirror_lookups_read_the_table_without_a_mutable_borrow() {
        use core::sync::atomic::Ordering::Relaxed;
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client) = (0xd02, 1, 0xc1d0_0032);
        drop_client(gpu, client);
        assert!(add(Mirror { gpu, owner, client, object: client, class: CLASS_ROOT, ..EMPTY }));
        assert!(add(Mirror { gpu, owner, client, parent: client, object: 3, class: 0x80, ..EMPTY }));
        assert!(add(Mirror { gpu, owner, client, parent: 3, object: 4, class: 0x2080, ..EMPTY }));
        assert!(add(Mirror { gpu, owner, client, parent: 4, object: 5, class: 0xa06c, ..EMPTY }));
        let before = TABLE_MUT_BORROWS.load(Relaxed);
        let channel = find(client, 5).unwrap();
        assert_eq!(depth_below(client, 3, &channel), Some(2));
        assert_eq!(depth_below(client, 7, &channel), None);
        assert!(held(client, 4).is_some() && find_slot(client, 3).is_some());
        assert!(find_root(gpu, client).is_some());
        assert_eq!(TABLE_MUT_BORROWS.load(Relaxed), before);
        drop_client(gpu, client);
    }

    #[test]
    fn a_retiring_subdevice_never_answers_a_lookup() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client) = (0xd01, 1, 0xc1d0_0031);
        drop_client(gpu, client);
        assert!(add(Mirror { gpu, owner, client, object: client, class: CLASS_ROOT, ..EMPTY }));
        for (device, subdevice) in [(3, 4), (5, 6)] {
            assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
            assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
        }
        assert_eq!(subdevice_of(client, gpu), Some(4));
        let mut node = Node::new();
        mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
        assert_eq!(subdevice_of(client, gpu), Some(6));
        assert!(live_mirrors().all(|m| m.object != 3 && m.object != 4));
        drop_client(gpu, client);
    }

    #[test]
    fn the_last_close_keeps_a_retiring_device_until_gsp_rm_confirms_its_free() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client, device, subdevice) = (7, 1, 2, 3, 4);
        let replies = [
            (func::FREE, 0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0, &[0; 16][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: client, object: device, class: 0x80, ..EMPTY }));
                assert!(add(Mirror { gpu, owner, client, parent: device, object: subdevice, class: 0x2080, ..EMPTY }));
                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, device, true), Some(Err(crate::ga10x_gsp::EIO)));
                assert_eq!(retired_devices_holding(client, subdevice).next().map(|m| m.object), Some(device));

                sync_gpu(&mut node, gpu);
                assert_eq!(retired_devices_holding(client, subdevice).next().map(|m| m.object), Some(device));
                sync_gpu(&mut node, gpu);
                assert!(held(client, device).is_none() && held(client, subdevice).is_none());
                drop_client(gpu, client);
            });
        });
    }

    #[test]
    fn dispatch_scheduling_enodev_respects_publication() {
        use nv_rs_core::rmapi::channel::{CMD_SET_TIMESLICE, ENGINE_GR0, NoEngine};
        use nv_rs_core::rmapi::gpu::CMD_GR_SET_CTXSW_PREEMPTION_MODE;

        let gpu       = 1;
        let client    = 2;
        let tsg       = 3;
        let subdevice = 4;
        let channel   = 5;
        let owner     = 1;

        let mut preempt_params = [0; 32];
        wr(&mut preempt_params, 0, 3);
        wr(&mut preempt_params, 4, channel);
        for (cmd, object, class, params) in [
            (CMD_SET_TIMESLICE, tsg, 0xa06c, &8000u64.to_le_bytes()[..]),
            (CMD_GR_SET_CTXSW_PREEMPTION_MODE, subdevice, 0x2080, &preempt_params[..]),
        ] {
            for published in [false, true] {
                let mut node = Node::new();
                let policy   = node.gpu_nice
                    .register_tsg(6, 7, 1000, b"worker", false, 0, gpu, client, tsg, subdevice, ENGINE_GR0)
                    .unwrap();
                node.gpu_nice.attach_gr_object(client, tsg, channel, false).unwrap();
                node.gpu_nice.mark_tsg_channels_preempt_synced(
                    client, tsg, policy.gfx_preempt_mode, policy.compute_preempt_mode,
                );
                node.gpu_nice.confirm_tsg_applied(client, tsg, policy);
                assert!(node.gpu_nice.pop_next_sync().is_none());

                let mut top = [0; 32];
                wr(&mut top, 0, client);
                wr(&mut top, 4, object);
                wr(&mut top, 8, cmd);
                wr(&mut top, 24, params.len() as u32);
                wr(&mut top, 28, ST_BUSY_RETRY);
                let mut params = params.to_vec();
                let result     = crate::ga10x_gsp::with_test_enodev_transport(published, |gsp| {
                    ga10x::with_test_control_gpu(gpu, gsp, || {
                        assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                        assert!(add(Mirror { gpu, owner, client, parent: client, object, class, ..EMPTY }));
                        let result = pre(&mut node, &mut NoEngine, owner, true, 0x2a, &mut top, &mut params, &mut []);
                        drop_client(gpu, client);
                        result
                    })
                });

                let state = node.gpu_nice.channel_preempt_state(client, channel).unwrap();
                let sync  = node.gpu_nice.pop_next_sync();
                if !published {
                    assert_eq!(result, None, "{cmd:#x}");
                    assert_eq!(rd(&top, 28), ST_BUSY_RETRY, "{cmd:#x}");
                    assert!(sync.is_none());
                    assert!(!state.gfx_unknown && !state.compute_unknown && !state.preempt_needs_sync);
                    continue;
                }

                assert_eq!(result, Some(0), "{cmd:#x}");
                assert_eq!(rd(&top, 28), ST_INVALID_STATE, "{cmd:#x}");
                let sync = sync.unwrap();
                assert_eq!((sync.client, sync.handle), (client, tsg));
                if cmd == CMD_SET_TIMESLICE {
                    assert!(sync.sched_now);
                    assert_eq!(sync.prev_applied_policy, None);
                } else {
                    assert!(state.gfx_unknown && state.compute_unknown && state.preempt_needs_sync);
                    assert!(sync.channel_preempt_now);
                }
            }
        }
    }

    #[test]
    fn direct_scheduling_status_maps_staged_replies() {
        assert_eq!(direct_sched_status(Err((ENODEV, true))), Some(ST_INVALID_STATE));
        assert_eq!(direct_sched_status(Err((ENODEV, false))), None);
        assert_eq!(direct_sched_status(Ok(ST_NOT_SUPPORTED)), None);
        assert_eq!(direct_sched_status(Ok(ST_TIMEOUT)), Some(ST_TIMEOUT));
        assert_eq!(direct_sched_status(Ok(0)), Some(0));
    }

    #[test]
    fn staged_error_distinguishes_stopped_transport_from_post_publish_enodev() {
        // Pre-publication ENODEV (transport already stopped) -> confirmed rejection.
        assert!(!is_ga10x_ambiguous_staged(Err((ENODEV, false))));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ENODEV, false))),
            (SchedSyncOutcome::UnchangedFailed, false)
        );
        assert_eq!(
            classify_ga10x_preempt_result(Err((ENODEV, false))),
            (PreemptSyncOutcome::Rejected, false)
        );

        // Post-publication ENODEV (e.g. drop_message stopped transport in wait()) -> potentially applied.
        assert!(is_ga10x_ambiguous_staged(Err((ENODEV, true))));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ENODEV, true))),
            (SchedSyncOutcome::PartialUnknown, false)
        );
        assert_eq!(
            classify_ga10x_preempt_result(Err((ENODEV, true))),
            (PreemptSyncOutcome::AmbiguousTimeout, true)
        );

        // Timeout (0x65 or post-publish ETIMEDOUT) -> ambiguous + timed_out = true.
        assert!(is_ga10x_ambiguous_staged(Ok(0x65)));
        assert_eq!(
            classify_ga10x_interleave_result(Err((ETIMEDOUT, true))),
            (SchedSyncOutcome::PartialUnknown, true)
        );
    }

    #[test]
    fn interleave_staged_error_status_preserves_620_timeouts() {
        for reply in [Ok(ST_TIMEOUT), Err((ETIMEDOUT, true)), Err((ETIMEDOUT, false))] {
            assert_eq!(interleave_staged_error_status(true, reply), ST_NOT_SUPPORTED);
            assert_eq!(interleave_staged_error_status(false, reply), ST_TIMEOUT);
        }
        assert_eq!(
            interleave_staged_error_status(true, Err((ENODEV, true))),
            ST_NOT_SUPPORTED
        );
        assert_eq!(
            interleave_staged_error_status(false, Err((ENODEV, true))),
            ST_INVALID_STATE
        );
        assert_eq!(
            interleave_staged_error_status(false, Ok(ST_INVALID_ARGUMENT)),
            ST_INVALID_ARGUMENT
        );
    }

    #[test]
    fn route_caches_key_isolate_and_purge_per_gpu() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        purge_route_caches_gpu(0xb00);
        purge_route_caches_gpu(0xc00);

        // Descendant engine cache: keyed by (gpu, class, parent_engine, alloc_key), ignores 0x9072.
        let k_empty = descendant_alloc_key(0xc7b5, &[]);
        let mut v1 = [0u8; 8];
        wr(&mut v1, 0, 1);
        wr(&mut v1, 4, 11);
        let k_ce2 = descendant_alloc_key(0xc7b5, &v1);
        assert_ne!(k_empty, k_ce2);
        assert_eq!(descendant_alloc_key(0xc9c0, &v1), 0);

        descendant_engine_cache_put(0xb00, 0xc7b5, 1, k_empty, 11);
        descendant_engine_cache_put(0xb00, 0xc7b5, 1, k_ce2, 12);
        descendant_engine_cache_put(0xb00, 0x9072, 1, 0, 99);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_empty), 11);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_ce2), 12);
        assert_eq!(descendant_engine_cache_get(0xc00, 0xc7b5, 1, k_empty), 0);
        assert_eq!(descendant_engine_cache_get(0xb00, 0x9072, 1, 0), 0);

        // Skyline cache (688 B): per-GPU and exact length match.
        let mut sky = [0u8; 688];
        wr(&mut sky, 0, 4);
        wr(&mut sky, 684, 0xdead_beef);
        skyline_cache_put(0xb00, &sky);
        let mut sky_out = [0u8; 688];
        assert!(skyline_cache_get(0xb00, &mut sky_out));
        assert_eq!(rd(&sky_out, 0), 4);
        assert_eq!(rd(&sky_out, 684), 0xdead_beef);
        let mut sky_wrong_len = [0u8; 400];
        assert!(!skyline_cache_get(0xb00, &mut sky_wrong_len));
        assert!(!skyline_cache_get(0xc00, &mut sky_out));

        purge_route_caches_gpu(0xb00);
        assert_eq!(descendant_engine_cache_get(0xb00, 0xc7b5, 1, k_empty), 0);
        assert!(!skyline_cache_get(0xb00, &mut sky_out));
    }

    #[test]
    fn host_watchdog_controls_match_expected_commands() {
        for cmd in [
            0x2080_2205,
            0x2080_2209,
            0x2080_220a,
            0x2080_220b,
            0x2080_220c,
            0x2080_2210,
        ] {
            assert!(is_host_watchdog_control(cmd), "{cmd:#x}");
        }
        for cmd in [0x2080_2204, 0x2080_2206, 0x2080_2208, 0x2080_220d, 0x2080_0130] {
            assert!(!is_host_watchdog_control(cmd), "{cmd:#x}");
        }
    }

    #[test]
    fn cuda_limit_reconcile_distinguishes_rejected_vs_ambiguous() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0xd00;
        let owner = 0x7777;
        let client = 0xc1d0_0001;
        let dev = 0xd1d0_0001;
        drop_client(gpu, client);
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            object: client,
            class: CLASS_ROOT,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: client,
            object: dev,
            class: 0x80,
            cuda_limit_refcnt: 2,
            ..EMPTY
        }));
        let slot = find_slot(client, dev).expect("device mirror present");

        // Definite rejection (copyback=false, status != 0x65) rolls back refcnt without desyncing.
        reconcile_cuda_limit(Some((slot, 1)), Ok((0x1f, false)));
        assert_eq!(table()[slot].cuda_limit_refcnt, 1);
        assert!(!table()[slot].cuda_limit_desynced);

        // Post-publish transport failure / timeout (`copyback=true` or `0x65`) latches desynced.
        table()[slot].cuda_limit_refcnt = 2;
        reconcile_cuda_limit(Some((slot, 1)), Err((-5, true)));
        assert_eq!(table()[slot].cuda_limit_refcnt, 2);
        assert!(table()[slot].cuda_limit_desynced);

        table()[slot].cuda_limit_desynced = false;
        reconcile_cuda_limit(Some((slot, 1)), Ok((0x65, false)));
        assert!(table()[slot].cuda_limit_desynced);

        drop_client(gpu, client);
    }

    #[test]
    fn cuda_limit_native_fallback_syncs_mirror_on_success_and_keeps_rollback_on_failure() {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::memory::NoOs;
        use nv_rs_core::rmapi::node::Call;
        use nv_rs_core::rmapi::server::Caller;
        use nv_rs_core::rmapi::status;
        use nv_rs_core::rmapi::system::Gpu;

        let gpu = 1u32;
        let owner = 0x7788u64;
        let client = 0xc1d0_0099u32;
        let dev = 0x0080_0099u32;

        let mut node = Node::new();
        node.gpus
            .add(Gpu {
                card: nv_rs_abi::CardInfo {
                    valid: 0,
                    pci_info: nv_rs_abi::PciInfo {
                        domain: 0,
                        bus: 0x65,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2204,
                    },
                    gpu_id: gpu,
                    interrupt_line: 0xd3,
                    reg_address: 0xa900_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x3870_0000_0000,
                    fb_size: 0x4_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(nv_rs_core::rmapi::gpu::GpuFacts::new(
                    0x1720_00a1,
                    0x2204_10de,
                    0,
                    0xa1,
                )),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        // Allocate client + device natively in `node` so native `0x0080_1909` fallback executes.
        let caller = Caller {
            owner,
            pid: 100,
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut writes = UserWrites::default();
        let mut root_top = [0u8; 0x30];
        wr(&mut root_top, 0, client);
        wr(&mut root_top, 8, client);
        wr(&mut root_top, 12, 0x0041);
        assert_eq!(
            node.execute_full(
                &mut NoOs,
                &mut NoEngine,
                &Call {
                    caller,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut root_top,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(rd(&root_top, 40), status::OK.0);

        let mut dev_top = [0u8; 0x30];
        wr(&mut dev_top, 0, client);
        wr(&mut dev_top, 4, client);
        wr(&mut dev_top, 8, dev);
        wr(&mut dev_top, 12, 0x0080);
        wr(&mut dev_top, 16, 0x1000);
        wr(&mut dev_top, 24, 56);
        let mut dev_params = [0u8; 56];
        assert_eq!(
            node.execute_full(
                &mut NoOs,
                &mut NoEngine,
                &Call {
                    caller,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut dev_top,
                &mut dev_params,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(rd(&dev_top, 40), status::OK.0);

        let result = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                drop_client(gpu, client);
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: dev,
                    class: 0x80,
                    ..EMPTY
                }));

                let slot = find_slot(client, dev).expect("device mirror present");
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 1) Failed native fallback (`value != 0` / `st != 0`) keeps rollback at 0.
                let mut fail_top = [0u8; 32];
                wr(&mut fail_top, 0, client);
                wr(&mut fail_top, 4, dev);
                wr(&mut fail_top, 8, 0x0080_1909);
                wr(&mut fail_top, 16, 0x1000);
                wr(&mut fail_top, 24, 1);
                wr(&mut fail_top, 28, status::INVALID_REQUEST.0);
                let mut fail_params = [1u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut fail_top,
                        &mut fail_params,
                        &mut [],
                    ),
                    None
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut fail_top,
                    &mut fail_params,
                    owner,
                    0,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 2) Successful native fallback on enable (`0 -> 1`) syncs Mirror::cuda_limit_refcnt to 1.
                let mut en_top = [0u8; 32];
                wr(&mut en_top, 0, client);
                wr(&mut en_top, 4, dev);
                wr(&mut en_top, 8, 0x0080_1909);
                wr(&mut en_top, 16, 0x1000);
                wr(&mut en_top, 24, 1);
                let mut en_params = [1u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut en_top,
                        &mut en_params,
                        &mut [],
                    ),
                    None
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);
                let val = node.execute_full(
                    &mut NoOs,
                    &mut NoEngine,
                    &Call {
                        caller,
                        escape: 0x2a,
                        control_node: true,
                    },
                    &mut en_top,
                    &mut en_params,
                    &mut [],
                    &mut writes,
                );
                assert_eq!(val, 0);
                assert_eq!(rd(&en_top, 28), status::OK.0);
                assert_eq!(node.gpus.facts_mut(gpu).unwrap().props.cuda_limit_refs, 1);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut en_top,
                    &mut en_params,
                    owner,
                    val,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 1);

                // 3) Balanced disable (`1 -> 0`) succeeds via native fallback and returns refcnt to 0.
                let mut dis_top = [0u8; 32];
                wr(&mut dis_top, 0, client);
                wr(&mut dis_top, 4, dev);
                wr(&mut dis_top, 8, 0x0080_1909);
                wr(&mut dis_top, 16, 0x1000);
                wr(&mut dis_top, 24, 1);
                let mut dis_params = [0u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut dis_top,
                        &mut dis_params,
                        &mut [],
                    ),
                    None
                );
                let val = node.execute_full(
                    &mut NoOs,
                    &mut NoEngine,
                    &Call {
                        caller,
                        escape: 0x2a,
                        control_node: true,
                    },
                    &mut dis_top,
                    &mut dis_params,
                    &mut [],
                    &mut writes,
                );
                assert_eq!(val, 0);
                assert_eq!(rd(&dis_top, 28), status::OK.0);
                assert_eq!(node.gpus.facts_mut(gpu).unwrap().props.cuda_limit_refs, 0);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x2a,
                    &mut dis_top,
                    &mut dis_params,
                    owner,
                    val,
                );
                assert_eq!(table()[slot].cuda_limit_refcnt, 0);

                // 4) Extra disable from count 0 is rejected with INVALID_REQUEST.
                let mut extra_top = [0u8; 32];
                wr(&mut extra_top, 0, client);
                wr(&mut extra_top, 4, dev);
                wr(&mut extra_top, 8, 0x0080_1909);
                wr(&mut extra_top, 16, 0x1000);
                wr(&mut extra_top, 24, 1);
                let mut extra_params = [0u8; 1];
                assert_eq!(
                    pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut extra_top,
                        &mut extra_params,
                        &mut [],
                    ),
                    Some(0)
                );
                assert_eq!(rd(&extra_top, 28), status::INVALID_REQUEST.0);

                drop_client(gpu, client);
            })
        });
        let _ = result;
    }

    #[test]
    fn info_v2_skips_host_fast_path_for_device_class() {
        let mut v2 = [0u8; 12];
        wr(&mut v2, 0, 1);
        wr(&mut v2, 4, 0x3d);

        let result = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(1, gsp, || {
                let g = ga10x::get(1).expect("test gpu");
                // Device class (0x0080) must NOT hit the 0x2080_0102 host fast-path;
                // it falls through to GSP-RM transport (ENODEV -> Err(-19)).
                assert_eq!(info_v2(g, 0x0080, 1, 2, 0x2080_0102, &mut v2), Err(-19));
                assert_eq!(rd(&v2, 8), 0);

                // Subdevice class (0x2080) resolves index 0x3d on the host without RPC.
                assert_eq!(info_v2(g, 0x2080, 1, 2, 0x2080_0102, &mut v2), Ok(0));
                assert_eq!(rd(&v2, 8), 1);
            })
        });
        let _ = result;
    }

    #[test]
    fn failed_record_rollback_preserves_chan_and_blocks_duplicate_retry() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0x0007_0003u32;
        let client = 0xc1e0_0003u32;
        let parent = 0xa06c_0003u32;
        let handle = 0xc56f_0003u32;

        // Fill the mirror table so `record()` hits `add() == false` and must roll back.
        let mut filled = Vec::new();
        for i in 0..MAX_MIRRORS {
            let obj = 0x7000_0000u32 + (i as u32);
            if add(Mirror {
                gpu,
                owner: 100 + (i as u64 & 1),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            }) {
                filled.push(i);
            }
        }
        assert!(!filled.is_empty());
        assert!(table().iter().all(|m| m.used));

        let (rec_res, retry_st, chan_records) =
            crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let g = ga10x::get(gpu).unwrap();
                    g.objs.test_seed_chan(0, client, parent, handle, 8);

                    let rec_res = record(
                        g,
                        Mirror {
                            gpu,
                            owner: 1,
                            client,
                            parent,
                            object: handle,
                            class: 0xc56f,
                            ..EMPTY
                        },
                    );
                    let mut user = [0u8; 0x170];
                    let retry_st = objs::channel_alloc(
                        g, client, parent, handle, 0xc56f, &mut user, 0x10_0000, 0, 0, 0, 0, false,
                        0, 0,
                    );
                    let chan_records = g.objs.test_count_chan(client, handle);
                    (rec_res, retry_st, chan_records)
                })
            });

        drop_client(gpu, client);
        assert_eq!(rec_res, Err(ST_NO_MEMORY));
        assert_eq!(retry_st, Ok(nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0));
        assert_eq!(chan_records, 1);
    }

    #[test]
    fn post_alloc_forwards_events_to_gsp_rm_as_client_rm() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        use nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES as H;
        use nv_rs_core::rmapi::event::FLAG_CLIENT_RM;
        let gpu = 0x0007_0007u32;
        let client = 0xc1e0_0007u32;
        let compute = 0xc5c0_0007u32;
        let event = 0x0079_0007u32;
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: compute,
            class: 0xc5c0,
            ..EMPTY
        }));
        // NV0005_ALLOC_PARAMETERS: hParentClient, hSrcResource, hClass, notifyIndex, data (OS event pointer).
        // TURING_COMPUTE_A notifier 1 is one of the SM-exception events libcuda waits on after a trap.
        let mut params = [0u8; 0x18];
        wr(&mut params, 0x08, 0x79);
        wr(&mut params, 0x0c, 1);
        wr(&mut params, 0x10, 0xdead_beef);
        let reply = [0u8; H];
        let mut node = Node::new();
        let (st, sent) = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_ALLOC, &reply)],
            |gsp| {
                let st = ga10x::with_test_control_gpu(gpu, gsp, || {
                    post_alloc(&mut node, client, compute, event, 0x79, &mut params, 1)
                });
                (st, gsp.test_cmdq_payload(0, H + 0x18))
            },
        );
        drop_client(gpu, client);
        assert_eq!(st, Some(0));
        // GSP_RM_ALLOC (client, parent, object, class), then the event's parameters
        assert_eq!(
            [rd(&sent, 0), rd(&sent, 4), rd(&sent, 8), rd(&sent, 12)],
            [client, compute, event, 0x79]
        );
        // hSrcResource filled in, the OS-event pointer stays kernel-side, and GSP-RM is asked to post the event
        // back to the client RM (`EVENT_POST_EVENT`) as NVIDIA's GSP client does
        assert_eq!(rd(&sent, H + 4), compute);
        assert_eq!(rd(&sent, H + 0x10), 0);
        assert_eq!(rd(&sent, H + 0x0c), FLAG_CLIENT_RM | 1);
    }

    #[test]
    fn freed_event_and_client_drop_their_queued_gsp_posts() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        use nv_rs_core::gpu::gsp_rpc::FREE_PAYLOAD_BYTES;
        let gpu = 0x0007_0008u32;
        let owner = 0x7778u64;
        let client = 0xc1e0_0008u32;
        let other = 0xc1e0_0009u32;
        let compute = 0xc5c0_0008u32;
        let event = 0x0079_0008u32;
        let event2 = 0x0079_0009u32;
        drop_client(gpu, client);
        for (parent, object, class) in [
            (0, client, CLASS_ROOT),
            (client, compute, 0xc5c0),
            (compute, event, 0x79),
        ] {
            assert!(add(Mirror {
                gpu,
                owner,
                client,
                parent,
                object,
                class,
                ..EMPTY
            }));
        }
        let free_reply = [0u8; FREE_PAYLOAD_BYTES];
        let mut node = Node::new();
        // `queued`: what the IRQ drain or an earlier RPC `wait()` read and gpu_events has not delivered yet
        let mut free_with_queued = |queued: &[(u32, u32)], free: &mut dyn FnMut(&mut Node)| {
            crate::ga10x_gsp::with_test_rm_replies(&[(fw::function::FREE, &free_reply)], |gsp| {
                for &(c, e) in queued {
                    gsp.test_post_event(c, e);
                }
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    free(&mut node);
                    let g = ga10x::get(gpu).unwrap();
                    let mut left = std::vec::Vec::new();
                    while let Some(pe) = g.take_gsp_posted_event() {
                        left.push((pe.client, pe.event));
                    }
                    left
                })
            })
        };
        let after_event_free = free_with_queued(
            &[
                (client, event),
                (other, event),
                (client, event2),
                (client, event),
            ],
            &mut |node| {
                assert_eq!(
                    rm_free_object(&mut node.gpu_nice, client, compute, event, true),
                    Some(Ok(0))
                );
            },
        );
        let after_client_free = free_with_queued(&after_event_free, &mut |node| {
            assert_eq!(free_client(&mut node.gpu_nice, client, owner), 0);
        });
        drop_client(gpu, client);
        // the freed event's posts go; another client's post for the same handle and the client's other event stay
        assert_eq!(after_event_free, [(other, event), (client, event2)]);
        // the freed client's posts go
        assert_eq!(after_client_free, [(other, event)]);
    }

    #[test]
    fn gsp_posts_wake_only_events_on_the_posting_gpu() {
        use nv_rs_core::rmapi::event::{Event, OsEvent, CLASS_OS_EVENT};
        unsafe extern "C" {
            fn nv_rs_test_fast_nonstall_clear_posts();
            fn nv_rs_test_fast_nonstall_posted_count(owner: u64) -> u32;
        }
        let gpu = 0x0007_000au32;
        let other_gpu = 0x0007_000bu32;
        let client = 0xc1e0_000au32;
        let stale = 0x0079_000au32;
        let live = 0x0079_000bu32;
        let (file_other, file_ours) = (0x7779u64, 0x777au64);
        let mut node = Node::new();
        // `(client, stale)` is another owner's event on `other_gpu` (the handles of a client whose free
        // `gpu`'s GSP-RM refused, reused there); `(client, live)` is an event on `gpu`
        let registered = [(1, file_other, stale, other_gpu), (2, file_ours, live, gpu)];
        for (serial, file, handle, gpu_id) in registered {
            let fd = serial as u32;
            *node.classes.events.os.ensure_slot().unwrap() = Some(OsEvent {
                client,
                fd,
                file,
                serial,
            });
            *node.classes.events.events.ensure_slot().unwrap() = Some(Event {
                client,
                handle,
                class: CLASS_OS_EVENT,
                source: 0x2080_000a,
                notify_index: 0,
                record: serial,
                callback_fn: 0,
                callback_arg: 0,
                nonstall: false,
                gpu_id,
            });
        }
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        crate::ga10x_gsp::with_test_rm_replies(&[], |gsp| {
            // by handle, then by notifier index (hEvent 0)
            for e in [stale, live, 0] {
                gsp.test_post_event(client, e);
            }
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut remaining = MAX_MM_OPS_PER_DRAIN;
                unsafe { gpu_events((&raw mut node).cast(), gpu, 0, &mut remaining) };
                assert!(!ga10x::get(gpu).unwrap().has_posted_events());
            });
        });
        let posted = unsafe {
            [
                nv_rs_test_fast_nonstall_posted_count(file_other),
                nv_rs_test_fast_nonstall_posted_count(file_ours),
            ]
        };
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        // `gpu`'s records never reach the event on `other_gpu`; the one on `gpu` gets its own and the by-index one
        assert_eq!(posted, [0, 2]);
    }

    #[test]
    fn post_alloc_reserves_mirror_slot_before_channel_or_share_alloc() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0x0007_0006u32;
        let client = 0xc1e0_0006u32;
        let tsg = 0xa06c_0006u32;
        let share = 0x9067_0006u32;
        let chan = 0xc56f_0006u32;

        // Seed parent TSG mirror and fill every remaining mirror slot.
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: tsg,
            class: 0xa06c,
            ..EMPTY
        }));
        for i in 0..MAX_MIRRORS {
            let obj = 0x7100_0000u32 + (i as u32);
            let _ = add(Mirror {
                gpu,
                owner: 100 + (i as u64 % 3),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            });
        }
        assert!(!has_mirror_slots(1));

        let mut node = Node::new();
        let mut share_params = [0u8; 12];
        let mut chan_params = [0u8; 0x170];
        let (share_res, chan_res, share_cnt, chan_cnt) =
            crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let share_res =
                        post_alloc(&mut node, client, tsg, share, 0x9067, &mut share_params, 1);
                    let chan_res =
                        post_alloc(&mut node, client, tsg, chan, 0xc56f, &mut chan_params, 1);
                    let g = ga10x::get(gpu).unwrap();
                    (
                        share_res,
                        chan_res,
                        g.objs.test_count_share(client, share),
                        g.objs.test_count_chan(client, chan),
                    )
                })
            });

        drop_client(gpu, client);
        assert_eq!(share_res, Some(ST_NO_MEMORY));
        assert_eq!(chan_res, Some(ST_NO_MEMORY));
        assert_eq!(share_cnt, 0);
        assert_eq!(chan_cnt, 0);
    }

    #[test]
    fn ensure_client_rejects_short_zero_status_reply_without_releasing_retired_trees() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0041);
        // Short reply (0 bytes < RM_ALLOC_HEADER_BYTES) with status 0 must fail `rm_alloc_staged`
        // and leave retired trees and their kernel-side state intact.
        let replies = [(func::GSP_RM_ALLOC, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                ga10x::get(gpu).unwrap().objs.test_seed_chan(0, client, 4, 5, 8);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());

                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert!(retired_devices_holding(client, 5).next().is_some());
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_chan(client, 5), 1);
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn post_device_free_copies_back_definite_firmware_status_to_escape_buffer() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::channel::NoEngine;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0042);
        for (answer, kernel_side_left, retired) in [
            (objs::ST_OBJECT_NOT_FOUND, 0, false),
            (ST_INVALID_STATE, 1, false),
            (ST_TIMEOUT, 1, true),
        ] {
            let replies = [(func::FREE, answer, &[][..])];
            crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    add_device_tree(gpu, owner, client, [3, 4, 5]);
                    ga10x::get(gpu).unwrap().objs.test_seed_chan(0, client, 4, 5, 8);

                    let mut top = [0u8; 16];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, 3);
                    wr(&mut top, 12, 0);
                    post(
                        &mut node,
                        &mut nv_rs_core::rmapi::memory::NoOs,
                        &mut NoEngine,
                        0x29,
                        &mut top,
                        &mut [],
                        owner,
                        0,
                    );
                    assert_eq!(rd(&top, 12), answer);
                    assert!(find(client, 3).is_none() && find(client, 5).is_none());
                    assert_eq!(retired_devices_holding(client, 5).next().is_some(), retired);
                    assert_eq!(
                        ga10x::get(gpu).unwrap().objs.test_count_chan(client, 5),
                        kernel_side_left
                    );
                    clear_client_mirrors(client);
                });
            });
        }

        // Native failure (`top[12..16] != 0`) must return early without calling GSP-RM or touching mirrors.
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                let mut top = [0u8; 16];
                wr(&mut top, 0, client);
                wr(&mut top, 4, client);
                wr(&mut top, 8, 3);
                wr(&mut top, 12, ST_INVALID_ARGUMENT);
                post(
                    &mut node,
                    &mut nv_rs_core::rmapi::memory::NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top,
                    &mut [],
                    owner,
                    0,
                );
                assert_eq!(rd(&top, 12), ST_INVALID_ARGUMENT);
                assert!(find(client, 3).is_some());
                clear_client_mirrors(client);
            });
        });

        // Non-device FREE must keep escape status 0 even when firmware returns an error.
        let replies = [(func::FREE, objs::ST_OBJECT_NOT_FOUND, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                let mut top = [0u8; 16];
                wr(&mut top, 0, client);
                wr(&mut top, 4, 4);
                wr(&mut top, 8, 5);
                wr(&mut top, 12, 0);
                post(
                    &mut node,
                    &mut nv_rs_core::rmapi::memory::NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top,
                    &mut [],
                    owner,
                    0,
                );
                assert_eq!(rd(&top, 12), 0);
                assert!(find(client, 5).is_none());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn refused_device_free_retains_tsg_until_client_teardown_or_recreation() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};

        let (gpu, owner, client) = (7, 1, 0xc1d0_0043);
        let tsg_handle = 0xa06c_0001u32;

        // Path A: timed-out device FREE -> terminal INVALID_STATE retry -> confirmed client teardown frees TSG.
        let freed = [0u8; 16];
        let replies = [
            (func::FREE, ST_TIMEOUT, &[][..]),
            (func::FREE, ST_INVALID_STATE, &[][..]),
            (func::FREE, 0, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: 0,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                ga10x::get(gpu).unwrap().objs.test_seed_tsg(0, client, 3, tsg_handle);

                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, 3, true), Some(Ok(ST_TIMEOUT)));
                assert!(retired_devices_holding(client, 5).next().is_some());
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_tsg(client, tsg_handle), 1);

                let st = retry_retired(&mut node.gpu_nice, || owned_retired_device(owner, Some(gpu), client, 5));
                assert_eq!(st, Some(ST_INVALID_STATE));
                // Terminal refusal: device mirrors are gone, TSG stays until client teardown.
                assert!(retired_devices_holding(client, 5).next().is_none());
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_tsg(client, tsg_handle), 1);

                free_client(&mut node.gpu_nice, client, owner);
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_tsg(client, tsg_handle), 0);
                clear_client_mirrors(client);
            });
        });

        // Path B: timed-out device FREE -> terminal INVALID_STATE retry -> client recreation via
        // `ensure_client` (`release_retired_trees_of`) frees the retained TSG.
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            (func::FREE, ST_TIMEOUT, &[][..]),
            (func::FREE, ST_INVALID_STATE, &[][..]),
            (func::GSP_RM_ALLOC, 0, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                ga10x::get(gpu).unwrap().objs.test_seed_tsg(0, client, 3, tsg_handle);

                assert_eq!(rm_free_object(&mut node.gpu_nice, client, client, 3, true), Some(Ok(ST_TIMEOUT)));
                let st = retry_retired(&mut node.gpu_nice, || owned_retired_device(owner, Some(gpu), client, 5));
                assert_eq!(st, Some(ST_INVALID_STATE));
                assert!(retired_devices_holding(client, 5).next().is_none());
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_tsg(client, tsg_handle), 1);

                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert_eq!(ga10x::get(gpu).unwrap().objs.test_count_tsg(client, tsg_handle), 0);
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn release_retired_tree_on_gpu_a_preserves_gpu_b_modeset_records() {
        let (gpu_a, gpu_b, owner, client) = (7, 8, 1, 0xc1d0_0044);
        let (h_dev, h_mem, h_ctx) = (0x8000_0001u32, 0x8000_0002u32, 0x8000_0003u32);
        let empty: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&empty, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&empty, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    purge_modeset_client(None, client);

                    // Seed a retired device `h_dev` on GPU A with its own modeset records.
                    add_device_tree(gpu_a, owner, client, [h_dev, 0x8000_0010, 0x8000_0011]);
                    assert!(record_modeset_mem(gpu_a, client, h_dev, h_mem, true, 0x10_0000, 0x1000, 0));
                    assert!(record_modeset_ctx(gpu_a, client, h_dev, h_ctx, h_mem, 0, 0, 0xfff));
                    mark_retiring(&mut node.gpu_nice, None, find(client, h_dev).unwrap());

                    // Seed live modeset memory and ContextDMA records under the same `(client, h_dev)` on GPU B.
                    assert!(record_modeset_mem(gpu_b, client, h_dev, h_mem, true, 0x20_0000, 0x2000, 0));
                    assert!(record_modeset_ctx(gpu_b, client, h_dev, h_ctx, h_mem, 0, 0, 0x1fff));

                    // Releasing GPU A's retired tree must purge GPU A's records without touching GPU B's.
                    release_retired_trees_of(ga10x::get(gpu_a).unwrap(), client);

                    assert!(lookup_modeset_ctxdma(gpu_a, client, h_ctx).is_none());
                    assert_eq!(
                        lookup_modeset_ctxdma(gpu_b, client, h_ctx),
                        Some(Ok((true, 0x20_0000, 0x1fff, 0, 0)))
                    );

                    purge_modeset_client(None, client);
                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn ensure_client_frees_published_unconfirmed_root_when_no_retired_tree() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0045);
        // Short status-0 reply marks the root ALLOC as published-but-unconfirmed (`Err((EIO, true))`).
        // With no retired tree holding `client`, `ensure_client` must send a cleanup `FREE`
        // before returning `false` so firmware does not leak the client handle.
        let freed = [0u8; 16];
        let replies = [
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_client_mirrors(client);
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_root(gpu, client).is_none());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn handle_reuse_retries_are_scoped_to_destination_gpu() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};

        let (gpu_a, gpu_b, owner, client) = (7, 8, 1, 0xc1d0_0046);
        let src_client = 0xc1d0_0047;
        let src_handle = 0x5000_0001u32;
        let created_root = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let dup_ok = [0u8; 28];
        // GPU A must receive zero RPCs while GPU B reuses handle `5`.
        let replies_a: [(u32, u32, &[u8]); 0] = [];
        let replies_b = [
            (func::GSP_RM_ALLOC, 0u32, &created_root[..]),
            (func::DUP_OBJECT, 0u32, &dup_ok[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);

                    // Retired device tree on GPU A holding handle `5`.
                    add_device_tree(gpu_a, owner, client, [3, 4, 5]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                    assert_eq!(owned_retired_device(owner, Some(gpu_a), client, 5).map(|m| m.gpu), Some(gpu_a));
                    assert!(owned_retired_device(owner, Some(gpu_b), client, 5).is_none());

                    // Source object on GPU B; DUP into `(client, 5)` on GPU B must not retry GPU A.
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client: src_client,
                        parent: src_client,
                        object: src_handle,
                        class: 0x003e,
                        ..EMPTY
                    }));
                    let mut top = [0u8; 28];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, 5);
                    wr(&mut top, 12, src_client);
                    wr(&mut top, 16, src_handle);
                    wr(&mut top, 20, 0);
                    assert_eq!(
                        post_dup_object(&mut node, &mut nv_rs_core::rmapi::memory::NoOs, &top, owner),
                        Some(0)
                    );
                    assert!(find(client, 5).is_some_and(|m| m.gpu == gpu_b));
                    assert!(owned_retired_device(owner, Some(gpu_a), client, 5).is_some());

                    // Remove the live DUP destination before seeding the second tree so the
                    // one-live-mirror invariant for `(client, 5)` holds.
                    drop_subtree(&mut node.gpu_nice, None, false, gpu_b, client, 5);
                    assert!(find(client, 5).is_none());

                    // A retired tree on GPU A must not hide a same-owner retired tree on GPU B.
                    add_device_tree(gpu_b, owner, client, [6, 7, 5]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());
                    assert!(find(client, 5).is_none());
                    assert_eq!(
                        owned_retired_device(owner, Some(gpu_a), client, 5).map(|m| (m.gpu, m.object)),
                        Some((gpu_a, 3))
                    );
                    assert_eq!(
                        owned_retired_device(owner, Some(gpu_b), client, 5).map(|m| (m.gpu, m.object)),
                        Some((gpu_b, 6))
                    );

                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);
                });
            });
        });
    }

    #[test]
    fn sync_gpu_stops_sweep_after_timeout_preserving_earlier_releases() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0048);
        let freed = [0u8; 16];
        // Three retired trees plus one live orphaned device: 1st succeeds, 2nd times out,
        // 3rd stays retired without an RPC, and the 4th live device is retired without an RPC.
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                clear_sync_gpu_device_cursor(gpu);
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                add_device_tree(gpu, owner, client, [6, 7, 8]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());
                add_device_tree(gpu, owner, client, [9, 10, 11]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 9).unwrap());
                add_device_tree(gpu, owner, client, [12, 13, 14]);

                assert!(sync_gpu(&mut node, gpu).released);
                assert!(retired_devices_holding(client, 5).next().is_none());
                assert!(retired_devices_holding(client, 8).next().is_some());
                assert!(retired_devices_holding(client, 11).next().is_some());
                assert!(find(client, 12).is_none());
                assert!(find(client, 14).is_none());
                assert!(retired_devices_holding(client, 12).next().is_some());
                assert!(retired_devices_holding(client, 14).next().is_some());
                clear_client_mirrors(client);
                clear_sync_gpu_device_cursor(gpu);
            });
        });
    }

    #[test]
    fn pre_rm_free_retries_exact_retired_device_behind_descendant_on_other_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::channel::NoEngine;

        let (gpu_a, gpu_b, owner, client) = (7, 8, 1, 0xc1d0_0049);
        let freed = [0u8; 16];
        let replies_a = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    // Retired device H=5 on GPU A, then a newer retired tree D=6 on GPU B
                    // holding H=5 as a descendant (prepended ahead of GPU A's H=5 in bucket).
                    add_device_tree(gpu_a, owner, client, [5, 20, 21]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 5).unwrap());
                    add_device_tree(gpu_b, owner, client, [6, 7, 5]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());
                    assert_eq!(
                        retired_devices_holding(client, 5).next().map(|m| (m.gpu, m.object)),
                        Some((gpu_b, 6))
                    );

                    let mut top = [0u8; 16];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, 5);
                    assert_eq!(
                        pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut []),
                        Some(0)
                    );
                    assert_eq!(rd(&top, 12), 0);
                    assert!(retired_devices_holding(client, 5).find(|m| m.object == 5).is_none());
                    assert!(retired_devices_holding(client, 5).find(|m| m.object == 6).is_some());
                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn ensure_client_short_reply_unconfirmed_free_retains_pending_root_for_retry_and_close() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client) = (7, 1, 0xc1d0_004a);
        let freed = [0u8; 16];
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // Attempt 1: short status-0 ALLOC reply + timed-out cleanup FREE -> pending root retained.
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Attempt 2 (same owner): reconciles pending root via FREE, then allocates root cleanly.
            (func::FREE, 0u32, &freed[..]),
            (func::GSP_RM_ALLOC, 0u32, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_client_mirrors(client);
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_root(gpu, client).is_none());
                assert!(find_pending_root(gpu, client).is_some());
                // Another owner cannot steal or free the pending root handle.
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert!(find_pending_root(gpu, client).is_some());
                // Same owner retries: reconciles pending root and succeeds.
                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_pending_root(gpu, client).is_none());
                assert!(find_root(gpu, client).is_some());
                clear_client_mirrors(client);
            });
        });

        // Second half: `close` must also reach and free the pending root.
        let close_replies = [
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&close_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_pending_root(gpu, client).is_some());
                close(&mut node.gpu_nice, owner);
                assert!(find_pending_root(gpu, client).is_none());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn ensure_client_short_reply_with_retired_tree_keeps_pending_root_without_freeing_by_handle() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, old_owner, new_owner, client) = (7, 1, 2, 0xc1d0_004b);
        let freed = [0u8; 16];
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // 1. Short ALLOC reply while retired device tree exists: must NOT issue FREE.
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            // 2. Retry while retired tree still exists: still must NOT issue FREE; receives DUPLICATE_NAME.
            (func::GSP_RM_ALLOC, status::INSERT_DUPLICATE_NAME.0, &[][..]),
            // 3. `sync_gpu` frees the retired device tree.
            (func::FREE, 0u32, &freed[..]),
            // 4. Now retired trees are gone: `ensure_client` reconciles pending root via FREE, then allocates.
            (func::FREE, 0u32, &freed[..]),
            (func::GSP_RM_ALLOC, 0u32, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                add_device_tree(gpu, old_owner, client, [3, 4, 5]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());

                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, new_owner));
                assert!(find_root(gpu, client).is_none());
                assert!(find_pending_root(gpu, client).is_some());
                assert!(has_retired_trees_of(gpu, client));

                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, new_owner));
                assert!(find_pending_root(gpu, client).is_some());
                assert!(has_retired_trees_of(gpu, client));

                assert!(sync_gpu(&mut node, gpu).released);
                assert!(!has_retired_trees_of(gpu, client));

                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, new_owner));
                assert!(find_pending_root(gpu, client).is_none());
                assert!(find_root(gpu, client).is_some());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn reconcile_retained_tsg_scoped_to_destination_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner, client, h_tsg) = (7, 8, 1, 0xc1d0_004c, 0x8000_0099);
        let replies_a = [
            // Initial `free_tsg` times out, leaving GPU A's TSG slot retained (non-Live).
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Destination GPU A retry hits GPU A's retained TSG and times out.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Unscoped FREE retry (`None`) searches all owned GPUs and hits GPU A.
            (func::FREE, status::TIMEOUT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    clear_client_mirrors(client);
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror { gpu: gpu_b, owner, client, object: client, ..EMPTY }));
                    let g_a = ga10x::get(gpu_a).unwrap();
                    g_a.objs.test_seed_tsg(0, client, 3, h_tsg);
                    assert_eq!(objs::free_tsg(g_a, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    // Destination GPU B must not be blocked by GPU A's retained TSG.
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_b)), None);
                    // Destination GPU A retries GPU A's retained TSG.
                    assert_eq!(
                        reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_a)),
                        Some(status::TIMEOUT.0)
                    );
                    // Unscoped FREE path (`None`) still searches all owned GPUs and hits GPU A.
                    assert_eq!(
                        reconcile_retained_tsg(owner, client, h_tsg, None),
                        Some(status::TIMEOUT.0)
                    );
                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn reconcile_retained_tsg_unscoped_retries_all_matching_gpus() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner, client, h_tsg) = (7, 8, 1, 0xc1d0_004e, 0x8000_009a);
        let freed = [0u8; 16];
        let replies_a = [
            // Initial `free_tsg` times out, leaving GPU A's TSG slot retained.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Unscoped FREE retry succeeds on GPU A and retires its slot.
            (func::FREE, 0u32, &freed[..]),
        ];
        let replies_b = [
            // Initial `free_tsg` times out, leaving GPU B's TSG slot retained.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // First unscoped FREE retry still hits GPU B after GPU A succeeds, and times out.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Second unscoped FREE retry succeeds on GPU B and retires its slot.
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    RETAINED_TSG_RETRY_CURSOR.store(0, core::sync::atomic::Ordering::Relaxed);
                    clear_client_mirrors(client);
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror { gpu: gpu_b, owner, client, object: client, ..EMPTY }));

                    let g_a = ga10x::get(gpu_a).unwrap();
                    g_a.objs.test_seed_tsg(0, client, 3, h_tsg);
                    assert_eq!(objs::free_tsg(g_a, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    let g_b = ga10x::get(gpu_b).unwrap();
                    g_b.objs.test_seed_tsg(0, client, 3, h_tsg);
                    assert_eq!(objs::free_tsg(g_b, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    // GPU A succeeds, but GPU B fails: unscoped FREE must retry both and preserve
                    // GPU B's nonzero failure status rather than returning NV_OK.
                    assert_eq!(
                        reconcile_retained_tsg(owner, client, h_tsg, None),
                        Some(status::TIMEOUT.0)
                    );
                    // GPU A's retained slot is already gone (no further RPC).
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_a)), None);

                    // Retrying again retires GPU B and now returns NV_OK.
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, None), Some(0));
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_b)), None);
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, None), None);
                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn reconcile_retained_tsg_unscoped_stops_after_first_timeout() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner, client, h_tsg) = (7, 8, 1, 0xc1d0_004f, 0x8000_009b);
        let freed = [0u8; 16];
        let replies_a = [
            // Initial `free_tsg` times out, leaving GPU A's TSG slot retained.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // First unscoped sweep hits GPU A and times out: must stop before GPU B and advance cursor.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Second unscoped sweep starts at GPU B (retiring it), then wraps to GPU A which still times out.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Third unscoped sweep succeeds on GPU A.
            (func::FREE, 0u32, &freed[..]),
        ];
        let replies_b = [
            // Initial `free_tsg` times out, leaving GPU B's TSG slot retained.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // GPU B is NOT called during the first sweep; it is retired during the second sweep
            // even though GPU A continues timing out.
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    RETAINED_TSG_RETRY_CURSOR.store(0, core::sync::atomic::Ordering::Relaxed);
                    clear_client_mirrors(client);
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror { gpu: gpu_b, owner, client, object: client, ..EMPTY }));

                    let g_a = ga10x::get(gpu_a).unwrap();
                    g_a.objs.test_seed_tsg(0, client, 3, h_tsg);
                    assert_eq!(objs::free_tsg(g_a, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    let g_b = ga10x::get(gpu_b).unwrap();
                    g_b.objs.test_seed_tsg(0, client, 3, h_tsg);
                    assert_eq!(objs::free_tsg(g_b, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    let seq_b_before = g_b.test_gsp().test_rpc_seq();
                    // First unscoped sweep times out on GPU A and stops without touching GPU B.
                    assert_eq!(
                        reconcile_retained_tsg(owner, client, h_tsg, None),
                        Some(status::TIMEOUT.0)
                    );
                    assert_eq!(ga10x::get(gpu_b).unwrap().test_gsp().test_rpc_seq(), seq_b_before);

                    // Second unscoped sweep starts at GPU B (cursor advanced past A), retires GPU B,
                    // then wraps to GPU A which still times out and preserves TIMEOUT.
                    assert_eq!(
                        reconcile_retained_tsg(owner, client, h_tsg, None),
                        Some(status::TIMEOUT.0)
                    );
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_b)), None);

                    // Third unscoped sweep retires GPU A and returns NV_OK.
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, None), Some(0));
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, None), None);
                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn other_gpu_root_does_not_block_owned_retired_device_free_retry() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu_a, gpu_b, owner_a, owner_b, client) = (7, 8, 1, 2, 0xc1d0_004d);
        let freed = [0u8; 16];
        let replies_a: [(u32, u32, &[u8]); 0] = [];
        let replies_b = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    let mut engine = nv_rs_core::rmapi::channel::NoEngine;
                    clear_client_mirrors(client);

                    // Owner A's root mirror on GPU A appears first in `MIRRORS`.
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner: owner_a,
                        client,
                        object: client,
                        ..EMPTY
                    }));
                    // Owner B has a retained root + retired device tree on GPU B (native client gone).
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner: owner_b,
                        client,
                        object: client,
                        ..EMPTY
                    }));
                    add_device_tree(gpu_b, owner_b, client, [3, 4, 5]);
                    mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                    assert!(owns_client(&node, owner_b, client));

                    let mut top = [0u8; 16];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, 3);
                    wr(&mut top, 12, 0);
                    assert_eq!(
                        pre(&mut node, &mut engine, owner_b, true, 0x29, &mut top, &mut [], &mut []),
                        Some(0)
                    );
                    assert_eq!(rd(&top, 12), 0);
                    assert!(owned_retired_device(owner_b, Some(gpu_b), client, 3).is_none());

                    clear_client_mirrors(client);
                });
            });
        });
    }

    #[test]
    fn alloc_and_dup_retired_device_retry_notifies_backing_reclaimer() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client) = (7, 1, 0xc1d0_004e);
        let (src_client, src_handle) = (0xc1d0_004f, 0x5000_0002u32);
        let freed = [0u8; 16];
        let alloc_ok = [0u8; 28];
        let dup_ok = [0u8; 28];
        let replies = [
            // 1. `post_alloc` confirms the retired device FREE (device 3 holding handle 5),
            //    then allocates a firmware-backed object (`0x2081`) under parent device 9.
            (func::FREE, 0u32, &freed[..]),
            (func::GSP_RM_ALLOC, 0u32, &alloc_ok[..]),
            // 2. `post_dup_object` confirms the second retired device FREE (device 6 holding handle 8),
            //    then duplicates `src_handle` into `(client, 8)`.
            (func::FREE, 0u32, &freed[..]),
            (func::DUP_OBJECT, 0u32, &dup_ok[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                clear_client_mirrors(src_client);

                let prev_pending = crate::uvm_interface_ffi::test_swap_pending_backings(true);
                crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.set(0));

                // ALLOC path: retired device 3 holds handle 5 under parent device 9.
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    ..EMPTY
                }));
                add_device_tree(gpu, owner, client, [3, 4, 5]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: 9,
                    class: 0x80,
                    ..EMPTY
                }));
                let _ = post_alloc(&mut node, client, 9, 5, 0x2081, &mut [], owner);
                let after_alloc =
                    crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
                assert_eq!(after_alloc, 1);

                // DUP path: retired device 6 holds handle 8.
                add_device_tree(gpu, owner, client, [6, 7, 8]);
                mark_retiring(&mut node.gpu_nice, None, find(client, 6).unwrap());
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client: src_client,
                    parent: src_client,
                    object: src_handle,
                    class: 0x003e,
                    ..EMPTY
                }));
                let mut top = [0u8; 28];
                wr(&mut top, 0, client);
                wr(&mut top, 4, client);
                wr(&mut top, 8, 8);
                wr(&mut top, 12, src_client);
                wr(&mut top, 16, src_handle);
                wr(&mut top, 20, 0);
                assert_eq!(
                    post_dup_object(&mut node, &mut nv_rs_core::rmapi::memory::NoOs, &top, owner),
                    Some(0)
                );
                let after_dup =
                    crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
                assert_eq!(after_dup, 2);

                crate::uvm_interface_ffi::test_swap_pending_backings(prev_pending);
                clear_client_mirrors(client);
                clear_client_mirrors(src_client);
            });
        });
    }

    #[test]
    fn unconfirmed_root_free_stays_out_of_live_path_and_reconciles_on_reuse() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0050);
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // 1. `free_client` times out (firmware actually freed the root, reply lost).
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // 2. Same owner reuses `client`: `ensure_client` reconciles pending FREE (gets
            //    OBJECT_NOT_FOUND = confirmed gone) and allocates a fresh firmware root.
            (func::FREE, objs::ST_OBJECT_NOT_FOUND, &[][..]),
            (func::GSP_RM_ALLOC, 0u32, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    ..EMPTY
                }));

                assert_eq!(free_client(&mut node.gpu_nice, client, owner), status::TIMEOUT.0);
                // Root is out of the live table and tracked in `PendingRoot`.
                assert!(find_root(gpu, client).is_none());
                assert!(find_pending_root(gpu, client).is_some());
                // Another owner cannot steal the pending root.
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner + 1));
                assert!(find_root(gpu, client).is_none());
                // Same owner reuses `client`: reconciles pending FREE and allocates fresh root.
                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_pending_root(gpu, client).is_none());
                assert!(find_root(gpu, client).is_some_and(|r| r.owner == owner));

                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn post_dup_object_rejects_duplicate_live_dst_handle_without_dropping_existing() {
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner) = (7, 8, 1);
        let (client, src_client, h_live, src_handle) =
            (0xc1d0_0051, 0xc1d0_0052, 0x0000_0080u32, 0x5000_0003u32);
        let replies_a: [(u32, u32, &[u8]); 0] = [];
        let replies_b: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);

                    // Client holds a live device `h_live` on GPU A.
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        object: client,
                        ..EMPTY
                    }));
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        parent: client,
                        object: h_live,
                        class: 0x80,
                        ..EMPTY
                    }));
                    // Source object lives on GPU B.
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client: src_client,
                        parent: src_client,
                        object: src_handle,
                        class: 0x003e,
                        ..EMPTY
                    }));

                    let mut top = [0u8; 28];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, h_live);
                    wr(&mut top, 12, src_client);
                    wr(&mut top, 16, src_handle);
                    wr(&mut top, 20, 0);

                    assert_eq!(
                        post_dup_object(
                            &mut node,
                            &mut nv_rs_core::rmapi::memory::NoOs,
                            &top,
                            owner
                        ),
                        Some(status::INSERT_DUPLICATE_NAME.0)
                    );
                    // Existing live mirror on GPU A is untouched and no duplicate was added.
                    assert_eq!(find(client, h_live).map(|m| m.gpu), Some(gpu_a));
                    assert_eq!(mirrors_of(client, h_live).count(), 1);

                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);
                });
            });
        });
    }

    #[test]
    fn pending_root_table_full_returns_false_and_blocks_new_root_alloc() {
        let (gpu, owner) = (7, 1);
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_pending_roots_gpu(gpu);
                for i in 0..MAX_PENDING_ROOTS_PER_GPU {
                    assert!(record_pending_root(gpu, 0xc1d0_1000 + i as u32, owner, false));
                }
                // Updating an existing entry still succeeds.
                assert!(record_pending_root(gpu, 0xc1d0_1000, owner, true));
                // 65th distinct (gpu, client) returns false instead of silently dropping.
                let overflow_client = 0xc1d0_2000;
                assert!(!record_pending_root(gpu, overflow_client, owner, false));
                assert!(find_pending_root(gpu, overflow_client).is_none());
                // `ensure_client` fails closed before issuing `rm_alloc_staged` (empty replies).
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), overflow_client, owner));
                assert!(find_root(gpu, overflow_client).is_none());
                clear_pending_roots_gpu(gpu);
            });
        });
    }

    #[test]
    fn pending_root_free_confirmed_on_invalid_client_clears_record() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let (gpu, owner, client) = (7, 1, 0xc1d0_0053);
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // 1. Short ALLOC reply + INVALID_CLIENT on cleanup FREE -> root confirmed absent,
            //    so NO pending root is left behind.
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            (func::FREE, status::INVALID_CLIENT.0, &[][..]),
            // 2. Existing pending root whose `ensure_client` FREE gets INVALID_CLIENT is cleared
            //    and the fresh ALLOC succeeds.
            (func::FREE, status::INVALID_CLIENT.0, &[][..]),
            (func::GSP_RM_ALLOC, 0u32, &created[..]),
            // 3. Orphaned pending root in `sync_gpu` whose FREE gets INVALID_CLIENT is cleared.
            (func::FREE, status::INVALID_CLIENT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);

                // Case 1: cleanup FREE after ambiguous ALLOC returns INVALID_CLIENT.
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_pending_root(gpu, client).is_none());

                // Case 2: pending root cleared by INVALID_CLIENT in `ensure_client`.
                assert!(record_pending_root(gpu, client, owner, false));
                assert!(ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                assert!(find_pending_root(gpu, client).is_none());
                assert!(find_root(gpu, client).is_some());
                clear_client_mirrors(client);

                // Case 3: orphaned pending root cleared by INVALID_CLIENT in `sync_gpu`.
                assert!(record_pending_root(gpu, client, owner, false));
                let idx = find_pending_root(gpu, client).unwrap();
                pending_roots()[idx].orphaned = true;
                assert!(sync_gpu(&mut node, gpu).released);
                assert!(find_pending_root(gpu, client).is_none());
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn close_stops_pending_root_retries_after_first_timeout_on_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner) = (7, 8, 1);
        let (client_a1, client_a2, client_b) = (0xc1d0_0054, 0xc1d0_0055, 0xc1d0_0056);
        let freed = [0u8; 16];
        // Only ONE timeout reply on GPU A: `close` must stop retrying `client_a1` and skip
        // sending any FREE for `client_a2` on GPU A, while still freeing `client_b` on GPU B.
        let replies_a = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let replies_b = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);

                    assert!(record_pending_root(gpu_a, client_a1, owner, false));
                    assert!(record_pending_root(gpu_a, client_a2, owner, false));
                    assert!(record_pending_root(gpu_b, client_b, owner, false));

                    close(&mut node.gpu_nice, owner);

                    let idx_a1 = find_pending_root(gpu_a, client_a1).unwrap();
                    let idx_a2 = find_pending_root(gpu_a, client_a2).unwrap();
                    assert!(pending_roots()[idx_a1].orphaned);
                    assert!(pending_roots()[idx_a2].orphaned);
                    assert!(find_pending_root(gpu_b, client_b).is_none());

                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);
                });
            });
        });
    }

    #[test]
    fn vf_client_alloc_and_sync_gpu_sweep_fenced_against_pending_root() {
        let (gpu, owner, client) = (7, 1, 0xc1d0_0057);
        // Empty reply queue: `sync_gpu` must NOT issue `rm_free` for a VF-owned client handle.
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client);

                // Pending root blocks VF reuse via `mirrored_client_exists`.
                assert!(!mirrored_client_exists(gpu, client));
                assert!(record_pending_root(gpu, client, owner, false));
                assert!(mirrored_client_exists(gpu, client));

                // Even if an orphaned pending root coexisted with a VF-owned client handle,
                // `sync_gpu` skips freeing it.
                let idx = find_pending_root(gpu, client).unwrap();
                pending_roots()[idx].orphaned = true;
                ga10x::get(gpu).unwrap().vf.test_seed_client_handle(client);
                assert!(!sync_gpu(&mut node, gpu).released);
                assert!(find_pending_root(gpu, client).is_some());

                // `clear_pending_root_for` clears the pending record (as `ensure_vf_client` does
                // on `Ok(0)`).
                clear_pending_root_for(gpu, client);
                assert!(!mirrored_client_exists(gpu, client));

                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn unconfirmed_root_free_when_pending_table_full_stays_retryable_and_non_live() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{channel::NoEngine, status};

        let (gpu, owner) = (7, 1);
        let (client_retry, client_close) = (0xc1d0_0058, 0xc1d0_0059);
        let freed = [0u8; 16];
        let replies = [
            // 1. `client_retry`: initial `free_client` times out while `PENDING_ROOTS` is full.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // 2. `client_retry`: explicit retry via `free_client` succeeds.
            (func::FREE, 0u32, &freed[..]),
            // 3. `client_close`: `close` stops retrying GPU on the first timeout and orphans
            //    the retired root for `sync_gpu`.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // 4. `client_close`: `sync_gpu` recovers the orphaned retired root.
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client_retry);
                clear_client_mirrors(client_close);

                // Occupy all per-GPU `PENDING_ROOTS` slots for `gpu` with other clients.
                for i in 0..MAX_PENDING_ROOTS_PER_GPU {
                    assert!(record_pending_root(gpu, 0xc1d0_3000 + i as u32, owner + 9, false));
                }

                // Case 1: explicit retry after `free_client` timeout with full `PENDING_ROOTS`.
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client: client_retry,
                    object: client_retry,
                    ..EMPTY
                }));
                assert_eq!(free_client(&mut node.gpu_nice, client_retry, owner), status::TIMEOUT.0);
                // Not live (`find_root` is None), not in `PENDING_ROOTS`, but preserved as a
                // retired root mirror so retry/VF-fence/ownership still see it.
                assert!(find_root(gpu, client_retry).is_none());
                assert!(find_pending_root(gpu, client_retry).is_none());
                assert!(find_retired_root(gpu, client_retry).is_some());
                assert!(mirrored_client_exists(gpu, client_retry));
                assert!(find_owned_retired_root_any(client_retry, owner).is_some());
                // Another owner cannot authorize or steal it, and its INVALID_CLIENT retry is preserved.
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client_retry, owner + 1));
                assert!(find_root(gpu, client_retry).is_none());
                let mut other_free = [0u8; 16];
                wr(&mut other_free, 0, client_retry);
                wr(&mut other_free, 4, client_retry);
                wr(&mut other_free, 8, client_retry);
                wr(&mut other_free, 12, status::INVALID_CLIENT.0);
                post(
                    &mut node,
                    &mut nv_rs_core::rmapi::memory::NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut other_free,
                    &mut [],
                    owner + 1,
                    0,
                );
                assert_eq!(rd(&other_free, 12), status::INVALID_CLIENT.0);
                assert!(find_retired_root(gpu, client_retry).is_some());
                // Explicit retry via `post` after native client-number reuse (`INVALID_CLIENT`)
                // recovers and clears `owner`'s retired root.
                let mut owner_free = [0u8; 16];
                wr(&mut owner_free, 0, client_retry);
                wr(&mut owner_free, 4, client_retry);
                wr(&mut owner_free, 8, client_retry);
                wr(&mut owner_free, 12, status::INVALID_CLIENT.0);
                post(
                    &mut node,
                    &mut nv_rs_core::rmapi::memory::NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut owner_free,
                    &mut [],
                    owner,
                    0,
                );
                assert_eq!(rd(&owner_free, 12), 0);
                assert!(find_retired_root(gpu, client_retry).is_none());
                assert!(!mirrored_client_exists(gpu, client_retry));

                // Case 2: `close` exhausts `CLOSE_FREE_TRIES` with full `PENDING_ROOTS`, orphans
                // the retired root, and `sync_gpu` later frees it.
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client: client_close,
                    object: client_close,
                    ..EMPTY
                }));
                close(&mut node.gpu_nice, owner);
                assert!(find_root(gpu, client_close).is_none());
                let slot = find_retired_root(gpu, client_close).expect("retired root preserved");
                assert!(table()[slot].root_orphaned);
                assert!(sync_gpu(&mut node, gpu).released);
                assert!(find_retired_root(gpu, client_close).is_none());

                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client_retry);
                clear_client_mirrors(client_close);
            });
        });
    }

    #[test]
    fn ensure_client_notifies_reclaimer_on_pending_root_free_without_retired_mirrors() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};

        let (gpu, owner, client) = (7, 1, 0xc1d0_005a);
        let freed = [0u8; 16];
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // Confirmed pending-root FREE when no retired device mirrors remain.
            (func::FREE, 0u32, &freed[..]),
            // Fresh root ALLOC fails definitively (not ambiguous) so only the pending-root FREE
            // path triggers the reclaimer notification.
            (func::GSP_RM_ALLOC, ST_INVALID_STATE, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_client_mirrors(client);
                clear_pending_roots_gpu(gpu);
                assert!(record_pending_root(gpu, client, owner, true));
                assert!(!has_retired_trees_of(gpu, client));

                let prev_pending = crate::uvm_interface_ffi::test_swap_pending_backings(true);
                crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.set(0));

                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client, owner));
                let queued =
                    crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
                assert_eq!(queued, 1);

                crate::uvm_interface_ffi::test_swap_pending_backings(prev_pending);
                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn release_retired_trees_of_notifies_reclaimer_on_successful_root_alloc() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};

        let (gpu, owner, client_short, client_alloc) = (7, 1, 0xc1d0_005b, 0xc1d0_005c);
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let replies = [
            // 1. Short (ambiguous) ALLOC reply + failed cleanup FREE -> must NOT notify reclaimer.
            (func::GSP_RM_ALLOC, 0u32, &[][..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
            // 2. Isolated complete successful ALLOC (`Ok(0)`) with no pending-root FREE ->
            //    `release_retired_trees_of` releases the seeded retired tree and notifies.
            (func::GSP_RM_ALLOC, 0u32, &created[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_client_mirrors(client_short);
                clear_client_mirrors(client_alloc);
                clear_pending_roots_gpu(gpu);

                let prev_pending = crate::uvm_interface_ffi::test_swap_pending_backings(true);
                crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.set(0));

                // Short ALLOC must not notify reclaimer.
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), client_short, owner));
                assert_eq!(
                    crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get()),
                    0
                );

                // Seed a retired device tree for `client_alloc` with no `PendingRoot` entry so
                // `ensure_client` performs only a successful ALLOC (no pending-root FREE).
                let h_dev = 0x8000_0001;
                add_device_tree(gpu, owner, client_alloc, [h_dev, 0x8000_0010, 0x8000_0011]);
                mark_retiring(&mut node.gpu_nice, None, find(client_alloc, h_dev).unwrap());
                assert!(has_retired_trees_of(gpu, client_alloc));
                assert!(find_pending_root(gpu, client_alloc).is_none());

                // Complete successful ALLOC releases the seeded retired tree and notifies reclaimer.
                assert!(ensure_client(ga10x::get(gpu).unwrap(), client_alloc, owner));
                assert!(!has_retired_trees_of(gpu, client_alloc));
                assert_eq!(
                    crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get()),
                    1
                );

                crate::uvm_interface_ffi::test_swap_pending_backings(prev_pending);
                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client_short);
                clear_client_mirrors(client_alloc);
            });
        });
    }

    #[test]
    fn pending_root_exhaustion_on_one_gpu_does_not_block_other_gpu() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};

        let (gpu_a, gpu_b, owner) = (7, 8, 1);
        let (overflow_a, client_b) = (0xc1d0_4000, 0xc1d0_4001);
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        // GPU A must reject `overflow_a` before issuing any RPC; GPU B must still allocate.
        let replies_a: [(u32, u32, &[u8]); 0] = [];
        let replies_b = [(func::GSP_RM_ALLOC, 0u32, &created[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);
                    clear_client_mirrors(overflow_a);
                    clear_client_mirrors(client_b);

                    for i in 0..MAX_PENDING_ROOTS_PER_GPU {
                        assert!(record_pending_root(gpu_a, 0xc1d0_4100 + i as u32, owner, false));
                    }
                    assert!(!has_pending_root_slot(gpu_a, overflow_a));
                    assert!(!ensure_client(ga10x::get(gpu_a).unwrap(), overflow_a, owner));
                    assert!(find_root(gpu_a, overflow_a).is_none());

                    assert!(has_pending_root_slot(gpu_b, client_b));
                    assert!(ensure_client(ga10x::get(gpu_b).unwrap(), client_b, owner));
                    assert!(find_root(gpu_b, client_b).is_some());

                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);
                    clear_client_mirrors(overflow_a);
                    clear_client_mirrors(client_b);
                });
            });
        });
    }

    #[test]
    fn close_carries_per_gpu_timeout_from_live_root_to_pending_root_and_frees_other_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner) = (7, 8, 1);
        let (client_a_live, client_a_pending, client_b_live, client_b_pending) =
            (0xc1d0_5001, 0xc1d0_5002, 0xc1d0_5003, 0xc1d0_5004);
        let freed = [0u8; 16];
        // Only ONE timeout reply on GPU A: after `client_a_live` times out in phase 1, `close`
        // must not retry `client_a_live` or issue a FREE for `client_a_pending` in phase 2, while
        // still freeing both `client_b_live` and `client_b_pending` on GPU B.
        let replies_a = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let replies_b = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);
                    clear_client_mirrors(client_a_live);
                    clear_client_mirrors(client_a_pending);
                    clear_client_mirrors(client_b_live);
                    clear_client_mirrors(client_b_pending);

                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client: client_a_live,
                        object: client_a_live,
                        ..EMPTY
                    }));
                    assert!(record_pending_root(gpu_a, client_a_pending, owner, false));
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client: client_b_live,
                        object: client_b_live,
                        ..EMPTY
                    }));
                    assert!(record_pending_root(gpu_b, client_b_pending, owner, false));

                    close(&mut node.gpu_nice, owner);

                    assert!(find_root(gpu_a, client_a_live).is_none());
                    let idx_a_live = find_pending_root(gpu_a, client_a_live).unwrap();
                    let idx_a_pending = find_pending_root(gpu_a, client_a_pending).unwrap();
                    assert!(pending_roots()[idx_a_live].orphaned);
                    assert!(pending_roots()[idx_a_pending].orphaned);
                    assert!(find_root(gpu_b, client_b_live).is_none());
                    assert!(find_pending_root(gpu_b, client_b_live).is_none());
                    assert!(find_pending_root(gpu_b, client_b_pending).is_none());

                    clear_pending_roots_gpu(gpu_a);
                    clear_pending_roots_gpu(gpu_b);
                    clear_client_mirrors(client_a_live);
                    clear_client_mirrors(client_a_pending);
                    clear_client_mirrors(client_b_live);
                    clear_client_mirrors(client_b_pending);
                    clear_all_deferred_root_retries();
                });
            });
        });
    }

    #[test]
    fn post_dup_object_rolls_back_native_dup_when_firmware_only_mirror_exists() {
        use nv_rs_core::rmapi::server::{Alloc, Caller, NoObjects};
        use nv_rs_core::rmapi::status;

        let (gpu_a, gpu_b, owner) = (7, 8, 1);
        let (client, src_client, h_fw_only, src_handle) =
            (0xc1d0_0055, 0xc1d0_0056, 0x5000_0080u32, 0x5000_0003u32);
        let replies_a: [(u32, u32, &[u8]); 0] = [];
        let replies_b: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);

                    let caller = Caller {
                        owner,
                        admin: true,
                        gpu_access: !0u32,
                        pid: 0,
                        pinned: false,
                    };
                    let mut alloc_root = Alloc {
                        root: client,
                        parent: 0,
                        new: client,
                        class: 0x41,
                        flags: 0,
                    };
                    assert_eq!(
                        node.server.alloc(&caller, &mut alloc_root, false, &mut [], &mut NoObjects),
                        nv_rs_abi::NvStatus::OK
                    );
                    // Simulate native RM having just inserted the DUP destination handle into
                    // `node.server` because `h_fw_only` only existed as a firmware-only mirror.
                    assert_eq!(
                        node.server.insert_gsp_mirror(&caller, client, client, h_fw_only, 0x80),
                        nv_rs_abi::NvStatus::OK
                    );
                    assert!(node.server.object(client, h_fw_only).is_some());

                    // Existing firmware-only mirror on GPU A and source object on GPU B.
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        object: client,
                        ..EMPTY
                    }));
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        parent: client,
                        object: h_fw_only,
                        class: 0x003e,
                        ..EMPTY
                    }));
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client: src_client,
                        parent: src_client,
                        object: src_handle,
                        class: 0x003e,
                        ..EMPTY
                    }));

                    let mut top = [0u8; 28];
                    wr(&mut top, 0, client);
                    wr(&mut top, 4, client);
                    wr(&mut top, 8, h_fw_only);
                    wr(&mut top, 12, src_client);
                    wr(&mut top, 16, src_handle);
                    wr(&mut top, 20, 0);

                    assert_eq!(
                        post_dup_object(
                            &mut node,
                            &mut nv_rs_core::rmapi::memory::NoOs,
                            &top,
                            owner
                        ),
                        Some(status::INSERT_DUPLICATE_NAME.0)
                    );
                    // Native DUP destination must be rolled back, while the existing firmware
                    // mirror on GPU A stays intact.
                    assert!(node.server.object(client, h_fw_only).is_none());
                    assert_eq!(find(client, h_fw_only).map(|m| m.gpu), Some(gpu_a));
                    assert_eq!(mirrors_of(client, h_fw_only).count(), 1);

                    clear_client_mirrors(client);
                    clear_client_mirrors(src_client);
                });
            });
        });
    }

    #[test]
    fn close_timeout_schedules_bounded_deferred_retry_for_orphaned_pending_root() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 42);
        let client_recover = 0xc1d0_00a1;
        let client_wedged = 0xc1d0_00a2;
        let freed = [0u8; 24];

        // Part 1: `close` stops on first TIMEOUT for a pending root, schedules a deferred retry,
        // and the deferred pass clears the orphaned root once firmware recovers.
        let replies_recover = [
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_recover, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_pending_roots_gpu(gpu);
                clear_all_deferred_root_retries();
                crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.set(0));

                assert!(record_pending_root(gpu, client_recover, owner, false));
                close(&mut node.gpu_nice, owner);

                let idx = find_pending_root(gpu, client_recover).unwrap();
                assert!(pending_roots()[idx].orphaned);
                assert_eq!(
                    crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
                    1
                );

                // Deferred retry clears the orphaned pending root and requests no further tick.
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_recover).is_none());

                clear_pending_roots_gpu(gpu);
                clear_all_deferred_root_retries();
            });
        });

        // Part 2: when firmware stays timed out, deferred retries are bounded by
        // `DEFERRED_ROOT_RETRY_MAX` and preserve the orphaned root for later `sync_gpu`.
        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.set(0));

        assert!(record_pending_root(gpu, client_wedged, owner, false));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner);
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            1
        );

        for tick in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = tick + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        // Extra tick after budget exhaustion issues no RPC and returns false.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_wedged).is_some());
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_advances_cursor_past_timed_out_root() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 43);
        let client_wedged = 0xc1d0_00b1;
        let client_healthy = 0xc1d0_00b2;
        let freed = [0u8; 24];

        // Close: client_wedged times out; client_healthy is orphaned without an RPC.
        // Deferred pass 1: starts at cursor 0 -> client_wedged times out, advances cursor past it.
        // Deferred pass 2: resumes at client_healthy -> succeeds, frees client_healthy, and yields.
        // Deferred pass 3: wraps to client_wedged which times out and stops the pass.
        let replies = [
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                clear_pending_roots_gpu(gpu);
                clear_all_deferred_root_retries();

                assert!(record_pending_root(gpu, client_wedged, owner, false));
                assert!(record_pending_root(gpu, client_healthy, owner, false));
                close(&mut node.gpu_nice, owner);

                assert!(find_pending_root(gpu, client_wedged).is_some());
                assert!(find_pending_root(gpu, client_healthy).is_some());

                // Pass 1 hits client_wedged timeout and advances cursor.
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_wedged).is_some());
                assert!(find_pending_root(gpu, client_healthy).is_some());

                // Pass 2 resumes after client_wedged, frees client_healthy, and yields.
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_healthy).is_none());
                assert!(find_pending_root(gpu, client_wedged).is_some());

                // Pass 3 wraps back to client_wedged, which times out and keeps the GPU armed.
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_wedged).is_some());

                clear_pending_roots_gpu(gpu);
                clear_all_deferred_root_retries();
            });
        });
    }

    #[test]
    fn forget_gpu_clears_deferred_root_retry_slot() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        clear_all_deferred_root_retries();

        let base_gpu: u32 = 100;
        for i in 0..ga10x::MAX_GPUS as u32 {
            assert!(arm_deferred_root_retry(base_gpu + i));
        }
        // All slots occupied: a new GPU cannot arm yet.
        let new_gpu = base_gpu + ga10x::MAX_GPUS as u32;
        assert!(!arm_deferred_root_retry(new_gpu));

        // Removing one GPU via `forget_gpu` frees its retry slot and resets state for a new GPU.
        let mut node = Node::new();
        forget_gpu(base_gpu, Some(&mut node.gpu_nice));
        assert!(arm_deferred_root_retry(new_gpu));

        let slots = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) };
        let new_slot = slots.iter().find(|s| s.used && s.gpu == new_gpu).unwrap();
        assert_eq!(new_slot.remaining, DEFERRED_ROOT_RETRY_MAX);
        assert_eq!(new_slot.cursor, 0);

        clear_all_deferred_root_retries();
    }

    #[test]
    fn retry_orphaned_roots_sweeps_one_gpu_per_pass_round_robin() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b, owner) = (6, 7, 44);
        let client_a = 0xc1d0_00c1;
        let client_b = 0xc1d0_00c2;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();

        assert!(record_pending_root(gpu_a, client_a, owner, false));
        assert!(record_pending_root(gpu_b, client_b, owner, false));
        pending_roots()[find_pending_root(gpu_a, client_a).unwrap()].orphaned = true;
        pending_roots()[find_pending_root(gpu_b, client_b).unwrap()].orphaned = true;
        assert!(arm_deferred_root_retry(gpu_a));
        assert!(arm_deferred_root_retry(gpu_b));

        // GPU A times out; GPU B succeeds. Each `retry_orphaned_roots_locked` call must touch
        // at most one GPU so `nv_rs_rmapi_lock` is never held across both GPUs.
        let replies_a = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let replies_b = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&replies_b, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    let mut node = Node::new();
                    // Pass 1 sweeps only GPU A (times out); GPU B is untouched.
                    assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                    assert!(find_pending_root(gpu_a, client_a).is_some());
                    assert!(find_pending_root(gpu_b, client_b).is_some());

                    // Pass 2 advances to GPU B and frees client_b; GPU A stays armed.
                    assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                    assert!(find_pending_root(gpu_b, client_b).is_none());
                    assert!(find_pending_root(gpu_a, client_a).is_some());
                });
            });
        });

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_wraps_to_slot_zero_when_mirror_hi_shrinks() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 45);
        let client_slot0 = 0xc1d0_00d1;
        let client_slot1 = 0xc1d0_00d2;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();

        // Seed slot 0 (healthy) and slot 1 (wedged).
        assert!(record_pending_root(gpu, client_slot0, owner, false));
        assert!(record_pending_root(gpu, client_slot1, owner, false));
        let idx0 = find_pending_root(gpu, client_slot0).unwrap();
        let idx1 = find_pending_root(gpu, client_slot1).unwrap();
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        pending_roots()[idx0].orphaned = true;
        pending_roots()[idx1].orphaned = true;
        assert!(arm_deferred_root_retry(gpu));

        // Simulate a saved cursor that was valid before `mirror_hi()` shrank and whose
        // `cursor % total` would land on slot 1 instead of wrapping to slot 0.
        let total = PENDING_ROOTS_CAP + mirror_hi();
        let out_of_range_cursor = total + 1;
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let slot = slots.iter_mut().find(|s| s.used && s.gpu == gpu).unwrap();
            slot.cursor = out_of_range_cursor;
        }

        // With wrap-to-zero, pass 1 visits slot 0 first (succeeds, frees client_slot0, and yields),
        // then pass 2 visits slot 1 (times out and stops). With modulo, pass 1 would start at slot 1
        // and leave client_slot0 pending.
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let mut node = Node::new();
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_slot0).is_none());
                assert!(find_pending_root(gpu, client_slot1).is_some());
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_slot1).is_some());
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_gives_every_eligible_root_first_attempt_before_disarm() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 46);
        let freed = [0u8; 24];
        let wedged_count = usize::from(DEFERRED_ROOT_RETRY_MAX);
        let split = wedged_count / 2;
        let mid_healthy = 0xc1d0_00ef;
        let late_healthy = 0xc1d0_00f0;

        // Part 1: 8 wedged roots interleaved with a mid-pass healthy root ahead of a 10th
        // healthy root. Because progress resets the consecutive-timeout counter, every eligible
        // root still gets a first deferred FREE attempt even after the 8-pass budget expires.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for i in 0..split {
            let client = 0xc1d0_00e0 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(record_pending_root(gpu, mid_healthy, owner, false));
        pending_roots()[find_pending_root(gpu, mid_healthy).unwrap()].orphaned = true;
        for i in split..wedged_count {
            let client = 0xc1d0_00e0 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(record_pending_root(gpu, late_healthy, owner, false));
        pending_roots()[find_pending_root(gpu, late_healthy).unwrap()].orphaned = true;
        assert!(arm_deferred_root_retry(gpu));

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        let mut node = Node::new();
        // Passes 1..=split time out on the first half of wedged roots.
        for _ in 0..split {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                });
            });
        }
        // Next pass frees `mid_healthy` (resetting consecutive_timeouts and preserving failure
        // retry budget) and yields immediately.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, mid_healthy).is_none());
            });
        });
        // Remaining wedged roots exhaust the 8-pass failure budget; GPU must stay armed because
        // `late_healthy` has not received a first deferred attempt yet and consecutive_timeouts
        // is below `DEFERRED_ROOT_RETRY_MAX`.
        for _ in split..wedged_count {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                });
            });
        }
        assert!(find_pending_root(gpu, late_healthy).is_some());

        // Final pass (`only_untried`) starts at `late_healthy`, frees it, skips the already-tried
        // wedged roots, and disarms the GPU.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, late_healthy).is_none());
            });
        });

        // Extra tick issues no RPC and returns false; the 8 wedged roots remain for `sync_gpu`.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        for i in 0..wedged_count {
            assert!(find_pending_root(gpu, 0xc1d0_00e0 + i as u32).is_some());
        }

        // Part 2: when `late_healthy` also times out on the final pass, it gets its one
        // first-round attempt and the GPU disarms immediately without retrying the first 8 wedged
        // roots.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for i in 0..split {
            let client = 0xc1d0_0100 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(record_pending_root(gpu, mid_healthy, owner, false));
        pending_roots()[find_pending_root(gpu, mid_healthy).unwrap()].orphaned = true;
        for i in split..=wedged_count {
            let client = 0xc1d0_0100 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(arm_deferred_root_retry(gpu));
        let total_passes = wedged_count + 2;
        for pass in 0..total_passes {
            let want_more = pass + 1 < total_passes;
            let replies: &[(u32, u32, &[u8])] = if pass == split {
                &one_ok
            } else {
                &one_timeout
            };
            crate::ga10x_gsp::with_test_rpc_replies(replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_disarms_after_consecutive_timeouts_on_sustained_stall() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 47);
        let root_count = usize::from(DEFERRED_ROOT_RETRY_MAX) + 4;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for i in 0..root_count {
            let client = 0xc1d0_0120 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(arm_deferred_root_retry(gpu));

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        // With 0 progress on every pass, the GPU must disarm after exactly
        // `DEFERRED_ROOT_RETRY_MAX` consecutive timeouts even though 4 roots remain untried.
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }

        // Extra tick issues no RPC and returns false; all roots remain recorded.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        for i in 0..root_count {
            assert!(find_pending_root(gpu, 0xc1d0_0120 + i as u32).is_some());
        }

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_new_window_retries_previously_exhausted_root() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner_a, owner_b) = (7, 48, 49);
        let client_a = 0xc1d0_0141;
        let client_b = 0xc1d0_0142;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();

        // Window 1: close times out on root A, then 8 deferred passes exhaust A and disarm.
        assert!(record_pending_root(gpu, client_a, owner_a, false));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_a);
            });
        });
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        assert_eq!(pending_roots()[idx_a].deferred_retries, DEFERRED_ROOT_RETRY_MAX);

        // Window 2: a later close times out on root B, arming a fresh window and resetting A's
        // deferred retry counter so A becomes eligible again.
        assert!(record_pending_root(gpu, client_b, owner_b, false));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });
        assert_eq!(pending_roots()[idx_a].deferred_retries, 0);

        // Firmware now responds: two bounded deferred passes clear A and B and disarm.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_a).is_none());
                assert!(find_pending_root(gpu, client_b).is_none());
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_active_close_preserves_streak_and_post_disarm_resets_both_root_kinds() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner_a, owner_b, owner_c) = (7, 50, 51, 52);
        let client_a = 0xc1d0_0151;
        let client_r = 0xc1d0_0152;
        let client_b = 0xc1d0_0153;
        let client_c = 0xc1d0_0154;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(client_r);
        clear_all_deferred_root_retries();

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();

        // Seed both a PendingRoot (`client_a`) and an orphaned retired `CLASS_ROOT` mirror
        // (`client_r`), then arm recovery via a timed-out close on `owner_a`.
        assert!(record_pending_root(gpu, client_a, owner_a, false));
        assert!(add(Mirror {
            gpu,
            owner: owner_a,
            client: client_r,
            object: client_r,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            ..EMPTY
        }));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let slot_r = find_retired_root(gpu, client_r).unwrap();

        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_a);
            });
        });

        // Seven consecutive no-progress timeouts keep the GPU armed one pass short of disarm,
        // incrementing deferred retry counters on both the PendingRoot and retired CLASS_ROOT.
        for _ in 0..(DEFERRED_ROOT_RETRY_MAX - 1) {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                });
            });
        }
        let a_retries_before = pending_roots()[idx_a].deferred_retries;
        let r_retries_before = table()[slot_r].root_deferred_retries;
        assert!(a_retries_before > 0);
        assert!(r_retries_before > 0);
        assert_eq!(
            a_retries_before + r_retries_before,
            DEFERRED_ROOT_RETRY_MAX - 1
        );

        // A second close while the GPU is already armed must preserve the timeout streak and
        // per-root attempt counts so the 8th consecutive timeout still disarms the GPU.
        assert!(record_pending_root(gpu, client_b, owner_b, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });
        assert_eq!(pending_roots()[idx_a].deferred_retries, a_retries_before);
        assert_eq!(table()[slot_r].root_deferred_retries, r_retries_before);

        // 8th consecutive timeout disarms the GPU; an extra tick issues no RPC.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });

        // A later close *after* disarm opens a fresh window and resets per-root counts for both
        // PendingRoot entries and retired CLASS_ROOT mirrors.
        assert!(record_pending_root(gpu, client_c, owner_c, false));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_c);
            });
        });
        assert_eq!(pending_roots()[idx_a].deferred_retries, 0);
        assert_eq!(pending_roots()[idx_b].deferred_retries, 0);
        assert_eq!(table()[slot_r].root_deferred_retries, 0);

        // Firmware now responds: four bounded deferred passes clear all four roots and disarm.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        for pass in 0..4 {
            let want_more = pass < 3;
            crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_c).is_none());
        assert!(find_retired_root(gpu, client_r).is_none());

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(client_r);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn quota_blocked_ensure_client_probes_and_reclaims_after_stall_recovery() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, func};
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, new_owner) = (7, 60, 61);
        let fresh_client = 0xc1d0_0300;
        let freed = [0u8; 24];
        let created = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let t0 = 100_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(fresh_client);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Fill the GPU's 64-entry pending-root quota (60 live-owner pending roots + 4 orphaned
        // roots) and disarm via stall cutoff (8 consecutive no-progress timeout passes).
        let orphaned_count = 4usize;
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d0_0200 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            if i < orphaned_count {
                pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
            }
        }
        assert!(arm_deferred_root_retry(gpu));

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }

        // Advance past the probe cooldown: a quota-blocked `ensure_client` fails closed, arms a
        // single-pass probe, and schedules the retirement worker.
        set_test_deferred_root_now_ns(t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let sched_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });
        let sched_after =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        assert_eq!(sched_after, sched_before + 1);

        // Firmware has now recovered: one bounded deferred probe pass reclaims one orphaned root
        // and disarms the GPU, freeing a pending-root slot for new clients while leaving the
        // remaining orphans for subsequent probes or `sync_gpu`.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(has_pending_root_slot(gpu, fresh_client));
                assert!(find_pending_root(gpu, 0xc1d0_0200).is_none());
                for i in 1..orphaned_count {
                    assert!(find_pending_root(gpu, 0xc1d0_0200 + i as u32).is_some());
                }
            });
        });

        // Subsequent `ensure_client` for the fresh client now succeeds.
        let alloc_ok = [(func::GSP_RM_ALLOC, 0u32, &created[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&alloc_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
                assert!(find_root(gpu, fresh_client).is_some());
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(fresh_client);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn quota_blocked_ensure_client_respects_probe_cooldown_and_bounds_stalled_probe() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, new_owner) = (7, 62, 63);
        let fresh_client = 0xc1d0_0400;
        let t0 = 200_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d0_0320 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(arm_deferred_root_retry(gpu));

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }

        // Repeated quota-blocked `ensure_client` calls inside the cooldown window must NOT re-arm
        // or schedule the worker.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        let sched_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        for delta in [0u64, 1_000_000_000, DEFERRED_ROOT_PROBE_COOLDOWN_NS - 1] {
            set_test_deferred_root_now_ns(t0 + delta);
            crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(!ensure_client(
                        ga10x::get(gpu).unwrap(),
                        fresh_client,
                        new_owner
                    ));
                    assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                });
            });
        }
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            sched_before
        );

        // Once the cooldown elapses, a quota-blocked `ensure_client` arms one bounded probe; a
        // second call while the probe is already armed does not re-schedule or reset it.
        let t1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t1);
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client + 1,
                    new_owner
                ));
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            sched_before + 1
        );

        // While firmware remains stalled, the probe makes a single RPC attempt that times out and
        // immediately disarms the GPU again, starting a new cooldown window at `t1`.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client + 2,
                    new_owner
                ));
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            sched_before + 1
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn quota_blocked_ensure_client_skips_probe_when_only_overflow_mirror_orphaned() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, new_owner) = (7, 64, 65);
        let overflow_client = 0xc1d0_0490;
        let fresh_client = 0xc1d0_0491;
        let t0 = 300_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(overflow_client);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Fill all 64 pending-root slots with live-owner (non-orphaned) entries, and add an
        // orphaned retired overflow `CLASS_ROOT` mirror that does not occupy `PENDING_ROOTS`.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d0_0420 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
        }
        assert!(add(Mirror {
            gpu,
            owner,
            client: overflow_client,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            ..EMPTY
        }));

        let no_replies: [(u32, u32, &[u8]); 0] = [];
        let mut node = Node::new();
        let sched_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                // Overflow mirror remains eligible for close recovery / sync_gpu.
                assert!(has_retryable_orphaned_root(gpu));
                // Quota-blocked allocation must NOT arm a probe because freeing the overflow
                // mirror cannot reclaim a `PENDING_ROOTS` slot.
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            sched_before
        );

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(overflow_client);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn close_promotes_queued_quota_probe_to_normal_retry_window() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner_a, owner_b, new_owner) = (7, 66, 67, 68);
        let client_a = 0xc1d0_0500;
        let client_b = 0xc1d0_0501;
        let fresh_client = 0xc1d0_05ff;
        let freed = [0u8; 24];
        let t0 = 400_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Fill quota with orphaned root A + live-owner root B + 62 other live-owner roots.
        assert!(record_pending_root(gpu, client_a, owner_a, false));
        pending_roots()[find_pending_root(gpu, client_a).unwrap()].orphaned = true;
        assert!(record_pending_root(gpu, client_b, owner_b, false));
        for i in 2..MAX_PENDING_ROOTS_PER_GPU {
            assert!(record_pending_root(
                gpu,
                0xc1d0_0500 + i as u32,
                owner_a,
                false
            ));
        }

        // Disarm after exhausting retries on A, then advance past cooldown and arm a quota probe.
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        set_test_deferred_root_now_ns(t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });

        // Before the probe runs, `owner_b` closes and its pending root B times out. `close` must
        // promote the queued probe to a normal retry window rather than leaving it one timeout
        // short of disarm.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });

        // First worker pass starts at the preserved cursor (`idx_b`), hits B, and times out:
        // because the slot was promoted to a normal window, the worker stays armed (returns
        // `true`), wraps to A on the next pass, and finishes B on the third pass.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_a).is_none());
                assert!(find_pending_root(gpu, client_b).is_some());
            });
        });
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_a).is_none());
                assert!(find_pending_root(gpu, client_b).is_none());
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn sync_gpu_preserves_probe_cooldown_when_exhausted_orphan_survives() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 69);
        let orphan_client = 0xc1d0_0600;
        let freed = [0u8; 24];
        let t0 = 500_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        assert!(record_pending_root(gpu, orphan_client, owner, false));
        pending_roots()[find_pending_root(gpu, orphan_client).unwrap()].orphaned = true;
        assert!(arm_deferred_root_retry(gpu));

        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        assert!(deferred_root_probe_cooldown_for(gpu).is_some());

        // Last device close calls `sync_gpu`, which also times out on the exhausted orphan.
        // Because the orphan still survives on the same session, cooldown must be preserved.
        set_test_deferred_root_now_ns(t0 + 1_000_000_000);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, orphan_client).is_some());
        assert!(deferred_root_probe_cooldown_for(gpu).is_some());
        assert!(!arm_deferred_root_retry_probe(gpu));

        // Once `sync_gpu` actually recovers the orphan, the cooldown is cleared.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, orphan_client).is_none());
        assert!(deferred_root_probe_cooldown_for(gpu).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn quota_probe_disarms_after_first_pass_despite_partial_progress() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, new_owner) = (7, 70, 71);
        let client_a = 0xc1d0_0700;
        let client_b = 0xc1d0_0701;
        let client_c = 0xc1d0_0702;
        let fresh_client = 0xc1d0_07ff;
        let freed = [0u8; 24];
        let t0 = 600_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Fill quota with 3 orphaned roots (A, B, C) and 61 live-owner roots.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d0_0700 + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            if i < 3 {
                pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
            }
        }
        assert!(arm_deferred_root_retry(gpu));

        // Exhaust normal window so GPU disarms with cooldown at `t0`.
        let one_timeout = [(func::FREE, status::TIMEOUT.0, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }

        // Advance past cooldown and arm a quota probe. Reset cooldown cursor to A's slot so the
        // probe sweeps A -> B -> C deterministically.
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        let idx_c = find_pending_root(gpu, client_c).unwrap();
        record_deferred_root_probe_cooldown(gpu, Some(t0), idx_a);
        let t1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t1);
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });

        // Probe frees A (1 FREE per bounded deferred pass), leaving B and C untried: it must
        // disarm after this single pass and save the cursor past A (at B) without starting a
        // stall cooldown, so a refilled quota can immediately request another 1-FREE probe.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_some());
        assert!(find_pending_root(gpu, client_c).is_some());
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cursor saved after probe");
        assert_eq!(cd.disarmed_at_ns, None);
        assert_eq!(cd.probe_cursor, Some(idx_a + 1));
        assert_eq!(idx_b, idx_a + 1);

        // If the reclaimed slot immediately refills at the same timestamp `t1`, a fresh
        // quota-blocked `ensure_client` can immediately arm and schedule another bounded probe
        // without waiting for the 5-second cooldown.
        let refill_client = 0xc1d0_07fe;
        assert!(record_pending_root(gpu, refill_client, owner, false));
        let sched_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            sched_before + 1
        );

        // Second probe resumes at B and frees B, saving cursor at C with no cooldown.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_c).is_some());
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cursor saved after 2nd probe");
        assert_eq!(cd.disarmed_at_ns, None);
        assert_eq!(cd.probe_cursor, Some(idx_b + 1));
        assert_eq!(idx_c, idx_b + 1);

        // If the quota refills and the next probe's FREE is unconfirmed (non-OK / timeout), the
        // stall cooldown IS enforced and blocks immediate re-probing until
        // `DEFERRED_ROOT_PROBE_COOLDOWN_NS` elapses.
        let refill_client_2 = 0xc1d0_07fd;
        assert!(record_pending_root(gpu, refill_client_2, owner, false));
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_c).is_some());
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown kept after unconfirmed");
        assert_eq!(cd.disarmed_at_ns, Some(t1));
        assert!(!arm_deferred_root_retry_probe(gpu));

        // After the cooldown elapses, the subsequent probe frees C and clears the entry.
        set_test_deferred_root_now_ns(t1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_c).is_none());
        assert!(deferred_root_probe_cooldown_for(gpu).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn close_promotion_preserves_saved_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner_a, owner_b, new_owner) = (7, 72, 73, 74);
        let ninth_client = 0xc1d0_0800 + DEFERRED_ROOT_RETRY_MAX as u32;
        let close_client = 0xc1d0_083f;
        let fresh_client = 0xc1d0_08ff;
        let freed = [0u8; 24];
        let t0 = 700_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Seed 9 orphaned pending roots (indices 0..=8) plus live-owner entries filling the quota,
        // with `close_client` owned by `owner_b`.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = if i + 1 == MAX_PENDING_ROOTS_PER_GPU {
                close_client
            } else {
                0xc1d0_0800 + i as u32
            };
            let owner = if client == close_client { owner_b } else { owner_a };
            assert!(record_pending_root(gpu, client, owner, false));
            if i <= DEFERRED_ROOT_RETRY_MAX as usize {
                pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
            }
        }
        let idx_ninth = find_pending_root(gpu, ninth_client).unwrap();

        // Exhaust 8 consecutive timeouts on roots 0..7 so the worker disarms with cursor saved at
        // the 9th orphaned root (`idx_ninth`).
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown saved at 9th root");
        assert_eq!(cd.cursor, Some(idx_ninth));

        // Advance past cooldown and arm a quota probe, which inherits `idx_ninth`.
        set_test_deferred_root_now_ns(t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });

        // Before the probe runs, `owner_b` closes and times out, promoting the probe to a full
        // retry window. Promotion must keep `cursor == idx_ninth` instead of resetting to 0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });

        // First promoted worker pass starts at `idx_ninth`, frees the 9th root immediately,
        // yields, and stays armed with `close_client` still pending.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, ninth_client).is_none());
        assert!(find_pending_root(gpu, close_client).is_some());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn quota_probe_only_sweeps_pending_roots_and_wraps_overflow_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, new_owner) = (7, 75, 76);
        let pending_orphan = 0xc1d0_0900;
        let overflow_client = 0xc1d0_09f0;
        let fresh_client = 0xc1d0_09ff;
        let freed = [0u8; 24];
        let t0 = 800_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(overflow_client);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Fill quota with 1 orphaned pending root + 63 live-owner pending roots, and also add an
        // orphaned overflow `CLASS_ROOT` mirror.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = pending_orphan + i as u32;
            assert!(record_pending_root(gpu, client, owner, false));
            if i == 0 {
                pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
            }
        }
        assert!(add(Mirror {
            gpu,
            owner,
            client: overflow_client,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            ..EMPTY
        }));
        let slot_overflow = find_retired_root(gpu, overflow_client).unwrap();

        // Save a cooldown cursor pointing directly into the overflow mirror table.
        record_deferred_root_probe_cooldown(gpu, Some(t0), PENDING_ROOTS_CAP + slot_overflow);
        set_test_deferred_root_now_ns(t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);

        let no_replies: [(u32, u32, &[u8]); 0] = [];
        let mut node = Node::new();
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(
                    ga10x::get(gpu).unwrap(),
                    fresh_client,
                    new_owner
                ));
            });
        });

        // Probe must sweep only pending roots, issue exactly ONE FREE for `pending_orphan`,
        // leave `overflow_client` untouched, preserve the normal sweep's overflow cursor, and
        // keep its own probe cursor within `PENDING_ROOTS_CAP`.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, pending_orphan).is_none());
        assert!(find_retired_root(gpu, overflow_client).is_some());
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown kept for overflow mirror");
        assert_eq!(cd.cursor, Some(PENDING_ROOTS_CAP + slot_overflow));
        assert!(cd.probe_cursor.is_some_and(|c| c < PENDING_ROOTS_CAP));

        // If a probe is armed and the pending root is reclaimed before the worker runs, the probe
        // must NOT spend its pass on the overflow mirror (0 RPCs).
        set_test_deferred_root_now_ns(t0 + 2 * DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_retired_root(gpu, overflow_client).is_some());

        // Normal close recovery (`arm_deferred_root_retry`) still sweeps and frees overflow mirrors.
        assert!(arm_deferred_root_retry(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_retired_root(gpu, overflow_client).is_none());
        assert!(deferred_root_probe_cooldown_for(gpu).is_none());

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(overflow_client);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn explicit_free_client_does_not_orphan_or_report_ok_when_retired_tree_blocks_pending_root() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let (gpu, owner, client, dev) = (7, 42, 0xc1d0_0911, 0x0002_0001);
        let mut gpu_nice = nv_rs_core::gpu_nice::GpuNiceTable::new();
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        let freed = [0u8; 16];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        // 1. Explicit RM_FREE (`free_client`) must NOT return 0 and must NOT orphan the pending
        //    root while the retired device tree is still held.
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client);
                assert!(add(Mirror {
                    gpu,
                    owner: owner + 1,
                    client,
                    parent: client,
                    object: dev,
                    class: 0x0080,
                    retired: Some(RetiredTree::next(gpu)),
                    ..EMPTY
                }));
                assert!(record_pending_root(gpu, client, owner, false));
                let idx = find_pending_root(gpu, client).unwrap();
                assert!(!pending_roots()[idx].orphaned);

                let st = free_client(&mut gpu_nice, client, owner);
                assert_eq!(st, ST_BUSY_RETRY);
                assert_eq!(find_owned_pending_root_any(client, owner), Some(idx));
                assert!(!pending_roots()[idx].orphaned);

                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client);
            });
        });

        // 2. Once the retired device tree clears, the owner's explicit RM_FREE retry finds the
        //    pending root, issues firmware FREE, clears the record, and returns 0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client);
                assert!(record_pending_root(gpu, client, owner, false));
                let st = free_client(&mut gpu_nice, client, owner);
                assert_eq!(st, 0);
                assert!(find_pending_root(gpu, client).is_none());

                // 3. File close (`close`) still orphans a pending root blocked by a retired device tree.
                assert!(add(Mirror {
                    gpu,
                    owner: owner + 1,
                    client,
                    parent: client,
                    object: dev,
                    class: 0x0080,
                    retired: Some(RetiredTree::next(gpu)),
                    ..EMPTY
                }));
                assert!(record_pending_root(gpu, client, owner, false));
                let idx2 = find_pending_root(gpu, client).unwrap();
                close(&mut gpu_nice, owner);
                assert!(pending_roots()[idx2].used && pending_roots()[idx2].orphaned);

                clear_pending_roots_gpu(gpu);
                clear_client_mirrors(client);
            });
        });
    }

    #[test]
    fn host_only_nonstall_event_does_not_wait_on_retired_device_free() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client) = (7, 81, 0xc1d0_0a11);
        let (old_dev, old_subdev, live_dev, live_subdev) =
            (0x0002_0001, 0x0002_0010, 0x0002_0002, 0x0002_0020);
        let mut node = Node::new();
        let retired = RetiredTree::next(gpu);

        clear_client_mirrors(client);
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: client,
            object: old_dev,
            class: 0x0080,
            retired: Some(retired),
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: old_dev,
            object: old_subdev,
            class: 0x2080,
            retired: Some(retired),
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: client,
            object: live_dev,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: live_dev,
            object: live_subdev,
            class: 0x2080,
            ..EMPTY
        }));

        // Non-stall event (0x0800_0000) reusing `old_subdev` under `live_subdev` is host-only:
        // must succeed with 0 GSP-RM RPCs and not block on `old_dev`'s retired FREE.
        let mut nonstall_params = [0u8; 24];
        wr(&mut nonstall_params, 12, 0x0800_0000 | 0x23);
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    post_alloc(
                        &mut node,
                        client,
                        live_subdev,
                        old_subdev,
                        0x79,
                        &mut nonstall_params,
                        owner,
                    ),
                    Some(0)
                );
            });
        });

        // A firmware-backed stall event reusing `old_subdev` still retries `old_dev`'s FREE.
        let mut stall_params = [0u8; 24];
        wr(&mut stall_params, 12, 0x0000_0001);
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    post_alloc(
                        &mut node,
                        client,
                        live_subdev,
                        old_subdev,
                        0x79,
                        &mut stall_params,
                        owner,
                    ),
                    Some(ST_TIMEOUT)
                );
            });
        });

        clear_client_mirrors(client);
    }

    #[test]
    fn new_close_retry_window_resumes_from_saved_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner_a, owner_b) = (7, 82, 83);
        let ninth_client = 0xc1d0_0b00 + DEFERRED_ROOT_RETRY_MAX as u32;
        let close_client = 0xc1d0_0b3f;
        let freed = [0u8; 24];
        let t0 = 900_000_000_000u64;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(t0);

        // Seed 9 orphaned pending roots (indices 0..=8) plus `close_client` owned by `owner_b`.
        for i in 0..=DEFERRED_ROOT_RETRY_MAX as usize {
            let client = 0xc1d0_0b00 + i as u32;
            assert!(record_pending_root(gpu, client, owner_a, false));
            pending_roots()[find_pending_root(gpu, client).unwrap()].orphaned = true;
        }
        assert!(record_pending_root(gpu, close_client, owner_b, false));
        let idx_ninth = find_pending_root(gpu, ninth_client).unwrap();

        // Exhaust 8 consecutive timeouts on roots 0..7 so the worker disarms with cursor saved at
        // the 9th orphaned root (`idx_ninth`).
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let mut node = Node::new();
        for pass in 0..DEFERRED_ROOT_RETRY_MAX {
            let want_more = pass + 1 < DEFERRED_ROOT_RETRY_MAX;
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert_eq!(
                        retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                        want_more
                    );
                });
            });
        }
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown saved at 9th root");
        assert_eq!(cd.cursor, Some(idx_ninth));

        // With the GPU disarmed (no active probe), `owner_b` closes and times out, opening a brand
        // new close-triggered retry window. It must seed its cursor from `cd.cursor` (`idx_ninth`).
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });

        // First worker pass starts at `idx_ninth`, frees the 9th root immediately, yields, and
        // stays armed with `close_client` still pending.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, ninth_client).is_none());
        assert!(find_pending_root(gpu, close_client).is_some());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn close_short_free_reply_arms_deferred_root_retry() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client) = (7, 84, 0xc1d0_0c11);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        assert!(record_pending_root(gpu, client, owner, false));

        // A single short status-zero FREE reply (non-timeout EIO) orphans the pending root without
        // retrying under `nv_rs_rmapi_lock`. `close` must still arm deferred root retry for `gpu`.
        let one_short = [(func::FREE, 0u32, &[][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&one_short, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner);
            });
        });
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );
        let idx = find_pending_root(gpu, client).expect("pending root remains orphaned");
        assert!(pending_roots()[idx].orphaned);
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Subsequent deferred pass frees the orphaned root and disarms.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_yields_after_non_timeout_failure_and_resumes_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client_a, client_b) = (7, 85, 0xc1d0_0c21, 0xc1d0_0c22);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        assert!(record_pending_root(gpu, client_a, owner, false));
        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_b].orphaned = true;
        assert!(arm_deferred_root_retry(gpu));

        // Pass 1: a short status-zero FREE reply (non-timeout EIO) on `client_a` must yield
        // immediately without attempting `client_b` under the same lock acquisition.
        let one_short = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_short, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert_eq!(pending_roots()[idx_a].deferred_retries, 1);
        assert_eq!(pending_roots()[idx_b].deferred_retries, 0);

        // Pass 2: resumes at the saved cursor (`client_b`), yields after `client_b`'s short reply.
        crate::ga10x_gsp::with_test_rpc_replies(&one_short, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert_eq!(pending_roots()[idx_a].deferred_retries, 1);
        assert_eq!(pending_roots()[idx_b].deferred_retries, 1);

        // Pass 3: resumes at `client_a`, frees `client_a`, yields, and stays armed for `client_b`.
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_some());

        // Pass 4: resumes at `client_b`, frees `client_b`, and disarms the GPU.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn deferred_retry_yields_after_confirmed_free_and_resumes_cursor_across_passes() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 86);
        let client_a = 0xc1d0_0c31;
        let client_b = 0xc1d0_0c32;
        let client_r = 0xc1d0_0c33;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(client_r);
        clear_all_deferred_root_retries();
        assert!(record_pending_root(gpu, client_a, owner, false));
        assert!(record_pending_root(gpu, client_b, owner, false));
        assert!(add(Mirror {
            gpu,
            owner,
            client: client_r,
            object: client_r,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            ..EMPTY
        }));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        let slot_r = find_retired_root(gpu, client_r).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_b].orphaned = true;
        assert!(arm_deferred_root_retry(gpu));

        let one_ok = [(func::FREE, 0u32, &freed[..])];

        // Pass 1: frees only `client_a`, advances cursor past `idx_a`, and stays armed.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_some());
        assert!(find_retired_root(gpu, client_r).is_some());
        let saved_cursor = {
            let slots = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) };
            slots.iter().find(|s| s.used && s.gpu == gpu).unwrap().cursor
        };
        assert_eq!(saved_cursor, idx_a + 1);

        // Pass 2: resumes at `idx_b`, frees only `client_b`, advances cursor past `idx_b`, and
        // stays armed for the retired `CLASS_ROOT` mirror `client_r`.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_retired_root(gpu, client_r).is_some());
        let saved_cursor = {
            let slots = unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) };
            slots.iter().find(|s| s.used && s.gpu == gpu).unwrap().cursor
        };
        assert_eq!(saved_cursor, idx_b + 1);

        // Pass 3: resumes past `idx_b`, reaches `PENDING_ROOTS_CAP + slot_r`, frees `client_r`,
        // and disarms the GPU.
        assert!(slot_r < mirror_hi());
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_retired_root(gpu, client_r).is_none());

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(client_r);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn post_alloc_routes_kepler_device_vgpu_a080_to_gsp() {
        let _mirrors = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0x0007_0007u32;
        let client = 0xc1e0_0007u32;
        let device = 0x0080_0007u32;
        let vgpu_obj = 0xa080_0007u32;

        // Seed parent device mirror and fill remaining mirror slots so post_alloc
        // hits the mirror-slot reservation check inside the 0xa080 arm (proving
        // 0xa080 is routed to GSP-RM rather than returning None / local-only).
        assert!(add(Mirror {
            gpu,
            owner: 1,
            client,
            parent: client,
            object: device,
            class: 0x0080,
            ..EMPTY
        }));
        for i in 0..MAX_MIRRORS {
            let obj = 0x7200_0000u32 + (i as u32);
            let _ = add(Mirror {
                gpu,
                owner: 100 + (i as u64 % 3),
                client,
                parent: client,
                object: obj,
                class: 0x0080,
                ..EMPTY
            });
        }
        assert!(!has_mirror_slots(1));

        let mut node = Node::new();
        let mut params = [0u8; 4];
        let res = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                post_alloc(&mut node, client, device, vgpu_obj, 0xa080, &mut params, 1)
            })
        });

        drop_client(gpu, client);
        assert_eq!(res, Some(ST_NO_MEMORY));
    }

    #[test]
    fn host_only_allocations_skip_retired_device_free_retry() {
        let subdev_mirror = Some(Mirror {
            class: 0x2080,
            ..EMPTY
        });
        let dev_mirror = Some(Mirror {
            class: 0x0080,
            ..EMPTY
        });
        let mut nonstall_event_params = [0u8; 16];
        wr(&mut nonstall_event_params, 12, 0x0800_0000);
        let stall_event_params = [0u8; 16];

        // Host-only allocations must not retry a firmware FREE.
        assert!(!post_alloc_creates_firmware_object(0x00fe, dev_mirror, &[]));
        assert!(!post_alloc_creates_firmware_object(0x50a0, dev_mirror, &[]));
        assert!(!post_alloc_creates_firmware_object(0x0002, dev_mirror, &[]));
        assert!(!post_alloc_creates_firmware_object(
            rusd::CLASS,
            subdev_mirror,
            &[0u8; 8],
        ));
        assert!(!post_alloc_creates_firmware_object(
            0x0079,
            subdev_mirror,
            &nonstall_event_params,
        ));

        // Firmware-backed allocations (including stall events) keep the retry.
        assert!(post_alloc_creates_firmware_object(
            0x0079,
            subdev_mirror,
            &stall_event_params,
        ));
        assert!(post_alloc_creates_firmware_object(0x0080, None, &[]));
        assert!(post_alloc_creates_firmware_object(0x2080, dev_mirror, &[]));
        assert!(post_alloc_creates_firmware_object(0x90f1, dev_mirror, &[]));
        assert!(post_alloc_creates_firmware_object(0xa06c, dev_mirror, &[]));
        assert!(post_alloc_creates_firmware_object(0xa080, dev_mirror, &[]));
    }

    #[test]
    fn sync_gpu_advances_cursor_past_timed_out_device() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 91);
        let client_a = 0xc1d0_0c91;
        let client_b = 0xc1d0_0c92;
        let freed = [0u8; 24];
        let has_retired = |c: u32, o: u32| {
            table()[..mirror_hi()]
                .iter()
                .any(|m| m.used && m.client == c && m.object == o && m.retired.is_some())
        };

        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_sync_gpu_device_cursor(gpu);
        add_device_tree(gpu, owner, client_a, [0x11, 0x12, 0x13]);
        add_device_tree(gpu, owner, client_b, [0x21, 0x22, 0x23]);

        let mut node = Node::new();

        // Pass 1: device A times out -> stops after 1 timeout, retires device B without an RPC,
        // and saves cursor after device A.
        let pass1 = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&pass1, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(has_retired(client_a, 0x11));
        assert!(has_retired(client_b, 0x21));

        // Pass 2: resumes at device B (frees B!), then wraps to device A (which times out again).
        let pass2 = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&pass2, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(!has_retired(client_b, 0x21));
        assert!(has_retired(client_a, 0x11));

        // Pass 3: device A finally succeeds and cursor resets cleanly.
        let pass3 = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&pass3, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(!has_retired(client_a, 0x11));
        assert_eq!(sync_gpu_device_cursor(gpu), 0);

        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_bounds_orphan_root_sweep_and_defers_remaining() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 92);
        let client_a = 0xc1d0_0c93;
        let client_b = 0xc1d0_0c94;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        assert!(record_pending_root(gpu, client_a, owner, false));
        assert!(record_pending_root(gpu, client_b, owner, false));
        pending_roots()[find_pending_root(gpu, client_a).unwrap()].orphaned = true;
        pending_roots()[find_pending_root(gpu, client_b).unwrap()].orphaned = true;

        let mut node = Node::new();

        // Only ONE short status-0 (EIO) reply is provided: `sync_gpu` must attempt at most one
        // orphaned root under `nv_rs_rmapi_lock`, advance the cursor past `client_a`, and arm
        // deferred retry for the remaining orphaned roots.
        let eio_reply = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&eio_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(find_pending_root(gpu, client_b).is_some());
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // The deferred worker resumes at the saved cursor (`client_b`) and frees it without
        // re-hitting `client_a` first.
        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_a).is_some());

        // Next deferred pass wraps and frees `client_a`.
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_preserves_recovery_for_exhausted_roots_after_bounded_progress() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 93);
        let client_a = 0xc1d0_0c95;
        let client_b = 0xc1d0_0c96;
        let client_overflow = 0xc1d0_0c97;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_overflow);

        let mut node = Node::new();

        // 1. Root A has already exhausted DEFERRED_ROOT_RETRY_MAX attempts and an overflow root
        //    mirror is also at the retry cap; Root B is blocked by a retired device tree.
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX;

        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_b].orphaned = true;
        add_device_tree(gpu, owner, client_b, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client_b, 3).unwrap());

        assert!(add(Mirror {
            gpu,
            owner,
            client: client_overflow,
            object: client_overflow,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: DEFERRED_ROOT_RETRY_MAX,
            ..EMPTY
        }));

        // Cooldown is recorded with cursor after A (pointing at B).
        record_deferred_root_probe_cooldown(gpu, Some(100), idx_b);

        // 2. Firmware recovers: `sync_gpu` frees B's retired device tree, then frees B's root and
        //    yields after 1 root FREE RPC. Even though A and the overflow root mirror are at the
        //    retry cap, `sync_gpu` must arm bounded continuation so they get recovered.
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(find_retired_root(gpu, client_overflow).is_some());
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Deferred passes free the overflow root mirror and Root A in bounded 1-RPC steps.
        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_retired_root(gpu, client_overflow).is_none());

        // 3. Conversely, when only an exhausted root remains and `sync_gpu`'s synchronous FREE
        //    fails (unconfirmed recovery), recovery stays disarmed and cooldown is preserved.
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX;
        record_deferred_root_probe_cooldown(gpu, Some(200), idx_a);

        let eio_reply = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&eio_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(!DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.disarmed_at_ns),
            Some(200)
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_overflow);
    }

    #[test]
    fn sync_gpu_arms_deferred_root_cleanup_when_device_timeout_skips_root_sweep() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 94);
        let client_a = 0xc1d0_0c98;
        let client_b = 0xc1d0_0c99;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);

        let mut node = Node::new();
        assert!(record_pending_root(gpu, client_a, owner, false));
        pending_roots()[find_pending_root(gpu, client_a).unwrap()].orphaned = true;
        add_device_tree(gpu, owner, client_a, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client_a, 3).unwrap());
        add_device_tree(gpu, owner, client_b, [6, 7, 8]);
        mark_retiring(&mut node.gpu_nice, None, find(client_b, 6).unwrap());

        // First device FREE confirms (unblocking client_a's orphaned root), second times out so
        // `sync_gpu` skips `sweep_orphaned_roots` but still arms deferred root retry.
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
        ];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
    }

    #[test]
    fn sync_gpu_replaces_zero_budget_untried_only_slot_after_progress() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 95);
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        let mut node = Node::new();

        // Simulate a zero-budget, untried-only active slot with 8 previously tried orphaned roots
        // (1 attempt each) plus 1 untried orphaned root.
        let mut tried_clients = [0u32; 8];
        for (i, slot_client) in tried_clients.iter_mut().enumerate() {
            let client = 0xc1d0_0ca0 + i as u32;
            *slot_client = client;
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
            pending_roots()[idx].deferred_retries = 1;
        }
        let untried_client = 0xc1d0_0cb0;
        assert!(record_pending_root(gpu, untried_client, owner, false));
        let untried_idx = find_pending_root(gpu, untried_client).unwrap();
        pending_roots()[untried_idx].orphaned = true;
        pending_roots()[untried_idx].deferred_retries = 0;

        assert!(arm_deferred_root_retry(gpu));
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let active = slots.iter_mut().find(|s| s.used && s.gpu == gpu).unwrap();
            active.remaining = 0;
            active.cursor = untried_idx;
            active.probe = false;
        }
        // Re-apply 1 prior attempt on the 8 tried roots after arm_deferred_root_retry reset them.
        for &client in &tried_clients {
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].deferred_retries = 1;
        }

        // Firmware recovers: last close confirms the untried root's FREE and stops after 1 RPC.
        let sync_replies = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&sync_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, untried_client).is_none());
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // The deferred worker must have a non-zero retry budget and drain all 8 surviving roots
        // instead of disarming immediately on an untried-only slot.
        let worker_replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        for batch in 0..2 {
            crate::ga10x_gsp::with_test_rpc_replies(&worker_replies, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    for step in 0..4 {
                        let expected_more = !(batch == 1 && step == 3);
                        assert_eq!(
                            retry_orphaned_roots_locked(Some(&mut node.gpu_nice)),
                            expected_more
                        );
                    }
                });
            });
        }
        for &client in &tried_clients {
            assert!(find_pending_root(gpu, client).is_none());
        }

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_honors_stall_cooldown_when_last_close_makes_no_progress() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 96);
        let client_survivor = 0xc1d0_0cc0;
        let client_ninth = 0xc1d0_0cc1;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        let mut node = Node::new();
        assert!(record_pending_root(gpu, client_survivor, owner, false));
        let idx_survivor = find_pending_root(gpu, client_survivor).unwrap();
        pending_roots()[idx_survivor].orphaned = true;
        pending_roots()[idx_survivor].deferred_retries = 1;

        assert!(record_pending_root(gpu, client_ninth, owner, false));
        let idx_ninth = find_pending_root(gpu, client_ninth).unwrap();
        pending_roots()[idx_ninth].orphaned = true;
        pending_roots()[idx_ninth].deferred_retries = 0;

        // Worker exhausted its retry window across 8 different roots, disarmed, and recorded a
        // stall cooldown while survivors still have deferred_retries < DEFERRED_ROOT_RETRY_MAX.
        set_test_deferred_root_now_ns(1_000_000);
        record_deferred_root_probe_cooldown(gpu, Some(1_000_000), idx_ninth);
        set_test_deferred_root_now_ns(1_000_000 + 1_000);

        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(!DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before
        );
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.disarmed_at_ns),
            Some(1_000_000)
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_preserves_active_retry_budget_when_another_root_is_freed() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 97);
        let client_a = 0xc1d0_0cd0;
        let client_b = 0xc1d0_0cd1;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);

        let mut node = Node::new();
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_b].orphaned = true;
        add_device_tree(gpu, owner, client_b, [21, 22, 23]);
        mark_retiring(&mut node.gpu_nice, None, find(client_b, 21).unwrap());

        assert!(arm_deferred_root_retry(gpu));
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let active = slots.iter_mut().find(|s| s.used && s.gpu == gpu).unwrap();
            active.remaining = 1;
            active.consecutive_timeouts = DEFERRED_ROOT_RETRY_MAX - 1;
            active.cursor = idx_b;
            active.probe = false;
        }
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX - 1;

        // Last close frees B's retired device tree and confirms B's root FREE.
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_a).is_some());
        assert_eq!(
            pending_roots()[idx_a].deferred_retries,
            DEFERRED_ROOT_RETRY_MAX - 1
        );
        let active = deferred_root_retry_for(gpu).expect("active retry window preserved");
        assert_eq!(active.remaining, 1);
        assert_eq!(active.consecutive_timeouts, DEFERRED_ROOT_RETRY_MAX - 1);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
    }

    #[test]
    fn v1_pointer_controls_never_forward_flat_on_wrong_class_or_size() {
        use nv_rs_core::rmapi::channel::NoEngine;

        let gpu = 1;
        let client = 2;
        let dev = 3;
        let subdev = 4;
        let owner = 1;

        for (cmd, wrong_obj, wrong_class) in [
            (0x2080_1301, dev, 0x0080),
            (0x2080_1802, dev, 0x0080),
            (0x2080_0802, dev, 0x0080),
            (0x2080_0101, dev, 0x0080),
            (0x2080_0123, dev, 0x0080),
            (0x0080_0201, subdev, 0x2080),
            (0x0080_1104, subdev, 0x2080),
            (0x0080_1b01, subdev, 0x2080),
        ] {
            let mut node = Node::new();
            let mut top_bytes = [0u8; 32];
            wr(&mut top_bytes, 0, client);
            wr(&mut top_bytes, 4, wrong_obj);
            wr(&mut top_bytes, 8, cmd);
            wr(&mut top_bytes, 24, 16);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params16 = [0u8; 16];
            let res_wrong_class = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: wrong_obj,
                        class: wrong_class,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params16,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            assert_eq!(
                res_wrong_class, None,
                "{cmd:#x} on class {wrong_class:#x} must fall back to host, never forward flat"
            );

            // Wrong params length with empty nested must be rejected by validate(), never forwarded flat.
            wr(&mut top_bytes, 24, 8);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params8 = [0u8; 8];
            let res_wrong_len = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: wrong_obj,
                        class: wrong_class,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params8,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            if nv_rs_core::rmapi::server::control_info(cmd).is_some() {
                assert_eq!(res_wrong_len, Some(0), "{cmd:#x} short params");
                assert_eq!(rd(&top_bytes, 28), ST_INVALID_ARGUMENT, "{cmd:#x} short params");
            } else {
                assert_eq!(res_wrong_len, None, "{cmd:#x} short params host fallback");
            }
        }

        // Matching class with short params for 0x2080_1301 & 0x2080_1802 must also reject cleanly,
        // never forwarding flat.
        for cmd in [0x2080_1301u32, 0x2080_1802] {
            let mut node = Node::new();
            let mut top_bytes = [0u8; 32];
            wr(&mut top_bytes, 0, client);
            wr(&mut top_bytes, 4, subdev);
            wr(&mut top_bytes, 8, cmd);
            wr(&mut top_bytes, 24, 8);
            wr(&mut top_bytes, 28, ST_BUSY_RETRY);
            let mut params8 = [0u8; 8];
            let res = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu,
                        owner,
                        client,
                        parent: client,
                        object: subdev,
                        class: 0x2080,
                        ..EMPTY
                    }));
                    let r = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x2a,
                        &mut top_bytes,
                        &mut params8,
                        &mut [],
                    );
                    drop_client(gpu, client);
                    r
                })
            });
            assert_eq!(res, Some(0), "{cmd:#x} short params on 0x2080");
            assert_eq!(rd(&top_bytes, 28), ST_INVALID_ARGUMENT, "{cmd:#x} short params on 0x2080");
        }
    }

    #[test]
    fn rusd_free_defers_to_native_when_reusing_retired_device_handle() {
        use nv_rs_abi::NvStatus;
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::channel::NoEngine;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (0x710a, 92);
        let client = 0xc1d0_0c99;
        let reused_handle = 0x0000_0042;
        let freed = [0u8; 24];

        clear_client_mirrors(client);

        let mut node = Node::new();
        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, client, reused_handle), NvStatus::OK);
        assert_eq!(node.classes.rusd.object_gpu(client, reused_handle), Some(gpu));

        let retired = RetiredTree::next(gpu);
        let mut top = [0u8; 16];
        wr(&mut top, 0, client);
        wr(&mut top, 4, client);
        wr(&mut top, 8, reused_handle);
        wr(&mut top, 12, ST_BUSY_RETRY);

        // While the live RUSD object holds `reused_handle`, RM_FREE must defer to native FREE
        // (return None without sending a firmware FREE RPC for the retired device).
        let res_live = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    object: client,
                    ..EMPTY
                }));
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: reused_handle,
                    class: 0x0080,
                    retired: Some(retired),
                    ..EMPTY
                }));
                pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut [])
            })
        });
        assert_eq!(res_live, None);
        assert!(
            table()[..mirror_hi()]
                .iter()
                .any(|m| m.used && m.client == client && m.object == reused_handle && m.retired.is_some()),
            "retired device mirror should remain untouched while live RUSD holds the handle"
        );

        // Once native FREE removes the RUSD object, a subsequent RM_FREE for the retired device
        // handle retries firmware retirement as before.
        node.classes.rusd.remove_object(client, reused_handle);
        assert_eq!(node.classes.rusd.object_gpu(client, reused_handle), None);
        let replies = [(func::FREE, 0u32, &freed[..])];
        let res_after = crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut [])
            })
        });
        assert_eq!(res_after, Some(0));
        assert_eq!(rd(&top, 12), 0);
        assert!(
            !table()[..mirror_hi()]
                .iter()
                .any(|m| m.used && m.client == client && m.object == reused_handle && m.retired.is_some()),
            "retired device mirror should be cleared once RUSD object is gone"
        );

        clear_client_mirrors(client);
    }

    #[test]
    fn queued_quota_probe_cancels_without_rpc_or_cooldown_when_slot_opens() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0x710b;
        let owner = 93;
        let base_client = 0xc1d1_0000;

        clear_deferred_root_probe_cooldown(gpu);
        for c in base_client..(base_client + MAX_PENDING_ROOTS_PER_GPU as u32) {
            clear_pending_root_for(gpu, c);
        }

        // Fill all 64 pending-root slots on `gpu` with orphaned roots.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner, true));
            let idx = find_pending_root(gpu, c).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Arm a quota probe while the quota is full.
        set_test_deferred_root_now_ns(10_000_000_000);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe));

        // Before the worker runs, another owner confirms a pending root's FREE, freeing one slot.
        clear_pending_root_for(gpu, base_client);
        assert!(has_fresh_pending_root_slot(gpu));

        // Worker runs under a no-send transport: must cancel the probe without sending any RPC
        // and without starting a cooldown.
        let armed_after = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || retry_orphaned_roots_locked(None))
        });
        assert!(!armed_after);
        assert!(deferred_root_retry_for(gpu).is_none());
        assert!(!deferred_root_cooldown_active(gpu));

        for c in base_client..(base_client + MAX_PENDING_ROOTS_PER_GPU as u32) {
            clear_pending_root_for(gpu, c);
        }
        clear_deferred_root_probe_cooldown(gpu);
    }

    #[test]
    fn explicit_rm_free_scopes_retired_device_retry_to_live_parent_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::channel::NoEngine;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b, owner) = (0x710c, 0x710d, 94);
        let client = 0xc1d2_0001;
        let retired_dev = 0x0000_0051;
        let parent_on_b = 0x0000_0052;
        let freed = [0u8; 24];

        clear_client_mirrors(client);

        let mut node = Node::new();
        let retired = RetiredTree::next(gpu_a);
        let mut top = [0u8; 16];
        wr(&mut top, 0, client);
        wr(&mut top, 4, parent_on_b);
        wr(&mut top, 8, retired_dev);
        wr(&mut top, 12, ST_BUSY_RETRY);

        // Live parent resolves to `gpu_b`, while `retired_dev` is retired on `gpu_a`.
        // Explicit RM_FREE must NOT retire `gpu_a`'s device tree when parent resolves to `gpu_b`.
        let res_cross_gpu = crate::ga10x_gsp::with_test_running_no_send_transport(|gsp_a| {
            crate::ga10x_gsp::with_test_running_no_send_transport(|gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror { gpu: gpu_b, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        parent: client,
                        object: retired_dev,
                        class: 0x0080,
                        retired: Some(retired),
                        ..EMPTY
                    }));
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client,
                        parent: client,
                        object: parent_on_b,
                        class: 0x0080,
                        ..EMPTY
                    }));
                    pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut [])
                })
            })
        });
        assert_eq!(res_cross_gpu, None);
        assert!(
            retired_devices_holding(client, retired_dev).any(|m| m.gpu == gpu_a && m.object == retired_dev),
            "retired device on gpu_a must stay untouched when live parent resolves to gpu_b"
        );

        // When parent is the client root (unscoped), explicit RM_FREE retries the retired device on `gpu_a`.
        wr(&mut top, 4, client);
        let replies = [(func::FREE, 0u32, &freed[..])];
        let res_unscoped = crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp_a| {
            ga10x::with_test_control_gpu(gpu_a, gsp_a, || {
                pre(&mut node, &mut NoEngine, owner, true, 0x29, &mut top, &mut [], &mut [])
            })
        });
        assert_eq!(res_unscoped, Some(0));
        assert_eq!(rd(&top, 12), 0);
        assert!(retired_devices_holding(client, retired_dev).next().is_none());

        clear_client_mirrors(client);
    }

    #[test]
    fn explicit_rm_free_scopes_retained_tsg_retry_to_live_parent_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{channel::NoEngine, status};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b, owner) = (0x710e, 0x710f, 95);
        let client = 0xc1d3_0001;
        let dev_a = 0x0000_0061;
        let dev_b = 0x0000_0062;
        let h_tsg = 0x0000_0063;
        let freed = [0u8; 24];

        clear_client_mirrors(client);

        let mut node = Node::new();
        let mut top = [0u8; 16];
        wr(&mut top, 0, client);
        wr(&mut top, 4, dev_b);
        wr(&mut top, 8, h_tsg);
        wr(&mut top, 12, ST_BUSY_RETRY);

        let replies_a = [
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_a, |gsp_a| {
            crate::ga10x_gsp::with_test_running_no_send_transport(|gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    assert!(add(Mirror { gpu: gpu_a, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror { gpu: gpu_b, owner, client, object: client, ..EMPTY }));
                    assert!(add(Mirror {
                        gpu: gpu_a,
                        owner,
                        client,
                        parent: client,
                        object: dev_a,
                        class: 0x0080,
                        ..EMPTY
                    }));
                    assert!(add(Mirror {
                        gpu: gpu_b,
                        owner,
                        client,
                        parent: client,
                        object: dev_b,
                        class: 0x0080,
                        ..EMPTY
                    }));
                    let ga = ga10x::get(gpu_a).unwrap();
                    ga.objs.test_seed_tsg(0, client, dev_a, h_tsg);
                    assert_eq!(objs::free_tsg(ga, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                    // Live parent `dev_b` resolves to `gpu_b`: must NOT retire `h_tsg` on `gpu_a`.
                    let res_cross = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x29,
                        &mut top,
                        &mut [],
                        &mut [],
                    );
                    assert_eq!(res_cross, None);

                    // Live parent `dev_a` resolves to `gpu_a`: retries and retires `h_tsg` on `gpu_a`.
                    wr(&mut top, 4, dev_a);
                    let res_same = pre(
                        &mut node,
                        &mut NoEngine,
                        owner,
                        true,
                        0x29,
                        &mut top,
                        &mut [],
                        &mut [],
                    );
                    assert_eq!(res_same, Some(0));
                    assert_eq!(rd(&top, 12), 0);
                    assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu_a)), None);
                })
            })
        });

        clear_client_mirrors(client);
    }

    #[test]
    fn rusd_free_defers_to_native_when_reusing_retained_tsg_handle() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::{channel::NoEngine, status};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (0x7110, 96);
        let client = 0xc1d3_0002;
        let dev = 0x0000_0071;
        let reused_handle = 0x0000_0072;
        let freed = [0u8; 24];

        clear_client_mirrors(client);

        let mut node = Node::new();
        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu, client, reused_handle),
            nv_rs_abi::NvStatus::OK
        );

        let mut top = [0u8; 16];
        wr(&mut top, 0, client);
        wr(&mut top, 4, dev);
        wr(&mut top, 8, reused_handle);
        wr(&mut top, 12, ST_BUSY_RETRY);

        let replies = [
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(add(Mirror { gpu, owner, client, object: client, ..EMPTY }));
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: client,
                    object: dev,
                    class: 0x0080,
                    ..EMPTY
                }));
                let g = ga10x::get(gpu).unwrap();
                g.objs.test_seed_tsg(0, client, dev, reused_handle);
                assert_eq!(
                    objs::free_tsg(g, client, reused_handle),
                    Some(Ok(status::TIMEOUT.0))
                );

                // Live RUSD object reusing the retained TSG handle on the same GPU: pre() must
                // defer to native RUSD free without retiring the retained TSG.
                let res = pre(
                    &mut node,
                    &mut NoEngine,
                    owner,
                    true,
                    0x29,
                    &mut top,
                    &mut [],
                    &mut [],
                );
                assert_eq!(res, None);

                // Once the native RUSD object is removed, explicit FREE reconciles the retained TSG.
                node.classes.rusd.remove_object(client, reused_handle);
                let res_after = pre(
                    &mut node,
                    &mut NoEngine,
                    owner,
                    true,
                    0x29,
                    &mut top,
                    &mut [],
                    &mut [],
                );
                assert_eq!(res_after, Some(0));
                assert_eq!(rd(&top, 12), 0);
                assert_eq!(
                    reconcile_retained_tsg(owner, client, reused_handle, Some(gpu)),
                    None
                );
            })
        });

        clear_client_mirrors(client);
    }

    #[test]
    fn sync_gpu_promotes_quota_probe_when_overflow_root_survives() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 98);
        let overflow_client = 0xc1d3_0010;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);

        let mut node = Node::new();
        // Seed an orphaned overflow root (retired CLASS_ROOT mirror in table(), not pending_roots).
        assert!(add(Mirror {
            gpu,
            owner,
            client: overflow_client,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let overflow_idx = (0..mirror_hi())
            .find(|&i| {
                let m = table()[i];
                m.used && m.client == overflow_client && m.class == CLASS_ROOT
            })
            .unwrap();
        let overflow_cursor = PENDING_ROOTS_CAP + overflow_idx;

        // Fill the pending-root quota with owned, non-orphaned roots so promotion cannot rely on
        // `has_fresh_pending_root_slot(gpu)` and depends strictly on the surviving overflow root.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            assert!(record_pending_root(gpu, 0xc1d3_1000 + i as u32, owner, false));
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Queue a quota probe whose cursor points at the overflow root.
        assert!(arm_deferred_root_retry_probe(gpu));
        set_deferred_root_cursor(gpu, overflow_cursor);
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe));

        // Last close attempts the overflow root synchronously and times out; sync_gpu must promote
        // the queued probe so the deferred worker can visit and free the overflow root.
        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| !s.probe));
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );

        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(
            !(0..mirror_hi()).any(|i| {
                let m = table()[i];
                m.used && m.client == overflow_client && m.class == CLASS_ROOT
            })
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);
    }

    #[test]
    fn sync_gpu_schedules_post_cooldown_continuation_when_device_free_unblocks_root() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 99);
        let client_b = 0xc1d3_0020;
        let client_c = 0xc1d3_0021;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);

        let mut node = Node::new();
        // Root B is orphaned but blocked by its retired device tree; device C will time out.
        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_b].orphaned = true;
        add_device_tree(gpu, owner, client_b, [31, 32, 33]);
        mark_retiring(&mut node.gpu_nice, None, find(client_b, 31).unwrap());

        add_device_tree(gpu, owner, client_c, [41, 42, 43]);
        mark_retiring(&mut node.gpu_nice, None, find(client_c, 41).unwrap());

        // GPU is inside stall cooldown (disarmed at t = 1_000_000).
        set_test_deferred_root_now_ns(1_000_000);
        record_deferred_root_probe_cooldown(gpu, Some(1_000_000), idx_b);
        set_test_deferred_root_now_ns(1_000_000 + 1_000);

        // Last close confirms device B's FREE (unblocking root B), then times out on device C so
        // the synchronous root sweep is skipped.
        let sync_replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
        ];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&sync_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(DEFERRED_ROOT_RETRY_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );
        assert!(find_pending_root(gpu, client_b).is_some());

        // Before cooldown expiry: worker stays armed without sending any firmware RPC.
        set_test_deferred_root_now_ns(1_000_000 + DEFERRED_ROOT_PROBE_COOLDOWN_NS - 1);
        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_some());

        // Once cooldown expires: worker executes the bounded continuation and frees root B.
        set_test_deferred_root_now_ns(1_000_000 + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let worker_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&worker_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);
    }

    #[test]
    fn sync_gpu_promotes_queued_probe_so_open_quota_slot_does_not_cancel_last_close_recovery() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 99);
        let client_a = 0xc1d3_0030;
        let client_b = 0xc1d3_0031;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);

        let mut node = Node::new();
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_b].orphaned = true;

        // A quota-blocked allocation queued a probe, and an explicit FREE opened a pending-root
        // slot before the worker ran (so `has_fresh_pending_root_slot(gpu)` is now true).
        assert!(arm_deferred_root_retry_probe(gpu));
        set_deferred_root_cursor(gpu, idx_a);
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe));
        assert!(has_fresh_pending_root_slot(gpu));

        // Last close runs with no native devices left: synchronous sweep tries A, times out,
        // advances cursor to B, and hands off recovery to the queued slot.
        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });

        // The probe must have been promoted to a normal bounded retry window preserving cursor B.
        let promoted = deferred_root_retry_for(gpu).expect("deferred retry slot must stay armed");
        assert!(!promoted.probe);
        assert_eq!(promoted.cursor, idx_b);
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );

        // When the worker runs, the open pending-root slot must NOT cancel last-close recovery:
        // it must attempt and confirm B's FREE from the preserved cursor.
        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(find_pending_root(gpu, client_b).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
    }

    #[test]
    fn close_promotes_delayed_continuation_while_repeated_sync_gpu_keeps_cooldown() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 101);
        let client_a = 0xc1d3_0040;
        let client_b = 0xc1d3_0041;
        let client_c = 0xc1d3_0042;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);

        let mut node = Node::new();
        // Root A is exhausted at the retry cap; root B is orphaned and untried.
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX;

        assert!(record_pending_root(gpu, client_b, owner, false));
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        pending_roots()[idx_b].orphaned = true;

        // Device C stays retired and times out so repeated sync_gpu makes no root progress.
        add_device_tree(gpu, owner, client_c, [51, 52, 53]);
        mark_retiring(&mut node.gpu_nice, None, find(client_c, 51).unwrap());

        let disarmed_at = 2_000_000u64;
        let deadline = disarmed_at + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(disarmed_at + 1_000);
        record_deferred_root_probe_cooldown(gpu, Some(disarmed_at), idx_b);
        assert!(arm_deferred_root_retry_after(gpu, deadline));

        // 1. Repeated sync_gpu without new root progress must NOT clear the unexpired cooldown.
        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        let still_delayed = deferred_root_retry_for(gpu).expect("delayed slot must stay armed");
        assert_eq!(still_delayed.not_before_ns, deadline);
        assert_eq!(pending_roots()[idx_a].deferred_retries, DEFERRED_ROOT_RETRY_MAX);

        // 2. A normal file close (`arm_deferred_root_retry`) must promote the delayed continuation
        //    to a fresh normal retry window: clearing `not_before_ns`, preserving cursor, and
        //    resetting exhausted retry counts so A gets a new bounded retry opportunity.
        assert!(arm_deferred_root_retry(gpu));
        let promoted = deferred_root_retry_for(gpu).expect("promoted slot must stay armed");
        assert!(!promoted.probe);
        assert_eq!(promoted.not_before_ns, 0);
        assert_eq!(promoted.cursor, idx_b);
        assert_eq!(promoted.remaining, DEFERRED_ROOT_RETRY_MAX);
        assert_eq!(pending_roots()[idx_a].deferred_retries, 0);

        // Worker now runs immediately (still before the old cooldown deadline) and frees B on the
        // first pass (yielding with A still armed), then frees A on the second pass.
        let ok_replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_b).is_none());
                assert!(find_pending_root(gpu, client_a).is_some());
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());
        assert!(find_pending_root(gpu, client_b).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);
    }

    #[test]
    fn canceling_delayed_continuation_without_rpc_preserves_original_cooldown() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 102);
        let client_a = 0xc1d3_0050;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);

        let mut node = Node::new();
        // Only exhausted root A remains (e.g., eligible root B was already freed elsewhere).
        assert!(record_pending_root(gpu, client_a, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX;

        let disarmed_at = 3_000_000u64;
        let deadline = disarmed_at + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        record_deferred_root_probe_cooldown(gpu, Some(disarmed_at), idx_a);
        assert!(arm_deferred_root_retry_after(gpu, deadline));

        // Worker wakes mid-cooldown, finds no eligible root below the cap, and cancels without RPC.
        set_test_deferred_root_now_ns(disarmed_at + 1_000_000);
        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown entry must be retained");
        assert_eq!(cd.disarmed_at_ns, Some(disarmed_at));

        // At the original deadline, a quota probe for A must now be eligible.
        set_test_deferred_root_now_ns(deadline);
        assert!(arm_deferred_root_retry_probe(gpu));

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
    }

    #[test]
    fn post_free_retries_owned_retained_root_on_invalid_client_after_handle_reuse() {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::memory::NoOs;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 0x0000_0100u32;
        let client = 0xc1d0_0042u32;
        let orig_owner = 0x1111u64;
        let reuse_owner = 0x2222u64;
        let unrelated_owner = 0x3333u64;

        clear_pending_roots_gpu(gpu);
        clear_client_mirrors(client);

        let mut node = Node::new();

        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                // 1. Original owner has a retained pending root (firmware free failed earlier);
                //    another file (`reuse_owner`) now holds the same client handle on the GPU.
                assert!(record_pending_root(gpu, client, orig_owner, true));
                assert!(add(Mirror {
                    gpu,
                    owner: reuse_owner,
                    client,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));

                // 2. Unrelated caller (`unrelated_owner`) getting `INVALID_CLIENT` must NOT retry.
                let mut top_unrel = [0u8; 16];
                wr(&mut top_unrel, 0, client);
                wr(&mut top_unrel, 4, client);
                wr(&mut top_unrel, 8, client);
                wr(&mut top_unrel, 12, ST_INVALID_CLIENT);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top_unrel,
                    &mut [],
                    unrelated_owner,
                    0,
                );
                assert_eq!(rd(&top_unrel, 12), ST_INVALID_CLIENT);
                assert!(find_owned_pending_root_any(client, orig_owner).is_some());
                assert!(find_owned_root_any(client, reuse_owner).is_some());

                // 3. Original owner retries `0x29` and native server returns `INVALID_CLIENT` due
                //    to handle reuse; with ENODEV transport, the retry fails before sending and
                //    retains BOTH records while changing status from `ST_INVALID_CLIENT`.
                let mut top_fail = [0u8; 16];
                wr(&mut top_fail, 0, client);
                wr(&mut top_fail, 4, client);
                wr(&mut top_fail, 8, client);
                wr(&mut top_fail, 12, ST_INVALID_CLIENT);
                post(
                    &mut node,
                    &mut NoOs,
                    &mut NoEngine,
                    0x29,
                    &mut top_fail,
                    &mut [],
                    orig_owner,
                    0,
                );
                assert_ne!(rd(&top_fail, 12), 0);
                assert_ne!(rd(&top_fail, 12), ST_INVALID_CLIENT);
                assert!(find_owned_pending_root_any(client, orig_owner).is_some());
                assert!(find_owned_root_any(client, reuse_owner).is_some());

                // 4. Clean up test mirrors and pending roots.
                clear_pending_roots_gpu(gpu);
                drop_client(gpu, client);
            })
        });
    }

    #[test]
    fn sync_gpu_keeps_single_pass_probe_when_quota_is_still_full() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 105);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        let mut node = Node::new();
        // Fill all 64 pending-root slots for this GPU so the quota is full.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d4_0000 + i as u32;
            clear_client_mirrors(client);
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        let idx_0 = find_pending_root(gpu, 0xc1d4_0000).unwrap();
        let idx_1 = find_pending_root(gpu, 0xc1d4_0001).unwrap();
        assert!(arm_deferred_root_retry_probe(gpu));
        set_deferred_root_cursor(gpu, idx_0);
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe));

        // Last close makes no progress (synchronous root FREE times out), quota is still full,
        // no device was released, and no overflow root exists: probe must remain single-pass
        // while preserving the advanced cursor.
        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });

        let slot = deferred_root_retry_for(gpu).expect("probe slot must stay armed");
        assert!(slot.probe, "full-quota no-progress last close must keep single-pass probe");
        assert!(
            !slot.cancel_on_quota_open,
            "last-close recovery must stay independent of later quota relief"
        );
        assert_eq!(slot.cursor, idx_1);
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            clear_client_mirrors(0xc1d4_0000 + i as u32);
        }
    }

    #[test]
    fn sync_gpu_last_close_recovery_survives_later_quota_open() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, orphan_owner, live_owner) = (7, 108, 109);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        let mut node = Node::new();
        // Fill all 64 pending-root slots: orphaned roots A (0), B (1), ..., and an owned pending
        // root C (last slot) filling the quota.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d6_0000 + i as u32;
            clear_client_mirrors(client);
            let is_c = i + 1 == MAX_PENDING_ROOTS_PER_GPU;
            let owner = if is_c { live_owner } else { orphan_owner };
            assert!(record_pending_root(gpu, client, owner, false));
            if !is_c {
                let idx = find_pending_root(gpu, client).unwrap();
                pending_roots()[idx].orphaned = true;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        let client_a = 0xc1d6_0000;
        let client_b = 0xc1d6_0001;
        let client_c = 0xc1d6_0000 + (MAX_PENDING_ROOTS_PER_GPU - 1) as u32;
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        let idx_c = find_pending_root(gpu, client_c).unwrap();

        // 1. Queue a quota-only single-pass probe starting at A.
        assert!(arm_deferred_root_retry_probe(gpu));
        set_deferred_root_cursor(gpu, idx_a);
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe && s.cancel_on_quota_open));

        // 2. Last device close times out on A and saves the cursor at B. Because quota is still
        //    full, it preserves single-pass probe mode while clearing quota-only cancellation.
        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        let slot = deferred_root_retry_for(gpu).expect("probe slot must stay armed");
        assert!(slot.probe);
        assert!(!slot.cancel_on_quota_open);
        assert_eq!(slot.cursor, idx_b);

        // 3. Before the worker runs, C's owner retries its FREE successfully, opening a quota slot.
        clear_pending_root(idx_c);
        assert!(has_fresh_pending_root_slot(gpu));

        // 4. The worker must NOT cancel the queued last-close recovery; it attempts B in a single
        //    pass and then disarms (leaving A untouched in that pass).
        let freed = [0u8; 16];
        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(
            find_pending_root(gpu, client_b).is_none(),
            "worker must attempt and recover B even after a quota slot opened"
        );
        assert!(
            find_pending_root(gpu, client_a).is_some(),
            "single-pass probe bound must stop after attempting B"
        );
        assert!(
            deferred_root_retry_for(gpu).is_none(),
            "single-pass probe must disarm after its pass"
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            clear_client_mirrors(0xc1d6_0000 + i as u32);
        }
    }

    #[test]
    fn retry_retired_arms_and_schedules_unblocked_orphaned_root() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, other_owner, client) = (7, 106, 107, 0xc1d5_0001);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client);

        let mut node = Node::new();
        // Owner holds a retired device tree for `client` while `other_owner` leaves an orphaned
        // pending root for the same `client` (blocked by `has_retired_trees_of`).
        add_device_tree(gpu, owner, client, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
        assert!(record_pending_root(gpu, client, other_owner, false));
        let idx = find_pending_root(gpu, client).unwrap();
        pending_roots()[idx].orphaned = true;

        let ok_reply = [(func::FREE, 0, &[0; 16][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    retry_retired(&mut node.gpu_nice, || owned_retired_device(
                        owner,
                        Some(gpu),
                        client,
                        4
                    )),
                    Some(0)
                );
            });
        });

        let slot = deferred_root_retry_for(gpu)
            .expect("confirmed retired device FREE must arm deferred retry for unblocked root");
        assert!(!slot.probe);
        assert_eq!(slot.not_before_ns, 0);
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );

        // Cooldown variant: when a stall cooldown is active, arm after the cooldown deadline and
        // still schedule the retirement retry worker.
        clear_all_deferred_root_retries();
        let disarmed_at = 1_000_000u64;
        set_test_deferred_root_now_ns(disarmed_at + 100);
        record_deferred_root_probe_cooldown(gpu, Some(disarmed_at), 0);
        assert!(deferred_root_cooldown_active(gpu));

        add_device_tree(gpu, owner, client, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client, 3).unwrap());
        let retries_before_cd =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    retry_retired(&mut node.gpu_nice, || owned_retired_device(
                        owner,
                        Some(gpu),
                        client,
                        4
                    )),
                    Some(0)
                );
            });
        });

        let cd_slot = deferred_root_retry_for(gpu)
            .expect("confirmed retired device FREE during cooldown must arm delayed retry");
        assert!(!cd_slot.probe);
        assert_eq!(
            cd_slot.not_before_ns,
            disarmed_at.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS)
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before_cd + 1
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client);
    }

    #[test]
    fn retry_retired_refused_arms_unblocked_root_without_backing_release_and_unrelated_preserves_probe() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, other_owner, client_a, client_d) = (7, 108, 109, 0xc1d5_0010, 0xc1d5_0011);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_d);

        let mut node = Node::new();
        let prev_pending = crate::uvm_interface_ffi::test_swap_pending_backings(true);

        // 1. Definite refusal (ST_INVALID_STATE) ends the retired tree and arms deferred root
        //    recovery for client_a's newly unblocked orphaned root, without notifying backing
        //    reclaim because GSP-RM did not confirm the device FREE.
        add_device_tree(gpu, owner, client_a, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client_a, 3).unwrap());
        assert!(record_pending_root(gpu, client_a, other_owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        let refused_reply = [(func::FREE, ST_INVALID_STATE, &[0; 16][..])];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        let reclaim_before =
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&refused_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    retry_retired(&mut node.gpu_nice, || owned_retired_device(
                        owner,
                        Some(gpu),
                        client_a,
                        4
                    )),
                    Some(ST_INVALID_STATE)
                );
            });
        });

        let slot = deferred_root_retry_for(gpu)
            .expect("refused retired device FREE that unblocks a root must arm deferred retry");
        assert!(!slot.probe);
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get()),
            reclaim_before,
            "refused retired device FREE must not notify backing reclaim"
        );

        // 2. Timeout leaves the retired tree retiring: neither backing reclaim nor root retry is
        //    triggered.
        clear_all_deferred_root_retries();
        add_device_tree(gpu, owner, client_a, [3, 4, 5]);
        mark_retiring(&mut node.gpu_nice, None, find(client_a, 3).unwrap());

        let timeout_reply = [(func::FREE, ST_TIMEOUT, &[0; 16][..])];
        let retries_before_to =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        let reclaim_before_to =
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&timeout_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    retry_retired(&mut node.gpu_nice, || owned_retired_device(
                        owner,
                        Some(gpu),
                        client_a,
                        4
                    )),
                    Some(ST_TIMEOUT)
                );
            });
        });

        assert!(
            deferred_root_retry_for(gpu).is_none(),
            "timeout leaves retired tree retiring and must not arm deferred root retry"
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before_to
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get()),
            reclaim_before_to
        );

        // 3. Unrelated client_d confirmed device FREE notifies backing reclaim, but does NOT
        //    promote client_a's queued quota probe or schedule extra root recovery. Keep an
        //    eligible orphaned pending root for client_a, fill the remaining pending-root quota,
        //    and arm the probe through the real quota-blocked `ensure_client` path so a regression
        //    to a GPU-wide eligibility check would promote the probe and fail the assertion.
        clear_client_mirrors(client_a);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        assert!(record_pending_root(gpu, client_a, other_owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        for i in 1..MAX_PENDING_ROOTS_PER_GPU {
            assert!(record_pending_root(
                gpu,
                0xc1d5_0100 + i as u32,
                other_owner,
                false
            ));
        }
        let fresh_client = 0xc1d5_0200;
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!ensure_client(ga10x::get(gpu).unwrap(), fresh_client, owner));
            });
        });
        let probe_before = deferred_root_retry_for(gpu).unwrap();
        assert!(probe_before.probe);
        assert!(probe_before.cancel_on_quota_open);

        add_device_tree(gpu, owner, client_d, [6, 7, 8]);
        mark_retiring(&mut node.gpu_nice, None, find(client_d, 6).unwrap());

        let ok_reply = [(func::FREE, 0, &[0; 16][..])];
        let retries_before_unrel =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        let reclaim_before_unrel =
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    retry_retired(&mut node.gpu_nice, || owned_retired_device(
                        owner,
                        Some(gpu),
                        client_d,
                        7
                    )),
                    Some(0)
                );
            });
        });

        let probe_after = deferred_root_retry_for(gpu).unwrap();
        assert!(
            probe_after.probe && probe_after.cancel_on_quota_open,
            "unrelated client device FREE must not promote queued quota probe"
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before_unrel
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_BACKING_RECLAIM_QUEUE_COUNT.with(|c| c.get()),
            reclaim_before_unrel + 1,
            "confirmed device FREE must still notify backing reclaim"
        );

        crate::uvm_interface_ffi::test_swap_pending_backings(prev_pending);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_d);
    }

    #[test]
    fn sync_gpu_schedules_post_cooldown_retry_when_refused_device_free_unblocks_root_without_backing_release() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, other_owner) = (7, 110, 111);
        let client_a = 0xc1d5_0020;
        let client_b = 0xc1d5_0021;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);

        let mut node = Node::new();
        // 1. Orphaned root for client_a is blocked by one retired device tree while GPU is in
        //    stall cooldown with no worker armed. Definite device FREE refusal ends the retired
        //    tree without confirming device release; synchronous root FREE then times out.
        assert!(record_pending_root(gpu, client_a, other_owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        add_device_tree(gpu, owner, client_a, [31, 32, 33]);
        mark_retiring(&mut node.gpu_nice, None, find(client_a, 31).unwrap());

        let disarmed_at = 1_000_000u64;
        set_test_deferred_root_now_ns(disarmed_at);
        record_deferred_root_probe_cooldown(gpu, Some(disarmed_at), idx_a);
        set_test_deferred_root_now_ns(disarmed_at + 1_000);

        let refused_then_timeout = [
            (func::FREE, ST_INVALID_STATE, &[0; 16][..]),
            (func::FREE, ST_TIMEOUT, &[][..]),
        ];
        let retries_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&refused_then_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(
                    !sync_gpu(&mut node, gpu).released,
                    "refused device FREE must not report a backing release"
                );
            });
        });

        let slot = deferred_root_retry_for(gpu)
            .expect("refused device FREE that unblocks a root during cooldown must arm delayed retry");
        assert!(!slot.probe);
        assert_eq!(
            slot.not_before_ns,
            disarmed_at.saturating_add(DEFERRED_ROOT_PROBE_COOLDOWN_NS)
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before + 1
        );
        assert!(find_pending_root(gpu, client_a).is_some());

        // Once cooldown expires, the deferred worker frees the newly unblocked root.
        set_test_deferred_root_now_ns(disarmed_at + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let worker_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&worker_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_none());

        // 2. An unrelated refused device FREE during cooldown (for client_b, which has no
        //    orphaned root) must NOT arm a retry for client_a's already-unblocked root.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        assert!(record_pending_root(gpu, client_a, other_owner, false));
        let idx_a2 = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a2].orphaned = true;
        add_device_tree(gpu, owner, client_b, [41, 42, 43]);
        mark_retiring(&mut node.gpu_nice, None, find(client_b, 41).unwrap());

        set_test_deferred_root_now_ns(disarmed_at);
        record_deferred_root_probe_cooldown(gpu, Some(disarmed_at), idx_a2);
        set_test_deferred_root_now_ns(disarmed_at + 1_000);

        let retries_before_unrel =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&refused_then_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!sync_gpu(&mut node, gpu).released);
            });
        });
        assert!(
            deferred_root_retry_for(gpu).is_none(),
            "unrelated refused device FREE during cooldown must not arm root retry"
        );
        assert_eq!(
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get()),
            retries_before_unrel
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
    }

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    #[test]
    fn fast_nonstall_posts_in_hardirq_with_async_waiters_and_kcb_without_double_post() {
        use core::sync::atomic::Ordering;
        use nv_rs_core::rmapi::event::{Event, OsEvent};

        unsafe extern "C" {
            fn nv_rs_test_fast_nonstall_reset();
            fn nv_rs_test_fast_nonstall_clear_posts();
            fn nv_rs_test_fast_nonstall_posted_count(owner: u64) -> u32;
            fn nv_rs_test_fast_nonstall_total_posts() -> u32;
        }

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let _lock = crate::rmapi_node::lock_test_engine_pool();
        struct CleanupGuard(u32);
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                drop_mem_mapper(0x9999_0001, 0x9999_0003);
                clear_nonstall_actions_client(1, &[self.0]);
                test_clear_fast_nonstall_state();
                unsafe { nv_rs_test_fast_nonstall_reset() };
            }
        }
        let gpu = 7u32;
        let _cleanup = CleanupGuard(gpu);
        test_clear_fast_nonstall_state();
        unsafe { nv_rs_test_fast_nonstall_reset() };

        let mut node = Node::new();
        let gr0_slot = crate::ga10x_events::slot_of_notifier(0x0c).expect("GR0 slot");
        let ce0_slot = crate::ga10x_events::slot_of_notifier(0x17).expect("CE0 slot");
        let gr0_bit = 1u32 << gr0_slot;
        let ce0_bit = 1u32 << ce0_slot;

        // Register two CUDA OS-event files (GR0 and CE0) and one KCB on GR0.
        node.classes.events.os.insert(OsEvent {
            client: 1,
            fd: 10,
            file: 0x1001,
            serial: 1,
        });
        node.classes.events.os.insert(OsEvent {
            client: 1,
            fd: 11,
            file: 0x1002,
            serial: 2,
        });
        node.classes.events.events.insert(Event {
            client: 1,
            handle: 0x10,
            class: 0x79,
            source: 0x2080,
            notify_index: 0x0c,
            record: 1,
            callback_fn: 0,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });
        node.classes.events.events.insert(Event {
            client: 1,
            handle: 0x11,
            class: 0x79,
            source: 0x2080,
            notify_index: 0x17,
            record: 2,
            callback_fn: 0,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });
        node.classes.events.events.insert(Event {
            client: 2,
            handle: 0x12,
            class: 0x7e,
            source: 0x2080,
            notify_index: 0x0c,
            record: 0,
            callback_fn: 0xdead_beef,
            callback_arg: 0,
            nonstall: true,
            gpu_id: gpu,
        });

        // Also register an active MemMapper so `has_async_waiters(&node) == true` (live desktop).
        let mm_idx = mem_mappers()
            .iter()
            .position(|m| !m.used)
            .expect("mapper slot");
        mem_mappers()[mm_idx] = MemMapper {
            used: true,
            gpu,
            client: 0x9999_0001,
            parent: 0x9999_0002,
            object: 0x9999_0003,
            ..EMPTY_MEM_MAPPER
        };

        let mut entries = [FastNonstallEntry {
            gpu_id: 0,
            slot_mask: 0,
            owner: 0,
        }; FAST_NONSTALL_MAX];
        let mut gpus = [FastNonstallGpu {
            gpu_id: 0,
            fallback_mask: 0,
        }; FAST_NONSTALL_MAX_GPUS];

        let (entry_count, gpu_count, has_async, overflow) =
            build_fast_nonstall_table(&node, &mut entries, &mut gpus);
        assert!(has_async);
        assert!(!overflow);
        assert_eq!(entry_count, 2);
        assert_eq!(gpu_count, 1);
        assert_eq!(gpus[0].gpu_id, gpu);
        assert_eq!(gpus[0].fallback_mask, gr0_bit);

        // Exercise the real C FFI fast-post + threaded `nv_rs_gpu_events` handoff end-to-end.
        sync_fast_nonstall_table(&node);

        // 1) Desktop (`has_async == true`) + GR0 KCB overlap: hardirq posts CUDA GR0 OS-event
        //    immediately, wakes IRQ thread for async/KCB (`rem == gr0_bit`), and threaded
        //    `nv_rs_gpu_events` sees `take_unposted == 0` so it does NOT double-post `0x1001`.
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        let rem = crate::ga10x_events::fast_post_nonstall(gpu, gr0_bit);
        assert_eq!(rem, gr0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);
        let registered = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, rem) };
        assert_eq!(registered, 3);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);

        // 2) Drop MemMapper -> `has_async == false`: CE0 posts in hardirq with `rem == 0`
        //    (no IRQ thread wake); GR0 still posts OS-event in hardirq and returns `rem == gr0_bit`
        //    for the KCB alone without setting `unposted`.
        drop_mem_mapper(0x9999_0001, 0x9999_0003);
        sync_fast_nonstall_table(&node);
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);
        let rem_gr = crate::ga10x_events::fast_post_nonstall(gpu, gr0_bit);
        assert_eq!(rem_gr, gr0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1001) }, 1);
        assert_eq!(take_unposted_nonstall_os_mask(gpu, rem_gr), 0);

        // 3) Genuine overflow / invalidation -> hardirq skips posting and marks `unposted`; even
        //    if ready/non-overflow is restored before threaded IRQ runs, `nv_rs_gpu_events`
        //    still delivers `0x1002` exactly once and clears `unposted`.
        unsafe {
            nv_rs_test_fast_nonstall_clear_posts();
            nv_rs_rmapi_nonstall_fast_sync(
                core::ptr::null(),
                0,
                core::ptr::null(),
                0,
                false,
                true,
            );
        }
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), ce0_bit);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 0);
        invalidate_fast_nonstall_table();
        sync_fast_nonstall_table(&node);
        let _ = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, ce0_bit) };
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 1);
        let _ = unsafe { nv_rs_gpu_events((&raw mut node).cast(), gpu, ce0_bit) };
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);

        // 4) `0x2080_0301` disable (`action=0`) -> re-enable (`action=2`) bumps `NONSTALL_ACTION_GEN`
        //    and removes/restores the CE0 OS-event entry in the hardirq fast-post snapshot.
        let gen0 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        set_nonstall_action(1, gpu, 0x2080, 0x17, 0);
        let gen1 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        assert_ne!(gen1, gen0);
        sync_fast_nonstall_table(&node);
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_total_posts() }, 0);

        set_nonstall_action(1, gpu, 0x2080, 0x17, 2);
        let gen2 = NONSTALL_ACTION_GEN.load(Ordering::Relaxed);
        assert_ne!(gen2, gen1);
        sync_fast_nonstall_table(&node);
        unsafe { nv_rs_test_fast_nonstall_clear_posts() };
        assert_eq!(crate::ga10x_events::fast_post_nonstall(gpu, ce0_bit), 0);
        assert_eq!(unsafe { nv_rs_test_fast_nonstall_posted_count(0x1002) }, 1);
    }

    #[test]
    fn retired_channel_stop_reports_unconfirmed_through_native_fallback() {
        use nv_rs_core::uvm::channel_stop::ChannelStop;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client) = (7, 105, 0xc1d4_0001);
        let (dev_h, chan_h) = (0x8000_0001, 0xc56f_0001);
        let mut node = Node::new();

        clear_client_mirrors(client);
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: client,
            object: dev_h,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner,
            client,
            parent: dev_h,
            object: chan_h,
            class: 0xc56f,
            ..EMPTY
        }));

        let dev = find(client, dev_h).expect("live device mirror");
        let retired_chan_id = find(client, chan_h).expect("live channel mirror").instance_id;
        assert_ne!(retired_chan_id, 0);
        mark_retiring(&mut node.gpu_nice, None, dev);

        // Live lookups remain hidden for retired mirrors.
        assert!(find(client, dev_h).is_none());
        assert!(find(client, chan_h).is_none());

        // Stopping the retired channel reports `Unconfirmed` both directly and through the
        // `rmapi_node::stop_channel_context` native fallback path.
        assert_eq!(
            ga10x_stop_channel(client, chan_h, Some(gpu), retired_chan_id, true),
            Some(ChannelStop::Unconfirmed)
        );
        assert_eq!(
            unsafe {
                crate::rmapi_node::stop_channel_context(
                    client,
                    chan_h,
                    Some(gpu),
                    retired_chan_id,
                    true,
                )
            },
            ChannelStop::Unconfirmed
        );
        // A retired non-channel mirror does not trigger an unconfirmed channel stop.
        assert_eq!(ga10x_stop_channel(client, dev_h, Some(gpu), 0, true), None);

        clear_client_mirrors(client);
    }

    #[test]
    fn retired_channel_on_gpu_a_does_not_override_confirmed_stop_on_gpu_b_or_reused_instance() {
        use nv_rs_core::uvm::channel_stop::ChannelStop;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b) = (7, 8);
        let (owner_a, owner_b, client) = (105, 106, 0xc1d4_0002);
        let (dev_a_h, dev_b_h, chan_h) = (0x8000_0001, 0x8000_0002, 0xc56f_0002);
        let mut node = Node::new();

        clear_client_mirrors(client);
        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_a,
            client,
            parent: client,
            object: dev_a_h,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_a,
            client,
            parent: dev_a_h,
            object: chan_h,
            class: 0xc56f,
            ..EMPTY
        }));
        let chan_a_id = find(client, chan_h).expect("channel A mirror").instance_id;
        assert_ne!(chan_a_id, 0);
        let dev_a = find(client, dev_a_h).expect("device A mirror");
        mark_retiring(&mut node.gpu_nice, None, dev_a);

        // Reuse the same `(client, chan_h)` handle on GPU B.
        assert!(add(Mirror {
            gpu: gpu_b,
            owner: owner_b,
            client,
            parent: client,
            object: dev_b_h,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu: gpu_b,
            owner: owner_b,
            client,
            parent: dev_b_h,
            object: chan_h,
            class: 0xc56f,
            ..EMPTY
        }));
        let chan_b_id = find(client, chan_h).expect("channel B mirror").instance_id;
        assert_ne!(chan_b_id, 0);
        assert_ne!(chan_a_id, chan_b_id);

        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    // Stopping B's live channel on GPU B reports `Stopped` even though GPU A has
                    // a retired channel mirror with identical `(client, chan_h)` handles.
                    assert_eq!(
                        ga10x_stop_channel(client, chan_h, Some(gpu_b), chan_b_id, true),
                        Some(ChannelStop::Stopped)
                    );
                    // Even with `instance_id == 0`, GPU scoping keeps GPU B's stop confirmed.
                    assert_eq!(
                        ga10x_stop_channel(client, chan_h, Some(gpu_b), 0, true),
                        Some(ChannelStop::Stopped)
                    );
                    // Stopping A's retired channel stays `Unconfirmed` and does not target B.
                    assert_eq!(
                        ga10x_stop_channel(client, chan_h, Some(gpu_a), chan_a_id, true),
                        Some(ChannelStop::Unconfirmed)
                    );
                    assert_eq!(
                        ga10x_stop_channel(client, chan_h, Some(gpu_a), 0, true),
                        Some(ChannelStop::Unconfirmed)
                    );
                });
            });
        });

        // Also test same-GPU handle reuse: replace live channel with a new instance on GPU A.
        clear_client_mirrors(client);
        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_a,
            client,
            parent: client,
            object: dev_a_h,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_a,
            client,
            parent: dev_a_h,
            object: chan_h,
            class: 0xc56f,
            ..EMPTY
        }));
        let first_id = find(client, chan_h).expect("first channel").instance_id;
        let dev_a = find(client, dev_a_h).expect("device A");
        mark_retiring(&mut node.gpu_nice, None, dev_a);

        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_b,
            client,
            parent: client,
            object: dev_b_h,
            class: 0x0080,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu: gpu_a,
            owner: owner_b,
            client,
            parent: dev_b_h,
            object: chan_h,
            class: 0xc56f,
            ..EMPTY
        }));
        let second_id = find(client, chan_h).expect("second channel").instance_id;
        assert_ne!(first_id, second_id);

        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_a| {
            ga10x::with_test_control_gpu(gpu_a, gsp_a, || {
                // Live instance on the same GPU gets its confirmed `Stopped` result.
                assert_eq!(
                    ga10x_stop_channel(client, chan_h, Some(gpu_a), second_id, true),
                    Some(ChannelStop::Stopped)
                );
                // Retired instance on the same GPU stays `Unconfirmed`.
                assert_eq!(
                    ga10x_stop_channel(client, chan_h, Some(gpu_a), first_id, true),
                    Some(ChannelStop::Unconfirmed)
                );
            });
        });

        clear_client_mirrors(client);
    }

    #[test]
    fn close_stops_saved_root_free_after_single_unconfirmed_non_timeout_reply() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 106);
        let pending_client = 0xc1d4_0010;
        let overflow_client = 0xc1d4_0011;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(pending_client);
        clear_client_mirrors(overflow_client);

        assert!(record_pending_root(gpu, pending_client, owner, false));
        assert!(add(Mirror {
            gpu,
            owner,
            client: overflow_client,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: false,
            root_deferred_retries: 0,
            ..EMPTY
        }));

        // Provide exactly two short status-zero replies (non-timeout EIO) — one for the pending
        // root and one for the overflow root. `with_test_rpc_replies` asserts exact consumption,
        // so any retry under `nv_rs_rmapi_lock` in either close loop would fail immediately.
        let replies = [
            (func::FREE, 0u32, &[][..]),
            (func::FREE, 0u32, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner);
            });
        });

        // Both saved roots must remain orphaned after one unconfirmed non-timeout attempt each.
        let p_idx = find_pending_root(gpu, pending_client).expect("pending root kept orphaned");
        assert!(pending_roots()[p_idx].orphaned);
        let o_idx = find_retired_root(gpu, overflow_client).expect("overflow root kept orphaned");
        assert!(mirrors()[o_idx].root_orphaned);

        // The deferred worker later frees both orphaned roots in two single-RPC passes.
        let ok_replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, pending_client).is_none());
        assert!(find_retired_root(gpu, overflow_client).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(pending_client);
        clear_client_mirrors(overflow_client);
    }

    #[test]
    fn delayed_continuation_preserves_cooldown_across_multiple_successful_passes() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 107);
        let (client_a, client_b, client_c) = (0xc1d4_0020, 0xc1d4_0021, 0xc1d4_0022);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        set_test_deferred_root_now_ns(0);

        // Root A reached its retry cap; roots B and C became eligible during cooldown.
        assert!(record_pending_root(gpu, client_a, owner, false));
        assert!(record_pending_root(gpu, client_b, owner, false));
        assert!(record_pending_root(gpu, client_c, owner, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();
        let idx_c = find_pending_root(gpu, client_c).unwrap();
        pending_roots()[idx_a].orphaned = true;
        pending_roots()[idx_a].deferred_retries = DEFERRED_ROOT_RETRY_MAX;
        pending_roots()[idx_b].orphaned = true;
        pending_roots()[idx_c].orphaned = true;

        let t0 = 10_000_000_000u64;
        let deadline = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        record_deferred_root_probe_cooldown(gpu, Some(t0), 0);
        assert!(arm_deferred_root_retry_after(gpu, deadline));

        // Advance past the cooldown deadline so the delayed continuation runs two successful
        // passes (freeing B, then C) while A remains capped.
        let t1 = deadline + 1_000_000_000;
        set_test_deferred_root_now_ns(t1);
        let replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                // Pass 1 frees B and keeps the slot armed for C.
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_b).is_none());
                assert!(find_pending_root(gpu, client_c).is_some());
                let mid = deferred_root_retry_for(gpu).expect("slot still armed for C");
                assert_eq!(mid.not_before_ns, 0);
                assert!(mid.delayed_continuation);

                // Pass 2 frees C, sees only capped A remaining, disarms, and preserves `t0`.
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                assert!(find_pending_root(gpu, client_c).is_none());
                assert!(find_pending_root(gpu, client_a).is_some());
            });
        });

        assert!(deferred_root_retry_for(gpu).is_none());
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown preserved");
        assert_eq!(cd.disarmed_at_ns, Some(t0));

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn pending_only_probe_preserves_normal_sweep_overflow_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 112);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        set_test_deferred_root_now_ns(0);

        // Fill all 64 pending-root slots with orphaned roots so the pending-root quota is full.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1d7_0000 + i as u32;
            clear_client_mirrors(client);
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Seed 9 orphaned overflow roots: 8 will time out in the normal window and the 9th is responsive.
        let mut overflow_clients = [0u32; 9];
        let mut overflow_cursors = [0usize; 9];
        for i in 0..9 {
            let client = 0xc1d7_1000 + i as u32;
            clear_client_mirrors(client);
            assert!(add(Mirror {
                gpu,
                owner,
                client,
                object: client,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
            let tbl_idx = (0..mirror_hi())
                .find(|&idx| {
                    let m = table()[idx];
                    m.used && m.client == client && m.class == CLASS_ROOT
                })
                .unwrap();
            overflow_clients[i] = client;
            overflow_cursors[i] = PENDING_ROOTS_CAP + tbl_idx;
        }

        // 1. A normal sweep starting at the first overflow root hits 8 consecutive timeouts and
        //    disarms with its saved normal cursor pointing at the 9th overflow root.
        let t0 = 10_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(arm_deferred_root_retry(gpu));
        set_deferred_root_cursor(gpu, overflow_cursors[0]);
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for step in 0..DEFERRED_ROOT_RETRY_MAX {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let still_armed = retry_orphaned_roots_locked(Some(&mut node.gpu_nice));
                    assert_eq!(still_armed, step + 1 < DEFERRED_ROOT_RETRY_MAX);
                });
            });
        }
        assert!(deferred_root_retry_for(gpu).is_none());
        let cd_after_normal =
            deferred_root_probe_cooldown_for(gpu).expect("cooldown saved after 8 timeouts");
        assert_eq!(cd_after_normal.cursor, Some(overflow_cursors[8]));
        assert_eq!(cd_after_normal.probe_cursor, None);

        // 2. After cooldown expires, run two pending-only quota probes. Each probe must advance
        //    through pending slots using `probe_cursor` without overwriting `cd.cursor`.
        let idx_0 = find_pending_root(gpu, 0xc1d7_0000).unwrap();
        let idx_1 = find_pending_root(gpu, 0xc1d7_0001).unwrap();
        let idx_2 = find_pending_root(gpu, 0xc1d7_0002).unwrap();
        let t1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t1);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("probe 1 armed").cursor,
            idx_0
        );
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let cd_after_probe1 =
            deferred_root_probe_cooldown_for(gpu).expect("cooldown preserved after probe 1");
        assert_eq!(cd_after_probe1.cursor, Some(overflow_cursors[8]));
        assert_eq!(cd_after_probe1.probe_cursor, Some(idx_1));

        let t2 = t1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t2);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("probe 2 armed").cursor,
            idx_1
        );
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let cd_after_probe2 =
            deferred_root_probe_cooldown_for(gpu).expect("cooldown preserved after probe 2");
        assert_eq!(cd_after_probe2.cursor, Some(overflow_cursors[8]));
        assert_eq!(cd_after_probe2.probe_cursor, Some(idx_2));

        // 3. The next normal window resumes at the saved overflow cursor and frees the 9th
        //    responsive overflow root on its first pass instead of repeating the 8 timeouts.
        assert!(arm_deferred_root_retry(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("normal armed").cursor,
            overflow_cursors[8]
        );
        let ok_reply = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(
            find_retired_root(gpu, overflow_clients[8]).is_none(),
            "normal window must resume at the 9th overflow root and free it immediately"
        );
        assert!(
            find_retired_root(gpu, overflow_clients[0]).is_some(),
            "normal window must not restart at the earlier timed-out overflow roots"
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            clear_client_mirrors(0xc1d7_0000 + i as u32);
        }
        for client in overflow_clients {
            clear_client_mirrors(client);
        }
    }

    #[test]
    fn sync_gpu_root_timeout_skips_rusd_reconcile_for_timed_out_gpu_only() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_stalled, gpu_healthy, owner) = (6, 7, 113);
        let orphan_client = 0xc1d8_0001;
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_stalled);
        clear_pending_roots_gpu(gpu_healthy);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_sync_gpu_device_cursor(gpu_healthy);
        clear_client_mirrors(orphan_client);

        // Seed dirty RUSD buffers on both GPUs (as left behind by an earlier unconfirmed poll).
        assert_eq!(node.classes.rusd.add_buffer(gpu_stalled, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_buffer(gpu_healthy, 0x2000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu_stalled, 0x11, 0x101),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes.rusd.add_object(gpu_healthy, 0x22, 0x202),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x22, 0x202, 0x8, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(node.classes.rusd.needs_reconcile());

        // Seed an orphaned pending root on `gpu_stalled` so `sync_gpu` attempts its FREE.
        assert!(record_pending_root(gpu_stalled, orphan_client, owner, false));
        let idx = find_pending_root(gpu_stalled, orphan_client).unwrap();
        pending_roots()[idx].orphaned = true;

        // `gpu_stalled` only receives the single orphaned-root FREE timeout (no SET_DATA_POLL RPC
        // may be sent to it in this close); `gpu_healthy` receives its SET_DATA_POLL reconcile RPC.
        let stalled_replies = [(func::FREE, ST_TIMEOUT, &[][..])];
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let healthy_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];

        crate::ga10x_gsp::with_test_rpc_replies(&stalled_replies, |gsp_stalled| {
            crate::ga10x_gsp::with_test_rpc_replies(&healthy_replies, |gsp_healthy| {
                ga10x::with_two_test_control_gpus(
                    gpu_stalled,
                    gsp_stalled,
                    gpu_healthy,
                    gsp_healthy,
                    || {
                        ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                        ga10x::get(gpu_healthy).unwrap().rusd_linked = true;

                        let sync = sync_gpu(&mut node, gpu_stalled);
                        assert!(!sync.released);
                        assert!(sync.timed_out);

                        let skip = [gpu_stalled];
                        let skip_gpus: &[u32] = if sync.timed_out { &skip } else { &[] };
                        rusd_reconcile_except(&mut node, skip_gpus);
                    },
                );
            });
        });

        // `gpu_stalled`'s buffer stayed dirty for a later close while `gpu_healthy` reconciled.
        // Calling `rusd_reconcile_except` again skipping `gpu_stalled` with an empty reply queue on
        // `gpu_healthy` proves `gpu_healthy` is no longer dirty.
        assert!(node.classes.rusd.needs_reconcile());
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_healthy| {
            ga10x::with_test_control_gpu(gpu_healthy, gsp_healthy, || {
                ga10x::get(gpu_healthy).unwrap().rusd_linked = true;
                rusd_reconcile_except(&mut node, &[gpu_stalled]);
            });
        });
        assert!(node.classes.rusd.needs_reconcile());

        // A later close (without timeout on `gpu_stalled`) retries and reconciles `gpu_stalled`.
        let retry_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&retry_replies, |gsp_stalled| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp_stalled, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                rusd_reconcile_except(&mut node, &[]);
            });
        });
        assert!(!node.classes.rusd.needs_reconcile());

        clear_pending_roots_gpu(gpu_stalled);
        clear_pending_roots_gpu(gpu_healthy);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_sync_gpu_device_cursor(gpu_healthy);
        clear_client_mirrors(orphan_client);
    }

    #[test]
    fn started_delayed_continuation_preserves_retry_budget_on_close_and_sync_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_a, owner_b, owner_c) = (120, 121, 122);
        let (client_a, client_b, client_c) = (0xc1d4_1001, 0xc1d4_1002, 0xc1d4_1003);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);

        assert!(record_pending_root(gpu, client_a, owner_a, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        // Arm a delayed continuation starting at `deadline`.
        let deadline = 10_000_000_000u64;
        set_test_deferred_root_now_ns(deadline);
        assert!(arm_deferred_root_retry_after(gpu, deadline));

        // Run 7 consecutive timeouts so `not_before_ns` is cleared, `delayed_continuation` stays
        // true for cooldown bookkeeping, and only 1 attempt remains before cutoff.
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for _ in 0..7 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }
        let mid = deferred_root_retry_for(gpu).expect("window still armed after 7 timeouts");
        assert_eq!(mid.not_before_ns, 0);
        assert!(mid.delayed_continuation);
        assert_eq!(mid.consecutive_timeouts, 7);
        assert_eq!(mid.remaining, 1);

        // A subsequent file close with a newly orphaned root must NOT reset the running window's
        // retry budget or consecutive timeout streak.
        assert!(record_pending_root(gpu, client_b, owner_b, false));
        let short_reply = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&short_reply, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });
        let after_close = deferred_root_retry_for(gpu).expect("window preserved after close");
        assert_eq!(after_close.consecutive_timeouts, 7);
        assert_eq!(after_close.remaining, 1);
        assert!(after_close.delayed_continuation);

        // Likewise, `sync_gpu` confirming another root's FREE must preserve the running delayed
        // window when it still has remaining budget and an eligible survivor.
        assert!(record_pending_root(gpu, client_c, owner_c, false));
        let idx_c = find_pending_root(gpu, client_c).unwrap();
        pending_roots()[idx_c].orphaned = true;
        set_deferred_root_cursor(gpu, idx_c);
        let sync_replies = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&sync_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(outcome.released);
                assert!(!outcome.timed_out);
            });
        });
        assert!(find_pending_root(gpu, client_c).is_none());
        let after_sync = deferred_root_retry_for(gpu).expect("window preserved after sync_gpu");
        assert_eq!(after_sync.consecutive_timeouts, 7);
        assert_eq!(after_sync.remaining, 1);
        assert!(after_sync.delayed_continuation);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);
    }

    #[test]
    fn close_orphaned_saved_roots_get_post_cooldown_followup_after_cutoff() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_a, owner_b) = (130, 131);
        let client_a = 0xc1d4_2001;
        let client_b_pending = 0xc1d4_2002;
        let client_b_overflow = 0xc1d4_2003;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b_pending);
        clear_client_mirrors(client_b_overflow);

        // Seed older orphan A and advance an ordinary window to 7 consecutive timeouts
        // (1 timeout short of the 8-timeout cutoff).
        assert!(record_pending_root(gpu, client_a, owner_a, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        let t0 = 1_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for _ in 0..7 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }
        let pre = deferred_root_retry_for(gpu).expect("window armed at 7 timeouts");
        assert_eq!(pre.consecutive_timeouts, 7);
        assert_eq!(pre.remaining, 1);

        // Owner B has both a saved pending root and a saved overflow root. Each gets a single
        // short zero-status reply in `close` (`EIO`), so `close` orphans both without retrying
        // under the close lock and without resetting the active 7-timeout window.
        assert!(record_pending_root(gpu, client_b_pending, owner_b, false));
        assert!(add(Mirror {
            gpu,
            owner: owner_b,
            client: client_b_overflow,
            parent: 0,
            object: client_b_overflow,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            ..EMPTY
        }));
        let close_replies = [
            (func::FREE, 0u32, &[][..]),
            (func::FREE, 0u32, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&close_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });

        let after_close = deferred_root_retry_for(gpu).expect("window preserved after close");
        assert_eq!(after_close.consecutive_timeouts, 7);
        assert_eq!(after_close.remaining, 1);
        assert!(after_close.follow_up_after_cutoff);

        // Point the cursor at A so the 8th worker pass hits A first and triggers the timeout
        // cutoff before reaching either of B's newly orphaned roots.
        set_deferred_root_cursor(gpu, idx_a);
        let cutoff_time = t0 + 1_000_000;
        set_test_deferred_root_now_ns(cutoff_time);
        let eighth_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&eighth_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // The active window hit its cutoff, entered cooldown, and carried a bounded untried-only
        // post-cooldown follow-up for B's newly orphaned roots.
        assert!(deferred_root_cooldown_active(gpu));
        let followup = deferred_root_retry_for(gpu).expect("post-cooldown follow-up armed");
        assert_eq!(followup.remaining, 0);
        assert!(followup.delayed_continuation);
        assert_eq!(
            followup.not_before_ns,
            cutoff_time + DEFERRED_ROOT_PROBE_COOLDOWN_NS
        );

        // Before cooldown expires, the worker stays quiescent (zero RPCs).
        set_test_deferred_root_now_ns(cutoff_time + DEFERRED_ROOT_PROBE_COOLDOWN_NS - 1);
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Once cooldown expires, the untried-only follow-up skips already-tried orphan A and
        // frees both B's pending root and B's overflow root, then disarms.
        set_test_deferred_root_now_ns(cutoff_time + DEFERRED_ROOT_PROBE_COOLDOWN_NS);
        let followup_replies = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&followup_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, client_b_pending).is_none());
        assert!(find_retired_root(gpu, client_b_overflow).is_none());
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(deferred_root_retry_for(gpu).is_none());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b_pending);
        clear_client_mirrors(client_b_overflow);
    }

    #[test]
    fn owner_close_pending_root_timeout_skips_rusd_reconcile_for_timed_out_gpu_only() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_stalled, gpu_healthy, owner) = (6, 7, 131);
        let pending_client = 0xc1d9_0001;
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_stalled);
        clear_pending_roots_gpu(gpu_healthy);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_sync_gpu_device_cursor(gpu_healthy);
        clear_client_mirrors(pending_client);

        // Seed dirty RUSD buffers on both GPUs (as left behind by an earlier unconfirmed poll).
        assert_eq!(node.classes.rusd.add_buffer(gpu_stalled, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_buffer(gpu_healthy, 0x2000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu_stalled, 0x11, 0x101),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes.rusd.add_object(gpu_healthy, 0x22, 0x202),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x22, 0x202, 0x8, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(node.classes.rusd.needs_reconcile());

        // `owner` owns an eligible pending root on `gpu_stalled`.
        assert!(record_pending_root(gpu_stalled, pending_client, owner, false));

        // `gpu_stalled` only receives the single pending-root FREE timeout (no SET_DATA_POLL RPC
        // may be sent to it in this close); `gpu_healthy` receives its SET_DATA_POLL reconcile RPC.
        let stalled_replies = [(func::FREE, ST_TIMEOUT, &[][..])];
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let healthy_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];

        crate::ga10x_gsp::with_test_rpc_replies(&stalled_replies, |gsp_stalled| {
            crate::ga10x_gsp::with_test_rpc_replies(&healthy_replies, |gsp_healthy| {
                ga10x::with_two_test_control_gpus(
                    gpu_stalled,
                    gsp_stalled,
                    gpu_healthy,
                    gsp_healthy,
                    || {
                        ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                        ga10x::get(gpu_healthy).unwrap().rusd_linked = true;

                        let timed_out = close(&mut node.gpu_nice, owner);
                        assert_eq!(timed_out.as_slice(), &[gpu_stalled]);
                        rusd_reconcile_except(&mut node, timed_out.as_slice());
                    },
                );
            });
        });

        // `gpu_stalled` stayed dirty while `gpu_healthy` was reconciled cleanly.
        assert!(node.classes.rusd.needs_reconcile());
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_healthy| {
            ga10x::with_test_control_gpu(gpu_healthy, gsp_healthy, || {
                ga10x::get(gpu_healthy).unwrap().rusd_linked = true;
                rusd_reconcile_except(&mut node, &[gpu_stalled]);
            });
        });
        assert!(node.classes.rusd.needs_reconcile());

        // A later close without a timeout on `gpu_stalled` reconciles `gpu_stalled`.
        let retry_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&retry_replies, |gsp_stalled| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp_stalled, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                rusd_reconcile_except(&mut node, &[]);
            });
        });
        assert!(!node.classes.rusd.needs_reconcile());

        clear_pending_roots_gpu(gpu_stalled);
        clear_pending_roots_gpu(gpu_healthy);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_sync_gpu_device_cursor(gpu_healthy);
        clear_client_mirrors(pending_client);
    }

    #[test]
    fn first_quota_probe_resumes_from_saved_pending_root_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 132);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        set_test_deferred_root_now_ns(0);

        // Fill all 64 pending-root slots with orphaned roots.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1da_0000 + i as u32;
            clear_client_mirrors(client);
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        let client_8 = 0xc1da_0008;
        let idx_8 = find_pending_root(gpu, client_8).unwrap();

        // 1. A normal sweep times out on slots 0..7 and disarms with `cd.cursor == Some(idx_8)`
        //    and `cd.probe_cursor == None`.
        let t0 = 20_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for step in 0..DEFERRED_ROOT_RETRY_MAX {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let still_armed = retry_orphaned_roots_locked(Some(&mut node.gpu_nice));
                    assert_eq!(still_armed, step + 1 < DEFERRED_ROOT_RETRY_MAX);
                });
            });
        }
        let cd = deferred_root_probe_cooldown_for(gpu).expect("cooldown saved after normal sweep");
        assert_eq!(cd.cursor, Some(idx_8));
        assert_eq!(cd.probe_cursor, None);

        // 2. After cooldown expires, the first quota probe must start at `idx_8` (not 0) and
        //    reclaim `client_8` on its single FREE.
        let t1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t1);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("first probe armed").cursor,
            idx_8
        );
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_8).is_none());

        // 3. Once a probe has explicitly saved `probe_cursor == Some(0)`, the next probe uses `0`
        //    independently of `cd.cursor`.
        record_deferred_root_cooldown(gpu, None, Some(0), true);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu)
                .expect("subsequent probe uses saved slot 0")
                .cursor,
            0
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn sync_gpu_device_timeout_preserves_queued_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 133);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        set_test_deferred_root_now_ns(0);

        // Fill all 64 pending-root slots with orphaned roots (A at slot 0, B at slot 1, ...).
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1db_0000 + i as u32;
            clear_client_mirrors(client);
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        let client_a = 0xc1db_0000;
        let client_b = 0xc1db_0001;
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        let idx_b = find_pending_root(gpu, client_b).unwrap();

        // Normal cursor is saved at A (0), while probe 1 timed out on A and saved probe_cursor = B (1).
        let t0 = 30_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(idx_a), false);
        record_deferred_root_cooldown(gpu, Some(t0), Some(idx_b), true);

        // After cooldown, queue probe 2 at B.
        let t1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t1);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("probe queued at B").cursor,
            idx_b
        );

        // Seed an unrelated retired device whose FREE times out during `sync_gpu`, causing
        // `sync_gpu` to skip the root sweep.
        let dev_client = 0xc1db_f001;
        clear_client_mirrors(dev_client);
        assert!(add(Mirror {
            gpu,
            owner,
            client: dev_client,
            object: 0x0080_0001,
            parent: dev_client,
            class: 0x80,
            retired: Some(RetiredTree::next(gpu)),
            ..EMPTY
        }));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let sync = sync_gpu(&mut node, gpu);
                assert!(!sync.released);
                assert!(sync.timed_out);
            });
        });

        // The queued probe must still point at B (not rewound to A) and free B on its single pass.
        let slot_after_sync = deferred_root_retry_for(gpu).expect("probe still armed");
        assert!(slot_after_sync.probe);
        assert_eq!(slot_after_sync.cursor, idx_b);
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(find_pending_root(gpu, client_b).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(dev_client);
    }

    #[test]
    fn first_probe_disarm_preserves_last_close_progress_and_promotion_uses_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner) = (7, 134);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        set_test_deferred_root_now_ns(0);

        // Part A: Pending quota is full and NO cooldown record exists yet.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let client = 0xc1dc_0000 + i as u32;
            clear_client_mirrors(client);
            assert!(record_pending_root(gpu, client, owner, false));
            let idx = find_pending_root(gpu, client).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        let idx_1 = find_pending_root(gpu, 0xc1dc_0001).unwrap();
        let idx_2 = find_pending_root(gpu, 0xc1dc_0002).unwrap();

        let t0 = 40_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(deferred_root_probe_cooldown_for(gpu).is_none());
        assert!(arm_deferred_root_retry_probe(gpu));

        // Last device close attempts slot 0 and times out, advancing to slot 1 while keeping the
        // queued probe (no freed device, unblocked root, or overflow root).
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let sync = sync_gpu(&mut node, gpu);
                assert!(!sync.released);
                assert!(sync.timed_out);
            });
        });
        assert_eq!(
            deferred_root_retry_for(gpu).expect("probe kept").cursor,
            idx_1
        );

        // The probe then times out on slot 1 and disarms. Its cooldown record must preserve the
        // last-close normal cursor at slot 1 (not reset it to 0).
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        let cd_part_a = deferred_root_probe_cooldown_for(gpu).expect("cooldown saved");
        assert_eq!(cd_part_a.cursor, Some(idx_1));
        assert_eq!(cd_part_a.probe_cursor, Some(idx_2));
        assert_eq!(deferred_root_cursor(gpu), idx_1);

        // Part B: Only quota probes have run (no normal sweep cursor saved). After 8 probes time
        // out on slots 0..7, the 9th probe is queued at slot 8. Promoting it must keep slot 8.
        clear_all_deferred_root_retries();
        let mut t = t0 + 10 * DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        for _ in 0..DEFERRED_ROOT_RETRY_MAX {
            set_test_deferred_root_now_ns(t);
            assert!(arm_deferred_root_retry_probe(gpu));
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(!retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
                });
            });
            t += DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        }
        let client_8 = 0xc1dc_0008;
        let idx_8 = find_pending_root(gpu, client_8).unwrap();
        let cd_part_b = deferred_root_probe_cooldown_for(gpu).expect("probe-only cooldown");
        assert_eq!(cd_part_b.cursor, None);
        assert_eq!(cd_part_b.probe_cursor, Some(idx_8));

        set_test_deferred_root_now_ns(t);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(
            deferred_root_retry_for(gpu).expect("9th probe queued at slot 8").cursor,
            idx_8
        );

        // Another owner's close promotes the queued probe; with no saved normal cursor it must
        // keep slot 8 and free `client_8` on its first pass.
        assert!(arm_deferred_root_retry(gpu));
        let promoted = deferred_root_retry_for(gpu).expect("promoted normal window");
        assert!(!promoted.probe);
        assert_eq!(promoted.cursor, idx_8);
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(Some(&mut node.gpu_nice)));
            });
        });
        assert!(find_pending_root(gpu, client_8).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn close_during_cutoff_followup_cooldown_keeps_deadline_and_counts() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_a, owner_b, owner_c) = (140, 141, 142);
        let client_a = 0xc1d5_1001;
        let client_b = 0xc1d5_1002;
        let client_c = 0xc1d5_1003;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);

        // Advance active window on orphan A to 7 timeouts.
        assert!(record_pending_root(gpu, client_a, owner_a, false));
        let idx_a = find_pending_root(gpu, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;

        let t0 = 10_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for _ in 0..7 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }

        // Owner B closes before the 8th timeout so cutoff carries an untried-only follow-up.
        assert!(record_pending_root(gpu, client_b, owner_b, false));
        let short_fail = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&short_fail, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_b);
            });
        });

        set_deferred_root_cursor(gpu, idx_a);
        let cutoff_time = t0 + 1_000_000;
        let deadline = cutoff_time + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(cutoff_time);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let a_retries_at_cutoff = pending_roots()[idx_a].deferred_retries;
        assert_eq!(a_retries_at_cutoff, DEFERRED_ROOT_RETRY_MAX);

        // Owner C closes mid-cooldown with an unconfirmed root FREE: the waiting cutoff follow-up
        // must keep its five-second deadline and must not reset A's attempt count.
        set_test_deferred_root_now_ns(cutoff_time + 1_000_000);
        assert!(record_pending_root(gpu, client_c, owner_c, false));
        crate::ga10x_gsp::with_test_rpc_replies(&short_fail, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_c);
            });
        });

        let after_c = deferred_root_retry_for(gpu).expect("cutoff follow-up still waiting");
        assert!(after_c.cutoff_followup);
        assert_eq!(after_c.not_before_ns, deadline);
        assert_eq!(after_c.remaining, 0);
        assert_eq!(pending_roots()[idx_a].deferred_retries, a_retries_at_cutoff);

        // Still before deadline: worker must stay quiescent (0 RPCs).
        set_test_deferred_root_now_ns(deadline - 1);
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // At deadline: untried-only follow-up frees both B and C, skipping already-tried A.
        set_test_deferred_root_now_ns(deadline);
        let two_ok = [
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&two_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, client_b).is_none());
        assert!(find_pending_root(gpu, client_c).is_none());
        assert!(find_pending_root(gpu, client_a).is_some());
        assert!(deferred_root_retry_for(gpu).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_a);
        clear_client_mirrors(client_b);
        clear_client_mirrors(client_c);
    }

    #[test]
    fn full_pending_table_prioritizes_pending_probe_over_overflow_cutoff_followup() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (150, 151);
        let base_client = 0xc1d6_0000u32;
        let overflow_client = 0xc1d6_9001u32;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);

        // Fill all 64 pending-root slots on `gpu`: first 8 are orphaned, remaining 56 are live.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < DEFERRED_ROOT_RETRY_MAX as usize {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        let t0 = 20_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        assert!(arm_deferred_root_retry(gpu));
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        for _ in 0..7 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }

        // Before the 8th timeout, an overflow root is orphaned on close and requests a follow-up.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: overflow_client,
            parent: 0,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            ..EMPTY
        }));
        let short_fail = [(func::FREE, 0u32, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&short_fail, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                close(&mut node.gpu_nice, owner_ovf);
            });
        });

        // 8th timeout hits cutoff and carries the overflow follow-up onto the 5s cooldown.
        let cutoff_time = t0 + 1_000_000;
        let deadline = cutoff_time + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(cutoff_time);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.cutoff_followup));

        // Before cooldown expiry, quota probe is still blocked.
        set_test_deferred_root_now_ns(deadline - 1);
        assert!(!arm_deferred_root_retry_probe(gpu));

        // At cooldown expiry, quota recovery prioritizes a pending-only probe without resetting
        // the tried pending roots' retry counts or losing the overflow follow-up.
        set_test_deferred_root_now_ns(deadline);
        assert!(arm_deferred_root_retry_probe(gpu));
        let armed_probe = deferred_root_retry_for(gpu).expect("probe armed");
        assert!(armed_probe.probe);
        assert!(armed_probe.follow_up_after_cutoff);
        let idx_0 = find_pending_root(gpu, base_client).unwrap();
        assert_eq!(pending_roots()[idx_0].deferred_retries, 1);

        // Pass 1 (single FREE): pending root 0 is freed, restoring pending-table capacity, while
        // the overflow follow-up is preserved for the next pass (one FREE per pass).
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, base_client).is_none());
        assert!(has_fresh_pending_root_slot(gpu));
        assert!(find_retired_root(gpu, overflow_client).is_some());
        let restored = deferred_root_retry_for(gpu).expect("overflow follow-up preserved");
        assert!(restored.cutoff_followup);
        assert_eq!(restored.not_before_ns, 0);

        // Pass 2: with pending table capacity restored, the preserved overflow follow-up frees
        // the overflow root and disarms without retrying already-tried pending roots 1..7.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_retired_root(gpu, overflow_client).is_none());
        assert!(deferred_root_retry_for(gpu).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);
    }

    #[test]
    fn quota_relief_probe_cancel_does_not_create_probe_cursor_history() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner = 160;
        let base_client = 0xc1d7_0000u32;
        let freed = [0u8; 24];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        // Fill all 64 pending-root slots (orphaned) and record normal cursor 1 with no probe history.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner, false));
            let idx = find_pending_root(gpu, c).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        assert!(!has_fresh_pending_root_slot(gpu));
        record_deferred_root_cooldown(gpu, None, Some(1), false);
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            None
        );

        // Arm a quota probe: it inherits normal cursor 1.
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 1);

        // Quota opens before the worker runs: probe cancels with 0 RPCs and must NOT create
        // `probe_cursor = Some(1)`.
        let last_idx = find_pending_root(gpu, base_client + (MAX_PENDING_ROOTS_PER_GPU as u32 - 1))
            .unwrap();
        clear_pending_root(last_idx);
        assert!(has_fresh_pending_root_slot(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            None
        );

        // Normal window advances cursor to 9; quota fills again. The next probe must inherit
        // the latest normal cursor (9), not the canceled probe's old cursor (1).
        assert!(record_pending_root(
            gpu,
            base_client + (MAX_PENDING_ROOTS_PER_GPU as u32 - 1),
            owner,
            false
        ));
        let re_idx =
            find_pending_root(gpu, base_client + (MAX_PENDING_ROOTS_PER_GPU as u32 - 1)).unwrap();
        pending_roots()[re_idx].orphaned = true;
        record_deferred_root_cooldown(gpu, None, Some(9), false);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 9);

        // An actual probe that advances to slot 0 still saves `probe_cursor = Some(0)`.
        let moved = pending_roots()[re_idx];
        clear_pending_root(re_idx);
        pending_roots()[PENDING_ROOTS_CAP - 1] = moved;
        set_deferred_root_probe_slot_cursor(gpu, PENDING_ROOTS_CAP - 1);
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(0)
        );

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn promoting_probe_with_cutoff_followup_preserves_followup_flag() {
        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner = 161;
        let base_client = 0xc1d7_1000u32;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner, false));
            let idx = find_pending_root(gpu, c).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        // Seed a cutoff follow-up, then convert it to a quota probe carrying `follow_up_after_cutoff`.
        let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
        slots[0] = make_cutoff_followup_slot(gpu, 0, 0, false);
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);
        assert!(arm_deferred_root_retry_probe(gpu));
        let probe = deferred_root_retry_for(gpu).unwrap();
        assert!(probe.probe && probe.follow_up_after_cutoff);

        // Promoting that probe via another close must preserve `follow_up_after_cutoff`.
        assert!(arm_deferred_root_retry_with_followup(gpu, true));
        let promoted = deferred_root_retry_for(gpu).unwrap();
        assert!(!promoted.probe);
        assert!(promoted.follow_up_after_cutoff);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_preserves_queued_probe_cursor_when_sweeping_different_root() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner = 162;
        let base_client = 0xc1d7_2000u32;
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        // Fill all 64 pending-root slots (orphaned) so quota is full.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner, false));
            let idx = find_pending_root(gpu, c).unwrap();
            pending_roots()[idx].orphaned = true;
        }
        // Normal cursor is at slot 8; queued probe is at slot 16.
        record_deferred_root_cooldown(gpu, None, Some(8), false);
        record_deferred_root_cooldown(gpu, None, Some(16), true);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 16);

        // Last device close sweeps from normal cursor (slot 8) and times out: normal cursor
        // advances to 9, while the queued probe cursor must stay at 16.
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(deferred_root_cursor(gpu), 9);
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 16);

        // When normal cursor and queued probe target the same slot (16), the synchronous sweep's
        // timeout hands off and advances both to 17.
        set_deferred_root_cursor(gpu, 16);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(deferred_root_cursor(gpu), 17);
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 17);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn close_timeout_schedules_deferred_rusd_reconcile_after_root_recovery() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_stalled, owner) = (6, 163);
        let orphan_client = 0xc1d7_3001;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_stalled);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_client_mirrors(orphan_client);

        assert_eq!(node.classes.rusd.add_buffer(gpu_stalled, 0x1000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu_stalled, 0x11, 0x101),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_stalled));
        assert!(record_pending_root(gpu_stalled, orphan_client, owner, false));

        // Close times out on the root FREE and skips synchronous SET_DATA_POLL, queueing a
        // bounded deferred RUSD reconcile for `gpu_stalled`.
        let close_replies = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&close_replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                let timed_out = close(&mut node.gpu_nice, owner);
                assert_eq!(timed_out.as_slice(), &[gpu_stalled]);
                rusd_reconcile_except(&mut node, timed_out.as_slice());
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_stalled));
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Worker pass 1: root FREE still times out -> must NOT send SET_DATA_POLL in that tick.
        let still_stalled = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&still_stalled, |gsp| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_stalled));

        // Worker pass 2: root FREE succeeds -> yields `nv_rs_rmapi_lock` before sending
        // `SET_DATA_POLL` (recording confirmed recovery so the next pass reconciles RUSD).
        let free_only = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_only, |gsp| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_stalled));
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Worker pass 3: separate lock acquisition sends `SET_DATA_POLL`, clears dirty state,
        // and disarms.
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let poll_only = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&poll_only, |gsp| {
            ga10x::with_test_control_gpu(gpu_stalled, gsp, || {
                ga10x::get(gpu_stalled).unwrap().rusd_linked = true;
                assert!(!retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu_stalled));
        assert!(!DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        clear_pending_roots_gpu(gpu_stalled);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu_stalled);
        clear_client_mirrors(orphan_client);
    }

    #[test]
    fn release_phase_rusd_reconcile_only_polls_released_gpu() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b) = (6, 7);
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();

        assert_eq!(node.classes.rusd.add_buffer(gpu_a, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_buffer(gpu_b, 0x2000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu_a, 0x11, 0x101),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes.rusd.add_object(gpu_b, 0x22, 0x202),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x22, 0x202, 0x8, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );

        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let a_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];

        // Releasing `gpu_a` without timeout must poll ONLY `gpu_a` (empty reply queue on `gpu_b`
        // proves `gpu_b` receives 0 RPCs and stays dirty).
        crate::ga10x_gsp::with_test_rpc_replies(&a_replies, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    ga10x::get(gpu_a).unwrap().rusd_linked = true;
                    ga10x::get(gpu_b).unwrap().rusd_linked = true;
                    rusd_reconcile_released_gpu(&mut node, gpu_a, false);
                });
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu_a));
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_b));

        // Releasing `gpu_b` with timeout must send 0 RPCs synchronously and queue a deferred
        // reconcile only for `gpu_b` (scheduling the retry worker).
        let retry_count_before =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
            ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                ga10x::get(gpu_b).unwrap().rusd_linked = true;
                rusd_reconcile_released_gpu(&mut node, gpu_b, true);
            });
        });
        let retry_count_after =
            crate::uvm_interface_ffi::TEST_RETIREMENT_RETRY_COUNT.with(|c| c.get());
        assert!(
            retry_count_after > retry_count_before,
            "timed-out RUSD-only release must schedule the retirement retry worker"
        );
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_b));
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        let b_replies = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&b_replies, |gsp_b| {
            ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                ga10x::get(gpu_b).unwrap().rusd_linked = true;
                assert!(!retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu_b));
        assert!(!DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
    }

    #[test]
    fn cutoff_followup_pending_priority_bounds_timeouts_and_runs_overflow_followup() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (164, 165);
        let base_client = 0xc1d7_4000u32;
        let overflow_client = 0xc1d7_9001u32;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);

        // Fill all 64 pending-root slots on `gpu`: first 8 are exhausted orphaned pending roots
        // (`deferred_retries == DEFERRED_ROOT_RETRY_MAX`), remaining 56 are live.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < DEFERRED_ROOT_RETRY_MAX as usize {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = DEFERRED_ROOT_RETRY_MAX;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Add one untried orphaned overflow root.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: overflow_client,
            parent: 0,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));

        let t0 = 30_000_000_000u64;
        let deadline1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(0), false);
        let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
        slots[0] = make_cutoff_followup_slot(gpu, 0, deadline1, false);
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at cooldown expiry: single pending-priority probe runs and times out.
        set_test_deferred_root_now_ns(deadline1);
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let idx_0 = find_pending_root(gpu, base_client).unwrap();
        assert_eq!(
            pending_roots()[idx_0].deferred_retries,
            DEFERRED_ROOT_RETRY_MAX + 1
        );
        let slot_after_probe = deferred_root_retry_for(gpu).expect("follow-up preserved");
        assert!(slot_after_probe.cutoff_followup);
        assert!(slot_after_probe.followup_probed);
        let deadline2 = deadline1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        assert_eq!(slot_after_probe.not_before_ns, deadline2);
        let ovf_slot = find_retired_root(gpu, overflow_client).unwrap();
        assert_eq!(table()[ovf_slot].root_deferred_retries, 0);

        // Before deadline2: 0 RPCs and quota probe cannot hijack.
        set_test_deferred_root_now_ns(deadline2 - 1);
        assert!(!arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // At deadline2: quota probe must not re-hijack before the overflow follow-up gets its turn.
        set_test_deferred_root_now_ns(deadline2);
        assert!(!arm_deferred_root_retry_probe(gpu));

        // Pass 2 at deadline2: skips pending priority, attempts the overflow root (times out),
        // increments its retry count, and disarms cleanly.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(table()[ovf_slot].root_deferred_retries, 1);
        assert!(deferred_root_retry_for(gpu).is_none());

        // Across subsequent cooldowns, the worker stays disarmed and issues 0 further RPCs.
        for mult in 1..=3u64 {
            set_test_deferred_root_now_ns(deadline2 + mult * DEFERRED_ROOT_PROBE_COOLDOWN_NS);
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(!retry_orphaned_roots_locked(None));
                });
            });
        }

        // Pending quota recovery remains reachable once the post-follow-up cooldown expires.
        assert!(arm_deferred_root_retry_probe(gpu));
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe));

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);
    }

    #[test]
    fn cutoff_followup_overflow_succeeds_after_failed_pending_probe_on_both_paths() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (166, 167);
        let base_client = 0xc1d7_5000u32;
        let overflow_a = 0xc1d7_9101u32;
        let overflow_b = 0xc1d7_9102u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_a);
        clear_client_mirrors(overflow_b);

        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 2 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = DEFERRED_ROOT_RETRY_MAX;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Path A: worker-driven cutoff follow-up -> pending priority times out -> overflow succeeds.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: overflow_a,
            parent: 0,
            object: overflow_a,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let t0 = 40_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(0), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, 0, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_retired_root(gpu, overflow_a).is_some());

        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_retired_root(gpu, overflow_a).is_none());
        assert!(deferred_root_retry_for(gpu).is_none());

        // Path B: caller-driven `arm_deferred_root_retry_probe` hijacks an unprobed cutoff
        // follow-up -> probe times out -> restored follow-up has `followup_probed = true`, rejects
        // further probe hijacks, and frees `overflow_b` on the next due pass.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: overflow_b,
            parent: 0,
            object: overflow_b,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let d3 = d2 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        record_deferred_root_cooldown(gpu, Some(d2), Some(0), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, 0, d3, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        set_test_deferred_root_now_ns(d3);
        assert!(arm_deferred_root_retry_probe(gpu));
        assert!(deferred_root_retry_for(gpu).is_some_and(|s| s.probe && s.follow_up_after_cutoff));
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let restored = deferred_root_retry_for(gpu).expect("follow-up restored");
        assert!(restored.cutoff_followup && restored.followup_probed);
        let d4 = d3 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        assert_eq!(restored.not_before_ns, d4);

        set_test_deferred_root_now_ns(d4);
        assert!(!arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_retired_root(gpu, overflow_b).is_none());
        assert!(deferred_root_retry_for(gpu).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_a);
        clear_client_mirrors(overflow_b);
    }

    #[test]
    fn deferred_rusd_skips_pass_after_root_timeout_and_preserves_foreground_budget() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b) = (6, 7);
        let client_a = 0xc1d7_6001u32;
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client_a);

        // GPU A has an orphaned pending root whose FREE will time out.
        assert!(record_pending_root(gpu_a, client_a, 168, false));
        let idx_a = find_pending_root(gpu_a, client_a).unwrap();
        pending_roots()[idx_a].orphaned = true;
        arm_deferred_root_retry(gpu_a);

        // GPU B has a dirty RUSD buffer queued by a timed-out last-device close (no orphaned root).
        assert_eq!(node.classes.rusd.add_buffer(gpu_b, 0x2000, false, false), Ok(()));
        assert_eq!(
            node.classes.rusd.add_object(gpu_b, 0x22, 0x202),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(
            node.classes
                .rusd
                .alloc_poll(0x22, 0x202, 0x8, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
            ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                ga10x::get(gpu_b).unwrap().rusd_linked = true;
                rusd_reconcile_released_gpu(&mut node, gpu_b, true);
            });
        });
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Pass 1: GPU A's root FREE times out. GPU B must receive 0 RPCs in the same locked pass
        // (empty reply queue on `gpu_b` would fail if any RPC were attempted) and stay armed.
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    ga10x::get(gpu_b).unwrap().rusd_linked = true;
                    assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
                });
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_b));
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Pass 2 (fair scheduling): even while GPU A still has its orphaned root armed, the next
        // lock acquisition gives queued RUSD work on GPU B its turn first (0 RPCs on `gpu_a`).
        let poll_timeout = [(func::GSP_RM_CONTROL, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp_a| {
            crate::ga10x_gsp::with_test_rpc_replies(&poll_timeout, |gsp_b| {
                ga10x::with_two_test_control_gpus(gpu_a, gsp_a, gpu_b, gsp_b, || {
                    ga10x::get(gpu_b).unwrap().rusd_linked = true;
                    assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
                });
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_b));
        assert!(DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));

        // Clear GPU A's orphaned root so subsequent passes exhaust GPU B's remaining deferred
        // RUSD budget (1 attempt already consumed in Pass 2).
        clear_pending_roots_gpu(gpu_a);
        clear_deferred_root_retry(gpu_a);

        // Exhaust GPU B's remaining deferred RUSD budget with unconfirmed SET_DATA_POLL replies.
        for attempt in 1..DEFERRED_RUSD_RECONCILE_MAX_ATTEMPTS {
            crate::ga10x_gsp::with_test_rpc_replies(&poll_timeout, |gsp_b| {
                ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                    ga10x::get(gpu_b).unwrap().rusd_linked = true;
                    let still_armed = retry_orphaned_roots_with_node_locked(Some(&mut node));
                    assert_eq!(still_armed, attempt + 1 < DEFERRED_RUSD_RECONCILE_MAX_ATTEMPTS);
                });
            });
        }
        assert!(!DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert!(
            node.classes.rusd.needs_reconcile_gpu(gpu_b),
            "exhausting deferred RUSD attempts must leave the buffer eligible for foreground reconcile"
        );

        // Once GPU B responds again, the first foreground escape repairs the poll state.
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let poll_ok = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&poll_ok, |gsp_b| {
            ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                ga10x::get(gpu_b).unwrap().rusd_linked = true;
                rusd_reconcile(&mut node);
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu_b));

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client_a);
    }

    #[test]
    fn cutoff_followup_prioritizes_overflow_over_untried_pending_roots_after_failed_probe() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (169, 170);
        let base_client = 0xc1d7_7000u32;
        let overflow_client = 0xc1d7_9201u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);

        // Fill all 64 pending-root slots on `gpu`: 9 untried orphaned pending roots ahead of the
        // overflow mirror (enough to exhaust the 8-timeout cutoff if scanned before overflow).
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < (DEFERRED_ROOT_RETRY_MAX as usize) + 1 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: overflow_client,
            parent: 0,
            object: overflow_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));

        let t0 = 50_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(0), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, 0, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: pending-only priority probe runs on pending root 0 and times out.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(pending_roots()[find_pending_root(gpu, base_client).unwrap()].deferred_retries, 1);
        assert!(find_retired_root(gpu, overflow_client).is_some());

        // Pass 2 at d2: even with 8 untried pending roots ahead of the overflow mirror and cursor
        // at 0, the handoff prioritizes the eligible overflow root and frees it on this pass.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, overflow_client).is_none(),
            "overflow root must receive the next due attempt before earlier untried pending roots"
        );
        // Untried pending root 1 was not consumed ahead of the overflow root.
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client + 1).unwrap()].deferred_retries,
            0
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(overflow_client);
    }

    #[test]
    fn deferred_rusd_reconciles_confirmed_gpu_on_next_pass_even_with_more_pending_roots() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (c1, c2) = (0xc1d7_8001u32, 0xc1d7_8002u32);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu, c1, 171, false));
        assert!(record_pending_root(gpu, c2, 171, false));
        let idx1 = find_pending_root(gpu, c1).unwrap();
        let idx2 = find_pending_root(gpu, c2).unwrap();
        pending_roots()[idx1].orphaned = true;
        pending_roots()[idx2].orphaned = true;
        arm_deferred_root_retry(gpu);
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        // Pass 1: frees `c1` (`c2` remains pending) and yields before sending `SET_DATA_POLL`.
        let free_only = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_only, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(find_pending_root(gpu, c1).is_none());
        assert!(find_pending_root(gpu, c2).is_some());
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu));

        // Pass 2: separate lock acquisition reconciles `gpu`'s RUSD buffer using preserved
        // confirmed-root progress, even though `c2` is still pending on `gpu`.
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let poll_only = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&poll_only, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu));
        assert!(!DEFERRED_RUSD_RECONCILE_ARMED.load(core::sync::atomic::Ordering::Acquire));
        assert!(find_pending_root(gpu, c2).is_some());

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);
    }

    #[test]
    fn cutoff_followup_gives_pending_root_a_turn_after_first_overflow_timeout() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (172, 173);
        let base_client = 0xc1d7_8100u32;
        let base_ovf = 0xc1d7_9300u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..DEFERRED_ROOT_RETRY_MAX as u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill all 64 pending-root slots on `gpu` with 2 untried orphaned pending roots and
        // 8 untried orphaned overflow mirrors (enough to hit the 8-timeout cutoff if overflow
        // kept exclusive priority).
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 2 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        for i in 0..DEFERRED_ROOT_RETRY_MAX as u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }

        let t0 = 51_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(0), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, 0, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: pending-only priority probe runs on pending root 0 and times out.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client).unwrap()].deferred_retries,
            1
        );

        // Pass 2 at d2: overflow gets the first attempt and times out.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            table()[find_retired_root(gpu, base_ovf).unwrap()].root_deferred_retries,
            1
        );
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client + 1).unwrap()].deferred_retries,
            0
        );

        // Pass 3: pending root 1 gets a turn before the remaining 7 overflow roots can exhaust
        // the 8-timeout cutoff, freeing a quota slot on this pass.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 1).is_none(),
            "untried pending root must get a turn after the first overflow attempt"
        );
        assert!(has_fresh_pending_root_slot(gpu));

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..DEFERRED_ROOT_RETRY_MAX as u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn deferred_rusd_clears_confirmed_recovery_on_newer_worker_timeout() {
        use nv_rs_core::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, func};

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu_a, gpu_b) = (7, 8);
        let (c1, c2) = (0xc1d7_8201u32, 0xc1d7_8202u32);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);

        // Queue GPU B's RUSD slot ahead of GPU A's so Pass 2 polls GPU B first.
        assert_eq!(node.classes.rusd.add_buffer(gpu_b, 0x2000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu_b, 0x12, 0x102), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x12, 0x102, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert_eq!(node.classes.rusd.add_buffer(gpu_a, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu_a, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu_a, c1, 174, false));
        assert!(record_pending_root(gpu_a, c2, 174, false));
        let idx1 = find_pending_root(gpu_a, c1).unwrap();
        let idx2 = find_pending_root(gpu_a, c2).unwrap();
        pending_roots()[idx1].orphaned = true;
        pending_roots()[idx2].orphaned = true;
        arm_deferred_root_retry(gpu_a);
        schedule_deferred_rusd_reconcile(&node, &[gpu_b, gpu_a]);

        // Pass 1: GPU A frees `c1`, saving `confirmed_recovery = true` on GPU A's RUSD slot.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp_a| {
            ga10x::with_test_control_gpu(gpu_a, gsp_a, || {
                ga10x::get(gpu_a).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(find_pending_root(gpu_a, c1).is_none());
        assert!(find_pending_root(gpu_a, c2).is_some());

        // Pass 2: RUSD pass polls GPU B first, leaving GPU A's saved confirmation set.
        let mut poll_reply = [0u8; RM_CONTROL_HEADER_BYTES + 16];
        poll_reply[RM_CONTROL_HEADER_BYTES..].copy_from_slice(&rusd::set_data_poll_params(
            rusd::PollRequest {
                mask: 0,
                interval_ms: 0,
            },
        ));
        let poll_only = [(func::GSP_RM_CONTROL, 0u32, &poll_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&poll_only, |gsp_b| {
            ga10x::with_test_control_gpu(gpu_b, gsp_b, || {
                ga10x::get(gpu_b).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(!node.classes.rusd.needs_reconcile_gpu(gpu_b));
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_a));

        // Pass 3: GPU A's next root FREE (`c2`) times out, invalidating `confirmed_recovery`.
        let free_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp_a| {
            ga10x::with_test_control_gpu(gpu_a, gsp_a, || {
                ga10x::get(gpu_a).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });

        // Pass 4: RUSD pass must NOT bypass the retry gate on GPU A (no SET_DATA_POLL RPC).
        // Passing an empty reply table guarantees any unexpected SET_DATA_POLL would fail or
        // advance attempts; instead GPU A's RUSD slot is skipped cleanly while root retry runs.
        let free_timeout_only = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout_only, |gsp_a| {
            ga10x::with_test_control_gpu(gpu_a, gsp_a, || {
                ga10x::get(gpu_a).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu_a));
        let slot_a = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu_a)
            .copied()
            .unwrap();
        assert!(!slot_a.confirmed_recovery);
        assert_eq!(slot_a.attempts, 0);

        clear_pending_roots_gpu(gpu_a);
        clear_pending_roots_gpu(gpu_b);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);
    }

    #[test]
    fn deferred_rusd_clears_confirmed_recovery_on_timed_out_rearm() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (c1, c2) = (0xc1d7_8301u32, 0xc1d7_8302u32);
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu, c1, 175, false));
        assert!(record_pending_root(gpu, c2, 175, false));
        let idx1 = find_pending_root(gpu, c1).unwrap();
        let idx2 = find_pending_root(gpu, c2).unwrap();
        pending_roots()[idx1].orphaned = true;
        pending_roots()[idx2].orphaned = true;
        arm_deferred_root_retry(gpu);
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        // Pass 1: frees `c1`, setting `confirmed_recovery = true` on `gpu`'s RUSD slot.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                .iter()
                .any(|s| s.used && s.gpu == gpu && s.confirmed_recovery)
        );

        // A newer timed-out release re-arms `gpu`'s RUSD slot, clearing the stale confirmation.
        schedule_deferred_rusd_reconcile(&node, &[gpu]);
        let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert!(!slot.confirmed_recovery);

        // Next pass must skip `SET_DATA_POLL` on `gpu` while `c2`'s root retry is still active.
        let free_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(node.classes.rusd.needs_reconcile_gpu(gpu));
        let slot_after = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert_eq!(slot_after.attempts, 0);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(c1);
        clear_client_mirrors(c2);
    }

    #[test]
    fn cutoff_followup_pending_turn_preserves_overflow_cursor_and_resumes_at_next_overflow() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 176u64;
        let owner_ovf = 177u64;
        let base_client = 0xc1d7_8400u32;
        let base_ovf = 0xc1d7_8500u32;
        let ovf_count = (DEFERRED_ROOT_RETRY_MAX as u32) + 2;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill the pending-root table with 2 untried orphaned roots and add 10 untried overflow
        // mirrors: 8 lower-index mirrors before `A` (index 8), followed immediately by `B` (9).
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 2 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        for i in 0..ovf_count {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }

        let client_a = base_ovf + (DEFERRED_ROOT_RETRY_MAX as u32);
        let client_b = client_a + 1;
        let slot_a = find_retired_root(gpu, client_a).unwrap();
        let slot_b = find_retired_root(gpu, client_b).unwrap();
        let cursor_a = PENDING_ROOTS_CAP + slot_a;
        let cursor_b = PENDING_ROOTS_CAP + slot_b;

        let t0 = 52_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(cursor_a), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, cursor_a, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: pending-only priority probe runs on pending root 0 and times out.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client).unwrap()].deferred_retries,
            1
        );

        // Pass 2 at d2: OverflowFirst attempts overflow root A and times out, saving cursor_b.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            table()[find_retired_root(gpu, client_a).unwrap()].root_deferred_retries,
            1
        );
        assert_eq!(
            table()[find_retired_root(gpu, client_b).unwrap()].root_deferred_retries,
            0
        );

        // Pass 3: PendingNext must free pending root 1 (not overflow root B, which an `All` scan
        // from cursor_b would select) while preserving cursor_b for the next pass.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 1).is_none(),
            "PendingNext from an overflow cursor must free the pending root before overflow B"
        );
        assert!(find_retired_root(gpu, client_b).is_some());
        assert_eq!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) }[0].cursor,
            cursor_b,
            "PendingNext must preserve the saved overflow successor cursor"
        );

        // Pass 4: Normal (`All`) resumes immediately at cursor_b and frees overflow root B rather
        // than wrapping back to the 8 lower-index overflow mirrors.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, client_b).is_none(),
            "Normal pass after PendingNext must resume directly at overflow root B"
        );
        assert_eq!(
            table()[find_retired_root(gpu, base_ovf).unwrap()].root_deferred_retries,
            0
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn deferred_rusd_clears_confirmed_recovery_on_foreground_root_free_timeout() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (c1, c2, c_live, c_ens) = (
            0xc1d7_8601u32,
            0xc1d7_8602u32,
            0xc1d7_8603u32,
            0xc1d7_8604u32,
        );
        let owner_live = 178u64;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_live, c_ens] {
            clear_client_mirrors(c);
        }

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu, c1, 179, false));
        assert!(record_pending_root(gpu, c2, 179, false));
        assert!(record_pending_root(gpu, c_ens, owner_live, true));
        pending_roots()[find_pending_root(gpu, c1).unwrap()].orphaned = true;
        pending_roots()[find_pending_root(gpu, c2).unwrap()].orphaned = true;
        assert!(add(Mirror {
            gpu,
            owner: owner_live,
            client: c_live,
            parent: 0,
            object: c_live,
            class: CLASS_ROOT,
            ..EMPTY
        }));
        arm_deferred_root_retry(gpu);
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        // Pass 1: worker frees `c1`, setting `confirmed_recovery = true` on `gpu`.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                .iter()
                .any(|s| s.used && s.gpu == gpu && s.confirmed_recovery)
        );

        // Foreground explicit `free_client` times out (no `TimedOutGpus` fence): must invalidate
        // `confirmed_recovery` for `gpu`.
        let free_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(free_client(&mut node.gpu_nice, c_live, owner_live), ST_TIMEOUT);
            });
        });
        let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert!(!slot.confirmed_recovery);

        // Re-confirm recovery, then time out a root FREE inside `ensure_client`: must also clear
        // `confirmed_recovery` for `gpu`.
        mark_deferred_rusd_confirmed_recovery(gpu);
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = ga10x::get(gpu).unwrap();
                assert!(!ensure_client(g, c_ens, owner_live));
            });
        });
        let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert!(!slot.confirmed_recovery);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_live, c_ens] {
            clear_client_mirrors(c);
        }
    }

    #[test]
    fn deferred_rusd_clears_confirmed_recovery_on_foreground_device_free_timeout() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (c1, c2, c_dev) = (0xc1d7_8701u32, 0xc1d7_8702u32, 0xc1d7_8703u32);
        let h_dev = 0xde00_0001u32;
        let owner_dev = 180u64;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_dev] {
            clear_client_mirrors(c);
        }

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu, c1, 181, false));
        assert!(record_pending_root(gpu, c2, 181, false));
        pending_roots()[find_pending_root(gpu, c1).unwrap()].orphaned = true;
        pending_roots()[find_pending_root(gpu, c2).unwrap()].orphaned = true;
        let dev_mirror = Mirror {
            gpu,
            owner: owner_dev,
            client: c_dev,
            parent: c_dev,
            object: h_dev,
            class: 0x80,
            retired: Some(RetiredTree::next(gpu)),
            ..EMPTY
        };
        assert!(add(dev_mirror));
        arm_deferred_root_retry(gpu);
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        // Pass 1: worker frees `c1`, setting `confirmed_recovery = true` on `gpu`.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                .iter()
                .any(|s| s.used && s.gpu == gpu && s.confirmed_recovery)
        );

        // Foreground retired-device retry (`free_device`) times out: must clear
        // `confirmed_recovery` so the next worker pass does not send `SET_DATA_POLL`.
        let free_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let out = retry_device_free(&mut node.gpu_nice, dev_mirror);
                assert_eq!(out.status, ST_TIMEOUT);
                assert!(!out.confirmed_release);
            });
        });
        let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert!(!slot.confirmed_recovery);

        // Next worker pass must skip `SET_DATA_POLL` on `gpu` while `c2` is still active.
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        let slot_after = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert_eq!(slot_after.attempts, 0);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_dev] {
            clear_client_mirrors(c);
        }
    }

    #[test]
    fn cutoff_followup_pending_turn_alternates_with_overflow_and_reaches_p2_before_cutoff() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 182u64;
        let owner_ovf = 183u64;
        let base_client = 0xc1d7_8800u32;
        let base_ovf = 0xc1d7_8900u32;
        let ovf_count = (DEFERRED_ROOT_RETRY_MAX as u32) + 3;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill the pending-root table with 3 untried orphaned pending roots (P0, P1, P2) and
        // 11 untried overflow mirrors starting at A, followed by B and C.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 3 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        for i in 0..ovf_count {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }

        let client_a = base_ovf + (DEFERRED_ROOT_RETRY_MAX as u32);
        let client_b = client_a + 1;
        let client_c = client_a + 2;
        let cursor_a = PENDING_ROOTS_CAP + find_retired_root(gpu, client_a).unwrap();
        let cursor_b = PENDING_ROOTS_CAP + find_retired_root(gpu, client_b).unwrap();
        let cursor_c = PENDING_ROOTS_CAP + find_retired_root(gpu, client_c).unwrap();
        let p2_idx = find_pending_root(gpu, base_client + 2).unwrap();

        let t0 = 53_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(cursor_a), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, cursor_a, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0, saving probe_cursor = P1.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client).unwrap()].deferred_retries,
            1
        );

        // Pass 2 at d2: OverflowFirst times out on A, saving cursor_b.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            table()[find_retired_root(gpu, client_a).unwrap()].root_deferred_retries,
            1
        );

        // Pass 3: PendingNext times out on P1, preserving cursor_b and saving probe_cursor = P2.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            pending_roots()[find_pending_root(gpu, base_client + 1).unwrap()].deferred_retries,
            1
        );
        assert_eq!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) }[0].cursor,
            cursor_b
        );
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(p2_idx)
        );

        // Pass 4: OverflowFirst resumes at B (A's saved successor) and times out, saving cursor_c.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            table()[find_retired_root(gpu, client_b).unwrap()].root_deferred_retries,
            1
        );
        assert_eq!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) }[0].cursor,
            cursor_c
        );

        // Pass 5: PendingNext gets another turn before overflow timeouts exhaust the cutoff and
        // frees P2, opening a quota slot while preserving cursor_c.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 2).is_none(),
            "PendingNext must alternate with overflow and reach P2 before cutoff"
        );
        assert!(has_fresh_pending_root_slot(gpu));
        assert_eq!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_ROOT_RETRIES) }[0].cursor,
            cursor_c
        );

        // Pass 6: with quota open, Normal resumes directly at overflow root C.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_retired_root(gpu, client_c).is_none());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_pending_turn_saves_probe_cursor_for_post_cutoff_probe() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 184u64;
        let owner_ovf = 185u64;
        let base_client = 0xc1d7_8a00u32;
        let base_ovf = 0xc1d7_8b00u32;
        let ovf_count = (DEFERRED_ROOT_RETRY_MAX as u32) + 2;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill the pending-root table with 3 orphaned pending roots: P0 and P1 are untried, while
        // P2 already has 1 attempt so the untried-only follow-up will hit cutoff on overflow roots
        // after P1 times out.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 3 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = if i == 2 { 1 } else { 0 };
            }
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        for i in 0..ovf_count {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }

        let client_a = base_ovf;
        let cursor_a = PENDING_ROOTS_CAP + find_retired_root(gpu, client_a).unwrap();
        let p2_idx = find_pending_root(gpu, base_client + 2).unwrap();

        let t0 = 54_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(cursor_a), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, cursor_a, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0, saving probe_cursor = P1.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 2 at d2: OverflowFirst times out on A (1/8).
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 3: PendingNext times out on P1 (2/8), preserving overflow cursor and advancing
        // probe_cursor to P2 without altering the cooldown deadline.
        let cd_before = deferred_root_probe_cooldown_for(gpu).unwrap();
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let cd_after = deferred_root_probe_cooldown_for(gpu).unwrap();
        assert_eq!(cd_after.disarmed_at_ns, cd_before.disarmed_at_ns);
        assert_eq!(cd_after.cursor, cd_before.cursor);
        assert_eq!(cd_after.probe_cursor, Some(p2_idx));

        // 6 more overflow timeouts reach the 8-timeout cutoff and disarm.
        for step in 0..6 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    let armed = retry_orphaned_roots_locked(None);
                    assert_eq!(armed, step < 5);
                });
            });
        }
        assert!(deferred_root_retry_for(gpu).is_none());

        // After cooldown, a one-shot quota probe must start at P2 (not retry P1) and free it.
        let d3 = d2 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d3);
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let _ = retry_orphaned_roots_locked(None);
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 2).is_none(),
            "post-cutoff one-shot probe must resume at P2 instead of retrying P1"
        );
        assert!(find_pending_root(gpu, base_client + 1).is_some());
        assert!(has_fresh_pending_root_slot(gpu));

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..ovf_count {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn deferred_rusd_clears_confirmed_recovery_on_foreground_non_device_free_timeout() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (c1, c2, c_sub) = (0xc1d7_8c01u32, 0xc1d7_8c02u32, 0xc1d7_8c03u32);
        let (h_dev, h_sub) = (0xde00_0002u32, 0x5b00_0002u32);
        let owner_sub = 186u64;
        let freed = [0u8; 24];
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_sub] {
            clear_client_mirrors(c);
        }

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        assert!(record_pending_root(gpu, c1, 187, false));
        assert!(record_pending_root(gpu, c2, 187, false));
        pending_roots()[find_pending_root(gpu, c1).unwrap()].orphaned = true;
        pending_roots()[find_pending_root(gpu, c2).unwrap()].orphaned = true;
        assert!(add(Mirror {
            gpu,
            owner: owner_sub,
            client: c_sub,
            parent: h_dev,
            object: h_sub,
            class: 0x2080,
            ..EMPTY
        }));
        arm_deferred_root_retry(gpu);
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        // Pass 1: worker frees `c1`, setting `confirmed_recovery = true` on `gpu`.
        let free_ok = [(func::FREE, 0u32, &freed[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        assert!(
            unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                .iter()
                .any(|s| s.used && s.gpu == gpu && s.confirmed_recovery)
        );

        // Foreground non-device FREE (`rm_free_object`) times out: must preserve returned status,
        // keep queued RUSD work intact, and clear `confirmed_recovery`.
        let free_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert_eq!(
                    rm_free_object(&mut node.gpu_nice, c_sub, h_dev, h_sub, false),
                    Some(Ok(ST_TIMEOUT))
                );
            });
        });
        let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert!(!slot.confirmed_recovery);

        // Next worker pass must skip `SET_DATA_POLL` on `gpu` while `c2` is still active.
        crate::ga10x_gsp::with_test_rpc_replies(&free_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                ga10x::get(gpu).unwrap().rusd_linked = true;
                assert!(retry_orphaned_roots_with_node_locked(Some(&mut node)));
            });
        });
        let slot_after = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
            .iter()
            .find(|s| s.used && s.gpu == gpu)
            .copied()
            .unwrap();
        assert_eq!(slot_after.attempts, 0);

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for c in [c1, c2, c_sub] {
            clear_client_mirrors(c);
        }
    }

    #[test]
    fn reconcile_retained_tsg_timeout_invalidates_rusd_confirmed_recovery() {
        use nv_rs_core::gpu::gsp_rpc::func;
        use nv_rs_core::rmapi::status;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (gpu, owner, client, h_tsg) = (7, 188u64, 0xc1d7_8d01u32, 0x8000_00a1u32);
        let mut node = Node::new();

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client);

        assert_eq!(node.classes.rusd.add_buffer(gpu, 0x1000, false, false), Ok(()));
        assert_eq!(node.classes.rusd.add_object(gpu, 0x11, 0x101), nv_rs_abi::NvStatus::OK);
        assert_eq!(
            node.classes.rusd.alloc_poll(0x11, 0x101, 0x4, |_, _| rusd::UNCONFIRMED),
            rusd::UNCONFIRMED
        );
        schedule_deferred_rusd_reconcile(&node, &[gpu]);

        let replies = [
            // Initial `free_tsg` times out, leaving the TSG slot retained.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Scoped retry times out and must clear `confirmed_recovery`.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Unscoped retry times out and must also clear `confirmed_recovery`.
            (func::FREE, status::TIMEOUT.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(add(Mirror {
                    gpu,
                    owner,
                    client,
                    parent: 0,
                    object: client,
                    class: CLASS_ROOT,
                    ..EMPTY
                }));
                let g = ga10x::get(gpu).unwrap();
                g.objs.test_seed_tsg(0, client, 3, h_tsg);
                assert_eq!(objs::free_tsg(g, client, h_tsg), Some(Ok(status::TIMEOUT.0)));

                // Scoped retry timeout invalidates saved `confirmed_recovery`.
                mark_deferred_rusd_confirmed_recovery(gpu);
                assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, Some(gpu)), Some(ST_TIMEOUT));
                let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                    .iter()
                    .find(|s| s.used && s.gpu == gpu)
                    .copied()
                    .unwrap();
                assert!(!slot.confirmed_recovery);

                // Unscoped retry timeout also invalidates saved `confirmed_recovery`.
                mark_deferred_rusd_confirmed_recovery(gpu);
                assert_eq!(reconcile_retained_tsg(owner, client, h_tsg, None), Some(ST_TIMEOUT));
                let slot = unsafe { &*core::ptr::addr_of!(DEFERRED_RUSD_RECONCILES) }
                    .iter()
                    .find(|s| s.used && s.gpu == gpu)
                    .copied()
                    .unwrap();
                assert!(!slot.confirmed_recovery);
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_client_mirrors(client);
    }

    #[test]
    fn cutoff_followup_pending_turn_uses_probe_cursor_for_pending_mixed_and_wrapped_overflow() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (189u64, 190u64);
        let base_client = 0xc1d7_8e00u32;
        let base_ovf = 0xc1d7_8f00u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        // Part A: mixed cursor points into pending table (slot 50), probe_cursor is 1.
        // PendingNext must probe slot 1 (not 50), preserve mixed cursor 50, and advance probe_cursor to 2.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i == 0 || i == 1 || i == 50 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let idx_1 = find_pending_root(gpu, base_client + 1).unwrap();
        let idx_50 = find_pending_root(gpu, base_client + 50).unwrap();
        let t0 = 56_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(idx_50), false);
        set_deferred_root_probe_cursor(gpu, 0);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, idx_50, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0, saving probe_cursor = idx_1.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor), Some(idx_1));

        // Pass 2 at d2: OverflowFirst times out on overflow root, preserving mixed cursor idx_50.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, idx_50);

        // Pass 3: PendingNext must probe idx_1 (not idx_50) and keep mixed cursor at idx_50.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, base_client + 1).is_none());
        assert!(find_pending_root(gpu, base_client + 50).is_some());
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, idx_50);
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some((idx_1 + 1) % PENDING_ROOTS_CAP)
        );

        // Part B: overflow root in the last mirror slot times out and wraps.
        // PendingNext must probe saved probe_cursor (P2), NOT restart at P0.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 3 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        let p2_idx = find_pending_root(gpu, base_client + 2).unwrap();
        // Place overflow root in the last occupied mirror slot (`mirror_hi() - 1`).
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let last_ovf_slot = find_retired_root(gpu, base_ovf).unwrap();
        let last_ovf_cursor = PENDING_ROOTS_CAP + last_ovf_slot;
        assert_eq!(last_ovf_slot + 1, mirror_hi());

        // Arm cutoff follow-up at last_ovf_cursor with probe_cursor already at P2 (P0 is untried).
        set_test_deferred_root_now_ns(d2);
        record_deferred_root_cooldown(gpu, Some(d2), Some(last_ovf_cursor), false);
        set_deferred_root_probe_cursor(gpu, p2_idx);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, last_ovf_cursor, 0, true);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1: OverflowFirst times out on the last mirror slot; overflow cursor wraps to
        // PENDING_ROOTS_CAP while mixed cursor wraps into pending range.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_retry_for(gpu).unwrap().overflow_cursor,
            Some(PENDING_ROOTS_CAP)
        );
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, 0);

        // Pass 2: PendingNext must free P2 (saved probe_cursor), leaving P0 untouched.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 2).is_none(),
            "PendingNext must probe saved P2 after last-slot overflow wrap, not restart at P0"
        );
        assert!(find_pending_root(gpu, base_client).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_extra_pending_turn_yields_to_mixed_sweep_when_quota_opens() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (191u64, 192u64);
        let base_client = 0xc1d7_9000u32;
        let base_ovf = 0xc1d7_9100u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..6u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill all 64 pending slots with 5 untried orphaned pending roots and 5 untried overflow roots.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 5 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        for i in 0..5u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }
        let cursor_ovf0 = PENDING_ROOTS_CAP + find_retired_root(gpu, base_ovf).unwrap();
        let t0 = 57_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(cursor_ovf0), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, cursor_ovf0, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Passes 2..=7 at d2: alternate overflow and pending for 6 timeouts, leaving
        // `OverflowAlternating` queued with 2 attempts left before the 8-timeout cutoff.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        for _ in 0..6 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }
        // Pass 8 (7th timeout): overflow root 3 times out while quota is still full, queueing
        // `PendingNextIfQuotaFull` with mixed cursor pointing to responsive overflow root 4.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(deferred_root_retry_for(gpu).unwrap().consecutive_timeouts, 7);

        // Before the 8th pass runs, an owner frees a pending slot so quota opens.
        clear_pending_root(find_pending_root(gpu, base_client + 63).unwrap());
        assert!(has_fresh_pending_root_slot(gpu));

        // Pass 9: `PendingNextIfQuotaFull` must recheck capacity, yield to `All` at the saved
        // mixed cursor, and reclaim responsive overflow root 4 instead of spending the last
        // attempt on P4.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, base_ovf + 4).is_none(),
            "extra pending turn must yield to mixed sweep and reclaim overflow root 4 once quota opens"
        );
        assert!(find_pending_root(gpu, base_client + 4).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..6u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_fallback_to_all_saves_pending_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (193u64, 194u64);
        let base_client = 0xc1d7_9200u32;
        let ovf_client = 0xc1d7_9300u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(ovf_client);

        // Fill all 64 pending slots: P0..P2 untried orphaned, P3 orphaned with 1 retry already
        // (eligible for post-cooldown one-shot probe). Single untried overflow root.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 4 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = if i == 3 { 1 } else { 0 };
            }
        }
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: ovf_client,
            parent: 0,
            object: ovf_client,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let p3_idx = find_pending_root(gpu, base_client + 3).unwrap();
        let ovf_cursor = PENDING_ROOTS_CAP + find_retired_root(gpu, ovf_client).unwrap();

        let t0 = 58_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(ovf_cursor), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, ovf_cursor, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0, saving probe_cursor = P1.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 2 at d2: OverflowFirst times out on the only overflow root.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 3: PendingNext times out on P1, saves probe_cursor = P2, queues OverflowAlternating.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 4: No eligible overflow root remains, so OverflowAlternating falls back to `All`,
        // times out on P2 (last untried pending root), disarms, and must advance probe_cursor to P3.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(p3_idx),
            "fallback to All on pending root P2 must advance probe_cursor to P3"
        );

        // After cooldown, a quota-blocked one-shot probe must start at P3 and free it.
        let d3 = d2 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d3);
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, base_client + 3).is_none());
        assert!(find_pending_root(gpu, base_client + 2).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(ovf_client);
    }

    #[test]
    fn cutoff_followup_overflow_wrap_resumes_mixed_sweep_at_pending_successor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (195u64, 196u64);
        let base_client = 0xc1d7_9400u32;
        let base_ovf = 0xc1d7_9500u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..10u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill all 64 pending slots: P0..P2 untried orphaned.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 3 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        // Add 9 untried overflow roots so the 9th sits at `mirror_hi() - 1` and 8 lower
        // overflow roots would otherwise exhaust the 8-timeout cutoff before reaching P2.
        for i in 0..9u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }
        let last_ovf_slot = find_retired_root(gpu, base_ovf + 8).unwrap();
        let last_ovf_cursor = PENDING_ROOTS_CAP + last_ovf_slot;
        assert_eq!(last_ovf_slot + 1, mirror_hi());

        let t0 = 59_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(last_ovf_cursor), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, last_ovf_cursor, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0, saving probe_cursor = P1.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Pass 2 at d2: OverflowFirst times out on the last overflow slot and wraps.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_retry_for(gpu).unwrap().overflow_cursor,
            Some(PENDING_ROOTS_CAP)
        );

        // Pass 3: PendingNext frees P1, resetting timeouts and advancing mixed cursor to P2.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, base_client + 1).is_none());

        // Pass 4: Normal `All` sweep must reach responsive P2 before revisiting overflow roots 0..7.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 2).is_none(),
            "mixed sweep after last-slot overflow wrap and P1 release must reach P2 before overflow"
        );
        assert!(find_retired_root(gpu, base_ovf).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..10u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_canceled_pending_turn_hands_off_to_overflow_from_pending_mixed_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let (owner_p, owner_ovf) = (197u64, 198u64);
        let base_client = 0xc1d7_9600u32;
        let base_ovf = 0xc1d7_9700u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..6u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill all 64 pending slots: P0..P4 and P50 are untried orphaned pending roots;
        // 5 untried overflow roots. Mixed cursor starts at P50.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i < 5 || i == 50 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = 0;
            }
        }
        let idx_0 = find_pending_root(gpu, base_client).unwrap();
        let idx_50 = find_pending_root(gpu, base_client + 50).unwrap();
        for i in 0..5u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }

        let t0 = 60_000_000_000u64;
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(idx_50), false);
        set_deferred_root_probe_cursor(gpu, idx_0);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            slots[0] = make_cutoff_followup_slot(gpu, idx_50, d1, false);
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 at d1: priority probe times out on P0.
        set_test_deferred_root_now_ns(d1);
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });

        // Passes 2..=8 at d2: 4 overflow roots and 3 pending roots time out alternating
        // (7 consecutive timeouts), leaving `PendingNextIfQuotaFull` queued with
        // `overflow_cursor` pointing to responsive overflow root 4 while `cursor` stays at P50.
        let d2 = d1 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d2);
        for _ in 0..7 {
            crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
                ga10x::with_test_control_gpu(gpu, gsp, || {
                    assert!(retry_orphaned_roots_locked(None));
                });
            });
        }
        assert_eq!(deferred_root_retry_for(gpu).unwrap().consecutive_timeouts, 7);
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, idx_50);

        // Owner opens a pending slot before the 8th pass.
        clear_pending_root(find_pending_root(gpu, base_client + 63).unwrap());
        assert!(has_fresh_pending_root_slot(gpu));

        // Pass 9: canceled `PendingNextIfQuotaFull` must hand off to the saved overflow
        // successor and reclaim overflow root 4 instead of trying P50.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, base_ovf + 4).is_none(),
            "canceled PendingNextIfQuotaFull must hand off to overflow root 4 even when mixed cursor is in pending"
        );
        assert!(find_pending_root(gpu, base_client + 50).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..6u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_mixed_fallback_preserves_skipped_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 199u64;
        let base_client = 0xc1d7_9800u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        // Fill all 64 pending slots: P0 is newly untried orphan, P1 & P3 have 1 retry already
        // (skipped by untried-only mixed sweep, eligible for quota probe).
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
            if i == 0 || i == 1 || i == 3 {
                let idx = find_pending_root(gpu, c).unwrap();
                pending_roots()[idx].orphaned = true;
                pending_roots()[idx].deferred_retries = if i == 0 { 0 } else { 1 };
            }
        }
        let p3_idx = find_pending_root(gpu, base_client + 3).unwrap();

        let t0 = 61_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        record_deferred_root_cooldown(gpu, Some(t0), Some(p3_idx), false);
        set_deferred_root_probe_cursor(gpu, p3_idx);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, p3_idx, 0, true);
            slot.followup_turn = FollowupTurn::OverflowAlternating;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // No eligible overflow root remains, so OverflowAlternating falls back to `All`, skips
        // already-tried P3, wraps to untried P0, times out, and disarms. `probe_cursor` must
        // stay at P3 rather than being overwritten with P1.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(p3_idx),
            "mixed fallback on P0 must not overwrite probe_cursor P3 that it skipped"
        );

        // After cooldown, the quota probe must start at P3 and free it.
        let d1 = t0 + DEFERRED_ROOT_PROBE_COOLDOWN_NS;
        set_test_deferred_root_now_ns(d1);
        assert!(arm_deferred_root_retry_probe(gpu));
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(!retry_orphaned_roots_locked(None));
            });
        });
        assert!(find_pending_root(gpu, base_client + 3).is_none());
        assert!(find_pending_root(gpu, base_client + 1).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn sync_gpu_timeout_on_queued_pending_next_advances_probe_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 201u64;
        let base_client = 0xc1d7_9a00u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);

        // P0..P2 untried orphaned pending roots.
        for i in 0..3u32 {
            let c = base_client + i;
            assert!(record_pending_root(gpu, c, owner_p, false));
            let idx = find_pending_root(gpu, c).unwrap();
            pending_roots()[idx].orphaned = true;
            pending_roots()[idx].deferred_retries = 0;
        }
        let p0_idx = find_pending_root(gpu, base_client).unwrap();
        let p1_idx = find_pending_root(gpu, base_client + 1).unwrap();
        let p2_idx = find_pending_root(gpu, base_client + 2).unwrap();

        let t0 = 62_000_000_000u64;
        set_test_deferred_root_now_ns(t0);

        // Case A: PendingNext targets P1, and mixed cursor is at P0. sync_gpu times out on P0
        // (a different root) -> probe_cursor must stay at P1.
        record_deferred_root_cooldown(gpu, Some(t0), Some(p0_idx), false);
        set_deferred_root_probe_cursor(gpu, p1_idx);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, p0_idx, 0, true);
            slot.followup_turn = FollowupTurn::PendingNext;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        let mut node = Node::default();
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(p1_idx),
            "sync_gpu timeout on P0 must leave queued PendingNext probe_cursor at P1"
        );
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, p1_idx);

        // Case B: Now both cursors point to P1. sync_gpu times out on P1 (the exact PendingNext
        // target) -> probe_cursor must advance to P2 so the next worker pass frees P2 instead of
        // sending a second FREE to P1.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(
            deferred_root_probe_cooldown_for(gpu).and_then(|cd| cd.probe_cursor),
            Some(p2_idx),
            "sync_gpu timeout on queued PendingNext target P1 must advance probe_cursor to P2"
        );

        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_pending_root(gpu, base_client + 2).is_none(),
            "queued PendingNext must move on to P2 after sync_gpu timed out on P1"
        );
        assert!(find_pending_root(gpu, base_client + 1).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
    }

    #[test]
    fn cutoff_followup_quota_open_handoff_wraps_within_overflow_before_pending() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 203u64;
        let owner_ovf = 204u64;
        let base_client = 0xc1d7_9c00u32;
        let base_ovf = 0xc1d7_9d00u32;
        let freed = [0u8; 24];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Pending slot 0 is an eligible orphaned pending root; quota is open (< 64 used).
        assert!(record_pending_root(gpu, base_client, owner_p, false));
        let p0_idx = find_pending_root(gpu, base_client).unwrap();
        pending_roots()[p0_idx].orphaned = true;
        pending_roots()[p0_idx].deferred_retries = 0;
        assert!(has_fresh_pending_root_slot(gpu));

        // Overflow slot 0 is an eligible orphaned overflow root; a later mirror slot is a live
        // (ineligible) mirror. `saved_overflow_cursor` points at the live mirror past slot 0.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: 0,
            object: base_ovf + 1,
            class: CLASS_ROOT,
            retired: None,
            ..EMPTY
        }));
        let live_mirror_idx = (0..mirror_hi())
            .find(|&i| table()[i].used && table()[i].client == base_ovf + 1)
            .unwrap();

        let t0 = 63_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, p0_idx, 0, true);
            slot.followup_turn = FollowupTurn::PendingNextIfQuotaFull;
            slot.overflow_cursor = Some(PENDING_ROOTS_CAP + live_mirror_idx);
            slot.consecutive_timeouts = 7;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Quota is open, so PendingNextIfQuotaFull cancels and must resolve the earlier eligible
        // overflow root in overflow order instead of wrapping from the live mirror into P0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, base_ovf).is_none(),
            "quota-open handoff must wrap within overflow and free earlier overflow root before pending"
        );
        assert!(
            find_pending_root(gpu, base_client).is_some(),
            "pending slot 0 must not be attempted ahead of the earlier eligible overflow root"
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn sync_gpu_timeout_on_queued_overflow_target_advances_overflow_cursor() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_p = 205u64;
        let owner_ovf = 206u64;
        let base_client = 0xc1d7_9e00u32;
        let base_ovf = 0xc1d7_9f00u32;
        let freed = [0u8; 24];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let one_ok = [(func::FREE, 0u32, &freed[..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Fill pending quota so OverflowAlternating stays active.
        for i in 0..MAX_PENDING_ROOTS_PER_GPU {
            let c = base_client + i as u32;
            assert!(record_pending_root(gpu, c, owner_p, false));
        }
        assert!(!has_fresh_pending_root_slot(gpu));

        // Add three untried orphaned overflow roots O0, O1, O2.
        for i in 0..3u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }
        let o0_pos = PENDING_ROOTS_CAP
            + (0..mirror_hi())
                .find(|&i| table()[i].used && table()[i].client == base_ovf)
                .unwrap();
        let o1_pos = PENDING_ROOTS_CAP
            + (0..mirror_hi())
                .find(|&i| table()[i].used && table()[i].client == base_ovf + 1)
                .unwrap();
        let o2_pos = PENDING_ROOTS_CAP
            + (0..mirror_hi())
                .find(|&i| table()[i].used && table()[i].client == base_ovf + 2)
                .unwrap();

        let t0 = 64_000_000_000u64;
        set_test_deferred_root_now_ns(t0);

        // Case A: OverflowAlternating targets O1, mixed cursor is at O0. sync_gpu times out on O0
        // (a different root) -> overflow_cursor must remain at O1.
        record_deferred_root_cooldown(gpu, Some(t0), Some(o0_pos), false);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, o0_pos, 0, true);
            slot.followup_turn = FollowupTurn::OverflowAlternating;
            slot.overflow_cursor = Some(o1_pos);
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        let mut node = Node::default();
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(
            deferred_root_retry_for(gpu).unwrap().overflow_cursor,
            Some(o1_pos),
            "sync_gpu timeout on O0 must leave queued overflow_cursor at O1"
        );
        assert_eq!(deferred_root_retry_for(gpu).unwrap().cursor, o1_pos);

        // Case B: Now both cursors point to O1. sync_gpu times out on O1 (the exact queued
        // overflow target) -> overflow_cursor must advance to O2 so the next worker pass frees O2.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let outcome = sync_gpu(&mut node, gpu);
                assert!(!outcome.released && outcome.timed_out);
            });
        });
        assert_eq!(
            deferred_root_retry_for(gpu).unwrap().overflow_cursor,
            Some(o2_pos),
            "sync_gpu timeout on queued overflow target O1 must advance overflow_cursor to O2"
        );

        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            find_retired_root(gpu, base_ovf + 2).is_none(),
            "queued OverflowAlternating must move on to O2 after sync_gpu timed out on O1"
        );
        assert!(find_retired_root(gpu, base_ovf + 1).is_some());

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_overflow_wrap_uses_current_table_bounds() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_ovf = 207u64;
        let base_ovf = 0xc1d7_a000u32;
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Populate 3 overflow roots so mirror_hi() >= 3, then remove the highest slot so
        // saved_cursor lies outside the current table bounds.
        for i in 0..3u32 {
            let c = base_ovf + i;
            assert!(add(Mirror {
                gpu,
                owner: owner_ovf,
                client: c,
                parent: 0,
                object: c,
                class: CLASS_ROOT,
                retired: Some(RetiredTree::next(gpu)),
                root_orphaned: true,
                root_deferred_retries: 0,
                ..EMPTY
            }));
        }
        let o0_idx = (0..mirror_hi())
            .find(|&i| table()[i].used && table()[i].client == base_ovf)
            .unwrap();
        let o1_idx = (0..mirror_hi())
            .find(|&i| table()[i].used && table()[i].client == base_ovf + 1)
            .unwrap();
        let o2_idx = (0..mirror_hi())
            .find(|&i| table()[i].used && table()[i].client == base_ovf + 2)
            .unwrap();
        assert_eq!(o0_idx, 0);
        assert_eq!(o1_idx, 1);
        assert_eq!(o2_idx, 2);

        // Peer GPU frees the highest mirror slot (slot 2), shrinking mirror_hi() to 2.
        clear_client_mirrors(base_ovf + 2);
        assert_eq!(mirror_hi(), 2);

        let t0 = 65_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, PENDING_ROOTS_CAP + o2_idx, 0, true);
            slot.followup_turn = FollowupTurn::OverflowFirst;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // OverflowFirst starts at normalized slot 0, times out on O0, and advances to O1.
        // Because it did not cross the current end of the overflow table (slot 1), it must NOT
        // falsely wrap the mixed cursor into pending (0).
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.overflow_cursor,
            Some(PENDING_ROOTS_CAP + o1_idx),
            "overflow_cursor should advance to slot 1"
        );
        assert_eq!(
            slot.cursor,
            PENDING_ROOTS_CAP + o1_idx,
            "mixed cursor must advance to slot 1 instead of falsely wrapping to pending"
        );
        assert!(
            !slot.mixed_wrapped_to_pending,
            "normalized sweep from slot 0 to slot 1 did not cross the overflow boundary"
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn cutoff_followup_overflow_free_shrink_uses_post_free_bounds() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_ovf = 208u64;
        let base_pending = 0xc1d8_0000u32;
        let base_ovf = 0xc1d8_a000u32;
        let freed = [0u8; 24];
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Case 1: Confirmed overflow FREE removes the mirror-table suffix (slot 1 root + slot 2
        // retired device of the same client), shrinking mirror_hi() from 3 to 1. The sweep must
        // report a mixed wrap so the queued PendingNext turn (timing out on P8) advances the mixed
        // cursor to P9 instead of leaving an out-of-range cursor that restarts at P0.
        for i in 0..10usize {
            pending_roots()[i] = PendingRoot {
                used: true,
                gpu,
                owner: owner_ovf,
                client: base_pending + i as u32,
                orphaned: true,
                from_free: false,
                deferred_retries: 0,
            };
        }
        assert!(has_fresh_pending_root_slot(gpu));

        // Mirror slot 0: another client's orphaned root (survives).
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        // Mirror slot 1: client 1's orphaned root; slot 2: client 1's retired device.
        let c1_retired = RetiredTree::next(gpu);
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: 0,
            object: base_ovf + 1,
            class: CLASS_ROOT,
            retired: Some(c1_retired),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: base_ovf + 1,
            object: base_ovf + 0x101,
            class: 0x0080,
            retired: Some(c1_retired),
            ..EMPTY
        }));
        assert_eq!(mirror_hi(), 3);

        let t0 = 66_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        set_deferred_root_probe_cursor(gpu, 8);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, PENDING_ROOTS_CAP + 1, 0, true);
            slot.followup_turn = FollowupTurn::OverflowFirst;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 (OverflowFirst): confirmed FREE on slot 1 drops slots 1 and 2 -> mirror_hi() == 1.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(mirror_hi(), 1);
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.overflow_cursor,
            Some(PENDING_ROOTS_CAP),
            "overflow_cursor must normalize to overflow slot 0 after tail removal"
        );
        assert_eq!(
            slot.cursor, 0,
            "mixed cursor must wrap into pending range when FREE removes overflow suffix"
        );
        assert!(
            slot.mixed_wrapped_to_pending,
            "removing the overflow suffix must record mixed_wrapped_to_pending"
        );

        // Pass 2 (PendingNext): timeout on P8 while quota is open must advance mixed cursor to P9.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.cursor, 9,
            "PendingNext timeout on P8 must advance wrapped mixed cursor to P9"
        );
        assert!(!slot.mixed_wrapped_to_pending);

        // Pass 3 (mixed sweep): resumes at P9 (not P0) and frees P9.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            !pending_roots()[9].used,
            "next mixed sweep must resume at P9 after PendingNext timeout on P8"
        );
        assert!(
            pending_roots()[0].used,
            "next mixed sweep must not restart at P0"
        );

        // Case 2: Confirmed overflow FREE shrinks mirror_hi() (4 -> 3) while the successor slot 2
        // survives -> keep successor slot 2 and do not wrap into pending.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let c1_retired = RetiredTree::next(gpu);
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: 0,
            object: base_ovf + 1,
            class: CLASS_ROOT,
            retired: Some(c1_retired),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 2,
            parent: 0,
            object: base_ovf + 2,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: base_ovf + 1,
            object: base_ovf + 0x102,
            class: 0x0080,
            retired: Some(c1_retired),
            ..EMPTY
        }));
        assert_eq!(mirror_hi(), 4);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, PENDING_ROOTS_CAP + 1, 0, true);
            slot.followup_turn = FollowupTurn::OverflowFirst;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(mirror_hi(), 3);
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.overflow_cursor,
            Some(PENDING_ROOTS_CAP + 2),
            "overflow_cursor must preserve surviving successor slot 2"
        );
        assert_eq!(
            slot.cursor,
            PENDING_ROOTS_CAP + 2,
            "mixed cursor must preserve surviving successor slot 2"
        );
        assert!(
            !slot.mixed_wrapped_to_pending,
            "surviving successor slot 2 must not falsely wrap into pending"
        );

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn mixed_cursor_after_last_pending_slot_and_all_sweep_tail_removal() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let gpu = 7;
        let owner_ovf = 209u64;
        let base_pending = 0xc1d9_0000u32;
        let base_ovf = 0xc1d9_a000u32;
        let freed = [0u8; 24];
        let one_ok = [(func::FREE, 0u32, &freed[..])];
        let one_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        let last_pending = PENDING_ROOTS_CAP - 1;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }

        // Case 1: OverflowFirst removes the mirror-table suffix (slots 1..=2), leaving slot 0
        // surviving (mirror_hi() == 1) and recording mixed_wrapped_to_pending. Then PendingNext
        // times out on the last pending slot (PENDING_ROOTS_CAP - 1) while quota is open.
        // The mixed cursor must advance to the first surviving overflow slot (PENDING_ROOTS_CAP)
        // while the pending-only probe cursor wraps to 0.
        for &slot_idx in &[0usize, last_pending] {
            pending_roots()[slot_idx] = PendingRoot {
                used: true,
                gpu,
                owner: owner_ovf,
                client: base_pending + slot_idx as u32,
                orphaned: true,
                from_free: false,
                deferred_retries: 0,
            };
        }
        assert!(has_fresh_pending_root_slot(gpu));

        // Mirror slot 0: surviving orphaned root.
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        // Mirror slot 1 + slot 2: client 1 orphaned root + retired device (tail suffix).
        let c1_retired = RetiredTree::next(gpu);
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: 0,
            object: base_ovf + 1,
            class: CLASS_ROOT,
            retired: Some(c1_retired),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: base_ovf + 1,
            object: base_ovf + 0x101,
            class: 0x0080,
            retired: Some(c1_retired),
            ..EMPTY
        }));
        assert_eq!(mirror_hi(), 3);

        let t0 = 67_000_000_000u64;
        set_test_deferred_root_now_ns(t0);
        set_deferred_root_probe_cursor(gpu, last_pending);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, PENDING_ROOTS_CAP + 1, 0, true);
            slot.followup_turn = FollowupTurn::OverflowFirst;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 (OverflowFirst): confirmed FREE on slot 1 drops slots 1 and 2 -> mirror_hi() == 1.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(mirror_hi(), 1);
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(slot.cursor, 0);
        assert!(slot.mixed_wrapped_to_pending);

        // Pass 2 (PendingNext): timeout on last pending slot (511) must advance mixed cursor to
        // PENDING_ROOTS_CAP (512, first surviving overflow slot) and wrap probe cursor to 0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.cursor, PENDING_ROOTS_CAP,
            "PendingNext on last pending slot must advance mixed cursor to first surviving overflow slot"
        );
        assert!(!slot.mixed_wrapped_to_pending);
        assert_eq!(
            deferred_root_probe_cursor(deferred_root_probe_cooldown_for(gpu)),
            0,
            "pending-only probe cursor must still wrap modulo PENDING_ROOTS_CAP"
        );

        // Pass 3 (mixed All sweep): frees the surviving overflow root at slot 0 ahead of P0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(
            mirror_hi(),
            0,
            "mixed sweep must free surviving overflow root before restarting pending slot 0"
        );
        assert!(
            pending_roots()[0].used,
            "pending slot 0 must not preempt the surviving overflow root"
        );
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.cursor, 0,
            "removing the final overflow root in All sweep must wrap cursor to 0"
        );

        // Case 2: Tail removal directly in an All sweep shrinks mirror_hi() from 3 to 1 and wraps
        // the mixed cursor cleanly to 0 instead of leaving an out-of-range cursor (PENDING_ROOTS_CAP + 2).
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
        pending_roots()[0] = PendingRoot {
            used: true,
            gpu,
            owner: owner_ovf,
            client: base_pending,
            orphaned: true,
            from_free: false,
            deferred_retries: 0,
        };
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf,
            parent: 0,
            object: base_ovf,
            class: CLASS_ROOT,
            retired: Some(RetiredTree::next(gpu)),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        let c1_retired = RetiredTree::next(gpu);
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: 0,
            object: base_ovf + 1,
            class: CLASS_ROOT,
            retired: Some(c1_retired),
            root_orphaned: true,
            root_deferred_retries: 0,
            ..EMPTY
        }));
        assert!(add(Mirror {
            gpu,
            owner: owner_ovf,
            client: base_ovf + 1,
            parent: base_ovf + 1,
            object: base_ovf + 0x101,
            class: 0x0080,
            retired: Some(c1_retired),
            ..EMPTY
        }));
        assert_eq!(mirror_hi(), 3);
        {
            let slots = unsafe { &mut *core::ptr::addr_of_mut!(DEFERRED_ROOT_RETRIES) };
            let mut slot = make_cutoff_followup_slot(gpu, PENDING_ROOTS_CAP + 1, 0, true);
            slot.followup_turn = FollowupTurn::Normal;
            slots[0] = slot;
        }
        DEFERRED_ROOT_RETRY_ARMED.store(true, core::sync::atomic::Ordering::Release);

        // Pass 1 (All sweep): confirmed FREE on overflow slot 1 drops slots 1 and 2 -> mirror_hi() == 1.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert_eq!(mirror_hi(), 1);
        let slot = deferred_root_retry_for(gpu).unwrap();
        assert_eq!(
            slot.cursor, 0,
            "tail removal in All sweep must wrap cursor to 0 instead of leaving an out-of-range cursor"
        );

        // Pass 2 (All sweep): resumes at pending slot 0 and frees it while leaving surviving overflow slot 0.
        crate::ga10x_gsp::with_test_rpc_replies(&one_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                assert!(retry_orphaned_roots_locked(None));
            });
        });
        assert!(
            !pending_roots()[0].used,
            "next All sweep pass must resume at pending slot 0 after tail-removal wrap"
        );
        assert_eq!(mirror_hi(), 1);

        set_test_deferred_root_now_ns(0);
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        for i in 0..4u32 {
            clear_client_mirrors(base_ovf + i);
        }
    }

    #[test]
    fn close_and_gpu_release_preserves_timeout_exclusion_and_reclaims_healthy_gpu() {
        use nv_rs_core::gpu::gsp_rpc::func;

        let _qguard = crate::gsp_bringup::test_quarantine_lock();
        let (domain, bus, slot) = (0u32, 0u8, 7u8);
        let gpu = ((domain & 0xffff) << 16) | ((bus as u32) << 8) | (slot as u32);
        let minor = 0u32;
        let owner_timeout = 141u64;
        let owner_healthy = 142u64;
        let client_timeout = 0xc1d9_1001;
        let client_healthy = 0xc1d9_1002;

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_timeout);
        clear_client_mirrors(client_healthy);

        let mut node = Node::new();
        let info = crate::rmapi_node::RmapiGpu {
            domain,
            bus,
            slot,
            function: 0,
            reserved: 0,
            vendor: 0x10de,
            device: 0x2204,
            irq: 0,
            bar0: 0x1000_0000,
            bar0_size: 0x0100_0000,
            bar1: 0x2000_0000,
            bar1_size: 0x1000_0000,
            bar2: 0x3000_0000,
            bar2_size: 0x0200_0000,
            subsystem_vendor: 0x10de,
            subsystem: 0x2204,
            revision: 0xa1,
            boot0: 0x1720_00a1,
            pci_class: 0x0300_00,
        };
        assert_eq!(
            unsafe { crate::rmapi_node::nv_rs_rmapi_gpu_add(&mut node as *mut Node, &info) },
            0
        );

        // Case 1: Last-open release after a root FREE timeout during close must NOT issue a
        // second synchronous FREE RPC in `sync_gpu`, and must keep deferred retry armed.
        // `with_test_rpc_replies` verifies exact RPC count: only the single close FREE RPC is sent.
        let freed_reply = [0u8; 24];
        node.gpu_open(minor).unwrap();
        assert!(record_pending_root(gpu, client_timeout, owner_timeout, false));
        let single_timeout = [(func::FREE, ST_TIMEOUT, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&single_timeout, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let freed = unsafe {
                    crate::rmapi_node::nv_rs_rmapi_close_and_gpu_release(
                        &mut node as *mut Node,
                        owner_timeout,
                        minor,
                    )
                };
                assert_eq!(freed, 0);
                assert!(
                    pending_roots()
                        .iter()
                        .any(|pr| pr.used && pr.gpu == gpu && pr.client == client_timeout && pr.orphaned),
                    "timed-out pending root must remain orphaned for deferred recovery"
                );
                assert!(
                    deferred_root_retry_for(gpu).is_some(),
                    "deferred root retry must stay armed after close timeout"
                );
            });
        });

        // Case 2: On a healthy GPU (no timeout during close), last-open release still runs
        // `sync_gpu` and reclaims orphaned pending roots.
        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        node.gpu_open(minor).unwrap();
        assert!(record_pending_root(gpu, client_healthy, owner_timeout, false));
        for pr in pending_roots().iter_mut() {
            if pr.used && pr.gpu == gpu && pr.client == client_healthy {
                pr.orphaned = true;
            }
        }
        let single_ok = [(func::FREE, 0u32, &freed_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&single_ok, |gsp| {
            ga10x::with_test_control_gpu(gpu, gsp, || {
                let freed = unsafe {
                    crate::rmapi_node::nv_rs_rmapi_close_and_gpu_release(
                        &mut node as *mut Node,
                        owner_healthy,
                        minor,
                    )
                };
                assert_eq!(freed, 0);
                assert!(
                    !pending_roots()
                        .iter()
                        .any(|pr| pr.used && pr.gpu == gpu && pr.client == client_healthy),
                    "healthy last-open release must reclaim orphaned pending root via sync_gpu"
                );
            });
        });

        clear_pending_roots_gpu(gpu);
        clear_all_deferred_root_retries();
        clear_sync_gpu_device_cursor(gpu);
        clear_client_mirrors(client_timeout);
        clear_client_mirrors(client_healthy);
    }
}
