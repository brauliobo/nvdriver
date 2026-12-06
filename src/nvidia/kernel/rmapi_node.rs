//! FFI of the RM API control node and the per-GPU device nodes
//! (`kernel-open/nvidia/rmapi_node.c`).
//!
//! The C side owns the character devices, copies user memory and serializes every call
//! below with one mutex, which stands in for the original's RM API lock. No user pointer is
//! dereferenced here. The state is a single `ControlNode` in storage the C side allocates.
//! Memory objects reach the kernel's page allocator through `memory_os::KernelOs`; nothing
//! on these paths touches a device.
/// The operating-system side of memory objects (`rmapi::memory::OsMemory`).
#[path = "rmapi_memory.rs"]
pub(crate) mod memory_os;

#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_engine::LiveEnginePool;
use core::{mem, ptr, slice};
pub(crate) use memory_os::KernelOs;
use nv_rs_abi::{CardInfo, PciInfo};
use nv_rs_core::inventory::CardInventory;
use nv_rs_core::rmapi::client::UserWrites;
use nv_rs_core::rmapi::gpu::{GpuFacts, PciBars};
use nv_rs_core::rmapi::node::{self, Call, ControlNode, FileRole, Step, ATTACH_REGISTERS};
use nv_rs_core::rmapi::server::Caller;
use nv_rs_core::rmapi::system::{Gpu, ESC_CHECK_VERSION_STR};

/// `0` means unbounded dynamic growth via the kernel `kvzalloc`/`kvfree` slab backend.
pub const MAX_CLIENTS: usize = 0;
pub const MAX_RESOURCES: usize = 0;
pub type Node = ControlNode<MAX_CLIENTS, MAX_RESOURCES, kernel_alloc::KernelAlloc>;
/// Largest escape block (the 32-entry `NV_ESC_CARD_INFO` reply is 2,304 bytes).
pub const TOP_MAX: usize = 16_384;
const EINVAL: i32 = -22;
/// Sentinel `owner` passed to `nv_rs_rmapi_close` during `nv_rs_rmapi_node_exit` to drop
/// all dynamic RM slabs and release kernel-heap storage before `kvfree(nv_rs_rmapi_state)`.
const CLOSE_SHUTDOWN_OWNER: u64 = u64::MAX;
/// Sentinel `owner` assigned to clients whose remote GSP `FREE` failed on file close so their
/// local memory objects and DMA mappings remain pinned until GSP confirms free or stops.
#[cfg(not(nv_rs_edu_guest))]
const RETAINED_GSP_OWNER: u64 = u64::MAX - 1;

/// Leaf mutex guard for kernel-side reads and writes of `GLOBAL_VERSION_STORE`.
pub(crate) struct VersionLockGuard;

impl VersionLockGuard {
    #[inline(always)]
    pub(crate) fn acquire() -> Self {
        #[cfg(not(test))]
        unsafe {
            unsafe extern "C" {
                fn nv_rs_version_lock();
            }
            nv_rs_version_lock();
        }
        Self
    }
}

impl Drop for VersionLockGuard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(not(test))]
        unsafe {
            unsafe extern "C" {
                fn nv_rs_version_unlock();
            }
            nv_rs_version_unlock();
        }
    }
}

#[inline(always)]
fn is_build_version_escape(escape: u32, top: &[u8]) -> bool {
    if escape != 0x2a || top.len() < 12 {
        return false;
    }
    let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
    matches!(
        cmd,
        nv_rs_core::rmapi::client::CMD_BUILD_VERSION
            | nv_rs_core::rmapi::client::CMD_BUILD_VERSION_V2
    )
}

mod kernel_alloc {
    use core::ffi::c_void;
    use core::mem::{self, MaybeUninit};
    use core::{ptr, slice};
    use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};

    unsafe extern "C" {
        fn nv_rs_rmapi_kvzalloc(size: usize) -> *mut c_void;
        fn nv_rs_rmapi_kvfree(ptr: *mut c_void);
    }

    const INITIAL_CAP: usize = 16;

    /// Growable kernel-heap array backed by `nv_rs_rmapi_kvzalloc`/`nv_rs_rmapi_kvfree`.
    /// Uses byte-wise volatile copies so LLVM never emits `memcpy`/`memset`/`memmove`
    /// GOT relocations or SIMD instructions.
    pub struct RmapiVec<T> {
        ptr: *mut T,
        len: usize,
        cap: usize,
    }

    // SAFETY: `ControlNode` is serialized by `nv_rs_rmapi_lock`, and `EMPTY` is an
    // immutable constant template with null pointers.
    unsafe impl<T: Send> Send for RmapiVec<T> {}
    unsafe impl<T: Sync> Sync for RmapiVec<T> {}

    impl<T> RmapiVec<T> {
        pub const fn new() -> Self {
            Self {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            }
        }

        #[inline]
        fn as_slice(&self) -> &[T] {
            if self.ptr.is_null() || self.len == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [T] {
            if self.ptr.is_null() || self.len == 0 {
                &mut []
            } else {
                unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
            }
        }

        #[inline(never)]
        fn reserve_one(&mut self) -> bool {
            if self.len < self.cap {
                return true;
            }
            let elem_size = mem::size_of::<T>();
            if elem_size == 0 {
                return false;
            }
            let new_cap = if self.cap == 0 {
                INITIAL_CAP
            } else {
                match self.cap.checked_mul(2) {
                    Some(c) => c,
                    None => return false,
                }
            };
            let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
                return false;
            };
            let new_raw = unsafe { nv_rs_rmapi_kvzalloc(new_bytes) };
            if new_raw.is_null() {
                return false;
            }
            if !self.ptr.is_null() && self.len > 0 {
                let old_bytes = self.len * elem_size;
                let src = self.ptr.cast::<MaybeUninit<u8>>();
                let dst = new_raw.cast::<MaybeUninit<u8>>();
                for i in 0..old_bytes {
                    unsafe {
                        ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                    }
                }
            }
            if !self.ptr.is_null() {
                unsafe { nv_rs_rmapi_kvfree(self.ptr.cast()) };
            }
            self.ptr = new_raw.cast::<T>();
            self.cap = new_cap;
            true
        }

        #[inline(never)]
        fn push_val(&mut self, value: T) -> Option<usize> {
            if !self.reserve_one() {
                return None;
            }
            let idx = self.len;
            let elem_size = mem::size_of::<T>();
            let src = ptr::addr_of!(value).cast::<MaybeUninit<u8>>();
            let dst = unsafe { self.ptr.add(idx) }.cast::<MaybeUninit<u8>>();
            for i in 0..elem_size {
                unsafe {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
            }
            mem::forget(value);
            self.len += 1;
            Some(idx)
        }
    }

    impl<T> Drop for RmapiVec<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { nv_rs_rmapi_kvfree(self.ptr.cast()) };
                self.ptr = ptr::null_mut();
            }
            self.len = 0;
            self.cap = 0;
        }
    }

    impl<T> SlotStorage<T> for RmapiVec<Option<T>> {
        const EMPTY: Self = Self::new();
        #[inline]
        fn as_slice(&self) -> &[Option<T>] {
            RmapiVec::as_slice(self)
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [Option<T>] {
            RmapiVec::as_mut_slice(self)
        }
        #[inline]
        fn push_none(&mut self) -> Option<usize> {
            self.push_val(None)
        }
    }

    impl<T> VecStorage<T> for RmapiVec<T> {
        const EMPTY: Self = Self::new();
        #[inline]
        fn as_slice(&self) -> &[T] {
            RmapiVec::as_slice(self)
        }
        #[inline]
        fn as_mut_slice(&mut self) -> &mut [T] {
            RmapiVec::as_mut_slice(self)
        }
        #[inline]
        fn clear(&mut self) {
            self.len = 0;
        }
        #[inline]
        fn try_push(&mut self, value: T) -> bool {
            self.push_val(value).is_some()
        }
    }

    pub struct KernelAlloc;

    impl RmAlloc for KernelAlloc {
        type Slots<T> = RmapiVec<Option<T>>;
        type Vec<T> = RmapiVec<T>;
    }
}

static EMPTY: Node = Node::new();
#[cfg(not(nv_rs_edu_guest))]
static mut LIVE_ENGINES: LiveEnginePool = LiveEnginePool::new();
#[cfg(not(nv_rs_edu_guest))]
static mut RMAPI_NODE_PTR: *mut Node = ptr::null_mut();

/// The facts of a GA10x GPU run by GSP-RM (`ga10x.rs`): the user video-memory range of its heap split and the UUID
/// GSP-RM reports (the UVM node finds GPUs by UUID). The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ga10x_facts(gpu_id: u32, base: u64, last: u64, uuid: Option<[u8; 16]>) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        if let Some(facts) = (*node_ptr).gpus.facts_mut(gpu_id) {
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion { base, last });
            if let Some(uuid) = uuid {
                facts.uuid = uuid;
            }
        }
    }
}

/// Updates `GpuFacts` and Linux `/sys/class/hwmon` from an active GSP-RM telemetry poll.
/// The caller holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ga10x_publish_telemetry(
    gpu_id: u32,
    temp_c: Option<u32>,
    power_mw: Option<u32>,
    gpc_khz: Option<u32>,
    mclk_khz: Option<u32>,
    gpu_util_pct: Option<u32>,
    mem_util_pct: Option<u32>,
    power_cap_mw: u32,
    temp_max_c: u32,
    temp_crit_c: u32,
) {
    unsafe {
        #[cfg(not(test))]
        unsafe extern "C" {
            fn nv_rs_hwmon_update_sample(
                gpu_id: u32,
                sample: *const nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
            );
            fn nv_rs_hwmon_set_limits(
                gpu_id: u32,
                power_cap_mw: u32,
                temp_max_c: u32,
                temp_crit_c: u32,
            );
            fn nv_rs_hwmon_mark_polled(gpu_id: u32);
        }
        if power_cap_mw != 0 || temp_max_c != 0 || temp_crit_c != 0 {
            #[cfg(not(test))]
            nv_rs_hwmon_set_limits(gpu_id, power_cap_mw, temp_max_c, temp_crit_c);
        }
        let sample = nv_rs_core::gpu::hwmon_telemetry::HwmonSample::from_optional_readings(
            temp_c,
            power_mw,
            gpc_khz,
            mclk_khz,
            gpu_util_pct,
            mem_util_pct,
        );
        if sample.valid_mask != 0 {
            #[cfg(not(test))]
            nv_rs_hwmon_update_sample(gpu_id, &sample);
        }
        #[cfg(not(test))]
        nv_rs_hwmon_mark_polled(gpu_id);
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let Some(f) = (*node_ptr).gpus.facts_mut(gpu_id) else {
            return;
        };
        if let Some(c) = temp_c {
            f.temp_celsius = c as i32;
        }
        if let Some(mw) = power_mw {
            f.live_power_mw = mw;
        }
        if let Some(khz) = gpc_khz {
            f.live_gpc_khz = khz;
        }
        if let Some(khz) = mclk_khz {
            f.live_mclk_khz = khz;
            f.live_mclk_observed = true;
        }
        if let Some(pct) = gpu_util_pct {
            f.live_gpu_util_pct = pct;
        }
        if let Some(pct) = mem_util_pct {
            f.live_mem_util_pct = pct;
        }
    }
}

/// Bytes of a GV100's video memory its BAR1 identity window maps from VRAM 0 (bar1_bringup's first 2 GiB - 2 MiB,
/// or what `extend_bar1_identity_map` extended it to); 0 without a window.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_bytes(gpu_id: u32) -> u64 {
    unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or(0, |e| {
                if e.bar1_identity_base == 0 {
                    0
                } else if e.bar1_ext_bytes != 0 {
                    e.bar1_ext_bytes
                } else {
                    0x7fe0_0000
                }
            })
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn pascal_userd_bar1_active(gpu_id: u32) -> bool {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|engine| engine.has_pascal_userd_bar1())
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn pascal_userd_offset(
    gpu_id: u32,
    address: u64,
    length: u64,
    block: u32,
) -> Option<u64> {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)?
            .pascal_userd_offset(address, length, block)
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_identity_base(gpu_id: u32) -> u64 {
    let eng = unsafe {
        (*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or(0, |e| e.bar1_identity_base)
    };
    if eng != 0 {
        eng
    } else {
        crate::gsp_bringup::gsp_bar1_identity_base(gpu_id)
    }
}

/// Returns the PCIe bus physical base of `gpu_id`'s BAR1 identity window
/// (`bar1_phys + bar1_identity_base`) for direct hardware PCIe BAR1 P2P mappings.
#[cfg(not(nv_rs_edu_guest))]
#[allow(dead_code)]
pub(crate) unsafe fn bar1_p2p_bus_base(gpu_id: u32) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let id_base = bar1_identity_base(gpu_id);
        if id_base == 0 {
            return None;
        }
        (&*ptr).gpus.bar1_phys(gpu_id)?.checked_add(id_base)
    }
}

/// Ensures the GV100 hardware PCIe P2P Mailbox is programmed between `local_gpu` and
/// `remote_gpu`, returning `local_gpu`'s 3-bit `peer_id` (0..7) for
/// `NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` PTEs.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn ensure_p2p_peer_id(local_gpu: u32, remote_gpu: u32) -> Option<u8> {
    unsafe {
        if local_gpu == 0 || remote_gpu == 0 || local_gpu == remote_gpu {
            return None;
        }
        let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
        if let Some(peer_id) = engines.peer_id_for(local_gpu, remote_gpu) {
            return Some(peer_id);
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(local_gpu)?;
        let bar1_a = gpus.bar1_phys(local_gpu)?;
        let bar0_b = gpus.bar0_phys(remote_gpu)?;
        let bar1_b = gpus.bar1_phys(remote_gpu)?;
        engines
            .setup_p2p_mailbox(local_gpu, bar0_a, bar1_a, remote_gpu, bar0_b, bar1_b)
            .map(|(peer_a, _)| peer_a)
    }
}

/// Returns `(peer_a_to_b, peer_b_to_a)` if the hardware PCIe P2P Mailbox is already
/// programmed between `gpu_a` and `gpu_b` (without allocating a new link).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn p2p_peer_ids(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let engines = &*ptr::addr_of!(LIVE_ENGINES);
        let pa = engines.peer_id_for(gpu_a, gpu_b)?;
        let pb = engines.peer_id_for(gpu_b, gpu_a)?;
        Some((pa, pb))
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn p2p_peer_ids(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Returns the number of ACTIVE NVLink 2.0 links from `gpu_a` to `gpu_b` (0 if PCIe-only).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn nvlink_link_count(gpu_a: u32, gpu_b: u32) -> u32 {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return 0;
        }
        (*ptr::addr_of!(LIVE_ENGINES))
            .nvlink_mask_between(gpu_a, gpu_b)
            .count_ones()
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn nvlink_link_count(_gpu_a: u32, _gpu_b: u32) -> u32 {
    0
}

/// Programs (or increments refcount on) the bidirectional GV100 hardware PCIe P2P Mailbox
/// between `gpu_a` and `gpu_b`, returning `(peer_a_to_b, peer_b_to_a)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn setup_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) -> Option<(u8, u8)> {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let gpus = &(&*ptr).gpus;
        let bar0_a = gpus.bar0_phys(gpu_a)?;
        let bar1_a = gpus.bar1_phys(gpu_a)?;
        let bar0_b = gpus.bar0_phys(gpu_b)?;
        let bar1_b = gpus.bar1_phys(gpu_b)?;
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn setup_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) -> Option<(u8, u8)> {
    None
}

/// Decrements refcount and tears down the GV100 hardware PCIe P2P Mailbox between
/// `gpu_a` and `gpu_b` when the last P2P object referencing the pair is destroyed.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(gpu_a: u32, gpu_b: u32) {
    unsafe {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).teardown_p2p_mailbox(gpu_a, gpu_b);
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn teardown_p2p_mailbox_pair(_gpu_a: u32, _gpu_b: u32) {}

/// Cross-node lookup of a GPU by its 16-byte UUID, returning `(minor, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_gpu_by_uuid(uuid: &[u8; 16]) -> Option<(u8, u32)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .gpus
            .find_by_uuid(uuid)
            .map(|(minor, gpu_id)| (minor as u8, gpu_id))
    }
}

/// Cross-node lookup of `gpu_id` by device-node `minor` number.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_id_of_minor(minor: u8) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr).gpus.gpu_id_of_minor(u32::from(minor))
    }
}

/// Returns the `NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_*` code for `minor` (0 if unknown).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gpu_arch_of_minor(minor: u8) -> u32 {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return 0;
        }
        let Some(gpu_id) = (&*ptr).gpus.gpu_id_of_minor(u32::from(minor)) else {
            return 0;
        };
        (&*ptr).gpus.facts(gpu_id).map_or(0, |f| f.arch()[0])
    }
}

/// Returns the allocation page size (in bytes) of a `0x40` video memory object.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_video_page_size(client: u32, handle: u32) -> Option<u64> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let obj = (&*ptr).classes.memory.find(client, handle)?;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::Video { page, .. } => Some(page),
            _ => None,
        }
    }
}

/// Whether the process calling into `/dev/nvidia-rs-uvm` may use the RM object
/// `(client, handle)` it names in a `uvm_rm_user_object_t` (`rmCtrlFd`, `hClient`, `hObject`).
/// The original dups that object through RM, so the RM dup share policy applies
/// (`Server::may_share`): the `/dev/nvidiactl` file behind `control_fd` owns the client, the
/// client was created by the calling process, the caller is admin, or the object was shared
/// with it. The caller holds the RM API node's lock (the UVM ioctl path takes it).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_may_use_rm_object(
    control_fd: i32,
    client: u32,
    handle: u32,
) -> nv_rs_abi::NvStatus {
    unsafe extern "C" {
        fn nv_rs_rmapi_os_ctl_fd_owner(descriptor: i32) -> u64;
        fn nv_rs_os_tgid() -> u32;
        fn nv_rs_os_capable_admin() -> bool;
    }
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        // 0: not a control-node descriptor of this process. Kernel-internal clients are
        // created with owner 0, so that must not compare equal to anything.
        let owner = match nv_rs_rmapi_os_ctl_fd_owner(control_fd) {
            0 => u64::MAX,
            owner => owner,
        };
        let caller = Caller {
            owner,
            pid: nv_rs_os_tgid(),
            admin: nv_rs_os_capable_admin(),
            gpu_access: 0,
            pinned: false,
        };
        match (&*ptr).server.may_share(&caller, client, handle) {
            Ok(()) => nv_rs_core::rmapi::status::OK,
            Err(st) => st,
        }
    }
}

/// Cross-node lookup of a `0x3e` sysmem or `0x40` video memory object for `/dev/nvidia-rs-uvm`.
/// Returns `(is_video, mem_gpu_id, token_or_vram_offset, size, pte_kind)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_memory(client: u32, handle: u32) -> Option<(bool, u32, u64, u64, u8)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let obj = (&*ptr).classes.memory.find(client, handle)?;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::System {
                pages,
                shared: false,
                ..
            }
            | nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => {
                Some((false, obj.gpu, pages, obj.size, 0))
            }
            nv_rs_core::rmapi::memory::Backing::Video {
                offset, pte_kind, ..
            } => Some((true, obj.gpu, offset, obj.size, pte_kind)),
            _ => None,
        }
    }
}

/// Returns `Entry::instance` for `(client, handle)` from `RMAPI_NODE_PTR` (e.g. display
/// channel instance for `nvidia_rs_modeset.ko` `modeset_gsp_bind_ctxdma`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_class_instance(client: u32, handle: u32) -> u32 {
    unsafe {
        if RMAPI_NODE_PTR.is_null() {
            return 0;
        }
        (&*RMAPI_NODE_PTR)
            .classes
            .find(client, handle)
            .map_or(0, |e| e.instance)
    }
}

/// Registers a `nvidia_rs_modeset.ko` VRAM scanout buffer in `RMAPI_NODE_PTR` so
/// `0x3d05`/`0x3d06` (`EXPORT_OBJECT_TO_FD`/`IMPORT_OBJECT_FROM_FD`) can share it with
/// Wayland/GBM clients. Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn register_modeset_video_mem(
    client: u32,
    device: u32,
    handle: u32,
    gpu_id: u32,
    offset: u64,
    bytes: u64,
    pte_kind: u8,
) -> u32 {
    unsafe {
        if RMAPI_NODE_PTR.is_null() {
            return 0x56;
        }
        (&mut *RMAPI_NODE_PTR)
            .register_external_video_memory(client, device, handle, gpu_id, offset, bytes, pte_kind)
            .0
    }
}

/// Registers an externally backed `0x71` (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`) `UserPages`
/// object (e.g. an imported PRIME DMA-BUF scatterlist) in `RMAPI_NODE_PTR` so `0x3d05` /
/// `0x3d06` (`EXPORT_OBJECT_TO_FD` / `IMPORT_OBJECT_FROM_FD`) share its backing and pin its
/// lifetime until the export FD and all imported RM handles are released.
///
/// Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_reg_ext_user_pages(
    client: u32,
    device: u32,
    handle: u32,
    gpu_id: u32,
    token: u64,
    bytes: u64,
) -> u32 {
    unsafe {
        if RMAPI_NODE_PTR.is_null() {
            return 0x56;
        }
        (&mut *RMAPI_NODE_PTR)
            .register_external_user_pages(client, device, handle, gpu_id, token, bytes)
            .0
    }
}

/// Returns `true` when `(client, handle)` is a physically contiguous `0x40` video allocation.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn is_video_memory_contiguous(client: u32, handle: u32) -> bool {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return false;
        }
        matches!(
            (&*ptr)
                .classes
                .memory
                .find(client, handle)
                .map(|o| o.backing),
            Some(nv_rs_core::rmapi::memory::Backing::Video { scatter_id: 0, .. })
        )
    }
}

/// Visits every physical sub-range of a `0x40` video memory object overlapping
/// `[start_off, start_off + length)` in a single O(S) pass over the scatter chain,
/// passing `(delta_from_start, phys_addr, chunk_len)` to `visit`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn visit_video_range(
    client: u32,
    handle: u32,
    start_off: u64,
    length: u64,
    visit: impl FnMut(u64, u64, u64) -> Result<(), nv_rs_abi::NvStatus>,
) -> Result<(), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let table = &(&*ptr).classes.memory;
        let Some(obj) = table.find(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT);
        };
        table.visit_video_range(&obj, start_off, length, visit)
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe extern "C" {
    fn nv_rs_current_tgid() -> u32;
    fn nv_rs_current_start_time() -> u64;
    fn nv_rs_current_nice() -> i32;
    fn nv_rs_current_uid() -> u32;
    fn nv_rs_current_comm(out: *mut u8, len: usize);
    fn nv_rs_current_has_desktop_cap() -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_capable_nice() -> bool;
}

/// Records a newly allocated `0xa06c` TSG in `gpu_nice` using the caller's active `Node` borrow
/// and returns its initial policy.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_tsg_alloc(
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    on_tsg_alloc_with_legacy_subdev(node, gpu_id, client, handle, engine_type, None)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn on_tsg_alloc_with_legacy_subdev(
    node: &mut Node,
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    let (pid, start_time, nice, uid, has_desktop_cap, mut comm) = unsafe {
        (
            nv_rs_current_tgid(),
            nv_rs_current_start_time(),
            nv_rs_current_nice(),
            nv_rs_current_uid(),
            nv_rs_current_has_desktop_cap(),
            [0u8; 16],
        )
    };
    unsafe { nv_rs_current_comm(comm.as_mut_ptr(), comm.len()) };
    let subdev = node
        .classes
        .first_subdevice_for_gpu(client, Some(gpu_id))
        .or_else(|| crate::gsp_route::subdevice_of_for_gpu(client, gpu_id))
        .or_else(|| match legacy_subdevices {
            Some(subs) => subs
                .iter()
                .find(|&&(c, h)| c == client && h != 0)
                .map(|&(_, h)| h),
            None => crate::gsp_bringup::subdevice_of_for_gpu(client, gpu_id),
        })
        .unwrap_or(0);
    node.gpu_nice.register_tsg(
        pid,
        start_time,
        uid,
        &comm,
        has_desktop_cap,
        nice,
        gpu_id,
        client,
        handle,
        subdev,
        engine_type,
    )
}

/// Records a newly allocated `0xa06c` TSG in `gpu_nice` and returns its initial policy.
///
/// When called from a context already borrowing an active legacy `GspRpcSession`, pass
/// `Some(&session.subdevices)` in `legacy_subdevices` so subdevice resolution never re-borrows
/// `GSP_SESSIONS`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_tsg_alloc(
    gpu_id: u32,
    client: u32,
    handle: u32,
    engine_type: u32,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<nv_rs_core::gpu_nice::TsgSchedulePolicy> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_tsg_alloc_with_legacy_subdev(
            &mut *ptr,
            gpu_id,
            client,
            handle,
            engine_type,
            legacy_subdevices,
        )
    }
}

/// Records whether `(client, tsg_handle)` supports per-channel `0x2080_1210` preemption writes.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_tsg_channel_preempt_supported(
    client: u32,
    tsg_handle: u32,
    supported: bool,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .set_tsg_channel_preempt_supported(client, tsg_handle, supported);
        }
    }
}

/// Confirms an allocation-time scheduling apply on `(client, tsg_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_tsg_confirmed(
    client: u32,
    tsg_handle: u32,
    policy: nv_rs_core::gpu_nice::TsgSchedulePolicy,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .confirm_tsg_applied(client, tsg_handle, policy);
        }
    }
}

/// Attaches a channel handle to its parent TSG using an active `&mut GpuNiceTable` borrow.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_channel_alloc(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    tsg_handle: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    gpu_nice.attach_channel(client, tsg_handle, channel_handle, is_compute_heavy)
}

/// Attaches a channel handle to its parent TSG in `gpu_nice`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_channel_alloc(
    client: u32,
    tsg_handle: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_channel_alloc(
            &mut (&mut *ptr).gpu_nice,
            client,
            tsg_handle,
            channel_handle,
            is_compute_heavy,
        )
    }
}

/// Marks a channel (resolved via its handle) as owning a GR object (and compute-heavy when
/// `is_compute_heavy` is `true`) on GR/compute object allocation.
///
/// When called from a context already borrowing an active legacy `GspRpcSession`, pass
/// `Some(&session.subdevices)` in `legacy_subdevices` so subdevice validation/resolution never
/// re-borrows `GSP_SESSIONS`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_gr_object_alloc(
    client: u32,
    channel_handle: u32,
    is_compute_heavy: bool,
    legacy_subdevices: Option<&[(u32, u32)]>,
) -> Option<(u32, u32, nv_rs_core::gpu_nice::TsgSchedulePolicy)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        let (mut subdev, chan, pol) = (&mut *ptr).gpu_nice.attach_channel_by_handle(
            client,
            channel_handle,
            is_compute_heavy,
        )?;
        if let Some((gpu_id, tsg_handle)) = (&*ptr).gpu_nice.tsg_for_channel(client, channel_handle)
        {
            let subdev_live = subdev != 0
                && ((&*ptr).classes.find(client, subdev).is_some_and(|e| {
                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice && e.gpu_id == gpu_id
                }) || crate::gsp_route::is_live_subdevice(client, gpu_id, subdev)
                    || match legacy_subdevices {
                        Some(subs) => subs.iter().any(|&(c, h)| c == client && h == subdev),
                        None => crate::gsp_bringup::is_live_subdevice(client, gpu_id, subdev),
                    });
            if !subdev_live {
                let resolved = (&*ptr)
                    .classes
                    .first_subdevice_for_gpu(client, Some(gpu_id))
                    .or_else(|| crate::gsp_route::subdevice_of_for_gpu(client, gpu_id))
                    .or_else(|| match legacy_subdevices {
                        Some(subs) => subs
                            .iter()
                            .find(|&&(c, h)| c == client && h != 0)
                            .map(|&(_, h)| h),
                        None => crate::gsp_bringup::subdevice_of_for_gpu(client, gpu_id),
                    })
                    .filter(|&s| s != 0)
                    .unwrap_or(0);
                (&mut *ptr)
                    .gpu_nice
                    .set_tsg_subdevice(client, tsg_handle, resolved);
                subdev = resolved;
            }
        }
        Some((subdev, chan, pol))
    }
}

/// Queries tracked preemption state for `(client, channel_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_channel_preempt_state(
    client: u32,
    channel_handle: u32,
) -> Option<nv_rs_core::gpu_nice::ChannelPreemptState> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .gpu_nice
            .channel_preempt_state(client, channel_handle)
    }
}

/// Records the outcome of allocation-time `0x2080_1210` on `(client, channel_handle)`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_channel_preempt_result(
    client: u32,
    channel_handle: u32,
    gfx_result: Option<
        nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>,
    >,
    compute_result: Option<
        nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>,
    >,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.record_channel_preempt_result(
                client,
                channel_handle,
                gfx_result,
                compute_result,
            );
        }
    }
}

/// Records observed preemption modes from a successful userspace `0x2080_1210` ioctl.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_observe_channel_preempt_ioctl(
    client: u32,
    channel_handle: u32,
    gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.observe_channel_preempt_ioctl(
                client,
                channel_handle,
                gfx,
                compute,
            );
        }
    }
}

/// Returns `true` if the current unprivileged caller is an admin-trusted desktop compositor
/// eligible for `HIGH` interleave under `gpu_desktop_boost`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_can_unpriv_high_interleave(gpu_nice: &nv_rs_core::gpu_nice::GpuNiceTable) -> bool {
    let pid = unsafe { nv_rs_current_tgid() };
    let start_time = unsafe { nv_rs_current_start_time() };
    gpu_nice.can_unpriv_high_interleave(pid, start_time)
}

/// Returns `true` if the current unprivileged caller is an admin-trusted desktop compositor
/// eligible for `HIGH` interleave under `gpu_desktop_boost`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_can_unpriv_high_interleave() -> bool {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return false;
        }
        on_can_unpriv_high_interleave(&(&*ptr).gpu_nice)
    }
}

/// Evaluates a userspace `SET_INTERLEAVE_LEVEL` (`0xa06c0107`/`0xa06f0109`) request.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_interleave_request(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    client: u32,
    handle: u32,
    requested_level: u32,
    privileged: bool,
) -> Option<u32> {
    let lvl = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(requested_level)?;
    let pid = unsafe { nv_rs_current_tgid() };
    let start_time = unsafe { nv_rs_current_start_time() };
    let uid = unsafe { nv_rs_current_uid() };
    let nice = unsafe { nv_rs_current_nice() };
    let has_desktop_cap = unsafe { nv_rs_current_has_desktop_cap() };
    let mut comm = [0u8; 16];
    unsafe { nv_rs_current_comm(comm.as_mut_ptr(), comm.len()) };
    let _ = gpu_nice.update_linux_nice_with_sample(
        pid,
        start_time,
        Some(uid),
        nice,
        Some(&comm),
        Some(has_desktop_cap),
    );
    let effective =
        gpu_nice.evaluate_interleave_request(pid, start_time, client, handle, lvl, privileged);
    Some(effective as u32)
}

/// Reconciles tracked TSG policy after a successful direct `SET_INTERLEAVE_LEVEL` GSP RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_interleave_write(client: u32, handle: u32, written_level: u32) {
    let Some(lvl) = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(written_level) else {
        return;
    };
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .reconcile_direct_interleave_write(client, handle, lvl);
        }
    }
}

/// Invalidates tracked TSG policy after an ambiguous/timed-out direct `SET_INTERLEAVE_LEVEL` RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_interleave_unknown(
    client: u32,
    handle: u32,
    attempted_level: u32,
) {
    let attempted = nv_rs_core::gpu_nice::InterleaveLevel::from_u32(attempted_level);
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .invalidate_tsg_by_obj(client, handle, attempted);
        }
    }
}

/// Reconciles tracked TSG policy after a successful direct `SET_TIMESLICE` GSP RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_timeslice_write(client: u32, handle: u32, written_us: u64) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .reconcile_direct_timeslice_write(client, handle, written_us);
        }
    }
}

/// Invalidates tracked TSG policy after an ambiguous/timed-out direct `SET_TIMESLICE` RPC.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_direct_timeslice_unknown(client: u32, handle: u32, attempted_us: u64) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.invalidate_tsg_timeslice_by_obj(
                client,
                handle,
                Some(attempted_us),
            );
        }
    }
}

/// Evaluates a userspace `SET_INTERLEAVE_LEVEL` (`0xa06c0107`/`0xa06f0109`) request on GSP-RM.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and no `&mut Node` borrow is currently active.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn on_gsp_interleave_request(
    client: u32,
    handle: u32,
    requested_level: u32,
    privileged: bool,
) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        on_interleave_request(
            &mut (&mut *ptr).gpu_nice,
            client,
            handle,
            requested_level,
            privileged,
        )
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn on_gsp_legacy_object_alloc_in<
    const C: usize,
    const R: usize,
    A: nv_rs_core::rmapi::slab::RmAlloc,
>(
    node: &mut nv_rs_core::rmapi::node::ControlNode<C, R, A>,
    gpu_id: u32,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
) {
    if client == 0 || object == 0 || object == client {
        return;
    }
    node.server.record_client_gpu(client, gpu_id);
    // Classes mirrored into `ControlNode` by `mirror_alloc`, `mirror_gsp_placeholder`,
    // or `mirror_dup` (`class == 0`) right after `forward_escape_with_gpu` returns are
    // inserted into both `server` and `classes` by `ControlNode` itself. Pre-inserting
    // a raw `classes` entry here would cause `ControlNode::subdevice()` (`0x2080`) or
    // `mirror_dup` (`0x90f1` `Kind::VaSpace`) to collide with a `Kind::BinaryApi` entry.
    // GSP-only `DUP_OBJECT` handles that `ControlNode` did not mirror are recorded right
    // after `execute_full` via `record_gsp_dup_routing_if_unmirrored`.
    let mirrored_by_control_node = class == 0
        || matches!(
            class,
            0x80 | 0x2080
                | 0x90f1
                | 0xc361
                | 0xc461
                | 0xc561
                | 0xc661
                | 0xc761
                | 0x90e6
                | 0xde
                | 0xa06c
                | 0x9067
                | 0xc36f
                | 0xc46f
                | 0xc56f
                | 0xc76f
                | 0xc86f
                | 0xc96f
                | 0xca6f
                | 0xcb6f
        )
        || (matches!(class, 0x05 | 0x79) && node.server.object(client, parent).is_some());
    if mirrored_by_control_node
        || node.server.object(client, object).is_some()
        || node.classes.find(client, object).is_some()
    {
        return;
    }
    let _ = node.classes.insert_entry(nv_rs_core::rmapi::gpu::Entry {
        client,
        handle: object,
        parent,
        kind: nv_rs_core::rmapi::gpu::Kind::BinaryApi,
        gpu_id,
        instance: class,
        cache_instance: None,
        watchdog: nv_rs_core::rmapi::providers::kernel_rc::Requests::default(),
        va_mode: 0,
        va_plain: false,
        dma_offset: 0,
        dma_limit: 0,
        default_pdb: None,
        default_space_id: 0,
        ctxdma_flags: 0,
        ctxdma_offset: 0,
        ctxdma_limit: 0,
        is_notifier: false,
    });
}

#[cfg(not(nv_rs_edu_guest))]
fn record_gsp_dup_routing_if_unmirrored<
    const C: usize,
    const R: usize,
    A: nv_rs_core::rmapi::slab::RmAlloc,
>(
    node: &mut nv_rs_core::rmapi::node::ControlNode<C, R, A>,
    gpu_id: u32,
    client: u32,
    parent: u32,
    object: u32,
) {
    if client == 0 || object == 0 || object == client {
        return;
    }
    node.server.record_client_gpu(client, gpu_id);
    if node.server.object(client, object).is_some() || node.classes.find(client, object).is_some() {
        return;
    }
    let _ = node.classes.insert_entry(nv_rs_core::rmapi::gpu::Entry {
        client,
        handle: object,
        parent,
        kind: nv_rs_core::rmapi::gpu::Kind::BinaryApi,
        gpu_id,
        instance: 0,
        cache_instance: None,
        watchdog: nv_rs_core::rmapi::providers::kernel_rc::Requests::default(),
        va_mode: 0,
        va_plain: false,
        dma_offset: 0,
        dma_limit: 0,
        default_pdb: None,
        default_space_id: 0,
        ctxdma_flags: 0,
        ctxdma_offset: 0,
        ctxdma_limit: 0,
        is_notifier: false,
    });
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_legacy_object_alloc(
    gpu_id: u32,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            on_gsp_legacy_object_alloc_in(&mut *ptr, gpu_id, client, parent, object, class);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_object_free(client: u32, object: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).free_native_subtree(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                client,
                object,
            );
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_sync_failed(client: u32, tsg_handle: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.mark_tsg_needs_sync(client, tsg_handle);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_sync_partial_unknown(
    client: u32,
    tsg_handle: u32,
    policy: nv_rs_core::gpu_nice::TsgSchedulePolicy,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .mark_tsg_partial_unknown(client, tsg_handle, policy);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_object_free_pending(client: u32, object: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr)
                .gpu_nice
                .mark_object_free_pending(client, object);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_client_free_pending(client: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.mark_client_free_pending(client);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn on_gsp_gpu_teardown(gpu_id: u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            (&mut *ptr).gpu_nice.remove_gpu(gpu_id);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn drain_pending_gpu_nice_sync() {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if !ptr.is_null() {
            drain_gpu_nice_sync(ptr);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn sync_gpu_nice_interleave_fallbacks(node: &mut Node) {
    let channels = &node.classes.channels;
    node.gpu_nice
        .sync_interleave_fallbacks(|client, handle, gpu| {
            !crate::ga10x::is_ga10x(gpu)
                && !crate::gsp_bringup::has_session_for(gpu)
                && channels.group(client, handle).is_some_and(|g| {
                    g.in_use && channels.runlist_interleave_fallback(gpu, g.runlist)
                })
        });
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn drain_gpu_nice_sync_node(node: &mut Node) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let mut cursor = node.gpu_nice.drain_cursor();
    let mut remaining = nv_rs_core::gpu_nice::MAX_TRACKED_TSGS;
    let mut timed_out_gpus = [0u32; nv_rs_core::rmapi::client::MAX_GPUS];
    let mut timed_out_count = 0usize;
    let mut next_cursor: Option<usize> = None;
    while let Some((slot, mut action)) =
        node.gpu_nice
            .pop_next_sync_circular(&mut cursor, &mut remaining, |gid| {
                !timed_out_gpus[..timed_out_count].contains(&gid)
            })
    {
        let subdev_live = action.subdevice_handle != 0
            && (node
                .classes
                .find(action.client, action.subdevice_handle)
                .is_some_and(|e| {
                    e.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice && e.gpu_id == action.gpu_id
                })
                || crate::gsp_route::is_live_subdevice(
                    action.client,
                    action.gpu_id,
                    action.subdevice_handle,
                )
                || crate::gsp_bringup::is_live_subdevice(
                    action.client,
                    action.gpu_id,
                    action.subdevice_handle,
                ));
        if !subdev_live {
            let resolved = node
                .classes
                .first_subdevice_for_gpu(action.client, Some(action.gpu_id))
                .or_else(|| crate::gsp_route::subdevice_of_for_gpu(action.client, action.gpu_id))
                .or_else(|| crate::gsp_bringup::subdevice_of_for_gpu(action.client, action.gpu_id))
                .filter(|&s| s != 0)
                .unwrap_or(0);
            action.subdevice_handle = resolved;
            node.gpu_nice
                .set_tsg_subdevice(action.client, action.handle, resolved);
        }
        let (sched_outcome, preempt_outcome, channels_ok, timed_out) =
            if crate::ga10x::is_ga10x(action.gpu_id) {
                crate::gsp_route::apply_gpu_nice_sync(&action)
            } else if crate::gsp_bringup::has_session_for(action.gpu_id) {
                crate::gsp_bringup::apply_gpu_nice_sync(&mut node.gpu_nice, &action)
            } else {
                let mut local_timed_out = false;
                let sched_outcome = if action.sched_now {
                    let classes = &mut node.classes;
                    let mut os = KernelOs;
                    let (st_sched, il_mode) = unsafe {
                        classes.channels.set_scheduling_report_with_memory(
                            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                            &mut classes.memory,
                            &mut os,
                            action.client,
                            action.handle,
                            action.policy.timeslice_us,
                            action.policy.interleave as u8,
                        )
                    };
                    if st_sched == nv_rs_core::rmapi::status::OK {
                        if il_mode
                            == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback
                        {
                            SchedSyncOutcome::AppliedUnweightedFallback
                        } else {
                            SchedSyncOutcome::Applied
                        }
                    } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                        local_timed_out = true;
                        SchedSyncOutcome::PartialUnknown
                    } else {
                        SchedSyncOutcome::UnchangedFailed
                    }
                } else {
                    SchedSyncOutcome::Applied
                };
                let preempt_outcome = if action.preempt_now {
                    if !matches!(
                        sched_outcome,
                        SchedSyncOutcome::Applied | SchedSyncOutcome::AppliedUnweightedFallback
                    ) {
                        PreemptSyncOutcome::Rejected
                    } else {
                        let mut pr = [0u8; 8];
                        if action.preempt_wait {
                            pr[0] = 1; // bWait = NV_TRUE
                            pr[1] = 1; // bManualTimeout = NV_TRUE
                            let t = 5_000u32.to_le_bytes();
                            pr[4] = t[0];
                            pr[5] = t[1];
                            pr[6] = t[2];
                            pr[7] = t[3];
                        }
                        let st_pre = unsafe {
                            node.classes.channels.preempt(
                                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                action.client,
                                action.handle,
                                &pr,
                            )
                        };
                        if st_pre == nv_rs_core::rmapi::status::OK {
                            PreemptSyncOutcome::Applied
                        } else if st_pre == nv_rs_abi::NvStatus(0x65) {
                            local_timed_out = true;
                            PreemptSyncOutcome::AmbiguousTimeout
                        } else {
                            PreemptSyncOutcome::Rejected
                        }
                    }
                } else {
                    PreemptSyncOutcome::Applied
                };
                (sched_outcome, preempt_outcome, true, local_timed_out)
            };
        node.gpu_nice
            .finish_tsg_sync_result(&action, sched_outcome, preempt_outcome, channels_ok);
        if timed_out {
            if next_cursor.is_none() {
                next_cursor = Some((slot + 1) % nv_rs_core::gpu_nice::MAX_TRACKED_TSGS);
            }
            if timed_out_count < timed_out_gpus.len()
                && !timed_out_gpus[..timed_out_count].contains(&action.gpu_id)
            {
                timed_out_gpus[timed_out_count] = action.gpu_id;
                timed_out_count += 1;
            }
        }
    }
    node.gpu_nice.set_drain_cursor(next_cursor.unwrap_or(0));
    sync_gpu_nice_interleave_fallbacks(node);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn drain_gpu_nice_sync(node: *mut Node) {
    unsafe {
        if !valid(node) {
            return;
        }
        drain_gpu_nice_sync_node(&mut *node);
    }
}

/// Resolves a `0x2` `ContextDma` or direct memory handle to `(is_ctxdma, is_video, gpu_id, token_or_vram, offset, size, contiguous)`.
/// Returns `Err(NOT_SUPPORTED)` for scattered video memory (`scatter_id != 0`), matching `channel.rs::notifier`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_context_dma_or_memory(
    client: u32,
    handle: u32,
) -> Result<Option<(bool, bool, u32, u64, u64, u64, bool)>, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || handle == 0 {
            return Ok(None);
        }
        let node = &*ptr;
        let (is_ctxdma, mem_handle, dma_offset, dma_limit) =
            if let Some(entry) = node.classes.find(client, handle) {
                if entry.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma && entry.instance != 0 {
                    (true, entry.instance, entry.dma_offset, entry.dma_limit)
                } else {
                    (false, handle, 0u64, 0u64)
                }
            } else {
                (false, handle, 0u64, 0u64)
            };
        let Some(obj) = node.classes.memory.find(client, mem_handle) else {
            return Ok(None);
        };
        let avail = obj.size.saturating_sub(dma_offset);
        let len = if dma_limit != 0 {
            dma_limit.saturating_add(1).min(avail)
        } else {
            avail
        };
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::System { shared: true, .. } => {
                Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT)
            }
            nv_rs_core::rmapi::memory::Backing::System {
                pages,
                contiguous,
                shared: false,
                ..
            } => Ok(Some((
                is_ctxdma, false, obj.gpu, pages, dma_offset, len, contiguous,
            ))),
            nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => Ok(Some((
                is_ctxdma, false, obj.gpu, pages, dma_offset, len, false,
            ))),
            nv_rs_core::rmapi::memory::Backing::Video {
                offset, scatter_id, ..
            } => {
                if scatter_id != 0 {
                    return Err(nv_rs_core::rmapi::status::NOT_SUPPORTED);
                }
                Ok(Some((
                    is_ctxdma,
                    true,
                    obj.gpu,
                    offset.saturating_add(dma_offset),
                    0,
                    len,
                    true,
                )))
            }
            _ => Ok(None),
        }
    }
}

/// Resolves a channel USERD memory handle at byte `offset` to `(is_video, gpu_id, token_or_phys, mem_size)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_channel_userd(
    client: u32,
    handle: u32,
    offset: u64,
) -> Result<Option<(bool, u32, u64, u64)>, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || handle == 0 {
            return Ok(None);
        }
        let node = &*ptr;
        let Some(obj) = node.classes.memory.find(client, handle) else {
            return Ok(None);
        };
        if (offset & 0x1ff) != 0 || offset.checked_add(512).is_none_or(|end| end > obj.size) {
            return Err(nv_rs_core::rmapi::status::INVALID_ADDRESS);
        }
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::System { shared: true, .. } => {
                Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT)
            }
            nv_rs_core::rmapi::memory::Backing::System {
                pages,
                shared: false,
                ..
            }
            | nv_rs_core::rmapi::memory::Backing::UserPages { pages, .. } => {
                Ok(Some((false, obj.gpu, pages, obj.size)))
            }
            nv_rs_core::rmapi::memory::Backing::Video { .. } => {
                let Some((phys, seg_avail)) = node.classes.memory.video_phys_at(&obj, offset)
                else {
                    return Err(nv_rs_core::rmapi::status::INVALID_ADDRESS);
                };
                if seg_avail < 512 {
                    return Err(nv_rs_core::rmapi::status::INVALID_ADDRESS);
                }
                Ok(Some((true, obj.gpu, phys, obj.size)))
            }
            _ => Err(nv_rs_core::rmapi::status::INVALID_ADDRESS),
        }
    }
}

/// Resolves and pins a memory backing `(gpu, size, backing)` for GSP channel lifetime.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn pin_channel_memory(
    client: u32,
    handle: u32,
) -> Option<(u32, u64, nv_rs_core::rmapi::memory::Backing)> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || handle == 0 {
            return None;
        }
        let node = &mut *ptr;
        let mem_handle = if let Some(entry) = node.classes.find(client, handle) {
            if entry.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma && entry.instance != 0 {
                entry.instance
            } else {
                handle
            }
        } else {
            handle
        };
        let obj = node.classes.memory.find(client, mem_handle)?;
        if !node.classes.memory.pin_export(obj.gpu, obj.backing) {
            return None;
        }
        Some((obj.gpu, obj.size, obj.backing))
    }
}

/// Unpins a GSP channel memory backing and releases its OS/scatter resources when no ref remains.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn unpin_channel_memory(
    gpu: u32,
    size: u64,
    backing: nv_rs_core::rmapi::memory::Backing,
) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return;
        }
        let node = &mut *ptr;
        node.classes.memory.unpin_export(gpu, backing);
        if !node.classes.memory.has_backing_ref(gpu, backing) {
            node.classes.memory.release_video_scatter(backing);
            let tmp = nv_rs_core::rmapi::memory::Object {
                client: 0,
                handle: 0,
                gpu,
                size,
                backing,
                p2p: 0,
                duped: false,
            };
            nv_rs_core::rmapi::memory::release(&tmp, &mut KernelOs);
        }
    }
}

/// Returns the first `Subdevice` handle belonging to `(client, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_first_subdevice(client: u32, gpu_id: u32) -> Option<u32> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return None;
        }
        (&*ptr)
            .classes
            .first_subdevice_for_gpu(client, Some(gpu_id))
    }
}
/// Commits or revokes the UVM page directory on an externally owned `0x90f1` VA space.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
) -> nv_rs_abi::NvStatus {
    unsafe { set_vaspace_page_directory_full(client, handle, root_phys, 512, true) }
}

/// Commits or revokes an externally owned `0x90f1` VA space page directory with explicit
/// entry count and aperture (`sysmem = true` for coherent system memory, `false` for vidmem).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    client: u32,
    handle: u32,
    root_phys: Option<u64>,
    entries: u32,
    sysmem: bool,
) -> nv_rs_abi::NvStatus {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        let dir = root_phys.map(|address| nv_rs_core::rmapi::channel::PageDir {
            address,
            entries,
            sysmem,
        });
        // on a GA10x GPU GSP-RM binds channels to the directory: an UNSET there first (the tree stays while GSP-RM may
        // still use it), a SET after the local commit
        if root_phys.is_none() {
            if let Some(st) = crate::gsp_route::ga10x_page_directory(client, handle, None, sysmem) {
                if st != 0 {
                    return nv_rs_abi::NvStatus(st);
                }
            }
        }
        let previous = (&*ptr).classes.page_directory(client, handle);
        let st = (&mut *ptr).classes.set_page_directory(client, handle, dir);
        if st == nv_rs_core::rmapi::status::OK && root_phys.is_some() {
            if let Some(gsp) =
                crate::gsp_route::ga10x_page_directory(client, handle, root_phys, sysmem)
            {
                if gsp != 0 {
                    // GSP-RM did not bind it: the space keeps what it had, and the caller sends no UNSET for it
                    let _ = (&mut *ptr)
                        .classes
                        .set_page_directory(client, handle, previous);
                }
                return nv_rs_abi::NvStatus(gsp);
            }
        }
        st
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn set_vaspace_page_directory_full(
    _client: u32,
    _handle: u32,
    _root_phys: Option<u64>,
    _entries: u32,
    _sysmem: bool,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

/// Cross-node lookup of a `0xc36f` channel object for `/dev/nvidia-rs-uvm`.
/// Returns `Ok((runlist_id, group_id, chid, inst_addr, gr_ctx_vram, gr_ctx_size))` or an
/// RM error status (e.g. `INVALID_CHANNEL`, `NV_ERR_TIMEOUT` on pending CE retirement).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn lookup_channel(
    client: u32,
    handle: u32,
) -> Result<(u32, u32, u32, u64, u64, u64), nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let node = &*ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        let (ctx_vram, ctx_size) = if info.runlist == 0 {
            match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                Some(eng) => {
                    eng.gr_context_buffer_for_group(info.group_id, &node.classes.channels)?
                }
                None => (0, 0),
            }
        } else {
            (0, 0)
        };
        Ok((
            info.runlist,
            info.group_id,
            info.id,
            info.instance.address,
            ctx_vram,
            ctx_size,
        ))
    }
}

/// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
/// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn global_ctx_buffers_phys(gpu_id: u32) -> [(u64, u64, u64); 3] {
    unsafe {
        (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .map_or([(0, 0, 0); 3], |eng| eng.global_ctx_buffers_phys())
    }
}

/// Resolves the GPU id of a channel object without mutating its context-bound state.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn channel_gpu_id(client: u32, handle: u32) -> Result<u32, nv_rs_abi::NvStatus> {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let Some(info) = (&*ptr).classes.channels.channel_info(client, handle) else {
            return Err(nv_rs_core::rmapi::status::INVALID_CHANNEL);
        };
        Ok(info.gpu)
    }
}

/// Marks a channel context-bound (`bIsContextBound`) and promotes its virtual context
/// buffers (`0x210`/`0x214` in the instance block) when the GPU's `LiveEngine` is active.
/// Returns `(status, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn bind_channel_context(
    client: u32,
    handle: u32,
    resources: &[(u32, u64)],
) -> (nv_rs_abi::NvStatus, u32) {
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return (nv_rs_core::rmapi::status::INVALID_STATE, 0);
        }
        let node = &mut *ptr;
        let Some(info) = node.classes.channels.channel_info(client, handle) else {
            return (nv_rs_core::rmapi::status::INVALID_CHANNEL, 0);
        };
        node.classes
            .channels
            .set_context_bound(client, handle, true);
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
            if eng.active && !resources.is_empty() {
                use nv_rs_core::rmapi::channel::{Engine, PromoteEntry};
                let mut entries = [PromoteEntry {
                    gpu_phys_addr: 0,
                    gpu_virt_addr: 0,
                    size: 0,
                    phys_attr: 0,
                    buffer_id: 0,
                    initialize: false,
                    nonmapped: false,
                }; 4];
                let count = resources.len().min(entries.len());
                for i in 0..count {
                    entries[i].buffer_id = resources[i].0 as u16;
                    entries[i].gpu_virt_addr = resources[i].1;
                    entries[i].initialize = true;
                }
                let st = eng.promote_ctx(
                    info.gpu,
                    info.group_id,
                    info.id,
                    info.instance,
                    &entries[..count],
                );
                return (st, info.gpu);
            }
        }
        (nv_rs_core::rmapi::status::OK, info.gpu)
    }
}

/// Clears `bIsContextBound` and evicts the channel context on `UVM_UNREGISTER_CHANNEL`. `immediate` is UVM's
/// `bImmediate` for STOP_CHANNEL (`nvUvmInterfaceStopChannel`), sent only for a channel in GSP-RM. `Unconfirmed`
/// only for a GSP-RM channel whose STOP_CHANNEL and EVICT_CTX both went unanswered (`ga10x_objects::stop_channel`);
/// the GV100 path below evicts synchronously and is `Stopped`, as before.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn stop_channel_context(
    client: u32,
    handle: u32,
    immediate: bool,
) -> nv_rs_core::uvm::channel_stop::ChannelStop {
    use nv_rs_core::uvm::channel_stop::ChannelStop;
    unsafe {
        // a GA10x channel lives in GSP-RM; it is stopped and its context evicted there
        if let Some(stop) = crate::gsp_route::ga10x_stop_channel(client, handle, immediate) {
            return stop;
        }
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() {
            return ChannelStop::Stopped;
        }
        let node = &mut *ptr;
        if let Some(info) = node.classes.channels.channel_info(client, handle) {
            let _ = node
                .classes
                .channels
                .set_context_bound(client, handle, false);
            if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(info.gpu) {
                if eng.active {
                    use nv_rs_core::rmapi::channel::Engine;
                    let _ = eng.evict_ctx(info.gpu, info.group_id, info.id, info.instance);
                }
            }
        }
        ChannelStop::Stopped
    }
}

/// Activates the live GV100 engine and exposes the usable VRAM heap (`usable - 512 MiB`) when
/// `runtime_engines=1` reaches Level 9 + BAR1 ready.
/// Shared scratch buffer for BAR0 PROM InfoROM scans during GPU activation (protected by
/// the RM API lock, keeping the scan buffers and `LiveInfoRom` completely off the kernel stack).
#[cfg(not(nv_rs_edu_guest))]
static mut INFOROM_SCAN_SCRATCH: nv_rs_core::gpu::inforom_spi::InfoRomScanScratch =
    nv_rs_core::gpu::inforom_spi::InfoRomScanScratch::new();

#[cfg(not(nv_rs_edu_guest))]
struct PciPromRegs {
    pci: *mut core::ffi::c_void,
}

#[cfg(not(nv_rs_edu_guest))]
impl nv_rs_core::gpu::registers::RegisterIo for PciPromRegs {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        unsafe extern "C" {
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let mut v = 0u32;
        if unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut v) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x25));
        }
        Ok(v)
    }

    fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        Err(nv_rs_abi::NvStatus(0x56))
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn populate_live_inforom(
    pci: *mut core::ffi::c_void,
    props: &mut nv_rs_core::rmapi::gpu::GpuProps,
) {
    let mut regs = PciPromRegs { pci };
    let scratch = unsafe { &mut *ptr::addr_of_mut!(INFOROM_SCAN_SCRATCH) };
    props.populate_inforom_from_prom(&mut regs, scratch);
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_runtime(
    pci: *mut core::ffi::c_void,
    main_ctx_size: u64,
    bar1_base: u64,
    vram_usable: u64,
    nvlink_ready: bool,
    golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let clamped_vram = nv_rs_core::mmu::vram::clamp_vram_bytes(
            vram_usable,
            crate::adapter_start::effective_vram_limit_mb(pci),
        );
        let (_, _, video_last) = crate::rmapi_engine::gv100_vram_window(clamped_vram);
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            facts.vram_total_bytes = clamped_vram;
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                base: 0,
                last: video_last,
            });
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).activate(
            gpu_id,
            pci,
            main_ctx_size,
            bar1_base,
            clamped_vram,
            golden,
            &node.classes.channels,
        );
        if nvlink_ready {
            let engines = &mut *ptr::addr_of_mut!(LIVE_ENGINES);
            engines.set_nvlink_ready_and_train(gpu_id, &node.classes.channels);
            engines.for_each_nvlink_state(|gid, mask, links| {
                if let Some(f) = node.gpus.facts_mut(gid) {
                    f.active_nvlink_mask = mask;
                    for (i, link) in links.iter().enumerate() {
                        f.nvlink_links[i] = *link;
                    }
                }
            });
        }
        if let Some(f) = node.gpus.facts_mut(gpu_id) {
            let rd = |off: u64| -> u32 {
                let mut v = 0u32;
                let _ = nv_rs_pci_read32(pci, off, &mut v);
                v
            };
            let try_rd = |off: u64| -> Option<u32> {
                let mut v = 0u32;
                if nv_rs_pci_read32(pci, off, &mut v) != 0 {
                    return None;
                }
                Some(v)
            };
            let uuid = nv_rs_core::rmapi::gpu::try_compute_gpu_uuid_from_fuses(try_rd)
                .unwrap_or(f.uuid);
            f.uuid = uuid;
            refresh_live_fb_geometry(f, &rd);
            if let Some((bver, oem)) = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(&rd) {
                f.bios_version = bver;
                f.bios_oem_version = oem;
            }
            f.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_p0_clocks(&rd);
            populate_live_inforom(pci, &mut f.props);
            unsafe extern "C" {
                fn nv_rs_pci_pdev(pci: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
                fn nv_rs_pci_bar0_info(
                    pci: *mut core::ffi::c_void,
                    mapped: *mut u64,
                    physical: *mut u64,
                    bytes: *mut u64,
                ) -> i32;
            }
            let mut bar0_mapped = 0u64;
            let mut bar0_phys = 0u64;
            let mut bar0_bytes = 0u64;
            let _ = nv_rs_pci_bar0_info(pci, &mut bar0_mapped, &mut bar0_phys, &mut bar0_bytes);
            let (fault_ring_cpu, fault_ring_size) = (*ptr::addr_of!(LIVE_ENGINES))
                .by_gpu(gpu_id)
                .map_or((0usize, 0u32), |e| {
                    (e.fault_ring_cpu as usize, e.fault_ring_entries * 32)
                });
            crate::uvm_interface_ffi::register_live_gv100(
                gpu_id,
                uuid,
                f.pci_device_id,
                clamped_vram,
                nv_rs_pci_pdev(pci) as usize,
                bar0_mapped as usize,
                fault_ring_cpu,
                fault_ring_size,
            );
            crate::modeset_ffi::register_live_gpu(gpu_id);
        }
        if let Some(instance) = node.gpus.instance_of(gpu_id) {
            node.cache.flush(instance as u8);
        }
    }
}

/// Refreshes live per-GPU temperature, NAFLL clocks, HBM2 MCLK, hardware GPU/memory
/// utilization, rail voltage, and hardware board power draw into `GpuFacts`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn update_live_telemetry(
    pci: *mut core::ffi::c_void,
    mclk_khz: u32,
    hw_util: Option<(u32, u32)>,
    hw_power_mw: Option<u32>,
    hw_volt_uv: Option<u32>,
) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        if pci.is_null() {
            return;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        let node = &mut *node_ptr;
        let Some(f) = node.gpus.facts_mut(gpu_id) else {
            return;
        };
        let rd = |off: u64| -> u32 {
            let mut v = 0u32;
            let _ = nv_rs_pci_read32(pci, off, &mut v);
            v
        };
        let raw_temp = rd(0x2_0400);
        if (raw_temp >> 20) != 0xbad && raw_temp != u32::MAX {
            let c = (raw_temp & 0x1ff) as i32;
            if (1..=125).contains(&c) {
                f.temp_celsius = c;
            } else {
                // Fail-safe (#141): clear stale temperature when sensor reading is out of range.
                f.temp_celsius = 0;
            }
        } else {
            f.temp_celsius = 0;
        }
        let read_nafll_khz = |reg: u64| -> Option<u32> {
            let v = rd(reg);
            if (v >> 20) == 0xbad || v == u32::MAX {
                return None;
            }
            let ndiv = (v >> 4) & 0x1ff;
            if (40..=300).contains(&ndiv) {
                Some(ndiv * 7_500)
            } else {
                None
            }
        };
        if let Some(khz) = read_nafll_khz(0x13_2a58) {
            f.live_gpc_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6458) {
            f.live_xbar_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6e58) {
            f.live_sys_khz = khz;
        }
        if let Some(khz) = read_nafll_khz(0x13_6658) {
            f.live_nvd_khz = khz;
        }
        if mclk_khz >= 400_000 {
            f.live_mclk_khz = mclk_khz;
            f.live_mclk_observed = true;
        } else if mclk_khz == 0 {
            // On GP100 (Tesla P100), sample live HBM2 PLL COEFF at FBPA site 2
            // (`0x901250 + 2 * 0x4000 = 0x909250`, 580.178.04 `_nv020152rm`).
            let boot_id = nv_rs_core::gpu::chip_arch::BootId::decode(f.boot0, 0);
            if boot_id.boot0_arch == 0x130 && boot_id.boot0_impl == 0x0 {
                let raw_coeff = rd(0x90_9250);
                if (raw_coeff >> 20) != 0xbad && raw_coeff != u32::MAX && raw_coeff != 0 {
                    let khz = nv_rs_core::gpu::hbm_clock::HbmCoeff(raw_coeff).khz();
                    if (400_000..=1_500_000).contains(&khz) {
                        f.live_mclk_khz = khz;
                        f.live_mclk_observed = true;
                    }
                }
            }
        }
        if let Some(uv) = hw_volt_uv {
            if (500_000..=1_200_000).contains(&uv) {
                f.live_volt_uv = uv;
            }
        }
        let _util = if let Some((gpu_pct, mem_pct)) = hw_util {
            f.live_gpu_util_pct = gpu_pct.min(100);
            f.live_mem_util_pct = mem_pct.min(100);
            f.live_gpu_util_pct
        } else {
            let gr_st = rd(0x40_0700);
            let eng_st = rd(0x00_2640);
            let busy = ((gr_st >> 20) != 0xbad && gr_st != 0)
                || ((eng_st >> 20) != 0xbad && (eng_st & 0x8000_0000) != 0);
            let sample = if busy { 100u32 } else { 0u32 };
            let u = (f.live_gpu_util_pct + sample) / 2;
            f.live_gpu_util_pct = u;
            u
        };
        if let Some(mw) = hw_power_mw.filter(|mw| (10_000..=350_000).contains(mw)) {
            f.live_power_mw = mw;
        } else {
            f.live_power_mw = 0;
        }
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn nv_rs_hwmon_update(
                    gpu_id: u32,
                    temp_c: u32,
                    power_mw: u32,
                    volt_uv: u32,
                    gpc_mhz: u32,
                    mem_mhz: u32,
                    gpu_util_pct: u32,
                    mem_util_pct: u32,
                );
            }
            nv_rs_hwmon_update(
                gpu_id,
                f.temp_celsius.max(0) as u32,
                f.live_power_mw,
                f.live_volt_uv,
                f.live_gpc_khz / 1000,
                f.live_mclk_khz / 1000,
                f.live_gpu_util_pct,
                f.live_mem_util_pct,
            );
        }
    }
}

/// Activates a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`) pre-GSP live engine
/// using real hardware-probed `vram_bytes` (`_nv041678rm`: `0x1183a4 << 20`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn activate_legacy_runtime(
    pci: *mut core::ffi::c_void,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    main_ctx_size: u64,
    vram_bytes: u64,
    vram_probed: bool,
) -> Result<(), i32> {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_pci_read32(pci: *mut core::ffi::c_void, offset: u64, value: *mut u32) -> i32;
        }
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return Err(-19);
        }
        let node = &mut *node_ptr;
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return Err(-19);
        }
        let raw_vram = if vram_bytes >= 256 * 1024 * 1024 {
            vram_bytes
        } else {
            16 * 1024 * 1024 * 1024
        };
        let total_vram = nv_rs_core::mmu::vram::clamp_vram_bytes(
            raw_vram,
            crate::adapter_start::effective_vram_limit_mb(pci),
        );
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).activate_legacy(
            gpu_id,
            pci,
            profile,
            main_ctx_size,
            total_vram,
            vram_probed,
        )?;
        let (_legacy_cursor, _legacy_floor, legacy_video_last) =
            nv_rs_core::mmu::vram::legacy_vram_window(total_vram);
        let mut legacy_uuid = [0u8; 16];
        let mut legacy_pci_dev_id = 0u32;
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            let rd = |off: u64| -> u32 {
                let mut v = 0u32;
                let _ = nv_rs_pci_read32(pci, off, &mut v);
                v
            };
            let try_rd = |off: u64| -> Option<u32> {
                let mut v = 0u32;
                if nv_rs_pci_read32(pci, off, &mut v) != 0 {
                    return None;
                }
                Some(v)
            };
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion {
                base: 0,
                last: legacy_video_last,
            });
            facts.vram_total_bytes = total_vram;
            facts.uuid = nv_rs_core::rmapi::gpu::try_compute_gpu_uuid_from_fuses(try_rd)
                .unwrap_or([core::hint::black_box(0u8); 16]);
            if let Some((bver, oem)) = nv_rs_core::rmapi::nvml_ctrl::read_prom_bios_version(&rd) {
                facts.bios_version = bver;
                facts.bios_oem_version = oem;
            }
            facts.vbios_clocks = nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_p0_clocks(&rd);
            facts.vbios_ecc_capable =
                nv_rs_core::rmapi::nvml_ctrl::read_prom_vbios_ecc_capable(&rd);
            if profile.id.is_pascal() {
                let ecc_ctl = rd(0x9a_050c);
                if (ecc_ctl >> 20) != 0xbad && ecc_ctl != u32::MAX {
                    facts.ecc_enabled = (ecc_ctl & 1) != 0;
                }
            }
            refresh_live_fb_geometry(facts, &rd);
            populate_live_inforom(pci, &mut facts.props);
            legacy_uuid = facts.uuid;
            legacy_pci_dev_id = facts.pci_device_id;
        }
        if let Some(instance) = node.gpus.instance_of(gpu_id) {
            node.cache.flush(instance as u8);
        }
        crate::uvm_interface_ffi::register_live_gv100(
            gpu_id,
            legacy_uuid,
            legacy_pci_dev_id,
            total_vram,
            0,
            0,
            0,
            0,
        );
        crate::modeset_ffi::register_live_gpu(gpu_id);
        if (&*ptr::addr_of!(LIVE_ENGINES))
            .by_gpu(gpu_id)
            .is_some_and(|engine| engine.has_pascal_userd_bar1())
        {
            unsafe extern "C" {
                fn nv_rs_rmapi_runtime_userd_ready(gpu_id: u32, verified_pm_resume: bool);
            }
            nv_rs_rmapi_runtime_userd_ready(gpu_id, false);
        }
    }
    Ok(())
}

/// Exposes the usable VRAM range below WPR2 (and effective total VRAM after `vram_limit_mb`
/// clamping) to `ControlNode` after GSP-RM boot.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_gsp_video_region(
    gpu_id: u32,
    base: u64,
    last: u64,
    vram_total_bytes: u64,
) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() || last <= base {
            return;
        }
        let node = &mut *node_ptr;
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            facts.video = Some(nv_rs_core::rmapi::memory::VideoRegion { base, last });
            if vram_total_bytes != 0 {
                facts.vram_total_bytes = vram_total_bytes;
            }
        }
    }
}

/// Populates a GPU's board-specific FB topology in `ControlNode` after GSP-RM boot.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_gpu_gsp_fb_topology_by_id(
    gpu_id: u32,
    topo: nv_rs_core::rmapi::gpu::FbTopology,
) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let node = &mut *node_ptr;
        if let Some(facts) = node.gpus.facts_mut(gpu_id) {
            facts.fb_topology = Some(topo);
        }
    }
}

/// Populates a GPU's UUID and marketing name in `ControlNode` after GSP-RM static config arrives.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_gpu_gsp_static_info_by_id(gpu_id: u32, uuid: [u8; 16], name: [u8; 64]) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        (&mut *node_ptr).set_gpu_gsp_static_info_by_id(gpu_id, uuid, name);
    }
}

/// Populates a GPU's short name and chip subrevision in `ControlNode` after GSP-RM static config arrives.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn set_gpu_gsp_extended_info_by_id(
    gpu_id: u32,
    short_name: [u8; 64],
    subrevision: u8,
) {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        (&mut *node_ptr).set_gpu_gsp_extended_info_by_id(gpu_id, short_name, subrevision);
    }
}

/// Returns `true` if `client` already owns `handle` in the live `ControlNode` database.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn client_owns_handle(client: u32, handle: u32) -> bool {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return false;
        }
        (&*node_ptr).server.object(client, handle).is_some()
    }
}

/// Returns free CPU-RM VRAM in KiB for `gpu_id`, used to fill `HEAP_FREE` (0x16) in `0x2080_1303`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn gsp_video_free_kib(gpu_id: u32) -> Option<u32> {
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return None;
        }
        let node = &mut *node_ptr;
        let video = node.gpus.facts_mut(gpu_id)?.video?;
        let total = video.last.saturating_sub(video.base).saturating_add(1);
        let used = node.classes.memory.video_allocated_bytes(gpu_id).ok()?;
        Some((total.saturating_sub(used) >> 10) as u32)
    }
}

/// Deactivates the live GV100/legacy/GSP-RM engine before teardown.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock` (e.g. `ApiGuard`). Releases `nv_rs_rm_api_lock` before
/// acquiring `nv_rs_rmapi_lock` to preserve lock ordering with `ga10x::open`, then re-acquires
/// `nv_rs_rm_api_lock` before returning so the caller's guard remains balanced.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn deactivate_runtime(pci: *mut core::ffi::c_void) {
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
            fn nv_rs_rm_api_lock();
            fn nv_rs_rm_api_unlock();
            fn nv_rs_rmapi_node_lock();
            fn nv_rs_rmapi_node_unlock();
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id != u32::MAX {
            nv_rs_rm_api_unlock();
            unsafe extern "C" {
                fn nv_rs_rmapi_revoke_runtime_userd(gpu_id: u32, pm_lost: bool);
            }
            nv_rs_rmapi_revoke_runtime_userd(gpu_id, false);
            nv_rs_rmapi_node_lock();
            if crate::gsp_bringup::has_active_session(gpu_id) {
                crate::gsp_bringup::teardown_gsp_rm(gpu_id);
            }
            (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).deactivate_gpu(gpu_id);
            let node_ptr = RMAPI_NODE_PTR;
            if !node_ptr.is_null() {
                let node = &mut *node_ptr;
                if let Some(facts) = node.gpus.facts_mut(gpu_id) {
                    facts.video = None;
                }
                retry_retained_gsp_clients(node_ptr);
            }
            nv_rs_rmapi_node_unlock();
            nv_rs_rm_api_lock();
        }
    }
}

/// Issues an exact GV100 GPU MMU TLB invalidate (`0x100cb8/0x100cec/0x100cbc`) + FB flush
/// on `gpu_id` (or all active GPUs if `gpu_id == 0`). Caller must hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb(gpu_id: u32, pdb_phys: u64) {
    unsafe {
        if gpu_id == 0 {
            // Broadcast flush: invalidate both GSP-RM and Pre-GSP GPUs so mixed
            // Pre-GSP (GV100) + GSP-RM (Turing–Blackwell) hosts never skip either side (#127).
            crate::gsp_route::ga10x_flush_all();
            (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).flush_gpu_tlb(0, pdb_phys);
            return;
        }
        if crate::gsp_route::ga10x_flush(gpu_id).is_some() {
            return;
        }
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).flush_gpu_tlb(gpu_id, pdb_phys);
    }
}

/// Non-blocking variant of [`flush_gpu_tlb`] for `.mmap` / `vm_ops->close` paths that hold
/// `mmap_lock` and cannot acquire `nv_rs_rmapi_lock` blocking without AB-BA inversion.
/// Returns `true` if the flush ran, or `false` if `nv_rs_rmapi_lock` was busy (caller defers).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn flush_gpu_tlb_trylock(gpu_id: u32, pdb_phys: u64) -> bool {
    unsafe extern "C" {
        fn nv_rs_rmapi_node_trylock() -> i32;
        fn nv_rs_rmapi_node_unlock();
    }
    unsafe {
        if nv_rs_rmapi_node_trylock() == 0 {
            return false;
        }
        flush_gpu_tlb(gpu_id, pdb_phys);
        nv_rs_rmapi_node_unlock();
        true
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_create_vas(gpu_id: u32) -> Option<(u64, u64)> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_create_vas()
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_create_vas(_gpu_id: u32) -> Option<(u64, u64)> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_range(
    gpu_id: u32,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    phys_base: u64,
    bytes: u64,
    is_video: bool,
) -> Option<()> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_map_range(pde3, pde0, va_base, phys_base, bytes, is_video)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_range(
    _gpu_id: u32,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _phys_base: u64,
    _bytes: u64,
    _is_video: bool,
) -> Option<()> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_pages(
    gpu_id: u32,
    pde3: u64,
    pde0: u64,
    va_base: u64,
    page_phys: &[u64],
) -> Option<()> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_map_pages(pde3, pde0, va_base, page_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_pages(
    _gpu_id: u32,
    _pde3: u64,
    _pde0: u64,
    _va_base: u64,
    _page_phys: &[u64],
) -> Option<()> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    gpu_id: u32,
    hw_chid: u32,
    pde3: u64,
    gpfifo_va: u64,
    gpfifo_entries: u32,
    userd_phys: u64,
) -> Option<u64> {
    unsafe {
        (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
            .by_gpu_mut(gpu_id)?
            .uvm_bind_ce_channel(hw_chid, pde3, gpfifo_va, gpfifo_entries, userd_phys)
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_bind_ce_channel(
    _gpu_id: u32,
    _hw_chid: u32,
    _pde3: u64,
    _gpfifo_va: u64,
    _gpfifo_entries: u32,
    _userd_phys: u64,
) -> Option<u64> {
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    gpu_id: u32,
    runlist: u32,
    entries: &[(u16, u16, u64, u64)],
) -> nv_rs_abi::NvStatus {
    unsafe {
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            Some(eng) => eng.uvm_submit_ce_runlist(runlist, entries),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_submit_ce_runlist(
    _gpu_id: u32,
    _runlist: u32,
    _entries: &[(u16, u16, u64, u64)],
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(
    gpu_id: u32,
    hw_tsg_id: u32,
    hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            Some(eng) => eng.uvm_disable_preempt_ce_channel(hw_tsg_id, hw_chid),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_disable_preempt_ce_channel(
    _gpu_id: u32,
    _hw_tsg_id: u32,
    _hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(
    gpu_id: u32,
    hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    unsafe {
        match (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            Some(eng) => eng.uvm_finish_unbind_ce_channel(hw_chid),
            None => nv_rs_core::rmapi::status::INVALID_STATE,
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_finish_unbind_ce_channel(
    _gpu_id: u32,
    _hw_chid: u32,
) -> nv_rs_abi::NvStatus {
    nv_rs_core::rmapi::status::OK
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    gpu_id: u32,
    old_pde3: u64,
    new_pde3: u64,
    vidmem: bool,
    channel_insts: &[u64],
) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_set_page_directory(old_pde3, new_pde3, vidmem, channel_insts);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_set_page_directory(
    _gpu_id: u32,
    _old_pde3: u64,
    _new_pde3: u64,
    _vidmem: bool,
    _channel_insts: &[u64],
) {
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn uvm_hw_map_global_ctx_in_pde3(gpu_id: u32, pde3: u64) {
    unsafe {
        if let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) {
            eng.uvm_map_global_ctx_in_pde3(pde3);
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn uvm_hw_map_global_ctx_in_pde3(_gpu_id: u32, _pde3: u64) {}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    unsafe { (&*ptr::addr_of!(LIVE_ENGINES)).any_fault_buffer_enabled() }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn service_replayable_faults(
    mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    unsafe { (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).service_all_replayable_faults(mapper) }
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_register_gpu(
    _gpu_id: u32,
    _domain: u32,
    _bus: u8,
    _slot: u8,
    _function: u8,
    _os_device_ptr: *mut core::ffi::c_void,
) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_modeset_unregister_gpu(_gpu_id: u32) -> bool {
    true
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn service_replayable_faults(
    _mapper: &mut impl nv_rs_core::uvm::replayable_faults::FaultPageMapper,
) -> Option<(nv_rs_core::uvm::replayable_faults::ServiceSummary, u32)> {
    None
}

/// Performs Robust Channel (RC) fault recovery for a cancelled/fatal MMU fault under
/// `nv_rs_rmapi_lock`: disables/preempts the faulting TSG, rebuilds the runlist, clears
/// engine faults, and writes Xid `xid_code` into record 0 of every TSG channel's
use core::sync::atomic::{AtomicU32, Ordering};

/// Updates live BAR0 GV100 FBPA DRAM ECC counts for the GPU owned by `pci`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn update_live_ecc(
    pci: *mut core::ffi::c_void,
    snap: &nv_rs_core::gpu::hbm_clock::FbpaEccSnapshot,
) {
    unsafe extern "C" {
        fn nv_rs_pci_gpu_id(pci: *mut core::ffi::c_void) -> u32;
    }
    unsafe {
        let node_ptr = RMAPI_NODE_PTR;
        if node_ptr.is_null() {
            return;
        }
        let gpu_id = nv_rs_pci_gpu_id(pci);
        if gpu_id == u32::MAX {
            return;
        }
        if let Some(f) = (&mut *node_ptr).gpus.facts_mut(gpu_id) {
            f.update_live_ecc_snapshot(&snap.per_fbpa_sbe, &snap.per_fbpa_dbe);
        }
    }
}

/// Per-GPU monotonic instability counters incremented on genuine memory-subsystem instability
/// events (FBPA DRAM ECC SBE/DBE, ECC poison Xids, or CE scrub timeout) so GV100's adaptive
/// HBM2 auto-backoff steps down only the affected GPU and logs the exact trigger reason (#160, #260).
struct HbmInstabilitySlot {
    gpu_id: AtomicU32,
    epoch: AtomicU32,
    reason_mask: AtomicU32,
}

impl HbmInstabilitySlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            reason_mask: AtomicU32::new(0),
        }
    }
}

const HBM_INSTABILITY_SLOTS: usize = 16;
static HBM_INSTABILITY_EPOCHS: [HbmInstabilitySlot; HBM_INSTABILITY_SLOTS] =
    [const { HbmInstabilitySlot::empty() }; HBM_INSTABILITY_SLOTS];

fn hbm_instability_slot(gpu_id: u32, allocate: bool) -> Option<&'static HbmInstabilitySlot> {
    if gpu_id == 0 {
        return None;
    }
    for slot in &HBM_INSTABILITY_EPOCHS {
        let cur = slot.gpu_id.load(Ordering::Acquire);
        if cur == gpu_id {
            return Some(slot);
        }
        if cur == 0 && allocate {
            if slot
                .gpu_id
                .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || slot.gpu_id.load(Ordering::Acquire) == gpu_id
            {
                return Some(slot);
            }
        }
    }
    None
}

#[inline]
pub(crate) fn signal_hbm_instability(
    gpu_id: u32,
    reason: nv_rs_core::gpu::hbm_clock::HbmBackoffReason,
) {
    if let Some(slot) = hbm_instability_slot(gpu_id, true) {
        slot.reason_mask.fetch_or(reason.bit(), Ordering::AcqRel);
        slot.epoch.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn hbm_instability_epoch(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.epoch.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[inline]
pub(crate) fn take_hbm_instability_reasons(gpu_id: u32) -> u32 {
    hbm_instability_slot(gpu_id, false)
        .map(|slot| slot.reason_mask.swap(0, Ordering::AcqRel))
        .unwrap_or(0)
}

/// Per-GPU enforced power limit in mW (`#136`: updated when `nvidia-smi -pl` executes `0x2080e61e`,
/// polled by the 1 Hz `pmu_bringup.rs` governor loop).
struct PowerLimitSlot {
    gpu_id: AtomicU32,
    limit_mw: AtomicU32,
    activity_epoch: AtomicU32,
}

impl PowerLimitSlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            limit_mw: AtomicU32::new(0),
            activity_epoch: AtomicU32::new(0),
        }
    }
}

static GPU_POWER_LIMITS: [PowerLimitSlot; HBM_INSTABILITY_SLOTS] =
    [const { PowerLimitSlot::empty() }; HBM_INSTABILITY_SLOTS];

fn power_limit_slot(gpu_id: u32, allocate: bool) -> Option<&'static PowerLimitSlot> {
    if gpu_id == 0 {
        return None;
    }
    for slot in &GPU_POWER_LIMITS {
        let cur = slot.gpu_id.load(Ordering::Acquire);
        if cur == gpu_id {
            return Some(slot);
        }
        if cur == 0 && allocate {
            if slot
                .gpu_id
                .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || slot.gpu_id.load(Ordering::Acquire) == gpu_id
            {
                return Some(slot);
            }
        }
    }
    None
}

#[inline]
pub(crate) fn set_gpu_power_limit_mw(gpu_id: u32, limit_mw: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        slot.limit_mw.store(limit_mw, Ordering::Release);
    }
}

#[inline]
pub(crate) fn gpu_power_limit_mw(gpu_id: u32) -> u32 {
    power_limit_slot(gpu_id, false)
        .map(|slot| slot.limit_mw.load(Ordering::Acquire))
        .unwrap_or(0)
}

#[inline]
pub(crate) fn signal_gpu_activity(gpu_id: u32) {
    if let Some(slot) = power_limit_slot(gpu_id, true) {
        slot.activity_epoch.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn gpu_activity_epoch(gpu_id: u32) -> u32 {
    power_limit_slot(gpu_id, false)
        .map(|slot| slot.activity_epoch.load(Ordering::Acquire))
        .unwrap_or(0)
}

/// `error_notifier`. Returns the number of channels notified.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`. `ch_out` and `tsg_out` are optional writable pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_rmapi_rc_recover_fault(
    gpu_id: u32,
    inst_ptr: u64,
    xid_code: u32,
    ch_out: *mut u32,
    tsg_out: *mut u32,
    diag_out: *mut u32,
) -> u32 {
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, inst_ptr, xid_code, ch_out, tsg_out, diag_out);
        0
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let ptr = RMAPI_NODE_PTR;
        if ptr.is_null() || inst_ptr == 0 {
            return 0;
        }
        let Some(eng) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).by_gpu_mut(gpu_id) else {
            return 0;
        };
        let node = &mut *ptr;
        if let Some(gpu) = node.gpus.facts_mut(gpu_id) {
            gpu.props.last_mmu_fault_valid = true;
            // `_nv040797rm`: valid(bit 31) | client_type=GPC(bit 20) | access_type=WRITE(2<<16)
            // | replayable(bit 7) | fault_type=PDE(0).
            gpu.props.last_mmu_fault_info = 0x8012_0080;
        }
        let mut os = KernelOs;
        // Signal adaptive HBM2 stability backoff only on genuine DRAM/ECC Xids (48/63/64/94/95),
        // not on generic RM/UVM/MMU page faults like Xid 31 (#260).
        if nv_rs_core::gpu::hbm_clock::is_hbm_ecc_xid(xid_code) {
            signal_hbm_instability(
                gpu_id,
                nv_rs_core::gpu::hbm_clock::HbmBackoffReason::EccPoisonXid,
            );
        }
        // Classify ECC poison faults (Xid 94 contained vs Xid 95 uncontained) via EccPoisonController.
        if xid_code == 94 || xid_code == 95 {
            static mut POISON_CTRL: nv_rs_core::gpu::ecc_poison::EccPoisonController =
                nv_rs_core::gpu::ecc_poison::EccPoisonController::new(true);
            let source = if xid_code == 95 {
                nv_rs_core::gpu::ecc_poison::PoisonSource::NvlinkTlcRx
            } else {
                nv_rs_core::gpu::ecc_poison::PoisonSource::FbDram
            };
            let _ = (&mut *ptr::addr_of_mut!(POISON_CTRL)).handle_poison_event(
                source,
                Some((inst_ptr >> 12) as u32),
                inst_ptr,
            );
        }
        // First clear PGRAPH SM HWW exceptions so FECS can preempt the faulting TSG cleanly.
        eng.rc_clear_pgraph_exceptions();
        let res = node.classes.channels.rc_recover_by_instance(
            eng, &mut os, gpu_id, inst_ptr, xid_code,
            1, // NV2080_ENGINE_TYPE_GRAPHICS (`_nv030672rm(1) == 1`)
        );
        let rl = res.map_or(0, |(_, _, r, _)| r);
        let (gr_st, fecs_ctx, eng_st) = eng.rc_clear_engine_faults(rl);
        if !diag_out.is_null() {
            ptr::write(diag_out, gr_st);
            ptr::write(diag_out.add(1), fecs_ctx);
            ptr::write(diag_out.add(2), eng_st);
        }
        if let Some((chid, tsg_id, _rl, notified)) = res {
            static mut RC_WD: nv_rs_core::gpu::rc_watchdog::RcWatchdog =
                nv_rs_core::gpu::rc_watchdog::RcWatchdog::new();
            let _ = (&mut *ptr::addr_of_mut!(RC_WD)).poll_channel(0, chid, xid_code, false);
            if !ch_out.is_null() {
                ptr::write(ch_out, chid);
            }
            if !tsg_out.is_null() {
                ptr::write(tsg_out, tsg_id);
            }
            notified
        } else {
            0
        }
    }
}

/// PCI facts of a GPU this driver has bound, as the PCI probe saw them.
#[repr(C)]
pub struct RmapiGpu {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub reserved: u8,
    pub vendor: u16,
    pub device: u16,
    pub irq: u32,
    pub bar0: u64,
    pub bar0_size: u64,
    pub bar1: u64,
    pub bar1_size: u64,
    pub bar2: u64,
    pub bar2_size: u64,
    pub subsystem_vendor: u16,
    pub subsystem: u16,
    pub revision: u8,
    /// PMC_BOOT_0 as the PCI probe read it.
    pub boot0: u32,
    /// PCI class code (`pdev->class`: base, sub, programming interface).
    pub pci_class: u32,
}

/// One buffer the C side writes to user memory after `nv_rs_rmapi_execute`.
#[repr(C)]
pub struct RmapiWrite {
    pub address: u64,
    pub data: *const u8,
    pub length: usize,
    pub inline_data: [u8; 64],
    pub use_inline: bool,
}

fn valid(node: *mut Node) -> bool {
    !node.is_null() && (node as usize).is_multiple_of(mem::align_of::<Node>())
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_size() -> usize {
    mem::size_of::<Node>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_state_align() -> usize {
    mem::align_of::<Node>()
}

/// # Safety
/// `node` is exclusive writable storage of `nv_rs_rmapi_state_size()` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_init(node: *mut Node) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        // Byte copy of the constant initial value: no large temporary, no memcpy call.
        let source = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let target = node.cast::<mem::MaybeUninit<u8>>();
        for index in 0..mem::size_of::<Node>() {
            ptr::write_volatile(target.add(index), ptr::read_volatile(source.add(index)));
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            RMAPI_NODE_PTR = node;
        }
        0
    }
}

/// Gives the GPU the lowest minor number no listed GPU has and returns it.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex; `gpu` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_add(node: *mut Node, gpu: *const RmapiGpu) -> i32 {
    unsafe {
        if !valid(node) || gpu.is_null() {
            return EINVAL;
        }
        let (node, gpu) = (&mut *node, &*gpu);
        if gpu.slot > 31 || gpu.function > 7 || gpu.irq > u32::from(u16::MAX) {
            return EINVAL;
        }
        let mut minor = 0u32;
        while (0..node.gpus.len())
            .filter_map(|index| node.gpus.card(index))
            .any(|card| card.info.minor_number == minor)
        {
            minor += 1;
        }
        let card = CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: gpu.domain,
                bus: gpu.bus,
                slot: gpu.slot,
                function: gpu.function,
                vendor_id: gpu.vendor,
                device_id: gpu.device,
            },
            // gpuGenerate32BitId: the function number is not part of the id.
            gpu_id: (gpu.domain & 0xffff) << 16 | u32::from(gpu.bus) << 8 | u32::from(gpu.slot),
            interrupt_line: gpu.irq as u16,
            reg_address: gpu.bar0,
            reg_size: gpu.bar0_size,
            fb_address: gpu.bar1,
            fb_size: gpu.bar1_size,
            minor_number: minor,
            dev_name: [0; 10],
        };
        match node.gpus.add(Gpu {
            card,
            extra: 0,
            excluded: false,
            // Attached while the GPU's device node is open (`GpuTable::open`).
            attached: None,
            facts: Some({
                let mut facts = GpuFacts::new(
                    gpu.boot0,
                    u32::from(gpu.device) << 16 | u32::from(gpu.vendor),
                    u32::from(gpu.subsystem) << 16 | u32::from(gpu.subsystem_vendor),
                    gpu.revision,
                );
                facts.pci_class = gpu.pci_class;
                facts.bars = Some(PciBars {
                    bar0: gpu.bar0,
                    bar0_size: gpu.bar0_size,
                    bar1: gpu.bar1,
                    bar1_size: gpu.bar1_size,
                    bar2: gpu.bar2,
                    bar2_size: gpu.bar2_size,
                });
                facts
            }),
            opens: 0,
        }) {
            Ok(_) => {
                // #489: `driver_version=auto` follows `gsp_abi` (620 by default), but a
                // pre-GSP GPU only ever has R580 userspace (R590+ dropped it), whose cuInit
                // reads the build version (0x101) before any 0xd2 negotiation and fails
                // with 803 on 620.73.04.
                prefer_pre_gsp_auto_version(gpu.boot0);
                minor as i32
            }
            Err(error) => error,
        }
    }
}

/// Refreshes pre-GSP framebuffer, L2 cache, and DRAM bus geometry from BAR0 after Devinit/POST.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn refresh_live_fb_geometry(facts: &mut GpuFacts, rd: &impl Fn(u64) -> u32) {
    let mut words = [0u32; nv_rs_core::rmapi::gpu::FbGeometry::REGISTERS.len()];
    for (dst, &reg) in words
        .iter_mut()
        .zip(nv_rs_core::rmapi::gpu::FbGeometry::REGISTERS.iter())
    {
        *dst = rd(u64::from(reg));
    }
    if let Some(geo) = nv_rs_core::rmapi::gpu::FbGeometry::from_registers(facts.boot0, &words) {
        facts.fb_geo = Some(geo);
        facts.props.l2_cache.total_l2_bytes = geo.l2_cache_bytes;
    }
}

/// #489: with `driver_version=auto` and a pre-GSP GPU (Maxwell, Pascal, Volta; PMC_BOOT_0
/// architecture 0x110..0x140 as in `GpuFacts::arch`), report 580.178.04 instead of the
/// `gsp_abi` default. R590+ userspace dropped these GPUs, and R580's `cuInit` reads the
/// build version (0x101) before any 0xd2 negotiation, so 620.73.04 fails it with 803.
#[inline(never)]
fn prefer_pre_gsp_auto_version(boot0: u32) {
    let architecture = (boot0 >> 3 & 0x20 | boot0 >> 24 & 0x1f) << 4;
    if matches!(architecture, 0x110 | 0x120 | 0x130 | 0x140) {
        let _ver_guard = VersionLockGuard::acquire();
        nv_rs_core::rmapi::client::prefer_pre_gsp_auto_driver_version();
    }
}

/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_remove(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        // a GA10x GPU's GSP-RM ends while the PCI lease (BAR0, DMA) still exists
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::ga10x::end(gpu_id);
            crate::gsp_route::forget_gpu(gpu_id, Some(&mut (*node).gpu_nice));
            crate::gsp_bringup::teardown_gsp_rm(gpu_id);
        }
        // Devices bound to the GPU go first, whoever owns them (unless retained for an active
        // or non-quiesced GSP-RM session).
        #[cfg(not(nv_rs_edu_guest))]
        {
            (&mut *node).detach_full_except(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                gpu_id,
                |client, owner| {
                    crate::gsp_bringup::gpu_has_dma_retained(gpu_id)
                        || (owner == Some(RETAINED_GSP_OWNER)
                            && crate::gsp_bringup::gpu_has_client_or_dma_retained(gpu_id, client))
                },
            );
            retry_retained_gsp_clients(node);
        }
        #[cfg(nv_rs_edu_guest)]
        (&mut *node).detach_with(&mut KernelOs, gpu_id);
        match (&mut *node).gpus.remove(gpu_id) {
            Ok(()) => 0,
            Err(error) => error,
        }
    }
}

/// Minor number of a listed GPU, or a negative errno.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_add`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_minor(
    node: *mut Node,
    domain: u32,
    bus: u8,
    slot: u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let gpu_id = (domain & 0xffff) << 16 | u32::from(bus) << 8 | u32::from(slot);
        (&*node)
            .gpus
            .minor_of(gpu_id)
            .map_or(-2, |minor| minor as i32)
    }
}

/// Copy the stored 16-byte GPU UUID into `out_uuid` when present and nonzero.
/// Returns 1 if a nonzero UUID was copied, 0 if absent or all-zero, or a negative errno.
///
/// # Safety
/// `node` was initialized, the caller holds the node mutex, and `out_uuid` points to 16 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_uuid(
    node: *mut Node,
    gpu_id: u32,
    out_uuid: *mut u8,
) -> i32 {
    unsafe {
        if !valid(node) || out_uuid.is_null() {
            return EINVAL;
        }
        let Some(facts) = (&*node).gpus.facts(gpu_id) else {
            return 0;
        };
        if facts.uuid.iter().all(|&b| b == 0) {
            return 0;
        }
        let mut i = 0usize;
        while i < 16 {
            ptr::write_volatile(out_uuid.add(i), facts.uuid[i]);
            i += 1;
        }
        1
    }
}

unsafe fn block<'a>(data: *mut u8, length: usize) -> &'a mut [u8] {
    unsafe {
        if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(data, length)
        }
    }
}

/// Returns 1 when the request is complete (`*result` is the ioctl result, the escape block
/// is to be copied back), 0 when `*length` bytes at user address `*address` are to be
/// copied in before `nv_rs_rmapi_execute`, or a negative errno for invalid arguments.
///
/// Stateless `RM_ALLOC` (`0x2b`) parameter-copy planner; safe to call without `nv_rs_rmapi_lock`.
/// # Safety
/// `top` points to `top_length` readable bytes; `address` and `length` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_prepare_alloc(
    control_node: bool,
    top: *const u8,
    top_length: usize,
    address: *mut u64,
    length: *mut usize,
) -> i32 {
    unsafe {
        if (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || address.is_null()
            || length.is_null()
        {
            return EINVAL;
        }
        let slice = if top_length == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(top, top_length)
        };
        let (user, len) = Node::prepare_alloc_stateless(control_node, slice);
        ptr::write(address, user);
        ptr::write(length, len);
        0
    }
}

/// # Safety
/// `node` was initialized; the caller holds the node mutex; `top` holds `top_length`
/// copied bytes; the three out pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_prepare(
    node: *mut Node,
    owner: u64,
    file_owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    address: *mut u64,
    length: *mut usize,
    result: *mut i32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || address.is_null()
            || length.is_null()
            || result.is_null()
        {
            return EINVAL;
        }
        let top_slice = block(top, top_length);
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_bringup::any_active_session()
            && nv_rs_core::gpu::gsp_msgq::classify_gsp_escape(escape, top_slice)
                == nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::ForwardGsp
        {
            let target_gpu = (&*node).escape_target_gpu_id(escape, top_slice, &[]);
            let use_gsp_prepare = match target_gpu {
                Some(gid) => crate::gsp_bringup::has_session_for(gid),
                None => !crate::ga10x::any_active(),
            };
            if use_gsp_prepare {
                let client = if top_slice.len() >= 4 {
                    u32::from_le_bytes([top_slice[0], top_slice[1], top_slice[2], top_slice[3]])
                } else {
                    0
                };
                if !(&*node).client_owned_by(client, owner) {
                    if let Some(off) =
                        nv_rs_core::rmapi::node::status_offset(escape, top_slice.len())
                    {
                        let st = nv_rs_core::rmapi::status::INVALID_CLIENT.0.to_le_bytes();
                        top_slice[off..off + 4].copy_from_slice(&st);
                    }
                    ptr::write(result, 0);
                    return 1;
                }
                match nv_rs_core::gpu::gsp_msgq::gsp_prepare_params_range(
                    escape,
                    top_slice,
                    nv_rs_core::rmapi::node::MAX_PARAMS,
                ) {
                    Ok(Some((user, len))) => {
                        ptr::write(address, user);
                        ptr::write(length, len);
                        return 0;
                    }
                    Err(status) => {
                        if let Some(off) =
                            nv_rs_core::rmapi::node::status_offset(escape, top_slice.len())
                        {
                            let st = status.0.to_le_bytes();
                            top_slice[off..off + 4].copy_from_slice(&st);
                        }
                        ptr::write(result, 0);
                        return 1;
                    }
                    Ok(None) => {
                        if escape == 0x2b && top_slice.len() >= 0x20 {
                            let target_gpu = target_gpu.unwrap_or(0);
                            if crate::gsp_bringup::session_abi_for(target_gpu)
                                == Some(nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R620)
                            {
                                let class = u32::from_le_bytes([
                                    top_slice[12],
                                    top_slice[13],
                                    top_slice[14],
                                    top_slice[15],
                                ]);
                                let addr = u64::from_le_bytes([
                                    top_slice[16],
                                    top_slice[17],
                                    top_slice[18],
                                    top_slice[19],
                                    top_slice[20],
                                    top_slice[21],
                                    top_slice[22],
                                    top_slice[23],
                                ]);
                                if addr != 0 {
                                    let r620_sz = match class {
                                        0xa06c => Some(32usize),
                                        0x9067 => Some(16usize),
                                        0xc36f | 0xc46f | 0xc56f | 0xc76f | 0xc86f | 0xc96f
                                        | 0xca6f | 0xcb6f => Some(376usize),
                                        _ => None,
                                    };
                                    if let Some(sz) = r620_sz {
                                        ptr::write(address, addr);
                                        ptr::write(length, sz);
                                        return 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let call = Call {
            caller: Caller {
                owner,
                pid: caller_pid,
                admin,
                gpu_access,
                pinned: false,
            },
            escape,
            control_node,
        };
        match (&*node).prepare_with_file_owner(&call, file_owner, top_slice) {
            Step::Finish(value) => {
                ptr::write(result, value);
                1
            }
            Step::Copy { address: user, len } => {
                ptr::write(address, user);
                ptr::write(length, len);
                0
            }
        }
    }
}

/// Returns 1 and fills `(input, output, length)` when the control carries a nested buffer.
///
/// # Safety
/// `top` and `params` are readable for their lengths; output pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_nested_plan(
    top: *const u8,
    top_length: usize,
    params: *const u8,
    params_length: usize,
    input: *mut u64,
    output: *mut u64,
    length: *mut usize,
) -> i32 {
    unsafe {
        if (top.is_null() && top_length != 0)
            || (params.is_null() && params_length != 0)
            || input.is_null()
            || output.is_null()
            || length.is_null()
        {
            return EINVAL;
        }
        let top_slice = if top_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(top, top_length)
        };
        let params_slice = if params_length == 0 {
            &[]
        } else {
            slice::from_raw_parts(params, params_length)
        };
        match Node::nested_plan(top_slice, params_slice) {
            Some(plan) => {
                ptr::write(input, plan.input);
                ptr::write(output, plan.output);
                ptr::write(length, plan.len);
                1
            }
            None => 0,
        }
    }
}

/// Queries probed hardware facts for `gpu_id` (used by `modeset_ffi::nv_rs_modeset_query_gpu_caps`).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[inline(never)]
pub(crate) unsafe fn query_gpu_hw_facts(
    gpu_id: u32,
) -> Option<(u32, u32, u64, u64, u64, u64, bool)> {
    unsafe {
        #[cfg(not(nv_rs_edu_guest))]
        let node = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node: *mut Node = ptr::null_mut();
        if !valid(node) {
            return None;
        }
        let facts = (&mut *node).gpus.facts_mut(gpu_id)?;
        let boot0 = facts.boot0;
        let mut opt_display_fuse = facts.display_fuse.map_or(0, |d| d.fuse);
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(g) = crate::ga10x::get(gpu_id) {
            if g.display_fused_off() {
                opt_display_fuse |= 1;
            }
        }
        let (bar0, bar0_size, bar1, bar1_size) = match facts.bars {
            Some(b) => (b.bar0, b.bar0_size, b.bar1, b.bar1_size),
            None => (0, 0, 0, 0),
        };
        let uses_gsp = facts.uses_gsp_rm();
        Some((
            boot0,
            opt_display_fuse,
            bar0,
            bar0_size,
            bar1,
            bar1_size,
            uses_gsp,
        ))
    }
}

/// Dedicated internal RM client ID owning display scanout VRAM buffers allocated by
/// `nvidia_rs_modeset.ko` out of `ControlNode.classes.memory`.
#[cfg(not(nv_rs_edu_guest))]
const MODESET_VRAM_CLIENT: u32 = 0xc1d0_f000;
#[cfg(not(nv_rs_edu_guest))]
static MODESET_VRAM_NEXT_HANDLE: AtomicU32 = AtomicU32::new(1);
/// 128-byte `NV_MEMORY_ALLOCATION_PARAMS` scratch in `.bss` (guarded by `nv_rs_rmapi_lock`)
/// to keep `modeset_vram_alloc` stack frames small and avoid `memset`.
#[cfg(not(nv_rs_edu_guest))]
static mut MODESET_VRAM_BLOCK: [u8; nv_rs_core::rmapi::memory::PARAMS] =
    [0; nv_rs_core::rmapi::memory::PARAMS];

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn modeset_bar1_window(node: &mut Node, gpu_id: u32) -> Option<(u64, u64)> {
    if let Some(g) = crate::ga10x::get(gpu_id) {
        return Some((g.mem.bar1_phys, g.mem.bar1_mapped));
    }
    let facts = node.gpus.facts_mut(gpu_id)?;
    let (bar1, bar1_size) = facts.bars.map_or((0, 0), |b| (b.bar1, b.bar1_size));
    let id_bytes = bar1_identity_bytes(gpu_id);
    if id_bytes != 0 && bar1 != 0 {
        return Some((bar1.saturating_add(bar1_identity_base(gpu_id)), id_bytes));
    }
    Some((bar1, bar1_size))
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn modeset_vram_window(node: &mut Node, gpu_id: u32) -> Option<(u64, u64, u64, u64, bool)> {
    let (bar1_phys_base, bar1_mapped) = unsafe { modeset_bar1_window(node, gpu_id)? };
    let is_turing_plus = node
        .gpus
        .facts_mut(gpu_id)
        .is_some_and(|f| ((f.boot0 >> 20) & 0x1ff) >= 0x160);
    if let Some(g) = crate::ga10x::get(gpu_id) {
        return Some((
            g.mem.info.heap_base,
            g.mem.client_last,
            bar1_phys_base,
            bar1_mapped,
            is_turing_plus,
        ));
    }
    let video = node.gpus.facts_mut(gpu_id)?.video?;
    Some((
        video.base,
        video.last,
        bar1_phys_base,
        bar1_mapped,
        is_turing_plus,
    ))
}

/// Allocates a contiguous VRAM scanout buffer for `nvidia_rs_modeset.ko` out of the
/// authoritative `ControlNode.classes.memory` allocator so `FB_GET_INFO_V2` and CUDA/UVM
/// share the exact same VRAM heap accounting.
///
/// `flags & 1 != 0` (`BAR1_MAPPABLE`) constrains the allocation to
/// `[heap_base, min(client_last, bar1_mapped - 1)]`.
/// `flags & 2 != 0` selects generic block-linear `pte_kind` (`0x06` Turing+, `0xfe` pre-Turing).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_alloc(
    gpu_id: u32,
    size: u64,
    align: u64,
    flags: u32,
    out: &mut crate::modeset_ffi::NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        if size == 0 || (align != 0 && !align.is_power_of_two()) {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let node_ptr = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node_ptr: *mut Node = ptr::null_mut();
        if !valid(node_ptr) {
            return -19; // -ENODEV
        }
        let node = &mut *node_ptr;
        let Some((heap_base, client_last, bar1_phys_base, bar1_mapped, is_turing_plus)) =
            modeset_vram_window(node, gpu_id)
        else {
            return -19; // -ENODEV
        };
        let bar1_req = (flags & 1) != 0;
        let region_last = if bar1_req {
            if bar1_phys_base == 0 || bar1_mapped == 0 {
                return -12; // -ENOMEM
            }
            client_last.min(bar1_mapped.saturating_sub(1))
        } else {
            client_last
        };
        if heap_base > region_last {
            return -12; // -ENOMEM
        }
        let region = nv_rs_core::rmapi::memory::VideoRegion {
            base: heap_base,
            last: region_last,
        };
        let block = &mut *ptr::addr_of_mut!(MODESET_VRAM_BLOCK);
        let mut i = 0usize;
        while i < block.len() {
            ptr::write_volatile(&mut block[i], 0);
            i += 1;
        }
        let wr32 = |buf: &mut [u8], off: usize, v: u32| {
            let b = v.to_le_bytes();
            buf[off] = b[0];
            buf[off + 1] = b[1];
            buf[off + 2] = b[2];
            buf[off + 3] = b[3];
        };
        let wr64 = |buf: &mut [u8], off: usize, v: u64| {
            wr32(buf, off, v as u32);
            wr32(buf, off + 4, (v >> 32) as u32);
        };
        let eff_align = align.max(nv_rs_core::rmapi::memory::FRAME);
        // NV_MEMORY_ALLOCATION_PARAMS: owner (+0), flags (+8), attr (+24), size (+64), alignment (+72).
        wr32(block, 0, MODESET_VRAM_CLIENT);
        wr32(block, 8, nv_rs_core::rmapi::memory::FLAG_ALIGNMENT_FORCE);
        // PHYSICALITY_CONTIGUOUS (2 << 27) | LOCATION_VIDMEM (0 << 25) | PAGE_SIZE_BIG/64K (2 << 23).
        wr32(block, 24, (2u32 << 27) | (2u32 << 23));
        wr64(block, 64, size);
        wr64(block, 72, eff_align);

        let granted = match node.classes.memory.video_alloc(gpu_id, block, &region) {
            Ok(v) => v,
            Err(st) if st == nv_rs_core::rmapi::status::INVALID_ARGUMENT => return EINVAL,
            Err(_) => return -12, // -ENOMEM
        };

        let mut handle = 0u32;
        for _ in 0..64 {
            let cand = MODESET_VRAM_NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
            if cand != 0
                && node
                    .classes
                    .memory
                    .find(MODESET_VRAM_CLIENT, cand)
                    .is_none()
            {
                handle = cand;
                break;
            }
        }
        if handle == 0 {
            return -12; // -ENOMEM
        }
        let pte_kind = if (flags & 2) != 0 {
            if is_turing_plus {
                0x06
            } else {
                0xfe
            }
        } else {
            0x00
        };
        if node
            .classes
            .memory
            .insert(nv_rs_core::rmapi::memory::Object {
                client: MODESET_VRAM_CLIENT,
                handle,
                gpu: gpu_id,
                size: granted.size,
                backing: nv_rs_core::rmapi::memory::Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .is_err()
        {
            return -12; // -ENOMEM
        }

        let is_bar1 = bar1_phys_base != 0
            && bar1_mapped != 0
            && granted
                .offset
                .checked_add(granted.size)
                .is_some_and(|end| end <= bar1_mapped);
        *out = crate::modeset_ffi::NvRsModesetVramAlloc {
            vram_offset: granted.offset,
            bar1_phys: if is_bar1 {
                bar1_phys_base.saturating_add(granted.offset)
            } else {
                0
            },
            size: granted.size,
            token: (u64::from(MODESET_VRAM_CLIENT) << 32) | u64::from(handle),
            pte_kind,
            bar1_mappable: u8::from(is_bar1),
            pad: [0; 6],
        };
        0
    }
}

/// Frees a VRAM scanout buffer previously allocated by [`modeset_vram_alloc`].
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_free(gpu_id: u32, token: u64) {
    unsafe {
        let client = (token >> 32) as u32;
        let handle = token as u32;
        if client != MODESET_VRAM_CLIENT || handle == 0 {
            return;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let node_ptr = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node_ptr: *mut Node = ptr::null_mut();
        if !valid(node_ptr) {
            return;
        }
        let node = &mut *node_ptr;
        if let Some(obj) = node.classes.memory.find(MODESET_VRAM_CLIENT, handle) {
            if gpu_id == 0 || obj.gpu == gpu_id {
                let _ = node.classes.memory.remove(MODESET_VRAM_CLIENT, handle);
            }
        }
    }
}

/// Resolves a client-owned RM video memory object (`0x0040` / `0x00003d06` imported FD)
/// into its VRAM offset, BAR1 physical address, size, and `pte_kind` so `nvidia_rs_modeset.ko`
/// can bind host-side `NV01_CONTEXT_DMA` descriptors for Ada/Ampere scanout.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn query_modeset_rm_mem(
    h_client: u32,
    h_memory: u32,
    out: &mut crate::modeset_ffi::NvRsModesetVramAlloc,
) -> i32 {
    unsafe {
        *out = crate::modeset_ffi::NvRsModesetVramAlloc::default();
        if h_client == 0 || h_memory == 0 {
            return -22; // -EINVAL
        }
        let node_ptr = RMAPI_NODE_PTR;
        if !valid(node_ptr) {
            return -19; // -ENODEV
        }
        let node = &mut *node_ptr;
        let Some(obj) = node.classes.memory.find(h_client, h_memory) else {
            return -2; // -ENOENT
        };
        let gpu_id = obj.gpu;
        match obj.backing {
            nv_rs_core::rmapi::memory::Backing::Video {
                offset,
                bytes,
                pte_kind,
                scatter_id,
                ..
            } => {
                if scatter_id != 0 || bytes == 0 {
                    return -22; // -EINVAL
                }
                let (bar1_phys_base, bar1_mapped) =
                    modeset_bar1_window(node, gpu_id).unwrap_or((0, 0));
                let is_bar1 = bar1_phys_base != 0
                    && bar1_mapped != 0
                    && offset
                        .checked_add(bytes)
                        .is_some_and(|end| end <= bar1_mapped);
                *out = crate::modeset_ffi::NvRsModesetVramAlloc {
                    vram_offset: offset,
                    bar1_phys: if is_bar1 {
                        bar1_phys_base.saturating_add(offset)
                    } else {
                        0
                    },
                    size: bytes,
                    token: 0,
                    pte_kind: pte_kind as u8,
                    bar1_mappable: u8::from(is_bar1),
                    pad: [0; 6],
                };
                0
            }
            _ => -19, // -ENODEV
        }
    }
}

/// Resolves the CPU-accessible BAR1 physical address for `[vram_offset, vram_offset + size)`
/// on `gpu_id`, returning `0` on success, `-19` (`-ENODEV`) if `gpu_id` is unknown,
/// `-22` (`-EINVAL`) on invalid range, or `-34` (`-ERANGE`) if outside the BAR1 window.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (acquired in strict `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` order).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn modeset_vram_bar1_info(
    gpu_id: u32,
    vram_offset: u64,
    size: u64,
    out_bar1_phys: &mut u64,
) -> i32 {
    unsafe {
        *out_bar1_phys = 0;
        if size == 0 {
            return EINVAL;
        }
        let Some(end) = vram_offset.checked_add(size) else {
            return EINVAL;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let node_ptr = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node_ptr: *mut Node = ptr::null_mut();
        if !valid(node_ptr) {
            return -19; // -ENODEV
        }
        let Some((bar1_phys_base, bar1_mapped)) = modeset_bar1_window(&mut *node_ptr, gpu_id)
        else {
            return -19; // -ENODEV
        };
        if bar1_phys_base == 0 || bar1_mapped == 0 || end > bar1_mapped {
            return -34; // -ERANGE
        }
        *out_bar1_phys = bar1_phys_base.saturating_add(vram_offset);
        0
    }
}

/// Looks up the `gpu_id` associated with an RM object `(client, handle)` under `nv_rs_rmapi_lock`.
#[inline(never)]
pub(crate) unsafe fn query_object_gpu_id(client: u32, handle: u32) -> Option<u32> {
    #[cfg(not(nv_rs_edu_guest))]
    let node = unsafe { RMAPI_NODE_PTR };
    #[cfg(nv_rs_edu_guest)]
    let node: *mut Node = ptr::null_mut();
    if !valid(node) {
        return None;
    }
    let node = unsafe { &*node };
    node.classes.find(client, handle).map(|e| e.gpu_id)
}

/// Executes a kernel-mode `rm_kernel_rmapi_op` command from `nvidia_rs_modeset.ko`
/// against the live `ControlNode` and GSP-RM (caller holds `nv_rs_rmapi_lock`).
///
/// `ops_cmd` layout verified against 580.178.04 `nv-kernel.o_binary` `rm_kernel_rmapi_op` (`0x115430`):
/// - `+0x00`: `u32` NVOS opcode:
///   - `0x00` = NVOS00 (`RM_FREE`, `0x10` B inline at `+8`)
///   - `0x02` = NVOS02 (`RM_ALLOC_MEMORY`, `0x38` B inline at `+8`, device-node semantics)
///   - `0x15` = NVOS64 (`RM_ALLOC` / `Nv04AllocWithAccessKernel`, `0x30` B inline at `+8`, `status` at `+0x28`)
///   - `0x20` = NVOS32 (`RM_VID_HEAP_CONTROL`, **pointer** at `+8` to `0xb8` B `NVOS32_PARAMETERS`)
///   - `0x21` = NVOS33 (`RM_MAP_MEMORY`, `0x38` B inline at `+8`)
///   - `0x22` = NVOS34 (`RM_UNMAP_MEMORY`, `0x20` B inline at `+8`)
///   - `0x27` = NVOS39 (`RM_ALLOC_CONTEXT_DMA2`, `0x38` B inline at `+8`)
///   - `0x2e` = NVOS46 (`RM_MAP_MEMORY_DMA`, `0x40` B inline at `+8`)
///   - `0x2f` = NVOS47 (`RM_UNMAP_MEMORY_DMA`, `0x30` B inline at `+8`)
///   - `0x31` = NVOS49 (`RM_BIND_CONTEXT_DMA`, `0x10` B inline at `+8`)
///   - `0x36` = NVOS54 (`RM_CONTROL`, `0x20` B inline at `+8`)
///   - `0x37` = NVOS55 (`RM_DUP_OBJECT`, `0x1c` B inline at `+8`)
///   - `0x3d` = NVOS61 (`AddVblankCallback`, handled in `modeset_ffi::nv_rs_modeset_op`)
///   - `0x3e` = NVOS57 (`RM_SHARE`, `0x18` B inline at `+8`)
#[inline(never)]
pub(crate) unsafe fn execute_kernel_rmapi_op(ops_cmd: *mut core::ffi::c_void) {
    unsafe {
        if ops_cmd.is_null() {
            return;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let node = RMAPI_NODE_PTR;
        #[cfg(nv_rs_edu_guest)]
        let node: *mut Node = ptr::null_mut();
        if !valid(node) {
            return;
        }
        let op = *(ops_cmd as *const u32);
        let (escape, top_len, control_node, is_ptr) = match op {
            0x00 => (0x29u32, 0x10usize, true, false), // NVOS00 -> NV_ESC_RM_FREE
            0x02 => (0x27u32, 0x38usize, false, false), // NVOS02 -> NV_ESC_RM_ALLOC_MEMORY
            0x15 => (0x2bu32, 0x30usize, true, false), // NVOS64 -> NV_ESC_RM_ALLOC
            0x20 => (0x4au32, 0xb8usize, true, true),  // NVOS32* -> NV_ESC_RM_VID_HEAP_CONTROL
            0x21 => (0x4eu32, 0x38usize, true, false), // NVOS33 -> NV_ESC_RM_MAP_MEMORY
            0x22 => (0x4fu32, 0x20usize, true, false), // NVOS34 -> NV_ESC_RM_UNMAP_MEMORY
            0x27 => (0x54u32, 0x38usize, true, false), // NVOS39 -> NV_ESC_RM_ALLOC_CONTEXT_DMA2
            0x2e => (0x57u32, 0x40usize, true, false), // NVOS46 -> NV_ESC_RM_MAP_MEMORY_DMA
            0x2f => (0x58u32, 0x30usize, true, false), // NVOS47 -> NV_ESC_RM_UNMAP_MEMORY_DMA
            0x31 => (0x59u32, 0x10usize, true, false), // NVOS49 -> NV_ESC_RM_BIND_CONTEXT_DMA
            0x36 => (0x2au32, 0x20usize, true, false), // NVOS54 -> NV_ESC_RM_CONTROL
            0x37 => (0x34u32, 0x1cusize, true, false), // NVOS55 -> NV_ESC_RM_DUP_OBJECT
            0x3e => (0x35u32, 0x18usize, true, false), // NVOS57 -> NV_ESC_RM_SHARE
            _ => return,
        };
        let top_ptr = if is_ptr {
            let p = *((ops_cmd as *const u8).add(8) as *const u64) as *mut u8;
            if p.is_null() {
                return;
            }
            p
        } else {
            (ops_cmd as *mut u8).add(8)
        };
        let top = slice::from_raw_parts_mut(top_ptr, top_len);
        const MODESET_OWNER: u64 = nv_rs_core::rmapi::server::KERNEL_MODESET_OWNER;
        let call = Call {
            caller: Caller {
                owner: MODESET_OWNER,
                pid: 0,
                admin: true,
                gpu_access: u32::MAX,
                pinned: false,
            },
            escape,
            control_node,
        };
        let (params_ptr, params_len) = match (&mut *node).prepare(&call, top) {
            Step::Finish(_) => return,
            Step::Copy { address, len } => (address as *mut u8, len),
        };
        let params = if !params_ptr.is_null() && params_len != 0 {
            slice::from_raw_parts_mut(params_ptr, params_len)
        } else {
            &mut []
        };
        let nested = match Node::nested_plan(top, params) {
            Some(plan) if plan.input != 0 && plan.len != 0 => {
                slice::from_raw_parts_mut(plan.input as *mut u8, plan.len)
            }
            _ => &mut [],
        };
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::ga10x::any_active() {
                if crate::gsp_route::pre(&mut *node, MODESET_OWNER, escape, top, params, nested)
                    .is_some()
                {
                    return;
                }
            }
            if escape == 0x57 && top.len() >= 60 {
                let h_client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let h_mem = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                if let Some(m) = (&*node).classes.memory.find(h_client, h_mem) {
                    if (&*node).server.client_owner(h_client) == Some(MODESET_OWNER)
                        && matches!(m.backing, nv_rs_core::rmapi::memory::Backing::UserPages { .. })
                        && crate::gsp_bringup::has_session_for(m.gpu)
                    {
                        top[0x38..0x3c].copy_from_slice(&0x56u32.to_le_bytes());
                        return;
                    }
                }
            }
            let local_mem_free = escape == 0x29
                && top.len() >= 12
                && (&*node)
                    .classes
                    .memory
                    .find(
                        u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                        u32::from_le_bytes([top[8], top[9], top[10], top[11]]),
                    )
                    .is_some_and(|m| {
                        matches!(m.backing, nv_rs_core::rmapi::memory::Backing::UserPages { .. })
                    });
            if !local_mem_free
                && crate::gsp_bringup::any_active_session()
                && matches!(escape, 0x29 | 0x2a | 0x2b | 0x34 | 0x57)
            {
                if let Some(target_gpu) = (&*node).escape_target_gpu_id(escape, top, params) {
                    if crate::gsp_bringup::has_session_for(target_gpu)
                        && crate::gsp_bringup::forward_escape(
                            target_gpu,
                            escape,
                            call.caller.admin,
                            top,
                            params,
                            nested,
                        )
                        .is_some()
                    {
                        if escape == 0x29 {
                            crate::gsp_route::post_forwarded_free(target_gpu, top);
                        }
                        return;
                    }
                }
            }
        }
        let mut pending = UserWrites::default();
        let _ver_guard = if is_build_version_escape(escape, top) {
            Some(VersionLockGuard::acquire())
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        let value = (&mut *node).execute_full(
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        #[cfg(nv_rs_edu_guest)]
        let value = (&mut *node).execute_full(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            top,
            params,
            nested,
            &mut pending,
        );
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x::any_active() {
            crate::gsp_route::post(
                &mut *node,
                &mut KernelOs,
                escape,
                top,
                params,
                MODESET_OWNER,
                value,
            );
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = value;
        for (index, write) in pending.writes[..pending.count].iter().enumerate() {
            let text = pending.text(index);
            let dst = write.address as *mut u8;
            let src = text.as_ptr();
            let len = text.len();
            if !dst.is_null() && len != 0 && (dst as usize) != (src as usize) {
                let mut i = 0;
                while i < len {
                    ptr::write_volatile(dst.add(i), *src.add(i));
                    i += 1;
                }
            }
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_gsp_compute_map<const R: usize, A: nv_rs_core::rmapi::slab::RmAlloc>(
    classes: &mut nv_rs_core::rmapi::gpu::GpuClasses<R, A>,
    client: u32,
    dma: u32,
    handle: u32,
    gpu_id: u32,
    space_pdb: u64,
    va: u64,
    map_st: nv_rs_abi::NvStatus,
    map_unconfirmed: bool,
    mut unmap_fn: impl FnMut(u32, u64, u64, u64) -> nv_rs_abi::NvStatus,
) -> Result<(), nv_rs_abi::NvStatus> {
    if map_st == nv_rs_abi::NvStatus::OK {
        match classes.record_dma_map(nv_rs_core::rmapi::gpu::DmaMapRecord {
            client,
            dma,
            memory: handle,
            resolved_mem: handle,
            gpu: gpu_id,
            space_pdb,
            va,
            size: 0x1000,
            phys_gpu: gpu_id,
            phys_size: 0x1000,
            phys_backing: None,
            pending_cleanup: false,
        }) {
            Ok(_) => Ok(()),
            Err(rec_st) => {
                let undo = unmap_fn(gpu_id, space_pdb, va, 0x1000);
                classes.cancel_dma_map(client, dma, va);
                if undo != nv_rs_abi::NvStatus::OK {
                    let _ = classes.record_dma_map(nv_rs_core::rmapi::gpu::DmaMapRecord {
                        client: 0,
                        dma: 0,
                        memory: 0,
                        resolved_mem: 0,
                        gpu: gpu_id,
                        space_pdb,
                        va,
                        size: 0x1000,
                        phys_gpu: gpu_id,
                        phys_size: 0x1000,
                        phys_backing: None,
                        pending_cleanup: true,
                    });
                    Err(undo)
                } else {
                    Err(rec_st)
                }
            }
        }
    } else {
        classes.cancel_dma_map(client, dma, va);
        if map_unconfirmed {
            let _ = classes.record_dma_map(nv_rs_core::rmapi::gpu::DmaMapRecord {
                client: 0,
                dma: 0,
                memory: 0,
                resolved_mem: 0,
                gpu: gpu_id,
                space_pdb,
                va,
                size: 0x1000,
                phys_gpu: gpu_id,
                phys_size: 0x1000,
                phys_backing: None,
                pending_cleanup: true,
            });
        }
        Err(map_st)
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn execute_gsp_compute_map(node: *mut Node, caller: &Caller, top: &mut [u8]) -> bool {
    unsafe {
        let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
        let dev_handle = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
        let dma = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
        let handle = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
        if !(&*node).server.client_owned_by(client, caller)
            || (&*node).server.object(client, handle).is_some()
        {
            return false;
        }
        let Some((gpu_id, chid)) = crate::gsp_bringup::find_compute_object_chid(0, client, handle)
        else {
            return false;
        };
        let in_va = u64::from_le_bytes([
            top[0x30], top[0x31], top[0x32], top[0x33], top[0x34], top[0x35], top[0x36], top[0x37],
        ]);
        let dma_mem = (&*node).classes.memory.find(client, dma);
        let va_space_handle = match dma_mem.map(|m| m.backing) {
            Some(nv_rs_core::rmapi::memory::Backing::Virtual { space, .. }) => space,
            _ => 0,
        };
        let space_dir = (&*node).classes.resolve_space_page_dir_checked_with_gpu(
            client,
            va_space_handle,
            dev_handle,
            dma,
        );
        let mut st = nv_rs_abi::NvStatus::OK;
        let mut va = 0u64;
        let space_pdb = match space_dir {
            Ok(Some((_, dir))) if dir.sysmem => {
                st = nv_rs_core::rmapi::status::NOT_SUPPORTED;
                0
            }
            Ok(Some((dir_gpu, _))) if dir_gpu != gpu_id => {
                st = nv_rs_abi::NvStatus::INVALID_ARGUMENT;
                0
            }
            Ok(Some((_, dir))) => dir.address,
            Ok(None) => 0,
            Err(r_st) => {
                st = r_st;
                0
            }
        };
        if st == nv_rs_abi::NvStatus::OK && dma_mem.is_some_and(|m| m.gpu != gpu_id) {
            st = nv_rs_abi::NvStatus::INVALID_ARGUMENT;
        }
        if st == nv_rs_abi::NvStatus::OK {
            if let Some(nv_rs_core::rmapi::memory::Backing::Virtual {
                range: Some(range), ..
            }) = dma_mem.map(|m| m.backing)
            {
                let raw_va = if in_va >= range.base && in_va <= range.last {
                    in_va
                } else if let Some(added) = range.base.checked_add(in_va) {
                    added
                } else {
                    st = nv_rs_abi::NvStatus::INVALID_ARGUMENT;
                    0
                };
                if st == nv_rs_abi::NvStatus::OK {
                    va = raw_va & !0xfff;
                    if va < range.base || va.checked_add(0xfff).is_none_or(|end| end > range.last) {
                        st = nv_rs_abi::NvStatus::INVALID_ARGUMENT;
                    }
                }
            } else if in_va != 0 {
                va = in_va & !0xfff;
            } else {
                va = (&*node)
                    .classes
                    .alloc_space_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000)
                    & !0xfff;
            }
        }
        if st == nv_rs_abi::NvStatus::OK {
            if space_pdb == 0 {
                st = nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
            } else if let Err(r_st) = (&mut *node)
                .classes
                .reserve_dma_map(client, dma, handle, gpu_id, space_pdb, va, 0x1000)
            {
                st = r_st;
            } else {
                crate::gsp_bringup::clear_last_map_unconfirmed(gpu_id);
                st = crate::gsp_bringup::map_vram_in_pdb(
                    gpu_id,
                    space_pdb,
                    va,
                    u64::from(chid) * 0x1000,
                    0x1000,
                    0x0f, // NV_MMU_PTE_KIND_SMSKED_MESSAGE
                );
                let map_unconfirmed = st != nv_rs_abi::NvStatus::OK
                    && crate::gsp_bringup::take_last_map_unconfirmed(gpu_id);
                let res = finish_gsp_compute_map(
                    &mut (*node).classes,
                    client,
                    dma,
                    handle,
                    gpu_id,
                    space_pdb,
                    va,
                    st,
                    map_unconfirmed,
                    |g, p, v, s| crate::gsp_bringup::unmap_in_pdb(g, p, v, s),
                );
                match res {
                    Ok(()) => {
                        let va_b = va.to_le_bytes();
                        top[0x30..0x38].copy_from_slice(&va_b);
                    }
                    Err(err_st) => {
                        st = err_st;
                    }
                }
            }
        }
        let st_b = st.0.to_le_bytes();
        top[0x38..0x3c].copy_from_slice(&st_b);
        true
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn handle_gsp_free_root_both<const C: usize, const R: usize, A: nv_rs_core::rmapi::slab::RmAlloc>(
    node: &ControlNode<C, R, A>,
    caller: &Caller,
    escape: u32,
    top: &mut [u8],
) -> Option<i32> {
    let route = nv_rs_core::gpu::gsp_msgq::classify_gsp_escape(escape, top);
    if route != nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::FreeRootBoth {
        return None;
    }
    if node.gsp_forward_allowed(caller, escape, top) {
        let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
        if let Err(gsp_st) = crate::gsp_bringup::free_client_on_all_sessions(client) {
            let b = gsp_st.0.to_le_bytes();
            top[12] = b[0];
            top[13] = b[1];
            top[14] = b[2];
            top[15] = b[3];
            return Some(0);
        }
    }
    None
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn should_skip_gpu_release_client(gpu_id: Option<u32>, client: u32) -> bool {
    gpu_id.is_some_and(|gid| {
        crate::gsp_bringup::gpu_has_dma_retained(gid)
            || crate::gsp_bringup::gpu_has_client_or_dma_retained(gid, client)
    })
}

/// Runs the escape and returns the ioctl result. `writes` receives up to three buffers to
/// copy to user memory and `write_count` their number.
///
/// # Safety
/// As for `nv_rs_rmapi_prepare`; `params` holds the `params_length` bytes that call asked
/// for; `nested` holds `nested_length` bytes when `nv_rs_rmapi_nested_plan` returned 1;
/// `writes` has room for three entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_execute(
    node: *mut Node,
    owner: u64,
    file_owner: u64,
    admin: bool,
    control_node: bool,
    gpu_access: u32,
    escape: u32,
    top: *mut u8,
    top_length: usize,
    params: *mut u8,
    params_length: usize,
    nested: *mut u8,
    nested_length: usize,
    writes: *mut RmapiWrite,
    write_count: *mut u32,
) -> i32 {
    unsafe {
        if !valid(node)
            || (top.is_null() && top_length != 0)
            || top_length > TOP_MAX
            || (params.is_null() && params_length != 0)
            || (nested.is_null() && nested_length != 0)
            || writes.is_null()
            || write_count.is_null()
        {
            return EINVAL;
        }
        ptr::write(write_count, 0);
        let top = block(top, top_length);
        #[cfg(not(nv_rs_edu_guest))]
        let caller_pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let caller_pid = 0u32;
        let caller = Caller {
            owner,
            pid: caller_pid,
            admin,
            gpu_access,
            pinned: false,
        };
        if escape == ESC_CHECK_VERSION_STR {
            // rm_perform_version_check; nv.c accepts it on the control node only.
            return if control_node {
                let _ver_guard = VersionLockGuard::acquire();
                (&mut *node).check_version_str(file_owner, top)
            } else {
                EINVAL
            };
        }
        #[cfg(not(nv_rs_edu_guest))]
        let mut gsp_mirror_free_status: Option<u32> = None;
        #[cfg(not(nv_rs_edu_guest))]
        let mut gsp_mirror_dup_status: Option<(u32, u32, bool)> = None;
        #[cfg(not(nv_rs_edu_guest))]
        let mut gsp_alloc_handled_gpu: Option<u32> = None;
        #[cfg(not(nv_rs_edu_guest))]
        {
            // Lazily sync current process Linux nice on RM ioctls so renice takes effect immediately
            // even before the periodic 250ms scanner runs.
            if matches!(escape, 0x2a | 0x2b) {
                let pid = nv_rs_current_tgid();
                let start_time = nv_rs_current_start_time();
                let uid = nv_rs_current_uid();
                let nice = nv_rs_current_nice();
                let has_desktop_cap = nv_rs_current_has_desktop_cap();
                let mut comm = [0u8; 16];
                nv_rs_current_comm(comm.as_mut_ptr(), comm.len());
                if (&mut *node).gpu_nice.update_linux_nice_with_sample(
                    pid,
                    start_time,
                    Some(uid),
                    nice,
                    Some(&comm),
                    Some(has_desktop_cap),
                ) > 0
                {
                    drain_gpu_nice_sync(node);
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let params_slice = block(params, params_length);
            let nested_slice = block(nested, nested_length);
            // GA10x GPUs run by GSP-RM are routed per GPU (gsp_route.rs)
            if crate::ga10x::any_active() {
                if let Some(v) = crate::gsp_route::pre(
                    &mut *node,
                    owner,
                    escape,
                    top,
                    params_slice,
                    nested_slice,
                ) {
                    return v;
                }
            }
            // Turing–Blackwell live GSP-RM RPC forwarding (`ALLOC`/`CONTROL`/`FREE`/`DUP_OBJECT`/
            // `MAP_MEMORY_DMA`/`UNMAP_MEMORY_DMA`/`IDLE_CHANNELS`), routed per-GPU so mixed
            // Pre-GSP (GV100) + GSP-RM hosts never misroute Pre-GSP escapes (#127).
            if escape == 0x57 && top.len() >= 60 {
                let h_client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let h_mem = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                if let Some(m) = (&*node).classes.memory.find(h_client, h_mem) {
                    if (&*node).server.client_owner(h_client) == Some(owner)
                        && matches!(m.backing, nv_rs_core::rmapi::memory::Backing::UserPages { .. })
                        && crate::gsp_bringup::has_session_for(m.gpu)
                    {
                        top[0x38..0x3c].copy_from_slice(&0x56u32.to_le_bytes());
                        return 0;
                    }
                }
            }
            let local_mem_free = escape == 0x29
                && top.len() >= 12
                && (&*node)
                    .classes
                    .memory
                    .find(
                        u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                        u32::from_le_bytes([top[8], top[9], top[10], top[11]]),
                    )
                    .is_some_and(|m| {
                        matches!(m.backing, nv_rs_core::rmapi::memory::Backing::UserPages { .. })
                    });
            if !local_mem_free && crate::gsp_bringup::any_active_session() {
                let route = nv_rs_core::gpu::gsp_msgq::classify_gsp_escape(escape, top);
                if route == nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::FreeRootBoth {
                    if let Some(rc) = handle_gsp_free_root_both(&*node, &caller, escape, top) {
                        return rc;
                    }
                } else {
                    let target_gpu = (&*node).escape_target_gpu_id(escape, top, params_slice);
                    let target_is_gsp_bringup = match target_gpu {
                        Some(gid) => crate::gsp_bringup::has_session_for(gid),
                        None => !crate::ga10x::any_active(),
                    };
                    if target_is_gsp_bringup {
                    let is_local_class = |class: u32| {
                        matches!(
                            class,
                            0x0000
                                | 0x0002
                                | 0x0041
                                | 0xcb33
                                | 0x00da
                                | 0x00de
                                | 0x00fe
                                | 0x003e
                                | 0x003f
                                | 0x0040
                                | 0x0070
                                | 0x0071
                                | 0x50a0
                        )
                    };
                    let skip_gsp_for_local_obj = match escape {
                        0x29 if top.len() >= 0x10 => {
                            let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                            let object = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                            object != client
                                && (&*node)
                                    .server
                                    .object(client, object)
                                    .is_some_and(|o| is_local_class(o.class))
                        }
                        0x34 if top.len() >= 0x1c => {
                            let src_client =
                                u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                            let src_handle =
                                u32::from_le_bytes([top[16], top[17], top[18], top[19]]);
                            (&*node)
                                .server
                                .object(src_client, src_handle)
                                .is_some_and(|o| is_local_class(o.class))
                        }
                        _ => false,
                    };
                    // Only the caller's own clients (and share-permitted dup sources) are
                    // forwarded; anything else falls through to `execute_full`, which applies
                    // the client and share checks.
                    if !skip_gsp_for_local_obj && (&*node).gsp_forward_allowed(&caller, escape, top)
                    {
                        let route_gpu = target_gpu.unwrap_or(0);
                        match route {
                            nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::ForwardGsp => {
                                if let Some((gsp_st, handled_gpu)) =
                                    crate::gsp_bringup::forward_escape_with_gpu(
                                        route_gpu,
                                        escape,
                                        admin,
                                        top,
                                        params_slice,
                                        nested_slice,
                                    )
                                {
                                    if handled_gpu != 0 {
                                        if matches!(escape, 0x2a | 0x2b | 0x57 | 0x58)
                                            && top.len() >= 4
                                        {
                                            let c = u32::from_le_bytes([
                                                top[0], top[1], top[2], top[3],
                                            ]);
                                            (&mut *node).server.record_client_gpu(c, handled_gpu);
                                        } else if escape == 0x34 && top.len() >= 16 {
                                            let c = u32::from_le_bytes([
                                                top[0], top[1], top[2], top[3],
                                            ]);
                                            let c_src = u32::from_le_bytes([
                                                top[12], top[13], top[14], top[15],
                                            ]);
                                            (&mut *node).server.record_client_gpu(c, handled_gpu);
                                            (&mut *node)
                                                .server
                                                .record_client_gpu(c_src, handled_gpu);
                                        }
                                    }
                                    // Mirror GSP-RM channel groups, context shares, and GPFIFO channels
                                    // as lightweight `Kind::BinaryApi` placeholders without R580 param-size
                                    // checks (R620 uses 32 B / 16 B / 376 B vs R580 20 B / 12 B / 368 B).
                                    let mirror_gsp_placeholder = escape == 0x2b
                                        && top.len() >= 0x20
                                        && gsp_st == nv_rs_abi::NvStatus::OK
                                        && matches!(
                                            u32::from_le_bytes([
                                                top[12], top[13], top[14], top[15]
                                            ]),
                                            0xa06c
                                                | 0x9067
                                                | 0xc36f
                                                | 0xc46f
                                                | 0xc56f
                                                | 0xc76f
                                                | 0xc86f
                                                | 0xc96f
                                                | 0xca6f
                                                | 0xcb6f
                                        );
                                    if mirror_gsp_placeholder {
                                        let client =
                                            u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                                        let parent =
                                            u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                                        let object =
                                            u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                                        let class = u32::from_le_bytes([
                                            top[12], top[13], top[14], top[15],
                                        ]);
                                        let mirror_st = (&mut *node).mirror_gsp_placeholder(
                                            &caller, client, parent, object, class,
                                        );
                                        if mirror_st != nv_rs_abi::NvStatus::OK {
                                            let _ =
                                                crate::gsp_bringup::retire_or_track_remote_alloc(
                                                    handled_gpu,
                                                    client,
                                                    parent,
                                                    object,
                                                );
                                            let status_off =
                                                if top.len() >= 0x30 { 40 } else { 28 };
                                            let b = mirror_st.0.to_le_bytes();
                                            top[status_off..status_off + 4].copy_from_slice(&b);
                                        }
                                        return 0;
                                    }
                                    // Mirror core hierarchy, BAR0/shared-data objects, and locally-parented
                                    // OS events (`0x05`/`0x79`, e.g. subdevice non-stall GR0/CE notifiers)
                                    // into ControlNode so CPU-RM queries, `mmap`, and `nv_rs_gpu_events`
                                    // hardware MSI wakeups see them.
                                    let mirror_alloc = escape == 0x2b
                                        && top.len() >= 0x20
                                        && gsp_st == nv_rs_abi::NvStatus::OK
                                        && {
                                            let cls = u32::from_le_bytes([
                                                top[12], top[13], top[14], top[15],
                                            ]);
                                            matches!(
                                                cls,
                                                0x80 | 0x2080
                                                    | 0x90f1
                                                    | 0xc361
                                                    | 0xc461
                                                    | 0xc561
                                                    | 0xc661
                                                    | 0xc761
                                                    | 0x90e6
                                                    | 0xde
                                            ) || (matches!(cls, 0x05 | 0x79) && {
                                                let cl = u32::from_le_bytes([
                                                    top[0], top[1], top[2], top[3],
                                                ]);
                                                let par = u32::from_le_bytes([
                                                    top[4], top[5], top[6], top[7],
                                                ]);
                                                (&*node).server.object(cl, par).is_some()
                                            })
                                        };
                                    let mirror_free = escape == 0x29 && top.len() >= 0x10;
                                    let mirror_dup = escape == 0x34
                                        && top.len() >= 0x1c
                                        && gsp_st == nv_rs_abi::NvStatus::OK;
                                    if mirror_alloc {
                                        gsp_alloc_handled_gpu = Some(handled_gpu);
                                    } else if mirror_free {
                                        let remote_retired = gsp_st == nv_rs_abi::NvStatus::OK
                                            || gsp_st == nv_rs_abi::NvStatus(0x57);
                                        if !remote_retired {
                                            // Keep CPU-RM object synchronized with GSP-RM: do not
                                            // destroy the local mirror when GSP has not confirmed FREE.
                                            let b = gsp_st.0.to_le_bytes();
                                            top[12] = b[0];
                                            top[13] = b[1];
                                            top[14] = b[2];
                                            top[15] = b[3];
                                            return 0;
                                        }
                                        crate::gsp_route::post_forwarded_free(handled_gpu, top);
                                        gsp_mirror_free_status = Some(gsp_st.0);
                                    } else if mirror_dup {
                                        let src_client = u32::from_le_bytes([
                                            top[12], top[13], top[14], top[15],
                                        ]);
                                        let src_obj = u32::from_le_bytes([
                                            top[16], top[17], top[18], top[19],
                                        ]);
                                        let src_mirrored =
                                            (&*node).server.object(src_client, src_obj).is_some();
                                        gsp_mirror_dup_status =
                                            Some((gsp_st.0, handled_gpu, src_mirrored));
                                    } else {
                                        return 0;
                                    }
                                }
                            }
                            nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::FreeRootBoth
                            | nv_rs_core::gpu::gsp_msgq::GspEscapeRoute::LocalOnly => {}
                        }
                    }
                }
                }
            }
            if escape == 0x29 && top.len() >= 0x10 {
                let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let object = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if client != 0
                    && object == client
                    && (&*node).server.client_owner(client).is_some()
                    && (admin || (&*node).server.client_owned_by(client, &caller))
                    && crate::gsp_bringup::client_retained_by_dma_session(client, |gpu_id| {
                        (&*node).client_has_gpu_dependency(client, gpu_id)
                    })
                {
                    let b = nv_rs_core::rmapi::status::STATE_IN_USE.0.to_le_bytes();
                    top[12] = b[0];
                    top[13] = b[1];
                    top[14] = b[2];
                    top[15] = b[3];
                    return 0;
                }
            }
            // Live PMU/MIG controls run before `execute_full`, so they get its client check
            // here: the caller must own `hClient`.
            if escape == 0x2a
                && top.len() >= 32
                && (&*node).server.client_owned_by(
                    u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                    &caller,
                )
            {
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if cmd == 0x2080_1702 {
                    (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).service_all_interrupts();
                } else if let Some(target_gpu) =
                    (&*node).escape_target_gpu_id(escape, top, params_slice)
                {
                    if !crate::ga10x::is_ga10x(target_gpu)
                        && !crate::gsp_bringup::has_session_for(target_gpu)
                    {
                        if let Some(st) = (&mut *ptr::addr_of_mut!(LIVE_ENGINES))
                            .handle_pmu_mig_control(target_gpu, cmd, params_slice)
                        {
                            let b = st.0.to_le_bytes();
                            top[28] = b[0];
                            top[29] = b[1];
                            top[30] = b[2];
                            top[31] = b[3];
                            return 0;
                        }
                    }
                }
            }
        }
        let call = Call {
            caller,
            escape,
            control_node,
        };
        let mut pending = UserWrites::default();
        let _ver_guard = if is_build_version_escape(escape, top) {
            Some(VersionLockGuard::acquire())
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        let mut local_interleave_req: Option<(u32, [u8; 4])> = None;
        #[cfg(not(nv_rs_edu_guest))]
        if escape == 0x2a
            && top.len() >= 32
            && params_length == 4
            && !params.is_null()
            && (&*node).server.client_owned_by(
                u32::from_le_bytes([top[0], top[1], top[2], top[3]]),
                &caller,
            )
        {
            let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
            let object = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
            let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
            if matches!(cmd, 0xa06c_0107 | 0xa06f_0109)
                && (&*node).classes.find(client, object).is_some_and(|e| {
                    (cmd == 0xa06c_0107 && e.kind == nv_rs_core::rmapi::gpu::Kind::ChannelGroup)
                        || (cmd == 0xa06f_0109 && e.kind == nv_rs_core::rmapi::gpu::Kind::Channel)
                })
            {
                let p = block(params, params_length);
                let orig = [p[0], p[1], p[2], p[3]];
                let req_level = u32::from_le_bytes(orig);
                if req_level > 2 {
                    let b = nv_rs_core::rmapi::status::INVALID_ARGUMENT.0.to_le_bytes();
                    top[28] = b[0];
                    top[29] = b[1];
                    top[30] = b[2];
                    top[31] = b[3];
                    return 0;
                }
                let has_nice_cap = nv_rs_os_capable_admin() || nv_rs_os_capable_nice();
                let can_unpriv_high = on_can_unpriv_high_interleave(&(&*node).gpu_nice);
                let eff_level = on_interleave_request(
                    &mut (&mut *node).gpu_nice,
                    client,
                    object,
                    req_level,
                    has_nice_cap,
                )
                .unwrap_or(req_level);
                if !has_nice_cap && (eff_level != 2 || !can_unpriv_high) {
                    let b = nv_rs_core::rmapi::status::INSUFFICIENT_PERMISSIONS
                        .0
                        .to_le_bytes();
                    top[28] = b[0];
                    top[29] = b[1];
                    top[30] = b[2];
                    top[31] = b[3];
                    return 0;
                }
                let b = eff_level.to_le_bytes();
                p[0] = b[0];
                p[1] = b[1];
                p[2] = b[2];
                p[3] = b[3];
                local_interleave_req = Some((eff_level, orig));
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        let value = if escape == 0x57
            && top.len() >= 0x40
            && crate::gsp_bringup::any_active_session()
            && execute_gsp_compute_map(node, &caller, top)
        {
            0
        } else {
            let v = (&mut *node).execute_full_with_file_owner(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                &call,
                file_owner,
                top,
                block(params, params_length),
                block(nested, nested_length),
                &mut pending,
            );
            if let Some(handled_gpu) = gsp_alloc_handled_gpu {
                if escape == 0x2b && top.len() >= 0x20 {
                    let status_off = if top.len() >= 0x30 { 40 } else { 28 };
                    let local_st = u32::from_le_bytes([
                        top[status_off],
                        top[status_off + 1],
                        top[status_off + 2],
                        top[status_off + 3],
                    ]);
                    let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                    let parent = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                    let object = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                    let class = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
                    if local_st != 0 {
                        let _ = crate::gsp_bringup::retire_or_track_remote_alloc(
                            handled_gpu,
                            client,
                            parent,
                            object,
                        );
                    } else if class == 0x90f1 {
                        if let Some(pde3) =
                            crate::gsp_bringup::allocated_vaspace_pdb(handled_gpu, client, object)
                        {
                            let _ = (&mut *node).classes.set_split_vas_directory(
                                client,
                                object,
                                Some(nv_rs_core::rmapi::channel::PageDir {
                                    address: pde3,
                                    entries: 512,
                                    sysmem: false,
                                }),
                            );
                        }
                    } else if class == 0x80 {
                        if let Some(pde3) = crate::gsp_bringup::allocated_device_default_pdb(
                            handled_gpu,
                            client,
                            object,
                        ) {
                            let _ = (&mut *node).classes.set_device_default_directory(
                                client,
                                object,
                                Some(nv_rs_core::rmapi::channel::PageDir {
                                    address: pde3,
                                    entries: 512,
                                    sysmem: false,
                                }),
                            );
                        }
                    }
                }
            }
            if let Some(gsp_st) = gsp_mirror_free_status {
                crate::gsp_bringup::drain_deferred_vas_reclaims(0, |pdb| {
                    (&*node).classes.has_pdb_references(pdb)
                });
                if top.len() >= 16 {
                    let b = gsp_st.to_le_bytes();
                    top[12] = b[0];
                    top[13] = b[1];
                    top[14] = b[2];
                    top[15] = b[3];
                }
            } else if let Some((gsp_st, handled_gpu, src_mirrored)) = gsp_mirror_dup_status {
                if top.len() >= 28 {
                    let dst_client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                    let dst_parent = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                    let dst_obj = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                    let local_st = u32::from_le_bytes([top[24], top[25], top[26], top[27]]);
                    if gsp_st == 0 && src_mirrored && local_st != 0 {
                        // Local mirror dup failed for a mirrored source: compensate the
                        // remote GSP dup and preserve `local_st` instead of reporting OK.
                        let _ = crate::gsp_bringup::retire_or_track_remote_alloc(
                            handled_gpu,
                            dst_client,
                            dst_parent,
                            dst_obj,
                        );
                    } else {
                        if gsp_st == 0 {
                            record_gsp_dup_routing_if_unmirrored(
                                &mut *node,
                                handled_gpu,
                                dst_client,
                                dst_parent,
                                dst_obj,
                            );
                        }
                        let b = gsp_st.to_le_bytes();
                        top[24] = b[0];
                        top[25] = b[1];
                        top[26] = b[2];
                        top[27] = b[3];
                    }
                }
            }
            v
        };
        #[cfg(not(nv_rs_edu_guest))]
        let local_interleave_eff = if let Some((eff_level, orig)) = local_interleave_req {
            let p = block(params, params_length);
            if p.len() >= 4 {
                p[0] = orig[0];
                p[1] = orig[1];
                p[2] = orig[2];
                p[3] = orig[3];
            }
            Some(eff_level)
        } else {
            None
        };
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x::any_active() {
            crate::gsp_route::post(
                &mut *node,
                &mut KernelOs,
                escape,
                top,
                block(params, params_length),
                owner,
                value,
            );
        }
        #[cfg(not(nv_rs_edu_guest))]
        if value == 0 {
            // Sync live PMGR power limit (`0x2080e61e` `nvidia-smi -pl`) into per-GPU governor
            // on ALL GPU paths (including Pre-GSP Volta/GV100 where `ga10x::any_active()` is false, #136).
            if escape == 0x2a && top.len() >= 32 {
                let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let object = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                let st = u32::from_le_bytes([top[28], top[29], top[30], top[31]]);
                if matches!(cmd, 0xa06c_0107 | 0xa06f_0109) {
                    let p = block(params, params_length);
                    let attempted_lvl = local_interleave_eff
                        .or_else(|| {
                            (p.len() >= 4).then(|| u32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                        })
                        .and_then(nv_rs_core::gpu_nice::InterleaveLevel::from_u32);
                    if st == 0 {
                        if let Some(lvl) = attempted_lvl {
                            (&mut *node)
                                .gpu_nice
                                .reconcile_direct_interleave_write(client, object, lvl);
                            drain_gpu_nice_sync_node(&mut *node);
                        } else {
                            (&mut *node)
                                .gpu_nice
                                .invalidate_tsg_by_obj(client, object, None);
                        }
                    } else if st == 0x65 {
                        (&mut *node)
                            .gpu_nice
                            .invalidate_tsg_by_obj(client, object, attempted_lvl);
                    }
                } else if cmd == 0xa06c_0103 && params_length >= 8 {
                    let p = block(params, params_length);
                    if p.len() >= 8 {
                        let written_us =
                            u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]);
                        if st == 0 {
                            (&mut *node)
                                .gpu_nice
                                .reconcile_direct_timeslice_write(client, object, written_us);
                            drain_gpu_nice_sync_node(&mut *node);
                        } else if st == 0x65 {
                            (&mut *node).gpu_nice.invalidate_tsg_timeslice_by_obj(
                                client,
                                object,
                                Some(written_us),
                            );
                        }
                    }
                }
                if st == 0 {
                    if let Some(gid) =
                        (&*node).escape_target_gpu_id(escape, top, block(params, params_length))
                    {
                        if cmd == 0x2080_e61e {
                            if let Some(f) = (&mut *node).gpus.facts_mut(gid) {
                                set_gpu_power_limit_mw(gid, f.power_limit_mw);
                                unsafe extern "C" {
                                    fn nv_rs_rmapi_set_power_cap_mw(gpu_id: u32, power_cap_mw: u32);
                                }
                                nv_rs_rmapi_set_power_cap_mw(gid, f.power_limit_mw);
                            }
                        } else if (cmd & 0xffff_0000) == 0xa06f_0000
                            || (cmd & 0xffff_0000) == 0xc36f_0000
                            || (cmd & 0xffff_0000) == 0xa06c_0000
                        {
                            // Channel/TSG schedule or kick control: wake idle P-state governor (#169).
                            signal_gpu_activity(gid);
                        }
                    }
                }
            } else if escape == 0x2b {
                // RM object/channel allocation targeting a GPU wakes idle P-state governor (#169).
                if let Some(gid) =
                    (&*node).escape_target_gpu_id(escape, top, block(params, params_length))
                {
                    signal_gpu_activity(gid);
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if value == 0 && escape == 0x2b && top.len() >= 0x20 {
            let class = u32::from_le_bytes([top[12], top[13], top[14], top[15]]);
            let st = if top.len() >= 0x30 {
                u32::from_le_bytes([top[40], top[41], top[42], top[43]])
            } else {
                u32::from_le_bytes([top[28], top[29], top[30], top[31]])
            };
            if st == 0 {
                let client = u32::from_le_bytes([top[0], top[1], top[2], top[3]]);
                let parent = u32::from_le_bytes([top[4], top[5], top[6], top[7]]);
                let handle = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
                if class == 0xa06c {
                    if let Some(gpu_id) = (&*node)
                        .classes
                        .channels
                        .group(client, handle)
                        .map(|g| g.gpu)
                    {
                        if !crate::ga10x::is_ga10x(gpu_id)
                            && !crate::gsp_bringup::has_session_for(gpu_id)
                        {
                            let eng_type = if params_length >= 16 {
                                let p = block(params, params_length);
                                u32::from_le_bytes([p[12], p[13], p[14], p[15]])
                            } else {
                                1
                            };
                            if let Some(pol) =
                                on_tsg_alloc(&mut *node, gpu_id, client, handle, eng_type)
                            {
                                (&mut *node)
                                    .gpu_nice
                                    .set_tsg_channel_preempt_supported(client, handle, false);
                                let (st_sched, il_mode) = {
                                    let classes = &mut (&mut *node).classes;
                                    let mut os = KernelOs;
                                    classes.channels.set_scheduling_report_with_memory(
                                        &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                        &mut classes.memory,
                                        &mut os,
                                        client,
                                        handle,
                                        pol.timeslice_us,
                                        pol.interleave as u8,
                                    )
                                };
                                if st_sched == nv_rs_core::rmapi::status::OK {
                                    (&mut *node).gpu_nice.confirm_tsg_applied_with_fallback(
                                        client,
                                        handle,
                                        pol,
                                        il_mode == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback,
                                    );
                                } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                                    (&mut *node)
                                        .gpu_nice
                                        .mark_tsg_partial_unknown(client, handle, pol);
                                } else {
                                    (&mut *node).gpu_nice.mark_tsg_needs_sync(client, handle);
                                }
                            }
                        }
                    }
                } else if matches!(
                    class,
                    0xb06f
                        | 0xc06f
                        | 0xc36f
                        | 0xc46f
                        | 0xc56f
                        | 0xc76f
                        | 0xc86f
                        | 0xc96f
                        | 0xca6f
                        | 0xcb6f
                ) {
                    if let Some(ch) = (&*node).classes.channels.channel(client, handle) {
                        let gpu_id = ch.gpu;
                        let tsg_handle = ch.group;
                        let rm_group = ch.rm_group;
                        if tsg_handle != 0
                            && !crate::ga10x::is_ga10x(gpu_id)
                            && !crate::gsp_bringup::has_session_for(gpu_id)
                        {
                            if rm_group != 0 {
                                let eng_type = (&*node)
                                    .classes
                                    .channels
                                    .group(client, rm_group)
                                    .map_or(1, |g| g.engine_param);
                                if let Some(pol) =
                                    on_tsg_alloc(&mut *node, gpu_id, client, rm_group, eng_type)
                                {
                                    (&mut *node)
                                        .gpu_nice
                                        .set_tsg_channel_preempt_supported(client, rm_group, false);
                                    let (st_sched, il_mode) = {
                                        let classes = &mut (&mut *node).classes;
                                        let mut os = KernelOs;
                                        classes.channels.set_scheduling_report_with_memory(
                                            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                                            &mut classes.memory,
                                            &mut os,
                                            client,
                                            rm_group,
                                            pol.timeslice_us,
                                            pol.interleave as u8,
                                        )
                                    };
                                    if st_sched == nv_rs_core::rmapi::status::OK {
                                        (&mut *node).gpu_nice.confirm_tsg_applied_with_fallback(
                                            client,
                                            rm_group,
                                            pol,
                                            il_mode == nv_rs_core::rmapi::channel::RunlistInterleaveMode::UniformFallback,
                                        );
                                    } else if st_sched == nv_rs_abi::NvStatus(0x65) {
                                        (&mut *node)
                                            .gpu_nice
                                            .mark_tsg_partial_unknown(client, rm_group, pol);
                                    } else {
                                        (&mut *node).gpu_nice.mark_tsg_needs_sync(client, rm_group);
                                    }
                                }
                            }
                            let _ = on_channel_alloc(
                                &mut (&mut *node).gpu_nice,
                                client,
                                tsg_handle,
                                handle,
                                false,
                            );
                        }
                    }
                } else if (class & 0xff) == 0xc0 {
                    if let Some(ch) = (&*node).classes.channels.channel(client, parent) {
                        if ch.group != 0
                            && !crate::ga10x::is_ga10x(ch.gpu)
                            && !crate::gsp_bringup::has_session_for(ch.gpu)
                        {
                            let _ = on_channel_alloc(
                                &mut (&mut *node).gpu_nice,
                                client,
                                ch.group,
                                parent,
                                true,
                            );
                        }
                    }
                }
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let value = (&mut *node).execute_full_with_file_owner(
            &mut KernelOs,
            &mut nv_rs_core::rmapi::channel::NoEngine,
            &call,
            file_owner,
            top,
            block(params, params_length),
            block(nested, nested_length),
            &mut pending,
        );
        for (index, write) in pending.writes[..pending.count].iter().enumerate() {
            let mut out_write = RmapiWrite {
                address: write.address,
                data: write.text.as_ptr(),
                length: write.text.len(),
                inline_data: [0; 64],
                use_inline: false,
            };
            if write.is_driver_version && pending.driver_version_len != 0 {
                let len = pending.driver_version_len.min(63);
                let mut i = 0usize;
                while i <= len {
                    out_write.inline_data[i] = core::hint::black_box(pending.driver_version[i]);
                    i += 1;
                }
                out_write.data = ptr::null();
                out_write.length = len + 1;
                out_write.use_inline = true;
            }
            ptr::write(writes.add(index), out_write);
        }
        ptr::write(write_count, pending.count as u32);
        value
    }
}

/// A parameter or string copy faulted; see `ControlNode::copy_fault`.
///
/// # Safety
/// `top` holds `top_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_copy_fault(
    escape: u32,
    top: *mut u8,
    top_length: usize,
    output: bool,
) -> i32 {
    unsafe {
        if top.is_null() || top_length > TOP_MAX {
            return EINVAL;
        }
        Node::copy_fault(escape, block(top, top_length), output)
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn retry_retained_gsp_clients_in<
    const C: usize,
    const R: usize,
    A: nv_rs_core::rmapi::slab::RmAlloc,
>(
    node: &mut ControlNode<C, R, A>,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
) {
    let mut retained = [0u32; 16];
    let mut skip = 0usize;
    loop {
        let mut count = 0usize;
        let mut seen = 0usize;
        node.for_each_client_of_owner(RETAINED_GSP_OWNER, |client| {
            if seen >= skip && count < retained.len() {
                retained[count] = client;
                count += 1;
            }
            seen += 1;
        });
        if count == 0 {
            break;
        }
        let mut freed_any = false;
        for &client in &retained[..count] {
            if crate::gsp_bringup::any_active_session()
                && crate::gsp_bringup::free_client_on_all_sessions(client).is_err()
            {
                continue;
            }
            if crate::gsp_bringup::client_active_on_any_session_or_dma_retained(client, |gpu_id| {
                node.client_has_gpu_dependency(client, gpu_id)
            }) {
                continue;
            }
            crate::gsp_bringup::remove_client_tracking(client);
            if node.close_client_full(os, engine, client) {
                freed_any = true;
            }
        }
        if !freed_any {
            skip = skip.saturating_add(count);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn retry_retained_gsp_clients(node: *mut Node) {
    unsafe {
        retry_retained_gsp_clients_in(
            &mut *node,
            &mut KernelOs,
            &mut *ptr::addr_of_mut!(LIVE_ENGINES),
        );
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn close_owner_with_gsp<const C: usize, const R: usize, A: nv_rs_core::rmapi::slab::RmAlloc>(
    node: &mut ControlNode<C, R, A>,
    os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
    engine: &mut dyn nv_rs_core::rmapi::channel::Engine,
    owner: u64,
) -> usize {
    retry_retained_gsp_clients_in(node, os, engine);
    let mut freed_gsp = 0usize;
    let has_active = crate::gsp_bringup::any_active_session();
    let has_retained_dma = crate::gsp_bringup::any_dma_retained_session();
    if has_active || has_retained_dma {
        let mut batch = [0u32; 16];
        loop {
            let count = node.clients_of_owner(owner, &mut batch);
            if count == 0 {
                break;
            }
            for &client in &batch[..count] {
                let remote_failed =
                    has_active && crate::gsp_bringup::free_client_on_all_sessions(client).is_err();
                let retained_dma = !remote_failed
                    && crate::gsp_bringup::client_retained_by_dma_session(client, |gpu_id| {
                        node.client_has_gpu_dependency(client, gpu_id)
                    });
                if remote_failed || retained_dma {
                    // Remote GSP FREE failed/unconfirmed or an unquiesced GPU session
                    // (`dma_retained`) can still reach this client's backing: retain the client
                    // under a dead sentinel owner so local memory objects and DMA mappings stay
                    // pinned until a later retry or GPU teardown quiesces GSP.
                    let _ = node.retain_client_owner(client, RETAINED_GSP_OWNER);
                } else {
                    crate::gsp_bringup::remove_client_tracking(client);
                    if node.close_client_full(os, engine, client) {
                        freed_gsp += 1;
                    }
                }
            }
        }
    } else {
        node.server.for_each_client_of_owner(owner, |client| {
            crate::gsp_bringup::remove_client_tracking(client);
        });
    }
    let freed_rest = node.close_full(os, engine, owner);
    crate::gsp_bringup::drain_deferred_vas_reclaims(0, |pdb| node.classes.has_pdb_references(pdb));
    freed_gsp + freed_rest
}

/// The file identified by `owner` was released: its clients are freed.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_close(node: *mut Node, owner: u64) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        if owner == CLOSE_SHUTDOWN_OWNER {
            #[cfg(not(nv_rs_edu_guest))]
            {
                crate::ga10x::end_all();
                crate::gsp_bringup::teardown_all_gsp_sessions();
                (&mut *ptr::addr_of_mut!(LIVE_ENGINES)).clear_and_free();
                RMAPI_NODE_PTR = ptr::null_mut();
            }
            ptr::drop_in_place(node);
            return 0;
        }
        #[cfg(not(nv_rs_edu_guest))]
        crate::gsp_route::close(&mut (*node).gpu_nice, owner);
        #[cfg(not(nv_rs_edu_guest))]
        {
            close_owner_with_gsp(
                &mut *node,
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                owner,
            ) as i32
        }
        #[cfg(nv_rs_edu_guest)]
        {
            (&mut *node).close_with(&mut KernelOs, owner) as i32
        }
    }
}

/// A file of the device node `minor` was opened; the first one attaches the GPU.
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_open(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        match (&mut *node).gpu_open(minor) {
            Ok(()) => {
                #[cfg(not(nv_rs_edu_guest))]
                if let Some(gpu_id) = (&*node).gpus.gpu_id_of_minor(minor) {
                    if let Some(uuid) = crate::gsp_bringup::static_info_uuid(gpu_id) {
                        let name =
                            crate::gsp_bringup::static_info_name(gpu_id).unwrap_or([0u8; 64]);
                        (&mut *node).set_gpu_gsp_static_info_by_id(gpu_id, uuid, name);
                    }
                    if let Some(short_name) = crate::gsp_bringup::static_info_short_name(gpu_id) {
                        let subrev =
                            crate::gsp_bringup::static_info_subrevision(gpu_id).unwrap_or(0);
                        (&mut *node).set_gpu_gsp_extended_info_by_id(gpu_id, short_name, subrev);
                    }
                }
                0
            }
            Err(error) => error,
        }
    }
}

/// Number of BAR0 registers the first open of a GV100's device node reads
/// (`node::ATTACH_REGISTERS`: the Jtag word 0x1373a0 and the display fuse word 0x21c04 of
/// the original's attach-time presence check of the display engines, then the eleven
/// PCE-LCE words 0x104040..0x104060, 0x104034 and 0x104038 the copy-engine class update of
/// the original's KernelCE StateLoad reads). All are read, none is written.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_attach_register_count() -> u32 {
    ATTACH_REGISTERS.len() as u32
}
/// BAR0 offset of attach register `index`, or `u32::MAX`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_attach_register(index: u32) -> u32 {
    ATTACH_REGISTERS
        .get(index as usize)
        .copied()
        .unwrap_or(u32::MAX)
}

/// Whether the attach registers of the GPU behind `minor` are still to be read.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_needs_registers(node: *mut Node, minor: u32) -> bool {
    unsafe { valid(node) && (&mut *node).gpu_needs_attach_registers(minor) }
}

/// Hands over the `nv_rs_rmapi_attach_register_count()` values read from the GPU.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`; `values` holds `count` readable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_attach_registers(
    node: *mut Node,
    minor: u32,
    values: *const u32,
    count: u32,
) -> i32 {
    unsafe {
        if !valid(node) || values.is_null() || count as usize != ATTACH_REGISTERS.len() {
            return EINVAL;
        }
        let mut words = core::mem::MaybeUninit::<[u32; ATTACH_REGISTERS.len()]>::uninit();
        let dst = words.as_mut_ptr().cast::<u32>();
        for index in 0..ATTACH_REGISTERS.len() {
            dst.add(index).write_volatile(values.add(index).read());
        }
        let mut words = words.assume_init();
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn nv_rs_disable_ecc() -> bool;
            }
            if nv_rs_disable_ecc() {
                // Dynamic zero-reboot ECC disable: clear the ECC-enabled status bit
                // without flashing InfoROM so RMAPI / NVML reports ECC off.
                words[22] &= !1;
            }
        }
        match (&mut *node).gpu_attach_registers(minor, &words) {
            Ok(()) => {
                // If display is not fused off (NV_FUSE_STATUS_OPT_DISPLAY bit 0 == 0),
                // configure live NVDisplay heads in modeset_ffi using the real `boot0`
                // (not `words[0]`, which is `0x1373a0` JTAG).
                if (words[1] & 1) == 0 {
                    #[cfg(all(not(test), not(nv_rs_edu_guest)))]
                    {
                        let boot0 = (&*node)
                            .gpus
                            .gpu_id_of_minor(minor)
                            .and_then(|id| (&mut *node).gpus.facts_mut(id))
                            .map_or(0, |f| f.boot0);
                        crate::modeset_ffi::configure_live_display(boot0, words[1]);
                    }
                }
                0
            }
            Err(error) => error,
        }
    }
}

/// Populates host CPU facts for `NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO` (0x102).
///
/// # Safety
/// `node` was initialized and `info` points to a valid `HostCpuInfo` struct; called during
/// `nv_rs_rmapi_node_init` or under the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_cpu_info(
    node: *mut Node,
    info: *const nv_rs_core::rmapi::client::HostCpuInfo,
) -> i32 {
    unsafe {
        if !valid(node) || info.is_null() {
            return EINVAL;
        }
        let src = &*info;
        let props = &mut (&mut *node).gpus.props;
        props.cpu_info.cpu_type = src.cpu_type;
        props.cpu_info.capabilities = src.capabilities;
        props.cpu_info.clock_mhz = src.clock_mhz;
        props.cpu_info.l1_data_cache_kb = src.l1_data_cache_kb;
        props.cpu_info.l2_data_cache_kb = src.l2_data_cache_kb;
        props.cpu_info.data_cache_line_bytes = src.data_cache_line_bytes;
        props.cpu_info.num_logical_cpus = src.num_logical_cpus;
        props.cpu_info.num_physical_cpus = src.num_physical_cpus;
        let mut i = 0usize;
        while i < 52 {
            props.cpu_info.name[i] = core::hint::black_box(src.name[i]);
            i += 1;
        }
        props.cpu_info.family = src.family;
        props.cpu_info.model = src.model;
        props.cpu_info.stepping = src.stepping;
        props.cpu_info.cores_on_die = src.cores_on_die;
        props.cpu_info_valid = true;
        0
    }
}

/// PCI vendor and device id of the machine's first host bridge: the chipset inputs of the
/// host capabilities (0x801402).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_host_bridge(
    node: *mut Node,
    vendor: u16,
    device: u16,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let chipset = &mut (&mut *node).gpus.props.chipset;
        chipset.bridge_vendor = vendor;
        chipset.bridge_device = device;
        0
    }
}

/// Sets the PCIe P2P override bitmask (`force_p2p` module param; default `0x11`,
/// `0x211` enables PCIe P2P Atomics).
///
/// # Safety
/// `node` was initialized; the caller holds the node mutex or is in `nv_rs_rmapi_node_init`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_force_p2p(node: *mut Node, force_p2p: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        (&mut *node).gpus.force_p2p = force_p2p;
        0
    }
}

fn auto_default_version_for_abi() -> &'static [u8] {
    #[cfg(not(nv_rs_edu_guest))]
    {
        match crate::gsp_bringup::gsp_abi() {
            nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R580 => b"580.178.04",
            nv_rs_core::gpu::gsp_rpc::GspAbiVersion::R620 => b"620.73.04",
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        b"580.178.04"
    }
}

/// Configures strict stock `NV_ESC_CHECK_VERSION_STR` matching (`strict_version_check`
/// module param; default `false`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_set_strict_version_check(strict: bool) {
    let _ver_guard = VersionLockGuard::acquire();
    nv_rs_core::rmapi::client::set_strict_version_check(strict);
}

/// Copies the configured/active driver version string into `out` and returns its byte
/// length without trailing NUL.
pub(crate) fn configured_driver_version(out: &mut [u8; 64]) -> usize {
    let _ver_guard = VersionLockGuard::acquire();
    let n = nv_rs_core::rmapi::client::copy_driver_version(out);
    let len = n.min(63);
    out[len] = 0;
    len
}

/// Copies the active global/auto driver version string (NUL-terminated) into `out` and
/// returns its byte length excluding NUL (`0` if `out` is null or `out_len == 0`).
///
/// # Safety
/// `out` must be writable for `out_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_get_driver_version(out: *mut u8, out_len: usize) -> usize {
    unsafe {
        if out.is_null() || out_len == 0 {
            return 0;
        }
        let mut buf = [0u8; 64];
        let len = {
            let _ver_guard = VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::copy_driver_version(&mut buf)
        };
        let copy_len = len.min(out_len - 1);
        let mut i = 0usize;
        while i < copy_len {
            ptr::write_volatile(out.add(i), buf[i]);
            i += 1;
        }
        ptr::write_volatile(out.add(copy_len), 0);
        copy_len
    }
}

/// Sets an optional runtime override for the reported NVIDIA driver version string.
/// Empty or `"auto"` enables auto-selection from `gsp_abi` (`620.73.04` / `580.178.04`)
/// and adopts valid versions negotiated by userspace clients.
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len != 0`. Called once during module init.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_driver_version(ptr: *const u8, len: usize) {
    unsafe {
        let raw = if ptr.is_null() || len == 0 {
            &[][..]
        } else {
            let s = slice::from_raw_parts(ptr, len.min(63));
            let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            &s[..end]
        };
        let is_auto = raw.is_empty()
            || (raw.len() == 4
                && raw[0] == b'a'
                && raw[1] == b'u'
                && raw[2] == b't'
                && raw[3] == b'o');
        let _ver_guard = VersionLockGuard::acquire();
        if is_auto {
            let default_ver = auto_default_version_for_abi();
            nv_rs_core::rmapi::client::set_auto_driver_version(true);
            nv_rs_core::rmapi::client::set_configured_driver_version(default_ver);
            nv_rs_core::rmapi::client::set_driver_version_override(default_ver);
        } else {
            nv_rs_core::rmapi::client::set_auto_driver_version(false);
            nv_rs_core::rmapi::client::set_configured_driver_version(raw);
            nv_rs_core::rmapi::client::set_driver_version_override(raw);
        }
    }
}

/// Sets the GSP-RM wire protocol ABI version (`620` = 620.70.06 MCTP+NVDM default,
/// `580` = 580.178.04 legacy).
///
/// Returns `false` when `gsp_abi_ver` is neither `580` nor `620`; the active ABI is
/// then left unchanged, so an out-of-range `gsp_abi` module parameter keeps the
/// default framing instead of silently selecting the 620 wire protocol.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_set_gsp_abi(gsp_abi_ver: u32) -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        match nv_rs_core::gpu::gsp_rpc::GspAbiVersion::from_module_param(gsp_abi_ver) {
            Some(abi) => {
                crate::gsp_bringup::set_gsp_abi(abi);
                true
            }
            None => false,
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gsp_abi_ver;
        true
    }
}

/// Sets an optional firmware path override for the HS boot pack (`gsp_boot_fw` module param).
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len != 0`. Called once during module init.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_set_gsp_boot_fw(ptr: *const u8, len: usize) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        if ptr.is_null() || len == 0 || len > 255 {
            crate::gsp_bringup::set_gsp_boot_fw_override(&[]);
            return;
        }
        let bytes = slice::from_raw_parts(ptr, len);
        crate::gsp_bringup::set_gsp_boot_fw_override(bytes);
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (ptr, len);
    }
}

/// A file of the device node `minor` was released; with the last one the GPU is detached
/// and the devices bound to it are freed. Returns the number of devices freed.
///
/// # Safety
/// As for `nv_rs_rmapi_gpu_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_release(node: *mut Node, minor: u32) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let freed = {
            let gpu_id = (&*node).gpus.gpu_id_of_minor(minor);
            (&mut *node).gpu_release_full_except(
                &mut KernelOs,
                &mut *ptr::addr_of_mut!(LIVE_ENGINES),
                minor,
                |client, _owner| should_skip_gpu_release_client(gpu_id, client),
            ) as i32
        };
        #[cfg(nv_rs_edu_guest)]
        let freed = (&mut *node).gpu_release_with(&mut KernelOs, minor) as i32;
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(gpu_id) = (&*node).gpus.gpu_id_of_minor(minor) {
            crate::gsp_bringup::drain_deferred_vas_reclaims(gpu_id, |pdb| {
                (&*node).classes.has_pdb_references(pdb)
            });
            // nvdriver's device trees of a GA10x GPU went: their GSP-RM mirrors go too.
            // (R620 gsp_bringup sessions stay alive across process closes until gpu_remove.)
            if freed > 0 {
                crate::gsp_route::sync_gpu(&mut *node, gpu_id);
            }
        }
        freed
    }
}

/// Drains queued operations on any `NV_MEMORY_MAPPER` (`0x00fe`) whose semaphore wait has
/// completed. Returns `true` if any operations remain pending.
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_drain_mappers(node: *mut Node) -> bool {
    unsafe {
        if !valid(node) {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let still_pending = (&mut *node)
                .drain_memory_mappers(&mut KernelOs, &mut *ptr::addr_of_mut!(LIVE_ENGINES));
            crate::gsp_bringup::drain_deferred_vas_reclaims(0, |pdb| {
                (&*node).classes.has_pdb_references(pdb)
            });
            still_pending
        }
        #[cfg(nv_rs_edu_guest)]
        {
            (&mut *node)
                .drain_memory_mappers(&mut KernelOs, &mut nv_rs_core::rmapi::channel::NoEngine)
        }
    }
}

/// Returns `true` if any `NV_MEMORY_MAPPER` (`0x00fe`) object has pending queued operations.
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_has_pending_mappers(node: *mut Node) -> bool {
    unsafe { valid(node) && (&*node).has_pending_memory_mappers() }
}

/// Returns `true` if any GSP session failed to quiesce PCI bus-mastering DMA (`dma_retained`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_any_dma_retained() -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::gsp_bringup::any_dma_retained_session()
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// The NV status of `NV_ESC_REGISTER_FD` for a calling file and the file its descriptor
/// names (`target_control`: it is a control file of this driver).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_rmapi_register_fd(
    caller_registered: bool,
    target_control: bool,
    target_registered: bool,
    same_file: bool,
) -> u32 {
    let caller = FileRole {
        registered: caller_registered,
        referenced: false,
    };
    let target = FileRole {
        registered: target_registered,
        referenced: false,
    };
    node::register_fd(&caller, target_control.then_some(&target), same_file).0
}

/// C-compatible per-PID GPU priority summary row for `/proc/driver/nvidia/gpu-prio`.
#[repr(C)]
pub struct GpuNiceRow {
    pub pid: u32,
    pub uid: u32,
    pub linux_nice: i32,
    pub gpu_nice: i32,
    pub timeslice_us: u64,
    pub start_time: u64,
    pub gr_tsgs: u16,
    pub ce_tsgs: u16,
    pub other_tsgs: u16,
    pub has_override: u8,
    pub is_desktop: u8,
    pub class_id: u8,
    pub interleave: u8,
    pub gfx_preempt: u8,
    pub compute_preempt: u8,
    pub comm: [u8; 16],
    pub interleave_fallback: u8,
    pub ambiguous_pid: u8,
    pub pad: [u8; 2],
}

/// Updates global GPU nice policy knobs (`>= 0` sets `!= 0`, `< 0` preserves existing).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_set_policy(
    node: *mut Node,
    auto_nice: i32,
    desktop_boost: i32,
    preempt_policy: i32,
    drain: bool,
) -> i32 {
    unsafe {
        if !valid(node) {
            return EINVAL;
        }
        let mut cfg = (&*node).gpu_nice.config();
        if auto_nice >= 0 {
            cfg.auto_nice = auto_nice != 0;
        }
        if desktop_boost >= 0 {
            cfg.desktop_boost = desktop_boost != 0;
        }
        if preempt_policy >= 0 {
            cfg.preempt_policy = preempt_policy != 0;
        }
        (&mut *node).gpu_nice.set_config(cfg);
        #[cfg(not(nv_rs_edu_guest))]
        if drain {
            drain_gpu_nice_sync(node);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = drain;
        0
    }
}

/// Reads global GPU nice policy knobs and active PID/TSG counts.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; non-null outputs are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_get_policy(
    node: *mut Node,
    auto_out: *mut u32,
    desktop_out: *mut u32,
    preempt_out: *mut u32,
    pids_out: *mut u32,
    tsgs_out: *mut u32,
) {
    unsafe {
        if !valid(node) {
            return;
        }
        let tbl = &(&*node).gpu_nice;
        let cfg = tbl.config();
        if !auto_out.is_null() {
            ptr::write(auto_out, u32::from(cfg.auto_nice));
        }
        if !desktop_out.is_null() {
            ptr::write(desktop_out, u32::from(cfg.desktop_boost));
        }
        if !preempt_out.is_null() {
            ptr::write(preempt_out, u32::from(cfg.preempt_policy));
        }
        if !pids_out.is_null() {
            ptr::write(pids_out, tbl.active_pid_count() as u32);
        }
        if !tsgs_out.is_null() {
            ptr::write(tsgs_out, tbl.active_tsg_count() as u32);
        }
    }
}

/// Refreshes `interleave_fallback` flags from live runlist state before enumerating rows.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_refresh_fallbacks(node: *mut Node) {
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        if valid(node) {
            sync_gpu_nice_interleave_fallbacks(&mut *node);
        }
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = node;
}

/// Reads the `index`-th active GPU PID summary row. Returns `1` if populated, `0` at end.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_get_row(
    node: *mut Node,
    index: u32,
    out: *mut GpuNiceRow,
) -> i32 {
    unsafe {
        if !valid(node) || out.is_null() {
            return 0;
        }
        let Some(sum) = (&*node).gpu_nice.pid_summary(index as usize) else {
            return 0;
        };
        ptr::write(
            out,
            GpuNiceRow {
                pid: sum.pid,
                uid: sum.uid,
                linux_nice: i32::from(sum.linux_nice),
                gpu_nice: i32::from(sum.effective_nice),
                timeslice_us: sum.policy.timeslice_us,
                start_time: sum.start_time,
                gr_tsgs: sum.gr_tsgs,
                ce_tsgs: sum.ce_tsgs,
                other_tsgs: sum.other_tsgs,
                has_override: u8::from(sum.has_override),
                is_desktop: u8::from(sum.is_desktop),
                class_id: sum.policy.class as u8,
                interleave: sum.policy.interleave as u8,
                gfx_preempt: sum.applied_preempt.gfx as u8,
                compute_preempt: sum.applied_preempt.compute as u8,
                comm: sum.comm,
                interleave_fallback: u8::from(sum.interleave_fallback),
                ambiguous_pid: u8::from(sum.ambiguous_pid),
                pad: [0; 2],
            },
        );
        1
    }
}

/// Returns the number of currently tracked active TSGs.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_active_count(node: *mut Node) -> u32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        (&*node).gpu_nice.active_tsg_count() as u32
    }
}

/// Returns `true` while any active TSG or tracked PID (including overrides) exists.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_has_tracked(node: *mut Node) -> bool {
    unsafe {
        if !valid(node) {
            return false;
        }
        let tbl = &(&*node).gpu_nice;
        tbl.active_tsg_count() > 0 || tbl.active_pid_count() > 0
    }
}

/// Collects up to `cap` tracked PIDs into `out_pids` and returns the count written.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out_pids` holds `cap` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_list_pids(
    node: *mut Node,
    out_pids: *mut u32,
    cap: u32,
) -> u32 {
    unsafe {
        if !valid(node) || out_pids.is_null() || cap == 0 {
            return 0;
        }
        let slice = slice::from_raw_parts_mut(out_pids, cap as usize);
        (&*node).gpu_nice.list_tracked_pids(slice) as u32
    }
}

/// Queries tracked metadata for `pid` (verifying `live_start_time` if non-zero).
/// Returns `1` if tracked for this process instance, `0` otherwise.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; non-null out pointers are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_query_pid(
    node: *mut Node,
    pid: u32,
    live_start_time: u64,
    uid_out: *mut u32,
    eff_nice_out: *mut i32,
    linux_nice_out: *mut i32,
    has_override_out: *mut u8,
) -> i32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        (&mut *node)
            .gpu_nice
            .retire_if_stale_pid(pid, live_start_time);
        let Some((uid, eff, lnice, has_ov)) =
            (&*node).gpu_nice.query_pid_access(pid, live_start_time)
        else {
            return 0;
        };
        if !uid_out.is_null() {
            ptr::write(uid_out, uid);
        }
        if !eff_nice_out.is_null() {
            ptr::write(eff_nice_out, i32::from(eff));
        }
        if !linux_nice_out.is_null() {
            ptr::write(linux_nice_out, i32::from(lnice));
        }
        if !has_override_out.is_null() {
            ptr::write(has_override_out, u8::from(has_ov));
        }
        1
    }
}

/// Computes the effective GPU nice a process would receive using `policy_for`,
/// optionally ignoring any current explicit override (`ignore_override = true` for `auto` checks).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_preview_nice(
    node: *mut Node,
    pid: u32,
    live_start_time: u64,
    live_nice: i32,
    comm: *const u8,
    comm_len: usize,
    live_has_desktop_cap: bool,
    ignore_override: bool,
) -> i32 {
    unsafe {
        if !valid(node) {
            return 0;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        i32::from((&*node).gpu_nice.preview_effective_nice(
            pid,
            live_start_time,
            live_nice,
            comm_slice,
            live_has_desktop_cap,
            ignore_override,
        ))
    }
}

/// Sets or clears (`clear_override = true`) a GPU-only nice override or admin desktop-trust
/// grant (`admin_desktop`: `< 0` preserve, `0` clear, `> 0` grant) for `pid` and syncs hardware.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_set_pid(
    node: *mut Node,
    pid: u32,
    start_time: u64,
    uid: u32,
    comm: *const u8,
    comm_len: usize,
    has_desktop_cap: i32,
    linux_nice: i32,
    override_nice: i32,
    clear_override: bool,
    admin_desktop: i32,
) -> i32 {
    unsafe {
        if !valid(node) || pid == 0 {
            return EINVAL;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        let cap_opt = (has_desktop_cap >= 0).then_some(has_desktop_cap > 0);
        let adm_opt = (admin_desktop >= 0).then_some(admin_desktop > 0);
        let ov = if clear_override {
            None
        } else {
            let Some(n) = nv_rs_core::gpu_nice::GpuNice::new(override_nice) else {
                return EINVAL;
            };
            Some(n)
        };
        match (&mut *node).gpu_nice.set_override_with_sample(
            pid, start_time, uid, comm_slice, cap_opt, linux_nice, ov, adm_opt,
        ) {
            Ok(_) => {
                #[cfg(not(nv_rs_edu_guest))]
                drain_gpu_nice_sync(node);
                0
            }
            Err(e) => e,
        }
    }
}

/// Syncs a tracked PID's observed Linux `task_nice` (or retires it if `!alive`) to GPU hardware.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `comm` is readable for `comm_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_sync_pid(
    node: *mut Node,
    pid: u32,
    start_time: u64,
    uid: u32,
    linux_nice: i32,
    comm: *const u8,
    comm_len: usize,
    has_desktop_cap: i32,
    alive: bool,
    drain: bool,
) -> i32 {
    unsafe {
        if !valid(node) || pid == 0 {
            return EINVAL;
        }
        if !alive {
            (&mut *node).gpu_nice.retire_dead_pid(pid);
            return 0;
        }
        let comm_slice = if comm.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(comm, comm_len.min(16)))
        };
        let cap_opt = (has_desktop_cap >= 0).then_some(has_desktop_cap > 0);
        let changed = (&mut *node).gpu_nice.update_linux_nice_with_sample(
            pid,
            start_time,
            Some(uid),
            linux_nice,
            comm_slice,
            cap_opt,
        );
        if drain && changed > 0 {
            #[cfg(not(nv_rs_edu_guest))]
            drain_gpu_nice_sync(node);
        }
        changed as i32
    }
}

/// Drains all pending `gpu_nice` TSG scheduling updates once with a shared per-GPU timeout filter,
/// advancing ambiguous-preempt backoff counters only when called from the periodic worker
/// (`tick_backoff == true`).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_drain(node: *mut Node, tick_backoff: bool) {
    unsafe {
        if !valid(node) {
            return;
        }
        if tick_backoff {
            (&mut *node).gpu_nice.tick_preempt_backoffs();
        }
        #[cfg(not(nv_rs_edu_guest))]
        drain_gpu_nice_sync(node);
    }
}

/// Adds (`add = true`) or removes (`add = false`) a custom desktop/compositor comm name.
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `name` is readable for `name_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_desktop_comm(
    node: *mut Node,
    add: bool,
    name: *const u8,
    name_len: usize,
) -> i32 {
    unsafe {
        if !valid(node) || name.is_null() || name_len == 0 {
            return EINVAL;
        }
        let bytes = slice::from_raw_parts(name, name_len.min(32));
        let ok = if add {
            (&mut *node).gpu_nice.add_desktop_comm(bytes)
        } else {
            (&mut *node).gpu_nice.del_desktop_comm(bytes)
        };
        if !ok {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        drain_gpu_nice_sync(node);
        0
    }
}

/// Copies the comma-separated custom desktop comms list into `out` (NUL-terminated if `cap > 0`).
///
/// # Safety
/// `node` was initialized; caller holds `nv_rs_rmapi_lock`; `out` is writable for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_nice_copy_custom_comms(
    node: *mut Node,
    out: *mut u8,
    cap: usize,
) -> usize {
    unsafe {
        if !valid(node) || out.is_null() || cap == 0 {
            return 0;
        }
        let dst = slice::from_raw_parts_mut(out, cap - 1);
        let n = (&*node).gpu_nice.copy_custom_desktop_comms(dst);
        ptr::write(out.add(n), 0);
        n
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod compute_map_rollback_tests {
    extern crate std;
    use super::finish_gsp_compute_map;
    use nv_rs_abi::NvStatus;
    use nv_rs_core::rmapi::gpu::{DmaMapRecord, GpuClasses};
    use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};
    use std::vec::Vec;

    struct TestAlloc;
    struct TestSlots<T>(Vec<Option<T>>);
    struct TestVec<T>(Vec<T>);

    impl<T> SlotStorage<T> for TestSlots<T> {
        const EMPTY: Self = Self(Vec::new());
        fn as_slice(&self) -> &[Option<T>] {
            &self.0
        }
        fn as_mut_slice(&mut self) -> &mut [Option<T>] {
            &mut self.0
        }
        fn push_none(&mut self) -> Option<usize> {
            let idx = self.0.len();
            self.0.push(None);
            Some(idx)
        }
    }

    impl<T> VecStorage<T> for TestVec<T> {
        const EMPTY: Self = Self(Vec::new());
        fn as_slice(&self) -> &[T] {
            &self.0
        }
        fn as_mut_slice(&mut self) -> &mut [T] {
            &mut self.0
        }
        fn clear(&mut self) {
            self.0.clear();
        }
        fn try_push(&mut self, value: T) -> bool {
            self.0.push(value);
            true
        }
    }

    impl RmAlloc for TestAlloc {
        type Slots<T> = TestSlots<T>;
        type Vec<T> = TestVec<T>;
    }

    #[test]
    fn finish_gsp_compute_map_retains_va_when_rollback_unconfirmed() {
        let mut classes = GpuClasses::<8, TestAlloc>::new();
        let client = 0xc1d0_0001u32;
        let dma = 0x0002_0001u32;
        let handle = 0x00c0_0001u32;
        let gpu_id = 0x0007_0000u32;
        let space_pdb = 0x0010_0000u64;

        let va1 = classes.alloc_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000);
        classes
            .reserve_dma_map(client, dma, handle, gpu_id, space_pdb, va1, 0x1000)
            .unwrap();

        // Map fails with unconfirmed rollback -> VA stays reserved in pending_cleanup.
        let res = finish_gsp_compute_map(
            &mut classes,
            client,
            dma,
            handle,
            gpu_id,
            space_pdb,
            va1,
            NvStatus(0x65),
            true,
            |_, _, _, _| NvStatus::OK,
        );
        assert_eq!(res, Err(NvStatus(0x65)));
        assert_ne!(
            classes.alloc_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000),
            va1
        );
        assert_eq!(
            classes.reserve_dma_map(client, dma, handle, gpu_id, space_pdb, va1, 0x1000),
            Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT)
        );

        // Confirmed rollback cancels the reservation so va2 can be reused.
        let va2 = classes.alloc_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000);
        classes
            .reserve_dma_map(client, dma, handle, gpu_id, space_pdb, va2, 0x1000)
            .unwrap();
        let res2 = finish_gsp_compute_map(
            &mut classes,
            client,
            dma,
            handle,
            gpu_id,
            space_pdb,
            va2,
            NvStatus(0x65),
            false,
            |_, _, _, _| NvStatus::OK,
        );
        assert_eq!(res2, Err(NvStatus(0x65)));
        assert_eq!(
            classes.alloc_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000),
            va2
        );
    }

    #[test]
    fn finish_gsp_compute_map_retains_va_when_record_fails_and_unmap_fails() {
        let mut classes = GpuClasses::<8, TestAlloc>::new();
        let client = 0xc1d0_0001u32;
        let dma = 0x0002_0001u32;
        let handle = 0x00c0_0001u32;
        let gpu_id = 0x0007_0000u32;
        let space_pdb = 0x0010_0000u64;
        let va = 0x40_0000_0000u64;

        // First insert an overlapping active mapping at `va` under another handle so
        // `record_dma_map(pending_cleanup: false)` for `(client, dma, va)` fails with
        // INVALID_ARGUMENT while `pending_cleanup: true` still records the failed unmap.
        classes
            .record_dma_map(DmaMapRecord {
                client,
                dma: dma + 1,
                memory: handle,
                resolved_mem: handle,
                gpu: gpu_id,
                space_pdb,
                va,
                size: 0x1000,
                phys_gpu: gpu_id,
                phys_size: 0x1000,
                phys_backing: None,
                pending_cleanup: false,
            })
            .unwrap();

        let mut unmap_called = false;
        let res = finish_gsp_compute_map(
            &mut classes,
            client,
            dma,
            handle,
            gpu_id,
            space_pdb,
            va,
            NvStatus::OK,
            false,
            |_, _, _, _| {
                unmap_called = true;
                NvStatus(0x65)
            },
        );
        assert!(unmap_called);
        assert_eq!(res, Err(NvStatus(0x65)));
        // Remove the preexisting active map so the VA assertions below prove the
        // pending_cleanup record alone keeps `va` reserved.
        assert!(classes.take_dma_map(client, dma + 1, va, 0x1000).is_some());
        assert_ne!(
            classes.alloc_dma_va(gpu_id, space_pdb, 0x1000, 0x1_0000),
            va
        );
        assert_eq!(
            classes.reserve_dma_map(client, dma, handle, gpu_id, space_pdb, va, 0x1000),
            Err(nv_rs_core::rmapi::status::INVALID_ARGUMENT)
        );
    }

    #[derive(Default)]
    struct CloseOs {
        next_tok: u64,
        live_toks: Vec<nv_rs_core::rmapi::memory::OsToken>,
    }

    impl nv_rs_core::rmapi::memory::OsMemory for CloseOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<nv_rs_core::rmapi::memory::OsToken, NvStatus> {
            self.next_tok += 1;
            self.live_toks.push(self.next_tok);
            Ok(self.next_tok)
        }
        fn free_pages(
            &mut self,
            _: u32,
            tok: nv_rs_core::rmapi::memory::OsToken,
            _: u64,
            _: bool,
            _: u32,
        ) {
            self.live_toks.retain(|&t| t != tok);
        }
        fn kernel_map(
            &mut self,
            _: u32,
            _: nv_rs_core::rmapi::memory::OsToken,
            _: u64,
        ) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: nv_rs_core::rmapi::memory::OsToken) {}
        fn user_map(
            &mut self,
            _: nv_rs_core::rmapi::memory::OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(nv_rs_core::rmapi::status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: nv_rs_core::rmapi::memory::OsToken, _: u64) {}
        fn match_offset(&mut self, _: nv_rs_core::rmapi::memory::OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &nv_rs_core::rmapi::memory::MappingContext) -> NvStatus {
            nv_rs_core::rmapi::status::NOT_SUPPORTED
        }
        fn lock_user_pages(
            &mut self,
            _: u64,
            _: u64,
            _: bool,
        ) -> Result<nv_rs_core::rmapi::memory::OsToken, NvStatus> {
            Err(nv_rs_core::rmapi::status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: nv_rs_core::rmapi::memory::OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            nv_rs_core::rmapi::status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: nv_rs_core::rmapi::memory::OsToken,
            _: u64,
            _: bool,
        ) -> Result<nv_rs_core::rmapi::memory::OsToken, NvStatus> {
            Err(nv_rs_core::rmapi::status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: nv_rs_core::rmapi::memory::OsToken, _: u64) {
        }
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            nv_rs_core::rmapi::status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(nv_rs_core::rmapi::status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
    }

    fn setup_two_gpu_node() -> (
        nv_rs_core::rmapi::node::ControlNode<8, 64, TestAlloc>,
        u32,
        u32,
    ) {
        use nv_rs_abi::{CardInfo, PciInfo};
        use nv_rs_core::rmapi::gpu::GpuFacts;
        use nv_rs_core::rmapi::memory::VideoRegion;
        use nv_rs_core::rmapi::node::ControlNode;
        use nv_rs_core::rmapi::system::Gpu;

        let mut node = ControlNode::<8, 64, TestAlloc>::new();
        let make_gpu = |minor: u32, bus: u8, pci_dev: u16| {
            let gpu_id = u32::from(bus) << 8;
            let mut facts = GpuFacts::new(0x1760_00a1, u32::from(pci_dev) << 16 | 0x10de, 0, 0xa1);
            facts.video = Some(VideoRegion {
                base: 0,
                last: (1u64 << 30) - 1,
            });
            Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: pci_dev,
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
                facts: Some(facts),
                opens: 0,
            }
        };
        let gpu_a = 0x0007_00u32;
        let gpu_b = 0x0008_00u32;
        node.gpus.add(make_gpu(0, 0x07, 0x2504)).unwrap();
        node.gpus.add(make_gpu(1, 0x08, 0x2504)).unwrap();
        node.gpu_open(0).unwrap();
        node.gpu_open(1).unwrap();
        (node, gpu_a, gpu_b)
    }

    fn alloc_client_with_device_and_sysmem<const C: usize, const R: usize, A: RmAlloc>(
        node: &mut nv_rs_core::rmapi::node::ControlNode<C, R, A>,
        os: &mut dyn nv_rs_core::rmapi::memory::OsMemory,
        owner: u64,
        gpu_index: u32,
        dev_handle: u32,
        mem_handle: u32,
    ) -> u32 {
        use nv_rs_core::rmapi::channel::NoEngine;
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::escape;
        use nv_rs_core::rmapi::node::Call;
        use nv_rs_core::rmapi::server::Caller;

        let caller = Caller {
            owner,
            admin: true,
            gpu_access: !0u32,
            pid: 42,
            pinned: false,
        };
        let mut eng = NoEngine;
        let mut writes = UserWrites::default();

        let mut root_top = [0u8; 0x30];
        root_top[12..16].copy_from_slice(&0x0041u32.to_le_bytes());
        assert_eq!(
            node.execute_full(
                os,
                &mut eng,
                &Call {
                    caller,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                },
                &mut root_top,
                &mut [],
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(u32::from_le_bytes(root_top[40..44].try_into().unwrap()), 0);
        let client = u32::from_le_bytes(root_top[8..12].try_into().unwrap());

        let mut dev_p = [0u8; 56];
        dev_p[0..4].copy_from_slice(&gpu_index.to_le_bytes());
        let mut dev_top = [0u8; 0x30];
        dev_top[0..4].copy_from_slice(&client.to_le_bytes());
        dev_top[4..8].copy_from_slice(&client.to_le_bytes());
        dev_top[8..12].copy_from_slice(&dev_handle.to_le_bytes());
        dev_top[12..16].copy_from_slice(&0x0080u32.to_le_bytes());
        dev_top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        assert_eq!(
            node.execute_full(
                os,
                &mut eng,
                &Call {
                    caller,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                },
                &mut dev_top,
                &mut dev_p,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(u32::from_le_bytes(dev_top[40..44].try_into().unwrap()), 0);

        let mut sys_p = [0u8; 128];
        sys_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut mem_top = [0u8; 0x30];
        mem_top[0..4].copy_from_slice(&client.to_le_bytes());
        mem_top[4..8].copy_from_slice(&dev_handle.to_le_bytes());
        mem_top[8..12].copy_from_slice(&mem_handle.to_le_bytes());
        mem_top[12..16].copy_from_slice(&0x003eu32.to_le_bytes());
        mem_top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        assert_eq!(
            node.execute_full(
                os,
                &mut eng,
                &Call {
                    caller,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                },
                &mut mem_top,
                &mut sys_p,
                &mut [],
                &mut writes,
            ),
            0
        );
        assert_eq!(u32::from_le_bytes(mem_top[40..44].try_into().unwrap()), 0);
        client
    }

    #[test]
    fn coderabbit_4781304788_close_preserves_client_when_inactive_session_dma_retained() {
        let _serial = crate::gsp_bringup::TEST_SESSIONS_SERIAL.lock().unwrap();
        crate::gsp_bringup::test_clear_sessions();

        let (mut node, gpu_a, _) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;
        let owner = 1001u64;
        let c_a = alloc_client_with_device_and_sysmem(&mut node, &mut os, owner, 0, 0x1001, 0x3e01);
        assert_eq!(os.live_toks.len(), 1);

        // Simulate GPU A teardown failing DMA quiescence (`dma_retained = true, active = false`)
        // with no active GSP session anywhere (`!any_active_session()`), including device removal
        // from `node.classes` (`classes.remove_gpu(gpu_a)`).
        node.classes.remove_gpu(gpu_a);
        crate::gsp_bringup::test_set_session(0, gpu_a, false, true, &[c_a]);

        assert_eq!(
            super::close_owner_with_gsp(&mut node, &mut os, &mut eng, owner),
            0
        );
        assert!(node.client_owned_by(c_a, super::RETAINED_GSP_OWNER));
        assert_eq!(
            os.live_toks.len(),
            1,
            "sysmem backing must remain pinned while GPU A dma_retained is set"
        );

        // Once GPU A quiescence is confirmed (`dma_retained = false`), retry reclaims `c_a`.
        crate::gsp_bringup::test_set_session(0, gpu_a, false, false, &[]);
        super::retry_retained_gsp_clients_in(&mut node, &mut os, &mut eng);
        assert!(!node.server.client_exists(c_a));
        assert!(os.live_toks.is_empty());

        crate::gsp_bringup::test_clear_sessions();
    }

    #[test]
    fn coderabbit_4781304772_dma_retained_on_gpu_a_never_blocks_gpu_b_clients() {
        let _serial = crate::gsp_bringup::TEST_SESSIONS_SERIAL.lock().unwrap();
        crate::gsp_bringup::test_clear_sessions();

        let (mut node, gpu_a, gpu_b) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;
        let owner_a = 2001u64;
        let owner_b = 2002u64;
        let owner_retry = 2003u64;

        let c_a =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, owner_a, 0, 0x1001, 0x3e01);
        let c_b =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, owner_b, 1, 0x1002, 0x3e02);
        let c_b_retry =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, owner_retry, 1, 0x1003, 0x3e03);
        assert_eq!(os.live_toks, std::vec![1, 2, 3]);

        // GPU A failed teardown (`dma_retained = true, active = false`); GPU B is cleanly idle.
        node.classes.remove_gpu(gpu_a);
        crate::gsp_bringup::test_set_session(0, gpu_a, false, true, &[]);
        crate::gsp_bringup::test_set_session(1, gpu_b, false, false, &[]);

        // Closing owner_b (client only touched GPU B) must free c_b immediately, not retain it.
        assert_eq!(
            super::close_owner_with_gsp(&mut node, &mut os, &mut eng, owner_b),
            1
        );
        assert!(!node.server.client_exists(c_b));
        assert_eq!(os.live_toks, std::vec![1, 3]);

        // Even if c_b_retry was previously parked on RETAINED_GSP_OWNER (e.g. GPU B had failed
        // a remote FREE earlier and then freed/quiesced cleanly), retry_retained_gsp_clients_in
        // must reclaim c_b_retry despite GPU A still being dma_retained, while preserving c_a.
        assert!(node.retain_client_owner(c_b_retry, super::RETAINED_GSP_OWNER));
        assert_eq!(
            super::close_owner_with_gsp(&mut node, &mut os, &mut eng, owner_a),
            0
        );
        assert!(node.client_owned_by(c_a, super::RETAINED_GSP_OWNER));
        assert!(!node.server.client_exists(c_b_retry));
        assert_eq!(os.live_toks, std::vec![1]);

        crate::gsp_bringup::test_set_session(0, gpu_a, false, false, &[]);
        super::retry_retained_gsp_clients_in(&mut node, &mut os, &mut eng);
        assert!(!node.server.client_exists(c_a));
        assert!(os.live_toks.is_empty());

        crate::gsp_bringup::test_clear_sessions();
    }

    #[test]
    fn coderabbit_6165998768_detach_frees_non_retained_device_trees_and_keeps_retained_entries() {
        let _serial = crate::gsp_bringup::TEST_SESSIONS_SERIAL.lock().unwrap();
        crate::gsp_bringup::test_clear_sessions();

        let (mut node, gpu_a, gpu_b) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;

        let c_keep =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 3001, 0, 0x1001, 0x3e01);
        let c_open_on_a =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 3002, 0, 0x1002, 0x3e02);
        let _c_on_b =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 3003, 1, 0x1003, 0x3e03);
        assert_eq!(os.live_toks, std::vec![1, 2, 3]);
        assert!(node.retain_client_owner(c_keep, super::RETAINED_GSP_OWNER));
        crate::gsp_bringup::test_set_session(0, gpu_a, false, true, &[c_keep]);

        // While GPU A has `dma_retained = true`, BOTH the already-retained client (`c_keep`)
        // AND the open-control-file client (`c_open_on_a`) reachable by GPU A must stay pinned.
        let freed_a = node.detach_full_except(&mut os, &mut eng, gpu_a, |client, owner| {
            crate::gsp_bringup::gpu_has_dma_retained(gpu_a)
                || (owner == Some(super::RETAINED_GSP_OWNER)
                    && crate::gsp_bringup::gpu_has_client_or_dma_retained(gpu_a, client))
        });
        assert_eq!(freed_a, 0);
        assert_eq!(os.live_toks, std::vec![1, 2, 3]);
        assert!(node.classes.find(c_keep, 0x1001).is_some());
        assert!(node.classes.find(c_open_on_a, 0x1002).is_some());

        // Unrelated GPU B (not dma_retained) detaches normally.
        let freed_b = node.detach_full_except(&mut os, &mut eng, gpu_b, |client, owner| {
            crate::gsp_bringup::gpu_has_dma_retained(gpu_b)
                || (owner == Some(super::RETAINED_GSP_OWNER)
                    && crate::gsp_bringup::gpu_has_client_or_dma_retained(gpu_b, client))
        });
        assert_eq!(freed_b, 1);
        assert_eq!(os.live_toks, std::vec![1, 2]);

        // Once GPU A quiescence is confirmed (`dma_retained = false`), detach frees `c_open_on_a`
        // while keeping `c_keep` only if still registered on an active session, then retry reclaims
        // `c_keep` once unregistered.
        crate::gsp_bringup::test_set_session(0, gpu_a, true, false, &[c_keep]);
        let freed_after = node.detach_full_except(&mut os, &mut eng, gpu_a, |client, owner| {
            crate::gsp_bringup::gpu_has_dma_retained(gpu_a)
                || (owner == Some(super::RETAINED_GSP_OWNER)
                    && crate::gsp_bringup::gpu_has_client_or_dma_retained(gpu_a, client))
        });
        assert_eq!(freed_after, 1);
        assert!(node.server.client_exists(c_keep));
        assert!(node.classes.find(c_open_on_a, 0x1002).is_none());
        assert_eq!(os.live_toks, std::vec![1]);

        crate::gsp_bringup::test_set_session(0, gpu_a, false, false, &[]);
        super::retry_retained_gsp_clients_in(&mut node, &mut os, &mut eng);
        assert!(!node.server.client_exists(c_keep));
        assert!(os.live_toks.is_empty());

        crate::gsp_bringup::test_clear_sessions();
    }

    #[test]
    fn on_gsp_legacy_object_alloc_and_free_do_not_collide_with_mirrored_0x80_0x2080() {
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::node::Call;
        use nv_rs_core::rmapi::server::Caller;

        let (mut node, gpu_a, _) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;
        let who = Caller {
            owner: 4001,
            pid: 4001,
            admin: true,
            gpu_access: 1,
            pinned: false,
        };
        let mut top = [0u8; 48];
        top[12..16].copy_from_slice(&0x0041u32.to_le_bytes());
        let mut w = UserWrites::new();
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &Call {
                    caller: who,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut top,
                &mut [],
                &mut [],
                &mut w,
            ),
            0
        );
        let client = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
        assert_ne!(client, 0);

        // Simulate GSP-RM forwarding 0x80 and 0x2080 before ControlNode's mirror_alloc runs.
        super::on_gsp_legacy_object_alloc_in(&mut node, gpu_a, client, client, 0x1001, 0x0080);
        let mut dev_p = [0u8; 56];
        let mut dev_top = [0u8; 48];
        dev_top[0..4].copy_from_slice(&client.to_le_bytes());
        dev_top[4..8].copy_from_slice(&client.to_le_bytes());
        dev_top[8..12].copy_from_slice(&0x1001u32.to_le_bytes());
        dev_top[12..16].copy_from_slice(&0x0080u32.to_le_bytes());
        dev_top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        dev_top[24..28].copy_from_slice(&(dev_p.len() as u32).to_le_bytes());
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &Call {
                    caller: who,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut dev_top,
                &mut dev_p,
                &mut [],
                &mut w,
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes([dev_top[40], dev_top[41], dev_top[42], dev_top[43]]),
            0
        );

        super::on_gsp_legacy_object_alloc_in(&mut node, gpu_a, client, 0x1001, 0x2001, 0x2080);
        let mut sub_p = [0u8; 4];
        let mut sub_top = [0u8; 48];
        sub_top[0..4].copy_from_slice(&client.to_le_bytes());
        sub_top[4..8].copy_from_slice(&0x1001u32.to_le_bytes());
        sub_top[8..12].copy_from_slice(&0x2001u32.to_le_bytes());
        sub_top[12..16].copy_from_slice(&0x2080u32.to_le_bytes());
        sub_top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        sub_top[24..28].copy_from_slice(&(sub_p.len() as u32).to_le_bytes());
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &Call {
                    caller: who,
                    escape: 0x2b,
                    control_node: true,
                },
                &mut sub_top,
                &mut sub_p,
                &mut [],
                &mut w,
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes([sub_top[40], sub_top[41], sub_top[42], sub_top[43]]),
            0,
            "0x2080 mirror_alloc must not fail with INSUFFICIENT_RESOURCES (0x1a)"
        );

        // Unmirrored GSP-only engine objects (e.g. 0xc797) are tracked in classes,
        // `class == 0` in `on_gsp_legacy_object_alloc_in` does not pre-insert before `mirror_dup`,
        // and `record_gsp_dup_routing_if_unmirrored` adds routing after `execute_full` ONLY for
        // GSP-only duplicates (preserving mirrored handles such as `0x2001`).
        super::on_gsp_legacy_object_alloc_in(&mut node, gpu_a, client, 0x1001, 0x9097, 0xc797);
        assert!(node.classes.find(client, 0x9097).is_some());
        super::on_gsp_legacy_object_alloc_in(&mut node, gpu_a, client, 0x1001, 0x9098, 0);
        assert!(node.classes.find(client, 0x9098).is_none());
        super::record_gsp_dup_routing_if_unmirrored(&mut node, gpu_a, client, 0x1001, 0x9098);
        assert_eq!(
            node.classes.find(client, 0x9098).map(|e| e.gpu_id),
            Some(gpu_a)
        );
        super::record_gsp_dup_routing_if_unmirrored(&mut node, gpu_a, client, 0x1001, 0x2001);
        assert_eq!(
            node.classes.find(client, 0x2001).map(|e| e.kind),
            Some(nv_rs_core::rmapi::gpu::Kind::Subdevice)
        );
        node.free_native_subtree(&mut os, &mut eng, client, 0x9097);
        assert!(node.classes.find(client, 0x9097).is_none());
        node.free_native_subtree(&mut os, &mut eng, client, 0x9098);
        assert!(node.classes.find(client, 0x9098).is_none());
        node.free_native_subtree(&mut os, &mut eng, client, 0x2001);
        assert!(node.classes.find(client, 0x2001).is_none());
        assert!(node.server.object(client, 0x2001).is_none());
    }

    #[test]
    fn coderabbit_4782298533_dma_retained_blocks_explicit_root_free_without_active_session() {
        let _serial = crate::gsp_bringup::TEST_SESSIONS_SERIAL.lock().unwrap();
        crate::gsp_bringup::test_clear_sessions();

        let (mut node, gpu_a, _gpu_b) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;
        let owner_a = 5001u64;
        let c_a =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, owner_a, 0, 0x1001, 0x3e01);
        assert_eq!(os.live_toks, std::vec![1]);

        // Simulate last GSP session becoming inactive with dma_retained = true.
        crate::gsp_bringup::test_set_session(0, gpu_a, false, true, &[]);
        assert!(!crate::gsp_bringup::any_active_session());
        assert!(crate::gsp_bringup::client_retained_by_dma_session(
            c_a,
            |gid| { node.client_has_gpu_dependency(c_a, gid) }
        ));

        // Once quiescence clears, explicit root FREE is allowed.
        crate::gsp_bringup::test_set_session(0, gpu_a, false, false, &[]);
        assert!(!crate::gsp_bringup::client_retained_by_dma_session(
            c_a,
            |gid| { node.client_has_gpu_dependency(c_a, gid) }
        ));
        assert_eq!(
            super::close_owner_with_gsp(&mut node, &mut os, &mut eng, owner_a),
            1
        );
        assert!(os.live_toks.is_empty());

        crate::gsp_bringup::test_clear_sessions();
    }

    #[test]
    fn coderabbit_6169559455_gpu_release_preserves_live_r620_owner_and_free_root_both_routes() {
        let _serial = crate::gsp_bringup::TEST_SESSIONS_SERIAL.lock().unwrap();
        crate::gsp_bringup::test_clear_sessions();

        let (mut node, gpu_a, gpu_b) = setup_two_gpu_node();
        let mut os = CloseOs::default();
        let mut eng = nv_rs_core::rmapi::channel::NoEngine;

        let c_r620 =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 6001, 0, 0x1001, 0x3e01);
        let c_other =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 6002, 0, 0x1002, 0x3e02);
        let _c_b =
            alloc_client_with_device_and_sysmem(&mut node, &mut os, 6003, 1, 0x1003, 0x3e03);
        assert_eq!(os.live_toks, std::vec![1, 2, 3]);

        // GPU A has an active R620 session with `c_r620` registered under an ordinary owner.
        // Closing GPU A's last device file preserves `c_r620`'s local mirror while detaching
        // `c_other` (which is not registered on the R620 session).
        crate::gsp_bringup::test_set_session(0, gpu_a, true, false, &[c_r620]);
        let freed = node.gpu_release_full_except(&mut os, &mut eng, 0, |client, _owner| {
            super::should_skip_gpu_release_client(Some(gpu_a), client)
        });
        assert_eq!(freed, 1);
        assert!(node.classes.find(c_r620, 0x1001).is_some());
        assert!(node.classes.find(c_other, 0x1002).is_none());
        assert_eq!(os.live_toks, std::vec![1, 3]);

        // GPU B has no active session, so closing GPU B detaches `_c_b` normally.
        let freed_b = node.gpu_release_full_except(&mut os, &mut eng, 1, |client, _owner| {
            super::should_skip_gpu_release_client(Some(gpu_b), client)
        });
        assert_eq!(freed_b, 1);
        assert_eq!(os.live_toks, std::vec![1]);

        // FreeRootBoth (`NV_ESC_RM_FREE` with parent == 0, object == client) routes through
        // `handle_gsp_free_root_both` even when `escape_target_gpu_id` returns `None`:
        // when the active session fails remote FREE (null pci/workspace -> INVALID_STATE),
        // local client state is preserved and the GSP error status is written to top[12..16].
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&c_r620.to_le_bytes());
        free_top[8..12].copy_from_slice(&c_r620.to_le_bytes());
        assert_eq!(node.escape_target_gpu_id(0x29, &free_top, &[]), None);
        let who_r620 = nv_rs_core::rmapi::server::Caller {
            owner: 6001,
            pid: 6001,
            admin: false,
            gpu_access: 1,
            pinned: false,
        };
        assert_eq!(
            super::handle_gsp_free_root_both(&node, &who_r620, 0x29, &mut free_top),
            Some(0)
        );
        assert_eq!(
            u32::from_le_bytes([free_top[12], free_top[13], free_top[14], free_top[15]]),
            nv_rs_core::rmapi::status::INVALID_STATE.0
        );
        assert!(node.server.client_exists(c_r620));

        // Unauthorized caller does not invoke remote root free.
        let other_caller = nv_rs_core::rmapi::server::Caller {
            owner: 9999,
            pid: 9999,
            admin: false,
            gpu_access: 1,
            pinned: false,
        };
        assert_eq!(
            super::handle_gsp_free_root_both(&node, &other_caller, 0x29, &mut free_top),
            None
        );

        // Once the active session no longer holds `c_r620` (remote retirement succeeds),
        // `handle_gsp_free_root_both` returns `None` so local root free proceeds.
        crate::gsp_bringup::test_set_session(0, gpu_a, true, false, &[]);
        assert_eq!(
            super::handle_gsp_free_root_both(&node, &who_r620, 0x29, &mut free_top),
            None
        );

        crate::gsp_bringup::test_clear_sessions();
    }
}

/// Returns the DMA addressable bit width derived from `NV_PMC_BOOT_0` for `rmapi_node.c`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_dma_bits_for_boot0(boot0: u32) -> u8 {
    nv_rs_core::uvm::va_space::GpuProperties::dma_bits_for_arch((boot0 >> 20) & 0x1f0)
}

/// Where one `(h_client, h_memory, offset, size)` entry of `NV_ESC_EXPORT_TO_DMABUF_FD (0xd9)`
/// lives: its GPU, the owner of its client, and how many BAR1 ranges it took.
#[repr(C)]
pub struct DmabufResolved {
    pub gpu_minor: u32,
    pub gpu_id: u32,
    pub client_owner: u64,
    pub num_ranges: u32,
    pub reserved: u32,
}

/// One physically contiguous piece of an exported entry, as an offset into the GPU's BAR1.
#[repr(C)]
pub struct DmabufRange {
    pub bar1_offset: u64,
    pub size: u64,
}

/// The video backing a dma-buf holds through [`Table::pin_export`]: enough to find the pin again
/// and to release the frames once nothing else holds them.
///
/// [`Table::pin_export`]: nv_rs_core::rmapi::memory::Table::pin_export
#[repr(C)]
pub struct DmabufPin {
    pub gpu: u32,
    pub scatter_id: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// `[vram_start, vram_start + size)` as a BAR1 offset, if BAR1 maps all of it. Only GSP-RM GPUs
/// export: their BAR1 maps VRAM 1:1 for as long as the GPU is in the RM. A pre-GSP GPU's BAR1
/// window belongs to the runtime engines, which clear it when they stop (suspend, AER) while an
/// export would keep its offsets, so those GPUs do not export.
fn dmabuf_bar1_offset(gpu: u32, vram_start: u64, size: u64) -> Result<u64, u32> {
    use nv_rs_core::rmapi::status;
    let vram_end = vram_start
        .checked_add(size)
        .ok_or(status::INVALID_ARGUMENT.0)?;
    #[cfg(not(nv_rs_edu_guest))]
    {
        let Some(g) = crate::ga10x::get(gpu) else {
            return Err(status::NOT_SUPPORTED.0);
        };
        if vram_end > g.mem.bar1_mapped {
            return Err(status::NOT_SUPPORTED.0);
        }
        Ok(vram_start)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu, vram_end);
        Ok(vram_start)
    }
}

/// Validates client ownership and resolves `[offset, offset + size)` of one RM video memory
/// handle into BAR1 ranges, one per physically contiguous piece (a non-contiguous allocation
/// has several), for Linux `dma-buf` P2PDMA export. On success the backing is pinned
/// ([`Table::pin_export`]): freeing the handle by any route leaves the frames allocated until
/// [`nv_rs_rmapi_dmabuf_unpin`] drops the pin, as the original's export holds its own reference
/// to the memory. `ranges` has room for `max_ranges`; when more are needed, nothing is pinned,
/// `num_ranges` says how many and the status is `NV_ERR_BUFFER_TOO_SMALL`.
///
/// [`Table::pin_export`]: nv_rs_core::rmapi::memory::Table::pin_export
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`; `out` and `pin` are writable;
/// `ranges` is writable for `max_ranges` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_resolve_dmabuf_object(
    node: *mut Node,
    owner: u64,
    control_owner: u64,
    admin: bool,
    h_client: u32,
    h_memory: u32,
    offset: u64,
    size: u64,
    out: *mut DmabufResolved,
    ranges: *mut DmabufRange,
    max_ranges: u32,
    pin: *mut DmabufPin,
) -> u32 {
    unsafe {
        use nv_rs_core::rmapi::memory::Backing;
        use nv_rs_core::rmapi::status;
        const BUFFER_TOO_SMALL: u32 = 0x02;

        if !valid(node) || out.is_null() || pin.is_null() || (ranges.is_null() && max_ranges != 0)
        {
            return status::INVALID_ARGUMENT.0;
        }
        if size == 0 || ((offset | size) & 0xfff) != 0 {
            return status::INVALID_ARGUMENT.0;
        }
        let Some(client_owner) = (&*node).server.client_owner(h_client) else {
            return status::INVALID_CLIENT.0;
        };
        let authorized =
            admin || client_owner == owner || (control_owner != 0 && client_owner == control_owner);
        if !authorized {
            return status::INVALID_CLIENT.0;
        }
        let Some(obj) = (&*node).classes.memory.find(h_client, h_memory) else {
            return status::OBJECT_NOT_FOUND.0;
        };
        let Backing::Video {
            offset: vram_offset,
            bytes,
            scatter_id,
            ..
        } = obj.backing
        else {
            return status::NOT_SUPPORTED.0;
        };
        let Some(end_in_obj) = offset.checked_add(size) else {
            return status::INVALID_ARGUMENT.0;
        };
        if end_in_obj > obj.size.min(bytes) {
            return status::INVALID_ARGUMENT.0;
        }
        let Some(gpu_minor) = (&*node).gpus.minor_of(obj.gpu) else {
            return status::INVALID_STATE.0;
        };
        // One range per physically contiguous piece; pieces that happen to be adjacent merge.
        let mut count: u32 = 0;
        let mut last_end: u64 = u64::MAX;
        let walk = (&*node)
            .classes
            .memory
            .visit_video_range(&obj, offset, size, |_, phys, len| {
                if count != 0 && phys == last_end {
                    let idx = (count - 1) as usize;
                    if idx < max_ranges as usize {
                        let r = &mut *ranges.add(idx);
                        let merged = r.size + len;
                        let start = phys - r.size;
                        r.bar1_offset = dmabuf_bar1_offset(obj.gpu, start, merged)
                            .map_err(nv_rs_abi::NvStatus)?;
                        r.size = merged;
                    }
                } else {
                    if (count as usize) < max_ranges as usize {
                        let bar1 = dmabuf_bar1_offset(obj.gpu, phys, len)
                            .map_err(nv_rs_abi::NvStatus)?;
                        ptr::write(
                            ranges.add(count as usize),
                            DmabufRange {
                                bar1_offset: bar1,
                                size: len,
                            },
                        );
                    }
                    count = count.checked_add(1).ok_or(status::INVALID_ARGUMENT)?;
                }
                last_end = phys.saturating_add(len);
                Ok(())
            });
        if let Err(e) = walk {
            return e.0;
        }
        ptr::write(
            out,
            DmabufResolved {
                gpu_minor,
                gpu_id: obj.gpu,
                client_owner,
                num_ranges: count,
                reserved: 0,
            },
        );
        if count > max_ranges {
            return BUFFER_TOO_SMALL;
        }
        if !(&mut *node).classes.memory.pin_export(obj.gpu, obj.backing) {
            return status::INSUFFICIENT_RESOURCES.0;
        }
        ptr::write(
            pin,
            DmabufPin {
                gpu: obj.gpu,
                scatter_id,
                offset: vram_offset,
                bytes,
            },
        );
        status::OK.0
    }
}

/// Drops a pin [`nv_rs_rmapi_resolve_dmabuf_object`] took, releasing the frames when no memory
/// handle or other pin holds them any more (as a freed handle's release would have).
///
/// # Safety
/// `node` was initialized; the caller holds `nv_rs_rmapi_lock`; `pin` came from a successful
/// resolve and is dropped once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_dmabuf_unpin(node: *mut Node, pin: *const DmabufPin) {
    unsafe {
        use nv_rs_core::rmapi::memory::Backing;
        if !valid(node) || pin.is_null() {
            return;
        }
        let p = &*pin;
        let backing = Backing::Video {
            offset: p.offset,
            bytes: p.bytes,
            page: 0,
            pte_kind: 0,
            scatter_id: p.scatter_id,
        };
        let memory = &mut (&mut *node).classes.memory;
        memory.unpin_export(p.gpu, backing);
        if !memory.has_backing_ref(p.gpu, backing) {
            memory.release_video_scatter(backing);
        }
    }
}
