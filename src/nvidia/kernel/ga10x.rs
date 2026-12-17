//! GA10x GPUs run by GSP-RM: the per-GPU state, its lifetime, and the RM RPCs the kernel side sends.
//!
//! A GA10x GPU is booted at its first runtime open (`gsp_bringup::boot_gsp_rm`) and stays up until the GPU is
//! removed (`nv_rs_rmapi_gpu_remove`); later opens find it running. The state is published in a slot table that
//! escapes read without a lock: a slot is reserved (`BOOTING`) before the boot, its fields are written, and only
//! then is it marked `ACTIVE` with release ordering; readers load the state with acquire ordering and see a slot
//! only once it is complete. Teardown marks the slot `ENDING` first. Everything else (RPCs, the kernel-side
//! memory, the object tables) runs under the RM API node's lock, or in the boot before the slot is published.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::ga10x_events::{Events, KcbQueue, KcbRefGuard};
use crate::ga10x_gsp::{
    self, Ga10xGsp, Heap, PciInfo, EBUSY, EINVAL, EIO, ENODEV, ENOMEM, EOPNOTSUPP, EREMOTEIO, ETIMEDOUT,
};
use crate::ga10x_mem::Ga10xMem;
use crate::ga10x_objects::{GoldenTemps, Objects, SysPool};
use crate::gpu::normalize_dsn as valid_dsn;
use crate::gsp_bringup::{DmaQuarantineEntry, GspStopReservation};
#[cfg(not(test))]
use crate::pci::nv_rs_pci_store_u32_release_for_gen;
use crate::pci::{nv_rs_pci_call_while_operational, nv_rs_pci_suspend_dma_gen};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function};
use nv_rs_core::gpu::gsp_xid::ChannelProcess;
use nv_rs_core::gpu::gsp_rpc::{
    FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};

unsafe extern "C" {
    fn nv_rs_ga10x_gsp_enabled() -> bool;
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_dsn(pci: *mut c_void) -> u64;
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
    fn nv_rs_pci_is_aer_recovering(pci: *mut c_void) -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_pci_notify_boot_ended();
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_ga10x_link_caps(
        pci: *mut c_void,
        gpu: *mut u32,
        root: *mut u32,
        gpu_ctrl_status: *mut u32,
        root_ctrl_status: *mut u32,
    );
    fn nv_rs_runtime_park(pci: *mut c_void) -> i32;
    fn nv_rs_is_runtime_kthread() -> bool;
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_acpi_sync_initial(pci: *mut c_void);
    fn nv_rs_acpi_invalidate_gpu(gpu_id: u32);
    /// Retires the UVM page tables in the GPU's kernel-side video memory (uvm_node.c); before `mem.fini`.
    fn nv_rs_uvm_vid_area_ending(gpu_id: u32);
    fn nv_rs_acpi_request_dnotifier(pci: *mut c_void);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gpc_clk_offset_mhz() -> i32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_mem_clk_offset_mhz() -> i32;
}

#[inline]
fn boot_clk_offsets_mhz() -> (i32, i32) {
    #[cfg(not(any(test, feature = "host")))]
    unsafe {
        (nv_rs_gpc_clk_offset_mhz(), nv_rs_mem_clk_offset_mhz())
    }
    #[cfg(any(test, feature = "host"))]
    {
        (0, 0)
    }
}

pub(crate) const MAX_GPUS: usize = 8;
const MAX_DETACHED_QUARANTINES: usize = 32;
const DUP_OBJECT_PAYLOAD_BYTES: usize = 28;
const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;
const QUARANTINED: u32 = 4;
const BOOTING_LOST: u32 = 5;
const QUARANTINED_PERMANENT: u32 = 6;
const QUARANTINED_DETACHED: u32 = 7;

// gpuEncodeDomainBusDevice leaves bits 7:5 clear (PCI device numbers are five bits).
const SLOT_STATE_SHIFT: u32 = 5;
const SLOT_STATE_MASK: u32 = 7 << SLOT_STATE_SHIFT;

const fn pack_slot_state(state: u32, gpu_id: u32) -> u32 {
    if state == FREE {
        FREE
    } else {
        (state << SLOT_STATE_SHIFT) | gpu_id
    }
}

#[derive(Clone, Copy)]
struct SlotState(u32);

impl SlotState {
    fn kind(self) -> u32 {
        (self.0 & SLOT_STATE_MASK) >> SLOT_STATE_SHIFT
    }

    fn gpu_id(self) -> u32 {
        self.0 & !SLOT_STATE_MASK
    }
}

struct Slot {
    state: AtomicU32,
    boot_generation: AtomicU64,
    gpu: AtomicPtr<Ga10xGpu>,
    kcb: AtomicPtr<KcbQueue>,
    stop: AtomicPtr<DmaQuarantineEntry>,
    pci_token: AtomicUsize,
    dsn: AtomicU64,
    pci_identity: AtomicU64,
    pending_hbm_baseline: AtomicU32,
    hbm_recovery: AtomicUsize,
    detached_unconfirmed_stop: AtomicBool,
    boot_teardown_skipped: AtomicBool,
    pending_route_purge: AtomicBool,
    kcb_readers: AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    state: AtomicU32::new(FREE),
    boot_generation: AtomicU64::new(0),
    gpu: AtomicPtr::new(ptr::null_mut()),
    kcb: AtomicPtr::new(ptr::null_mut()),
    stop: AtomicPtr::new(ptr::null_mut()),
    pci_token: AtomicUsize::new(0),
    dsn: AtomicU64::new(0),
    pci_identity: AtomicU64::new(0),
    pending_hbm_baseline: AtomicU32::new(0),
    hbm_recovery: AtomicUsize::new(0),
    detached_unconfirmed_stop: AtomicBool::new(false),
    boot_teardown_skipped: AtomicBool::new(false),
    pending_route_purge: AtomicBool::new(false),
    kcb_readers: AtomicU32::new(0),
};
static SLOTS: [Slot; MAX_GPUS] = [EMPTY; MAX_GPUS];
static NEXT_BOOT_GENERATION: AtomicU64 = AtomicU64::new(1);

// Tracks GPUs whose owned GA10x session was confirmed cleanly stopped by `end(gpu_id, true)`
// (e.g. `nv_rs_rmapi_gpu_remove`) so the subsequent `nv_rs_gpu_pm_remove_cleanup` call to
// `end_outcome(gpu_id, true)` still reports `Ga10xEndOutcome::Clean` for display DMA verdicts.
const REMOVED_CLEAN_TAG: u64 = 1 << 32;
static REMOVED_CLEAN_GPUS: [AtomicU64; MAX_GPUS] = [const { AtomicU64::new(0) }; MAX_GPUS];

fn removed_clean_entry(gpu_id: u32) -> u64 {
    REMOVED_CLEAN_TAG | u64::from(gpu_id)
}

fn record_removed_clean(gpu_id: u32) {
    let entry = removed_clean_entry(gpu_id);
    if REMOVED_CLEAN_GPUS
        .iter()
        .any(|slot| slot.load(Ordering::Relaxed) == entry)
    {
        return;
    }
    for slot in &REMOVED_CLEAN_GPUS {
        if slot
            .compare_exchange(0, entry, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
    }
}

fn take_removed_clean(gpu_id: u32) -> bool {
    let entry = removed_clean_entry(gpu_id);
    let mut found = false;
    for slot in &REMOVED_CLEAN_GPUS {
        if slot
            .compare_exchange(entry, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            found = true;
        }
    }
    found
}

fn clear_removed_clean(gpu_id: u32) {
    let _ = take_removed_clean(gpu_id);
}

struct DetachedQuarantine {
    key: AtomicU64,
    dsn: AtomicU64,
    pci_identity: AtomicU64,
    pending_hbm_baseline: AtomicU32,
    unconfirmed_stop: AtomicBool,
}

// The RM API node lock serializes access to detached records. Key zero means empty.
static DETACHED_QUARANTINES: [DetachedQuarantine; MAX_DETACHED_QUARANTINES] =
    [const { DetachedQuarantine::new() }; MAX_DETACHED_QUARANTINES];
static DETACHED_HBM_BASELINES: [DetachedQuarantine; MAX_DETACHED_QUARANTINES] =
    [const { DetachedQuarantine::new() }; MAX_DETACHED_QUARANTINES];
const RESERVED_HBM_RECORD: u64 = u64::MAX;

fn detached_records() -> impl Iterator<Item = &'static DetachedQuarantine> {
    DETACHED_QUARANTINES.iter().chain(&DETACHED_HBM_BASELINES)
}

pub(crate) fn is_different_device(previous_dsn: u64, previous_identity: u64, dsn: u64, identity: u64) -> bool {
    let previous_dsn = valid_dsn(previous_dsn);
    let dsn = valid_dsn(dsn);
    if previous_dsn != 0 && dsn != 0 {
        return previous_dsn != dsn;
    }
    previous_identity != 0 && identity != 0 && previous_identity != identity
}

impl DetachedQuarantine {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            dsn: AtomicU64::new(0),
            pci_identity: AtomicU64::new(0),
            pending_hbm_baseline: AtomicU32::new(0),
            unconfirmed_stop: AtomicBool::new(false),
        }
    }

    fn restore(&self, pci: *mut c_void, gpu_id: u32) -> Result<(), i32> {
        let pending = self.pending_hbm_baseline.load(Ordering::Relaxed);
        restore_hbm_baseline_for_boot(pci, gpu_id, pending)?;
        self.key.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn matches(&self, gpu_id: u32, dsn: u64, identity: u64) -> bool {
        self.key.load(Ordering::Relaxed) == u64::from(gpu_id) + 1
            && !is_different_device(
                self.dsn.load(Ordering::Relaxed),
                self.pci_identity.load(Ordering::Relaxed),
                dsn,
                identity,
            )
    }
}

/// Leaf spinlock guard serializing GA10x slot-state retirement transitions with deferred
/// modeset IRQ generation checks and in-memory IRQ state updates.
///
/// Lock order: `nv_rs_rm_api_lock` -> `nv_rs_rmapi_lock` -> `ga10x_slot_gen_lock` (strict leaf).
/// Never held across firmware RPCs, allocations, sleeping, or other locks.
#[cfg(not(test))]
pub(crate) struct SlotGenLockGuard {
    flags: usize,
}

#[cfg(not(test))]
impl SlotGenLockGuard {
    #[inline]
    pub(crate) fn acquire() -> Self {
        unsafe extern "C" {
            fn nv_rs_ga10x_slot_gen_lock() -> usize;
        }
        Self {
            flags: unsafe { nv_rs_ga10x_slot_gen_lock() },
        }
    }
}

#[cfg(not(test))]
impl Drop for SlotGenLockGuard {
    #[inline]
    fn drop(&mut self) {
        unsafe extern "C" {
            fn nv_rs_ga10x_slot_gen_unlock(flags: usize);
        }
        unsafe { nv_rs_ga10x_slot_gen_unlock(self.flags) };
    }
}

#[cfg(test)]
pub(crate) struct SlotGenLockGuard {
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Drop for SlotGenLockGuard {
    fn drop(&mut self) {
        TEST_SLOT_GEN_HELD.set(false);
    }
}

#[cfg(test)]
static TEST_SLOT_GEN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
std::thread_local! {
    static TEST_IN_RETIRE_LOCK: core::cell::Cell<Option<fn()>> = const { core::cell::Cell::new(None) };
    static TEST_BEFORE_GEN_LOCK: core::cell::Cell<Option<fn()>> = const { core::cell::Cell::new(None) };
    static TEST_SLOT_GEN_HELD: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(test)]
impl SlotGenLockGuard {
    pub(crate) fn acquire() -> Self {
        if let Some(hook) = TEST_BEFORE_GEN_LOCK.take() {
            hook();
        }
        let _guard = TEST_SLOT_GEN_LOCK.lock().unwrap();
        TEST_SLOT_GEN_HELD.set(true);
        Self { _guard }
    }

    pub(crate) fn try_acquire() -> Option<Self> {
        TEST_SLOT_GEN_LOCK.try_lock().ok().map(|guard| {
            TEST_SLOT_GEN_HELD.set(true);
            Self { _guard: guard }
        })
    }

    pub(crate) fn test_available() -> bool {
        Self::try_acquire().is_some()
    }

    pub(crate) fn test_held_by_current_thread() -> bool {
        TEST_SLOT_GEN_HELD.get()
    }
}

impl Slot {
    fn snapshot(&self) -> SlotState {
        SlotState(self.state.load(Ordering::Acquire))
    }

    fn publish(&self, gpu_id: u32, state: u32) {
        let _gen_guard = SlotGenLockGuard::acquire();
        self.state
            .store(pack_slot_state(state, gpu_id), Ordering::SeqCst);
    }

    fn wait_kcb_readers(&self) {
        while self.kcb_readers.load(Ordering::SeqCst) != 0 {
            core::hint::spin_loop();
        }
    }

    fn pin_active_for_events(&self, gpu_id: Option<u32>) -> Option<KcbRefGuard> {
        struct SlotReaderGuard<'a>(&'a AtomicU32);
        impl Drop for SlotReaderGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }

        let matches = |state: SlotState| {
            state.kind() == ACTIVE && gpu_id.is_none_or(|id| state.gpu_id() == id)
        };
        if !matches(self.snapshot()) {
            return None;
        }
        self.kcb_readers.fetch_add(1, Ordering::SeqCst);
        let _slot_guard = SlotReaderGuard(&self.kcb_readers);
        if matches(SlotState(self.state.load(Ordering::SeqCst))) {
            let p = self.kcb.load(Ordering::SeqCst);
            if !p.is_null() {
                return unsafe { KcbQueue::try_pin_raw(p) };
            }
        }
        None
    }

    fn pin_active_for_events_generation(
        &self,
        gpu_id: u32,
        generation: u64,
    ) -> Option<KcbRefGuard> {
        if generation == 0 || self.snapshot().0 != pack_slot_state(ACTIVE, gpu_id) {
            return None;
        }
        let _gen_guard = SlotGenLockGuard::acquire();
        if SlotState(self.state.load(Ordering::SeqCst)).0 != pack_slot_state(ACTIVE, gpu_id)
            || self.boot_generation.load(Ordering::SeqCst) != generation
        {
            return None;
        }
        let p = self.kcb.load(Ordering::SeqCst);
        if !p.is_null() {
            unsafe { KcbQueue::try_pin_raw(p) }
        } else {
            None
        }
    }

    /// Releases an owned `Heap<Ga10xGpu>` once `self.state` is no longer `ACTIVE`.
    /// Clears `self.kcb` and waits only for the lock-free lookup window (`kcb_readers`),
    /// then drops `Ga10xGpu`; `Ga10xGpu::drop` retires its separately allocated `KcbQueue`
    /// and defers the `KcbQueue` free to the last pinned `KcbRefGuard` outside
    /// `nv_rs_rmapi_lock`.
    fn release_owned_gpu(&self, gpu: Heap<Ga10xGpu>) {
        self.kcb.store(ptr::null_mut(), Ordering::SeqCst);
        self.wait_kcb_readers();
        drop(gpu);
    }

    fn same_device(&self, pci: usize, dsn: u64) -> bool {
        (pci != 0 && self.pci_token.load(Ordering::Relaxed) == pci) || self.matches_dsn(dsn)
    }

    fn matches_dsn(&self, dsn: u64) -> bool {
        let dsn = valid_dsn(dsn);
        dsn != 0 && self.dsn.load(Ordering::Relaxed) == dsn
    }

    fn matches_identity(&self, dsn: u64, identity: u64) -> bool {
        !is_different_device(
            self.dsn.load(Ordering::Relaxed),
            self.pci_identity.load(Ordering::Relaxed),
            dsn,
            identity,
        )
    }

    fn reserve(&self, pci: *mut c_void, gpu_id: u32, dsn: u64, identity: u64) -> u64 {
        clear_removed_clean(gpu_id);
        let dsn = valid_dsn(dsn);
        let generation = loop {
            let generation = NEXT_BOOT_GENERATION.fetch_add(1, Ordering::Relaxed);
            if generation != 0 {
                break generation;
            }
        };
        self.boot_generation.store(generation, Ordering::Relaxed);
        self.pci_token.store(pci as usize, Ordering::Relaxed);
        self.dsn.store(dsn, Ordering::Relaxed);
        self.pci_identity.store(identity, Ordering::Relaxed);
        self.boot_teardown_skipped.store(false, Ordering::Relaxed);
        self.publish(gpu_id, BOOTING);
        generation
    }

    fn release(&self) {
        self.finish_teardown(0, false, 0);
    }

    fn reserve_hbm_recovery(&self) -> bool {
        if self.hbm_recovery.load(Ordering::Relaxed) != 0 {
            return true;
        }
        let available = DETACHED_HBM_BASELINES.iter().position(|record| {
            record.key.compare_exchange(0, RESERVED_HBM_RECORD, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        });
        if let Some(index) = available {
            self.hbm_recovery.store(index + 1, Ordering::Relaxed);
        }
        available.is_some()
    }

    fn take_hbm_recovery(&self) -> Option<&'static DetachedQuarantine> {
        let index = self.hbm_recovery.swap(0, Ordering::Relaxed);
        DETACHED_HBM_BASELINES.get(index.wrapping_sub(1))
    }

    fn refresh_dsn_for_pending_hbm(&self, pci: *mut c_void, dma_leaked: bool, pending_hbm: u32) {
        if !dma_leaked
            && pending_hbm != 0
            && !pci.is_null()
            && self.dsn.load(Ordering::Relaxed) == 0
        {
            let refreshed = valid_dsn(unsafe { nv_rs_pci_dsn(pci) });
            if refreshed != 0 {
                self.dsn.store(refreshed, Ordering::Relaxed);
            }
        }
    }

    fn finish_teardown(&self, gpu_id: u32, dma_leaked: bool, pending_hbm: u32) {
        let next = if dma_leaked {
            QUARANTINED_PERMANENT
        } else if pending_hbm != 0 {
            QUARANTINED
        } else {
            FREE
        };
        if !dma_leaked {
            drop(GspStopReservation::take(&self.stop));
        }
        if next == FREE {
            if let Some(record) = self.take_hbm_recovery() {
                record.key.store(0, Ordering::Relaxed);
            }
            self.boot_teardown_skipped.store(false, Ordering::Relaxed);
            self.detached_unconfirmed_stop.store(false, Ordering::Relaxed);
            self.pending_route_purge.store(false, Ordering::Relaxed);
            self.pci_token.store(0, Ordering::Relaxed);
            self.dsn.store(0, Ordering::Relaxed);
            self.pci_identity.store(0, Ordering::Relaxed);
            self.boot_generation.store(0, Ordering::Relaxed);
        }
        self.pending_hbm_baseline
            .store(pending_hbm, Ordering::Relaxed);
        self.publish_teardown(gpu_id, next);
    }

    fn publish_teardown(&self, gpu_id: u32, next: u32) {
        let previous = {
            let _gen_guard = SlotGenLockGuard::acquire();
            #[cfg(test)]
            if let Some(hook) = TEST_IN_RETIRE_LOCK.take() {
                hook();
            }
            let prev = SlotState(
                self.state
                    .swap(pack_slot_state(next, gpu_id), Ordering::SeqCst),
            );
            self.kcb.store(ptr::null_mut(), Ordering::SeqCst);
            prev
        };
        #[cfg(not(any(test, feature = "host")))]
        if matches!(previous.kind(), BOOTING_LOST | ENDING) {
            unsafe { nv_rs_pci_notify_boot_ended() };
        }
        #[cfg(any(test, feature = "host"))]
        let _ = previous;
    }

    fn publish_booted(
        &self,
        gpu: *mut Ga10xGpu,
        pci: *mut c_void,
        gpu_id: u32,
        generation: u64,
    ) -> bool {
        self.kcb
            .store(unsafe { (*gpu).ev.kcb_ptr() }, Ordering::Relaxed);
        self.gpu.store(gpu, Ordering::Relaxed);
        #[cfg(not(test))]
        unsafe {
            nv_rs_pci_store_u32_release_for_gen(
                pci,
                self.state.as_ptr(),
                pack_slot_state(ACTIVE, gpu_id),
                generation,
            ) == 0
        }
        #[cfg(test)]
        {
            if pci_is_removed(pci)
                || unsafe { boot_dma_invalidated_for_pci(pci, generation) }
                || unsafe { nv_rs_pci_is_aer_recovering(pci) }
            {
                return false;
            }
            self.publish(gpu_id, ACTIVE);
            true
        }
    }

    #[inline(never)]
    fn retire_lost_boot(
        &self,
        gpu: Heap<Ga10xGpu>,
        gpu_id: u32,
        suspend_gen: u64,
        rm: Result<(), BootRmError>,
        publish_guard: Option<crate::gsp_bringup::NodeLockGuard>,
    ) -> i32 {
        self.retire_lost_boot_with(
            gpu,
            gpu_id,
            suspend_gen,
            rm,
            publish_guard,
            |gpu, hardware_live| crate::ga10x_events::stop(gpu, hardware_live),
        )
    }

    #[inline(never)]
    fn retire_lost_boot_with(
        &self,
        mut gpu: Heap<Ga10xGpu>,
        gpu_id: u32,
        suspend_gen: u64,
        rm: Result<(), BootRmError>,
        publish_guard: Option<crate::gsp_bringup::NodeLockGuard>,
        stop_events: impl FnOnce(&Ga10xGpu, bool) -> bool,
    ) -> i32 {
        let pci = gpu.get().pci;
        // Clear any pointers stored by `publish_booted` and keep the slot hidden in `BOOTING_LOST`
        // before dropping `nv_rs_rmapi_lock` to join the event IRQ thread.
        self.kcb.store(ptr::null_mut(), Ordering::Relaxed);
        self.gpu.store(ptr::null_mut(), Ordering::Relaxed);
        self.publish(gpu_id, BOOTING_LOST);
        let can_teardown_before = !self.boot_teardown_skipped.load(Ordering::Relaxed)
            && !pci_is_removed(pci)
            && !unsafe { boot_dma_invalidated_for_pci(pci, suspend_gen) };
        let had_lock = publish_guard.is_some();
        drop(publish_guard);
        let events_closed = stop_events(gpu.as_ref(), can_teardown_before);
        self.wait_kcb_readers();
        let _publish_guard = had_lock.then(crate::gsp_bringup::NodeLockGuard::acquire);

        let can_teardown = !self.boot_teardown_skipped.load(Ordering::Relaxed)
            && !pci_is_removed(pci)
            && !unsafe { boot_dma_invalidated_for_pci(pci, suspend_gen) };
        if !can_teardown {
            self.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            self.quarantine_lost_gpu(gpu_id);
            return ENODEV;
        }
        let gmc = gpu.get().gmc();
        let (dma_leaked, mut pending_hbm) = if unsafe { nv_rs_pci_is_aer_recovering(pci) } {
            gpu.get().teardown_without_dma(events_closed)
        } else {
            gpu.get().teardown_with_prestopped_events(events_closed)
        };
        if dma_leaked {
            self.pending_hbm_baseline
                .store(pending_hbm, Ordering::Relaxed);
            self.publish_teardown(gpu_id, QUARANTINED_PERMANENT);
            unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
            self.retire_gpu(gpu.into_raw());
            crate::gsp_route::forget_gpu(gpu_id, None);
            return ENODEV;
        }
        unsafe { crate::rmapi_node::on_ga10x_dma_quiesced(gpu_id) };
        if pending_hbm != 0 && ga10x_gsp::retry_ga100_hbm_baseline_restore(pci, pending_hbm) {
            pending_hbm = 0;
        }
        self.refresh_dsn_for_pending_hbm(pci, false, pending_hbm);
        if gmc {
            gmc_rearm(
                gpu_id,
                self.dsn.load(Ordering::Relaxed),
                self.pci_identity.load(Ordering::Relaxed),
            );
        }
        unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
        self.release_owned_gpu(gpu);
        self.finish_teardown(gpu_id, false, pending_hbm);
        crate::gsp_route::forget_gpu(gpu_id, None);
        if pending_hbm != 0 {
            ENODEV
        } else {
            match rm {
                Err(BootRmError::Setup(e)) => e,
                _ => EIO,
            }
        }
    }

    fn save_lost_hbm_baseline(&self) {
        if let Some(gpu) = unsafe { self.gpu.load(Ordering::Relaxed).as_ref() } {
            self.pending_hbm_baseline
                .store(gpu.saved_hbm_baseline(), Ordering::Relaxed);
        }
    }

    fn quarantine_lost_gpu(&self, gpu_id: u32) {
        self.save_lost_hbm_baseline();
        self.publish_teardown(gpu_id, QUARANTINED_PERMANENT);
        unsafe { nv_rs_uvm_vid_area_ending(gpu_id) };
        // Drain every in-flight lock-decoupled fast semsurf pin on `gpu_id` before
        // quarantining/retiring `Ga10xGpu`.
        crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
        unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
        self.retire_gpu(self.gpu.load(Ordering::Relaxed));
        crate::gsp_route::forget_gpu(gpu_id, None);
    }

    fn retire_gpu(&self, gpu: *mut Ga10xGpu) {
        self.retire_with(gpu, |gpu| {
            let g = unsafe { &mut *gpu };
            let abandoned = g.quarantine_skipped_teardown() && g.abandon_dma();
            if abandoned {
                g.objs.unretired_vas.clear_and_free();
                if let Some(owned) = unsafe { Heap::from_raw(gpu) } {
                    self.release_owned_gpu(owned);
                }
            }
            abandoned
        });
    }

    fn drain_pending_route_purge(&self, gpu_id: u32) {
        if self.pending_route_purge.swap(false, Ordering::AcqRel) {
            crate::gsp_route::forget_gpu(gpu_id, None);
        }
    }

    fn retry_quarantined_dma(&self, state: SlotState) -> bool {
        self.drain_pending_route_purge(state.gpu_id());
        self.retire_gpu(self.gpu.load(Ordering::Relaxed));
        let drained = self.gpu.load(Ordering::Relaxed).is_null();
        if state.kind() == QUARANTINED_DETACHED
            && drained
            && self.detached_unconfirmed_stop.load(Ordering::Relaxed)
        {
            self.reclaim_drained_detached_quarantine(state.gpu_id());
        }
        drained
    }

    fn detach_quarantine(&self, state: SlotState) {
        let gpu_id = state.gpu_id();
        self.drain_pending_route_purge(gpu_id);
        self.pci_token.store(0, Ordering::Relaxed);
        self.detached_unconfirmed_stop
            .store(state.kind() == QUARANTINED_PERMANENT, Ordering::Relaxed);
        self.publish(gpu_id, QUARANTINED_DETACHED);
        if self.gpu.load(Ordering::Relaxed).is_null() {
            self.reclaim_drained_detached_quarantine(gpu_id);
        }
    }

    fn reclaim_drained_detached_quarantine(&self, gpu_id: u32) {
        let unconfirmed_stop = self.detached_unconfirmed_stop.load(Ordering::Relaxed);
        let pending_hbm = self.pending_hbm_baseline.load(Ordering::Relaxed);
        if !unconfirmed_stop && pending_hbm == 0 {
            self.release();
            return;
        }
        let identity = self.pci_identity.load(Ordering::Relaxed);
        let dsn = self.dsn.load(Ordering::Relaxed);
        let record = if unconfirmed_stop {
            DETACHED_QUARANTINES.iter().find(|record| record.key.load(Ordering::Relaxed) == 0)
        } else {
            self.take_hbm_recovery()
        };
        if let Some(record) = record {
            record.dsn.store(dsn, Ordering::Relaxed);
            record.pci_identity.store(identity, Ordering::Relaxed);
            record.pending_hbm_baseline.store(pending_hbm, Ordering::Relaxed);
            record.unconfirmed_stop.store(unconfirmed_stop, Ordering::Relaxed);
            record.key.store(u64::from(gpu_id) + 1, Ordering::Relaxed);
        } else if unconfirmed_stop {
            let Some(stop) = GspStopReservation::take(&self.stop) else {
                return;
            };
            stop.publish(pending_hbm);
        } else {
            return;
        }
        self.release();
    }

    fn retire_with(&self, gpu: *mut Ga10xGpu, abandon: impl FnOnce(*mut Ga10xGpu) -> bool) {
        if !gpu.is_null() {
            let retained = if abandon(gpu) { ptr::null_mut() } else { gpu };
            self.gpu.store(retained, Ordering::Relaxed);
        }
    }
}

#[inline(never)]
pub(crate) fn pci_identity(pci: *mut c_void) -> u64 {
    let mut info = PciInfo::default();
    if unsafe { nv_rs_ga10x_pci_info(pci, &mut info) } != 0 {
        return 0;
    }
    u64::from(info.device) << 48
        | u64::from(info.subsystem_vendor) << 32
        | u64::from(info.subsystem_device) << 16
        | u64::from(info.revision) << 8
        | u64::from(info.dev_id & 0xff)
}

/// A driver profile's GSP-RM boot of a GPU is tried once until it is confirmed over: after a failed boot later opens of
/// that GPU are refused instead of booting GSP-RM again on it; a GPU whose GSP-RM was stopped cleanly (`end`: falcons
/// and DMA confirmed stopped, nothing left to restore, e.g. for suspend or RTD3) is re-armed, so the open after resume
/// boots it again, and so is one whose open failed before GSP-RM's boot started (an allocation before
/// `ga10x_gsp::boot`). Other GPUs keep their own attempt. An entry is a GPU that was tried: its PCI address
/// (`id`, `gpu_id + 1`, 0: free/reusable, `u64::MAX`: claiming), its whole PCIe device serial number (`dsn`), and its
/// PCI identity (`identity`), so another card later found at the same address is a GPU of its own (even when `dsn` is
/// `0`, a distinguishable replacement with a different `pci_identity` claims its own entry while leaving the prior
/// card's refusal intact; a card without either distinguishing identifier cannot be told apart and stays refused).
/// Distinguishable cards at the same address hold separate entries so a replacement's clean stop clears only its own
/// entry without removing the original card's refusal. Entries live in a lock-free linked list allocated on demand so
/// old failed cards never exhaust a fixed table and block a verified replacement; re-armed entries (`id == 0`) are
/// recycled before allocating new nodes, and storage is released on module shutdown. The slot quarantine is separate
/// and is not touched here.
struct GmcTriedEntry {
    next: AtomicPtr<GmcTriedEntry>,
    id: AtomicU64,
    dsn: AtomicU64,
    identity: AtomicU64,
}

static GMC_TRIED_HEAD: AtomicPtr<GmcTriedEntry> = AtomicPtr::new(ptr::null_mut());
const GMC_TRIED_CLAIMING: u64 = u64::MAX;

/// Records the first GMCAPI boot of the GPU at `gpu_id` with serial number `dsn` and PCI identity
/// `identity`; returns `Ok(true)` when the same or an indistinguishable device was tried already,
/// `Ok(false)` when a new attempt was claimed, or `Err(ENOMEM)` if per-device attempt storage
/// could not be allocated.
fn gmc_try_claim(gpu_id: u32, dsn: u64, identity: u64) -> Result<bool, i32> {
    let id = u64::from(gpu_id) + 1;
    let dsn = valid_dsn(dsn);
    let mut cur = GMC_TRIED_HEAD.load(Ordering::Acquire);
    while let Some(entry) = unsafe { cur.as_ref() } {
        if entry.id.load(Ordering::Acquire) == id
            && !is_different_device(
                entry.dsn.load(Ordering::Acquire),
                entry.identity.load(Ordering::Acquire),
                dsn,
                identity,
            )
        {
            return Ok(true);
        }
        cur = entry.next.load(Ordering::Acquire);
    }
    let mut cur = GMC_TRIED_HEAD.load(Ordering::Acquire);
    while let Some(entry) = unsafe { cur.as_ref() } {
        if entry
            .id
            .compare_exchange(0, GMC_TRIED_CLAIMING, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            entry.dsn.store(dsn, Ordering::Relaxed);
            entry.identity.store(identity, Ordering::Relaxed);
            entry.id.store(id, Ordering::Release);
            return Ok(false);
        }
        cur = entry.next.load(Ordering::Acquire);
    }
    let raw = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<GmcTriedEntry>()) }
        .cast::<GmcTriedEntry>();
    let Some(entry_ptr) = core::ptr::NonNull::new(raw) else {
        return Err(ENOMEM);
    };
    unsafe {
        entry_ptr.as_ptr().write(GmcTriedEntry {
            next: AtomicPtr::new(ptr::null_mut()),
            id: AtomicU64::new(id),
            dsn: AtomicU64::new(dsn),
            identity: AtomicU64::new(identity),
        });
    }
    let entry = unsafe { entry_ptr.as_ref() };
    let mut head = GMC_TRIED_HEAD.load(Ordering::Acquire);
    loop {
        entry.next.store(head, Ordering::Relaxed);
        match GMC_TRIED_HEAD.compare_exchange(head, raw, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(false),
            Err(current) => head = current,
        }
    }
}

#[cfg(test)]
fn gmc_tried_before(gpu_id: u32, dsn: u64, identity: u64) -> bool {
    gmc_try_claim(gpu_id, dsn, identity).expect("gmc attempt storage allocation failed")
}

/// A clean stop of the GMCAPI GSP-RM of the card at `gpu_id` with serial number `dsn` and PCI
/// identity `identity`: its next open may boot it again. Only that card's entry is cleared;
/// another card's failed attempt at the same address stays.
fn gmc_rearm(gpu_id: u32, dsn: u64, identity: u64) {
    let id = u64::from(gpu_id) + 1;
    let dsn = valid_dsn(dsn);
    let mut cur = GMC_TRIED_HEAD.load(Ordering::Acquire);
    while let Some(entry) = unsafe { cur.as_ref() } {
        if entry.id.load(Ordering::Acquire) == id
            && entry.dsn.load(Ordering::Acquire) == dsn
            && entry.identity.load(Ordering::Acquire) == identity
        {
            entry.id.store(0, Ordering::Release);
        }
        cur = entry.next.load(Ordering::Acquire);
    }
}

// Only module shutdown or the exclusive test fixture may free attempt-record storage.
#[cfg(any(test, not(nv_rs_edu_guest)))]
pub(crate) unsafe fn release_gmc_tried_storage() {
    let mut head = GMC_TRIED_HEAD.swap(ptr::null_mut(), Ordering::AcqRel);
    while let Some(entry) = unsafe { head.as_ref() } {
        let next = entry.next.load(Ordering::Relaxed);
        let _ = unsafe { nv_rs_clock_store_free(head.cast()) };
        head = next;
    }
}

/// GR context buffers of a GA102 by `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID` (GRAPHICS 0,
/// GRAPHICS_PM 9, PATCH 0x10, BUNDLE_CB 0x11, PAGEPOOL_GLOBAL 0x12, ATTRIBUTE_CB 0x13, RTV_CB_GLOBAL 0x14,
/// FECS_EVENT 0x17, PRIV_ACCESS_MAP 0x18), from GSP-RM.
pub(crate) const GR_ENGINE_IDS: usize = 0x1a;

/// One bound Display Context DMA hash-table entry in `disp_instmem_pa`.
#[repr(u8)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DispBindState {
    #[default]
    Free,
    Publishing,
    Published,
    Clearing,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct DispInstBind {
    pub state: DispBindState,
    pub client: u32,
    pub ctxdma: u32,
    pub chn_num: u32,
    pub hash_slot: u16,
    pub inst_32b_idx: u16,
}

/// Overflow NVENC resource-lock (`0x2080_8163`) slot held by a client beyond GSP-RM's
/// 8-session consumer cap. Valid all-zero.
#[derive(Clone, Copy)]
pub(crate) struct NvencOverflowSlot {
    pub client: u32,
    pub object: u32,
    pub count: u32,
}

/// One GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xGpu {
    pub gpu_id: u32,
    pub pci: *mut c_void,
    gsp: *mut Ga10xGsp,
    pub mem: Ga10xMem,
    pub sys: SysPool,
    pub objs: Objects,
    pub scrub: crate::ga10x_scrub::CeScrubber,
    pub ev: Events,
    pub mem_mapper_next_slot: usize,
    /// One RPC's parameters and reply (`fw::MAX_RPC_PAYLOAD` + header room).
    scratch: *mut u8,
    pub gr_size: [u32; GR_ENGINE_IDS],
    pub gr_align: [u32; GR_ENGINE_IDS],
    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT` (`0x20800a2a` engine 0 offset `0x164`).
    pub gr_max_subctx: u32,
    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PER_SUBCTX_HEADER_SUPPORT` (`0x20800a48` engine 0).
    pub gr_per_subctx_header: bool,
    /// The GPU's global GR buffers by PROMOTE_CTX id: BUNDLE_CB 3, PAGEPOOL 4, ATTRIBUTE_CB 5, RTV_CB 6 (video
    /// memory), FECS_EVENT 9 (system memory), PRIV_ACCESS_MAP 10, UNRESTRICTED_PRIV_ACCESS_MAP 11 (video memory).
    pub gr_global_pa: [u64; 12],
    pub gr_global_size: [u64; 12],
    pub gr_global_init: bool,
    pub golden_done: bool,
    /// A golden attempt whose client free failed: its temporaries, kept until a later free of that client succeeds.
    pub golden_held: GoldenTemps,
    /// Runlist of each RM engine type (`NV2080_ENGINE_TYPE`: GR0 1, COPY0.. 9..), from GSP-RM's device info.
    pub runlist: [u8; 0x40],
    pub runlist_valid: [bool; 0x40],
    /// Parsed `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`) entries (engine type,
    /// runlist, PBDMA list) for GRCE partner & async copy-engine selection (`ga10x_kchan`).
    pub engines: [nv_rs_core::gpu::kchan::DeviceInfoEngine; 64],
    pub num_engines: usize,
    /// NV0080 GET_CLASSLIST(_V2) is answered from the 580.178.04 CPU-RM class database (`gsp_route::class_list_580`);
    /// set once in `boot_rm`, only where the evidence holds (AD106 GeForce with display, 580 path) and GSP-RM's own
    /// list was read in full. `false`: GSP-RM's list (gated off, or the boot query failed: PMU class unknown).
    pub class_list_580: bool,
    /// `_nv042134rm`: GSP-RM's own class list had the PMU's class when asked once at boot (meaningful only with
    /// `class_list_580`).
    pub gsp_lists_pmu_class: bool,
    /// Display instance memory (64 KiB VRAM, registered via `0x2080_0a49`).
    pub disp_instmem_pa: u64,
    /// Bound display context DMAs in `disp_instmem_pa` (hash table `[0..0x2000)`, descriptors `[0x2000..0x10000)`).
    pub disp_binds: [DispInstBind; 1024],
    pub disp_binds_hi: u16,
    pub disp_clear_backoff_ms: u32,
    pub disp_clear_retry_at_ns: u64,
    pub disp_next_inst_idx: u16,
    pub disp_inst_used: [u64; 32],
    pub disp_hash_used: [u64; 16],
    /// Cached static hwmon discovery metadata (valid all-zero; probed lazily with backoff).
    hwmon_disc: nv_rs_core::gpu::hwmon_telemetry::HwmonDiscovery,
    hwmon_therm_ch: u8,
    hwmon_pwr_mask: u32,
    hwmon_pwr_policy_hint: u8,
    hwmon_pwr_policy_idx: u8,
    hwmon_temp_max_mc: i32,
    hwmon_temp_crit_mc: i32,
    hwmon_volt_rail_mask: u32,
    hwmon_volt_rail_idx: u8,
    /// Power monitor channel mask (`0x2080_a612` `+0x008`) and TGP policy index (`0x2080_a618` `+0x028`).
    pub pwr_channel_mask: u32,
    pub pwr_tgp_policy_idx: u8,
    pub pwr_tgp_valid: bool,
    /// Boot-discovered thermal limits (`0x2080_8546`: slowdown `0x0d`, shutdown `0x16`).
    pub hwmon_temp_max_c: u32,
    pub hwmon_temp_crit_c: u32,
    /// GSP-RM 615 accepted the RUSD buffer (`NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA`, `gsp_route::rusd_link`):
    /// unlinked again before GSP-RM unloads.
    pub rusd_linked: bool,
    /// Client subdevices holding overflow NVENC resource locks (`0x2080_8163`) beyond GSP-RM's consumer cap.
    nvenc_overflow: [NvencOverflowSlot; 64],
    /// Boot-time `gpc_clk_offset_mhz` / `mem_clk_offset_mhz` already applied to this GSP-RM session.
    boot_clk_offsets_applied: bool,
    /// Cached `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (`0x2080_2a08`), constant per GPU.
    ce_mthd_buf_size: u32,
    /// Host-tracked compute-mode rules (`0..=3`) and reservation owner client (`subdevice_ctrl_gpu_kernel.c`).
    pub compute_mode_rules: u32,
    pub compute_mode_res_client: u32,
    /// Cached default `NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER` (`0x2080_121b`) reply.
    pub gr_sm_order_cached: bool,
    pub gr_sm_order_len: u16,
    pub gr_sm_order_buf: [u8; 10_264],
    /// True once any ZBC table write (`0x9096_0101/0102/0104/0105`) ran on this GPU session.
    pub zbc_mutated: bool,
    /// Per-GPU cache of immutable RM controls and `GET_INFO` indices (`rmapi_cache.c`).
    pub rm_ctrl_cache: nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache,
}

impl Drop for Ga10xGpu {
    fn drop(&mut self) {
        let kcb = self.ev.take_kcb();
        if !kcb.is_null() {
            // Safety: `Ga10xGpu` owns the single owner reference to `kcb`. If `kcb` was
            // published in `Slot::kcb`, `Slot::release_owned_gpu` already cleared `Slot::kcb`
            // and waited for `Slot::kcb_readers` to drain before dropping `Ga10xGpu`.
            unsafe { KcbQueue::retire_raw(kcb) };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubdevCtrlErr {
    Transport,
    RmTransient,
    RmPermanent,
}

/// Two elements: a control larger than one element (0x2080e0af, 80904 B, `nvidia-smi -lgc`) plus its header goes
/// as a large RPC (`Ga10xGsp::rpc_large`), and its reply is joined here.
pub(crate) const SCRATCH_BYTES: usize = 2 * fw::MAX_ELEMENT_BYTES;

enum BootRmError {
    OrderlyRemoval,
    PciRecovery,
    Setup(i32),
}

impl BootRmError {
    fn from_setup(gsp: &Ga10xGsp, error: i32) -> Self {
        if matches!(error, EIO | ENODEV) && gsp.pci_recovery_aborted_boot() {
            Self::PciRecovery
        } else if error == EIO && gsp.orderly_boot_cancelled() {
            Self::OrderlyRemoval
        } else {
            Self::Setup(error)
        }
    }
}

impl Ga10xGpu {
    /// Returns the cached CE fault method buffer size (`0x2080_2a08`), querying GSP-RM at most once.
    #[inline(never)]
    pub(crate) fn ce_mthd_buf_size_status(&mut self) -> Result<Result<u32, u32>, i32> {
        if self.ce_mthd_buf_size != 0 {
            return Ok(Ok(self.ce_mthd_buf_size));
        }
        let mut size = [0u8; 4];
        let (ic, is) = (self.mem.info.client, self.mem.info.subdevice);
        let st = self.rm_control(ic, is, 0x2080_2a08, &mut size)?;
        let sz = fw::rd32(&size, 0).unwrap_or(0);
        if st != 0 {
            return Ok(Err(st));
        }
        if sz == 0 || sz > 0x4_0000 {
            return Ok(Err(0x40)); // NV_ERR_INVALID_STATE
        }
        self.ce_mthd_buf_size = sz;
        Ok(Ok(sz))
    }

    pub(crate) fn acquire_nvenc_overflow(&mut self, client: u32, object: u32) -> bool {
        let mut free_idx: Option<usize> = None;
        for (i, slot) in self.nvenc_overflow.iter_mut().enumerate() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                if let Some(next) = slot.count.checked_add(1) {
                    slot.count = next;
                    return true;
                }
                return false;
            }
            if slot.count == 0 && free_idx.is_none() {
                free_idx = Some(i);
            }
        }
        if let Some(i) = free_idx {
            self.nvenc_overflow[i] = NvencOverflowSlot {
                client,
                object,
                count: 1,
            };
            return true;
        }
        false
    }

    pub(crate) fn release_nvenc_overflow(&mut self, client: u32, object: u32) -> bool {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                slot.count -= 1;
                if slot.count == 0 {
                    slot.client = 0;
                    slot.object = 0;
                }
                return true;
            }
        }
        false
    }

    pub(crate) fn clear_nvenc_overflow_object(&mut self, client: u32, object: u32) {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                slot.client = 0;
                slot.object = 0;
                slot.count = 0;
            }
        }
    }

    pub(crate) fn clear_nvenc_overflow_client(&mut self, client: u32) {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client {
                slot.client = 0;
                slot.object = 0;
                slot.count = 0;
            }
        }
    }

    /// Applies opt-in `gpc_clk_offset_mhz` / `mem_clk_offset_mhz` via GSP-RM's
    /// `0x2080_9029` -> `0x2080_9030` -> `0x2080_d031` sequence, clamped to VBIOS bounds. GSP-RM 615
    /// (`gmc`) takes the same sequence and sizes: its own NVML sends these three controls at 904 and
    /// 1544 bytes for `nvmlDeviceSetGpcClkVfOffset` / `nvmlDeviceSetMemClkVfOffset`.
    #[inline(never)]
    fn apply_boot_clock_offsets_locked(&mut self) {
        use nv_rs_core::gpu::gsp_clk_offset as co;

        if self.boot_clk_offsets_applied {
            return;
        }
        let (gpc_mhz, mem_mhz) = boot_clk_offsets_mhz();
        if gpc_mhz == 0 && mem_mhz == 0 {
            self.boot_clk_offsets_applied = true;
            return;
        }
        // The 615 export table lists none of the three (its NVML calls reach GSP-RM through the gmc
        // pass-through): there an absent entry is the observed size, a listed one must still match.
        let gmc = self.gmc();
        let size_is = |cmd: u32, bytes: usize| match nv_rs_core::rmapi::server::control_info(cmd) {
            Some(m) => m.param_size as usize == bytes,
            None => gmc,
        };
        let sizes_ok = size_is(co::CMD_CLK_DOMAINS_GET_INFO, co::GET_INFO_BYTES)
            && size_is(co::CMD_CLK_DOMAINS_GET_CONTROL, co::CONTROL_BYTES)
            && size_is(co::CMD_CLK_DOMAINS_SET_CONTROL, co::CONTROL_BYTES);
        if !sizes_ok {
            self.boot_clk_offsets_applied = true;
            return;
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        if client == 0 || subdev == 0 {
            return;
        }
        let raw = ga10x_gsp::alloc_zeroed(co::CONTROL_BYTES);
        if raw.is_null() {
            return;
        }
        let buf = unsafe { core::slice::from_raw_parts_mut(raw, co::CONTROL_BYTES) };
        let domains = match self.rm_control_with_copyback(
            client,
            subdev,
            co::CMD_CLK_DOMAINS_GET_INFO,
            &mut buf[..co::GET_INFO_BYTES],
        ) {
            Ok((0, true)) => co::parse_prog_domains(&buf[..co::GET_INFO_BYTES]),
            _ => None,
        };
        if let Some(domains) = domains {
            for (tag, d) in [
                (&b"GSP clock VBIOS bounds gpc (min_khz, max_khz, index)\0"[..], domains.gpc),
                (&b"GSP clock VBIOS bounds mclk (min_khz, max_khz, index)\0"[..], domains.mclk),
            ] {
                if let Some(d) = d {
                    ga10x_gsp::note(self.pci, tag, d.min_khz as u32 as u64, d.max_khz as u32 as u64, u64::from(d.index), 0);
                }
            }
            co::prepare_get_control(&domains, buf);
            if matches!(
                self.rm_control_with_copyback(client, subdev, co::CMD_CLK_DOMAINS_GET_CONTROL, buf),
                Ok((0, true))
            ) {
                let applied = co::patch_control_offsets(&domains, buf, gpc_mhz, mem_mhz);
                if applied.patched_mask == 0 {
                    self.boot_clk_offsets_applied = true;
                } else {
                    let res = self.rm_control(client, subdev, co::CMD_CLK_DOMAINS_SET_CONTROL, buf);
                    let st = match res {
                        Ok(0) => {
                            self.boot_clk_offsets_applied = true;
                            0
                        }
                        Ok(s) => u64::from(s),
                        Err(e) => e as u64,
                    };
                    ga10x_gsp::note(
                        self.pci,
                        b"GSP clock offsets (gpc_khz, mclk_khz, mask, status)\0",
                        u64::from(applied.gpc_khz as u32),
                        u64::from(applied.mclk_khz as u32),
                        u64::from(applied.patched_mask),
                        st,
                    );
                }
            }
        }
        ga10x_gsp::free(raw);
    }

    /// Records `chid` as the CE scrubber channel. A later RC event for it sets `scrub_rc`.
    pub(crate) fn arm_scrub_watch(&mut self, chid: u32) {
        if self.gsp.is_null() || chid == 0 {
            return;
        }
        unsafe {
            let gsp = &mut *self.gsp;
            gsp.scrub_watch_chid = chid;
            gsp.scrub_rc = false;
        }
    }

    pub(crate) fn clear_scrub_watch(&mut self) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).scrub_watch_chid = 0 };
        }
    }

    pub(crate) fn scrub_rc_pending(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).scrub_rc }
    }

    pub(crate) fn clear_scrub_rc(&mut self) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).scrub_rc = false };
        }
    }

    /// Drains unsolicited async events from GSP-RM's message queue into `posted_events`.
    pub(crate) fn drain_gsp_msgq(&mut self) -> usize {
        if self.gsp.is_null() {
            0
        } else {
            unsafe { (&mut *self.gsp).drain_events() }
        }
    }

    /// Pops the next decoded `EVENT_POST_EVENT` (`0x1003`) record from GSP-RM.
    pub(crate) fn take_gsp_posted_event(&mut self) -> Option<ga10x_gsp::PostedEvent> {
        if self.gsp.is_null() {
            None
        } else {
            unsafe { (&mut *self.gsp).take_posted_event() }
        }
    }

    /// Prints the stock `NVRM: Xid` line of each Xid GSP-RM raised since the last call (`krcReportXid_IMPL`), with the
    /// pid and name of the process that allocated the channel (`KernelChannel::ProcessID`), the name as captured then
    /// ([`ChannelProcess`]). The lines are rate-limited per GPU ([`nv_rs_core::gpu::gsp_xid::XidQueue::admit`]). An
    /// empty error log can wait a few passes for its RC ([`nv_rs_core::gpu::gsp_xid::XidQueue::hold_front`]).
    pub(crate) fn log_gsp_xids(&mut self, gpu: u32) {
        if self.gsp.is_null() {
            return;
        }
        let objs = &self.objs;
        unsafe { &mut *self.gsp }.log_xids(gpu, false, |r| {
            r.owner_process(|chid| objs.chid_process(chid))
        });
    }

    /// Channel `chid` of `process` is being freed: Xids of it still queued keep `process` as their owner
    /// ([`nv_rs_core::gpu::gsp_xid::XidQueue::channel_freed`]).
    pub(crate) fn xid_channel_freed(&mut self, chid: u32, process: ChannelProcess) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).xid.channel_freed(chid, process) };
        }
    }

    /// A new channel holds `chid`: Xids of the ChID's earlier channels still queued neither pair with its events nor
    /// take its owner ([`nv_rs_core::gpu::gsp_xid::XidQueue::channel_allocated`]).
    pub(crate) fn xid_channel_allocated(&mut self, chid: u32) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).xid.channel_allocated(chid) };
        }
    }

    /// Drops the queued GSP `EVENT_POST_EVENT` records of `client` (only those of its event `event` when given).
    pub(crate) fn purge_gsp_posted_events(&mut self, client: u32, event: Option<u32>) {
        if !self.gsp.is_null() {
            unsafe { (&mut *self.gsp).purge_posted_events(client, event) };
        }
    }

    /// True if any decoded GSP `EVENT_POST_EVENT` records are queued for delivery.
    pub(crate) fn has_posted_events(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).has_posted_events() }
    }

    /// True if GSP-RM's message queue currently has unread pages.
    pub(crate) fn has_pending_gsp_msgq(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).has_pending_msgq() }
    }

    pub fn engine_topology(&self) -> nv_rs_core::gpu::gsp_engine_topology::EngineTopology<'_> {
        nv_rs_core::gpu::gsp_engine_topology::EngineTopology::new(
            &self.runlist, &self.runlist_valid, &self.mem.info.engine_caps,
        )
    }

    pub fn boot_id(&self) -> nv_rs_core::gpu::chip_arch::BootId {
        if self.gsp.is_null() {
            return nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(0, 0);
        }
        unsafe { (*self.gsp).boot_id }
    }

    /// True if `NV_FUSE_STATUS_OPT_DISPLAY` reported display fused off during GSP boot.
    pub fn display_fused_off(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).display_fused_off }
    }

    /// Exact per-GPU `(main, pm, patch)` GR context buffer sizes matching 580.178.04
    /// `kgraphicsGetMainCtxBufferSize_IMPL` + `kgrctxAlloc{MainCtx,Pm,Patch}Buffer_IMPL`:
    /// `0x20800a32` (`gr_size[0]`, `gr_size[9]`, `gr_size[0x10]`), plus the per-subcontext header
    /// pages (`align_up(main, 4K) + max_subctx * 4K`) when `0x20800a48` reports
    /// `bPerSubctxHeaderSupported` and `0x20800a2a` (`+0x164`) reports `max_subctx`.
    /// Falls back to architecture defaults only when a queried slot is 0.
    pub fn ctx_sizes(&self) -> [u64; 3] {
        nv_rs_core::gpu::gsp_resource_profile::GraphicsResources::context_sizes_for_boot(
            self.boot_id(), [self.gr_size[0], self.gr_size[9], self.gr_size[0x10]],
            self.gr_max_subctx, self.gr_per_subctx_header,
        ).bytes
    }

    /// GB20x: preserve the existing generic memory-kind policy.
    pub fn gmk_only_kinds(&self) -> bool {
        use nv_rs_core::gpu::gsp_resource_profile::MemoryKinds;
        MemoryKinds::for_existing_boot(self.boot_id()) == MemoryKinds::GenericOnly
    }

    /// Returns `(gpfifo_channel_class, ce_copy_class)` for internal CE scrubbing across all
    /// GSP-RM generations (Turing `0xc5b5` through Blackwell `0xcab5`). Unlike
    /// [`Self::ce_classes`], an unknown copy class is `None`: the scrubber's methods are
    /// known only for these.
    pub fn scrub_ce_classes(&self) -> Option<(u32, u32)> {
        let profile = self.boot_id().profile()?;
        let copy = u32::from(profile.copy_engine_class);
        if matches!(copy, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5) {
            Some((u32::from(profile.channel_class), copy))
        } else {
            None
        }
    }

    /// Existing golden capture classes, separate from primary class identity.
    pub fn golden_classes(&self) -> (u32, u32) {
        nv_rs_core::gpu::gsp_resource_profile::GraphicsResources::golden_classes_for_boot(self.boot_id())
    }

    /// Returns `(channel_class, copy_engine_class)` for kernel CE channels across all GSP-RM
    /// generations (Turing through Blackwell/Rubin).
    #[allow(dead_code)]
    pub(crate) fn ce_classes(&self) -> Option<nv_rs_core::gpu::kchan::Classes> {
        let profile = self.boot_id().profile()?;
        Some(nv_rs_core::gpu::kchan::Classes {
            channel: u32::from(profile.channel_class),
            copy: u32::from(profile.copy_engine_class),
        })
    }

    /// True on GB20x (Blackwell 2), where `kfifoGenerateWorkSubmitTokenHal_GB202` sets bit 30.
    #[allow(dead_code)]
    pub(crate) fn is_gb20x(&self) -> bool {
        self.boot_id().arch_family()
            == Some(nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2)
    }

    /// Ensures GSP-RM's device-info table (`0x2080_1112`) has been queried into `self.engines`.
    #[allow(dead_code)]
    pub(crate) fn ensure_device_info(&mut self) -> Result<(), i32> {
        if self.num_engines == 0 {
            self.device_info()?;
        }
        Ok(())
    }

    /// GSP-RM 615.71.09 (`ga10x_gsp_rm=615`).
    pub(crate) fn gmc(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).gmc }
    }

    /// The GPU's and its root port's PCIe Link Capabilities and Link Control/Status registers,
    /// read now (`cpu_rm_info`).
    pub(crate) fn link_caps_for_pci(pci: *mut c_void) -> nv_rs_core::gpu::cpu_rm_info::LinkCaps {
        let (mut gpu, mut root, mut gpu_ctrl_status, mut root_ctrl_status) = (0u32, 0u32, 0u32, 0u32);
        unsafe {
            nv_rs_ga10x_link_caps(
                pci,
                &mut gpu,
                &mut root,
                &mut gpu_ctrl_status,
                &mut root_ctrl_status,
            )
        };
        nv_rs_core::gpu::cpu_rm_info::LinkCaps {
            gpu,
            root,
            gpu_ctrl_status,
            root_ctrl_status,
        }
    }

    /// The GSP-RM transport still runs (a reply it cannot skip stops it: `drop_message`).
    fn transport_running(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).running }
    }

    pub(crate) fn link_caps(&self) -> nv_rs_core::gpu::cpu_rm_info::LinkCaps {
        Self::link_caps_for_pci(self.pci)
    }

    fn scratch(&mut self, len: usize) -> Result<&mut [u8], i32> {
        if len > SCRATCH_BYTES {
            return Err(EINVAL);
        }
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        fw::zero(&mut s[..len]);
        Ok(&mut s[..len])
    }

    /// The RPC with the payload in `scratch[..tx_len]`; the reply replaces it. `(rpc_result, reply bytes)`.
    fn rpc_scratch(&mut self, function: u32, tx_len: usize) -> Result<(u32, usize), i32> {
        self.rpc_scratch_staged(function, tx_len)
            .map_err(|(e, _)| e)
    }

    /// Staged variant of [`Self::rpc_scratch`] returning `Err((errno, published))`.
    fn rpc_scratch_staged(
        &mut self,
        function: u32,
        tx_len: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        let gsp = unsafe { &mut *self.gsp };
        gsp.rpc_inplace_staged(function, s, tx_len)
    }

    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`): the RM status, with the parameters GSP-RM wrote back.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying `(client, object)`
    /// before creating a new firmware object of any class under that key.
    #[inline(never)]
    pub fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        if object != 0 {
            crate::ga10x_objects::reconcile_retained_vas(self, client, object)?;
        }
        let h = RM_ALLOC_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len)?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| EINVAL);
        w(b, 0, client)?;
        w(b, 4, parent)?;
        w(b, 8, object)?;
        w(b, 12, class)?;
        w(b, 20, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch(function::GSP_RM_ALLOC, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 16).unwrap_or(0x40)
        };
        if len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    #[inline(never)]
    fn rm_control_with_reply(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
        header: ControlHeader,
    ) -> Result<(u32, bool), (i32, bool)> {
        let h = RM_CONTROL_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len).map_err(|e| (e, false))?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| (EINVAL, false));
        w(b, 0, client)?;
        w(b, 4, object)?;
        w(b, 8, cmd)?;
        w(b, 16, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch_staged(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        rm_control_reply(res, &b[..n.min(b.len())], cmd, params, header)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): returns `(rm_status, copied_back)` where
    /// `copied_back` is `true` only when `rm_status == 0`, `params` is non-empty, and the GSP reply
    /// carried at least `h + params.len()` bytes. Note that `copied_back` indicates a full
    /// successful reply and does not track every mutation of `params`: complete AUX replies
    /// (`NV0073_CTRL_CMD_DP_AUXCH_CTRL` `0x0073_1341` on `NV_ERR_BUSY_RETRY` / `NV_ERR_TIMEOUT_RETRY`)
    /// also copy their retry parameters into `params` while returning `(rm_status, false)`.
    #[inline(never)]
    pub fn rm_control_with_copyback(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<(u32, bool), i32> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::Optional)
            .map_err(|(e, _)| e)
    }

    #[inline(never)]
    pub fn rm_control_with_copyback_staged(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<(u32, bool), (i32, bool)> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::Required)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): staged variant returning `Err((errno, published))`.
    #[inline(never)]
    pub fn rm_control_staged(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, (i32, bool)> {
        self.rm_control_with_copyback_staged(client, object, cmd, params)
            .map(|(st, _)| st)
    }

    #[inline(never)]
    pub(crate) fn rm_page_directory_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, (i32, bool)> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::PageDirectory)
            .map(|(status, _)| status)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): returns the RM status. Parameters are copied
    /// back on success (`rm_status == 0` with a full payload), and complete AUX retry replies
    /// (`NV0073_CTRL_CMD_DP_AUXCH_CTRL` `0x0073_1341` on `NV_ERR_BUSY_RETRY` / `NV_ERR_TIMEOUT_RETRY`)
    /// also update `params` on error with `retryTimeMs` / `replyType`; other errors leave `params`
    /// unchanged.
    #[inline(never)]
    /// Architecture-matched sysmembar flush (`kbusSendSysmembarSingle`):
    /// - GH100 / GB100 / GB102 (`SysmembarFlush::GspControl`): GSP internal control
    ///   `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` (`0x2080_0a70`, 0-byte payload).
    /// - GB10B / GB10C / GB110 / GB112 / GB20x / GB20B / GB20C / Rubin (`SysmembarFlush::XalUflush`):
    ///   direct XAL UFLUSH ticket pair `0x10f800` / `0x10f804`.
    /// - Turing / Ampere / Ada (`SysmembarFlush::LegacyUflush`): legacy `NV_UFLUSH_FB_FLUSH` `0x70000`.
    pub fn fb_flush(&mut self) -> Result<(), i32> {
        if self.mem.flush_mode == fw::SysmembarFlush::GspControl {
            self.mem.drain_bar1_wc();
            let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
            return match self.rm_control(c, s, fw::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR, &mut []) {
                Ok(0) => Ok(()),
                Ok(_) => Err(EIO),
                Err(e) => Err(e),
            };
        }
        self.mem.fb_flush()
    }

    pub fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        self.rm_control_with_copyback(client, object, cmd, params)
            .map(|(st, _)| st)
    }

    /// `GSP_RM_CONTROL` executed directly inside `self.scratch` (zero stack array, zero extra
    /// heap allocation). Calls `fill` with the zeroed `len`-byte parameter window, sends the
    /// RPC, and returns `(rm_status, Some(&[u8]))` when `rm_status == 0` and GSP-RM copied at
    /// least `len` reply bytes back.
    #[inline(never)]
    pub fn rm_control_in_scratch(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), u32>,
    ) -> Result<(u32, Option<&[u8]>), (i32, bool)> {
        let h = RM_CONTROL_HEADER_BYTES;
        let b = self.scratch(h + len).map_err(|e| (e, false))?;
        fw::wr32(b, 0, client).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 4, object).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 8, cmd).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 16, len as u32).map_err(|_| (EINVAL, false))?;
        if let Err(st) = fill(&mut b[h..h + len]) {
            return Ok((st, None));
        }
        let (res, n) = self.rpc_scratch_staged(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = rm_control_status(res, &b[..n.min(b.len())]).unwrap_or(0x40);
        if st == 0 && len > 0 && n >= h + len {
            Ok((0, Some(&b[h..h + len])))
        } else {
            Ok((st, None))
        }
    }

    /// `ALLOC_MEMORY` (`rpc_alloc_memory_v13_01`, `func::ALLOC_MEMORY = 0x04`): registers a
    /// contiguous physical/DMA memory descriptor with GSP-RM, returning the RM status.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying
    /// `(hdr.client, hdr.memory)` before registering a new firmware object under that key.
    #[inline(never)]
    pub fn rm_alloc_memory_contiguous(
        &mut self,
        hdr: &nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader,
        phys_addr: u64,
    ) -> Result<u32, i32> {
        if hdr.memory != 0 {
            crate::ga10x_objects::reconcile_retained_vas(self, hdr.client, hdr.memory)?;
        }
        let len = nv_rs_core::gpu::gsp_rpc::ALLOC_MEMORY_HEADER_BYTES + 8;
        let b = self.scratch(len)?;
        hdr.encode(&[phys_addr], b).map_err(|_| EINVAL)?;
        let (res, _) = self.rpc_scratch(nv_rs_core::gpu::gsp_rpc::func::ALLOC_MEMORY, len)?;
        Ok(res)
    }

    /// `FREE` (`rpc_free_v03_00`): the RM status.
    #[inline(never)]
    pub fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32> {
        let b = self.scratch(FREE_PAYLOAD_BYTES)?;
        for (o, v) in [(0usize, client), (4, parent), (8, object)] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, n) = self.rpc_scratch(function::FREE, FREE_PAYLOAD_BYTES)?;
        if res != 0 {
            return Ok(res);
        }
        if n < FREE_PAYLOAD_BYTES {
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(fw::rd32(b, 12).unwrap_or(0x40))
    }

    /// `DUP_OBJECT` (`rpc_dup_object_v03_00` / `NVOS55_PARAMETERS_v03_00`, 28 bytes): the RM status.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying
    /// `(dst_client, dst_object)` before duplicating any firmware object under that key.
    #[inline(never)]
    pub fn rm_dup_object(
        &mut self,
        dst_client: u32,
        dst_parent: u32,
        dst_object: u32,
        src_client: u32,
        src_object: u32,
        flags: u32,
    ) -> Result<u32, i32> {
        if dst_object != 0 {
            crate::ga10x_objects::reconcile_retained_vas(self, dst_client, dst_object)?;
        }
        let b = self.scratch(DUP_OBJECT_PAYLOAD_BYTES)?;
        for (o, v) in [
            (0usize, dst_client),
            (4, dst_parent),
            (8, dst_object),
            (12, src_client),
            (16, src_object),
            (20, flags),
            (24, 0),
        ] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, _) = self.rpc_scratch(function::DUP_OBJECT, DUP_OBJECT_PAYLOAD_BYTES)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(if res != 0 {
            res
        } else {
            fw::rd32(b, 24).unwrap_or(0x40)
        })
    }

    /// A control on GSP-RM's internal subdevice that keeps the RM status: a teardown log built from this
    /// value tells a firmware refusal apart from a transport failure, which `internal_control()` collapses
    /// into the same `EREMOTEIO`.
    #[inline(never)]
    pub(crate) fn internal_control_status(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        self.rm_control(c, s, cmd, params)
    }

    /// A control on GSP-RM's internal subdevice (the kernel side's own queries); RM errors as `EREMOTEIO`.
    #[inline(never)]
    pub(crate) fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        match self.rm_control(c, s, cmd, params)? {
            0 => Ok(()),
            st => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status)\0",
                    u64::from(cmd),
                    u64::from(st),
                    0,
                    0,
                );
                Err(EREMOTEIO)
            }
        }
    }

    /// `gpuConstructUserRegisterAccessMap_IMPL` (gpu_register_access_map.c:217, 615.71.09): the size GSP-RM reports
    /// with `NV2080_CTRL_CMD_INTERNAL_GPU_GET_USER_REGISTER_ACCESS_MAP` (0x20800a41, 20492 B, `userRegisterAccessMapSize`
    /// at 0), rounded up to 4 bytes. The stock CPU-RM reserves it in its heap (`memmgrCalcReservedFbSpaceHal_GM107`),
    /// so it is part of the heap size it reports. Stock fails the GPU's construction when the control fails
    /// (gpu.c:2187, `NV_ASSERT_OK_OR_RETURN(gpuConstructUserRegisterAccessMap(pGpu))`); so does this: the error is
    /// returned to `boot_rm`, whose caller tears the GPU down. Zero is kept only for a successful zero-size reply.
    #[inline(never)]
    fn user_register_access_map(&mut self) -> Result<u64, i32> {
        const CMD: u32 = 0x2080_0a41;
        const LEN: usize = 20492;
        match self
            .scratch_subdev_control_status(CMD, LEN, |_| {})
            .map(|b| fw::rd32(b, 0).map(|n| u64::from(n).next_multiple_of(4)))
        {
            Ok(Ok(size)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"user register access map (bytes)\0",
                    size,
                    0,
                    0,
                    0,
                );
                Ok(size)
            }
            Ok(Err(_)) => Err(EIO),
            Err(e) => {
                let transport = matches!(e, SubdevCtrlErr::Transport);
                ga10x_gsp::error(
                    self.pci,
                    b"user register access map: control failed (transport)\0",
                    u64::from(transport),
                    0,
                    0,
                    0,
                );
                Err(if transport { EIO } else { EREMOTEIO })
            }
        }
    }

    /// Executes an internal GSP-RM subdevice control directly in `self.scratch` (zero stack
    /// array, zero heap allocation). Distinguishes transport failures (e.g. GSP RPC timeout)
    /// from permanent RM unsupported statuses vs transient RM failures.
    #[inline(never)]
    fn scratch_subdev_control_status(
        &mut self,
        cmd: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<&[u8], SubdevCtrlErr> {
        let h = RM_CONTROL_HEADER_BYTES;
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        let b = self
            .scratch(h + len)
            .map_err(|_| SubdevCtrlErr::Transport)?;
        fw::wr32(b, 0, client).map_err(|_| SubdevCtrlErr::Transport)?;
        fw::wr32(b, 4, subdev).map_err(|_| SubdevCtrlErr::Transport)?;
        fw::wr32(b, 8, cmd).map_err(|_| SubdevCtrlErr::Transport)?;
        fw::wr32(b, 16, len as u32).map_err(|_| SubdevCtrlErr::Transport)?;
        fill(&mut b[h..h + len]);
        let (res, n) = self
            .rpc_scratch(function::GSP_RM_CONTROL, h + len)
            .map_err(|_| SubdevCtrlErr::Transport)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else if n >= h + len {
            fw::rd32(b, 12).unwrap_or(0x40)
        } else {
            0x40
        };
        if st == 0 && n >= h + len {
            Ok(&b[h..h + len])
        } else if nv_rs_core::gpu::hwmon_telemetry::is_permanent_unsupported_rm_status(st) {
            Err(SubdevCtrlErr::RmPermanent)
        } else {
            Err(SubdevCtrlErr::RmTransient)
        }
    }

    /// Probes any still-pending static thermal/power channel indices and thermal limits from
    /// GSP-RM, preserving previously discovered values, caching permanent unsupported results
    /// separately, backing off on transient failures, and stopping immediately on a GSP
    /// transport failure (`returns false`) so a hung RPC does not serialize further timeouts.
    #[inline(never)]
    fn probe_hwmon_static(&mut self) -> bool {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        let mut progress = false;

        if self.hwmon_disc.therm_ch_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_CHANNEL_GET_INFO,
                ht::LEN_THERMAL_CHANNEL_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some(ch) = ht::parse_thermal_channel_info(rsp) {
                        self.hwmon_therm_ch = ch;
                        self.hwmon_disc.therm_ch_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.therm_ch_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.therm_ch_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.temp_max_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_EVENT_TEMP,
                ht::LEN_THERMAL_EVENT_TEMP,
                |buf| {
                    let _ = ht::encode_thermal_event_temp_req(buf, ht::THERMAL_EVENT_SLOWDOWN);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mc) = ht::decode_thermal_event_temp(rsp) {
                        self.hwmon_temp_max_mc = mc;
                        self.hwmon_disc.temp_max_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.temp_max_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.temp_max_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.temp_crit_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_EVENT_TEMP,
                ht::LEN_THERMAL_EVENT_TEMP,
                |buf| {
                    let _ = ht::encode_thermal_event_temp_req(buf, ht::THERMAL_EVENT_SHUTDOWN);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mc) = ht::decode_thermal_event_temp(rsp) {
                        self.hwmon_temp_crit_mc = mc;
                        self.hwmon_disc.temp_crit_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.temp_crit_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.temp_crit_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        // Ada GSP-RM answers `0x2080_8546` with NOT_SUPPORTED; libnvidia-ml then takes the GPU
        // max operating temp and the slowdown/shutdown T.Limit offsets from `0x2080_852a` +
        // `0x2080_852c`. Run once the `0x2080_8546` probes have settled and one is unsupported.
        if self.hwmon_disc.therm_pol_state == ht::PROBE_PENDING
            && self.hwmon_disc.temp_max_state != ht::PROBE_PENDING
            && self.hwmon_disc.temp_crit_state != ht::PROBE_PENDING
        {
            if self.hwmon_disc.temp_max_state == ht::PROBE_READY
                && self.hwmon_disc.temp_crit_state == ht::PROBE_READY
            {
                self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
            } else {
                let mut pol = None;
                let mut transient = false;
                match self.scratch_subdev_control_status(
                    ht::CMD_THERMAL_POLICY_GET_INFO,
                    ht::LEN_THERMAL_POLICY_GET_INFO,
                    |_| {},
                ) {
                    Ok(rsp) => pol = ht::parse_thermal_policy_info(rsp),
                    Err(SubdevCtrlErr::RmPermanent) => {
                        self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                        progress = true;
                    }
                    Err(SubdevCtrlErr::RmTransient) => transient = true,
                    Err(SubdevCtrlErr::Transport) => {
                        self.hwmon_disc.finish_probe(progress);
                        return false;
                    }
                }
                if let Some((mask, idx)) = pol {
                    match self.scratch_subdev_control_status(
                        ht::CMD_THERMAL_POLICY_GET_CONTROL,
                        ht::LEN_THERMAL_POLICY_GET_CONTROL,
                        |buf| {
                            let _ = ht::encode_thermal_policy_control_req(buf, mask);
                        },
                    ) {
                        Ok(rsp) => {
                            if let Some((slow, shut)) = ht::decode_thermal_policy_limits(rsp, idx) {
                                if self.hwmon_disc.temp_max_state != ht::PROBE_READY {
                                    self.hwmon_temp_max_mc = slow;
                                    self.hwmon_disc.temp_max_state = ht::PROBE_READY;
                                }
                                if self.hwmon_disc.temp_crit_state != ht::PROBE_READY {
                                    self.hwmon_temp_crit_mc = shut;
                                    self.hwmon_disc.temp_crit_state = ht::PROBE_READY;
                                }
                                self.hwmon_disc.therm_pol_state = ht::PROBE_READY;
                            } else {
                                self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                            }
                            progress = true;
                        }
                        Err(SubdevCtrlErr::RmPermanent) => {
                            self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                            progress = true;
                        }
                        Err(SubdevCtrlErr::RmTransient) => {}
                        Err(SubdevCtrlErr::Transport) => {
                            self.hwmon_disc.finish_probe(progress);
                            return false;
                        }
                    }
                } else if !transient && self.hwmon_disc.therm_pol_state == ht::PROBE_PENDING {
                    // Reply decoded but carried no usable GPU-max policy (not a transient error).
                    self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
            }
        }
        if self.hwmon_disc.pwr_mon_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_MONITOR_GET_INFO,
                ht::LEN_PMGR_PWR_MONITOR_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some(mask) = ht::parse_pwr_monitor_info(rsp) {
                        self.hwmon_pwr_mask = mask;
                        self.hwmon_disc.pwr_mon_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.pwr_mon_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.pwr_mon_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.pwr_pol_info_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_POLICY_GET_INFO,
                ht::LEN_PMGR_PWR_POLICY_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some(idx) = ht::parse_pwr_policy_info(rsp) {
                        self.hwmon_pwr_policy_hint = idx;
                        self.hwmon_disc.pwr_pol_info_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.pwr_pol_info_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.pwr_pol_info_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.pwr_pol_info_state != ht::PROBE_PENDING
            && self.hwmon_disc.pwr_pol_limit_state == ht::PROBE_PENDING
        {
            // Verify which semantic policy index (table hint, boot-discovered TGP, RTP=1, TGP=0, MXP=2)
            // answers `0x2080_a61f`.
            let candidates = [
                if self.hwmon_disc.pwr_pol_info_state == ht::PROBE_READY {
                    self.hwmon_pwr_policy_hint
                } else {
                    0xff
                },
                if self.pwr_tgp_valid {
                    self.pwr_tgp_policy_idx
                } else {
                    0xff
                },
                0x01,
                0x08,
                0x00,
                0x02,
                0x03,
            ];
            let mut chosen = None;
            let mut saw_transient = false;
            for cand in candidates {
                if cand >= 32 {
                    continue;
                }
                match self.scratch_subdev_control_status(
                    ht::CMD_PMGR_PWR_POLICY_LIMIT_GET,
                    ht::LEN_PMGR_PWR_POLICY_LIMIT_GET,
                    |buf| {
                        let _ = ht::encode_pwr_policy_limit_req(buf, cand);
                    },
                ) {
                    Ok(rsp) => {
                        if ht::decode_pwr_policy_limit(rsp).is_some() {
                            chosen = Some(cand);
                            break;
                        }
                    }
                    Err(SubdevCtrlErr::RmTransient) => {
                        saw_transient = true;
                    }
                    Err(SubdevCtrlErr::RmPermanent) => {}
                    Err(SubdevCtrlErr::Transport) => {
                        self.hwmon_disc.finish_probe(progress);
                        return false;
                    }
                }
            }
            if let Some(idx) = chosen {
                self.hwmon_pwr_policy_idx = idx;
                self.hwmon_disc.pwr_pol_limit_state = ht::PROBE_READY;
                progress = true;
            } else if !saw_transient {
                self.hwmon_disc.pwr_pol_limit_state = ht::PROBE_UNSUPPORTED;
                progress = true;
            }
        }
        if self.hwmon_disc.volt_rail_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_VOLT_RAILS_GET_INFO,
                ht::LEN_VOLT_RAILS_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some((mask, idx)) = ht::parse_volt_rails_info(rsp) {
                        self.hwmon_volt_rail_mask = mask;
                        self.hwmon_volt_rail_idx = idx;
                        self.hwmon_disc.volt_rail_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.volt_rail_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.volt_rail_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        self.hwmon_disc.finish_probe(progress);
        true
    }

    /// Records the primary GPU thermal channel index discovered from `0x2080_853a`.
    pub(crate) fn record_hwmon_therm_ch(&mut self, ch: u8) {
        if ch < 32 {
            self.hwmon_therm_ch = ch;
            self.hwmon_disc.therm_ch_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_READY;
        }
    }

    /// Returns the discovered primary GPU thermal channel index, if known.
    pub(crate) fn primary_hwmon_therm_ch(&self) -> Option<u8> {
        (self.hwmon_disc.therm_ch_state == nv_rs_core::gpu::hwmon_telemetry::PROBE_READY)
            .then_some(self.hwmon_therm_ch)
    }

    /// Records the primary GPU voltage rail mask and logic rail index discovered from `0x2080_b201`.
    pub(crate) fn record_hwmon_volt_rail(&mut self, mask: u32, idx: u8) {
        if mask != 0 && idx < 32 {
            self.hwmon_volt_rail_mask = mask;
            self.hwmon_volt_rail_idx = idx;
            self.hwmon_disc.volt_rail_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_READY;
        }
    }

    /// Returns the discovered primary GPU logic voltage rail index, if known.
    pub(crate) fn primary_hwmon_volt_rail(&self) -> Option<u8> {
        (self.hwmon_disc.volt_rail_state == nv_rs_core::gpu::hwmon_telemetry::PROBE_READY)
            .then_some(self.hwmon_volt_rail_idx)
    }

    /// Queries live temperature, power, power cap, clocks, utilization, and P-state from GSP-RM.
    /// Stops the batch immediately if any RPC hits a GSP transport timeout so already-decoded
    /// fields are still published without serializing further 10-second timeouts under the RM lock.
    #[inline(never)]
    pub(crate) fn poll_hwmon(&mut self) -> nv_rs_core::gpu::hwmon_telemetry::HwmonSample {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        // as at bring-up: the PMGR/CLK/PERF/thermal controls are not sent to a GMCAPI-release GSP-RM (their layouts
        // there are not verified); the sample stays empty, so no hwmon value is valid
        if self.gmc() {
            return ht::HwmonSample::default();
        }
        let transport_ok = if self.hwmon_disc.should_probe() {
            self.probe_hwmon_static()
        } else {
            true
        };
        let mut s = ht::HwmonSample::default();
        if self.hwmon_disc.temp_max_state == ht::PROBE_READY && self.hwmon_temp_max_mc > 0 {
            s.temp_max_mc = self.hwmon_temp_max_mc;
            s.valid_mask |= ht::VALID_TEMP_MAX;
        }
        if self.hwmon_disc.temp_crit_state == ht::PROBE_READY && self.hwmon_temp_crit_mc > 0 {
            s.temp_crit_mc = self.hwmon_temp_crit_mc;
            s.valid_mask |= ht::VALID_TEMP_CRIT;
        }
        if !transport_ok {
            return s;
        }
        if self.hwmon_disc.therm_ch_state == ht::PROBE_READY {
            let ch = self.hwmon_therm_ch;
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_CHANNEL_GET_STATUS,
                ht::LEN_THERMAL_CHANNEL_GET_STATUS,
                |buf| {
                    let _ = ht::encode_thermal_channel_status_req(buf, ch);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mc) = ht::decode_thermal_channel_status(rsp, Some(ch)) {
                        s.temp_mc = mc;
                        s.valid_mask |= ht::VALID_TEMP;
                    }
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        if self.hwmon_disc.pwr_mon_state == ht::PROBE_READY && self.hwmon_pwr_mask != 0 {
            let mask = self.hwmon_pwr_mask;
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_MONITOR_GET_STATUS,
                ht::LEN_PMGR_PWR_MONITOR_GET_STATUS,
                |buf| {
                    let _ = ht::encode_pwr_monitor_status_req(buf, mask);
                },
            ) {
                Ok(rsp) => {
                    if let Some(uw) = ht::decode_pwr_monitor_status(rsp) {
                        s.power_uw = uw;
                        s.valid_mask |= ht::VALID_POWER;
                    }
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        if self.hwmon_disc.pwr_pol_limit_state == ht::PROBE_READY {
            let idx = self.hwmon_pwr_policy_idx;
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_POLICY_LIMIT_GET,
                ht::LEN_PMGR_PWR_POLICY_LIMIT_GET,
                |buf| {
                    let _ = ht::encode_pwr_policy_limit_req(buf, idx);
                },
            ) {
                Ok(rsp) => {
                    if let Some(uw) = ht::decode_pwr_policy_limit(rsp) {
                        s.power_cap_uw = uw;
                        s.valid_mask |= ht::VALID_POWER_CAP;
                    }
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        match self.scratch_subdev_control_status(
            ht::CMD_CLK_GET_INFO_V2,
            ht::LEN_CLK_GET_INFO_V2,
            |buf| {
                let _ = ht::encode_clk_get_info_v2_req(buf);
            },
        ) {
            Ok(rsp) => {
                let (gpc, mem) = ht::decode_clk_get_info_v2(rsp);
                if let Some(m) = gpc {
                    s.gpc_mhz = m;
                    s.valid_mask |= ht::VALID_GPC_CLK;
                }
                if let Some(m) = mem {
                    s.mem_mhz = m;
                    s.valid_mask |= ht::VALID_MEM_CLK;
                }
            }
            Err(SubdevCtrlErr::Transport) => return s,
            Err(_) => {}
        }
        match self.scratch_subdev_control_status(
            ht::CMD_PERF_GET_UTILIZATION_V2,
            ht::LEN_PERF_GET_UTILIZATION_V2,
            |buf| {
                let _ = ht::encode_perf_util_v2_req(buf);
            },
        ) {
            Ok(rsp) => {
                let (gpu, mem) = ht::decode_perf_util_v2(rsp);
                if let Some(p) = gpu {
                    s.gpu_util_pct = p;
                    s.valid_mask |= ht::VALID_GPU_UTIL;
                }
                if let Some(p) = mem {
                    s.mem_util_pct = p;
                    s.valid_mask |= ht::VALID_MEM_UTIL;
                }
            }
            Err(SubdevCtrlErr::Transport) => return s,
            Err(_) => {}
        }
        match self.scratch_subdev_control_status(
            ht::CMD_PERF_GET_CURRENT_PSTATE,
            ht::LEN_PERF_GET_CURRENT_PSTATE,
            |_| {},
        ) {
            Ok(rsp) => {
                if let Some(ps) = ht::decode_current_pstate(rsp) {
                    s.pstate = ps;
                    s.valid_mask |= ht::VALID_PSTATE;
                }
            }
            Err(SubdevCtrlErr::Transport) => return s,
            Err(_) => {}
        }
        if self.hwmon_disc.volt_rail_state == ht::PROBE_READY && self.hwmon_volt_rail_mask != 0 {
            let mask = self.hwmon_volt_rail_mask;
            let idx = self.hwmon_volt_rail_idx;
            match self.scratch_subdev_control_status(
                ht::CMD_VOLT_RAILS_GET_STATUS,
                ht::LEN_VOLT_RAILS_GET_STATUS,
                |buf| {
                    let _ = ht::encode_volt_rails_status_req(buf, mask);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mv) = ht::decode_volt_rails_status_mv(rsp, Some(idx)) {
                        s.volt_mv = mv;
                        s.valid_mask |= ht::VALID_VOLT;
                    }
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        s
    }

    // ---- facts from GSP-RM at boot ----
    #[inline(never)]
    fn static_info(&mut self) -> Result<fw::StaticInfo, i32> {
        if self.gmc() {
            // 615: decoded from the GSP_INIT answer at boot (GET_GSP_STATIC_INFO is gone)
            let s = unsafe { (*self.gsp).static_gmc };
            ga10x_gsp::note(
                self.pci,
                b"static info: FB length, heap base, limit, BAR1 root\0",
                s.fb_length,
                s.heap_base,
                s.heap_limit,
                s.bar1_pde,
            );
            ga10x_gsp::note(
                self.pci,
                b"static info: internal client, device, subdevice, engineCaps[0]\0",
                u64::from(s.client),
                u64::from(s.device),
                u64::from(s.subdevice),
                u64::from(s.engine_caps[0]),
            );
            return Ok(s);
        }
        let b = self.scratch(fw::static_info::BYTES)?;
        let _ = b;
        let (res, n) = self.rpc_scratch(function::GET_GSP_STATIC_INFO, fw::static_info::BYTES)?;
        if res != 0 || n < fw::static_info::BYTES {
            ga10x_gsp::error(
                self.pci,
                b"GET_GSP_STATIC_INFO (result, length)\0",
                u64::from(res),
                n as u64,
                0,
                0,
            );
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let s = fw::parse_static_info(&b[..fw::static_info::BYTES]).map_err(|_| EIO)?;
        ga10x_gsp::note(
            self.pci,
            b"static info: FB length, heap base, limit, BAR1 root\0",
            s.fb_length,
            s.heap_base,
            s.heap_limit,
            s.bar1_pde,
        );
        ga10x_gsp::note(
            self.pci,
            b"static info: internal client, device, subdevice, engineCaps[0]\0",
            u64::from(s.client),
            u64::from(s.device),
            u64::from(s.subdevice),
            u64::from(s.engine_caps[0]),
        );
        Ok(s)
    }

    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (0x20800a32): `engineContextBuffersInfo[8][0x1a]`
    /// of { size, alignment }; GR0's kept. Also queries `0x20800a2a` (`max_subctx` at `+0x164`) and
    /// `0x20800a48` (`bPerSubctxHeaderSupported`) as in `kgraphicsLoadStaticInfo_KERNEL`.
    ///
    /// Runs before `Ga10xMem::init` over GSP-RM's sysmem message queue using `info.client` /
    /// `info.subdevice` so the internal VRAM pool can be sized from exact GR0 buffer footprints.
    #[inline(never)]
    fn query_gr_buffer_info(&mut self, info: &fw::StaticInfo) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_gmc::rm_layout;
        // NV2080_CTRL_INTERNAL_STATIC_KGR_GET_INFO_PARAMS: 0xe80 bytes on 580, 4032 on 615 (infoList 58 -> 63)
        let info_len = if self.gmc() {
            rm_layout::kgr_get_info_bytes()
        } else {
            0xe80
        };
        let mut p = crate::ga10x_mem::params(info_len)?;
        let (c, s) = (info.client, info.subdevice);
        // Require copied-back output (`(0, true)`) before sizing the internal VRAM pool from
        // `0x2080_0a32`: a header-only status-0 reply (`(0, false)`) leaves the buffer zeroed
        // and would otherwise plan a pool with zero GR0 global footprint.
        match self.rm_control_with_copyback(c, s, 0x2080_0a32, &mut p.get()[..0x680])? {
            (0, true) => {
                let b = p.get();
                for i in 0..GR_ENGINE_IDS {
                    self.gr_size[i] = fw::rd32(b, 8 * i).unwrap_or(0);
                    self.gr_align[i] = fw::rd32(b, 8 * i + 4).unwrap_or(0);
                }
            }
            (st, copied_back) => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status, copied_back)\0",
                    u64::from(0x2080_0a32u32),
                    u64::from(st),
                    u64::from(copied_back),
                    0,
                );
                return Err(EREMOTEIO);
            }
        }
        // Optional capability queries: read only when GSP-RM copies back a reply payload
        // (`(0, true)`); on non-zero status or header-only `(0, false)`, keep the safe
        // defaults (`gr_max_subctx = 0`, `gr_per_subctx_header = false`).
        self.gr_max_subctx = 0;
        {
            let b = &mut p.get()[..info_len];
            fw::zero(b);
            if matches!(
                self.rm_control_with_copyback(c, s, 0x2080_0a2a, b)?,
                (0, true)
            ) {
                self.gr_max_subctx = fw::rd32(b, 0x164).unwrap_or(0);
            }
        }
        self.gr_per_subctx_header = false;
        {
            let b = &mut p.get()[..8];
            fw::zero(b);
            if matches!(
                self.rm_control_with_copyback(c, s, 0x2080_0a48, b)?,
                (0, true)
            ) {
                self.gr_per_subctx_header = fw::rd8(b, 0).unwrap_or(0) != 0;
            }
        }
        let ctx = self.ctx_sizes();
        ga10x_gsp::note(
            self.pci,
            b"GR0 context buffers: main, PM, patch, FECS event\0",
            ctx[0],
            ctx[1],
            ctx[2],
            u64::from(self.gr_size[0x17]),
        );
        Ok(())
    }

    /// Allocates the 6 VRAM-resident GR0 global buffers in descending `(alignment, size)` order so
    /// large-alignment buffers (such as GB205's 50 MiB Attribute CB) land at `int_floor + 0` with
    /// zero alignment waste, plus the sysmem FECS event buffer (`kgraphicsAllocGrGlobalCtxBuffers`).
    #[inline(never)]
    fn alloc_gr_global_buffers(&mut self) -> Result<(), i32> {
        for (id, sz, align) in fw::gr_global_alloc_order(&self.gr_size, &self.gr_align) {
            self.gr_global_size[id] = sz;
            if sz != 0 {
                self.gr_global_pa[id] = self.mem.alloc(sz, align).ok_or(ENOMEM)?;
            }
        }
        let fecs = fw::align_up(u64::from(self.gr_size[0x17]), 0x1000);
        self.gr_global_size[9] = fecs;
        ga10x_gsp::note(
            self.pci,
            b"GR0 global buffers: bundle CB, pagepool, attribute CB, RTV CB\0",
            self.gr_global_size[3],
            self.gr_global_size[4],
            self.gr_global_size[5],
            self.gr_global_size[6],
        );
        if fecs != 0 {
            self.gr_global_pa[9] = self.sys.alloc(fecs)?;
        }
        Ok(())
    }

    /// `_nv042134rm` (580.178.04, once at state init of a GSP client) [A]: GSP-RM's own GET_CLASSLIST_V2 (0x800292,
    /// 804 B) on the internal client and device; whether it lists the PMU's class decides `_nv013518rm`'s re-add.
    /// A failed or short answer re-adds nothing (stock logs and returns the status); a timeout with the transport still
    /// running keeps GSP-RM's list (the late reply is dropped as stale).
    #[inline(never)]
    fn gsp_lists_pmu_class(&mut self) -> Result<Option<bool>, i32> {
        use nv_rs_core::gpu::class_list_gmc::{CLASSLIST_MAX, boot_class_list_probe};
        let (c, d) = (self.mem.info.client, self.mem.info.device);
        // (found, status, errno, published); a stopped transport is decided after the borrow of the reply ends
        let (found, st, e, published) =
            match self.rm_control_in_scratch(c, d, 0x0080_0292, 4 + 4 * CLASSLIST_MAX, |_| Ok(())) {
                Ok((0, None)) => (None, 0x40, 0, false), // NV_ERR_INVALID_STATE: no full copy-back
                Ok((st, b)) => (boot_class_list_probe(st, b, true).unwrap_or(None), st, 0, false),
                Err((e, published)) => (None, 0, e, published),
            };
        let decision = boot_class_list_probe(0, None, self.transport_running()).map(|_| found);
        // a timeout with the transport still running keeps GSP-RM's list: the request is recorded as stale
        // (`Ga10xGsp::wait`), so its late reply is dropped by sequence; only a stopped transport fails bring-up
        ga10x_gsp::note(
            self.pci,
            b"class list: GSP-RM lists the PMU class (0 no, 1 yes, 2 unknown: GSP-RM's list is used, 3 transport stopped: bring-up fails), status, errno, published\0",
            decision.map_or(3, |f| f.map_or(2, u64::from)),
            u64::from(st),
            e as u64,
            u64::from(published),
        );
        decision.map_err(|_| if e != 0 { e } else { ENODEV })
    }

    /// Decides once per bring-up whether NV0080 GET_CLASSLIST(_V2) uses the 580.178.04 CPU-RM list: only where its
    /// evidence holds ([O] AD106M GeForce with display; `!gmc()` is the 580 path, any profile sets it). Headless,
    /// non-GeForce (L4/L40/L40S: `_nv030928rm` GRID-displayless predicate) and other AD10x chips keep GSP-RM's
    /// answer, as does a board whose boot query of GSP-RM's own list failed (PMU class unknown).
    #[inline(never)]
    fn class_list_580_boot(&mut self, pci: &PciInfo) -> Result<(), i32> {
        self.class_list_580 = false;
        self.gsp_lists_pmu_class = false;
        self.mem.sec2_class = false;
        let id = self.boot_id();
        if self.gmc() || id.architecture != 0x190 || id.implementation != 6 || self.display_fused_off() {
            return Ok(());
        }
        let Some(product) =
            nv_rs_core::hardware::product(pci.device, pci.subsystem_vendor, pci.subsystem_device)
        else {
            ga10x_gsp::note(
                self.pci,
                b"class list: unknown product, GSP-RM's list is used (device, subvendor, subdevice)\0",
                u64::from(pci.device),
                u64::from(pci.subsystem_vendor),
                u64::from(pci.subsystem_device),
                0,
            );
            return Ok(());
        };
        if !product.name.starts_with("NVIDIA GeForce") {
            return Ok(());
        }
        // SEC2 is an exposed engine where the static 580 class database has a SEC2 class (AD106, GeForce, not the
        // 615/GMC path: no evidence there). The query below decides only the PMU class, so its failure does not hide SEC2.
        self.mem.sec2_class =
            nv_rs_core::gpu::class_list_gmc::ad10x_580_has_sec2(id.implementation);
        // a stopped transport fails bring-up (boot_rm's error path tears GSP-RM down); other failures keep GSP-RM's list
        if let Some(found) = self.gsp_lists_pmu_class()? {
            self.gsp_lists_pmu_class = found;
            self.class_list_580 = true;
        }
        Ok(())
    }

    /// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (0x20801112): baseIndex, numEntries, bMore, then 32 entries of
    /// { engineData[16|17|18] (RM_ENGINE_TYPE 2, RUNLIST 3), pbdmaIds[2], pbdmaFaultIds[2], numPbdmas, engineName[16] }.
    #[inline(never)]
    fn device_info(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_gmc::rm_layout;
        // NV2080_CTRL_FIFO_DEVICE_ENTRY: 100 bytes on 580, 104 on 615, 108 on 620.85/621.73.
        let (len, stride, entries_off, eng_off, rl_off) = if self.gmc() {
            (
                rm_layout::device_info_table_bytes(),
                rm_layout::device_info_entry_bytes(),
                rm_layout::device_info_entries(),
                rm_layout::engine_info_type_rm_engine_type() * 4,
                rm_layout::engine_info_type_runlist() * 4,
            )
        } else {
            (0xc + 32 * 100, 100, 0xc, 8, 12)
        };
        let mut p = crate::ga10x_mem::params(len)?;
        self.num_engines = 0;
        let mut count = 0usize;
        let mut base = 0u32;
        let diagnostic = unsafe { (*self.gsp).provenance_enabled() };
        for page_index in 0..4 {
            let b = p.get();
            fw::zero(b);
            fw::wr32(b, 0, base).map_err(|_| EINVAL)?;
            self.internal_control(0x2080_1112, &mut b[..len])?;
            let page = nv_rs_core::gpu::gsp_device_info::apply_runlist_page(
                b, nv_rs_core::gpu::gsp_device_info::PageLayout {
                    stride, entries_offset: entries_off, engine_offset: eng_off, runlist_offset: rl_off,
                }, &mut self.runlist, &mut self.runlist_valid, &mut self.engines, &mut count,
            );
            if diagnostic {
                if page.reported != page.consumed || page.missing_header_fields != 0
                    || page.incomplete_entries != 0 || page.wide_ids != 0
                {
                    ga10x_gsp::note(self.pci,
                        b"runlist decode (base, reported, incomplete entries, wide ids)\0",
                        u64::from(base), u64::from(page.reported),
                        u64::from(page.incomplete_entries), u64::from(page.wide_ids));
                }
                if page.outside_model != 0 || page.overwritten != 0 || page.missing_header_fields != 0 {
                    ga10x_gsp::note(self.pci,
                        b"runlist projection (base, outside model, overwritten, missing header fields)\0",
                        u64::from(base), u64::from(page.outside_model),
                        u64::from(page.overwritten), u64::from(page.missing_header_fields));
                }
            }
            if diagnostic && page.more && (page.consumed == 0 || page_index == 3) {
                ga10x_gsp::note(self.pci,
                    b"runlist pagination (base, consumed, page, limit reached)\0",
                    u64::from(base), u64::from(page.consumed), page_index as u64,
                    u64::from(page_index == 3));
            }
            if !page.more {
                break;
            }
            base += page.consumed;
        }
        self.num_engines = count;
        ga10x_gsp::note(
            self.pci,
            b"runlists: GR0, CE2, NVDEC0, NVENC0\0",
            u64::from(self.runlist[1]),
            u64::from(self.runlist[0xb]),
            if self.runlist_valid[0x1d] {
                u64::from(self.runlist[0x1d])
            } else {
                u64::MAX
            },
            if self.runlist_valid[0x25] {
                u64::from(self.runlist[0x25])
            } else {
                u64::MAX
            },
        );
        Ok(())
    }
    /// Turing, GA100, Ada and GB20x: `NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB` (0x20802a06, `stubbedCeMask` u32) on GSP-RM's
    /// internal subdevice, as NVIDIA's kernel side does when it loads its copy engines (`kceStateLoad_GP100` ->
    /// `kceTopLevelPceLceMappingsUpdate_IMPL` -> `kceUpdateClassDB_KERNEL`, `kernel_ce.c:618`): the copy engines
    /// without a physical engine are not exposed. A refusal leaves every copy engine of `engineCaps` exposed.
    #[inline(never)]
    fn ce_class_db(&mut self) {
        let mut p = [0u8; 4];
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let r = self.rm_control(c, s, 0x2080_2a06, &mut p);
        if r == Ok(0) {
            self.mem.ce_stubbed = u32::from_le_bytes(p);
        }
        ga10x_gsp::note(
            self.pci,
            b"CE class DB (stubbed CE mask, status, error), engineCaps[0]\0",
            u64::from(self.mem.ce_stubbed),
            u64::from(r.unwrap_or(u32::MAX)),
            r.err().unwrap_or(0) as u64,
            u64::from(self.mem.info.engine_caps[0]),
        );
    }
    /// GA100: the PCE-LCE map NVIDIA's kernel side sends GSP-RM at load (`kceTopLevelPceLceMappingsUpdate_IMPL`,
    /// kernel_ce.c:708; [`fw::ga100_pce_lce_map`]), so GSP-RM exposes the copy engines stock exposes (LCE 0-4,
    /// 3 async) and not its boot map (7 async LCEs of one PCE each).
    /// The class DB sync after it gives the stubbed mask. A failure keeps the boot map.
    #[inline(never)]
    fn ce_pce_lce_update(&mut self) {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let Ok(mut pb) = crate::ga10x_mem::params(fw::CE_HUB_PCE_V2_BYTES + fw::CE_PCE_LCE_V2_BYTES) else {
            return;
        };
        let mut n = [0u8; 4];
        let hubs = match self.rm_control_with_copyback(c, s, fw::HSHUB_GET_NUM_UNITS, &mut n) {
            Ok((0, true)) => u32::from_le_bytes(n),
            _ => 0,
        };
        // stock takes the root port speed (in a VM the hypervisor's word at config 0xe8, 0 = Gen4); the GPU's own
        // link speed (NV_XVE_LINK_CONTROL_STATUS 19:16 in the BAR0 config mirror, ga100 dev_nv_xve.h) is its
        // fallback, used here
        let gen4 = (self.mem.regs.rd(0x8_8088) >> 16) & 0xf >= 4;
        let b = pb.get();
        let (hub, upd) = b.split_at_mut(fw::CE_HUB_PCE_V2_BYTES);
        let r = match self.rm_control_with_copyback(c, s, fw::CE_GET_HUB_PCE_MASK_V2, hub) {
            Ok((0, true)) => match fw::ga100_pce_lce_map(hub, hubs, gen4, upd) {
                Ok(_) => self.rm_control(c, s, fw::CE_UPDATE_PCE_LCE_V2, upd),
                Err(_) => Err(EINVAL),
            },
            Ok((0, false)) => Err(EINVAL),
            Ok((status, _)) => Ok(status),
            Err(e) => Err(e),
        };
        let w = |o: &[u8], off: usize| u64::from(fw::rd32(o, off).unwrap_or(0));
        // the map as nibbles: PCE 0..15; then PCE 16, 17, each GRCE as SHARED << 4 | SHARED_LCE (8 bits each),
        // numHshubs at 48 and Gen4 at 63
        let grce = |v: u64| (v & 0xf) | (v >> 30 & 1) << 4;
        let mut lo = 0u64;
        for i in 0..16 {
            lo |= (w(upd, 4 * i) & 0xf) << (4 * i);
        }
        let hi = w(upd, 0x40) & 0xf
            | (w(upd, 0x44) & 0xf) << 4
            | grce(w(upd, 0x80)) << 8
            | grce(w(upd, 0x84)) << 16;
        ga10x_gsp::note(
            self.pci,
            b"CE PCE-LCE map sent (status|error, fbhub|hub0, PCE 0-15, PCE 16 17 GRCE)\0",
            u64::from(r.unwrap_or(u32::MAX)) | (r.err().unwrap_or(0) as u32 as u64) << 32,
            w(hub, 0x80) | w(hub, 0) << 32,
            lo,
            hi | u64::from(hubs & 0xff) << 48 | u64::from(gen4) << 63,
        );
    }
    #[inline(never)]
    fn boot_rm(&mut self) -> Result<(), BootRmError> {
        self.boot_rm_setup()
            .map_err(|e| BootRmError::from_setup(unsafe { &*self.gsp }, e))
    }

    #[inline(never)]
    fn boot_rm_setup(&mut self) -> Result<(), i32> {
        let info = self.static_info()?;
        let mut pci = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut pci) } != 0 {
            return Err(ENODEV);
        }
        // GSP boot succeeded and the existing owner has obtained these facts.
        unsafe { (*self.gsp).observe_startup(&pci, &info) };
        let ga100 = self.boot_id().profile().is_some_and(|p| {
            p.family == nv_rs_core::gpu::chip_arch::ArchFamily::Ampere && p.boot42_impl == 0
        });
        self.query_gr_buffer_info(&info)?;
        let arch = self.boot_id().arch_family();
        let v3 = arch.map(|f| f.mmu_format()) == Some(nv_rs_core::gpu::chip_arch::MmuFormat::Ver3);
        let (gr_global_bytes, gr_global_max_align) =
            fw::gr_global_vram_footprint(&self.gr_size, &self.gr_align);
        let ctx = self.ctx_sizes();
        let gr_ctx_bytes = fw::align_up(ctx[0], 0x1000)
            + fw::align_up(ctx[1], 0x1000)
            + fw::align_up(ctx[2], 0x1000);
        let pool = crate::ga10x_mem::PoolFootprint {
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes,
            has_display: !self.display_fused_off(),
        };
        self.mem
            .init(self.pci, info, pci.bar[1], pci.bar_len[1], v3, &pool)?;
        self.mem.flush_mode = fw::SysmembarFlush::for_boot(self.boot_id());
        if self.mem.info.pma != Default::default() {
            self.mem.access_map = self.user_register_access_map()?;
        }
        // GA100 too: after the PCE-LCE update GSP-RM's stubbed mask decides its copy engines, as on stock
        self.mem.ce_class_db = ga100
            || matches!(
            arch,
            Some(
                nv_rs_core::gpu::chip_arch::ArchFamily::Turing
                    | nv_rs_core::gpu::chip_arch::ArchFamily::Ada
                    | nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2
            )
        );
        ga10x_gsp::note(
            self.pci,
            b"heap split: user video memory from, to, kernel-side from, to\0",
            self.mem.client_base,
            self.mem.client_last,
            self.mem.int_floor,
            self.mem.int_top,
        );
        if self.mem.pma_total() != 0 {
            ga10x_gsp::note(
                self.pci,
                b"heap split: stock CPU-RM heap size (GMCAPI release)\0",
                self.mem.pma_total(),
                0,
                0,
                0,
            );
        }
        self.mem.bar1_identity(self.boot_id())?;
        self.sys.open(self.pci)?;
        self.alloc_gr_global_buffers()?;
        self.device_info()?;
        self.class_list_580_boot(&pci)?;
        // Allocate 64 KiB Display Instance Memory in VRAM (`instmemGetSize_v03_00`) and register
        // with GSP-RM via `NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM` (`0x2080_0a49`, 24 B).
        if !self.display_fused_off()
            && let Some(pa) = self.mem.alloc(0x1_0000, 0x1_0000)
        {
            let _ = self.mem.fill(pa, 0, 0x1_0000);
            if self.fb_flush().is_err() {
                self.mem.free(pa, 0x1_0000);
            } else {
                let mut p = [0u8; 24];
                let _ = fw::wr64(&mut p, 0x00, pa);
                let _ = fw::wr64(&mut p, 0x08, 0x1_0000);
                let _ = fw::wr32(&mut p, 0x10, 2); // ADDR_FBMEM
                let _ = fw::wr32(&mut p, 0x14, 1); // NV_MEMORY_UNCACHED
                let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
                let rc = self.rm_control_staged(c, s, 0x2080_0a49, &mut p);
                let note_rc = match rc {
                    Ok(0) => 0u64,
                    Ok(st) => u64::from(st),
                    Err((e, _)) => e as u64,
                };
                ga10x_gsp::note(
                    self.pci,
                    b"display instmem: pa, size, rc\0",
                    pa,
                    0x1_0000,
                    note_rc,
                    0,
                );
                match rc {
                    Ok(0) => {
                        self.disp_instmem_pa = pa;
                    }
                    Ok(_) | Err((_, false)) => {
                        // Confirmed rejection by GSP-RM or transport error before publication.
                        self.mem.free(pa, 0x1_0000);
                    }
                    Err((_, true)) => {
                        // Published to GSP-RM with unconfirmed outcome: keep backing allocated
                        // (without exposing `disp_instmem_pa`) until teardown when firmware can no
                        // longer access the region.
                    }
                }
            }
        }
        if self.gmc() {
            // the PMGR/CLK/PERF telemetry controls are not in the open 615 headers: their 615 layouts are not
            // verified, so they are not sent to GSP-RM 615
            ga10x_gsp::note(
                self.pci,
                b"gmc: telemetry (PMGR/CLK/PERF/thermal controls) off: their GMCAPI-release layouts are not verified\0",
                0,
                0,
                0,
                0,
            );
        } else {
            self.init_telemetry();
        }
        if ga100 {
            self.ce_pce_lce_update();
        }
        if self.mem.ce_class_db {
            self.ce_class_db();
            // Only copy-engine flags affect copy-engine admission.
            self.mem.ce_stubbed = nv_rs_core::gpu::gsp_split_turing::stubbed_without_runlist_flags(
                self.mem.ce_stubbed,
                &self.mem.info.engine_caps,
                &self.runlist_valid,
            );
            ga10x_gsp::note(
                self.pci,
                b"runlists COPY0, COPY1, COPY4; copy engines not exposed (mask)\0",
                u64::from(self.runlist[9]),
                u64::from(self.runlist[0xa]),
                u64::from(self.runlist[0xd]),
                u64::from(self.mem.ce_stubbed),
            );
        }
        // events are an optimization (libcuda falls back to its own timeouts): a failure only turns them off
        if let Err(e) = crate::ga10x_events::setup(self) {
            ga10x_gsp::error(self.pci, b"events off (error)\0", e as u64, 0, 0, 0);
        }
        // the best-effort steps above swallow RPC errors; a transport any of them stopped must not be published
        nv_rs_core::gpu::class_list_gmc::boot_transport_check(self.transport_running()).map_err(|_| {
            ga10x_gsp::error(
                self.pci,
                b"GSP-RM transport stopped during bring-up: GPU not published\0",
                0,
                0,
                0,
                0,
            );
            ENODEV
        })
    }

    /// Best-effort discovery of PMGR channel mask, TGP policy index, and thermal slowdown/shutdown
    /// limits on GSP-RM's internal subdevice so hwmon has accurate hardware limits right at boot.
    #[inline(never)]
    fn init_telemetry(&mut self) {
        use nv_rs_core::rmapi::nvml_ctrl;
        let Ok(mut p) = crate::ga10x_mem::params(16916) else {
            return;
        };
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);

        // Probe 0x2080_a61f (NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET, 8 bytes)
        // using semantic policy indices (0x08 = TGP limit on Ampere+, 0x01/0x00/0x03 = TGP/RTP fallback).
        for idx in [0x08u8, 0x01u8, 0x00u8, 0x03u8] {
            let b = &mut p.get()[..8];
            fw::zero(b);
            b[0] = idx;
            match self.rm_control(c, s, 0x2080_a61f, b) {
                Ok(0) if nvml_ctrl::parse_pmgr_pwr_limit_mw(b).is_some() => {
                    self.pwr_tgp_policy_idx = idx;
                    self.pwr_tgp_valid = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // 0x2080_a612 NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO (11680 bytes): channelMask at +0x008.
        {
            let b = &mut p.get()[..11680];
            fw::zero(b);
            match self.rm_control(c, s, 0x2080_a612, b) {
                Ok(0) => self.pwr_channel_mask = fw::rd32(b, 0x008).unwrap_or(0),
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // 0x2080_8546 thermal slowdown (0x0d) and shutdown (0x16) limits (24 bytes).
        for ev in [0x0du8, 0x16u8] {
            let b = &mut p.get()[..24];
            fw::zero(b);
            b[0] = ev;
            match self.rm_control(c, s, 0x2080_8546, b) {
                Ok(0) => {
                    if let Some((id, temp_c)) = nvml_ctrl::parse_thermal_event_temp_c(b) {
                        if id == 0x0d {
                            self.hwmon_temp_max_c = temp_c;
                        } else if id == 0x16 {
                            self.hwmon_temp_crit_c = temp_c;
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // Prime GSP-RM's PMGR power monitor once at boot so the first NVML query
        // does not see GSP-RM's pre-accumulation startup sample (~590 W on AD106M).
        if self.pwr_channel_mask != 0 {
            let b = &mut p.get()[..16916];
            fw::zero(b);
            let _ = fw::wr32(b, 0x004, self.pwr_channel_mask);
            let _ = self.rm_control(c, s, 0x2080_a613, b);
        }
    }

    /// Queries live temperature, power draw, power cap, clocks, and utilization from GSP-RM's
    /// internal subdevice and publishes them to `GpuFacts` and `/sys/class/hwmon`.
    /// Stops the batch immediately on a GSP transport error while still publishing collected
    /// readings; explicit RM control-status errors continue to remaining sensors.
    /// Caller must hold the RM API node's lock.
    #[inline(never)]
    fn poll_telemetry_locked(&mut self, include_thermal_limits: bool) {
        if self.gmc() {
            return; // see boot_rm: no unverified 615 layouts
        }
        use nv_rs_core::rmapi::nvml_ctrl;
        let Ok(mut p) = crate::ga10x_mem::params(16916) else {
            return;
        };
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);

        let mut temp_c = None;
        let mut gpc_khz = None;
        let mut mclk_khz = None;
        let mut gpu_util = None;
        let mut mem_util = None;
        let mut power_mw = None;
        let mut power_cap_mw = 0u32;
        let mut transport_ok = true;

        // 0x2080_0513 NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2 (1432 bytes): opcode 0x1500 arg 0.
        if transport_ok {
            let b = &mut p.get()[..1432];
            fw::zero(b);
            let _ = fw::wr32(b, 0, 1);
            let _ = fw::wr32(b, 8, 0x2c);
            let _ = fw::wr32(b, 20, 1);
            let _ = fw::wr32(b, 24 + 8, 0x1500);
            match self.rm_control(c, s, 0x2080_0513, b) {
                Ok(0) => temp_c = nvml_ctrl::parse_thermal_system_execute_v2_temp_c(b),
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_9004 NV2080_CTRL_CMD_CLK_GET_INFO_V2 (1544 bytes): GPCCLK (0x1) + MCLK (0x10).
        if transport_ok {
            let b = &mut p.get()[..1544];
            fw::zero(b);
            let _ = fw::wr32(b, 4, 2);
            let _ = fw::wr32(b, 8 + 4, 0x0000_0001);
            let _ = fw::wr32(b, 8 + 48 + 4, 0x0000_0010);
            match self.rm_control(c, s, 0x2080_9004, b) {
                Ok(0) => {
                    let (gpc, mclk) = nvml_ctrl::parse_clk_info_v2_khz(b);
                    gpc_khz = gpc;
                    mclk_khz = mclk;
                }
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a097 NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2 (1168 bytes): GR (0x1) + FB (0x10).
        if transport_ok {
            let b = &mut p.get()[..1168];
            fw::zero(b);
            let _ = fw::wr32(b, 0, 2);
            let _ = fw::wr32(b, 4, 0x1);
            let _ = fw::wr32(b, 20, 0x10);
            match self.rm_control(c, s, 0x2080_a097, b) {
                Ok(0) => {
                    let (gu, mu) = nvml_ctrl::parse_perf_util_v2_pct(b);
                    gpu_util = gu;
                    mem_util = mu;
                }
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a613 NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS (16916 bytes): totalGpuPowermW.
        if transport_ok {
            let b = &mut p.get()[..16916];
            fw::zero(b);
            let _ = fw::wr32(b, 0x004, self.pwr_channel_mask);
            match self.rm_control(c, s, 0x2080_a613, b) {
                Ok(0) => power_mw = nvml_ctrl::parse_pmgr_pwr_monitor_mw(b),
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a61f NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET (8 bytes).
        if transport_ok && self.pwr_tgp_valid {
            let b = &mut p.get()[..8];
            fw::zero(b);
            b[0] = self.pwr_tgp_policy_idx;
            match self.rm_control(c, s, 0x2080_a61f, b) {
                Ok(0) => power_cap_mw = nvml_ctrl::parse_pmgr_pwr_limit_mw(b).unwrap_or(0),
                Ok(_) | Err(_) => {}
            }
        }

        let (temp_max_c, temp_crit_c) = if include_thermal_limits {
            (self.hwmon_temp_max_c, self.hwmon_temp_crit_c)
        } else {
            (0, 0)
        };

        unsafe {
            crate::rmapi_node::ga10x_publish_telemetry(
                self.gpu_id,
                temp_c,
                power_mw,
                gpc_khz,
                mclk_khz,
                gpu_util,
                mem_util,
                power_cap_mw,
                temp_max_c,
                temp_crit_c,
            );
        }
    }

    #[inline(never)]
    fn query_aux_power_state_locked(&mut self) -> Option<u32> {
        if self.gmc() {
            return None;
        }
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let mut p = [0u8; 4];
        match self.rm_control_with_copyback(c, s, fw::CMD_INTERNAL_PERF_GET_AUX_POWER_STATE, &mut p)
        {
            Ok((0, true)) => Some(u32::from_le_bytes(p)),
            Ok((0, false)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE empty reply\0",
                    0,
                    0,
                    0,
                    0,
                );
                None
            }
            Ok((st, _)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE status\0",
                    u64::from(st),
                    0,
                    0,
                    0,
                );
                None
            }
            Err(e) => {
                ga10x_gsp::error(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE rpc error\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
                None
            }
        }
    }

    #[inline(never)]
    fn apply_power_control_locked(
        &mut self,
        cmd: u32,
        val: u32,
        label: &'static [u8],
    ) -> Result<(u32, Option<u32>), i32> {
        // The PERF power-state and aux-power-state controls have unverified 615 layouts under
        // GMCAPI-release GSP-RM; refuse before dispatching any RPC.
        if self.gmc() {
            ga10x_gsp::note(
                self.pci,
                b"gmc: PERF power control off: GMCAPI-release 615 layouts not verified (cmd, val)\0",
                u64::from(cmd),
                u64::from(val),
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let mut p = val.to_le_bytes();
        let st = self.rm_control(c, s, cmd, &mut p)?;
        ga10x_gsp::note(self.pci, label, u64::from(val), u64::from(st), 0, 0);
        let aux = if st == 0 {
            self.query_aux_power_state_locked()
        } else {
            None
        };
        Ok((st, aux))
    }

    #[inline(never)]
    fn set_power_source_locked(&mut self, on_battery: bool) -> Result<(u32, Option<u32>), i32> {
        let state = if on_battery {
            fw::PERF_POWER_SOURCE_BATTERY
        } else {
            fw::PERF_POWER_SOURCE_AC
        };
        self.apply_power_control_locked(
            fw::CMD_PERF_SET_POWERSTATE,
            state,
            b"perf: SET_POWERSTATE (battery, status)\0",
        )
    }

    #[inline(never)]
    fn set_aux_power_state_locked(&mut self, aux_state: u32) -> Result<(u32, Option<u32>), i32> {
        self.apply_power_control_locked(
            fw::CMD_PERF_SET_AUX_POWER_STATE,
            aux_state,
            b"perf: SET_AUX_POWER_STATE (state, status)\0",
        )
    }

    /// Everything goes: the kernel-side objects, the events, the memory, then GSP-RM itself.
    /// Returns `(dma_leaked, pending_hbm_baseline)` so callers distinguish unstopped DMA from
    /// recoverable HBM baseline restore failures.
    #[inline(never)]
    fn teardown(&mut self) -> (bool, u32) {
        let allow_dma = self.prepare_dma_teardown();
        self.teardown_with_events(None, allow_dma)
    }

    #[inline(never)]
    fn teardown_with_prestopped_events(&mut self, events_closed: bool) -> (bool, u32) {
        let allow_dma = self.prepare_dma_teardown();
        self.teardown_with_events(Some(events_closed), allow_dma)
    }

    #[inline(never)]
    fn teardown_without_dma(&mut self, events_closed: bool) -> (bool, u32) {
        self.rusd_linked = false;
        self.teardown_with_events(Some(events_closed), false)
    }

    fn teardown_dma_live(&self) -> bool {
        !unsafe { nv_rs_pci_is_aer_recovering(self.pci) }
            && unsafe { self.gsp.as_ref() }.is_none_or(Ga10xGsp::teardown_dma_live)
    }

    fn prepare_dma_teardown(&mut self) -> bool {
        if let Some(gsp) = unsafe { self.gsp.as_mut() } {
            gsp.begin_teardown();
        }
        // `gpuDestroyRusdMemory_IMPL` -> `_gpushareddataDestroyGsp`: GSP-RM releases
        // the RM API node's buffer before the GPU goes away.
        if self.rusd_linked && self.teardown_dma_live() {
            let mut p = nv_rs_core::rmapi::rusd::init_params(false, 0);
            let _ = self.internal_control(nv_rs_core::rmapi::rusd::cmd_init_user_shared_data(), &mut p);
        }
        self.rusd_linked = false;
        self.teardown_dma_live()
    }

    #[inline(never)]
    fn teardown_with_events(&mut self, events_closed: Option<bool>, mut allow_dma: bool) -> (bool, u32) {
        allow_dma &= self.teardown_dma_live();
        let events_closed = events_closed.unwrap_or_else(|| crate::ga10x_events::stop(self, allow_dma));
        allow_dma &= self.teardown_dma_live();
        if allow_dma {
            let down = crate::ga10x_scrub::teardown(self);
            self.apply_scrub_release(down);
        } else {
            let gpu_id = self.gpu_id;
            unsafe {
                let _ = crate::rmapi_node::ga10x_hold_video(gpu_id);
                crate::rmapi_node::ga10x_disarm_scrub(gpu_id);
            }
        }
        allow_dma &= self.teardown_dma_live();
        if allow_dma {
            crate::ga10x_objects::release_all(self);
        }
        allow_dma &= self.teardown_dma_live();
        if allow_dma {
            for i in [3usize, 4, 5, 6, 10, 11] {
                let (pa, sz) = (self.gr_global_pa[i], self.gr_global_size[i]);
                self.mem.free(pa, sz);
            }
            if self.disp_instmem_pa != 0 {
                self.mem.free(self.disp_instmem_pa, 0x1_0000);
                self.disp_instmem_pa = 0;
            }
        }
        self.mem.fini();
        let mut dma_leaked = !events_closed;
        let mut pending_hbm_baseline = 0u32;
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() {
            let fini = if allow_dma {
                unsafe { &mut *gsp_ptr }.fini()
            } else {
                unsafe { &mut *gsp_ptr }.fini_without_dma()
            };
            if fini.dma_closed && events_closed {
                self.objs.unretired_vas.clear_and_free();
                // GSP-RM and the falcons are stopped: the system memory of the GPU's objects can go too
                self.scrub.free_ring_after_gsp_stop(&mut self.sys);
                dma_leaked = !self.sys.close();
                self.gsp = ptr::null_mut();
                drop(unsafe { Heap::from_raw(gsp_ptr) });
            } else {
                dma_leaked = true;
                ga10x_gsp::error(
                    self.pci,
                    b"GSP-RM not confirmed stopped: its system memory is kept and slot quarantined\0",
                    0,
                    0,
                    0,
                    0,
                );
            }
            if fini.pending_hbm_baseline != 0 {
                pending_hbm_baseline = fini.pending_hbm_baseline;
                ga10x_gsp::error(
                    self.pci,
                    b"GA100 HBM baseline restore failed: retaining baseline and quarantining slot\0",
                    u64::from(fini.pending_hbm_baseline),
                    0,
                    0,
                    0,
                );
            }
        } else if events_closed {
            self.objs.unretired_vas.clear_and_free();
            dma_leaked = !self.sys.close();
        }
        if !dma_leaked {
            ga10x_gsp::free(self.scratch);
            self.scratch = ptr::null_mut();
        } else if allow_dma {
            ga10x_gsp::free(self.scratch);
            self.scratch = ptr::null_mut();
        }
        (dma_leaked, pending_hbm_baseline)
    }

    /// Stock `scrubberDestruct` waits, then the next scheduling enable constructs again.
    /// A wait that finished drops the channel without closing. A wait that did not
    /// finishes the pending frees on the CPU and stays on the synchronous path.
    #[inline(never)]
    fn apply_scrub_release(&mut self, down: crate::ga10x_scrub::ScrubDown) {
        let gpu_id = self.gpu_id;
        unsafe {
            crate::rmapi_node::ga10x_apply_scrub_release(
                gpu_id,
                down.waited,
                down.client_stopped,
                down.reached,
                &mut |base, len| crate::ga10x_scrub::sync_zero_vram(self, base, len).is_ok(),
            );
        }
    }

    #[inline(never)]
    fn quarantine_skipped_teardown(&mut self) -> bool {
        let events_closed = crate::ga10x_events::stop(self, false);
        let gpu_id = self.gpu_id;
        unsafe {
            let _ = crate::rmapi_node::ga10x_hold_video(gpu_id);
            crate::rmapi_node::ga10x_disarm_scrub(gpu_id);
        }
        self.mem.fini();
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() {
            unsafe { &mut *gsp_ptr }.release_os();
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
        events_closed
    }

    fn saved_hbm_baseline(&self) -> u32 {
        unsafe { self.gsp.as_ref() }.map_or(0, Ga10xGsp::pending_hbm_baseline)
    }

    fn abandon_dma(&mut self) -> bool {
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() && unsafe { &mut *gsp_ptr }.abandon_dma_pci() {
            self.gsp = ptr::null_mut();
            drop(unsafe { Heap::from_raw(gsp_ptr) });
        }
        self.sys.abandon_pci() && self.gsp.is_null()
    }
}

// ---- the slot table ----

/// The GA10x GPU `gpu_id`, once published.
pub(crate) fn get(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    for s in SLOTS.iter() {
        if s.snapshot().0 == pack_slot_state(ACTIVE, gpu_id) {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                return Some(unsafe { &mut *p });
            }
        }
    }
    None
}

/// Runs `f` on the active GPU's separately owned `KcbQueue` for `gpu_id` outside
/// `nv_rs_rmapi_lock`. Pins the `KcbQueue` lifetime across `f` without borrowing
/// `Ga10xGpu`, so concurrent `&mut Ga10xGpu` borrows (runtime RM calls, teardown,
/// or quarantine) cannot alias or free the queue until `f` returns.
#[cfg(test)]
#[inline(never)]
pub(crate) fn with_active_for_events(gpu_id: u32, f: impl FnOnce(&KcbQueue)) {
    for s in SLOTS.iter() {
        if let Some(guard) = s.pin_active_for_events(Some(gpu_id)) {
            f(guard.as_ref());
            return;
        }
    }
}

/// Runs `f` on the active GPU's separately owned `KcbQueue` for `gpu_id` only if its
/// active boot generation still matches `generation`. Checks `ACTIVE` and `boot_generation`
/// together under `ga10x_slot_gen_lock`, pins the queue while holding it, and releases the
/// lock before invoking `f`.
#[inline(never)]
pub(crate) fn with_active_for_events_generation(
    gpu_id: u32,
    generation: u64,
    f: impl FnOnce(&KcbQueue),
) {
    if generation == 0 {
        return;
    }
    for s in SLOTS.iter() {
        if let Some(guard) = s.pin_active_for_events_generation(gpu_id, generation) {
            f(guard.as_ref());
            return;
        }
    }
}

/// Runs `f` on every active GPU's separately owned `KcbQueue` outside `nv_rs_rmapi_lock`,
/// pinning each queue's lifetime across `f` without borrowing `Ga10xGpu`.
#[inline(never)]
pub(crate) fn each_active_for_events(mut f: impl FnMut(&KcbQueue)) {
    for s in SLOTS.iter() {
        if let Some(guard) = s.pin_active_for_events(None) {
            f(guard.as_ref());
        }
    }
}

/// `f` on every published GA10x GPU. The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active(mut f: impl FnMut(&mut Ga10xGpu)) {
    each_active_with_generation(|g, _| f(g));
}

/// `f` on every published GA10x GPU together with its active boot generation.
/// The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active_with_generation(mut f: impl FnMut(&mut Ga10xGpu, u64)) {
    for s in SLOTS.iter() {
        if s.snapshot().kind() == ACTIVE {
            let generation = s.boot_generation.load(Ordering::Acquire);
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                f(unsafe { &mut *p }, generation);
            }
        }
    }
}

/// Returns true iff `gpu_id` is still active with the exact `generation` captured when deferred work was queued.
pub(crate) fn is_active_generation(gpu_id: u32, generation: u64) -> bool {
    generation != 0
        && SLOTS.iter().any(|slot| {
            slot.snapshot().0 == pack_slot_state(ACTIVE, gpu_id)
                && slot.boot_generation.load(Ordering::Acquire) == generation
        })
}

/// Polls live hwmon telemetry for an active GA10x+ GSP-RM GPU. Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn hwmon_poll(
    gpu_id: u32,
    out: *mut nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    let Some(g) = get(gpu_id) else {
        return -19; // -ENODEV
    };
    // a GMCAPI-release GPU gets an empty sample (`poll_hwmon`)
    let sample = g.poll_hwmon();
    unsafe { core::ptr::write(out, sample) };
    0
}

#[inline(never)]
fn finish_power_control(
    res: Result<(u32, Option<u32>), i32>,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    match res {
        Ok((st, aux)) => {
            if let Some(a) = aux {
                if !out_aux_state.is_null() {
                    unsafe { *out_aux_state = a };
                }
                if !out_has_aux.is_null() {
                    unsafe { *out_has_aux = true };
                }
            } else if !out_has_aux.is_null() {
                unsafe { *out_has_aux = false };
            }
            status_to_errno(st)
        }
        Err(e) => {
            if !out_has_aux.is_null() {
                unsafe { *out_has_aux = false };
            }
            e
        }
    }
}

/// Applies AC/battery power-source state (`0x2080_205b`) on an active GA10x+ GSP-RM GPU.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn set_power_source(
    gpu_id: u32,
    on_battery: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    if !out_has_aux.is_null() {
        unsafe { *out_has_aux = false };
    }
    let Some(g) = get(gpu_id) else {
        return ENODEV;
    };
    let res = g.set_power_source_locked(on_battery != 0);
    finish_power_control(res, out_aux_state, out_has_aux)
}

/// Applies ACPI D-notifier aux power state (`0x2080_2092`, `0..=4 = P0..=P4`) on an active GA10x+
/// GSP-RM GPU. Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn set_aux_power_state(
    gpu_id: u32,
    aux_state: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    if !out_has_aux.is_null() {
        unsafe { *out_has_aux = false };
    }
    if aux_state >= fw::PERF_AUX_POWER_STATE_COUNT {
        return EINVAL;
    }
    let Some(g) = get(gpu_id) else {
        return ENODEV;
    };
    let res = g.set_aux_power_state_locked(aux_state);
    finish_power_control(res, out_aux_state, out_has_aux)
}

/// Module parameter `ga10x_gsp` (default on): off sends a GA10x GPU down gsp_bringup's own path.
pub(crate) fn gsp_enabled() -> bool {
    unsafe { nv_rs_ga10x_gsp_enabled() }
}

/// Whether any GA10x GPU is published.
pub(crate) fn any_active() -> bool {
    SLOTS.iter().any(|s| s.snapshot().kind() == ACTIVE)
}

pub(crate) fn is_ga10x(gpu_id: u32) -> bool {
    get(gpu_id).is_some()
}
fn is_boot_slot_live_in(slots: &[Slot], gpu_id: u32, generation: u64) -> bool {
    slots.iter().any(|slot| {
        slot.snapshot().0 == pack_slot_state(BOOTING, gpu_id)
            && slot.boot_generation.load(Ordering::Relaxed) == generation
    })
}

pub(crate) fn pci_is_removed(pci: *mut c_void) -> bool {
    #[cfg(not(test))]
    unsafe {
        nv_rs_pci_is_removed(pci)
    }
    #[cfg(test)]
    {
        pci.is_null()
            || crate::gsp_bringup::test_pci_is_removed(pci)
            || unsafe { nv_rs_pci_is_removed(pci) }
    }
}

pub(crate) unsafe fn boot_dma_invalidated_for_pci(pci: *mut c_void, generation: u64) -> bool {
    unsafe {
        crate::pci::boot_dma_invalidated(
            generation,
            nv_rs_pci_suspend_dma_gen(pci),
            crate::gsp_bringup::pci_is_suspend_dma_revoked(pci),
        )
    }
}

pub(crate) fn is_boot_slot_live(gpu_id: u32, generation: u64) -> bool {
    is_boot_slot_live_in(&SLOTS, gpu_id, generation)
}

pub(crate) fn is_boot_teardown_skipped(gpu_id: u32, generation: u64) -> bool {
    SLOTS.iter().any(|slot| {
        let state = slot.snapshot();
        state.gpu_id() == gpu_id
            && matches!(state.kind(), BOOTING | BOOTING_LOST)
            && slot.boot_generation.load(Ordering::Relaxed) == generation
            && slot.boot_teardown_skipped.load(Ordering::Relaxed)
    })
}

pub(crate) fn launch_while_boot_live<T>(
    gpu_id: u32,
    generation: u64,
    launch: impl FnOnce() -> Result<T, i32>,
) -> Result<T, i32> {
    let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    if !is_boot_slot_live(gpu_id, generation) {
        return Err(EIO);
    }
    launch()
}

fn enable_while_boot_live(
    live: impl Fn() -> bool,
    enable: impl FnOnce() -> Result<(), i32>,
) -> Result<(), i32> {
    if !live() {
        return Err(EIO);
    }
    enable()?;
    if !live() {
        return Err(EIO);
    }
    Ok(())
}

pub(crate) fn verify_and_enable_boot_bus_master(
    pci: *mut c_void,
    gpu_id: u32,
    boot_generation: u64,
    suspend_generation: u64,
    enable: impl FnOnce() -> Result<(), i32>,
) -> Result<(), i32> {
    let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    enable_while_boot_live(
        || {
            is_boot_slot_live(gpu_id, boot_generation)
                && !unsafe { nv_rs_pci_is_aer_recovering(pci) }
                && !unsafe { boot_dma_invalidated_for_pci(pci, suspend_generation) }
        },
        enable,
    )
}

// Callers serialize slot changes under the RM API node lock. The register adapter
// serializes the coefficient store independently against PCI suspend revocation.
fn try_recover_hbm_quarantined_slot(
    slot: &Slot,
    gpu_id: u32,
    pci: *mut c_void,
    restore: impl FnOnce(*mut c_void, u32) -> bool,
) -> Result<(), i32> {
    let pending = slot.pending_hbm_baseline.load(Ordering::Relaxed);
    if !restore(pci, pending) {
        return Err(EIO);
    }
    slot.finish_teardown(gpu_id, false, 0);
    Ok(())
}

fn check_slot_for_boot(
    slot: &Slot,
    pci: *mut c_void,
    gpu_id: u32,
    dsn: u64,
    identity: u64,
) -> Result<(), i32> {
    let state = slot.snapshot();
    if state.kind() == FREE || state.gpu_id() != gpu_id {
        return Ok(());
    }
    match state.kind() {
        QUARANTINED if slot.same_device(pci as usize, dsn) => {}
        QUARANTINED_DETACHED => {
            if !slot.matches_identity(dsn, identity) {
                return Ok(());
            }
            if !slot.gpu.load(Ordering::Relaxed).is_null()
                || slot.detached_unconfirmed_stop.load(Ordering::Relaxed)
                || !slot.matches_dsn(dsn)
            {
                return Err(EBUSY);
            }
        }
        _ => return Err(EBUSY),
    }
    let pending = slot.pending_hbm_baseline.load(Ordering::Relaxed);
    restore_hbm_baseline_for_boot(pci, gpu_id, pending)?;
    slot.release();
    Ok(())
}

#[inline(never)]
fn restore_hbm_baseline_for_boot(pci: *mut c_void, gpu_id: u32, pending: u32) -> Result<(), i32> {
    if ga10x_gsp::retry_ga100_hbm_baseline_restore(pci, pending) {
        return Ok(());
    }
    ga10x_gsp::error(
        pci,
        b"GA100 HBM baseline restore retry failed (gpu_id, coeff)\0",
        u64::from(gpu_id),
        u64::from(pending),
        0,
        0,
    );
    Err(EBUSY)
}

fn detached_hbm_baseline_for_boot(
    gpu_id: u32,
    dsn: u64,
    identity: u64,
) -> Result<Option<&'static DetachedQuarantine>, i32> {
    let dsn = valid_dsn(dsn);
    let mut matching = detached_records().filter(|record| record.matches(gpu_id, dsn, identity));
    let Some(record) = matching.next() else {
        return Ok(None);
    };
    if record.unconfirmed_stop.load(Ordering::Relaxed)
        || dsn == 0
        || record.dsn.load(Ordering::Relaxed) != dsn
        || matching.next().is_some()
    {
        return Err(EBUSY);
    }
    Ok(Some(record))
}

#[cfg(test)]
pub(crate) fn test_native_quarantine_boot_admission(
    gpu_id: u32,
    original: *mut c_void,
    original_dsn: u64,
    replacement: *mut c_void,
    replacement_dsn: u64,
) {
    assert!(matches!(reserve_boot_slot(original, gpu_id, original_dsn, 0), Err(EBUSY)));
    let (slot, _) = reserve_boot_slot(replacement, gpu_id, replacement_dsn, 0).unwrap();
    slot.release();
}

#[inline(never)]
fn reserve_boot_slot(
    pci: *mut c_void,
    gpu_id: u32,
    dsn: u64,
    identity: u64,
) -> Result<(&'static Slot, u64), i32> {
    let dsn = valid_dsn(dsn);
    #[cfg(not(test))]
    let _reserve_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    if crate::gsp_bringup::gsp_dma_quarantined(gpu_id, dsn, identity) {
        return Err(EBUSY);
    }
    let detached_hbm = detached_hbm_baseline_for_boot(gpu_id, dsn, identity)?;
    for slot in &SLOTS {
        check_slot_for_boot(slot, pci, gpu_id, dsn, identity)?;
    }
    if let Some(baseline) = detached_hbm {
        baseline.restore(pci, gpu_id)?;
    }
    for slot in &SLOTS {
        let state = slot.snapshot();
        if state.kind() == QUARANTINED_DETACHED
            && slot.gpu.load(Ordering::Relaxed).is_null()
        {
            slot.reclaim_drained_detached_quarantine(state.gpu_id());
        }
    }
    let slot = SLOTS
        .iter()
        .find(|s| s.snapshot().kind() == FREE)
        .ok_or(-28)?;
    let stop = GspStopReservation::new(gpu_id, dsn, identity)?;
    if ga10x_gsp::gmc_active() && gmc_try_claim(gpu_id, dsn, identity)? {
        ga10x_gsp::note(
            pci,
            b"gmc: GSP-RM boot on this GPU failed or was not confirmed stopped in this module load: open refused without booting again (gpu)\0",
            u64::from(gpu_id), 0, 0, 0,
        );
        return Err(EOPNOTSUPP);
    }
    stop.park(&slot.stop);
    Ok((slot, slot.reserve(pci, gpu_id, dsn, identity)))
}

#[allow(clippy::too_many_arguments)]
fn finish_boot_failure(
    slot: &Slot,
    pci: *mut c_void,
    gpu_id: u32,
    cur_dsn: u64,
    cur_identity: u64,
    suspend_gen: u64,
    firmware_started: bool,
    e: i32,
    dma_leaked: bool,
    pending_hbm: u32,
    cancellation_requested: bool,
    cancelled_cleanly: bool,
) -> i32 {
    let pci_invalidated =
        pci_is_removed(pci) || unsafe { boot_dma_invalidated_for_pci(pci, suspend_gen) };
    let cancelled_cleanly = cancelled_cleanly
        && !slot.boot_teardown_skipped.load(Ordering::Relaxed)
        && !pci_invalidated;
    if (!firmware_started || cancelled_cleanly) && !dma_leaked {
        gmc_rearm(gpu_id, cur_dsn, cur_identity);
    }
    slot.refresh_dsn_for_pending_hbm(pci, dma_leaked, pending_hbm);
    slot.finish_teardown(gpu_id, dma_leaked, pending_hbm);
    if (cancellation_requested && (!cancelled_cleanly || pending_hbm != 0))
        || (dma_leaked && pci_invalidated && e == EIO)
    {
        ENODEV
    } else {
        e
    }
}

#[inline(never)]
fn boot(pci: *mut c_void, gpu_id: u32) -> Result<u64, i32> {
    let suspend_gen = unsafe { nv_rs_pci_suspend_dma_gen(pci) };
    let cur_dsn = unsafe { nv_rs_pci_dsn(pci) };
    let cur_identity = pci_identity(pci);
    let (slot, boot_generation) = reserve_boot_slot(pci, gpu_id, cur_dsn, cur_identity)?;
    // set once the boot reaches its first step that can start firmware on a falcon, or when teardown could not confirm
    // the falcons stopped: a clean failure before that (the allocations below, a firmware file missing or refused,
    // LibOS / WPR2 setup) started nothing on the falcons and is no boot attempt
    let mut firmware_started = false;
    let r = (|| -> Result<(Heap<Ga10xGpu>, Result<(), BootRmError>), (i32, bool, u32, bool, bool)> {
        // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
        let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or((ENOMEM, false, 0, false, false))?;
        let g = h.get();
        g.gpu_id = gpu_id;
        g.pci = pci;
        let kcb = KcbQueue::alloc().ok_or((ENOMEM, false, 0, false, false))?;
        g.ev.set_kcb(kcb);
        g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
        if g.scratch.is_null() {
            return Err((ENOMEM, false, 0, false, false));
        }
        let Some(state) = ga10x_gsp::alloc_state() else {
            ga10x_gsp::free(g.scratch);
            return Err((ENOMEM, false, 0, false, false));
        };
        g.gsp = match ga10x_gsp::boot(state, pci, gpu_id, boot_generation, suspend_gen) {
            Ok(gsp) => gsp.into_raw(),
            Err(failed) => {
                firmware_started =
                    failed.launch_reached || failed.dma_leaked;
                ga10x_gsp::free(g.scratch);
                g.scratch = ptr::null_mut();
                if let Some(gsp) = failed.retained {
                    g.gsp = gsp.into_raw();
                    slot.gpu.store(h.into_raw(), Ordering::Relaxed);
                }
                return Err((
                    failed.error,
                    failed.dma_leaked,
                    failed.pending_hbm,
                    failed.cancellation_requested,
                    failed.cancelled_cleanly,
                ));
            }
        };
        firmware_started = true;
        let rm = g.boot_rm();
        if rm.is_ok() && g.gmc() {
            // ga10x_gsp_rm=615: GSP-RM and the kernel-side RM are up and stay up; the RM API presents the 615.71.09
            // interface (rmapi::abi, selected at module load)
            ga10x_gsp::note(
                pci,
                b"gmc: GSP-RM and kernel-side RM up; GPU published with the profile's RM API\0",
                0,
                0,
                0,
                0,
            );
        }
        Ok((h, rm))
    })();
    #[cfg(not(test))]
    let publish_guard = Some(crate::gsp_bringup::NodeLockGuard::acquire());
    #[cfg(test)]
    let publish_guard: Option<crate::gsp_bringup::NodeLockGuard> = None;
    match r {
        Ok((mut h, rm)) => {
            if slot.snapshot().kind() != BOOTING
                || matches!(rm, Err(BootRmError::OrderlyRemoval | BootRmError::PciRecovery))
                || crate::gsp_bringup::gsp_dma_quarantined(gpu_id, cur_dsn, cur_identity)
                || unsafe { nv_rs_pci_is_aer_recovering(pci) }
                || pci_is_removed(pci)
                || unsafe { boot_dma_invalidated_for_pci(pci, suspend_gen) }
            {
                return Err(slot.retire_lost_boot(h, gpu_id, suspend_gen, rm, publish_guard));
            }
            if let Err(BootRmError::Setup(e)) = rm {
                ga10x_gsp::error(
                    pci,
                    b"kernel-side RM setup failed: GSP-RM unloaded (error)\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
                let (dma_leaked, pending_hbm) = h.get().teardown();
                if dma_leaked {
                    slot.retire_gpu(h.into_raw());
                } else {
                    if pending_hbm == 0 {
                        // GSP-RM and the falcons confirmed stopped and its DMA closed (`teardown`): the same clean stop
                        // that `end` re-arms after, so the next open boots it again, as stock retries `rm_init_adapter` on
                        // the next open after a failed one (615 nv.c `nv_start_device`); a stop it cannot confirm stays
                        // refused and quarantined
                        gmc_rearm(gpu_id, cur_dsn, cur_identity);
                        ga10x_gsp::note(
                            pci,
                            b"gmc: GSP-RM stopped cleanly after a failed setup; the next open boots it again (gpu)\0",
                            u64::from(gpu_id),
                            0,
                            0,
                            0,
                        );
                    }
                    slot.release_owned_gpu(h);
                }
                slot.refresh_dsn_for_pending_hbm(pci, dma_leaked, pending_hbm);
                slot.finish_teardown(gpu_id, dma_leaked, pending_hbm);
                return Err(e);
            }
            let gsp = unsafe { &mut *h.get().gsp };
            let booted_ver = gsp.booted_driver_version();
            gsp.complete_boot();
            if !slot.publish_booted(h.get(), pci, gpu_id, suspend_gen) {
                return Err(slot.retire_lost_boot(h, gpu_id, suspend_gen, Ok(()), publish_guard));
            }
            // Xids an init RPC wait queued while the slot was BOOTING: the event retry found no published GPU then
            unsafe { (*h.get().gsp).xids_later() };
            let _ = h.into_raw();
            // Facts and the armed scrubber are published before this lock drops, so a
            // client alloc cannot run against a heap whose scrubber is still down.
            #[cfg(not(test))]
            if let Some(g) = get(gpu_id) {
                let _ = publish_heap_locked(pci, gpu_id, g);
            }
            drop(publish_guard);
            let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
            nv_rs_core::rmapi::client::sync_auto_booted_driver_version(booted_ver);
            Ok(boot_generation)
        }
        Err((e, dma_leaked, pending_hbm, cancellation_requested, cancelled_cleanly)) => {
            Err(finish_boot_failure(
                slot,
                pci,
                gpu_id,
                cur_dsn,
                cur_identity,
                suspend_gen,
                firmware_started,
                e,
                dma_leaked,
                pending_hbm,
                cancellation_requested,
                cancelled_cleanly,
            ))
        }
    }
}

pub(crate) fn reserve_hbm_recovery(gpu_id: u32, generation: u64) -> bool {
    let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    SLOTS.iter().any(|slot| {
        slot.snapshot().0 == pack_slot_state(BOOTING, gpu_id)
            && slot.boot_generation.load(Ordering::Relaxed) == generation
            && slot.reserve_hbm_recovery()
    })
}

fn active_slot(pci: *mut c_void, gpu_id: u32) -> Option<&'static Slot> {
    SLOTS.iter().find(|slot| {
        slot.snapshot().0 == pack_slot_state(ACTIVE, gpu_id)
            && slot.pci_token.load(Ordering::Relaxed) == pci as usize
    })
}

fn hold_if_unclean(gpu_id: u32, g: &Ga10xGpu) {
    if crate::ga10x_scrub::unclean(g) {
        let _ = unsafe { crate::rmapi_node::ga10x_hold_video(gpu_id) };
    }
}

/// Zeros frees parked after this load dropped the scrub channel. False: the zero
/// failed and the gpu is closed, so this boot must not arm.
#[inline(never)]
fn boot_dropped_spans(gpu_id: u32, g: &mut Ga10xGpu) -> bool {
    unsafe {
        crate::rmapi_node::ga10x_prepare_dropped_boot(gpu_id, &mut |base, len| {
            crate::ga10x_scrub::sync_zero_vram(g, base, len).is_ok()
        })
    }
}

/// Queues this load's CE zero of the free client heap. Nothing is submitted when this
/// load already queued it. False: the gpu is closed; the caller stops the channel.
#[inline(never)]
fn boot_zero_heap(gpu_id: u32, g: &mut Ga10xGpu, base: u64, last: u64) -> bool {
    let (mut bytes, mut chunks, mut seq) = (0u64, 0u64, 0u32);
    let queued = unsafe {
        crate::rmapi_node::ga10x_zero_client_heap(gpu_id, base, last, &mut |b, l, note| {
            crate::ga10x_scrub::submit_noted(g, b, l, &mut |chunk_base, chunk_len, s| {
                bytes = bytes.saturating_add(chunk_len);
                chunks += 1;
                seq = s;
                note(chunk_base, chunk_len, s)
            })
        })
    };
    if !queued {
        ga10x_gsp::error(
            g.pci,
            b"CE scrubber: client heap zero not queued, alloc-time zero for this load (bytes, chunks, base, last)\0",
            bytes,
            chunks,
            base,
            last,
        );
    } else if chunks != 0 {
        ga10x_gsp::note(
            g.pci,
            b"CE scrubber: client heap zero queued, allocs wait for its chunks (bytes, chunks, last seq, base)\0",
            bytes,
            chunks,
            u64::from(seq),
            base,
        );
    }
    queued
}

/// Arms scrub-on-free, then queues the zero of the free client heap once per load, once
/// per PCI bind and once per resume.
/// Runs under the RM node lock.
///
/// Open 580.178.04 registers that region with `memmgrEccScrubInProgress`, and the wired
/// stub returns false (`g_mem_mgr_nvoc.h`). The CE scrubber is constructed afterwards
/// and used when pages are freed (`mem_mgr_scrub_gp100.c`). Stock does not zero at load.
/// This driver does, once per load and again after a PCI remove (`nv_rs_rmapi_gpu_remove`
/// forgets the zero) or a PM suspend (`nv_rs_gpu_pm_suspend_cleanup` forgets it), because
/// a new RM node table cannot tell which free frames an earlier load or driver left dirty,
/// an unbound card may be written by another driver, and a hibernated card by another OS
/// before resume. The zero runs on the first async CE
/// (COPY4, engine 0xd), which is also the H2D engine, so the first userspace copies
/// share it until it finishes. `base` and `last` are the client heap.
#[inline(never)]
fn start_client_heap_scrub(gpu_id: u32, g: &mut Ga10xGpu, base: u64, last: u64) {
    if last < base || !unsafe { crate::rmapi_node::ga10x_memory_ready() } {
        return;
    }
    // A new `Ga10xGpu` has no record of frames freed under the previous channel.
    // Arming again would grant those frames Clean. Stay on the synchronous path.
    if crate::ga10x_scrub::is_fresh(g)
        && unsafe {
            crate::rmapi_node::ga10x_scrub_closed(gpu_id)
                || crate::rmapi_node::ga10x_scrub_armed(gpu_id)
        }
    {
        if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } {
            unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
        }
        unsafe { crate::rmapi_node::ga10x_clear_video_hold(gpu_id) };
        return;
    }
    // A live scrubber that already owns this heap must not be rebuilt under it.
    if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } && crate::ga10x_scrub::is_active(g)
    {
        return;
    }
    // Retire did not stop the client. Keep the hold; do not hand the heap out.
    if crate::ga10x_scrub::unclean(g) {
        return;
    }
    unsafe { crate::rmapi_node::ga10x_clear_video_hold(gpu_id) };
    // Armed from a previous boot whose CE is gone: drop the stale spans.
    if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } {
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
    }
    // Frames freed after the drop, while no `Ga10xGpu` existed, are parked on the
    // RM node. Zero them before arm. A failed zero has already closed the gpu.
    if !boot_dropped_spans(gpu_id, g) {
        return;
    }
    if !crate::ga10x_scrub::activate(g) {
        hold_if_unclean(gpu_id, g);
        // Never armed, so a later fresh boot must not grant frames freed in this
        // window as Clean.
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
        return;
    }
    if !unsafe { crate::rmapi_node::ga10x_arm_scrub(gpu_id) }
        || !boot_zero_heap(gpu_id, g, base, last)
    {
        crate::ga10x_scrub::fail(g);
        hold_if_unclean(gpu_id, g);
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
    }
}

/// Facts and the armed scrubber. The caller holds the RM node lock.
#[inline(never)]
fn publish_heap_locked(pci: *mut c_void, gpu_id: u32, g: &mut Ga10xGpu) -> Result<bool, i32> {
    let (base, last, uuid) = (g.mem.client_base, g.mem.client_last, g.mem.info.uuid);
    let (mobile, gcx) = (g.mem.info.is_mobile, g.mem.info.gcx);
    let published =
        unsafe { crate::rmapi_node::ga10x_facts(pci, gpu_id, base, last, uuid, mobile, gcx) }?;
    if published {
        start_client_heap_scrub(gpu_id, g, base, last);
    }
    Ok(published)
}

/// The facts nvdriver's RM API node needs about the GPU: the user video-memory range and the UUID.
#[inline(never)]
fn publish_facts(pci: *mut c_void, gpu_id: u32, generation: u64) -> Result<bool, i32> {
    let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    let slot = active_slot(pci, gpu_id).ok_or(ENODEV)?;
    if slot.boot_generation.load(Ordering::Relaxed) != generation {
        return Err(ENODEV);
    }
    let g = unsafe { &mut *slot.gpu.load(Ordering::Relaxed) };
    let published = publish_heap_locked(pci, gpu_id, g)?;
    if published {
        unsafe { crate::rmapi_node::ga10x_rusd_link(g) };
    }
    g.apply_boot_clock_offsets_locked();
    g.poll_telemetry_locked(true);
    Ok(published)
}

/// Applies initial AC/battery state from ACPI `_PSR` serialized with `_PSR` notify updates
/// and requests SBIOS D-notifier state (`GPS_FUNC_REQUESTDXSTATE`) after GSP-RM finishes booting.
#[inline(never)]
fn sync_acpi_power_initial(pci: *mut c_void) {
    unsafe { nv_rs_acpi_sync_initial(pci) };
    unsafe { nv_rs_acpi_request_dnotifier(pci) };
}

/// The first runtime open of a GA10x GPU (`boot_gsp_rm`): GSP-RM up (or already up), the facts published, then the
/// runtime thread parks like nvdriver's GV100 one. When `nv_rs_gpu_owner_runtime_stop` wakes it (S3/s2idle/hibernate
/// suspend, RTD3 runtime suspend, PCI shutdown, PCIe AER, or device removal), GSP-RM is cleanly unloaded and slot +
/// route state cleared before returning so D3hot / PM resume cold-boots a clean GSP-RM instance.
#[inline(never)]
pub(crate) fn open(pci: *mut c_void, level: u32) -> Result<(), i32> {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    open_with(
        pci,
        gpu_id,
        level,
        || boot(pci, gpu_id),
        publish_facts,
        sync_acpi_power_initial,
        || unsafe { nv_rs_is_runtime_kthread() },
        || unsafe {
            nv_rs_rm_api_lock();
            let rc = nv_rs_runtime_park(pci);
            nv_rs_rm_api_unlock();
            rc
        },
        ga10x_gsp::retry_ga100_hbm_baseline_restore,
    )
}

#[allow(clippy::too_many_arguments)]
fn open_with(
    pci: *mut c_void,
    gpu_id: u32,
    level: u32,
    boot_fn: impl FnOnce() -> Result<u64, i32>,
    publish_fn: impl FnOnce(*mut c_void, u32, u64) -> Result<bool, i32>,
    sync_acpi_fn: impl FnOnce(*mut c_void),
    is_runtime_kthread: impl FnOnce() -> bool,
    park_fn: impl FnOnce() -> i32,
    restore_fn: impl Fn(*mut c_void, u32) -> bool,
) -> Result<(), i32> {
    let active_generation = {
        let _node_guard = crate::gsp_bringup::NodeLockGuard::acquire();
        active_slot(pci, gpu_id).map(|slot| slot.boot_generation.load(Ordering::Relaxed))
    };
    let self_booted = active_generation.is_none();
    let generation = match active_generation {
        Some(generation) => generation,
        None => boot_fn()?,
    };
    let runtime_kthread = is_runtime_kthread();
    let published = publish_fn(pci, gpu_id, generation).and_then(|published| {
        if published || !runtime_kthread { Ok(()) } else { Err(ENODEV) }
    });
    sync_acpi_fn(pci);
    let retire_generation = || {
        let mut node_guard = Some(crate::gsp_bringup::NodeLockGuard::acquire());
        let end_res = end_with(gpu_id, Some(generation), false, &restore_fn, |slot, restore| {
            let Some(mut gpu) = claim_active_for_teardown(slot, gpu_id) else {
                return Ga10xEndOutcome::Quarantined;
            };
            if !gpu.get().prepare_dma_teardown() {
                finish_active_teardown_without_dma(
                    slot, gpu_id, gpu, restore, stop_events_for_aer, node_guard.take().unwrap(),
                    || Some(crate::gsp_bringup::NodeLockGuard::acquire()),
                )
            } else {
                finish_active_teardown(slot, gpu_id, gpu, false, restore, |gpu| {
                    gpu.teardown_with_events(None, true)
                })
            }
        });
        if node_guard.is_some() && end_res != Ga10xEndOutcome::NotOwned {
            crate::gsp_route::forget_gpu(gpu_id, None);
        }
        drop(node_guard);
        end_res
    };
    if level >= 9 && (self_booted || runtime_kthread) {
        let park_err = if unsafe { nv_rs_pci_is_aer_recovering(pci) } {
            EIO
        } else if published.is_ok() {
            park_fn()
        } else {
            0
        };
        let end_res = retire_generation();
        published?;
        if park_err < 0 {
            return Err(park_err);
        }
        end_res.result()?;
        if !runtime_kthread {
            let rc = unsafe { nv_rs_pci_call_while_operational(pci, None, ptr::null_mut()) };
            if rc != 0 {
                return Err(rc);
            }
        }
    } else {
        let err = match published {
            Err(e) => Some(e),
            Ok(()) => {
                let rc = unsafe { nv_rs_pci_call_while_operational(pci, None, ptr::null_mut()) };
                (rc != 0).then_some(rc)
            }
        };
        if let Some(e) = err {
            if self_booted {
                let _ = retire_generation();
            }
            return Err(e);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ga10xEndOutcome {
    NotOwned,
    Clean,
    Quarantined,
    TimedOut,
}

impl Ga10xEndOutcome {
    pub(crate) fn result(self) -> Result<(), i32> {
        match self {
            Self::Quarantined => Err(EIO),
            Self::TimedOut => Err(ETIMEDOUT),
            Self::NotOwned | Self::Clean => Ok(()),
        }
    }
}

/// Ends GSP-RM under the RM API node lock, preserving a bound PCI identity across suspend,
/// and returns the raw outcome so remove paths can distinguish a confirmed stop from `NotOwned`.
#[inline(never)]
pub(crate) fn end_outcome(gpu_id: u32, removing: bool) -> Ga10xEndOutcome {
    let outcome = end_with_restore(
        gpu_id,
        None,
        removing,
        ga10x_gsp::retry_ga100_hbm_baseline_restore,
    );
    if removing {
        match outcome {
            Ga10xEndOutcome::NotOwned if take_removed_clean(gpu_id) => Ga10xEndOutcome::Clean,
            Ga10xEndOutcome::Clean
            | Ga10xEndOutcome::Quarantined
            | Ga10xEndOutcome::TimedOut => {
                clear_removed_clean(gpu_id);
                outcome
            }
            Ga10xEndOutcome::NotOwned => Ga10xEndOutcome::NotOwned,
        }
    } else {
        outcome
    }
}

/// Ends GSP-RM under the RM API node lock, preserving a bound PCI identity across suspend.
#[inline(never)]
pub(crate) fn end(gpu_id: u32, removing: bool) -> Result<(), i32> {
    let outcome = end_outcome(gpu_id, removing);
    if removing && outcome == Ga10xEndOutcome::Clean {
        record_removed_clean(gpu_id);
    }
    outcome.result()
}

/// Quiesces or confirms stopped any active GA10x GSP-RM session for `gpu_id` during
/// normal-channel AER recovery after `pci_clear_master()` has disabled DMA.
#[inline(never)]
pub(crate) fn quiesce_without_dma(gpu_id: u32, deadline: usize) -> Result<(), i32> {
    quiesce_without_dma_with(
        gpu_id, None, ga10x_gsp::retry_ga100_hbm_baseline_restore, stop_events_for_aer, Some(deadline),
    ).result()
}

fn stop_events_for_aer(gpu: &Ga10xGpu) -> bool {
    crate::ga10x_events::stop(gpu, true)
}

fn quiesce_without_dma_with(
    gpu_id: u32,
    generation: Option<u64>,
    restore: impl Fn(*mut c_void, u32) -> bool,
    stop_events: impl FnOnce(&Ga10xGpu) -> bool,
    deadline: Option<usize>,
) -> Ga10xEndOutcome {
    use crate::gsp_bringup::NodeLockGuard;

    let acquire = || match deadline {
        Some(deadline) => NodeLockGuard::acquire_until(deadline),
        None => Some(NodeLockGuard::acquire()),
    };
    let Some(node_guard) = acquire() else {
        return Ga10xEndOutcome::TimedOut;
    };
    end_with(
        gpu_id,
        generation,
        false,
        restore,
        |slot, restore| {
            let Some(gpu) = claim_active_for_teardown(slot, gpu_id) else {
                return Ga10xEndOutcome::Quarantined;
            };
            finish_active_teardown_without_dma(slot, gpu_id, gpu, restore, stop_events, node_guard, acquire)
        },
    )
}

fn finish_active_teardown_without_dma(
    slot: &Slot,
    gpu_id: u32,
    gpu: Heap<Ga10xGpu>,
    restore: impl Fn(*mut c_void, u32) -> bool,
    stop_events: impl FnOnce(&Ga10xGpu) -> bool,
    node_guard: crate::gsp_bringup::NodeLockGuard,
    acquire: impl FnOnce() -> Option<crate::gsp_bringup::NodeLockGuard>,
) -> Ga10xEndOutcome {
    drop(node_guard);
    let events_closed = stop_events(gpu.as_ref());
    slot.wait_kcb_readers();
    let Some(_node_guard) = acquire() else {
        slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
        slot.save_lost_hbm_baseline();
        slot.pending_route_purge.store(true, Ordering::Release);
        slot.publish_teardown(gpu_id, QUARANTINED_PERMANENT);
        return Ga10xEndOutcome::TimedOut;
    };
    let outcome = finish_active_teardown(slot, gpu_id, gpu, false, restore, |gpu| {
        gpu.teardown_without_dma(events_closed)
    });
    crate::gsp_route::forget_gpu(gpu_id, None);
    outcome
}

fn end_with_restore(
    gpu_id: u32,
    generation: Option<u64>,
    removing: bool,
    restore: impl Fn(*mut c_void, u32) -> bool,
) -> Ga10xEndOutcome {
    end_with(gpu_id, generation, removing, restore, |slot, restore| {
        let Some(gpu) = claim_active_for_teardown(slot, gpu_id) else {
            return Ga10xEndOutcome::Quarantined;
        };
        finish_active_teardown(slot, gpu_id, gpu, removing, restore, Ga10xGpu::teardown)
    })
}

fn end_with<R: Fn(*mut c_void, u32) -> bool>(
    gpu_id: u32,
    generation: Option<u64>,
    removing: bool,
    restore: R,
    end_active: impl FnOnce(&Slot, &R) -> Ga10xEndOutcome,
) -> Ga10xEndOutcome {
    for s in &SLOTS {
        let state = s.snapshot();
        if state.kind() == FREE
            || state.kind() == QUARANTINED_DETACHED
            || state.gpu_id() != gpu_id
            || generation
                .is_some_and(|expected| s.boot_generation.load(Ordering::Relaxed) != expected)
        {
            continue;
        }
        match state.kind() {
            ACTIVE => return end_active(s, &restore),
            QUARANTINED => {
                let token = s.pci_token.load(Ordering::Relaxed);
                if token != 0
                    && try_recover_hbm_quarantined_slot(s, gpu_id, token as *mut c_void, &restore)
                        .is_ok()
                {
                    return Ga10xEndOutcome::Clean;
                }
                if removing {
                    s.refresh_dsn_for_pending_hbm(
                        token as *mut c_void,
                        false,
                        s.pending_hbm_baseline.load(Ordering::Relaxed),
                    );
                    s.pci_token.store(0, Ordering::Relaxed);
                }
                return Ga10xEndOutcome::Quarantined;
            }
            QUARANTINED_PERMANENT => {
                s.drain_pending_route_purge(gpu_id);
                s.retire_gpu(s.gpu.load(Ordering::Relaxed));
                return Ga10xEndOutcome::Quarantined;
            }
            BOOTING | BOOTING_LOST => {
                s.publish(gpu_id, BOOTING_LOST);
                return Ga10xEndOutcome::Quarantined;
            }
            _ => return Ga10xEndOutcome::NotOwned,
        }
    }
    Ga10xEndOutcome::NotOwned
}

#[inline(never)]
fn claim_active_for_teardown(slot: &Slot, gpu_id: u32) -> Option<Heap<Ga10xGpu>> {
    let pci = slot.pci_token.load(Ordering::Relaxed) as *mut c_void;
    if pci_is_removed(pci) || crate::gsp_bringup::pci_is_suspend_dma_revoked(pci) {
        slot.quarantine_lost_gpu(gpu_id);
        return None;
    }
    {
        let _gen_guard = SlotGenLockGuard::acquire();
        slot.state
            .store(pack_slot_state(ENDING, gpu_id), Ordering::SeqCst);
        slot.kcb.store(ptr::null_mut(), Ordering::SeqCst);
    }
    unsafe { nv_rs_uvm_vid_area_ending(gpu_id) };
    let p = slot.gpu.swap(ptr::null_mut(), Ordering::SeqCst);
    // `ga10x::get(gpu_id)` can no longer return `p`. Drain every in-flight
    // lock-decoupled fast semsurf pin on `gpu_id` BEFORE `Heap::from_raw(p)`
    // tears down or frees `Ga10xGpu`.
    crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
    Some(unsafe { Heap::from_raw(p) }.expect("active GA10x slot owns a GPU"))
}

#[inline(never)]
fn finish_active_teardown(
    slot: &Slot,
    gpu_id: u32,
    mut gpu: Heap<Ga10xGpu>,
    removing: bool,
    restore: impl FnOnce(*mut c_void, u32) -> bool,
    teardown: impl FnOnce(&mut Ga10xGpu) -> (bool, u32),
) -> Ga10xEndOutcome {
    let pci = slot.pci_token.load(Ordering::Relaxed) as *mut c_void;
    let gmc = gpu.get().gmc();
    let (dma_leaked, mut pending_hbm) = teardown(gpu.get());
    if dma_leaked {
        slot.retire_gpu(gpu.into_raw());
    } else {
        unsafe { crate::rmapi_node::on_ga10x_dma_quiesced(gpu_id) };
        if pending_hbm != 0 && restore(pci, pending_hbm) {
            pending_hbm = 0;
        }
        slot.refresh_dsn_for_pending_hbm(pci, false, pending_hbm);
        if gmc {
            gmc_rearm(
                gpu_id,
                slot.dsn.load(Ordering::Relaxed),
                slot.pci_identity.load(Ordering::Relaxed),
            );
        }
        slot.release_owned_gpu(gpu);
    }
    unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
    if removing && !dma_leaked {
        slot.pci_token.store(0, Ordering::Relaxed);
    }
    slot.finish_teardown(gpu_id, dma_leaked, pending_hbm);
    #[cfg(not(feature = "host"))]
    crate::uvm_interface_ffi::notify_backing_retirement();
    if dma_leaked || pending_hbm != 0 {
        Ga10xEndOutcome::Quarantined
    } else {
        Ga10xEndOutcome::Clean
    }
}

/// Caller holds the RM API node lock.
#[inline(never)]
pub(crate) fn mark_suspend_teardown_skipped(gpu_id: u32) {
    mark_slots_suspend_teardown_skipped(gpu_id);
}

fn mark_slots_suspend_teardown_skipped(gpu_id: u32) {
    for s in &SLOTS {
        let state = s.snapshot();
        if state.kind() == FREE || state.gpu_id() != gpu_id {
            continue;
        }
        match state.kind() {
            ACTIVE => s.quarantine_lost_gpu(gpu_id),
            BOOTING | BOOTING_LOST => {
                s.boot_teardown_skipped.store(true, Ordering::Relaxed);
                s.publish(gpu_id, BOOTING_LOST);
            }
            _ => {}
        }
    }
}

/// The RM API node has detached the old device and handled its DMA-visible RUSD.
pub(crate) fn finish_remove(gpu_id: u32) {
    clear_removed_clean(gpu_id);
    for s in &SLOTS {
        let state = s.snapshot();
        if state.gpu_id() == gpu_id && matches!(state.kind(), QUARANTINED | QUARANTINED_PERMANENT) {
            s.detach_quarantine(state);
        }
    }
}

pub(crate) fn dma_quarantined(gpu_id: u32) -> bool {
    quarantine_state(gpu_id) != crate::gsp_bringup::PM_QUARANTINE_NONE
}

/// Retries releasing retained PCI DMA leases under the RM API node lock.
/// A drained detached quarantine with an unconfirmed Falcon stop releases its slot
/// once its boot refusal has been recorded.
pub(crate) fn retry_retained_dma(pci: *mut c_void) -> bool {
    let mut drained = true;
    for s in &SLOTS {
        let state = s.snapshot();
        if matches!(state.kind(), QUARANTINED_PERMANENT | QUARANTINED_DETACHED)
            && unsafe { s.gpu.load(Ordering::Relaxed).as_ref() }.is_some_and(|gpu| gpu.pci == pci)
        {
            drained &= s.retry_quarantined_dma(state);
        }
    }
    drained
}

/// Reports attached PM quarantine. Permanent quarantine keeps PM resume refused until removal,
/// even after the host DMA leases drain. Detached records stay available for DMA or HBM cleanup.
pub(crate) fn quarantine_state(gpu_id: u32) -> u32 {
    use crate::gsp_bringup::{
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };
    for s in &SLOTS {
        match s.snapshot().0 {
            state if state == pack_slot_state(QUARANTINED_PERMANENT, gpu_id) => {
                return PM_QUARANTINE_PERMANENT
            }
            state if state == pack_slot_state(BOOTING_LOST, gpu_id)
                || state == pack_slot_state(ENDING, gpu_id) =>
            {
                return PM_QUARANTINE_BOOT_IN_PROGRESS;
            }
            _ => {}
        }
    }
    PM_QUARANTINE_NONE
}

pub(crate) fn quarantine_state_for_device(gpu_id: u32, dsn: u64, identity: u64) -> u32 {
    use crate::gsp_bringup::PM_QUARANTINE_PERMANENT;

    let dsn = valid_dsn(dsn);
    if DETACHED_QUARANTINES.iter().any(|record| {
        record.unconfirmed_stop.load(Ordering::Relaxed) && record.matches(gpu_id, dsn, identity)
    }) || SLOTS.iter().any(|slot| {
        slot.snapshot().0 == pack_slot_state(QUARANTINED_DETACHED, gpu_id)
            && slot.detached_unconfirmed_stop.load(Ordering::Relaxed)
            && slot.matches_identity(dsn, identity)
    }) {
        return PM_QUARANTINE_PERMANENT;
    }
    quarantine_state(gpu_id)
}

pub(crate) fn end_all() {
    for s in &SLOTS {
        let state = s.snapshot();
        match state.kind() {
            ACTIVE | QUARANTINED | QUARANTINED_PERMANENT => {
                let _ = end(state.gpu_id(), true);
            }
            QUARANTINED_DETACHED => {
                s.retry_quarantined_dma(state);
            }
            _ => {}
        }
        drop(GspStopReservation::take(&s.stop));
    }
    for record in &DETACHED_HBM_BASELINES {
        record.key.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn status_to_errno(st: u32) -> i32 {
    if st == 0 {
        0
    } else {
        EREMOTEIO
    }
}

#[derive(Clone, Copy)]
enum ControlHeader {
    Optional,
    Required,
    PageDirectory,
}

/// Returns `true` when a staged GSP-RM RPC result is ambiguous (post-publication transport/wait
/// error or `NV_ERR_TIMEOUT` `0x65`), distinguishing pre-publication errors (`Err((_, false))`,
/// such as an already-stopped transport returning `ENODEV` before push) from post-publication
/// failures (`Err((_, true))`, including `ENODEV` if `drop_message` stops the transport in `wait`).
#[inline]
pub(crate) fn is_ga10x_ambiguous_staged(r: Result<u32, (i32, bool)>) -> bool {
    const TIMEOUT: u32 = nv_rs_core::rmapi::status::TIMEOUT.0;
    matches!(r, Ok(TIMEOUT) | Err((_, true)))
}

fn rm_control_status(res: u32, reply: &[u8]) -> Option<u32> {
    if res != 0 {
        return Some(res);
    }
    reply.get(..RM_CONTROL_HEADER_BYTES).and_then(|header| fw::rd32(header, 12).ok())
}

fn rm_control_reply(
    res: u32,
    reply: &[u8],
    cmd: u32,
    params: &mut [u8],
    header: ControlHeader,
) -> Result<(u32, bool), (i32, bool)> {
    let status = match rm_control_status(res, reply) {
        Some(status) => status,
        None => return match header {
            ControlHeader::Optional => Ok((0x40, false)),
            ControlHeader::Required | ControlHeader::PageDirectory => Err((EIO, true)),
        },
    };
    if matches!(header, ControlHeader::PageDirectory) && is_ga10x_ambiguous_staged(Ok(status)) {
        return Err((ga10x_gsp::ETIMEDOUT, true));
    }
    let len = params.len();
    let has_full_payload = len != 0 && reply.len() >= RM_CONTROL_HEADER_BYTES + len;
    let copied_back = status == 0 && has_full_payload;
    if copied_back || (has_full_payload && fw::control_copies_params_on_error(cmd, status)) {
        fw::copy(params, &reply[RM_CONTROL_HEADER_BYTES..][..len]);
    }
    Ok((status, copied_back))
}

#[cfg(test)]
fn with_test_control_gpu_in_slot<T>(
    slot_idx: usize,
    gpu_id: u32,
    gsp: &mut Ga10xGsp,
    run: impl FnOnce() -> T,
) -> T {
    let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
    let mut scratch = std::vec![0; SCRATCH_BYTES];
    let gpu = device.get();
    let kcb = KcbQueue::alloc().unwrap();
    gpu.ev.set_kcb(kcb);
    gpu.gpu_id = gpu_id;
    gpu.gsp = gsp;
    gpu.scratch = scratch.as_mut_ptr();

    struct ActiveSlot(&'static Slot, *mut KcbQueue);
    impl Drop for ActiveSlot {
        fn drop(&mut self) {
            self.0.kcb.store(ptr::null_mut(), Ordering::Relaxed);
            self.0.gpu.store(ptr::null_mut(), Ordering::Relaxed);
            self.0.boot_generation.store(0, Ordering::Relaxed);
            self.0.state.store(FREE, Ordering::Release);
            unsafe { KcbQueue::retire_raw(self.1) };
        }
    }
    let slot = &SLOTS[slot_idx];
    assert_eq!(slot.state.load(Ordering::Acquire), FREE);
    let _active = ActiveSlot(slot, kcb);
    let generation = NEXT_BOOT_GENERATION.fetch_add(1, Ordering::Relaxed).max(1);
    slot.boot_generation.store(generation, Ordering::Relaxed);
    slot.kcb.store(gpu.ev.kcb_ptr(), Ordering::Relaxed);
    slot.gpu.store(gpu, Ordering::Relaxed);
    slot.publish(gpu_id, ACTIVE);
    run()
}

/// One slot for a flush test. `clean_stop`: teardown finished and DMA was not left running
/// (`FREE`). Otherwise the slot has left `ACTIVE` and the stop is not finished (`ENDING`).
#[cfg(test)]
pub(crate) fn set_gsp_slot_for_test(gpu_id: u32, clean_stop: bool) {
    let slot = &SLOTS[0];
    slot.kcb.store(ptr::null_mut(), Ordering::Relaxed);
    slot.gpu.store(ptr::null_mut(), Ordering::Relaxed);
    slot.kcb_readers.store(0, Ordering::Relaxed);
    slot.release();
    if !clean_stop {
        slot.publish(gpu_id, ENDING);
    }
}

#[cfg(test)]
pub(crate) fn with_test_control_gpu<T>(gpu_id: u32, gsp: &mut Ga10xGsp, run: impl FnOnce() -> T) -> T {
    let _guard = crate::gsp_bringup::test_quarantine_lock();
    with_test_control_gpu_in_slot(0, gpu_id, gsp, run)
}

#[cfg(test)]
pub(crate) fn with_two_test_control_gpus<T>(
    gpu_a: u32,
    gpu_b: u32,
    gsp: &mut Ga10xGsp,
    run: impl FnOnce() -> T,
) -> T {
    let _guard = crate::gsp_bringup::test_quarantine_lock();
    let gsp_ptr = gsp as *mut Ga10xGsp;
    with_test_control_gpu_in_slot(0, gpu_a, unsafe { &mut *gsp_ptr }, || {
        with_test_control_gpu_in_slot(1, gpu_b, unsafe { &mut *gsp_ptr }, run)
    })
}

#[cfg(test)]
pub(crate) fn reset_slots_for_test() {
    crate::ga10x_events::TEST_KCB_QUEUE_DROPS.store(0, Ordering::Relaxed);
    for s in &SLOTS {
        s.kcb.store(ptr::null_mut(), Ordering::Relaxed);
        s.gpu.store(ptr::null_mut(), Ordering::Relaxed);
        s.kcb_readers.store(0, Ordering::Relaxed);
        s.release();
    }
    for record in detached_records() {
        record.key.store(0, Ordering::Relaxed);
    }
    for slot in &REMOVED_CLEAN_GPUS {
        slot.store(0, Ordering::Relaxed);
    }
    unsafe { release_gmc_tried_storage() };
}

#[cfg(test)]
pub(crate) fn test_fill_hbm_recovery() {
    for record in &DETACHED_HBM_BASELINES {
        record.key.store(RESERVED_HBM_RECORD, Ordering::Relaxed);
    }
}

#[cfg(test)]
fn detached_unconfirmed_hbm_baseline(gpu_id: u32, dsn: u64, identity: u64) -> Option<u32> {
    DETACHED_QUARANTINES.iter().find_map(|record| {
        (record.unconfirmed_stop.load(Ordering::Relaxed) && record.matches(gpu_id, dsn, identity))
            .then(|| record.pending_hbm_baseline.load(Ordering::Relaxed))
    })
}

#[cfg(test)]
pub(crate) fn test_reserve_boot_slot(pci: *mut c_void, gpu_id: u32) -> u64 {
    SLOTS[0].reserve(pci, gpu_id, 0, 0)
}

#[cfg(test)]
pub(crate) fn test_lose_boot_slot(pci: *mut c_void, gpu_id: u32) -> u64 {
    let generation = SLOTS[0].reserve(pci, gpu_id, 0, 0);
    assert_eq!(end(gpu_id, true), Err(EIO));
    assert_eq!(SLOTS[0].snapshot().kind(), BOOTING_LOST);
    generation
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gsp_bringup::{
        nv_rs_gpu_pm_mark_suspend_teardown_skipped, nv_rs_gpu_pm_quarantine_state,
        nv_rs_gpu_pm_suspend_cleanup, reset_native_quarantine_for_test, test_quarantine_lock,
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };

    unsafe extern "C" {
        fn fixture_fault_cpu_fail_alloc(fail: bool);
        fn fixture_pci_set_aer_recovering(pci: *mut c_void, recovering: bool);
    }

    #[test]
    fn aer_quarantine_lookup_refuses_contended_state_without_waiting_for_node_lock() {
        use crate::gsp_bringup::{
            NodeLockGuard, PM_QUARANTINE_UNCONFIRMED, nv_rs_gpu_pm_quarantine_state_for_pci,
        };

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x20042;
        let quarantined = gpu_id + 1;
        crate::gsp_bringup::mark_native_quarantine_for_test(quarantined);
        {
            let _node_guard = NodeLockGuard::acquire();
            for id in [gpu_id, quarantined] {
                assert_eq!(
                    nv_rs_gpu_pm_quarantine_state_for_pci(id, ptr::null_mut(), true),
                    PM_QUARANTINE_UNCONFIRMED
                );
            }
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state_for_pci(gpu_id, ptr::null_mut(), true),
            PM_QUARANTINE_NONE
        );
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state_for_pci(quarantined, ptr::null_mut(), true),
            PM_QUARANTINE_PERMANENT
        );
        reset_native_quarantine_for_test();
    }

    #[test]
    fn gr_header_probe_keeps_default_for_a_short_success_reply() {
        let mut reply = [0; RM_CONTROL_HEADER_BYTES - 1];
        fw::wr32(&mut reply, 8, 0x2080_0a48).unwrap();
        let mut params = [0; 8];
        assert_eq!(rm_control_reply(0, &reply, 0x2080_0a48, &mut params, ControlHeader::Optional), Ok((0x40, false)));
        assert_eq!(params, [0; 8]);
    }

    #[test]
    fn page_directory_controls_require_a_complete_status_header() {
        use crate::rmapi_node::PageDirectoryUpdate;

        let mut reply = [0; RM_CONTROL_HEADER_BYTES + 0x20];
        for (cmd, len) in [(0x0080_1813, 0x20), (0x0080_1814, 8)] {
            fw::wr32(&mut reply, 8, cmd).unwrap();
            fw::wr32(&mut reply, 12, 0x40).unwrap();
            fw::wr32(&mut reply, 16, len as u32).unwrap();
            let mut params = [0xa5; 0x20];
            let mut control = |status, bytes| {
                rm_control_reply(status, &reply[..bytes], cmd, &mut params[..len], ControlHeader::PageDirectory)
                    .map(|(st, _)| st)
            };
            for bytes in 0..RM_CONTROL_HEADER_BYTES {
                let result = control(0, bytes);
                assert_eq!(result, Err((EIO, true)), "{cmd:#x}");
                assert_eq!(PageDirectoryUpdate::from_gsp(result), PageDirectoryUpdate::Unconfirmed);
            }
            assert_eq!(control(0, RM_CONTROL_HEADER_BYTES), Ok(0x40));
            assert_eq!(control(0x40, 0), Ok(0x40));
            assert_eq!(params, [0xa5; 0x20]);
        }
    }

    #[test]
    fn page_directory_timeout_is_unconfirmed_in_transport_or_rm_status() {
        use crate::rmapi_node::PageDirectoryUpdate;

        let mut reply = [0; RM_CONTROL_HEADER_BYTES];
        let mut params = [];
        let timeout = nv_rs_core::rmapi::status::TIMEOUT.0;
        fw::wr32(&mut reply, 12, timeout).unwrap();
        for (transport_status, reply) in [(timeout, &[][..]), (0, &reply[..])] {
            let staged = rm_control_reply(transport_status, reply, 0x0080_1813, &mut params, ControlHeader::PageDirectory)
                .map(|(st, _)| st);
            assert_eq!(PageDirectoryUpdate::from_gsp(staged), PageDirectoryUpdate::Unconfirmed);
            assert_eq!(
                rm_control_reply(transport_status, reply, 0x0080_1813, &mut params, ControlHeader::Optional),
                Ok((timeout, false))
            );
        }
    }

    #[test]
    fn copy_server_reserved_pdes_timeout_is_ambiguous_via_page_directory_control() {
        let gpu_id = 0x0007_0004u32;
        let timeout = nv_rs_core::rmapi::status::TIMEOUT.0;
        let mut reply = [0u8; RM_CONTROL_HEADER_BYTES];
        fw::wr32(&mut reply, 8, 0x90f1_0106).unwrap();
        fw::wr32(&mut reply, 12, timeout).unwrap();

        let staged_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_CONTROL, &reply)],
            |gsp| {
                with_test_control_gpu(gpu_id, gsp, || {
                    let g = get(gpu_id).unwrap();
                    let mut p = [0u8; 0xb8];
                    g.rm_control_staged(0xc1e0_0004, 0x90f1_0004, 0x90f1_0106, &mut p)
                })
            },
        );
        assert_eq!(staged_res, Ok(timeout));

        let pd_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_CONTROL, &reply)],
            |gsp| {
                with_test_control_gpu(gpu_id, gsp, || {
                    let g = get(gpu_id).unwrap();
                    let mut p = [0u8; 0xb8];
                    g.rm_page_directory_control(0xc1e0_0004, 0x90f1_0004, 0x90f1_0106, &mut p)
                })
            },
        );
        assert_eq!(pd_res, Err((ga10x_gsp::ETIMEDOUT, true)));
    }

    #[test]
    fn ga10x_end_propagates_quarantine_failure_and_reports_pm_quarantine() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_a = 0x0003_0001u32;
        let gpu_b = 0x0003_0002u32;

        // Clean / empty slot stops with Ok(()) and reports no quarantine.
        assert_eq!(end(gpu_a, false), Ok(()));
        assert_eq!(quarantine_state(gpu_a), PM_QUARANTINE_NONE);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_a, ptr::null_mut()), PM_QUARANTINE_NONE);

        // Recorded DMA-leaked QUARANTINED slot propagates Err(EIO) from end() and suspend_cleanup,
        // and reports permanent quarantine to PM/AER resume gating.
        SLOTS[0].publish(gpu_a, QUARANTINED_PERMANENT);

        assert!(dma_quarantined(gpu_a));
        assert_eq!(quarantine_state(gpu_a), PM_QUARANTINE_PERMANENT);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(gpu_a, ptr::null_mut()),
            PM_QUARANTINE_PERMANENT
        );
        assert_eq!(end(gpu_a, false), Err(EIO));
        assert_eq!(nv_rs_gpu_pm_suspend_cleanup(gpu_a, false), EIO);

        // Unaffected GPU remains clean.
        assert!(!dma_quarantined(gpu_b));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_b, ptr::null_mut()), PM_QUARANTINE_NONE);
        assert_eq!(end(gpu_b, false), Ok(()));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_lost_suspend_freezes_boot_until_its_owner_reports_dma_state() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0003_0010u32;
        let slot = &SLOTS[1];
        for (dma_leaked, final_state) in
            [(false, PM_QUARANTINE_NONE), (true, PM_QUARANTINE_PERMANENT)]
        {
            slot.publish(gpu_id, BOOTING);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
            assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()),
                PM_QUARANTINE_BOOT_IN_PROGRESS
            );

            slot.finish_teardown(gpu_id, dma_leaked, 0);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()), final_state);
            assert_eq!(
                slot.snapshot().kind() == FREE,
                final_state == PM_QUARANTINE_NONE
            );
        }

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn failed_dma_abandonment_keeps_ga10x_owner_for_retry() {
        let slot = EMPTY;
        let gpu = ptr::dangling_mut();
        slot.retire_with(gpu, |_| false);
        slot.finish_teardown(1, true, 0);
        assert_eq!(slot.gpu.load(Ordering::Relaxed), gpu);

        slot.retire_with(slot.gpu.load(Ordering::Relaxed), |retained| {
            assert_eq!(retained, gpu);
            true
        });
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
        assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
    }

    #[test]
    fn hbm_restore_without_dsn_uses_bound_owner_until_remove() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x0003_001e;
        let pci = unsafe { fixture_pci_create() };
        unsafe { fixture_pci_set_dsn(pci, 0) };
        let token = pci as usize;
        let baseline = 0x0001_003c;
        slot.pci_token.store(token, Ordering::Relaxed);
        assert!(slot.reserve_hbm_recovery());
        slot.finish_teardown(gpu_id, false, baseline);

        assert_eq!(
            end_with_restore(gpu_id, None, false, |pci, value| {
                assert_eq!((pci as usize, value), (token, baseline));
                false
            })
            .result(),
            Err(EIO)
        );
        assert_eq!(slot.snapshot().kind(), QUARANTINED);
        assert_eq!(
            end_with_restore(gpu_id, None, false, |pci, value| (pci as usize, value)
                == (token, baseline))
            .result(),
            Ok(())
        );
        assert_eq!(slot.snapshot().kind(), FREE);

        slot.pci_token.store(token, Ordering::Relaxed);
        assert!(slot.reserve_hbm_recovery());
        slot.finish_teardown(gpu_id, false, baseline);
        assert_eq!(
            end_with_restore(gpu_id, None, true, |pci, value| {
                assert_eq!(pci as usize, token);
                assert_eq!(value, baseline);
                false
            })
            .result(),
            Err(EIO)
        );
        assert_eq!(slot.pci_token.load(Ordering::Relaxed), 0);
        finish_remove(gpu_id);
        assert_slot_released(slot);
        let record = DETACHED_HBM_BASELINES
            .iter()
            .find(|record| record.matches(gpu_id, 0, 0))
            .unwrap();
        assert_eq!(record.pending_hbm_baseline.load(Ordering::Relaxed), baseline);
        assert_eq!(reserve_boot_slot(pci, gpu_id, 0, 0).err(), Some(EBUSY));
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
    }

    #[test]
    fn packed_slot_state_protects_a_replacement_generation_from_the_previous_worker() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0xffff_ff1f;
        let pci = ptr::without_provenance_mut(1);
        let first = slot.reserve(pci, gpu_id, 1, 1);
        slot.finish_teardown(gpu_id, false, 0);
        let second = slot.reserve(pci, gpu_id, 1, 1);
        assert_ne!(first, second);
        assert!(!is_boot_slot_live_in(&SLOTS, gpu_id, first));
        assert_eq!(
            end_with_restore(gpu_id, Some(first), false, |_, _| unreachable!()),
            Ga10xEndOutcome::NotOwned
        );
        assert!(is_boot_slot_live_in(&SLOTS, gpu_id, second));
        let revoke_during_enable = core::cell::Cell::new(false);
        assert_eq!(
            enable_while_boot_live(
                || !revoke_during_enable.get() && is_boot_slot_live_in(&SLOTS, gpu_id, second),
                || {
                    revoke_during_enable.set(true);
                    Ok(())
                },
            ),
            Err(EIO)
        );
        reset_slots_for_test();
    }

    #[test]
    fn boot_writes_and_remove_are_serialized_in_both_orders() {
        use crate::gsp_bringup::NodeLockGuard;
        use std::sync::mpsc::sync_channel;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let id = 0x103;
        let pci = ptr::null_mut();
        for enable_bus_master in [false, true] {
            let generation = slot.reserve(pci, id, 0, 0);
            let gate = |write: &mut dyn FnMut() -> Result<(), i32>| {
                if enable_bus_master {
                    verify_and_enable_boot_bus_master(pci, id, generation, 0, write)
                } else {
                    launch_while_boot_live(id, generation, write)
                }
            };
            std::thread::scope(|threads| {
                let (entered, ready) = sync_channel(0);
                let (checked, result) = sync_channel(0);
                let remover = threads.spawn(move || {
                    ready.recv().unwrap();
                    assert!(!NodeLockGuard::test_available());
                    checked.send(()).unwrap();
                    let _node_guard = NodeLockGuard::acquire();
                    assert_eq!(end(id, true), Err(EIO));
                });
                let mut write = || {
                    entered.send(()).unwrap();
                    result.recv().unwrap();
                    assert_eq!(slot.snapshot().kind(), BOOTING);
                    Ok(())
                };
                assert_eq!(gate(&mut write), Ok(()));
                remover.join().unwrap();
            });
            assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
            assert_eq!(gate(&mut || panic!("wrote for a lost slot")), Err(EIO));
            slot.release();
        }
    }

    #[test]
    fn detached_quarantine_matches_device_identity_instead_of_address() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let id = 0x103;
        let pci_a = ptr::without_provenance_mut(1);
        let pci_b = ptr::without_provenance_mut(2);
        for (dsn_a, dsn_b, identity_b) in [(11, 22, 1), (0, 0, 2)] {
            slot.reserve(pci_a, id, dsn_a, 1);
            let retained = ptr::dangling_mut();
            slot.retire_with(retained, |_| false);
            slot.finish_teardown(id, true, 0);
            assert_eq!(quarantine_state(id), PM_QUARANTINE_PERMANENT);
            finish_remove(id);
            assert_eq!(quarantine_state(id), PM_QUARANTINE_NONE);
            assert_eq!(
                check_slot_for_boot(slot, pci_b, id, dsn_b, identity_b),
                Ok(())
            );
            assert_eq!(slot.gpu.load(Ordering::Relaxed), retained);
            assert_eq!(check_slot_for_boot(slot, pci_a, id, dsn_a, 1), Err(EBUSY));
            assert_eq!(slot.snapshot().kind(), QUARANTINED_DETACHED);
            assert_eq!(quarantine_state(id), PM_QUARANTINE_NONE);
            reset_slots_for_test();
        }
    }

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_set_dsn(pci: *mut c_void, dsn: u64);
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_reap_abandoned_dma(pci: *mut c_void) -> u32;
    }

    fn retain_dma(slot: &Slot, pci: *mut c_void, gpu_id: u32) {
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().sys.open(pci).unwrap();
        slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
        slot.finish_teardown(gpu_id, true, 0);
    }

    fn ga100_hbm_registers(baseline: u32) -> impl Iterator<Item = (u32, u32)> {
        use nv_rs_core::gpu::hbm_clock::{
            CFG_PLL_LOCK, GA100_HBMPLL_PLM, GA100_PLM_WRITE_L0, PROFILE_GA100,
        };

        [(0, 0x1700_00a1), (GA100_HBMPLL_PLM, GA100_PLM_WRITE_L0)]
            .into_iter()
            .chain(PROFILE_GA100.sites.iter().flat_map(move |&site| {
                [
                    (PROFILE_GA100.site_coeff(site), baseline),
                    (PROFILE_GA100.site_cfg(site), CFG_PLL_LOCK),
                ]
            }))
    }

    #[test]
    fn removing_hbm_quarantine_releases_slot_and_preserves_baseline() {
        use crate::gsp_bringup::test_with_pci_registers;
        use nv_rs_core::gpu::hbm_clock::PROFILE_GA100;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x103;
        let new_gpu_id = gpu_id + MAX_GPUS as u32;
        let pci = unsafe { fixture_pci_create() };
        let replacement = unsafe { fixture_pci_create() };
        let baseline = 0x0001_3c01;
        for (dsn, replacement_dsn, replacement_identity) in [(11, 22, 1), (0, 0, 2)] {
            for (offset, active) in SLOTS.iter().enumerate().skip(1) {
                let active_id = gpu_id + offset as u32;
                active.reserve(ptr::without_provenance_mut(offset + 10), active_id, 1, 1);
                active.publish(active_id, ACTIVE);
            }
            slot.reserve(pci, gpu_id, dsn, 1);
            assert!(slot.reserve_hbm_recovery());
            slot.finish_teardown(gpu_id, false, baseline);
            assert_eq!(
                end_with_restore(gpu_id, None, true, |_, _| false).result(),
                Err(EIO)
            );
            finish_remove(gpu_id);

            let write = test_with_pci_registers(replacement, [], None, || {
                let (new_slot, _) = reserve_boot_slot(replacement, new_gpu_id, 33, 1).unwrap();
                assert!(ptr::eq(new_slot, slot));
                new_slot.release();

                let (replacement_slot, _) =
                    reserve_boot_slot(replacement, gpu_id, replacement_dsn, replacement_identity)
                        .unwrap();
                assert!(core::ptr::eq(replacement_slot, slot));
                replacement_slot.release();
            });
            assert_eq!(write, None);
            assert_slot_released(slot);
            assert_eq!(quarantine_state_for_device(gpu_id, dsn, 1), PM_QUARANTINE_NONE);

            let write = test_with_pci_registers(pci, [], None, || {
                assert_eq!(reserve_boot_slot(pci, gpu_id, dsn, 1).err(), Some(EBUSY));
            });
            assert_eq!(write, None);

            let write = test_with_pci_registers(pci, ga100_hbm_registers(baseline), None, || {
                if dsn == 0 {
                    assert_eq!(reserve_boot_slot(pci, gpu_id, dsn, 1).err(), Some(EBUSY));
                } else {
                    let (recovered, _) = reserve_boot_slot(pci, gpu_id, dsn, 1).unwrap();
                    recovered.release();
                }
            });
            assert_eq!(write, (dsn != 0).then_some((PROFILE_GA100.coeff_write_reg, baseline)));
            reset_slots_for_test();
        }
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        assert_eq!(unsafe { fixture_pci_close(replacement) }, 0);
    }

    #[test]
    fn framebuffer_flush_stops_when_aer_starts_at_the_register_write() {
        use crate::gsp_bringup::{test_with_pci_before_write_hook, test_with_pci_register_writes};

        let _guard = test_quarantine_lock();
        let pci = unsafe { fixture_pci_create() };
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().mem.regs = ga10x_gsp::Regs(pci);
        let flush = 0x7_0000;
        let writes = test_with_pci_register_writes(pci, [(flush, 0)], None, || {
            test_with_pci_before_write_hook(
                pci,
                flush,
                0,
                move || unsafe { fixture_pci_set_aer_recovering(pci, true) },
                || assert_eq!(gpu.get().mem.fb_flush(), Err(EIO)),
            );
        });
        assert!(writes.is_empty());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn full_detached_hbm_tables_bound_retention_and_preserve_baselines() {
        use crate::gsp_bringup::test_with_pci_register_writes;
        use nv_rs_core::gpu::hbm_clock::PROFILE_GA100;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x104;
        let pci = unsafe { fixture_pci_create() };
        let baseline = 0x0001_3c01;
        let capacity = DETACHED_HBM_BASELINES.len() as u64;
        for (index, record) in DETACHED_QUARANTINES.iter().enumerate() {
            record.key.store(0x1000 + index as u64, Ordering::Relaxed);
        }

        for dsn in 1..capacity {
            let (slot, _) = reserve_boot_slot(pci, gpu_id, dsn, 1).unwrap();
            assert!(slot.reserve_hbm_recovery());
            slot.finish_teardown(gpu_id, false, baseline);
            finish_remove(gpu_id);
            assert_slot_released(slot);
        }
        for (index, active) in SLOTS.iter().enumerate().skip(1) {
            active.reserve(pci, gpu_id + index as u32, 1, 1);
            active.publish(gpu_id + index as u32, ACTIVE);
        }
        let (slot, _) = reserve_boot_slot(pci, gpu_id, capacity, 1).unwrap();
        assert!(slot.reserve_hbm_recovery());
        slot.finish_teardown(gpu_id, false, baseline);
        finish_remove(gpu_id);
        assert_slot_released(slot);
        let (replacement, _) = reserve_boot_slot(pci, gpu_id, capacity + 1, 1).unwrap();
        assert!(ptr::eq(replacement, slot));
        assert!(!replacement.reserve_hbm_recovery());
        replacement.finish_teardown(gpu_id, false, 0);

        let writes = test_with_pci_register_writes(pci, ga100_hbm_registers(baseline), None, || {
            let (recovered, _) = reserve_boot_slot(pci, gpu_id, capacity, 1).unwrap();
            assert!(recovered.reserve_hbm_recovery());
            recovered.release();
        });
        assert_eq!(writes, vec![(PROFILE_GA100.coeff_write_reg, baseline)]);
        assert_slot_released(slot);
        reset_slots_for_test();
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    fn assert_slot_released(slot: &Slot) {
        assert_eq!(slot.snapshot().kind(), FREE);
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
        assert_eq!(slot.pending_hbm_baseline.load(Ordering::Relaxed), 0);
        assert_eq!(slot.hbm_recovery.load(Ordering::Relaxed), 0);
        assert_eq!(slot.dsn.load(Ordering::Relaxed), 0);
        assert_eq!(slot.pci_identity.load(Ordering::Relaxed), 0);
        assert_eq!(slot.boot_generation.load(Ordering::Relaxed), 0);
        assert_eq!(slot.pci_token.load(Ordering::Relaxed), 0);
        assert!(!slot.detached_unconfirmed_stop.load(Ordering::Relaxed));
        assert!(!slot.boot_teardown_skipped.load(Ordering::Relaxed));
    }

    #[test]
    fn replacement_boot_and_teardown_preserve_detached_dma_owner() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x105;
        let original = unsafe { fixture_pci_create() };
        let replacement = unsafe { fixture_pci_create() };
        let (old_slot, _) = reserve_boot_slot(original, gpu_id, 11, 1).unwrap();
        retain_dma(old_slot, original, gpu_id);
        finish_remove(gpu_id);
        let old_gpu = old_slot.gpu.load(Ordering::Relaxed);
        assert!(!old_gpu.is_null());

        let (new_slot, _) = reserve_boot_slot(replacement, gpu_id, 22, 1).unwrap();
        assert!(!ptr::eq(old_slot, new_slot));
        assert!(retry_retained_dma(replacement));
        assert_eq!(old_slot.gpu.load(Ordering::Relaxed), old_gpu);
        assert_eq!(unsafe { fixture_pci_close(original) }, EBUSY);

        new_slot.publish(gpu_id, ACTIVE);
        assert_eq!(
            end_with(gpu_id, None, true, |_, _| unreachable!(), |slot, _| {
                assert!(ptr::eq(slot, new_slot));
                retain_dma(slot, replacement, gpu_id);
                Ga10xEndOutcome::Quarantined
            }),
            Ga10xEndOutcome::Quarantined
        );
        finish_remove(gpu_id);
        assert!(retry_retained_dma(replacement));
        assert_slot_released(new_slot);
        assert_eq!(old_slot.gpu.load(Ordering::Relaxed), old_gpu);
        assert_eq!(unsafe { fixture_pci_close(replacement) }, 0);
        assert_eq!(reserve_boot_slot(original, gpu_id, 11, 1).err(), Some(EBUSY));

        for (offset, slot) in SLOTS.iter().enumerate().skip(1) {
            slot.reserve(ptr::without_provenance_mut(offset), gpu_id + offset as u32, 1, 1);
        }
        let other_gpu_id = gpu_id + MAX_GPUS as u32;
        let other_pci = ptr::without_provenance_mut(MAX_GPUS);
        assert_eq!(reserve_boot_slot(other_pci, other_gpu_id, 1, 1).err(), Some(-28));
        assert!(retry_retained_dma(original));
        assert_slot_released(old_slot);
        let (reused, _) = reserve_boot_slot(other_pci, other_gpu_id, 1, 1).unwrap();
        assert!(ptr::eq(reused, old_slot));
        assert_eq!(reserve_boot_slot(original, gpu_id, 11, 1).err(), Some(EBUSY));
        reset_slots_for_test();
        assert_eq!(unsafe { fixture_pci_close(original) }, 0);
    }

    #[test]
    fn ninth_replacement_open_succeeds_after_detached_dma_drains() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x105;
        let mut pci = unsafe { fixture_pci_create() };
        let (mut slot, _) = reserve_boot_slot(pci, gpu_id, 1, 1).unwrap();
        for dsn in 2..=10 {
            retain_dma(slot, pci, gpu_id);
            finish_remove(gpu_id);
            assert_eq!(slot.snapshot().kind(), QUARANTINED_DETACHED);
            assert!(retry_retained_dma(pci));
            assert_slot_released(slot);
            assert_eq!(reserve_boot_slot(pci, gpu_id, dsn - 1, 1).err(), Some(EBUSY));
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);

            pci = unsafe { fixture_pci_create() };
            (slot, _) = reserve_boot_slot(pci, gpu_id, dsn, 1)
                .unwrap_or_else(|err| panic!("replacement open {} failed with {err}", dsn - 1));
        }
        slot.finish_teardown(gpu_id, false, 0);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        SLOTS.iter().for_each(assert_slot_released);
        reset_slots_for_test();
    }

    #[test]
    fn removed_ga10x_lease_drain_reclaims_firmware_and_system_dma() {
        unsafe extern "C" {
            fn fixture_pci_remove(pci: *mut c_void);
            fn fixture_set_dma_pending(pending: bool);
            fn fixture_reap_removed_dma(pci: *mut c_void) -> i32;
            fn fixture_live_dma() -> u32;
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x108;
        for dsn in 1..=MAX_GPUS as u64 + 1 {
            let pci = unsafe { fixture_pci_create() };
            let (slot, generation) = reserve_boot_slot(pci, gpu_id, dsn, 1).unwrap();
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            let g = gpu.get();
            g.gpu_id = gpu_id;
            g.pci = pci;
            g.gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true).into_raw();
            g.sys.open(pci).unwrap();
            g.sys.alloc(4096).unwrap();
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.finish_teardown(gpu_id, true, 0);
            finish_remove(gpu_id);

            assert!(retry_retained_dma(pci));
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_live_dma() }, 2);
            unsafe {
                fixture_pci_remove(pci);
                fixture_set_dma_pending(true);
                assert_eq!(fixture_reap_removed_dma(pci), EBUSY);
                assert_eq!(fixture_live_dma(), 2);
                fixture_set_dma_pending(false);
                assert_eq!(fixture_reap_removed_dma(pci), 2);
                assert_eq!(fixture_live_dma(), 0);
                assert_eq!(fixture_pci_close(pci), 0);
            }
            assert_eq!(reserve_boot_slot(ptr::without_provenance_mut(1), gpu_id, dsn, 1).err(), Some(EBUSY));
        }
        reset_slots_for_test();
    }

    #[test]
    fn repeated_clean_replacement_opens_preserve_detached_boot_refusal() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x108;
        let pci_a = unsafe { fixture_pci_create() };
        let pci_b = ptr::without_provenance_mut(2);
        let (slot, _) = reserve_boot_slot(pci_a, gpu_id, 11, 1).unwrap();
        retain_dma(slot, pci_a, gpu_id);
        assert!(retry_retained_dma(pci_a));
        finish_remove(gpu_id);
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci_a) }, 0);

        for _ in 0..=MAX_GPUS {
            let (replacement, _) = reserve_boot_slot(pci_b, gpu_id, 22, 1).unwrap();
            replacement.finish_teardown(gpu_id, false, 0);
            assert_slot_released(replacement);
        }

        assert_eq!(reserve_boot_slot(pci_b, gpu_id, 11, 1).err(), Some(EBUSY));
        assert_eq!(reserve_boot_slot(pci_b, gpu_id, 0, 1).err(), Some(EBUSY));
        reset_slots_for_test();
    }

    #[test]
    fn pm_retry_admission_uses_the_identity_of_the_rebound_pci_device() {
        use crate::gsp_bringup::nv_rs_gpu_pm_quarantine_state_for_pci;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x10c;
        let original = unsafe { fixture_pci_create() };
        let replacement = unsafe { fixture_pci_create() };
        unsafe {
            fixture_pci_set_dsn(original, 11);
            fixture_pci_set_dsn(replacement, 22);
        }
        let slot = &SLOTS[0];
        slot.reserve(original, gpu_id, 11, pci_identity(original));
        slot.finish_teardown(gpu_id, true, 0);
        finish_remove(gpu_id);
        assert_slot_released(slot);

        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id, original), PM_QUARANTINE_NONE);
        assert_eq!(nv_rs_gpu_pm_quarantine_state_for_pci(gpu_id, original, false), PM_QUARANTINE_PERMANENT);
        assert_eq!(nv_rs_gpu_pm_quarantine_state_for_pci(gpu_id, replacement, false), PM_QUARANTINE_NONE);
        assert_eq!(unsafe { fixture_pci_close(original) }, 0);
        assert_eq!(unsafe { fixture_pci_close(replacement) }, 0);
        reset_slots_for_test();
    }

    #[test]
    fn resume_refuses_detached_unconfirmed_stop_for_the_original_device() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x10b;
        let pci = ptr::without_provenance_mut(1);
        let slot = &SLOTS[0];
        for (dsn, replacement_dsn, replacement_identity) in [(11, 22, 1), (0, 0, 2)] {
            slot.reserve(pci, gpu_id, dsn, 1);
            slot.finish_teardown(gpu_id, true, 0);
            finish_remove(gpu_id);
            assert_slot_released(slot);

            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_NONE);
            assert_eq!(quarantine_state_for_device(gpu_id, dsn, 1), PM_QUARANTINE_PERMANENT);
            assert_eq!(
                quarantine_state_for_device(gpu_id, replacement_dsn, replacement_identity),
                PM_QUARANTINE_NONE
            );
            reset_slots_for_test();
        }
    }

    #[test]
    fn failed_dsn_read_preserves_the_unconfirmed_stop_refusal() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x10b;
        let pci = ptr::without_provenance_mut(1);
        let slot = &SLOTS[0];
        slot.reserve(pci, gpu_id, 11, 1);
        slot.finish_teardown(gpu_id, true, 0);
        finish_remove(gpu_id);
        assert_slot_released(slot);

        assert_eq!(quarantine_state_for_device(gpu_id, 0, 1), PM_QUARANTINE_PERMANENT);
        assert_eq!(reserve_boot_slot(pci, gpu_id, 0, 1).err(), Some(EBUSY));
        reset_slots_for_test();
    }

    #[test]
    fn full_detached_stop_table_allows_replacement_and_hbm_recovery() {
        use crate::gsp_bringup::test_with_pci_register_writes;
        use nv_rs_core::gpu::hbm_clock::PROFILE_GA100;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let stopped_id = 0x10f;
        let gpu_id = 0x110;
        let new_gpu_id = gpu_id + MAX_GPUS as u32;
        let pci = unsafe { fixture_pci_create() };
        let replacement = unsafe { fixture_pci_create() };
        let replugged = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let baseline = 0x0001_3c01;

        slot.reserve(pci, gpu_id, 0, 2);
        slot.finish_teardown(gpu_id, true, 0);
        finish_remove(gpu_id);
        assert_slot_released(slot);
        for dsn in 1..MAX_DETACHED_QUARANTINES as u64 {
            slot.reserve(pci, stopped_id, dsn, 1);
            slot.finish_teardown(stopped_id, true, 0);
            finish_remove(stopped_id);
            assert_slot_released(slot);
        }
        for (other, active) in SLOTS.iter().enumerate().skip(1) {
            let other_id = gpu_id + other as u32;
            active.reserve(ptr::without_provenance_mut(other + 10), other_id, 1, 1);
            active.publish(other_id, ACTIVE);
        }
        slot.reserve(pci, gpu_id, 11, 1);
        assert!(slot.reserve_hbm_recovery());
        slot.finish_teardown(gpu_id, false, baseline);
        finish_remove(gpu_id);

        let writes = test_with_pci_register_writes(replacement, [], None, || {
            let (admitted, _) = reserve_boot_slot(replacement, new_gpu_id, 22, 1).unwrap();
            assert!(ptr::eq(admitted, slot));
            admitted.release();
        });
        assert!(writes.is_empty());
        assert_eq!(quarantine_state_for_device(gpu_id, 11, 1), PM_QUARANTINE_NONE);

        let registers = || ga100_hbm_registers(baseline);
        let writes = test_with_pci_register_writes(replugged, registers(), None, || {
            for (dsn, identity) in [(0, 1), (11, 0)] {
                assert_eq!(reserve_boot_slot(replugged, gpu_id, dsn, identity).err(), Some(EBUSY));
            }
        });
        assert!(writes.is_empty());
        let writes = test_with_pci_register_writes(replugged, [], None, || {
            assert_eq!(reserve_boot_slot(replugged, gpu_id, 11, 1).err(), Some(EBUSY));
        });
        assert!(writes.is_empty());
        let writes =
            test_with_pci_register_writes(replugged, ga100_hbm_registers(0x0001_3d01), None, || {
                assert_eq!(reserve_boot_slot(replugged, gpu_id, 11, 1).err(), Some(EBUSY));
            });
        assert_eq!(writes, vec![(PROFILE_GA100.coeff_write_reg, baseline)]);
        let writes = test_with_pci_register_writes(replugged, registers(), None, || {
            let (recovered, _) = reserve_boot_slot(replugged, gpu_id, 11, 1).unwrap();
            assert!(ptr::eq(recovered, slot));
            recovered.release();
        });
        assert_eq!(writes, vec![(PROFILE_GA100.coeff_write_reg, baseline)]);
        let writes = test_with_pci_register_writes(replugged, [], None, || {
            reserve_boot_slot(replugged, gpu_id, 11, 1).unwrap().0.release();
        });
        assert!(writes.is_empty());
        assert_eq!(quarantine_state_for_device(gpu_id, 0, 2), PM_QUARANTINE_PERMANENT);
        for dsn in 1..MAX_DETACHED_QUARANTINES as u64 {
            assert_eq!(quarantine_state_for_device(stopped_id, dsn, 1), PM_QUARANTINE_PERMANENT);
        }
        reset_slots_for_test();
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        assert_eq!(unsafe { fixture_pci_close(replacement) }, 0);
        assert_eq!(unsafe { fixture_pci_close(replugged) }, 0);
    }

    #[test]
    fn full_detached_stop_table_releases_drained_slot_at_another_address() {
        use crate::gsp_bringup::nv_rs_gpu_pm_quarantine_state_for_pci;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let first_id = 0x109;
        let stopped_id = first_id + 1;
        let clean_id = first_id + MAX_GPUS as u32 + 1;
        let pci = ptr::without_provenance_mut(1);
        let stopped = unsafe { fixture_pci_create() };
        unsafe { fixture_pci_set_dsn(stopped, 11) };
        let identity = pci_identity(stopped);

        for dsn in 1..=MAX_DETACHED_QUARANTINES as u64 {
            let (slot, _) = reserve_boot_slot(pci, first_id, dsn, 1).unwrap();
            slot.finish_teardown(first_id, true, 0);
            finish_remove(first_id);
            assert_slot_released(slot);
        }
        let (slot, _) = reserve_boot_slot(stopped, stopped_id, 11, identity).unwrap();
        retain_dma(slot, stopped, stopped_id);
        finish_remove(stopped_id);
        assert_eq!(unsafe { fixture_pci_close(stopped) }, EBUSY);
        for offset in 1..MAX_GPUS {
            reserve_boot_slot(pci, stopped_id + offset as u32, 1, 1).unwrap();
        }
        assert_eq!(reserve_boot_slot(pci, clean_id, 1, 1).err(), Some(-28));
        assert_eq!(reserve_boot_slot(stopped, stopped_id, 11, identity).err(), Some(EBUSY));

        assert!(retry_retained_dma(stopped));
        assert_slot_released(slot);
        let (clean, _) = reserve_boot_slot(pci, clean_id, 1, 1).unwrap();
        assert!(ptr::eq(clean, slot));
        assert_eq!(reserve_boot_slot(stopped, stopped_id, 11, identity).err(), Some(EBUSY));
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state_for_pci(stopped_id, stopped, false),
            PM_QUARANTINE_PERMANENT
        );
        clean.release();
        reserve_boot_slot(pci, stopped_id, 22, identity).unwrap().0.release();
        assert_eq!(reserve_boot_slot(pci, first_id, 1, 1).err(), Some(EBUSY));
        assert_eq!(unsafe { fixture_pci_close(stopped) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn pm_retry_drains_ga10x_dma_but_refuses_resume_until_remove() {
        use crate::gsp_bringup::nv_rs_gpu_pm_retry_retained_cleanup;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x106;

        for (drain_before_remove, dsn) in [(true, 11), (false, 22)] {
            let pci = unsafe { fixture_pci_create() };
            slot.reserve(pci, gpu_id, dsn, 1);
            retain_dma(slot, pci, gpu_id);
            assert_eq!(unsafe { fixture_pci_close(pci) }, EBUSY);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()),
                PM_QUARANTINE_PERMANENT
            );

            if drain_before_remove {
                assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(gpu_id, pci), EIO);
                assert!(slot.gpu.load(Ordering::Relaxed).is_null());
                assert_eq!(
                    nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()),
                    PM_QUARANTINE_PERMANENT
                );
            }
            finish_remove(gpu_id);
            let expected = if drain_before_remove {
                FREE
            } else {
                QUARANTINED_DETACHED
            };
            assert_eq!(slot.snapshot().kind(), expected);
            assert!(retry_retained_dma(pci));
            assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()), PM_QUARANTINE_NONE);
            assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(gpu_id, pci), 0);
            assert_eq!(reserve_boot_slot(pci, gpu_id, dsn, 1).err(), Some(EBUSY));
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            assert_slot_released(slot);
        }
        reset_slots_for_test();
    }

    #[test]
    fn end_all_drains_retained_dma_from_detached_slots() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x107;
        let pci = unsafe { fixture_pci_create() };
        slot.reserve(pci, gpu_id, 11, 1);
        retain_dma(slot, pci, gpu_id);
        finish_remove(gpu_id);
        assert_eq!(slot.snapshot().kind(), QUARANTINED_DETACHED);
        assert_eq!(unsafe { fixture_pci_close(pci) }, EBUSY);

        end_all();

        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        assert_slot_released(slot);
        reset_slots_for_test();
    }

    #[test]
    fn end_retries_the_ga100_baseline_through_the_checked_coefficient_writer() {
        use crate::gsp_bringup::{test_clear_pci_suspend_revoked, test_with_pci_registers};
        use nv_rs_core::gpu::hbm_clock::{GA100_HBMPLL_PLM, PROFILE_GA100};

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x0001_0001;
        let pci = unsafe { fixture_pci_create() };
        let baseline = 0x0001_3c01;
        slot.reserve(pci, gpu_id, 1, 1);
        slot.finish_teardown(gpu_id, false, baseline);
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.snapshot().kind(), QUARANTINED);
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_NONE);
        let writes = test_with_pci_registers(
            pci,
            ga100_hbm_registers(baseline),
            Some(GA100_HBMPLL_PLM),
            || {
                assert_eq!(end(gpu_id, false), Err(EIO));
                test_clear_pci_suspend_revoked(pci);
            },
        );
        assert_eq!(writes, None);
        assert_eq!(slot.snapshot().kind(), QUARANTINED);
        let write = test_with_pci_registers(pci, ga100_hbm_registers(baseline), None, || {
            assert_eq!(end(gpu_id, false), Ok(()));
        });
        assert_eq!(write, Some((PROFILE_GA100.coeff_write_reg, baseline)));
        assert_eq!(slot.snapshot().kind(), FREE);
        reset_slots_for_test();
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn ga10x_end_propagates_unrestored_hbm_baseline_failure() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0003_001fu32;
        SLOTS[2].finish_teardown(gpu_id, false, 0x0001_003c);

        // HBM-only quarantine is not DMA-leaked, so DMA quarantine stays NONE,
        // while end() still reports Err(EIO) because baseline restore could not complete.
        assert!(!dma_quarantined(gpu_id));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()), PM_QUARANTINE_NONE);
        assert_eq!(end(gpu_id, false), Err(EIO));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn revoked_active_end_retains_the_hbm_baseline_without_bar0_writes() {
        use crate::gsp_bringup::{
            test_clear_pci_suspend_revoked, test_revoke_pci_for_suspend, test_with_pci_register_writes,
        };

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x10c;
        let baseline = 0x0001_3c01;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        slot.reserve(pci, gpu_id, 11, 1);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, baseline).into_raw();
        slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
        slot.publish(gpu_id, ACTIVE);

        test_revoke_pci_for_suspend(pci);
        let writes = test_with_pci_register_writes(pci, ga100_hbm_registers(baseline), None, || {
            assert_eq!(end(gpu_id, false), Err(EIO));
        });
        test_clear_pci_suspend_revoked(pci);
        assert!(writes.is_empty());
        assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
        assert_eq!(slot.pending_hbm_baseline.load(Ordering::Relaxed), baseline);

        finish_remove(gpu_id);
        assert_slot_released(slot);
        assert_eq!(detached_unconfirmed_hbm_baseline(gpu_id, 11, 1), Some(baseline));
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
    }

    #[test]
    fn drained_detached_permanent_quarantine_preserves_pending_hbm_baseline() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x10a;
        let baseline = 0x0001_3c01;
        let pci_a = unsafe { fixture_pci_create() };
        let pci_b = ptr::without_provenance_mut(2);
        let slot = &SLOTS[0];
        slot.reserve(pci_a, gpu_id, 11, 1);

        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci_a;
        gpu.get().sys.open(pci_a).unwrap();
        slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
        slot.finish_teardown(gpu_id, true, baseline);

        assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
        assert!(retry_retained_dma(pci_a));
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());

        finish_remove(gpu_id);
        assert_slot_released(slot);
        assert_eq!(detached_unconfirmed_hbm_baseline(gpu_id, 11, 1), Some(baseline));

        // Even with seven other GPU slots active, a replacement device with a different DSN
        // reuses the reclaimed eighth slot while the original card remains blocked and its HBM
        // baseline stays preserved in detached recovery storage.
        for other in 1..MAX_GPUS {
            SLOTS[other].reserve(ptr::without_provenance_mut(other + 10), gpu_id + other as u32, 100 + other as u64, 1);
        }
        let (replacement, _) = reserve_boot_slot(pci_b, gpu_id, 22, 1).unwrap();
        assert_eq!(replacement as *const Slot, slot as *const Slot);
        replacement.finish_teardown(gpu_id, false, 0);
        assert_eq!(reserve_boot_slot(pci_a, gpu_id, 11, 1).err(), Some(EBUSY));
        assert_eq!(detached_unconfirmed_hbm_baseline(gpu_id, 11, 1), Some(baseline));

        assert_eq!(unsafe { fixture_pci_close(pci_a) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn removing_during_boot_unloads_healthy_gpu_and_frees_slot() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x10d;
        let dsn = 11u64;
        for (rm, expected_ret, can_rearm) in [
            (Ok(()), EIO, true),
            (Err(BootRmError::OrderlyRemoval), EIO, true),
            (Err(BootRmError::Setup(ENOMEM)), ENOMEM, true),
        ] {
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, dsn, 1);
            assert!(!gmc_tried_before(gpu_id, dsn, 1));
            assert!(gmc_tried_before(gpu_id, dsn, 1));

            // Removal reaches `ga10x::end(gpu_id, true)` while `boot()` is in flight, marking the
            // healthy device's slot `BOOTING_LOST` without blocking under `nv_rs_rmapi_lock`.
            assert_eq!(end(gpu_id, true), Err(EIO));
            assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_BOOT_IN_PROGRESS);

            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true)
                    .into_raw();

            let gsp_base = 0x11_0000u32;
            let sec2_base = 0x84_0000u32;
            let regs = [
                (0, 0x1700_00a1),
                (0x1f_a828, 0),
                (gsp_base + 0x3c0, 0),
                (gsp_base + 0x10c, 0),
                (sec2_base + 0x3c0, 0),
                (sec2_base + 0x10c, 0),
            ];
            let mut ret = 0;
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                ret = slot.retire_lost_boot(gpu, gpu_id, 0, rm, None);
            });
            assert_eq!(ret, expected_ret);

            // Clean teardown unloaded GSP/SEC2 falcons, cleared sysmem flush, released the slot to
            // FREE with no quarantine, re-armed GMC, and closed all DMA leases cleanly.
            assert!(writes.contains(&(gsp_base + 0x3c0, 1)));
            assert!(writes.contains(&(sec2_base + 0x3c0, 1)));
            assert!(writes.contains(&(0x10_0c10, 0)));
            assert_slot_released(slot);
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_NONE);
            assert_eq!(quarantine_state_for_device(gpu_id, dsn, 1), PM_QUARANTINE_NONE);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id, ptr::null_mut()), PM_QUARANTINE_NONE);
            assert_eq!(gmc_tried_before(gpu_id, dsn, 1), !can_rearm);
            gmc_rearm(gpu_id, dsn, 1);

            // Subsequent `finish_remove` / re-open must find the slot clean and usable.
            finish_remove(gpu_id);
            let (reopened, _) = reserve_boot_slot(pci, gpu_id, dsn, 1).unwrap();
            reopened.release();
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn post_launch_eio_retains_gmc_retry_record_on_removal_while_clean_cancel_rearms() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x110;
        let gsp_base = 0x11_0000u32;
        let sec2_base = 0x84_0000u32;
        let regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (gsp_base + 0x3c0, 0),
            (gsp_base + 0x10c, 0),
            (sec2_base + 0x3c0, 0),
            (sec2_base + 0x10c, 0),
        ];

        // 1. Post-launch failure (`EIO` from scrubber/RPC failure, NOT cancellation) followed by
        // `end(gpu_id, true)` setting `BOOTING_LOST` before completion under `publish_guard`:
        // `cancelled_cleanly` stays false and the GMC retry record MUST be retained.
        let dsn_failed = 41u64;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, dsn_failed, 1);
        assert!(!gmc_tried_before(gpu_id, dsn_failed, 1));
        assert!(gmc_tried_before(gpu_id, dsn_failed, 1));

        let gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true);
        let mut failed = None;
        test_with_pci_register_writes(pci, regs, None, || {
            failed = Some(ga10x_gsp::finish_boot_failure(gsp, pci, 0, EIO));
        });
        let failed = failed.unwrap();
        assert_eq!(failed.error, EIO);
        assert!(failed.launch_reached);
        assert!(!failed.dma_leaked);
        assert_eq!(failed.pending_hbm, 0);
        assert!(!failed.cancellation_requested);
        assert!(!failed.cancelled_cleanly);

        // Concurrent removal marks the slot `BOOTING_LOST` before `publish_guard` completes.
        assert_eq!(end(gpu_id, true), Err(EIO));
        assert_eq!(slot.snapshot().kind(), BOOTING_LOST);

        let firmware_started =
            failed.launch_reached || failed.dma_leaked;
        assert_eq!(
            finish_boot_failure(
                slot,
                pci,
                gpu_id,
                dsn_failed,
                1,
                0,
                firmware_started,
                failed.error,
                failed.dma_leaked,
                failed.pending_hbm,
                failed.cancellation_requested,
                failed.cancelled_cleanly,
            ),
            EIO
        );
        assert_slot_released(slot);
        assert!(gmc_tried_before(gpu_id, dsn_failed, 1));
        gmc_rearm(gpu_id, dsn_failed, 1);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();

        // 2. Post-launch `with_live_boot` inner failure (`EIO` from `launch()` while `BOOTING`),
        // followed by `end(gpu_id, true)` before `finish_boot_failure`: still NOT a cancellation,
        // so GMC retry record MUST be retained.
        let dsn_launch_err = 44u64;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, dsn_launch_err, 1);
        assert!(!gmc_tried_before(gpu_id, dsn_launch_err, 1));
        assert!(gmc_tried_before(gpu_id, dsn_launch_err, 1));

        let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true);
        assert_eq!(gsp.get().test_with_live_boot(|| Err(EIO)), Err(EIO));
        assert_eq!(end(gpu_id, true), Err(EIO));
        assert_eq!(slot.snapshot().kind(), BOOTING_LOST);

        let mut failed = None;
        test_with_pci_register_writes(pci, regs, None, || {
            failed = Some(ga10x_gsp::finish_boot_failure(gsp, pci, 0, EIO));
        });
        let failed = failed.unwrap();
        assert!(!failed.cancellation_requested);
        assert!(!failed.cancelled_cleanly);
        assert_eq!(
            finish_boot_failure(
                slot,
                pci,
                gpu_id,
                dsn_launch_err,
                1,
                0,
                true,
                failed.error,
                failed.dma_leaked,
                failed.pending_hbm,
                failed.cancellation_requested,
                failed.cancelled_cleanly,
            ),
            EIO
        );
        assert_slot_released(slot);
        assert!(gmc_tried_before(gpu_id, dsn_launch_err, 1));
        gmc_rearm(gpu_id, dsn_launch_err, 1);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();

        // 3. Explicit clean cancellation detected by `is_boot_cancelled` / `with_live_boot`
        // followed by clean teardown (`dma_closed == true`): `cancelled_cleanly` is true and
        // GMC MUST be re-armed so the card remains retryable.
        for use_with_live_boot in [false, true] {
            let dsn_cancel = 42 + u64::from(use_with_live_boot);
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, dsn_cancel, 1);
            assert!(!gmc_tried_before(gpu_id, dsn_cancel, 1));
            assert!(gmc_tried_before(gpu_id, dsn_cancel, 1));

            let mut gsp =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true);
            assert_eq!(end(gpu_id, true), Err(EIO));
            assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
            if use_with_live_boot {
                assert_eq!(gsp.get().test_with_live_boot(|| Ok(())), Err(EIO));
            } else {
                assert!(gsp.get().test_trigger_boot_cancelled());
            }

            let mut failed = None;
            test_with_pci_register_writes(pci, regs, None, || {
                failed = Some(ga10x_gsp::finish_boot_failure(gsp, pci, 0, EIO));
            });
            let failed = failed.unwrap();
            assert_eq!(failed.error, EIO);
            assert!(failed.launch_reached);
            assert!(!failed.dma_leaked);
            assert_eq!(failed.pending_hbm, 0);
            assert!(failed.cancellation_requested);
            assert!(failed.cancelled_cleanly);

            let firmware_started =
                failed.launch_reached || failed.dma_leaked;
            assert_eq!(
                finish_boot_failure(
                    slot,
                    pci,
                    gpu_id,
                    dsn_cancel,
                    1,
                    0,
                    firmware_started,
                    failed.error,
                    failed.dma_leaked,
                    failed.pending_hbm,
                    failed.cancellation_requested,
                    failed.cancelled_cleanly,
                ),
                EIO
            );
            assert_slot_released(slot);
            assert!(!gmc_tried_before(gpu_id, dsn_cancel, 1));
            gmc_rearm(gpu_id, dsn_cancel, 1);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
        }

        // 4. Clean inner cancellation (`failed.error == EIO`, `cancellation_requested == true`,
        // `cancelled_cleanly == true`) that becomes unclean before `publish_guard` (suspend DMA
        // revocation, device removal, or suspend teardown skipped) MUST return `ENODEV` and retain
        // the GMC retry record.
        {
            use crate::gsp_bringup::{
                test_clear_pci_removed, test_clear_pci_suspend_revoked, test_mark_pci_removed,
                test_revoke_pci_for_suspend,
            };

            #[derive(Clone, Copy)]
            enum LateUnclean {
                Revoked,
                Removed,
                SuspendSkipped,
            }

            for (idx, cause) in [
                LateUnclean::Revoked,
                LateUnclean::Removed,
                LateUnclean::SuspendSkipped,
            ]
            .into_iter()
            .enumerate()
            {
                let dsn_late = 45 + idx as u64;
                let pci = unsafe { fixture_pci_create() };
                let slot = &SLOTS[0];
                let generation = slot.reserve(pci, gpu_id, dsn_late, 1);
                assert!(!gmc_tried_before(gpu_id, dsn_late, 1));
                assert!(gmc_tried_before(gpu_id, dsn_late, 1));

                let mut gsp =
                    Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true);
                assert_eq!(end(gpu_id, true), Err(EIO));
                assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
                assert!(gsp.get().test_trigger_boot_cancelled());

                let mut failed = None;
                test_with_pci_register_writes(pci, regs, None, || {
                    failed = Some(ga10x_gsp::finish_boot_failure(gsp, pci, 0, EIO));
                });
                let failed = failed.unwrap();
                assert_eq!(failed.error, EIO);
                assert!(failed.launch_reached);
                assert!(!failed.dma_leaked);
                assert_eq!(failed.pending_hbm, 0);
                assert!(failed.cancellation_requested);
                assert!(failed.cancelled_cleanly);

                match cause {
                    LateUnclean::Revoked => test_revoke_pci_for_suspend(pci),
                    LateUnclean::Removed => test_mark_pci_removed(pci),
                    LateUnclean::SuspendSkipped => nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id),
                }

                let firmware_started =
                    failed.launch_reached || failed.dma_leaked;
                assert_eq!(
                    finish_boot_failure(
                        slot,
                        pci,
                        gpu_id,
                        dsn_late,
                        1,
                        0,
                        firmware_started,
                        failed.error,
                        failed.dma_leaked,
                        failed.pending_hbm,
                        failed.cancellation_requested,
                        failed.cancelled_cleanly,
                    ),
                    ENODEV
                );
                match cause {
                    LateUnclean::Revoked => test_clear_pci_suspend_revoked(pci),
                    LateUnclean::Removed => test_clear_pci_removed(pci),
                    LateUnclean::SuspendSkipped => {}
                }
                assert_slot_released(slot);
                assert!(gmc_tried_before(gpu_id, dsn_late, 1));
                gmc_rearm(gpu_id, dsn_late, 1);
                assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
                reset_slots_for_test();
            }
        }
        reset_native_quarantine_for_test();
    }

    #[test]
    fn retire_lost_boot_quarantines_removed_revoked_and_skipped_boots() {
        use crate::gsp_bringup::{
            test_clear_pci_removed, test_clear_pci_suspend_revoked, test_mark_pci_removed,
            test_revoke_pci_for_suspend, test_with_pci_register_writes,
        };

        #[derive(Clone, Copy)]
        enum Cause {
            Removed,
            Revoked,
            SuspendSkipped,
        }

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x10f;
        let baseline = 0x0001_3c01;
        let gsp_base = 0x11_0000u32;
        let sec2_base = 0x84_0000u32;
        let regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (gsp_base + 0x3c0, 0),
            (gsp_base + 0x10c, 0),
            (sec2_base + 0x3c0, 0),
            (sec2_base + 0x10c, 0),
        ];

        for (idx, cause) in [Cause::Removed, Cause::Revoked, Cause::SuspendSkipped]
            .into_iter()
            .enumerate()
        {
            let dsn = 30 + idx as u64;
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, dsn, 1);

            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp = Ga10xGsp::test_booted_state_for_unload(
                pci, gpu_id, generation, false, baseline, false,
            )
            .into_raw();

            match cause {
                Cause::Removed => {
                    assert_eq!(end(gpu_id, true), Err(EIO));
                    test_mark_pci_removed(pci);
                }
                Cause::Revoked => {
                    assert_eq!(end(gpu_id, true), Err(EIO));
                    test_revoke_pci_for_suspend(pci);
                }
                Cause::SuspendSkipped => {
                    nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
                }
            }
            assert_eq!(slot.snapshot().kind(), BOOTING_LOST);

            let mut ret = 0;
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                ret = slot.retire_lost_boot(gpu, gpu_id, 0, Ok(()), None);
            });
            assert_eq!(ret, ENODEV);
            match cause {
                Cause::Removed => test_clear_pci_removed(pci),
                Cause::Revoked => test_clear_pci_suspend_revoked(pci),
                Cause::SuspendSkipped => {}
            }

            // Must skip hardware unload and enter permanent quarantine with saved HBM baseline.
            assert!(writes.is_empty());
            assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
            assert_eq!(slot.pending_hbm_baseline.load(Ordering::Relaxed), baseline);

            finish_remove(gpu_id);
            assert!(retry_retained_dma(pci));
            assert_slot_released(slot);
            assert_eq!(
                detached_unconfirmed_hbm_baseline(gpu_id, dsn, 1),
                Some(baseline)
            );
            assert_eq!(
                quarantine_state_for_device(gpu_id, dsn, 1),
                PM_QUARANTINE_PERMANENT
            );
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
        }
        reset_native_quarantine_for_test();
    }

    #[test]
    fn quarantine_refuses_new_boots_but_retires_launched_boots() {
        use crate::gsp_bringup::{
            gsp_dma_quarantined, test_with_pci_register_writes,
        };

        let _guard = test_quarantine_lock();
        let gpu_id = 0x112;
        for (scrub, result, state) in [(0, EIO, FREE), (6, ENODEV, QUARANTINED_PERMANENT)] {
            reset_native_quarantine_for_test();
            reset_slots_for_test();
            let pci = unsafe { fixture_pci_create() };
            let (slot, generation) = reserve_boot_slot(pci, gpu_id, 1, 1).unwrap();
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true)
                    .into_raw();

            assert!(!gsp_dma_quarantined(gpu_id, 1, 1));
            GspStopReservation::new(gpu_id, 1, 1).unwrap().publish(0);
            assert!(gsp_dma_quarantined(gpu_id, 1, 1));
            assert_eq!(reserve_boot_slot(pci, gpu_id, 1, 1).err(), Some(EBUSY));

            let regs = [
                (0, 0x1700_00a1),
                (0x1f_a828, 0),
                (0x11_03c0, 0),
                (0x11_010c, scrub),
                (0x84_03c0, 0),
                (0x84_010c, 0),
            ];
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                assert_eq!(slot.retire_lost_boot(gpu, gpu_id, 0, Ok(()), None), result);
            });
            assert!(writes.contains(&(0x11_03c0, 1)));
            assert_eq!(slot.snapshot().kind(), state);
            finish_remove(gpu_id);
            assert!(retry_retained_dma(pci));
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, u32::from(scrub != 0));
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn retire_lost_boot_returns_enodev_when_teardown_quarantines_slot() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x112;
        let gsp_base = 0x11_0000u32;
        let sec2_base = 0x84_0000u32;

        // 1. DMA leak during teardown (GSP scrub stalls) leaves the slot QUARANTINED_PERMANENT
        // and must return ENODEV.
        let dsn_dma_leak = 51u64;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, dsn_dma_leak, 1);
        assert_eq!(end(gpu_id, true), Err(EIO));
        assert_eq!(slot.snapshot().kind(), BOOTING_LOST);

        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().gsp =
            Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, false)
                .into_raw();

        let dma_leak_regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (gsp_base + 0x3c0, 0),
            (gsp_base + 0x10c, 0x6),
            (sec2_base + 0x3c0, 0),
            (sec2_base + 0x10c, 0),
        ];
        let mut ret = 0;
        test_with_pci_register_writes(pci, dma_leak_regs, None, || {
            ret = slot.retire_lost_boot(gpu, gpu_id, 0, Ok(()), None);
        });
        assert_eq!(ret, ENODEV);
        assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
        finish_remove(gpu_id);
        assert!(retry_retained_dma(pci));
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();

        // 2. Unrestored pending HBM baseline after clean DMA quiesce leaves the slot QUARANTINED
        // and must return ENODEV.
        let dsn_hbm = 52u64;
        let baseline = 0x0001_3c01;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, dsn_hbm, 1);
        assert!(!gmc_tried_before(gpu_id, dsn_hbm, 1));
        assert_eq!(end(gpu_id, true), Err(EIO));
        assert_eq!(slot.snapshot().kind(), BOOTING_LOST);

        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().gsp =
            Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, baseline, true)
                .into_raw();

        let hbm_fail_regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (gsp_base + 0x3c0, 0),
            (gsp_base + 0x10c, 0),
            (sec2_base + 0x3c0, 0),
            (sec2_base + 0x10c, 0),
        ];
        let mut ret = 0;
        test_with_pci_register_writes(pci, hbm_fail_regs, None, || {
            ret = slot.retire_lost_boot(gpu, gpu_id, 0, Ok(()), None);
        });
        assert_eq!(ret, ENODEV);
        assert_eq!(slot.snapshot().kind(), QUARANTINED);
        assert_eq!(slot.pending_hbm_baseline.load(Ordering::Relaxed), baseline);
        test_with_pci_register_writes(pci, [], None, || {
            assert_eq!(reserve_boot_slot(pci, gpu_id, dsn_hbm, 1).err(), Some(EBUSY));
        });
        test_with_pci_register_writes(pci, ga100_hbm_registers(baseline), None, || {
            let (recovered, _) = reserve_boot_slot(pci, gpu_id, dsn_hbm, 1).unwrap();
            assert!(ptr::eq(recovered, slot));
            assert!(!gmc_tried_before(gpu_id, dsn_hbm, 1));
            recovered.release();
        });
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn gmc_retry_record_distinguishes_replacement_by_pci_identity_when_dsn_zero() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x113;
        let id_a = 0x10de_2204_0001_a100u64;
        let id_b = 0x10de_2684_0002_a100u64;

        // First boot attempt by card A (DSN 0, identity id_a) records the attempt.
        assert!(!gmc_tried_before(gpu_id, 0, id_a));
        // Same card A and ambiguous (0, 0) are refused.
        assert!(gmc_tried_before(gpu_id, 0, id_a));
        assert!(gmc_tried_before(gpu_id, 0, 0));

        // Replacement card B at the same BDF with DSN 0 and a different PCI identity is NOT refused.
        assert!(!gmc_tried_before(gpu_id, 0, id_b));
        // Both card A and card B are now recorded and refused on immediate retry.
        assert!(gmc_tried_before(gpu_id, 0, id_a));
        assert!(gmc_tried_before(gpu_id, 0, id_b));

        // Clean stop of replacement card B clears only card B's record; card A and ambiguous (0, 0) stay refused.
        gmc_rearm(gpu_id, 0, id_b);
        assert!(gmc_tried_before(gpu_id, 0, id_a));
        assert!(gmc_tried_before(gpu_id, 0, 0));
        assert!(!gmc_tried_before(gpu_id, 0, id_b));

        // Rearm for card A does not clear card B's record; rearm for card B clears it.
        gmc_rearm(gpu_id, 0, id_a);
        assert!(gmc_tried_before(gpu_id, 0, id_b));
        gmc_rearm(gpu_id, 0, id_b);
        assert!(!gmc_tried_before(gpu_id, 0, id_b));
        gmc_rearm(gpu_id, 0, id_b);

        // Ambiguous (0, 0) stays refused until rearmed for (0, 0).
        assert!(!gmc_tried_before(gpu_id, 0, 0));
        assert!(gmc_tried_before(gpu_id, 0, 0));
        gmc_rearm(gpu_id, 0, 0);
        assert!(!gmc_tried_before(gpu_id, 0, 0));
        gmc_rearm(gpu_id, 0, 0);

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn gmc_retry_record_admits_replacement_past_32_failed_cards_and_keeps_old_refusals() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x114;
        let id = 0x10de_2684_0001_a100u64;
        // 32 distinct GMC cards at the same BDF fail after launch and leave active attempt records.
        for dsn in 1u64..=32 {
            assert!(!gmc_tried_before(gpu_id, dsn, id));
            assert!(gmc_tried_before(gpu_id, dsn, id));
        }

        // A 33rd card with a different valid DSN at the same BDF must still be admitted,
        // while every earlier failed card remains refused.
        let replacement_dsn = 33u64;
        assert!(!gmc_tried_before(gpu_id, replacement_dsn, id));
        assert!(gmc_tried_before(gpu_id, replacement_dsn, id));
        for old_dsn in 1u64..=32 {
            assert!(gmc_tried_before(gpu_id, old_dsn, id));
        }

        // Clean stop of the 33rd card re-arms only the 33rd card and leaves old refusals intact.
        gmc_rearm(gpu_id, replacement_dsn, id);
        assert!(gmc_tried_before(gpu_id, 1, id));
        assert!(gmc_tried_before(gpu_id, 32, id));
        assert!(!gmc_tried_before(gpu_id, replacement_dsn, id));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn direct_level9_open_tears_down_self_booted_slot_while_leaving_runtime_slot_alive() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x114;
        let gsp_base = 0x11_0000u32;
        let sec2_base = 0x84_0000u32;
        let regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (gsp_base + 0x3c0, 0),
            (gsp_base + 0x10c, 0),
            (sec2_base + 0x3c0, 0),
            (sec2_base + 0x10c, 0),
        ];

        // 1. Direct level-9 open (not on runtime kthread) boots its own slot, checks park
        // (returning immediately), and tears down its self-booted slot before returning.
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let mut parked = false;
        let mut open_res = Err(EIO);
        let writes = test_with_pci_register_writes(pci, regs, None, || {
            open_res = open_with(
                pci,
                gpu_id,
                9,
                || {
                    let generation = slot.reserve(pci, gpu_id, 61, 1);
                    let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
                    gpu.get().gpu_id = gpu_id;
                    gpu.get().pci = pci;
                    gpu.get().gsp = Ga10xGsp::test_booted_state_for_unload(
                        pci, gpu_id, generation, false, 0, true,
                    )
                    .into_raw();
                    assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));
                    Ok(generation)
                },
                |_, _, _| Ok(true),
                |_| {},
                || false,
                || {
                    parked = true;
                    0
                },
                |_, _| true,
            );
        });
        assert_eq!(open_res, Ok(()));
        assert!(parked);
        assert!(writes.contains(&(gsp_base + 0x3c0, 1)));
        assert!(writes.contains(&(sec2_base + 0x3c0, 1)));
        assert!(writes.contains(&(0x10_0c10, 0)));
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();

        // 2. Concurrent diagnostic open at level >= 9 joining an already-ACTIVE runtime-kthread
        // session (self_booted == false, !is_runtime_kthread) must NOT tear down the live slot.
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, 62, 1);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().gsp =
            Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true)
                .into_raw();
        assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));

        let mut booted_again = false;
        let mut parked_again = false;
        let concurrent_res = open_with(
            pci,
            gpu_id,
            9,
            || {
                booted_again = true;
                Ok(generation)
            },
            |_, _, _| Ok(true),
            |_| {},
            || false,
            || {
                parked_again = true;
                0
            },
            |_, _| true,
        );
        assert_eq!(concurrent_res, Ok(()));
        assert!(!booted_again);
        assert!(!parked_again);
        assert_eq!(slot.snapshot().0, pack_slot_state(ACTIVE, gpu_id));

        test_with_pci_register_writes(pci, regs, None, || {
            assert_eq!(end(gpu_id, true), Ok(()));
        });
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn level8_diagnostic_open_rechecks_aer_after_facts_publication() {

        let _guard = test_quarantine_lock();
        let pci = unsafe { fixture_pci_create() };
        for (published, recovering, expected) in [(false, false, Ok(())), (true, true, Err(EIO))] {
            let result = open_with(
                pci,
                0x105,
                8,
                || Ok(1),
                |_, _, _| Ok(published),
                |pci| unsafe { fixture_pci_set_aer_recovering(pci, recovering) },
                || false,
                || panic!("direct open never parks"),
                |_, _| true,
            );
            assert!(!crate::gsp_bringup::pci_is_suspend_dma_revoked(pci));
            assert_eq!(result, expected);
        }
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn aer_refuses_active_boot_publication_and_retires_without_dma() {
        use crate::gsp_bringup::{test_with_pci_read_hook, test_with_pci_register_writes};
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;


        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let pci = unsafe { fixture_pci_create() };
        let gpu_id = 0x114;
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, 61, 1);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true);
        gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
        gpu.get().gsp = gsp.into_raw();

        unsafe { fixture_pci_set_aer_recovering(pci, true) };
        assert!(!slot.publish_booted(gpu.get(), pci, gpu_id, 0));
        assert!(active_slot(pci, gpu_id).is_none());
        assert_eq!(slot.snapshot().kind(), BOOTING);
        let mailbox = 0x11_0040;
        let regs = [(0, 0x1b00_00a1), (0x11_1388, 0x10), (mailbox, 0x8000_0000)];
        let writes = test_with_pci_register_writes(pci, regs, None, || {
            test_with_pci_read_hook(
                pci, mailbox, 1,
                || panic!("AER must not poll the unload RPC mailbox"),
                || assert_eq!(slot.retire_lost_boot(gpu, gpu_id, 0, Ok(()), None), EIO),
            );
        });
        assert_eq!(writes, [(0x008a_1d5c, 0), (0x008a_1d58, 0)]);
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
    }

    #[test]
    fn direct_open_fails_if_facts_publication_was_refused() {
        let _guard = test_quarantine_lock();
        let revoked = std::cell::Cell::new(true);
        let res = open_with(
            ptr::null_mut(),
            0x105,
            8,
            || Ok(1),
            |_, _, _| if revoked.get() { Err(EIO) } else { Ok(true) },
            |_| revoked.set(false),
            || false,
            || panic!("direct open never parks"),
            |_, _| true,
        );
        assert!(!revoked.get());
        assert_eq!(res, Err(EIO));
    }

    #[test]
    fn level9_open_tears_down_when_facts_publication_fails() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x114;
        let slot = &SLOTS[0];
        let regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (0x11_03c0, 0),
            (0x11_010c, 0),
            (0x84_03c0, 0),
            (0x84_010c, 0),
        ];

        for (worker, publication, expected) in [(false, Err(EINVAL), EINVAL), (true, Ok(false), ENODEV)] {
            let pci = unsafe { fixture_pci_create() };
            let start = || {
                let generation = slot.reserve(pci, gpu_id, 61, 1);
                let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
                gpu.get().gpu_id = gpu_id;
                gpu.get().pci = pci;
                gpu.get().gsp =
                    Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true)
                        .into_raw();
                assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));
                generation
            };
            if worker {
                start();
            }
            let mut parked = false;
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                let result = open_with(
                    pci,
                    gpu_id,
                    9,
                    || {
                        assert!(!worker);
                        Ok(start())
                    },
                    |_, _, _| publication,
                    |_| {},
                    || worker,
                    || {
                        parked = true;
                        0
                    },
                    |_, _| true,
                );
                assert_eq!(result, Err(expected));
            });
            assert!(!parked);
            assert!(writes.contains(&(0x11_03c0, 1)));
            assert!(writes.contains(&(0x84_03c0, 1)));
            assert!(writes.contains(&(0x10_0c10, 0)));
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }
        reset_slots_for_test();
    }

    #[test]
    fn direct_level9_open_accepts_unlisted_rmapi_facts_when_operational_and_clean() {
        use crate::gsp_bringup::test_with_pci_register_writes;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x115;
        let slot = &SLOTS[0];
        let clean_regs = [
            (0, 0x1700_00a1),
            (0x1f_a828, 0),
            (0x11_03c0, 0),
            (0x11_010c, 0),
            (0x84_03c0, 0),
            (0x84_010c, 0),
        ];

        // 1. Direct level-9 open with Ok(false) from facts publication (e.g. GPU omitted from
        // RMAPI inventory) succeeds when the operational PCI check and teardown both succeed,
        // and propagates an operational PCI check failure (park_err < 0) or teardown failure.
        for (park_rc, clean_teardown, expected) in [
            (0, true, Ok(())),
            (EIO, true, Err(EIO)),
            (0, false, Err(EIO)),
        ] {
            let pci = unsafe { fixture_pci_create() };
            let mut parked = false;
            let regs = if clean_teardown {
                clean_regs
            } else {
                [
                    (0, u32::MAX),
                    (0x1f_a828, 0),
                    (0x11_03c0, 0),
                    (0x11_010c, 0),
                    (0x84_03c0, 0),
                    (0x84_010c, 0),
                ]
            };
            test_with_pci_register_writes(pci, regs, None, || {
                let result = open_with(
                    pci,
                    gpu_id,
                    9,
                    || {
                        let generation = slot.reserve(pci, gpu_id, 63, 1);
                        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
                        gpu.get().gpu_id = gpu_id;
                        gpu.get().pci = pci;
                        gpu.get().gsp = Ga10xGsp::test_booted_state_for_unload(
                            pci, gpu_id, generation, false, 0, true,
                        )
                        .into_raw();
                        assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));
                        Ok(generation)
                    },
                    |_, _, _| Ok(false),
                    |_| {},
                    || false,
                    || {
                        parked = true;
                        park_rc
                    },
                    |_, _| true,
                );
                assert_eq!(result, expected);
            });
            assert!(parked);
            if clean_teardown {
                assert_slot_released(slot);
            } else {
                finish_remove(gpu_id);
                assert!(retry_retained_dma(pci));
                assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
            }
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
            reset_native_quarantine_for_test();
        }

        // 2. Concurrent direct level-9 open joining an already-active session also accepts
        // Ok(false) while still enforcing the operational PCI check.
        let pci = unsafe { fixture_pci_create() };
        let generation = slot.reserve(pci, gpu_id, 64, 1);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        gpu.get().gsp =
            Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true)
                .into_raw();
        assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));
        for (recovering, expected) in [(false, Ok(())), (true, Err(EIO))] {
            let result = open_with(
                pci,
                gpu_id,
                9,
                || panic!("booted GPU must reuse its active generation"),
                |_, _, _| Ok(false),
                |pci| unsafe { fixture_pci_set_aer_recovering(pci, recovering) },
                || false,
                || panic!("concurrent direct open never parks"),
                |_, _| true,
            );
            assert_eq!(result, expected);
        }
        unsafe { fixture_pci_set_aer_recovering(pci, false) };
        test_with_pci_register_writes(pci, clean_regs, None, || {
            assert_eq!(end(gpu_id, true), Ok(()));
        });
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn drained_stop_refusal_survives_hbm_recovery_and_invalid_dsn() {
        use crate::gsp_bringup::test_with_pci_register_writes;
        use nv_rs_core::gpu::hbm_clock::PROFILE_GA100;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_a = 0x1001u32;
        let gpu_b = 0x1002u32;
        let dsn_a = 0x1122_3344_5566_7788u64;
        let dsn_b = 0x8877_6655_4433_2211u64;
        let id_a = 0x10de_2204_0001_0001u64;
        let id_b = 0x10de_20b0_0001_0002u64;
        let baseline_a = 0x0001_3c01u32;
        let baseline_b = 0x0001_3c02u32;

        // Fill all 32 DETACHED_QUARANTINES slots; slot 0 holds GPU B's HBM-only baseline.
        DETACHED_QUARANTINES[0].dsn.store(dsn_b, Ordering::Relaxed);
        DETACHED_QUARANTINES[0]
            .pci_identity
            .store(id_b, Ordering::Relaxed);
        DETACHED_QUARANTINES[0]
            .pending_hbm_baseline
            .store(baseline_b, Ordering::Relaxed);
        DETACHED_QUARANTINES[0]
            .unconfirmed_stop
            .store(false, Ordering::Relaxed);
        DETACHED_QUARANTINES[0]
            .key
            .store(u64::from(gpu_b) + 1, Ordering::Relaxed);
        for i in 1..MAX_DETACHED_QUARANTINES {
            DETACHED_QUARANTINES[i]
                .dsn
                .store(0x1000 + i as u64, Ordering::Relaxed);
            DETACHED_QUARANTINES[i]
                .pci_identity
                .store(0x2000 + i as u64, Ordering::Relaxed);
            DETACHED_QUARANTINES[i]
                .pending_hbm_baseline
                .store(0, Ordering::Relaxed);
            DETACHED_QUARANTINES[i]
                .unconfirmed_stop
                .store(true, Ordering::Relaxed);
            DETACHED_QUARANTINES[i]
                .key
                .store(u64::from(0x3000 + i as u32) + 1, Ordering::Relaxed);
        }

        let (slot0, _) = reserve_boot_slot(ptr::null_mut(), gpu_a, dsn_a, id_a).unwrap();
        slot0.finish_teardown(gpu_a, true, baseline_a);
        finish_remove(gpu_a);
        assert_slot_released(slot0);
        assert_eq!(
            crate::gsp_bringup::gsp_stop_refusal_hbm_baseline_for_test(gpu_a, dsn_a, id_a),
            Some(baseline_a)
        );

        for other in 1..MAX_GPUS {
            SLOTS[other].reserve(
                ptr::without_provenance_mut(other + 10),
                0x2000 + other as u32,
                0x5000 + other as u64,
                0x6000 + other as u64,
            );
        }

        assert!(is_different_device(dsn_a, id_a, 0x9999, id_a));
        for invalid in [u64::MAX, 0xffff_ffff_0000_1234, 0x1234_0000_ffff_ffff] {
            assert!(!is_different_device(dsn_a, id_a, invalid, id_a));
            assert!(is_different_device(dsn_a, id_a, invalid, id_a + 1));
        }
        assert_eq!(
            reserve_boot_slot(ptr::without_provenance_mut(1), gpu_a, u64::MAX, id_a).err(),
            Some(EBUSY)
        );

        let pci_b = unsafe { fixture_pci_create() };
        let writes = test_with_pci_register_writes(pci_b, ga100_hbm_registers(baseline_b), None, || {
            let (recovered, _) = reserve_boot_slot(pci_b, gpu_b, dsn_b, id_b).unwrap();
            assert!(ptr::eq(recovered, slot0));
        });
        assert_eq!(writes, vec![(PROFILE_GA100.coeff_write_reg, baseline_b)]);
        assert_eq!(
            reserve_boot_slot(ptr::without_provenance_mut(2), gpu_a, dsn_a, id_a).err(),
            Some(EBUSY)
        );
        assert_eq!(unsafe { fixture_pci_close(pci_b) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn quarantine_allocation_failure_leaves_gmc_boot_available() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x1000;
        let pci = unsafe { fixture_pci_create() };

        nv_rs_core::profile::select(Some(0));
        unsafe { fixture_fault_cpu_fail_alloc(true) };
        let failed = reserve_boot_slot(pci, gpu_id, 1, 1).err();
        unsafe { fixture_fault_cpu_fail_alloc(false) };
        let retry = reserve_boot_slot(pci, gpu_id, 1, 1);
        nv_rs_core::profile::select(None);
        assert_eq!(failed, Some(ENOMEM));
        retry.unwrap().0.release();

        gmc_rearm(gpu_id, 1, 1);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_native_quarantine_for_test();
    }

    #[test]
    fn repeated_unconfirmed_stops_keep_admission_device_scoped() {
        use crate::gsp_bringup::gsp_dma_quarantined;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let pci = unsafe { fixture_pci_create() };
        let addresses = (1..=64).map(|bus| bus << 8);
        for gpu_id in addresses.clone() {
            let (slot, _) = reserve_boot_slot(pci, gpu_id, 1, 1).unwrap();
            slot.finish_teardown(gpu_id, true, 0);
            finish_remove(gpu_id);
            assert_slot_released(slot);
        }
        for gpu_id in addresses {
            assert_eq!(reserve_boot_slot(pci, gpu_id, 1, 1).err(), Some(EBUSY));
            assert!(!gsp_dma_quarantined(gpu_id, 2, 1));
            let (replacement, _) = reserve_boot_slot(pci, gpu_id, 2, 1).unwrap();
            replacement.release();
        }
        let (healthy, _) = reserve_boot_slot(pci, 0x4100, 1, 1).unwrap();
        healthy.release();
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn repeated_refusal_keeps_the_new_detached_baseline() {
        use crate::gsp_bringup::gsp_stop_refusal_hbm_baseline_for_test;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        for (idx, record) in DETACHED_QUARANTINES.iter().enumerate() {
            record.key.store(idx as u64 + 1, Ordering::Relaxed);
        }

        let gpu_id = 0x1001;
        let baseline = 0x0001_3c01;
        let (slot, _) = reserve_boot_slot(ptr::null_mut(), gpu_id, 1, 1).unwrap();
        GspStopReservation::new(gpu_id, 1, 1).unwrap().publish(baseline + 1);
        slot.finish_teardown(gpu_id, true, baseline);
        finish_remove(gpu_id);

        assert_slot_released(slot);
        assert_eq!(gsp_stop_refusal_hbm_baseline_for_test(gpu_id, 1, 1), Some(baseline));
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn pci_recovery_rearms_gmc_rm_setup_only_after_confirmed_stop() {
        use crate::gsp_bringup::test_with_pci_register_writes;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let (gpu_id, dsn) = (0x1002, 70);
        for (aborted, stopped, setup_err, expected_ret) in [
            (false, true, ENOMEM, ENOMEM),
            (false, false, ENOMEM, ENODEV),
            (true, true, EIO, EIO),
            (true, false, EIO, ENODEV),
        ] {
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, dsn, 1);
            assert!(!gmc_tried_before(gpu_id, dsn, 1));
            let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, 0, true);
            gsp.get().fw_family = GspFirmwareChipFamily::Ad10x;
            unsafe { fixture_pci_set_aer_recovering(pci, true) };
            if aborted {
                assert_eq!(gsp.get().test_with_live_boot(|| panic!("AER admitted the boot operation")), Err(EIO));
            }
            let rm = BootRmError::from_setup(gsp.get(), setup_err);
            assert_eq!(matches!(rm, BootRmError::PciRecovery), aborted);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp = gsp.into_raw();
            let regs = [
                (0, if stopped { 0x1900_00a1 } else { u32::MAX }), (0x1f_a828, 0),
                (0x11_00f4, 0x8000_0000), (0x11_0048, 0), (0x11_03c0, 0), (0x11_0100, 0x10), (0x11_1668, 0),
                (0x84_00f4, 0x8000_0000), (0x84_0048, 0), (0x84_03c0, 0), (0x84_0100, 0x10), (0x84_1668, 0),
            ];
            test_with_pci_register_writes(pci, regs, None, || {
                assert_eq!(slot.retire_lost_boot(gpu, gpu_id, 0, Err(rm), None), expected_ret);
            });
            assert_eq!(gmc_tried_before(gpu_id, dsn, 1), !stopped);
            gmc_rearm(gpu_id, dsn, 1);
            if !stopped {
                finish_remove(gpu_id);
                assert!(retry_retained_dma(pci));
                assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
            }
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
            reset_native_quarantine_for_test();
        }
    }

    #[test]
    fn aer_aborted_ada_boot_rearms_gmc_only_after_confirmed_cleanup() {
        use crate::gsp_bringup::test_with_pci_register_writes;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x1002;
        let dsn = 70;
        let gsp = 0x11_0000;
        let sec2 = 0x84_0000;
        for (interrupted, boot0, baseline, retryable) in [
            (true, 0x1900_00a1, 0, true),
            (true, u32::MAX, 0, false),
            (true, 0x1900_00a1, 0x123, true),
            (false, 0x1900_00a1, 0, false),
        ] {
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, dsn, 1);
            assert!(!gmc_tried_before(gpu_id, dsn, 1));
            let mut state =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, true, baseline, true);
            state.get().fw_family = GspFirmwareChipFamily::Ad10x;
            unsafe { fixture_pci_set_aer_recovering(pci, true) };
            if interrupted {
                assert_eq!(state.get().test_with_live_boot(|| panic!("AER admitted firmware launch")), Err(EIO));
            }

            let regs = [
                (0, boot0),
                (0x1f_a828, 0),
                (gsp + 0x1668, 0),
                (gsp + 0x048, 0),
                (gsp + 0x0f4, 0x8000_0000),
                (gsp + 0x100, 0x10),
                (gsp + 0x3c0, 0),
                (sec2 + 0x1668, 0),
                (sec2 + 0x048, 0),
                (sec2 + 0x0f4, 0x8000_0000),
                (sec2 + 0x100, 0x10),
                (sec2 + 0x3c0, 0),
            ];
            let mut failed = None;
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                failed = Some(ga10x_gsp::finish_boot_failure(state, pci, 0, EIO));
            });
            let failed = failed.unwrap();
            assert!(failed.launch_reached);
            assert!(!failed.cancellation_requested);
            assert_eq!(failed.cancelled_cleanly, retryable);
            assert_eq!(failed.dma_leaked, boot0 == u32::MAX);
            assert_eq!(failed.pending_hbm, baseline);
            let expected = if interrupted && (!retryable || baseline != 0) { ENODEV } else { EIO };
            assert_eq!(failed.error, expected);
            assert_eq!(writes.contains(&(0x10_0c10, 0)), boot0 != u32::MAX);
            assert!(failed.retained.is_none());
            assert_eq!(
                finish_boot_failure(
                    slot, pci, gpu_id, dsn, 1, 0, failed.launch_reached, failed.error,
                    failed.dma_leaked, failed.pending_hbm, failed.cancellation_requested,
                    failed.cancelled_cleanly,
                ),
                expected
            );
            assert_eq!(gmc_tried_before(gpu_id, dsn, 1), !retryable);
            gmc_rearm(gpu_id, dsn, 1);
            if failed.dma_leaked {
                assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
            }
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
        }
    }

    #[test]
    fn aer_quiesce_without_dma_handles_gb20x_and_ga10x_bringup8_with_bus_master_cleared() {
        use crate::gsp_bringup::{
            nv_rs_gpu_pm_aer_quiesce, test_with_pci_register_writes,
        };
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gsp_base = 0x11_0000u32;
        let sec2_base = 0x84_0000u32;
        let rv_cpuctl = gsp_base + 0x1000 + 0x388;

        let gpu_gb = 0x1003u32;
        for (cpuctl, expected) in [(0, EIO), (0xbadf_5010, EIO), (u32::MAX, EIO), (0x10, 0)] {
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_gb, 71, 1);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_gb;
            gpu.get().pci = pci;
            let mut gsp =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_gb, generation, false, 0, true);
            gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
            gsp.get().running = true;
            gpu.get().gsp = gsp.into_raw();
            assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_gb, 0));

            let mut rc = -1;
            let writes = test_with_pci_register_writes(
                pci,
                [(0, 0x1b00_00a1), (rv_cpuctl, cpuctl)],
                None,
                || {
                    rc = nv_rs_gpu_pm_aer_quiesce(gpu_gb, usize::MAX, false);
                },
            );
            assert_eq!(rc, expected);
            if expected == 0 {
                assert_eq!(writes, [(0x008a_1d5c, 0), (0x008a_1d58, 0)]);
                assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_gb, ptr::null_mut()), PM_QUARANTINE_NONE);
            } else {
                assert!(writes.is_empty());
                assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
                assert_eq!(
                    nv_rs_gpu_pm_quarantine_state(gpu_gb, ptr::null_mut()),
                    PM_QUARANTINE_PERMANENT
                );
                finish_remove(gpu_gb);
                assert!(retry_retained_dma(pci));
                assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
            }
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            reset_slots_for_test();
        }

        // 2. GA10x `bringup=8` live session with Bus Master cleared: resets GSP & SEC2 via MMIO
        //    and clears sysmem flush without sending `UNLOADING_GUEST_DRIVER` or `booter-unload`.
        for (wpr2, expected) in [(0, 0), (0x10, EIO)] {
            let gpu_ga = 0x1004u32;
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let gen_ga = slot.reserve(pci, gpu_ga, 73, 1);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_ga;
            gpu.get().pci = pci;
            let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_ga, gen_ga, false, 0, true);
            gsp.get().fw_family = GspFirmwareChipFamily::Ga10x;
            gsp.get().running = true;
            gpu.get().gsp = gsp.into_raw();
            assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_ga, 0));

            let ga10x_regs = [
                (0, 0x1700_00a1),
                (0x1f_a828, wpr2),
                (gsp_base + 0x1000 + 0x668, 0),
                (gsp_base + 0x048, 0),
                (gsp_base + 0x0f4, 0x8000_0000),
                (gsp_base + 0x100, 0x10),
                (gsp_base + 0x3c0, 0),
                (sec2_base + 0x1000 + 0x668, 0),
                (sec2_base + 0x048, 0),
                (sec2_base + 0x0f4, 0x8000_0000),
                (sec2_base + 0x100, 0x10),
                (sec2_base + 0x3c0, 0),
            ];
            let mut rc = -1;
            let writes = test_with_pci_register_writes(pci, ga10x_regs, None, || {
                rc = nv_rs_gpu_pm_aer_quiesce(gpu_ga, usize::MAX, false);
            });
            assert_eq!(rc, expected);
            assert!(writes.contains(&(gsp_base + 0x3c0, 1)));
            assert!(writes.contains(&(sec2_base + 0x3c0, 1)));
            assert!(!writes.iter().any(|&(off, _)| off == gsp_base + 0xc00));
            if wpr2 == 0 {
                assert!(writes.contains(&(0x10_0c10, 0)));
                assert!(writes.contains(&(0x10_0c40, 0)));
                assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_ga, ptr::null_mut()), PM_QUARANTINE_NONE);
            } else {
                assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_ga, ptr::null_mut()), PM_QUARANTINE_PERMANENT);
                assert!(!writes.contains(&(0x10_0c10, 0)));
                assert!(!writes.contains(&(0x10_0c40, 0)));
                finish_remove(gpu_ga);
                assert!(retry_retained_dma(pci));
                assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
            }
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);

        }
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn parked_runtime_worker_confirms_gb20x_halt_during_aer_without_an_unload_rpc() {
        use crate::gsp_bringup::{test_with_pci_read_hook, test_with_pci_register_writes};
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;


        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let gpu_id = 0x1006;
        for recover_before_park in [false, true] {
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, 75, 1);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true);
            gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
            gsp.get().running = true;
            gpu.get().gsp = gsp.into_raw();
            assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));

            let mailbox0 = 0x11_0040;
            let regs = [(0, 0x1b00_00a1), (0x11_1388, 0x10), (mailbox0, 0x8000_0000)];
            let writes = test_with_pci_register_writes(pci, regs, None, || {
                test_with_pci_read_hook(
                    pci,
                    mailbox0,
                    1,
                    || panic!("AER must not poll the unload RPC mailbox"),
                    || {
                        assert_eq!(
                            open_with(
                                pci,
                                gpu_id,
                                9,
                                || panic!("booted GPU must reuse its active generation"),
                                |_, _, _| Ok(true),
                                |pci| unsafe { fixture_pci_set_aer_recovering(pci, recover_before_park) },
                                || true,
                                || {
                                    assert!(!recover_before_park);
                                    unsafe { fixture_pci_set_aer_recovering(pci, true) };
                                    0
                                },
                                |_, _| true,
                            ),
                            if recover_before_park { Err(EIO) } else { Ok(()) }
                        );
                    },
                );
            });
            assert_eq!(writes, [(0x008a_1d5c, 0), (0x008a_1d58, 0)]);
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }
        reset_slots_for_test();
    }

    #[test]
    fn aer_quiesce_joins_events_after_hiding_the_session_and_before_stopping_firmware() {
        use crate::gsp_bringup::{test_with_pci_register_writes, NodeLockGuard};
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        unsafe extern "C" {
            fn fixture_live_dma() -> u32;
        }

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let gpu_id = 0x1005;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, 74, 1);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true);
        gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
        gsp.get().running = true;
        gpu.get().gsp = gsp.into_raw();
        assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));

        test_with_pci_register_writes(pci, [(0, 0x1b00_00a1), (0x11_1388, 0x10)], None, || {
            assert_eq!(
                quiesce_without_dma_with(gpu_id, Some(generation), |_, _| true, |gpu| {
                    assert!(NodeLockGuard::test_available());
                    let _caps_query = NodeLockGuard::acquire();
                    assert!(get(gpu_id).is_none());
                    assert_eq!(slot.snapshot().kind(), ENDING);
                    assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_BOOT_IN_PROGRESS);
                    assert!(!gpu.gsp.is_null());
                    assert_eq!(unsafe { fixture_live_dma() }, 1);
                    true
                }, None),
                Ga10xEndOutcome::Clean
            );
        });
        assert_slot_released(slot);
        assert_eq!(unsafe { fixture_live_dma() }, 0);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn retire_lost_boot_stops_events_without_node_lock_for_aer_and_non_aer() {
        use crate::gsp_bringup::{test_with_pci_register_writes, NodeLockGuard};
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        unsafe extern "C" {
            fn fixture_live_dma() -> u32;
        }

        let _guard = test_quarantine_lock();
        for aer in [true, false] {
            reset_native_quarantine_for_test();
            reset_slots_for_test();
            let gpu_id = 0x1006;
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, 75, 1);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let mut gsp =
                Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true);
            if aer {
                gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
                gsp.get().running = true;
            }
            gpu.get().gsp = gsp.into_raw();

            if aer {
                unsafe { fixture_pci_set_aer_recovering(pci, true) };
                assert!(!slot.publish_booted(gpu.get(), pci, gpu_id, 0));
                assert_eq!(slot.snapshot().kind(), BOOTING);
            } else {
                assert_eq!(end(gpu_id, true), Err(EIO));
                assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
            }

            let regs = [
                (0, if aer { 0x1b00_00a1 } else { 0x1700_00a1 }),
                (0x1f_a828, 0),
                (0x11_1388, 0x10),
                (0x11_03c0, 0),
                (0x11_010c, 0),
                (0x84_03c0, 0),
                (0x84_010c, 0),
            ];
            let mut stopped = false;
            test_with_pci_register_writes(pci, regs, None, || {
                let publish_guard = NodeLockGuard::acquire();
                assert!(!NodeLockGuard::test_available());
                let rc = slot.retire_lost_boot_with(
                    gpu,
                    gpu_id,
                    0,
                    Ok(()),
                    Some(publish_guard),
                    |gpu, hardware_live| {
                        stopped = true;
                        assert!(hardware_live);
                        assert!(NodeLockGuard::test_available());
                        let _irq_post = NodeLockGuard::acquire();
                        assert!(get(gpu_id).is_none());
                        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
                        assert_eq!(slot.snapshot().kind(), BOOTING_LOST);
                        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_BOOT_IN_PROGRESS);
                        assert!(!gpu.gsp.is_null());
                        assert_eq!(unsafe { fixture_live_dma() }, 1);
                        true
                    },
                );
                assert_eq!(rc, EIO);
            });
            assert!(stopped);
            assert!(NodeLockGuard::test_available());
            assert_slot_released(slot);
            assert_eq!(unsafe { fixture_live_dma() }, 0);
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }
        reset_slots_for_test();
    }

    #[test]
    fn ga10x_repeated_failed_stop_replacements_and_logical_replug_bounded() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        let first_gpu_id = 0x0004_0000;
        let first_dsn = 0x1000_0000_0000_0001;
        let pci = ptr::without_provenance_mut(1);
        let replug = ptr::without_provenance_mut(2);
        for i in 0..MAX_GPUS {
            let gpu_id = first_gpu_id + i as u32;
            let dsn = first_dsn + i as u64;
            let (slot, _) = reserve_boot_slot(pci, gpu_id, dsn, 1).unwrap();
            slot.finish_teardown(gpu_id, true, 0);
            assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
            assert!(dma_quarantined(gpu_id));
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
            assert_eq!(end(gpu_id, true), Err(EIO));
        }

        let next_gpu_id = first_gpu_id + MAX_GPUS as u32;
        assert_eq!(quarantine_state(next_gpu_id), PM_QUARANTINE_NONE);
        assert_eq!(reserve_boot_slot(pci, next_gpu_id, first_dsn + MAX_GPUS as u64, 1).err(), Some(-28));
        assert_eq!(reserve_boot_slot(replug, first_gpu_id, first_dsn, 2).err(), Some(EBUSY));

        finish_remove(first_gpu_id);
        assert_eq!(quarantine_state_for_device(first_gpu_id, first_dsn, 2), PM_QUARANTINE_PERMANENT);
        assert_eq!(reserve_boot_slot(replug, first_gpu_id, first_dsn, 2).err(), Some(EBUSY));
        let (replacement, _) =
            reserve_boot_slot(replug, first_gpu_id, first_dsn + MAX_GPUS as u64, 2).unwrap();
        replacement.release();

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn boot_failure_refreshes_dsn_before_recording_hbm_only_quarantine() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0004_0100;
        let recovered_dsn = 0x1122_3344_5566_7788;
        let identity = 0x20b0_10de_134f_00a1;
        let pci = unsafe { fixture_pci_create() };
        unsafe { fixture_pci_set_dsn(pci, 0) };

        let (slot, _) = reserve_boot_slot(pci, gpu_id, 0, identity).unwrap();
        assert!(slot.reserve_hbm_recovery());
        assert_eq!(slot.dsn.load(Ordering::Relaxed), 0);

        // PCI config recovers before teardown completes with a pending HBM baseline and closed DMA.
        unsafe { fixture_pci_set_dsn(pci, recovered_dsn) };
        let rc = finish_boot_failure(
            slot,
            pci,
            gpu_id,
            0,
            identity,
            0,
            true,
            EIO,
            false,
            0x0001_0002,
            false,
            false,
        );
        assert_eq!(rc, EIO);
        assert_eq!(slot.dsn.load(Ordering::Relaxed), recovered_dsn);
        assert_eq!(slot.snapshot().kind(), QUARANTINED);

        // Detach into HBM recovery record and verify the refreshed DSN is preserved for replug lookup.
        finish_remove(gpu_id);
        let record = detached_hbm_baseline_for_boot(gpu_id, recovered_dsn, identity).unwrap();
        assert!(record.is_some());
        assert_eq!(record.unwrap().dsn.load(Ordering::Relaxed), recovered_dsn);

        // Existing valid DSN is preserved even if config space later returns a different value.
        let (slot2, _) = reserve_boot_slot(pci, gpu_id + 1, recovered_dsn, identity).unwrap();
        unsafe { fixture_pci_set_dsn(pci, recovered_dsn + 1) };
        slot2.refresh_dsn_for_pending_hbm(pci, false, 0x0001_0002);
        assert_eq!(slot2.dsn.load(Ordering::Relaxed), recovered_dsn);
        slot2.release();

        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn pinned_kcb_worker_survives_concurrent_quarantine_until_unpinned() {
        use crate::ga10x_events::PendingKernelCb;
        use crate::gsp_bringup::{
            NodeLockGuard, test_clear_pci_suspend_revoked, test_revoke_pci_for_suspend,
        };

        unsafe extern "C" {
            fn fixture_pci_remove(pci: *mut c_void);
        }

        static KCB_HITS: AtomicU32 = AtomicU32::new(0);
        extern "C" fn test_kcb(_arg: *mut c_void) {
            KCB_HITS.fetch_add(1, Ordering::Relaxed);
        }

        #[derive(Clone, Copy)]
        enum QuarantinePath {
            PciRemoved,
            SuspendDmaRevoked,
            AerSkipTeardown,
        }

        let _guard = test_quarantine_lock();
        for (idx, path) in [
            QuarantinePath::PciRemoved,
            QuarantinePath::SuspendDmaRevoked,
            QuarantinePath::AerSkipTeardown,
        ]
        .into_iter()
        .enumerate()
        {
            reset_native_quarantine_for_test();
            reset_slots_for_test();
            KCB_HITS.store(0, Ordering::Relaxed);

            let gpu_id = 0x0004_0200 + idx as u32;
            let baseline = 0x0001_3c01;
            let pci = unsafe { fixture_pci_create() };
            let slot = &SLOTS[0];
            slot.reserve(pci, gpu_id, 0x20 + idx as u64, 1);

            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let kcb = KcbQueue::alloc().unwrap();
            gpu.get().ev.set_kcb(kcb);
            gpu.get().gsp =
                Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, baseline).into_raw();
            assert!(gpu.get().ev.queue_kernel_cb(PendingKernelCb {
                gpu: gpu_id,
                client: 1,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                h_event: 1,
                data: 0,
                status: 0,
                callback_fn: test_kcb as *const () as usize as u64,
                callback_arg: 0,
                ev_data: [0; 2],
                ev_data_words: 0,
            }));
            slot.kcb.store(kcb, Ordering::Relaxed);
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);

            let worker = std::thread::spawn(move || {
                let mut ran = false;
                with_active_for_events(gpu_id, |kcb| {
                    ran = true;
                    // Pause the pinned worker BEFORE its first `stopped` read.
                    entered_tx
                        .send(())
                        .expect("test thread must wait for pinned KCB notification");
                    release_rx
                        .recv()
                        .expect("test thread must release pinned KCB worker");
                    // Safe to read `stopped` after concurrent quarantine: the separately owned
                    // `KcbQueue` is still alive without aliasing `&mut Ga10xGpu`, and
                    // `quarantine_skipped_teardown()` marked `stopped = true`.
                    assert!(!kcb.has_pending());
                    kcb.dispatch();
                });
                assert!(ran, "worker must pin the active KCB queue before quarantine");
            });

            if let Err(err) = entered_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                let _ = release_tx.try_send(());
                match worker.join() {
                    Ok(()) => panic!(
                        "pinned KCB worker exited without sending pin notification: {err:?}"
                    ),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }

            {
                let _node_guard = NodeLockGuard::acquire();
                match path {
                    QuarantinePath::PciRemoved => {
                        unsafe { fixture_pci_remove(pci) };
                        assert_eq!(end(gpu_id, false), Err(EIO));
                    }
                    QuarantinePath::SuspendDmaRevoked => {
                        test_revoke_pci_for_suspend(pci);
                        assert_eq!(end(gpu_id, false), Err(EIO));
                        test_clear_pci_suspend_revoked(pci);
                    }
                    QuarantinePath::AerSkipTeardown => {
                        mark_suspend_teardown_skipped(gpu_id);
                    }
                }
                assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
                assert!(slot.gpu.load(Ordering::Relaxed).is_null());
                assert!(slot.kcb.load(Ordering::Relaxed).is_null());
                assert_eq!(
                    crate::ga10x_events::TEST_KCB_QUEUE_DROPS.load(Ordering::Acquire),
                    0,
                    "pinned KCB queue must not be freed while a KCB worker holds a pin"
                );
                // Even detaching and releasing the slot while the worker is pinned must not free
                // the KCB queue early.
                finish_remove(gpu_id);
                assert_slot_released(slot);
                assert_eq!(
                    crate::ga10x_events::TEST_KCB_QUEUE_DROPS.load(Ordering::Acquire),
                    0
                );
            }

            release_tx
                .send(())
                .expect("pinned KCB worker must still be waiting for release");
            worker.join().unwrap();

            assert_eq!(KCB_HITS.load(Ordering::Relaxed), 0);
            assert_eq!(
                crate::ga10x_events::TEST_KCB_QUEUE_DROPS.load(Ordering::Acquire),
                1,
                "KCB queue must be freed once the last pinned KCB worker releases its pin"
            );
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn dispatch_irq_for_generation_serializes_with_aer_slot_retirement_and_runs_callbacks_unlocked()
    {
        use crate::gsp_bringup::NodeLockGuard;
        use nv_rs_core::gpu::display::display_channels::DispIrqEventKind;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::sync::Mutex;
        use std::time::Duration;

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        // Part 1: AER teardown races `dispatch_irq_locked()` right between the generation check
        // and the vblank counter update. Because `dispatch_irq_locked()` holds the leaf
        // `SlotGenLockGuard` across both the check and the vblank update (without holding
        // `nv_rs_rmapi_lock`), AER teardown cannot retire the slot until after the state update
        // completes, while the vblank callback itself still runs strictly outside all locks
        // (proven by waiting for AER teardown inside the callback).
        {
            type HookState = (
                u32,
                u64,
                u32,
                u32,
                mpsc::SyncSender<()>,
                mpsc::Receiver<()>,
            );
            static HOOK_STATE: Mutex<Option<HookState>> = Mutex::new(None);
            static VBLANK_UPDATE_STATE: Mutex<Option<(u32, u64, u32, u32)>> = Mutex::new(None);
            static CB_WAIT: Mutex<Option<(u32, u64, mpsc::Receiver<()>)>> = Mutex::new(None);
            static CB_HITS: AtomicUsize = AtomicUsize::new(0);

            fn after_gen_check() {
                assert!(
                    SlotGenLockGuard::test_held_by_current_thread(),
                    "dispatch_irq_locked must hold SlotGenLockGuard between generation check and vblank update"
                );
                assert!(
                    NodeLockGuard::test_available(),
                    "dispatch_irq_for_generation must not hold nv_rs_rmapi_lock"
                );
                let (gpu_id, generation, head, before, aer_go_tx, aer_done_rx) = HOOK_STATE
                    .lock()
                    .unwrap()
                    .take()
                    .expect("hook state must be armed");
                assert_eq!(
                    crate::modeset_ffi::test_vblank_counter(head),
                    before,
                    "hook must run before increment_vblank"
                );
                // Launch AER slot retirement now, strictly between the generation check and
                // `increment_vblank()`.
                aer_go_tx.send(()).expect("AER thread must wait for signal");
                assert_eq!(
                    aer_done_rx.recv_timeout(Duration::from_millis(25)),
                    Err(RecvTimeoutError::Timeout),
                    "AER slot retirement must block on SlotGenLockGuard until after the vblank update"
                );
                assert!(
                    is_active_generation(gpu_id, generation),
                    "slot must remain active at the checked generation until vblank state is updated"
                );
                // Hand `aer_done_rx` to the vblank callback so it can wait for AER teardown
                // to complete once locks are dropped.
                *CB_WAIT.lock().unwrap() = Some((gpu_id, generation, aer_done_rx));
            }

            fn after_vblank_update() {
                let (gpu_id, generation, head, before) = VBLANK_UPDATE_STATE
                    .lock()
                    .unwrap()
                    .take()
                    .expect("vblank update hook state must be armed");
                assert!(
                    SlotGenLockGuard::test_held_by_current_thread(),
                    "dispatch thread must still own SlotGenLockGuard at increment_vblank()"
                );
                assert_eq!(
                    crate::modeset_ffi::test_vblank_counter(head),
                    before + 1,
                    "vblank counter must already be incremented while holding SlotGenLockGuard"
                );
                assert!(
                    is_active_generation(gpu_id, generation),
                    "slot must remain active through increment_vblank() while holding SlotGenLockGuard"
                );
            }

            extern "C" fn vblank_cb(_user_data: usize, _head: u32) {
                let (gpu_id, generation, aer_done_rx) = CB_WAIT
                    .lock()
                    .unwrap()
                    .take()
                    .expect("callback wait receiver must be armed");
                assert!(
                    !SlotGenLockGuard::test_held_by_current_thread(),
                    "dispatch thread must release SlotGenLockGuard before invoking callback"
                );
                // Waiting for AER teardown (which acquires `SlotGenLockGuard`) inside the
                // callback proves callbacks run strictly outside `SlotGenLockGuard`.
                aer_done_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("AER teardown must complete while vblank callback runs unlocked");
                assert!(
                    !is_active_generation(gpu_id, generation),
                    "AER teardown must have retired the slot"
                );
                assert!(SlotGenLockGuard::test_available());
                CB_HITS.fetch_add(1, Ordering::Relaxed);
            }

            let gpu_id = 0x2010;
            let head = 2;
            let pci = unsafe { fixture_pci_create() };
            assert!(!pci.is_null());

            let cb_slot = unsafe {
                crate::modeset_ffi::nv_rs_modeset_register_irq_callback(
                    DispIrqEventKind::Vblank as u32,
                    gpu_id,
                    head,
                    0,
                    vblank_cb as *const () as usize,
                    0,
                )
            };
            assert!(cb_slot >= 0);

            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, 0x0011_2233_4455_6677, 0x2010);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let kcb = KcbQueue::alloc().unwrap();
            gpu.get().ev.set_kcb(kcb);
            gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
            slot.kcb.store(kcb, Ordering::Relaxed);
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            let before = crate::modeset_ffi::test_vblank_counter(head);
            let (aer_go_tx, aer_go_rx) = mpsc::sync_channel::<()>(1);
            let (aer_done_tx, aer_done_rx) = mpsc::sync_channel::<()>(1);
            *HOOK_STATE.lock().unwrap() =
                Some((gpu_id, generation, head, before, aer_go_tx, aer_done_rx));
            *VBLANK_UPDATE_STATE.lock().unwrap() = Some((gpu_id, generation, head, before));
            CB_HITS.store(0, Ordering::Relaxed);

            let aer_thread = std::thread::spawn(move || {
                aer_go_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("dispatcher must trigger AER thread");
                let outcome =
                    quiesce_without_dma_with(gpu_id, Some(generation), |_, _| true, |_| true, None);
                aer_done_tx
                    .send(())
                    .expect("callback must observe AER completion");
                outcome
            });

            crate::modeset_ffi::test_set_after_gen_check_hook(Some(after_gen_check));
            crate::modeset_ffi::test_set_after_vblank_update_hook(Some(after_vblank_update));
            let dispatched = crate::modeset_ffi::dispatch_irq_for_generation(
                DispIrqEventKind::Vblank,
                gpu_id,
                head,
                0,
                generation,
            );
            crate::modeset_ffi::test_set_after_vblank_update_hook(None);
            crate::modeset_ffi::test_set_after_gen_check_hook(None);

            // If dispatch returned without firing `after_gen_check`, clear `HOOK_STATE` to drop
            // `aer_go_tx` before joining so the worker exits immediately instead of hanging.
            if HOOK_STATE.lock().unwrap().take().is_some() {
                let _ = VBLANK_UPDATE_STATE.lock().unwrap().take();
                let _ = aer_thread.join();
                panic!(
                    "dispatch_irq_for_generation returned {dispatched} without triggering after_gen_check hook"
                );
            }
            assert!(
                VBLANK_UPDATE_STATE.lock().unwrap().take().is_none(),
                "dispatch_irq_locked must trigger after_vblank_update hook"
            );

            let aer_outcome = aer_thread.join().unwrap();
            assert_eq!(dispatched, 1);
            assert_eq!(CB_HITS.load(Ordering::Relaxed), 1);
            assert_eq!(crate::modeset_ffi::test_vblank_counter(head), before + 1);
            assert_ne!(aer_outcome, Ga10xEndOutcome::NotOwned);
            assert!(!is_active_generation(gpu_id, generation));

            assert!(unsafe {
                crate::modeset_ffi::nv_rs_modeset_unregister_irq_callback(cb_slot as u32)
            });
            {
                let _node_guard = NodeLockGuard::acquire();
                finish_remove(gpu_id);
            }
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }

        // Part 2: AER slot retirement wins `SlotGenLockGuard` first; a racing
        // `dispatch_irq_for_generation()` reaches the contended `SlotGenLockGuard::acquire()`
        // boundary while the slot is still active, waits for retirement to finish, observes the
        // retired generation, and skips both the vblank counter update and callback invocation.
        {
            static CB_HITS_RETIRED: AtomicUsize = AtomicUsize::new(0);
            static BEFORE_GEN_LOCK_TX: Mutex<Option<mpsc::SyncSender<()>>> = Mutex::new(None);
            static RETIRE_ARGS: Mutex<Option<(u32, u64, u32)>> = Mutex::new(None);
            static DISPATCH_HANDLE: Mutex<Option<std::thread::JoinHandle<u32>>> = Mutex::new(None);

            extern "C" fn vblank_cb_retired(_user_data: usize, _head: u32) {
                CB_HITS_RETIRED.fetch_add(1, Ordering::Relaxed);
            }

            fn before_gen_lock() {
                if let Some(tx) = BEFORE_GEN_LOCK_TX.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }

            fn in_retire_lock() {
                let (gpu_id, generation, head) = RETIRE_ARGS
                    .lock()
                    .unwrap()
                    .take()
                    .expect("retire args must be armed");
                assert!(
                    !SlotGenLockGuard::test_available(),
                    "publish_teardown must hold SlotGenLockGuard during slot retirement"
                );
                assert!(
                    is_active_generation(gpu_id, generation),
                    "slot must still be active when racing dispatch enters"
                );
                let (at_lock_tx, at_lock_rx) = mpsc::sync_channel::<()>(1);
                *BEFORE_GEN_LOCK_TX.lock().unwrap() = Some(at_lock_tx);
                let handle = std::thread::spawn(move || {
                    TEST_BEFORE_GEN_LOCK.set(Some(before_gen_lock));
                    let dispatched = crate::modeset_ffi::dispatch_irq_for_generation(
                        DispIrqEventKind::Vblank,
                        gpu_id,
                        head,
                        0,
                        generation,
                    );
                    TEST_BEFORE_GEN_LOCK.set(None);
                    // Drop any unsent sender so the retirement hook wakes immediately on regression.
                    let _ = BEFORE_GEN_LOCK_TX.lock().unwrap().take();
                    dispatched
                });
                let reached = at_lock_rx.recv_timeout(Duration::from_secs(5));
                *DISPATCH_HANDLE.lock().unwrap() = Some(handle);
                reached.expect(
                    "dispatch_irq_for_generation must reach SlotGenLockGuard::acquire before retirement",
                );
            }

            let gpu_id = 0x2011;
            let head = 3;
            let pci = unsafe { fixture_pci_create() };
            assert!(!pci.is_null());

            let cb_slot = unsafe {
                crate::modeset_ffi::nv_rs_modeset_register_irq_callback(
                    DispIrqEventKind::Vblank as u32,
                    gpu_id,
                    head,
                    0,
                    vblank_cb_retired as *const () as usize,
                    0,
                )
            };
            assert!(cb_slot >= 0);

            let slot = &SLOTS[1];
            let generation = slot.reserve(pci, gpu_id, 0x0022_3344_5566_7788, 0x2011);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let kcb = KcbQueue::alloc().unwrap();
            gpu.get().ev.set_kcb(kcb);
            gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
            slot.kcb.store(kcb, Ordering::Relaxed);
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            let before = crate::modeset_ffi::test_vblank_counter(head);
            CB_HITS_RETIRED.store(0, Ordering::Relaxed);

            *RETIRE_ARGS.lock().unwrap() = Some((gpu_id, generation, head));
            {
                let _node_guard = NodeLockGuard::acquire();
                TEST_IN_RETIRE_LOCK.set(Some(in_retire_lock));
                mark_suspend_teardown_skipped(gpu_id);
                TEST_IN_RETIRE_LOCK.set(None);
                assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
            }

            let dispatched = DISPATCH_HANDLE
                .lock()
                .unwrap()
                .take()
                .expect("retire hook must spawn dispatch thread")
                .join()
                .unwrap();
            assert_eq!(dispatched, 0);
            assert_eq!(CB_HITS_RETIRED.load(Ordering::Relaxed), 0);
            assert_eq!(
                crate::modeset_ffi::test_vblank_counter(head),
                before,
                "retired slot must not receive a stale vblank counter increment"
            );

            assert!(unsafe {
                crate::modeset_ffi::nv_rs_modeset_unregister_irq_callback(cb_slot as u32)
            });
            {
                let _node_guard = NodeLockGuard::acquire();
                finish_remove(gpu_id);
            }
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }

        // Part 3: An unrelated GPU holding `nv_rs_rmapi_lock` (e.g. waiting on a firmware RPC)
        // must not block `dispatch_irq_for_generation()` on a healthy GPU.
        {
            static CB_HITS_HEALTHY: AtomicUsize = AtomicUsize::new(0);

            extern "C" fn vblank_cb_healthy(_user_data: usize, _head: u32) {
                CB_HITS_HEALTHY.fetch_add(1, Ordering::Relaxed);
            }

            let gpu_id = 0x2012;
            let head = 1;
            let pci = unsafe { fixture_pci_create() };
            assert!(!pci.is_null());

            let cb_slot = unsafe {
                crate::modeset_ffi::nv_rs_modeset_register_irq_callback(
                    DispIrqEventKind::Vblank as u32,
                    gpu_id,
                    head,
                    0,
                    vblank_cb_healthy as *const () as usize,
                    0,
                )
            };
            assert!(cb_slot >= 0);

            let slot = &SLOTS[0];
            let generation = slot.reserve(pci, gpu_id, 0x0033_4455_6677_8899, 0x2012);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            let kcb = KcbQueue::alloc().unwrap();
            gpu.get().ev.set_kcb(kcb);
            gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
            slot.kcb.store(kcb, Ordering::Relaxed);
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            let before = crate::modeset_ffi::test_vblank_counter(head);
            CB_HITS_HEALTHY.store(0, Ordering::Relaxed);

            let (done_tx, done_rx) = mpsc::sync_channel::<u32>(1);
            let _node_guard = NodeLockGuard::acquire();
            let worker = std::thread::spawn(move || {
                let dispatched = crate::modeset_ffi::dispatch_irq_for_generation(
                    DispIrqEventKind::Vblank,
                    gpu_id,
                    head,
                    0,
                    generation,
                );
                let _ = done_tx.send(dispatched);
            });
            let dispatched = done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("dispatch_irq_for_generation must not wait on nv_rs_rmapi_lock");
            worker.join().unwrap();
            assert_eq!(dispatched, 1);
            assert_eq!(CB_HITS_HEALTHY.load(Ordering::Relaxed), 1);
            assert_eq!(crate::modeset_ffi::test_vblank_counter(head), before + 1);

            mark_suspend_teardown_skipped(gpu_id);
            finish_remove(gpu_id);
            drop(_node_guard);
            assert!(unsafe {
                crate::modeset_ffi::nv_rs_modeset_unregister_irq_callback(cb_slot as u32)
            });
            assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        }

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn pci_remove_after_rmapi_end_reports_owned_clean_once() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x2015;
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());

        // 1. Owned active GA10x session ended by `nv_rs_rmapi_gpu_remove` (`ga10x::end(gpu_id, true)`).
        // The subsequent `nv_rs_gpu_pm_remove_cleanup` must still report `owned_clean = true`.
        {
            let slot = &SLOTS[0];
            slot.reserve(pci, gpu_id, 0x0044_5566_7788_99aa, 0x2015);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            assert_eq!(end(gpu_id, true), Ok(()));
            assert_eq!(slot.snapshot().kind(), FREE);

            let mut owned_clean = false;
            assert_eq!(
                crate::gsp_bringup::nv_rs_gpu_pm_remove_cleanup(gpu_id, &mut owned_clean),
                0
            );
            assert!(
                owned_clean,
                "confirmed GA10x stop during rmapi remove must reach nv_rs_gpu_pm_remove_cleanup"
            );
        }

        // 2. A later remove with no owned session must NOT inherit the earlier clean stop.
        {
            assert_eq!(end(gpu_id, true), Ok(()));
            let mut owned_clean = true;
            assert_eq!(
                crate::gsp_bringup::nv_rs_gpu_pm_remove_cleanup(gpu_id, &mut owned_clean),
                0
            );
            assert!(
                !owned_clean,
                "remove with no owned session must keep note_gpu_remove behavior"
            );
        }

        // 3. A clean suspend stop (`removing = false`) must not certify a later remove with no owned session.
        {
            let slot = &SLOTS[0];
            slot.reserve(pci, gpu_id, 0x0044_5566_7788_99aa, 0x2015);
            let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
            gpu.get().gpu_id = gpu_id;
            gpu.get().pci = pci;
            gpu.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
            slot.gpu.store(gpu.into_raw(), Ordering::Relaxed);
            slot.publish(gpu_id, ACTIVE);

            assert_eq!(end(gpu_id, false), Ok(()));
            let mut owned_clean = true;
            assert_eq!(
                crate::gsp_bringup::nv_rs_gpu_pm_remove_cleanup(gpu_id, &mut owned_clean),
                0
            );
            assert!(
                !owned_clean,
                "suspend stop must not be consumed as a remove-time owned stop"
            );
        }

        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn with_active_for_events_generation_rejects_stale_generation_after_replacement_active() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();

        let gpu_id = 0x1016;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];

        let gen1 = slot.reserve(pci, gpu_id, 0x1016_0001, 0x3001);
        let mut gpu1 = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu1.get().gpu_id = gpu_id;
        gpu1.get().pci = pci;
        let kcb1 = KcbQueue::alloc().unwrap();
        gpu1.get().ev.set_kcb(kcb1);
        gpu1.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
        assert!(slot.publish_booted(gpu1.into_raw(), pci, gpu_id, 0));

        let mut called_gen1 = false;
        with_active_for_events_generation(gpu_id, gen1, |_kcb| {
            assert!(
                SlotGenLockGuard::test_available(),
                "ga10x_slot_gen_lock must be released before invoking f"
            );
            called_gen1 = true;
        });
        assert!(called_gen1);

        // Tear down gen1 and publish replacement gen2 for the same gpu_id.
        assert_eq!(end(gpu_id, false), Ok(()));
        let gen2 = slot.reserve(pci, gpu_id, 0x1016_0001, 0x3001);
        assert_ne!(gen1, gen2);
        let mut gpu2 = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu2.get().gpu_id = gpu_id;
        gpu2.get().pci = pci;
        let kcb2 = KcbQueue::alloc().unwrap();
        gpu2.get().ev.set_kcb(kcb2);
        gpu2.get().gsp = Ga10xGsp::test_state_with_hbm_baseline(pci, gpu_id, 0).into_raw();
        assert!(slot.publish_booted(gpu2.into_raw(), pci, gpu_id, 0));

        let mut stale_called = false;
        with_active_for_events_generation(gpu_id, gen1, |_kcb| {
            stale_called = true;
        });
        assert!(
            !stale_called,
            "stale generation must be rejected even after replacement generation is ACTIVE"
        );

        let mut called_gen2 = false;
        with_active_for_events_generation(gpu_id, gen2, |_kcb| {
            assert!(SlotGenLockGuard::test_available());
            called_gen2 = true;
        });
        assert!(called_gen2);

        assert_eq!(end(gpu_id, true), Ok(()));
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
    }

    #[test]
    fn aer_node_lock_timeout_purges_route_state_on_subsequent_retry() {
        use crate::gsp_bringup::{test_with_pci_register_writes, NodeLockGuard};
        use crate::gsp_route::{
            test_clear_fast_nonstall_state, test_has_client_root,
            test_seed_client_root_and_action,
        };
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        use std::cell::RefCell;

        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();
        test_clear_fast_nonstall_state();

        let gpu_id = 0x1017;
        let client = 0xc1d0_1017;
        let owner = 0x77;
        let source = 1;
        let ev_idx = 2;
        let pci = unsafe { fixture_pci_create() };
        let slot = &SLOTS[0];
        let generation = slot.reserve(pci, gpu_id, 0x1017_0001, 0x3002);
        let mut gpu = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
        gpu.get().gpu_id = gpu_id;
        gpu.get().pci = pci;
        let mut gsp = Ga10xGsp::test_booted_state_for_unload(pci, gpu_id, generation, false, 0, true);
        gsp.get().fw_family = GspFirmwareChipFamily::Gb20x;
        gsp.get().running = true;
        gpu.get().gsp = gsp.into_raw();
        assert!(slot.publish_booted(gpu.into_raw(), pci, gpu_id, 0));

        test_seed_client_root_and_action(gpu_id, client, owner, source, ev_idx, 1);
        assert!(test_has_client_root(gpu_id, client));

        let held_lock: RefCell<Option<NodeLockGuard>> = RefCell::new(None);
        let mut outcome = Ga10xEndOutcome::NotOwned;
        test_with_pci_register_writes(pci, [(0, 0x1b00_00a1)], None, || {
            outcome = quiesce_without_dma_with(
                gpu_id,
                Some(generation),
                |_, _| true,
                |_gpu| {
                    *held_lock.borrow_mut() = Some(NodeLockGuard::acquire());
                    true
                },
                Some(1),
            );
        });
        assert_eq!(outcome, Ga10xEndOutcome::TimedOut);
        assert_eq!(slot.snapshot().kind(), QUARANTINED_PERMANENT);
        assert!(slot.pending_route_purge.load(Ordering::Acquire));
        assert!(test_has_client_root(gpu_id, client));

        // Release the contending node lock; subsequent DMA retry under node lock must purge route state.
        held_lock.borrow_mut().take();
        {
            let _node_guard = NodeLockGuard::acquire();
            let _ = retry_retained_dma(pci);
        }
        assert!(!slot.pending_route_purge.load(Ordering::Acquire));
        assert!(
            !test_has_client_root(gpu_id, client),
            "route state must be purged once node lock is available on retry"
        );

        let _ = end(gpu_id, true);
        finish_remove(gpu_id);
        assert!(retry_retained_dma(pci));
        assert_eq!(unsafe { fixture_reap_abandoned_dma(pci) }, 1);
        test_clear_fast_nonstall_state();
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }
}
