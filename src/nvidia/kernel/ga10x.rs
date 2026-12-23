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

use crate::ga10x_events::Events;
use crate::ga10x_gsp::{
    self, Ga10xGsp, Heap, PciInfo, EBUSY, EINVAL, EIO, ENODEV, ENOMEM, EOPNOTSUPP, EREMOTEIO,
};
use crate::ga10x_mem::Ga10xMem;
use crate::ga10x_objects::{GoldenTemps, Objects, SysPool};
use crate::pci::{
    boot_dma_invalidated_for, nv_rs_pci_is_suspend_dma_revoked,
    nv_rs_pci_store_u32_release_for_gen, nv_rs_pci_suspend_dma_gen,
};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function};
use nv_rs_core::gpu::gsp_xid::ChannelProcess;
use nv_rs_core::gpu::gsp_rpc::{
    FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};

unsafe extern "C" {
    fn nv_rs_ga10x_gsp_enabled() -> bool;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_dsn(pci: *mut c_void) -> u64;
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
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
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_node_lock();
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_rmapi_node_trylock() -> i32;
    fn nv_rs_rmapi_node_unlock();
    fn nv_rs_acpi_sync_initial(pci: *mut c_void);
    fn nv_rs_acpi_invalidate_gpu(gpu_id: u32);
    /// Retires the UVM page tables in the GPU's kernel-side video memory (uvm_node.c); before `mem.fini`.
    fn nv_rs_uvm_vid_area_ending(gpu_id: u32);
    fn nv_rs_acpi_request_dnotifier(pci: *mut c_void);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gpc_clk_offset_mhz() -> i32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_mem_clk_offset_mhz() -> i32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_ga10x_schedule_deferred_retire(slot_idx: u32);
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
const DUP_OBJECT_PAYLOAD_BYTES: usize = 28;
const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;
/// GSP-RM could not be confirmed stopped on teardown (its DMA buffers were retained).
/// The slot stays reserved for `gpu_id` so no second GSP-RM instance can boot on top of it.
const QUARANTINED: u32 = 4;
const BOOTING_SUSPEND_LOST: u32 = 5;

struct Slot {
    state: AtomicU32,
    gpu_id: AtomicU32,
    gpu: AtomicPtr<Ga10xGpu>,
    pci_token: AtomicUsize,
    dsn: AtomicU64,
    dma_leaked: AtomicBool,
    pending_hbm_baseline: AtomicU32,
    dispatch_refs: AtomicU32,
    skipped_teardown_pending: AtomicBool,
    irq_closing: AtomicBool,
    /// Lock-free fail-closed mirror of whether this non-`FREE` slot has confirmed no attached IRQ
    /// owner. Updated under `nv_rs_rmapi_node_lock` so another GPU holding the global RMAPI mutex
    /// never vetoes a power transition for a GPU whose IRQ cleanup is already clear.
    irq_clear: AtomicBool,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    state: AtomicU32::new(FREE),
    gpu_id: AtomicU32::new(0),
    gpu: AtomicPtr::new(ptr::null_mut()),
    pci_token: AtomicUsize::new(0),
    dsn: AtomicU64::new(0),
    dma_leaked: AtomicBool::new(false),
    pending_hbm_baseline: AtomicU32::new(0),
    dispatch_refs: AtomicU32::new(0),
    skipped_teardown_pending: AtomicBool::new(false),
    irq_closing: AtomicBool::new(false),
    irq_clear: AtomicBool::new(false),
};
static SLOTS: [Slot; MAX_GPUS] = [EMPTY; MAX_GPUS];

/// Deferred `0x78`/`0x7e` kernel-callback join batch collected while holding
/// `nv_rs_rmapi_node_lock` and drained strictly outside that lock so an in-flight
/// callback re-entering RMAPI cannot deadlock.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NvRsKcbJoinBatch {
    pub mask: u32,
    pub seq: [u32; MAX_GPUS],
}

static PENDING_KCB_JOIN_MASK: AtomicU32 = AtomicU32::new(0);
static PENDING_KCB_JOIN_SEQ: [AtomicU32; MAX_GPUS] = [const { AtomicU32::new(0) }; MAX_GPUS];
#[cfg(test)]
static TEST_WAIT_ENDING_ENTERED: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_DEFERRED_RETIRE_SCHEDULED: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_DEFERRED_RETIRE_SLOT_MASK: AtomicU32 = AtomicU32::new(0);

#[inline]
fn schedule_deferred_retire(slot_idx: usize) {
    #[cfg(not(any(test, feature = "host")))]
    unsafe {
        nv_rs_ga10x_schedule_deferred_retire(slot_idx as u32);
    }
    #[cfg(test)]
    {
        TEST_DEFERRED_RETIRE_SCHEDULED.fetch_add(1, Ordering::Release);
        if slot_idx < MAX_GPUS {
            TEST_DEFERRED_RETIRE_SLOT_MASK.fetch_or(1u32 << slot_idx, Ordering::Release);
        }
    }
    #[cfg(all(feature = "host", not(test)))]
    let _ = slot_idx;
}

struct DispatchRefGuard(&'static Slot);

impl Drop for DispatchRefGuard {
    fn drop(&mut self) {
        let prev = self.0.dispatch_refs.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.0.skipped_teardown_pending.load(Ordering::SeqCst) {
            schedule_deferred_retire(self.0.slot_idx());
        }
    }
}

impl Slot {
    #[inline]
    fn slot_idx(&self) -> usize {
        let base = SLOTS.as_ptr() as usize;
        let cur = (self as *const Slot) as usize;
        let stride = core::mem::size_of::<Slot>();
        if cur >= base && stride != 0 {
            let idx = (cur - base) / stride;
            if idx < MAX_GPUS {
                return idx;
            }
        }
        0
    }
    fn try_pin_active_dispatch(&'static self, gpu_id: u32) -> Option<DispatchRefGuard> {
        if self.state.load(Ordering::Acquire) != ACTIVE
            || self.gpu_id.load(Ordering::Relaxed) != gpu_id
        {
            return None;
        }
        if self
            .dispatch_refs
            .fetch_update(Ordering::SeqCst, Ordering::Acquire, |c| c.checked_add(1))
            .is_err()
        {
            return None;
        }
        let guard = DispatchRefGuard(self);
        // Re-check `state` and `gpu_id` with SeqCst ordering after incrementing `dispatch_refs`
        // so teardown (which moves `ACTIVE -> ENDING` with SeqCst before loading `dispatch_refs`
        // with SeqCst) cannot observe 0 while a new modeset dispatch starts, and a recycled slot
        // belonging to another GPU is never dispatched.
        if self.state.load(Ordering::SeqCst) != ACTIVE
            || self.gpu_id.load(Ordering::Acquire) != gpu_id
        {
            return None;
        }
        Some(guard)
    }

    fn same_device(&self, pci: usize, dsn: u64) -> bool {
        let token = self.pci_token.load(Ordering::Relaxed);
        (token != 0 && token == pci) || (dsn != 0 && self.dsn.load(Ordering::Relaxed) == dsn)
    }

    fn wait_dispatch_refs_drain_with(
        &self,
        holds_node_lock: bool,
        mut unlock: impl FnMut(),
        mut relock: impl FnMut(),
    ) {
        let p = self.gpu.load(Ordering::Acquire);
        if !p.is_null() {
            unsafe { (&*p).ev.cancel_pending_kcbs() };
        }
        loop {
            // Take any deferred KCB joins recorded under `nv_rs_rmapi_node_lock` before
            // releasing the lock so a caller entering teardown with an unfinished join batch
            // does not wait on its own `dispatch_refs` pin (and no other node-lock holder
            // observes an unfinished `PENDING_KCB_JOIN_MASK`).
            let pending_joins = if holds_node_lock {
                take_pending_kcb_joins()
            } else {
                NvRsKcbJoinBatch {
                    mask: 0,
                    seq: [0; MAX_GPUS],
                }
            };
            if pending_joins.mask == 0 && self.dispatch_refs.load(Ordering::SeqCst) == 0 {
                return;
            }
            // Release `nv_rs_rmapi_lock` before waiting for an external KCB dispatcher or
            // deferred cancellation join waiter to drop its slot reference so PM/removal never
            // stalls unrelated RMAPI users (or deadlocks if a callback re-enters RMAPI or was
            // preempted before entering `dispatch_pending_kcb_slots`).
            // Re-check `dispatch_refs == 0` after re-acquiring the node mutex: while unlocked,
            // a concurrent `cancel_kernel_cb_*` (running under the node mutex) may still have
            // observed an in-flight IRQ-thread callback and pinned `dispatch_refs` for a
            // deferred `NvRsKcbJoinBatch`. Looping until `dispatch_refs == 0` is observed under
            // the mutex guarantees no live `NvRsKcbJoinBatch` exists before `self.gpu` is
            // detached or `FREE` is published.
            unlock();
            if pending_joins.mask != 0 {
                finish_pending_kcb_joins(&pending_joins);
            }
            while self.dispatch_refs.load(Ordering::SeqCst) != 0 {
                #[cfg(not(any(test, feature = "host")))]
                ga10x_gsp::sleep_us(50);
                #[cfg(any(test, feature = "host"))]
                core::hint::spin_loop();
            }
            relock();
        }
    }

    fn wait_dispatch_refs_drain(&self, holds_node_lock: bool) {
        self.wait_dispatch_refs_drain_with(
            holds_node_lock,
            || {
                #[cfg(not(any(test, feature = "host")))]
                if holds_node_lock {
                    unsafe { nv_rs_rmapi_node_unlock() };
                }
                #[cfg(any(test, feature = "host"))]
                let _ = holds_node_lock;
            },
            || {
                #[cfg(not(any(test, feature = "host")))]
                if holds_node_lock {
                    unsafe { nv_rs_rmapi_node_lock() };
                }
            },
        );
    }

    fn wait_ending_complete_with(
        &self,
        holds_node_lock: bool,
        unlock: impl FnOnce(),
        relock: impl FnOnce(),
    ) {
        if self.state.load(Ordering::Acquire) != ENDING {
            return;
        }
        // Take any deferred KCB joins recorded by this caller while holding
        // `nv_rs_rmapi_node_lock` before releasing the node lock. Otherwise a pending join
        // pin (`dispatch_refs += 1`) on this slot would deadlock with `ENDING` teardown
        // waiting for `dispatch_refs` to drain, and another node-lock holder could observe
        // our unfinished `PENDING_KCB_JOIN_MASK`.
        let pending_joins = if holds_node_lock {
            take_pending_kcb_joins()
        } else {
            NvRsKcbJoinBatch {
                mask: 0,
                seq: [0; MAX_GPUS],
            }
        };
        // Another teardown owns `ENDING` for this slot and may need `nv_rs_rmapi_node_lock`
        // after its KCB dispatch references drain. Release the node lock while waiting so
        // the owner can finish teardown and publish the terminal DMA/quarantine disposition.
        unlock();
        #[cfg(test)]
        TEST_WAIT_ENDING_ENTERED.fetch_add(1, Ordering::Release);
        if pending_joins.mask != 0 {
            finish_pending_kcb_joins(&pending_joins);
        }
        while self.state.load(Ordering::Acquire) == ENDING {
            #[cfg(not(any(test, feature = "host")))]
            ga10x_gsp::sleep_us(50);
            #[cfg(any(test, feature = "host"))]
            core::hint::spin_loop();
        }
        relock();
    }

    fn wait_ending_complete(&self, holds_node_lock: bool) {
        self.wait_ending_complete_with(
            holds_node_lock,
            || {
                #[cfg(not(any(test, feature = "host")))]
                if holds_node_lock {
                    unsafe { nv_rs_rmapi_node_unlock() };
                }
                #[cfg(any(test, feature = "host"))]
                let _ = holds_node_lock;
            },
            || {
                #[cfg(not(any(test, feature = "host")))]
                if holds_node_lock {
                    unsafe { nv_rs_rmapi_node_lock() };
                }
            },
        );
    }

    fn wait_irq_closing_complete_with(&self, unlock: impl FnOnce(), relock: impl FnOnce()) {
        if !self.irq_closing.load(Ordering::Acquire) {
            return;
        }
        // A deferred retirement worker (or concurrent teardown) owns an unlocked
        // `nv_rs_irq_close_lost()` for this slot and may re-enter RMAPI from its IRQ thread or
        // need `nv_rs_rmapi_node_lock` to publish completion. Release the node lock while waiting
        // so removal never deadlocks and PCI access is not retired until the IRQ thread exits.
        unlock();
        while self.irq_closing.load(Ordering::Acquire) {
            #[cfg(not(any(test, feature = "host")))]
            ga10x_gsp::sleep_us(1000);
            #[cfg(test)]
            std::thread::yield_now();
            #[cfg(all(feature = "host", not(test)))]
            core::hint::spin_loop();
        }
        relock();
    }

    fn wait_irq_closing_complete(&self, holds_node_lock: bool) {
        self.wait_irq_closing_complete_with(
            || unlock_node_if(holds_node_lock),
            || relock_node_if(holds_node_lock),
        );
    }

    fn finish_teardown(&self, pci: usize, dsn: u64, dma_leaked: bool, pending_hbm: u32) {
        let quarantine = dma_leaked || pending_hbm != 0;
        self.pci_token
            .store(if pending_hbm != 0 { pci } else { 0 }, Ordering::Relaxed);
        self.dsn
            .store(if quarantine { dsn } else { 0 }, Ordering::Relaxed);
        self.dma_leaked.store(dma_leaked, Ordering::Relaxed);
        self.pending_hbm_baseline
            .store(pending_hbm, Ordering::Relaxed);
        if !quarantine {
            self.skipped_teardown_pending
                .store(false, Ordering::Relaxed);
            self.irq_clear.store(true, Ordering::Release);
        } else if self.gpu.load(Ordering::Acquire).is_null()
            && !self.irq_closing.load(Ordering::Acquire)
        {
            self.irq_clear.store(true, Ordering::Release);
        }
        let state = if quarantine { QUARANTINED } else { FREE };
        let previous = self.state.swap(state, Ordering::Release);
        #[cfg(not(any(test, feature = "host")))]
        if previous == BOOTING_SUSPEND_LOST || previous == ENDING {
            unsafe { nv_rs_pci_notify_boot_ended() };
        }
        #[cfg(any(test, feature = "host"))]
        let _ = previous;
    }

    fn boot_publishable(&self) -> bool {
        self.state.load(Ordering::Acquire) == BOOTING
    }

    fn publish_booted(
        &self,
        gpu: *mut Ga10xGpu,
        pci: *mut c_void,
        dsn: u64,
        generation: u64,
    ) -> bool {
        debug_assert!(self.boot_publishable());
        self.pci_token.store(pci as usize, Ordering::Relaxed);
        self.dsn.store(dsn, Ordering::Relaxed);
        self.gpu.store(gpu, Ordering::Relaxed);
        let has_irq = !gpu.is_null() && unsafe { (&*gpu).ev.has_irq() };
        self.irq_clear.store(!has_irq, Ordering::Release);
        unsafe {
            nv_rs_pci_store_u32_release_for_gen(pci, self.state.as_ptr(), ACTIVE, generation) == 0
        }
    }

    fn retain_failed_boot_gpu(&self, gpu: *mut Ga10xGpu) {
        let has_irq = !gpu.is_null() && unsafe { (&*gpu).ev.has_irq() };
        self.gpu.store(gpu, Ordering::Relaxed);
        self.irq_clear.store(
            !has_irq && !self.irq_closing.load(Ordering::Acquire),
            Ordering::Release,
        );
    }

    fn retire_lost_boot(&self, mut gpu: Heap<Ga10xGpu>, gpu_id: u32, dsn: u64) {
        gpu.get().quarantine_skipped_teardown();
        let has_irq = gpu.get().ev.has_irq();
        self.irq_clear.store(
            !has_irq && !self.irq_closing.load(Ordering::Acquire),
            Ordering::Release,
        );
        self.retire_gpu(gpu.into_raw());
        self.finish_teardown(0, dsn, true, 0);
        crate::gsp_route::forget_gpu(gpu_id, None);
    }

    fn retire_quarantined_gpu(&self) {
        let p = self.gpu.load(Ordering::Acquire);
        if p.is_null() {
            self.skipped_teardown_pending
                .store(false, Ordering::Relaxed);
            return;
        }
        if self.skipped_teardown_pending.swap(false, Ordering::AcqRel) {
            unsafe { &mut *p }.quarantine_skipped_teardown();
        }
        self.retire_gpu(p);
    }

    /// Takes any still-attached IRQ owner from a `QUARANTINED` slot while pinning
    /// `dispatch_refs` and marking `irq_closing` so `self.gpu` cannot be freed and D3hot
    /// transitions wait until the unlocked IRQ close finishes.
    fn take_quarantined_irq_for_close(&self) -> Option<(*mut c_void, *mut Ga10xGpu)> {
        if self.state.load(Ordering::Acquire) != QUARANTINED {
            return None;
        }
        let p = self.gpu.load(Ordering::Acquire);
        if p.is_null() {
            return None;
        }
        let irq = unsafe { (&*p).ev.take_irq() };
        if irq.is_null() {
            return None;
        }
        self.dispatch_refs.fetch_add(1, Ordering::SeqCst);
        self.irq_clear.store(false, Ordering::Release);
        self.irq_closing.store(true, Ordering::Release);
        Some((irq, p))
    }

    /// Completes an unlocked `nv_rs_irq_close_lost(irq)` started by
    /// [`Self::take_quarantined_irq_for_close`].
    fn finish_quarantined_irq_close(&self, irq: *mut c_void, p: *mut Ga10xGpu, close_rc: i32) {
        if close_rc != 0 {
            unsafe { (&*p).ev.restore_irq(irq) };
            ga10x_gsp::note(
                unsafe { (&*p).pci },
                b"events: lost irq close failed (rc, GPU)\0",
                close_rc as u64,
                u64::from(unsafe { (&*p).gpu_id }),
                0,
                0,
            );
        } else {
            unsafe { (&*p).ev.clear_after_irq_closed() };
            self.irq_clear.store(true, Ordering::Release);
        }
        self.irq_closing.store(false, Ordering::Release);
        let prev = self.dispatch_refs.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && close_rc != 0 && self.skipped_teardown_pending.load(Ordering::SeqCst) {
            schedule_deferred_retire(self.slot_idx());
        }
    }

    fn retire_gpu(&self, gpu: *mut Ga10xGpu) {
        self.retire_with(gpu, |gpu| {
            let abandoned = unsafe { &mut *gpu }.abandon_dma();
            if abandoned {
                drop(unsafe { Heap::from_raw(gpu) });
            }
            abandoned
        });
    }

    fn retire_with(&self, gpu: *mut Ga10xGpu, abandon: impl FnOnce(*mut Ga10xGpu) -> bool) {
        if !gpu.is_null() {
            let retained = if abandon(gpu) { ptr::null_mut() } else { gpu };
            self.gpu.store(retained, Ordering::Release);
        }
    }

    fn try_pending_hbm(&self, pci: usize, dsn: u64, restore: impl FnOnce(u32) -> bool) -> bool {
        let pending = self.pending_hbm_baseline.load(Ordering::Relaxed);
        if self.same_device(pci, dsn) && !restore(pending) {
            return false;
        }
        self.finish_teardown(0, 0, false, 0);
        true
    }
}

/// A driver profile's GSP-RM boot of a GPU is tried once until it is confirmed over: after a failed boot later opens of
/// that GPU are refused instead of booting GSP-RM again on it; a GPU whose GSP-RM was stopped cleanly (`end`: falcons
/// and DMA confirmed stopped, nothing left to restore, e.g. for suspend or RTD3) is re-armed, so the open after resume
/// boots it again, and so is one whose open failed before GSP-RM's boot started (an allocation before
/// `ga10x_gsp::boot`). Other GPUs keep their own attempt. An entry is a GPU that was tried: its PCI address
/// ([`GMC_TRIED_ID`], `gpu_id + 1`, 0: free) and its whole PCIe device serial number ([`GMC_TRIED_DSN`]), so another
/// card later found at the same address is a GPU of its own (a card without a serial number cannot be told apart and
/// stays refused). An address holds one entry: a different card found there replaces the previous card's entry, since
/// that card was physically removed (a logical remove and rescan of the same card keeps its serial number, and so its
/// refusal). The table only fills when more addresses than [`GMC_TRIED_ENTRIES`] had a failed boot. A free entry is
/// claimed by its address (compare-exchange), so two GPUs never share one; an entry's serial number is only written
/// by the boot or the stop of the GPU at that address. The slot quarantine is separate and is not touched here.
static GMC_TRIED_ID: [AtomicU64; GMC_TRIED_ENTRIES] =
    [const { AtomicU64::new(0) }; GMC_TRIED_ENTRIES];
static GMC_TRIED_DSN: [AtomicU64; GMC_TRIED_ENTRIES] =
    [const { AtomicU64::new(0) }; GMC_TRIED_ENTRIES];
const GMC_TRIED_ENTRIES: usize = 32;

/// The entry of the GPU at `gpu_id` (whichever card), if any.
fn gmc_entry(gpu_id: u32) -> Option<usize> {
    let id = u64::from(gpu_id) + 1;
    GMC_TRIED_ID
        .iter()
        .position(|t| t.load(Ordering::Acquire) == id)
}

/// Records the first GMCAPI boot of the GPU at `gpu_id` with serial number `dsn`; `true` when it was tried already
/// (or no entry is left to record it).
fn gmc_tried_before(gpu_id: u32, dsn: u64) -> bool {
    // the entry of another card at this address is taken over, else a free one is claimed
    match gmc_entry(gpu_id) {
        Some(i) if GMC_TRIED_DSN[i].load(Ordering::Acquire) == dsn => true,
        Some(i) => {
            GMC_TRIED_DSN[i].store(dsn, Ordering::Release);
            false
        }
        None => {
            let id = u64::from(gpu_id) + 1;
            for (i, t) in GMC_TRIED_ID.iter().enumerate() {
                if t.compare_exchange(0, id, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    GMC_TRIED_DSN[i].store(dsn, Ordering::Release);
                    return false;
                }
            }
            true
        }
    }
}

/// A clean stop of the GMCAPI GSP-RM of the card at `gpu_id` with serial number `dsn` (see [`GMC_TRIED_ID`]): its
/// next open may boot it again. Only that card's entry is cleared; another card's failed attempt at the same address
/// stays.
fn gmc_rearm(gpu_id: u32, dsn: u64) {
    if let Some(i) = gmc_entry(gpu_id) {
        if GMC_TRIED_DSN[i].load(Ordering::Acquire) == dsn {
            GMC_TRIED_ID[i].store(0, Ordering::Release);
        }
    }
}

/// GR context buffers of a GA102 by `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID` (GRAPHICS 0,
/// GRAPHICS_PM 9, PATCH 0x10, BUNDLE_CB 0x11, PAGEPOOL_GLOBAL 0x12, ATTRIBUTE_CB 0x13, RTV_CB_GLOBAL 0x14,
/// FECS_EVENT 0x17, PRIV_ACCESS_MAP 0x18), from GSP-RM.
pub(crate) const GR_ENGINE_IDS: usize = 0x1a;

/// One bound Display Context DMA hash-table entry in `disp_instmem_pa`.
#[derive(Clone, Copy, Default)]
pub(crate) struct DispInstBind {
    pub used: bool,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubdevCtrlErr {
    Transport,
    RmTransient,
    RmPermanent,
}

/// Two elements: a control larger than one element (0x2080e0af, 80904 B, `nvidia-smi -lgc`) plus its header goes
/// as a large RPC (`Ga10xGsp::rpc_large`), and its reply is joined here.
pub(crate) const SCRATCH_BYTES: usize = 2 * fw::MAX_ELEMENT_BYTES;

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
    fn boot_rm(&mut self) -> Result<(), i32> {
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
        // `gpuDestroyRusdMemory_IMPL` -> `_gpushareddataDestroyGsp`: GSP-RM lets go of the buffer first (errors are
        // only logged); the buffer itself is the RM API node's, released when the GPU goes
        if self.rusd_linked {
            let mut p = nv_rs_core::rmapi::rusd::init_params(false, 0);
            let _ =
                self.internal_control(nv_rs_core::rmapi::rusd::cmd_init_user_shared_data(), &mut p);
            self.rusd_linked = false;
        }
        crate::ga10x_events::stop(self, true);
        let down = crate::ga10x_scrub::teardown(self);
        self.apply_scrub_release(down);
        crate::ga10x_objects::release_all(self);
        for i in [3usize, 4, 5, 6, 10, 11] {
            let (pa, sz) = (self.gr_global_pa[i], self.gr_global_size[i]);
            self.mem.free(pa, sz);
        }
        if self.disp_instmem_pa != 0 {
            self.mem.free(self.disp_instmem_pa, 0x1_0000);
            self.disp_instmem_pa = 0;
        }
        self.mem.fini();
        let mut dma_leaked = false;
        let mut pending_hbm_baseline = 0u32;
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() {
            let fini = unsafe { &mut *gsp_ptr }.fini();
            if fini.dma_closed {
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
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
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
    fn quarantine_skipped_teardown(&mut self) {
        crate::ga10x_events::stop(self, false);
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
        if s.state.load(Ordering::Acquire) == ACTIVE && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                return Some(unsafe { &mut *p });
            }
        }
    }
    None
}

/// `f` on every published GA10x GPU. The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active(mut f: impl FnMut(&mut Ga10xGpu)) {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                f(unsafe { &mut *p });
            }
        }
    }
}

fn record_pending_kcb_join(slot_idx: usize, seq: u32) {
    let bit = 1u32 << slot_idx;
    PENDING_KCB_JOIN_SEQ[slot_idx].store(seq, Ordering::Release);
    let prev = PENDING_KCB_JOIN_MASK.fetch_or(bit, Ordering::AcqRel);
    if (prev & bit) == 0 {
        SLOTS[slot_idx].dispatch_refs.fetch_add(1, Ordering::SeqCst);
    }
}

/// Takes any deferred `0x78`/`0x7e` callback joins recorded under `nv_rs_rmapi_node_lock`.
/// Must be called while still holding `nv_rs_rmapi_node_lock`; pass the returned batch to
/// [`finish_pending_kcb_joins`] immediately after releasing `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn take_pending_kcb_joins() -> NvRsKcbJoinBatch {
    let mask = PENDING_KCB_JOIN_MASK.swap(0, Ordering::AcqRel);
    let mut batch = NvRsKcbJoinBatch {
        mask,
        seq: [0; MAX_GPUS],
    };
    if mask != 0 {
        for (i, slot_seq) in batch.seq.iter_mut().enumerate() {
            if (mask & (1u32 << i)) != 0 {
                *slot_seq = PENDING_KCB_JOIN_SEQ[i].load(Ordering::Acquire);
            }
        }
    }
    batch
}

/// Joins any currently executing `0x78`/`0x7e` callbacks recorded by [`take_pending_kcb_joins`]
/// and releases the slot `dispatch_refs` pins that kept `s.gpu` alive across the wait.
///
/// Caller must NOT hold `nv_rs_rmapi_node_lock` (or `nv_rs_rm_api_lock`) so a running callback
/// that re-enters RMAPI can finish without deadlocking.
#[inline(never)]
pub(crate) fn finish_pending_kcb_joins(batch: &NvRsKcbJoinBatch) {
    if batch.mask == 0 {
        return;
    }
    for (i, s) in SLOTS.iter().enumerate() {
        if (batch.mask & (1u32 << i)) == 0 {
            continue;
        }
        let p = s.gpu.load(Ordering::Acquire);
        if !p.is_null() {
            unsafe { (&*p).ev.wait_kernel_cb_exec(batch.seq[i]) };
        }
        let prev = s.dispatch_refs.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && s.skipped_teardown_pending.load(Ordering::SeqCst) {
            schedule_deferred_retire(i);
        }
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga10x_take_pending_kcb_joins(out: *mut NvRsKcbJoinBatch) {
    if out.is_null() {
        return;
    }
    unsafe { *out = take_pending_kcb_joins() };
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga10x_finish_pending_kcb_joins(batch: *const NvRsKcbJoinBatch) {
    if batch.is_null() {
        return;
    }
    finish_pending_kcb_joins(unsafe { &*batch });
}

/// Cancels queued `0x78`/`0x7e` callbacks for `(client, handle)` (or all callbacks for
/// `client` when `handle == 0`) on `gpu_id`, including `ENDING` and `QUARANTINED` slots that
/// still retain `s.gpu` for live callback ownership. If a matching callback is currently
/// executing on another thread, pins `dispatch_refs` and records a deferred join to be completed
/// outside `nv_rs_rmapi_node_lock` via [`take_pending_kcb_joins`] + [`finish_pending_kcb_joins`].
/// A callback freeing its own event on the executing thread skips self-joining.
/// Returns `true` if a slot for `gpu_id` was found.
///
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn cancel_kernel_cb_for_gpu(gpu_id: u32, client: u32, handle: u32) -> bool {
    let mut matched = false;
    for (i, s) in SLOTS.iter().enumerate() {
        let st = s.state.load(Ordering::Acquire);
        if matches!(st, ACTIVE | ENDING | QUARANTINED)
            && s.gpu_id.load(Ordering::Acquire) == gpu_id
        {
            matched = true;
            let p = s.gpu.load(Ordering::Acquire);
            if !p.is_null() {
                if let Some(seq) = unsafe { (&*p).ev.cancel_queued_kernel_cb(client, handle) } {
                    record_pending_kcb_join(i, seq);
                }
            }
        }
    }
    matched
}

/// Cancels queued `0x78`/`0x7e` callbacks for `(client, handle)` (or all callbacks for
/// `client` when `handle == 0`) across all `ACTIVE`, `ENDING`, and `QUARANTINED` slots that
/// still retain `s.gpu`. Any currently executing matching callback is pinned and deferred to
/// [`take_pending_kcb_joins`] + [`finish_pending_kcb_joins`] outside `nv_rs_rmapi_node_lock`.
///
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn cancel_kernel_cb_all(client: u32, handle: u32) {
    for (i, s) in SLOTS.iter().enumerate() {
        let st = s.state.load(Ordering::Acquire);
        if matches!(st, ACTIVE | ENDING | QUARANTINED) {
            let p = s.gpu.load(Ordering::Acquire);
            if !p.is_null() {
                if let Some(seq) = unsafe { (&*p).ev.cancel_queued_kernel_cb(client, handle) } {
                    record_pending_kcb_join(i, seq);
                }
            }
        }
    }
}

/// Returns whether `gpu_id` currently has a GA10x slot in `ENDING` (teardown is waiting for
/// external callback references to drain before confirming stop or publishing quarantine).
pub(crate) fn is_ending(gpu_id: u32) -> bool {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ENDING && s.gpu_id.load(Ordering::Acquire) == gpu_id {
            return true;
        }
    }
    false
}

#[cfg(test)]
pub(crate) fn test_wait_ending_entered_count() -> u32 {
    TEST_WAIT_ENDING_ENTERED.load(Ordering::Acquire)
}

/// Waits for any `ENDING` GA10x slot belonging to `gpu_id` to finish teardown and publish its
/// terminal state. Returns `true` if a wait occurred (temporarily dropping and re-acquiring
/// `nv_rs_rmapi_node_lock`). Caller must hold `nv_rs_rmapi_node_lock`.
pub(crate) fn wait_ending_complete(gpu_id: u32) -> bool {
    let mut waited = false;
    for s in SLOTS.iter() {
        if s.gpu_id.load(Ordering::Acquire) == gpu_id && s.state.load(Ordering::Acquire) == ENDING {
            s.wait_ending_complete(true);
            waited = true;
        }
    }
    waited
}

/// Returns whether any active GA10x GPU currently has deferred `0x78`/`0x7e` kernel callbacks
/// pending. Caller must hold `nv_rs_rmapi_lock`.
pub(crate) fn has_pending_kcb_slots() -> bool {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) != ACTIVE {
            continue;
        }
        let p = s.gpu.load(Ordering::Relaxed);
        if !p.is_null() && unsafe { (*p).ev.has_pending_kcb() } {
            return true;
        }
    }
    false
}

/// Acquires a per-slot lifetime reference on the first active GA10x GPU at or after `start_slot`
/// that currently has pending `0x78`/`0x7e` kernel callbacks. Returns a single-bit mask
/// (`1u32 << slot`) or `0` if no such slot exists. The acquired bit MUST be released by calling
/// [`dispatch_pending_kcb_slots`].
///
/// Acquiring one slot at a time avoids pinning unrelated GPU slots while an earlier GPU's
/// callbacks are executing, so teardown on another GPU never spins behind unrelated callbacks.
///
/// Caller must hold `nv_rs_rmapi_lock`.
pub(crate) fn acquire_pending_kcb_slot(start_slot: u32) -> u32 {
    let start = start_slot as usize;
    if start >= SLOTS.len() {
        return 0;
    }
    for (i, s) in SLOTS.iter().enumerate().skip(start) {
        if s.state.load(Ordering::Acquire) != ACTIVE {
            continue;
        }
        let p = s.gpu.load(Ordering::Relaxed);
        if p.is_null() {
            continue;
        }
        if unsafe { (&*p).ev.has_pending_kcb() }
            && s.dispatch_refs
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
                .is_ok()
        {
            return 1u32 << i;
        }
    }
    0
}

/// Dispatches pending `0x78`/`0x7e` kernel callbacks for every slot bit in `mask` and releases
/// each slot's lifetime reference acquired by [`acquire_pending_kcb_slot`].
///
/// Caller MUST NOT hold `nv_rs_rmapi_lock`, `nv_rs_rm_api_lock`, or `nvidia-modeset.ko` locks.
pub(crate) fn dispatch_pending_kcb_slots(mask: u32) {
    for (i, s) in SLOTS.iter().enumerate() {
        if (mask & (1u32 << i)) == 0 {
            continue;
        }
        let _guard = DispatchRefGuard(s);
        let p = s.gpu.load(Ordering::Acquire);
        if !p.is_null() {
            unsafe { (&*p).ev.dispatch_kernel_cbs() };
        }
    }
}

/// Dispatches pending `0x78`/`0x7e` kernel callbacks for `gpu_id` outside `nv_rs_rmapi_lock`,
/// acquiring a `dispatch_refs` pin (and re-checking `ACTIVE` after the increment) so concurrent
/// teardown waits for callbacks to finish before freeing `Ga10xGpu`.
pub(crate) fn dispatch_pending_kcb_for_gpu(gpu_id: u32) {
    for s in SLOTS.iter() {
        let Some(_guard) = s.try_pin_active_dispatch(gpu_id) else {
            continue;
        };
        let p = s.gpu.load(Ordering::Acquire);
        if !p.is_null() {
            unsafe { (&*p).ev.dispatch_kernel_cbs() };
        }
        return;
    }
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
    SLOTS
        .iter()
        .any(|s| s.state.load(Ordering::Acquire) == ACTIVE)
}

pub(crate) fn is_ga10x(gpu_id: u32) -> bool {
    get(gpu_id).is_some()
}
#[inline(never)]
fn boot(pci: *mut c_void, gpu_id: u32) -> Result<(), i32> {
    let suspend_gen = unsafe { nv_rs_pci_suspend_dma_gen(pci) };
    if crate::gsp_bringup::native_dma_quarantined(gpu_id) {
        ga10x_gsp::error(
            pci,
            b"GSP-RM slot quarantined after skipped or failed teardown: hardware reset required (gpu_id)\0",
            u64::from(gpu_id),
            0,
            0,
            0,
        );
        return Err(EBUSY);
    }
    let cur_dsn = unsafe { nv_rs_pci_dsn(pci) };
    #[cfg(not(test))]
    let reserve_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    // Check any quarantined slot for this `gpu_id`:
    // - If DMA/falcons were not confirmed stopped (`dma_leaked`), refuse new boots until hardware reset.
    // - If quarantined solely for an unrestored GA100 HBM baseline, retry the baseline restore when
    //   bound to the same device (`pci_token` or matching non-zero PCIe DSN) and clear quarantine
    //   only after verified readback.
    for o in SLOTS.iter() {
        if o.state.load(Ordering::Acquire) != QUARANTINED
            || o.gpu_id.load(Ordering::Acquire) != gpu_id
        {
            continue;
        }
        if o.dma_leaked.load(Ordering::Acquire) {
            ga10x_gsp::error(
                pci,
                b"GSP-RM slot quarantined after unconfirmed stop: hardware reset required (gpu_id)\0",
                u64::from(gpu_id),
                0,
                0,
                0,
            );
            return Err(EBUSY);
        }
        let pending = o.pending_hbm_baseline.load(Ordering::Acquire);
        if pending == 0 {
            continue;
        }
        if !o.try_pending_hbm(pci as usize, cur_dsn, |pending| {
            ga10x_gsp::retry_ga100_hbm_baseline_restore(pci, pending)
        }) {
            ga10x_gsp::error(
                pci,
                b"GA100 HBM baseline restore retry failed: hardware reset required (gpu_id, coeff)\0",
                u64::from(gpu_id), u64::from(pending), 0, 0,
            );
            return Err(EBUSY);
        }
    }
    if SLOTS.iter().any(|s| {
        s.state.load(Ordering::Acquire) != FREE && s.gpu_id.load(Ordering::Relaxed) == gpu_id
    }) || crate::gsp_bringup::native_dma_quarantined(gpu_id)
    {
        return Err(EBUSY);
    }
    let slot = SLOTS
        .iter()
        .find(|s| s.state.load(Ordering::Acquire) == FREE)
        .ok_or(-28)?;
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.dma_leaked.store(false, Ordering::Relaxed);
    slot.irq_clear.store(false, Ordering::Relaxed);
    slot.state.store(BOOTING, Ordering::Release);
    // recorded only here, once every check that refuses without touching the GPU has passed: an open refused
    // above (quarantine, no slot, a racing boot) does not use up the GPU's one GMCAPI boot
    if ga10x_gsp::gmc_active() && gmc_tried_before(gpu_id, cur_dsn) {
        slot.state.store(FREE, Ordering::Release);
        ga10x_gsp::note(
            pci,
            b"gmc: GSP-RM boot on this GPU failed or was not confirmed stopped in this module load: open refused without booting again (gpu)\0",
            u64::from(gpu_id),
            0,
            0,
            0,
        );
        return Err(ga10x_gsp::EOPNOTSUPP);
    }
    #[cfg(not(test))]
    drop(reserve_guard);
    // set once the boot reaches its first step that can start firmware on a falcon, or when teardown could not confirm
    // the falcons stopped: a clean failure before that (the allocations below, a firmware file missing or refused,
    // LibOS / WPR2 setup) started nothing on the falcons and is no boot attempt
    let mut firmware_started = false;
    let r = (|| -> Result<(Heap<Ga10xGpu>, Result<(), i32>), (i32, bool, u32)> {
        // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
        let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or((ENOMEM, false, 0))?;
        let g = h.get();
        g.gpu_id = gpu_id;
        g.pci = pci;
        g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
        if g.scratch.is_null() {
            return Err((ENOMEM, false, 0));
        }
        let Some(state) = ga10x_gsp::alloc_state() else {
            ga10x_gsp::free(g.scratch);
            return Err((ENOMEM, false, 0));
        };
        g.gsp = match ga10x_gsp::boot(state, pci, suspend_gen) {
            Ok(gsp) => gsp.into_raw(),
            Err(failed) => {
                firmware_started =
                    failed.launch_reached || failed.dma_leaked || failed.pending_hbm != 0;
                ga10x_gsp::free(g.scratch);
                g.scratch = ptr::null_mut();
                if let Some(gsp) = failed.retained {
                    g.gsp = gsp.into_raw();
                    slot.retain_failed_boot_gpu(h.into_raw());
                }
                return Err((failed.error, failed.dma_leaked, failed.pending_hbm));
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
    let publish_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    match r {
        Ok((mut h, rm)) => {
            if !slot.boot_publishable()
                || crate::gsp_bringup::native_dma_quarantined(gpu_id)
                || unsafe {
                    nv_rs_pci_is_removed(pci) || boot_dma_invalidated_for(pci, suspend_gen)
                }
            {
                slot.retire_lost_boot(h, gpu_id, cur_dsn);
                return Err(EIO);
            }
            if let Err(e) = rm {
                ga10x_gsp::error(
                    pci,
                    b"kernel-side RM setup failed: GSP-RM unloaded (error)\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
                let (dma_leaked, pending_hbm) = h.get().teardown();
                let has_irq = h.get().ev.has_irq();
                slot.irq_clear.store(
                    !has_irq && !slot.irq_closing.load(Ordering::Acquire),
                    Ordering::Release,
                );
                if dma_leaked {
                    slot.retire_gpu(h.into_raw());
                } else if pending_hbm == 0 {
                    // GSP-RM and the falcons confirmed stopped and its DMA closed (`teardown`): the same clean stop
                    // that `end` re-arms after, so the next open boots it again, as stock retries `rm_init_adapter` on
                    // the next open after a failed one (615 nv.c `nv_start_device`); a stop it cannot confirm stays
                    // refused and quarantined
                    gmc_rearm(gpu_id, cur_dsn);
                    ga10x_gsp::note(
                        pci,
                        b"gmc: GSP-RM stopped cleanly after a failed setup; the next open boots it again (gpu)\0",
                        u64::from(gpu_id),
                        0,
                        0,
                        0,
                    );
                }
                slot.finish_teardown(pci as usize, cur_dsn, dma_leaked, pending_hbm);
                return Err(e);
            }
            let booted_ver = unsafe { (*h.get().gsp).booted_driver_version() };
            if !slot.publish_booted(h.get(), pci, cur_dsn, suspend_gen) {
                slot.retire_lost_boot(h, gpu_id, cur_dsn);
                return Err(EIO);
            }
            // Xids an init RPC wait queued while the slot was BOOTING: the event retry found no published GPU then
            unsafe { (*h.get().gsp).xids_later() };
            let _ = h.into_raw();
            {
                let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
                nv_rs_core::rmapi::client::sync_auto_booted_driver_version(booted_ver);
            }
            // Facts and the armed scrubber are published before this lock drops, so a
            // client alloc cannot run against a heap whose scrubber is still down.
            #[cfg(not(test))]
            {
                publish_heap_locked(gpu_id);
                drop(publish_guard);
            }
            Ok(())
        }
        Err((e, dma_leaked, pending_hbm)) => {
            if !firmware_started && !dma_leaked {
                gmc_rearm(gpu_id, cur_dsn);
            }
            slot.finish_teardown(pci as usize, cur_dsn, dma_leaked, pending_hbm);
            Err(e)
        }
    }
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
fn publish_heap_locked(gpu_id: u32) {
    if let Some(g) = get(gpu_id) {
        let (base, last, uuid) = (g.mem.client_base, g.mem.client_last, g.mem.info.uuid);
        let (mobile, gcx) = (g.mem.info.is_mobile, g.mem.info.gcx);
        unsafe { crate::rmapi_node::ga10x_facts(gpu_id, base, last, uuid, mobile, gcx) };
        start_client_heap_scrub(gpu_id, g, base, last);
    }
}

/// The facts nvdriver's RM API node needs about the GPU: the user video-memory range and the UUID.
#[inline(never)]
fn publish_facts(gpu_id: u32) {
    // the GPU is looked up and read under the lock: its removal (`end`) frees it under the same lock
    unsafe { nv_rs_rmapi_node_lock() };
    publish_heap_locked(gpu_id);
    if let Some(g) = get(gpu_id) {
        unsafe { crate::rmapi_node::ga10x_rusd_link(g) };
        g.apply_boot_clock_offsets_locked();
        g.poll_telemetry_locked(true);
    }
    unsafe { nv_rs_rmapi_node_unlock() };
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
    if get(gpu_id).is_none() {
        boot(pci, gpu_id)?;
    }
    publish_facts(gpu_id);
    sync_acpi_power_initial(pci);
    if level >= 9 {
        let park_err = unsafe {
            nv_rs_rm_api_lock();
            let rc = nv_rs_runtime_park(pci);
            nv_rs_rm_api_unlock();
            rc
        };
        // Idempotent if `nv_rs_rmapi_node_gpu_remove` already ended `gpu_id`.
        // Must run outside `nv_rs_rm_api_lock` and under `nv_rs_rmapi_node_lock`
        // to match `nv_rs_rmapi_gpu_remove` and serialize against concurrent RM ioctls.
        unsafe { nv_rs_rmapi_node_lock() };
        let end_res = if matches!(park_err, EIO | ENODEV)
            || unsafe { nv_rs_pci_is_removed(pci) || nv_rs_pci_is_suspend_dma_revoked(pci) }
        {
            mark_suspend_teardown_skipped(gpu_id);
            Err(EIO)
        } else {
            end(gpu_id, false)
        };
        crate::gsp_route::forget_gpu(gpu_id, None);
        unsafe { nv_rs_rmapi_node_unlock() };
        if park_err < 0 {
            return Err(park_err);
        }
        end_res?;
    }
    Ok(())
}

/// Ends GSP-RM under the RM API node lock, preserving a bound PCI identity across suspend.
/// Returns `Ok(())` when teardown confirmed GSP DMA stopped (or no active/quarantined slot existed),
/// or `Err(EIO)` when teardown failed to confirm stop or the slot remains quarantined.
#[inline(never)]
pub(crate) fn end(gpu_id: u32, removing: bool) -> Result<(), i32> {
    end_with_restore(
        gpu_id,
        removing,
        true,
        ga10x_gsp::retry_ga100_hbm_baseline_restore,
    )
}

fn end_with_restore(
    gpu_id: u32,
    removing: bool,
    holds_node_lock: bool,
    restore: impl Fn(*mut c_void, u32) -> bool,
) -> Result<(), i32> {
    let mut result = Ok(());
    for (idx, s) in SLOTS.iter().enumerate() {
        loop {
            if s.gpu_id.load(Ordering::Acquire) != gpu_id {
                break;
            }
            if s.state
                .compare_exchange(ACTIVE, ENDING, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
            {
                s.irq_clear.store(false, Ordering::Release);
                unsafe { nv_rs_uvm_vid_area_ending(gpu_id) };
                // `ga10x::get(gpu_id)` can no longer return `p`. Drain every in-flight
                // lock-decoupled fast semsurf pin on `gpu_id` BEFORE `Heap::from_raw(p)`
                // tears down or frees `Ga10xGpu`.
                crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
                s.wait_dispatch_refs_drain(holds_node_lock);
                let skipped_teardown = s.skipped_teardown_pending.swap(false, Ordering::AcqRel);
                let mut dma_leaked = skipped_teardown;
                let mut pending_hbm = 0u32;
                let mut pci_raw = ptr::null_mut();
                let mut dsn = 0u64;
                let mut gmc = false;
                let mut stopped = false;
                if skipped_teardown {
                    // Keep `s.gpu` discoverable in the `ENDING` slot while the node mutex is
                    // dropped for the IRQ-thread join so a concurrent registration free still
                    // finds the GPU and joins any live callback before freeing caller-owned state.
                    let p_keep = s.gpu.load(Ordering::Acquire);
                    if !p_keep.is_null() {
                        let irq = unsafe { (&*p_keep).ev.take_irq() };
                        if !irq.is_null() {
                            s.irq_closing.store(true, Ordering::Release);
                            unlock_node_if(holds_node_lock);
                            let close_rc = unsafe { crate::ga10x_events::close_lost_irq_raw(irq) };
                            relock_node_if(holds_node_lock);
                            if close_rc != 0 {
                                unsafe { (&*p_keep).ev.restore_irq(irq) };
                            } else {
                                unsafe { (&*p_keep).ev.clear_after_irq_closed() };
                            }
                            s.irq_closing.store(false, Ordering::Release);
                        }
                        // Drain any `dispatch_refs` acquired by a concurrent `cancel_kernel_cb`
                        // while the node mutex was dropped for the IRQ join.
                        s.wait_dispatch_refs_drain(holds_node_lock);
                    }
                    let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
                    if let Some(mut h) = unsafe { Heap::from_raw(p) } {
                        pci_raw = h.get().pci;
                        gmc = h.get().gmc();
                        dsn = unsafe { nv_rs_pci_dsn(pci_raw) };
                        h.get().quarantine_skipped_teardown();
                        let has_irq = h.get().ev.has_irq();
                        s.irq_clear.store(
                            !has_irq && !s.irq_closing.load(Ordering::Acquire),
                            Ordering::Release,
                        );
                        s.retire_gpu(h.into_raw());
                    }
                } else {
                    let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
                    if let Some(mut h) = unsafe { Heap::from_raw(p) } {
                        pci_raw = h.get().pci;
                        gmc = h.get().gmc();
                        dsn = unsafe { nv_rs_pci_dsn(pci_raw) };
                        (dma_leaked, pending_hbm) = h.get().teardown();
                        let has_irq = h.get().ev.has_irq();
                        s.irq_clear.store(
                            !has_irq && !s.irq_closing.load(Ordering::Acquire),
                            Ordering::Release,
                        );
                        stopped = true;
                        if dma_leaked {
                            s.retire_gpu(h.into_raw());
                        }
                    }
                }
                dma_leaked |= s.dma_leaked.load(Ordering::Acquire);
                unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
                if stopped && !dma_leaked {
                    unsafe { crate::rmapi_node::on_ga10x_dma_quiesced(gpu_id) };
                }
                if !dma_leaked && pending_hbm != 0 && !pci_raw.is_null() {
                    // One final direct BAR0 retry before releasing the device; clear quarantine if verified.
                    if restore(pci_raw, pending_hbm) {
                        pending_hbm = 0;
                    } else {
                        ga10x_gsp::error(
                            pci_raw,
                            b"GA100 HBM baseline restore failed on teardown: hardware reset required (coeff)\0",
                            u64::from(pending_hbm),
                            0,
                            0,
                            0,
                        );
                    }
                }
                let quarantine = dma_leaked || pending_hbm != 0;
                if quarantine {
                    result = Err(EIO);
                }
                if gmc && stopped && !dma_leaked {
                    // GSP-RM confirmed stopped after a successful boot: the next open boots it again
                    gmc_rearm(gpu_id, s.dsn.load(Ordering::Relaxed));
                    if !quarantine && !pci_raw.is_null() {
                        ga10x_gsp::note(
                            pci_raw,
                            b"gmc: GSP-RM stopped cleanly; the next open boots it again (gpu)\0",
                            u64::from(gpu_id),
                            0,
                            0,
                            0,
                        );
                    }
                }
                let token = if removing { 0 } else { pci_raw as usize };
                s.finish_teardown(token, dsn, dma_leaked, pending_hbm);
                #[cfg(not(feature = "host"))]
                crate::uvm_interface_ffi::notify_backing_retirement();
                break;
            }
            if s.state.load(Ordering::Acquire) == ENDING {
                s.wait_ending_complete(holds_node_lock);
                continue;
            }
            if s.state.load(Ordering::Acquire) == QUARANTINED
                && s.pending_hbm_baseline.load(Ordering::Acquire) != 0
                && !s.dma_leaked.load(Ordering::Acquire)
            {
                let token = s.pci_token.load(Ordering::Relaxed);
                if token != 0 {
                    let pci = token as *mut c_void;
                    if s.try_pending_hbm(token, 0, |pending| restore(pci, pending)) {
                        break;
                    }
                    if removing {
                        s.pci_token.store(0, Ordering::Relaxed);
                    }
                }
                result = Err(EIO);
            }
            if s.state.load(Ordering::Acquire) == QUARANTINED
                && s.dma_leaked.load(Ordering::Acquire)
            {
                if removing {
                    s.pci_token.store(0, Ordering::Relaxed);
                    if let Some((irq, p)) = s.take_quarantined_irq_for_close() {
                        unlock_node_if(holds_node_lock);
                        let close_rc = unsafe { crate::ga10x_events::close_lost_irq_raw(irq) };
                        relock_node_if(holds_node_lock);
                        s.finish_quarantined_irq_close(irq, p, close_rc);
                    } else if s.irq_closing.load(Ordering::Acquire) {
                        s.wait_irq_closing_complete(holds_node_lock);
                        continue;
                    }
                    let p = s.gpu.load(Ordering::Acquire);
                    if s.dispatch_refs.load(Ordering::SeqCst) == 0
                        && !s.irq_closing.load(Ordering::Acquire)
                        && (p.is_null() || !unsafe { (&*p).ev.has_irq() })
                    {
                        s.retire_quarantined_gpu();
                    }
                } else {
                    // Non-removing callers (e.g. an alive PM suspend retry after a timed-out
                    // lost suspend) must not block in an unbounded `synchronize_irq` here;
                    // delegate quarantined IRQ close and GPU retirement to the deferred worker
                    // so `nv_rs_pm_enter_d3hot` bounds the wait by `NV_RS_PM_LOST_SUSPEND_BUDGET_MS`.
                    let p = s.gpu.load(Ordering::Acquire);
                    let has_irq = !p.is_null() && unsafe { (&*p).ev.has_irq() };
                    if has_irq
                        || (!p.is_null()
                            && s.dispatch_refs.load(Ordering::SeqCst) == 0
                            && !s.irq_closing.load(Ordering::Acquire))
                    {
                        schedule_deferred_retire(idx);
                    }
                }
                result = Err(EIO);
            }
            break;
        }
    }
    result
}

/// Quarantines an active GA10x slot or freezes a booting slot until its owner returns.
/// Caller holds the RM API node lock.
///
/// Fault-handling callers (lost-GPU suspend and PCIe AER) must never wait indefinitely for an
/// external KCB/modeset callback or threaded IRQ handler to retire while holding the RM API node
/// lock (a running IRQ-thread kernel callback may re-enter RMAPI). Hard-IRQ delivery (`ga10x_top`)
/// is quiesced synchronously before entering D3hot; if an IRQ owner is still attached or
/// `dispatch_refs > 0`, the slot is immediately marked `QUARANTINED` with permanent DMA quarantine
/// while preserving `s.gpu` until deferred retirement joins the IRQ thread outside the RM API node
/// lock and retires `s.gpu` once `dispatch_refs` drains.
#[inline(never)]
pub(crate) fn mark_suspend_teardown_skipped(gpu_id: u32) {
    for (idx, s) in SLOTS.iter().enumerate() {
        if s.gpu_id.load(Ordering::Acquire) != gpu_id {
            continue;
        }
        if s.state
            .compare_exchange(ACTIVE, ENDING, Ordering::SeqCst, Ordering::Acquire)
            .is_ok()
        {
            s.irq_clear.store(false, Ordering::Release);
            unsafe { nv_rs_uvm_vid_area_ending(gpu_id) };
            let p = s.gpu.load(Ordering::Acquire);
            let mut has_irq = false;
            if !p.is_null() {
                unsafe {
                    has_irq = crate::ga10x_events::quiesce_hardirq_lost(&*p);
                }
            }
            // Drain every in-flight lock-decoupled fast semsurf pin on `gpu_id` before
            // quarantining/retiring `Ga10xGpu`.
            crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
            s.pci_token.store(0, Ordering::Relaxed);
            s.dma_leaked.store(true, Ordering::Release);
            let mut retire_now = !has_irq && s.dispatch_refs.load(Ordering::SeqCst) == 0;
            let mut schedule_retire = false;
            if !retire_now {
                s.skipped_teardown_pending.store(true, Ordering::SeqCst);
                if has_irq {
                    // Defer IRQ-thread join (`nv_rs_irq_close_lost`) and state release to
                    // process-context work that drops `nv_rs_rmapi_node_lock` around the join so
                    // an in-flight IRQ-thread callback re-entering RMAPI cannot deadlock.
                    schedule_retire = true;
                } else if s.dispatch_refs.load(Ordering::SeqCst) == 0 {
                    // Re-check `dispatch_refs` with SeqCst ordering after publishing
                    // `skipped_teardown_pending` so a final reference drop racing before the store
                    // cannot leave the retained GPU unscheduled.
                    s.skipped_teardown_pending.store(false, Ordering::Release);
                    retire_now = true;
                }
            }
            if retire_now {
                let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
                if let Some(mut h) = unsafe { Heap::from_raw(p) } {
                    h.get().quarantine_skipped_teardown();
                    s.retire_gpu(h.into_raw());
                }
            }
            s.irq_clear.store(!has_irq, Ordering::Release);
            s.state.store(QUARANTINED, Ordering::Release);
            #[cfg(not(any(test, feature = "host")))]
            unsafe {
                nv_rs_pci_notify_boot_ended();
            }
            crate::gsp_route::forget_gpu(gpu_id, None);
            if schedule_retire {
                schedule_deferred_retire(idx);
            }
            continue;
        }
        let st = s.state.load(Ordering::Acquire);
        if st == ENDING {
            let p = s.gpu.load(Ordering::Acquire);
            if !p.is_null() {
                unsafe {
                    let _ = crate::ga10x_events::quiesce_hardirq_lost(&*p);
                }
            }
            s.dma_leaked.store(true, Ordering::Release);
            s.skipped_teardown_pending.store(true, Ordering::Release);
            crate::gsp_route::forget_gpu(gpu_id, None);
        } else if st == BOOTING {
            s.state.store(BOOTING_SUSPEND_LOST, Ordering::Release);
        }
    }
}

#[cfg(test)]
static TEST_NODE_LOCK_HOOK: std::sync::Mutex<Option<fn(bool)>> = std::sync::Mutex::new(None);

#[inline]
fn unlock_node_if(holds_node_lock: bool) {
    #[cfg(not(any(test, feature = "host")))]
    if holds_node_lock {
        unsafe { nv_rs_rmapi_node_unlock() };
    }
    #[cfg(test)]
    if holds_node_lock {
        let hook = *TEST_NODE_LOCK_HOOK.lock().unwrap();
        if let Some(f) = hook {
            f(false);
        }
    }
    #[cfg(all(feature = "host", not(test)))]
    let _ = holds_node_lock;
}

#[inline]
fn relock_node_if(holds_node_lock: bool) {
    #[cfg(not(any(test, feature = "host")))]
    if holds_node_lock {
        unsafe { nv_rs_rmapi_node_lock() };
    }
    #[cfg(test)]
    if holds_node_lock {
        let hook = *TEST_NODE_LOCK_HOOK.lock().unwrap();
        if let Some(f) = hook {
            f(true);
        }
    }
    #[cfg(all(feature = "host", not(test)))]
    let _ = holds_node_lock;
}

#[inline]
fn trylock_node() -> bool {
    #[cfg(not(any(test, feature = "host")))]
    {
        unsafe { nv_rs_rmapi_node_trylock() != 0 }
    }
    #[cfg(any(test, feature = "host"))]
    {
        true
    }
}

/// Joins and frees any still-attached lost-GPU IRQ owner on `SLOTS[slot_idx]` while dropping
/// the RM API node lock around `nv_rs_irq_close_lost()` so an in-flight IRQ-thread callback that
/// re-enters RMAPI can finish without deadlocking.
#[inline(never)]
fn close_quarantined_irq_slot_with(
    slot_idx: usize,
    mut unlock: impl FnMut(),
    mut relock: impl FnMut(),
) {
    let Some(s) = SLOTS.get(slot_idx) else {
        return;
    };
    let Some((irq, p)) = s.take_quarantined_irq_for_close() else {
        return;
    };
    unlock();
    let close_rc = unsafe { crate::ga10x_events::close_lost_irq_raw(irq) };
    relock();
    s.finish_quarantined_irq_close(irq, p, close_rc);
}

/// Whether `gpu_id`'s GSP-RM ended without a confirmed stop (`teardown` kept its system memory)
/// or had suspend teardown skipped while active/booting: system memory it was given may still be
/// written.
pub(crate) fn dma_quarantined(gpu_id: u32) -> bool {
    quarantine_state(gpu_id) != crate::gsp_bringup::PM_QUARANTINE_NONE
}

#[cfg(test)]
static TEST_DRAIN_WAIT_CHECKPOINT: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
fn test_set_drain_wait_checkpoint(tx: Option<std::sync::mpsc::Sender<()>>) {
    *TEST_DRAIN_WAIT_CHECKPOINT.lock().unwrap() = tx;
}

#[cfg(test)]
fn notify_test_drain_wait_checkpoint() {
    if let Some(tx) = TEST_DRAIN_WAIT_CHECKPOINT.lock().unwrap().take() {
        let _ = tx.send(());
    }
}

/// Lock-free, fail-closed check for whether `gpu_id` is confirmed to have no attached IRQ owner
/// and no in-progress IRQ close across all GA10x slots.
///
/// Returns `true` without acquiring `nv_rs_rmapi_node_lock` when no slot for `gpu_id` owns or is
/// closing an IRQ so unrelated RMAPI activity on another GPU never vetoes `gpu_id`'s power
/// transition. Returns `false` if any slot for `gpu_id` is in a transitional state (`BOOTING`,
/// `BOOTING_SUSPEND_LOST`, `ENDING`) or has `irq_closing == true` or `irq_clear == false`.
fn irq_cleanup_clear_lockfree(gpu_id: u32) -> bool {
    for s in SLOTS.iter() {
        let st = s.state.load(Ordering::Acquire);
        if st == FREE {
            continue;
        }
        if s.gpu_id.load(Ordering::Acquire) != gpu_id {
            continue;
        }
        // Re-load `state` after confirming `gpu_id` so a slot recycled from another GPU to
        // `gpu_id` between the first `state` load and `gpu_id` load is inspected in its new state.
        let st = s.state.load(Ordering::Acquire);
        if st == FREE {
            continue;
        }
        if st == BOOTING || st == BOOTING_SUSPEND_LOST || st == ENDING {
            return false;
        }
        if s.irq_closing.load(Ordering::Acquire) || !s.irq_clear.load(Ordering::Acquire) {
            return false;
        }
        // Re-verify `state` has not transitioned out of the cleared disposition.
        let st2 = s.state.load(Ordering::Acquire);
        if st2 != st && st2 != FREE {
            return false;
        }
    }
    true
}

/// Waits up to `timeout_ms` for any attached or in-progress lost-GPU IRQ close on `gpu_id`
/// to complete via the deferred retirement worker BEFORE the PCI device enters D3hot so
/// `pci_free_irq_vectors()` / `pci_msix_shutdown()` never touches the MSI-X table in D3hot.
///
/// Never invokes `nv_rs_irq_close_lost()` or synchronous DMA retirement (`retire_quarantined_gpu`)
/// on the PM suspend thread so a stalled IRQ callback or DMA abandonment cannot block PM beyond
/// its budget. Returns `true` once no IRQ cleanup remains pending for `gpu_id`, or `false` if the
/// budget expires while cleanup is still active.
///
/// Caller must NOT hold `nv_rs_rmapi_node_lock`; when `gpu_id` has no pending IRQ cleanup, the
/// lock-free fast path returns `true` without acquiring the global RMAPI mutex.
#[inline(never)]
fn drain_quarantined_irq_with(
    gpu_id: u32,
    timeout_ms: u32,
    mut trylock: impl FnMut() -> bool,
    mut unlock: impl FnMut(),
) -> bool {
    let start_ns = ga10x_gsp::now_ns();
    let budget_ns = u64::from(timeout_ms).saturating_mul(1_000_000);
    let mut scheduled_mask = 0u32;

    loop {
        if irq_cleanup_clear_lockfree(gpu_id) {
            return true;
        }
        if !trylock() {
            if timeout_ms == 0 || ga10x_gsp::now_ns().saturating_sub(start_ns) >= budget_ns {
                return false;
            }
            #[cfg(not(any(test, feature = "host")))]
            ga10x_gsp::sleep_us(1000);
            #[cfg(test)]
            std::thread::yield_now();
            #[cfg(all(feature = "host", not(test)))]
            core::hint::spin_loop();
            continue;
        }
        let mut pending = false;
        let mut retire_mask = 0u32;
        for (idx, s) in SLOTS.iter().enumerate() {
            if s.gpu_id.load(Ordering::Acquire) != gpu_id {
                continue;
            }
            let st = s.state.load(Ordering::Acquire);
            if st == ENDING || st == BOOTING || st == BOOTING_SUSPEND_LOST {
                pending = true;
                continue;
            }
            if st == QUARANTINED {
                let p = s.gpu.load(Ordering::Acquire);
                let has_irq = !p.is_null() && unsafe { (&*p).ev.has_irq() };
                if has_irq {
                    pending = true;
                    retire_mask |= 1u32 << idx;
                } else if s.irq_closing.load(Ordering::Acquire) {
                    pending = true;
                } else {
                    s.irq_clear.store(true, Ordering::Release);
                    if !p.is_null() && s.dispatch_refs.load(Ordering::SeqCst) == 0 {
                        retire_mask |= 1u32 << idx;
                    }
                }
            } else if st == ACTIVE {
                let p = s.gpu.load(Ordering::Acquire);
                let has_irq = !p.is_null() && unsafe { (&*p).ev.has_irq() };
                if has_irq {
                    pending = true;
                } else {
                    s.irq_clear.store(true, Ordering::Release);
                }
            }
        }
        unlock();

        let to_schedule = retire_mask & !scheduled_mask;
        if to_schedule != 0 {
            for idx in 0..MAX_GPUS {
                if (to_schedule & (1u32 << idx)) != 0 {
                    schedule_deferred_retire(idx);
                }
            }
            scheduled_mask |= to_schedule;
        }
        if !pending {
            return true;
        }
        #[cfg(test)]
        notify_test_drain_wait_checkpoint();
        if timeout_ms == 0 || ga10x_gsp::now_ns().saturating_sub(start_ns) >= budget_ns {
            return false;
        }
        #[cfg(not(any(test, feature = "host")))]
        ga10x_gsp::sleep_us(1000);
        #[cfg(test)]
        std::thread::yield_now();
        #[cfg(all(feature = "host", not(test)))]
        core::hint::spin_loop();
    }
}

/// Waits up to `timeout_ms` for any attached or in-progress lost-GPU IRQ close for `gpu_id`
/// before D3hot entry. Returns `true` if IRQ cleanup is complete, `false` on timeout.
/// Caller must NOT hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn drain_quarantined_irq(gpu_id: u32, timeout_ms: u32) -> bool {
    drain_quarantined_irq_with(
        gpu_id,
        timeout_ms,
        trylock_node,
        || unlock_node_if(true),
    )
}

/// Caller holds the RM API node lock.
///
/// Non-blocking with respect to IRQ threads: if an IRQ owner is still attached or its close is
/// already in progress on the retirement worker, leaves the IRQ-thread join to the retirement
/// worker and reports `false` so AER `slot_reset` and PM resume retry never block on an IRQ
/// thread. Preserves synchronous retirement for slots with no attached IRQ, no in-progress IRQ
/// close, and no outstanding `dispatch_refs`.
pub(crate) fn retry_retained_dma(gpu_id: u32) -> bool {
    let mut drained = true;
    let mut retire_mask = 0u32;
    for (idx, s) in SLOTS.iter().enumerate() {
        if s.state.load(Ordering::Acquire) == QUARANTINED
            && s.gpu_id.load(Ordering::Relaxed) == gpu_id
            && s.dma_leaked.load(Ordering::Relaxed)
        {
            let p = s.gpu.load(Ordering::Acquire);
            let has_irq = !p.is_null() && unsafe { (&*p).ev.has_irq() };
            let irq_closing = s.irq_closing.load(Ordering::Acquire);
            if s.dispatch_refs.load(Ordering::SeqCst) != 0 || has_irq || irq_closing {
                if has_irq {
                    retire_mask |= 1u32 << idx;
                }
                drained = false;
                continue;
            }
            s.retire_quarantined_gpu();
            drained &= s.gpu.load(Ordering::Acquire).is_null();
        }
    }
    if retire_mask != 0 {
        for idx in 0..MAX_GPUS {
            if (retire_mask & (1u32 << idx)) != 0 {
                schedule_deferred_retire(idx);
            }
        }
    }
    drained
}

/// Caller holds the RM API node lock.
fn retry_retained_dma_slot(slot_idx: usize) {
    let Some(s) = SLOTS.get(slot_idx) else {
        return;
    };
    let p = s.gpu.load(Ordering::Acquire);
    if s.state.load(Ordering::Acquire) == QUARANTINED
        && s.dma_leaked.load(Ordering::Relaxed)
        && s.dispatch_refs.load(Ordering::SeqCst) == 0
        && !s.irq_closing.load(Ordering::Acquire)
        && (p.is_null() || !unsafe { (&*p).ev.has_irq() })
    {
        s.retire_quarantined_gpu();
    }
}

#[inline(never)]
fn retry_deferred_retire_slot_with(
    slot_idx: usize,
    unlock: impl FnMut(),
    relock: impl FnMut(),
) {
    if slot_idx >= MAX_GPUS {
        return;
    }
    close_quarantined_irq_slot_with(slot_idx, unlock, relock);
    retry_retained_dma_slot(slot_idx);
}

/// Process-context retirement retry scheduled per slot when a quarantined GA10x slot has a
/// deferred lost IRQ-thread join or when the final `dispatch_refs` pin drops on a slot whose
/// skipped-teardown retirement was deferred.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_ga10x_retry_deferred_retire(slot_idx: u32) {
    #[cfg(not(any(test, feature = "host")))]
    unsafe {
        nv_rs_rmapi_node_lock();
    }
    retry_deferred_retire_slot_with(
        slot_idx as usize,
        || unlock_node_if(true),
        || relock_node_if(true),
    );
    #[cfg(not(any(test, feature = "host")))]
    unsafe {
        nv_rs_rmapi_node_unlock();
    }
}

/// Reports the PM/AER quarantine state for `gpu_id`'s GA10x slot.
pub(crate) fn quarantine_state(gpu_id: u32) -> u32 {
    use crate::gsp_bringup::{
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };
    SLOTS
        .iter()
        .find_map(|s| {
            let state = s.state.load(Ordering::Acquire);
            if state == FREE || s.gpu_id.load(Ordering::Relaxed) != gpu_id {
                return None;
            }
            match state {
                BOOTING_SUSPEND_LOST | ENDING => Some(PM_QUARANTINE_BOOT_IN_PROGRESS),
                _ if s.dma_leaked.load(Ordering::Relaxed) => Some(PM_QUARANTINE_PERMANENT),
                _ => None,
            }
        })
        .unwrap_or(PM_QUARANTINE_NONE)
}

/// Every GA10x GPU ends (module unload).
pub(crate) fn end_all() {
    for s in SLOTS.iter() {
        let st = s.state.load(Ordering::Acquire);
        if st == ACTIVE {
            let _ = end_with_restore(
                s.gpu_id.load(Ordering::Relaxed),
                true,
                false,
                ga10x_gsp::retry_ga100_hbm_baseline_restore,
            );
        } else if st == QUARANTINED
            && s.dma_leaked.load(Ordering::Acquire)
            && s.dispatch_refs.load(Ordering::SeqCst) == 0
            && !s.irq_closing.load(Ordering::Acquire)
        {
            s.retire_quarantined_gpu();
        }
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
pub(crate) fn with_test_ending_slot<T>(gpu_id: u32, run: impl FnOnce(&'static AtomicU32) -> T) -> T {
    let _guard = crate::gsp_bringup::test_quarantine_lock();
    struct EndingSlot(&'static Slot);
    impl Drop for EndingSlot {
        fn drop(&mut self) {
            self.0.gpu.store(ptr::null_mut(), Ordering::Relaxed);
            self.0.gpu_id.store(0, Ordering::Relaxed);
            self.0.dispatch_refs.store(0, Ordering::Relaxed);
            self.0.state.store(FREE, Ordering::Release);
        }
    }
    let slot = &SLOTS[0];
    assert_eq!(slot.state.load(Ordering::Acquire), FREE);
    let _ending = EndingSlot(slot);
    slot.gpu.store(ptr::null_mut(), Ordering::Relaxed);
    slot.gpu_id.store(gpu_id, Ordering::Release);
    slot.state.store(ENDING, Ordering::Release);
    run(&slot.state)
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
    gpu.gpu_id = gpu_id;
    gpu.gsp = gsp;
    gpu.scratch = scratch.as_mut_ptr();

    struct ActiveSlot(&'static Slot);
    impl Drop for ActiveSlot {
        fn drop(&mut self) {
            self.0.gpu.store(ptr::null_mut(), Ordering::Relaxed);
            self.0.state.store(FREE, Ordering::Release);
        }
    }
    let slot = &SLOTS[slot_idx];
    assert_eq!(slot.state.load(Ordering::Acquire), FREE);
    let _active = ActiveSlot(slot);
    slot.gpu.store(gpu, Ordering::Relaxed);
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.state.store(ACTIVE, Ordering::Release);
    run()
}

/// One slot for a flush test. `clean_stop`: teardown finished and DMA was not left running
/// (`FREE`). Otherwise the slot has left `ACTIVE` and the stop is not finished (`ENDING`).
#[cfg(test)]
pub(crate) fn set_gsp_slot_for_test(gpu_id: u32, clean_stop: bool) {
    let slot = &SLOTS[0];
    slot.gpu.store(ptr::null_mut(), Ordering::Relaxed);
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.pci_token.store(0, Ordering::Relaxed);
    slot.dsn.store(0, Ordering::Relaxed);
    slot.dma_leaked.store(false, Ordering::Relaxed);
    slot.pending_hbm_baseline.store(0, Ordering::Relaxed);
    slot.state
        .store(if clean_stop { FREE } else { ENDING }, Ordering::Release);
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
    for s in SLOTS.iter() {
        s.gpu.store(ptr::null_mut(), Ordering::Relaxed);
        s.gpu_id.store(0, Ordering::Relaxed);
        s.pci_token.store(0, Ordering::Relaxed);
        s.dsn.store(0, Ordering::Relaxed);
        s.dma_leaked.store(false, Ordering::Relaxed);
        s.pending_hbm_baseline.store(0, Ordering::Relaxed);
        s.dispatch_refs.store(0, Ordering::Relaxed);
        s.skipped_teardown_pending.store(false, Ordering::Relaxed);
        s.irq_closing.store(false, Ordering::Relaxed);
        s.irq_clear.store(false, Ordering::Relaxed);
        s.state.store(FREE, Ordering::Release);
    }
    PENDING_KCB_JOIN_MASK.store(0, Ordering::Relaxed);
    for seq in PENDING_KCB_JOIN_SEQ.iter() {
        seq.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gsp_bringup::{
        nv_rs_gpu_pm_mark_suspend_teardown_skipped, nv_rs_gpu_pm_quarantine_state,
        nv_rs_gpu_pm_suspend_cleanup, reset_native_quarantine_for_test, test_quarantine_lock,
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };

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
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_a), PM_QUARANTINE_NONE);

        // Recorded DMA-leaked QUARANTINED slot propagates Err(EIO) from end() and suspend_cleanup,
        // and reports permanent quarantine to PM/AER resume gating.
        SLOTS[0].gpu_id.store(gpu_a, Ordering::Relaxed);
        SLOTS[0].dma_leaked.store(true, Ordering::Relaxed);
        SLOTS[0].state.store(QUARANTINED, Ordering::Release);

        assert!(dma_quarantined(gpu_a));
        assert_eq!(quarantine_state(gpu_a), PM_QUARANTINE_PERMANENT);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(gpu_a),
            PM_QUARANTINE_PERMANENT
        );
        assert_eq!(end(gpu_a, false), Err(EIO));
        assert_eq!(nv_rs_gpu_pm_suspend_cleanup(gpu_a, false), EIO);

        // Unaffected GPU remains clean.
        assert!(!dma_quarantined(gpu_b));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_b), PM_QUARANTINE_NONE);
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
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        for (dma_leaked, final_state) in
            [(false, PM_QUARANTINE_NONE), (true, PM_QUARANTINE_PERMANENT)]
        {
            slot.state.store(BOOTING, Ordering::Release);
            slot.dma_leaked.store(false, Ordering::Relaxed);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
            assert_eq!(slot.state.load(Ordering::Acquire), BOOTING_SUSPEND_LOST);
            assert!(!slot.boot_publishable());
            assert!(!slot.dma_leaked.load(Ordering::Relaxed));
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(gpu_id),
                PM_QUARANTINE_BOOT_IN_PROGRESS
            );

            slot.finish_teardown(0, 0, dma_leaked, 0);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id), final_state);
            assert_eq!(
                slot.state.load(Ordering::Acquire) == FREE,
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
        slot.finish_teardown(0, 0, true, 0);
        assert_eq!(slot.gpu.load(Ordering::Relaxed), gpu);

        slot.retire_with(slot.gpu.load(Ordering::Relaxed), |retained| {
            assert_eq!(retained, gpu);
            true
        });
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
    }

    #[test]
    fn hbm_restore_without_dsn_uses_bound_owner_until_remove() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x0003_0030;
        let token = 1;
        let baseline = 0x0001_003c;
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.finish_teardown(token, 0, false, baseline);

        assert_eq!(
            end_with_restore(gpu_id, false, false, |pci, value| {
                assert_eq!((pci as usize, value), (token, baseline));
                false
            }),
            Err(EIO)
        );
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(
            end_with_restore(gpu_id, false, false, |pci, value| (pci as usize, value)
                == (token, baseline)),
            Ok(())
        );
        assert_eq!(slot.state.load(Ordering::Acquire), FREE);

        slot.finish_teardown(token, 0, false, baseline);
        assert_eq!(
            end_with_restore(gpu_id, true, false, |pci, value| {
                assert_eq!(pci as usize, token);
                assert_eq!(value, baseline);
                false
            }),
            Err(EIO)
        );
        assert!(slot.try_pending_hbm(token, 0, |_| unreachable!()));
        assert_eq!(slot.state.load(Ordering::Acquire), FREE);
        reset_slots_for_test();
    }

    #[test]
    fn ga10x_end_propagates_unrestored_hbm_baseline_failure() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0003_0020u32;
        SLOTS[2].gpu_id.store(gpu_id, Ordering::Relaxed);
        SLOTS[2].pci_token.store(0, Ordering::Relaxed);
        SLOTS[2].dma_leaked.store(false, Ordering::Relaxed);
        SLOTS[2]
            .pending_hbm_baseline
            .store(0x0001_003c, Ordering::Relaxed);
        SLOTS[2].state.store(QUARANTINED, Ordering::Release);

        // HBM-only quarantine is not DMA-leaked, so DMA quarantine stays NONE,
        // while end() still reports Err(EIO) because baseline restore could not complete.
        assert!(!dma_quarantined(gpu_id));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id), PM_QUARANTINE_NONE);
        assert_eq!(end(gpu_id, false), Err(EIO));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_repeated_failed_stop_replacements_and_logical_replug_bounded() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        // Fill all MAX_GPUS runtime slots with distinguishable failed-stop devices (distinct gpu_id & DSN).
        for i in 0..MAX_GPUS {
            let gpu_id = 0x0004_0000u32 + (i as u32);
            let dsn = 0x1000_0000_0000_0001u64 + (i as u64);
            let slot = &SLOTS[i];
            slot.gpu_id.store(gpu_id, Ordering::Relaxed);
            slot.finish_teardown(0, dsn, true, 0);
            assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
            assert!(dma_quarantined(gpu_id));
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
            assert_eq!(end(gpu_id, true), Err(EIO));
        }

        // No free slots remain: a 9th distinguishable device is bounded by MAX_GPUS.
        assert!(SLOTS.iter().all(|s| s.state.load(Ordering::Acquire) != FREE));

        // Logical replug at an existing quarantined BDF with the same DSN remains quarantined
        // and reports permanent quarantine; a different non-quarantined BDF without free slots
        // still reports NONE for its own quarantine state.
        let replug_gpu = 0x0004_0000u32;
        assert!(SLOTS[0].same_device(0, 0x1000_0000_0000_0001u64));
        assert!(!SLOTS[0].same_device(0, 0x2000_0000_0000_0001u64));
        assert!(dma_quarantined(replug_gpu));
        assert_eq!(quarantine_state(0x0004_00ffu32), PM_QUARANTINE_NONE);

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_kcb_dispatch_refs_release_and_drain_before_teardown() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();

        let slot = &SLOTS[0];
        slot.state.store(ACTIVE, Ordering::Release);
        slot.dispatch_refs.store(1, Ordering::Release);
        // Dispatching a mask bit whose GPU pointer is null still releases the ref cleanly.
        dispatch_pending_kcb_slots(1u32 << 0);
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);

        // Concurrent teardown drops the node lock before waiting for active dispatch_refs to
        // reach 0, then re-acquires it once the dispatcher drops its reference.
        slot.dispatch_refs.store(1, Ordering::Release);
        let lock_held = std::sync::Arc::new(AtomicBool::new(true));
        let lock_held_bg = std::sync::Arc::clone(&lock_held);
        let drained = std::sync::Arc::new(AtomicBool::new(false));
        let drained_bg = std::sync::Arc::clone(&drained);
        let (unlock_tx, unlock_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let lock_for_unlock = std::sync::Arc::clone(&lock_held_bg);
            let lock_for_relock = std::sync::Arc::clone(&lock_held_bg);
            SLOTS[0].wait_dispatch_refs_drain_with(
                true,
                move || {
                    lock_for_unlock.store(false, Ordering::Release);
                    let _ = unlock_tx.send(());
                },
                move || lock_for_relock.store(true, Ordering::Release),
            );
            drained_bg.store(true, Ordering::Release);
        });
        unlock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("teardown waiter did not release node lock");
        assert!(!drained.load(Ordering::Acquire));
        assert!(!lock_held.load(Ordering::Acquire));
        dispatch_pending_kcb_slots(1u32 << 0);
        waiter.join().unwrap();
        assert!(drained.load(Ordering::Acquire));
        assert!(lock_held.load(Ordering::Acquire));
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);

        // Fast path (dispatch_refs == 0) does not release/re-acquire the node lock.
        let unlocked = AtomicBool::new(false);
        SLOTS[0].wait_dispatch_refs_drain_with(
            true,
            || unlocked.store(true, Ordering::Release),
            || unlocked.store(true, Ordering::Release),
        );
        assert!(!unlocked.load(Ordering::Acquire));

        reset_slots_for_test();
    }

    #[test]
    fn ga10x_ending_slot_blocks_concurrent_end_and_reports_quarantine_in_progress() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x0007_0000u32;
        let slot = &SLOTS[0];
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ENDING, Ordering::Release);

        // While teardown owns `ENDING`, quarantine_state/dma_quarantined must not report NONE,
        // preventing `rusd_release` from freeing firmware-visible pages prematurely.
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_BOOT_IN_PROGRESS);
        assert!(dma_quarantined(gpu_id));

        // A concurrent waiter releases the node lock while waiting for `ENDING` to finish,
        // then re-acquires it once the owner transitions the slot to a terminal state.
        let lock_held = std::sync::Arc::new(AtomicBool::new(true));
        let lock_held_bg = std::sync::Arc::clone(&lock_held);
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let done_bg = std::sync::Arc::clone(&done);
        let (unlock_tx, unlock_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let lock_for_unlock = std::sync::Arc::clone(&lock_held_bg);
            let lock_for_relock = std::sync::Arc::clone(&lock_held_bg);
            SLOTS[0].wait_ending_complete_with(
                true,
                move || {
                    lock_for_unlock.store(false, Ordering::Release);
                    let _ = unlock_tx.send(());
                },
                move || lock_for_relock.store(true, Ordering::Release),
            );
            done_bg.store(true, Ordering::Release);
        });
        unlock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("concurrent end waiter did not release node lock");
        assert!(!done.load(Ordering::Acquire));
        assert!(!lock_held.load(Ordering::Acquire));

        // Owner publishes permanent DMA quarantine on completion.
        slot.finish_teardown(0, 0xdead_beef, true, 0);
        waiter.join().unwrap();
        assert!(done.load(Ordering::Acquire));
        assert!(lock_held.load(Ordering::Acquire));
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
        assert!(dma_quarantined(gpu_id));
        assert_eq!(end_with_restore(gpu_id, true, true, |_, _| false), Err(EIO));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_modeset_dispatch_pins_dispatch_refs_and_blocks_teardown() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();

        let gpu_id = 0x0008_0000u32;
        let slot = &SLOTS[0];
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Pinning an ACTIVE slot holds `dispatch_refs == 1` and blocks teardown until dropped.
        let pin = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("ACTIVE slot must pin");
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 1);

        // Concurrent teardown moves the slot to ENDING and must block until `pin` drops.
        assert!(slot
            .state
            .compare_exchange(ACTIVE, ENDING, Ordering::SeqCst, Ordering::Acquire)
            .is_ok());
        // While ENDING, new modeset dispatches must fail without leaking `dispatch_refs`.
        assert!(slot.try_pin_active_dispatch(gpu_id).is_none());
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 1);

        let drained = std::sync::Arc::new(AtomicBool::new(false));
        let drained_bg = std::sync::Arc::clone(&drained);
        let (unlock_tx, unlock_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            SLOTS[0].wait_dispatch_refs_drain_with(
                true,
                move || {
                    let _ = unlock_tx.send(());
                },
                || {},
            );
            drained_bg.store(true, Ordering::Release);
        });
        unlock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("teardown waiter did not block on modeset dispatch_refs pin");
        assert!(!drained.load(Ordering::Acquire));

        drop(pin);
        waiter.join().unwrap();
        assert!(drained.load(Ordering::Acquire));
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);

        // Wrong gpu_id or ENDING state leaves `dispatch_refs == 0`.
        slot.state.store(ACTIVE, Ordering::Release);
        assert!(slot.try_pin_active_dispatch(gpu_id + 1).is_none());
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);

        // `dispatch_pending_kcb_for_gpu` acquires and releases `dispatch_refs` cleanly while
        // running a queued callback on a live `Ga10xGpu`.
        extern "C" fn record_modeset_kcb(arg: *mut c_void) {
            let ran = unsafe { &*(arg as *const AtomicU32) };
            let refs = SLOTS[0].dispatch_refs.load(Ordering::Acquire);
            ran.store(refs, Ordering::Release);
        }
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let observed_refs = AtomicU32::new(0);
        assert!(device.get().ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client: 0xc1d0_0001,
                h_event: 0xe000_0001,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: record_modeset_kcb as *const () as usize as u64,
                callback_arg: (&observed_refs as *const AtomicU32) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        dispatch_pending_kcb_for_gpu(gpu_id);
        assert_eq!(observed_refs.load(Ordering::Acquire), 1);
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);
        let p = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(p) });

        reset_slots_for_test();
    }

    #[test]
    fn ga10x_mark_suspend_teardown_skipped_defers_retire_while_dispatch_ref_held() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x0009_0000u32;
        let slot = &SLOTS[0];
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Hold an external dispatch reference as an in-flight KCB/modeset callback would.
        let pin = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("ACTIVE slot must pin");
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 1);

        // Lost-GPU suspend / PCIe AER fault path must return immediately without blocking on
        // `pin`, while immediately publishing permanent DMA quarantine and keeping `s.gpu` alive.
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.dma_leaked.load(Ordering::Acquire));
        assert!(slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
        assert!(dma_quarantined(gpu_id));
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert!(slot.try_pin_active_dispatch(gpu_id).is_none());

        // While `pin` is still held, neither `retry_retained_dma` nor `end_with_restore` may free
        // `Ga10xGpu`.
        assert!(!retry_retained_dma(gpu_id));
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert!(slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(end_with_restore(gpu_id, true, true, |_, _| false), Err(EIO));
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);

        // Once the external callback finishes and drops its `DispatchRefGuard`, deferred
        // skipped-teardown retirement succeeds and frees `Ga10xGpu` while preserving quarantine.
        drop(pin);
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);
        assert!(retry_retained_dma(gpu_id));
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(!slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);

        // If another teardown already owns `ENDING`, `mark_suspend_teardown_skipped` must also
        // return without blocking and flag deferred skipped-teardown + permanent DMA quarantine.
        slot.state.store(ENDING, Ordering::Release);
        slot.dma_leaked.store(false, Ordering::Release);
        slot.skipped_teardown_pending.store(false, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), ENDING);
        assert!(slot.dma_leaked.load(Ordering::Acquire));
        assert!(slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_BOOT_IN_PROGRESS);

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_mark_suspend_teardown_skipped_quiesces_lost_irq_even_while_pinned() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_last() -> *mut c_void;
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_calls() -> u32;
            fn test_irq_quiesce_hardirq_lost_last() -> *mut c_void;
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SCHEDULED.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let gpu_id = 0x000a_0000u32;
        let slot = &SLOTS[0];
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let gpu_ptr = device.into_raw();
        let irq_sentinel_1 = 0x1234_usize as *mut c_void;
        unsafe { (*gpu_ptr).ev.test_set_irq_state(irq_sentinel_1, true, true) };
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Pin dispatch_refs so `quarantine_skipped_teardown()` is deferred; lost-suspend must
        // quiesce hard-IRQ delivery before D3hot without joining the IRQ thread under the RMAPI
        // node lock, and retain `e.irq` for deferred close/join.
        let pin = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("ACTIVE slot must pin");
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(unsafe { test_irq_quiesce_hardirq_lost_calls() }, 1);
        assert_eq!(unsafe { test_irq_quiesce_hardirq_lost_last() }, irq_sentinel_1);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(unsafe { (*gpu_ptr).ev.test_irq_ptr() }, irq_sentinel_1);
        assert!(!unsafe { (*gpu_ptr).ev.test_irq_on() });
        assert!(!unsafe { (*gpu_ptr).ev.test_irq_armed() });
        assert_eq!(unsafe { (*gpu_ptr).ev.test_invoke_top() }, 0);
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 1);

        // If another teardown already owns `ENDING`, lost-suspend must also hard-IRQ quiesce
        // without joining the IRQ thread under the RMAPI node lock.
        let irq_sentinel_2 = 0x5678_usize as *mut c_void;
        unsafe { (*gpu_ptr).ev.test_set_irq_state(irq_sentinel_2, true, true) };
        slot.state.store(ENDING, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(unsafe { test_irq_quiesce_hardirq_lost_calls() }, 2);
        assert_eq!(unsafe { test_irq_quiesce_hardirq_lost_last() }, irq_sentinel_2);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(unsafe { (*gpu_ptr).ev.test_irq_ptr() }, irq_sentinel_2);
        assert!(!unsafe { (*gpu_ptr).ev.test_irq_on() });

        // Deferred retirement closes/joins the IRQ owner and frees `Ga10xGpu` once unpinned.
        slot.state.store(QUARANTINED, Ordering::Release);
        drop(pin);
        nv_rs_ga10x_retry_deferred_retire(0);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert_eq!(unsafe { test_irq_close_lost_last() }, irq_sentinel_2);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_irq_thread_callback_reentering_rmapi_does_not_deadlock_on_lost_suspend() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_last() -> *mut c_void;
            fn test_irq_close_lost_set_hook(hook: Option<extern "C" fn(*mut c_void)>);
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_calls() -> u32;
            fn test_irq_quiesce_hardirq_lost_last() -> *mut c_void;
            fn test_irq_quiesce_hardirq_lost_reset();
        }

        struct IrqCbState {
            rmapi_lock: std::sync::Mutex<()>,
            rmapi_held_by_caller: AtomicBool,
            entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            reenter_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            reentered: AtomicBool,
            irq_thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
        }

        static HOOK_STATE: std::sync::Mutex<Option<std::sync::Arc<IrqCbState>>> =
            std::sync::Mutex::new(None);

        extern "C" fn reentrant_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const IrqCbState) };
            if let Some(tx) = st.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.reenter_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            // Simulate a kernel callback re-entering RMAPI (acquiring nv_rs_rmapi_node_lock).
            let _rmapi_guard = st.rmapi_lock.lock().unwrap();
            st.reentered.store(true, Ordering::Release);
        }

        extern "C" fn join_irq_thread_hook(_irq: *mut c_void) {
            let st = HOOK_STATE
                .lock()
                .unwrap()
                .clone()
                .expect("hook state must be set");
            // Joining the IRQ thread while holding `rmapi_lock` would deadlock against
            // `reentrant_kcb`; verify the caller dropped the lock and actually join the thread.
            assert!(
                !st.rmapi_held_by_caller.load(Ordering::Acquire),
                "nv_rs_irq_close_lost must not be called while nv_rs_rmapi_node_lock is held"
            );
            let handle = st
                .irq_thread
                .lock()
                .unwrap()
                .take()
                .expect("IRQ thread handle must be present");
            handle.join().expect("IRQ thread panicked");
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SCHEDULED.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let gpu_id = 0x000d_0000u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let irq_sentinel = 0x9abc_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (reenter_tx, reenter_rx) = std::sync::mpsc::channel();
        let state = std::sync::Arc::new(IrqCbState {
            rmapi_lock: std::sync::Mutex::new(()),
            rmapi_held_by_caller: AtomicBool::new(false),
            entered_tx: std::sync::Mutex::new(Some(entered_tx)),
            reenter_rx: std::sync::Mutex::new(Some(reenter_rx)),
            reentered: AtomicBool::new(false),
            irq_thread: std::sync::Mutex::new(None),
        });
        assert!(device.get().ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client: 0xc1d0_000d,
                h_event: 0xe000_000d,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: reentrant_kcb as *const () as usize as u64,
                callback_arg: std::sync::Arc::as_ptr(&state) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        let gpu_ptr = device.into_raw();
        let gpu_addr = gpu_ptr as usize;
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Run the real `ga10x_thread` on a background thread (with `dispatch_refs == 0`, matching
        // Linux threaded IRQ execution) until it is actively inside `reentrant_kcb`.
        let irq_handle = std::thread::spawn(move || {
            let gpu = gpu_addr as *const Ga10xGpu;
            unsafe { (*gpu).ev.test_invoke_thread() };
        });
        *state.irq_thread.lock().unwrap() = Some(irq_handle);
        *HOOK_STATE.lock().unwrap() = Some(std::sync::Arc::clone(&state));
        unsafe { test_irq_close_lost_set_hook(Some(join_irq_thread_hook)) };

        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("IRQ thread did not enter reentrant_kcb");

        // Hold `rmapi_lock` (just like `nv_rs_gpu_pm_mark_suspend_teardown_skipped`) and unblock
        // the IRQ-thread callback so it attempts to re-enter RMAPI while we hold the lock.
        let rmapi_guard = std::cell::RefCell::new(Some(state.rmapi_lock.lock().unwrap()));
        state.rmapi_held_by_caller.store(true, Ordering::Release);
        let _ = reenter_tx.send(());

        // Lost-GPU suspend must quiesce hard-IRQ delivery without joining the IRQ thread under
        // `rmapi_lock`, retain `Ga10xGpu` and `e.irq`, and schedule deferred retirement.
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(unsafe { test_irq_quiesce_hardirq_lost_calls() }, 1);
        assert_eq!(
            unsafe { test_irq_quiesce_hardirq_lost_last() },
            irq_sentinel
        );
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(unsafe { (*gpu_ptr).ev.test_invoke_top() }, 0);
        assert_eq!(unsafe { (*gpu_ptr).ev.test_irq_ptr() }, irq_sentinel);
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 1);
        assert!(!state.reentered.load(Ordering::Acquire));

        // Even if deferred retirement acquires `rmapi_lock` before the IRQ-thread callback can
        // re-enter RMAPI, `retry_deferred_retire_slot_with` drops `rmapi_lock` around
        // `nv_rs_irq_close_lost()`, allowing the callback to finish and the IRQ thread to join
        // before freeing `Ga10xGpu`.
        retry_deferred_retire_slot_with(
            0,
            || {
                state.rmapi_held_by_caller.store(false, Ordering::Release);
                let _ = rmapi_guard.borrow_mut().take();
            },
            || {
                *rmapi_guard.borrow_mut() = Some(state.rmapi_lock.lock().unwrap());
                state.rmapi_held_by_caller.store(true, Ordering::Release);
            },
        );
        state.rmapi_held_by_caller.store(false, Ordering::Release);
        drop(rmapi_guard);

        assert!(state.reentered.load(Ordering::Acquire));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert_eq!(unsafe { test_irq_close_lost_last() }, irq_sentinel);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(!slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);

        unsafe { test_irq_close_lost_reset() };
        *HOOK_STATE.lock().unwrap() = None;
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_final_dispatch_ref_drop_schedules_deferred_retire_and_retries_cleanup() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SCHEDULED.store(0, Ordering::Release);

        let gpu_id = 0x000b_0000u32;
        let slot = &SLOTS[0];
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        let pin1 = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("first pin must succeed");
        let pin2 = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("second pin must succeed");
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 2);

        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 0);

        // Dropping a non-final reference must not schedule retirement yet.
        drop(pin1);
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 1);
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 0);

        // Dropping the final reference while `skipped_teardown_pending` is set schedules the
        // process-context retirement retry; running it retires `Ga10xGpu` while preserving
        // permanent DMA quarantine.
        drop(pin2);
        assert_eq!(slot.dispatch_refs.load(Ordering::Acquire), 0);
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 1);
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(!slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);

        // Zero-reference fast path retires immediately without scheduling a deferred retry.
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SCHEDULED.store(0, Ordering::Release);
        let device2 = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        slot.gpu.store(device2.into_raw(), Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(!slot.skipped_teardown_pending.load(Ordering::Acquire));
        assert_eq!(TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire), 0);
        assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_quarantined_slot_registration_free_joins_live_callback() {
        struct CbSync {
            rmapi_lock: std::sync::Mutex<()>,
            entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            finished: AtomicBool,
        }
        extern "C" fn blocking_kcb(arg: *mut c_void) {
            let sync = unsafe { &*(arg as *const CbSync) };
            if let Some(tx) = sync.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = sync.release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            // Simulate a kernel callback re-entering RMAPI (acquiring nv_rs_rmapi_node_lock).
            let _rmapi_guard = sync.rmapi_lock.lock().unwrap();
            sync.finished.store(true, Ordering::Release);
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x000c_0000u32;
        let client = 0xc1d0_000c_u32;
        let h_event = 0xe000_000c_u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let sync = std::sync::Arc::new(CbSync {
            rmapi_lock: std::sync::Mutex::new(()),
            entered_tx: std::sync::Mutex::new(Some(entered_tx)),
            release_rx: std::sync::Mutex::new(Some(release_rx)),
            finished: AtomicBool::new(false),
        });
        assert!(device.get().ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: blocking_kcb as *const () as usize as u64,
                callback_arg: (std::sync::Arc::as_ptr(&sync)) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Acquire a slot pin just like `nv_rs_mapper_kcb_work_fn` and execute the callback on a
        // worker thread.
        let mask = acquire_pending_kcb_slot(0);
        assert_eq!(mask, 1u32 << 0);
        let worker = std::thread::spawn(move || {
            dispatch_pending_kcb_slots(mask);
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("callback worker did not enter blocking_kcb");

        // Lost-GPU suspend / AER fault handoff stays nonblocking, publishes QUARANTINED, and
        // retains `s.gpu` while the callback is still running.
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert!(!sync.finished.load(Ordering::Acquire));

        // Native event registration destruction runs under `rmapi_lock` (mirroring
        // `nv_rs_rmapi_execute` / `nv_rs_rmapi_release` / `nv_rs_modeset_op`), records the
        // pending join, releases `rmapi_lock`, and joins the running callback unlocked so the
        // callback can re-enter RMAPI without deadlocking.
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let ev_addr = unsafe { &(*gpu_ptr).ev as *const crate::ga10x_events::Events as usize };
        crate::ga10x_events::test_set_kcb_wait_checkpoint(Some((ev_addr, waiting_tx)));
        let (cancel_done_tx, cancel_done_rx) = std::sync::mpsc::channel();
        let sync_destroyer = std::sync::Arc::clone(&sync);
        let destroyer = std::thread::spawn(move || {
            let joins = {
                let _lock = sync_destroyer.rmapi_lock.lock().unwrap();
                crate::gsp_route::cancel_kernel_event(gpu_id, client, h_event);
                take_pending_kcb_joins()
            };
            assert_ne!(joins.mask, 0);
            finish_pending_kcb_joins(&joins);
            let _ = cancel_done_tx.send(());
        });
        waiting_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("destroyer did not enter wait_kernel_cb_exec");
        crate::ga10x_events::test_set_kcb_wait_checkpoint(None);
        assert!(
            cancel_done_rx.try_recv().is_err(),
            "finish_pending_kcb_joins returned before live callback on QUARANTINED slot finished"
        );

        // Let the callback re-acquire `rmapi_lock` and finish; registration destruction must now
        // complete without deadlocking and observe `sync.finished == true`.
        let _ = release_tx.send(());
        destroyer.join().unwrap();
        assert!(sync.finished.load(Ordering::Acquire));
        worker.join().unwrap();

        // Deferred retirement now frees `Ga10xGpu` cleanly.
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_retry_retained_dma_defers_attached_or_closing_irq_to_worker() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SCHEDULED.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let gpu_id = 0x000e_0000u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let irq_sentinel = 0x5555_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        let sched_before = TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire);

        // AER `slot_reset` / PM resume retry must NOT join an attached IRQ synchronously;
        // it leaves the join to the retirement worker and reports not-drained (`false`).
        assert!(!retry_retained_dma(gpu_id));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);
        assert_eq!(
            TEST_DEFERRED_RETIRE_SCHEDULED.load(Ordering::Acquire),
            sched_before + 1
        );

        // If another worker already took the IRQ (`irq_closing == true`), `retry_retained_dma`
        // must still report `false` without waiting or freeing `s.gpu`.
        let (irq, taken_p) = slot
            .take_quarantined_irq_for_close()
            .expect("IRQ must be takeable");
        assert!(slot.irq_closing.load(Ordering::Acquire));
        assert!(!retry_retained_dma(gpu_id));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(slot.gpu.load(Ordering::Acquire), gpu_ptr);

        // Once the worker completes the IRQ close, `retry_retained_dma` synchronously retires
        // the slot with no attached IRQ and no outstanding references.
        slot.finish_quarantined_irq_close(irq, taken_p, 0);
        assert!(!slot.irq_closing.load(Ordering::Acquire));
        assert!(retry_retained_dma(gpu_id));
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_drain_quarantined_irq_completes_before_d3hot_outside_node_lock() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_set_hook(hook: Option<extern "C" fn(*mut c_void)>);
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        static DRAIN_STATE: std::sync::Mutex<Option<std::sync::Arc<DrainHookState>>> =
            std::sync::Mutex::new(None);
        struct DrainHookState {
            lock_held: AtomicBool,
            close_ran_unlocked: AtomicBool,
            hook_timed_out: AtomicBool,
            relock_timed_out: AtomicBool,
        }
        impl DrainHookState {
            fn try_acquire(&self) -> bool {
                self.lock_held
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            }
            fn try_acquire_for(&self, timeout: std::time::Duration) -> bool {
                let start = std::time::Instant::now();
                while self
                    .lock_held
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_err()
                {
                    if start.elapsed() >= timeout {
                        return false;
                    }
                    std::thread::yield_now();
                }
                true
            }
            fn release(&self) {
                self.lock_held.store(false, Ordering::Release);
            }
        }
        extern "C" fn check_unlocked_hook(_irq: *mut c_void) {
            let st = DRAIN_STATE
                .lock()
                .unwrap()
                .clone()
                .expect("drain hook state");
            // Prove neither the retirement worker nor `drain_quarantined_irq_with` holds the
            // node lock across `nv_rs_irq_close_lost` by re-acquiring and releasing it here
            // with a bounded timeout so a regression fails cleanly instead of hanging.
            if st.try_acquire_for(std::time::Duration::from_secs(2)) {
                st.release();
                st.close_ran_unlocked.store(true, Ordering::Release);
            } else {
                st.hook_timed_out.store(true, Ordering::Release);
            }
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        // Case 1: attached IRQ on QUARANTINED slot is closed unlocked by the deferred retirement
        // worker while `drain_quarantined_irq_with` waits outside the node lock and returns `true`.
        let gpu_id = 0x000f_0000u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let irq_sentinel = 0x7777_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        mark_suspend_teardown_skipped(gpu_id);
        let hook_state = std::sync::Arc::new(DrainHookState {
            lock_held: AtomicBool::new(false),
            close_ran_unlocked: AtomicBool::new(false),
            hook_timed_out: AtomicBool::new(false),
            relock_timed_out: AtomicBool::new(false),
        });
        *DRAIN_STATE.lock().unwrap() = Some(std::sync::Arc::clone(&hook_state));
        unsafe { test_irq_close_lost_set_hook(Some(check_unlocked_hook)) };

        let (wait1_tx, wait1_rx) = std::sync::mpsc::channel();
        test_set_drain_wait_checkpoint(Some(wait1_tx));
        let lock_state = std::sync::Arc::clone(&hook_state);
        let unlock_state = std::sync::Arc::clone(&hook_state);
        let (case1_done_tx, case1_done_rx) = std::sync::mpsc::channel();
        let drainer1 = std::thread::spawn(move || {
            let ok = drain_quarantined_irq_with(
                gpu_id,
                5_000,
                || lock_state.try_acquire(),
                || unlock_state.release(),
            );
            let _ = case1_done_tx.send(ok);
        });
        wait1_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("drainer1 did not observe attached IRQ blocker");
        test_set_drain_wait_checkpoint(None);
        assert!(
            case1_done_rx.try_recv().is_err(),
            "drain_quarantined_irq returned before worker closed attached IRQ"
        );
        assert!(
            hook_state.try_acquire_for(std::time::Duration::from_secs(2)),
            "timed out acquiring simulated node lock before worker call"
        );
        retry_deferred_retire_slot_with(
            0,
            || hook_state.release(),
            || {
                if !hook_state.try_acquire_for(std::time::Duration::from_secs(2)) {
                    hook_state.relock_timed_out.store(true, Ordering::Release);
                }
            },
        );
        if !hook_state.relock_timed_out.load(Ordering::Acquire) {
            hook_state.release();
        }
        assert!(
            case1_done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("drainer1 did not complete after worker closed IRQ")
        );
        drainer1.join().unwrap();
        unsafe { test_irq_close_lost_set_hook(None) };
        *DRAIN_STATE.lock().unwrap() = None;

        assert!(
            !hook_state.hook_timed_out.load(Ordering::Acquire),
            "close hook timed out waiting for node lock"
        );
        assert!(
            !hook_state.relock_timed_out.load(Ordering::Acquire),
            "worker relock timed out waiting for node lock"
        );
        assert!(hook_state.close_ran_unlocked.load(Ordering::Acquire));
        assert!(!hook_state.lock_held.load(Ordering::Acquire));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        // Case 2: retirement worker already took the IRQ (`irq_closing == true`); D3hot drain
        // observes the blocker, waits outside the node lock until the worker finishes
        // `pci_free_irq_vectors`, and returns `true`.
        reset_slots_for_test();
        let mut device2 = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        device2
            .get()
            .ev
            .test_set_irq_state(irq_sentinel, true, true);
        let gpu_ptr2 = device2.into_raw();
        slot.gpu.store(gpu_ptr2, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);

        let (irq, taken_p) = slot
            .take_quarantined_irq_for_close()
            .expect("worker takes IRQ");
        let (wait2_tx, wait2_rx) = std::sync::mpsc::channel();
        test_set_drain_wait_checkpoint(Some(wait2_tx));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let drainer = std::thread::spawn(move || {
            let ok = drain_quarantined_irq_with(gpu_id, 5_000, || true, || {});
            let _ = done_tx.send(ok);
        });
        wait2_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("drainer did not observe irq_closing blocker");
        test_set_drain_wait_checkpoint(None);
        assert!(
            done_rx.try_recv().is_err(),
            "drain_quarantined_irq returned while worker IRQ close was still in progress"
        );
        slot.finish_quarantined_irq_close(irq, taken_p, 0);
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("drainer did not return after irq_closing cleared")
        );
        drainer.join().unwrap();
        assert!(!slot.irq_closing.load(Ordering::Acquire));

        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        // Case 3: stalled IRQ close or ENDING teardown exceeds budget -> drain returns `false`
        // promptly without calling `close_lost_irq_raw` on the PM thread.
        reset_slots_for_test();
        unsafe { test_irq_close_lost_reset() };
        let mut device3 = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        device3
            .get()
            .ev
            .test_set_irq_state(irq_sentinel, true, true);
        let gpu_ptr3 = device3.into_raw();
        slot.gpu.store(gpu_ptr3, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);

        assert!(!drain_quarantined_irq_with(gpu_id, 20, || true, || {}));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert!(!drain_quarantined_irq_with(gpu_id, 0, || true, || {}));

        // Clean up slot 3 via deferred retirement.
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(drain_quarantined_irq_with(gpu_id, 0, || true, || {}));
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_ending_skipped_teardown_keeps_gpu_discoverable_across_irq_join() {
        unsafe extern "C" {
            fn test_irq_close_lost_set_hook(hook: Option<extern "C" fn(*mut c_void)>);
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        static END_HOOK: std::sync::Mutex<Option<std::sync::Arc<EndHookState>>> =
            std::sync::Mutex::new(None);
        struct EndHookState {
            gpu_id: u32,
            client: u32,
            h_event: u32,
            expected_gpu: usize,
            in_irq_close_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_irq_close_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            cb_entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            cb_release_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            cb_finished: AtomicBool,
            cancel_matched: AtomicBool,
            cancel_recorded_join: AtomicBool,
        }
        extern "C" fn ending_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const EndHookState) };
            if let Some(tx) = st.cb_entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.cb_release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            st.cb_finished.store(true, Ordering::Release);
        }
        extern "C" fn ending_irq_close_hook(_irq: *mut c_void) {
            let st = END_HOOK.lock().unwrap().clone().expect("end hook state");
            // While `end_with_restore` is unlocked in `close_lost_irq_raw`, `s.gpu` must remain
            // discoverable in the `ENDING` slot so a concurrent `cancel_kernel_cb_for_gpu` sees
            // the live callback and records a deferred join (pinning `dispatch_refs`).
            assert_eq!(SLOTS[0].state.load(Ordering::Acquire), ENDING);
            assert_eq!(
                SLOTS[0].gpu.load(Ordering::Acquire) as usize,
                st.expected_gpu
            );
            let matched = cancel_kernel_cb_for_gpu(st.gpu_id, st.client, st.h_event);
            st.cancel_matched.store(matched, Ordering::Release);
            let joins = take_pending_kcb_joins();
            st.cancel_recorded_join
                .store(joins.mask != 0, Ordering::Release);
            if let Some(tx) = st.in_irq_close_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.release_irq_close_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            // Release the `dispatch_refs` pin by joining the callback (which has now finished).
            finish_pending_kcb_joins(&joins);
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let gpu_id = 0x0010_0000u32;
        let client = 0xc1d0_0010_u32;
        let h_event = 0xe000_0010_u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let irq_sentinel = 0x8888_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);

        let (in_irq_close_tx, in_irq_close_rx) = std::sync::mpsc::channel();
        let (release_irq_close_tx, release_irq_close_rx) = std::sync::mpsc::channel();
        let (cb_entered_tx, cb_entered_rx) = std::sync::mpsc::channel();
        let (cb_release_tx, cb_release_rx) = std::sync::mpsc::channel();
        let gpu_ptr = device.into_raw();
        let gpu_addr = gpu_ptr as usize;
        let st = std::sync::Arc::new(EndHookState {
            gpu_id,
            client,
            h_event,
            expected_gpu: gpu_addr,
            in_irq_close_tx: std::sync::Mutex::new(Some(in_irq_close_tx)),
            release_irq_close_rx: std::sync::Mutex::new(Some(release_irq_close_rx)),
            cb_entered_tx: std::sync::Mutex::new(Some(cb_entered_tx)),
            cb_release_rx: std::sync::Mutex::new(Some(cb_release_rx)),
            cb_finished: AtomicBool::new(false),
            cancel_matched: AtomicBool::new(false),
            cancel_recorded_join: AtomicBool::new(false),
        });
        assert!(unsafe { &*gpu_ptr }.ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: ending_kcb as *const () as usize as u64,
                callback_arg: std::sync::Arc::as_ptr(&st) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        slot.skipped_teardown_pending.store(true, Ordering::Release);

        // Start the callback on the IRQ thread (with `dispatch_refs == 0`, matching Linux threaded
        // IRQ execution) so `end_with_restore` immediately proceeds to `close_lost_irq_raw`.
        let irq_thread = std::thread::spawn(move || {
            let gpu = gpu_addr as *const Ga10xGpu;
            unsafe { (*gpu).ev.test_invoke_thread() };
        });
        cb_entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("IRQ thread did not enter ending_kcb");

        *END_HOOK.lock().unwrap() = Some(std::sync::Arc::clone(&st));
        unsafe { test_irq_close_lost_set_hook(Some(ending_irq_close_hook)) };

        let ender = std::thread::spawn(move || end_with_restore(gpu_id, false, false, |_, _| true));
        in_irq_close_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("end_with_restore did not reach close_lost_irq_raw");

        assert!(st.cancel_matched.load(Ordering::Acquire));
        assert!(st.cancel_recorded_join.load(Ordering::Acquire));

        let _ = cb_release_tx.send(());
        // Mirror real `free_irq()` synchronization: join the IRQ thread before releasing the
        // mock IRQ close so `end_with_restore` cannot free `Ga10xGpu` while `test_invoke_thread`
        // is still unwinding.
        irq_thread.join().unwrap();
        let _ = release_irq_close_tx.send(());
        let res = ender.join().unwrap();
        assert_eq!(res, Err(EIO));
        assert!(st.cb_finished.load(Ordering::Acquire));
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        unsafe { test_irq_close_lost_set_hook(None) };
        *END_HOOK.lock().unwrap() = None;
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_drain_quarantined_irq_bounds_node_lock_contention_and_isolates_slots() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        // Finding 4928461815: when the target GPU has no pending IRQ cleanup (no slot in SLOTS),
        // drain returns `true` lock-free without acquiring the contended global RMAPI mutex.
        let attempts = AtomicU32::new(0);
        assert!(drain_quarantined_irq_with(
            0x0010_0000,
            0,
            || {
                attempts.fetch_add(1, Ordering::Relaxed);
                false
            },
            || unreachable!("unlock must not be called when lock-free check succeeds"),
        ));
        assert_eq!(attempts.load(Ordering::Relaxed), 0);

        // Per-slot deferred retirement isolation: GPU A (slot 0) has an in-progress stalled
        // IRQ close (`irq_closing == true`), while GPU B (slot 1) has an attached IRQ.
        // Slot 1's retirement worker closes and retires GPU B independently of slot 0.
        let gpu_a = 0x0011_0000u32;
        let gpu_b = 0x0012_0000u32;
        let mut dev_a = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu A");
        let mut dev_b = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu B");
        let irq_a = 0x1111_usize as *mut c_void;
        let irq_b = 0x2222_usize as *mut c_void;
        dev_a.get().ev.test_set_irq_state(irq_a, true, true);
        dev_b.get().ev.test_set_irq_state(irq_b, true, true);
        SLOTS[0].gpu.store(dev_a.into_raw(), Ordering::Release);
        SLOTS[0].gpu_id.store(gpu_a, Ordering::Release);
        SLOTS[0].state.store(ACTIVE, Ordering::Release);
        SLOTS[1].gpu.store(dev_b.into_raw(), Ordering::Release);
        SLOTS[1].gpu_id.store(gpu_b, Ordering::Release);
        SLOTS[1].state.store(ACTIVE, Ordering::Release);

        mark_suspend_teardown_skipped(gpu_a);
        mark_suspend_teardown_skipped(gpu_b);
        assert_eq!(TEST_DEFERRED_RETIRE_SLOT_MASK.load(Ordering::Acquire), 0b11);

        // Contended node lock on a GPU with pending IRQ cleanup stays fail-closed:
        // zero-budget drain returns `false` immediately without blocking, and timed drain
        // returns `false` once the budget expires.
        let contended_attempts = AtomicU32::new(0);
        assert!(!drain_quarantined_irq_with(
            gpu_a,
            0,
            || {
                contended_attempts.fetch_add(1, Ordering::Relaxed);
                false
            },
            || unreachable!("unlock must not be called when trylock fails"),
        ));
        assert_eq!(contended_attempts.load(Ordering::Relaxed), 1);

        let start = std::time::Instant::now();
        assert!(!drain_quarantined_irq_with(
            gpu_a,
            15,
            || false,
            || unreachable!("unlock must not be called when trylock fails"),
        ));
        assert!(start.elapsed() < std::time::Duration::from_secs(2));

        // Simulate slot 0's worker stalling in `close_lost_irq_raw`.
        let (taken_irq_a, taken_p_a) = SLOTS[0]
            .take_quarantined_irq_for_close()
            .expect("slot 0 takes IRQ");
        assert!(SLOTS[0].irq_closing.load(Ordering::Acquire));

        // Slot 1's independent retirement worker closes GPU B without waiting on slot 0.
        nv_rs_ga10x_retry_deferred_retire(1);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert!(SLOTS[1].gpu.load(Ordering::Acquire).is_null());
        // Once GPU B's IRQ close is complete, drain succeeds lock-free even under mutex contention
        // (another GPU holding the RMAPI mutex cannot reject GPU B's power transition).
        assert!(drain_quarantined_irq_with(
            gpu_b,
            0,
            || unreachable!("lock-free cleared disposition must not call trylock"),
            || unreachable!("unlock must not be called"),
        ));
        assert!(!drain_quarantined_irq_with(gpu_a, 0, || true, || {}));

        // Finish slot 0's stalled IRQ close and retire slot 0 cleanly.
        SLOTS[0].finish_quarantined_irq_close(taken_irq_a, taken_p_a, 0);
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(SLOTS[0].gpu.load(Ordering::Acquire).is_null());
        assert!(drain_quarantined_irq_with(
            gpu_a,
            0,
            || unreachable!("lock-free cleared disposition must not call trylock"),
            || unreachable!("unlock must not be called"),
        ));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_drain_quarantined_irq_leaves_dma_retirement_to_deferred_worker() {
        unsafe extern "C" {
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        // Finding 4928461825: IRQ worker closes the IRQ while an external callback pins
        // `dispatch_refs`; the pin then drops before the retirement worker runs, leaving
        // `!has_irq && !irq_closing && dispatch_refs == 0 && !slot.gpu.is_null()`.
        let gpu_id = 0x0013_0000u32;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let irq_sentinel = 0x9999_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);
        let gpu_ptr = device.into_raw();
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        let pin = slot
            .try_pin_active_dispatch(gpu_id)
            .expect("pin active dispatch");

        mark_suspend_teardown_skipped(gpu_id);
        // Worker closes the IRQ while `pin` still holds `dispatch_refs == 1`, so DMA is not retired.
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(!slot.gpu.load(Ordering::Acquire).is_null());
        assert!(!slot.irq_closing.load(Ordering::Acquire));
        assert!(slot.irq_clear.load(Ordering::Acquire));

        // External callback drops its pin before the next worker run.
        drop(pin);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);
        assert!(!slot.gpu.load(Ordering::Acquire).is_null());

        // Lock-free fast path reports IRQ completion immediately without touching DMA retirement.
        assert!(drain_quarantined_irq_with(
            gpu_id,
            0,
            || unreachable!("lock-free cleared disposition must not call trylock"),
            || unreachable!("unlock must not be called"),
        ));
        assert!(!slot.gpu.load(Ordering::Acquire).is_null());

        // Even when the locked path runs (`irq_clear == false`), `drain_quarantined_irq_with`
        // queues deferred retirement on the per-slot worker and returns `true` without calling
        // `retire_quarantined_gpu()` synchronously on the PM thread.
        slot.irq_clear.store(false, Ordering::Release);
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        assert!(drain_quarantined_irq_with(gpu_id, 0, || true, || {}));
        assert!(!slot.gpu.load(Ordering::Acquire).is_null());
        assert!(slot.irq_clear.load(Ordering::Acquire));
        assert_eq!(TEST_DEFERRED_RETIRE_SLOT_MASK.load(Ordering::Acquire), 1);

        // The deferred worker performs the actual DMA retirement.
        nv_rs_ga10x_retry_deferred_retire(0);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_wait_dispatch_refs_drain_revalidates_under_node_mutex() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();

        // Architecture finding 6349475473: if a concurrent `cancel_kernel_cb_*` acquires the
        // node mutex after the unlocked drain observes `dispatch_refs == 0` but before teardown
        // reacquires the mutex, teardown must re-observe the new `dispatch_refs` pin under the
        // mutex and loop unlocked until `dispatch_refs == 0` is observed while holding the mutex.
        let slot = &SLOTS[0];
        slot.state.store(ENDING, Ordering::Release);
        slot.dispatch_refs.store(1, Ordering::Release);

        let unlocks = AtomicU32::new(0);
        let relocks = AtomicU32::new(0);
        slot.wait_dispatch_refs_drain_with(
            true,
            || {
                let n = unlocks.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // First unlocked wait: initial dispatch pin drains to 0.
                    slot.dispatch_refs.store(0, Ordering::SeqCst);
                } else {
                    // Second unlocked wait: concurrent `NvRsKcbJoinBatch` pin drains to 0.
                    assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 1);
                    slot.dispatch_refs.store(0, Ordering::SeqCst);
                }
            },
            || {
                let n = relocks.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Simulate a concurrent `cancel_kernel_cb_*` pinning `dispatch_refs`
                    // under the node mutex right before teardown reacquires it.
                    slot.dispatch_refs.fetch_add(1, Ordering::SeqCst);
                }
            },
        );

        assert_eq!(unlocks.load(Ordering::SeqCst), 2);
        assert_eq!(relocks.load(Ordering::SeqCst), 2);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);

        reset_slots_for_test();
    }

    #[test]
    fn ga10x_non_removing_end_delegates_quarantined_irq_close_to_deferred_worker() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let slot = &SLOTS[0];
        let gpu_id = 0x0003_009a;
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        let irq_sentinel = 0x999a_usize as *mut c_void;
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);
        slot.gpu.store(device.into_raw(), Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // Simulate a lost suspend that left the slot QUARANTINED with its IRQ still attached.
        mark_suspend_teardown_skipped(gpu_id);
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.dma_leaked.load(Ordering::Acquire));
        assert!(!slot.irq_clear.load(Ordering::Acquire));

        // A later alive suspend retry (`removing == false`) must NOT call `close_lost_irq_raw`
        // synchronously without a deadline; it schedules the deferred worker and lets the
        // bounded D3hot IRQ drain enforce `NV_RS_PM_LOST_SUSPEND_BUDGET_MS`.
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        unsafe { test_irq_close_lost_reset() };
        assert_eq!(end_with_restore(gpu_id, false, false, |_, _| false), Err(EIO));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert_eq!(TEST_DEFERRED_RETIRE_SLOT_MASK.load(Ordering::Acquire), 1);
        assert!(!drain_quarantined_irq_with(gpu_id, 0, || true, || {}));

        // Once the deferred worker runs, the IRQ is closed and the bounded drain succeeds.
        nv_rs_ga10x_retry_deferred_retire(0);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(drain_quarantined_irq_with(
            gpu_id,
            0,
            || unreachable!("lock-free cleared disposition must not call trylock"),
            || unreachable!("unlock must not be called"),
        ));

        // Removing teardown (`removing == true`) still synchronously closes a quarantined IRQ.
        reset_slots_for_test();
        let mut device2 = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        device2.get().ev.test_set_irq_state(irq_sentinel, true, true);
        slot.gpu.store(device2.into_raw(), Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);
        unsafe { test_irq_close_lost_reset() };
        assert_eq!(end_with_restore(gpu_id, true, false, |_, _| false), Err(EIO));
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(slot.irq_clear.load(Ordering::Acquire));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_pre_rm_boot_failure_retaining_gpu_sets_irq_clear_when_no_irq() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let slot = &SLOTS[0];
        let gpu_id = 0x0003_009b;
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.dma_leaked.store(false, Ordering::Relaxed);
        slot.irq_clear.store(false, Ordering::Relaxed);
        slot.state.store(BOOTING, Ordering::Release);

        // Pre-RM boot failure retains a zeroed Ga10xGpu with no IRQ attached.
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        slot.retain_failed_boot_gpu(device.into_raw());
        slot.finish_teardown(0, 0x1234_5678, true, 0);

        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert!(slot.dma_leaked.load(Ordering::Acquire));
        assert!(!slot.gpu.load(Ordering::Acquire).is_null());
        assert!(slot.irq_clear.load(Ordering::Acquire));
        // Zero-budget PM drain succeeds lock-free even when the node mutex is busy.
        assert!(drain_quarantined_irq_with(
            gpu_id,
            0,
            || false,
            || unreachable!("lock-free fast path must not unlock"),
        ));
        let leaked = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(leaked) });

        // If an IRQ is attached or closing, `retain_failed_boot_gpu` keeps `irq_clear` false.
        reset_slots_for_test();
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.state.store(BOOTING, Ordering::Release);
        let mut device_irq = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        device_irq
            .get()
            .ev
            .test_set_irq_state(0x999b_usize as *mut c_void, true, true);
        slot.retain_failed_boot_gpu(device_irq.into_raw());
        slot.finish_teardown(0, 0x1234_5678, true, 0);
        assert!(!slot.irq_clear.load(Ordering::Acquire));
        assert!(!drain_quarantined_irq_with(gpu_id, 0, || false, || {}));
        let leaked_irq = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(leaked_irq) });

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_removing_end_waits_outside_node_lock_for_deferred_irq_close() {
        unsafe extern "C" {
            fn test_irq_close_lost_calls() -> u32;
            fn test_irq_close_lost_reset();
            fn test_irq_quiesce_hardirq_lost_reset();
        }
        struct TestNodeMutex {
            locked: std::sync::Mutex<bool>,
            cv: std::sync::Condvar,
        }
        impl TestNodeMutex {
            fn new(initially_locked: bool) -> Self {
                Self {
                    locked: std::sync::Mutex::new(initially_locked),
                    cv: std::sync::Condvar::new(),
                }
            }
            fn lock(&self) {
                let mut held = self.locked.lock().unwrap();
                while *held {
                    held = self.cv.wait(held).unwrap();
                }
                *held = true;
            }
            fn unlock(&self) {
                let mut held = self.locked.lock().unwrap();
                assert!(*held, "test node mutex unlocked when not held");
                *held = false;
                self.cv.notify_all();
            }
            fn with_lock<R>(&self, f: impl FnOnce() -> R) -> R {
                struct Guard<'a>(&'a TestNodeMutex);
                impl Drop for Guard<'_> {
                    fn drop(&mut self) {
                        self.0.unlock();
                    }
                }
                self.lock();
                let _guard = Guard(self);
                f()
            }
        }
        struct HookState {
            node_lock: TestNodeMutex,
            lock_held: AtomicBool,
            unlocks: AtomicU32,
            relocks: AtomicU32,
            unlocked_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
        }
        static HOOK_STATE: std::sync::Mutex<Option<std::sync::Arc<HookState>>> =
            std::sync::Mutex::new(None);
        fn node_lock_hook(locked: bool) {
            let st = HOOK_STATE.lock().unwrap().clone().expect("hook state");
            if locked {
                st.node_lock.lock();
                st.lock_held.store(true, Ordering::Release);
                st.relocks.fetch_add(1, Ordering::SeqCst);
            } else {
                st.lock_held.store(false, Ordering::Release);
                st.unlocks.fetch_add(1, Ordering::SeqCst);
                st.node_lock.unlock();
                if let Some(tx) = st.unlocked_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }
        }
        struct HookGuard;
        impl Drop for HookGuard {
            fn drop(&mut self) {
                *TEST_NODE_LOCK_HOOK.lock().unwrap() = None;
                *HOOK_STATE.lock().unwrap() = None;
            }
        }

        let _guard = test_quarantine_lock();
        let _hook_guard = HookGuard;
        reset_slots_for_test();
        reset_native_quarantine_for_test();
        TEST_DEFERRED_RETIRE_SLOT_MASK.store(0, Ordering::Release);
        unsafe {
            test_irq_close_lost_reset();
            test_irq_quiesce_hardirq_lost_reset();
        }

        let slot = &SLOTS[0];
        let gpu_id = 0x0003_009c;
        let irq_sentinel = 0x999c_usize as *mut c_void;

        // Case 1: Deferred worker has taken the quarantined IRQ (`irq_closing == true`) and
        // succeeds. `removing == true` must drop `nv_rs_rmapi_node_lock` while waiting for
        // `irq_closing` to clear, then reacquire the lock, recheck the slot, and retire `s.gpu`.
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        device.get().ev.test_set_irq_state(irq_sentinel, true, true);
        slot.gpu.store(device.into_raw(), Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);

        let (taken_irq, taken_p) = slot
            .take_quarantined_irq_for_close()
            .expect("worker takes quarantined IRQ");
        assert!(slot.irq_closing.load(Ordering::Acquire));

        let (unlocked_tx, unlocked_rx) = std::sync::mpsc::channel();
        let st = std::sync::Arc::new(HookState {
            node_lock: TestNodeMutex::new(true),
            lock_held: AtomicBool::new(true),
            unlocks: AtomicU32::new(0),
            relocks: AtomicU32::new(0),
            unlocked_tx: std::sync::Mutex::new(Some(unlocked_tx)),
        });
        *HOOK_STATE.lock().unwrap() = Some(std::sync::Arc::clone(&st));
        *TEST_NODE_LOCK_HOOK.lock().unwrap() = Some(node_lock_hook);

        let done = std::sync::Arc::new(AtomicBool::new(false));
        let done_bg = std::sync::Arc::clone(&done);
        let remover = std::thread::spawn(move || {
            let res = end_with_restore(gpu_id, true, true, |_, _| false);
            done_bg.store(true, Ordering::Release);
            res
        });

        unlocked_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("removing end did not unlock node lock while waiting on irq_closing");
        assert!(!st.lock_held.load(Ordering::Acquire));
        assert!(!done.load(Ordering::Acquire));

        // Deferred worker finishes its IRQ close and publishes completion under the node lock.
        st.node_lock.with_lock(|| {
            slot.finish_quarantined_irq_close(taken_irq, taken_p, 0);
        });
        assert_eq!(remover.join().unwrap(), Err(EIO));
        assert!(done.load(Ordering::Acquire));
        assert!(st.lock_held.load(Ordering::Acquire));
        assert_eq!(st.unlocks.load(Ordering::SeqCst), 1);
        assert_eq!(st.relocks.load(Ordering::SeqCst), 1);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 0);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(slot.irq_clear.load(Ordering::Acquire));

        // Case 2: Deferred worker finishes with a non-zero status and restores the IRQ.
        // After waiting outside the node lock, `removing == true` rechecks the slot, sees the
        // restored IRQ, and takes the direct close path itself.
        reset_slots_for_test();
        unsafe { test_irq_close_lost_reset() };
        let mut device2 = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate Ga10xGpu");
        device2
            .get()
            .ev
            .test_set_irq_state(irq_sentinel, true, true);
        slot.gpu.store(device2.into_raw(), Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);
        mark_suspend_teardown_skipped(gpu_id);

        let (taken_irq2, taken_p2) = slot
            .take_quarantined_irq_for_close()
            .expect("worker takes quarantined IRQ");
        let (unlocked_tx2, unlocked_rx2) = std::sync::mpsc::channel();
        let st2 = std::sync::Arc::new(HookState {
            node_lock: TestNodeMutex::new(true),
            lock_held: AtomicBool::new(true),
            unlocks: AtomicU32::new(0),
            relocks: AtomicU32::new(0),
            unlocked_tx: std::sync::Mutex::new(Some(unlocked_tx2)),
        });
        *HOOK_STATE.lock().unwrap() = Some(std::sync::Arc::clone(&st2));

        let remover2 = std::thread::spawn(move || end_with_restore(gpu_id, true, true, |_, _| false));
        unlocked_rx2
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("removing end did not unlock node lock while waiting on irq_closing");
        assert!(!st2.lock_held.load(Ordering::Acquire));

        // Worker fails close and restores the IRQ under the node lock; remover rechecks and
        // closes it directly.
        st2.node_lock.with_lock(|| {
            slot.finish_quarantined_irq_close(taken_irq2, taken_p2, -EIO);
        });
        assert_eq!(remover2.join().unwrap(), Err(EIO));
        assert!(st2.lock_held.load(Ordering::Acquire));
        // 1 unlock/relock for waiting on `irq_closing` + 1 unlock/relock for direct IRQ close.
        assert_eq!(st2.unlocks.load(Ordering::SeqCst), 2);
        assert_eq!(st2.relocks.load(Ordering::SeqCst), 2);
        assert_eq!(unsafe { test_irq_close_lost_calls() }, 1);
        assert!(slot.gpu.load(Ordering::Acquire).is_null());
        assert!(slot.irq_clear.load(Ordering::Acquire));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_kcb_self_free_skips_self_join_while_other_thread_still_waits() {
        struct SelfFreeSync {
            rmapi_lock: std::sync::Mutex<()>,
            gpu_id: u32,
            client: u32,
            h_event: u32,
            self_freed_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            dup_ran: AtomicU32,
            finished: AtomicBool,
            wildcard_finished: AtomicBool,
        }

        extern "C" fn self_free_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SelfFreeSync) };
            // Exact-handle self-cancel on the executing thread must drain queued duplicates
            // without recording a pending join or pinning `dispatch_refs`.
            let joins = {
                let _lock = st.rmapi_lock.lock().unwrap();
                assert_eq!(SLOTS[0].dispatch_refs.load(Ordering::SeqCst), 1);
                assert!(cancel_kernel_cb_for_gpu(st.gpu_id, st.client, st.h_event));
                let batch = take_pending_kcb_joins();
                assert_eq!(batch.mask, 0);
                assert_eq!(SLOTS[0].dispatch_refs.load(Ordering::SeqCst), 1);
                batch
            };
            finish_pending_kcb_joins(&joins);
            st.finished.store(true, Ordering::Release);
        }

        extern "C" fn blocking_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SelfFreeSync) };
            if let Some(tx) = st.self_freed_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            st.finished.store(true, Ordering::Release);
        }

        extern "C" fn self_free_wildcard_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SelfFreeSync) };
            // Wildcard client-wide cancel on the executing thread must also drain queued
            // duplicates and skip self-join.
            let joins_all = {
                let _lock = st.rmapi_lock.lock().unwrap();
                assert_eq!(SLOTS[0].dispatch_refs.load(Ordering::SeqCst), 1);
                cancel_kernel_cb_all(st.client, 0);
                let batch = take_pending_kcb_joins();
                assert_eq!(batch.mask, 0);
                assert_eq!(SLOTS[0].dispatch_refs.load(Ordering::SeqCst), 1);
                batch
            };
            finish_pending_kcb_joins(&joins_all);
            st.wildcard_finished.store(true, Ordering::Release);
        }

        extern "C" fn dup_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SelfFreeSync) };
            st.dup_ran.fetch_add(1, Ordering::AcqRel);
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x0003_009d;
        let client = 0xc1d0_009d;
        let h_event = 0xe000_009d;
        let slot = &SLOTS[0];
        let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");

        let (self_freed_tx, self_freed_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let sync = std::sync::Arc::new(SelfFreeSync {
            rmapi_lock: std::sync::Mutex::new(()),
            gpu_id,
            client,
            h_event,
            self_freed_tx: std::sync::Mutex::new(Some(self_freed_tx)),
            release_rx: std::sync::Mutex::new(Some(release_rx)),
            dup_ran: AtomicU32::new(0),
            finished: AtomicBool::new(false),
            wildcard_finished: AtomicBool::new(false),
        });
        let arg_ptr = std::sync::Arc::as_ptr(&sync) as usize as u64;
        assert!(device.get().ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: self_free_kcb as *const () as usize as u64,
                callback_arg: arg_ptr,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        // Queue a duplicate callback for the same event; the exact-handle self-free must cancel it
        // with no other cancellation running in parallel.
        assert!(device.get().ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: dup_kcb as *const () as usize as u64,
                callback_arg: arg_ptr,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));

        let gpu_ptr = device.into_raw();
        let ev_addr = unsafe { &(*gpu_ptr).ev as *const crate::ga10x_events::Events as usize };
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        // 1. Exact-handle self-cancel drains its own queued duplicate without self-joining.
        let mask_exact = acquire_pending_kcb_slot(0);
        assert_eq!(mask_exact, 1u32 << 0);
        let worker_exact = std::thread::spawn(move || {
            dispatch_pending_kcb_slots(mask_exact);
        });
        worker_exact.join().unwrap();
        assert!(sync.finished.load(Ordering::Acquire));
        assert_eq!(sync.dup_ran.load(Ordering::Acquire), 0);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);

        // 2. Wildcard client-wide self-cancel independently drains its own queued duplicate
        //    without deadlocking or leaking `dispatch_refs`.
        assert!(unsafe { &(*gpu_ptr).ev }.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: self_free_wildcard_kcb as *const () as usize as u64,
                callback_arg: arg_ptr,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        assert!(unsafe { &(*gpu_ptr).ev }.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: dup_kcb as *const () as usize as u64,
                callback_arg: arg_ptr,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        let mask_wildcard = acquire_pending_kcb_slot(0);
        assert_eq!(mask_wildcard, 1u32 << 0);
        let worker_wildcard = std::thread::spawn(move || {
            dispatch_pending_kcb_slots(mask_wildcard);
        });
        worker_wildcard.join().unwrap();
        assert!(sync.wildcard_finished.load(Ordering::Acquire));
        assert_eq!(sync.dup_ran.load(Ordering::Acquire), 0);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);

        // 3. A cancel from a different thread still pins `dispatch_refs` and waits for completion.
        sync.finished.store(false, Ordering::Release);
        assert!(unsafe { &(*gpu_ptr).ev }.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: blocking_kcb as *const () as usize as u64,
                callback_arg: arg_ptr,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));
        let mask = acquire_pending_kcb_slot(0);
        assert_eq!(mask, 1u32 << 0);
        let worker = std::thread::spawn(move || {
            dispatch_pending_kcb_slots(mask);
        });

        self_freed_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("blocking callback did not enter execution");
        assert!(!sync.finished.load(Ordering::Acquire));

        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        crate::ga10x_events::test_set_kcb_wait_checkpoint(Some((ev_addr, waiting_tx)));
        let (other_done_tx, other_done_rx) = std::sync::mpsc::channel();
        let sync_other = std::sync::Arc::clone(&sync);
        let other_canceller = std::thread::spawn(move || {
            let joins = {
                let _lock = sync_other.rmapi_lock.lock().unwrap();
                assert!(cancel_kernel_cb_for_gpu(gpu_id, client, h_event));
                let batch = take_pending_kcb_joins();
                assert_eq!(batch.mask, 1u32 << 0);
                assert_eq!(SLOTS[0].dispatch_refs.load(Ordering::SeqCst), 2);
                batch
            };
            finish_pending_kcb_joins(&joins);
            let _ = other_done_tx.send(());
        });

        waiting_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("other-thread canceller did not enter wait_kernel_cb_exec");
        crate::ga10x_events::test_set_kcb_wait_checkpoint(None);
        assert!(
            other_done_rx.try_recv().is_err(),
            "other-thread canceller returned before active callback finished"
        );

        let _ = release_tx.send(());
        worker.join().unwrap();
        other_canceller.join().unwrap();
        other_done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("other-thread canceller did not finish after callback returned");
        assert!(sync.finished.load(Ordering::Acquire));
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);

        let leaked = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(leaked) });
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_wait_ending_complete_finishes_pending_kcb_joins_unlocked_without_deadlock() {
        struct SyncState {
            entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            lock_held: AtomicBool,
            callback_saw_unlocked: AtomicBool,
            finished: AtomicBool,
        }
        extern "C" fn blocking_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SyncState) };
            if let Some(tx) = st.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            st.callback_saw_unlocked
                .store(!st.lock_held.load(Ordering::Acquire), Ordering::Release);
            st.finished.store(true, Ordering::Release);
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x0010_0000u32;
        let client = 0xc1d0_0099_u32;
        let h_event = 0xe000_0099_u32;
        let slot = &SLOTS[0];
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let gpu_ptr = device.into_raw();
        let gpu_addr = gpu_ptr as usize;
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let sync = std::sync::Arc::new(SyncState {
            entered_tx: std::sync::Mutex::new(Some(entered_tx)),
            release_rx: std::sync::Mutex::new(Some(release_rx)),
            lock_held: AtomicBool::new(true),
            callback_saw_unlocked: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        });
        assert!(unsafe { &*gpu_ptr }.ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: blocking_kcb as *const () as usize as u64,
                callback_arg: std::sync::Arc::as_ptr(&sync) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));

        // 1. Start the callback on an IRQ/worker thread and wait for it to enter `blocking_kcb`.
        let cb_thread = std::thread::spawn(move || {
            let gpu = gpu_addr as *const Ga10xGpu;
            unsafe { (*gpu).ev.dispatch_kernel_cbs() };
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("blocking callback did not enter execution");

        // 2. Simulate `close` root 1 cancelling the callback under the node lock, recording a
        //    pending KCB join pin (`dispatch_refs += 1`) on slot 0.
        assert!(cancel_kernel_cb_for_gpu(gpu_id, client, h_event));
        assert_eq!(PENDING_KCB_JOIN_MASK.load(Ordering::Acquire), 1u32 << 0);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 1);

        // 3. Simulate concurrent teardown moving slot 0 to `ENDING` and waiting for
        //    `dispatch_refs` to drain before transitioning out of `ENDING`.
        slot.state.store(ENDING, Ordering::Release);
        let ender = std::thread::spawn(|| {
            SLOTS[0].wait_dispatch_refs_drain_with(false, || {}, || {});
            SLOTS[0].state.store(FREE, Ordering::Release);
        });

        // 4. Simulate `close` root 2 calling `wait_ending_complete` on slot 0 while still holding
        //    the node lock and the pending join pin from step 2. `wait_ending_complete_with` must
        //    take the pending join batch, release the node lock, run `finish_pending_kcb_joins`
        //    unlocked (dropping the join pin so `ender` can leave `ENDING`), wait for `ENDING` to
        //    finish, and re-acquire the node lock.
        let (unlock_tx, unlock_rx) = std::sync::mpsc::channel();
        let (waiter_done_tx, waiter_done_rx) = std::sync::mpsc::channel();
        let sync_waiter = std::sync::Arc::clone(&sync);
        let waiter = std::thread::spawn(move || {
            let sync_unlock = std::sync::Arc::clone(&sync_waiter);
            let sync_relock = std::sync::Arc::clone(&sync_waiter);
            SLOTS[0].wait_ending_complete_with(
                true,
                move || {
                    sync_unlock.lock_held.store(false, Ordering::Release);
                    let _ = unlock_tx.send(());
                },
                move || sync_relock.lock_held.store(true, Ordering::Release),
            );
            let _ = waiter_done_tx.send(());
        });

        unlock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("wait_ending_complete_with did not release node lock");
        assert_eq!(PENDING_KCB_JOIN_MASK.load(Ordering::Acquire), 0);
        assert!(!sync.lock_held.load(Ordering::Acquire));

        // Release the callback: `finish_pending_kcb_joins` unblocks, drops the join pin,
        // `ender` drains `dispatch_refs` to 0 and leaves `ENDING`, and `waiter` completes.
        let _ = release_tx.send(());
        waiter_done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("wait_ending_complete_with deadlocked with pending KCB join pin");
        cb_thread.join().unwrap();
        ender.join().unwrap();
        waiter.join().unwrap();

        assert!(sync.finished.load(Ordering::Acquire));
        assert!(sync.callback_saw_unlocked.load(Ordering::Acquire));
        assert!(sync.lock_held.load(Ordering::Acquire));
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);
        assert_eq!(slot.state.load(Ordering::Acquire), FREE);

        let leaked = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(leaked) });
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_wait_dispatch_refs_drain_finishes_pending_kcb_joins_unlocked_without_deadlock() {
        struct SyncState {
            entered_tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            lock_held: AtomicBool,
            callback_saw_unlocked: AtomicBool,
            finished: AtomicBool,
        }
        extern "C" fn blocking_kcb(arg: *mut c_void) {
            let st = unsafe { &*(arg as *const SyncState) };
            if let Some(tx) = st.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = st.release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            st.callback_saw_unlocked
                .store(!st.lock_held.load(Ordering::Acquire), Ordering::Release);
            st.finished.store(true, Ordering::Release);
        }

        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        reset_native_quarantine_for_test();

        let gpu_id = 0x0011_0000u32;
        let client = 0xc1d0_00aa_u32;
        let h_event = 0xe000_00aa_u32;
        let slot = &SLOTS[0];
        let device = unsafe { Heap::<Ga10xGpu>::zeroed() }.expect("allocate zeroed Ga10xGpu");
        let gpu_ptr = device.into_raw();
        let gpu_addr = gpu_ptr as usize;
        slot.gpu.store(gpu_ptr, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        slot.state.store(ACTIVE, Ordering::Release);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let sync = std::sync::Arc::new(SyncState {
            entered_tx: std::sync::Mutex::new(Some(entered_tx)),
            release_rx: std::sync::Mutex::new(Some(release_rx)),
            lock_held: AtomicBool::new(true),
            callback_saw_unlocked: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        });
        assert!(unsafe { &*gpu_ptr }.ev.queue_kernel_cb(
            crate::ga10x_events::PendingKernelCb {
                gpu: 0,
                client,
                h_event,
                class: nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK,
                callback_fn: blocking_kcb as *const () as usize as u64,
                callback_arg: std::sync::Arc::as_ptr(&sync) as usize as u64,
                data: 0,
                status: 0,
                ev_data_words: 0,
                ev_data: [0; 2],
            },
        ));

        let cb_thread = std::thread::spawn(move || {
            let gpu = gpu_addr as *const Ga10xGpu;
            unsafe { (*gpu).ev.dispatch_kernel_cbs() };
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("blocking callback did not enter execution");

        // Record a deferred KCB join on slot 0 while holding the node lock, pinning
        // `dispatch_refs += 1`, then enter `wait_dispatch_refs_drain_with(true, ...)`
        // before handing off the batch. It must take and finish the batch unlocked so
        // teardown does not wait on its own `dispatch_refs` reference.
        assert!(cancel_kernel_cb_for_gpu(gpu_id, client, h_event));
        assert_eq!(PENDING_KCB_JOIN_MASK.load(Ordering::Acquire), 1u32 << 0);
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 1);

        slot.state.store(ENDING, Ordering::Release);
        let (unlock_tx, unlock_rx) = std::sync::mpsc::channel();
        let (drain_done_tx, drain_done_rx) = std::sync::mpsc::channel();
        let sync_drain = std::sync::Arc::clone(&sync);
        let drainer = std::thread::spawn(move || {
            let sync_unlock = std::sync::Arc::clone(&sync_drain);
            let sync_relock = std::sync::Arc::clone(&sync_drain);
            let mut unlock_tx = Some(unlock_tx);
            SLOTS[0].wait_dispatch_refs_drain_with(
                true,
                move || {
                    sync_unlock.lock_held.store(false, Ordering::Release);
                    if let Some(tx) = unlock_tx.take() {
                        let _ = tx.send(());
                    }
                },
                move || sync_relock.lock_held.store(true, Ordering::Release),
            );
            let _ = drain_done_tx.send(());
        });

        unlock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("wait_dispatch_refs_drain_with did not release node lock");
        assert_eq!(PENDING_KCB_JOIN_MASK.load(Ordering::Acquire), 0);
        assert!(!sync.lock_held.load(Ordering::Acquire));

        let _ = release_tx.send(());
        drain_done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("wait_dispatch_refs_drain_with deadlocked on pending KCB join pin");
        cb_thread.join().unwrap();
        drainer.join().unwrap();

        assert!(sync.finished.load(Ordering::Acquire));
        assert!(sync.callback_saw_unlocked.load(Ordering::Acquire));
        assert!(sync.lock_held.load(Ordering::Acquire));
        assert_eq!(slot.dispatch_refs.load(Ordering::SeqCst), 0);

        let leaked = slot.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        drop(unsafe { Heap::from_raw(leaked) });
        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }
}
