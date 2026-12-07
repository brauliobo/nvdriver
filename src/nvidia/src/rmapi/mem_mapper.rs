//! Pure FIFO queue state and result classification for host-side `NV_MEMORY_MAPPER` (`0x00fe`).
//!
//! Kept in `nv-rs-core` (no `unsafe`) so both the kernel staticlib (`gsp_route.rs`) and host
//! workspace unit tests exercise the exact same queue-transition logic.

use super::status;
use nv_rs_abi::NvStatus;

/// One queued operation node in the `NV_MEMORY_MAPPER` FIFO pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemMapperNode {
    pub used: bool,
    pub op_type: u8,
    pub next: u16,
    pub h_virt: u32,
    pub h_phys: u32,
    pub dma_flags: u32,
    pub kind_override: u32,
    pub virt_off: u64,
    pub phys_off: u64,
    pub size: u64,
}

impl MemMapperNode {
    pub const EMPTY: Self = Self {
        used: false,
        op_type: 0,
        next: 0,
        h_virt: 0,
        h_phys: 0,
        dma_flags: 0,
        kind_override: 0,
        virt_off: 0,
        phys_off: 0,
        size: 0,
    };
}

/// Per-instance FIFO queue metadata for `NV_MEMORY_MAPPER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemMapperQueue {
    pub max_queue_size: u32,
    /// Number of currently queued pending operations for this mapper.
    pub q_len: u32,
    /// Latched asynchronous failure status from a queued operation (0 = ok).
    pub failed_status: u32,
    /// Pending FIFO queue head/tail (`0` = empty, else `pool_index + 1`).
    pub q_head: u16,
    pub q_tail: u16,
}

impl MemMapperQueue {
    pub const EMPTY: Self = Self {
        max_queue_size: 0,
        q_len: 0,
        failed_status: 0,
        q_head: 0,
        q_tail: 0,
    };

    pub const fn with_max_size(max_queue_size: u32) -> Self {
        Self {
            max_queue_size,
            ..Self::EMPTY
        }
    }

    /// Enqueues `node` at the tail of this mapper's FIFO using a free slot from `pool`.
    pub fn push(
        &mut self,
        pool: &mut [MemMapperNode],
        pending_count: &mut u32,
        node: MemMapperNode,
    ) -> bool {
        if self.q_len >= self.max_queue_size {
            return false;
        }
        let Some(pi) = pool.iter().position(|n| !n.used) else {
            return false;
        };
        pool[pi] = MemMapperNode {
            used: true,
            next: 0,
            ..node
        };
        let handle = (pi + 1) as u16;
        if self.q_tail != 0 {
            pool[(self.q_tail - 1) as usize].next = handle;
        } else {
            self.q_head = handle;
        }
        self.q_tail = handle;
        self.q_len = self.q_len.saturating_add(1);
        *pending_count = pending_count.saturating_add(1);
        true
    }

    /// Returns a reference to the current FIFO head operation, if any.
    #[inline]
    pub fn peek<'a>(&self, pool: &'a [MemMapperNode]) -> Option<&'a MemMapperNode> {
        if self.q_head == 0 {
            return None;
        }
        pool.get((self.q_head - 1) as usize)
    }

    /// Pops and returns the FIFO head operation, freeing its pool slot.
    pub fn pop(
        &mut self,
        pool: &mut [MemMapperNode],
        pending_count: &mut u32,
    ) -> Option<MemMapperNode> {
        if self.q_head == 0 {
            return None;
        }
        let pi = (self.q_head - 1) as usize;
        let n = pool[pi];
        self.q_head = n.next;
        if self.q_head == 0 {
            self.q_tail = 0;
        }
        self.q_len = self.q_len.saturating_sub(1);
        pool[pi] = MemMapperNode::EMPTY;
        *pending_count = pending_count.saturating_sub(1);
        Some(n)
    }

    /// Drops all queued operations on this mapper.
    pub fn clear(&mut self, pool: &mut [MemMapperNode], pending_count: &mut u32) {
        while self.pop(pool, pending_count).is_some() {}
    }

    /// Applies one `exec_mm_op` outcome to this queue. Returns `true` to continue pumping.
    #[inline]
    pub fn apply_op_outcome(
        &mut self,
        pool: &mut [MemMapperNode],
        pending_count: &mut u32,
        outcome: Result<bool, u32>,
    ) -> bool {
        match outcome {
            Ok(true) => {
                let _ = self.pop(pool, pending_count);
                true
            }
            Ok(false) => false,
            Err(st) => {
                // Latch the failure and abort remaining queued ops (including any following
                // SEMAPHORE_SIGNAL) so waiters are never released past a failed op.
                self.failed_status = st;
                self.clear(pool, pending_count);
                false
            }
        }
    }
}

/// Classifies a `MAP` (`map_dma_ga10x_no_flush`) outcome for `exec_mm_op`:
/// - `Ok(())` -> `Ok(true)` (map completed, advance FIFO)
/// - `Err((BUSY_RETRY, true))` -> `Ok(false)` (transient DMA teardown guard with any partial
///   PTE writes confirmed rolled back; keep queued and retry)
/// - `Err((BUSY_RETRY, false))` -> `Err(INVALID_STATE)` (rollback unconfirmed; terminal)
/// - any other error `Err((st, _))` -> `Err(st.0)` (terminal; latch failure and abort FIFO)
#[inline]
pub fn classify_mm_map_result(res: Result<(), (NvStatus, bool)>) -> Result<bool, u32> {
    match res {
        Ok(()) => Ok(true),
        Err((st, true)) if st == status::BUSY_RETRY => Ok(false),
        Err((st, false)) if st == status::BUSY_RETRY => Err(status::INVALID_STATE.0),
        Err((st, _)) => Err(st.0),
    }
}

/// Classifies a `SEMAPHORE_SIGNAL` (`write_semsurf_value`) outcome for `exec_mm_op`:
/// - `Ok(())` -> `Ok(true)` (signal completed, advance FIFO)
/// - `Err(BUSY_RETRY | NO_MEMORY)` -> `Ok(false)` (pre-write, clean-rollback transient, or
///   tracked `PendingRollback` transient failure; keep queued and retry)
/// - any other error -> `Err(INVALID_STATE)` (terminal; latch failure and abort FIFO)
#[inline]
pub fn classify_mm_signal_result(res: Result<(), NvStatus>) -> Result<bool, u32> {
    match res {
        Ok(()) => Ok(true),
        Err(st) if st == status::BUSY_RETRY || st == status::NO_MEMORY => Ok(false),
        Err(_) => Err(status::INVALID_STATE.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_mapper_signal_retries_transient_no_memory_without_latching_error() {
        assert_eq!(classify_mm_signal_result(Ok(())), Ok(true));
        assert_eq!(
            classify_mm_signal_result(Err(status::BUSY_RETRY)),
            Ok(false)
        );
        assert_eq!(classify_mm_signal_result(Err(status::NO_MEMORY)), Ok(false));
        assert_eq!(
            classify_mm_signal_result(Err(status::INVALID_STATE)),
            Err(status::INVALID_STATE.0)
        );
        assert_eq!(
            classify_mm_signal_result(Err(status::OBJECT_NOT_FOUND)),
            Err(status::INVALID_STATE.0)
        );

        let mut pool = [MemMapperNode::EMPTY; 8];
        let mut pending = 0u32;
        let mut q = MemMapperQueue::with_max_size(8);

        let sig_op = MemMapperNode {
            op_type: 4,
            h_virt: 0,
            virt_off: 42,
            ..MemMapperNode::EMPTY
        };
        let follow_op = MemMapperNode {
            op_type: 4,
            h_virt: 1,
            virt_off: 99,
            ..MemMapperNode::EMPTY
        };
        assert!(q.push(&mut pool, &mut pending, sig_op));
        assert!(q.push(&mut pool, &mut pending, follow_op));
        assert_eq!(q.q_len, 2);
        assert_eq!(pending, 2);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 0, 42))
        );

        // Transient NO_MEMORY before write preserves BOTH the queue length AND the exact
        // original head operation without latching `failed_status`.
        assert!(!q.apply_op_outcome(
            &mut pool,
            &mut pending,
            classify_mm_signal_result(Err(status::NO_MEMORY))
        ));
        assert_eq!(q.failed_status, 0);
        assert_eq!(q.q_len, 2);
        assert_eq!(pending, 2);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 0, 42)),
            "NO_MEMORY must preserve the original queue head"
        );

        // Transient BUSY_RETRY likewise keeps the original head intact.
        assert!(!q.apply_op_outcome(
            &mut pool,
            &mut pending,
            classify_mm_signal_result(Err(status::BUSY_RETRY))
        ));
        assert_eq!(q.failed_status, 0);
        assert_eq!(q.q_len, 2);
        assert_eq!(pending, 2);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 0, 42))
        );

        // Once memory pressure clears, the original head completes first, advancing to `follow_op`.
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_signal_result(Ok(()))));
        assert_eq!(q.q_len, 1);
        assert_eq!(pending, 1);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 1, 99)),
            "second queued op must become the head after the original head completes"
        );
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_signal_result(Ok(()))));
        assert_eq!(q.q_len, 0);
        assert_eq!(pending, 0);
        assert_eq!(q.peek(&pool), None);
        assert_eq!(q.failed_status, 0);

        // A terminal error (e.g. INVALID_STATE) still latches INVALID_STATE and drops later ops.
        assert!(q.push(&mut pool, &mut pending, sig_op));
        assert!(q.push(&mut pool, &mut pending, follow_op));
        assert!(!q.apply_op_outcome(
            &mut pool,
            &mut pending,
            classify_mm_signal_result(Err(status::INVALID_STATE))
        ));
        assert_eq!(q.failed_status, status::INVALID_STATE.0);
        assert_eq!(q.q_len, 0);
        assert_eq!(pending, 0);
        assert_eq!(q.peek(&pool), None);
    }

    #[test]
    fn mem_mapper_map_retries_busy_retry_only_with_confirmed_rollback() {
        assert_eq!(classify_mm_map_result(Ok(())), Ok(true));
        assert_eq!(
            classify_mm_map_result(Err((status::BUSY_RETRY, true))),
            Ok(false)
        );
        assert_eq!(
            classify_mm_map_result(Err((status::BUSY_RETRY, false))),
            Err(status::INVALID_STATE.0)
        );
        assert_eq!(
            classify_mm_map_result(Err((status::NO_MEMORY, true))),
            Err(status::NO_MEMORY.0)
        );
        assert_eq!(
            classify_mm_map_result(Err((status::INVALID_STATE, true))),
            Err(status::INVALID_STATE.0)
        );

        let mut pool = [MemMapperNode::EMPTY; 8];
        let mut pending = 0u32;
        let mut q = MemMapperQueue::with_max_size(8);

        let map_op = MemMapperNode {
            op_type: 1,
            h_virt: 0x100,
            h_phys: 0x200,
            virt_off: 0x1000,
            phys_off: 0,
            size: 0x2000,
            ..MemMapperNode::EMPTY
        };
        let sig_op = MemMapperNode {
            op_type: 4,
            h_virt: 0,
            virt_off: 77,
            ..MemMapperNode::EMPTY
        };
        assert!(q.push(&mut pool, &mut pending, map_op));
        assert!(q.push(&mut pool, &mut pending, sig_op));

        // Confirmed-rollback BUSY_RETRY during DMA teardown retains the MAP op at FIFO head
        // without latching `failed_status` or discarding the following SEMAPHORE_SIGNAL.
        assert!(!q.apply_op_outcome(
            &mut pool,
            &mut pending,
            classify_mm_map_result(Err((status::BUSY_RETRY, true)))
        ));
        assert_eq!(q.failed_status, 0);
        assert_eq!(q.q_len, 2);
        assert_eq!(pending, 2);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.h_phys)),
            Some((1, 0x100, 0x200))
        );

        // Once DMA teardown finishes, MAP completes cleanly and the following signal advances.
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_map_result(Ok(()))));
        assert_eq!(q.q_len, 1);
        assert_eq!(pending, 1);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 0, 77))
        );
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_signal_result(Ok(()))));
        assert_eq!(q.q_len, 0);
        assert_eq!(pending, 0);
        assert_eq!(q.failed_status, 0);

        // Unconfirmed rollback on BUSY_RETRY remains terminal: latches INVALID_STATE and aborts FIFO.
        assert!(q.push(&mut pool, &mut pending, map_op));
        assert!(q.push(&mut pool, &mut pending, sig_op));
        assert!(!q.apply_op_outcome(
            &mut pool,
            &mut pending,
            classify_mm_map_result(Err((status::BUSY_RETRY, false)))
        ));
        assert_eq!(q.failed_status, status::INVALID_STATE.0);
        assert_eq!(q.q_len, 0);
        assert_eq!(pending, 0);
        assert_eq!(q.peek(&pool), None);
    }

    #[test]
    fn mem_mapper_signal_deferred_pending_rollback_keeps_fifo_head_until_recovered() {
        let mut pool = [MemMapperNode::EMPTY; 8];
        let mut pending = 0u32;
        let mut q = MemMapperQueue::with_max_size(8);

        let split_sig = MemMapperNode {
            op_type: 4,
            h_virt: 2,
            virt_off: 0x1_0000_0077,
            ..MemMapperNode::EMPTY
        };
        let trailing_sig = MemMapperNode {
            op_type: 4,
            h_virt: 3,
            virt_off: 0x1_0000_0088,
            ..MemMapperNode::EMPTY
        };
        assert!(q.push(&mut pool, &mut pending, split_sig));
        assert!(q.push(&mut pool, &mut pending, trailing_sig));

        // Low-word failure whose `rollback_split_max` records `PendingRollback` returns
        // transient `BUSY_RETRY` (or `NO_MEMORY`); the signal remains at FIFO head and
        // trailing signals are preserved.
        for transient in [status::BUSY_RETRY, status::NO_MEMORY] {
            assert!(!q.apply_op_outcome(
                &mut pool,
                &mut pending,
                classify_mm_signal_result(Err(transient))
            ));
            assert_eq!(q.failed_status, 0);
            assert_eq!(q.q_len, 2);
            assert_eq!(pending, 2);
            assert_eq!(
                q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
                Some((4, 2, 0x1_0000_0077))
            );
        }

        // Once the transient condition clears, `recover_pending_split_rollback` completes the
        // deferred rollback, the retried signal commits, and the trailing signal completes.
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_signal_result(Ok(()))));
        assert_eq!(q.q_len, 1);
        assert_eq!(
            q.peek(&pool).map(|n| (n.op_type, n.h_virt, n.virt_off)),
            Some((4, 3, 0x1_0000_0088))
        );
        assert!(q.apply_op_outcome(&mut pool, &mut pending, classify_mm_signal_result(Ok(()))));
        assert_eq!(q.q_len, 0);
        assert_eq!(pending, 0);
        assert_eq!(q.failed_status, 0);
    }
}
