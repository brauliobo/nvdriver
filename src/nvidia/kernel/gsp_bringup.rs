//! Live Turing–Blackwell GSP-RM firmware loader, GA102/GA106 HS-Falcon FWSEC/Booter
//! boot sequence, R620 (`msgq` v2.0 + MCTP/NVDM + GMCAPI/NVKV) and R580 (`SWAP_RX`)
//! sysmem shared queue transport, clean WPR2 teardown, and persistent RPC session pool.
//!
//! Pre-GSP architectures (Maxwell, Pascal, Volta) remain on the pre-GSP first-open
//! path in `adapter_start.rs`. Turing (`TU10x`/`TU11x`), Ampere (`GA10x`),
//! Ada (`AD10x`), Hopper (`GH100`), and Blackwell (`GB10x`/`GB20x`) route here via
//! `BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42)`.

#[path = "gsp_boot_ga102.rs"]
mod gsp_boot_ga102;

#[allow(unused_imports)]
pub use gsp_boot_ga102::set_gsp_boot_fw_override;

use crate::{dma::LinuxDma, gpu::GpuLease};
use core::{ffi::c_void, mem, ptr, ptr::NonNull};
use gsp_boot_ga102::{
    clear_sysmem_flush_regs, gsp_log, gsp_queue_sync_page, gsp_queue_sync_read,
    gsp_queue_sync_write, query_ga10x_extra_pci_info, query_gsp_pci_info, resolved_abi_tag,
    run_fwsec_sb_ga102, run_ga102_boot_sequence, sysmem_rpc_call, sysmem_rpc_call_tracked,
    DmaBuffer, Ga10xExtraPciInfo, GspPciHost, LoadedFirmware, NvRsGspPciInfo, PciTokenBus,
    Radix3Owned, RevocationCheckedRegisters, SharedQueueOwned,
};
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use gsp_boot_ga102::probe_gsp_fb_topology;
#[cfg(not(nv_rs_edu_guest))]
use gsp_boot_ga102::TopologyProbeOutcome;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    chip_arch::{ArchFamily, BootId},
    gsp_boot::{riscv_reg, GspBootMode, GspFirmwareChipFamily, GspFwWprMeta},
    gsp_hs_falcon::{
        execute_hs_falcon_ga102, flcn_off, is_riscv_active_ga102, reset_falcon_ga102, FalconRegs,
        GenericBlDesc, GspBootPack, HsFalconExecError, HsFalconExecParams,
    },
    gsp_image::{GspFirmware, GspFwRelease},
    gsp_msgq::{GspStaticInfo, SysmemGspQueue, GSP_QUEUE_ELEM_SIZE_MAX_620},
    gsp_rpc::{
        func, DupObjectPayload, FreePayload, GspAbiVersion, MapMemoryDmaPayload, RmAllocHeader,
        RmControlHeader, UnloadingGuestDriverPayload, ALLOC_ROOT_PAYLOAD_BYTES, DEFAULT_GSP_ABI,
        DUP_OBJECT_PAYLOAD_BYTES, FREE_PAYLOAD_BYTES, MAP_MEMORY_DMA_PAYLOAD_BYTES, MSG_PAGE_BYTES,
        RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES, UNLOADING_GUEST_DRIVER_V1_BYTES,
    },
    nvkv::{cmd as gmcapi_cmd, sc_present, R620GspStaticConfig},
    registers::RegisterIo,
};

#[cfg(test)]
use nv_rs_core::gpu::{
    gsp_rpc::{
        event, ContinuationAssembler, GspPostNocatRecord, MSG_ELEM_HDR_620_NO_ENC,
        MSG_ELEM_HEADER_BYTES, RPC_HEADER_BYTES,
    },
    gsp_sequencer::SequencerHost,
    gsp_transport::{self, RingIndices, PRIMARY_QUEUE_ID},
};

#[cfg(test)]
const GSP_RING_PAGES: u32 = 4;
const GSP_SCRATCH_BYTES: usize = GSP_QUEUE_ELEM_SIZE_MAX_620;
/// Maximum payload bytes buffered in the heap-allocated `GspWorkspace` per RPC call.
pub const GSP_MAX_RPC_PAYLOAD: usize = 0x2_0000 + MSG_PAGE_BYTES;
/// Per-packet RPC chunk cap (`MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES = 0xfd0`) used by
/// legacy ring unit tests.
#[cfg(test)]
pub const GSP_PACKET_MAX_RPC_BYTES: usize = MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES;
const GSP_BOOT_POLL_ITERS: u32 = 1_500_000;
const GSP_RPC_POLL_ITERS: u32 = 600_000;
const MAX_GSP_SESSIONS: usize = 8;

const NOTE_GSP_STAGE: u32 = 0x4753_0001;
const NOTE_GSP_FAMILY: u32 = 0x4753_0002;
const NOTE_GSP_FW_STATUS: u32 = 0x4753_0003;
const NOTE_GSP_SEQ_CMDS: u32 = 0x4753_0004;
const NOTE_GSP_UNLOAD: u32 = 0x4753_0005;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_GPU_NICE_ERR: u32 = 0x4753_0006;

static mut GSP_ABI: GspAbiVersion = DEFAULT_GSP_ABI;

/// Sets the active GSP-RM wire protocol ABI (`620` -> `R620` MCTP+NVDM, `580` -> `R580` legacy).
pub fn set_gsp_abi(abi: GspAbiVersion) {
    unsafe {
        *ptr::addr_of_mut!(GSP_ABI) = abi;
    }
}

/// Returns the active GSP-RM wire protocol ABI (default: `GspAbiVersion::R620`).
pub fn gsp_abi() -> GspAbiVersion {
    unsafe { *ptr::addr_of!(GSP_ABI) }
}

unsafe extern "C" {
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enable: bool) -> i32;
    #[cfg(not(test))]
    fn nv_rs_pci_is_suspend_dma_revoked(pci: *mut c_void) -> bool;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_capable_admin() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_capable_nice() -> bool;
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn nv_rs_runtime_publish_ready(pci: *mut c_void) -> i32;
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn nv_rs_runtime_wait_stop(pci: *mut c_void);
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn nv_rs_is_runtime_kthread() -> bool;
    #[cfg(not(test))]
    fn nv_rs_gsp_sessions_lock();
    #[cfg(not(test))]
    fn nv_rs_gsp_sessions_unlock();
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn nv_rs_rmapi_node_lock();
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    fn nv_rs_rmapi_node_unlock();
}

#[inline]
fn zero_bytes_novec(dst: &mut [u8]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let b = core::hint::black_box(0u64).to_ne_bytes();
        dst[i] = b[0];
        dst[i + 1] = b[1];
        dst[i + 2] = b[2];
        dst[i + 3] = b[3];
        dst[i + 4] = b[4];
        dst[i + 5] = b[5];
        dst[i + 6] = b[6];
        dst[i + 7] = b[7];
        i += 8;
    }
    while i < n {
        dst[i] = core::hint::black_box(0);
        i += 1;
    }
}

#[inline]
fn copy_bytes_novec(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let w = core::hint::black_box(u64::from_ne_bytes([
            src[i],
            src[i + 1],
            src[i + 2],
            src[i + 3],
            src[i + 4],
            src[i + 5],
            src[i + 6],
            src[i + 7],
        ]));
        let b = w.to_ne_bytes();
        dst[i] = b[0];
        dst[i + 1] = b[1];
        dst[i + 2] = b[2];
        dst[i + 3] = b[3];
        dst[i + 4] = b[4];
        dst[i + 5] = b[5];
        dst[i + 6] = b[6];
        dst[i + 7] = b[7];
        i += 8;
    }
    while i < n {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

#[inline]
fn rd_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn rd_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn wr_u32_le(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
fn wr_u64_le(buf: &mut [u8], off: usize, val: u64) {
    let b = val.to_le_bytes();
    let mut i = 0usize;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_EMPTY: u8 = 0;
#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_LIVE: u8 = 1;
#[cfg(any(not(nv_rs_edu_guest), test))]
const LEGACY_OBJECT_REMOVING: u8 = 2;
#[cfg(any(not(nv_rs_edu_guest), test))]
const MAX_LEGACY_OBJECTS: usize = 2048;

#[cfg(any(not(nv_rs_edu_guest), test))]
#[derive(Clone, Copy)]
struct LegacyObjectEntry {
    state: u8,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
}

#[cfg(any(not(nv_rs_edu_guest), test))]
impl LegacyObjectEntry {
    #[cfg(test)]
    const fn empty() -> Self {
        Self {
            state: LEGACY_OBJECT_EMPTY,
            client: 0,
            parent: 0,
            object: 0,
            class: 0,
        }
    }
}

#[cfg(any(not(nv_rs_edu_guest), test))]
struct LegacyObjectTable<const N: usize> {
    entries: [LegacyObjectEntry; N],
    remove_queue: [u32; N],
}

#[cfg(any(not(nv_rs_edu_guest), test))]
impl<const N: usize> LegacyObjectTable<N> {
    #[cfg(test)]
    const fn new() -> Self {
        Self {
            entries: [const { LegacyObjectEntry::empty() }; N],
            remove_queue: [0u32; N],
        }
    }

    fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
            e.client = 0;
            e.parent = 0;
            e.object = 0;
            e.class = 0;
        }
        for q in self.remove_queue.iter_mut() {
            *q = core::hint::black_box(0);
        }
    }

    fn has_slot_for(&self, client: u32, object: u32) -> bool {
        if client == 0 || object == 0 || object == client {
            return true;
        }
        for e in self.entries.iter() {
            if (e.state == LEGACY_OBJECT_LIVE && e.client == client && e.object == object)
                || e.state == LEGACY_OBJECT_EMPTY
            {
                return true;
            }
        }
        false
    }

    fn class_of(&self, client: u32, object: u32) -> Option<u32> {
        if client == 0 || object == 0 || object == client {
            return None;
        }
        for e in self.entries.iter() {
            if e.state == LEGACY_OBJECT_LIVE && e.client == client && e.object == object {
                return Some(e.class);
            }
        }
        None
    }

    fn record(&mut self, client: u32, parent: u32, object: u32, class: u32) -> bool {
        if client == 0 || object == 0 || object == client {
            return true;
        }
        let mut free_slot = None;
        for (idx, e) in self.entries.iter_mut().enumerate() {
            if e.state == LEGACY_OBJECT_LIVE && e.client == client && e.object == object {
                e.parent = parent;
                e.class = class;
                return true;
            }
            if e.state == LEGACY_OBJECT_EMPTY && free_slot.is_none() {
                free_slot = Some(idx);
            }
        }
        if let Some(slot) = free_slot {
            self.entries[slot] = LegacyObjectEntry {
                state: LEGACY_OBJECT_LIVE,
                client,
                parent,
                object,
                class,
            };
            true
        } else {
            false
        }
    }

    fn remove_client(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state != LEGACY_OBJECT_EMPTY && e.client == client {
                e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                e.client = 0;
                e.parent = 0;
                e.object = 0;
                e.class = 0;
            }
        }
    }

    #[inline(never)]
    fn mark_subtree_bfs(&mut self, client: u32, root_obj: u32) -> (bool, Option<usize>, usize) {
        let mut root_found = false;
        let mut root_slot = None;
        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        for (idx, e) in self.entries.iter_mut().enumerate() {
            if e.state == LEGACY_OBJECT_LIVE && e.client == client {
                if e.object == root_obj {
                    e.state = LEGACY_OBJECT_REMOVING;
                    root_found = true;
                    root_slot = Some(idx);
                } else if e.parent == root_obj {
                    e.state = LEGACY_OBJECT_REMOVING;
                    if q_tail < N {
                        self.remove_queue[q_tail] = e.object;
                        q_tail += 1;
                    }
                }
            }
        }
        while q_head < q_tail {
            let parent = self.remove_queue[q_head];
            q_head += 1;
            for e in self.entries.iter_mut() {
                if e.state == LEGACY_OBJECT_LIVE && e.client == client && e.parent == parent {
                    e.state = LEGACY_OBJECT_REMOVING;
                    if q_tail < N {
                        self.remove_queue[q_tail] = e.object;
                        q_tail += 1;
                    }
                }
            }
        }
        (root_found, root_slot, q_tail)
    }

    #[inline(never)]
    fn remove_subtree(&mut self, client: u32, root_obj: u32, mut on_remove: impl FnMut(u32, u32)) {
        if client == 0 || root_obj == 0 {
            return;
        }
        let (root_found, root_slot, child_count) = self.mark_subtree_bfs(client, root_obj);
        if child_count == 0 {
            if let Some(idx) = root_slot {
                let obj = self.entries[idx].object;
                let cls = self.entries[idx].class;
                self.entries[idx].state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                self.entries[idx].client = 0;
                self.entries[idx].parent = 0;
                self.entries[idx].object = 0;
                self.entries[idx].class = 0;
                on_remove(obj, cls);
            } else {
                on_remove(root_obj, 0);
            }
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state == LEGACY_OBJECT_REMOVING && e.client == client {
                let obj = e.object;
                let cls = e.class;
                e.state = core::hint::black_box(LEGACY_OBJECT_EMPTY);
                e.client = 0;
                e.parent = 0;
                e.object = 0;
                e.class = 0;
                on_remove(obj, cls);
            }
        }
        if !root_found {
            on_remove(root_obj, 0);
        }
    }

    #[inline(never)]
    fn for_each_subtree(&mut self, client: u32, root_obj: u32, mut on_visit: impl FnMut(u32, u32)) {
        if client == 0 || root_obj == 0 {
            return;
        }
        let (root_found, root_slot, child_count) = self.mark_subtree_bfs(client, root_obj);
        if child_count == 0 {
            if let Some(idx) = root_slot {
                self.entries[idx].state = LEGACY_OBJECT_LIVE;
                on_visit(self.entries[idx].object, self.entries[idx].class);
            } else {
                on_visit(root_obj, 0);
            }
            return;
        }
        for e in self.entries.iter_mut() {
            if e.state == LEGACY_OBJECT_REMOVING && e.client == client {
                e.state = LEGACY_OBJECT_LIVE;
                on_visit(e.object, e.class);
            }
        }
        if !root_found {
            on_visit(root_obj, 0);
        }
    }
}

/// Heap-allocated workspace keeping kernel stack frames well below 1,024 bytes.
pub(crate) struct GspWorkspace {
    pci_info: NvRsGspPciInfo,
    extra_pci: Ga10xExtraPciInfo,
    booter_load_params: Option<HsFalconExecParams>,
    bl_desc: Option<GenericBlDesc>,
    bl_img: [u8; 1024],
    bl_img_len: usize,
    libos_args_dma: u64,
    boot_app_version: u32,
    wpr_meta: GspFwWprMeta,
    wpr_bytes: [u8; 256],
    staging_static_info_620: R620GspStaticConfig,
    page_tmp: [u8; MSG_PAGE_BYTES],
    scratch: [u8; GSP_SCRATCH_BYTES],
    nvdm_buf: [u8; GSP_SCRATCH_BYTES],
    tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    /// Parent-child object tracking for legacy `forward_escape` allocations so freeing a
    /// parent removes descendant TSG and subdevice tracking entries.
    #[cfg(not(nv_rs_edu_guest))]
    legacy_objects: LegacyObjectTable<MAX_LEGACY_OBJECTS>,
}

struct HeapWorkspace(NonNull<GspWorkspace>);

impl HeapWorkspace {
    fn allocate() -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<GspWorkspace>()) }
            .cast::<GspWorkspace>();
        NonNull::new(raw).map(Self).ok_or(-12)
    }

    fn as_mut(&mut self) -> &mut GspWorkspace {
        unsafe { self.0.as_mut() }
    }

    fn into_raw(self) -> *mut GspWorkspace {
        let ptr = self.0.as_ptr();
        mem::forget(self);
        ptr
    }
}

impl Drop for HeapWorkspace {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

#[cfg(test)]
const MAX_STALE_REQUESTS: usize = 8;

#[cfg(test)]
#[derive(Clone, Copy)]
struct StaleRequest {
    active: bool,
    function: u32,
    start_seq: u32,
    next_cont_seq: u32,
    awaiting_cont: bool,
}

#[cfg(test)]
impl StaleRequest {
    const fn empty() -> Self {
        Self {
            active: false,
            function: 0,
            start_seq: 0,
            next_cont_seq: 0,
            awaiting_cont: false,
        }
    }
}

/// Pure, transport-agnostic GSP-RM RPC client engine operating on any `SequencerHost`
/// (kept for legacy ring unit tests; live GA102+ sessions use `SysmemGspQueue`).
#[cfg(test)]
pub struct GspRpcEngine {
    pub indices: RingIndices,
    pub max_poll_iters: u32,
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
    stale_requests: [StaleRequest; MAX_STALE_REQUESTS],
    stale_next: usize,
    evicted_cont_seq: Option<u32>,
}

#[cfg(test)]
impl GspRpcEngine {
    pub const fn new(indices: RingIndices, max_poll_iters: u32) -> Self {
        Self {
            indices,
            max_poll_iters,
            sequencer_cmds_executed: 0,
            nocat_records_seen: 0,
            last_nocat: None,
            stale_requests: [const { StaleRequest::empty() }; MAX_STALE_REQUESTS],
            stale_next: 0,
            evicted_cont_seq: None,
        }
    }

    fn record_stale_request(
        &mut self,
        function: u32,
        start_seq: u32,
        next_cont_seq: u32,
        awaiting_cont: bool,
    ) {
        let mut chosen = None;
        for step in 0..MAX_STALE_REQUESTS {
            let idx = (self.stale_next.wrapping_add(step)) % MAX_STALE_REQUESTS;
            if !self.stale_requests[idx].active {
                chosen = Some(idx);
                break;
            }
        }
        if chosen.is_none() {
            for step in 0..MAX_STALE_REQUESTS {
                let idx = (self.stale_next.wrapping_add(step)) % MAX_STALE_REQUESTS;
                if !self.stale_requests[idx].awaiting_cont {
                    chosen = Some(idx);
                    break;
                }
            }
        }
        let idx = chosen.unwrap_or(self.stale_next % MAX_STALE_REQUESTS);
        let prev = self.stale_requests[idx];
        if prev.active && prev.awaiting_cont {
            self.evicted_cont_seq = Some(prev.next_cont_seq);
        }
        self.stale_requests[idx] = StaleRequest {
            active: true,
            function,
            start_seq,
            next_cont_seq,
            awaiting_cont,
        };
        self.stale_next = idx.wrapping_add(1) % MAX_STALE_REQUESTS;
    }

    fn consume_stale_reply(&mut self, rpc: &nv_rs_core::gpu::gsp_rpc::RpcHeader) -> bool {
        if rpc.function == func::CONTINUATION_RECORD {
            for s in self.stale_requests.iter_mut() {
                if s.active && s.awaiting_cont && rpc.sequence == s.next_cont_seq {
                    s.next_cont_seq = s.next_cont_seq.wrapping_add(1);
                    return true;
                }
            }
            return false;
        }
        for s in self.stale_requests.iter_mut() {
            if s.active && s.awaiting_cont {
                s.active = false;
            }
        }
        for s in self.stale_requests.iter_mut() {
            if s.active
                && !s.awaiting_cont
                && s.function == rpc.function
                && s.start_seq == rpc.sequence
            {
                s.awaiting_cont = true;
                s.next_cont_seq = s.start_seq.wrapping_add(1);
                self.evicted_cont_seq = None;
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            abi,
        )
        .map_err(|(st, _)| st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi_staged<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), (NvStatus, bool)> {
        let initial_seq = self.indices.next_seq;
        let send_res = match abi {
            GspAbiVersion::R620 => gsp_transport::send_rpc_fragmented_620(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            ),
            GspAbiVersion::R580 => gsp_transport::send_rpc_fragmented(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                GSP_PACKET_MAX_RPC_BYTES,
            ),
        };
        let (start_seq, _packets) = match send_res {
            Ok(v) => v,
            Err(st) => return Err((st, self.indices.next_seq != initial_seq)),
        };
        let cap = expected_rx_len.min(rx_out.len());
        let mut asm = ContinuationAssembler::new(function, start_seq, cap);
        let polls = self.max_poll_iters.max(1);
        let pstart = match abi {
            GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
            GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
        };
        let mut empty_polls = 0u32;
        let mut msg_reads = 0u32;
        let max_msgs = polls.saturating_add(64);
        while empty_polls < polls && msg_reads < max_msgs {
            let received = match abi {
                GspAbiVersion::R620 => gsp_transport::recv_rpc_620(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )
                .map_err(|st| (st, true))?
                .map(|(_, rpc, plen)| (rpc, plen)),
                GspAbiVersion::R580 => gsp_transport::recv_rpc(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )
                .map_err(|st| (st, true))?
                .map(|(_, rpc, plen)| (rpc, plen)),
            };
            match received {
                Some((rpc, plen)) => {
                    msg_reads += 1;
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = gsp_transport::dispatch_sequencer_event(
                            host,
                            &rpc,
                            &scratch[pstart..pstart + plen],
                        )
                        .map_err(|st| (st, true))?;
                        self.sequencer_cmds_executed =
                            self.sequencer_cmds_executed.saturating_add(ran);
                        continue;
                    }
                    if rpc.function == event::GSP_POST_NOCAT_RECORD {
                        if let Ok(rec) = GspPostNocatRecord::decode(&scratch[pstart..pstart + plen])
                        {
                            self.last_nocat = Some(rec);
                        }
                        self.nocat_records_seen = self.nocat_records_seen.saturating_add(1);
                        continue;
                    }
                    if rpc.function >= event::FIRST_EVENT {
                        continue;
                    }
                    if !asm.received_primary() && self.consume_stale_reply(&rpc) {
                        continue;
                    }
                    if !asm.received_primary() {
                        if rpc.function == func::CONTINUATION_RECORD
                            && self.evicted_cont_seq == Some(rpc.sequence)
                        {
                            self.evicted_cont_seq = Some(rpc.sequence.wrapping_add(1));
                            continue;
                        }
                        if rpc.function != func::CONTINUATION_RECORD
                            && (start_seq.wrapping_sub(rpc.sequence) as i32) > 0
                        {
                            self.evicted_cont_seq = Some(rpc.sequence.wrapping_add(1));
                            continue;
                        }
                        if rpc.function != func::CONTINUATION_RECORD {
                            self.evicted_cont_seq = None;
                        }
                    }
                    let done = asm
                        .push(&rpc, &scratch[pstart..pstart + plen], &mut rx_out[..cap])
                        .map_err(|_| (NvStatus(0x25), true))?;
                    if done {
                        return Ok((asm.primary_status(), asm.received_bytes()));
                    }
                }
                None => {
                    empty_polls += 1;
                    host.delay_us(10);
                }
            }
        }
        self.record_stale_request(
            function,
            start_seq,
            asm.expected_seq(),
            asm.received_primary(),
        );
        Err((NvStatus(0x65), true))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_root_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        process_id: u32,
        name: &[u8],
        abi: GspAbiVersion,
    ) -> Result<NvStatus, NvStatus> {
        if tx_buf.len() < ALLOC_ROOT_PAYLOAD_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, process_id);
        let copy_len = name.len().min(99);
        copy_bytes_novec(&mut tx_buf[0x08..0x08 + copy_len], &name[..copy_len]);
        let (st, _) = self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            func::ALLOC_ROOT,
            &tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES],
            rx_buf,
            ALLOC_ROOT_PAYLOAD_BYTES,
            abi,
        )?;
        Ok(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rm_control_staged_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
        abi: GspAbiVersion,
    ) -> Result<NvStatus, (NvStatus, bool)> {
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(params.len())
            .ok_or((NvStatus::INVALID_ARGUMENT, false))?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        zero_bytes_novec(&mut tx_buf[..RM_CONTROL_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, object);
        wr_u32_le(tx_buf, 0x08, cmd);
        wr_u32_le(tx_buf, 0x0c, 0);
        wr_u32_le(tx_buf, 0x10, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_CONTROL_HEADER_BYTES..total], params);
        let (rpc_st, rx_len) = self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_CONTROL,
            &tx_buf[..total],
            rx_buf,
            total,
            abi,
        )?;
        let (st, _) = decode_rm_control_reply(rpc_st, &rx_buf[..rx_len], params);
        Ok(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rm_control_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
        abi: GspAbiVersion,
    ) -> Result<NvStatus, NvStatus> {
        self.rm_control_staged_with_abi(
            host, cmdq, msgq, scratch, tx_buf, rx_buf, client, object, cmd, params, abi,
        )
        .map_err(|(st, _)| st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rm_free_staged_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        abi: GspAbiVersion,
    ) -> Result<NvStatus, (NvStatus, bool)> {
        let payload = FreePayload {
            client,
            parent: 0,
            object,
            status: 0,
        };
        let n = payload
            .encode(tx_buf)
            .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let (rpc_st, rx_len) = self.rpc_call_with_abi_staged(
            host,
            cmdq,
            msgq,
            scratch,
            func::FREE,
            &tx_buf[..n],
            rx_buf,
            FREE_PAYLOAD_BYTES,
            abi,
        )?;
        Ok(decode_rm_free_reply(rpc_st, &rx_buf[..rx_len]))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn map_memory_dma_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: &mut MapMemoryDmaPayload,
        abi: GspAbiVersion,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, rx_len) = self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            func::MAP_MEMORY_DMA,
            &tx_buf[..n],
            rx_buf,
            MAP_MEMORY_DMA_PAYLOAD_BYTES,
            abi,
        )?;
        if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
            if let Ok(decoded) = MapMemoryDmaPayload::decode(&rx_buf[..rx_len]) {
                payload.dma_offset = decoded.dma_offset;
            }
        }
        Ok(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unloading_guest_driver_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        in_pm_transition: bool,
        gc6_entering: bool,
        new_level: u32,
        abi: GspAbiVersion,
    ) -> Result<NvStatus, NvStatus> {
        let payload = UnloadingGuestDriverPayload {
            in_pm_transition,
            gc6_entering,
            new_level,
        };
        let n = payload
            .encode_v1(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            func::UNLOADING_GUEST_DRIVER,
            &tx_buf[..n],
            rx_buf,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
            abi,
        )?;
        Ok(st)
    }
}

/// Persistent live GSP-RM RPC session for one Turing–Blackwell GPU.
struct LiveGspSession {
    active: bool,
    /// `true` while a boot has claimed this slot before releasing `GSP_SESSIONS` for
    /// DMA setup / PCI bus-master enable, preventing concurrent boots from racing or
    /// tearing down an in-progress session.
    booting: bool,
    /// `true` when lost-device PM suspend (`mark_suspend_teardown_skipped`) cancelled an
    /// in-flight `booting` slot reservation before the boot worker enabled Bus Master or
    /// started firmware. Cleared only on full quiesced teardown / clean slot claim.
    boot_cancelled: bool,
    /// `true` while the dedicated runtime worker owns this live session (from park/adoption
    /// until worker stop teardown), preventing diagnostic last-file cleanup
    /// (`nv_rs_rmapi_gpu_release`) from tearing down the session while `runtime_started` is set.
    worker_owned: bool,
    /// Monotonic non-zero session generation assigned on boot slot claim so adopting/booting
    /// workers bind publication and parking to one exact session record and never mix facts
    /// from a retired session onto a newer session on the same `gpu_id`.
    session_gen: u64,
    gpu_id: u32,
    pci: *mut c_void,
    family: ArchFamily,
    fw_family: GspFirmwareChipFamily,
    abi: GspAbiVersion,
    fw_release: GspFwRelease,
    queue: SysmemGspQueue,
    shared: SharedQueueOwned,
    fw_radix3: Option<Radix3Owned>,
    ucodes_radix3: Option<Radix3Owned>,
    workspace: *mut GspWorkspace,
    dma: Option<LinuxDma>,
    wpr_dma: Option<DmaBuffer>,
    rmargs_dma: Option<DmaBuffer>,
    libos_args_dma: Option<DmaBuffer>,
    loginit_dma: Option<DmaBuffer>,
    logintr_dma: Option<DmaBuffer>,
    logrm_dma: Option<DmaBuffer>,
    logmnoc_dma: Option<DmaBuffer>,
    logdbg_dma: Option<DmaBuffer>,
    logroot_dma: Option<DmaBuffer>,
    logrmon_dma: Option<DmaBuffer>,
    logkrnl_dma: Option<DmaBuffer>,
    oom_report_dma: Option<DmaBuffer>,
    rm_state_monitor_dma: Option<DmaBuffer>,
    notify_op_dma: Option<DmaBuffer>,
    crash_report_dma: Option<DmaBuffer>,
    sysmem_flush_dma: Option<DmaBuffer>,
    /// Set before programming `REG_PFB_NISO_FLUSH_SYSMEM_ADDR{,_HI}` so teardown always
    /// clears the register pair before releasing `sysmem_flush_dma` (or retains DMA on error).
    sysmem_flush_programmed: bool,
    booter_unload_dma: Option<DmaBuffer>,
    booter_load_dma: Option<DmaBuffer>,
    boot_img_dma: Option<DmaBuffer>,
    boot_sig_dma: Option<DmaBuffer>,
    dma_retained: bool,
    /// Latched `true` whenever `#664`/`#703` returns `HsFalconExecError::Unquiesced`
    /// or SEC2 teardown fails to confirm Falcon quiescence and WPR2 clear.
    /// Forces fail-closed RPC rejection and DMA/slot retention.
    hs_unquiesced: bool,
    /// `true` when teardown observed `NV_PFB_PRI_MMU_WPR2_ADDR_HI[31:4] != 0`
    /// (WPR2 still active after Falcon reset / unload attempt). Because PM resume
    /// retained-DMA retry forbids PCI Bus Master (required for SEC2 `BooterUnload`),
    /// PM retry can never clear WPR2, so PM classifies this slot as
    /// `PmQuarantineState::PermanentDmaQuarantined` rather than `RetryableNativeRetained`.
    wpr2_active: bool,
    /// `true` while PCI bus mastering was enabled for this session (or re-enabled during
    /// fallback teardown) and a subsequent `nv_rs_pci_bus_master(pci, false)` has not yet
    /// succeeded, allowing later teardowns to retry ONLY bus-master disable even while
    /// `hs_unquiesced` keeps the slot and DMA permanently quarantined.
    pci_bus_master_disable_pending: bool,
    booter_unload_params: Option<HsFalconExecParams>,
    has_static_info: bool,
    static_info: GspStaticInfo,
    static_info_620: R620GspStaticConfig,
    /// Cached `publish_gsp_session_facts` parameters so a runtime worker adopting an already
    /// active diagnostic-opened session republishes identical video/topology facts.
    published_usable_base: u64,
    published_client_end: u64,
    published_vram_total_bytes: u64,
    #[cfg(not(nv_rs_edu_guest))]
    published_fb_topology: Option<nv_rs_core::rmapi::gpu::FbTopology>,
    /// Tracked `(client, 0x2080 subdevice)` allocations forwarded through `forward_escape`.
    #[cfg(not(nv_rs_edu_guest))]
    subdevices: [(u32, u32); 32],
    /// Tracked owners for GSP-RM `0xc763`/`0xc863` access-bit buffers.
    #[cfg(not(nv_rs_edu_guest))]
    access_bits_owners: [AccessBitsOwner; 32],
    /// Round-robin start cursor for [`Self::drain_pending_access_bits_cleanup`] so a
    /// repeatedly timing-out entry cannot starve later `pending_cleanup` slots.
    #[cfg(not(nv_rs_edu_guest))]
    access_bits_drain_cursor: u8,
}

/// Ownership tracking entry for a GSP-RM `0xc763`/`0xc863` access-bit buffer.
#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AccessBitsOwner {
    handle: u32,
    client: u32,
    /// `true` when an uncertain `GSP_RM_ALLOC` failed and its immediate compensating `FREE`
    /// did not confirm `NvStatus::OK`. UVM drops its registry slot and zeros `handle_out`,
    /// so this entry is NOT a live UVM handle and is drained via compensating `FREE` on
    /// subsequent access-bits operations (and cleared on client removal / session teardown).
    pending_cleanup: bool,
}

#[cfg(not(nv_rs_edu_guest))]
impl AccessBitsOwner {
    const EMPTY: Self = Self {
        handle: 0,
        client: 0,
        pending_cleanup: false,
    };

    #[inline]
    const fn is_empty(&self) -> bool {
        self.handle == 0
    }

    #[inline]
    const fn is_live(&self) -> bool {
        self.handle != 0 && self.client != 0 && !self.pending_cleanup
    }
}

/// Outcome of one bounded [`LiveGspSession::drain_pending_access_bits_cleanup_in_budget`] pass.
#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AccessBitsDrainOutcome {
    /// Number of `pending_cleanup` slots reclaimed (`NvStatus::OK` or `NV_ERR_OBJECT_NOT_FOUND`).
    reclaimed: usize,
    /// Number of `pending_cleanup` slots attempted during this pass.
    attempted: usize,
    /// Number of table slots inspected (both skipped and attempted) before stopping.
    scanned: usize,
    /// `true` when the pass hit `max_attempts` while at least one unvisited `pending_cleanup`
    /// slot remained within `scan_limit` (and neither `hs_unquiesced` nor RPC timeout `0x65`
    /// stopped the pass).
    deferred_by_cap: bool,
    /// `true` when the pass stopped early due to an RPC timeout (`NvStatus(0x65)`).
    stopped_on_timeout: bool,
}

/// Result of a single lock-bounded allocation attempt in
/// [`LiveGspSession::alloc_access_bits_owner_step`].
#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessBitsAllocStep {
    Done(Result<(), NvStatus>),
    /// No slot was available (or a pending duplicate handle remained unvisited) only because the
    /// bounded drain hit `ACCESS_BITS_DRAIN_MAX_ATTEMPTS` while unvisited `pending_cleanup` slots
    /// remained. Caller should drop its lock guards and continue draining with the remaining scan
    /// budget.
    ContinueDrain { scanned: usize },
}

/// Executes [`LiveGspSession::alloc_access_bits_owner_step`] across bounded lock holds so each
/// hold attempts at most [`LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS`] pending-cleanup `FREE`
/// RPCs, while still giving every `pending_cleanup` slot in the table one chance to reclaim space
/// before reporting `0x1a` (`NV_ERR_INSUFFICIENT_RESOURCES`).
#[cfg(not(nv_rs_edu_guest))]
fn run_access_bits_alloc_batches(
    mut step_fn: impl FnMut(usize) -> AccessBitsAllocStep,
) -> Result<(), NvStatus> {
    let mut remaining_scan = LiveGspSession::ACCESS_BITS_OWNERS_MAX;
    loop {
        match step_fn(remaining_scan) {
            AccessBitsAllocStep::Done(res) => return res,
            AccessBitsAllocStep::ContinueDrain { scanned } => {
                let advance = scanned.max(LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS);
                remaining_scan = remaining_scan.saturating_sub(advance);
                if remaining_scan == 0 {
                    return Err(NvStatus(0x1a));
                }
            }
        }
    }
}

impl LiveGspSession {
    const fn empty() -> Self {
        Self {
            active: false,
            booting: false,
            boot_cancelled: false,
            worker_owned: false,
            session_gen: 0,
            gpu_id: 0,
            pci: ptr::null_mut(),
            family: ArchFamily::Ampere,
            fw_family: GspFirmwareChipFamily::Ga10x,
            abi: DEFAULT_GSP_ABI,
            fw_release: GspFwRelease::V580_178_04,
            queue: SysmemGspQueue::new(),
            shared: SharedQueueOwned::empty(),
            fw_radix3: None,
            ucodes_radix3: None,
            workspace: ptr::null_mut(),
            dma: None,
            wpr_dma: None,
            rmargs_dma: None,
            libos_args_dma: None,
            loginit_dma: None,
            logintr_dma: None,
            logrm_dma: None,
            logmnoc_dma: None,
            logdbg_dma: None,
            logroot_dma: None,
            logrmon_dma: None,
            logkrnl_dma: None,
            oom_report_dma: None,
            rm_state_monitor_dma: None,
            notify_op_dma: None,
            crash_report_dma: None,
            sysmem_flush_dma: None,
            sysmem_flush_programmed: false,
            booter_unload_dma: None,
            booter_load_dma: None,
            boot_img_dma: None,
            boot_sig_dma: None,
            dma_retained: false,
            hs_unquiesced: false,
            wpr2_active: false,
            pci_bus_master_disable_pending: false,
            booter_unload_params: None,
            has_static_info: false,
            static_info: GspStaticInfo::empty(),
            static_info_620: R620GspStaticConfig::empty(),
            published_usable_base: 0,
            published_client_end: 0,
            published_vram_total_bytes: 0,
            #[cfg(not(nv_rs_edu_guest))]
            published_fb_topology: None,
            #[cfg(not(nv_rs_edu_guest))]
            subdevices: [(0, 0); 32],
            #[cfg(not(nv_rs_edu_guest))]
            access_bits_owners: [AccessBitsOwner::EMPTY; 32],
            #[cfg(not(nv_rs_edu_guest))]
            access_bits_drain_cursor: 0,
        }
    }

    #[inline]
    const fn is_occupied(&self) -> bool {
        self.active || self.booting || self.dma_retained || self.hs_unquiesced
    }

    #[inline]
    fn latch_unquiesced(&mut self) {
        self.hs_unquiesced = true;
        self.dma_retained = true;
    }

    /// Finalizes a `level >= 9` boot after the optional boot-time FB topology probe.
    ///
    /// Ordinary non-unquiesced topology probe failures (`TopologyProbeOutcome::Fallback`
    /// with `!self.hs_unquiesced` and a live PCI lease) keep the session active so callers
    /// use fallback topology. If the probe returned `TopologyProbeOutcome::Cancelled`,
    /// latched `hs_unquiesced`, or suspend DMA revocation is observed, fail closed:
    /// deactivate the session, keep `hs_unquiesced` and `dma_retained` quarantined in the
    /// slot, clear published facts, and return `Err(-5)` (`-EIO`) so callers never receive
    /// a ready signal for a quarantined GPU session.
    fn finalize_level9_after_topology_probe(
        &mut self,
        usable_base: u64,
        client_end: u64,
        effective_total: u64,
        #[cfg(not(nv_rs_edu_guest))] probe_outcome: TopologyProbeOutcome,
    ) -> Result<(), i32> {
        #[cfg(not(nv_rs_edu_guest))]
        let probe_cancelled = probe_outcome == TopologyProbeOutcome::Cancelled;
        #[cfg(nv_rs_edu_guest)]
        let probe_cancelled = false;
        let revoked = pci_is_suspend_dma_revoked(self.pci);
        if self.hs_unquiesced || probe_cancelled || revoked {
            self.latch_unquiesced();
            if revoked || probe_cancelled {
                self.boot_cancelled = true;
            }
            self.active = false;
            self.booting = false;
            self.worker_owned = false;
            self.has_static_info = false;
            self.published_usable_base = 0;
            self.published_client_end = 0;
            self.published_vram_total_bytes = 0;
            #[cfg(not(nv_rs_edu_guest))]
            {
                self.published_fb_topology = None;
            }
            return Err(-5);
        }
        self.active = true;
        self.published_usable_base = usable_base;
        self.published_client_end = client_end;
        self.published_vram_total_bytes = effective_total;
        #[cfg(not(nv_rs_edu_guest))]
        {
            self.published_fb_topology = match probe_outcome {
                TopologyProbeOutcome::Probed(topo) => Some(topo),
                TopologyProbeOutcome::Fallback | TopologyProbeOutcome::Cancelled => None,
            };
        }
        Ok(())
    }

    /// Completes a diagnostic boot below level 9 (`level < 9`) by tearing down the
    /// just-booted session and returning `Err(-5)` (`-EIO`) if teardown retained DMA or
    /// latched `hs_unquiesced`, while preserving `Ok(())` when the slot released cleanly.
    fn finish_diagnostic_boot_below_level9(&mut self) -> Result<(), i32> {
        self.active = true;
        self.teardown_inner(false);
        if self.dma_retained || self.hs_unquiesced {
            Err(-5)
        } else {
            Ok(())
        }
    }

    fn reset_queue_in_place(&mut self) {
        self.queue = SysmemGspQueue::new();
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn clear_subdevices(&mut self) {
        for slot in self.subdevices.iter_mut() {
            slot.0 = core::hint::black_box(0);
            slot.1 = core::hint::black_box(0);
        }
        for owner in self.access_bits_owners.iter_mut() {
            owner.handle = core::hint::black_box(0);
            owner.client = core::hint::black_box(0);
            owner.pending_cleanup = core::hint::black_box(false);
        }
        self.access_bits_drain_cursor = 0;
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn record_subdevice(&mut self, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        let mut free_slot = None;
        for (i, &(c, h)) in self.subdevices.iter().enumerate() {
            if c == client && h == handle {
                return;
            }
            if c == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
        }
        if let Some(i) = free_slot {
            self.subdevices[i] = (client, handle);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn remove_subdevice(&mut self, client: u32, handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        for slot in self.subdevices.iter_mut() {
            if *slot == (client, handle) {
                *slot = (0, 0);
            }
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn remove_client_subdevices(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        for slot in self.subdevices.iter_mut() {
            if slot.0 == client {
                *slot = (0, 0);
            }
        }
        for owner in self.access_bits_owners.iter_mut() {
            if owner.client == client {
                *owner = AccessBitsOwner::EMPTY;
            }
        }
    }

    /// Total capacity of `access_bits_owners` per live GSP session.
    #[cfg(not(nv_rs_edu_guest))]
    const ACCESS_BITS_OWNERS_MAX: usize = 32;

    /// Maximum number of `pending_cleanup` access-bits entries attempted per foreground
    /// lock hold so slow GSP-RM `FREE` replies cannot hold `NodeLockGuard` and
    /// `GspSessionsGuard` across all 32 slots in a single lock acquisition.
    #[cfg(not(nv_rs_edu_guest))]
    const ACCESS_BITS_DRAIN_MAX_ATTEMPTS: usize = 4;

    /// Retries compensating `FREE` on up to `max_attempts` `pending_cleanup` access-bits
    /// owner entries within `scan_limit` table slots starting at `access_bits_drain_cursor`,
    /// reclaiming every slot whose `FREE` confirms `NvStatus::OK` or
    /// `NV_ERR_OBJECT_NOT_FOUND` (`0x57`). Advances `access_bits_drain_cursor` past every
    /// attempted entry for round-robin progress across all 32 slots, and stops early if
    /// `attempts >= max_attempts` (setting `deferred_by_cap` only if another unvisited
    /// `pending_cleanup` slot remains within `scan_limit`), the session becomes unquiesced,
    /// or an RPC times out (`0x65`).
    #[cfg(not(nv_rs_edu_guest))]
    fn drain_pending_access_bits_cleanup_in_budget<C>(
        &mut self,
        ctx: &mut C,
        max_attempts: usize,
        scan_limit: usize,
        mut free_fn: impl FnMut(&mut Self, &mut C, u32, u32) -> Result<NvStatus, (NvStatus, bool)>,
    ) -> AccessBitsDrainOutcome {
        let mut outcome = AccessBitsDrainOutcome {
            reclaimed: 0,
            attempted: 0,
            scanned: 0,
            deferred_by_cap: false,
            stopped_on_timeout: false,
        };
        if max_attempts == 0 || scan_limit == 0 {
            return outcome;
        }
        let len = self.access_bits_owners.len();
        let scan_len = scan_limit.min(len);
        let start = (self.access_bits_drain_cursor as usize) % len;
        for step in 0..scan_len {
            if self.hs_unquiesced {
                break;
            }
            let idx = (start + step) % len;
            let owner = self.access_bits_owners[idx];
            if owner.is_empty() || !owner.pending_cleanup {
                outcome.scanned += 1;
                continue;
            }
            if outcome.attempted >= max_attempts {
                // Resume the next batch at the exact first unvisited slot so
                // skipped live/empty entries between the last attempt and `idx`
                // are not re-scanned and double-counted against `scan_limit`.
                self.access_bits_drain_cursor = idx as u8;
                outcome.deferred_by_cap = true;
                break;
            }
            outcome.scanned += 1;
            outcome.attempted += 1;
            let next_cursor = ((idx + 1) % len) as u8;
            match free_fn(self, ctx, owner.client, owner.handle) {
                Ok(status) if status == NvStatus::OK || status == NvStatus(0x57) => {
                    self.access_bits_owners[idx] = AccessBitsOwner::EMPTY;
                    self.access_bits_drain_cursor = next_cursor;
                    outcome.reclaimed += 1;
                }
                Err((NvStatus(0x65), _)) => {
                    self.access_bits_drain_cursor = next_cursor;
                    outcome.stopped_on_timeout = true;
                    break;
                }
                _ => {
                    self.access_bits_drain_cursor = next_cursor;
                }
            }
        }
        outcome
    }

    /// Convenience wrapper over [`Self::drain_pending_access_bits_cleanup_in_budget`] scanning up
    /// to the full `access_bits_owners` table.
    #[cfg(not(nv_rs_edu_guest))]
    fn drain_pending_access_bits_cleanup<C>(
        &mut self,
        ctx: &mut C,
        max_attempts: usize,
        free_fn: impl FnMut(&mut Self, &mut C, u32, u32) -> Result<NvStatus, (NvStatus, bool)>,
    ) -> AccessBitsDrainOutcome {
        let len = self.access_bits_owners.len();
        self.drain_pending_access_bits_cleanup_in_budget(ctx, max_attempts, len, free_fn)
    }

    /// Frees the requested live access-bits owner `handle` before draining unrelated
    /// `pending_cleanup` entries. Preserves the existing `hs_unquiesced` quarantine check
    /// before sending any RPC, and preserves the requested handle's confirmed `FREE`
    /// result even if subsequent unrelated cleanup latches `hs_unquiesced`.
    #[cfg(not(nv_rs_edu_guest))]
    fn free_access_bits_owner<C>(
        &mut self,
        handle: u32,
        ctx: &mut C,
        mut free_fn: impl FnMut(&mut Self, &mut C, u32, u32) -> Result<NvStatus, (NvStatus, bool)>,
    ) -> NvStatus {
        if self.hs_unquiesced {
            return NvStatus(0x40);
        }
        let result = if let Some(idx) = self
            .access_bits_owners
            .iter()
            .position(|o| o.is_live() && o.handle == handle)
        {
            let client = self.access_bits_owners[idx].client;
            let st = match free_fn(self, ctx, client, handle) {
                Ok(st) => st,
                Err((st, _)) => st,
            };
            if st == NvStatus::OK {
                self.access_bits_owners[idx] = AccessBitsOwner::EMPTY;
            }
            st
        } else {
            NvStatus::OK
        };
        if !self.hs_unquiesced {
            let _ = self.drain_pending_access_bits_cleanup(
                ctx,
                Self::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
                &mut free_fn,
            );
        }
        result
    }

    /// Runs one lock-bounded drain+alloc step for `(handle, client)`.
    ///
    /// Attempts at most [`Self::ACCESS_BITS_DRAIN_MAX_ATTEMPTS`] `pending_cleanup` entries within
    /// `scan_limit`. If no slot is free (or a `pending_cleanup` entry with `handle` has not yet
    /// been visited) solely because the per-hold attempt cap stopped the drain while additional
    /// unvisited `pending_cleanup` entries remain, returns [`AccessBitsAllocStep::ContinueDrain`]
    /// so the caller can drop locks and continue draining in the next batch.
    #[cfg(not(nv_rs_edu_guest))]
    #[allow(clippy::too_many_arguments)]
    fn alloc_access_bits_owner_step<C>(
        &mut self,
        client: u32,
        handle: u32,
        expected_params_len: usize,
        scan_limit: usize,
        ctx: &mut C,
        mut alloc_fn: impl FnMut(&mut Self, &mut C) -> Result<(RmAllocReplyStatus, usize), (NvStatus, bool)>,
        mut free_fn: impl FnMut(&mut Self, &mut C, u32, u32) -> Result<NvStatus, (NvStatus, bool)>,
    ) -> AccessBitsAllocStep {
        if handle == 0 {
            return AccessBitsAllocStep::Done(Err(NvStatus::INVALID_ARGUMENT));
        }
        let drain = self.drain_pending_access_bits_cleanup_in_budget(
            ctx,
            Self::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            scan_limit,
            &mut free_fn,
        );
        if self.hs_unquiesced {
            return AccessBitsAllocStep::Done(Err(NvStatus(0x40)));
        }
        if self
            .access_bits_owners
            .iter()
            .any(|o| o.is_live() && o.handle == handle)
        {
            return AccessBitsAllocStep::Done(Err(NvStatus(0x3a))); // NV_ERR_INVALID_OBJECT_HANDLE
        }
        if self.access_bits_owners.iter().any(|o| o.handle == handle) {
            if drain.deferred_by_cap && !drain.stopped_on_timeout {
                return AccessBitsAllocStep::ContinueDrain {
                    scanned: drain.scanned,
                };
            }
            return AccessBitsAllocStep::Done(Err(NvStatus(0x3a))); // NV_ERR_INVALID_OBJECT_HANDLE
        }
        let Some(owner_slot) = self
            .access_bits_owners
            .iter()
            .position(AccessBitsOwner::is_empty)
        else {
            if drain.deferred_by_cap && !drain.stopped_on_timeout {
                return AccessBitsAllocStep::ContinueDrain {
                    scanned: drain.scanned,
                };
            }
            return AccessBitsAllocStep::Done(Err(NvStatus(0x1a)));
        };
        self.access_bits_owners[owner_slot] = AccessBitsOwner {
            handle,
            client,
            pending_cleanup: false,
        };
        let res = alloc_fn(self, ctx);
        let unquiesced = self.hs_unquiesced;
        let (alloc_outcome, owner_action) = settle_access_bits_buf_alloc(
            res,
            expected_params_len,
            unquiesced,
            || free_fn(self, ctx, client, handle),
        );
        match owner_action {
            AccessBitsOwnerAction::KeepLive => {}
            AccessBitsOwnerAction::Clear => {
                self.access_bits_owners[owner_slot] = AccessBitsOwner::EMPTY;
            }
            AccessBitsOwnerAction::RetainPendingCleanup => {
                self.access_bits_owners[owner_slot].pending_cleanup = true;
            }
        }
        AccessBitsAllocStep::Done(alloc_outcome)
    }

    /// Drains `pending_cleanup` access-bits entries in bounded batches, reserves an owner slot
    /// for `(handle, client)`, runs `alloc_fn`, and settles ownership via
    /// [`settle_access_bits_buf_alloc`].
    #[cfg(all(test, not(nv_rs_edu_guest)))]
    #[allow(clippy::too_many_arguments)]
    fn alloc_access_bits_owner<C>(
        &mut self,
        client: u32,
        handle: u32,
        expected_params_len: usize,
        ctx: &mut C,
        mut alloc_fn: impl FnMut(&mut Self, &mut C) -> Result<(RmAllocReplyStatus, usize), (NvStatus, bool)>,
        mut free_fn: impl FnMut(&mut Self, &mut C, u32, u32) -> Result<NvStatus, (NvStatus, bool)>,
    ) -> Result<(), NvStatus> {
        run_access_bits_alloc_batches(|scan_limit| {
            self.alloc_access_bits_owner_step(
                client,
                handle,
                expected_params_len,
                scan_limit,
                ctx,
                &mut alloc_fn,
                &mut free_fn,
            )
        })
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn subdevice_of(&self, client: u32) -> Option<u32> {
        if client == 0 {
            return None;
        }
        self.subdevices
            .iter()
            .find(|&&(c, h)| c == client && h != 0)
            .map(|&(_, h)| h)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn has_subdevice(&self, client: u32, handle: u32) -> bool {
        client != 0
            && handle != 0
            && self
                .subdevices
                .iter()
                .any(|&(c, h)| c == client && h == handle)
    }

    #[inline]
    fn wpr2_clear_confirmed(wpr2_hi_read: Result<u32, NvStatus>) -> bool {
        matches!(wpr2_hi_read, Ok(v) if (v >> 4) == 0)
    }

    /// Returns `true` only when a checked BAR0 read of `NV_PFB_PRI_MMU_WPR2_ADDR_HI`
    /// succeeded with a valid (non-`u32::MAX`) register value whose address field
    /// `[31:4]` is nonzero. Treats `Err(_)` and all-ones (`Ok(u32::MAX)`, silent
    /// faulted/disconnected BAR0 read) identically as unavailable (`false`) so the
    /// session remains retryable while [`Self::wpr2_clear_confirmed`] keeps the DMA
    /// release gate closed.
    #[inline]
    fn wpr2_active_confirmed(wpr2_hi_read: Result<u32, NvStatus>) -> bool {
        matches!(wpr2_hi_read, Ok(v) if v != u32::MAX && (v >> 4) != 0)
    }

    #[inline]
    fn wpr2_read_unavailable(wpr2_hi_read: Result<u32, NvStatus>) -> bool {
        matches!(wpr2_hi_read, Err(_) | Ok(u32::MAX))
    }

    #[inline]
    fn sec2_teardown_confirmed(
        gsp_reset_ok: bool,
        unload_mb0: Option<u32>,
        wpr2_hi_read: Result<u32, NvStatus>,
    ) -> bool {
        gsp_reset_ok && unload_mb0 == Some(0) && Self::wpr2_clear_confirmed(wpr2_hi_read)
    }

    #[inline]
    fn fallback_teardown_confirmed(
        gsp_reset_ok: bool,
        sec2_reset_ok: bool,
        wpr2_hi_read: Result<u32, NvStatus>,
    ) -> bool {
        gsp_reset_ok && sec2_reset_ok && Self::wpr2_clear_confirmed(wpr2_hi_read)
    }

    /// Runs the active `kgspTeardown_TU102` Falcon/SEC2 teardown sequence:
    /// `reset_falcon(GSP)` -> `FWSEC-SB` (`0x19`) -> SEC2 `BooterUnload` (`0xff/0xff`) ->
    /// verify `WPR2_ADDR_HI[31:4] == 0`.
    ///
    /// Genuine unquiesced failures (failed GSP Falcon reset, unquiesced FWSEC-SB, failed or
    /// nonzero Booter Unload, or a checked valid nonzero WPR2 read) latch `hs_unquiesced = true`
    /// (`PermanentDmaQuarantined`). When GSP reset and `BooterUnload` (`mailbox0 == 0`) both
    /// succeeded and the ONLY reason `WPR2_ADDR_HI[31:4] == 0` could not be confirmed is an
    /// unavailable BAR0 read (`Err(_)` or silent all-ones `Ok(u32::MAX)`), leaves
    /// `confirmed = false` (retaining DMA and disabling Bus Master) WITHOUT latching
    /// `hs_unquiesced`, keeping the slot `RetryableNativeRetained` for PM resume retry.
    #[inline(never)]
    fn run_active_sec2_teardown<H: RegisterIo>(
        host: &mut H,
        params: &HsFalconExecParams,
        mut run_fwsec_sb: impl FnMut(&mut H) -> Result<(), bool>,
        mut delay_us: impl FnMut(u32),
    ) -> ActiveSec2TeardownOutcome {
        let mut hs_unquiesced = false;
        let mut wpr2_active = false;
        let mut confirmed = false;
        let mut unload_log = None;
        let mut whi_log = None;
        let mut wpr2_only_unavailable = false;

        let gsp_reset_ok =
            reset_falcon_ga102(host, FalconRegs::GA102_GSP, 200_000, &mut delay_us).is_ok();
        if gsp_reset_ok {
            if let Err(sb_unquiesced) = run_fwsec_sb(host) {
                if sb_unquiesced {
                    hs_unquiesced = true;
                }
            }
            if !hs_unquiesced {
                let res =
                    execute_hs_falcon_ga102(host, FalconRegs::GA102_SEC2, params, &mut delay_us);
                let (mb0, mb1, unload_mb0) = match res {
                    Ok(o) => (o.mailbox0, o.mailbox1, Some(o.mailbox0)),
                    Err(e) => {
                        if matches!(e, HsFalconExecError::Unquiesced { .. }) {
                            hs_unquiesced = true;
                        }
                        (0x8000_0000 | e.status().0, 0, None)
                    }
                };
                let wpr2_hi_read = host.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI);
                wpr2_active = Self::wpr2_active_confirmed(wpr2_hi_read);
                let whi = match wpr2_hi_read {
                    Ok(v) if v != u32::MAX => v >> 4,
                    _ => u32::MAX,
                };
                unload_log = Some((mb0, mb1));
                whi_log = Some(whi);
                confirmed = !hs_unquiesced
                    && Self::sec2_teardown_confirmed(gsp_reset_ok, unload_mb0, wpr2_hi_read);
                wpr2_only_unavailable = !hs_unquiesced
                    && unload_mb0 == Some(0)
                    && Self::wpr2_read_unavailable(wpr2_hi_read);
            }
        }
        if !confirmed && !wpr2_only_unavailable {
            // Fail closed: keep DMA backing and session slot permanently quarantined when
            // GSP Falcon reset, unquiesced FWSEC-SB, Booter Unload (`mailbox0 == 0`), or checked
            // WPR2 clear (`WPR2_ADDR_HI[31:4] == 0`, with a valid BAR0 sample) failed.
            hs_unquiesced = true;
        }
        ActiveSec2TeardownOutcome {
            confirmed: confirmed && !hs_unquiesced,
            hs_unquiesced,
            wpr2_active,
            unload_log,
            whi_log,
        }
    }

    /// Resets GSP and SEC2 falcons on the inactive fallback / retained-slot teardown path and
    /// performs a checked read of `NV_PFB_PRI_MMU_WPR2_ADDR_HI`.
    ///
    /// When both Falcon resets succeed and `(WPR2_ADDR_HI >> 4) != 0` (regardless of FRTS offset)
    /// and `booter_unload_params` is available, temporarily enables bus master via
    /// `enable_bus_master`, runs optional `run_fwsec_sb` + SEC2 `BooterUnload`, and re-checks
    /// `WPR2_ADDR_HI[31:4] == 0` + `mailbox0 == 0`. Never assumes Falcon resets clear WPR2,
    /// and latches `hs_unquiesced` on `HsFalconExecError::Unquiesced` or unquiesced FWSEC-SB.
    #[inline(never)]
    fn run_fallback_engine_teardown<H: RegisterIo>(
        host: &mut H,
        booter_unload_params: Option<&HsFalconExecParams>,
        mut enable_bus_master: impl FnMut() -> bool,
        mut run_fwsec_sb: impl FnMut(&mut H) -> Result<(), bool>,
        mut delay_us: impl FnMut(u32),
    ) -> FallbackTeardownOutcome {
        let gsp_reset_ok =
            reset_falcon_ga102(host, FalconRegs::GA102_GSP, 200_000, &mut delay_us).is_ok();
        let sec2_reset_ok =
            reset_falcon_ga102(host, FalconRegs::GA102_SEC2, 200_000, &mut delay_us).is_ok();
        let mut wpr2_hi_read = host.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI);
        let mut hs_unquiesced = false;
        let mut unload_log = None;
        let mut confirmed =
            Self::fallback_teardown_confirmed(gsp_reset_ok, sec2_reset_ok, wpr2_hi_read);

        if !confirmed
            && gsp_reset_ok
            && sec2_reset_ok
            && Self::wpr2_active_confirmed(wpr2_hi_read)
        {
            if let Some(params) = booter_unload_params {
                if enable_bus_master() {
                    if let Err(sb_unquiesced) = run_fwsec_sb(host) {
                        if sb_unquiesced {
                            hs_unquiesced = true;
                        }
                    }
                    if !hs_unquiesced {
                        let sec2_pre_ok =
                            reset_falcon_ga102(host, FalconRegs::GA102_SEC2, 200_000, &mut delay_us)
                                .is_ok();
                        let unload_mb0 = if sec2_pre_ok {
                            match execute_hs_falcon_ga102(
                                host,
                                FalconRegs::GA102_SEC2,
                                params,
                                &mut delay_us,
                            ) {
                                Ok(o) => {
                                    unload_log = Some((o.mailbox0, o.mailbox1));
                                    Some(o.mailbox0)
                                }
                                Err(e) => {
                                    unload_log = Some((0x8000_0000 | e.status().0, 0));
                                    if matches!(e, HsFalconExecError::Unquiesced { .. }) {
                                        hs_unquiesced = true;
                                    }
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        wpr2_hi_read = host.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI);
                        confirmed = !hs_unquiesced
                            && Self::sec2_teardown_confirmed(
                                gsp_reset_ok && sec2_pre_ok,
                                unload_mb0,
                                wpr2_hi_read,
                            );
                    }
                }
            }
        }

        let whi_log = match wpr2_hi_read {
            Ok(v) if v != u32::MAX => v >> 4,
            _ => u32::MAX,
        };
        let wpr2_active = Self::wpr2_active_confirmed(wpr2_hi_read);
        FallbackTeardownOutcome {
            confirmed: confirmed && !hs_unquiesced,
            hs_unquiesced,
            wpr2_active,
            whi_log,
            unload_log,
        }
    }

    /// Executes the post-active-unload quiescence and PCI bus-master disable phase of teardown.
    ///
    /// - When `self.hs_unquiesced` is already latched, NEVER retries Falcon/Booter operations
    ///   and NEVER authorizes DMA release (`quiesced` is always `false`). If PCI bus-master
    ///   disable is still pending (or active SEC2 teardown just ran), retries ONLY
    ///   `disable_bus_master()` + `drain_read()` and updates `pci_bus_master_disable_pending`.
    /// - Otherwise, runs `run_fallback` when active SEC2 teardown was not attempted, then
    ///   disables PCI bus mastering and updates `pci_bus_master_disable_pending`.
    #[allow(clippy::too_many_arguments)]
    fn teardown_quiesce_step(
        &mut self,
        has_pci: bool,
        has_dma_resources: bool,
        active_sec2_teardown_attempted: bool,
        active_sec2_teardown_ok: bool,
        run_fallback: impl FnOnce(&mut Self) -> bool,
        disable_bus_master: impl FnOnce() -> i32,
        drain_read: impl FnOnce() -> (i32, u32),
    ) -> (bool, i32, i32) {
        if self.hs_unquiesced {
            if has_pci
                && (active_sec2_teardown_attempted || self.pci_bus_master_disable_pending)
            {
                let bm = disable_bus_master();
                self.pci_bus_master_disable_pending = bm != 0;
                let (rd, _) = drain_read();
                (false, bm, rd)
            } else {
                (false, -16, -16)
            }
        } else if has_pci {
            let engines_ok = if active_sec2_teardown_attempted {
                active_sec2_teardown_ok
            } else {
                run_fallback(self)
            };
            let bm = disable_bus_master();
            self.pci_bus_master_disable_pending = bm != 0;
            let (rd, drain_val) = drain_read();
            (
                engines_ok && !self.hs_unquiesced && bm == 0 && rd == 0 && drain_val != u32::MAX,
                bm,
                rd,
            )
        } else {
            (!has_dma_resources && !self.sysmem_flush_programmed, 0, 0)
        }
    }

    #[inline(never)]
    fn teardown_inner(&mut self, notify_rmapi_node: bool) {
        self.teardown_inner_with_bus_master_policy(notify_rmapi_node, true);
    }

    #[inline(never)]
    fn teardown_inner_with_bus_master_policy(
        &mut self,
        notify_rmapi_node: bool,
        allow_bus_master_for_fallback: bool,
    ) {
        let mut active_sec2_teardown_attempted = false;
        let mut active_sec2_teardown_ok = false;
        if self.active && !self.pci.is_null() && !self.workspace.is_null() && !self.hs_unquiesced {
            let ws = unsafe { &mut *self.workspace };
            let mut host = GspPciHost::with_ws_revocation_checked(self.pci, ws);
            let note_val = match self.abi {
                GspAbiVersion::R620 => {
                    // Exact 620.73.04 `kgspUnloadRm_IMPL`: fire-and-forget `GMCAPI_CMD_GSP_SUSPEND`
                    // (`0x0001_0004`) with 8-byte `GmcApiGspSuspendParams { flags = 0 }`.
                    let suspend_params = [0u8; 8];
                    let q_handle = self.shared.handle;
                    match self.queue.send_gmcapi_620(
                        self.shared.as_mut_slice(),
                        &mut ws.scratch,
                        &mut ws.nvdm_buf,
                        &mut host,
                        gmcapi_cmd::GSP_SUSPEND,
                        &suspend_params,
                        0,
                        || unsafe { gsp_queue_sync_write(q_handle) },
                    ) {
                        Ok(_) => 0,
                        Err(e) => 0x8000_0000 | e.0,
                    }
                }
                GspAbiVersion::R580 => {
                    let unload = UnloadingGuestDriverPayload {
                        in_pm_transition: false,
                        gc6_entering: false,
                        new_level: 0,
                    };
                    if let Ok(n) = unload.encode_v1(&mut ws.tx_payload) {
                        match sysmem_rpc_call(
                            GspAbiVersion::R580,
                            &mut self.queue,
                            &mut self.shared,
                            &mut host,
                            &mut ws.scratch,
                            &mut ws.nvdm_buf,
                            func::UNLOADING_GUEST_DRIVER,
                            &ws.tx_payload[..n],
                            &mut ws.rx_payload,
                            UNLOADING_GUEST_DRIVER_V1_BYTES,
                            GSP_RPC_POLL_ITERS,
                        ) {
                            Ok((st, _)) => st.0,
                            Err(st) => 0x8000_0000 | st.0,
                        }
                    } else {
                        0x8000_001f
                    }
                }
            };
            if host.unquiesced || host.revoked || pci_is_suspend_dma_revoked(self.pci) {
                self.hs_unquiesced = true;
            }
            unsafe {
                nv_rs_bringup_note(self.pci, NOTE_GSP_UNLOAD, note_val);
                gsp_log(self.pci, 90, note_val, 0);
            }

            // Wait for `NV_PGSP_FALCON_MAILBOX0 & 0x8000_0000 != 0` (`_kgspIsProcessorSuspended`),
            // draining any pending status queue events unless suspend DMA revocation already fired.
            if !self.hs_unquiesced {
                let q_handle = self.shared.handle;
                for _ in 0..200_000u32 {
                    if host.revoked || pci_is_suspend_dma_revoked(self.pci) {
                        self.hs_unquiesced = true;
                        break;
                    }
                    if self.abi == GspAbiVersion::R620 {
                        let _ = self.queue.recv_one_620(
                            self.shared.as_mut_slice(),
                            &mut ws.scratch,
                            &mut host,
                            || unsafe { gsp_queue_sync_read(q_handle) },
                            |off| unsafe { gsp_queue_sync_page(q_handle, off) },
                        );
                    }
                    let mb0 = host
                        .read32(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0)
                        .unwrap_or(0);
                    if (mb0 & 0x8000_0000) != 0
                        || !is_riscv_active_ga102(&mut host, FalconRegs::GA102_GSP).unwrap_or(false)
                    {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(10) };
                }
            }

            // Exact `kgspTeardown_TU102`: `reset_falcon(GSP)` -> `FWSEC-SB` (`0x19`) ->
            // SEC2 `BooterUnload` (`0xff/0xff`) -> verify `WPR2_ADDR_HI[31:4] == 0`.
            // Route every Falcon reset and HS launch write through `RevocationCheckedRegisters`
            // (`nv_rs_pci_write32_unless_suspend_revoked` under `p->access`), matching native boot.
            if !self.hs_unquiesced {
                if let Some(params) = self.booter_unload_params {
                    active_sec2_teardown_attempted = true;
                    let pci = self.pci;
                    let mut dma_opt = self.dma.as_mut();
                    let mut teardown_bus = PciTokenBus::new(pci);
                    let mut teardown_regs = RevocationCheckedRegisters::new(&mut teardown_bus);
                    let outcome = Self::run_active_sec2_teardown(
                        &mut teardown_regs,
                        &params,
                        |h| {
                            if let Some(dma) = dma_opt.as_deref_mut() {
                                run_fwsec_sb_ga102(pci, dma, h).map_err(|e| e.unquiesced)
                            } else {
                                Ok(())
                            }
                        },
                        |us| unsafe {
                            nv_rs_os_busy_us(us);
                        },
                    );
                    if outcome.hs_unquiesced || teardown_regs.revoked {
                        self.hs_unquiesced = true;
                    }
                    self.wpr2_active = outcome.wpr2_active;
                    if let Some((mb0, mb1)) = outcome.unload_log {
                        unsafe { gsp_log(pci, 91, mb0, mb1) };
                    }
                    if let Some(whi) = outcome.whi_log {
                        unsafe { gsp_log(pci, 92, whi, 0) };
                    }
                    active_sec2_teardown_ok = outcome.confirmed && !self.hs_unquiesced;
                }
            }
        }

        // Fail closed on `#664`/`#703` `HsFalconExecError::Unquiesced` or unconfirmed SEC2
        // teardown: never free DMA backing or release the session slot if quiescence is
        // unconfirmed.
        let has_dma_resources = !self.shared.handle.is_null()
            || self.dma.is_some()
            || self.fw_radix3.is_some()
            || self.ucodes_radix3.is_some();
        let pci_raw = self.pci;
        let (mut quiesced, bm_rc, rd_rc) = self.teardown_quiesce_step(
            !pci_raw.is_null(),
            has_dma_resources,
            active_sec2_teardown_attempted,
            active_sec2_teardown_ok,
            |this| {
                let pci = this.pci;
                let unload_params = this.booter_unload_params;
                let mut teardown_bus = PciTokenBus::new(pci);
                let mut teardown_regs = RevocationCheckedRegisters::new(&mut teardown_bus);
                let mut dma_opt = this.dma.as_mut();
                let outcome = Self::run_fallback_engine_teardown(
                    &mut teardown_regs,
                    unload_params.as_ref(),
                    || {
                        allow_bus_master_for_fallback
                            && unsafe { nv_rs_pci_bus_master(pci, true) == 0 }
                    },
                    |h| {
                        if let Some(dma) = dma_opt.as_deref_mut() {
                            run_fwsec_sb_ga102(pci, dma, h).map_err(|e| e.unquiesced)
                        } else {
                            Ok(())
                        }
                    },
                    |us| unsafe {
                        nv_rs_os_busy_us(us);
                    },
                );
                if outcome.hs_unquiesced || teardown_regs.revoked {
                    this.hs_unquiesced = true;
                }
                this.wpr2_active = outcome.wpr2_active;
                if let Some((mb0, mb1)) = outcome.unload_log {
                    unsafe { gsp_log(pci, 91, mb0, mb1) };
                }
                unsafe { gsp_log(pci, 92, outcome.whi_log, 0) };
                outcome.confirmed && !this.hs_unquiesced
            },
            || unsafe { nv_rs_pci_bus_master(pci_raw, false) },
            || {
                let mut drain_val = 0u32;
                let rd = unsafe { nv_rs_pci_read32(pci_raw, 0, &mut drain_val) };
                (rd, drain_val)
            },
        );

        // Clear `REG_PFB_NISO_FLUSH_SYSMEM_ADDR{,_HI}` before releasing `sysmem_flush_dma`
        // so no freed IOVA remains live in hardware registers across a reprobe when bus
        // mastering is re-enabled. If the clear writes fail, retain DMA fail-closed.
        if quiesced && (self.sysmem_flush_programmed || self.sysmem_flush_dma.is_some()) {
            if !self.pci.is_null() && unsafe { clear_sysmem_flush_regs(self.pci) } {
                self.sysmem_flush_programmed = false;
            } else {
                quiesced = false;
            }
        }

        if quiesced {
            self.shared.free_now();
            if let Some(mut dma) = self.dma.take() {
                if let Some(b) = self.booter_load_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.boot_img_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.boot_sig_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.booter_unload_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.sysmem_flush_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.crash_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.notify_op_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.rm_state_monitor_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.oom_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logkrnl_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logrmon_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logroot_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logdbg_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logmnoc_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logrm_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.logintr_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.loginit_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.libos_args_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.rmargs_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.wpr_dma.take() {
                    b.release(&mut dma);
                }
                if dma.close_in_place().is_err() {
                    unsafe {
                        let _ = dma.force_close();
                    }
                }
            }
            drop(self.ucodes_radix3.take());
            drop(self.fw_radix3.take());
            self.dma_retained = false;
            self.hs_unquiesced = false;
            self.wpr2_active = false;
            self.pci_bus_master_disable_pending = false;
            self.sysmem_flush_programmed = false;
            self.booter_unload_params = None;
        } else {
            if !self.pci.is_null() {
                unsafe {
                    gsp_log(self.pci, 93, bm_rc as u32, rd_rc as u32);
                }
            }
            self.dma_retained = true;
        }
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if notify_rmapi_node && self.active {
                unsafe { crate::rmapi_node::on_gsp_gpu_teardown(self.gpu_id) };
            }
            self.clear_subdevices();
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = notify_rmapi_node;
        self.has_static_info = false;
        self.published_usable_base = 0;
        self.published_client_end = 0;
        self.published_vram_total_bytes = 0;
        #[cfg(not(nv_rs_edu_guest))]
        {
            self.published_fb_topology = None;
        }
        self.reset_queue_in_place();
        self.active = false;
        self.booting = false;
        self.worker_owned = false;
        if quiesced {
            self.boot_cancelled = false;
            self.session_gen = 0;
            self.gpu_id = 0;
            self.pci = ptr::null_mut();
        }
    }

    #[cfg(test)]
    fn teardown(&mut self) {
        self.teardown_inner(false);
    }
}

/// Result of [`LiveGspSession::run_active_sec2_teardown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveSec2TeardownOutcome {
    confirmed: bool,
    hs_unquiesced: bool,
    wpr2_active: bool,
    unload_log: Option<(u32, u32)>,
    whi_log: Option<u32>,
}

/// Result of [`LiveGspSession::run_fallback_engine_teardown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FallbackTeardownOutcome {
    confirmed: bool,
    hs_unquiesced: bool,
    wpr2_active: bool,
    whi_log: u32,
    unload_log: Option<(u32, u32)>,
}

/// Capacity of the dedicated GA10x fallback ownership table (matches the 32-GPU registry).
#[cfg(not(nv_rs_edu_guest))]
const MAX_GA10X_OWNERSHIP_RECORDS: usize = 32;

/// Per-GPU GA10x split-RM fallback ownership record stored separately from the 8-entry
/// native `LiveGspSession` pool so native occupancy by other GPUs never blocks GA10x
/// fallback admission.
#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy)]
struct Ga10xOwnershipRecord {
    gpu_id: u32,
    /// `true` while `ga10x::open` holds an exclusive boot/init reservation for `gpu_id`.
    booting: bool,
    /// `true` while the GA10x backend owns `gpu_id` (live `ACTIVE` or `QUARANTINED`
    /// in `ga10x::SLOTS`), cleared only when `ga10x` confirms no slot remains for `gpu_id`.
    owned: bool,
    /// Monotonic reservation generation for ABA-safe `Ga10xFallbackClaim` cleanup.
    claim_gen: u64,
}

#[cfg(not(nv_rs_edu_guest))]
impl Ga10xOwnershipRecord {
    const fn empty() -> Self {
        Self {
            gpu_id: 0,
            booting: false,
            owned: false,
            claim_gen: 0,
        }
    }

    #[inline]
    const fn is_occupied(&self) -> bool {
        self.booting || self.owned
    }
}

/// Per-PCI-lease suspend DMA revocation check.
///
/// In production kernels this reads `nv_rs_pci->suspend_dma_revoked` directly on the PCI
/// lease (whose lifetime ends automatically on PCI removal, with zero fixed-size global
/// table and zero cross-GPU overflow). In host unit tests it queries a per-`pci`-pointer
/// test registry cleared by [`test_clear_sessions`].
#[cfg(not(test))]
#[inline]
pub(crate) fn pci_is_suspend_dma_revoked(pci: *mut c_void) -> bool {
    !pci.is_null() && unsafe { nv_rs_pci_is_suspend_dma_revoked(pci) }
}

#[cfg(test)]
static TEST_REVOKED_PCI: std::sync::Mutex<std::vec::Vec<usize>> =
    std::sync::Mutex::new(std::vec::Vec::new());

#[cfg(test)]
pub(crate) fn pci_is_suspend_dma_revoked(pci: *mut c_void) -> bool {
    if pci.is_null() {
        return false;
    }
    let key = pci as usize;
    TEST_REVOKED_PCI.lock().unwrap().contains(&key)
}

#[cfg(test)]
pub(crate) fn test_revoke_pci_for_suspend(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let key = pci as usize;
    let mut list = TEST_REVOKED_PCI.lock().unwrap();
    if !list.contains(&key) {
        list.push(key);
    }
}

#[cfg(test)]
pub(crate) fn test_clear_pci_suspend_revoked(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let key = pci as usize;
    TEST_REVOKED_PCI.lock().unwrap().retain(|&p| p != key);
}

struct GspSessionPool {
    sessions: [LiveGspSession; MAX_GSP_SESSIONS],
    next_session_gen: u64,
    #[cfg(not(nv_rs_edu_guest))]
    ga10x_claims: [Ga10xOwnershipRecord; MAX_GA10X_OWNERSHIP_RECORDS],
    #[cfg(not(nv_rs_edu_guest))]
    next_claim_gen: u64,
}

impl GspSessionPool {
    const fn new() -> Self {
        Self {
            sessions: [const { LiveGspSession::empty() }; MAX_GSP_SESSIONS],
            next_session_gen: 1,
            #[cfg(not(nv_rs_edu_guest))]
            ga10x_claims: [Ga10xOwnershipRecord::empty(); MAX_GA10X_OWNERSHIP_RECORDS],
            #[cfg(not(nv_rs_edu_guest))]
            next_claim_gen: 1,
        }
    }

    fn alloc_session_gen(&mut self) -> u64 {
        let sgen = self.next_session_gen;
        self.next_session_gen = self.next_session_gen.wrapping_add(1).max(1);
        sgen
    }

    fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveGspSession> {
        self.sessions
            .iter_mut()
            .find(|s| s.active && s.gpu_id == gpu_id)
    }

    /// Exact lookup: unlike `has_active_session`, `0` is a real GPU id and not a wildcard.
    #[cfg(test)]
    fn has_session(&self, gpu_id: u32) -> bool {
        self.sessions.iter().any(|s| s.active && s.gpu_id == gpu_id)
    }

    /// Returns `(has_permanent_native_quarantine, has_retryable_native_retained)` across
    /// native session slots for `gpu_id`.
    ///
    /// A retained native slot with `wpr2_active` still set requires Bus-Master-enabled SEC2
    /// `BooterUnload` to clear WPR2, which PM resume retry (with Bus Master disabled) can
    /// never perform; classify it as permanent rather than retryable so PM never enters
    /// futile retry loops.
    fn native_quarantine_flags(&self, gpu_id: u32) -> (bool, bool) {
        let mut permanent = false;
        let mut retryable_retained = false;
        for s in self.sessions.iter() {
            if s.gpu_id == gpu_id {
                if s.hs_unquiesced || (s.dma_retained && s.wpr2_active) {
                    permanent = true;
                } else if s.dma_retained {
                    retryable_retained = true;
                }
            }
        }
        (permanent, retryable_retained)
    }

    /// Permanently quarantines every occupied native session slot for `gpu_id` when
    /// PM suspend skips engine teardown because the GPU appeared lost.
    ///
    /// Also cancels any in-flight `BootSlotClaim` (`booting == true`) and clears PCI Bus
    /// Master under `GspSessionsGuard` when a `pci` token is recorded so the boot worker
    /// cannot race to re-enable Bus Master or enter `run_ga102_boot_sequence`.
    fn mark_suspend_teardown_skipped_with<F>(
        &mut self,
        gpu_id: u32,
        mut clear_bus_master: F,
    ) -> bool
    where
        F: FnMut(*mut c_void) -> i32,
    {
        let mut marked = false;
        for s in self.sessions.iter_mut() {
            if s.gpu_id == gpu_id && s.is_occupied() {
                s.dma_retained = true;
                s.hs_unquiesced = true;
                if s.booting {
                    s.boot_cancelled = true;
                }
                if !s.pci.is_null() {
                    let bm = clear_bus_master(s.pci);
                    s.pci_bus_master_disable_pending = bm != 0;
                } else {
                    s.pci_bus_master_disable_pending = true;
                }
                marked = true;
            }
        }
        marked
    }

    fn mark_suspend_teardown_skipped(&mut self, gpu_id: u32) -> bool {
        self.mark_suspend_teardown_skipped_with(gpu_id, |pci| unsafe {
            nv_rs_pci_bus_master(pci, false)
        })
    }

    /// Verifies that an in-flight native boot reservation (`slot`, `gpu_id`) has not been
    /// cancelled/quarantined by lost-device suspend while holding `GspSessionsGuard`, and
    /// invokes `enable_bus_master` while still holding `GspSessionsGuard` so suspend's
    /// `mark_suspend_teardown_skipped` + Bus Master clear cannot interleave before it.
    fn verify_and_enable_boot_bus_master<F>(
        &mut self,
        slot: usize,
        gpu_id: u32,
        pci: *mut c_void,
        enable_bus_master: F,
    ) -> Result<(), i32>
    where
        F: FnOnce(*mut c_void) -> i32,
    {
        if pci_is_suspend_dma_revoked(pci) {
            return Err(-5);
        }
        let Some(s) = self.sessions.get_mut(slot) else {
            return Err(-22);
        };
        if s.gpu_id != gpu_id
            || !s.booting
            || s.boot_cancelled
            || s.hs_unquiesced
            || s.dma_retained
        {
            return Err(-5);
        }
        s.pci = pci;
        let bm_rc = enable_bus_master(pci);
        if bm_rc != 0 {
            return Err(bm_rc);
        }
        s.pci_bus_master_disable_pending = true;
        Ok(())
    }

    /// Re-verifies under `GspSessionsGuard` that an in-flight native boot reservation has
    /// not been cancelled/quarantined before installing DMA objects and launching firmware.
    fn is_boot_claim_active(&self, slot: usize, gpu_id: u32, pci: *mut c_void) -> bool {
        !pci_is_suspend_dma_revoked(pci)
            && self.sessions.get(slot).is_some_and(|s| {
                s.gpu_id == gpu_id
                    && s.booting
                    && !s.boot_cancelled
                    && !s.hs_unquiesced
                    && !s.dma_retained
            })
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn ga10x_record_for(&self, gpu_id: u32) -> Option<&Ga10xOwnershipRecord> {
        self.ga10x_claims
            .iter()
            .find(|r| r.is_occupied() && r.gpu_id == gpu_id)
    }

    /// Verifies that `gpu_id` currently holds the exact active, quiesced native session
    /// identified by `expected_gen` suitable for publishing facts and parking in
    /// `AdoptActive` / post-boot park.
    ///
    /// Returns:
    /// - `Ok(())` when the session matches `expected_gen` and is active and quiesced
    ///   (`!booting && !dma_retained && !hs_unquiesced`).
    /// - `Err(-5)` (`-EIO`) when `hs_unquiesced` is latched on `gpu_id`'s matching slot.
    /// - `Err(-16)` (`-EBUSY`) when `expected_gen == 0`, the session is missing, was replaced
    ///   by a newer session generation, or is inactive, booting, or `dma_retained`.
    fn verify_adoptable_active_session(&self, gpu_id: u32, expected_gen: u64) -> Result<(), i32> {
        if expected_gen == 0 {
            return Err(-16);
        }
        let Some(s) = self
            .sessions
            .iter()
            .find(|s| s.is_occupied() && s.gpu_id == gpu_id)
        else {
            return Err(-16);
        };
        if s.session_gen != expected_gen {
            return Err(-16);
        }
        if s.hs_unquiesced {
            return Err(-5);
        }
        if !s.active || s.booting || s.dma_retained {
            return Err(-16);
        }
        Ok(())
    }

    /// Returns `true` when `gpu_id` owns any active, booting, retained/unquiesced native slot
    /// or any GA10x-reserved/owned record in `GSP_SESSIONS`.
    #[cfg(test)]
    fn has_occupied_slot(&self, gpu_id: u32) -> bool {
        let native = self
            .sessions
            .iter()
            .any(|s| s.is_occupied() && s.gpu_id == gpu_id);
        #[cfg(not(nv_rs_edu_guest))]
        let ga10x = self.ga10x_record_for(gpu_id).is_some();
        #[cfg(nv_rs_edu_guest)]
        let ga10x = false;
        native || ga10x
    }

    /// Atomically claims a native boot-in-progress slot for `gpu_id` under `GspSessionsGuard`.
    ///
    /// - Rejects with `-EBUSY` (`-16`) if `gpu_id` already has a GA10x fallback reservation/
    ///   ownership record or an active, booting, or unquiesced native session (never tearing
    ///   down another backend's session or disabling its bus mastering).
    /// - If `gpu_id` has a transiently `dma_retained` slot (with `!hs_unquiesced`), retries
    ///   quiescence (including WPR2 Booter Unload when `booter_unload_params` is present) and
    ///   rejects with `-EBUSY` (`-16`) if DMA remains retained.
    /// - Marks `booting = true` and `gpu_id = gpu_id` before returning so concurrent boots
    ///   and GA10x fallbacks observe the reservation immediately.
    #[inline(never)]
    fn claim_boot_slot(&mut self, pci: *mut c_void, gpu_id: u32) -> Result<usize, i32> {
        if pci_is_suspend_dma_revoked(pci) {
            return Err(-5);
        }
        #[cfg(not(nv_rs_edu_guest))]
        if self.ga10x_record_for(gpu_id).is_some() {
            return Err(-16);
        }
        let mut idx = None;
        for (i, s) in self.sessions.iter_mut().enumerate() {
            if s.is_occupied() && s.gpu_id == gpu_id {
                if s.active || s.booting || s.hs_unquiesced {
                    return Err(-16);
                }
                s.teardown_inner(false);
                if s.dma_retained || s.hs_unquiesced {
                    return Err(-16);
                }
                idx = Some(i);
                break;
            }
        }
        if idx.is_none() {
            for (i, s) in self.sessions.iter().enumerate() {
                if !s.is_occupied() {
                    idx = Some(i);
                    break;
                }
            }
        }
        let i = idx.ok_or(-12)?;
        self.sessions[i].teardown_inner(false);
        if self.sessions[i].dma_retained || self.sessions[i].hs_unquiesced {
            return Err(-16);
        }
        let session_gen = self.alloc_session_gen();
        self.sessions[i].gpu_id = gpu_id;
        self.sessions[i].session_gen = session_gen;
        self.sessions[i].active = false;
        self.sessions[i].booting = true;
        self.sessions[i].boot_cancelled = false;
        self.sessions[i].worker_owned = false;
        Ok(i)
    }

    fn release_boot_claim(&mut self, slot: usize) {
        if let Some(s) = self.sessions.get_mut(slot) {
            s.booting = false;
            if !s.is_occupied() {
                s.boot_cancelled = false;
                s.session_gen = 0;
                s.gpu_id = 0;
                s.pci = ptr::null_mut();
            }
        }
    }

    /// Atomically reserves `gpu_id` for the GA10x split-RM fallback backend (`ga10x::open`)
    /// in the dedicated 32-entry `ga10x_claims` table under `GspSessionsGuard` so native
    /// session occupancy by other GPUs never blocks GA10x fallback admission, while preserving
    /// strict single-GPU cross-backend mutual exclusion.
    ///
    /// - Rejects with `-EBUSY` (`-16`) if a native session for `gpu_id` is active, booting, or
    ///   `hs_unquiesced`, or if another GA10x boot reservation is already in progress.
    /// - If `gpu_id` has a transiently `dma_retained` native slot (`!hs_unquiesced`), retries
    ///   native teardown first and returns `-EBUSY` (`-16`) if DMA remains retained — never
    ///   admitting `ga10x::open` while native DMA is still retained.
    /// - If `gpu_id` is already owned by the GA10x backend (`owned && !booting`), allows
    ///   re-entry (e.g., runtime worker adoption or HBM-baseline retry) while marking
    ///   `booting = true` for the duration of initialization.
    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn claim_ga10x_fallback_slot(&mut self, pci: *mut c_void, gpu_id: u32) -> Result<u64, i32> {
        if pci_is_suspend_dma_revoked(pci) {
            return Err(-5);
        }
        for s in self.sessions.iter_mut() {
            if s.is_occupied() && s.gpu_id == gpu_id {
                if s.active || s.booting || s.hs_unquiesced {
                    return Err(-16);
                }
                // Transiently `dma_retained` native slot (`!hs_unquiesced`): retry quiescence
                // before admitting the GA10x backend.
                s.teardown_inner(false);
                if s.dma_retained || s.hs_unquiesced {
                    return Err(-16);
                }
                break;
            }
        }
        let mut idx = None;
        let mut already_ga10x_owned = false;
        for (i, r) in self.ga10x_claims.iter().enumerate() {
            if r.is_occupied() && r.gpu_id == gpu_id {
                if r.booting {
                    return Err(-16);
                }
                idx = Some(i);
                already_ga10x_owned = r.owned;
                break;
            }
        }
        if idx.is_none() {
            for (i, r) in self.ga10x_claims.iter().enumerate() {
                if !r.is_occupied() {
                    idx = Some(i);
                    break;
                }
            }
        }
        let i = idx.ok_or(-12)?;
        let claim_gen = self.next_claim_gen;
        self.next_claim_gen = self.next_claim_gen.wrapping_add(1).max(1);
        let r = &mut self.ga10x_claims[i];
        r.gpu_id = gpu_id;
        r.booting = true;
        r.owned = already_ga10x_owned;
        r.claim_gen = claim_gen;
        Ok(claim_gen)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn mark_ga10x_active(&mut self, gpu_id: u32, claim_gen: u64) {
        if let Some(r) = self
            .ga10x_claims
            .iter_mut()
            .find(|r| r.is_occupied() && r.gpu_id == gpu_id && r.booting && r.claim_gen == claim_gen)
        {
            r.booting = false;
            r.owned = true;
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn finish_ga10x_fallback_claim(&mut self, gpu_id: u32, claim_gen: u64, still_owned: bool) {
        if let Some(r) = self
            .ga10x_claims
            .iter_mut()
            .find(|r| r.is_occupied() && r.gpu_id == gpu_id && r.claim_gen == claim_gen)
        {
            r.booting = false;
            r.owned = still_owned;
            if !r.is_occupied() {
                *r = Ga10xOwnershipRecord::empty();
            }
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn release_ga10x_ownership(&mut self, gpu_id: u32) {
        if let Some(r) = self
            .ga10x_claims
            .iter_mut()
            .find(|r| r.is_occupied() && r.gpu_id == gpu_id && r.owned && !r.booting)
        {
            *r = Ga10xOwnershipRecord::empty();
        }
    }

    fn classify_gpu_for_boot(
        &self,
        pci: *mut c_void,
        gpu_id: u32,
        level: u32,
        is_runtime_worker: bool,
        ga10x_fallback_eligible: bool,
    ) -> (ExistingSessionAction, Option<u64>) {
        if pci_is_suspend_dma_revoked(pci) {
            return (ExistingSessionAction::Busy, None);
        }
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(rec) = self.ga10x_record_for(gpu_id) {
            if rec.booting {
                return (ExistingSessionAction::Busy, None);
            }
            if rec.owned {
                return if ga10x_fallback_eligible {
                    (ExistingSessionAction::RouteToGa10x, None)
                } else {
                    (ExistingSessionAction::Busy, None)
                };
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = ga10x_fallback_eligible;
        if let Some(existing) = self
            .sessions
            .iter()
            .find(|s| s.is_occupied() && s.gpu_id == gpu_id)
        {
            let action = classify_existing_session(existing, level, is_runtime_worker);
            let adopted_gen = (action == ExistingSessionAction::AdoptActive)
                .then_some(existing.session_gen);
            (action, adopted_gen)
        } else {
            (ExistingSessionAction::ProceedToBoot, None)
        }
    }
}

/// RAII guard for an in-progress GSP boot reservation in `GSP_SESSIONS`.
/// Releases the `booting` claim on early return before the boot sequence takes ownership.
struct BootSlotClaim {
    slot: usize,
    armed: bool,
}

impl BootSlotClaim {
    #[inline(never)]
    fn acquire_for_pci(pci: *mut c_void, gpu_id: u32) -> Result<Self, i32> {
        let _guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let slot = pool.claim_boot_slot(pci, gpu_id)?;
        Ok(Self { slot, armed: true })
    }

    #[cfg(test)]
    fn acquire(gpu_id: u32) -> Result<Self, i32> {
        Self::acquire_for_pci(ptr::null_mut(), gpu_id)
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BootSlotClaim {
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            pool.release_boot_claim(self.slot);
        }
    }
}

/// RAII guard for a per-GPU GA10x fallback reservation in `GSP_SESSIONS.ga10x_claims`.
///
/// Reserves `gpu_id` before `ga10x::open` runs so concurrent native boots cannot claim the GPU
/// across the lock drop, transitions to live `owned` visibility when the runtime worker enters
/// park (or on return from a diagnostic open), and releases the reservation cleanly on failure
/// if `ga10x` holds no active/quarantined slot.
#[cfg(not(nv_rs_edu_guest))]
struct Ga10xFallbackClaim {
    gpu_id: u32,
    claim_gen: u64,
    armed: bool,
}

#[cfg(not(nv_rs_edu_guest))]
impl Ga10xFallbackClaim {
    #[inline(never)]
    fn acquire_for_pci(pci: *mut c_void, gpu_id: u32) -> Result<Self, i32> {
        let _guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let claim_gen = pool.claim_ga10x_fallback_slot(pci, gpu_id)?;
        Ok(Self {
            gpu_id,
            claim_gen,
            armed: true,
        })
    }

    #[cfg(test)]
    fn acquire(gpu_id: u32) -> Result<Self, i32> {
        Self::acquire_for_pci(ptr::null_mut(), gpu_id)
    }

    #[inline(never)]
    fn finish_with(mut self, has_slot: impl FnOnce(u32) -> bool) {
        self.armed = false;
        let _guard = GspSessionsGuard::acquire();
        let still_owned = has_slot(self.gpu_id);
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        pool.finish_ga10x_fallback_claim(self.gpu_id, self.claim_gen, still_owned);
    }

    #[inline(never)]
    fn finish(self) {
        self.finish_with(crate::ga10x::has_slot_for);
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for Ga10xFallbackClaim {
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            let _guard = GspSessionsGuard::acquire();
            let still_owned = crate::ga10x::has_slot_for(self.gpu_id);
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            pool.finish_ga10x_fallback_claim(self.gpu_id, self.claim_gen, still_owned);
        }
    }
}

/// Transitions an in-progress GA10x fallback reservation in `GSP_SESSIONS.ga10x_claims` from
/// `booting` to live `owned` for the dedicated runtime worker once `ga10x::open` is ready to park.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn on_ga10x_boot_complete(gpu_id: u32, claim_gen: u64) {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.mark_ga10x_active(gpu_id, claim_gen);
}

/// Clears live `owned` GA10x ownership in `GSP_SESSIONS.ga10x_claims` after `ga10x::end`
/// confirms no GA10x slot remains for `gpu_id`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn release_ga10x_ownership(gpu_id: u32) {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.release_ga10x_ownership(gpu_id);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn run_ga10x_fallback(pci: *mut c_void, gpu_id: u32, level: u32) -> Result<(), i32> {
    let claim = Ga10xFallbackClaim::acquire_for_pci(pci, gpu_id)?;
    let res = crate::ga10x::open(pci, level, claim.claim_gen);
    claim.finish();
    res
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExistingSessionAction {
    /// No blocking active/booting/quarantined/GA10x session prevents proceeding to boot or
    /// retrying a transiently `dma_retained` slot.
    ProceedToBoot,
    /// GPU is already owned by the GA10x backend (and not currently booting); route to
    /// `run_ga10x_fallback` so runtime-worker adoption / re-entry reaches `ga10x::open`.
    RouteToGa10x,
    /// Active quiesced native session reused by a non-worker `level >= 9` open.
    ReuseActive,
    /// Active quiesced native session adopted by the dedicated runtime worker (`level >= 9`).
    AdoptActive,
    /// Slot is busy, quarantined, or incompatible with `level` (`-EBUSY`).
    Busy,
}

fn classify_existing_session(
    existing: &LiveGspSession,
    level: u32,
    is_runtime_worker: bool,
) -> ExistingSessionAction {
    if existing.booting || existing.hs_unquiesced {
        return ExistingSessionAction::Busy;
    }
    if existing.active {
        if existing.dma_retained {
            return ExistingSessionAction::Busy;
        }
        if level >= 9 {
            return if is_runtime_worker {
                if existing.worker_owned {
                    ExistingSessionAction::Busy
                } else {
                    ExistingSessionAction::AdoptActive
                }
            } else {
                ExistingSessionAction::ReuseActive
            };
        }
        return ExistingSessionAction::Busy;
    }
    // Inactive `dma_retained` (with `!hs_unquiesced`): allow `claim_boot_slot` or
    // `claim_ga10x_fallback_slot` to retry teardown and return `-EBUSY` if DMA remains retained.
    ExistingSessionAction::ProceedToBoot
}

const SHADOW_ACTIVE: u64 = 1 << 32;
const SHADOW_BOOTING: u64 = 1 << 33;
const SHADOW_DMA_RETAINED: u64 = 1 << 34;
const SHADOW_HS_UNQUIESCED: u64 = 1 << 35;
const SHADOW_WPR2_ACTIVE: u64 = 1 << 36;

/// Lock-free atomic shadow of one `LiveGspSession` slot, refreshed under `GspSessionsGuard`
/// right before releasing `gsp_sessions_lock`. Allows RMAPI ioctl hot-paths (`any_active_session`,
/// `has_active_session`, `has_session_for`, `gpu_is_revoked_or_quarantined`) to observe session
/// active/quarantine state without acquiring any mutex.
struct SessionShadowSlot {
    /// Packed `(flags << 32) | gpu_id`.
    state_gpu: core::sync::atomic::AtomicU64,
    /// Raw `session.pci` token mirrored for host unit tests (`TEST_REVOKED_PCI` compares raw
    /// pointer addresses without dereferencing). Production kernels query
    /// `nv_rs_rmapi_gpu_is_suspend_dma_revoked(gpu_id)` safely via refcounted `struct nv_rs_pci`.
    #[cfg(test)]
    pci: core::sync::atomic::AtomicUsize,
}

impl SessionShadowSlot {
    const fn empty() -> Self {
        Self {
            state_gpu: core::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            pci: core::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn store_from(&self, s: &LiveGspSession) {
        let mut word = u64::from(s.gpu_id);
        if s.active {
            word |= SHADOW_ACTIVE;
        }
        if s.booting {
            word |= SHADOW_BOOTING;
        }
        if s.dma_retained {
            word |= SHADOW_DMA_RETAINED;
        }
        if s.hs_unquiesced {
            word |= SHADOW_HS_UNQUIESCED;
        }
        if s.wpr2_active {
            word |= SHADOW_WPR2_ACTIVE;
        }
        #[cfg(test)]
        self.pci
            .store(s.pci as usize, core::sync::atomic::Ordering::Release);
        self.state_gpu
            .store(word, core::sync::atomic::Ordering::Release);
    }
}

static SESSION_SHADOW: [SessionShadowSlot; MAX_GSP_SESSIONS] =
    [const { SessionShadowSlot::empty() }; MAX_GSP_SESSIONS];

fn sync_session_shadow() {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let mut i = 0usize;
    while i < MAX_GSP_SESSIONS {
        SESSION_SHADOW[i].store_from(&pool.sessions[i]);
        i += 1;
    }
}

#[cfg(not(test))]
fn lock_gsp_sessions() {
    unsafe { nv_rs_gsp_sessions_lock() };
}

#[cfg(not(test))]
fn unlock_gsp_sessions() {
    unsafe { nv_rs_gsp_sessions_unlock() };
}

#[cfg(test)]
static TEST_GSP_SESSIONS_LOCK: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn lock_gsp_sessions() {
    while TEST_GSP_SESSIONS_LOCK
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::Acquire,
            core::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        core::hint::spin_loop();
    }
}

#[cfg(test)]
fn unlock_gsp_sessions() {
    TEST_GSP_SESSIONS_LOCK.store(false, core::sync::atomic::Ordering::Release);
}

struct GspSessionsGuard;

impl GspSessionsGuard {
    #[inline(never)]
    fn acquire() -> Self {
        lock_gsp_sessions();
        Self
    }
}

impl Drop for GspSessionsGuard {
    #[inline(never)]
    fn drop(&mut self) {
        sync_session_shadow();
        unlock_gsp_sessions();
    }
}

#[cfg(test)]
static TEST_NODE_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[cfg(any(all(not(test), not(nv_rs_edu_guest)), test))]
struct NodeLockGuard;

#[cfg(any(all(not(test), not(nv_rs_edu_guest)), test))]
impl NodeLockGuard {
    #[inline]
    fn acquire() -> Self {
        #[cfg(not(test))]
        unsafe {
            nv_rs_rmapi_node_lock();
        }
        #[cfg(test)]
        {
            while TEST_NODE_LOCK
                .compare_exchange(
                    false,
                    true,
                    core::sync::atomic::Ordering::Acquire,
                    core::sync::atomic::Ordering::Relaxed,
                )
                .is_err()
            {
                core::hint::spin_loop();
            }
        }
        Self
    }
}

#[cfg(any(all(not(test), not(nv_rs_edu_guest)), test))]
impl Drop for NodeLockGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(not(test))]
        unsafe {
            nv_rs_rmapi_node_unlock();
        }
        #[cfg(test)]
        TEST_NODE_LOCK.store(false, core::sync::atomic::Ordering::Release);
    }
}

static mut GSP_SESSIONS: GspSessionPool = GspSessionPool::new();

/// Returns `true` if `gpu_id` (or any GPU when `gpu_id == 0`) has an active live GSP-RM RPC session.
/// Lock-free: reads atomic `SESSION_SHADOW` without acquiring `rm_api` or `gsp_sessions_lock`.
pub fn has_active_session(gpu_id: u32) -> bool {
    SESSION_SHADOW.iter().any(|slot| {
        let word = slot.state_gpu.load(core::sync::atomic::Ordering::Acquire);
        (word & SHADOW_ACTIVE) != 0 && (gpu_id == 0 || (word as u32) == gpu_id)
    })
}

/// Returns `true` if `gpu_id` (exact match, `0` included) has an active live GSP-RM
/// session. `nv_rs_gpu_first_open` uses it to reuse a session instead of booting GSP a
/// second time for a GPU that already owns one.
/// Lock-free: reads atomic `SESSION_SHADOW` without acquiring `rm_api` or `gsp_sessions_lock`.
pub fn has_session_for(gpu_id: u32) -> bool {
    SESSION_SHADOW.iter().any(|slot| {
        let word = slot.state_gpu.load(core::sync::atomic::Ordering::Acquire);
        (word & SHADOW_ACTIVE) != 0 && (word as u32) == gpu_id
    })
}

/// Returns `true` if any Turing–Blackwell GPU has an active live GSP-RM RPC session.
/// Lock-free: reads atomic `SESSION_SHADOW` without acquiring `rm_api` or `gsp_sessions_lock`.
pub fn any_active_session() -> bool {
    SESSION_SHADOW.iter().any(|slot| {
        (slot.state_gpu.load(core::sync::atomic::Ordering::Acquire) & SHADOW_ACTIVE) != 0
    })
}

/// Returns `true` if any GPU session is retaining DMA mappings after an unquiesced teardown.
#[allow(dead_code)]
pub fn any_dma_retained_session() -> bool {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .any(|s| s.dma_retained)
    }
}

/// Returns `true` if `gpu_id` currently retains DMA mappings after an unquiesced teardown.
#[allow(dead_code)]
pub fn gpu_has_dma_retained(gpu_id: u32) -> bool {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .any(|s| s.dma_retained && s.gpu_id == gpu_id)
    }
}

/// PM resume quarantine classification for a GPU (`nv_rs_gpu_pm_quarantine_state`).
///
/// - `0` (`None`): clean, or GA10x HBM-only baseline restoration quarantine
///   (`dma_leaked == false`, Falcon DMA already quiesced and released) — allow normal PM
///   resume so GA10x boot can retry HBM baseline restoration on the same verified device.
/// - `1` (`RetryableNativeRetained`): one or more native sessions have
///   `dma_retained && !hs_unquiesced && !wpr2_active` (WPR2 already cleared; only
///   Bus-Master-disabled MMIO cleanup such as clearing `sysmem_flush_programmed` remains)
///   and NO permanent DMA quarantine exists — PM resume must restore BAR0 MMIO with PCI Bus
///   Master kept disabled, retry retained cleanup via [`nv_rs_gpu_pm_retry_retained_cleanup`],
///   and enable bus mastering only if cleanup clears quarantine.
/// - `2` (`PermanentDmaQuarantined`): native `hs_unquiesced`, native `dma_retained &&
///   wpr2_active` (clearing WPR2 requires Bus-Master-enabled `BooterUnload`, which PM retry
///   cannot perform), OR GA10x `QUARANTINED` with `dma_leaked == true` — hard refusal
///   (`-EIO`) before D0 / `pci_enable_device_mem` / `pci_set_master`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PmQuarantineState {
    None = 0,
    RetryableNativeRetained = 1,
    PermanentDmaQuarantined = 2,
}

#[inline]
const fn classify_pm_quarantine_state(
    native_permanent: bool,
    native_retryable_retained: bool,
    ga10x_dma_leaked: bool,
) -> PmQuarantineState {
    if native_permanent || ga10x_dma_leaked {
        PmQuarantineState::PermanentDmaQuarantined
    } else if native_retryable_retained {
        PmQuarantineState::RetryableNativeRetained
    } else {
        PmQuarantineState::None
    }
}

pub(crate) fn pm_quarantine_state(gpu_id: u32) -> PmQuarantineState {
    let (native_permanent, native_retryable_retained) = {
        let _guard = GspSessionsGuard::acquire();
        unsafe { (*ptr::addr_of!(GSP_SESSIONS)).native_quarantine_flags(gpu_id) }
    };
    #[cfg(not(nv_rs_edu_guest))]
    let ga10x_dma_leaked = crate::ga10x::has_dma_quarantined_slot_for(gpu_id);
    #[cfg(nv_rs_edu_guest)]
    let ga10x_dma_leaked = false;
    classify_pm_quarantine_state(
        native_permanent,
        native_retryable_retained,
        ga10x_dma_leaked,
    )
}

/// Returns the PM quarantine classification for `gpu_id`:
/// `0` = none (or HBM-only GA10x quarantine with DMA already quiesced),
/// `1` = retryable native `dma_retained && !hs_unquiesced && !wpr2_active`,
/// `2` = permanent DMA quarantine (`hs_unquiesced`, `dma_retained && wpr2_active`,
///       or GA10x `dma_leaked`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_quarantine_state(gpu_id: u32) -> u32 {
    pm_quarantine_state(gpu_id) as u32
}

/// Returns `true` when `gpu_id` has any DMA-affecting quarantined GSP-RM session
/// (`RetryableNativeRetained` or `PermanentDmaQuarantined`), excluding HBM-only GA10x
/// quarantine (`dma_leaked == false`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_has_quarantined_session(gpu_id: u32) -> bool {
    pm_quarantine_state(gpu_id) != PmQuarantineState::None
}

/// Returns `true` when `gpu_id` is currently DMA-quarantined (native or GA10x) or its
/// native session / PCI lease reports suspend DMA revocation.
///
/// Lock-free with respect to `rm_api` and `gsp_sessions_lock`: reads atomic `SESSION_SHADOW`,
/// atomic `ga10x::SLOTS`, and `nv_rs_rmapi_gpu_is_suspend_dma_revoked` (leaf spinlock +
/// `READ_ONCE`), so callers holding `nv_rs_rmapi_lock` (e.g. `CMD_GPU_QUERY_STATE_01B2` via
/// `Engine::gpu_is_lost`) never acquire `rm_api` or invert any lock order.
#[cfg(any(not(nv_rs_edu_guest), test))]
#[inline(never)]
pub(crate) fn gpu_is_revoked_or_quarantined(gpu_id: u32) -> bool {
    let native_quarantined = SESSION_SHADOW.iter().any(|slot| {
        let word = slot.state_gpu.load(core::sync::atomic::Ordering::Acquire);
        (word as u32) == gpu_id
            && (word & (SHADOW_HS_UNQUIESCED | SHADOW_DMA_RETAINED)) != 0
    });
    if native_quarantined {
        return true;
    }
    #[cfg(not(nv_rs_edu_guest))]
    if crate::ga10x::has_dma_quarantined_slot_for(gpu_id) {
        return true;
    }
    #[cfg(test)]
    {
        let session_revoked = SESSION_SHADOW.iter().any(|slot| {
            let word = slot.state_gpu.load(core::sync::atomic::Ordering::Acquire);
            let occupied = (word
                & (SHADOW_ACTIVE | SHADOW_BOOTING | SHADOW_DMA_RETAINED | SHADOW_HS_UNQUIESCED))
                != 0;
            if !occupied || (word as u32) != gpu_id {
                return false;
            }
            let pci = slot.pci.load(core::sync::atomic::Ordering::Acquire) as *mut c_void;
            !pci.is_null() && pci_is_suspend_dma_revoked(pci)
        });
        if session_revoked {
            return true;
        }
    }
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    {
        unsafe extern "C" {
            fn nv_rs_rmapi_gpu_is_suspend_dma_revoked(gpu_id: u32) -> bool;
        }
        unsafe { nv_rs_rmapi_gpu_is_suspend_dma_revoked(gpu_id) }
    }
    #[cfg(any(nv_rs_edu_guest, test))]
    {
        false
    }
}

/// Handles an authorized `CMD_GPU_QUERY_STATE_01B2` (`0x2080_01b2`) control for a revoked or
/// quarantined GPU (including inactive forwarded subdevices after park failure) without
/// taking `rm_api` or `gsp_sessions_lock`.
///
/// Validates the target object class BEFORE returning `NV_ERR_GPU_IS_LOST` (`0xf`):
/// - Non-Subdevice targets (e.g., an owned `0x0080` Device handle) are rejected with
///   `NV_ERR_NOT_SUPPORTED` (`0x56`) rather than reporting `GPU_IS_LOST`.
/// - Valid 4-byte Subdevice targets report `NV_ERR_GPU_IS_LOST` (`0xf`).
/// - Healthy/unrevoked GPUs return `None` so active sessions keep normal forwarding.
#[cfg(any(not(nv_rs_edu_guest), test))]
#[inline(never)]
pub(crate) fn handle_revoked_or_quarantined_01b2(
    gpu_id: u32,
    target_kind: nv_rs_core::rmapi::gpu::Kind,
    top: &mut [u8],
    params: &[u8],
) -> Option<NvStatus> {
    if top.len() < 0x20
        || rd_u32_le(top, 8) != nv_rs_core::rmapi::gpu::CMD_GPU_QUERY_STATE_01B2
        || !gpu_is_revoked_or_quarantined(gpu_id)
    {
        return None;
    }
    let st = if target_kind != nv_rs_core::rmapi::gpu::Kind::Subdevice {
        NvStatus::NOT_SUPPORTED
    } else if (rd_u32_le(top, 12) & 1) != 0 {
        NvStatus(0x59) // NV_ERR_LIB_RM_VERSION_MISMATCH
    } else if params.len() != 4 {
        NvStatus::INVALID_ARGUMENT
    } else {
        NvStatus(0xf) // NV_ERR_GPU_IS_LOST
    };
    wr_u32_le(top, 28, st.0);
    Some(st)
}

/// Permanently DMA-quarantines any occupied native or GA10x GSP-RM session for `gpu_id`
/// when PM suspend skips engine teardown because the GPU appeared lost.
///
/// Ensures subsequent PM/runtime-PM/AER resume cannot re-enable PCI Bus Master or reuse
/// an unvalidated firmware session, and causes any retiring runtime worker to skip
/// Falcon/GSP MMIO while retaining DMA fail-closed.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id: u32) {
    {
        let _guard = GspSessionsGuard::acquire();
        unsafe {
            (*ptr::addr_of_mut!(GSP_SESSIONS)).mark_suspend_teardown_skipped(gpu_id);
        }
    }
    #[cfg(not(nv_rs_edu_guest))]
    crate::ga10x::mark_suspend_teardown_skipped(gpu_id);
}

#[inline(never)]
fn retry_retained_native_cleanup_locked(gpu_id: u32) -> Result<(), i32> {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let mut still_quarantined = false;
    for session in pool.sessions.iter_mut() {
        if session.gpu_id != gpu_id {
            continue;
        }
        if session.hs_unquiesced || (session.dma_retained && session.wpr2_active) {
            still_quarantined = true;
            continue;
        }
        if session.dma_retained && !session.active && !session.booting {
            session.teardown_inner_with_bus_master_policy(false, false);
            if session.dma_retained || session.hs_unquiesced {
                still_quarantined = true;
            }
        }
    }
    if still_quarantined { Err(-5) } else { Ok(()) }
}

/// Retries safe teardown for transiently retained native GSP sessions
/// (`dma_retained && !hs_unquiesced`) during PM / runtime-PM resume while PCI Bus Master
/// remains disabled (`allow_bus_master_for_fallback = false`).
///
/// Lock order: `NodeLockGuard` -> `GspSessionsGuard` (matching `teardown_gsp_rm_checked`).
/// Returns `0` only if retained native cleanup cleared all retained slots and no permanent
/// DMA quarantine exists; otherwise returns `-5` (`-EIO`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_retry_retained_cleanup(gpu_id: u32) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    let _node_guard = NodeLockGuard::acquire();
    if pm_quarantine_state(gpu_id) == PmQuarantineState::PermanentDmaQuarantined {
        return -5;
    }
    let res = retry_retained_native_cleanup_locked(gpu_id);
    if res.is_ok() && pm_quarantine_state(gpu_id) == PmQuarantineState::None {
        0
    } else {
        -5
    }
}

/// Returns the active GSP-RM ABI version for `gpu_id`, if a live session exists.
#[allow(dead_code)]
pub fn session_abi_for(gpu_id: u32) -> Option<GspAbiVersion> {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id)
            .map(|s| s.abi)
    }
}

/// Returns the GSP-RM static-config GPU UUID for `gpu_id`, if available.
#[allow(dead_code)]
pub fn static_info_uuid(gpu_id: u32) -> Option<[u8; 16]> {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id && s.has_static_info)
            .map(|s| s.static_info.gpu_uuid)
    }
}

/// Returns the GSP-RM static-config marketing name for `gpu_id`, if available.
#[allow(dead_code)]
pub fn static_info_name(gpu_id: u32) -> Option<[u8; 64]> {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id && s.has_static_info)
            .map(|s| s.static_info.gpu_name)
    }
}

/// Returns the GSP-RM static-config short name for `gpu_id`, if available.
#[allow(dead_code)]
pub fn static_info_short_name(gpu_id: u32) -> Option<[u8; 64]> {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id && s.has_static_info)
            .map(|s| s.static_info.gpu_short_name)
    }
}

/// Returns the GSP-RM static-config chip subrevision for `gpu_id`, if available.
#[allow(dead_code)]
pub fn static_info_subrevision(gpu_id: u32) -> Option<u8> {
    let _guard = GspSessionsGuard::acquire();
    unsafe {
        (*ptr::addr_of!(GSP_SESSIONS))
            .sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id && s.has_static_info)
            .map(|s| s.static_info.chip_sub_rev)
    }
}

/// Sends `GSP_RM_CONTROL` (`0x4c`) using params already populated in
/// `ws.tx_payload[RM_CONTROL_HEADER_BYTES..RM_CONTROL_HEADER_BYTES + params_len]`.
#[allow(dead_code)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn send_gsp_rm_control_in_ws(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params_len: usize,
) -> Result<(NvStatus, usize), NvStatus> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err(NvStatus(0x40));
    }
    let total = RM_CONTROL_HEADER_BYTES.saturating_add(params_len);
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_CONTROL_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, object);
    wr_u32_le(&mut ws.tx_payload, 0x08, cmd);
    wr_u32_le(&mut ws.tx_payload, 0x0c, 0);
    wr_u32_le(&mut ws.tx_payload, 0x10, params_len as u32);
    wr_u32_le(&mut ws.tx_payload, 0x14, 0);
    let rpc_res = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::GSP_RM_CONTROL,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        total,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    let mut ctrl_st = rpc_st;
    if rx_len >= RM_CONTROL_HEADER_BYTES {
        let hdr_st = NvStatus(rd_u32_le(&ws.rx_payload, 0x0c));
        if ctrl_st == NvStatus::OK {
            ctrl_st = hdr_st;
        }
    }
    Ok((ctrl_st, rx_len))
}

/// Decodes an `RM_CONTROL` reply payload, promoting the embedded `RmControlHeader::status`
/// when the enclosing RPC status is `NvStatus::OK` and copying output parameters back into
/// `params`. Leaves non-OK RPC results unchanged.
#[inline]
fn decode_rm_control_reply(rpc_st: NvStatus, rx: &[u8], params: &mut [u8]) -> (NvStatus, usize) {
    let mut st = rpc_st;
    let mut copied = 0usize;
    if rx.len() >= RM_CONTROL_HEADER_BYTES {
        if let Ok((out_hdr, out_params)) = RmControlHeader::decode(rx) {
            if st == NvStatus::OK {
                st = NvStatus(out_hdr.status);
            }
            copied = out_params.len().min(params.len());
            copy_bytes_novec(&mut params[..copied], &out_params[..copied]);
        }
    }
    (st, copied)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sysmem_rm_control_staged(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Result<NvStatus, (NvStatus, bool)> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err((NvStatus(0x40), false));
    }
    let total = RM_CONTROL_HEADER_BYTES
        .checked_add(params.len())
        .ok_or((NvStatus::INVALID_ARGUMENT, false))?;
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return Err((NvStatus::INVALID_ARGUMENT, false));
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_CONTROL_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, object);
    wr_u32_le(&mut ws.tx_payload, 0x08, cmd);
    wr_u32_le(&mut ws.tx_payload, 0x0c, 0);
    wr_u32_le(&mut ws.tx_payload, 0x10, params.len() as u32);
    copy_bytes_novec(&mut ws.tx_payload[RM_CONTROL_HEADER_BYTES..total], params);
    let rpc_res = sysmem_rpc_call_tracked(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::GSP_RM_CONTROL,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        total,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    let (st, _) = decode_rm_control_reply(rpc_st, &ws.rx_payload[..rx_len], params);
    Ok(st)
}

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sysmem_rm_control_with_copyback(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
) -> Result<(NvStatus, usize), NvStatus> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err(NvStatus(0x40));
    }
    let total = RM_CONTROL_HEADER_BYTES
        .checked_add(params.len())
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_CONTROL_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, object);
    wr_u32_le(&mut ws.tx_payload, 0x08, cmd);
    wr_u32_le(&mut ws.tx_payload, 0x0c, 0);
    wr_u32_le(&mut ws.tx_payload, 0x10, params.len() as u32);
    copy_bytes_novec(&mut ws.tx_payload[RM_CONTROL_HEADER_BYTES..total], params);
    let rpc_res = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::GSP_RM_CONTROL,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        total,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    let (st, copied_back) = if rpc_st == NvStatus::OK {
        decode_rm_control_reply(rpc_st, &ws.rx_payload[..rx_len], params)
    } else {
        (rpc_st, 0)
    };
    Ok((st, copied_back))
}

/// Result status of decoding a `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`) reply.
///
/// Distinguishes a firmware-reported status (outer nonzero `rpc_st` or embedded
/// `RmAllocHeader::status`) from a malformed/truncated copyback after an outer-OK RPC,
/// where the firmware object may already exist — both can carry `NvStatus(0x40)`
/// (`NV_ERR_INVALID_STATE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RmAllocReplyStatus {
    /// Confirmed status reported by firmware (no compensating `FREE` needed when non-OK).
    FirmwareStatus(NvStatus),
    /// Outer RPC returned `NvStatus::OK`, but the reply header was truncated or declared
    /// more parameter bytes than present while carrying embedded `OK` status.
    MalformedCopyback(NvStatus),
}

impl RmAllocReplyStatus {
    #[inline]
    const fn status(self) -> NvStatus {
        match self {
            Self::FirmwareStatus(st) | Self::MalformedCopyback(st) => st,
        }
    }
}

/// Decodes an R580 `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`) reply payload:
/// - Preserves any nonzero outer `rpc_st` as [`RmAllocReplyStatus::FirmwareStatus`].
/// - When `rpc_st == NvStatus::OK`, promotes the embedded `RmAllocHeader::status` at
///   offset `0x10` as [`RmAllocReplyStatus::FirmwareStatus`], or fails closed with
///   [`RmAllocReplyStatus::MalformedCopyback`]`(NvStatus(0x40))` if the reply is too short
///   to contain the 32-byte header or declares more parameter bytes than present with
///   embedded `OK` status.
/// - Copies output parameters back into `params` when a complete header+body is present.
#[inline]
fn decode_rm_alloc_reply(
    rpc_st: NvStatus,
    rx: &[u8],
    params: &mut [u8],
) -> (RmAllocReplyStatus, usize) {
    if rx.len() >= RM_ALLOC_HEADER_BYTES {
        match RmAllocHeader::decode(rx) {
            Ok((out_hdr, out_params)) => {
                let st = if rpc_st != NvStatus::OK {
                    rpc_st
                } else {
                    NvStatus(out_hdr.status)
                };
                let copied = out_params.len().min(params.len());
                copy_bytes_novec(&mut params[..copied], &out_params[..copied]);
                (RmAllocReplyStatus::FirmwareStatus(st), copied)
            }
            Err(_) => {
                if rpc_st != NvStatus::OK {
                    (RmAllocReplyStatus::FirmwareStatus(rpc_st), 0)
                } else {
                    let embedded = NvStatus(rd_u32_le(rx, 0x10));
                    let status = if embedded != NvStatus::OK {
                        RmAllocReplyStatus::FirmwareStatus(embedded)
                    } else {
                        RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40))
                    };
                    (status, 0)
                }
            }
        }
    } else if rpc_st != NvStatus::OK {
        (RmAllocReplyStatus::FirmwareStatus(rpc_st), 0)
    } else {
        (RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)
    }
}

/// Decodes an R580 `FREE` (`rpc_free_v03_00`, 16 bytes) reply payload:
/// - Preserves any nonzero outer `rpc_st`.
/// - When `rpc_st == NvStatus::OK`, requires a complete `FREE_PAYLOAD_BYTES` (`0x10`) reply
///   and promotes the embedded `status` at offset `0x0c`, failing closed with `NvStatus(0x40)`
///   (`NV_ERR_INVALID_STATE`) on a truncated reply.
#[inline]
fn decode_rm_free_reply(rpc_st: NvStatus, rx: &[u8]) -> NvStatus {
    if rpc_st != NvStatus::OK {
        return rpc_st;
    }
    if rx.len() < FREE_PAYLOAD_BYTES {
        return NvStatus(0x40);
    }
    NvStatus(rd_u32_le(rx, 0x0c))
}

/// Decodes an R580 `DUP_OBJECT` (`rpc_dup_object_v03_00`, 28 bytes) reply payload:
/// - Preserves any nonzero outer `rpc_st`.
/// - When `rpc_st == NvStatus::OK`, requires a complete `DUP_OBJECT_PAYLOAD_BYTES` (`0x1c`)
///   reply and promotes the embedded `status` at offset `0x18`, failing closed with
///   `NvStatus(0x40)` (`NV_ERR_INVALID_STATE`) on a truncated reply.
#[inline]
fn decode_rm_dup_object_reply(rpc_st: NvStatus, rx: &[u8]) -> NvStatus {
    if rpc_st != NvStatus::OK {
        return rpc_st;
    }
    if rx.len() < DUP_OBJECT_PAYLOAD_BYTES {
        return NvStatus(0x40);
    }
    NvStatus(rd_u32_le(rx, 0x18))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sysmem_rm_alloc_with_copyback(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<(RmAllocReplyStatus, usize), (NvStatus, bool)> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err((NvStatus(0x40), false));
    }
    let total = RM_ALLOC_HEADER_BYTES
        .checked_add(params.len())
        .ok_or((NvStatus::INVALID_ARGUMENT, false))?;
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return Err((NvStatus::INVALID_ARGUMENT, false));
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_ALLOC_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, parent);
    wr_u32_le(&mut ws.tx_payload, 0x08, object);
    wr_u32_le(&mut ws.tx_payload, 0x0c, class);
    wr_u32_le(&mut ws.tx_payload, 0x10, 0);
    wr_u32_le(&mut ws.tx_payload, 0x14, params.len() as u32);
    copy_bytes_novec(&mut ws.tx_payload[RM_ALLOC_HEADER_BYTES..total], params);
    let rpc_res = sysmem_rpc_call_tracked(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::GSP_RM_ALLOC,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        total,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    Ok(decode_rm_alloc_reply(
        rpc_st,
        &ws.rx_payload[..rx_len],
        params,
    ))
}

#[inline(never)]
fn sysmem_rm_free_staged(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
) -> Result<NvStatus, (NvStatus, bool)> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err((NvStatus(0x40), false));
    }
    let payload = FreePayload {
        client,
        parent: 0,
        object,
        status: 0,
    };
    let n = payload
        .encode(&mut ws.tx_payload)
        .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
    let rpc_res = sysmem_rpc_call_tracked(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::FREE,
        &ws.tx_payload[..n],
        &mut ws.rx_payload,
        FREE_PAYLOAD_BYTES,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    Ok(decode_rm_free_reply(rpc_st, &ws.rx_payload[..rx_len]))
}

#[inline(never)]
fn sysmem_alloc_root(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    process_id: u32,
    name: &[u8],
) -> Result<NvStatus, NvStatus> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err(NvStatus(0x40));
    }
    if ws.tx_payload.len() < ALLOC_ROOT_PAYLOAD_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(&mut ws.tx_payload[..ALLOC_ROOT_PAYLOAD_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, process_id);
    let copy_len = name.len().min(99);
    copy_bytes_novec(&mut ws.tx_payload[0x08..0x08 + copy_len], &name[..copy_len]);
    let rpc_res = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::ALLOC_ROOT,
        &ws.tx_payload[..ALLOC_ROOT_PAYLOAD_BYTES],
        &mut ws.rx_payload,
        ALLOC_ROOT_PAYLOAD_BYTES,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (st, _) = rpc_res?;
    Ok(st)
}

#[inline(never)]
fn sysmem_rm_dup_object(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    payload: DupObjectPayload,
) -> Result<NvStatus, NvStatus> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err(NvStatus(0x40));
    }
    let n = payload
        .encode(&mut ws.tx_payload)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let rpc_res = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::DUP_OBJECT,
        &ws.tx_payload[..n],
        &mut ws.rx_payload,
        DUP_OBJECT_PAYLOAD_BYTES,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (rpc_st, rx_len) = rpc_res?;
    Ok(decode_rm_dup_object_reply(rpc_st, &ws.rx_payload[..rx_len]))
}

#[inline(never)]
fn sysmem_map_memory_dma(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    payload: &mut MapMemoryDmaPayload,
) -> Result<NvStatus, NvStatus> {
    if session.hs_unquiesced || host.unquiesced {
        session.latch_unquiesced();
        return Err(NvStatus(0x40));
    }
    let n = payload
        .encode(&mut ws.tx_payload)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let rpc_res = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::MAP_MEMORY_DMA,
        &ws.tx_payload[..n],
        &mut ws.rx_payload,
        MAP_MEMORY_DMA_PAYLOAD_BYTES,
        GSP_RPC_POLL_ITERS,
    );
    if host.unquiesced {
        session.latch_unquiesced();
    }
    let (st, rx_len) = rpc_res?;
    if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
        if let Ok(decoded) = MapMemoryDmaPayload::decode(&ws.rx_payload[..rx_len]) {
            payload.dma_offset = decoded.dma_offset;
        }
    }
    Ok(st)
}

/// R620 `MMU_VIDMEM_ACCESS_BIT_BUFFER` class ID for Ampere/Ada (`0xc763`) and
/// Hopper/Blackwell/Rubin (`0xc863`). Returns `None` on pre-Ampere architectures.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline]
const fn access_bits_buf_class(family: ArchFamily) -> Option<u32> {
    match family {
        ArchFamily::Ampere | ArchFamily::Ada => Some(0xc763),
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => Some(0xc863),
        _ => None,
    }
}

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NV_ERR_INVALID_STATE: NvStatus = NvStatus(0x40);
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const CMD_NVC763_ACCESS_BIT_DUMP: u32 = 0xc763_0103;
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NVC763_ACCESS_BIT_DUMP_BYTES: usize = 536;
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
const NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES: usize = 528;

#[cfg(all(not(test), not(nv_rs_edu_guest)))]
static mut ACCESS_BITS_DUMP_SCRATCH: [u8; NVC763_ACCESS_BIT_DUMP_BYTES] =
    [0u8; NVC763_ACCESS_BIT_DUMP_BYTES];

/// Disposition of the tentative `access_bits_owners` slot after settling a `GSP_RM_ALLOC`.
#[cfg(any(all(not(test), not(nv_rs_edu_guest)), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessBitsOwnerAction {
    /// Allocation succeeded; keep the slot live for UVM free/dump.
    KeepLive,
    /// Object is confirmed not live on firmware (firmware rejection, pre-publication error,
    /// or compensating `FREE` confirmed `NvStatus::OK`); clear the slot immediately.
    Clear,
    /// Firmware may have created the object and compensating `FREE` was skipped or did not
    /// confirm `NvStatus::OK`; retain the slot marked `pending_cleanup = true` for retry drain.
    RetainPendingCleanup,
}

/// Settles the outcome of a `GSP_RM_ALLOC` for `access_bits_buf_alloc`, returning
/// `(result, owner_action)`:
/// - Confirmed firmware rejections (`FirmwareStatus(st)` with `st != OK`, including `0x40`)
///   and pre-publication transport errors (`Err((st, false))`) skip `free_fn` and clear the
///   owner entry (`AccessBitsOwnerAction::Clear`).
/// - Unconfirmed/post-publication outcomes (`MalformedCopyback`, incomplete copyback after
///   `OK`, or `Err((st, true))` — both `0x65` timeout and non-timeout receive errors) run
///   compensating `free_fn` when `!hs_unquiesced`, clear the owner entry ONLY if `free_fn`
///   confirms `Ok(NvStatus::OK)` (marking it `RetainPendingCleanup` otherwise), and always
///   return the original error status.
#[cfg(any(all(not(test), not(nv_rs_edu_guest)), test))]
fn settle_access_bits_buf_alloc(
    alloc_res: Result<(RmAllocReplyStatus, usize), (NvStatus, bool)>,
    expected_params_len: usize,
    hs_unquiesced: bool,
    free_fn: impl FnOnce() -> Result<NvStatus, (NvStatus, bool)>,
) -> (Result<(), NvStatus>, AccessBitsOwnerAction) {
    let attempt_compensating_free = || {
        if !hs_unquiesced && matches!(free_fn(), Ok(NvStatus::OK)) {
            AccessBitsOwnerAction::Clear
        } else {
            AccessBitsOwnerAction::RetainPendingCleanup
        }
    };
    match alloc_res {
        Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), copied_back)) => {
            if copied_back < expected_params_len {
                let action = attempt_compensating_free();
                (Err(NvStatus(0x40)), action)
            } else {
                (Ok(()), AccessBitsOwnerAction::KeepLive)
            }
        }
        Ok((RmAllocReplyStatus::FirmwareStatus(st), _)) => {
            (Err(st), AccessBitsOwnerAction::Clear)
        }
        Ok((RmAllocReplyStatus::MalformedCopyback(st), _)) => {
            let action = attempt_compensating_free();
            (Err(st), action)
        }
        Err((st, published)) => {
            let action = if published {
                attempt_compensating_free()
            } else {
                AccessBitsOwnerAction::Clear
            };
            (Err(st), action)
        }
    }
}

/// Single lock-bounded batch for [`access_bits_buf_alloc`]. Acquires `NodeLockGuard` and
/// `GspSessionsGuard` for at most [`LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS`] pending
/// `FREE` RPCs plus the target `GSP_RM_ALLOC`, copying back output parameters before releasing
/// the guards.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
fn access_bits_buf_alloc_batch(
    gpu_id: u32,
    handle: u32,
    scan_limit: usize,
    dirty_out: Option<&mut bool>,
    granularity_out: Option<&mut u32>,
    mask_out: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> AccessBitsAllocStep {
    let _node_guard = NodeLockGuard::acquire();
    let _sessions_guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return AccessBitsAllocStep::Done(Err(NvStatus::NOT_SUPPORTED));
    };
    let Some(class_id) = access_bits_buf_class(session.family) else {
        return AccessBitsAllocStep::Done(Err(NvStatus::NOT_SUPPORTED));
    };
    if session.hs_unquiesced || session.pci.is_null() || session.workspace.is_null() {
        return AccessBitsAllocStep::Done(Err(NV_ERR_INVALID_STATE));
    }
    let Some(&(client, subdev)) = session.subdevices.iter().find(|&&(c, h)| c != 0 && h != 0)
    else {
        return AccessBitsAllocStep::Done(Err(NvStatus::NOT_SUPPORTED));
    };
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let alloc_params = unsafe {
        &mut (&mut *ptr::addr_of_mut!(ACCESS_BITS_DUMP_SCRATCH))[..NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES]
    };
    zero_bytes_novec(alloc_params);
    let step = {
        let mut ctx = (&mut host, ws, &mut *alloc_params);
        session.alloc_access_bits_owner_step(
            client,
            handle,
            NV_VIDMEM_ACCESS_BIT_ALLOC_BYTES,
            scan_limit,
            &mut ctx,
            |sess, (host, ws, params)| {
                let res = sysmem_rm_alloc_with_copyback(
                    sess, host, ws, client, subdev, handle, class_id, params,
                );
                if host.unquiesced {
                    sess.latch_unquiesced();
                }
                res
            },
            |sess, (host, ws, _), free_client, free_handle| {
                let free_res = sysmem_rm_free_staged(sess, host, ws, free_client, free_handle);
                if host.unquiesced {
                    sess.latch_unquiesced();
                }
                free_res
            },
        )
    };
    if matches!(step, AccessBitsAllocStep::Done(Ok(()))) {
        if let Some(d) = dirty_out {
            *d = alloc_params[0] != 0;
        }
        if let Some(g) = granularity_out {
            *g = rd_u32_le(alloc_params, 4);
        }
        if let Some(mask) = mask_out {
            for i in 0..nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS {
                let off = 8 + i * 8;
                let lo = rd_u32_le(alloc_params, off);
                let hi = rd_u32_le(alloc_params, off + 4);
                mask[i] = core::hint::black_box(u64::from(lo) | (u64::from(hi) << 32));
            }
        }
    }
    step
}

/// Allocates a real GSP-RM `0xc763`/`0xc863` `MMU_VIDMEM_ACCESS_BIT_BUFFER` object under
/// the live GSP session for `gpu_id`. Caller must NOT hold `nv_rs_uvm_lock`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_alloc(
    gpu_id: u32,
    handle: u32,
    mut dirty_out: Option<&mut bool>,
    mut granularity_out: Option<&mut u32>,
    mut mask_out: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<(), NvStatus> {
    run_access_bits_alloc_batches(|scan_limit| {
        access_bits_buf_alloc_batch(
            gpu_id,
            handle,
            scan_limit,
            dirty_out.as_deref_mut(),
            granularity_out.as_deref_mut(),
            mask_out.as_deref_mut(),
        )
    })
}

#[cfg(any(test, nv_rs_edu_guest))]
pub(crate) fn access_bits_buf_alloc(
    _gpu_id: u32,
    _handle: u32,
    _dirty_out: Option<&mut bool>,
    _granularity_out: Option<&mut u32>,
    _mask_out: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<(), NvStatus> {
    Err(NvStatus::NOT_SUPPORTED)
}

/// Frees a GSP-RM `0xc763`/`0xc863` object previously allocated by [`access_bits_buf_alloc`].
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_free(gpu_id: u32, handle: u32) -> NvStatus {
    let _node_guard = NodeLockGuard::acquire();
    let _sessions_guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return NvStatus::OK;
    };
    if session.hs_unquiesced {
        return NV_ERR_INVALID_STATE;
    }
    if session.pci.is_null() || session.workspace.is_null() {
        return NvStatus::OK;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let mut ctx = (&mut host, &mut *ws);
    session.free_access_bits_owner(
        handle,
        &mut ctx,
        |sess, (host, ws), free_client, free_handle| {
            let free_res = sysmem_rm_free_staged(sess, host, ws, free_client, free_handle);
            if host.unquiesced {
                sess.latch_unquiesced();
            }
            free_res
        },
    )
}

#[cfg(any(test, nv_rs_edu_guest))]
pub(crate) fn access_bits_buf_free(_gpu_id: u32, _handle: u32) -> NvStatus {
    NvStatus::OK
}

/// Executes `NVC763_CTRL_CMD_VIDMEM_ACCESS_BIT_DUMP` (`0xc7630103`) against the live GSP-RM
/// `0xc763`/`0xc863` object for `gpu_id`.
#[cfg(all(not(test), not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) fn access_bits_buf_dump(
    gpu_id: u32,
    handle: u32,
    mode: u32,
    mut out_bits: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u32, NvStatus> {
    let _node_guard = NodeLockGuard::acquire();
    let _sessions_guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return Err(NvStatus::NOT_SUPPORTED);
    };
    if access_bits_buf_class(session.family).is_none() {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    if session.hs_unquiesced || session.pci.is_null() || session.workspace.is_null() {
        return Err(NV_ERR_INVALID_STATE);
    }
    let Some(owner) = session
        .access_bits_owners
        .iter()
        .find(|o| o.is_live() && o.handle == handle)
    else {
        return Err(NvStatus(0x3a)); // NV_ERR_INVALID_OBJECT_HANDLE
    };
    let client = owner.client;
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let params = unsafe { &mut *ptr::addr_of_mut!(ACCESS_BITS_DUMP_SCRATCH) };
    zero_bytes_novec(params);
    wr_u32_le(params, 0x04, mode);
    let res = sysmem_rm_control_with_copyback(
        session,
        &mut host,
        ws,
        client,
        handle,
        CMD_NVC763_ACCESS_BIT_DUMP,
        params,
    );
    if host.unquiesced {
        session.hs_unquiesced = true;
        session.dma_retained = true;
    }
    let (st, copied_back) = res?;
    if st != NvStatus::OK {
        return Err(st);
    }
    if copied_back < NVC763_ACCESS_BIT_DUMP_BYTES {
        return Err(NV_ERR_INVALID_STATE);
    }
    let mut total_set_bits: u32 = 0;
    for i in 0..nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS {
        let off = 8 + i * 8;
        let lo = rd_u32_le(params, off);
        let hi = rd_u32_le(params, off + 4);
        let word = u64::from(lo) | (u64::from(hi) << 32);
        if let Some(ref mut out) = out_bits {
            out[i] = core::hint::black_box(word);
        }
        total_set_bits = total_set_bits.saturating_add(word.count_ones());
    }
    Ok(total_set_bits)
}

#[cfg(any(test, nv_rs_edu_guest))]
pub(crate) fn access_bits_buf_dump(
    _gpu_id: u32,
    _handle: u32,
    _mode: u32,
    _out_bits: Option<&mut [u64; nv_rs_core::uvm::interface_dispatch::UVM_ACCESS_BITS_WORDS]>,
) -> Result<u32, NvStatus> {
    Err(NvStatus::NOT_SUPPORTED)
}

/// Returns the first `0x2080` subdevice handle tracked on an active legacy GSP session for
/// `(client, gpu_id)`, if any.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn subdevice_of_for_gpu(client: u32, gpu_id: u32) -> Option<u32> {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions
        .iter()
        .find(|s| s.active && s.gpu_id == gpu_id)
        .and_then(|s| s.subdevice_of(client))
}

/// Returns `true` when `handle` is still a live `0x2080` subdevice tracked on an active legacy
/// GSP session for `(client, gpu_id)`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn is_live_subdevice(client: u32, gpu_id: u32, handle: u32) -> bool {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions
        .iter()
        .any(|s| s.active && s.gpu_id == gpu_id && s.has_subdevice(client, handle))
}

/// Removes all legacy subdevice and object tracking entries owned by `client` across active
/// GSP sessions when the owning RMAPI file closes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn remove_client_tracking(client: u32) {
    if client == 0 {
        return;
    }
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if !session.active {
            continue;
        }
        session.remove_client_subdevices(client);
        if !session.workspace.is_null() {
            let ws = unsafe { &mut *session.workspace };
            ws.legacy_objects.remove_client(client);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_legacy_gsp_channel_class(class: u32) -> bool {
    matches!(
        class,
        0xb06f | 0xc06f | 0xc36f | 0xc46f | 0xc56f | 0xc76f | 0xc86f | 0xc96f | 0xca6f | 0xcb6f
    )
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_legacy_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0x902d
            | 0xa140
            | 0xc3c0
            | 0xc4c0
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc397
            | 0xc497
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

#[inline(never)]
fn teardown_gsp_rm_checked_inner(gpu_id: u32, skip_worker_owned: bool) -> Result<(), i32> {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let mut quarantined = false;
    for session in pool.sessions.iter_mut() {
        if (session.active || session.dma_retained || session.hs_unquiesced)
            && session.gpu_id == gpu_id
        {
            if skip_worker_owned && session.worker_owned {
                continue;
            }
            session.teardown_inner(true);
            if session.dma_retained || session.hs_unquiesced {
                quarantined = true;
            }
        }
    }
    if quarantined { Err(-5) } else { Ok(()) }
}

/// Sends `GSP_SUSPEND` / `UNLOADING_GUEST_DRIVER` and tears down the live (or DMA-retained)
/// GSP-RM session for `gpu_id`. Caller holds `nv_rs_rmapi_node_lock`.
///
/// Unconditional teardown used by the runtime worker's stop path, forced device removal,
/// and PM suspend cleanup (after `nv_rs_gpu_owner_runtime_stop`).
///
/// Returns `Ok(())` when every matching session for `gpu_id` shut down cleanly and released
/// its slot, or `Err(-5)` (`-EIO`) if any session for `gpu_id` remains quarantined
/// (`dma_retained || hs_unquiesced`).
#[inline(never)]
pub fn teardown_gsp_rm_checked(gpu_id: u32) -> Result<(), i32> {
    teardown_gsp_rm_checked_inner(gpu_id, false)
}

/// Sends `GSP_SUSPEND` / `UNLOADING_GUEST_DRIVER` and tears down the live (or DMA-retained)
/// GSP-RM session for `gpu_id`. Caller holds `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub fn teardown_gsp_rm(gpu_id: u32) {
    let _ = teardown_gsp_rm_checked(gpu_id);
}

/// Diagnostic-only last-file cleanup (`nv_rs_rmapi_gpu_release`): tears down a native
/// GSP-RM session for `gpu_id` ONLY when no runtime worker owns it (`!session.worker_owned`),
/// keeping the native session alive while the parked runtime worker is ready.
/// Caller holds `nv_rs_rmapi_node_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn teardown_diagnostic_gsp_rm(gpu_id: u32) {
    let _ = teardown_gsp_rm_checked_inner(gpu_id, true);
}

/// Runs GA10x suspend cleanup for `gpu_id` and returns `true` whenever a GA10x slot still
/// remains for `gpu_id` after `end_fn` completes (including a pre-existing `QUARANTINED` slot),
/// independently of whether `end_fn` found an `ACTIVE` slot.
///
/// Calls `forget_fn(gpu_id)` ONLY when a GA10x session actually ended (`Clean`) or remains
/// quarantined/present (`Quarantined` or `slot_remains`), leaving host-managed RMAPI objects
/// and address-space records untouched when `end_fn` reports `Absent` and no slot remains.
#[cfg(not(nv_rs_edu_guest))]
fn finish_ga10x_suspend_cleanup(
    gpu_id: u32,
    end_fn: impl FnOnce(u32) -> crate::ga10x::Ga10xEndOutcome,
    has_slot_fn: impl FnOnce(u32) -> bool,
    forget_fn: impl FnOnce(u32),
    release_ownership_fn: impl FnOnce(u32),
) -> bool {
    let outcome = end_fn(gpu_id);
    let slot_remains = has_slot_fn(gpu_id);
    if matches!(
        outcome,
        crate::ga10x::Ga10xEndOutcome::Clean | crate::ga10x::Ga10xEndOutcome::Quarantined
    ) || slot_remains
    {
        forget_fn(gpu_id);
    }
    if !slot_remains {
        release_ownership_fn(gpu_id);
    }
    slot_remains
}

/// Ends any remaining diagnostic GA10x or native GSP-RM session for `gpu_id` during
/// system suspend or RTD3 runtime suspend, after `nv_rs_gpu_owner_runtime_stop` has
/// already retired any runtime worker and before `pci_disable_device` / D3hot.
///
/// Returns `0` on clean cleanup (or when no diagnostic session remained active), or
/// `-5` (`-EIO`) if a leftover session remains quarantined after teardown.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn nv_rs_gpu_pm_suspend_cleanup(gpu_id: u32) -> i32 {
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    {
        let _node_guard = NodeLockGuard::acquire();
        let ga10x_quarantined = finish_ga10x_suspend_cleanup(
            gpu_id,
            crate::ga10x::end,
            crate::ga10x::has_slot_for,
            |id| crate::gsp_route::forget_gpu(id, None),
            release_ga10x_ownership,
        );
        let native_res = teardown_gsp_rm_checked(gpu_id);
        if ga10x_quarantined || native_res.is_err() {
            -5
        } else {
            0
        }
    }
    #[cfg(any(nv_rs_edu_guest, test))]
    {
        let _ = gpu_id;
        0
    }
}

/// Tears down all live or DMA-retained GSP-RM sessions during shutdown.
/// Caller holds `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub fn teardown_all_gsp_sessions() {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if session.active || session.dma_retained || session.hs_unquiesced {
            session.teardown_inner(true);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn is_ambiguous_rm_control_result(res: &Result<NvStatus, (NvStatus, bool)>) -> bool {
    matches!(res, Ok(st) if *st == NvStatus(0x65)) || matches!(res, Err((_, true)))
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
#[allow(clippy::too_many_arguments)]
fn apply_tsg_policy_with_host<H: SequencerHost>(
    engine: &mut GspRpcEngine,
    host: &mut H,
    cmdq: &mut [u8],
    msgq: &mut [u8],
    scratch: &mut [u8],
    tx_payload: &mut [u8],
    rx_payload: &mut [u8],
    abi: GspAbiVersion,
    client: u32,
    tsg_handle: u32,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    sched_now: bool,
    preempt_now: bool,
    preempt_wait: bool,
    mut note_err: impl FnMut(u32),
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let mut sched_outcome = SchedSyncOutcome::Applied;
    if sched_now {
        let mut il = (policy.interleave as u32).to_le_bytes();
        let r_il = engine.rm_control_staged_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            tsg_handle,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut il,
            abi,
        );
        match r_il {
            Ok(NvStatus::OK) => {}
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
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
                sched_outcome = SchedSyncOutcome::UnchangedFailed;
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                if st == NvStatus(0x65) {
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
                sched_outcome = if !published {
                    SchedSyncOutcome::UnchangedFailed
                } else {
                    SchedSyncOutcome::PartialUnknown
                };
            }
        }

        if sched_outcome == SchedSyncOutcome::Applied {
            let mut ts = policy.timeslice_us.to_le_bytes();
            let r_ts = engine.rm_control_with_abi(
                host,
                cmdq,
                msgq,
                scratch,
                tx_payload,
                rx_payload,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
                &mut ts,
                abi,
            );
            match r_ts {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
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
                Err(st) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) {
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
    }

    let mut preempt_outcome = PreemptSyncOutcome::Applied;
    if preempt_now {
        if sched_outcome != SchedSyncOutcome::Applied {
            preempt_outcome = PreemptSyncOutcome::Rejected;
        } else {
            let mut pr = [0u8; 8];
            if preempt_wait {
                pr[0] = 1;
                pr[1] = 1;
                wr_u32_le(&mut pr, 4, 5_000);
            }
            let r_pr = engine.rm_control_staged_with_abi(
                host,
                cmdq,
                msgq,
                scratch,
                tx_payload,
                rx_payload,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
                &mut pr,
                abi,
            );
            match r_pr {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
                Err((st, published)) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) || published {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
            }
        }
    }
    (sched_outcome, preempt_outcome, false)
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
#[allow(clippy::too_many_arguments)]
fn apply_channel_preempt_mode_with_host<H: SequencerHost>(
    engine: &mut GspRpcEngine,
    host: &mut H,
    cmdq: &mut [u8],
    msgq: &mut [u8],
    scratch: &mut [u8],
    tx_payload: &mut [u8],
    rx_payload: &mut [u8],
    abi: GspAbiVersion,
    client: u32,
    subdevice_handle: u32,
    channel_handle: u32,
    applied_gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    applied_compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
    applied_gfx_unknown: bool,
    applied_compute_unknown: bool,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
    mut note_err: impl FnMut(u32),
) -> (
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>>,
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>>,
    bool,
) {
    use nv_rs_core::gpu_nice::ChannelModeWriteResult;
    if subdevice_handle == 0 || channel_handle == 0 {
        return (None, None, false);
    }
    let mut compute_res = None;
    if applied_compute_unknown
        || nv_rs_core::gpu_nice::needs_compute_preempt_write(
            applied_compute,
            policy.compute_preempt_mode,
        )
    {
        let mut p = [0u8; 32];
        wr_u32_le(&mut p, 0, 1); // CILP_SET
        wr_u32_le(&mut p, 4, channel_handle);
        wr_u32_le(&mut p, 12, policy.compute_preempt_mode as u32);
        let r = engine.rm_control_staged_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
            abi,
        );
        match r {
            Ok(NvStatus::OK) => {
                compute_res = Some(ChannelModeWriteResult::Applied(policy.compute_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    compute_res = Some(ChannelModeWriteResult::Unknown);
                    return (None, compute_res, true);
                }
                compute_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                compute_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (None, compute_res, true);
                }
            }
        }
    } else if applied_compute.is_none() {
        compute_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::ComputePreemptMode::Wfi,
        ));
    }

    let mut gfx_res = None;
    if applied_gfx_unknown
        || nv_rs_core::gpu_nice::needs_gfx_preempt_write(applied_gfx, policy.gfx_preempt_mode)
    {
        let mut p = [0u8; 32];
        wr_u32_le(&mut p, 0, 2); // GFXP_SET
        wr_u32_le(&mut p, 4, channel_handle);
        wr_u32_le(&mut p, 8, policy.gfx_preempt_mode as u32);
        let r = engine.rm_control_staged_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            tx_payload,
            rx_payload,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
            abi,
        );
        match r {
            Ok(NvStatus::OK) => {
                gfx_res = Some(ChannelModeWriteResult::Applied(policy.gfx_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    gfx_res = Some(ChannelModeWriteResult::Unknown);
                    return (gfx_res, compute_res, true);
                }
                gfx_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                gfx_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (gfx_res, compute_res, true);
                }
            }
        }
    } else if applied_gfx.is_none() {
        gfx_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::GfxPreemptMode::Wfi,
        ));
    }

    (gfx_res, compute_res, false)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_tsg_policy_gsp_session(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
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
    let pci = host.pci;
    let note_err = |code: u32| unsafe { nv_rs_bringup_note(pci, NOTE_GSP_GPU_NICE_ERR, code) };
    let mut sched_outcome = SchedSyncOutcome::Applied;
    if sched_now {
        let mut il = (policy.interleave as u32).to_le_bytes();
        let r_il = sysmem_rm_control_staged(
            session,
            host,
            ws,
            client,
            tsg_handle,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut il,
        );
        match r_il {
            Ok(NvStatus::OK) => {}
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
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
                sched_outcome = SchedSyncOutcome::UnchangedFailed;
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                if st == NvStatus(0x65) {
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
                sched_outcome = if !published {
                    SchedSyncOutcome::UnchangedFailed
                } else {
                    SchedSyncOutcome::PartialUnknown
                };
            }
        }

        if sched_outcome == SchedSyncOutcome::Applied {
            let mut ts = policy.timeslice_us.to_le_bytes();
            let r_ts = sysmem_rm_control_staged(
                session,
                host,
                ws,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
                &mut ts,
            );
            match r_ts {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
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
                Err((st, _)) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) {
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
    }

    let mut preempt_outcome = PreemptSyncOutcome::Applied;
    if preempt_now {
        if sched_outcome != SchedSyncOutcome::Applied {
            preempt_outcome = PreemptSyncOutcome::Rejected;
        } else {
            let mut pr = [0u8; 8];
            if preempt_wait {
                pr[0] = 1;
                pr[1] = 1;
                wr_u32_le(&mut pr, 4, 5_000);
            }
            let r_pr = sysmem_rm_control_staged(
                session,
                host,
                ws,
                client,
                tsg_handle,
                nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
                &mut pr,
            );
            match r_pr {
                Ok(NvStatus::OK) => {}
                Ok(st) => {
                    note_err(st.0);
                    if st == NvStatus(0x65) {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
                Err((st, published)) => {
                    note_err(0x8000_0000 | st.0);
                    if st == NvStatus(0x65) || published {
                        return (sched_outcome, PreemptSyncOutcome::AmbiguousTimeout, true);
                    }
                    preempt_outcome = PreemptSyncOutcome::Rejected;
                }
            }
        }
    }
    (sched_outcome, preempt_outcome, false)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_channel_preempt_mode_gsp_session(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    subdevice_handle: u32,
    channel_handle: u32,
    applied_gfx: Option<nv_rs_core::gpu_nice::GfxPreemptMode>,
    applied_compute: Option<nv_rs_core::gpu_nice::ComputePreemptMode>,
    applied_gfx_unknown: bool,
    applied_compute_unknown: bool,
    policy: &nv_rs_core::gpu_nice::TsgSchedulePolicy,
) -> (
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::GfxPreemptMode>>,
    Option<nv_rs_core::gpu_nice::ChannelModeWriteResult<nv_rs_core::gpu_nice::ComputePreemptMode>>,
    bool,
) {
    use nv_rs_core::gpu_nice::ChannelModeWriteResult;
    if subdevice_handle == 0 || channel_handle == 0 {
        return (None, None, false);
    }
    let pci = host.pci;
    let note_err = |code: u32| unsafe { nv_rs_bringup_note(pci, NOTE_GSP_GPU_NICE_ERR, code) };
    let mut compute_res = None;
    if applied_compute_unknown
        || nv_rs_core::gpu_nice::needs_compute_preempt_write(
            applied_compute,
            policy.compute_preempt_mode,
        )
    {
        let mut p = [0u8; 32];
        wr_u32_le(&mut p, 0, 1); // CILP_SET
        wr_u32_le(&mut p, 4, channel_handle);
        wr_u32_le(&mut p, 12, policy.compute_preempt_mode as u32);
        let r = sysmem_rm_control_staged(
            session,
            host,
            ws,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
        );
        match r {
            Ok(NvStatus::OK) => {
                compute_res = Some(ChannelModeWriteResult::Applied(policy.compute_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    compute_res = Some(ChannelModeWriteResult::Unknown);
                    return (None, compute_res, true);
                }
                compute_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                compute_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (None, compute_res, true);
                }
            }
        }
    } else if applied_compute.is_none() {
        compute_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::ComputePreemptMode::Wfi,
        ));
    }

    let mut gfx_res = None;
    if applied_gfx_unknown
        || nv_rs_core::gpu_nice::needs_gfx_preempt_write(applied_gfx, policy.gfx_preempt_mode)
    {
        let mut p = [0u8; 32];
        wr_u32_le(&mut p, 0, 2); // GFXP_SET
        wr_u32_le(&mut p, 4, channel_handle);
        wr_u32_le(&mut p, 8, policy.gfx_preempt_mode as u32);
        let r = sysmem_rm_control_staged(
            session,
            host,
            ws,
            client,
            subdevice_handle,
            nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            &mut p,
        );
        match r {
            Ok(NvStatus::OK) => {
                gfx_res = Some(ChannelModeWriteResult::Applied(policy.gfx_preempt_mode));
            }
            Ok(st) => {
                note_err(st.0);
                if st == NvStatus(0x65) {
                    gfx_res = Some(ChannelModeWriteResult::Unknown);
                    return (gfx_res, compute_res, true);
                }
                gfx_res = Some(ChannelModeWriteResult::Rejected);
            }
            Err((st, published)) => {
                note_err(0x8000_0000 | st.0);
                gfx_res = Some(if !published {
                    ChannelModeWriteResult::Rejected
                } else {
                    ChannelModeWriteResult::Unknown
                });
                if st == NvStatus(0x65) {
                    return (gfx_res, compute_res, true);
                }
            }
        }
    } else if applied_gfx.is_none() {
        gfx_res = Some(ChannelModeWriteResult::Applied(
            nv_rs_core::gpu_nice::GfxPreemptMode::Wfi,
        ));
    }

    (gfx_res, compute_res, false)
}

/// Applies a pending `gpu_nice` TSG scheduling update onto an active GSP session.
/// Caller holds `nv_rs_rmapi_node_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn apply_gpu_nice_sync(
    gpu_nice: &mut nv_rs_core::gpu_nice::GpuNiceTable,
    action: &nv_rs_core::gpu_nice::TsgSyncAction,
) -> (
    nv_rs_core::gpu_nice::SchedSyncOutcome,
    nv_rs_core::gpu_nice::PreemptSyncOutcome,
    bool,
    bool,
) {
    use nv_rs_core::gpu_nice::{PreemptSyncOutcome, SchedSyncOutcome};
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(action.gpu_id) else {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    };
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return (
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
            false,
        );
    }
    if session.hs_unquiesced {
        return (
            SchedSyncOutcome::UnchangedFailed,
            if action.preempt_now {
                PreemptSyncOutcome::Rejected
            } else {
                PreemptSyncOutcome::Applied
            },
            !action.channel_preempt_now,
            false,
        );
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    if action.free_pending {
        let mut probe = [0u8; 8];
        let probe_res = sysmem_rm_control_staged(
            session,
            &mut host,
            ws,
            action.client,
            action.handle,
            nv_rs_core::gpu_nice::CMD_TSG_GET_TIMESLICE,
            &mut probe,
        );
        if host.unquiesced {
            session.hs_unquiesced = true;
            session.dma_retained = true;
        }
        match probe_res {
            Ok(NvStatus::OK) => {
                gpu_nice.clear_tsg_free_pending(action.client, action.handle);
            }
            Ok(st) if st != NvStatus(0x65) => {
                ws.legacy_objects
                    .remove_subtree(action.client, action.handle, |obj, _| {
                        session.remove_subdevice(action.client, obj);
                        gpu_nice.remove_object(action.client, obj);
                        unsafe { crate::rmapi_node::on_gsp_object_free(action.client, obj) };
                    });
                return (
                    SchedSyncOutcome::Applied,
                    PreemptSyncOutcome::Applied,
                    true,
                    false,
                );
            }
            Ok(_) => {
                return (
                    SchedSyncOutcome::UnchangedFailed,
                    PreemptSyncOutcome::Rejected,
                    true,
                    true,
                );
            }
            Err((st, published)) => {
                return (
                    SchedSyncOutcome::UnchangedFailed,
                    PreemptSyncOutcome::Rejected,
                    true,
                    st == NvStatus(0x65) || published,
                );
            }
        }
    }
    let (sched_outcome, preempt_outcome, timed_out) = if action.sched_now || action.preempt_now {
        apply_tsg_policy_gsp_session(
            session,
            &mut host,
            ws,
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
    if host.unquiesced {
        session.hs_unquiesced = true;
        session.dma_retained = true;
    }
    if timed_out {
        return (
            sched_outcome,
            preempt_outcome,
            !action.channel_preempt_now,
            true,
        );
    }
    let mut channels_ok = true;
    if action.channel_preempt_now {
        if session.hs_unquiesced || host.unquiesced {
            session.latch_unquiesced();
            channels_ok = false;
        } else if action.subdevice_handle == 0 {
            channels_ok = false;
        } else {
            let mut chans = [nv_rs_core::gpu_nice::ChannelPreemptState::empty(); 16];
            let mut ch_cursor = 0usize;
            'chan_batch: loop {
                let (n, next_cursor) = gpu_nice.tsg_channel_states_from(
                    action.client,
                    action.handle,
                    ch_cursor,
                    &mut chans,
                );
                if n == 0 {
                    break;
                }
                ch_cursor = next_cursor;
                for ch in &chans[..n] {
                    if session.hs_unquiesced || host.unquiesced {
                        session.latch_unquiesced();
                        channels_ok = false;
                        break 'chan_batch;
                    }
                    let needs_ch = ch.preempt_needs_sync
                        || ch.gfx_unknown
                        || ch.compute_unknown
                        || ((action.engine_kind == nv_rs_core::gpu_nice::EngineKind::Graphics
                            || ch.has_gr_object)
                            && (nv_rs_core::gpu_nice::needs_gfx_preempt_write(
                                ch.applied_gfx,
                                action.policy.gfx_preempt_mode,
                            ) || nv_rs_core::gpu_nice::needs_compute_preempt_write(
                                ch.applied_compute,
                                action.policy.compute_preempt_mode,
                            )));
                    if needs_ch {
                        let (gfx_res, compute_res, ch_timed_out) =
                            apply_channel_preempt_mode_gsp_session(
                                session,
                                &mut host,
                                ws,
                                action.client,
                                action.subdevice_handle,
                                ch.channel_handle,
                                ch.applied_gfx,
                                ch.applied_compute,
                                ch.gfx_unknown,
                                ch.compute_unknown,
                                &action.policy,
                            );
                        if host.unquiesced {
                            session.hs_unquiesced = true;
                            session.dma_retained = true;
                        }
                        gpu_nice.record_channel_preempt_result(
                            action.client,
                            ch.channel_handle,
                            gfx_res,
                            compute_res,
                        );
                        if gfx_res.is_some_and(|r| r.is_failed())
                            || compute_res.is_some_and(|r| r.is_failed())
                        {
                            channels_ok = false;
                        }
                        if ch_timed_out {
                            return (sched_outcome, preempt_outcome, false, true);
                        }
                    }
                }
            }
        }
    }
    (sched_outcome, preempt_outcome, channels_ok, false)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn forward_r620_channel_alloc_580(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> NvStatus {
    let mut v580_uninit =
        mem::MaybeUninit::<[u8; nv_rs_core::rmapi::r620_translate::SIZE_580_CHANNEL_ALLOC]>::uninit();
    let v580: &mut [u8] = unsafe {
        let slice = core::slice::from_raw_parts_mut(
            v580_uninit.as_mut_ptr().cast::<u8>(),
            nv_rs_core::rmapi::r620_translate::SIZE_580_CHANNEL_ALLOC,
        );
        zero_bytes_novec(slice);
        slice
    };
    match nv_rs_core::rmapi::r620_translate::channel_alloc_r620_to_580(params, v580) {
        Err(code) => NvStatus(code),
        Ok(()) => {
            let st = sysmem_rm_alloc_with_copyback(
                session, host, ws, client, parent, object, class, v580,
            )
            .map(|(s, _)| s.status())
            .unwrap_or_else(|(e, _)| e);
            if st == NvStatus::OK {
                let _ = nv_rs_core::rmapi::r620_translate::channel_alloc_580_cid_to_r620(
                    v580, params,
                );
            }
            st
        }
    }
}

/// Forwards an RM ioctl escape (`ALLOC` `0x2b`, `CONTROL` `0x2a`, `FREE` `0x29`,
/// `DUP_OBJECT` `0x34`, `MAP_MEMORY_DMA` `0x57`) over the live GSP-RM sysmem command queue
/// for `gpu_id`. Caller holds `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub fn forward_escape(
    gpu_id: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    forward_escape_with_target_kind(gpu_id, escape, top, params, None)
}

/// Like [`forward_escape`], carrying an optional `ControlNode.classes` target kind so
/// `CMD_GPU_QUERY_STATE_01B2` (`0x2080_01b2`) on revoked/quarantined sessions (active or
/// inactive after park failure) validates that the target handle is a Subdevice (`0x2080`)
/// before returning `NV_ERR_GPU_IS_LOST` (`0xf`) and rejects unsupported Device (`0x0080`)
/// controls with `NV_ERR_NOT_SUPPORTED` (`0x56`).
#[inline(never)]
pub(crate) fn forward_escape_with_target_kind(
    gpu_id: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    target_kind: Option<nv_rs_core::rmapi::gpu::Kind>,
) -> Option<NvStatus> {
    if !nv_rs_core::gpu::gsp_pointer_controls::escape_forwards_flat(gsp_abi(), escape, top) {
        return None;
    }
    #[cfg_attr(nv_rs_edu_guest, allow(unused_mut))]
    let mut needs_nice_drain = false;
    let status = {
        let _guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if escape == 0x2a
            && top.len() >= 0x20
            && rd_u32_le(top, 8) == nv_rs_core::rmapi::gpu::CMD_GPU_QUERY_STATE_01B2
        {
            if let Some(session) = pool
                .sessions
                .iter()
                .find(|s| s.is_occupied() && s.gpu_id == gpu_id)
            {
                if session.hs_unquiesced
                    || session.dma_retained
                    || (!session.pci.is_null() && pci_is_suspend_dma_revoked(session.pci))
                {
                    let client = rd_u32_le(top, 0);
                    let object = rd_u32_le(top, 4);
                    #[cfg(not(nv_rs_edu_guest))]
                    let tracked_class = if !session.workspace.is_null() {
                        unsafe { &*session.workspace }
                            .legacy_objects
                            .class_of(client, object)
                    } else {
                        None
                    };
                    #[cfg(nv_rs_edu_guest)]
                    let tracked_class: Option<u32> = None;
                    #[cfg(not(nv_rs_edu_guest))]
                    let tracked_subdev = session.has_subdevice(client, object);
                    #[cfg(nv_rs_edu_guest)]
                    let tracked_subdev = false;
                    let is_subdevice = target_kind
                        == Some(nv_rs_core::rmapi::gpu::Kind::Subdevice)
                        || tracked_subdev
                        || tracked_class == Some(nv_rs_core::rmapi::gpu::CLASS_SUBDEVICE);
                    let is_known_non_subdevice = target_kind
                        .is_some_and(|k| k != nv_rs_core::rmapi::gpu::Kind::Subdevice)
                        || tracked_class
                            .is_some_and(|c| c != nv_rs_core::rmapi::gpu::CLASS_SUBDEVICE);
                    if is_subdevice {
                        let st = if (rd_u32_le(top, 12) & 1) != 0 {
                            NvStatus(0x59) // NV_ERR_LIB_RM_VERSION_MISMATCH
                        } else if params.len() != 4 {
                            NvStatus::INVALID_ARGUMENT
                        } else {
                            NvStatus(0xf) // NV_ERR_GPU_IS_LOST
                        };
                        wr_u32_le(top, 28, st.0);
                        return Some(st);
                    }
                    if is_known_non_subdevice {
                        let st = NvStatus::NOT_SUPPORTED;
                        wr_u32_le(top, 28, st.0);
                        return Some(st);
                    }
                    return None;
                }
            }
        }
        let session = pool.by_gpu_mut(gpu_id)?;
        if !session.active || session.pci.is_null() || session.workspace.is_null() {
            return None;
        }
        if session.hs_unquiesced {
            let st = NvStatus(0x40); // NV_ERR_INVALID_STATE
            let status_off = match escape {
                0x29 if top.len() >= 0x10 => Some(12),
                0x2a if top.len() >= 0x20 => Some(28),
                0x2b if top.len() >= 0x20 => Some(if top.len() >= 0x30 { 40 } else { 28 }),
                0x34 if top.len() >= 0x1c => Some(24),
                0x57 if top.len() >= 0x40 => Some(0x38),
                _ => None,
            };
            return status_off.map(|off| {
                wr_u32_le(top, off, st.0);
                st
            });
        }
        let ws = unsafe { &mut *session.workspace };
        let mut host = GspPciHost::with_ws(session.pci, ws);
        let res = match escape {
            // NV_ESC_RM_FREE (0x29, 0x10 bytes: hRoot, hObjectParent, hObjectOld, status)
            0x29 if top.len() >= 0x10 => {
                let client = rd_u32_le(top, 0);
                let object = rd_u32_le(top, 8);
                let rpc_res = sysmem_rm_free_staged(session, &mut host, ws, client, object);
                #[cfg(not(nv_rs_edu_guest))]
                match &rpc_res {
                    Ok(NvStatus::OK) => {
                        if object == client {
                            session.remove_client_subdevices(client);
                            ws.legacy_objects.remove_client(client);
                            unsafe { crate::rmapi_node::on_gsp_client_free(client) };
                        } else {
                            ws.legacy_objects
                                .remove_subtree(client, object, |obj, _cls| {
                                    session.remove_subdevice(client, obj);
                                    unsafe { crate::rmapi_node::on_gsp_object_free(client, obj) };
                                });
                            unsafe { crate::rmapi_node::on_gsp_object_free(client, object) };
                        }
                    }
                    res if is_ambiguous_rm_control_result(res) => {
                        if object == client {
                            unsafe { crate::rmapi_node::on_gsp_client_free_pending(client) };
                        } else {
                            ws.legacy_objects
                                .for_each_subtree(client, object, |obj, _cls| {
                                    unsafe {
                                        crate::rmapi_node::on_gsp_object_free_pending(client, obj)
                                    };
                                });
                        }
                    }
                    _ => {}
                }
                let st = rpc_res.unwrap_or_else(|(e, _)| e);
                wr_u32_le(top, 12, st.0);
                Some(st)
            }
            // NV_ESC_RM_CONTROL (0x2a)
            0x2a if top.len() >= 0x20 => {
                let client = rd_u32_le(top, 0);
                let object = rd_u32_le(top, 4);
                let cmd = rd_u32_le(top, 8);
                let st = if matches!(cmd, 0xa06c_0107 | 0xa06f_0109) && params.len() >= 4 {
                    let req_level = rd_u32_le(params, 0);
                    if req_level > 2 {
                        NvStatus::INVALID_ARGUMENT
                    } else {
                        #[cfg(not(nv_rs_edu_guest))]
                        let (has_nice_cap, can_unpriv_high, eff_level) = unsafe {
                            let cap = nv_rs_os_capable_admin() || nv_rs_os_capable_nice();
                            let unpriv_ok = crate::rmapi_node::on_gsp_can_unpriv_high_interleave();
                            let eff = crate::rmapi_node::on_gsp_interleave_request(
                                client, object, req_level, cap,
                            )
                            .unwrap_or(req_level);
                            (cap, unpriv_ok, eff)
                        };
                        #[cfg(nv_rs_edu_guest)]
                        let (has_nice_cap, can_unpriv_high, eff_level) = (true, true, req_level);
                        if !has_nice_cap && (eff_level != 2 || !can_unpriv_high) {
                            nv_rs_core::rmapi::status::INSUFFICIENT_PERMISSIONS
                        } else {
                            let mut p = eff_level.to_le_bytes();
                            let rpc_res = sysmem_rm_control_staged(
                                session, &mut host, ws, client, object, cmd, &mut p,
                            );
                            #[cfg(not(nv_rs_edu_guest))]
                            match &rpc_res {
                                Ok(NvStatus::OK) => {
                                    unsafe {
                                        crate::rmapi_node::on_gsp_direct_interleave_write(
                                            client, object, eff_level,
                                        );
                                    }
                                    needs_nice_drain = true;
                                }
                                res if is_ambiguous_rm_control_result(res) => unsafe {
                                    crate::rmapi_node::on_gsp_direct_interleave_unknown(
                                        client, object, eff_level,
                                    );
                                },
                                _ => {}
                            }
                            rpc_res.unwrap_or_else(|(e, _)| e)
                        }
                    }
                } else if cmd == 0xa06c_0103 && params.len() >= 8 {
                    let written_us =
                        u64::from(rd_u32_le(params, 0)) | (u64::from(rd_u32_le(params, 4)) << 32);
                    let rpc_res = sysmem_rm_control_staged(
                        session, &mut host, ws, client, object, cmd, params,
                    );
                    #[cfg(not(nv_rs_edu_guest))]
                    match &rpc_res {
                        Ok(NvStatus::OK) => {
                            unsafe {
                                crate::rmapi_node::on_gsp_direct_timeslice_write(
                                    client, object, written_us,
                                );
                            }
                            needs_nice_drain = true;
                        }
                        res if is_ambiguous_rm_control_result(res) => unsafe {
                            crate::rmapi_node::on_gsp_direct_timeslice_unknown(
                                client, object, written_us,
                            );
                        },
                        _ => {}
                    }
                    #[cfg(nv_rs_edu_guest)]
                    let _ = written_us;
                    rpc_res.unwrap_or_else(|(e, _)| e)
                } else if cmd == 0x2080_1210 && params.len() >= 32 {
                    #[cfg(not(nv_rs_edu_guest))]
                    let (flags, h_channel, gfxp_mode, cilp_mode) = (
                        rd_u32_le(params, 0),
                        rd_u32_le(params, 4),
                        rd_u32_le(params, 8),
                        rd_u32_le(params, 12),
                    );
                    let rpc_res = sysmem_rm_control_staged(
                        session, &mut host, ws, client, object, cmd, params,
                    );
                    #[cfg(not(nv_rs_edu_guest))]
                    if matches!(rpc_res, Ok(NvStatus::OK)) {
                        let (obs_gfx, obs_compute) =
                            nv_rs_core::gpu_nice::direct_ctxsw_preempt_observation(
                                flags, gfxp_mode, cilp_mode,
                            );
                        unsafe {
                            crate::rmapi_node::on_gsp_observe_channel_preempt_ioctl(
                                client,
                                h_channel,
                                obs_gfx,
                                obs_compute,
                            );
                        }
                    } else if is_ambiguous_rm_control_result(&rpc_res) {
                        use nv_rs_core::gpu_nice::ChannelModeWriteResult;
                        let gfx_res = ((flags & 2) != 0).then_some(ChannelModeWriteResult::Unknown);
                        let compute_res =
                            ((flags & 1) != 0).then_some(ChannelModeWriteResult::Unknown);
                        unsafe {
                            crate::rmapi_node::on_gsp_channel_preempt_result(
                                client,
                                h_channel,
                                gfx_res,
                                compute_res,
                            );
                        }
                    }
                    rpc_res.unwrap_or_else(|(e, _)| e)
                } else {
                    sysmem_rm_control_staged(session, &mut host, ws, client, object, cmd, params)
                        .unwrap_or_else(|(e, _)| e)
                };
                wr_u32_le(top, 28, st.0);
                Some(st)
            }
            // NV_ESC_RM_ALLOC (0x2b)
            0x2b if top.len() >= 0x20 => {
                let client = rd_u32_le(top, 0);
                let parent = rd_u32_le(top, 4);
                let object = rd_u32_le(top, 8);
                let class = rd_u32_le(top, 12);
                let status_off = if top.len() >= 0x30 { 40 } else { 28 };
                let st = if class == 0x0000 || class == 0x0041 {
                    sysmem_alloc_root(session, &mut host, ws, client, 0, b"nvidia-rs")
                        .unwrap_or_else(|e| e)
                } else {
                    #[cfg(not(nv_rs_edu_guest))]
                    if !ws.legacy_objects.has_slot_for(client, object) {
                        let st = nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES;
                        wr_u32_le(top, status_off, st.0);
                        return Some(st);
                    }
                    let translate_r620_channel = session.abi == GspAbiVersion::R580
                        && nv_rs_core::rmapi::r620_translate::is_channel_alloc_class(class)
                        && params.len()
                            == nv_rs_core::rmapi::r620_translate::SIZE_620_CHANNEL_ALLOC;
                    let st = if translate_r620_channel {
                        forward_r620_channel_alloc_580(
                            session, &mut host, ws, client, parent, object, class, params,
                        )
                    } else {
                        sysmem_rm_alloc_with_copyback(
                            session, &mut host, ws, client, parent, object, class, params,
                        )
                        .map(|(s, _)| s.status())
                        .unwrap_or_else(|(e, _)| e)
                    };
                    #[cfg(not(nv_rs_edu_guest))]
                    if st == NvStatus::OK {
                        let _ = ws.legacy_objects.record(client, parent, object, class);
                        let h_client_share = if class == 0x0080 && params.len() >= 8 {
                            rd_u32_le(params, 4)
                        } else {
                            0
                        };
                        unsafe {
                            crate::rmapi_node::on_gsp_legacy_object_alloc(
                                session.gpu_id,
                                client,
                                parent,
                                object,
                                class,
                                h_client_share,
                            );
                        }
                        if class == 0x2080 {
                            session.record_subdevice(client, object);
                        } else if class == 0xa06c {
                            let eng_type = if params.len() >= 16 {
                                rd_u32_le(params, 12)
                            } else {
                                1
                            };
                            if let Some(policy) = unsafe {
                                crate::rmapi_node::on_gsp_tsg_alloc(
                                    session.gpu_id,
                                    client,
                                    object,
                                    eng_type,
                                    Some(&session.subdevices),
                                )
                            } {
                                let (sched_outcome, _, _) = apply_tsg_policy_gsp_session(
                                    session, &mut host, ws, client, object, &policy, true, false,
                                    false,
                                );
                                unsafe {
                                    if sched_outcome
                                        == nv_rs_core::gpu_nice::SchedSyncOutcome::Applied
                                    {
                                        crate::rmapi_node::on_gsp_tsg_confirmed(
                                            client, object, policy,
                                        );
                                    } else if sched_outcome
                                        == nv_rs_core::gpu_nice::SchedSyncOutcome::PartialUnknown
                                    {
                                        crate::rmapi_node::on_gsp_sync_partial_unknown(
                                            client, object, policy,
                                        );
                                    } else {
                                        crate::rmapi_node::on_gsp_sync_failed(client, object);
                                    }
                                }
                            }
                        } else if is_legacy_gsp_channel_class(class) {
                            let _ = unsafe {
                                crate::rmapi_node::on_gsp_channel_alloc(
                                    client, parent, object, false,
                                )
                            };
                        } else if is_legacy_gsp_gr_class(class) {
                            let is_compute = (class & 0xff) == 0xc0;
                            if let Some((subdev, chan, pol)) = unsafe {
                                crate::rmapi_node::on_gsp_gr_object_alloc(
                                    client,
                                    parent,
                                    is_compute,
                                    Some(&session.subdevices),
                                )
                            } {
                                if subdev != 0 && chan == parent {
                                    let cur = unsafe {
                                        crate::rmapi_node::on_gsp_channel_preempt_state(
                                            client, chan,
                                        )
                                    };
                                    let (gfx_res, compute_res, _) =
                                        apply_channel_preempt_mode_gsp_session(
                                            session,
                                            &mut host,
                                            ws,
                                            client,
                                            subdev,
                                            chan,
                                            cur.and_then(|c| c.applied_gfx),
                                            cur.and_then(|c| c.applied_compute),
                                            cur.is_some_and(|c| c.gfx_unknown),
                                            cur.is_some_and(|c| c.compute_unknown),
                                            &pol,
                                        );
                                    unsafe {
                                        crate::rmapi_node::on_gsp_channel_preempt_result(
                                            client,
                                            chan,
                                            gfx_res,
                                            compute_res,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    st
                };
                wr_u32_le(top, status_off, st.0);
                Some(st)
            }
            // NV_ESC_RM_DUP_OBJECT (0x34, 0x1c bytes)
            0x34 if top.len() >= 0x1c => {
                let payload = DupObjectPayload {
                    client: rd_u32_le(top, 0),
                    parent: rd_u32_le(top, 4),
                    object: rd_u32_le(top, 8),
                    client_src: rd_u32_le(top, 12),
                    object_src: rd_u32_le(top, 16),
                    flags: rd_u32_le(top, 20),
                    status: 0,
                };
                #[cfg(not(nv_rs_edu_guest))]
                if !ws
                    .legacy_objects
                    .has_slot_for(payload.client, payload.object)
                {
                    let st = nv_rs_core::rmapi::status::INSUFFICIENT_RESOURCES;
                    wr_u32_le(top, 24, st.0);
                    return Some(st);
                }
                let st = sysmem_rm_dup_object(session, &mut host, ws, payload).unwrap_or_else(|e| e);
                #[cfg(not(nv_rs_edu_guest))]
                if st == NvStatus::OK {
                    let _ = ws
                        .legacy_objects
                        .record(payload.client, payload.parent, payload.object, 0);
                    unsafe {
                        crate::rmapi_node::on_gsp_legacy_object_alloc(
                            session.gpu_id,
                            payload.client,
                            payload.parent,
                            payload.object,
                            0,
                            0,
                        );
                    }
                }
                wr_u32_le(top, 24, st.0);
                Some(st)
            }
            // NV_ESC_RM_MAP_MEMORY_DMA (0x57, 0x40 bytes)
            0x57 if top.len() >= 0x40 => {
                let mut payload = MapMemoryDmaPayload {
                    client: rd_u32_le(top, 0x00),
                    device: rd_u32_le(top, 0x04),
                    dma: rd_u32_le(top, 0x08),
                    memory: rd_u32_le(top, 0x0c),
                    offset: rd_u64_le(top, 0x10),
                    length: rd_u64_le(top, 0x18),
                    flags: rd_u32_le(top, 0x20),
                    dma_offset: rd_u64_le(top, 0x28),
                };
                let st =
                    sysmem_map_memory_dma(session, &mut host, ws, &mut payload).unwrap_or_else(|e| e);
                if st == NvStatus::OK {
                    wr_u64_le(top, 0x28, payload.dma_offset);
                }
                wr_u32_le(top, 0x38, st.0);
                Some(st)
            }
            _ => None,
        };
        if host.unquiesced {
            session.hs_unquiesced = true;
            session.dma_retained = true;
        }
        res
    };
    // Drop `GspSessionsGuard` before draining pending gpu_nice sync to preserve lock order.
    #[cfg(not(nv_rs_edu_guest))]
    if needs_nice_drain {
        unsafe { crate::rmapi_node::drain_pending_gpu_nice_sync() };
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = needs_nice_drain;
    status
}

#[inline(never)]
fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110, // ETIMEDOUT
        _ => -5,
    }
}

/// Returns `true` when `boot_id` identifies a Turing–Blackwell GSP-RM architecture.
pub const fn is_gsp_rm_arch(boot_id: &BootId) -> bool {
    match boot_id.arch_family() {
        Some(family) => family.uses_gsp_rm(),
        None => false,
    }
}

/// Shared GSP session fact publisher used by both production (`publish_gsp_session_facts_locked`)
/// and unit tests so rollback tests assert against the exact snapshot + publish sequence
/// production executes.
///
/// Looks up the single active, quiesced native session matching `(gpu_id, expected_gen)` and
/// reads its VRAM window, static identity metadata (if present), and FB topology together from
/// that same validated record under the lock so an adopting worker can never combine saved
/// facts from a retired session with a newer replacement session's identity.
#[cfg(any(all(not(nv_rs_edu_guest), not(test)), test))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn publish_gsp_session_facts_with<F>(
    pool: &GspSessionPool,
    gpu_id: u32,
    expected_gen: u64,
    out_snapshot: &mut nv_rs_core::rmapi::node::GspGpuFactsSnapshot,
    publish_node: F,
) -> bool
where
    F: FnOnce(
        u32,
        u64,
        u64,
        u64,
        Option<(&[u8; 16], &[u8; 64], &[u8; 64], u8)>,
        Option<nv_rs_core::rmapi::gpu::FbTopology>,
        &mut nv_rs_core::rmapi::node::GspGpuFactsSnapshot,
    ) -> bool,
{
    if expected_gen == 0 {
        return false;
    }
    let Some(s) = pool.sessions.iter().find(|s| {
        s.active
            && !s.hs_unquiesced
            && !s.dma_retained
            && s.gpu_id == gpu_id
            && s.session_gen == expected_gen
    }) else {
        return false;
    };
    let static_info = s.has_static_info.then_some((
        &s.static_info.gpu_uuid,
        &s.static_info.gpu_name,
        &s.static_info.gpu_short_name,
        s.static_info.chip_sub_rev,
    ));
    #[cfg(not(nv_rs_edu_guest))]
    let fb_topology = s.published_fb_topology;
    #[cfg(nv_rs_edu_guest)]
    let fb_topology: Option<nv_rs_core::rmapi::gpu::FbTopology> = None;
    publish_node(
        gpu_id,
        s.published_usable_base,
        s.published_client_end,
        s.published_vram_total_bytes,
        static_info,
        fb_topology,
        out_snapshot,
    )
}

/// Publishes GSP session VRAM window, static info, and FB topology to `ControlNode` from the
/// validated `(gpu_id, expected_gen)` session record after capturing the GPU's prior `Node`
/// facts into `out_snapshot` (returning `true` when captured).
///
/// Passing `fb_topology = None` (`TopologyProbeOutcome::Fallback`) clears any stale `Node`
/// topology override so RMAPI falls back to GA10x defaults.
///
/// Caller MUST hold `NodeLockGuard` (`nv_rs_rmapi_node_lock`) followed by `GspSessionsGuard`
/// (`nv_rs_gsp_sessions_lock`) so no escape, teardown, or GPU-nice latch can intervene between
/// `verify_adoptable_active_session` and the `Node` write.
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn publish_gsp_session_facts_locked(
    pool: &GspSessionPool,
    gpu_id: u32,
    expected_gen: u64,
    out_snapshot: &mut nv_rs_core::rmapi::node::GspGpuFactsSnapshot,
) -> bool {
    publish_gsp_session_facts_with(
        pool,
        gpu_id,
        expected_gen,
        out_snapshot,
        |id, base, end, total, info, topo, out| unsafe {
            crate::rmapi_node::snapshot_and_publish_gsp_session_facts(
                id, base, end, total, info, topo, out,
            )
        },
    )
}

/// Verifies under `NodeLockGuard` then `GspSessionsGuard` that `(gpu_id, expected_gen)` still
/// holds the exact active, quiesced native session across both the check and `publish_locked`
/// write to `Node`, and verifies again under `_park_guard` immediately before publishing
/// readiness (`nv_rs_runtime_publish_ready`), skipping publish/park if the session became
/// `hs_unquiesced` (`-EIO`) or was retired/replaced/inactive (`-EBUSY`).
///
/// Whenever start fails after `publish_locked` has run (either post-publish verification or
/// `park_locked` failing), `restore_locked` runs under `NodeLockGuard` (canonical
/// `NodeLockGuard` -> `GspSessionsGuard` order) to roll back the pre-publish `Node` GPU facts
/// snapshot while keeping DMA quarantine intact when `park_locked` failed.
///
/// When `claim_worker_ownership` is `true` (dedicated runtime worker), sets `session.worker_owned`
/// under `GspSessionsGuard` before publishing/parking so diagnostic last-file cleanup
/// (`nv_rs_rmapi_gpu_release`) cannot tear down the session while the worker is ready, and clears
/// `worker_owned` on any error path where parking is skipped (scoped to `expected_gen`).
#[cfg(any(all(not(nv_rs_edu_guest), not(test)), test))]
#[allow(clippy::too_many_arguments)]
fn run_verified_publish_and_park_inner<Ctx, FPub, FRestore, FBetween, FPark>(
    gpu_id: u32,
    expected_gen: u64,
    claim_worker_ownership: bool,
    ctx: &mut Ctx,
    publish_locked: FPub,
    restore_locked: FRestore,
    between_publish_and_park: FBetween,
    park_locked: FPark,
) -> Result<(), i32>
where
    FPub: FnOnce(&mut Ctx, &GspSessionPool),
    FRestore: FnOnce(&mut Ctx),
    FBetween: FnOnce(),
    FPark: FnOnce() -> Result<(), i32>,
{
    {
        let _node_guard = NodeLockGuard::acquire();
        let _check_guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if let Err(err) = pool.verify_adoptable_active_session(gpu_id, expected_gen) {
            if claim_worker_ownership {
                if let Some(s) = pool.sessions.iter_mut().find(|s| {
                    s.is_occupied() && s.gpu_id == gpu_id && s.session_gen == expected_gen
                }) {
                    s.worker_owned = false;
                }
            }
            return Err(err);
        }
        if claim_worker_ownership {
            if let Some(s) = pool
                .sessions
                .iter_mut()
                .find(|s| s.active && s.gpu_id == gpu_id && s.session_gen == expected_gen)
            {
                s.worker_owned = true;
            }
        }
        publish_locked(ctx, pool);
    }
    between_publish_and_park();
    let park_outcome = {
        let _park_guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if let Err(err) = pool.verify_adoptable_active_session(gpu_id, expected_gen) {
            if claim_worker_ownership {
                if let Some(s) = pool.sessions.iter_mut().find(|s| {
                    s.is_occupied() && s.gpu_id == gpu_id && s.session_gen == expected_gen
                }) {
                    s.worker_owned = false;
                }
            }
            Err((err, false))
        } else {
            if claim_worker_ownership {
                if let Some(s) = pool
                    .sessions
                    .iter_mut()
                    .find(|s| s.active && s.gpu_id == gpu_id && s.session_gen == expected_gen)
                {
                    s.worker_owned = true;
                }
            }
            match park_locked() {
                Ok(()) => Ok(()),
                Err(err) => {
                    // `nv_rs_runtime_publish_ready` refused to publish readiness because
                    // lost-device suspend revocation (or device removal) completed under
                    // `p->access`. Quarantine the slot fail-closed before dropping
                    // `GspSessionsGuard` so no caller can observe an active session or a
                    // successful start.
                    if let Some(s) = pool.sessions.iter_mut().find(|s| {
                        s.is_occupied() && s.gpu_id == gpu_id && s.session_gen == expected_gen
                    }) {
                        s.worker_owned = false;
                        s.active = false;
                        s.booting = false;
                        s.latch_unquiesced();
                        s.boot_cancelled = true;
                        s.has_static_info = false;
                        s.published_usable_base = 0;
                        s.published_client_end = 0;
                        s.published_vram_total_bytes = 0;
                        #[cfg(not(nv_rs_edu_guest))]
                        {
                            s.published_fb_topology = None;
                        }
                    }
                    Err((err, true))
                }
            }
        }
    };
    if let Err((err, park_failed)) = park_outcome {
        // Restore the pre-publish `Node` GPU facts snapshot under `NodeLockGuard`
        // (canonical `NodeLockGuard` -> `GspSessionsGuard` order), and when `park_locked`
        // itself failed also run `teardown_gsp_rm_checked` so Bus Master disable and
        // DMA retention complete without touching hardware (`hs_unquiesced == true`).
        let _node_guard = NodeLockGuard::acquire();
        restore_locked(ctx);
        if park_failed {
            #[cfg(all(not(nv_rs_edu_guest), not(test)))]
            {
                let _ = teardown_gsp_rm_checked(gpu_id);
            }
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(any(all(not(nv_rs_edu_guest), not(test)), test))]
fn run_verified_publish_and_park<Ctx, FPub, FRestore, FPark>(
    gpu_id: u32,
    expected_gen: u64,
    claim_worker_ownership: bool,
    ctx: &mut Ctx,
    publish_locked: FPub,
    restore_locked: FRestore,
    park_locked: FPark,
) -> Result<(), i32>
where
    FPub: FnOnce(&mut Ctx, &GspSessionPool),
    FRestore: FnOnce(&mut Ctx),
    FPark: FnOnce() -> Result<(), i32>,
{
    run_verified_publish_and_park_inner(
        gpu_id,
        expected_gen,
        claim_worker_ownership,
        ctx,
        publish_locked,
        restore_locked,
        || {},
        park_locked,
    )
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn init_gsp_facts_snapshot_empty(
    slot: &mut core::mem::MaybeUninit<nv_rs_core::rmapi::node::GspGpuFactsSnapshot>,
) -> &mut nv_rs_core::rmapi::node::GspGpuFactsSnapshot {
    let ptr = slot.as_mut_ptr();
    unsafe {
        ptr::addr_of_mut!((*ptr).video).write(None);
        ptr::addr_of_mut!((*ptr).vram_total_bytes).write(0);
        ptr::addr_of_mut!((*ptr).fb_topology).write(None);
        ptr::addr_of_mut!((*ptr).gpu_initialized).write(false);
        let uuid = ptr::addr_of_mut!((*ptr).uuid).cast::<u8>();
        let mut i = 0usize;
        while i < 16 {
            uuid.add(i).write(core::hint::black_box(0));
            i += 1;
        }
        let name = ptr::addr_of_mut!((*ptr).gpu_name).cast::<u8>();
        let mut j = 0usize;
        while j < 64 {
            name.add(j).write(core::hint::black_box(0));
            j += 1;
        }
        let short = ptr::addr_of_mut!((*ptr).short_name).cast::<u8>();
        let mut k = 0usize;
        while k < 64 {
            short.add(k).write(core::hint::black_box(0));
            k += 1;
        }
        ptr::addr_of_mut!((*ptr).subrevision).write(0);
        slot.assume_init_mut()
    }
}

/// Out-of-line production wrapper for verified `Node` fact publication + runtime parking so
/// the rollback [`nv_rs_core::rmapi::node::GspGpuFactsSnapshot`] stays off `boot_gsp_rm`'s stack.
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn publish_and_park_gsp_session(
    pci: *mut c_void,
    gpu_id: u32,
    expected_gen: u64,
    claim_worker_ownership: bool,
) -> Result<(), i32> {
    let mut snap_storage =
        core::mem::MaybeUninit::<nv_rs_core::rmapi::node::GspGpuFactsSnapshot>::uninit();
    let snap = init_gsp_facts_snapshot_empty(&mut snap_storage);
    let mut rollback = (snap, false);
    run_verified_publish_and_park(
        gpu_id,
        expected_gen,
        claim_worker_ownership,
        &mut rollback,
        |state, pool| {
            state.1 = publish_gsp_session_facts_locked(pool, gpu_id, expected_gen, state.0);
        },
        |state| {
            if state.1 {
                unsafe {
                    crate::rmapi_node::restore_gsp_gpu_facts(gpu_id, state.0);
                }
            }
        },
        || {
            let rc = unsafe { nv_rs_runtime_publish_ready(pci) };
            if rc == 0 {
                Ok(())
            } else {
                Err(rc)
            }
        },
    )?;
    // Sleep outside `GspSessionsGuard` and `NodeLockGuard` until runtime stop is requested.
    unsafe { nv_rs_runtime_wait_stop(pci) };
    Ok(())
}

/// Executes the Turing–Blackwell GSP-RM boot pipeline (R620 default with GA102/GA106
/// HS-Falcon FWSEC/Booter + `GMCAPI_CMD_GSP_INIT`, R580 compat/fallback) and installs
/// a persistent `LiveGspSession` when `level >= 9` (`runtime_engines=1`).
#[inline(never)]
pub fn boot_gsp_rm(lease: &GpuLease, boot_id: BootId, level: u32) -> Result<(), i32> {
    let family = boot_id.arch_family().ok_or(-95)?;
    if !family.uses_gsp_rm() {
        return Err(-95);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(-95);
    }
    let profile = boot_id.profile().ok_or(-95)?;
    let pci = lease.pci_token();
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_FAMILY, fw_family as u32);
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 1);
        gsp_log(pci, 1, fw_family as u32, level);
    }
    if level == 0 {
        return Err(-95);
    }
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    // Coexistence with the 580.178.04 split-RM runtime (`ga10x*.rs` + `gsp_route.rs`):
    // - Never route into `ga10x::open` when `GSP_SESSIONS` holds an active, booting, or
    //   retained/unquiesced slot for this GPU (`-EBUSY`).
    // - Hopper/Blackwell FMC families route directly to `ga10x::open` BEFORE any GA102
    //   boot-pack lookup (matching merge-base `c3788cd`).
    // - Explicit `gsp_abi=580` with `ga10x_gsp=1` routes immediately to `ga10x::open`.
    // - Default `gsp_abi=620` checks for R620 GSP firmware + boot pack (`ga102_boot.fw` /
    //   `gsp_boot_fw`); when absent on a 580-only host, it seamlessly falls back to `ga10x::open`.
    #[cfg(not(nv_rs_edu_guest))]
    if fw_family.boot_mode() == Some(GspBootMode::Fmc) && crate::ga10x::gsp_enabled() {
        return run_ga10x_fallback(pci, gpu_id, level);
    }
    #[cfg(not(nv_rs_edu_guest))]
    if fw_family.boot_mode().is_some()
        && crate::ga10x::gsp_enabled()
        && gsp_abi() == GspAbiVersion::R580
    {
        return run_ga10x_fallback(pci, gpu_id, level);
    }
    #[cfg(not(nv_rs_edu_guest))]
    let ga10x_fallback_eligible = fw_family.boot_mode().is_some() && crate::ga10x::gsp_enabled();
    #[cfg(nv_rs_edu_guest)]
    let ga10x_fallback_eligible = false;
    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
    let is_runtime_worker = unsafe { nv_rs_is_runtime_kthread() };
    #[cfg(any(nv_rs_edu_guest, test))]
    let is_runtime_worker = false;
    let precheck = {
        let _sessions_guard = GspSessionsGuard::acquire();
        let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
        pool.classify_gpu_for_boot(
            pci,
            gpu_id,
            level,
            is_runtime_worker,
            ga10x_fallback_eligible,
        )
    };
    match precheck.0 {
        ExistingSessionAction::ProceedToBoot => {}
        ExistingSessionAction::ReuseActive => return Ok(()),
        ExistingSessionAction::Busy => return Err(-16),
        ExistingSessionAction::RouteToGa10x => {
            #[cfg(not(nv_rs_edu_guest))]
            return run_ga10x_fallback(pci, gpu_id, level);
            #[cfg(nv_rs_edu_guest)]
            return Err(-16);
        }
        ExistingSessionAction::AdoptActive => {
            if let Some(session_gen) = precheck.1 {
                #[cfg(all(not(nv_rs_edu_guest), not(test)))]
                {
                    publish_and_park_gsp_session(pci, gpu_id, session_gen, true)?;
                    let _node_guard = NodeLockGuard::acquire();
                    teardown_gsp_rm_checked(gpu_id)?;
                }
                #[cfg(any(nv_rs_edu_guest, test))]
                let _ = session_gen;
            }
            return Ok(());
        }
    }

    let (loaded_gsp, loaded_ucodes, resolved_abi, resolved_release) =
        match unsafe { LoadedFirmware::request_gsp(pci, fw_family) } {
            Ok(ok) => {
                unsafe {
                    nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, ok.0.size as u32);
                    gsp_log(pci, 2, ok.0.size as u32, resolved_abi_tag(ok.2));
                }
                ok
            }
            Err(err) => {
                #[cfg(not(nv_rs_edu_guest))]
                if fw_family.boot_mode().is_some() && crate::ga10x::gsp_enabled() {
                    return run_ga10x_fallback(pci, gpu_id, level);
                }
                unsafe {
                    nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32);
                    gsp_log(pci, 2, err as u32, 0xffff);
                }
                return Err(err);
            }
        };

    #[cfg(not(nv_rs_edu_guest))]
    if resolved_abi == GspAbiVersion::R580
        && fw_family.boot_mode().is_some()
        && crate::ga10x::gsp_enabled()
    {
        drop(loaded_ucodes);
        drop(loaded_gsp);
        return run_ga10x_fallback(pci, gpu_id, level);
    }

    let loaded_pack = match unsafe { LoadedFirmware::request_boot_pack(pci, fw_family) } {
        Ok(p) => {
            unsafe { gsp_log(pci, 3, p.size as u32, 0) };
            p
        }
        Err(err) => {
            #[cfg(not(nv_rs_edu_guest))]
            if fw_family.boot_mode().is_some() && crate::ga10x::gsp_enabled() {
                drop(loaded_ucodes);
                drop(loaded_gsp);
                return run_ga10x_fallback(pci, gpu_id, level);
            }
            unsafe { gsp_log(pci, 3, err as u32, 0xffff) };
            return Err(err);
        }
    };

    let gsp_elf = GspFirmware::parse(loaded_gsp.bytes()).map_err(|_| -22)?;
    if !gsp_elf.validate_version(resolved_release.fw_version()) {
        unsafe { gsp_log(pci, 4, 0xbad0_0001, 0) };
        return Err(-22);
    }
    let fwimage = gsp_elf.fwimage().ok_or(-22)?;
    let signature = gsp_elf.signature_for(&profile, false).ok_or(-22)?;
    let pack = GspBootPack::parse(loaded_pack.bytes()).map_err(status_errno)?;

    let mut ws = HeapWorkspace::allocate()?;
    let pci_rc = unsafe { query_gsp_pci_info(pci, &mut ws.as_mut().pci_info) };
    if pci_rc != 0 {
        return Err(pci_rc);
    }
    unsafe { query_ga10x_extra_pci_info(pci, &mut ws.as_mut().extra_pci) };

    // Atomically claim this GPU's session slot (`booting = true`) BEFORE releasing the
    // session guard for DMA setup and PCI bus-master enable, so concurrent boots (from
    // device open or runtime start) observe the reservation and return `-EBUSY` (-16)
    // without tearing down an active/in-progress session or disabling its bus mastering.
    let mut boot_claim = BootSlotClaim::acquire_for_pci(pci, gpu_id)?;

    let mut dma = match unsafe { LinuxDma::from_owned_pci(pci, 40) } {
        Ok(d) => d,
        Err(_) => unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?,
    };
    // Serialize the lost-device quarantine check with PCI Bus Master enable under
    // `GspSessionsGuard` so `nv_rs_gpu_pm_mark_suspend_teardown_skipped` cannot race ahead
    // of `nv_rs_pci_bus_master(pci, true)` and have its Bus Master clear overwritten.
    // On cancellation, abort before enabling Bus Master, retain `dma` fail-closed if
    // already quarantined (or close cleanly before any device DMA occurred), and never
    // publish readiness.
    let bm_res = {
        let _sessions_guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let res = pool.verify_and_enable_boot_bus_master(boot_claim.slot, gpu_id, pci, |p| {
            if pci_is_suspend_dma_revoked(p) {
                return -5;
            }
            unsafe { nv_rs_pci_bus_master(p, true) }
        });
        if res.is_err() {
            let session = &mut pool.sessions[boot_claim.slot];
            if session.hs_unquiesced || session.boot_cancelled || session.dma_retained {
                session.dma = Some(dma);
                session.dma_retained = true;
                session.booting = false;
                boot_claim.disarm();
                return Err(res.unwrap_err());
            }
        }
        res
    };
    if let Err(bm_rc) = bm_res {
        let _ = dma.close_in_place();
        return Err(bm_rc);
    }
    let radix3 = match Radix3Owned::allocate(pci, fwimage) {
        Ok(r) => r,
        Err(e) => {
            let _sessions_guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let session = &mut pool.sessions[boot_claim.slot];
            let bm_clear_rc = unsafe { nv_rs_pci_bus_master(pci, false) };
            session.pci_bus_master_disable_pending = bm_clear_rc != 0;
            if session.hs_unquiesced
                || session.boot_cancelled
                || session.dma_retained
                || bm_clear_rc != 0
            {
                session.dma = Some(dma);
                session.dma_retained = true;
                session.booting = false;
                boot_claim.disarm();
            } else {
                let _ = dma.close_in_place();
            }
            return Err(e);
        }
    };
    let (ucodes_radix3, ucodes_lvl0, ucodes_len) = if let Some(ref uc) = loaded_ucodes {
        let uc_bytes = uc.bytes();
        let r = match Radix3Owned::allocate(pci, uc_bytes) {
            Ok(r) => r,
            Err(e) => {
                let _sessions_guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                let session = &mut pool.sessions[boot_claim.slot];
                let bm_clear_rc = unsafe { nv_rs_pci_bus_master(pci, false) };
                session.pci_bus_master_disable_pending = bm_clear_rc != 0;
                if session.hs_unquiesced
                    || session.boot_cancelled
                    || session.dma_retained
                    || bm_clear_rc != 0
                {
                    session.fw_radix3 = Some(radix3);
                    session.dma = Some(dma);
                    session.dma_retained = true;
                    session.booting = false;
                    boot_claim.disarm();
                } else {
                    drop(radix3);
                    let _ = dma.close_in_place();
                }
                return Err(e);
            }
        };
        let addr = r.lvl0_dma;
        (Some(r), addr, uc_bytes.len() as u64)
    } else {
        (None, 0u64, 0u64)
    };

    let shared = match SharedQueueOwned::allocate(pci, resolved_abi) {
        Ok(s) => s,
        Err(e) => {
            let _sessions_guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let session = &mut pool.sessions[boot_claim.slot];
            let bm_clear_rc = unsafe { nv_rs_pci_bus_master(pci, false) };
            session.pci_bus_master_disable_pending = bm_clear_rc != 0;
            if session.hs_unquiesced
                || session.boot_cancelled
                || session.dma_retained
                || bm_clear_rc != 0
            {
                session.ucodes_radix3 = ucodes_radix3;
                session.fw_radix3 = Some(radix3);
                session.dma = Some(dma);
                session.dma_retained = true;
                session.booting = false;
                boot_claim.disarm();
            } else {
                drop(ucodes_radix3);
                drop(radix3);
                let _ = dma.close_in_place();
            }
            return Err(e);
        }
    };

    let keep_window = {
        let _sessions_guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if !pool.is_boot_claim_active(boot_claim.slot, gpu_id, pci) {
            // Lost-device suspend cancelled this boot reservation while DMA tables were
            // being allocated. Retain every allocated DMA object fail-closed in the
            // quarantined slot, keep Bus Master cleared, and abort before starting firmware.
            let session = &mut pool.sessions[boot_claim.slot];
            boot_claim.disarm();
            session.pci = pci;
            session.shared = shared;
            session.fw_radix3 = Some(radix3);
            session.ucodes_radix3 = ucodes_radix3;
            session.dma = Some(dma);
            session.dma_retained = true;
            session.hs_unquiesced = true;
            session.boot_cancelled = true;
            session.active = false;
            session.booting = false;
            let bm_clear_rc = unsafe { nv_rs_pci_bus_master(pci, false) };
            session.pci_bus_master_disable_pending = bm_clear_rc != 0;
            return Err(-5);
        }
        let session = &mut pool.sessions[boot_claim.slot];
        boot_claim.disarm();
        session.gpu_id = gpu_id;
        session.pci = pci;
        session.pci_bus_master_disable_pending = true;
        session.family = family;
        session.fw_family = fw_family;
        session.abi = resolved_abi;
        session.fw_release = resolved_release;
        session.shared = shared;
        let radix3_lvl0 = radix3.lvl0_dma;
        session.fw_radix3 = Some(radix3);
        session.ucodes_radix3 = ucodes_radix3;
        #[cfg(not(nv_rs_edu_guest))]
        {
            session.clear_subdevices();
            ws.as_mut().legacy_objects.clear();
        }

        let boot_res = run_ga102_boot_sequence(
            lease,
            pci,
            &mut dma,
            session,
            ws.as_mut(),
            &pack,
            signature,
            radix3_lvl0,
            fwimage.len() as u64,
            ucodes_lvl0,
            ucodes_len,
        );

        // Release firmware file handles after init while keeping Radix3 DMA tables
        // mapped until `session.teardown_inner()`.
        drop(loaded_ucodes);
        drop(loaded_pack);
        drop(loaded_gsp);
        session.dma = Some(dma);
        session.booting = false;
        match boot_res {
            Ok(_seq_cmds) => {
                if pci_is_suspend_dma_revoked(pci) {
                    session.hs_unquiesced = true;
                    session.boot_cancelled = true;
                    session.active = false;
                    session.teardown_inner(false);
                    return Err(-5);
                }
                let non_wpr = if session.abi == GspAbiVersion::R620
                    && session
                        .static_info_620
                        .has_fields(sc_present::NON_WPR_HEAP_OFFSET)
                    && session.static_info_620.non_wpr_heap_offset != 0
                {
                    session.static_info_620.non_wpr_heap_offset
                } else {
                    ws.as_mut().wpr_meta.non_wpr_heap_offset
                };
                let (usable_base, usable_end) = if session.abi == GspAbiVersion::R620
                    && session
                        .static_info_620
                        .has_fields(sc_present::FB_REGION_COUNT)
                    && session.static_info_620.fb_region_count != 0
                {
                    let mut best = (0u64, 0u64);
                    let n = usize::from(session.static_info_620.fb_region_count.min(16) as u8);
                    for r in &session.static_info_620.fb_regions[..n] {
                        if r.reserved == 0 && r.limit > r.base {
                            let r_end = r.limit.saturating_add(1);
                            if r_end.saturating_sub(r.base) > best.1.saturating_sub(best.0) {
                                best = (r.base, r_end);
                            }
                        }
                    }
                    if best
                        .0
                        .checked_add(0x500_0000)
                        .is_some_and(|min_end| best.1 > min_end)
                    {
                        best
                    } else {
                        (0, non_wpr.saturating_sub(0x100_0000))
                    }
                } else {
                    (0, non_wpr.saturating_sub(0x100_0000))
                };
                let vram_top = usable_end & !0xfff;
                let video_end = vram_top.saturating_sub(0x400_0000) & !0x1f_ffff;
                #[cfg(not(nv_rs_edu_guest))]
                let limit_mb = crate::adapter_start::effective_vram_limit_mb(pci);
                #[cfg(nv_rs_edu_guest)]
                let limit_mb = 0u32;
                let client_end = if video_end > usable_base {
                    let Some(clamped_last) = nv_rs_core::mmu::vram::clamp_client_heap_last(
                        usable_base,
                        video_end - 1,
                        limit_mb,
                    ) else {
                        session.active = true;
                        session.workspace = ws.into_raw();
                        session.teardown_inner(false);
                        return Err(-28);
                    };
                    clamped_last.saturating_add(1)
                } else {
                    video_end
                };
                let raw_fb_bytes = if session.abi == GspAbiVersion::R620
                    && session.static_info_620.has_fields(sc_present::FB_LENGTH)
                    && session.static_info_620.fb_length != 0
                {
                    session.static_info_620.fb_length
                } else {
                    usable_end.max(non_wpr)
                };
                let limited_total =
                    nv_rs_core::mmu::vram::effective_vram_limit_bytes(raw_fb_bytes, limit_mb);
                let effective_total = if limited_total != 0 {
                    limited_total
                } else {
                    raw_fb_bytes
                };
                let mut bar1_blk = 0u32;
                let _ = unsafe { nv_rs_pci_read32(pci, 0x1704, &mut bar1_blk) };
                unsafe {
                    gsp_log(pci, 85, bar1_blk, (client_end >> 20) as u32);
                    gsp_log(
                        pci,
                        99,
                        (usable_base >> 12) as u32,
                        (client_end >> 12) as u32,
                    );
                }
                if level >= 9 {
                    session.active = true;
                    #[cfg(all(not(nv_rs_edu_guest), not(test)))]
                    let probe_outcome = probe_gsp_fb_topology(session, ws.as_mut());
                    #[cfg(all(not(nv_rs_edu_guest), test))]
                    let probe_outcome = TopologyProbeOutcome::Fallback;
                    if let Err(err) = session.finalize_level9_after_topology_probe(
                        usable_base,
                        client_end,
                        effective_total,
                        #[cfg(not(nv_rs_edu_guest))]
                        probe_outcome,
                    ) {
                        drop(ws);
                        session.teardown_inner(false);
                        return Err(err);
                    }
                    session.workspace = ws.into_raw();
                    session.worker_owned = is_runtime_worker;
                    Some(session.session_gen)
                } else {
                    session.workspace = ws.into_raw();
                    session.finish_diagnostic_boot_below_level9()?;
                    None
                }
            }
            Err(boot_err) => {
                if boot_err.unquiesced || pci_is_suspend_dma_revoked(pci) {
                    session.hs_unquiesced = true;
                    if pci_is_suspend_dma_revoked(pci) {
                        session.boot_cancelled = true;
                    }
                }
                session.active = false;
                session.teardown_inner(false);
                return Err(boot_err.errno);
            }
        }
    };
    if let Some(session_gen) = keep_window {
        #[cfg(all(not(nv_rs_edu_guest), not(test)))]
        {
            publish_and_park_gsp_session(pci, gpu_id, session_gen, is_runtime_worker)?;
            // Only the dedicated runtime kthread tears down the session on stop-request exit;
            // a direct diagnostic VFS open returns immediately from `nv_rs_runtime_wait_stop` and
            // leaves the session alive (`worker_owned == false`). Always take `NodeLockGuard`
            // before `GspSessionsGuard` (inside `teardown_gsp_rm_checked`), preserving the
            // DMA-retaining teardown path and propagating `-EIO` if teardown leaves the slot
            // quarantined.
            if is_runtime_worker {
                let _node_guard = NodeLockGuard::acquire();
                teardown_gsp_rm_checked(gpu_id)?;
            }
        }
        #[cfg(any(nv_rs_edu_guest, test))]
        let _ = session_gen;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) static TEST_SESSIONS_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn test_clear_sessions() {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for s in pool.sessions.iter_mut() {
        *s = LiveGspSession::empty();
    }
    pool.next_session_gen = 1;
    TEST_REVOKED_PCI.lock().unwrap().clear();
    #[cfg(not(nv_rs_edu_guest))]
    {
        for r in pool.ga10x_claims.iter_mut() {
            *r = Ga10xOwnershipRecord::empty();
        }
        pool.next_claim_gen = 1;
    }
}

#[cfg(test)]
pub(crate) fn test_set_session(slot: usize, gpu_id: u32, active: bool, dma_retained: bool) {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let sgen = pool.alloc_session_gen();
    let s = &mut pool.sessions[slot];
    *s = LiveGspSession::empty();
    s.gpu_id = gpu_id;
    s.session_gen = sgen;
    s.active = active;
    s.dma_retained = dma_retained;
}

#[cfg(test)]
pub(crate) fn test_session_gen(slot: usize) -> u64 {
    let _guard = GspSessionsGuard::acquire();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions[slot].session_gen
}

#[cfg(test)]
mod tests {
    use super::*;
    use gsp_boot_ga102::{
        boot_pack_candidates, build_r620_system_info, decode_fb_topology_reply,
        encode_fb_topology_query, gsp_boot_fw_override_bytes,
        install_validated_r620_static_config, validated_fb_size_from_cstatus, BootExecError,
        GspCallHost, FB_TOPOLOGY_V2_BYTES,
    };
    use nv_rs_core::gpu::{
        gsp_rpc::{
            cmdq_head_reg, msgq_head_reg, pack_message, pack_message_620, unpack_message,
            unpack_message_620, AllocRootPayload, ContinuationSplitter, NVDM_TYPE_RM_RPC,
            NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
        },
        nvkv::{decode_nvkv, host_arch, sc_key, si_key, NvkvItem, NvkvWriter},
    };

    const GSP_RING_BYTES: usize = (GSP_RING_PAGES as usize) * MSG_PAGE_BYTES;

    /// Pure mock BAR0 + sequencer host for unit-testing `GspRpcEngine` and `sysmem_rpc_call`.
    struct MockGspHost {
        regs: [u32; 64],
    }

    impl MockGspHost {
        fn new() -> Self {
            Self { regs: [0; 64] }
        }

        fn idx(offset: u32) -> usize {
            ((offset >> 2) & 63) as usize
        }

        fn set_reg(&mut self, offset: u32, val: u32) {
            self.regs[Self::idx(offset)] = val;
        }
    }

    impl RegisterIo for MockGspHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs[Self::idx(offset)])
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs[Self::idx(offset)] = value;
            Ok(())
        }
    }

    impl SequencerHost for MockGspHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    impl GspCallHost for MockGspHost {}

    #[allow(clippy::too_many_arguments)]
    fn push_gsp_reply(
        host: &mut MockGspHost,
        msgq: &mut [u8],
        msgq_head: &mut u32,
        abi: GspAbiVersion,
        func_id: u32,
        start_seq: u32,
        status: u32,
        payload: &[u8],
    ) {
        let max_body = match abi {
            GspAbiVersion::R620 => MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            GspAbiVersion::R580 => GSP_PACKET_MAX_RPC_BYTES,
        };
        let mut split =
            ContinuationSplitter::new(func_id, payload, start_seq, 0, max_body).unwrap();
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first = true;
        while let Some((mut hdr, chunk)) = split.next_chunk() {
            hdr.rpc_result = if first { status } else { 0 };
            hdr.rpc_result_private = 0;
            first = false;
            let (len, _) = match abi {
                GspAbiVersion::R620 => {
                    pack_message_620(&mut frame, NVDM_TYPE_RM_RPC, &hdr, chunk, false, None)
                        .unwrap()
                }
                GspAbiVersion::R580 => pack_message(&mut frame, hdr.sequence, &hdr, chunk).unwrap(),
            };
            *msgq_head =
                gsp_transport::write_ring_pages(msgq, GSP_RING_PAGES, *msgq_head, &frame[..len])
                    .unwrap();
            host.set_reg(msgq_head_reg(0).unwrap(), *msgq_head);
        }
    }

    #[test]
    fn gsp_rpc_engine_end_to_end_and_continuation_roundtrip() {
        for abi in [GspAbiVersion::R580, GspAbiVersion::R620] {
            let mut host = MockGspHost::new();
            let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
            let mut cmdq = [0u8; GSP_RING_BYTES];
            let mut msgq = [0u8; GSP_RING_BYTES];
            let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
            let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
            let mut msgq_head = 0u32;

            let root_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::ALLOC_ROOT,
                0,
                0,
                &root_reply,
            );
            let st = eng
                .alloc_root_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    0xc1d0_0001,
                    4242,
                    b"cuda",
                    abi,
                )
                .unwrap();
            assert_eq!(st, NvStatus::OK);
            assert_eq!(host.regs[MockGspHost::idx(cmdq_head_reg(0).unwrap())], 1);
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, 1);

            let (tx_rpc, tx_body) = match abi {
                GspAbiVersion::R620 => {
                    let (_, rpc, body) =
                        unpack_message_620(&cmdq[..MSG_PAGE_BYTES], false).unwrap();
                    (rpc, body)
                }
                GspAbiVersion::R580 => {
                    let (_, rpc, body) = unpack_message(&cmdq[..MSG_PAGE_BYTES]).unwrap();
                    (rpc, body)
                }
            };
            assert_eq!(tx_rpc.function, func::ALLOC_ROOT);
            assert_eq!(
                AllocRootPayload::decode(tx_body).unwrap().client,
                0xc1d0_0001
            );

            let mut mdma = MapMemoryDmaPayload {
                client: 0xc1d0_0001,
                device: 0x0001_0001,
                dma: 0x0002_0001,
                memory: 0x0003_0001,
                offset: 0,
                length: 0x10000,
                flags: 0,
                dma_offset: 0,
            };
            let mut mdma_reply = [0u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
            let mut mdma_out = mdma;
            mdma_out.dma_offset = 0x0000_7f00_1000_0000;
            mdma_out.encode(&mut mdma_reply).unwrap();
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::MAP_MEMORY_DMA,
                1,
                0,
                &mdma_reply,
            );
            let st = eng
                .map_memory_dma_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    &mut mdma,
                    abi,
                )
                .unwrap();
            assert_eq!(st, NvStatus::OK);
            assert_eq!(mdma.dma_offset, 0x0000_7f00_1000_0000);
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, 2);

            let mut big_params = [0u8; 6000];
            for (i, b) in big_params.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(13).wrapping_add(5);
            }
            let mut reply_params = big_params;
            reply_params[0] ^= 0xff;
            let hdr = RmControlHeader {
                client: 0xc1d0_0001,
                object: 0x0002_0001,
                cmd: 0x2080_0102,
                status: 0,
                params_size: big_params.len() as u32,
            };
            let mut ctrl_reply = [0u8; RM_CONTROL_HEADER_BYTES + 6000];
            let total = hdr.encode(&reply_params, &mut ctrl_reply).unwrap();
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::GSP_RM_CONTROL,
                2,
                0,
                &ctrl_reply[..total],
            );
            let st = eng
                .rm_control_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    0xc1d0_0001,
                    0x0002_0001,
                    0x2080_0102,
                    &mut big_params,
                    abi,
                )
                .unwrap();
            assert_eq!(st, NvStatus::OK);
            assert_eq!(big_params, reply_params);
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

            let unload_reply = [0u8; UNLOADING_GUEST_DRIVER_V1_BYTES];
            let unload_seq = eng.indices.next_seq;
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::UNLOADING_GUEST_DRIVER,
                unload_seq,
                0,
                &unload_reply,
            );
            let st = eng
                .unloading_guest_driver_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    false,
                    false,
                    0,
                    abi,
                )
                .unwrap();
            assert_eq!(st, NvStatus::OK);
        }
        let _ = NV_PGSP_MSGQ_TAIL_0;
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn gpu_nice_first_control_timeout_is_partial_unknown_and_channel_fw_timeout_stops() {
        use nv_rs_core::gpu_nice::{
            ChannelModeWriteResult, ComputePreemptMode, GfxPreemptMode, SchedSyncOutcome,
            TsgSchedulePolicy,
        };

        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let pol = TsgSchedulePolicy::default_normal();

        let mut errs = [0u32; 4];
        let mut err_n = 0usize;
        let (outcome, preempt_outcome, timed_out) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            true,
            false,
            |c| {
                errs[err_n] = c;
                err_n += 1;
            },
        );
        assert_eq!(outcome, SchedSyncOutcome::PartialUnknown);
        assert_eq!(
            preempt_outcome,
            nv_rs_core::gpu_nice::PreemptSyncOutcome::Rejected
        );
        assert!(timed_out);
        assert_eq!(errs[0], 0x8000_0065);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let mut msgq_head = 0u32;
        let seq_rej = eng.indices.next_seq;
        let mut rej_reply = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: NvStatus::NOT_SUPPORTED.0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut rej_reply)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            seq_rej,
            NvStatus::NOT_SUPPORTED.0,
            &rej_reply,
        );
        let (outcome_rej, _, timed_out_rej) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_rej, SchedSyncOutcome::UnchangedFailed);
        assert!(!timed_out_rej);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let seq_ch = eng.indices.next_seq;
        let mut to_reply = [0u8; RM_CONTROL_HEADER_BYTES + 32];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x20,
            cmd: nv_rs_core::gpu_nice::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
            status: 0x65,
            params_size: 32,
        }
        .encode(&[0u8; 32], &mut to_reply)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            seq_ch,
            0x65,
            &to_reply,
        );
        let tx_before = eng.indices.next_seq;
        let (gfx_res, compute_res, ch_timed_out) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert!(ch_timed_out);
        assert_eq!(gfx_res, None);
        assert_eq!(compute_res, Some(ChannelModeWriteResult::Unknown));
        assert_eq!(eng.indices.next_seq, tx_before + 1);
        let _ = (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi);

        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        let full_tail = (eng.indices.tx_head + 1) % eng.indices.ring_pages;
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, full_tail);
        let (outcome_full, _, timed_out_full) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_full, SchedSyncOutcome::UnchangedFailed);
        assert!(!timed_out_full);
        let (gfx_full, comp_full, _) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert_eq!(gfx_full, Some(ChannelModeWriteResult::Rejected));
        assert_eq!(comp_full, Some(ChannelModeWriteResult::Rejected));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        msgq_head = (eng.indices.rx_tail + 1) % eng.indices.ring_pages;
        let bad_base = (eng.indices.rx_tail as usize) * MSG_PAGE_BYTES;
        msgq[bad_base + 4..bad_base + 8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        msgq[bad_base + 0x28..bad_base + 0x2c].copy_from_slice(&0x1000u32.to_le_bytes());
        host.set_reg(msgq_head_reg(0).unwrap(), msgq_head);
        let (outcome_rx, _, _) = apply_tsg_policy_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x10,
            &pol,
            true,
            false,
            false,
            |_| {},
        );
        assert_eq!(outcome_rx, SchedSyncOutcome::PartialUnknown);
        let (gfx_rx, comp_rx, _) = apply_channel_preempt_mode_with_host(
            &mut eng,
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            abi,
            0xc1d0_0001,
            0x20,
            0x30,
            None,
            None,
            false,
            false,
            &pol,
            |_| {},
        );
        assert_eq!(gfx_rx, Some(ChannelModeWriteResult::Unknown));
        assert_eq!(comp_rx, Some(ChannelModeWriteResult::Unknown));
    }

    #[test]
    fn late_reply_from_timed_out_rpc_is_skipped_while_malformed_current_reply_fails() {
        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        let mut p1 = [0u8; 4];
        let r1 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            &mut p1,
            abi,
        );
        assert_eq!(r1, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let mut late_params = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: 0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut late_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            0,
            0,
            &late_params,
        );
        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            1,
            0,
            &cur_params,
        );

        let mut p2 = [0u8; 8];
        let r2 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p2,
            abi,
        );
        assert_eq!(r2, Ok(NvStatus::OK));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let mut p3 = [0u8; 4];
        let r3 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_PREEMPT,
            &mut p3,
            abi,
        );
        assert_eq!(r3, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let big_late = [0x5au8; 4500];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            2,
            0,
            &big_late,
        );
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            3,
            0,
            &cur_params,
        );
        let mut p4 = [0u8; 8];
        let r4 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p4,
            abi,
        );
        assert_eq!(r4, Ok(NvStatus::OK));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let bad_seq = eng.indices.next_seq;
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::ALLOC_ROOT,
            bad_seq,
            0,
            &[0u8; ALLOC_ROOT_PAYLOAD_BYTES],
        );
        let mut p5 = [0u8; 8];
        let r5 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p5,
            abi,
        );
        assert_eq!(r5, Err((NvStatus(0x25), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        let seq6 = eng.indices.next_seq;
        let big_hdr = RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: 0x2080_0102,
            status: 0,
            params_size: 4500,
        };
        let mut big_reply = [0u8; RM_CONTROL_HEADER_BYTES + 4500];
        let _ = big_hdr.encode(&[0x11u8; 4500], &mut big_reply).unwrap();
        let chunk_len = GSP_PACKET_MAX_RPC_BYTES - RPC_HEADER_BYTES;
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first_hdr = nv_rs_core::gpu::gsp_rpc::RpcHeader::request(
            func::GSP_RM_CONTROL,
            chunk_len as u32,
            seq6,
            0,
        );
        first_hdr.rpc_result = 0;
        first_hdr.rpc_result_private = 0;
        let (flen, _) = pack_message_620(
            &mut frame,
            NVDM_TYPE_RM_RPC,
            &first_hdr,
            &big_reply[..chunk_len],
            false,
            None,
        )
        .unwrap();
        msgq_head =
            gsp_transport::write_ring_pages(&mut msgq, GSP_RING_PAGES, msgq_head, &frame[..flen])
                .unwrap();
        host.set_reg(msgq_head_reg(0).unwrap(), msgq_head);
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            seq6 + 1,
            0,
            &cur_params,
        );
        let mut p6 = [0u8; 4500];
        let r6 = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            0x2080_0102,
            &mut p6,
            abi,
        );
        assert_eq!(r6, Err((NvStatus(0x25), true)));
    }

    #[test]
    fn late_reply_evicted_from_stale_ring_is_skipped_by_older_sequence() {
        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        for _ in 0..9 {
            let mut p = [0u8; 4];
            let r = eng.rm_control_staged_with_abi(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x10,
                nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
                &mut p,
                abi,
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        let mut late_params = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
            status: 0,
            params_size: 4,
        }
        .encode(&[0u8; 4], &mut late_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            0,
            0,
            &late_params,
        );

        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            9,
            0,
            &cur_params,
        );

        let mut p_cur = [0u8; 8];
        let r_cur = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p_cur,
            abi,
        );
        assert_eq!(r_cur, Ok(NvStatus::OK));
    }

    #[test]
    fn awaiting_continuation_survives_eight_subsequent_timeouts() {
        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            0,
            0,
            &[0x11u8; 32],
        );
        let r0 = eng.rpc_call_with_abi_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_buf,
            64,
            abi,
        );
        assert_eq!(r0, Err((NvStatus(0x65), true)));
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        for _ in 0..8 {
            let r = eng.rpc_call_with_abi_staged(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                func::GSP_RM_CONTROL,
                &[0u8; 16],
                &mut rx_buf,
                16,
                abi,
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::CONTINUATION_RECORD,
            1,
            0,
            &[0x22u8; 32],
        );
        let expected_reply = [0x99u8; 16];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            9,
            0,
            &expected_reply,
        );
        let r9 = eng.rpc_call_with_abi_staged(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_buf,
            16,
            abi,
        );
        assert_eq!(r9, Ok((NvStatus::OK, 16)));
        assert_eq!(&rx_buf[..16], &expected_reply);
    }

    #[test]
    fn legacy_object_table_removes_descendant_tsg_and_subdevice_on_parent_free() {
        let mut tbl = LegacyObjectTable::<32>::new();
        let client_a = 0xc1d0_0001;
        let client_b = 0xc1d0_0002;

        tbl.record(client_a, client_a, 0x8001, 0x0080);
        tbl.record(client_a, 0x8001, 0x2080, 0x2080);
        tbl.record(client_a, 0x8001, 0xa001, 0xa06c);
        tbl.record(client_a, 0xa001, 0xc501, 0xc56f);
        tbl.record(client_a, 0xc501, 0xc5c1, 0xc5c0);

        tbl.record(client_a, client_a, 0x8002, 0x0080);
        tbl.record(client_a, 0x8002, 0xa002, 0xa06c);
        tbl.record(client_b, client_b, 0x8001, 0x0080);
        tbl.record(client_b, 0x8001, 0x2080, 0x2080);

        let mut removed = [0u32; 8];
        let mut n = 0usize;
        tbl.remove_subtree(client_a, 0x8001, |obj, _| {
            removed[n] = obj;
            n += 1;
        });
        assert_eq!(n, 5);
        for expected in [0x8001, 0x2080, 0xa001, 0xc501, 0xc5c1] {
            assert!(removed[..n].contains(&expected));
        }

        let mut sib_removed = [0u32; 4];
        let mut sn = 0usize;
        tbl.remove_subtree(client_a, 0x8002, |obj, _| {
            sib_removed[sn] = obj;
            sn += 1;
        });
        assert_eq!(&sib_removed[..sn], &[0x8002, 0xa002]);

        let mut b_removed = [0u32; 4];
        let mut bn = 0usize;
        tbl.remove_subtree(client_b, 0x2080, |obj, _| {
            b_removed[bn] = obj;
            bn += 1;
        });
        assert_eq!(&b_removed[..bn], &[0x2080]);
    }

    #[test]
    fn evicted_multipart_late_reply_and_continuations_are_discarded() {
        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        for _ in 0..9 {
            let mut p = [0u8; 4];
            let r = eng.rm_control_staged_with_abi(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x10,
                nv_rs_core::gpu_nice::CMD_TSG_SET_INTERLEAVE_LEVEL,
                &mut p,
                abi,
            );
            assert_eq!(r, Err((NvStatus(0x65), true)));
            host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        }

        let big_late = [0x5au8; 4500];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            0,
            0,
            &big_late,
        );
        let mut cur_params = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x10,
            cmd: nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            status: 0,
            params_size: 8,
        }
        .encode(&1024u64.to_le_bytes(), &mut cur_params)
        .unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            abi,
            func::GSP_RM_CONTROL,
            9,
            0,
            &cur_params,
        );

        let mut p_cur = [0u8; 8];
        let r_cur = eng.rm_control_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x10,
            nv_rs_core::gpu_nice::CMD_TSG_SET_TIMESLICE,
            &mut p_cur,
            abi,
        );
        assert_eq!(r_cur, Ok(NvStatus::OK));
        assert_eq!(u64::from_le_bytes(p_cur), 1024);
    }

    #[test]
    fn legacy_object_table_capacity_and_for_each_subtree() {
        let mut tbl = LegacyObjectTable::<4>::new();
        let client = 0xc1d0_0010;
        assert!(tbl.has_slot_for(client, 0x8001));
        assert!(tbl.record(client, client, 0x8001, 0x0080));
        assert!(tbl.record(client, 0x8001, 0xa001, 0xa06c));
        assert!(tbl.record(client, 0xa001, 0xc501, 0xc56f));
        assert!(tbl.record(client, 0xc501, 0xc5c1, 0xc5c0));
        assert!(!tbl.has_slot_for(client, 0x9999));
        assert!(!tbl.record(client, 0x8001, 0x9999, 0xa06c));
        assert!(tbl.has_slot_for(client, 0xa001));
        assert!(tbl.record(client, 0x8001, 0xa001, 0xa06c));

        let mut visited = [0u32; 4];
        let mut vn = 0usize;
        tbl.for_each_subtree(client, 0x8001, |obj, _| {
            visited[vn] = obj;
            vn += 1;
        });
        assert_eq!(vn, 4);
        for expected in [0x8001, 0xa001, 0xc501, 0xc5c1] {
            assert!(visited[..vn].contains(&expected));
        }

        let mut leaf_removed = [0u32; 4];
        let mut ln = 0usize;
        tbl.remove_subtree(client, 0xc5c1, |obj, _| {
            leaf_removed[ln] = obj;
            ln += 1;
        });
        assert_eq!(&leaf_removed[..ln], &[0xc5c1]);
        assert!(tbl.has_slot_for(client, 0x9999));
    }

    #[test]
    fn rm_free_staged_distinguishes_unpublished_vs_published_timeout() {
        let abi = GspAbiVersion::R620;
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 2);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];

        let full_tail = (eng.indices.tx_head + 1) % eng.indices.ring_pages;
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, full_tail);
        let res_unpub = eng.rm_free_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x8001,
            abi,
        );
        assert_eq!(res_unpub, Err((NvStatus(0x1a), false)));

        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);
        let res_pub_to = eng.rm_free_staged_with_abi(
            &mut host,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            &mut tx_buf,
            &mut rx_buf,
            0xc1d0_0001,
            0x8001,
            abi,
        );
        assert_eq!(res_pub_to, Err((NvStatus(0x65), true)));
    }

    #[test]
    fn gsp_rpc_engine_discards_stale_timed_out_reply_and_accepts_current_reply() {
        for abi in [GspAbiVersion::R580, GspAbiVersion::R620] {
            let mut host = MockGspHost::new();
            let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
            let mut cmdq = [0u8; GSP_RING_BYTES];
            let mut msgq = [0u8; GSP_RING_BYTES];
            let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut tx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
            let mut rx_buf = std::vec![0u8; GSP_MAX_RPC_PAYLOAD];
            let mut msgq_head = 0u32;

            let err = eng
                .alloc_root_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    0xc1d0_0001,
                    4242,
                    b"cuda",
                    abi,
                )
                .unwrap_err();
            assert_eq!(err, NvStatus(0x65));

            let stale_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::ALLOC_ROOT,
                0,
                0,
                &stale_reply,
            );
            let cur_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
            push_gsp_reply(
                &mut host,
                &mut msgq,
                &mut msgq_head,
                abi,
                func::ALLOC_ROOT,
                1,
                0,
                &cur_reply,
            );
            let st = eng
                .alloc_root_with_abi(
                    &mut host,
                    &mut cmdq,
                    &mut msgq,
                    &mut scratch,
                    &mut tx_buf,
                    &mut rx_buf,
                    0xc1d0_0002,
                    4243,
                    b"cuda",
                    abi,
                )
                .unwrap();
            assert_eq!(st, NvStatus::OK);
        }
    }

    fn init_sysmem_statq_620(
        shared: &mut [u8],
        queue: &mut SysmemGspQueue,
        host: &mut MockGspHost,
    ) {
        use nv_rs_core::gpu::gsp_msgq::{GSP_STATQ_BYTES_620, GSP_STATQ_OFFSET, MSGQ_ENTRY_OFF};
        queue.init_cmdq_620(shared, host).unwrap();
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 0);
        shared[GSP_STATQ_OFFSET..GSP_STATQ_OFFSET + 2].copy_from_slice(&2u16.to_le_bytes());
        shared[GSP_STATQ_OFFSET + 2..GSP_STATQ_OFFSET + 4].copy_from_slice(&0u16.to_le_bytes());
        wr_u32_le(shared, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES_620 as u32);
        wr_u32_le(shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        wr_u32_le(shared, GSP_STATQ_OFFSET + 12, 127);
        wr_u32_le(shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(queue.try_link_statq_620(shared, host).unwrap());
    }

    fn push_sysmem_statq_packet_620(
        shared: &mut [u8],
        host: &mut MockGspHost,
        statq_head: &mut u32,
        hdr: &nv_rs_core::gpu::gsp_rpc::RpcHeader,
        payload: &[u8],
    ) {
        use nv_rs_core::gpu::gsp_msgq::{GSP_STATQ_OFFSET, MSGQ_ENTRY_OFF};
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let (len, _) =
            pack_message_620(&mut frame, NVDM_TYPE_RM_RPC, hdr, payload, false, None).unwrap();
        let slot = (*statq_head % 127) as usize;
        let dst = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + slot * MSG_PAGE_BYTES;
        shared[dst..dst + len].copy_from_slice(&frame[..len]);
        *statq_head = statq_head.wrapping_add(1);
        host.set_reg(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_HEAD_0, *statq_head);
    }

    #[test]
    fn sysmem_rpc_call_tracked_discards_late_multipart_reply_and_rejects_malformed_cont() {
        use nv_rs_core::gpu::gsp_msgq::GSP_SHARED_QUEUE_BYTES_620;
        use nv_rs_core::gpu::gsp_rpc::RpcHeader;

        let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut nvdm_buf = std::vec![0u8; GSP_SCRATCH_BYTES];
        let mut rx_out = std::vec![0u8; 4096];
        let mut host = MockGspHost::new();
        let mut queue = SysmemGspQueue::new();
        init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut host);
        let mut statq_head = 0u32;

        queue.tx_seq = 2;
        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let timeout_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::GSP_RM_CONTROL,
            &[0u8; 16],
            &mut rx_out,
            64,
            1,
        );
        assert_eq!(timeout_res, Err((NvStatus(0x65), true)));
        assert_eq!(queue.tx_seq, 3);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);

        let mut late_p = RpcHeader::request(func::GSP_RM_CONTROL, 32, 2, 0);
        late_p.rpc_result = 0;
        let mut late_c = RpcHeader::request(func::CONTINUATION_RECORD, 32, 3, 0);
        late_c.rpc_result = 0;
        let mut cur_p = RpcHeader::request(func::FREE, 16, 3, 0);
        cur_p.rpc_result = 0;
        let mut cur_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 4, 0);
        cur_c.rpc_result = 0;
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &late_p,
            &[0xaa; 32],
        );
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &late_c,
            &[0xbb; 32],
        );
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &cur_p,
            &[0x11; 16],
        );
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &cur_c,
            &[0x22; 16],
        );

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let ok_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(ok_res, Ok((NvStatus::OK, 32)));
        assert_eq!(&rx_out[..16], &[0x11; 16]);
        assert_eq!(&rx_out[16..32], &[0x22; 16]);

        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);
        let mut cur_p2 = RpcHeader::request(func::FREE, 16, 4, 0);
        cur_p2.rpc_result = 0;
        let mut bad_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 6, 0);
        bad_c.rpc_result = 0;
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &cur_p2,
            &[0x33; 16],
        );
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &bad_c,
            &[0x44; 16],
        );

        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let bad_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(bad_res, Err((NvStatus(0x25), true)));

        host.set_reg(NV_PGSP_CMDQ_TAIL_0, queue.tx_write_ptr);
        let mut stray_c = RpcHeader::request(func::CONTINUATION_RECORD, 16, 5, 0);
        stray_c.rpc_result = 0;
        push_sysmem_statq_packet_620(
            &mut shared_buf,
            &mut host,
            &mut statq_head,
            &stray_c,
            &[0x55; 16],
        );
        let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
        let stray_res = sysmem_rpc_call_tracked(
            GspAbiVersion::R620,
            &mut queue,
            &mut shared,
            &mut host,
            &mut scratch,
            &mut nvdm_buf,
            func::FREE,
            &[0u8; 16],
            &mut rx_out,
            32,
            16,
        );
        assert_eq!(stray_res, Err((NvStatus(0x25), true)));
    }

    #[test]
    fn gsp_session_queries_and_teardown_release_guard_cleanly() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        assert!(!has_active_session(0x0007_0000));
        assert!(!any_active_session());
        assert!(!any_dma_retained_session());
        assert!(!has_session_for(0x0007_0000));
        teardown_gsp_rm(0x0007_0000);
        teardown_all_gsp_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        {
            assert_eq!(subdevice_of_for_gpu(0xc1d0_0001, 0x0007_0000), None);
            assert!(!is_live_subdevice(0xc1d0_0001, 0x0007_0000, 0x2080));
            remove_client_tracking(0xc1d0_0001);
        }
        assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn teardown_gsp_rm_retries_dma_retained_session_for_gpu_id() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0007_0000;

        test_set_session(0, GPU_A, false, true);
        assert!(gpu_has_dma_retained(GPU_A));
        assert!(any_dma_retained_session());

        // Per-GPU teardown retry finds the `dma_retained` session (even with `active == false`)
        // and clears `dma_retained` once quiescence succeeds (null pci/dma, !hs_unquiesced).
        teardown_gsp_rm(GPU_A);
        assert!(!gpu_has_dma_retained(GPU_A));
        assert!(!any_dma_retained_session());

        test_clear_sessions();
    }

    #[test]
    fn unquiesced_hs_falcon_error_retains_dma_and_slot_fail_closed() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0009_0000;

        // Verify `#664`/`#703` error classification into BootExecError.
        let q = BootExecError::from_hs(HsFalconExecError::Quiesced(NvStatus(0x65)));
        assert_eq!(q.errno, -110);
        assert!(!q.unquiesced);

        let inv = BootExecError::from_hs(HsFalconExecError::InvalidInput(
            NvStatus::INVALID_ARGUMENT,
        ));
        assert_eq!(inv.errno, -22);
        assert!(!inv.unquiesced);

        let unq = BootExecError::from_hs(HsFalconExecError::Unquiesced {
            exec_err: NvStatus(0x65),
            cleanup_err: NvStatus(0x55),
            engine_quiesced: false,
            transcfg_restored: false,
        });
        assert_eq!(unq.errno, -5);
        assert!(unq.unquiesced);

        // Once a session latches `hs_unquiesced = true`, teardown MUST fail closed:
        // `dma_retained` stays true, `gpu_id` stays occupied, and `claim_boot_slot(GPU_A)`
        // returns `-EBUSY` (-16) instead of reusing the slot.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.active = false;
            s.hs_unquiesced = true;
            s.teardown();
            assert!(s.dma_retained);
            assert!(s.hs_unquiesced);
            assert_eq!(s.gpu_id, GPU_A);
            assert_eq!(pool.claim_boot_slot(ptr::null_mut(), GPU_A).err(), Some(-16));
        }
        assert!(gpu_has_dma_retained(GPU_A));
        assert!(any_dma_retained_session());

        test_clear_sessions();
    }

    #[test]
    fn r620_system_info_populates_all_explicit_fields_and_static_config_validates_for_install() {
        let pci_info = NvRsGspPciInfo {
            bar0_phys: 0xf600_0000,
            bar1_phys: 0x40_0000_0000,
            bar2_phys: 0x44_0000_0000,
            max_user_va: 0x7fff_ffff_f000,
            host_page_size: 4096,
            domain: 0,
            vendor_id: 0x10de,
            device_id: 0x2504,
            subvendor_id: 0x1462,
            subdevice_id: 0x397d,
            bus: 1,
            device: 0,
            function: 0,
            revision_id: 0xa1,
            is_primary: 1,
            pad: [0; 3],
        };
        let extra = Ga10xExtraPciInfo {
            gpu_phys_io_addr: 0xe000,
            flr_supported: true,
            bar0_64b_supported: false,
            hypervisor_type: 4,
        };
        let si = build_r620_system_info(
            &pci_info,
            &extra,
            GspFirmwareChipFamily::Ga10x,
            GspFwRelease::V620_73_04,
            0x1_0000_0000,
            true,
            true,
            false,
            false,
        );
        let mut tx = std::vec![0u8; 4096];
        let n = si.encode_nvkv(&mut tx).unwrap();

        let mut seen_io = None;
        let mut seen_arch = None;
        let mut seen_mirror = [0u32; 2];
        let mut seen_pcie_flags = None;
        let mut seen_hyp = None;
        decode_nvkv(&tx[..n], |_, key, item| {
            match (key, item) {
                (si_key::GPU_PHYS_IO_ADDR, NvkvItem::U64(v)) => seen_io = Some(v),
                (si_key::HOST_ARCH, NvkvItem::U32(v)) => seen_arch = Some(v),
                (si_key::PCI_CONFIG_MIRROR_BASE, NvkvItem::U32(v)) => seen_mirror[0] = v,
                (si_key::PCI_CONFIG_MIRROR_SIZE, NvkvItem::U32(v)) => seen_mirror[1] = v,
                (si_key::PCIE_FLAGS, NvkvItem::U64(v)) => seen_pcie_flags = Some(v),
                (si_key::HYPERVISOR_TYPE, NvkvItem::U32(v)) => seen_hyp = Some(v),
                _ => {}
            }
            true
        })
        .unwrap();
        assert_eq!(seen_io, Some(0xe000));
        assert_eq!(
            seen_arch,
            Some(if cfg!(target_arch = "aarch64") {
                host_arch::AARCH64
            } else {
                host_arch::X86_64
            })
        );
        assert_eq!(seen_mirror, [0x0008_8000, 0x0000_1000]);
        assert_eq!(seen_pcie_flags, Some(1u64 << 1)); // FLR only, 64B BAR0 false
        assert_eq!(seen_hyp, Some(4));

        // Blackwell uses (0, 0) PCI config mirror window.
        let si_gb = build_r620_system_info(
            &pci_info,
            &extra,
            GspFirmwareChipFamily::Gb20x,
            GspFwRelease::V620_85_02,
            0,
            false,
            false,
            false,
            false,
        );
        assert_eq!(si_gb.pci_config_mirror_base, 0);
        assert_eq!(si_gb.pci_config_mirror_size, 0);

        // Incomplete R620 static config MUST be rejected by `validate_for_install()`
        // without clobbering existing `dst_620` / `dst_common`.
        let mut sparse = [0u8; 256];
        let ns = {
            let mut w = NvkvWriter::new(&mut sparse);
            w.set_seq64(0, sc_key::FB_LENGTH, &[12u64 << 30]).unwrap();
            w.bytes_written()
        };
        let mut staging = R620GspStaticConfig::empty();
        let mut live_620 = R620GspStaticConfig::empty();
        let mut live_common = GspStaticInfo::empty();
        live_620.fb_length = 0xdead_beef;
        live_common.gpu_uuid = [0xaa; 16];
        assert!(install_validated_r620_static_config(
            &sparse[..ns],
            &mut staging,
            &mut live_620,
            &mut live_common,
        )
        .is_err());
        assert_eq!(live_620.fb_length, 0xdead_beef);
        assert_eq!(live_common.gpu_uuid, [0xaa; 16]);

        // Complete R620 static config passes `validate_for_install()` and installs cleanly.
        let mut full = [0u8; 512];
        let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let nf = {
            let mut w = NvkvWriter::new(&mut full);
            w.set_array8(0, sc_key::GPU_GID_SHA1, &uuid).unwrap();
            w.set_string8(0, sc_key::GPU_NAME_STRING, b"NVIDIA GeForce RTX 3060")
                .unwrap();
            w.set_string8(0, sc_key::GPU_SHORT_NAME_STRING, b"GA106")
                .unwrap();
            w.set_imm32(0, sc_key::CHIP_SUB_REV, 2).unwrap();
            w.set_seq64(0, sc_key::FB_LENGTH, &[12u64 << 30]).unwrap();
            w.set_imm32(0, sc_key::INTERNAL_CLIENT_HANDLE, 0xc1d0_0001)
                .unwrap();
            w.set_imm32(0, sc_key::INTERNAL_DEVICE_HANDLE, 0x0080_0001)
                .unwrap();
            w.set_imm32(0, sc_key::INTERNAL_SUBDEVICE_HANDLE, 0x2080_0001)
                .unwrap();
            w.set_imm32(0, sc_key::FB_REGION_COUNT, 1).unwrap();
            w.set_seq64(0, sc_key::FB_REGION_BASE, &[0, (12u64 << 30) - 1, 0])
                .unwrap();
            w.bytes_written()
        };
        install_validated_r620_static_config(
            &full[..nf],
            &mut staging,
            &mut live_620,
            &mut live_common,
        )
        .unwrap();
        assert_eq!(live_620.fb_length, 12u64 << 30);
        assert_eq!(live_common.gpu_uuid, uuid);
        assert_eq!(&live_common.gpu_name[..24], b"NVIDIA GeForce RTX 3060\0");
        assert_eq!(&live_common.gpu_short_name[..6], b"GA106\0");
        assert_eq!(live_common.chip_sub_rev, 2);
        assert_eq!(live_common.internal_client, 0xc1d0_0001);
    }

    #[test]
    fn fb_topology_query_and_decode_populates_lts_count() {
        let mut buf = std::vec![0u8; FB_TOPOLOGY_V2_BYTES];
        assert!(encode_fb_topology_query(&mut buf));
        assert_eq!(rd_u32_le(&buf, 0), 8);
        // Verify index 6 is NV2080_CTRL_FB_INFO_INDEX_LTS_COUNT (0x23).
        assert_eq!(rd_u32_le(&buf, 4 + 6 * 8), 0x23);

        // Simulate GSP-RM response values for GA106 (192-bit, GDDR6, 3 FBP, 6 LTC, 24 LTS, 3 MiB L2).
        wr_u32_le(&mut buf, 8, 3); // FBP_COUNT
        wr_u32_le(&mut buf, 16, 192); // BUS_WIDTH
        wr_u32_le(&mut buf, 24, 16); // RAM_TYPE
        wr_u32_le(&mut buf, 32, 0x7); // FBP_MASK
        wr_u32_le(&mut buf, 40, 3 * 1024 * 1024); // L2CACHE_SIZE
        wr_u32_le(&mut buf, 48, 6); // LTC_COUNT
        wr_u32_le(&mut buf, 56, 24); // LTS_COUNT
        wr_u32_le(&mut buf, 64, 0x3f); // LTC_MASK

        let topo = decode_fb_topology_reply(&buf, Some(0x1000)).unwrap();
        assert_eq!(topo.fbp_count, 3);
        assert_eq!(topo.bus_width, 192);
        assert_eq!(topo.ram_type, 16);
        assert_eq!(topo.fbp_mask, 0x7);
        assert_eq!(topo.l2_size, 3 * 1024 * 1024);
        assert_eq!(topo.ltc_count, 6);
        assert_eq!(topo.lts_count, 24);
        assert_eq!(topo.ltc_mask, 0x3f);
        assert_eq!(topo.bank_swizzle_alignment, Some(0x1000));
    }

    #[test]
    fn boot_fw_override_sanitizes_and_bounds_path() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        set_gsp_boot_fw_override(b"nvidia/nvdriver/ga102_boot.fw\0ignored");
        assert_eq!(
            gsp_boot_fw_override_bytes(),
            b"nvidia/nvdriver/ga102_boot.fw"
        );
        let long = [b'x'; 300];
        set_gsp_boot_fw_override(&long);
        assert_eq!(gsp_boot_fw_override_bytes().len(), 255);
        set_gsp_boot_fw_override(b"");
        assert!(gsp_boot_fw_override_bytes().is_empty());
    }

    #[test]
    fn reset_queue_in_place_restores_fresh_uninitialized_queue_state() {
        use nv_rs_core::gpu::gsp_msgq::GSP_SHARED_QUEUE_BYTES_620;

        let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut host = MockGspHost::new();
        let mut session = LiveGspSession::empty();
        // Establish non-None private protocol-gate fields (`cmdq_proto`, `statq_proto`).
        init_sysmem_statq_620(&mut shared_buf, &mut session.queue, &mut host);
        session.queue.cmdq_off = 0x1000;
        session.queue.statq_off = 0x2000;
        session.queue.cmdq_count = 7;
        session.queue.statq_count = 9;
        session.queue.statq_entry_off = 0x400;
        session.queue.statq_rx_hdr_off = 0x800;
        session.queue.statq_swap_rx = false;
        session.queue.statq_linked = true;
        session.queue.cmdq_inited = true;
        session.queue.tx_write_ptr = 11;
        session.queue.tx_read_ptr = 12;
        session.queue.rx_write_ptr = 13;
        session.queue.rx_read_ptr = 14;
        session.queue.tx_seq = 15;
        session.queue.rx_seq = 16;
        session.queue.gmc_seq = 17;
        session.queue.tx_broken = true;
        session.queue.rx_broken = true;
        for seq in 0u32..10 {
            session
                .queue
                .record_stale_request(func::FREE, seq * 2, seq * 2 + 1, true);
        }

        session.reset_queue_in_place();
        assert_eq!(session.queue, SysmemGspQueue::new());
        assert!(!session.queue.cmdq_inited);
    }

    #[test]
    fn boot_pack_candidates_restricts_ga102_pack_to_ga10x_and_rejects_fmc_families() {
        assert!(boot_pack_candidates(GspFirmwareChipFamily::Ga10x)
            .iter()
            .any(|c| *c == b"nvidia/nvdriver/ga102_boot.fw\0"));
        assert!(boot_pack_candidates(GspFirmwareChipFamily::Tu10x)
            .iter()
            .any(|c| *c == b"nvidia/nvdriver/tu102_boot.fw\0"));
        assert!(boot_pack_candidates(GspFirmwareChipFamily::Tu11x)
            .iter()
            .any(|c| *c == b"nvidia/nvdriver/tu116_boot.fw\0"));
        assert!(boot_pack_candidates(GspFirmwareChipFamily::Ga100)
            .iter()
            .any(|c| *c == b"nvidia/nvdriver/ga100_boot.fw\0"));
        assert!(boot_pack_candidates(GspFirmwareChipFamily::Ad10x)
            .iter()
            .any(|c| *c == b"nvidia/nvdriver/ad102_boot.fw\0"));
        for fmc in [
            GspFirmwareChipFamily::Null,
            GspFirmwareChipFamily::Gh100,
            GspFirmwareChipFamily::Gb10x,
            GspFirmwareChipFamily::Gb20x,
            GspFirmwareChipFamily::Gb10y,
            GspFirmwareChipFamily::Gb20y,
        ] {
            assert!(
                boot_pack_candidates(fmc).is_empty(),
                "FMC/Null family {fmc:?} must not fall through to ga102_boot.fw"
            );
        }
    }

    #[test]
    fn validated_fb_size_from_cstatus_propagates_read_error_and_rejects_small_fb() {
        assert_eq!(validated_fb_size_from_cstatus(Err(-19)), Err(-19));
        assert_eq!(validated_fb_size_from_cstatus(Ok(0)), Err(-22));
        // 32 MiB (< 64 MiB minimum: lower_mag=32, lower_scale=0 -> 0x200) must fail with -EINVAL.
        assert_eq!(validated_fb_size_from_cstatus(Ok(0x0000_0200)), Err(-22));
        // 8 GiB (lower_mag=32, lower_scale=8 -> 0x208) and 12 GiB (0x308) decode cleanly.
        assert_eq!(
            validated_fb_size_from_cstatus(Ok(0x0000_0208)),
            Ok(8u64 << 30)
        );
        assert_eq!(
            validated_fb_size_from_cstatus(Ok(0x0000_0308)),
            Ok(12u64 << 30)
        );
    }

    #[test]
    fn sec2_teardown_confirmed_requires_gsp_reset_zero_mailbox0_and_checked_clear_wpr2() {
        assert!(LiveGspSession::sec2_teardown_confirmed(
            true,
            Some(0),
            Ok(0)
        ));
        // Low bits [3:0] of WPR2_ADDR_HI are flags; bits [31:4] must be zero.
        assert!(LiveGspSession::sec2_teardown_confirmed(
            true,
            Some(0),
            Ok(0x0000_000f)
        ));
        assert!(!LiveGspSession::sec2_teardown_confirmed(
            false,
            Some(0),
            Ok(0)
        ));
        assert!(!LiveGspSession::sec2_teardown_confirmed(
            true,
            Some(1),
            Ok(0)
        ));
        assert!(!LiveGspSession::sec2_teardown_confirmed(true, None, Ok(0)));
        assert!(!LiveGspSession::sec2_teardown_confirmed(
            true,
            Some(0),
            Ok(0x0000_0010)
        ));
        assert!(!LiveGspSession::sec2_teardown_confirmed(
            true,
            Some(0),
            Err(NvStatus(0x40))
        ));
    }

    #[test]
    fn sysmem_rpc_call_tracked_bounds_receive_wait_on_unrelated_event_flood() {
        use nv_rs_core::gpu::gsp_msgq::{
            GSP_SHARED_QUEUE_BYTES, GSP_SHARED_QUEUE_BYTES_620, GSP_STATQ_OFFSET,
        };
        use nv_rs_core::gpu::gsp_rpc::RpcHeader;

        // 1) R620: flood status queue with more unrelated events than `max_polls` (never empty).
        {
            let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
            let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut nvdm_buf = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut rx_out = std::vec![0u8; 4096];
            let mut host = MockGspHost::new();
            let mut queue = SysmemGspQueue::new();
            init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut host);
            let mut statq_head = 0u32;
            for i in 0..12u32 {
                let ev = RpcHeader::request(event::FIRST_EVENT + 1, 0, i, 0);
                push_sysmem_statq_packet_620(&mut shared_buf, &mut host, &mut statq_head, &ev, &[]);
            }
            let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
            let res = sysmem_rpc_call_tracked(
                GspAbiVersion::R620,
                &mut queue,
                &mut shared,
                &mut host,
                &mut scratch,
                &mut nvdm_buf,
                func::FREE,
                &[0u8; 16],
                &mut rx_out,
                32,
                5,
            );
            assert_eq!(res, Err((NvStatus(0x65), true)));
            // Consumed exactly 5 occupied events and entered stale-request path.
            assert_eq!(queue.rx_read_ptr, 5);
        }

        // 2) R580: flood status queue with more unrelated events than `max_polls` (never empty).
        {
            use nv_rs_core::gpu::gsp_msgq::{
                GSP_STATQ_BYTES, MSGQ_ENTRY_OFF, MSGQ_FLAGS_SWAP_RX, MSGQ_MSG_COUNT,
                MSGQ_RX_HDR_OFF,
            };
            let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES];
            let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut nvdm_buf = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut rx_out = std::vec![0u8; 4096];
            let mut host = MockGspHost::new();
            let mut queue = SysmemGspQueue::new();
            queue.init_cmdq(&mut shared_buf).unwrap();
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET, 0);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES as u32);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 12, MSGQ_MSG_COUNT);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 16, 12); // 12 pending event pages
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 20, MSGQ_FLAGS_SWAP_RX);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 24, MSGQ_RX_HDR_OFF as u32);
            wr_u32_le(&mut shared_buf, GSP_STATQ_OFFSET + 28, MSGQ_ENTRY_OFF as u32);
            assert!(queue.try_link_statq(&shared_buf).unwrap());
            for i in 0..12u32 {
                let ev = RpcHeader::request(event::FIRST_EVENT + 1, 0, i, 0);
                let mut frame = [0u8; MSG_PAGE_BYTES];
                let (len, _) = pack_message(&mut frame, i, &ev, &[]).unwrap();
                let dst = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + (i as usize) * MSG_PAGE_BYTES;
                shared_buf[dst..dst + len].copy_from_slice(&frame[..len]);
            }
            let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
            let res = sysmem_rpc_call_tracked(
                GspAbiVersion::R580,
                &mut queue,
                &mut shared,
                &mut host,
                &mut scratch,
                &mut nvdm_buf,
                func::FREE,
                &[0u8; 16],
                &mut rx_out,
                32,
                5,
            );
            assert_eq!(res, Err((NvStatus(0x65), true)));
            assert_eq!(queue.rx_read_ptr, 5);
        }

        // 3) Unquiesced host rejects publication before touching the queue.
        {
            struct UnquiescedHost(MockGspHost);
            impl RegisterIo for UnquiescedHost {
                fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                    self.0.read32(offset)
                }
                fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                    self.0.write32(offset, value)
                }
            }
            impl SequencerHost for UnquiescedHost {
                fn delay_us(&mut self, _us: u32) {}
                fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
                    Ok(())
                }
            }
            impl GspCallHost for UnquiescedHost {
                fn is_unquiesced(&self) -> bool {
                    true
                }
            }
            let mut shared_buf = std::vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
            let mut scratch = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut nvdm_buf = std::vec![0u8; GSP_SCRATCH_BYTES];
            let mut rx_out = std::vec![0u8; 4096];
            let mut mock = MockGspHost::new();
            let mut queue = SysmemGspQueue::new();
            init_sysmem_statq_620(&mut shared_buf, &mut queue, &mut mock);
            let mut host = UnquiescedHost(mock);
            let mut shared = SharedQueueOwned::from_test_slice(&mut shared_buf);
            let res = sysmem_rpc_call_tracked(
                GspAbiVersion::R620,
                &mut queue,
                &mut shared,
                &mut host,
                &mut scratch,
                &mut nvdm_buf,
                func::FREE,
                &[0u8; 16],
                &mut rx_out,
                32,
                5,
            );
            assert_eq!(res, Err((NvStatus(0x40), false)));
            assert_eq!(queue.tx_write_ptr, 0);
        }
    }

    #[test]
    fn boot_slot_claim_prevents_concurrent_boot_and_ga10x_fallback_over_retained_slot() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x000a_0000;

        // Claiming a boot slot sets `booting = true` and rejects concurrent native claims and
        // GA10x fallback reservations.
        {
            let claim = BootSlotClaim::acquire(GPU_A).expect("first boot claim succeeds");
            assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
            #[cfg(not(nv_rs_edu_guest))]
            assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));

            // Dropping an armed claim releases the slot cleanly so a subsequent fallback succeeds.
            drop(claim);
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            let fb = Ga10xFallbackClaim::acquire(GPU_A).expect("uncontended GA10x claim succeeds");
            // While GA10x reservation is held during boot, concurrent native boot AND concurrent
            // GA10x fallback both fail with -EBUSY (-16).
            assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
            assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));
            // Clean failure (no live/quarantined GA10x slot) releases the reservation.
            fb.finish();
        }

        // Active native session rejects concurrent boot claim and GA10x fallback without tearing
        // down the active session.
        test_set_session(0, GPU_A, true, false);
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        assert!(has_session_for(GPU_A));
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));

        // Retained DMA native session whose teardown retry still cannot clear DMA rejects GA10x
        // fallback with -EBUSY (-16) and never admits `ga10x::open` over retained DMA.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.dma_retained = true;
            s.sysmem_flush_programmed = true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));

        test_clear_sessions();
    }

    #[test]
    fn inactive_fallback_teardown_requires_confirmed_wpr2_clear() {
        struct FallbackWpr2Host {
            wpr2_hi: Result<u32, NvStatus>,
            fail_sec2_reset: bool,
            saw_wpr2_read: bool,
        }
        impl RegisterIo for FallbackWpr2Host {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI {
                    self.saw_wpr2_read = true;
                    return self.wpr2_hi;
                }
                if self.fail_sec2_reset
                    && offset >= FalconRegs::GA102_SEC2.reg_base
                    && offset < FalconRegs::GA102_SEC2.reg_base + 0x1000
                {
                    return Err(NvStatus(0x55));
                }
                Ok(0)
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }

        // Pure predicate checks: requires both resets AND a successful read with `(val >> 4) == 0`.
        assert!(LiveGspSession::fallback_teardown_confirmed(
            true,
            true,
            Ok(0)
        ));
        assert!(LiveGspSession::fallback_teardown_confirmed(
            true,
            true,
            Ok(0xf)
        ));
        assert!(!LiveGspSession::fallback_teardown_confirmed(
            true,
            true,
            Ok(0x10)
        ));
        assert!(!LiveGspSession::fallback_teardown_confirmed(
            true,
            true,
            Ok(u32::MAX)
        ));
        assert!(!LiveGspSession::fallback_teardown_confirmed(
            true,
            true,
            Err(NvStatus(0x55))
        ));
        assert!(!LiveGspSession::fallback_teardown_confirmed(
            false,
            true,
            Ok(0)
        ));
        assert!(!LiveGspSession::fallback_teardown_confirmed(
            true,
            false,
            Ok(0)
        ));

        // Even when both GSP and SEC2 falcon resets succeed, non-zero WPR2_ADDR_HI with no
        // `booter_unload_params` must NOT confirm teardown (do not assume falcon resets clear WPR2).
        let mut host_nonzero = FallbackWpr2Host {
            wpr2_hi: Ok(0x0012_3450),
            fail_sec2_reset: false,
            saw_wpr2_read: false,
        };
        let out_nz = LiveGspSession::run_fallback_engine_teardown(
            &mut host_nonzero,
            None,
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(host_nonzero.saw_wpr2_read);
        assert!(!out_nz.confirmed);
        assert!(!out_nz.hs_unquiesced);
        assert_eq!(out_nz.whi_log, 0x0001_2345);

        // Failed WPR2_ADDR_HI read is treated as uncleared (fail-closed).
        let mut host_err = FallbackWpr2Host {
            wpr2_hi: Err(NvStatus(0x55)),
            fail_sec2_reset: false,
            saw_wpr2_read: false,
        };
        let out_err = LiveGspSession::run_fallback_engine_teardown(
            &mut host_err,
            None,
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(host_err.saw_wpr2_read);
        assert!(!out_err.confirmed);
        assert_eq!(out_err.whi_log, u32::MAX);

        // Both resets succeed AND checked WPR2_ADDR_HI read confirms `(val >> 4) == 0`.
        let mut host_clear = FallbackWpr2Host {
            wpr2_hi: Ok(0),
            fail_sec2_reset: false,
            saw_wpr2_read: false,
        };
        let out_clr = LiveGspSession::run_fallback_engine_teardown(
            &mut host_clear,
            None,
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(host_clear.saw_wpr2_read);
        assert!(out_clr.confirmed);
        assert_eq!(out_clr.whi_log, 0);

        // SEC2 reset failure keeps teardown unconfirmed even if WPR2 reads clear.
        let mut host_sec2_fail = FallbackWpr2Host {
            wpr2_hi: Ok(0),
            fail_sec2_reset: true,
            saw_wpr2_read: false,
        };
        let out_s2 = LiveGspSession::run_fallback_engine_teardown(
            &mut host_sec2_fail,
            None,
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_s2.confirmed);
    }

    #[test]
    fn fallback_teardown_runs_booter_unload_for_nonzero_wpr2_and_fails_closed_on_error() {
        struct FallbackUnloadHost {
            wpr2_hi: Result<u32, NvStatus>,
            wpr2_after_unload: Result<u32, NvStatus>,
            unload_mb0: u32,
            unload_mb1: u32,
            halt_timeout: bool,
            fail_quiesce_after_start: bool,
            sec2_started: bool,
        }
        impl RegisterIo for FallbackUnloadHost {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI {
                    return self.wpr2_hi;
                }
                let sec2 = FalconRegs::GA102_SEC2;
                if self.sec2_started && self.fail_quiesce_after_start {
                    if offset == sec2.reg_base + flcn_off::CPUCTL {
                        return Ok(0); // never halted -> triggers halt timeout
                    }
                    if offset >= sec2.reg_base && offset < sec2.reg_base + 0x1000 {
                        return Err(NvStatus(0x55)); // quiesce reset fails -> Unquiesced
                    }
                }
                if offset == sec2.reg_base + flcn_off::DMATRFCMD {
                    return Ok(flcn_off::DMATRFCMD_IDLE);
                }
                if offset == sec2.reg_base + flcn_off::CPUCTL {
                    return Ok(if self.halt_timeout {
                        0
                    } else {
                        flcn_off::CPUCTL_HALTED
                    });
                }
                if offset == sec2.reg_base + flcn_off::MAILBOX0 {
                    return Ok(self.unload_mb0);
                }
                if offset == sec2.reg_base + flcn_off::MAILBOX1 {
                    return Ok(self.unload_mb1);
                }
                Ok(0)
            }
            fn write32(&mut self, offset: u32, _value: u32) -> Result<(), NvStatus> {
                let sec2 = FalconRegs::GA102_SEC2;
                if offset == sec2.reg_base + flcn_off::CPUCTL {
                    self.sec2_started = true;
                    if !self.halt_timeout && !self.fail_quiesce_after_start {
                        self.wpr2_hi = self.wpr2_after_unload;
                    }
                }
                Ok(())
            }
        }

        let ul_params = HsFalconExecParams {
            image_dma: 0x1000_0000,
            imem_off: 0,
            imem_size: 0,
            imem_pa: 0,
            imem_va: 0,
            dmem_off: 0,
            dmem_size: 0,
            dmem_pa: 0,
            dmem_va: u32::MAX,
            pkc_data_offset: 0,
            engine_id_mask: 0x1,
            ucode_id: 1,
            mailbox0_in: 0,
            mailbox1_in: 0,
            max_poll_iters: 2,
        };

        // 1. Nonzero WPR2 (regardless of FRTS offset) + Booter Unload succeeds with mailbox0 == 0
        //    and checked WPR2 read returns 0 -> teardown confirmed, not unquiesced.
        let mut host_ok = FallbackUnloadHost {
            wpr2_hi: Ok(0x00ff_fff0),
            wpr2_after_unload: Ok(0),
            unload_mb0: 0,
            unload_mb1: 0,
            halt_timeout: false,
            fail_quiesce_after_start: false,
            sec2_started: false,
        };
        let mut bm_enabled = false;
        let mut sb_called = false;
        let out_ok = LiveGspSession::run_fallback_engine_teardown(
            &mut host_ok,
            Some(&ul_params),
            || {
                bm_enabled = true;
                true
            },
            |_| {
                sb_called = true;
                Ok(())
            },
            |_| {},
        );
        assert!(bm_enabled);
        assert!(sb_called);
        assert!(host_ok.sec2_started);
        assert!(out_ok.confirmed);
        assert!(!out_ok.hs_unquiesced);
        assert_eq!(out_ok.whi_log, 0);
        assert_eq!(out_ok.unload_log, Some((0, 0)));

        // 2. Booter Unload returns nonzero mailbox0 -> stays unconfirmed (DMA retained).
        let mut host_mb_err = FallbackUnloadHost {
            wpr2_hi: Ok(0x0012_3450),
            wpr2_after_unload: Ok(0),
            unload_mb0: 0x29,
            unload_mb1: 0,
            halt_timeout: false,
            fail_quiesce_after_start: false,
            sec2_started: false,
        };
        let out_mb = LiveGspSession::run_fallback_engine_teardown(
            &mut host_mb_err,
            Some(&ul_params),
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_mb.confirmed);
        assert!(!out_mb.hs_unquiesced);
        assert_eq!(out_mb.unload_log, Some((0x29, 0)));

        // 3. Booter Unload returns mailbox0 == 0 but WPR2 stays nonzero -> stays unconfirmed.
        let mut host_wpr_stuck = FallbackUnloadHost {
            wpr2_hi: Ok(0x0012_3450),
            wpr2_after_unload: Ok(0x0012_3450),
            unload_mb0: 0,
            unload_mb1: 0,
            halt_timeout: false,
            fail_quiesce_after_start: false,
            sec2_started: false,
        };
        let out_stuck = LiveGspSession::run_fallback_engine_teardown(
            &mut host_wpr_stuck,
            Some(&ul_params),
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_stuck.confirmed);
        assert!(!out_stuck.hs_unquiesced);
        assert_eq!(out_stuck.whi_log, 0x0001_2345);

        // 4. Booter Unload hits HsFalconExecError::Unquiesced -> latches `hs_unquiesced`.
        let mut host_unq = FallbackUnloadHost {
            wpr2_hi: Ok(0x0012_3450),
            wpr2_after_unload: Ok(0x0012_3450),
            unload_mb0: 0,
            unload_mb1: 0,
            halt_timeout: true,
            fail_quiesce_after_start: true,
            sec2_started: false,
        };
        let out_unq = LiveGspSession::run_fallback_engine_teardown(
            &mut host_unq,
            Some(&ul_params),
            || true,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_unq.confirmed);
        assert!(out_unq.hs_unquiesced);

        // 5. Failed bus-master enable prevents SEC2 DMA execution and retains DMA.
        let mut host_no_bm = FallbackUnloadHost {
            wpr2_hi: Ok(0x0012_3450),
            wpr2_after_unload: Ok(0),
            unload_mb0: 0,
            unload_mb1: 0,
            halt_timeout: false,
            fail_quiesce_after_start: false,
            sec2_started: false,
        };
        let out_no_bm = LiveGspSession::run_fallback_engine_teardown(
            &mut host_no_bm,
            Some(&ul_params),
            || false,
            |_| Ok(()),
            |_| {},
        );
        assert!(!host_no_bm.sec2_started);
        assert!(!out_no_bm.confirmed);
        assert!(!out_no_bm.hs_unquiesced);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ga10x_backend_reservation_coordinates_native_boot_adoption_and_teardown() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x000d_0000;

        // 1. Fresh uncontended GA10x fallback reserves a GA10x ownership record (`booting = true`)
        //    before `ga10x::open` runs, blocking concurrent native boots and overlapping GA10x boots.
        let claim1 = Ga10xFallbackClaim::acquire(GPU_A).expect("uncontended GA10x fallback");
        let gen1 = claim1.claim_gen;
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));
        assert!(!has_session_for(GPU_A));
        // While diagnostic open still holds `claim1` (without calling `on_ga10x_boot_complete`),
        // `classify_gpu_for_boot` returns `Busy` so a runtime worker cannot prematurely adopt.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert_eq!(
                pool.classify_gpu_for_boot(ptr::null_mut(), GPU_A, 9, true, true).0,
                ExistingSessionAction::Busy
            );
        }

        // 2. Completing diagnostic open (`claim1.finish_with(|_| true)`) hands off live
        //    `owned = true, booting = false`. Native boot remains rejected with -EBUSY, while
        //    a subsequent GA10x worker adoption routes cleanly via `RouteToGa10x`.
        claim1.finish_with(|_| true);
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let r = pool
                .ga10x_record_for(GPU_A)
                .expect("ga10x ownership record present");
            assert!(r.owned);
            assert!(!r.booting);
            assert_eq!(
                pool.classify_gpu_for_boot(ptr::null_mut(), GPU_A, 9, true, true).0,
                ExistingSessionAction::RouteToGa10x
            );
            assert_eq!(
                pool.classify_gpu_for_boot(ptr::null_mut(), GPU_A, 9, true, false).0,
                ExistingSessionAction::Busy
            );
        }

        // 3. Subsequent runtime worker open on an already-GA10x-owned GPU re-acquires cleanly;
        //    stale `on_ga10x_boot_complete(GPU_A, gen1)` cannot clear the worker's `booting` state.
        let claim2 =
            Ga10xFallbackClaim::acquire(GPU_A).expect("worker adoption on ga10x-owned GPU");
        let gen2 = claim2.claim_gen;
        assert_ne!(gen1, gen2);
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        on_ga10x_boot_complete(GPU_A, gen1);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.ga10x_record_for(GPU_A).unwrap().booting);
        }
        on_ga10x_boot_complete(GPU_A, gen2);

        // 4. `ga10x::end` releasing ownership frees the record so a later native boot succeeds, and
        //    a stale `claim2.finish_with(|_| false)` after re-claim does NOT clobber the new native slot.
        release_ga10x_ownership(GPU_A);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.has_occupied_slot(GPU_A));
        }
        let native_claim =
            BootSlotClaim::acquire(GPU_A).expect("native boot succeeds after ga10x teardown");
        claim2.finish_with(|_| false);
        // Native claim must still be intact (ABA-safe claim generation).
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        drop(native_claim);

        // 5. Quarantined GA10x failure (`finish_with(|_| true)`) keeps `owned` set so native boot
        //    cannot touch a GPU that `ga10x` quarantined.
        let claim3 = Ga10xFallbackClaim::acquire(GPU_A).expect("fresh GA10x fallback");
        claim3.finish_with(|_| true);
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        release_ga10x_ownership(GPU_A);

        // 6. Transiently `dma_retained` native slot (`!hs_unquiesced`) retries teardown before
        //    GA10x fallback: succeeds when teardown clears, rejects when DMA stays retained, and
        //    permanently rejects `hs_unquiesced == true`.
        test_set_session(0, GPU_A, false, true);
        let claim4 = Ga10xFallbackClaim::acquire(GPU_A)
            .expect("transiently retained native slot clears on retry");
        claim4.finish_with(|_| false);

        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        assert_eq!(Ga10xFallbackClaim::acquire(GPU_A).err(), Some(-16));

        test_clear_sessions();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ga10x_fallback_admits_ninth_gpu_when_all_native_slots_are_occupied() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();

        // Fill all 8 native `GSP_SESSIONS` slots with active GPUs 0..7.
        for i in 0..MAX_GSP_SESSIONS {
            test_set_session(i, 0x0020_0000 + i as u32, true, false);
        }
        const GPU_9TH: u32 = 0x0020_0008;

        // Native boot for the 9th GPU hits native pool capacity (-ENOMEM = -12).
        assert_eq!(BootSlotClaim::acquire(GPU_9TH).err(), Some(-12));

        // GA10x fallback for the 9th GPU uses the dedicated 32-entry ownership table and SUCCEEDS.
        let claim9 = Ga10xFallbackClaim::acquire(GPU_9TH)
            .expect("GA10x fallback must succeed for 9th GPU when native slots are full");
        // Cross-backend single-GPU exclusion still holds in both directions.
        assert_eq!(Ga10xFallbackClaim::acquire(0x0020_0000).err(), Some(-16));
        assert_eq!(BootSlotClaim::acquire(GPU_9TH).err(), Some(-16));
        claim9.finish_with(|_| false);

        test_clear_sessions();
    }

    #[test]
    fn adopt_active_recheck_rejects_unquiesced_or_inactive_before_publish_and_before_park() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0021_0000;

        // 1. Active & quiesced session: both publish and park run cleanly, holding
        //    `NodeLockGuard` + `GspSessionsGuard` across check + publish and only
        //    `GspSessionsGuard` across park; restore does NOT run on success.
        test_set_session(0, GPU_A, true, false);
        let gen1 = test_session_gen(0);
        let mut published = false;
        let mut restored = false;
        let mut parked = false;
        let mut ctx = ();
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen1,
                true,
                &mut ctx,
                |_, _| {
                    assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    published = true;
                },
                |_| {
                    restored = true;
                },
                || {
                    assert!(!TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    parked = true;
                    Ok(())
                },
            ),
            Ok(())
        );
        assert!(published);
        assert!(!restored);
        assert!(parked);
        assert!(!TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
        assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));

        // 2. Session latches `hs_unquiesced` BEFORE publish -> Err(-5), none run.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            pool.sessions[0].hs_unquiesced = true;
        }
        published = false;
        restored = false;
        parked = false;
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen1,
                true,
                &mut ctx,
                |_, _| published = true,
                |_| restored = true,
                || {
                    parked = true;
                    Ok(())
                },
            ),
            Err(-5)
        );
        assert!(!published);
        assert!(!restored);
        assert!(!parked);
        assert!(!TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
        assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));

        // 3. Session latches `hs_unquiesced` in the window BETWEEN publish and park ->
        //    publish ran under both locks, park is skipped, restore runs under NodeLockGuard,
        //    returns Err(-5).
        test_set_session(0, GPU_A, true, false);
        let gen3 = test_session_gen(0);
        published = false;
        restored = false;
        parked = false;
        assert_eq!(
            run_verified_publish_and_park_inner(
                GPU_A,
                gen3,
                true,
                &mut ctx,
                |_, _| {
                    assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    published = true;
                },
                |_| {
                    assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    restored = true;
                },
                || {
                    assert!(!TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    let _guard = GspSessionsGuard::acquire();
                    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                    pool.sessions[0].hs_unquiesced = true;
                },
                || {
                    parked = true;
                    Ok(())
                },
            ),
            Err(-5)
        );
        assert!(published);
        assert!(restored);
        assert!(!parked);

        // 4. Session becomes inactive (`active = false`) between publish and park ->
        //    park is skipped, restore runs under NodeLockGuard, returns Err(-16).
        test_set_session(0, GPU_A, true, false);
        let gen4 = test_session_gen(0);
        published = false;
        restored = false;
        parked = false;
        assert_eq!(
            run_verified_publish_and_park_inner(
                GPU_A,
                gen4,
                true,
                &mut ctx,
                |_, _| published = true,
                |_| {
                    assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    restored = true;
                },
                || {
                    let _guard = GspSessionsGuard::acquire();
                    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                    pool.sessions[0].active = false;
                },
                || {
                    parked = true;
                    Ok(())
                },
            ),
            Err(-16)
        );
        assert!(published);
        assert!(restored);
        assert!(!parked);

        // 5. Missing slot -> Err(-16), none run.
        test_clear_sessions();
        published = false;
        restored = false;
        parked = false;
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                1,
                true,
                &mut ctx,
                |_, _| published = true,
                |_| restored = true,
                || {
                    parked = true;
                    Ok(())
                },
            ),
            Err(-16)
        );
        assert!(!published);
        assert!(!restored);
        assert!(!parked);

        // 6. Park itself fails with `-EIO` (lost-device suspend revocation raced under `p->access`
        //    before `nv_rs_runtime_publish_ready` could publish `runtime_ready`) -> slot is deactivated and
        //    quarantined fail-closed (`hs_unquiesced`, `dma_retained`, `boot_cancelled`,
        //    `!worker_owned`), restore runs under `NodeLockGuard`, and `Err(-5)` is returned
        //    without signaling success.
        test_set_session(0, GPU_A, true, false);
        let gen6 = test_session_gen(0);
        restored = false;
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen6,
                true,
                &mut ctx,
                |_, _| {},
                |_| {
                    assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
                    restored = true;
                },
                || Err(-5),
            ),
            Err(-5)
        );
        assert!(restored);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let s = &pool.sessions[0];
            assert!(!s.active);
            assert!(!s.worker_owned);
            assert!(s.hs_unquiesced);
            assert!(s.dma_retained);
            assert!(s.boot_cancelled);
            assert!(!s.has_static_info);
        }
    }

    #[test]
    fn transient_dma_retained_slot_retries_on_boot_while_hs_unquiesced_stays_quarantined() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x000e_0000;

        // Transiently `dma_retained` slot (with `!hs_unquiesced`): pre-check allows proceeding so
        // `BootSlotClaim::acquire` (`claim_boot_slot`) retries teardown rather than blocking until
        // module unload.
        test_set_session(0, GPU_A, false, true);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert_eq!(
                classify_existing_session(&pool.sessions[0], 9, true),
                ExistingSessionAction::ProceedToBoot
            );
        }
        let claim = BootSlotClaim::acquire(GPU_A)
            .expect("claim_boot_slot retries and reclaims transiently retained slot");
        drop(claim);

        // If DMA still cannot be released on retry (e.g., `sysmem_flush_programmed` with null pci),
        // `claim_boot_slot` still fails closed with -EBUSY (-16) and preserves `dma_retained`.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.dma_retained = true;
            s.sysmem_flush_programmed = true;
            assert_eq!(
                classify_existing_session(s, 9, true),
                ExistingSessionAction::ProceedToBoot
            );
        }
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));
        assert!(gpu_has_dma_retained(GPU_A));

        // Permanent quarantine: `hs_unquiesced == true` is rejected immediately in both the
        // pre-check and `claim_boot_slot`.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.hs_unquiesced = true;
            s.dma_retained = true;
            assert_eq!(
                classify_existing_session(s, 9, true),
                ExistingSessionAction::Busy
            );
        }
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));

        test_clear_sessions();
    }

    #[test]
    fn runtime_worker_adopts_active_quiesced_session_and_rejects_unhealthy_states() {
        let mut s = LiveGspSession::empty();
        s.gpu_id = 0x000f_0000;
        s.active = true;

        // Active, non-booting, quiesced session at level >= 9:
        // - runtime worker adopts it (`AdoptActive`)
        // - non-worker diagnostic open reuses it (`ReuseActive`)
        // - level < 9 is rejected (`Busy`)
        assert_eq!(
            classify_existing_session(&s, 9, true),
            ExistingSessionAction::AdoptActive
        );
        assert_eq!(
            classify_existing_session(&s, 9, false),
            ExistingSessionAction::ReuseActive
        );
        assert_eq!(
            classify_existing_session(&s, 8, true),
            ExistingSessionAction::Busy
        );
        assert_eq!(
            classify_existing_session(&s, 8, false),
            ExistingSessionAction::Busy
        );

        // `booting`, `dma_retained` (while active), and `hs_unquiesced` all
        // return `Busy` (-EBUSY) for both worker and non-worker opens.
        s.booting = true;
        assert_eq!(
            classify_existing_session(&s, 9, true),
            ExistingSessionAction::Busy
        );
        assert_eq!(
            classify_existing_session(&s, 9, false),
            ExistingSessionAction::Busy
        );
        s.booting = false;

        s.dma_retained = true;
        assert_eq!(
            classify_existing_session(&s, 9, true),
            ExistingSessionAction::Busy
        );
        assert_eq!(
            classify_existing_session(&s, 9, false),
            ExistingSessionAction::Busy
        );
        s.dma_retained = false;

        s.hs_unquiesced = true;
        assert_eq!(
            classify_existing_session(&s, 9, true),
            ExistingSessionAction::Busy
        );
        assert_eq!(
            classify_existing_session(&s, 9, false),
            ExistingSessionAction::Busy
        );
    }

    #[test]
    fn boot_time_topology_probe_unquiesced_quarantines_session_instead_of_activating() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0010_0000;

        // 1. Ordinary non-unquiesced topology probe failure (`Fallback` with `hs_unquiesced == false`
        //    and live lease) leaves the session active and preserves the published VRAM window.
        let mut clean = LiveGspSession::empty();
        clean.gpu_id = GPU_A;
        clean.active = true;
        clean.has_static_info = true;
        assert_eq!(
            clean.finalize_level9_after_topology_probe(
                0x20_0000,
                0x1_0000_0000,
                0x2_0000_0000,
                #[cfg(not(nv_rs_edu_guest))]
                TopologyProbeOutcome::Fallback,
            ),
            Ok(())
        );
        assert!(clean.active);
        assert!(!clean.hs_unquiesced);
        assert!(!clean.dma_retained);
        assert_eq!(clean.published_usable_base, 0x20_0000);
        assert_eq!(clean.published_client_end, 0x1_0000_0000);
        assert_eq!(clean.published_vram_total_bytes, 0x2_0000_0000);

        // 2. If `probe_gsp_fb_topology` latches `hs_unquiesced` or returns `Cancelled`, boot must
        //    fail closed: deactivate the session, keep `hs_unquiesced` and `dma_retained`
        //    quarantined in the slot, clear published facts, and return `-EIO` (-5) so callers
        //    never signal ready.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.active = true;
            s.has_static_info = true;
            s.latch_unquiesced();
            assert_eq!(
                s.finalize_level9_after_topology_probe(
                    0x20_0000,
                    0x1_0000_0000,
                    0x2_0000_0000,
                    #[cfg(not(nv_rs_edu_guest))]
                    TopologyProbeOutcome::Cancelled,
                ),
                Err(-5)
            );
            s.teardown_inner(false);
            assert!(!s.active);
            assert!(s.hs_unquiesced);
            assert!(s.dma_retained);
            #[cfg(not(nv_rs_edu_guest))]
            assert!(s.boot_cancelled);
            #[cfg(nv_rs_edu_guest)]
            assert!(!s.boot_cancelled);
            assert!(!s.has_static_info);
            assert_eq!(s.gpu_id, GPU_A);
            assert_eq!(s.published_usable_base, 0);
            assert_eq!(s.published_client_end, 0);
            assert_eq!(s.published_vram_total_bytes, 0);
        }
        assert!(!has_session_for(GPU_A));
        assert!(gpu_has_dma_retained(GPU_A));
        assert_eq!(BootSlotClaim::acquire(GPU_A).err(), Some(-16));

        test_clear_sessions();
    }

    #[test]
    fn teardown_retains_dma_when_sysmem_flush_clear_cannot_run() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x000b_0000;

        let _guard = GspSessionsGuard::acquire();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let s = &mut pool.sessions[0];
        *s = LiveGspSession::empty();
        s.gpu_id = GPU_A;
        s.sysmem_flush_programmed = true;
        // With null `pci`, clearing the flush register pair cannot be verified, so teardown
        // must fail closed (`dma_retained = true`) rather than releasing the slot.
        s.teardown();
        assert!(s.dma_retained);
        assert_eq!(s.gpu_id, GPU_A);
        drop(_guard);

        test_clear_sessions();
    }

    #[test]
    fn unquiesced_session_or_host_rejects_runtime_rpcs_without_publishing() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x000c_0000;

        // Allocate a zeroed heap workspace via Box so no C allocator stub is required.
        let mut ws_box: std::boxed::Box<GspWorkspace> = unsafe {
            let layout = std::alloc::Layout::new::<GspWorkspace>();
            let ptr = std::alloc::alloc_zeroed(layout).cast::<GspWorkspace>();
            assert!(!ptr.is_null());
            std::boxed::Box::from_raw(ptr)
        };
        let mut session = LiveGspSession::empty();
        session.active = true;
        session.gpu_id = GPU_A;
        session.hs_unquiesced = true;
        session.dma_retained = true;

        let mut host = GspPciHost::new(ptr::null_mut());
        let mut params = [0u8; 16];
        assert_eq!(
            sysmem_rm_control_staged(
                &mut session,
                &mut host,
                ws_box.as_mut(),
                1,
                2,
                0x2080_0100,
                &mut params,
            ),
            Err((NvStatus(0x40), false))
        );
        assert_eq!(
            sysmem_rm_free_staged(&mut session, &mut host, ws_box.as_mut(), 1, 2),
            Err((NvStatus(0x40), false))
        );
        assert_eq!(
            sysmem_rm_alloc_with_copyback(
                &mut session,
                &mut host,
                ws_box.as_mut(),
                1,
                2,
                3,
                0xc763,
                &mut params,
            ),
            Err((NvStatus(0x40), false))
        );
        assert_eq!(
            send_gsp_rm_control_in_ws(
                &mut session,
                &mut host,
                ws_box.as_mut(),
                1,
                2,
                0x2080_1303,
                16,
            ),
            Err(NvStatus(0x40))
        );
        // Also verify `host.unquiesced = true` on a previously clean session latches the session
        // and rejects publication immediately before touching the queue.
        session.hs_unquiesced = false;
        session.dma_retained = false;
        host.unquiesced = true;
        assert_eq!(
            sysmem_rm_control_staged(
                &mut session,
                &mut host,
                ws_box.as_mut(),
                1,
                2,
                0x2080_0100,
                &mut params,
            ),
            Err((NvStatus(0x40), false))
        );
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);

        // Verify `forward_escape` rejects an unquiesced session fail-closed with NV_ERR_INVALID_STATE
        // while keeping the session record available for DMA-retaining teardown.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.active = true;
            s.gpu_id = GPU_A;
            s.pci = core::ptr::without_provenance_mut(0x1000);
            s.workspace = (&mut *ws_box) as *mut GspWorkspace;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        let mut top = [0u8; 0x10];
        let mut escape_params = [0u8; 16];
        let res = forward_escape(GPU_A, 0x29, &mut top, &mut escape_params);
        assert_eq!(res, Some(NvStatus(0x40)));
        assert_eq!(rd_u32_le(&top, 12), 0x40);
        // Clear workspace pointer before clearing sessions so teardown does not call C free on Box.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            pool.sessions[0].workspace = ptr::null_mut();
            pool.sessions[0].pci = ptr::null_mut();
        }
        test_clear_sessions();
    }

    #[test]
    fn fallback_quarantine_retries_only_pci_bus_master_disable_while_retaining_dma() {
        let mut session = LiveGspSession::empty();
        session.gpu_id = 0x0022_0000;
        session.dma_retained = true;

        let mut fallback_calls = 0usize;
        let mut disable_calls = 0usize;
        let mut drain_calls = 0usize;

        // 1. Initial fallback teardown latches `hs_unquiesced` and PCI bus-master disable fails:
        //    `pci_bus_master_disable_pending` becomes true, quiescence is denied.
        let (quiesced, bm_rc, rd_rc) = session.teardown_quiesce_step(
            true,
            true,
            false,
            false,
            |this| {
                fallback_calls += 1;
                this.hs_unquiesced = true;
                false
            },
            || {
                disable_calls += 1;
                -5
            },
            || {
                drain_calls += 1;
                (0, 0x10de)
            },
        );
        assert!(!quiesced);
        assert_eq!(bm_rc, -5);
        assert_eq!(rd_rc, 0);
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);
        assert!(session.pci_bus_master_disable_pending);
        assert_eq!((fallback_calls, disable_calls, drain_calls), (1, 1, 1));

        // 2. Later teardown retry while `hs_unquiesced` is latched and disable still fails:
        //    ONLY retries bus-master disable (+ drain read), NEVER retries Falcon/Booter fallback.
        let (quiesced, bm_rc, rd_rc) = session.teardown_quiesce_step(
            true,
            true,
            false,
            false,
            |_| {
                fallback_calls += 1;
                true
            },
            || {
                disable_calls += 1;
                -5
            },
            || {
                drain_calls += 1;
                (0, 0x10de)
            },
        );
        assert!(!quiesced);
        assert_eq!(bm_rc, -5);
        assert_eq!(rd_rc, 0);
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);
        assert!(session.pci_bus_master_disable_pending);
        assert_eq!((fallback_calls, disable_calls, drain_calls), (1, 2, 2));

        // 3. Subsequent retry where PCI bus-master disable succeeds: clears
        //    `pci_bus_master_disable_pending`, NEVER retries fallback, and STILL keeps
        //    `quiesced == false` / `hs_unquiesced == true` / `dma_retained == true`.
        let (quiesced, bm_rc, rd_rc) = session.teardown_quiesce_step(
            true,
            true,
            false,
            false,
            |_| {
                fallback_calls += 1;
                true
            },
            || {
                disable_calls += 1;
                0
            },
            || {
                drain_calls += 1;
                (0, 0x10de)
            },
        );
        assert!(!quiesced);
        assert_eq!(bm_rc, 0);
        assert_eq!(rd_rc, 0);
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);
        assert!(!session.pci_bus_master_disable_pending);
        assert_eq!((fallback_calls, disable_calls, drain_calls), (1, 3, 3));

        // 4. Once bus-master disable succeeded, further teardowns touch neither Falcon nor PCI.
        let (quiesced, bm_rc, rd_rc) = session.teardown_quiesce_step(
            true,
            true,
            false,
            false,
            |_| {
                fallback_calls += 1;
                true
            },
            || {
                disable_calls += 1;
                0
            },
            || {
                drain_calls += 1;
                (0, 0x10de)
            },
        );
        assert!(!quiesced);
        assert_eq!((bm_rc, rd_rc), (-16, -16));
        assert_eq!((fallback_calls, disable_calls, drain_calls), (1, 3, 3));
    }

    #[test]
    fn sysmem_rm_control_staged_promotes_embedded_status_and_preserves_rpc_error() {
        let mut rx = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        wr_u32_le(&mut rx, 0x00, 0xc1d0_0001);
        wr_u32_le(&mut rx, 0x04, 0x5000_0001);
        wr_u32_le(&mut rx, 0x08, 0xa06c_0107);
        wr_u32_le(&mut rx, 0x0c, NvStatus::NOT_SUPPORTED.0);
        wr_u32_le(&mut rx, 0x10, 4);
        wr_u32_le(&mut rx, RM_CONTROL_HEADER_BYTES, 0x1234_5678);

        // 1. RPC status OK + non-zero embedded header status -> promotes embedded status
        //    and copies reply parameters back.
        let mut params = [0u8; 4];
        let (st, copied) = decode_rm_control_reply(NvStatus::OK, &rx, &mut params);
        assert_eq!(st, NvStatus::NOT_SUPPORTED);
        assert_eq!(copied, 4);
        assert_eq!(u32::from_le_bytes(params), 0x1234_5678);

        // 2. Non-OK RPC status + zero embedded header status -> preserves non-OK RPC status
        //    and still preserves parameter copyback.
        wr_u32_le(&mut rx, 0x0c, NvStatus::OK.0);
        wr_u32_le(&mut rx, RM_CONTROL_HEADER_BYTES, 0xdead_beef);
        let mut params2 = [0u8; 4];
        let (st2, copied2) = decode_rm_control_reply(NvStatus(0x65), &rx, &mut params2);
        assert_eq!(st2, NvStatus(0x65));
        assert_eq!(copied2, 4);
        assert_eq!(u32::from_le_bytes(params2), 0xdead_beef);

        // 3. RPC status OK + zero embedded header status -> OK.
        let mut params3 = [0u8; 4];
        let (st3, copied3) = decode_rm_control_reply(NvStatus::OK, &rx, &mut params3);
        assert_eq!(st3, NvStatus::OK);
        assert_eq!(copied3, 4);
        assert_eq!(u32::from_le_bytes(params3), 0xdead_beef);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ga10x_fallback_claim_finish_samples_slot_under_sessions_guard() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0023_0000;

        // Seed an owned GA10x record and re-enter via a diagnostic claim (`booting = true`).
        let claim1 = Ga10xFallbackClaim::acquire(GPU_A).expect("initial GA10x claim");
        claim1.finish_with(|_| true);

        let claim2 = Ga10xFallbackClaim::acquire(GPU_A).expect("diagnostic re-entry claim");
        // While `claim2` is booting, `release_ga10x_ownership` skips the record.
        release_ga10x_ownership(GPU_A);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let rec = pool
                .ga10x_record_for(GPU_A)
                .expect("record still held while booting");
            assert!(rec.booting);
            assert!(rec.owned);
        }

        // `finish_with` MUST sample `has_slot` while `GspSessionsGuard` is held; when the slot
        // disappeared before `finish`, it clears the record instead of committing stale `owned`.
        let mut sampled_under_lock = false;
        claim2.finish_with(|id| {
            assert_eq!(id, GPU_A);
            sampled_under_lock =
                TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire);
            false
        });
        assert!(sampled_under_lock);
        assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.ga10x_record_for(GPU_A).is_none());
        }
        // Native boot is immediately unblocked because no stale GA10x ownership record remains.
        let native = BootSlotClaim::acquire(GPU_A).expect("native boot unblocked");
        drop(native);

        // Armed `Drop` path also samples `has_slot_for` under `GspSessionsGuard` and clears
        // when no live GA10x slot exists.
        {
            let _armed_drop = Ga10xFallbackClaim::acquire(GPU_A).expect("claim for drop test");
        }
        assert!(!TEST_GSP_SESSIONS_LOCK.load(core::sync::atomic::Ordering::Acquire));
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.ga10x_record_for(GPU_A).is_none());
        }
        test_clear_sessions();
    }

    #[test]
    fn teardown_gsp_rm_checked_distinguishes_clean_and_quarantined_outcomes() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0024_0000;

        // 1. No slot -> Ok(()).
        assert_eq!(teardown_gsp_rm_checked(GPU_A), Ok(()));

        // 2. Clean teardown (null pci, no DMA, !hs_unquiesced) -> Ok(()) and slot freed.
        test_set_session(0, GPU_A, true, false);
        assert_eq!(teardown_gsp_rm_checked(GPU_A), Ok(()));
        assert!(!has_session_for(GPU_A));
        assert!(!gpu_has_dma_retained(GPU_A));

        // 3. Transient DMA retention (`sysmem_flush_programmed` with null pci) -> Err(-5).
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.active = true;
            s.sysmem_flush_programmed = true;
        }
        assert_eq!(teardown_gsp_rm_checked(GPU_A), Err(-5));
        assert!(gpu_has_dma_retained(GPU_A));

        // 4. Permanently quarantined `hs_unquiesced` session -> Err(-5) and stays quarantined.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        assert_eq!(teardown_gsp_rm_checked(GPU_A), Err(-5));
        assert!(gpu_has_dma_retained(GPU_A));

        test_clear_sessions();
    }

    #[test]
    fn decode_r580_alloc_free_dup_reply_promotes_embedded_status_and_fails_closed_on_truncation() {
        // --- ALLOC (RmAllocHeader, embedded status at +0x10) ---
        let mut alloc_rx = [0u8; RM_ALLOC_HEADER_BYTES + 4];
        wr_u32_le(&mut alloc_rx, 0x00, 0xc1d0_0001);
        wr_u32_le(&mut alloc_rx, 0x04, 0x2000_0001);
        wr_u32_le(&mut alloc_rx, 0x08, 0x3000_0001);
        wr_u32_le(&mut alloc_rx, 0x0c, 0xc763);
        wr_u32_le(&mut alloc_rx, 0x10, NvStatus::INVALID_ARGUMENT.0);
        wr_u32_le(&mut alloc_rx, 0x14, 4);
        wr_u32_le(&mut alloc_rx, RM_ALLOC_HEADER_BYTES, 0x1122_3344);

        // Outer OK + embedded error -> promotes embedded error as FirmwareStatus.
        let mut params = [0u8; 4];
        let (st, copied) = decode_rm_alloc_reply(NvStatus::OK, &alloc_rx, &mut params);
        assert_eq!(
            st,
            RmAllocReplyStatus::FirmwareStatus(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(copied, 4);

        // Outer OK + explicit embedded 0x40 (NV_ERR_INVALID_STATE) -> FirmwareStatus(0x40),
        // distinct from MalformedCopyback(0x40).
        wr_u32_le(&mut alloc_rx, 0x10, NvStatus(0x40).0);
        let (st_fw_40, copied_fw_40) = decode_rm_alloc_reply(NvStatus::OK, &alloc_rx, &mut params);
        assert_eq!(st_fw_40, RmAllocReplyStatus::FirmwareStatus(NvStatus(0x40)));
        assert_eq!(copied_fw_40, 4);

        // Outer error (0x65 or 0x40) + embedded OK -> preserves outer error as FirmwareStatus.
        wr_u32_le(&mut alloc_rx, 0x10, NvStatus::OK.0);
        let mut params2 = [0u8; 4];
        let (st2, copied2) = decode_rm_alloc_reply(NvStatus(0x65), &alloc_rx, &mut params2);
        assert_eq!(st2, RmAllocReplyStatus::FirmwareStatus(NvStatus(0x65)));
        assert_eq!(copied2, 4);
        let (st2_40, _) = decode_rm_alloc_reply(NvStatus(0x40), &alloc_rx, &mut params2);
        assert_eq!(st2_40, RmAllocReplyStatus::FirmwareStatus(NvStatus(0x40)));

        // Outer OK + complete valid reply with embedded OK -> FirmwareStatus(OK) and copyback.
        let mut params3 = [0u8; 4];
        let (st3, copied3) = decode_rm_alloc_reply(NvStatus::OK, &alloc_rx, &mut params3);
        assert_eq!(st3, RmAllocReplyStatus::FirmwareStatus(NvStatus::OK));
        assert_eq!(copied3, 4);
        assert_eq!(u32::from_le_bytes(params3), 0x1122_3344);

        // Outer OK + truncated header (< RM_ALLOC_HEADER_BYTES) -> MalformedCopyback(0x40).
        let mut params4 = [0u8; 4];
        let (st4, copied4) =
            decode_rm_alloc_reply(NvStatus::OK, &alloc_rx[..RM_ALLOC_HEADER_BYTES - 1], &mut params4);
        assert_eq!(st4, RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)));
        assert_eq!(copied4, 0);

        // Outer OK + header-only reply with params_size=4:
        // - embedded OK fails closed as MalformedCopyback(0x40) (firmware may have created object);
        // - embedded nonzero error still surfaces FirmwareStatus(error).
        let (st5, copied5) =
            decode_rm_alloc_reply(NvStatus::OK, &alloc_rx[..RM_ALLOC_HEADER_BYTES], &mut params4);
        assert_eq!(st5, RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)));
        assert_eq!(copied5, 0);
        // Also when reply fills expected length (header + 4B) but declares params_size > 4:
        wr_u32_le(&mut alloc_rx, 0x14, 16);
        let (st5b, copied5b) = decode_rm_alloc_reply(NvStatus::OK, &alloc_rx, &mut params4);
        assert_eq!(st5b, RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)));
        assert_eq!(copied5b, 0);
        wr_u32_le(&mut alloc_rx, 0x14, 4);
        wr_u32_le(&mut alloc_rx, 0x10, NvStatus::NOT_SUPPORTED.0);
        let (st6, copied6) =
            decode_rm_alloc_reply(NvStatus::OK, &alloc_rx[..RM_ALLOC_HEADER_BYTES], &mut params4);
        assert_eq!(
            st6,
            RmAllocReplyStatus::FirmwareStatus(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(copied6, 0);

        // --- FREE (FreePayload, 16 bytes, embedded status at +0x0c) ---
        let mut free_rx = [0u8; FREE_PAYLOAD_BYTES];
        wr_u32_le(&mut free_rx, 0x0c, NvStatus(0x3a).0); // NV_ERR_INVALID_OBJECT_HANDLE
        assert_eq!(decode_rm_free_reply(NvStatus::OK, &free_rx), NvStatus(0x3a));
        assert_eq!(
            decode_rm_free_reply(NvStatus(0x65), &free_rx),
            NvStatus(0x65)
        );
        wr_u32_le(&mut free_rx, 0x0c, NvStatus::OK.0);
        assert_eq!(decode_rm_free_reply(NvStatus::OK, &free_rx), NvStatus::OK);
        assert_eq!(
            decode_rm_free_reply(NvStatus::OK, &free_rx[..FREE_PAYLOAD_BYTES - 1]),
            NvStatus(0x40)
        );

        // --- DUP_OBJECT (DupObjectPayload, 28 bytes, embedded status at +0x18) ---
        let mut dup_rx = [0u8; DUP_OBJECT_PAYLOAD_BYTES];
        wr_u32_le(&mut dup_rx, 0x18, NvStatus(0x1f).0); // NV_ERR_INVALID_ARGUMENT
        assert_eq!(
            decode_rm_dup_object_reply(NvStatus::OK, &dup_rx),
            NvStatus(0x1f)
        );
        assert_eq!(
            decode_rm_dup_object_reply(NvStatus(0x65), &dup_rx),
            NvStatus(0x65)
        );
        wr_u32_le(&mut dup_rx, 0x18, NvStatus::OK.0);
        assert_eq!(
            decode_rm_dup_object_reply(NvStatus::OK, &dup_rx),
            NvStatus::OK
        );
        assert_eq!(
            decode_rm_dup_object_reply(NvStatus::OK, &dup_rx[..DUP_OBJECT_PAYLOAD_BYTES - 1]),
            NvStatus(0x40)
        );
    }

    #[test]
    fn access_bits_buf_alloc_settlement_frees_on_malformed_copyback_and_skips_on_firmware_rejection()
    {
        const EXPECTED_LEN: usize = 528;

        // 1. Complete FirmwareStatus(OK) -> Ok(()), no free, keep live owner entry.
        let mut free_calls = 0u32;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(action, AccessBitsOwnerAction::KeepLive);
        assert_eq!(free_calls, 0);

        // 2. Explicit FirmwareStatus(0x40) -> Err(0x40), skips free, clears owner entry.
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus(0x40)), 0)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 0);

        // 3. MalformedCopyback(0x40) with compensating free succeeding -> runs free,
        //    clears owner entry, still returns Err(0x40).
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 1);

        // 4. MalformedCopyback(0x40) with compensating free failing (non-OK or transport Err) ->
        //    runs free, RETAINS owner entry as pending_cleanup, returns Err(0x40).
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus(0x65))
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::RetainPendingCleanup);
        assert_eq!(free_calls, 1);

        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Err((NvStatus(0x65), true))
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::RetainPendingCleanup);
        assert_eq!(free_calls, 1);

        // 5. MalformedCopyback(0x40) while hs_unquiesced -> skips free, RETAINS pending_cleanup.
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)),
            EXPECTED_LEN,
            true,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::RetainPendingCleanup);
        assert_eq!(free_calls, 0);

        // 6. Incomplete copyback after FirmwareStatus(OK) & published timeout Err((0x65, true))
        //    also retain owner as pending_cleanup unless compensating free confirms NvStatus::OK.
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN - 4)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Err((NvStatus(0x40), false))
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert_eq!(action, AccessBitsOwnerAction::RetainPendingCleanup);
        assert_eq!(free_calls, 1);

        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Err((NvStatus(0x65), true)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x65)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 1);

        // 7. Published non-timeout ALLOC receive error (e.g., 0x25 malformed continuation):
        //    runs compensating FREE; clears owner when FREE returns OK, retains as pending_cleanup
        //    when FREE fails, and returns the original receive error.
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Err((NvStatus(0x25), true)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x25)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 1);

        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Err((NvStatus(0x25), true)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus(0x40))
            },
        );
        assert_eq!(res, Err(NvStatus(0x25)));
        assert_eq!(action, AccessBitsOwnerAction::RetainPendingCleanup);
        assert_eq!(free_calls, 1);

        // 8. Pre-publication ALLOC errors (published == false, even for 0x65 or 0x25):
        //    skip compensating FREE and clear the owner immediately.
        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Err((NvStatus(0x25), false)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x25)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 0);

        free_calls = 0;
        let (res, action) = settle_access_bits_buf_alloc(
            Err((NvStatus(0x65), false)),
            EXPECTED_LEN,
            false,
            || {
                free_calls += 1;
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(res, Err(NvStatus(0x65)));
        assert_eq!(action, AccessBitsOwnerAction::Clear);
        assert_eq!(free_calls, 0);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_pending_cleanup_drains_on_subsequent_alloc_and_teardown() {
        const EXPECTED_LEN: usize = 528;
        const CLIENT_A: u32 = 0xc1d0_0001;
        const CLIENT_B: u32 = 0xc1d0_0002;

        // 1. Fill all 32 owner slots with failed-compensating-free allocations (simulating
        //    published receive errors / malformed copybacks whose immediate FREE fails).
        let mut session = LiveGspSession::empty();
        session.active = true;
        let mut free_succeeds = false;
        let mut free_calls = 0u32;
        for idx in 0u32..32 {
            let handle = 0xab00_0001 + idx;
            let client = if idx < 16 { CLIENT_A } else { CLIENT_B };
            let mut ctx = (&mut free_succeeds, &mut free_calls);
            let res = session.alloc_access_bits_owner(
                client,
                handle,
                EXPECTED_LEN,
                &mut ctx,
                |_, _| {
                    if idx % 2 == 0 {
                        Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0))
                    } else {
                        Err((NvStatus(0x25), true))
                    }
                },
                |_, (succeeds, calls), _c, _h| {
                    **calls += 1;
                    if **succeeds {
                        Ok(NvStatus::OK)
                    } else {
                        Ok(NvStatus(0x40))
                    }
                },
            );
            let expected_err = if idx % 2 == 0 {
                NvStatus(0x40)
            } else {
                NvStatus(0x25)
            };
            assert_eq!(res, Err(expected_err));
        }

        // All 32 entries are retained as pending_cleanup and NOT visible as live UVM handles.
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| !o.is_empty() && o.pending_cleanup && !o.is_live())
                .count(),
            32
        );

        // While retry FREE still fails, a 33rd alloc hits table capacity (0x1a) and cannot
        // collide with an existing pending_cleanup handle.
        {
            let mut ctx = (&mut free_succeeds, &mut free_calls);
            let res = session.alloc_access_bits_owner(
                CLIENT_A,
                0xab00_0001,
                EXPECTED_LEN,
                &mut ctx,
                |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
                |_, (_, calls), _c, _h| {
                    **calls += 1;
                    Ok(NvStatus(0x40))
                },
            );
            assert_eq!(res, Err(NvStatus(0x3a)));
        }
        {
            let mut ctx = (&mut free_succeeds, &mut free_calls);
            let res = session.alloc_access_bits_owner(
                CLIENT_A,
                0xab00_00ff,
                EXPECTED_LEN,
                &mut ctx,
                |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
                |_, (_, calls), _c, _h| {
                    **calls += 1;
                    Ok(NvStatus(0x40))
                },
            );
            assert_eq!(res, Err(NvStatus(0x1a)));
        }

        // 2. Once compensating FREE starts returning OK, a foreground alloc drains at most
        //    ACCESS_BITS_DRAIN_MAX_ATTEMPTS (4) pending_cleanup slots (bounding lock hold
        //    time) and immediately succeeds with the new allocation; subsequent bounded
        //    drains clear the remaining 28 pending entries round-robin.
        free_succeeds = true;
        free_calls = 0;
        {
            let mut ctx = (&mut free_succeeds, &mut free_calls);
            let res = session.alloc_access_bits_owner(
                CLIENT_A,
                0xab00_00ff,
                EXPECTED_LEN,
                &mut ctx,
                |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
                |_, (succeeds, calls), _c, _h| {
                    **calls += 1;
                    if **succeeds {
                        Ok(NvStatus::OK)
                    } else {
                        Ok(NvStatus(0x40))
                    }
                },
            );
            assert_eq!(res, Ok(()));
        }
        assert_eq!(
            free_calls,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS as u32
        );
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.is_live())
                .count(),
            1
        );
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.pending_cleanup)
                .count(),
            32 - LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS
        );
        assert!(session
            .access_bits_owners
            .iter()
            .any(|o| o.is_live() && o.handle == 0xab00_00ff));
        // Finish draining the remaining 28 pending entries in bounded batches of 4.
        let mut total_reclaimed = LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS;
        for _ in 0..7 {
            let mut ctx = (&mut free_succeeds, &mut free_calls);
            let drain = session.drain_pending_access_bits_cleanup(
                &mut ctx,
                LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
                |_, (_, calls), _, _| {
                    **calls += 1;
                    Ok(NvStatus::OK)
                },
            );
            assert_eq!(
                drain.reclaimed,
                LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS
            );
            total_reclaimed += drain.reclaimed;
        }
        assert_eq!(total_reclaimed, 32);
        assert_eq!(free_calls, 32);
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.pending_cleanup)
                .count(),
            0
        );

        // 3. When retry FREE still fails, pending_cleanup entries remain retained and are
        //    cleaned up by client removal (`remove_client_subdevices`) and session teardown
        //    (`clear_subdevices`).
        let mut dummy = ();
        assert_eq!(
            session.alloc_access_bits_owner(
                CLIENT_A,
                0xab00_0101,
                EXPECTED_LEN,
                &mut dummy,
                |_, _| Err((NvStatus(0x25), true)),
                |_, _, _, _| Err((NvStatus(0x65), true)),
            ),
            Err(NvStatus(0x25))
        );
        assert_eq!(
            session.alloc_access_bits_owner(
                CLIENT_B,
                0xab00_0202,
                EXPECTED_LEN,
                &mut dummy,
                |_, _| Ok((RmAllocReplyStatus::MalformedCopyback(NvStatus(0x40)), 0)),
                |_, _, _, _| Err((NvStatus(0x65), true)),
            ),
            Err(NvStatus(0x40))
        );
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.pending_cleanup)
                .count(),
            2
        );
        session.remove_client_subdevices(CLIENT_A);
        assert!(session
            .access_bits_owners
            .iter()
            .all(|o| o.client != CLIENT_A));
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.pending_cleanup && o.client == CLIENT_B)
                .count(),
            1
        );
        session.clear_subdevices();
        assert!(session.access_bits_owners.iter().all(AccessBitsOwner::is_empty));

        // 4. If a retry FREE during drain latches `hs_unquiesced`, draining stops immediately
        //    and `alloc_access_bits_owner` fails closed with `0x40` without calling `alloc_fn`.
        session.access_bits_owners[0] = AccessBitsOwner {
            handle: 0xab00_0301,
            client: CLIENT_A,
            pending_cleanup: true,
        };
        session.access_bits_owners[1] = AccessBitsOwner {
            handle: 0xab00_0302,
            client: CLIENT_A,
            pending_cleanup: true,
        };
        let mut alloc_called = false;
        let mut drain_frees = 0u32;
        let mut ctx = (&mut alloc_called, &mut drain_frees);
        let res = session.alloc_access_bits_owner(
            CLIENT_A,
            0xab00_0303,
            EXPECTED_LEN,
            &mut ctx,
            |_, (called, _)| {
                **called = true;
                Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN))
            },
            |sess, (_, frees), _, _| {
                **frees += 1;
                sess.latch_unquiesced();
                Err((NvStatus(0x40), true))
            },
        );
        assert_eq!(res, Err(NvStatus(0x40)));
        assert!(!alloc_called);
        assert_eq!(drain_frees, 1);
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);
        assert_eq!(
            session
                .access_bits_owners
                .iter()
                .filter(|o| o.pending_cleanup)
                .count(),
            2
        );
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_drain_cursor_advances_past_timeout_and_wraps() {
        const EXPECTED_LEN: usize = 528;
        const CLIENT: u32 = 0xc1d0_1001;
        let mut session = LiveGspSession::empty();
        session.active = true;

        // Entry 0 repeatedly times out; entry 1 and entry 31 succeed.
        session.access_bits_owners[0] = AccessBitsOwner {
            handle: 0xab00_1000,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[1] = AccessBitsOwner {
            handle: 0xab00_1001,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[31] = AccessBitsOwner {
            handle: 0xab00_1031,
            client: CLIENT,
            pending_cleanup: true,
        };

        // First drain starts at 0, stops on timeout at 0 (one-timeout limit), advances cursor to 1.
        let mut attempted: std::vec::Vec<u32> = std::vec::Vec::new();
        let drain_1 = session.drain_pending_access_bits_cleanup(
            &mut attempted,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            |_, log, _, h| {
                log.push(h);
                if h == 0xab00_1000 {
                    Err((NvStatus(0x65), true))
                } else {
                    Ok(NvStatus::OK)
                }
            },
        );
        assert_eq!(drain_1.reclaimed, 0);
        assert!(drain_1.stopped_on_timeout);
        assert!(!drain_1.deferred_by_cap);
        assert_eq!(attempted, [0xab00_1000]);
        assert_eq!(session.access_bits_drain_cursor, 1);
        assert!(session.access_bits_owners[1].pending_cleanup);
        assert!(session.access_bits_owners[31].pending_cleanup);

        // Second drain starts at cursor 1, reclaims 1 and 31, wraps to 0, stops on timeout at 0.
        attempted.clear();
        let drain_2 = session.drain_pending_access_bits_cleanup(
            &mut attempted,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            |_, log, _, h| {
                log.push(h);
                if h == 0xab00_1000 {
                    Err((NvStatus(0x65), true))
                } else {
                    Ok(NvStatus::OK)
                }
            },
        );
        assert_eq!(drain_2.reclaimed, 2);
        assert!(drain_2.stopped_on_timeout);
        assert!(!drain_2.deferred_by_cap);
        assert_eq!(attempted, [0xab00_1001, 0xab00_1031, 0xab00_1000]);
        assert_eq!(session.access_bits_drain_cursor, 1);
        assert!(session.access_bits_owners[0].pending_cleanup);
        assert!(session.access_bits_owners[1].is_empty());
        assert!(session.access_bits_owners[31].is_empty());

        // On a full 32-entry table where slot 0 times out and slot 1 succeeds, the second alloc
        // starts at cursor 1, reclaims slot 1, and succeeds instead of returning 0x1a forever.
        session.clear_subdevices();
        assert_eq!(session.access_bits_drain_cursor, 0);
        for idx in 0..32 {
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_2000 + idx as u32,
                client: CLIENT,
                pending_cleanup: true,
            };
        }
        let mut dummy = ();
        let first = session.alloc_access_bits_owner(
            CLIENT,
            0xab00_20ff,
            EXPECTED_LEN,
            &mut dummy,
            |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
            |_, _, _, h| {
                if h == 0xab00_2000 {
                    Err((NvStatus(0x65), true))
                } else {
                    Ok(NvStatus::OK)
                }
            },
        );
        assert_eq!(first, Err(NvStatus(0x1a)));
        assert_eq!(session.access_bits_drain_cursor, 1);

        let second = session.alloc_access_bits_owner(
            CLIENT,
            0xab00_20ff,
            EXPECTED_LEN,
            &mut dummy,
            |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
            |_, _, _, h| {
                if h == 0xab00_2000 {
                    Err((NvStatus(0x65), true))
                } else {
                    Ok(NvStatus::OK)
                }
            },
        );
        assert_eq!(second, Ok(()));
        assert!(session.access_bits_owners[0].pending_cleanup);
        assert!(session
            .access_bits_owners
            .iter()
            .any(|o| o.is_live() && o.handle == 0xab00_20ff));
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_drain_reclaims_object_not_found_and_keeps_other_errors_pending() {
        const CLIENT: u32 = 0xc1d0_2001;
        let mut session = LiveGspSession::empty();
        session.active = true;

        session.access_bits_owners[0] = AccessBitsOwner {
            handle: 0xab00_3000,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[1] = AccessBitsOwner {
            handle: 0xab00_3001,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[2] = AccessBitsOwner {
            handle: 0xab00_3002,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[3] = AccessBitsOwner {
            handle: 0xab00_3003,
            client: CLIENT,
            pending_cleanup: true,
        };

        let mut dummy = ();
        let drain = session.drain_pending_access_bits_cleanup(
            &mut dummy,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            |_, _, _, h| match h {
                0xab00_3000 => Ok(NvStatus(0x57)), // NV_ERR_OBJECT_NOT_FOUND
                0xab00_3001 => Ok(NvStatus::OK),
                0xab00_3002 => Ok(NvStatus(0x40)), // NV_ERR_INVALID_STATE -> stay pending
                _ => Err((NvStatus(0x25), true)),  // transport error -> stay pending
            },
        );
        assert_eq!(drain.reclaimed, 2);
        assert!(!drain.deferred_by_cap);
        assert!(!drain.stopped_on_timeout);
        assert!(session.access_bits_owners[0].is_empty());
        assert!(session.access_bits_owners[1].is_empty());
        assert!(session.access_bits_owners[2].pending_cleanup);
        assert!(session.access_bits_owners[3].pending_cleanup);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_drain_bounds_foreground_attempts_and_wraps_round_robin() {
        const CLIENT: u32 = 0xc1d0_2501;
        let mut session = LiveGspSession::empty();
        session.active = true;

        // Place 10 pending entries straddling the end/start of the 32-slot table
        // (slots 28, 29, 30, 31, 0, 1, 2, 3, 4, 5) and start the cursor at 29.
        let slots = [28usize, 29, 30, 31, 0, 1, 2, 3, 4, 5];
        for &idx in &slots {
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_5000 + idx as u32,
                client: CLIENT,
                pending_cleanup: true,
            };
        }
        session.access_bits_drain_cursor = 29;

        // Foreground free of an absent handle triggers one bounded drain (at most 4 attempts):
        // visits 29, 30, 31, wraps to 0 -> cursor advances to 1.
        let mut attempted: std::vec::Vec<u32> = std::vec::Vec::new();
        let st = session.free_access_bits_owner(0xab00_9999, &mut attempted, |_, log, _, h| {
            log.push(h);
            Ok(NvStatus::OK)
        });
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            attempted,
            [0xab00_5000 + 29, 0xab00_5000 + 30, 0xab00_5000 + 31, 0xab00_5000]
        );
        assert_eq!(session.access_bits_drain_cursor, 1);

        // Next bounded drain starts at cursor 1, attempts 1, 2, 3, 4 -> cursor advances to 5.
        attempted.clear();
        let drain_2 = session.drain_pending_access_bits_cleanup(
            &mut attempted,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            |_, log, _, h| {
                log.push(h);
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(drain_2.reclaimed, 4);
        assert!(drain_2.deferred_by_cap);
        assert_eq!(
            attempted,
            [
                0xab00_5000 + 1,
                0xab00_5000 + 2,
                0xab00_5000 + 3,
                0xab00_5000 + 4,
            ]
        );
        assert_eq!(session.access_bits_drain_cursor, 5);

        // Final bounded drain starts at cursor 5, reclaims remaining 5 and 28 -> cursor advances to 29.
        attempted.clear();
        let drain_3 = session.drain_pending_access_bits_cleanup(
            &mut attempted,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS,
            |_, log, _, h| {
                log.push(h);
                Ok(NvStatus::OK)
            },
        );
        assert_eq!(drain_3.reclaimed, 2);
        assert!(!drain_3.deferred_by_cap);
        assert_eq!(attempted, [0xab00_5000 + 5, 0xab00_5000 + 28]);
        assert_eq!(session.access_bits_drain_cursor, 29);
        assert!(session.access_bits_owners.iter().all(AccessBitsOwner::is_empty));
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_full_table_batched_drain_reclaims_beyond_attempt_cap() {
        const EXPECTED_LEN: usize = 528;
        const CLIENT: u32 = 0xc1d0_2601;

        // (a) & (b): Full 32-entry table where slots 0..4 fail with non-timeout errors and slot 4
        // (the 5th slot) returns OK. Single step must stay bounded to 4 attempts and request a
        // lock-drop continuation; batched execution reclaims slot 4 in batch 2 and succeeds.
        let mut session = LiveGspSession::empty();
        session.active = true;
        for idx in 0..32usize {
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_6000 + idx as u32,
                client: CLIENT,
                pending_cleanup: true,
            };
        }

        let mut lock_holds = 0usize;
        let mut max_attempts_per_hold = 0usize;
        let mut attempted_all: std::vec::Vec<u32> = std::vec::Vec::new();
        let mut alloc_calls = 0usize;
        let res = run_access_bits_alloc_batches(|scan_limit| {
            lock_holds += 1;
            let mut hold_attempts = 0usize;
            let mut ctx = (&mut hold_attempts, &mut attempted_all, &mut alloc_calls);
            let step = session.alloc_access_bits_owner_step(
                CLIENT,
                0xab00_60ff,
                EXPECTED_LEN,
                scan_limit,
                &mut ctx,
                |_, (_, _, allocs)| {
                    **allocs += 1;
                    Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN))
                },
                |_, (attempts, log, _), _, h| {
                    **attempts += 1;
                    log.push(h);
                    if h < 0xab00_6004 {
                        if h % 2 == 0 {
                            Ok(NvStatus(0x40))
                        } else {
                            Err((NvStatus(0x25), true))
                        }
                    } else if h == 0xab00_6004 {
                        Ok(NvStatus::OK)
                    } else {
                        Ok(NvStatus(0x40))
                    }
                },
            );
            max_attempts_per_hold = max_attempts_per_hold.max(hold_attempts);
            step
        });
        assert_eq!(res, Ok(()));
        assert_eq!(lock_holds, 2);
        assert_eq!(
            max_attempts_per_hold,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS
        );
        assert_eq!(alloc_calls, 1);
        assert_eq!(
            attempted_all,
            [
                0xab00_6000,
                0xab00_6001,
                0xab00_6002,
                0xab00_6003,
                0xab00_6004,
                0xab00_6005,
                0xab00_6006,
                0xab00_6007,
            ]
        );
        assert!(session.access_bits_owners[4].is_live());
        assert_eq!(session.access_bits_owners[4].handle, 0xab00_60ff);

        // (c): When all 32 pending slots fail with non-timeout errors, every pending slot is
        // attempted once across 8 bounded lock holds of 4 and 0x1a is still returned.
        session.clear_subdevices();
        for idx in 0..32usize {
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_7000 + idx as u32,
                client: CLIENT,
                pending_cleanup: true,
            };
        }
        lock_holds = 0;
        max_attempts_per_hold = 0;
        attempted_all.clear();
        alloc_calls = 0;
        let res_full = run_access_bits_alloc_batches(|scan_limit| {
            lock_holds += 1;
            let mut hold_attempts = 0usize;
            let mut ctx = (&mut hold_attempts, &mut attempted_all, &mut alloc_calls);
            let step = session.alloc_access_bits_owner_step(
                CLIENT,
                0xab00_70ff,
                EXPECTED_LEN,
                scan_limit,
                &mut ctx,
                |_, (_, _, allocs)| {
                    **allocs += 1;
                    Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN))
                },
                |_, (attempts, log, _), _, h| {
                    **attempts += 1;
                    log.push(h);
                    Ok(NvStatus(0x40))
                },
            );
            max_attempts_per_hold = max_attempts_per_hold.max(hold_attempts);
            step
        });
        assert_eq!(res_full, Err(NvStatus(0x1a)));
        assert_eq!(lock_holds, 8);
        assert_eq!(
            max_attempts_per_hold,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS
        );
        assert_eq!(attempted_all.len(), 32);
        assert_eq!(alloc_calls, 0);

        // (d): When a pending entry collides with the requested handle in slot 5 and is
        // reclaimable in batch 2, continuation reclaims it and succeeds; if un-reclaimable,
        // 0x3a is preserved after trying all pending entries.
        session.access_bits_drain_cursor = 0;
        let mut dummy = ();
        let dup_ok = session.alloc_access_bits_owner(
            CLIENT,
            0xab00_7005,
            EXPECTED_LEN,
            &mut dummy,
            |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
            |_, _, _, h| {
                if h == 0xab00_7005 {
                    Ok(NvStatus::OK)
                } else {
                    Ok(NvStatus(0x40))
                }
            },
        );
        assert_eq!(dup_ok, Ok(()));
        assert!(session.access_bits_owners[5].is_live());
        assert_eq!(session.access_bits_owners[5].handle, 0xab00_7005);

        // (e): A timeout (0x65) stops immediately within 1 lock hold (never spins across batches).
        session.clear_subdevices();
        for idx in 0..32usize {
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_8000 + idx as u32,
                client: CLIENT,
                pending_cleanup: true,
            };
        }
        lock_holds = 0;
        let res_timeout = run_access_bits_alloc_batches(|scan_limit| {
            lock_holds += 1;
            let mut ctx = ();
            session.alloc_access_bits_owner_step(
                CLIENT,
                0xab00_80ff,
                EXPECTED_LEN,
                scan_limit,
                &mut ctx,
                |_, _| Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN)),
                |_, _, _, h| {
                    if h == 0xab00_8000 {
                        Err((NvStatus(0x65), true))
                    } else {
                        Ok(NvStatus::OK)
                    }
                },
            )
        });
        assert_eq!(res_timeout, Err(NvStatus(0x1a)));
        assert_eq!(lock_holds, 1);
        assert_eq!(session.access_bits_drain_cursor, 1);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_free_processes_requested_handle_before_unrelated_cleanup() {
        const CLIENT: u32 = 0xc1d0_3001;
        const PENDING_A: u32 = 0xab00_4001;
        const LIVE_B: u32 = 0xab00_4002;
        const LIVE_C: u32 = 0xab00_4003;

        let mut session = LiveGspSession::empty();
        session.active = true;
        session.access_bits_owners[0] = AccessBitsOwner {
            handle: PENDING_A,
            client: CLIENT,
            pending_cleanup: true,
        };
        session.access_bits_owners[1] = AccessBitsOwner {
            handle: LIVE_B,
            client: CLIENT,
            pending_cleanup: false,
        };
        session.access_bits_owners[2] = AccessBitsOwner {
            handle: LIVE_C,
            client: CLIENT,
            pending_cleanup: false,
        };

        // Freeing live buffer B must process B first and preserve Ok(NvStatus::OK)
        // even when subsequent cleanup for unrelated pending buffer A latches hs_unquiesced.
        let mut rpc_order: std::vec::Vec<u32> = std::vec::Vec::new();
        let st_b = session.free_access_bits_owner(LIVE_B, &mut rpc_order, |sess, log, _, h| {
            log.push(h);
            if h == PENDING_A {
                sess.latch_unquiesced();
                Err((NvStatus(0x40), true))
            } else {
                Ok(NvStatus::OK)
            }
        });
        assert_eq!(st_b, NvStatus::OK);
        assert_eq!(rpc_order, [LIVE_B, PENDING_A]);
        assert!(session.access_bits_owners[1].is_empty());
        assert!(session.access_bits_owners[0].pending_cleanup);
        assert!(session.hs_unquiesced);
        assert!(session.dma_retained);

        // Once hs_unquiesced is already latched, freeing live buffer C fails closed
        // without issuing any RPC.
        rpc_order.clear();
        let st_c = session.free_access_bits_owner(LIVE_C, &mut rpc_order, |_, log, _, h| {
            log.push(h);
            Ok(NvStatus::OK)
        });
        assert_eq!(st_c, NvStatus(0x40));
        assert!(rpc_order.is_empty());
        assert!(session.access_bits_owners[2].is_live());
    }

    #[test]
    fn pm_quarantine_classification_and_retry_distinguish_hard_retryable_and_hbm_only() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x0025_0000;
        const GPU_B: u32 = 0x0026_0000;

        // 1. Empty slots -> None (0).
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_A), PmQuarantineState::None as u32);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_B), PmQuarantineState::None as u32);
        assert!(!nv_rs_gpu_has_quarantined_session(GPU_A));

        // 2. Clean active native slot -> None (0).
        test_set_session(0, GPU_A, true, false);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_A), PmQuarantineState::None as u32);
        assert!(!nv_rs_gpu_has_quarantined_session(GPU_A));

        // 3. Transient native `dma_retained && !hs_unquiesced` -> RetryableNativeRetained (1).
        test_set_session(0, GPU_A, false, true);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::RetryableNativeRetained as u32
        );
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_B), PmQuarantineState::None as u32);
        assert!(nv_rs_gpu_has_quarantined_session(GPU_A));
        assert!(!nv_rs_gpu_has_quarantined_session(GPU_B));

        // 3a. PM resume recovery clears a cleanable retained native slot (`pci == null`, no
        //     `sysmem_flush_programmed`, `!hs_unquiesced`) -> returns 0 and transitions to None.
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), 0);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_A), PmQuarantineState::None as u32);
        assert!(!gpu_has_dma_retained(GPU_A));

        // 3b. Flush-only retained native session (`dma_retained && !hs_unquiesced && !wpr2_active`
        //     with `sysmem_flush_programmed == true`) -> RetryableNativeRetained (1).
        //     PM resume recovery fails closed (`-5`) when `sysmem_flush_programmed` still cannot
        //     be cleared (`pci == null`), keeping RetryableNativeRetained state intact.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.dma_retained = true;
            s.sysmem_flush_programmed = true;
            s.wpr2_active = false;
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::RetryableNativeRetained as u32
        );
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), -5);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::RetryableNativeRetained as u32
        );

        // 3c. WPR2-active retained native session (`dma_retained && !hs_unquiesced && wpr2_active`)
        //     -> PermanentDmaQuarantined (2), NOT RetryableNativeRetained, because PM retry forbids
        //     PCI Bus Master and therefore can never run SEC2 BooterUnload to clear WPR2.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.dma_retained = true;
            s.hs_unquiesced = false;
            s.wpr2_active = true;
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );
        assert!(nv_rs_gpu_has_quarantined_session(GPU_A));
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), -5);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_B), PmQuarantineState::None as u32);

        // 3d. Fallback engine teardown reports `wpr2_active == true` only for a valid checked
        //     nonzero WPR2 value (`v != u32::MAX && (v >> 4) != 0`), keeping `PermanentDmaQuarantined`;
        //     an all-ones `Ok(u32::MAX)` BAR0 read is treated as unavailable (identical to `Err(_)`):
        //     keeps the release gate closed (`confirmed == false`, `dma_retained = true`), does not
        //     enable Bus Master, leaves `wpr2_active == false`, and classifies as
        //     `RetryableNativeRetained`.
        {
            struct MockWpr2Regs {
                wpr2_hi: Result<u32, NvStatus>,
            }
            impl RegisterIo for MockWpr2Regs {
                fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                    if offset == riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI {
                        self.wpr2_hi
                    } else {
                        Ok(0)
                    }
                }
                fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                    Ok(())
                }
            }
            let dummy_unload = HsFalconExecParams {
                image_dma: 0x1000_0000,
                imem_off: 0,
                imem_size: 0,
                imem_pa: 0,
                imem_va: 0,
                dmem_off: 0,
                dmem_size: 0,
                dmem_pa: 0,
                dmem_va: u32::MAX,
                pkc_data_offset: 0,
                engine_id_mask: 0x1,
                ucode_id: 1,
                mailbox0_in: 0,
                mailbox1_in: 0,
                max_poll_iters: 2,
            };

            let mut active_wpr2 = MockWpr2Regs {
                wpr2_hi: Ok(0x0010_0001),
            };
            let out_active = LiveGspSession::run_fallback_engine_teardown(
                &mut active_wpr2,
                None,
                || false,
                |_| Ok(()),
                |_| {},
            );
            assert!(!out_active.confirmed);
            assert!(!out_active.hs_unquiesced);
            assert!(out_active.wpr2_active);
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                let s = &mut pool.sessions[0];
                *s = LiveGspSession::empty();
                s.gpu_id = GPU_A;
                s.dma_retained = !out_active.confirmed;
                s.hs_unquiesced = out_active.hs_unquiesced;
                s.wpr2_active = out_active.wpr2_active;
            }
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );

            // All-ones silent BAR0 read (`Ok(u32::MAX)`): release gate stays closed
            // (`confirmed == false`), Bus Master is never enabled, `wpr2_active == false`,
            // and the retained session remains `RetryableNativeRetained`.
            let mut all_ones_wpr2 = MockWpr2Regs {
                wpr2_hi: Ok(u32::MAX),
            };
            let mut bm_enabled_on_ff = false;
            let out_ff = LiveGspSession::run_fallback_engine_teardown(
                &mut all_ones_wpr2,
                Some(&dummy_unload),
                || {
                    bm_enabled_on_ff = true;
                    true
                },
                |_| Ok(()),
                |_| {},
            );
            assert!(!out_ff.confirmed);
            assert!(!out_ff.hs_unquiesced);
            assert!(!out_ff.wpr2_active);
            assert_eq!(out_ff.whi_log, u32::MAX);
            assert!(!bm_enabled_on_ff);
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                let s = &mut pool.sessions[0];
                *s = LiveGspSession::empty();
                s.gpu_id = GPU_A;
                s.dma_retained = !out_ff.confirmed;
                s.hs_unquiesced = out_ff.hs_unquiesced;
                s.wpr2_active = out_ff.wpr2_active;
            }
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::RetryableNativeRetained as u32
            );

            let mut err_wpr2 = MockWpr2Regs {
                wpr2_hi: Err(NvStatus(0x40)),
            };
            let out_err = LiveGspSession::run_fallback_engine_teardown(
                &mut err_wpr2,
                Some(&dummy_unload),
                || {
                    bm_enabled_on_ff = true;
                    true
                },
                |_| Ok(()),
                |_| {},
            );
            assert!(!out_err.confirmed);
            assert!(!out_err.hs_unquiesced);
            assert!(!out_err.wpr2_active);
            assert_eq!(out_err.whi_log, u32::MAX);
            assert!(!bm_enabled_on_ff);

            let mut cleared_wpr2 = MockWpr2Regs { wpr2_hi: Ok(0) };
            let out_clear = LiveGspSession::run_fallback_engine_teardown(
                &mut cleared_wpr2,
                None,
                || false,
                |_| Ok(()),
                |_| {},
            );
            assert!(out_clear.confirmed);
            assert!(!out_clear.hs_unquiesced);
            assert!(!out_clear.wpr2_active);
        }

        // 4. Native `hs_unquiesced` (even without `dma_retained`) -> PermanentDmaQuarantined (2),
        //    and retry helper refuses with `-5`.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            pool.sessions[0] = LiveGspSession::empty();
            pool.sessions[0].gpu_id = GPU_A;
            pool.sessions[0].hs_unquiesced = true;
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );
        assert!(nv_rs_gpu_has_quarantined_session(GPU_A));
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), -5);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_B), PmQuarantineState::None as u32);
        test_clear_sessions();

        // 5. GA10x states:
        //    - ACTIVE -> None (0)
        //    - HBM-only QUARANTINED (`dma_leaked == false`, `pending_hbm_baseline != 0`) -> None (0),
        //      so PM resume is NOT blocked and GA10x boot can retry HBM baseline restoration.
        //    - DMA-leaked QUARANTINED (`dma_leaked == true`) -> PermanentDmaQuarantined (2).
        //    - Permanent beats retryable when both exist for the same GPU.
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::ga10x::test_set_slot_state(0, GPU_A, false);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_A), PmQuarantineState::None as u32);
            assert!(!nv_rs_gpu_has_quarantined_session(GPU_A));

            crate::ga10x::test_set_slot_hbm_quarantined(0, GPU_A, 0x1234);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_A), PmQuarantineState::None as u32);
            assert!(!nv_rs_gpu_has_quarantined_session(GPU_A));

            crate::ga10x::test_set_slot_state(0, GPU_A, true);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );
            assert!(nv_rs_gpu_has_quarantined_session(GPU_A));
            assert_eq!(nv_rs_gpu_pm_quarantine_state(GPU_B), PmQuarantineState::None as u32);

            // Permanent GA10x DMA quarantine takes precedence over retryable native retention.
            test_set_session(0, GPU_A, false, true);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );
            assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), -5);
            crate::ga10x::test_clear_slots();
        }
        test_clear_sessions();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn ga10x_suspend_cleanup_distinguishes_absent_clean_and_quarantined() {
        const GPU_A: u32 = 0x0027_0000;

        // 1. Pre-existing QUARANTINED slot (no ACTIVE slot for `end` to stop):
        //    `has_slot_for` stays true -> reports quarantined (true -> -EIO), calls forget_fn,
        //    keeps ownership.
        let mut forgot = 0u32;
        let mut released = 0u32;
        let quarantined = finish_ga10x_suspend_cleanup(
            GPU_A,
            |_| crate::ga10x::Ga10xEndOutcome::Quarantined,
            |_| true,
            |_| forgot += 1,
            |_| released += 1,
        );
        assert!(quarantined);
        assert_eq!(forgot, 1);
        assert_eq!(released, 0);

        // 2. GA10x slot existed and ended cleanly (`Clean`, `has_slot_for == false`):
        //    calls forget_fn and releases ownership, returns false (clean / 0).
        forgot = 0;
        released = 0;
        let clean = finish_ga10x_suspend_cleanup(
            GPU_A,
            |_| crate::ga10x::Ga10xEndOutcome::Clean,
            |_| false,
            |_| forgot += 1,
            |_| released += 1,
        );
        assert!(!clean);
        assert_eq!(forgot, 1);
        assert_eq!(released, 1);

        // 3. No GA10x session existed (`Absent`, `has_slot_for == false`):
        //    MUST NOT call forget_fn so host-managed RMAPI objects & address-space records
        //    for non-GA10x GPUs are preserved across suspend/resume.
        forgot = 0;
        released = 0;
        let absent = finish_ga10x_suspend_cleanup(
            GPU_A,
            |_| crate::ga10x::Ga10xEndOutcome::Absent,
            |_| false,
            |_| forgot += 1,
            |_| released += 1,
        );
        assert!(!absent);
        assert_eq!(forgot, 0);
        assert_eq!(released, 1);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn teardown_diagnostic_gsp_rm_preserves_worker_owned_session_and_cleans_diagnostic() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0028_0000;

        // 1. Worker adopts/parks on session (`claim_worker_ownership == true`) -> sets `worker_owned`.
        test_set_session(0, GPU_A, true, false);
        let gen1 = test_session_gen(0);
        let mut saw_worker_owned_while_parked = false;
        let mut ctx = ();
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen1,
                true,
                &mut ctx,
                |_, pool| {
                    assert!(pool.sessions[0].worker_owned);
                },
                |_| {},
                || {
                    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
                    saw_worker_owned_while_parked = pool.sessions[0].worker_owned;
                    Ok(())
                },
            ),
            Ok(())
        );
        assert!(saw_worker_owned_while_parked);

        // While `worker_owned == true`, diagnostic last-file cleanup MUST NOT tear down the session.
        teardown_diagnostic_gsp_rm(GPU_A);
        assert!(has_session_for(GPU_A));
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.sessions[0].worker_owned);
            assert_eq!(
                classify_existing_session(&pool.sessions[0], 9, true),
                ExistingSessionAction::Busy
            );
            assert_eq!(
                classify_existing_session(&pool.sessions[0], 9, false),
                ExistingSessionAction::ReuseActive
            );
        }

        // Unconditional worker/suspend/remove teardown still tears it down and clears `worker_owned`.
        assert_eq!(teardown_gsp_rm_checked(GPU_A), Ok(()));
        assert!(!has_session_for(GPU_A));

        // 2. Diagnostic session (`worker_owned == false`) IS torn down by `teardown_diagnostic_gsp_rm`.
        test_set_session(0, GPU_A, true, false);
        let gen2 = test_session_gen(0);
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen2,
                false,
                &mut ctx,
                |_, _| {},
                |_| {},
                || Ok(()),
            ),
            Ok(())
        );
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.sessions[0].worker_owned);
        }
        teardown_diagnostic_gsp_rm(GPU_A);
        assert!(!has_session_for(GPU_A));

        // 3. When park is skipped on error, `worker_owned` is cleared before returning.
        test_set_session(0, GPU_A, true, false);
        let gen3 = test_session_gen(0);
        assert_eq!(
            run_verified_publish_and_park_inner(
                GPU_A,
                gen3,
                true,
                &mut ctx,
                |_, _| {},
                |_| {},
                || {
                    let _guard = GspSessionsGuard::acquire();
                    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                    pool.sessions[0].hs_unquiesced = true;
                },
                || unreachable!("park must not run after hs_unquiesced"),
            ),
            Err(-5)
        );
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.sessions[0].worker_owned);
        }

        test_clear_sessions();
    }

    #[test]
    fn diagnostic_boot_below_level9_reports_incomplete_teardown_and_succeeds_when_clean() {
        const GPU_A: u32 = 0x0029_0000;

        // 1. Clean teardown releases the slot and returns Ok(()).
        let mut clean = LiveGspSession::empty();
        clean.gpu_id = GPU_A;
        assert_eq!(clean.finish_diagnostic_boot_below_level9(), Ok(()));
        assert!(!clean.active);
        assert!(!clean.dma_retained);
        assert!(!clean.hs_unquiesced);
        assert_eq!(clean.gpu_id, 0);

        // 2. Retained DMA (`sysmem_flush_programmed` with null pci) -> Err(-5) and stays retained.
        let mut retained = LiveGspSession::empty();
        retained.gpu_id = GPU_A;
        retained.sysmem_flush_programmed = true;
        assert_eq!(retained.finish_diagnostic_boot_below_level9(), Err(-5));
        assert!(!retained.active);
        assert!(retained.dma_retained);
        assert_eq!(retained.gpu_id, GPU_A);

        // 3. Unquiesced session (`hs_unquiesced == true`) -> Err(-5) and stays quarantined.
        let mut unquiesced = LiveGspSession::empty();
        unquiesced.gpu_id = GPU_A;
        unquiesced.hs_unquiesced = true;
        assert_eq!(unquiesced.finish_diagnostic_boot_below_level9(), Err(-5));
        assert!(!unquiesced.active);
        assert!(unquiesced.hs_unquiesced);
        assert!(unquiesced.dma_retained);
        assert_eq!(unquiesced.gpu_id, GPU_A);
    }

    #[test]
    fn active_sec2_teardown_unavailable_wpr2_remains_retryable_while_failures_quarantine() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x002a_0000;

        struct MockActiveSec2Regs {
            gsp_reset_ok: bool,
            sec2_mailbox0: u32,
            wpr2_hi: Result<u32, NvStatus>,
            sec2_cpuctl: u32,
        }

        impl RegisterIo for MockActiveSec2Regs {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI {
                    return self.wpr2_hi;
                }
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG2 {
                    return if self.gsp_reset_ok {
                        Ok(flcn_off::HWCFG2_RESET_READY)
                    } else {
                        Err(NvStatus(0x40))
                    };
                }
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::HWCFG2 {
                    return Ok(flcn_off::HWCFG2_RESET_READY);
                }
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD {
                    return Ok(flcn_off::DMATRFCMD_IDLE);
                }
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL {
                    if (self.sec2_cpuctl & flcn_off::CPUCTL_STARTCPU) != 0 {
                        return Ok(self.sec2_cpuctl | flcn_off::CPUCTL_HALTED);
                    }
                    return Ok(self.sec2_cpuctl);
                }
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::MAILBOX0 {
                    return Ok(self.sec2_mailbox0);
                }
                Ok(0)
            }

            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL {
                    self.sec2_cpuctl = value;
                }
                Ok(())
            }
        }

        let unload_params = HsFalconExecParams {
            image_dma: 0x1000_0000,
            imem_off: 0,
            imem_size: 0,
            imem_pa: 0,
            imem_va: 0,
            dmem_off: 0,
            dmem_size: 0,
            dmem_pa: 0,
            dmem_va: u32::MAX,
            pkc_data_offset: 0,
            engine_id_mask: 0x1,
            ucode_id: 1,
            mailbox0_in: 0,
            mailbox1_in: 0,
            max_poll_iters: 4,
        };

        // 1. Active teardown with GSP reset OK + Booter Unload mailbox0 == 0 + all-ones
        //    `Ok(u32::MAX)` WPR2 read: retains DMA and disables Bus Master, leaves
        //    `hs_unquiesced == false` and `wpr2_active == false`, and classifies as
        //    `RetryableNativeRetained` so PM resume retries cleanup.
        let mut regs_ff = MockActiveSec2Regs {
            gsp_reset_ok: true,
            sec2_mailbox0: 0,
            wpr2_hi: Ok(u32::MAX),
            sec2_cpuctl: 0,
        };
        let out_ff = LiveGspSession::run_active_sec2_teardown(
            &mut regs_ff,
            &unload_params,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_ff.confirmed);
        assert!(!out_ff.hs_unquiesced);
        assert!(!out_ff.wpr2_active);
        assert_eq!(out_ff.unload_log, Some((0, 0)));
        assert_eq!(out_ff.whi_log, Some(u32::MAX));

        let mut bm_disabled = false;
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.hs_unquiesced = out_ff.hs_unquiesced;
            s.wpr2_active = out_ff.wpr2_active;
            let (quiesced, _, _) = s.teardown_quiesce_step(
                true,
                true,
                true,
                out_ff.confirmed && !s.hs_unquiesced,
                |_| unreachable!("fallback must not run after active SEC2 teardown"),
                || {
                    bm_disabled = true;
                    0
                },
                || (0, 0x10de),
            );
            assert!(!quiesced);
            s.dma_retained = !quiesced;
            assert!(s.dma_retained);
            assert!(!s.hs_unquiesced);
            assert!(!s.wpr2_active);
        }
        assert!(bm_disabled);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::RetryableNativeRetained as u32
        );

        // 2. Active teardown with `Err(_)` WPR2 read behaves identically -> RetryableNativeRetained.
        let mut regs_err = MockActiveSec2Regs {
            gsp_reset_ok: true,
            sec2_mailbox0: 0,
            wpr2_hi: Err(NvStatus(0x40)),
            sec2_cpuctl: 0,
        };
        let out_err = LiveGspSession::run_active_sec2_teardown(
            &mut regs_err,
            &unload_params,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_err.confirmed);
        assert!(!out_err.hs_unquiesced);
        assert!(!out_err.wpr2_active);

        // 3. Control: genuine Booter Unload failure (`mailbox0 != 0`) -> PermanentDmaQuarantined.
        let mut regs_bad_mb = MockActiveSec2Regs {
            gsp_reset_ok: true,
            sec2_mailbox0: 0x0000_0040,
            wpr2_hi: Ok(0),
            sec2_cpuctl: 0,
        };
        let out_bad_mb = LiveGspSession::run_active_sec2_teardown(
            &mut regs_bad_mb,
            &unload_params,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_bad_mb.confirmed);
        assert!(out_bad_mb.hs_unquiesced);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            *s = LiveGspSession::empty();
            s.gpu_id = GPU_A;
            s.dma_retained = !out_bad_mb.confirmed;
            s.hs_unquiesced = out_bad_mb.hs_unquiesced;
            s.wpr2_active = out_bad_mb.wpr2_active;
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );

        // 4. Control: checked valid nonzero WPR2 -> PermanentDmaQuarantined.
        let mut regs_wpr2_nz = MockActiveSec2Regs {
            gsp_reset_ok: true,
            sec2_mailbox0: 0,
            wpr2_hi: Ok(0x0010_0001),
            sec2_cpuctl: 0,
        };
        let out_wpr2_nz = LiveGspSession::run_active_sec2_teardown(
            &mut regs_wpr2_nz,
            &unload_params,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_wpr2_nz.confirmed);
        assert!(out_wpr2_nz.hs_unquiesced);
        assert!(out_wpr2_nz.wpr2_active);

        // 5. Control: failed GSP Falcon reset -> PermanentDmaQuarantined.
        let mut regs_reset_fail = MockActiveSec2Regs {
            gsp_reset_ok: false,
            sec2_mailbox0: 0,
            wpr2_hi: Ok(0),
            sec2_cpuctl: 0,
        };
        let out_reset_fail = LiveGspSession::run_active_sec2_teardown(
            &mut regs_reset_fail,
            &unload_params,
            |_| Ok(()),
            |_| {},
        );
        assert!(!out_reset_fail.confirmed);
        assert!(out_reset_fail.hs_unquiesced);

        test_clear_sessions();
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn access_bits_batched_drain_resumes_at_first_unvisited_slot_past_live_entries() {
        const EXPECTED_LEN: usize = 528;
        const CLIENT: u32 = 0xc1d0_2701;

        let mut session = LiveGspSession::empty();
        session.active = true;
        // Full 32-slot table:
        // - slots 0..4: failing pending_cleanup
        // - slots 4..8: live entries (must NOT be double-scanned across batches)
        // - slots 8..31: failing pending_cleanup
        // - slot 31: reclaimable pending_cleanup
        for idx in 0..32usize {
            let is_live = (4..8).contains(&idx);
            session.access_bits_owners[idx] = AccessBitsOwner {
                handle: 0xab00_9000 + idx as u32,
                client: CLIENT,
                pending_cleanup: !is_live,
            };
        }

        let mut lock_holds = 0usize;
        let mut max_attempts_per_hold = 0usize;
        let mut attempted_all: std::vec::Vec<u32> = std::vec::Vec::new();
        let mut alloc_calls = 0usize;
        let res = run_access_bits_alloc_batches(|scan_limit| {
            lock_holds += 1;
            let mut hold_attempts = 0usize;
            let mut ctx = (&mut hold_attempts, &mut attempted_all, &mut alloc_calls);
            let step = session.alloc_access_bits_owner_step(
                CLIENT,
                0xab00_90ff,
                EXPECTED_LEN,
                scan_limit,
                &mut ctx,
                |_, (_, _, allocs)| {
                    **allocs += 1;
                    Ok((RmAllocReplyStatus::FirmwareStatus(NvStatus::OK), EXPECTED_LEN))
                },
                |_, (attempts, log, _), _, h| {
                    **attempts += 1;
                    log.push(h);
                    if h == 0xab00_9000 + 31 {
                        Ok(NvStatus::OK)
                    } else {
                        Ok(NvStatus(0x40))
                    }
                },
            );
            max_attempts_per_hold = max_attempts_per_hold.max(hold_attempts);
            step
        });

        assert_eq!(res, Ok(()));
        assert_eq!(lock_holds, 7);
        assert_eq!(
            max_attempts_per_hold,
            LiveGspSession::ACCESS_BITS_DRAIN_MAX_ATTEMPTS
        );
        assert_eq!(alloc_calls, 1);
        assert_eq!(attempted_all.len(), 28);
        assert_eq!(attempted_all.last(), Some(&(0xab00_9000 + 31)));
        assert!(session.access_bits_owners[31].is_live());
        assert_eq!(session.access_bits_owners[31].handle, 0xab00_90ff);
        for idx in 4..8 {
            assert!(session.access_bits_owners[idx].is_live());
            assert_eq!(session.access_bits_owners[idx].handle, 0xab00_9000 + idx as u32);
        }
    }

    #[test]
    fn lost_device_suspend_teardown_skipped_permanently_quarantines_active_sessions() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x002b_0000;
        const GPU_B: u32 = 0x002c_0000;

        // 1. Clean active native session starts unquarantined (`None`), then transitions to
        //    `PermanentDmaQuarantined` when lost-device suspend skips teardown.
        test_set_session(0, GPU_A, true, false);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::None as u32
        );
        nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_A);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );
        assert_eq!(nv_rs_gpu_pm_retry_retained_cleanup(GPU_A), -5);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_B),
            PmQuarantineState::None as u32
        );
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.sessions[0].dma_retained);
            assert!(pool.sessions[0].hs_unquiesced);
            assert!(pool.sessions[0].pci_bus_master_disable_pending);
        }

        // 2. Calling on an unoccupied GPU ID (including 0) must not quarantine empty slots.
        nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_B);
        nv_rs_gpu_pm_mark_suspend_teardown_skipped(0);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_B),
            PmQuarantineState::None as u32
        );
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(0),
            PmQuarantineState::None as u32
        );
        test_clear_sessions();

        // 3. Active GA10x slot also transitions to `PermanentDmaQuarantined`.
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::ga10x::test_set_slot_state(0, GPU_A, false);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::None as u32
            );
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_A);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_B),
                PmQuarantineState::None as u32
            );
            crate::ga10x::test_clear_slots();
        }
    }

    #[test]
    fn lost_device_suspend_cancels_native_boot_before_bus_master_and_firmware_start() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x002d_0000;
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_1000);

        // 1. Suspend marks a `BootSlotClaim`-reserved slot BEFORE Bus Master enable:
        //    `verify_and_enable_boot_bus_master` rejects with `-EIO` without ever invoking
        //    `enable_bus_master`, retains permanent DMA quarantine across `BootSlotClaim` drop,
        //    and never publishes readiness (`verify_adoptable_active_session` fails with `-EIO`).
        {
            let claim =
                BootSlotClaim::acquire_for_pci(fake_pci, GPU_A).expect("claim native boot slot");
            test_revoke_pci_for_suspend(fake_pci);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_A);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );
            let mut bm_enable_called = false;
            let bm_res = {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                assert!(pool.sessions[claim.slot].boot_cancelled);
                assert!(pool.sessions[claim.slot].hs_unquiesced);
                assert!(pool.sessions[claim.slot].dma_retained);
                assert!(!pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
                pool.verify_and_enable_boot_bus_master(claim.slot, GPU_A, fake_pci, |_| {
                    bm_enable_called = true;
                    0
                })
            };
            assert_eq!(bm_res, Err(-5));
            assert!(!bm_enable_called);
            drop(claim);
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.has_session(GPU_A));
            let sgen = pool.sessions[0].session_gen;
            assert_eq!(pool.verify_adoptable_active_session(GPU_A, sgen), Err(-5));
            assert!(pool.has_occupied_slot(GPU_A));
        }

        // 2. Suspend marks a `BootSlotClaim`-reserved slot AFTER Bus Master enable and
        //    BEFORE `run_ga102_boot_sequence`: `mark_suspend_teardown_skipped_with` clears
        //    Bus Master under `GspSessionsGuard`, and `is_boot_claim_active` returns `false`
        //    so the worker retains DMA and aborts before starting firmware.
        test_clear_sessions();
        {
            let claim =
                BootSlotClaim::acquire_for_pci(fake_pci, GPU_A).expect("claim native boot slot");
            let mut bm_enable_calls = 0u32;
            let bm_res = {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                pool.verify_and_enable_boot_bus_master(claim.slot, GPU_A, fake_pci, |p| {
                    assert_eq!(p, fake_pci);
                    bm_enable_calls += 1;
                    0
                })
            };
            assert_eq!(bm_res, Ok(()));
            assert_eq!(bm_enable_calls, 1);

            let mut bm_clear_calls = 0u32;
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                assert!(pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
                test_revoke_pci_for_suspend(fake_pci);
                assert!(pool.mark_suspend_teardown_skipped_with(GPU_A, |p| {
                    assert_eq!(p, fake_pci);
                    bm_clear_calls += 1;
                    0
                }));
                assert_eq!(bm_clear_calls, 1);
                assert!(!pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
                assert!(pool.sessions[claim.slot].boot_cancelled);
                assert!(pool.sessions[claim.slot].hs_unquiesced);
                assert!(pool.sessions[claim.slot].dma_retained);
                assert!(!pool.sessions[claim.slot].pci_bus_master_disable_pending);
            }
            drop(claim);
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.has_session(GPU_A));
            let sgen = pool.sessions[0].session_gen;
            assert_eq!(pool.verify_adoptable_active_session(GPU_A, sgen), Err(-5));
        }

        // 3. Control: uncancelled boot reservation passes both Bus Master enable and pre-fw checks.
        test_clear_sessions();
        {
            let claim =
                BootSlotClaim::acquire_for_pci(fake_pci, GPU_A).expect("claim native boot slot");
            let mut bm_enable_calls = 0u32;
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            assert_eq!(
                pool.verify_and_enable_boot_bus_master(claim.slot, GPU_A, fake_pci, |_| {
                    bm_enable_calls += 1;
                    0
                }),
                Ok(())
            );
            assert_eq!(bm_enable_calls, 1);
            assert!(pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
            drop(_guard);
            drop(claim);
        }
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::None as u32
        );
        test_clear_sessions();
    }

    #[test]
    fn lost_device_suspend_without_existing_slot_blocks_late_boot_claim_until_resume_clears() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x002e_0000;
        const GPU_B: u32 = 0x002f_0000;
        let fake_pci_a = core::ptr::without_provenance_mut::<c_void>(0x4000_2000);
        let fake_pci_b = core::ptr::without_provenance_mut::<c_void>(0x4000_3000);
        let fake_pci_reprobed = core::ptr::without_provenance_mut::<c_void>(0x4000_4000);

        // 1. Revoke `fake_pci_a` during lost-device PM suspend when NO slot exists yet
        //    (simulating a first-open that passed precheck and is still loading firmware).
        test_revoke_pci_for_suspend(fake_pci_a);
        nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_A);
        assert!(pci_is_suspend_dma_revoked(fake_pci_a));
        assert!(!pci_is_suspend_dma_revoked(fake_pci_b));
        // No DMA was leaked because no slot existed yet.
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::None as u32
        );

        // 2. Late native and GA10x boot claims on `fake_pci_a` MUST fail closed with `-EIO`
        //    without claiming a slot, enabling Bus Master, or starting firmware.
        assert!(BootSlotClaim::acquire_for_pci(fake_pci_a, GPU_A).is_err_and(|e| e == -5));
        #[cfg(not(nv_rs_edu_guest))]
        assert!(Ga10xFallbackClaim::acquire_for_pci(fake_pci_a, GPU_A).is_err_and(|e| e == -5));
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(!pool.has_occupied_slot(GPU_A));
            assert_eq!(
                pool.classify_gpu_for_boot(fake_pci_a, GPU_A, 9, true, true)
                    .0,
                ExistingSessionAction::Busy
            );
        }

        // Unrelated `GPU_B` (`fake_pci_b`) and a freshly re-probed PCI lease
        // (`fake_pci_reprobed`) are never blocked even if >32 distinct PCI leases are revoked.
        for i in 0..40usize {
            let revoked_other =
                core::ptr::without_provenance_mut::<c_void>(0x5000_0000 + i * 0x1000);
            test_revoke_pci_for_suspend(revoked_other);
        }
        {
            let claim_b = BootSlotClaim::acquire_for_pci(fake_pci_b, GPU_B)
                .expect("unrelated GPU claim succeeds without overflow latch");
            drop(claim_b);
        }
        {
            let claim_reprobe = BootSlotClaim::acquire_for_pci(fake_pci_reprobed, GPU_A)
                .expect("fresh PCI lease after removal/re-probe is not blocked");
            drop(claim_reprobe);
        }

        // 3. Verified PM resume clears the PCI lease's revocation mark (when no permanent DMA
        //    quarantine exists), re-enabling clean boot claims for `fake_pci_a`.
        test_clear_pci_suspend_revoked(fake_pci_a);
        assert!(!pci_is_suspend_dma_revoked(fake_pci_a));
        {
            let claim_a = BootSlotClaim::acquire_for_pci(fake_pci_a, GPU_A)
                .expect("claim succeeds after resume clear");
            let mut bm_calls = 0u32;
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                assert_eq!(
                    pool.verify_and_enable_boot_bus_master(claim_a.slot, GPU_A, fake_pci_a, |_| {
                        bm_calls += 1;
                        0
                    }),
                    Ok(())
                );
                assert!(pool.is_boot_claim_active(claim_a.slot, GPU_A, fake_pci_a));
            }
            assert_eq!(bm_calls, 1);
            drop(claim_a);
        }

        // 4. When a slot IS occupied during lost-device suspend, permanent DMA quarantine
        //    stays in the session slot even across PCI removal/re-probe (fresh PCI lease).
        {
            let claim_q = BootSlotClaim::acquire_for_pci(fake_pci_a, GPU_A)
                .expect("claim before lost suspend");
            test_revoke_pci_for_suspend(fake_pci_a);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(GPU_A);
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(GPU_A),
                PmQuarantineState::PermanentDmaQuarantined as u32
            );
            drop(claim_q);
        }
        assert!(BootSlotClaim::acquire_for_pci(fake_pci_reprobed, GPU_A).is_err_and(|e| e == -16));
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(GPU_A),
            PmQuarantineState::PermanentDmaQuarantined as u32
        );

        test_clear_sessions();
    }

    #[test]
    fn native_boot_revocation_after_bus_master_stops_before_falcon_dma() {
        use super::gsp_boot_ga102::{RevocationCheckedBus, RevocationCheckedRegisters};
        use nv_rs_core::gpu::gsp_hs_falcon::{
            execute_hs_falcon_ga102, flcn_off, FalconRegs, HsFalconExecError, HsFalconExecParams,
        };

        struct MockRevocationBus {
            pci: *mut c_void,
            regs: FalconRegs,
            revoke_before_dmatrfcmd: bool,
            dmatrfcmd_writes: u32,
            cpuctl_start_writes: u32,
            fbif_ctl: u32,
            transcfg: u32,
        }

        impl RevocationCheckedBus for MockRevocationBus {
            fn read_reg(&mut self, offset: u32) -> Result<u32, i32> {
                if offset == self.regs.reg_base + flcn_off::DMACTL {
                    Ok(0)
                } else if offset == self.regs.reg_base + flcn_off::DMATRFCMD {
                    Ok(flcn_off::DMATRFCMD_IDLE)
                } else if offset == self.regs.reg_base + flcn_off::CPUCTL {
                    Ok(flcn_off::CPUCTL_HALTED)
                } else if offset == self.regs.fbif_base + flcn_off::FBIF_CTL {
                    Ok(self.fbif_ctl)
                } else if offset == self.regs.fbif_base + flcn_off::FBIF_TRANSCFG0 {
                    Ok(self.transcfg)
                } else {
                    Ok(0)
                }
            }

            fn write_reg_unless_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
                // Simulate suspend calling `nv_rs_pci_revoke_bus_master_for_suspend(lease)`
                // right before the first Falcon DMA transfer trigger (`DMATRFCMD`).
                if self.revoke_before_dmatrfcmd
                    && offset == self.regs.reg_base + flcn_off::DMATRFCMD
                {
                    test_revoke_pci_for_suspend(self.pci);
                }
                if pci_is_suspend_dma_revoked(self.pci) {
                    return Err(-5);
                }
                if offset == self.regs.reg_base + flcn_off::DMATRFCMD {
                    self.dmatrfcmd_writes += 1;
                } else if (offset == self.regs.reg_base + flcn_off::CPUCTL
                    || offset == self.regs.reg_base + flcn_off::CPUCTL_ALIAS)
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.cpuctl_start_writes += 1;
                } else if offset == self.regs.fbif_base + flcn_off::FBIF_CTL {
                    self.fbif_ctl = value;
                } else if offset == self.regs.fbif_base + flcn_off::FBIF_TRANSCFG0 {
                    self.transcfg = value;
                }
                Ok(())
            }

            fn is_suspend_revoked(&self) -> bool {
                pci_is_suspend_dma_revoked(self.pci)
            }
        }

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0030_0000;
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_6000);
        let sec2 = FalconRegs::GA102_SEC2;
        let params = HsFalconExecParams {
            image_dma: 0x1000_0000,
            imem_off: 0,
            imem_size: 0x100,
            imem_pa: 0,
            imem_va: 0,
            dmem_off: 0x100,
            dmem_size: 0x100,
            dmem_pa: 0,
            dmem_va: u32::MAX,
            pkc_data_offset: 0,
            engine_id_mask: 1,
            ucode_id: 1,
            mailbox0_in: 0,
            mailbox1_in: 0,
            max_poll_iters: 16,
        };

        // 1. Revocation races AFTER `verify_and_enable_boot_bus_master` and right BEFORE
        //    Falcon DMA (`DMATRFCMD`): interlocked write rejects with `-EIO`, zero Falcon DMA
        //    or CPU-start writes reach hardware, and boot aborts immediately without polling.
        {
            let claim =
                BootSlotClaim::acquire_for_pci(fake_pci, GPU_A).expect("claim native boot slot");
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                assert_eq!(
                    pool.verify_and_enable_boot_bus_master(claim.slot, GPU_A, fake_pci, |_| 0),
                    Ok(())
                );
                assert!(pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
            }
            let mut bus = MockRevocationBus {
                pci: fake_pci,
                regs: sec2,
                revoke_before_dmatrfcmd: true,
                dmatrfcmd_writes: 0,
                cpuctl_start_writes: 0,
                fbif_ctl: 0,
                transcfg: 0,
            };
            let mut checked = RevocationCheckedRegisters::new(&mut bus);
            let mut delays_after_revoke = 0u32;
            let res = execute_hs_falcon_ga102(&mut checked, sec2, &params, |_| {
                if pci_is_suspend_dma_revoked(fake_pci) {
                    delays_after_revoke += 1;
                }
            });
            assert!(matches!(res, Err(HsFalconExecError::Unquiesced { .. })));
            assert!(checked.revoked);
            assert_eq!(delays_after_revoke, 0);
            assert_eq!(bus.dmatrfcmd_writes, 0);
            assert_eq!(bus.cpuctl_start_writes, 0);
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
                assert!(!pool.is_boot_claim_active(claim.slot, GPU_A, fake_pci));
            }
            drop(claim);
        }

        // 2. Control: without revocation, Falcon DMA and CPU start succeed cleanly.
        test_clear_sessions();
        {
            let claim =
                BootSlotClaim::acquire_for_pci(fake_pci, GPU_A).expect("claim native boot slot");
            {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                assert_eq!(
                    pool.verify_and_enable_boot_bus_master(claim.slot, GPU_A, fake_pci, |_| 0),
                    Ok(())
                );
            }
            let mut bus = MockRevocationBus {
                pci: fake_pci,
                regs: sec2,
                revoke_before_dmatrfcmd: false,
                dmatrfcmd_writes: 0,
                cpuctl_start_writes: 0,
                fbif_ctl: 0,
                transcfg: 0,
            };
            let mut checked = RevocationCheckedRegisters::new(&mut bus);
            let res = execute_hs_falcon_ga102(&mut checked, sec2, &params, |_| {});
            assert!(res.is_ok());
            assert!(!checked.revoked);
            assert_eq!(bus.dmatrfcmd_writes, 2); // 1 IMEM block + 1 DMEM block
            assert_eq!(bus.cpuctl_start_writes, 1);
            drop(claim);
        }
        test_clear_sessions();
    }

    #[test]
    fn topology_probe_distinguishes_suspend_revocation_cancellation_from_ordinary_fallback() {
        use super::gsp_boot_ga102::{run_topology_probe_sequence, TopologyProbeOutcome};

        let mut valid_main = [0u8; 4 + 8 * 8];
        wr_u32_le(&mut valid_main, 8, 6); // fbp_count
        wr_u32_le(&mut valid_main, 16, 384); // bus_width
        wr_u32_le(&mut valid_main, 24, 15); // ram_type
        wr_u32_le(&mut valid_main, 32, 0x3f); // fbp_mask
        wr_u32_le(&mut valid_main, 40, 6144); // l2_size
        wr_u32_le(&mut valid_main, 48, 12); // ltc_count
        wr_u32_le(&mut valid_main, 56, 48); // lts_count
        wr_u32_le(&mut valid_main, 64, 0xfff); // ltc_mask

        // 1. Revoked before main RPC -> Cancelled immediately, neither RPC runs.
        let mut main_ran = false;
        let mut swizzle_ran = false;
        let mut unit_ctx = ();
        assert_eq!(
            run_topology_probe_sequence(
                &mut unit_ctx,
                |_| true,
                |_| {
                    main_ran = true;
                    Ok(valid_main)
                },
                |_| {
                    swizzle_ran = true;
                    Ok(Some(0x1000))
                },
            ),
            TopologyProbeOutcome::Cancelled
        );
        assert!(!main_ran);
        assert!(!swizzle_ran);

        // 2. Ordinary main RPC failure while lease is live -> Fallback (preserves boot).
        swizzle_ran = false;
        assert_eq!(
            run_topology_probe_sequence(
                &mut unit_ctx,
                |_| false,
                |_| Err(false),
                |_| {
                    swizzle_ran = true;
                    Ok(Some(0x1000))
                },
            ),
            TopologyProbeOutcome::Fallback
        );
        assert!(!swizzle_ran);

        // 3. Revocation during main RPC (e.g., queue-head doorbell rejected) -> Cancelled.
        swizzle_ran = false;
        assert_eq!(
            run_topology_probe_sequence(
                &mut unit_ctx,
                |_| false,
                |_| Err(true),
                |_| {
                    swizzle_ran = true;
                    Ok(Some(0x1000))
                },
            ),
            TopologyProbeOutcome::Cancelled
        );
        assert!(!swizzle_ran);

        // 4. Revocation landing AFTER main RPC and BEFORE swizzle RPC -> Cancelled without
        //    submitting the second RPC.
        let mut revoked = false;
        swizzle_ran = false;
        assert_eq!(
            run_topology_probe_sequence(
                &mut revoked,
                |rev| *rev,
                |rev| {
                    *rev = true;
                    Ok(valid_main)
                },
                |_| {
                    swizzle_ran = true;
                    Ok(Some(0x1000))
                },
            ),
            TopologyProbeOutcome::Cancelled
        );
        assert!(!swizzle_ran);

        // 5. Revocation during swizzle RPC -> Cancelled (NOT treated as ordinary swizzle None).
        assert_eq!(
            run_topology_probe_sequence(&mut unit_ctx, |_| false, |_| Ok(valid_main), |_| Err(true)),
            TopologyProbeOutcome::Cancelled
        );

        // 6. Ordinary swizzle RPC error while lease is live -> Probed with swizzle = None.
        match run_topology_probe_sequence(
            &mut unit_ctx,
            |_| false,
            |_| Ok(valid_main),
            |_| Err(false),
        ) {
            TopologyProbeOutcome::Probed(t) => {
                assert_eq!(t.bus_width, 384);
                assert_eq!(t.bank_swizzle_alignment, None);
            }
            other => panic!("expected Probed with swizzle=None, got {other:?}"),
        }

        // 7. Full live probe succeeds with swizzle alignment.
        match run_topology_probe_sequence(
            &mut unit_ctx,
            |_| false,
            |_| Ok(valid_main),
            |_| Ok(Some(0x2000)),
        ) {
            TopologyProbeOutcome::Probed(t) => {
                assert_eq!(t.bus_width, 384);
                assert_eq!(t.bank_swizzle_alignment, Some(0x2000));
            }
            other => panic!("expected Probed with swizzle=Some(0x2000), got {other:?}"),
        }
    }

    #[test]
    fn teardown_sec2_path_blocks_reset_and_launch_writes_after_suspend_revocation() {
        use super::gsp_boot_ga102::{RevocationCheckedBus, RevocationCheckedRegisters};
        use nv_rs_core::gpu::gsp_hs_falcon::{flcn_off, FalconRegs, HsFalconExecParams};

        struct TeardownMockBus {
            pci: *mut c_void,
            revoke_on_reset: bool,
            reset_writes: u32,
            launch_writes: u32,
        }

        impl RevocationCheckedBus for TeardownMockBus {
            fn read_reg(&mut self, offset: u32) -> Result<u32, i32> {
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::DMACTL
                    || offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMACTL
                {
                    Ok(0)
                } else {
                    Ok(0)
                }
            }

            fn write_reg_unless_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
                if self.revoke_on_reset
                    && offset == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE
                {
                    test_revoke_pci_for_suspend(self.pci);
                }
                if pci_is_suspend_dma_revoked(self.pci) {
                    return Err(-5);
                }
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE
                    || offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE
                {
                    self.reset_writes += 1;
                } else if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.launch_writes += 1;
                }
                Ok(())
            }

            fn is_suspend_revoked(&self) -> bool {
                pci_is_suspend_dma_revoked(self.pci)
            }
        }

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_7000);
        let params = HsFalconExecParams {
            image_dma: 0x2000_0000,
            imem_off: 0,
            imem_size: 0x100,
            imem_pa: 0,
            imem_va: 0,
            dmem_off: 0x100,
            dmem_size: 0x100,
            dmem_pa: 0,
            dmem_va: u32::MAX,
            pkc_data_offset: 0,
            engine_id_mask: 1,
            ucode_id: 1,
            mailbox0_in: 0xff,
            mailbox1_in: 0xff,
            max_poll_iters: 16,
        };
        let mut bus = TeardownMockBus {
            pci: fake_pci,
            revoke_on_reset: true,
            reset_writes: 0,
            launch_writes: 0,
        };
        let mut checked = RevocationCheckedRegisters::new(&mut bus);
        let mut fwsec_sb_called = false;
        let outcome = LiveGspSession::run_active_sec2_teardown(
            &mut checked,
            &params,
            |_| {
                fwsec_sb_called = true;
                Ok(())
            },
            |_| {},
        );
        assert!(!outcome.confirmed);
        assert!(outcome.hs_unquiesced);
        assert!(checked.revoked);
        assert!(!fwsec_sb_called);
        assert_eq!(bus.reset_writes, 0);
        assert_eq!(bus.launch_writes, 0);

        test_clear_sessions();
    }

    #[test]
    fn failed_runtime_park_restores_node_gpu_facts_and_fallback_clears_topology() {
        use nv_rs_abi::{CardInfo, PciInfo};
        use nv_rs_core::rmapi::gpu::{FbTopology, GpuFacts};
        use nv_rs_core::rmapi::memory::VideoRegion;
        use nv_rs_core::rmapi::node::{ControlNode, GspGpuFactsSnapshot};
        use nv_rs_core::rmapi::system::Gpu;

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0031_0000;

        let mut node = std::boxed::Box::new(ControlNode::<4, 16>::new());
        let facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x10de_1537, 0xa1);
        let initial_vram = facts.vram_total_bytes;
        let initial_subrev = facts.props.subrevision;
        assert!(!facts.gpu_initialized);
        assert_eq!(facts.video, None);
        assert_eq!(facts.fb_topology, None);
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 0x31,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2504,
                    },
                    gpu_id: GPU_A,
                    interrupt_line: 0,
                    reg_address: 0xde00_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x40_0000_0000,
                    fb_size: 0x3_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();

        let topo1 = FbTopology {
            bus_width: 192,
            ram_type: 15,
            fbp_count: 3,
            fbp_mask: 0x7,
            ltc_count: 6,
            ltc_mask: 0x3f,
            lts_count: 24,
            l2_size: 3072,
            bank_swizzle_alignment: Some(0x1000),
        };
        let topo2 = FbTopology {
            bus_width: 384,
            ram_type: 15,
            fbp_count: 6,
            fbp_mask: 0x3f,
            ltc_count: 12,
            ltc_mask: 0xfff,
            lts_count: 48,
            l2_size: 6144,
            bank_swizzle_alignment: Some(0x2000),
        };
        let uuid1 = [0x11u8; 16];
        let mut name1 = [0u8; 64];
        name1[..7].copy_from_slice(b"RTX3060");
        let mut short1 = [0u8; 64];
        short1[..5].copy_from_slice(b"GA106");

        struct NodeCtx<'a> {
            node: &'a mut ControlNode<4, 16>,
            snap: GspGpuFactsSnapshot,
            captured: bool,
        }

        let set_session_facts =
            |uuid: [u8; 16],
             name: [u8; 64],
             short: [u8; 64],
             sub_rev: u8,
             base: u64,
             end: u64,
             total: u64,
             topo: Option<FbTopology>| {
                let _guard = GspSessionsGuard::acquire();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                let s = &mut pool.sessions[0];
                s.has_static_info = true;
                s.static_info.gpu_uuid = uuid;
                s.static_info.gpu_name = name;
                s.static_info.gpu_short_name = short;
                s.static_info.chip_sub_rev = sub_rev;
                s.published_usable_base = base;
                s.published_client_end = end;
                s.published_vram_total_bytes = total;
                #[cfg(not(nv_rs_edu_guest))]
                {
                    s.published_fb_topology = topo;
                }
                #[cfg(nv_rs_edu_guest)]
                let _ = topo;
            };

        // 1. First open where park fails (-EIO): snapshot taken by the shared production
        //    publisher (`publish_gsp_session_facts_with` -> `snapshot_and_publish_gsp_session_facts`)
        //    is restored under NodeLockGuard, clearing VRAM window, topology, static info, and
        //    gpu_initialized back to pre-open state while preserving DMA quarantine.
        test_set_session(0, GPU_A, true, false);
        let gen1 = test_session_gen(0);
        set_session_facts(
            uuid1,
            name1,
            short1,
            2,
            0x20_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            Some(topo1),
        );
        {
            let mut ctx = NodeCtx {
                node: node.as_mut(),
                snap: GspGpuFactsSnapshot::empty(),
                captured: false,
            };
            assert_eq!(
                run_verified_publish_and_park(
                    GPU_A,
                    gen1,
                    true,
                    &mut ctx,
                    |c, pool| {
                        c.captured = publish_gsp_session_facts_with(
                            pool,
                            GPU_A,
                            gen1,
                            &mut c.snap,
                            |id, base, end, total, info, topo, out| {
                                c.node.snapshot_and_publish_gsp_session_facts(
                                    id, base, end, total, info, topo, out,
                                )
                            },
                        );
                        assert!(c.captured);
                        // Verify facts really were written during publish before park failed.
                        let f = c.node.gpus.facts(GPU_A).unwrap();
                        assert!(f.gpu_initialized);
                        #[cfg(not(nv_rs_edu_guest))]
                        assert_eq!(f.fb_topology, Some(topo1));
                        #[cfg(nv_rs_edu_guest)]
                        assert_eq!(f.fb_topology, None);
                    },
                    |c| {
                        assert!(TEST_NODE_LOCK.load(core::sync::atomic::Ordering::Acquire));
                        if c.captured {
                            c.node.restore_gsp_gpu_facts(GPU_A, &c.snap);
                        }
                    },
                    || Err(-5),
                ),
                Err(-5)
            );
        }
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert_eq!(f.video, None);
            assert_eq!(f.vram_total_bytes, initial_vram);
            assert_eq!(f.fb_topology, None);
            assert!(!f.gpu_initialized);
            assert_eq!(f.uuid, [0u8; 16]);
            assert_eq!(f.gpu_name, [0u8; 64]);
            assert_eq!(f.props.subrevision, initial_subrev);
            assert_eq!(node.gpus.gpu_short_name(GPU_A), [0u8; 64]);

            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let s = &pool.sessions[0];
            assert!(!s.active);
            assert!(s.hs_unquiesced);
            assert!(s.dma_retained);
            assert!(s.boot_cancelled);
        }

        // 2. Successful start with `TopologyProbeOutcome::Probed(topo1)`: facts stay published.
        test_set_session(0, GPU_A, true, false);
        let gen2 = test_session_gen(0);
        set_session_facts(
            uuid1,
            name1,
            short1,
            2,
            0x20_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            Some(topo1),
        );
        {
            let mut ctx = NodeCtx {
                node: node.as_mut(),
                snap: GspGpuFactsSnapshot::empty(),
                captured: false,
            };
            assert_eq!(
                run_verified_publish_and_park(
                    GPU_A,
                    gen2,
                    true,
                    &mut ctx,
                    |c, pool| {
                        c.captured = publish_gsp_session_facts_with(
                            pool,
                            GPU_A,
                            gen2,
                            &mut c.snap,
                            |id, base, end, total, info, topo, out| {
                                c.node.snapshot_and_publish_gsp_session_facts(
                                    id, base, end, total, info, topo, out,
                                )
                            },
                        );
                        assert!(c.captured);
                    },
                    |_| unreachable!("restore must not run when park succeeds"),
                    || Ok(()),
                ),
                Ok(())
            );
        }
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert_eq!(
                f.video,
                Some(VideoRegion {
                    base: 0x20_0000,
                    last: 0x1_ffff_ffff,
                })
            );
            assert_eq!(f.vram_total_bytes, 0x3_0000_0000);
            #[cfg(not(nv_rs_edu_guest))]
            assert_eq!(f.fb_topology, Some(topo1));
            #[cfg(nv_rs_edu_guest)]
            assert_eq!(f.fb_topology, None);
            assert!(f.gpu_initialized);
            assert_eq!(f.uuid, uuid1);
            assert_eq!(f.gpu_name, name1);
            assert_eq!(f.props.subrevision, 2);
            assert_eq!(node.gpus.gpu_short_name(GPU_A), short1);
        }

        // 3. Clean restart publishing `TopologyProbeOutcome::Fallback` (`fb_topology = None`)
        //    clears the stale `Some(topo1)` override so RMAPI uses the GA10x fallback.
        test_set_session(0, GPU_A, true, false);
        let gen3 = test_session_gen(0);
        set_session_facts(
            uuid1,
            name1,
            short1,
            2,
            0x40_0000,
            0x2_4000_0000,
            0x3_0000_0000,
            None,
        );
        {
            let mut ctx = NodeCtx {
                node: node.as_mut(),
                snap: GspGpuFactsSnapshot::empty(),
                captured: false,
            };
            assert_eq!(
                run_verified_publish_and_park(
                    GPU_A,
                    gen3,
                    true,
                    &mut ctx,
                    |c, pool| {
                        c.captured = publish_gsp_session_facts_with(
                            pool,
                            GPU_A,
                            gen3,
                            &mut c.snap,
                            |id, base, end, total, info, topo, out| {
                                c.node.snapshot_and_publish_gsp_session_facts(
                                    id, base, end, total, info, topo, out,
                                )
                            },
                        );
                        assert!(c.captured);
                    },
                    |_| unreachable!("restore must not run when park succeeds"),
                    || Ok(()),
                ),
                Ok(())
            );
        }
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert_eq!(
                f.video,
                Some(VideoRegion {
                    base: 0x40_0000,
                    last: 0x2_3fff_ffff,
                })
            );
            assert_eq!(f.fb_topology, None);
            assert!(f.gpu_initialized);
        }

        // 4. Subsequent restart whose park fails restores the exact prior session's snapshot
        //    (keeping `0x40_0000..=0x2_3fff_ffff` and `fb_topology = None`, retracting `topo2`).
        test_set_session(0, GPU_A, true, false);
        let gen4 = test_session_gen(0);
        set_session_facts(
            [0x22u8; 16],
            name1,
            short1,
            5,
            0x80_0000,
            0x4_0000_0000,
            0x6_0000_0000,
            Some(topo2),
        );
        {
            let mut ctx = NodeCtx {
                node: node.as_mut(),
                snap: GspGpuFactsSnapshot::empty(),
                captured: false,
            };
            assert_eq!(
                run_verified_publish_and_park(
                    GPU_A,
                    gen4,
                    true,
                    &mut ctx,
                    |c, pool| {
                        c.captured = publish_gsp_session_facts_with(
                            pool,
                            GPU_A,
                            gen4,
                            &mut c.snap,
                            |id, base, end, total, info, topo, out| {
                                c.node.snapshot_and_publish_gsp_session_facts(
                                    id, base, end, total, info, topo, out,
                                )
                            },
                        );
                        assert!(c.captured);
                    },
                    |c| {
                        if c.captured {
                            c.node.restore_gsp_gpu_facts(GPU_A, &c.snap);
                        }
                    },
                    || Err(-5),
                ),
                Err(-5)
            );
        }
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert_eq!(
                f.video,
                Some(VideoRegion {
                    base: 0x40_0000,
                    last: 0x2_3fff_ffff,
                })
            );
            assert_eq!(f.vram_total_bytes, 0x3_0000_0000);
            assert_eq!(f.fb_topology, None);
            assert!(f.gpu_initialized);
            assert_eq!(f.uuid, uuid1);
            assert_eq!(f.props.subrevision, 2);
        }

        test_clear_sessions();
    }

    #[test]
    fn query_state_01b2_returns_gpu_is_lost_when_revoked_or_quarantined_preserving_facts() {
        use nv_rs_abi::{CardInfo, PciInfo};
        use nv_rs_core::rmapi::channel::{
            ContextBuffer, Engine, GrObject, Instance, KernelIds, Phase, RamfcPolicy, RUNQUEUES,
        };
        use nv_rs_core::rmapi::gpu::{
            FbTopology, GpuFacts, CLASS_DEVICE, CLASS_SUBDEVICE, CMD_GPU_QUERY_STATE_01B2,
        };
        use nv_rs_core::rmapi::memory::NoOs;
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::node::{Call, ControlNode, Step};
        use nv_rs_core::rmapi::server::Caller;
        use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};
        use nv_rs_core::rmapi::system::Gpu;
        use nv_rs_core::rmapi::{escape, status};

        struct VecSlots<T>(std::vec::Vec<Option<T>>);
        impl<T> SlotStorage<T> for VecSlots<T> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[Option<T>] { &self.0 }
            fn as_mut_slice(&mut self) -> &mut [Option<T>] { &mut self.0 }
            fn push_none(&mut self) -> Option<usize> {
                let idx = self.0.len();
                self.0.push(None);
                Some(idx)
            }
        }
        struct VecBuf<T>(std::vec::Vec<T>);
        impl<T> VecStorage<T> for VecBuf<T> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[T] { &self.0 }
            fn as_mut_slice(&mut self) -> &mut [T] { &mut self.0 }
            fn clear(&mut self) { self.0.clear(); }
            fn try_push(&mut self, value: T) -> bool { self.0.push(value); true }
        }
        struct TestHostAlloc;
        impl RmAlloc for TestHostAlloc {
            type Slots<T> = VecSlots<T>;
            type Vec<T> = VecBuf<T>;
        }

        struct SessionStateEngine;
        impl Engine for SessionStateEngine {
            fn present(&self, _: u32) -> bool { false }
            fn kernel_ids(&mut self, _: u32) -> KernelIds {
                KernelIds { channel_blocks: 0, groups: 0, channels: 0 }
            }
            fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> { None }
            fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
                RamfcPolicy { flag_3f9: false, engine_mode_84c: None, subdevice: 0 }
            }
            fn timestamp(&mut self, _: u32) -> [u32; 2] { [0, 0] }
            fn dummy_page(&mut self, _: u32) -> Option<u64> { None }
            fn method_buffers_alloc(&mut self, _: u32, _: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn method_buffers_free(&mut self, _: u32, _: u32) {}
            fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
            fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
            fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn instance_flush(&mut self, _: u32, _: Instance) {}
            fn instance_modify(&mut self, _: u32, _: Instance, _: u32, _: u32, _: u32) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn bind(&mut self, _: u32, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn enable(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn disable(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn channel_idle(&mut self, _: u32, _: u32) {}
            fn unbind(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn channel_status(&mut self, _: u32, _: u32) -> u32 { 0 }
            fn bus_flush(&mut self, _: u32) {}
            fn runlist_flush(&mut self, _: u32) {}
            fn runlist_begin(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn runlist_wait(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> NvStatus { status::NOT_SUPPORTED }
            fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> NvStatus { status::NOT_SUPPORTED }
            fn runlist_submit(&mut self, _: u32, _: u32) -> NvStatus { status::NOT_SUPPORTED }
            fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn preempt_group(&mut self, _: u32, _: u32, _: bool, _: Option<u32>) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn video_notify_begin(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn video_notify_write(&mut self, _: u32, _: u64, _: u64, _: &[u8]) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn video_notify_end(&mut self, _: u32, _: u64) {}
            fn gr_object_alloc(&mut self, _: u32, _: &GrObject) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn gr_object_free(&mut self, _: u32, _: &GrObject) {}
            fn gr_context_buffers(
                &mut self,
                _: u32,
                _: u32,
                _: &mut [ContextBuffer; 16],
            ) -> Result<usize, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn gpu_is_lost(&self, gpu: u32) -> bool {
                gpu_is_revoked_or_quarantined(gpu)
            }
        }

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0000_0700;
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_a000);

        let mut node = std::boxed::Box::new(ControlNode::<4, 16, TestHostAlloc>::new());
        let facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x10de_1537, 0xa1);
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 7,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2504,
                    },
                    gpu_id: GPU_A,
                    interrupt_line: 0,
                    reg_address: 0xde00_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x40_0000_0000,
                    fb_size: 0x3_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();

        let topo = FbTopology {
            bus_width: 192,
            ram_type: 15,
            fbp_count: 3,
            fbp_mask: 0x7,
            ltc_count: 6,
            ltc_mask: 0x3f,
            lts_count: 24,
            l2_size: 3072,
            bank_swizzle_alignment: Some(0x1000),
        };
        let uuid = [0x33u8; 16];
        let mut name = [0u8; 64];
        name[..7].copy_from_slice(b"RTX3060");
        let mut short_name = [0u8; 64];
        short_name[..5].copy_from_slice(b"GA106");
        node.gpu_open(0).unwrap();
        node.publish_gsp_session_facts(
            GPU_A,
            0x20_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            Some((&uuid, &name, &short_name, 3)),
            Some(topo),
        );
        assert!(node.gpus.facts(GPU_A).unwrap().gpu_initialized);

        let caller = Caller {
            owner: 1,
            pid: 42,
            admin: true,
            gpu_access: !0u32,
            pinned: false,
        };
        let mut os = NoOs;
        let mut engine = SessionStateEngine;

        let run_call = |node: &mut ControlNode<4, 16, TestHostAlloc>,
                        os: &mut NoOs,
                        engine: &mut SessionStateEngine,
                        call: &Call,
                        top: &mut [u8],
                        params: &mut [u8]|
         -> i32 {
            let mut writes = UserWrites::default();
            match node.prepare(call, top) {
                Step::Finish(rc) => rc,
                Step::Copy { len, .. } => node.execute_full(
                    os,
                    engine,
                    call,
                    top,
                    &mut params[..len],
                    &mut [],
                    &mut writes,
                ),
            }
        };

        // Allocate root client, device, and subdevice handles (`NVOS64_PARAMETERS`, 0x30 B).
        let mut alloc_root = [0u8; 0x30];
        assert_eq!(
            run_call(
                node.as_mut(),
                &mut os,
                &mut engine,
                &Call { caller, escape: escape::RM_ALLOC, control_node: true },
                &mut alloc_root,
                &mut [],
            ),
            0
        );
        assert_eq!(rd_u32_le(&alloc_root, 40), 0);
        let h_client = rd_u32_le(&alloc_root, 8);

        let mut dev_params = [0u8; 56];
        wr_u32_le(&mut dev_params, 4, h_client);
        dev_params[48] = 2;
        let mut alloc_dev = [0u8; 0x30];
        wr_u32_le(&mut alloc_dev, 0, h_client);
        wr_u32_le(&mut alloc_dev, 4, h_client);
        wr_u32_le(&mut alloc_dev, 12, CLASS_DEVICE);
        wr_u32_le(&mut alloc_dev, 16, 0x1000);
        assert_eq!(
            run_call(
                node.as_mut(),
                &mut os,
                &mut engine,
                &Call { caller, escape: escape::RM_ALLOC, control_node: true },
                &mut alloc_dev,
                &mut dev_params,
            ),
            0
        );
        assert_eq!(rd_u32_le(&alloc_dev, 40), 0);
        let h_dev = rd_u32_le(&alloc_dev, 8);

        let mut sub_params = [0u8; 4];
        let mut alloc_sub = [0u8; 0x30];
        wr_u32_le(&mut alloc_sub, 0, h_client);
        wr_u32_le(&mut alloc_sub, 4, h_dev);
        wr_u32_le(&mut alloc_sub, 12, CLASS_SUBDEVICE);
        wr_u32_le(&mut alloc_sub, 16, 0x1000);
        assert_eq!(
            run_call(
                node.as_mut(),
                &mut os,
                &mut engine,
                &Call { caller, escape: escape::RM_ALLOC, control_node: true },
                &mut alloc_sub,
                &mut sub_params,
            ),
            0
        );
        assert_eq!(rd_u32_le(&alloc_sub, 40), 0);
        let h_sub = rd_u32_le(&alloc_sub, 8);

        let query_01b2 = |node: &mut ControlNode<4, 16, TestHostAlloc>,
                          os: &mut NoOs,
                          engine: &mut SessionStateEngine|
         -> (u32, [u8; 4]) {
            let mut top = [0u8; 0x20];
            wr_u32_le(&mut top, 0, h_client);
            wr_u32_le(&mut top, 4, h_sub);
            wr_u32_le(&mut top, 8, CMD_GPU_QUERY_STATE_01B2);
            wr_u32_le(&mut top, 16, 0x1000);
            wr_u32_le(&mut top, 24, 4);
            let mut params = [0xa5u8; 4];
            assert_eq!(
                run_call(
                    node,
                    os,
                    engine,
                    &Call { caller, escape: escape::RM_CONTROL, control_node: true },
                    &mut top,
                    &mut params,
                ),
                0
            );
            (rd_u32_le(&top, 28), params)
        };

        // 1. Live active unrevoked native session -> OK + RECOVERY_ACTION_NONE (0).
        test_set_session(0, GPU_A, true, false);
        {
            let _guard = GspSessionsGuard::acquire();
            unsafe {
                (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0].pci = fake_pci;
            }
        }
        assert_eq!(query_01b2(node.as_mut(), &mut os, &mut engine), (0, [0; 4]));

        // 2. Suspend DMA revocation on native session -> GPU_IS_LOST (0xf) even though
        //    gpu_initialized == true, while identity and topology stay untouched.
        test_revoke_pci_for_suspend(fake_pci);
        let (st, params) = query_01b2(node.as_mut(), &mut os, &mut engine);
        assert_eq!(st, 0xf);
        assert_eq!(params, [0xa5u8; 4]);
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert!(f.gpu_initialized);
            assert_eq!(f.uuid, uuid);
            assert_eq!(f.gpu_name, name);
            assert_eq!(f.props.subrevision, 3);
            assert_eq!(f.fb_topology, Some(topo));
            assert_eq!(node.gpus.gpu_short_name(GPU_A), short_name);
        }

        // 3. Clearing revocation restores OK + RECOVERY_ACTION_NONE (0).
        test_clear_pci_suspend_revoked(fake_pci);
        assert_eq!(query_01b2(node.as_mut(), &mut os, &mut engine), (0, [0; 4]));

        // 4. Permanent quarantine after failed park (active == false, hs_unquiesced == true,
        //    dma_retained == true) with stale gpu_initialized == true -> GPU_IS_LOST (0xf),
        //    preserving restored identity and topology.
        {
            let _guard = GspSessionsGuard::acquire();
            let s = unsafe { &mut (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0] };
            s.active = false;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        let (st, _) = query_01b2(node.as_mut(), &mut os, &mut engine);
        assert_eq!(st, 0xf);
        {
            let f = node.gpus.facts(GPU_A).unwrap();
            assert_eq!(f.uuid, uuid);
            assert_eq!(f.gpu_name, name);
            assert_eq!(f.props.subrevision, 3);
            assert_eq!(f.fb_topology, Some(topo));
            assert_eq!(node.gpus.gpu_short_name(GPU_A), short_name);
        }

        // 5. Retryable retained native session (dma_retained == true, hs_unquiesced == false)
        //    -> GPU_IS_LOST (0xf).
        {
            let _guard = GspSessionsGuard::acquire();
            let s = unsafe { &mut (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0] };
            s.hs_unquiesced = false;
            s.dma_retained = true;
        }
        let (st, _) = query_01b2(node.as_mut(), &mut os, &mut engine);
        assert_eq!(st, 0xf);

        test_clear_sessions();
    }

    #[test]
    fn boot_status_queue_poll_aborts_immediately_on_suspend_revocation() {
        use super::gsp_boot_ga102::{poll_until_ready_or_revoked, BootExecError, BootPollStep};

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_8000);

        // 1. Already revoked before first poll -> aborts immediately with unquiesced -EIO (0 steps/delays).
        test_revoke_pci_for_suspend(fake_pci);
        let mut steps = 0u32;
        let mut delays = 0u32;
        assert_eq!(
            poll_until_ready_or_revoked::<u32>(
                GSP_BOOT_POLL_ITERS,
                || pci_is_suspend_dma_revoked(fake_pci),
                || {
                    steps += 1;
                    Ok(BootPollStep::Pending)
                },
                || delays += 1,
            ),
            Err(BootExecError::unquiesced(-5))
        );
        assert_eq!((steps, delays), (0, 0));

        // 2. Revoked mid-poll (after 3 pending iterations) -> aborts on next iteration instead
        //    of spinning for GSP_BOOT_POLL_ITERS (~15s).
        test_clear_pci_suspend_revoked(fake_pci);
        steps = 0;
        delays = 0;
        assert_eq!(
            poll_until_ready_or_revoked::<u32>(
                GSP_BOOT_POLL_ITERS,
                || pci_is_suspend_dma_revoked(fake_pci),
                || {
                    steps += 1;
                    if steps == 3 {
                        test_revoke_pci_for_suspend(fake_pci);
                    }
                    Ok(BootPollStep::Pending)
                },
                || delays += 1,
            ),
            Err(BootExecError::unquiesced(-5))
        );
        assert_eq!((steps, delays), (3, 3));

        // 3. Control: live lease completes cleanly on Ready without revocation.
        test_clear_pci_suspend_revoked(fake_pci);
        steps = 0;
        delays = 0;
        assert_eq!(
            poll_until_ready_or_revoked::<u32>(
                16,
                || pci_is_suspend_dma_revoked(fake_pci),
                || {
                    steps += 1;
                    if steps == 2 {
                        Ok(BootPollStep::Ready(42))
                    } else {
                        Ok(BootPollStep::Pending)
                    }
                },
                || delays += 1,
            ),
            Ok(Some(42))
        );
        assert_eq!((steps, delays), (2, 1));

        test_clear_sessions();
    }

    #[test]
    fn lockfree_session_and_loss_queries_do_not_acquire_sessions_lock() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x0033_0000;
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_b000);

        test_set_session(0, GPU_A, true, false);
        {
            let _guard = GspSessionsGuard::acquire();
            unsafe {
                (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0].pci = fake_pci;
            }
        }

        // Hold `GspSessionsGuard` while invoking every ioctl-path query: if any of them
        // attempted to acquire `GspSessionsGuard` (`TEST_GSP_SESSIONS_LOCK`), this would
        // self-deadlock immediately.
        {
            let _held = GspSessionsGuard::acquire();
            assert!(any_active_session());
            assert!(has_active_session(GPU_A));
            assert!(has_active_session(0));
            assert!(has_session_for(GPU_A));
            assert!(!gpu_is_revoked_or_quarantined(GPU_A));

            test_revoke_pci_for_suspend(fake_pci);
            assert!(gpu_is_revoked_or_quarantined(GPU_A));
            test_clear_pci_suspend_revoked(fake_pci);
            assert!(!gpu_is_revoked_or_quarantined(GPU_A));
        }

        // Deactivate and quarantine -> drop of `GspSessionsGuard` publishes shadow atomics.
        {
            let _guard = GspSessionsGuard::acquire();
            let s = unsafe { &mut (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0] };
            s.active = false;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        {
            let _held = GspSessionsGuard::acquire();
            assert!(!any_active_session());
            assert!(!has_session_for(GPU_A));
            assert!(gpu_is_revoked_or_quarantined(GPU_A));
        }

        test_clear_sessions();
    }

    #[test]
    fn forwarded_subdevice_01b2_reports_gpu_is_lost_when_inactive_and_rejects_device_handle() {
        use nv_rs_abi::{CardInfo, PciInfo};
        use nv_rs_core::rmapi::gpu::{GpuFacts, Kind, CMD_GPU_QUERY_STATE_01B2};
        use nv_rs_core::rmapi::memory::NoOs;
        use nv_rs_core::rmapi::client::UserWrites;
        use nv_rs_core::rmapi::node::{Call, ControlNode, Step};
        use nv_rs_core::rmapi::server::Caller;
        use nv_rs_core::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};
        use nv_rs_core::rmapi::system::Gpu;
        use nv_rs_core::rmapi::escape;

        struct VecSlots<T>(std::vec::Vec<Option<T>>);
        impl<T> SlotStorage<T> for VecSlots<T> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[Option<T>] { &self.0 }
            fn as_mut_slice(&mut self) -> &mut [Option<T>] { &mut self.0 }
            fn push_none(&mut self) -> Option<usize> {
                let idx = self.0.len();
                self.0.push(None);
                Some(idx)
            }
        }
        struct VecBuf<T>(std::vec::Vec<T>);
        impl<T> VecStorage<T> for VecBuf<T> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[T] { &self.0 }
            fn as_mut_slice(&mut self) -> &mut [T] { &mut self.0 }
            fn clear(&mut self) { self.0.clear(); }
            fn try_push(&mut self, value: T) -> bool { self.0.push(value); true }
        }
        struct TestHostAlloc;
        impl RmAlloc for TestHostAlloc {
            type Slots<T> = VecSlots<T>;
            type Vec<T> = VecBuf<T>;
        }

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x::test_clear_slots();
        const GPU_A: u32 = 0x0034_0000;
        let fake_pci = core::ptr::without_provenance_mut::<c_void>(0x4000_c000);

        let mut node = std::boxed::Box::new(ControlNode::<4, 16, TestHostAlloc>::new());
        let facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x10de_1537, 0xa1);
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 0x34,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2504,
                    },
                    gpu_id: GPU_A,
                    interrupt_line: 0,
                    reg_address: 0xde00_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x40_0000_0000,
                    fb_size: 0x3_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        let owner_caller = Caller {
            owner: 10,
            pid: 100,
            admin: true,
            gpu_access: !0u32,
            pinned: false,
        };
        let other_caller = Caller {
            owner: 20,
            pid: 200,
            admin: false,
            gpu_access: !0u32,
            pinned: false,
        };
        let mut os = NoOs;
        let mut engine = nv_rs_core::rmapi::channel::NoEngine;
        let mut writes = UserWrites::default();

        // Allocate root client in `node.server`, then insert forwarded Device (`0x0080`)
        // and Subdevice (`0x2080`) handles ONLY into `node.classes` (mirroring
        // `on_gsp_legacy_object_alloc`: absent from `node.server`).
        let mut alloc_root = [0u8; 0x30];
        let call = Call {
            caller: owner_caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        match node.prepare(&call, &mut alloc_root) {
            Step::Finish(rc) => assert_eq!(rc, 0),
            Step::Copy { .. } => assert_eq!(
                node.execute_full(
                    &mut os,
                    &mut engine,
                    &call,
                    &mut alloc_root,
                    &mut [],
                    &mut [],
                    &mut writes,
                ),
                0
            ),
        }
        let h_client = rd_u32_le(&alloc_root, 8);
        assert_ne!(h_client, 0);

        let h_dev = 0xbeef_0080u32;
        let h_sub = 0xbeef_2080u32;
        let make_entry = |handle: u32, parent: u32, kind: Kind| nv_rs_core::rmapi::gpu::Entry {
            client: h_client,
            handle,
            parent,
            kind,
            gpu_id: GPU_A,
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
        };
        assert!(node.classes.insert_entry(make_entry(h_dev, h_client, Kind::Device)).is_ok());
        assert!(node.classes.insert_entry(make_entry(h_sub, h_dev, Kind::Subdevice)).is_ok());

        let make_01b2_top = |client: u32, object: u32| -> [u8; 0x20] {
            let mut top = [0u8; 0x20];
            wr_u32_le(&mut top, 0, client);
            wr_u32_le(&mut top, 4, object);
            wr_u32_le(&mut top, 8, CMD_GPU_QUERY_STATE_01B2);
            wr_u32_le(&mut top, 16, 0x1000);
            wr_u32_le(&mut top, 24, 4);
            top
        };

        // 1. Healthy active session: `handle_revoked_or_quarantined_01b2` returns `None`
        //    so normal forwarding continues undisturbed.
        test_set_session(0, GPU_A, true, false);
        {
            let _guard = GspSessionsGuard::acquire();
            unsafe {
                (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0].pci = fake_pci;
            }
        }
        let mut top_healthy = make_01b2_top(h_client, h_sub);
        let params4 = [0u8; 4];
        assert_eq!(
            handle_revoked_or_quarantined_01b2(GPU_A, Kind::Subdevice, &mut top_healthy, &params4),
            None
        );

        // 2. Active revoked session: 4-byte `0x2080_01b2` on owned Device handle is rejected
        //    with `NOT_SUPPORTED` (0x56), NOT `GPU_IS_LOST`; valid Subdevice returns `GPU_IS_LOST`.
        test_revoke_pci_for_suspend(fake_pci);
        let mut top_dev = make_01b2_top(h_client, h_dev);
        assert!(node.gsp_forward_allowed(&owner_caller, 0x2a, &top_dev));
        let dev_entry = node.classes.find(h_client, h_dev).unwrap();
        assert_eq!(
            handle_revoked_or_quarantined_01b2(dev_entry.gpu_id, dev_entry.kind, &mut top_dev, &params4),
            Some(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(rd_u32_le(&top_dev, 28), NvStatus::NOT_SUPPORTED.0);

        let mut top_dev_fwd = make_01b2_top(h_client, h_dev);
        let mut p_dev = [0u8; 4];
        assert_eq!(
            forward_escape_with_target_kind(GPU_A, 0x2a, &mut top_dev_fwd, &mut p_dev, Some(Kind::Device)),
            Some(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(rd_u32_le(&top_dev_fwd, 28), NvStatus::NOT_SUPPORTED.0);

        let mut top_sub_rev = make_01b2_top(h_client, h_sub);
        let mut p_sub = [0u8; 4];
        assert_eq!(
            forward_escape_with_target_kind(GPU_A, 0x2a, &mut top_sub_rev, &mut p_sub, Some(Kind::Subdevice)),
            Some(NvStatus(0xf))
        );
        assert_eq!(rd_u32_le(&top_sub_rev, 28), 0xf);

        // 3. Park failure deactivates the session (`active = false`, `hs_unquiesced = true`,
        //    `dma_retained = true`): forwarded Subdevice (absent from `node.server`!) MUST
        //    report `GPU_IS_LOST` (0xf) instead of falling through to `OBJECT_NOT_FOUND` (0x57),
        //    while owned Device handle is still rejected with `NOT_SUPPORTED` (0x56) and an
        //    unauthorized caller is rejected by `gsp_forward_allowed`.
        test_clear_pci_suspend_revoked(fake_pci);
        {
            let _guard = GspSessionsGuard::acquire();
            let s = unsafe { &mut (*ptr::addr_of_mut!(GSP_SESSIONS)).sessions[0] };
            s.active = false;
            s.hs_unquiesced = true;
            s.dma_retained = true;
        }
        assert!(!any_active_session());
        assert!(!has_session_for(GPU_A));

        let mut top_sub_inactive = make_01b2_top(h_client, h_sub);
        assert!(node.gsp_forward_allowed(&owner_caller, 0x2a, &top_sub_inactive));
        assert!(!node.gsp_forward_allowed(&other_caller, 0x2a, &top_sub_inactive));
        let sub_entry = node.classes.find(h_client, h_sub).unwrap();
        assert_eq!(
            handle_revoked_or_quarantined_01b2(
                sub_entry.gpu_id,
                sub_entry.kind,
                &mut top_sub_inactive,
                &params4,
            ),
            Some(NvStatus(0xf))
        );
        assert_eq!(rd_u32_le(&top_sub_inactive, 28), 0xf);

        let mut top_sub_fwd_inactive = make_01b2_top(h_client, h_sub);
        assert_eq!(
            forward_escape_with_target_kind(
                GPU_A,
                0x2a,
                &mut top_sub_fwd_inactive,
                &mut p_sub,
                Some(Kind::Subdevice),
            ),
            Some(NvStatus(0xf))
        );
        assert_eq!(rd_u32_le(&top_sub_fwd_inactive, 28), 0xf);

        let mut top_dev_inactive = make_01b2_top(h_client, h_dev);
        assert_eq!(
            handle_revoked_or_quarantined_01b2(
                dev_entry.gpu_id,
                dev_entry.kind,
                &mut top_dev_inactive,
                &params4,
            ),
            Some(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(rd_u32_le(&top_dev_inactive, 28), NvStatus::NOT_SUPPORTED.0);

        // Unknown handle falls through (returns `None`).
        let mut top_unknown = make_01b2_top(h_client, 0xdead_beef);
        assert_eq!(node.classes.find(h_client, 0xdead_beef), None);
        assert_eq!(
            forward_escape_with_target_kind(GPU_A, 0x2a, &mut top_unknown, &mut p_sub, None),
            None
        );

        test_clear_sessions();
    }

    #[test]
    fn adopting_worker_rejects_stale_session_generation_and_publishes_single_record() {
        use nv_rs_abi::{CardInfo, PciInfo};
        use nv_rs_core::rmapi::gpu::{FbTopology, GpuFacts};
        use nv_rs_core::rmapi::memory::VideoRegion;
        use nv_rs_core::rmapi::node::{ControlNode, GspGpuFactsSnapshot};
        use nv_rs_core::rmapi::system::Gpu;

        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        test_clear_sessions();
        const GPU_A: u32 = 0x0035_0000;

        let mut node = std::boxed::Box::new(ControlNode::<4, 16>::new());
        let facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x10de_1537, 0xa1);
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 0x35,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2504,
                    },
                    gpu_id: GPU_A,
                    interrupt_line: 0,
                    reg_address: 0xde00_0000,
                    reg_size: 0x100_0000,
                    fb_address: 0x40_0000_0000,
                    fb_size: 0x3_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();

        let topo_a = FbTopology {
            bus_width: 192,
            ram_type: 15,
            fbp_count: 3,
            fbp_mask: 0x7,
            ltc_count: 6,
            ltc_mask: 0x3f,
            lts_count: 24,
            l2_size: 3072,
            bank_swizzle_alignment: Some(0x1000),
        };
        let topo_b = FbTopology {
            bus_width: 384,
            ram_type: 15,
            fbp_count: 6,
            fbp_mask: 0x3f,
            ltc_count: 12,
            ltc_mask: 0xfff,
            lts_count: 48,
            l2_size: 6144,
            bank_swizzle_alignment: Some(0x2000),
        };
        let uuid_a = [0x11u8; 16];
        let uuid_b = [0x22u8; 16];
        let mut name_a = [0u8; 64];
        name_a[..4].copy_from_slice(b"SESS");
        let mut name_b = [0u8; 64];
        name_b[..5].copy_from_slice(b"SESSB");
        let mut short_a = [0u8; 64];
        short_a[..5].copy_from_slice(b"GA106");
        let mut short_b = [0u8; 64];
        short_b[..5].copy_from_slice(b"GA102");

        // 1. Session A is active; adopting worker classifies it and captures `gen_a`.
        test_set_session(0, GPU_A, true, false);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            s.has_static_info = true;
            s.static_info.gpu_uuid = uuid_a;
            s.static_info.gpu_name = name_a;
            s.static_info.gpu_short_name = short_a;
            s.static_info.chip_sub_rev = 1;
            s.published_usable_base = 0x20_0000;
            s.published_client_end = 0x2_0000_0000;
            s.published_vram_total_bytes = 0x3_0000_0000;
            #[cfg(not(nv_rs_edu_guest))]
            {
                s.published_fb_topology = Some(topo_a);
            }
        }
        let gen_a = {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let (action, gen_opt) = pool.classify_gpu_for_boot(ptr::null_mut(), GPU_A, 9, true, false);
            assert_eq!(action, ExistingSessionAction::AdoptActive);
            gen_opt.expect("AdoptActive returns session generation")
        };

        // 2. While the adopting worker dropped the session lock, Session A is torn down and
        //    Session B boots in its place on the SAME `gpu_id` with distinct facts and `gen_b`.
        test_set_session(0, GPU_A, true, false);
        let gen_b = test_session_gen(0);
        assert_ne!(gen_a, gen_b);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[0];
            s.worker_owned = true;
            s.has_static_info = true;
            s.static_info.gpu_uuid = uuid_b;
            s.static_info.gpu_name = name_b;
            s.static_info.gpu_short_name = short_b;
            s.static_info.chip_sub_rev = 7;
            s.published_usable_base = 0x80_0000;
            s.published_client_end = 0x4_0000_0000;
            s.published_vram_total_bytes = 0x6_0000_0000;
            #[cfg(not(nv_rs_edu_guest))]
            {
                s.published_fb_topology = Some(topo_b);
            }
        }

        // 3. Stale worker for `gen_a` MUST be rejected (-EBUSY) without publishing, parking,
        //    or clearing Session B's `worker_owned`.
        let mut pub_ran = false;
        let mut park_ran = false;
        let mut ctx = ();
        assert_eq!(
            run_verified_publish_and_park(
                GPU_A,
                gen_a,
                true,
                &mut ctx,
                |_, _| pub_ran = true,
                |_| unreachable!("restore must not run when publish was skipped"),
                || {
                    park_ran = true;
                    Ok(())
                },
            ),
            Err(-16)
        );
        assert!(!pub_ran);
        assert!(!park_ran);
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            assert!(pool.sessions[0].worker_owned);
            let mut snap = GspGpuFactsSnapshot::empty();
            assert!(!publish_gsp_session_facts_with(
                pool,
                GPU_A,
                gen_a,
                &mut snap,
                |_, _, _, _, _, _, _| unreachable!("stale generation must not publish"),
            ));
        }
        assert!(!node.gpus.facts(GPU_A).unwrap().gpu_initialized);

        // 4. Publishing with `gen_b` publishes Session B's VRAM window, topology, and identity
        //    atomically from Session B's single validated record.
        {
            let _guard = GspSessionsGuard::acquire();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let mut snap = GspGpuFactsSnapshot::empty();
            assert!(publish_gsp_session_facts_with(
                pool,
                GPU_A,
                gen_b,
                &mut snap,
                |id, base, end, total, info, topo, out| {
                    node.snapshot_and_publish_gsp_session_facts(
                        id, base, end, total, info, topo, out,
                    )
                },
            ));
        }
        let f = node.gpus.facts(GPU_A).unwrap();
        assert!(f.gpu_initialized);
        assert_eq!(
            f.video,
            Some(VideoRegion {
                base: 0x80_0000,
                last: 0x3_ffff_ffff,
            })
        );
        assert_eq!(f.vram_total_bytes, 0x6_0000_0000);
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(f.fb_topology, Some(topo_b));
        assert_eq!(f.uuid, uuid_b);
        assert_eq!(f.gpu_name, name_b);
        assert_eq!(f.props.subrevision, 7);
        assert_eq!(node.gpus.gpu_short_name(GPU_A), short_b);

        test_clear_sessions();
    }

    #[test]
    fn configured_driver_version_ignores_auto_mode_0xd2_negotiation() {
        let _serial = TEST_SESSIONS_SERIAL.lock().unwrap();
        nv_rs_core::rmapi::client::set_auto_driver_version(true);
        nv_rs_core::rmapi::client::set_configured_driver_version(b"620.73.04");
        nv_rs_core::rmapi::client::set_driver_version_override(b"620.85.02");

        let mut cfg_buf = [0u8; 64];
        let cfg_len = crate::rmapi_node::configured_driver_version(&mut cfg_buf);
        assert_eq!(&cfg_buf[..cfg_len], b"620.73.04");

        let mut active_buf = [0u8; 64];
        let active_len = nv_rs_core::rmapi::client::copy_driver_version(&mut active_buf);
        assert_eq!(&active_buf[..active_len], b"620.85.02");

        nv_rs_core::rmapi::client::set_auto_driver_version(false);
        nv_rs_core::rmapi::client::set_configured_driver_version(b"");
        nv_rs_core::rmapi::client::set_driver_version_override(b"");
    }
}
