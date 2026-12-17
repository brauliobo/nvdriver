//! The per-VF GSP-RM session: VMMU provisioning, guest RM escapes, channel setup and doorbells
//! for SR-IOV VFs of a GA10x PF.
//!
//! Nothing calls it in production at this layer. The VFIO-PCI mediator (#1281) wires VF attach,
//! dispatch and detach to it. Until then no VF session exists, and every entry point fails
//! closed: escapes return `None` or `INVALID_STATE`, and doorbells `EIO`.

use super::{nv_rs_os_busy_us, GspPciHost, NodeLockGuard};
use crate::{
    ga10x::{self, Ga10xGpu, RmObjectLifetime},
    ga10x_gsp::{Regs, EBUSY, EIO, ENODEV, ENOMEM, ETIMEDOUT},
    ga10x_mem::{self, Ga10xMem},
    ga10x_objects, pci::LinuxPci, rmapi_node,
};
use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::gsp_rpc::{MapMemoryDmaPayload, VfMapMemoryDma, MAP_MEMORY_DMA_PAYLOAD_BYTES};
use nv_rs_core::{
    gpu::{
        chip_arch::ArchFamily,
        gsp_rpc::func,
        registers::RegisterIo,
        sriov_vgpu::{encode_tsg_gfid, Gfid, PerGfid, VmmuGeometry, VmmuOwnership, MAX_VF_VMMU_GFIDS},
        vf_client_fields::{self, ClientFields},
    },
    le::idx::{copy, eq, put_u32 as wr32, put_u64 as wr64, u32 as rd32, u64 as rd64, zero},
    rmapi::{gpu::is_gpfifo_class, status},
    vgpu_mediator::{
        CTRL_CMD_DMA_SET_PAGE_DIRECTORY, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
        CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB, CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        CTRL_CMD_GPU_INITIALIZE_CTX, CTRL_CMD_GPU_PROMOTE_CTX,
        CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
        CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
    },
};

const PF_CHIDS: u32 = 128;
/// Each VF's own share of the VF client table: a VF can exhaust only its own partition.
const VF_CLIENTS_PER_GFID: usize = 16;
/// Each VF's own share of the VF channel table, the channelCount its static properties report: a VF can exhaust only
/// its own partition.
const VF_CHANNELS_PER_GFID: usize = 64;
const VF_CHIDS: u32 = 256;
const VF_CHANNEL_INSTANCE_BYTES: u64 = 0x1000;
const VF_CHANNEL_USERD_BYTES: u64 = 0x200;
/// `NV_RAMFC_USERD` and `NV_RAMFC_USERD_HI` (RAMFC words 2 and 3 of the instance block, published `dev_ram.h`).
const RAMFC_USERD: u64 = 0x08;
const FIFO_UPDATE_CHANNEL_INFO: u32 = 0x2080_1116;
/// `NVOS46_FLAGS_PAGE_KIND_OVERRIDE` (bit 19) `_YES`.
const NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES: u32 = 1 << 19;
const VF_DOORBELL_CHID_MASK: u32 = 0xfff;
const GA100_RUNLIST_CFG: u32 = 0x280;
const GA10X_RUNLIST_CFG: u32 = 0x300;
const VF_INVALIDATE_GFID: u32 = 0x0010_0e68;
const PLUGIN_HEAP_BYTES: u64 = 0x400_0000;
const COPY_PDES_BYTES: usize = 184;
const VF_TEMPORARY_VAS_HANDLE: u32 = 0x7f00_0001;
const COPY_PDE_LEVELS: usize = (COPY_PDES_BYTES - 0x28) / 24;
type ReservedPdeLevels = [(u64, u64, u8); COPY_PDE_LEVELS];
const GR_ENGINES: usize = 8;
const STATIC_KGR_GET_INFO: u32 = 0x2080_0a2a;
const STATIC_KGR_GET_FLOORSWEEPING_MASKS: u32 = 0x2080_0a26;
/// The guest's `NV2080_CTRL_INTERNAL_STATIC_GR_FLOORSWEEPING_MASKS`: 64 GPCs, no gfx fields.
const FLOORSWEEPING_GUEST_STRIDE: usize = 1416;
const GR_INFO_GUEST_BYTES: usize = 0xfc0;
const SM_ORDER_580_ENTRIES: usize = 240;
const SM_ORDER_580_ENTRY_BYTES: usize = 18;
const SM_ORDER_580_STRIDE: usize = SM_ORDER_580_ENTRIES * SM_ORDER_580_ENTRY_BYTES + 4;
const SM_ORDER_GUEST_STRIDE: usize = 512 * SM_ORDER_GUEST_ENTRY_BYTES + 4;
const SM_ORDER_GUEST_ENTRY_BYTES: usize = 20;
const SM_ORDER_GUEST_BYTES: usize = GR_ENGINES * SM_ORDER_GUEST_STRIDE;
const GET_GLOBAL_SM_ORDER: u32 = 0x2080_0a22;
const VF_RESERVATION_NEW: u32 = 0;
const VF_RESERVATION_SCRUBBING: u32 = 1;
const VF_RESERVATION_OWNED: u32 = 2;
const VF_RESERVATION_RETIRED: u32 = 3;

#[repr(transparent)]
pub(crate) struct VfReservation(AtomicU32);

impl VfReservation {
    fn state(&self) -> u32 {
        self.0.load(Ordering::Acquire)
    }

    fn set_state(&self, state: u32) {
        self.0.store(state, Ordering::Release);
    }

    fn released(&self) -> bool {
        matches!(self.state(), VF_RESERVATION_NEW | VF_RESERVATION_RETIRED)
    }
}

unsafe extern "C" {
    fn nv_rs_gsp_log(pci: *mut c_void, stage: u32, a: u32, b: u32);
    fn nv_rs_os_tgid() -> u32;
}

#[derive(Clone, Copy)]
struct GspVaSpace {
    client: u32,
    handle: u32,
    pde3: u64,
    gfid: Gfid,
    backing_rev: u32,
    reserved_va_lo: u64,
    reserved_levels: ReservedPdeLevels,
}

fn store_reserved_pde_levels(dst: &mut ReservedPdeLevels, levels: &ReservedPdeLevels) {
    for (dst, &(addr, bytes, shift)) in dst.iter_mut().zip(levels) {
        *dst = (core::hint::black_box(addr), bytes, shift);
    }
}

struct PendingPdeCopy {
    client: u32,
    object: u32,
    handle: u32,
    request: [u8; COPY_PDES_BYTES],
    pre_entries: [u64; 3],
    confirmed_status: u32,
    confirmed: bool,
    published: bool,
    free_pending: bool,
    response: [u8; 0x28],
}

impl PendingPdeCopy {
    fn active(&self) -> bool {
        self.client != 0
    }

    fn permits_guest_free(&self, client: u32) -> bool {
        !self.active() || self.client != client
    }

    fn should_reconcile(retry: bool, reply: Result<u32, (i32, bool)>) -> bool {
        reply == Ok(NvStatus::OK.0) || (retry && reply.is_ok() && !ga10x::is_ga10x_ambiguous_staged(reply))
    }

    /// `request` repeats the recorded unconfirmed copy.
    fn retried_by(&self, client: u32, object: u32, request: &[u8]) -> bool {
        self.active() && self.client == client && self.object == object && eq(&self.request, request)
    }

    fn retry_entries(&self, client: u32, object: u32, handle: u32, request: &[u8])
        -> Result<Option<[u64; 3]>, NvStatus>
    {
        if !self.active() {
            return Ok(None);
        }
        if self.client != client || self.object != object || self.handle != handle || !eq(&self.request, request)
        {
            return Err(status::INVALID_STATE);
        }
        Ok(Some(self.pre_entries))
    }

    fn record(&mut self, client: u32, object: u32, handle: u32, request: &[u8], pre_entries: [u64; 3]) {
        self.client = client;
        self.object = object;
        self.handle = handle;
        copy(&mut self.request, request);
        self.pre_entries = pre_entries;
        self.free_pending = false;
    }

    fn confirm(&mut self, status: u32, block: &[u8]) {
        self.confirmed = true;
        self.confirmed_status = status;
        copy(&mut self.response, &block[..0x28]);
    }

    fn clear(&mut self) {
        self.client = 0;
        self.confirmed = false;
        self.published = false;
        self.free_pending = false;
    }
}

const SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS: u32 = 1 << 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct VfPageDirectoryHold {
    client: u32,
    device: u32,
    vaspace: u32,
    all_channels: bool,
    ch_id: u32,
    late_reply: Option<crate::ga10x_gsp::StaleMark>,
    free_pending: bool,
}

impl VfPageDirectoryHold {
    const fn covered_by(
        &self,
        client: u32,
        device: u32,
        vaspace: u32,
        all_channels: bool,
        ch_id: u32,
    ) -> bool {
        self.client == client
            && self.device == device
            && self.vaspace == vaspace
            && (all_channels || (!self.all_channels && self.ch_id == ch_id))
    }
}

#[derive(Clone, Copy)]
struct VfVmmuSlot {
    geometry: VmmuGeometry,
    base: u64,
    bytes: u64,
    heap: u64,
    reservation: Option<&'static VfReservation>,
    scrub_flush_pending: bool,
    vmmu_started: bool,
    ready: bool,
    pdb_flush_pending: bool,
    control_publication: Option<(u32, u32)>,
    control_publication_invalid_address: bool,
    page_directory_hold: Option<VfPageDirectoryHold>,
}

impl VfVmmuSlot {
    const fn empty(geometry: VmmuGeometry) -> Self {
        Self {
            geometry,
            base: 0,
            bytes: 0,
            heap: 0,
            reservation: None,
            scrub_flush_pending: false,
            vmmu_started: false,
            ready: false,
            pdb_flush_pending: false,
            control_publication: None,
            control_publication_invalid_address: false,
            page_directory_hold: None,
        }
    }

    fn set_control_publication(&mut self, publication: Option<(u32, u32)>) {
        self.control_publication = publication;
        self.control_publication_invalid_address = false;
    }

    fn spa(self, gpa: u64, bytes: u64) -> Option<u64> {
        if !self.ready || bytes == 0 || gpa.checked_add(bytes)? > self.bytes {
            return None;
        }
        let spa = self.base.checked_add(gpa)?;
        spa.checked_add(bytes)?;
        Some(spa)
    }

    /// The VF's TLB is tagged by the PDB address its instance blocks hold, a GPA, as when the guest writes
    /// `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB` itself. `0` invalidates every PDB of the GFID.
    fn invalidate_pdb(self, pdb_gpa: u64, reg_val: u32) -> Result<u64, NvStatus> {
        const ALL_PDB: u32 = 1 << 1;
        match (reg_val & ALL_PDB != 0 || pdb_gpa == 0, self.spa(pdb_gpa, 1)) {
            (true, _) => Ok(0),
            (false, Some(_)) => Ok(pdb_gpa),
            (false, None) => Err(status::INVALID_ADDRESS),
        }
    }

    fn channel_backing(self, gpa: u64, bytes: u64, block_bytes: u64) -> Option<VfChannelBacking> {
        if bytes < block_bytes || !gpa.is_multiple_of(block_bytes) {
            return None;
        }
        Some(VfChannelBacking { gpa, spa: self.spa(gpa, bytes)?, bytes })
    }

    fn scrubbing(self) -> bool {
        self.reservation.is_some_and(|r| r.state() == VF_RESERVATION_SCRUBBING)
    }

    fn finish_retirement(&mut self) {
        let reservation = self.reservation;
        *self = Self::empty(self.geometry);
        if let Some(reservation) = reservation {
            reservation.set_state(VF_RESERVATION_RETIRED);
        }
    }

    fn complete_scrub_flush(&mut self, flush: impl FnOnce() -> Result<(), i32>) -> Result<(), i32> {
        if self.scrub_flush_pending {
            flush()?;
            self.scrub_flush_pending = false;
        }
        Ok(())
    }

    fn complete_pdb_flush(&mut self, publish: impl FnOnce() -> Result<(), i32>) -> Result<(), i32> {
        if self.pdb_flush_pending {
            publish()?;
            self.pdb_flush_pending = false;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct VfChildObject {
    parent: u32,
    handle: u32,
    lifetime: RmObjectLifetime,
}

impl VfChildObject {
    const EMPTY: Self = Self { parent: 0, handle: 0, lifetime: RmObjectLifetime::Live };

    fn after_alloc(parent: u32, handle: u32, reply: Result<u32, (i32, bool)>) -> Self {
        match RmObjectLifetime::after_alloc(reply) {
            Some(lifetime) => Self { parent, handle, lifetime },
            None => Self::EMPTY,
        }
    }

    fn tracked(self) -> bool {
        self.handle != 0
    }

    fn matches(self, object: u32) -> bool {
        self.tracked() && self.handle == object
    }

    fn clear_if_covered(&mut self, root: bool, object: u32) {
        if root || self.handle == object || self.parent == object {
            *self = Self::EMPTY;
        }
    }
}

#[derive(Clone, Copy)]
struct VfClient {
    handle: u32,
    guest: u32,
    device: u32,
    gfid: Gfid,
    root_lifetime: RmObjectLifetime,
    device_lifetime: RmObjectLifetime,
    pending_device: VfChildObject,
    temporary_vas: VfChildObject,
}

impl VfClient {
    fn is_active(self) -> bool {
        self.root_lifetime == RmObjectLifetime::Live && self.device_lifetime == RmObjectLifetime::Live
            && !self.pending_device.tracked()
    }

    fn check_device_alloc(self, handle: u32) -> Result<(), NvStatus> {
        if handle == 0 {
            return Err(status::INVALID_OBJECT_HANDLE);
        }
        if handle == self.device {
            return Err(status::INSERT_DUPLICATE_NAME);
        }
        if self.device != 0 || self.pending_device.tracked() {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        Ok(())
    }

    fn record_device_alloc(&mut self, parent: u32, handle: u32, reply: Result<u32, (i32, bool)>) -> NvStatus {
        let st = rm_status(reply.map_err(|(err, _)| err));
        if st == NvStatus::OK {
            self.device = handle;
            self.device_lifetime = RmObjectLifetime::Live;
        } else {
            self.pending_device = VfChildObject::after_alloc(parent, handle, reply);
        }
        st
    }

    fn record_temporary_vas_alloc(&mut self, parent: u32, reply: Result<u32, (i32, bool)>) -> Result<u32, NvStatus> {
        let handle = VF_TEMPORARY_VAS_HANDLE;
        self.temporary_vas = VfChildObject::after_alloc(parent, handle, reply);
        let st = rm_status(reply.map_err(|(err, _)| err));
        if st == NvStatus::OK { Ok(handle) } else { Err(st) }
    }

    fn owns_channel(self, object: u32, ch: &VfChannel) -> bool {
        object != 0 && ch.client == self.handle
            && (object == self.handle || object == self.device || ch.handle == object || ch.parent == object)
    }

    fn free_status(&mut self, object: u32, reply: Result<u32, (i32, bool)>, channel_retry: bool) -> NvStatus {
        let root = object == self.handle;
        let device = object != 0 && object == self.device;
        let ambiguous = ga10x::is_ga10x_ambiguous_staged(reply);
        let retry = if root {
            self.root_lifetime.observe_free(ambiguous)
        } else if device {
            self.device_lifetime.observe_free(ambiguous)
        } else if self.pending_device.matches(object) {
            self.pending_device.lifetime.observe_free(ambiguous)
        } else if self.temporary_vas.matches(object) {
            self.temporary_vas.lifetime.observe_free(ambiguous)
        } else {
            channel_retry
        };
        let st = rm_status(reply.map_err(|(err, _)| err));
        if st == NvStatus::OK || (retry && (st == status::INVALID_OBJECT_HANDLE || (root && st == status::INVALID_CLIENT))) {
            self.pending_device.clear_if_covered(root, object);
            self.temporary_vas.clear_if_covered(root, object);
            return NvStatus::OK;
        }
        st
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum VfChannelPhase {
    Allocated,
    Retiring,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VfChannelBacking {
    gpa: u64,
    spa: u64,
    bytes: u64,
}

impl VfChannelBacking {
    const EMPTY: Self = Self { gpa: 0, spa: 0, bytes: 0 };

    fn address(self, offset: u64, bytes: u64) -> Option<u64> {
        (offset.checked_add(bytes)? <= self.bytes).then(|| self.spa + offset)
    }

    fn guest_address(self) -> Option<u64> {
        (self.bytes != 0).then_some(self.gpa)
    }
}

/// A FIFO_UPDATE_CHANNEL_INFO whose outcome is not known holds its channel from runlist publication and doorbells
/// until the record follows the RAMFC USERD again, which it reads only once GSP-RM has finished with the control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UserdUpdate {
    Followed,
    /// GSP-RM answered, but not with a usable result.
    Unconfirmed,
    /// The transport gave up on the reply: GSP-RM may still be applying the control until its late reply comes.
    AwaitingReply(crate::ga10x_gsp::StaleMark),
}

/// How a channel whose runlist entry may still name an old USERD is held off the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum UserdHold {
    /// Nothing to hold: the channel was not enabled, or its runlist entry names the USERD the record follows.
    Open,
    /// The channel must be held, but its channel RAM has not confirmed it is disabled. `written` once a disable was
    /// issued, so a channel found disabled later is ours to enable again.
    Unconfirmed { written: bool },
    /// The channel was enabled and is disabled until its runlist entry names the USERD the record follows.
    Disabled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingPdbWrite {
    addr: u64,
    value: u64,
    rev: u32,
    active: bool,
}

impl PendingPdbWrite {
    const NONE: Self = Self { addr: 0, value: 0, rev: 0, active: false };
}

#[derive(Clone, Copy)]
struct VfChannel {
    client: u32,
    handle: u32,
    parent: u32,
    gfid: Gfid,
    chid: u32,
    guest_chid: u32,
    runlist: u32,
    instance: VfChannelBacking,
    userd: VfChannelBacking,
    /// A FIFO_UPDATE_CHANNEL_INFO moved the USERD where the VF record cannot follow it.
    userd_lost: bool,
    /// Whether a FIFO_UPDATE_CHANNEL_INFO may have moved the USERD without the record following it.
    userd_update: UserdUpdate,
    /// Whether the scheduler is held off the channel while its runlist entry may name a USERD the record no longer
    /// follows; a held channel is enabled again once the entry names the followed USERD.
    userd_hold: UserdHold,
    owned_method: u64,
    owned_method_bytes: u64,
    pdb_scan_on_submit: bool,
    phase: VfChannelPhase,
    lifetime: RmObjectLifetime,
}

/// The VF channel records, one partition per VF. Every per-VF operation reaches only its own VF's partition (`of`,
/// `of_mut`); a record's absolute index, as allocation returns it, addresses it directly.
#[repr(transparent)]
struct VfChannels([VfChannel; VF_CHANNELS_PER_GFID * (MAX_VF_VMMU_GFIDS - 1)]);

impl VfChannels {
    fn partition(gfid: Gfid) -> core::ops::Range<usize> {
        let first = (gfid.get() as usize - 1) * VF_CHANNELS_PER_GFID;
        first..first + VF_CHANNELS_PER_GFID
    }

    fn of(&self, gfid: Gfid) -> &[VfChannel] {
        &self.0[Self::partition(gfid)]
    }

    fn of_mut(&mut self, gfid: Gfid) -> &mut [VfChannel] {
        &mut self.0[Self::partition(gfid)]
    }
}

impl core::ops::Index<usize> for VfChannels {
    type Output = VfChannel;

    fn index(&self, index: usize) -> &VfChannel {
        &self.0[index]
    }
}

impl core::ops::IndexMut<usize> for VfChannels {
    fn index_mut(&mut self, index: usize) -> &mut VfChannel {
        &mut self.0[index]
    }
}

impl VfChannel {
    /// The doorbell value the guest writes for this channel: its runlist and the ChID inside the VF's own window.
    fn work_submit_token(&self) -> u32 {
        (self.runlist & 0x7f) << 16 | self.guest_chid & VF_DOORBELL_CHID_MASK
    }

    fn check_live(self, objects: &ga10x_objects::Objects) -> Result<(), NvStatus> {
        if self.lifetime != RmObjectLifetime::Live || objects.vf_tsg_free_pending(self.client, self.parent) {
            return Err(status::INVALID_STATE);
        }
        Ok(())
    }
}

impl VfChannel {
    fn runlist_addresses(self) -> Option<(u64, u64)> {
        Some((self.userd.guest_address()?, self.instance.guest_address()?))
    }
}

#[derive(Clone, Copy)]
struct VfRunlist {
    pri: u32,
    chram: u32,
    config: u32,
    config_reg: u32,
    configured_gfids: u32,
    pending: bool,
}

impl VfRunlist {
    fn restore_gfid(
        &mut self,
        io: &mut impl RegisterIo,
        gfid: Gfid,
        restore_pf: bool,
    ) -> Result<(), NvStatus> {
        let bit = 1 << gfid.get();
        if self.configured_gfids & bit != 0 {
            io.write32(self.config_reg + gfid.get() * 4, 0)?;
            self.configured_gfids &= !bit;
        }
        if restore_pf && self.config_reg != 0 {
            io.write32(self.config_reg, self.config)?;
            self.config_reg = 0;
        }
        Ok(())
    }

    fn complete_patch(&mut self, submit: impl FnOnce() -> Result<(), i32>) -> Result<(), i32> {
        if self.pending {
            submit()?;
            self.pending = false;
        }
        Ok(())
    }
}

pub(crate) struct VfSession {
    slots: PerGfid<VfVmmuSlot>,
    vmmu_ownership: VmmuOwnership,
    clients: [VfClient; VF_CLIENTS_PER_GFID * (MAX_VF_VMMU_GFIDS - 1)],
    channels: VfChannels,
    /// Interrupted 64-bit PDB rewrites indexed parallel to `channels.0`, kept out of `VfChannel`
    /// so `VfChannel` stays small enough to copy without LLVM emitting `memcpy`.
    pending_pdb_writes: [PendingPdbWrite; VF_CHANNELS_PER_GFID * (MAX_VF_VMMU_GFIDS - 1)],
    va_spaces: [GspVaSpace; 32],
    device_default_vas: [GspVaSpace; 32],
    /// Interrupted 64-bit reserved-PDE rewrites from doorbell-time channel PDB scans, indexed
    /// parallel to `va_spaces` and `device_default_vas` so `GspVaSpace` stays small and each
    /// address space clears its own replay record on free.
    pending_vas_pde_writes: [PendingPdbWrite; 32],
    pending_default_vas_pde_writes: [PendingPdbWrite; 32],
    pending_pde_copies: PerGfid<PendingPdeCopy>,
    /// Interrupted 64-bit reserved-PDE rewrites from the `pending_pde_copies` copy path only.
    pending_pde_writes: PerGfid<PendingPdbWrite>,
    /// Monotonic backing-revision counter for tracked VA spaces so deferred scan-time PDE writes
    /// are tied to the page-table backing revision they were recorded against.
    vas_backing_rev: u32,
    runlists: [VfRunlist; 16],
    pf_video_last: u64,
    stall_logs: u8,
}

impl VfSession {
    pub(crate) fn owns_client_handle(&self, client: u32) -> bool {
        client != 0 && self.clients.iter().any(|c| c.handle == client)
    }

    #[cfg(test)]
    pub(crate) fn test_seed_client_handle(&mut self, client: u32) {
        self.clients[0].handle = client;
    }

    pub(crate) fn record_runlist(&mut self, runlist: u32, pri: u32, chram: u32) {
        if pri != 0
            && let Some(r) = self.runlists.get_mut(runlist as usize)
        {
            r.pri = pri;
            r.chram = chram;
        }
    }

    pub(crate) fn pf_chid_limit(&self) -> usize {
        if self.slots.iter().any(|(_, slot)| slot.bytes != 0) {
            PF_CHIDS as usize
        } else {
            usize::MAX
        }
    }

    fn slot(&self, gfid: Gfid) -> Option<VfVmmuSlot> {
        Some(self.slots[gfid]).filter(|slot| slot.ready)
    }

    fn cancel_scrubs(&self) {
        for (_, slot) in self.slots.iter().filter(|(_, slot)| slot.scrubbing()) {
            if let Some(reservation) = slot.reservation {
                reservation.set_state(VF_RESERVATION_OWNED);
            }
        }
    }

    fn start_retiring(&mut self, gfid: Gfid) -> Option<VfVmmuSlot> {
        let slot = Some(&mut self.slots[gfid]).filter(|slot| slot.bytes != 0 && !slot.scrubbing())?;
        slot.ready = false;
        Some(*slot)
    }

    fn client(&self, gfid: Gfid, client: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|c| c.handle != 0 && c.handle == client && c.gfid == gfid)
    }

    fn firmware_client(&self, gfid: Gfid, guest: u32) -> Result<u32, NvStatus> {
        self.clients.iter().find(|c| c.handle != 0 && c.gfid == gfid && c.guest == guest)
            .map(|c| c.handle).ok_or(status::INVALID_CLIENT)
    }

    fn guest_client(&self, gfid: Gfid, handle: u32) -> u32 {
        self.clients.iter().find(|c| c.handle != 0 && c.gfid == gfid && c.handle == handle).map_or(0, |c| c.guest)
    }

    fn active_client(&self, gfid: Gfid, client: u32) -> Result<usize, NvStatus> {
        let index = self.client(gfid, client).ok_or(status::INVALID_CLIENT)?;
        if !self.clients[index].is_active() {
            return Err(status::INVALID_STATE);
        }
        Ok(index)
    }

    fn record_client_alloc(
        &mut self, index: usize, gfid: Gfid, guest: u32, handle: u32, reply: Result<u32, (i32, bool)>,
    ) -> Result<usize, NvStatus> {
        let status = rm_status(reply.map_err(|(err, _)| err));
        if let Some(root_lifetime) = RmObjectLifetime::after_alloc(reply) {
            self.clients[index] = VfClient {
                handle,
                guest,
                device: 0,
                gfid,
                root_lifetime,
                device_lifetime: RmObjectLifetime::Live,
                pending_device: VfChildObject::EMPTY,
                temporary_vas: VfChildObject::EMPTY,
            };
        }
        if status == NvStatus::OK { Ok(index) } else { Err(status) }
    }

    fn release_clients(&mut self) {
        for client in self.clients.iter_mut().filter(|c| c.handle != 0) {
            unsafe { rmapi_node::release_vf_firmware_client(client.handle) };
            client.handle = 0;
        }
    }

    fn runlists_for_free(&self, client: VfClient, object: u32) -> u32 {
        self.channels.of(client.gfid).iter().filter(|ch| client.owns_channel(object, ch))
            .fold(0, |mask, ch| mask | (1 << ch.runlist))
    }

    fn confirm_free(&mut self, index: usize, object: u32, reply: Result<u32, (i32, bool)>) -> NvStatus {
        let owner = self.clients[index];
        let mut channel_retry = false;
        let ambiguous = ga10x::is_ga10x_ambiguous_staged(reply);
        if let Some(ch) =
            self.channels.of_mut(owner.gfid).iter_mut().find(|ch| object != 0 && ch.client == owner.handle && ch.handle == object)
        {
            channel_retry = ch.lifetime.observe_free(ambiguous);
        }
        self.clients[index].free_status(object, reply, channel_retry)
    }

    fn tracking_index(spaces: &[GspVaSpace], client: u32, handle: u32) -> Option<usize> {
        spaces
            .iter()
            .position(|s| s.client == client && s.handle == handle)
            .or_else(|| spaces.iter().position(|s| s.client == 0))
    }

    /// Where a DUP of the tracked VA space `src` records its duplicate: `None` when `src` is not
    /// tracked, NO_MEMORY when the table has no room, so the DUP is refused before it runs.
    fn dup_tracking(&self, client: u32, handle: u32, src_client: u32, src: u32)
        -> Result<Option<(usize, usize)>, NvStatus>
    {
        let Some(source) = self.va_spaces.iter().position(|s| s.client == src_client && s.handle == src) else {
            return Ok(None);
        };
        let dest = Self::tracking_index(&self.va_spaces, client, handle).ok_or(status::NO_MEMORY)?;
        Ok(Some((source, dest)))
    }

    fn next_vas_backing_rev(&mut self) -> u32 {
        let next = self.vas_backing_rev.wrapping_add(1);
        self.vas_backing_rev = if next == 0 { 1 } else { next };
        self.vas_backing_rev
    }

    fn duplicate_tracked_space(&mut self, client: u32, handle: u32, (source, dest): (usize, usize)) {
        self.va_spaces[dest].client = client;
        self.va_spaces[dest].handle = handle;
        self.va_spaces[dest].pde3 = self.va_spaces[source].pde3;
        self.va_spaces[dest].gfid = self.va_spaces[source].gfid;
        self.va_spaces[dest].backing_rev = self.va_spaces[source].backing_rev;
        self.va_spaces[dest].reserved_va_lo = self.va_spaces[source].reserved_va_lo;
        for i in 0..COPY_PDE_LEVELS {
            let (addr, bytes, shift) = self.va_spaces[source].reserved_levels[i];
            self.va_spaces[dest].reserved_levels[i] = (core::hint::black_box(addr), bytes, shift);
        }
        self.pending_vas_pde_writes[dest] = PendingPdbWrite::NONE;
    }

    /// Transfers active per-space PDE replay records from just-freed VA-space slots (`client == 0`)
    /// to a surviving alias sharing `(gfid, pde3, backing_rev)`, or discards them when the last
    /// alias for that backing is freed. Distinct roots remain isolated.
    fn transfer_or_discard_freed_vas_pending_writes(&mut self) {
        let total = self.va_spaces.len() + self.device_default_vas.len();
        let split = self.va_spaces.len();
        for idx in 0..total {
            let (freed, gfid, pde3, rev, pw) = if idx < split {
                let s = &self.va_spaces[idx];
                let p = &mut self.pending_vas_pde_writes[idx];
                if s.client != 0 || !p.active {
                    continue;
                }
                let pw = core::mem::replace(p, PendingPdbWrite::NONE);
                (true, s.gfid, s.pde3, s.backing_rev, pw)
            } else {
                let j = idx - split;
                let s = &self.device_default_vas[j];
                let p = &mut self.pending_default_vas_pde_writes[j];
                if s.client != 0 || !p.active {
                    continue;
                }
                let pw = core::mem::replace(p, PendingPdbWrite::NONE);
                (true, s.gfid, s.pde3, s.backing_rev, pw)
            };
            if !freed || pw.rev != rev {
                continue;
            }
            for (other, other_pw) in self
                .va_spaces
                .iter()
                .zip(self.pending_vas_pde_writes.iter_mut())
                .chain(
                    self.device_default_vas
                        .iter()
                        .zip(self.pending_default_vas_pde_writes.iter_mut()),
                )
            {
                if other.client != 0
                    && other.gfid == gfid
                    && other.pde3 == pde3
                    && other.backing_rev == rev
                {
                    if !other_pw.active {
                        *other_pw = pw;
                    }
                    break;
                }
            }
        }
    }

    /// Finds the tracked VA space index matching `(gfid, pde3)` (with `0..va_spaces.len()`
    /// indexing `va_spaces` and `va_spaces.len()..` indexing `device_default_vas`). Prefers an
    /// alias carrying an active replay for its current `backing_rev` so a same-root DUP placed
    /// into an earlier free slot with an empty replay cannot shadow an interrupted write on
    /// another live alias.
    fn find_vas_for_pde3_index(&self, gfid: Gfid, pde3: u64) -> Option<usize> {
        let mut first_match: Option<usize> = None;
        for (idx, (s, p)) in self
            .va_spaces
            .iter()
            .zip(self.pending_vas_pde_writes.iter())
            .chain(
                self.device_default_vas
                    .iter()
                    .zip(self.pending_default_vas_pde_writes.iter()),
            )
            .enumerate()
        {
            if s.client != 0 && s.gfid == gfid && s.pde3 == pde3 {
                if p.active && p.rev == s.backing_rev {
                    return Some(idx);
                }
                if first_match.is_none() {
                    first_match = Some(idx);
                }
            }
        }
        first_match
    }

    fn clear_gfid_vas_pending_writes(&mut self, gfid: Gfid) {
        for (s, pending) in self
            .va_spaces
            .iter()
            .zip(self.pending_vas_pde_writes.iter_mut())
            .chain(
                self.device_default_vas
                    .iter()
                    .zip(self.pending_default_vas_pde_writes.iter_mut()),
            )
        {
            if s.gfid == gfid {
                *pending = PendingPdbWrite::NONE;
            }
        }
    }

    fn record_channel_alloc(
        &mut self,
        slot: usize,
        mut ch: VfChannel,
        reply: Result<u32, (i32, bool)>,
        sys: &mut ga10x_objects::SysPool,
    ) -> Result<(), NvStatus> {
        let st = rm_status(reply.map_err(|(e, _)| e));
        let Some(lifetime) = RmObjectLifetime::after_alloc(reply) else {
            if ch.owned_method != 0 {
                sys.free(ch.owned_method, ch.owned_method_bytes);
            }
            return Err(st);
        };
        ch.lifetime = lifetime;
        ch.phase = if lifetime == RmObjectLifetime::Live { VfChannelPhase::Allocated } else { VfChannelPhase::Retiring };
        self.channels[slot] = ch;
        self.pending_pdb_writes[slot] = PendingPdbWrite::NONE;
        if st == NvStatus::OK { Ok(()) } else { Err(st) }
    }

    fn channel_for_token(&self, gfid: Gfid, token: u32) -> Option<usize> {
        self.slot(gfid)?;
        let chid = token & VF_DOORBELL_CHID_MASK;
        let runlist = (token >> 16) & 0x7f;
        let (i, ch) = self.channel_for_doorbell(gfid, runlist, chid)?;
        self.active_client(gfid, ch.client).ok()?;
        (ch.phase == VfChannelPhase::Allocated && ch.lifetime == RmObjectLifetime::Live).then_some(i)
    }

    /// A VF's channels live only in its own partition, so a doorbell looks at those 64 records alone.
    fn channel_for_doorbell(&self, gfid: Gfid, runlist: u32, chid: u32) -> Option<(usize, &VfChannel)> {
        VfChannels::partition(gfid)
            .map(|i| (i, &self.channels[i]))
            .find(|(_, ch)| ch.client != 0 && ch.runlist == runlist && ch.guest_chid == chid)
    }
}

fn pf(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    ga10x::get(gpu_id).filter(|gpu| gpu.boot_id().arch_family() == Some(ArchFamily::Ampere))
}

pub(crate) fn has_vf_session_for(gpu_id: u32) -> bool {
    let _lock = NodeLockGuard::acquire();
    pf(gpu_id).is_some()
}

fn bar0(pci: *mut c_void) -> GspPciHost<'static> {
    GspPciHost {
        pci,
        reg_save_area: [0; 8],
        queue: None,
    }
}

fn gfid_chid_start(gfid: Gfid) -> u32 {
    PF_CHIDS + (gfid.get() - 1) * VF_CHIDS
}

/// The VF whose CHID range holds `chid`; the PF's own CHIDs belong to none.
fn gfid_for_chid(chid: u32) -> Option<Gfid> {
    Gfid::new(chid.checked_sub(PF_CHIDS)? / VF_CHIDS + 1)
}

fn publish_video_last(gpu: &mut Ga10xGpu, last: u64) {
    gpu.mem.client_last = last;
    let info = &gpu.mem.info;
    unsafe {
        rmapi_node::ga10x_facts(
            gpu.gpu_id,
            gpu.mem.client_base,
            last,
            info.uuid,
            info.is_mobile,
            info.gcx,
        )
    };
}

fn invalidate_pf(mem: &Ga10xMem) -> Result<(), i32> {
    mem.fb_flush()?;
    invalidate_tlb(mem, 0)?;
    if mem.info.bar1_pde != 0 {
        invalidate_tlb(mem, mem.info.bar1_pde)?;
    }
    Ok(())
}

fn vf_framebuffer_namespaces_disjoint(base: u64, bytes: u64) -> bool {
    base >= bytes
}

/// The top of user video memory a VF takes, `(base, bytes, plugin heap)`, segment-aligned. The plugin heap below it
/// must stay inside user video memory (`client_base` and up: below lie the internal pool and the RM heap), so the
/// VF's framebuffer does too.
fn vf_carve(seg: u64, vram_bytes: u64, client_base: u64, client_last: u64, heap_base: u64) -> Option<(u64, u64, u64)> {
    let bytes = vram_bytes.div_ceil(seg).checked_mul(seg)?;
    let base = (client_last + 1).checked_sub(bytes)? & !(seg - 1);
    let heap = base.checked_sub(PLUGIN_HEAP_BYTES)? & !(seg - 1);
    let inside = vf_framebuffer_namespaces_disjoint(base, bytes)
        && heap >= 0x1000_0000
        && heap >= client_base
        && heap > heap_base + 0x20_0000;
    inside.then_some((base, bytes, heap))
}

#[inline(never)]
fn reserve_vf_vmmu(gpu: &mut Ga10xGpu, gfid: Gfid, vram_bytes: u64, reservation: &'static VfReservation) -> bool {
    if vram_bytes == 0 || !gpu.fecs_event_allows_vgpu_host() {
        return false;
    }
    let slot = gpu.vf.slots[gfid];
    if slot.bytes != 0 {
        return false;
    }
    let mut io = bar0(gpu.pci);
    let start = gfid_chid_start(gfid);
    if !gpu.objs.vf_can_partition_chids(PF_CHIDS as usize)
        || !gpu.vf.runlists.iter().any(|r| r.pri != 0)
        || gpu.vf.runlists.iter().filter(|r| r.pri != 0).any(|r| {
            !runlist_config(&mut io, r).is_ok_and(|(_, cfg)| start < runlist_capacity(cfg))
        })
    {
        return false;
    }
    let Ok(geometry) = VmmuGeometry::read(&mut io, ArchFamily::Ampere) else { return false };
    let mem = &gpu.mem;
    let Some((base, bytes, heap)) =
        vf_carve(geometry.segment_bytes(), vram_bytes, mem.client_base, mem.client_last, mem.info.heap_base)
    else {
        return false;
    };
    if geometry.validate_span(base, bytes).is_err()
        || !unsafe { rmapi_node::vf_video_region_free(gpu.gpu_id, heap, gpu.mem.client_last) }
    {
        return false;
    }
    if gpu.vf.pf_video_last == 0 {
        gpu.vf.pf_video_last = gpu.mem.client_last;
    }
    publish_video_last(gpu, heap - 1);
    reservation.set_state(VF_RESERVATION_SCRUBBING);
    gpu.vf.slots[gfid] = VfVmmuSlot {
        base,
        bytes,
        heap,
        reservation: Some(reservation),
        scrub_flush_pending: true,
        ..VfVmmuSlot::empty(geometry)
    };
    true
}

#[inline(never)]
pub(crate) fn provision_vf_vmmu(
    gpu_id: u32,
    gfid: Gfid,
    vram_bytes: u64,
    reservation: &'static VfReservation,
) -> VfProvision {
    let (slot, pci, pramin) = {
        let _lock = NodeLockGuard::acquire();
        let Some(gpu) = pf(gpu_id) else { return VfProvision::Rejected };
        let Some(pci) = (unsafe { LinuxPci::lease_raw(gpu.pci) }) else { return VfProvision::Rejected };
        if !reserve_vf_vmmu(gpu, gfid, vram_bytes, reservation) {
            return VfProvision::Rejected;
        }
        (gpu.vf.slots[gfid], pci, gpu.mem.pramin())
    };
    let clear = |base, bytes| scrub_vf_framebuffer(base, bytes, |offset, size| {
        let aperture = pramin.lock();
        slot.scrubbing() && aperture.zero(offset, size)
    });
    let scrubbed = clear(slot.base, slot.bytes) && clear(slot.heap, 0x2_0000);
    drop(pci);

    let _lock = NodeLockGuard::acquire();
    finish_provision_vf_vmmu(gpu_id, gfid, slot, reservation, scrubbed)
}

fn finish_provision_vf_vmmu(
    gpu_id: u32,
    gfid: Gfid,
    slot: VfVmmuSlot,
    reservation: &'static VfReservation,
    scrubbed: bool,
) -> VfProvision {
    let Some(gpu) = pf(gpu_id).filter(|gpu| matches_reservation(&gpu.vf, gfid, reservation)) else {
        return if reservation.released() { VfProvision::Rejected } else { VfProvision::Retiring };
    };
    if reservation.state() != VF_RESERVATION_SCRUBBING {
        return if reservation.released() { VfProvision::Rejected } else { VfProvision::Retiring };
    }
    reservation.set_state(VF_RESERVATION_OWNED);
    if !scrubbed || !gpu.fecs_event_allows_vgpu_host() || !publish_vf_vmmu(gpu, gfid, slot) {
        return if retire_vf_vmmu(gpu, gfid) { VfProvision::Rejected } else { VfProvision::Retiring };
    }
    let _ = gpu.prepare_fecs_event_for_vgpu_host();
    VfProvision::Ready
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VfProvision {
    Ready,
    Rejected,
    Retiring,
}

fn matches_reservation(vf: &VfSession, gfid: Gfid, reservation: &VfReservation) -> bool {
    vf.slots[gfid].reservation
        .is_some_and(|owner| core::ptr::eq(owner, reservation))
}

#[inline(never)]
fn scrub_vf_framebuffer(base: u64, bytes: u64, mut zero: impl FnMut(u64, u64) -> bool) -> bool {
    const WINDOW_BYTES: u64 = 0x1_0000;
    (0..bytes).step_by(WINDOW_BYTES as usize)
        .all(|offset| zero(base + offset, (bytes - offset).min(WINDOW_BYTES)))
}

#[inline(never)]
fn publish_vf_vmmu(gpu: &mut Ga10xGpu, gfid: Gfid, slot: VfVmmuSlot) -> bool {
    let mem = &gpu.mem;
    gpu.vf.publish_vmmu(&mut bar0(gpu.pci), gfid, slot, || mem.fb_flush(), || invalidate_pf(mem))
}

#[inline(never)]
pub(crate) fn unprovision_vf_vmmu(gpu_id: u32, gfid: Gfid, reservation: &VfReservation) -> bool {
    let _lock = NodeLockGuard::acquire();
    if reservation.released() {
        return true;
    }
    if let Some(gpu) = pf(gpu_id).filter(|gpu| matches_reservation(&gpu.vf, gfid, reservation)) {
        return retire_vf_vmmu(gpu, gfid);
    }
    ga10x::retry_retained_dma(gpu_id);
    reservation.released()
}

pub(crate) fn cancel_vf_scrubs(gpu: &Ga10xGpu) {
    if !gpu.vf.slots.iter().any(|(_, slot)| slot.scrubbing()) {
        return;
    }
    let _aperture = gpu.mem.pramin().lock();
    gpu.vf.cancel_scrubs();
}

#[inline(never)]
pub(crate) fn retire_pf_vfs(gpu: &mut Ga10xGpu) -> bool {
    cancel_vf_scrubs(gpu);
    for gfid in Gfid::all() {
        if gpu.vf.slots[gfid].bytes != 0 {
            retire_vf_vmmu(gpu, gfid);
        }
    }
    !gpu.vf.has_reservations()
}

pub(crate) fn confirm_pf_vfs_reset(vf: &mut VfSession) {
    vf.release_clients();
    for (gfid, slot) in vf.slots.iter_mut() {
        if slot.reservation.is_some() {
            vf.pending_pde_copies[gfid].clear();
            vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
            slot.finish_retirement();
        }
    }
    for pending in vf
        .pending_vas_pde_writes
        .iter_mut()
        .chain(vf.pending_default_vas_pde_writes.iter_mut())
    {
        *pending = PendingPdbWrite::NONE;
    }
}

impl VfSession {
    /// A VF is ready once its VMMU segments, the PF TLB and every runlist's ChID range for it are in hardware.
    fn publish_vmmu(
        &mut self,
        io: &mut impl RegisterIo,
        gfid: Gfid,
        slot: VfVmmuSlot,
        flush: impl FnOnce() -> Result<(), i32>,
        invalidate: impl FnOnce() -> Result<(), i32>,
    ) -> bool {
        let VfVmmuSlot { geometry, base, bytes, .. } = slot;
        if self.slots[gfid].complete_scrub_flush(flush).is_err() {
            return false;
        }
        self.slots[gfid].vmmu_started = true;
        if geometry.program(io, &mut self.vmmu_ownership, gfid, base, bytes).is_err()
            || invalidate().is_err()
            || self.runlists.iter_mut().filter(|r| r.pri != 0).any(|r| program_runlist_gfid(io, r, gfid).is_err())
        {
            return false;
        }
        self.slots[gfid].ready = true;
        true
    }

    fn client_partition(gfid: Gfid) -> core::ops::Range<usize> {
        let first = (gfid.get() as usize - 1) * VF_CLIENTS_PER_GFID;
        first..first + VF_CLIENTS_PER_GFID
    }

    /// A free channel record in `gfid`'s own partition; a retiring or unconfirmed one keeps its record.
    fn free_channel_slot(&self, gfid: Gfid) -> Result<usize, NvStatus> {
        VfChannels::partition(gfid).find(|&i| self.channels[i].client == 0).ok_or(status::NO_FREE_FIFOS)
    }

    pub(crate) fn has_reservations(&self) -> bool {
        self.slots.iter().any(|(_, slot)| slot.reservation.is_some())
    }

    /// True when every active VF reservation is still uncommitted (`!slot.ready`, covering both
    /// provisional `SCRUBBING` slots and failed first-VF provisions awaiting retirement).
    pub(crate) fn has_only_provisional_reservations(&self) -> bool {
        let mut uncommitted = false;
        for (_, slot) in self.slots.iter() {
            if slot.reservation.is_some() {
                if slot.ready {
                    return false;
                }
                uncommitted = true;
            }
        }
        uncommitted
    }
}

#[cfg(test)]
impl VfSession {
    pub(crate) fn reserve_for_test(&mut self, gfid: Gfid, reservation: &'static VfReservation) {
        self.slots[gfid].reservation = Some(reservation);
        self.slots[gfid].ready = !self.slots[gfid].scrubbing();
    }
}

#[cfg(test)]
impl VfReservation {
    pub(crate) const fn owned_for_test() -> Self {
        Self(AtomicU32::new(VF_RESERVATION_OWNED))
    }

    pub(crate) const fn scrubbing_for_test() -> Self {
        Self(AtomicU32::new(VF_RESERVATION_SCRUBBING))
    }

    pub(crate) fn own_for_test(&self) {
        self.0.store(VF_RESERVATION_OWNED, Ordering::Relaxed);
    }

    pub(crate) fn released_for_test(&self) -> bool {
        self.released()
    }
}

#[inline(never)]
fn retire_vf_vmmu(gpu: &mut Ga10xGpu, gfid: Gfid) -> bool {
    let Some(slot) = gpu.vf.start_retiring(gfid) else {
        return false;
    };
    if gpu.vf.slots[gfid].complete_scrub_flush(|| gpu.mem.fb_flush()).is_err() {
        return false;
    }
    if !free_vf_clients(gpu, gfid) {
        return false;
    }
    let mut io = bar0(gpu.pci);
    if slot.vmmu_started
        && (slot.geometry.clear(&mut io, &mut gpu.vf.vmmu_ownership, gfid, slot.base, slot.bytes).is_err()
            || invalidate_pf(&gpu.mem).is_err())
    {
        return false;
    }
    let vf_limit = gpu
        .vf
        .slots
        .iter()
        .filter_map(|(other, s)| (other != gfid && s.bytes != 0).then_some(s))
        .map(|s| s.heap - 1)
        .min();
    if gpu.vf.runlists.iter_mut().any(|r| r.restore_gfid(&mut io, gfid, vf_limit.is_none()).is_err()) {
        return false;
    }
    gpu.vf.vmmu_ownership.complete_retirement(gfid);
    gpu.vf.pending_pde_copies[gfid].clear();
    gpu.vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
    gpu.vf.clear_gfid_vas_pending_writes(gfid);
    let last = vf_limit.unwrap_or(gpu.vf.pf_video_last);
    if vf_limit.is_none() {
        gpu.vf.pf_video_last = 0;
    }
    publish_video_last(gpu, last);
    gpu.vf.slots[gfid].finish_retirement();
    true
}

fn runlist_capacity(cfg: u32) -> u32 {
    if cfg & 0x1fff == 0 {
        2048
    } else {
        (cfg & 0x1fff) + 1
    }
}

fn runlist_config(io: &mut impl RegisterIo, runlist: &VfRunlist) -> Result<(u32, u32), NvStatus> {
    if runlist.config_reg != 0 {
        return Ok((runlist.config_reg, runlist.config));
    }
    let ga100 = runlist.pri + GA100_RUNLIST_CFG;
    let ga10x = runlist.pri + GA10X_RUNLIST_CFG;
    let cfg100 = io.read32(ga100)?;
    let cfg10x = io.read32(ga10x)?;
    if cfg100 & (1 << 31) != 0 && cfg10x & (1 << 31) == 0 {
        Ok((ga100, cfg100))
    } else {
        Ok((ga10x, cfg10x))
    }
}

fn program_runlist_gfid(io: &mut impl RegisterIo, runlist: &mut VfRunlist, gfid: Gfid) -> Result<(), NvStatus> {
    let (reg, cfg) = runlist_config(io, runlist)?;
    if runlist.config_reg == 0 {
        io.write32(reg, 0x8000_0000 | (PF_CHIDS - 1))?;
        runlist.config_reg = reg;
        runlist.config = cfg;
    }
    let start = gfid_chid_start(gfid);
    let count = VF_CHIDS.min(runlist_capacity(cfg) - start);
    io.write32(reg + gfid.get() * 4, 0x8000_0000 | (start << 16) | (count - 1))?;
    runlist.configured_gfids |= 1 << gfid.get();
    Ok(())
}

fn rm_status(rc: Result<u32, i32>) -> NvStatus {
    match rc {
        Ok(s) => NvStatus(s),
        Err(ENOMEM) => status::NO_MEMORY,
        Err(ETIMEDOUT) => status::TIMEOUT,
        Err(EBUSY) => status::BUSY_RETRY,
        Err(_) => status::INVALID_STATE,
    }
}

fn trace(gpu: &Ga10xGpu, stage: u32, a: u32, b: u32) {
    unsafe { nv_rs_gsp_log(gpu.pci, stage, a, b) };
}

pub(crate) fn log_vgpu_gsp_trace(gpu_id: u32, stage: u32, a: u32, b: u32) {
    let _lock = NodeLockGuard::acquire();
    if let Some(gpu) = pf(gpu_id) {
        trace(gpu, stage, a, b);
    }
}

/// Upper bound on host client handle candidates tried when skipping PF-reserved or pending
/// firmware roots during VF `ALLOC_ROOT`.
const MAX_VF_CLIENT_CANDIDATES: usize = 128;

/// The VF's root `guest` stands for a client generated in the PF namespace, so guests on
/// different GFIDs can use the same handles and never name a PF client.
fn ensure_vf_client(gpu: &mut Ga10xGpu, gfid: Gfid, guest: u32) -> Result<usize, NvStatus> {
    if let Ok(client) = gpu.vf.firmware_client(gfid, guest) {
        return gpu.vf.active_client(gfid, client);
    }
    if guest == 0 {
        return Err(status::INVALID_CLIENT);
    }
    let i = VfSession::client_partition(gfid)
        .find(|&i| gpu.vf.clients[i].handle == 0)
        .ok_or(status::NO_MEMORY)?;
    let mut client = None;
    for _ in 0..MAX_VF_CLIENT_CANDIDATES {
        let candidate = unsafe { rmapi_node::reserve_vf_firmware_client() }?;
        if candidate != gpu.mem.info.client
            && !crate::gsp_route::mirrored_client_exists(gpu.gpu_id, candidate)
        {
            client = Some(candidate);
            break;
        }
        unsafe { rmapi_node::release_vf_firmware_client(candidate) };
    }
    let client = client.ok_or(status::INSUFFICIENT_RESOURCES)?;
    let mut p = [0u8; 120];
    wr32(&mut p, 0, client);
    wr32(&mut p, 4, u32::MAX);
    let reply = gpu.rm_alloc_staged(client, 0, 0, 0, &mut p);
    if RmObjectLifetime::after_alloc(reply).is_none() {
        unsafe { rmapi_node::release_vf_firmware_client(client) };
    }
    if reply == Ok(0) {
        crate::gsp_route::release_retired_trees_of(gpu, client);
        crate::gsp_route::clear_pending_root_for(gpu.gpu_id, client);
    }
    gpu.vf.record_client_alloc(i, gfid, guest, client, reply)
}

/// A guest's escape parameter block. Every field access is bounds-checked, so a block shorter
/// than what a command reads fails the escape with INVALID_PARAM_STRUCT instead of panicking.
struct VfParams<'a>(&'a mut [u8]);

impl VfParams<'_> {
    fn field(&self, off: usize, len: usize) -> Result<&[u8], NvStatus> {
        off.checked_add(len).and_then(|end| self.0.get(off..end)).ok_or(status::INVALID_PARAM_STRUCT)
    }

    fn u32(&self, off: usize) -> Result<u32, NvStatus> {
        self.field(off, 4).map(|b| rd32(b, 0))
    }

    fn u64(&self, off: usize) -> Result<u64, NvStatus> {
        self.field(off, 8).map(|b| rd64(b, 0))
    }

    fn put_u32(&mut self, off: usize, value: u32) -> Result<(), NvStatus> {
        self.field(off, 4)?;
        wr32(self.0, off, value);
        Ok(())
    }

    fn put_u64(&mut self, off: usize, value: u64) -> Result<(), NvStatus> {
        self.field(off, 8)?;
        wr64(self.0, off, value);
        Ok(())
    }

    fn bytes(&mut self) -> &mut [u8] {
        self.0
    }
}

/// Guest handles a request carries in its top-level block, resolved to firmware handles before
/// anything is written, rewritten for the call and put back for the reply.
struct GuestTop {
    fields: [(usize, u32, u32); 4],
    count: usize,
}

impl GuestTop {
    fn resolve(vf: &VfSession, gfid: Gfid, escape: u32, top: &[u8]) -> Result<Self, NvStatus> {
        let mut this = Self { fields: [(0, 0, 0); 4], count: 0 };
        let mut stage = |off: usize, guest: u32, client: u32| {
            this.fields[this.count] = (off, guest, client);
            this.count += 1;
        };
        let guest = rd32(top, 0);
        let client = vf.firmware_client(gfid, guest)?;
        stage(0, guest, client);
        let handles: &[usize] = match escape {
            0x29 | 0x2b => &[4, 8],
            0x2a | 0x34 => &[4],
            _ => &[],
        };
        for &off in handles {
            if names_client(rd32(top, off), guest, client)? {
                stage(off, guest, client);
            }
        }
        if escape == 0x34 {
            let source = rd32(top, 12);
            let source_client = vf.firmware_client(gfid, source)?;
            stage(12, source, source_client);
            if names_client(rd32(top, 16), source, source_client)? {
                stage(16, source, source_client);
            }
        }
        Ok(this)
    }

    fn apply(&self, top: &mut [u8]) {
        for &(off, _, client) in &self.fields[..self.count] {
            wr32(top, off, client);
        }
    }

    fn restore(&self, top: &mut [u8]) {
        for &(off, guest, _) in &self.fields[..self.count] {
            wr32(top, off, guest);
        }
    }
}

/// Whether a guest object or parent handle names the guest client `guest`. Any other handle
/// that equals the client's firmware handle cannot exist in the firmware namespace, where it
/// would name the client itself.
fn names_client(handle: u32, guest: u32, client: u32) -> Result<bool, NvStatus> {
    if handle == guest {
        Ok(true)
    } else if handle == client {
        Err(status::INVALID_OBJECT_HANDLE)
    } else {
        Ok(false)
    }
}

/// A new object takes no name of its client: neither the guest root nor the firmware root it stands for.
fn check_new_object_name(object: u32, guest: u32, client: u32) -> Result<(), NvStatus> {
    if names_client(object, guest, client)? {
        return Err(status::INSERT_DUPLICATE_NAME);
    }
    Ok(())
}

fn embedded_client_fields(escape: u32, top: &[u8]) -> ClientFields {
    match escape {
        0x2a => vf_client_fields::control_fields(rd32(top, 8)),
        0x2b => vf_client_fields::alloc_fields(rd32(top, 12)),
        _ => ClientFields::EMPTY,
    }
}

pub(crate) fn prepare_vf_subtree_free(gpu: &mut Ga10xGpu, client: u32, object: u32) -> Result<(), i32> {
    let Some(owner) = gpu.vf.clients.iter().copied().find(|owner| owner.handle == client) else {
        return Ok(());
    };
    let runlists = gpu.vf.runlists_for_free(owner, object);
    for runlist in 0..gpu.vf.runlists.len() as u32 {
        if runlists & (1 << runlist) != 0 {
            complete_pending_vf_runlist(gpu, runlist)?;
        }
    }
    Ok(())
}

pub(crate) fn release_vf_subtree_channels(gpu: &mut Ga10xGpu, client: u32, object: u32) {
    let Some(owner) = gpu.vf.clients.iter().copied().find(|owner| owner.handle == client) else {
        return;
    };
    for i in VfChannels::partition(owner.gfid) {
        let ch = gpu.vf.channels[i];
        if !owner.owns_channel(object, &ch) {
            continue;
        }
        if ch.owned_method != 0 {
            gpu.sys.free(ch.owned_method, ch.owned_method_bytes);
        }
        let slot = &mut gpu.vf.slots[ch.gfid];
        if slot.control_publication == Some((ch.client, ch.handle)) {
            slot.control_publication = None;
            slot.control_publication_invalid_address = ch.userd_lost;
        }
        if let UserdUpdate::AwaitingReply(mark) = ch.userd_update {
            gpu.release_late_reply(mark);
        }
        gpu.vf.channels[i].client = 0;
        gpu.vf.pending_pdb_writes[i] = PendingPdbWrite::NONE;
    }
}

fn free_vf_object(gpu: &mut Ga10xGpu, i: usize, parent: u32, object: u32) -> NvStatus {
    let owner = gpu.vf.clients[i];
    let client = owner.handle;
    let root = client == object;
    if owner.root_lifetime != RmObjectLifetime::Live && !root {
        return status::INVALID_STATE;
    }
    if let Some(reply) = ga10x_objects::free_tsg(gpu, client, object) {
        return rm_status(reply);
    }
    let device = object != 0 && owner.device == object;
    if let Err(error) = prepare_vf_subtree_free(gpu, client, object) {
        return rm_status(Err(error));
    }
    let reply = gpu.rm_free_confirmed(client, parent, object);
    let st = gpu.vf.confirm_free(i, object, reply);
    let absent = matches!(
        reply,
        Ok(x) if x == status::OBJECT_NOT_FOUND.0 || x == status::INVALID_OBJECT_HANDLE.0
    );
    let ambiguous = ga10x::is_ga10x_ambiguous_staged(reply);
    let held_vas_free = gpu.vf.slots[owner.gfid]
        .page_directory_hold
        .is_some_and(|hold| hold.client == client && hold.vaspace != 0 && object == hold.vaspace);
    let held_vas_absent = held_vas_free
        && gpu.vf.slots[owner.gfid]
            .page_directory_hold
            .is_some_and(|hold| hold.free_pending)
        && absent;
    if held_vas_free
        && ambiguous
        && let Some(hold) = gpu.vf.slots[owner.gfid].page_directory_hold.as_mut()
    {
        hold.free_pending = true;
    }
    let copy_vas_free = {
        let pending = &gpu.vf.pending_pde_copies[owner.gfid];
        pending.active() && pending.client == client && pending.object != 0 && object == pending.handle
    };
    let copy_vas_absent =
        copy_vas_free && gpu.vf.pending_pde_copies[owner.gfid].free_pending && absent;
    if copy_vas_free && ambiguous {
        gpu.vf.pending_pde_copies[owner.gfid].free_pending = true;
    }
    if st != NvStatus::OK && !held_vas_absent && !copy_vas_absent {
        return st;
    }
    release_vf_subtree_channels(gpu, client, object);
    if let Some(hold) = gpu.vf.slots[owner.gfid].page_directory_hold
        && hold.client == client
        && (root || object == hold.device || (hold.vaspace != 0 && object == hold.vaspace))
    {
        if let Some(mark) = hold.late_reply {
            gpu.release_late_reply(mark);
        }
        gpu.vf.slots[owner.gfid].page_directory_hold = None;
        gpu.vf.slots[owner.gfid].pdb_flush_pending = true;
    }
    for s in gpu
        .vf
        .va_spaces
        .iter_mut()
        .chain(gpu.vf.device_default_vas.iter_mut())
    {
        if s.client == client && (root || device || s.handle == object) {
            s.client = 0;
        }
    }
    gpu.vf.transfer_or_discard_freed_vas_pending_writes();
    if root {
        gpu.vf.clients[i].handle = 0;
        unsafe { rmapi_node::release_vf_firmware_client(client) };
        ga10x_objects::client_free(gpu, client);
    } else {
        if device {
            gpu.vf.clients[i].device = 0;
            gpu.vf.clients[i].device_lifetime = RmObjectLifetime::Live;
            ga10x_objects::device_tsgs_free(gpu, client, object);
        }
        ga10x_objects::obj_free(gpu, client, object);
    }
    if copy_vas_absent { NvStatus::OK } else { st }
}

fn free_vf_clients(gpu: &mut Ga10xGpu, gfid: Gfid) -> bool {
    for i in 0..gpu.vf.clients.len() {
        let client = gpu.vf.clients[i];
        if client.handle != 0
            && client.gfid == gfid
            && free_vf_object(gpu, i, 0, client.handle) != NvStatus::OK
        {
            return false;
        }
    }
    true
}

pub(crate) fn retire_vf_guest_session(gpu_id: u32, gfid: Gfid) -> bool {
    let _lock = NodeLockGuard::acquire();
    let Some(gpu) = pf(gpu_id) else { return false };
    if gpu.vf.slot(gfid).is_none() || !free_vf_clients(gpu, gfid) {
        return false;
    }
    gpu.vf.pending_pde_copies[gfid].clear();
    gpu.vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
    gpu.vf.clear_gfid_vas_pending_writes(gfid);
    true
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum VfEscapeOutcome {
    Complete(NvStatus),
    ControlAcceptedUnpublished,
}

/// Forwards an RM escape of the PF (`gfid` None) or of a VF.
pub(crate) fn forward_escape_gfid(
    gpu_id: u32,
    gfid: Option<Gfid>,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<VfEscapeOutcome> {
    let _lock = NodeLockGuard::acquire();
    let Some(gfid) = gfid else {
        return super::forward_escape(gpu_id, escape, top, params).map(VfEscapeOutcome::Complete);
    };
    let gpu = pf(gpu_id)?;
    let Some(slot) = gpu.vf.slot(gfid) else {
        return Some(VfEscapeOutcome::Complete(status::INVALID_STATE));
    };
    let status_offset = match escape {
        0x29 if top.len() >= 0x10 => 0x0c,
        0x2a if top.len() >= 0x20 => 0x1c,
        0x2b if top.len() >= 0x20 => {
            if top.len() >= 0x30 {
                0x28
            } else {
                0x1c
            }
        }
        0x34 if top.len() >= 0x1c => 0x18,
        0x57 if top.len() >= 0x40 => 0x38,
        0x58 if top.len() >= 0x30 => 0x28,
        _ => return None,
    };
    let st = forward_guest_escape(gpu, gfid, slot, escape, top, params);
    if escape == 0x2a && st == NvStatus::OK && gpu.vf.slots[gfid].control_publication.is_some() {
        wr32(top, status_offset, status::BUSY_RETRY.0);
        return Some(VfEscapeOutcome::ControlAcceptedUnpublished);
    }
    wr32(top, status_offset, st.0);
    Some(VfEscapeOutcome::Complete(st))
}

/// Runs a VF escape in stock's order (`_rmapiRmControl`: the client, then what the command needs):
/// the guest client is resolved, the VF's pending publication is settled, the escape is admitted,
/// and only then are its client handles replaced by firmware handles and put back for the reply.
/// Only an explicit root allocation creates the firmware client, and only after every gate, so a
/// refused root has no side effect.
fn forward_guest_escape(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    slot: VfVmmuSlot,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> NvStatus {
    let creates_root = escape == 0x2b && allocates_root(top);
    let gates = |gpu: &mut Ga10xGpu, top: &[u8], params: &[u8]| {
        settle_vf_publication(gpu, gfid, escape, top, params)
            .and_then(|()| admit_vf_escape(gpu, escape, top))
    };
    if creates_root
        && let Err(st) = check_root_shape(top)
            .and_then(|()| gates(gpu, top, params))
            .and_then(|()| check_new_root(gpu, gfid, top))
            .and_then(|()| ensure_vf_client(gpu, gfid, rd32(top, 0)).map(|_| ()))
    {
        return st;
    }
    let guest = match GuestTop::resolve(&gpu.vf, gfid, escape, top) {
        Ok(guest) => guest,
        Err(st) => return st,
    };
    if !creates_root && let Err(st) = gates(gpu, top, params) {
        return st;
    }
    guest.apply(top);
    let fields = embedded_client_fields(escape, top);
    let st = match fields.rewrite(params, |handle| gpu.vf.firmware_client(gfid, handle)) {
        Ok(()) => {
            let st = dispatch_vf_escape(gpu, gfid, slot, escape, top, &mut VfParams(params));
            fields.rewrite(params, |handle| Ok(gpu.vf.guest_client(gfid, handle))).map_or_else(|err| err, |()| st)
        }
        Err(st) => st,
    };
    guest.restore(top);
    st
}

fn allocates_root(top: &[u8]) -> bool {
    matches!(rd32(top, 12), 0 | 0x41)
}

/// A root allocation names its new client as the client and the new object alike.
fn check_root_shape(top: &[u8]) -> Result<(), NvStatus> {
    if rd32(top, 8) == rd32(top, 0) { Ok(()) } else { Err(status::INVALID_OBJECT_HANDLE) }
}

/// A guest root, as 580's `serverAllocClient` takes a caller-chosen client handle: one already in use is
/// INSERT_DUPLICATE_NAME, and then any `hObjectParent` is OBJECT_NOT_FOUND, before the client exists.
fn check_new_root(gpu: &Ga10xGpu, gfid: Gfid, top: &[u8]) -> Result<(), NvStatus> {
    if gpu.vf.firmware_client(gfid, rd32(top, 0)).is_ok() {
        Err(status::INSERT_DUPLICATE_NAME)
    } else if rd32(top, 4) != 0 {
        Err(status::OBJECT_NOT_FOUND)
    } else {
        Ok(())
    }
}

/// A published copy's temporary VA space whose free GSP-RM did not confirm is the host's to
/// retry: each escape of that VF retries it, and a failure keeps it tracked without blocking
/// work that does not use it. Only a device-default copy, which needs the slot, waits on it.
fn retry_vf_temporary_vas_frees(gpu: &mut Ga10xGpu, gfid: Gfid) {
    for i in 0..gpu.vf.clients.len() {
        let owner = gpu.vf.clients[i];
        if owner.handle != 0 && owner.gfid == gfid && owner.temporary_vas.tracked() {
            free_vf_object(gpu, i, owner.temporary_vas.parent, owner.temporary_vas.handle);
        }
    }
}

fn is_confirming_page_directory_control(
    gpu: &Ga10xGpu,
    gfid: Gfid,
    escape: u32,
    top: &[u8],
    params: &[u8],
) -> bool {
    if escape != 0x2a || top.len() < 12 {
        return false;
    }
    let Some(hold) = gpu.vf.slots[gfid].page_directory_hold else {
        return false;
    };
    let Ok(client) = gpu.vf.firmware_client(gfid, rd32(top, 0)) else {
        return false;
    };
    let device = rd32(top, 4);
    let cmd = rd32(top, 8);
    let (vaspace, all_channels, ch_id) = match cmd {
        CTRL_CMD_DMA_SET_PAGE_DIRECTORY if params.len() >= 32 => {
            let all_channels = (rd32(params, 0x0c) & SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS) != 0;
            let ch_id = if all_channels { 0 } else { rd32(params, 0x14) };
            (rd32(params, 0x10), all_channels, ch_id)
        }
        CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY if params.len() >= 8 => (rd32(params, 0x00), true, 0),
        _ => return false,
    };
    hold.covered_by(client, device, vaspace, all_channels, ch_id)
}

/// A VF's unfinished reserved-PDE copy admits only its own retry, and its unpublished channel
/// control or unconfirmed page-directory update holds later escapes of that VF until it is
/// settled. A free goes through: freeing the channel or VASpace/device/client retires its hold,
/// and the copy is settled by the free itself. Once any late reply has arrived, a confirming
/// SET/UNSET_PAGE_DIRECTORY for the held `(client, device, vaspace)` also goes through so the
/// guest can re-establish a confirmed page directory state.
fn settle_vf_publication(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    escape: u32,
    top: &[u8],
    params: &[u8],
) -> Result<(), NvStatus> {
    retry_vf_temporary_vas_frees(gpu, gfid);
    if escape == 0x29 {
        return Ok(());
    }
    let copy_retry = escape == 0x2a && rd32(top, 8) == CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES;
    if gpu.vf.pending_pde_copies[gfid].active() && !copy_retry {
        return Err(status::INVALID_STATE);
    }
    if gpu.vf.slot(gfid).is_some_and(|slot| {
        slot.control_publication.is_none() && slot.page_directory_hold.is_some()
    }) && is_confirming_page_directory_control(gpu, gfid, escape, top, params)
    {
        return settle_page_directory_late_reply(gpu, gfid).map_err(|error| rm_status(Err(error)));
    }
    complete_vf_control_publication_locked(gpu, gfid).map_err(|error| rm_status(Err(error)))
}

/// The mediator converts no embedded pointer, so a VF control goes to GSP-RM only as a block
/// without one, and no GPFIFO channel is allocated through the generic escape.
fn admit_vf_escape(gpu: &Ga10xGpu, escape: u32, top: &[u8]) -> Result<(), NvStatus> {
    let abi = if gpu.gmc() { super::GspAbiVersion::R620 } else { super::GspAbiVersion::R580 };
    let refused = match escape {
        0x2a => !nv_rs_core::gpu::gsp_pointer_controls::vf_forwards_flat(abi, rd32(top, 8)),
        0x2b => is_gpfifo_class(rd32(top, 12)),
        _ => false,
    };
    if refused { Err(NvStatus::NOT_SUPPORTED) } else { Ok(()) }
}

fn dispatch_vf_escape(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    slot: VfVmmuSlot,
    escape: u32,
    top: &mut [u8],
    params: &mut VfParams,
) -> NvStatus {
    let client = rd32(top, 0);
    match escape {
        0x2b if allocates_root(top) => match gpu.vf.client(gfid, client) {
            Some(i) => forward_vf_alloc(gpu, i, rd32(top, 4), rd32(top, 8), rd32(top, 12), params.bytes()),
            None => status::INVALID_CLIENT,
        },
        0x2b => match gpu.vf.active_client(gfid, client) {
            Ok(i) => forward_vf_alloc(gpu, i, rd32(top, 4), rd32(top, 8), rd32(top, 12), params.bytes()),
            Err(st) => st,
        },
        0x29 if rd32(top, 8) == VF_TEMPORARY_VAS_HANDLE => status::INVALID_OBJECT_HANDLE,
        0x29 => gpu.vf.client(gfid, client).map_or(status::INVALID_CLIENT, |i| {
            free_vf_object_settling_copy(gpu, gfid, slot, i, rd32(top, 4), rd32(top, 8))
        }),
        _ => match gpu.vf.active_client(gfid, client) {
            Ok(i) => forward_vf_client_escape(gpu, i, slot, escape, top, params),
            Err(_) if retries_pending_copy(gpu, gfid, escape, top, params) => status::BUSY_RETRY,
            Err(st) => st,
        },
    }
}

/// A control that repeats `gfid`'s recorded unconfirmed reserved-PDE copy.
fn retries_pending_copy(gpu: &Ga10xGpu, gfid: Gfid, escape: u32, top: &[u8], params: &VfParams) -> bool {
    escape == 0x2a
        && rd32(top, 8) == CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES
        && params.field(0, COPY_PDES_BYTES).is_ok_and(|request| {
            gpu.vf.pending_pde_copies[gfid].retried_by(rd32(top, 0), rd32(top, 4), request)
        })
}

/// A free by the client of an unfinished reserved-PDE copy first publishes a copy GSP-RM
/// accepted. A copy whose outcome GSP-RM never confirmed is retired by a successful free of that
/// client or of the copy's address space, which takes the copied directories with it.
#[inline(never)]
fn free_vf_object_settling_copy(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    slot: VfVmmuSlot,
    i: usize,
    parent: u32,
    object: u32,
) -> NvStatus {
    let owner = gpu.vf.clients[i];
    let client = owner.handle;
    let is_device = object != 0 && owner.device == object;
    let pending = &gpu.vf.pending_pde_copies[gfid];
    if pending.permits_guest_free(client) {
        return free_vf_object(gpu, i, parent, object);
    }
    if pending.confirmed {
        let (published, retires) = (
            pending.published,
            object == client || is_device || object == pending.handle,
        );
        if !published && let Err(st) = publish_pending_pde_copy(gpu, gfid, slot) {
            return st;
        }
        let st = free_vf_object(gpu, i, parent, object);
        if st == NvStatus::OK && retires {
            gpu.vf.pending_pde_copies[gfid].clear();
            gpu.vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
        }
        return st;
    }
    if object != client && object != pending.handle {
        return status::INVALID_STATE;
    }
    let st = free_vf_object(gpu, i, parent, object);
    if st == NvStatus::OK {
        if let Err(err) = reconcile_surviving_alias_after_unconfirmed_copy(gpu, gfid, slot) {
            gpu.vf.pending_pde_copies[gfid].free_pending = true;
            return err;
        }
        gpu.vf.pending_pde_copies[gfid].clear();
        gpu.vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
    }
    st
}

/// After an unconfirmed `COPY_SERVER_RESERVED_PDES` target is freed without retrying COPY, check
/// whether any surviving VA-space alias still reaches the same `(gfid, pde3)` backing. If so,
/// reconcile the candidate COPY's reserved PDEs against `pre_entries` (converting any SPA entries
/// GSP-RM wrote if it had applied the timed-out COPY); if the backing changed, update every
/// surviving alias's revision/levels and drop any stale scan replay.
#[inline(never)]
fn reconcile_surviving_alias_after_unconfirmed_copy(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    slot: VfVmmuSlot,
) -> Result<(), NvStatus> {
    let Ok(mut backing) = ga10x_mem::params(COPY_PDES_BYTES) else {
        return Err(status::NO_MEMORY);
    };
    let block = backing.get();
    let pending = &gpu.vf.pending_pde_copies[gfid];
    copy(block, &pending.request);
    let pre_entries = pending.pre_entries;
    let virt_lo = rd64(block, 0x10);
    let mut levels = [(0, 0, 0); COPY_PDE_LEVELS];
    translate_reserved_pdes(slot, block, &mut levels)?;
    let pde3 = levels[0].0;
    if pde3 == 0 {
        return Ok(());
    }
    let has_surviving_alias = gpu
        .vf
        .va_spaces
        .iter()
        .chain(gpu.vf.device_default_vas.iter())
        .any(|other| other.client != 0 && other.gfid == gfid && other.pde3 == pde3);
    if !has_surviving_alias {
        return Ok(());
    }
    let changed = reconcile_vf_reserved_pdes(gpu, gfid, slot, virt_lo, &levels, pre_entries)
        .map_err(|error| rm_status(Err(error)))?;
    if changed {
        let rev = gpu.vf.next_vas_backing_rev();
        for (other, other_pw) in gpu
            .vf
            .va_spaces
            .iter_mut()
            .zip(gpu.vf.pending_vas_pde_writes.iter_mut())
            .chain(
                gpu.vf
                    .device_default_vas
                    .iter_mut()
                    .zip(gpu.vf.pending_default_vas_pde_writes.iter_mut()),
            )
        {
            if other.client != 0 && other.gfid == gfid && other.pde3 == pde3 {
                other.backing_rev = rev;
                other.reserved_va_lo = virt_lo;
                store_reserved_pde_levels(&mut other.reserved_levels, &levels);
                *other_pw = PendingPdbWrite::NONE;
            }
        }
    }
    Ok(())
}

/// Publishes the reserved PDEs of a copy GSP-RM accepted, from the request the guest sent. The copy stays recorded,
/// so a retry of it is answered from its saved reply, until a FREE of its client or address space succeeds.
#[inline(never)]
fn publish_pending_pde_copy(gpu: &mut Ga10xGpu, gfid: Gfid, slot: VfVmmuSlot) -> Result<(), NvStatus> {
    let Ok(mut backing) = ga10x_mem::params(COPY_PDES_BYTES) else {
        return Err(status::NO_MEMORY);
    };
    let block = backing.get();
    let pending = &gpu.vf.pending_pde_copies[gfid];
    copy(block, &pending.request);
    let pre_entries = pending.pre_entries;
    let mut levels = [(0, 0, 0); COPY_PDE_LEVELS];
    translate_reserved_pdes(slot, block, &mut levels)?;
    reconcile_vf_reserved_pdes(gpu, gfid, slot, rd64(block, 0x10), &levels, pre_entries)
        .map_err(|error| rm_status(Err(error)))?;
    gpu.vf.pending_pde_copies[gfid].published = true;
    Ok(())
}

/// Adapts R620-resized allocation parameter structs whose new fields sit strictly at the tail
/// (`0xa06c` `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS`: 32 → 20 bytes; `0x9067`
/// `NV_CTXSHARE_ALLOCATION_PARAMETERS`: 16 → 12 bytes) onto R580 GSP-RM.
fn vf_alloc_params_for_firmware<'a>(gmc: bool, class: u32, p: &'a mut [u8]) -> &'a mut [u8] {
    if gmc {
        return p;
    }
    match (class, p.len()) {
        (0xa06c, 32) => &mut p[..20],
        (0x9067, 16) => &mut p[..12],
        _ => p,
    }
}

fn forward_vf_alloc(
    gpu: &mut Ga10xGpu,
    i: usize,
    parent: u32,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> NvStatus {
    let (client, gfid) = (gpu.vf.clients[i].handle, gpu.vf.clients[i].gfid);
    if let Err(st) = check_vf_object_allocation(gpu, gfid, client, parent, object, class == 0xa06c) {
        return st;
    }
    let p = vf_alloc_params_for_firmware(gpu.gmc(), class, p);
    match class {
        0 | 0x41 => NvStatus::OK,
        0x80 => {
            if let Err(st) = gpu.vf.clients[i].check_device_alloc(object) {
                return st;
            }
            let reply = gpu.rm_alloc_staged(client, parent, object, class, p);
            gpu.vf.clients[i].record_device_alloc(parent, object, reply)
        }
        0xa06c => rm_status(ga10x_objects::tsg_alloc(gpu, client, parent, object, p)),
        _ => rm_status(gpu.rm_alloc(client, parent, object, class, p)),
    }
}

fn forward_vf_client_escape(
    gpu: &mut Ga10xGpu,
    i: usize,
    slot: VfVmmuSlot,
    escape: u32,
    top: &mut [u8],
    p: &mut VfParams,
) -> NvStatus {
    let VfClient {
        handle: client,
        gfid,
        ..
    } = gpu.vf.clients[i];
    let object = rd32(top, 8);
    match escape {
        0x2a if rd32(top, 4) == VF_TEMPORARY_VAS_HANDLE => status::INVALID_OBJECT_HANDLE,
        0x2a => forward_vf_control(gpu, i, slot, rd32(top, 4), object, p),
        0x34 => {
            if let Err(st) = check_vf_object_allocation(gpu, gfid, client, rd32(top, 4), object, false) {
                return st;
            }
            let src_client = rd32(top, 12);
            if let Err(st) = gpu.vf.active_client(gfid, src_client) {
                return st;
            }
            let src = rd32(top, 16);
            if src == VF_TEMPORARY_VAS_HANDLE {
                return status::INVALID_OBJECT_HANDLE;
            }
            let tracking = match gpu.vf.dup_tracking(client, object, src_client, src) {
                Ok(tracking) => tracking,
                Err(st) => return st,
            };
            let st = rm_status(gpu.rm_dup_object(
                client,
                rd32(top, 4),
                object,
                src_client,
                src,
                rd32(top, 20),
            ));
            if st == NvStatus::OK && let Some(tracking) = tracking {
                gpu.vf.duplicate_tracked_space(client, object, tracking);
            }
            st
        }
        0x57 => map_vf_memory_dma(gpu, top),
        0x58 => {
            let len = if gpu.gmc() { 0x30 } else { 0x28 };
            forward_vf_dma(gpu, func::UNMAP_MEMORY_DMA, top, len)
        }
        _ => NvStatus::NOT_SUPPORTED,
    }
}

fn check_vf_object_allocation(
    gpu: &Ga10xGpu, gfid: Gfid, client: u32, parent: u32, object: u32, tsg_alloc: bool,
) -> Result<(), NvStatus> {
    if parent == VF_TEMPORARY_VAS_HANDLE || gpu.objs.vf_tsg_free_pending(client, parent) {
        return Err(status::INVALID_STATE);
    }
    if object == VF_TEMPORARY_VAS_HANDLE || (!tsg_alloc && gpu.objs.vf_tsg_free_pending(client, object))
        || gpu.vf.channels.of(gfid).iter().any(|ch| ch.client == client && ch.handle == object && ch.lifetime != RmObjectLifetime::Live)
    {
        return Err(status::INSERT_DUPLICATE_NAME);
    }
    Ok(())
}

fn forward_vf_dma(gpu: &mut Ga10xGpu, function: u32, top: &mut [u8], len: usize) -> NvStatus {
    let p = match gpu.scratch(len) {
        Ok(p) => p,
        Err(e) => return rm_status(Err(e)),
    };
    copy(p, &top[..len]);
    if function == func::UNMAP_MEMORY_DMA && len == 0x30 {
        wr32(p, 0x28, 0);
    }
    rm_status(gpu.rpc_scratch(function, len).map(|(st, _)| st))
}

/// NV_ESC_RM_MAP_MEMORY_DMA arrives as the guest's NVOS46 block (`flags2` +0x24, `kindOverride`
/// +0x28, `dmaOffset` +0x30, `status` +0x38). Stock CPU-RM sends GSP-RM a different block
/// (`_nv054844rm`, function 0xe, 0x38 bytes: `flags` at +0x20 and `dmaOffset` at +0x28, with no
/// `kindOverride`), and copies the reply's `dmaOffset` back. The VF request takes the same shape.
fn map_vf_memory_dma(gpu: &mut Ga10xGpu, top: &mut [u8]) -> NvStatus {
    let Ok(block) = VfMapMemoryDma::decode(top) else {
        return status::INVALID_ARGUMENT;
    };
    // `NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES`: stock passes the kind only then (`virtual_mem.c`). 620's GSP-RM takes it
    // in the v2C_05 payload; R580's has no field for it, so the request is refused rather than mapped without it.
    let kind_override = block.map.flags & NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES != 0;
    let gmc = gpu.gmc();
    if kind_override && !gmc {
        return NvStatus::NOT_SUPPORTED;
    }
    let p = match gpu.scratch(MAP_MEMORY_DMA_PAYLOAD_BYTES) {
        Ok(p) => p,
        Err(e) => return rm_status(Err(e)),
    };
    let kind = if kind_override { block.kind_override } else { 0 };
    let encoded = if gmc { block.map.encode_v2c05(kind, p) } else { block.map.encode(p) };
    if encoded.is_err() {
        return status::INVALID_STATE;
    }
    match gpu.rpc_scratch(func::MAP_MEMORY_DMA, MAP_MEMORY_DMA_PAYLOAD_BYTES) {
        Ok((0, n)) => match MapMemoryDmaPayload::decode(gpu.rpc_reply(n)) {
            Ok(reply) if VfMapMemoryDma::set_dma_offset(top, reply.dma_offset).is_ok() => NvStatus::OK,
            _ => status::INVALID_STATE,
        },
        rc => rm_status(rc.map(|(st, _)| st)),
    }
}

fn forward_vf_control(
    gpu: &mut Ga10xGpu,
    i: usize,
    slot: VfVmmuSlot,
    object: u32,
    cmd: u32,
    p: &mut VfParams,
) -> NvStatus {
    let (client, gfid) = (gpu.vf.clients[i].handle, gpu.vf.clients[i].gfid);
    let channel = match live_vf_channel(gpu, gfid, client, object) {
        Ok(channel) => channel,
        Err(st) => return st,
    };
    if cmd == CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES {
        return forward_vf_copy_server_reserved_pdes(gpu, i, slot, object, p);
    }
    if let Err(st) = complete_vf_pending_page_updates(gpu, gpu.vf.clients[i].gfid) {
        return st;
    }
    if cmd == CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB {
        return check_vf_zombie_subctx_pdb(slot, p).err().unwrap_or(NvStatus::OK);
    }
    if cmd == CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS {
        if p.bytes().len() < 0x54 {
            return status::INVALID_PARAM_STRUCT;
        }
        if rd32(p.bytes(), 0x50) > 2 {
            return status::INVALID_ARGUMENT;
        }
        // `ga10x_objects::tsg_alloc` already allocates and promotes host-owned fault method
        // buffers to GSP-RM when `KEPLER_CHANNEL_GROUP_A` (`0xa06c`) is created. Confirm that
        // `(client, object)` names a live TSG owned by this VF with promoted method buffers
        // before succeeding without re-promoting them.
        return if gpu.objs.vf_tsg_has_promoted_method_buffers(client, object) {
            NvStatus::OK
        } else {
            status::INVALID_OBJECT_HANDLE
        };
    }
    if cmd == CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN && let Some(ch) = channel {
        return p.put_u32(0, ch.work_submit_token()).err().unwrap_or(NvStatus::OK);
    }
    let named = if cmd == FIFO_UPDATE_CHANNEL_INFO {
        match p.u32(0).and_then(|client| Ok((client, p.u32(4)?))) {
            Ok(named) => Some(named),
            Err(st) => return st,
        }
    } else {
        None
    };
    // Stock `subdeviceCtrlCmdFifoUpdateChannelInfo_IMPL` resolves the named handle with `CliGetKernelChannel`
    // and refuses one that is not a channel with NV_ERR_INVALID_CHANNEL: here, one that is not this VF's.
    if let Some((client, handle)) = named {
        match live_vf_channel(gpu, gfid, client, handle) {
            Ok(Some(_)) => {}
            Ok(_) => return status::INVALID_CHANNEL,
            Err(st) => return st,
        }
    }
    let st = if matches!(
        cmd,
        CTRL_CMD_DMA_SET_PAGE_DIRECTORY | CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY
    ) {
        let (vaspace, all_channels, ch_id) = if cmd == CTRL_CMD_DMA_SET_PAGE_DIRECTORY {
            if let Err(st) = validate_set_page_directory(slot, p.bytes()) {
                return st;
            }
            let all_channels = (rd32(p.bytes(), 0x0c) & SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS) != 0;
            let ch_id = if all_channels { 0 } else { rd32(p.bytes(), 0x14) };
            (rd32(p.bytes(), 0x10), all_channels, ch_id)
        } else {
            if p.bytes().len() < 8 {
                return status::INVALID_PARAM_STRUCT;
            }
            (rd32(p.bytes(), 0x00), true, 0)
        };
        let reply = gpu.rm_page_directory_control(client, object, cmd, p.bytes());
        if ga10x::is_ga10x_ambiguous_staged(reply) {
            hold_unconfirmed_page_directory(
                gpu,
                gfid,
                client,
                object,
                vaspace,
                all_channels,
                ch_id,
            );
        } else if reply == Ok(0)
            && let Some(hold) = gpu.vf.slots[gfid].page_directory_hold
            && hold.covered_by(client, object, vaspace, all_channels, ch_id)
        {
            if let Some(mark) = hold.late_reply {
                gpu.release_late_reply(mark);
            }
            gpu.vf.slots[gfid].page_directory_hold = None;
            gpu.vf.slots[gfid].pdb_flush_pending = true;
        }
        rm_status(reply.map_err(|(error, _)| error))
    } else if matches!(cmd, CTRL_CMD_GPU_PROMOTE_CTX | CTRL_CMD_GPU_INITIALIZE_CTX) {
        let Ok(mut translated) = ga10x_mem::params(p.bytes().len()) else {
            return status::NO_MEMORY;
        };
        let q = translated.get();
        copy(q, p.bytes());
        if let Err(st) = translate_context_control(slot, cmd, &mut VfParams(q)) {
            return st;
        }
        if gpu.golden_fecs_promoted {
            return status::INVALID_STATE;
        }
        let golden = ga10x_objects::ensure_golden_for_vf(gpu);
        if golden != 0 {
            return NvStatus(golden);
        }
        if !gpu.prepare_fecs_event_for_vgpu_host() {
            return status::INVALID_STATE;
        }
        rm_status(gpu.rm_control(client, object, cmd, q))
    } else if !gpu.gmc()
        && nv_rs_core::rmapi::r620_translate::is_unsupported_r620_control_on_580(cmd, p.bytes().len())
    {
        NvStatus::NOT_SUPPORTED
    } else if !gpu.gmc()
        && let Some(target_len) =
            nv_rs_core::rmapi::r620_translate::target_580_size(cmd, p.bytes().len())
    {
        let st = forward_vf_r620_resized(gpu, client, object, cmd, target_len, p.bytes());
        vf_answer_license_control(cmd, st, p.bytes())
    } else {
        let reply = gpu.rm_control_with_outcome(client, object, cmd, p.bytes());
        let st = rm_status(reply.map_err(|(error, _)| error));
        if ga10x::is_ga10x_ambiguous_staged(reply)
            && let Some((client, handle)) = named
        {
            hold_unconfirmed_userd_update(gpu, gfid, client, handle);
            return st;
        }
        vf_answer_license_control(cmd, st, p.bytes())
    };
    let channel = match named {
        Some((client, handle)) if st == NvStatus::OK => {
            match follow_vf_userd_update(gpu, slot, gfid, client, handle) {
                Ok(ch) => ch,
                Err(_) => {
                    // A transient RAMFC MMIO read failure must not permanently mark `userd_lost`
                    // or `Followed`: keep the channel fenced and publication pending so the next
                    // attempt retries the RAMFC read without resending the control.
                    if let Some(i) = gpu.vf.channel_index(gfid, client, handle) {
                        gpu.vf.channels[i].userd_update = UserdUpdate::Unconfirmed;
                    }
                    let regs = gpu.mem.regs;
                    gpu.vf.disable_unfollowed_channel(&regs, gfid, client, handle);
                    gpu.vf.slots[gfid].set_control_publication(Some((client, handle)));
                    return st;
                }
            }
        }
        _ => channel,
    };
    if let Some(ch) = channel.filter(|ch| ch.userd_update != UserdUpdate::Followed) {
        gpu.vf.slots[ch.gfid].control_publication = Some((ch.client, ch.handle));
        return status::BUSY_RETRY;
    }
    if let Some(ch) = channel.filter(|ch| ch.userd_lost) {
        gpu.vf.slots[ch.gfid].set_control_publication(Some((ch.client, ch.handle)));
        return status::INVALID_ADDRESS;
    }
    if st == NvStatus::OK && let Some(ch) = channel && publish_followed_channel(gpu, ch).is_err() {
        gpu.vf.slots[ch.gfid].set_control_publication(Some((ch.client, ch.handle)));
    }
    st
}

/// Answers mediated vGPU VF license queries (`0x2081_0108` feature/licensed flag and
/// `0x2081_0109` license state = 2) when PF GSP-RM reports unlicensed/unsupported on consumer
/// hardware, so unmodified guest `libcuda.so` accepts `cuDevicePrimaryCtxRetain`.
fn vf_answer_license_control(cmd: u32, st: NvStatus, params: &mut [u8]) -> NvStatus {
    const CMD_BINAPI_LICENSE_STATE: u32 = 0x2081_0109;
    const VF_LICENSE_STATE_LICENSED: u32 = 2;
    if cmd == nv_rs_core::rmapi::r620_translate::CMD_BINARY_API_108
        && st == NvStatus::OK
        && !params.is_empty()
        && params[0] == 0
    {
        params[0] = 1;
        return NvStatus::OK;
    }
    if cmd == CMD_BINAPI_LICENSE_STATE && params.len() >= 176 {
        if st == NvStatus::OK && rd32(params, 0) == VF_LICENSE_STATE_LICENSED {
            return NvStatus::OK;
        }
        if st == NvStatus::OK || st == NvStatus::NOT_SUPPORTED {
            if st == NvStatus::NOT_SUPPORTED {
                zero(params);
            }
            wr32(params, 0, VF_LICENSE_STATE_LICENSED);
            return NvStatus::OK;
        }
    }
    st
}

/// Validates `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS` (`0x0080_1813`) for a VF:
/// when `flags.aperture == VIDMEM (0)`, verifies the guest-physical PDB address lies within
/// the VF's VMMU partition (`slot.spa`), while keeping the GPA intact because hardware VMMU
/// translates `NV_RAMIN_PAGE_DIR_BASE` (`inst+0x200`) for GFID!=0 channels.
fn validate_set_page_directory(slot: VfVmmuSlot, params: &[u8]) -> Result<(), NvStatus> {
    if params.len() < 32 {
        return Err(status::INVALID_PARAM_STRUCT);
    }
    let aperture = rd32(params, 0x0c) & 0x3;
    if aperture == 0 {
        let gpa = rd64(params, 0x00);
        slot.spa(gpa, 0x1000).ok_or(status::INVALID_ADDRESS)?;
    }
    Ok(())
}

/// Translates an R620-sized VF RM control (`NV2080_CTRL_CMD_GPU_GET_INFO_V2` 588→564 bytes,
/// `0x2080_852e` 1432→528, `0x2081_0108` 1376→992, etc.) onto an R580 GSP-RM using `r620_translate`,
/// matching the PF path (`gsp_route::forward_r620_resized_gsp`).
#[inline(never)]
fn forward_vf_r620_resized(
    gpu: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    target_len: usize,
    params: &mut [u8],
) -> NvStatus {
    forward_vf_r620_resized_with(cmd, target_len, params, |len, params, fill, on_reply| {
        match gpu.rm_control_in_scratch(client, object, cmd, len, |v580| fill(params, v580)) {
            Ok((0, Some(v580))) => match on_reply(v580, params) {
                Ok(()) => NvStatus::OK,
                Err(st) => NvStatus(st),
            },
            Ok((0, None)) => status::INVALID_STATE,
            Ok((st, _)) => NvStatus(st),
            Err((e, _)) => rm_status(Err(e)),
        }
    })
}

fn forward_vf_r620_resized_with(
    cmd: u32,
    target_len: usize,
    params: &mut [u8],
    mut call: impl FnMut(
        usize,
        &mut [u8],
        &mut dyn FnMut(&[u8], &mut [u8]) -> Result<(), u32>,
        &mut dyn FnMut(&[u8], &mut [u8]) -> Result<(), u32>,
    ) -> NvStatus,
) -> NvStatus {
    use nv_rs_core::rmapi::r620_translate as r620;
    if cmd == r620::CMD_GPU_GET_INFO_V2 {
        let plan = match r620::gpu_info_v2_plan(params) {
            Ok(p) => p,
            Err(st) => return NvStatus(st),
        };
        let total_fwd = plan.forwarded_len as usize;
        let mut start = 0usize;
        while start < total_fwd {
            let end = (start + r620::GPU_INFO_V2_MAX_580).min(total_fwd);
            let st = call(
                target_len,
                params,
                &mut |req, v580| {
                    r620::gpu_info_v2_encode_batch(&plan, start, end, req, v580);
                    Ok(())
                },
                &mut |v580, resp| {
                    r620::gpu_info_v2_decode_batch(&plan, start, end, v580, resp);
                    Ok(())
                },
            );
            if st != NvStatus::OK {
                return st;
            }
            start = end;
        }
        r620::gpu_info_v2_fill_r620_only(&plan, params);
        return NvStatus::OK;
    }

    call(
        target_len,
        params,
        &mut |req, v580| r620::encode_single_req(cmd, req, v580),
        &mut |v580, resp| r620::decode_single_reply(cmd, v580, resp),
    )
}

/// Publishes a channel once nothing can schedule it with a USERD its runlist entry no longer names: its hold is
/// confirmed, the runlist is patched with the followed USERD, and a channel disabled for it is enabled again.
fn publish_followed_channel(gpu: &mut Ga10xGpu, ch: VfChannel) -> Result<(), i32> {
    if matches!(ch.userd_hold, UserdHold::Unconfirmed { .. }) || !patch_vf_channel_hw_gfid(gpu, ch) {
        return Err(EIO);
    }
    let regs = gpu.mem.regs;
    gpu.vf.enable_followed_channel(&regs, ch.gfid, ch.client, ch.handle)
}

/// The VF channel or TSG a control acts on, whether its target or the channel its parameters name: one that is still
/// retiring, not confirmed live, or under a TSG whose free is pending refuses the control before GSP-RM sees it.
fn live_vf_channel(gpu: &Ga10xGpu, gfid: Gfid, client: u32, handle: u32) -> Result<Option<VfChannel>, NvStatus> {
    let channel = gpu.vf.channels.of(gfid).iter().find(|ch| ch.client == client && ch.handle == handle).copied();
    if channel.is_some_and(|ch| ch.phase != VfChannelPhase::Allocated || ch.check_live(&gpu.objs).is_err())
        || gpu.objs.vf_tsg_free_pending(client, handle)
    {
        return Err(status::INVALID_STATE);
    }
    Ok(channel)
}

fn hold_unconfirmed_page_directory(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    client: u32,
    device: u32,
    vaspace: u32,
    all_channels: bool,
    ch_id: u32,
) {
    let prev = gpu.vf.slots[gfid].page_directory_hold.take();
    if let Some(mark) = prev.and_then(|hold| hold.late_reply) {
        gpu.release_late_reply(mark);
    }
    let free_pending = prev.is_some_and(|hold| {
        hold.free_pending
            && hold.client == client
            && hold.device == device
            && hold.vaspace == vaspace
    });
    let late_reply = gpu.watch_last_rpc();
    gpu.vf.slots[gfid].pdb_flush_pending = true;
    gpu.vf.slots[gfid].page_directory_hold = Some(VfPageDirectoryHold {
        client,
        device,
        vaspace,
        all_channels,
        ch_id,
        late_reply,
        free_pending,
    });
}

fn settle_page_directory_late_reply(gpu: &mut Ga10xGpu, gfid: Gfid) -> Result<(), i32> {
    let Some(hold) = gpu.vf.slots[gfid].page_directory_hold else {
        return Ok(());
    };
    if let Some(mark) = hold.late_reply {
        if gpu.awaits_late_reply(mark) {
            return Err(EBUSY);
        }
        gpu.release_late_reply(mark);
        if let Some(hold) = gpu.vf.slots[gfid].page_directory_hold.as_mut() {
            hold.late_reply = None;
        }
    }
    Ok(())
}

/// A FIFO_UPDATE_CHANNEL_INFO whose outcome is unknown may have moved the USERD: the named channel is held, its
/// publication pending, until completing that publication re-reads the RAMFC USERD. The guest gets the RPC's status,
/// as stock `subdeviceCtrlCmdFifoUpdateChannelInfo_IMPL` returns it without touching the USERD, and stock drops the
/// late reply. A request the guest sends again is a new control, sent once the publication is settled.
fn hold_unconfirmed_userd_update(gpu: &mut Ga10xGpu, gfid: Gfid, client: u32, handle: u32) {
    let update = gpu.watch_last_rpc().map_or(UserdUpdate::Unconfirmed, UserdUpdate::AwaitingReply);
    if let Some(ch) = gpu.vf.channels.of_mut(gfid).iter_mut().find(|ch| ch.client == client && ch.handle == handle) {
        ch.userd_update = update;
    }
    let regs = gpu.mem.regs;
    gpu.vf.disable_unfollowed_channel(&regs, gfid, client, handle);
    gpu.vf.slots[gfid].set_control_publication(Some((client, handle)));
}

/// FIFO_UPDATE_CHANNEL_INFO moves the USERD of the channel its parameters name. Stock CPU-RM
/// rebuilds that channel's USERD descriptor once GSP-RM accepts the control
/// (`subdeviceCtrlCmdFifoUpdateChannelInfo_IMPL`); the VF record follows the RAMFC USERD GSP-RM
/// wrote, so the runlist is patched with it. A USERD successfully read as outside the VF or not
/// in video memory (or a channel with no instance backing) marks it lost: the control fails and
/// the channel's publication stays pending until the channel is freed. A transient MMIO read
/// failure (including an all-ones `u32::MAX` / `u64::MAX` readback) returns `Err(EIO)` so
/// publication stays pending and the RAMFC read is retried.
fn follow_vf_userd_with(
    gpu: &mut Ga10xGpu,
    slot: VfVmmuSlot,
    gfid: Gfid,
    client: u32,
    handle: u32,
    read_ramfc: impl FnOnce(&crate::ga10x_mem::Ga10xMem, u64) -> Result<u64, i32>,
) -> Result<Option<VfChannel>, i32> {
    let Some(ch) = gpu.vf.channels.of(gfid).iter().find(|ch| ch.client == client && ch.handle == handle) else {
        return Ok(None);
    };
    let userd = match ch.instance.address(RAMFC_USERD, 8) {
        Some(addr) => {
            let ramfc = read_ramfc(&gpu.mem, addr)?;
            if ramfc as u32 == u32::MAX || (ramfc >> 32) as u32 == u32::MAX {
                return Err(EIO);
            }
            ramfc_userd(slot, ramfc)
        }
        None => None,
    };
    let regs = gpu.mem.regs;
    Ok(gpu.vf.follow_userd(&regs, gfid, client, handle, userd))
}

fn follow_vf_userd_update(
    gpu: &mut Ga10xGpu,
    slot: VfVmmuSlot,
    gfid: Gfid,
    client: u32,
    handle: u32,
) -> Result<Option<VfChannel>, i32> {
    follow_vf_userd_with(gpu, slot, gfid, client, handle, |mem, addr| mem.rd64_checked(addr))
}

/// `NV_CHRAM_CHANNEL`: `ENABLE` (bit 1), and the `UPDATE` values that clear or set it (published ga100
/// `dev_runlist.h`).
const CHRAM_ENABLE: u32 = 1 << 1;
const CHRAM_UPDATE_ENABLE_CHANNEL: u32 = 0x2;
const CHRAM_UPDATE_DISABLE_CHANNEL: u32 = 0x3;

/// The channel RAM of a runlist, where a channel is enabled for scheduling.
trait ChannelRam {
    fn read(&self, reg: u32) -> Result<u32, i32>;
    fn write(&self, reg: u32, value: u32) -> Result<(), i32>;
}

impl ChannelRam for Regs {
    fn read(&self, reg: u32) -> Result<u32, i32> {
        self.rd_checked(reg)
    }

    fn write(&self, reg: u32, value: u32) -> Result<(), i32> {
        self.wr_checked(reg, value)
    }
}

impl VfSession {
    fn channel_index(&self, gfid: Gfid, client: u32, handle: u32) -> Option<usize> {
        VfChannels::partition(gfid).find(|&i| self.channels[i].client == client && self.channels[i].handle == handle)
    }

    fn channel(&self, gfid: Gfid, client: u32, handle: u32) -> Option<VfChannel> {
        self.channel_index(gfid, client, handle).map(|i| self.channels[i])
    }

    /// Records the USERD GSP-RM accepted for a channel, or that it cannot be followed (`None`). Until the runlist entry
    /// names the USERD the record now holds, the channel is disabled, so the scheduler never runs it with the old one.
    fn follow_userd(
        &mut self,
        ram: &impl ChannelRam,
        gfid: Gfid,
        client: u32,
        handle: u32,
        userd: Option<VfChannelBacking>,
    ) -> Option<VfChannel> {
        let i = self.channel_index(gfid, client, handle)?;
        let ch = &mut self.channels[i];
        let moved = userd.is_none_or(|userd| userd != ch.userd);
        match userd {
            Some(userd) => ch.userd = userd,
            None => ch.userd_lost = true,
        }
        ch.userd_update = UserdUpdate::Followed;
        if moved {
            self.disable_unfollowed_channel(ram, gfid, client, handle);
        }
        Some(self.channels[i])
    }

    /// A RAMFC USERD that cannot be read leaves the accepted move unconfirmed: the channel stays disabled until the
    /// record follows its USERD again.
    fn unconfirm_userd(&mut self, ram: &impl ChannelRam, gfid: Gfid, client: u32, handle: u32) -> Option<VfChannel> {
        let i = self.channel_index(gfid, client, handle)?;
        self.channels[i].userd_update = UserdUpdate::Unconfirmed;
        self.disable_unfollowed_channel(ram, gfid, client, handle);
        Some(self.channels[i])
    }

    /// A channel whose runlist entry does not name the USERD the record follows must not be scheduled with the USERD
    /// the entry still names: an enabled one is disabled in its runlist's channel RAM, and the disable is read back.
    /// A channel RAM that cannot confirm it leaves the hold unconfirmed, which keeps the runlist unpatched and the
    /// publication pending, and the next publication attempt holds the channel again.
    fn disable_unfollowed_channel(&mut self, ram: &impl ChannelRam, gfid: Gfid, client: u32, handle: u32) {
        let Some(i) = self.channel_index(gfid, client, handle) else { return };
        let ch = self.channels[i];
        let chram = self.runlists[ch.runlist as usize].chram;
        if ch.userd_hold == UserdHold::Disabled || chram == 0 {
            return;
        }
        let mut written = ch.userd_hold == UserdHold::Unconfirmed { written: true };
        let hold = hold_channel(ram, chram + ch.chid * 4, &mut written);
        self.channels[i].userd_hold = hold.unwrap_or(UserdHold::Unconfirmed { written });
    }

    /// A channel disabled while its USERD was not followed is enabled again, once the runlist names the USERD the
    /// record follows, and the enable is read back. An enable that fails or does not take keeps it disabled and is
    /// returned, so the publication stays pending.
    fn enable_followed_channel(&mut self, ram: &impl ChannelRam, gfid: Gfid, client: u32, handle: u32) -> Result<(), i32> {
        let Some(i) = self.channel_index(gfid, client, handle) else { return Ok(()) };
        let ch = self.channels[i];
        if ch.userd_hold != UserdHold::Disabled {
            return Ok(());
        }
        let reg = self.runlists[ch.runlist as usize].chram + ch.chid * 4;
        ram.write(reg, CHRAM_UPDATE_ENABLE_CHANNEL)?;
        let state = ram.read(reg)?;
        if state == u32::MAX || state & CHRAM_ENABLE == 0 {
            return Err(EIO);
        }
        self.channels[i].userd_hold = UserdHold::Open;
        Ok(())
    }
}

/// Disables an enabled channel and reads the disable back. `written` records a disable issued, landed or not.
fn hold_channel(ram: &impl ChannelRam, reg: u32, written: &mut bool) -> Result<UserdHold, i32> {
    let state = ram.read(reg)?;
    if state == u32::MAX {
        return Err(EIO);
    }
    if state & CHRAM_ENABLE != 0 {
        *written = true;
        ram.write(reg, CHRAM_UPDATE_DISABLE_CHANNEL)?;
        let after = ram.read(reg)?;
        if after == u32::MAX || after & CHRAM_ENABLE != 0 {
            return Err(EIO);
        }
    }
    Ok(if *written { UserdHold::Disabled } else { UserdHold::Open })
}

/// The VF USERD block a RAMFC USERD names: video memory (target 0), its address in bits 39:9.
fn ramfc_userd(slot: VfVmmuSlot, ramfc: u64) -> Option<VfChannelBacking> {
    let spa = ramfc & 0xff_ffff_fe00;
    let gpa = spa.checked_sub(slot.base).filter(|_| ramfc & 3 == 0)?;
    slot.channel_backing(gpa, VF_CHANNEL_USERD_BYTES, VF_CHANNEL_USERD_BYTES)
}

fn translate_context_control(slot: VfVmmuSlot, cmd: u32, p: &mut VfParams) -> Result<(), NvStatus> {
    match cmd {
        CTRL_CMD_GPU_INITIALIZE_CTX => {
            let (bytes, attr) = (p.u64(0x30)?, p.u32(0x20)?);
            translate_fbmem(slot, p, 0x18, bytes, attr & 3 == 0)
        }
        CTRL_CMD_GPU_PROMOTE_CTX => {
            let count = p.u32(0x28)? as usize;
            if count > 16 {
                return Err(status::INVALID_PARAM_STRUCT);
            }
            for off in (0..count).map(|i| 0x30 + i * 32) {
                let (bytes, attr) = (p.u64(off + 16)?, p.u32(off + 24)?);
                translate_fbmem(slot, p, off, bytes, attr & 3 == 0)?;
            }
            Ok(())
        }
        _ => Err(status::INVALID_PARAM_STRUCT),
    }
}

fn translate_fbmem(
    slot: VfVmmuSlot,
    p: &mut VfParams,
    off: usize,
    bytes: u64,
    framebuffer: bool,
) -> Result<(), NvStatus> {
    if bytes == 0 || !framebuffer {
        return Ok(());
    }
    let spa = slot
        .spa(p.u64(off)?, bytes)
        .ok_or(status::INVALID_ADDRESS)?;
    p.put_u64(off, spa)
}

/// A stock guest's FIFO state load fails unless its zombie subcontext PDB is accepted; the guest builds its own
/// instance blocks, so a PDB in the VF's framebuffer only has to lie inside it.
fn check_vf_zombie_subctx_pdb(slot: VfVmmuSlot, p: &VfParams) -> Result<(), NvStatus> {
    const ADDR_FBMEM: u32 = 2;
    let (base, bytes, aperture) = (p.u64(0)?, p.u64(8)?, p.u32(0x10)?);
    if bytes == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    if aperture == ADDR_FBMEM {
        slot.spa(base, bytes).ok_or(status::INVALID_ADDRESS)?;
    }
    Ok(())
}

fn translate_reserved_pdes(
    slot: VfVmmuSlot,
    block: &mut [u8],
    levels: &mut ReservedPdeLevels,
) -> Result<(), NvStatus> {
    let level_count = rd32(block, 0x20) as usize;
    if level_count > levels.len() {
        return Err(status::INVALID_PARAM_STRUCT);
    }
    for (i, level) in levels.iter_mut().take(level_count).enumerate() {
        let off = 0x28 + i * 24;
        let (bytes, aperture) = (rd64(block, off + 8), rd32(block, off + 16));
        translate_fbmem(slot, &mut VfParams(block), off, bytes, aperture == 1)?;
        if bytes != 0 && aperture == 1 {
            let addr = rd64(block, off);
            let shift = block[off + 20];
            let stride = if shift == 21 { 16 } else { 8 };
            if matches!(shift, 47 | 38 | 29 | 21) && (!addr.is_multiple_of(stride) || !bytes.is_multiple_of(stride)) {
                return Err(status::INVALID_ADDRESS);
            }
            *level = (addr, bytes, shift);
        }
    }
    Ok(())
}

#[inline(never)]
/// A retry of a recorded unconfirmed copy reports that copy's state: NV_ERR_BUSY_RETRY until the copy is settled or
/// retired, whatever the retry itself meets, in preparation, before dispatch or in transport.
fn forward_vf_copy_server_reserved_pdes(
    gpu: &mut Ga10xGpu,
    i: usize,
    slot: VfVmmuSlot,
    object: u32,
    params: &mut VfParams,
) -> NvStatus {
    let (client, gfid) = (gpu.vf.clients[i].handle, gpu.vf.clients[i].gfid);
    let retry = params.field(0, COPY_PDES_BYTES).is_ok()
        && gpu.vf.pending_pde_copies[gfid].retried_by(client, object, &params.bytes()[..COPY_PDES_BYTES]);
    let st = copy_server_reserved_pdes(gpu, i, slot, object, params);
    if retry && st != NvStatus::OK && gpu.vf.pending_pde_copies[gfid].active() {
        status::BUSY_RETRY
    } else {
        st
    }
}

fn copy_server_reserved_pdes(
    gpu: &mut Ga10xGpu,
    i: usize,
    slot: VfVmmuSlot,
    object: u32,
    params: &mut VfParams,
) -> NvStatus {
    if params.field(0, COPY_PDES_BYTES).is_err() {
        return status::INVALID_PARAM_STRUCT;
    }
    let params = params.bytes();
    let client = gpu.vf.clients[i].handle;
    let device = gpu.vf.clients[i].device;
    let Ok(mut backing) = ga10x_mem::params(COPY_PDES_BYTES) else {
        return status::NO_MEMORY;
    };
    let block = backing.get();
    copy(block, &params[..COPY_PDES_BYTES]);
    let virt_lo = rd64(block, 0x10);
    let mut levels = [(0, 0, 0); COPY_PDE_LEVELS];
    if let Err(st) = translate_reserved_pdes(slot, block, &mut levels) {
        return st;
    }
    let pde3 = levels[0].0;
    let gfid = gpu.vf.clients[i].gfid;
    let (tracking, handle) = if object == 0 {
        if device == 0 {
            return status::OBJECT_NOT_FOUND;
        }
        (&gpu.vf.device_default_vas, device)
    } else {
        (&gpu.vf.va_spaces, object)
    };
    let recorded = tracking.iter().find(|s| s.client == client && s.handle == handle).map_or(0, |s| s.pde3);
    match vf_root_in_use(gpu, gfid, slot, [pde3, recorded]) {
        Ok(false) => {}
        Ok(true) => return status::STATE_IN_USE,
        Err(error) => return rm_status(Err(error)),
    }
    let tracking = if object == 0 { &gpu.vf.device_default_vas } else { &gpu.vf.va_spaces };
    let index = if levels.iter().any(|&(addr, _, _)| addr != 0) {
        let Some(i) = VfSession::tracking_index(tracking, client, handle) else {
            return status::NO_MEMORY;
        };
        Some(i)
    } else {
        None
    };
    let request = &params[..COPY_PDES_BYTES];
    let retry = match gpu.vf.pending_pde_copies[gfid].retry_entries(client, object, handle, request) {
        Ok(retry) => retry,
        Err(st) => return st,
    };
    let mut pre_entries = retry.unwrap_or([0; 3]);
    if retry.is_none() {
        for (entry, addr) in pre_entries.iter_mut().zip(reserved_pde_anchors(virt_lo, &levels)) {
            if let Some(addr) = addr {
                match read_vf_reserved_pde_entry(&gpu.mem, addr) {
                    Ok(value) => *entry = value,
                    Err(error) => return rm_status(Err(error)),
                }
            }
        }
    }
    let pending = &gpu.vf.pending_pde_copies[gfid];
    let reply = if pending.confirmed {
        copy(&mut block[..0x28], &pending.response);
        Ok(pending.confirmed_status)
    } else {
        let target = if object == 0 {
            let handle = match alloc_vf_temporary_vas(gpu, i) {
                Ok(handle) => handle,
                Err(st) => return st,
            };
            handle
        } else {
            object
        };
        gpu.rm_control_staged(client, target, CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, block)
    };
    let st = rm_status(reply.map_err(|(err, _)| err));
    let unconfirmed = ga10x::is_ga10x_ambiguous_staged(reply);
    let reconcile = PendingPdeCopy::should_reconcile(retry.is_some(), reply);
    if (unconfirmed || reconcile) && retry.is_none() {
        gpu.vf.pending_pde_copies[gfid].record(client, object, handle, request, pre_entries);
    }
    let rewrite = if reconcile && !gpu.vf.pending_pde_copies[gfid].published {
        if gpu.vf.pending_pde_copies[gfid].active() {
            gpu.vf.pending_pde_copies[gfid].confirm(st.0, block);
        }
        reconcile_vf_reserved_pdes(gpu, gfid, slot, virt_lo, &levels, pre_entries).map(|_| {
            gpu.vf.pending_pde_copies[gfid].published = true;
        })
    } else {
        Ok(())
    };
    let temporary = gpu.vf.clients[i].temporary_vas;
    let free = if object == 0 && temporary.tracked() {
        free_vf_object(gpu, i, temporary.parent, temporary.handle)
    } else {
        NvStatus::OK
    };
    if reconcile && let Some(index) = index {
        let rev = gpu.vf.next_vas_backing_rev();
        let (space, pending_write) = if object == 0 {
            (
                &mut gpu.vf.device_default_vas[index],
                &mut gpu.vf.pending_default_vas_pde_writes[index],
            )
        } else {
            (
                &mut gpu.vf.va_spaces[index],
                &mut gpu.vf.pending_vas_pde_writes[index],
            )
        };
        *pending_write = PendingPdbWrite::NONE;
        space.client = client;
        space.handle = handle;
        space.pde3 = pde3;
        space.gfid = gfid;
        space.backing_rev = rev;
        space.reserved_va_lo = virt_lo;
        store_reserved_pde_levels(&mut space.reserved_levels, &levels);
        // Any surviving alias sharing `(gfid, pde3)` now observes the replaced backing revision;
        // update its levels/revision and drop any scan replay recorded against the older backing.
        for (other, other_pw) in gpu
            .vf
            .va_spaces
            .iter_mut()
            .zip(gpu.vf.pending_vas_pde_writes.iter_mut())
            .chain(
                gpu.vf
                    .device_default_vas
                    .iter_mut()
                    .zip(gpu.vf.pending_default_vas_pde_writes.iter_mut()),
            )
        {
            if other.client != 0
                && other.gfid == gfid
                && other.pde3 == pde3
                && other.backing_rev != rev
            {
                other.backing_rev = rev;
                other.reserved_va_lo = virt_lo;
                store_reserved_pde_levels(&mut other.reserved_levels, &levels);
                *other_pw = PendingPdbWrite::NONE;
            }
        }
    }
    if rewrite.is_err() {
        return status::BUSY_RETRY;
    }
    if unconfirmed && gpu.vf.pending_pde_copies[gfid].active() {
        trace(gpu, 88, CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, st.0);
        return status::BUSY_RETRY;
    }
    if free != NvStatus::OK && st != NvStatus::OK {
        return free;
    }
    if reconcile {
        gpu.vf.pending_pde_copies[gfid].clear();
        gpu.vf.pending_pde_writes[gfid] = PendingPdbWrite::NONE;
    }
    if st == NvStatus::OK {
        copy(&mut params[..0x28], &block[..0x28]);
        st
    } else {
        trace(gpu, 88, CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES, st.0);
        st
    }
}

#[inline(never)]
fn alloc_vf_temporary_vas(gpu: &mut Ga10xGpu, index: usize) -> Result<u32, NvStatus> {
    let owner = gpu.vf.clients[index];
    let vas = owner.temporary_vas;
    if vas.tracked() {
        let st = free_vf_object(gpu, index, vas.parent, vas.handle);
        if st != NvStatus::OK {
            return Err(st);
        }
    }
    let mut p = [0u8; 56];
    wr32(&mut p, 0, 3);
    let reply = gpu.rm_alloc_staged(owner.handle, owner.device, VF_TEMPORARY_VAS_HANDLE, 0x90f1, &mut p);
    gpu.vf.clients[index].record_temporary_vas_alloc(owner.device, reply)
}

#[inline(never)]
pub(crate) fn vf_alloc_memory_gsp(
    gpu_id: u32,
    gfid: Gfid,
    guest: u32,
    device: u32,
    memory: u32,
    class: u32,
    flags: u32,
    pte_adjust: u32,
    format: u32,
    length: u64,
    page_count: u32,
    page_granularity: u32,
    numa_node: i32,
    idr: u32,
    pte_bytes: &[u8],
) -> Option<NvStatus> {
    let _lock = NodeLockGuard::acquire();
    let gpu = pf(gpu_id)?;
    let Some(slot) = gpu.vf.slot(gfid) else {
        return Some(status::INVALID_STATE);
    };
    if gpu.vf.pending_pde_copies[gfid].active() {
        return Some(status::INVALID_STATE);
    }
    let client = match gpu.vf.firmware_client(gfid, guest) {
        Ok(client) => client,
        Err(st) => return Some(st),
    };
    let device = if device == guest { client } else { device };
    if let Err(st) = gpu.vf.active_client(gfid, client).and_then(|_| check_new_object_name(memory, guest, client)) {
        return Some(st);
    }
    if let Err(st) = check_vf_object_allocation(gpu, gfid, client, device, memory, false) {
        return Some(st);
    }
    let gmc = gpu.gmc();
    let hdr = if gmc { 0x40 } else { 0x38 };
    let ptes = pte_bytes.len() / 8;
    let fbmem = matches!(class, 0x0040 | 0x00c2 | 0x00c3);
    if idr != 0 {
        return Some(NvStatus::NOT_SUPPORTED);
    }
    if ptes != 0 && !fbmem {
        return Some(NvStatus::NOT_SUPPORTED);
    }
    if ptes > u16::MAX as usize || !pte_bytes.len().is_multiple_of(8) || page_count as usize != ptes {
        return Some(NvStatus::INVALID_ARGUMENT);
    }
    let total = hdr + pte_bytes.len();
    let p = match gpu.scratch(total) {
        Ok(p) => p,
        Err(e) => return Some(rm_status(Err(e))),
    };
    for (i, value) in [client, device, memory, class, flags, pte_adjust, format]
        .into_iter()
        .enumerate()
    {
        wr32(p, i * 4, value);
    }
    wr64(p, 0x20, length);
    wr32(p, 0x28, page_count);
    let desc = if gmc {
        wr32(p, 0x2c, page_granularity);
        wr32(p, 0x30, numa_node as u32);
        0x38
    } else {
        0x30
    };
    wr32(p, desc, (ptes as u32) << 16);
    for i in 0..ptes {
        let pfn = rd64(pte_bytes, i * 8);
        let Some(spa) = pfn
            .checked_mul(0x1000)
            .and_then(|gpa| slot.spa(gpa, 0x1000))
        else {
            return Some(status::INVALID_ADDRESS);
        };
        wr64(p, hdr + i * 8, spa >> 12);
    }
    Some(rm_status(
        gpu.rpc_scratch(func::ALLOC_MEMORY, total).map(|(st, _)| st),
    ))
}

#[inline(never)]
pub(crate) fn vf_idle_channels_gsp(gpu_id: u32, gfid: Gfid, payload: &[u8]) -> Option<NvStatus> {
    let _lock = NodeLockGuard::acquire();
    let gpu = pf(gpu_id)?;
    if gpu.vf.slot(gfid).is_none() {
        return Some(status::INVALID_STATE);
    }
    if payload.len() < 12 {
        return Some(NvStatus::INVALID_ARGUMENT);
    }
    let count = rd32(payload, 8) as usize;
    if count > (payload.len() - 12) / 12 {
        return Some(NvStatus::INVALID_ARGUMENT);
    }
    let total = 12 + count * 12;
    let (p, vf) = match gpu.scratch_with_vf(total) {
        Ok(request) => request,
        Err(e) => return Some(rm_status(Err(e))),
    };
    copy(p, &payload[..total]);
    for off in (0..count).map(|i| 12 + i * 12) {
        let client = match vf.firmware_client(gfid, rd32(p, off)) {
            Ok(client) => client,
            Err(st) => return Some(st),
        };
        if let Err(st) = vf.active_client(gfid, client) {
            return Some(st);
        }
        wr32(p, off, client);
    }
    Some(rm_status(
        gpu.rpc_scratch(func::IDLE_CHANNELS, total)
            .map(|(st, _)| st),
    ))
}

#[inline(never)]
pub(crate) fn vf_invalidate_tlb_gsp(
    gpu_id: u32,
    gfid: Gfid,
    pdb_gpa: u64,
    reg_val: u32,
) -> Option<NvStatus> {
    let _lock = NodeLockGuard::acquire();
    let gpu = pf(gpu_id)?;
    let Some(slot) = gpu.vf.slot(gfid) else {
        return Some(status::INVALID_STATE);
    };
    if gpu.vf.pending_pde_copies[gfid].active() {
        return Some(status::INVALID_STATE);
    }
    let pdb = match slot.invalidate_pdb(pdb_gpa, reg_val) {
        Ok(pdb) => {
            if slot.page_directory_hold.is_some() {
                0
            } else {
                pdb
            }
        }
        Err(st) => return Some(st),
    };
    let st = vf_tlb_invalidate(&gpu.mem, gfid, pdb);
    trace(gpu, 67, pdb_gpa as u32, reg_val);
    Some(rm_status(st.map(|()| 0)))
}

fn invalidate_tlb(mem: &Ga10xMem, pdb: u64) -> Result<(), i32> {
    const MMU_INVALIDATE: u32 = 0x0010_0cbc;
    let wait = || {
        if crate::ga10x_gsp::poll_busy(100_000, || mem.regs.rd(MMU_INVALIDATE) & (1 << 31) == 0) {
            Ok(())
        } else {
            Err(ETIMEDOUT)
        }
    };
    wait()?;
    if pdb == 0 {
        mem.regs.wr_checked(MMU_INVALIDATE, 0x8000_00c3)?;
    } else {
        mem.regs.wr_checked(0x0010_0cb8, (((pdb >> 12) as u32) & 0x0fff_ffff) << 4)?;
        mem.regs.wr_checked(0x0010_0cec, ((pdb >> 40) & 0xf_ffff) as u32)?;
        mem.regs.wr_checked(MMU_INVALIDATE, 0x8000_00c1)?;
    }
    wait()?;
    mem.tlb_invalidate(pdb)
}

/// A selector write that fails would scope this invalidate to the PF, or leave a later PF
/// invalidate scoped to this GFID, so both are checked and the flush stays pending on failure.
fn vf_tlb_invalidate(mem: &Ga10xMem, gfid: Gfid, pdb: u64) -> Result<(), i32> {
    mem.regs.wr_checked(VF_INVALIDATE_GFID, gfid.get() << 26)?;
    let result = invalidate_tlb(mem, pdb);
    mem.regs.wr_checked(VF_INVALIDATE_GFID, 0).and(result)
}

#[inline(never)]
pub(crate) fn vf_alloc_channel_dma_gsp(
    gpu_id: u32,
    gfid: Gfid,
    client: u32,
    device: u32,
    channel: u32,
    class: u32,
    guest_chid: u32,
    guest: &[u8],
) -> Option<(NvStatus, u32)> {
    let _lock = NodeLockGuard::acquire();
    let gpu = pf(gpu_id)?;
    let result = gpu.vf.firmware_client(gfid, client).and_then(|firmware| {
        check_new_object_name(channel, client, firmware)?;
        alloc_vf_channel(gpu, gfid, firmware, device, channel, class, guest_chid, guest)
    });
    Some(match result {
        Ok(chid) => (NvStatus::OK, chid),
        Err(st) => (st, 0),
    })
}

#[inline(never)]
fn alloc_vf_channel(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    client: u32,
    device: u32,
    channel: u32,
    class: u32,
    guest_chid: u32,
    guest: &[u8],
) -> Result<u32, NvStatus> {
    if !is_gpfifo_class(class) {
        return Err(status::INVALID_CLASS);
    }
    if guest.len() < 0xd8 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let slot = gpu.vf.slot(gfid).ok_or(status::INVALID_STATE)?;
    complete_vf_pending_page_updates(gpu, gfid)?;
    let client_index = gpu.vf.active_client(gfid, client)?;
    if let Some(ch) = gpu.vf.channels.of(gfid).iter().find(|ch| ch.client == client && ch.handle == channel).copied()
        && (ch.phase != VfChannelPhase::Retiring
            || free_vf_object(gpu, client_index, ch.parent, ch.handle) != NvStatus::OK)
    {
        return Err(status::INVALID_STATE);
    }
    let group = rd32(guest, 0x98);
    let group_or_device = if group != 0 { group } else { device };
    check_vf_object_allocation(gpu, gfid, client, group_or_device, channel, false)?;
    let tsg = gpu
        .objs
        .vf_tsg(client, group_or_device);
    let parent = if tsg.is_some() && group != 0 {
        group
    } else {
        device
    };
    let engine = match rd32(guest, 0x30) {
        0 => tsg.map_or(1, |t| t.0),
        x => x,
    };
    let engine_index = engine as usize;
    if !gpu
        .runlist_valid
        .get(engine_index)
        .copied()
        .unwrap_or(false)
    {
        return Err(status::INVALID_STATE);
    }
    let runlist = u32::from(gpu.runlist[engine_index]);
    let config = gpu
        .vf
        .runlists
        .get(runlist as usize)
        .filter(|r| r.pri != 0)
        .ok_or(status::INVALID_STATE)?
        .config;
    ready_vf_runlist(gpu, gfid, runlist)?;
    let channel_slot = gpu.vf.free_channel_slot(gfid)?;
    let start = gfid_chid_start(gfid);
    let end = (start + VF_CHIDS).min(runlist_capacity(config));
    if guest_chid != u32::MAX {
        if guest_chid > VF_DOORBELL_CHID_MASK {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if gpu.vf.channel_for_doorbell(gfid, runlist, guest_chid).is_some() {
            return Err(status::INSERT_DUPLICATE_NAME);
        }
    }
    let chid = (start..end)
        .find(|chid| {
            (guest_chid != u32::MAX || gpu.vf.channel_for_doorbell(gfid, runlist, *chid - start).is_none())
                && !gpu.vf.channels.of(gfid).iter().any(|ch| {
                    ch.client != 0
                        && (ch.chid == *chid || (ch.chid / 8 == *chid / 8 && ch.client != client))
                })
        })
        .ok_or(status::NO_FREE_FIFOS)?;
    let guest_chid = if guest_chid == u32::MAX {
        chid - start
    } else {
        guest_chid
    };
    let mut ch = VfChannel {
        client,
        handle: channel,
        parent,
        gfid,
        chid,
        guest_chid,
        runlist,
        instance: VfChannelBacking::EMPTY,
        userd: VfChannelBacking::EMPTY,
        userd_lost: false,
        userd_update: UserdUpdate::Followed,
        userd_hold: UserdHold::Open,
        owned_method: 0,
        owned_method_bytes: 0,
        pdb_scan_on_submit: true,
        phase: VfChannelPhase::Allocated,
        lifetime: RmObjectLifetime::Live,
    };
    let layout = ga10x_objects::channel_layout(gpu);
    let mut backing = ga10x_mem::params(layout.bytes).map_err(|e| rm_status(Err(e)))?;
    let p = backing.get();
    let desc = [
        (0x38, layout.instance_mem),
        (0x68, layout.userd_mem),
        (0x50, layout.ramfc_mem),
        (0x80, layout.mthdbuf_mem),
        (0xa8, layout.error_notifier_mem),
        (0xc0, layout.error_notifier_mem + 24),
    ];
    let mut notifier = [1u32; 2];
    for (i, (src, dst)) in desc.into_iter().enumerate() {
        let (gpa, bytes, aperture, cache) = (
            rd64(guest, src),
            rd64(guest, src + 8),
            rd32(guest, src + 16),
            rd32(guest, src + 20),
        );
        match channel_desc_placement(i, bytes, aperture)? {
            ChannelDescPlacement::Skip => continue,
            ChannelDescPlacement::Virtual => {
                write_channel_memdesc(p, dst, gpa, bytes, aperture, cache);
                continue;
            }
            ChannelDescPlacement::Framebuffer => {}
        }
        let spa = match i {
            0 | 1 => {
                let (backing, block_bytes) = if i == 0 {
                    (&mut ch.instance, VF_CHANNEL_INSTANCE_BYTES)
                } else {
                    (&mut ch.userd, VF_CHANNEL_USERD_BYTES)
                };
                *backing = slot.channel_backing(gpa, bytes, block_bytes).ok_or(status::INVALID_ADDRESS)?;
                backing.spa
            }
            _ => slot.spa(gpa, bytes).ok_or(status::INVALID_ADDRESS)?,
        };
        if i >= 4 {
            notifier[i - 4] = 3;
        }
        write_channel_memdesc(p, dst, spa, bytes, aperture, cache);
    }
    if rd64(guest, 0x40) == 0 {
        return Err(status::INVALID_ADDRESS);
    }
    let flags = rd32(guest, 0x14);
    let rq = ((flags >> 4) & 1) as usize;
    if rd64(guest, 0x88) == 0 {
        let (method, bytes) = if let Some((_, methods, bytes)) = tsg {
            (methods[rq], bytes)
        } else {
            let mut reply = [0; 4];
            gpu.internal_control(0x2080_2a08, &mut reply)
                .map_err(|e| rm_status(Err(e)))?;
            let bytes = rd32(&reply, 0);
            if bytes == 0 || bytes > 0x4_0000 {
                return Err(status::INVALID_STATE);
            }
            let method = gpu
                .sys
                .alloc(u64::from(bytes))
                .map_err(|e| rm_status(Err(e)))?;
            (ch.owned_method, ch.owned_method_bytes) = (method, u64::from(bytes));
            (method, bytes)
        };
        write_channel_memdesc(p, layout.mthdbuf_mem, method, u64::from(bytes), 1, 0);
    }
    if notifier[0] == 3 {
        wr32(p, 0, rd32(guest, 0));
    }
    if notifier[1] == 3 {
        wr32(p, layout.sub_device_id + 4, rd32(guest, 0x34));
    }
    wr64(p, 0x08, rd64(guest, 0x08));
    wr32(p, 0x10, rd32(guest, 0x10));
    wr32(
        p,
        0x14,
        (flags & !((0x3ff << 12) | (0xf << 8) | (1 << 5)))
            | (1 << 21)
            | ((chid / 8) << 12)
            | ((chid & 7) << 8),
    );
    wr32(p, 0x18, rd32(guest, 0x18));
    wr32(p, 0x1c, rd32(guest, 0x1c));
    wr32(p, layout.h_userd_memory, rd32(guest, 0x20));
    wr64(p, layout.userd_offset, rd64(guest, 0x28));
    wr32(p, layout.engine_type, engine);
    wr32(p, layout.sub_device_id, rd32(guest, 0x9c));
    wr32(
        p,
        layout.internal_flags,
        1 | (notifier[0] << 2) | (notifier[1] << 4),
    );
    wr32(p, layout.process_id, unsafe { nv_rs_os_tgid() }.max(1));
    let reply = gpu.rm_alloc_staged(client, parent, channel, class, p);
    gpu.vf.record_channel_alloc(channel_slot, ch, reply, &mut gpu.sys)?;
    if !patch_vf_channel_hw_gfid(gpu, ch) {
        gpu.vf.channels[channel_slot].phase = VfChannelPhase::Retiring;
        free_vf_object(gpu, client_index, parent, channel);
        return Err(status::INVALID_STATE);
    }
    trace(gpu, 87, NvStatus::OK.0, chid);
    Ok(guest_chid)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelDescPlacement {
    Skip,
    Framebuffer,
    Virtual,
}

/// Where a guest channel descriptor (instance, USERD, RAMFC, method buffer, error notifiers, in
/// `NV_CHANNEL_ALLOC_PARAMS` order) lives. A full SR-IOV guest names its method buffer by its BAR2
/// VA (`kernel_channel.c` `_kchannelSendChannelAllocRpc`), which passes to GSP-RM unchanged.
fn channel_desc_placement(index: usize, bytes: u64, aperture: u32) -> Result<ChannelDescPlacement, NvStatus> {
    const ADDR_FBMEM: u32 = 2;
    const ADDR_VIRTUAL: u32 = 4;
    const MTHDBUF: usize = 3;
    match (index, aperture) {
        _ if bytes == 0 => Ok(ChannelDescPlacement::Skip),
        (_, ADDR_FBMEM) => Ok(ChannelDescPlacement::Framebuffer),
        (MTHDBUF, ADDR_VIRTUAL) => Ok(ChannelDescPlacement::Virtual),
        (4.., _) => Ok(ChannelDescPlacement::Skip),
        _ => Err(NvStatus::NOT_SUPPORTED),
    }
}

fn write_channel_memdesc(
    p: &mut [u8],
    off: usize,
    spa: u64,
    bytes: u64,
    aperture: u32,
    cache: u32,
) {
    wr64(p, off, spa);
    wr64(p, off + 8, bytes);
    wr32(p, off + 16, aperture);
    wr32(p, off + 20, cache);
}

/// Rejects an unavailable-device all-ones readback on either 32-bit half of a 64-bit PDB entry
/// so an unreadable instance-block word can never be mistaken for an entry needing no rewrite.
fn check_pdb_entry(entry: Result<u64, i32>) -> Result<u64, i32> {
    match entry {
        Ok(v) if (v as u32) == u32::MAX || ((v >> 32) as u32) == u32::MAX => Err(EIO),
        other => other,
    }
}

#[cfg(test)]
fn patch_vf_pdb_entries(
    slot_base: u64,
    slot_bytes: u64,
    instance: VfChannelBacking,
    pdb_flush_pending: &mut bool,
    pending_write: &mut PendingPdbWrite,
    mut read_entry: impl FnMut(u64) -> Result<u64, i32>,
    mut write_entry: impl FnMut(u64, u64) -> Result<(), i32>,
) -> Result<(), i32> {
    if pending_write.active {
        *pdb_flush_pending = true;
        write_entry(pending_write.addr, pending_write.value)?;
        *pending_write = PendingPdbWrite::NONE;
    }
    for off in core::iter::once(0x200).chain((0..64).map(|sc| 0x2a0 + sc * 16)) {
        let Some(addr) = instance.address(off, 8) else {
            return Ok(());
        };
        let entry = check_pdb_entry(read_entry(addr))?;
        let spa = entry & 0xff_ffff_f000;
        if entry & 3 == 0 && spa >= slot_base && spa - slot_base < slot_bytes {
            let patched = (entry & !0xff_ffff_f000) | (spa - slot_base);
            *pdb_flush_pending = true;
            *pending_write = PendingPdbWrite { addr, value: patched, rev: 0, active: true };
            write_entry(addr, patched)?;
            *pending_write = PendingPdbWrite::NONE;
        }
    }
    Ok(())
}

/// Whether a VF channel that is not confirmed freed runs on one of the page-directory roots
/// `roots` (framebuffer SPAs; zero names none). Its instance block holds the roots as VF GPAs.
fn vf_root_in_use(gpu: &Ga10xGpu, gfid: Gfid, slot: VfVmmuSlot, roots: [u64; 2]) -> Result<bool, i32> {
    for ch in gpu.vf.channels.of(gfid).iter().filter(|ch| ch.client != 0) {
        let read = |off| gpu.mem.rd64_checked(ch.instance.address(off, 8).ok_or(EIO)?);
        if instance_uses_root(read, slot, roots)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The main page directory (`NV_RAMIN_PAGE_DIR_BASE`, +0x200) and every subcontext one whose
/// `NV_RAMIN_SC_PDB_VALID` bit (+0x298) is set (`NV_RAMIN_SC_PAGE_DIR_BASE`, +0x2a0 + 16 * sc),
/// as laid out in the published `dev_ram.h`, each a video-memory (target 0) VF GPA.
fn instance_uses_root(
    mut read: impl FnMut(u64) -> Result<u64, i32>,
    slot: VfVmmuSlot,
    roots: [u64; 2],
) -> Result<bool, i32> {
    let valid = read(0x298)?;
    let subcontexts = (0..64).filter(|sc| valid >> sc & 1 != 0).map(|sc| 0x2a0 + sc * 16);
    for off in core::iter::once(0x200).chain(subcontexts) {
        let root = read(off)?;
        let spa = (root & 3 == 0).then(|| slot.spa(root & 0xff_ffff_f000, 1)).flatten();
        if spa.is_some_and(|spa| roots.contains(&spa)) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn patch_vf_channel_pdb_gpa(gpu: &mut Ga10xGpu, ch: VfChannel) -> Result<(), i32> {
    let slot = gpu.vf.slot(ch.gfid).ok_or(EIO)?;
    let ch_idx = match gpu.vf.channel_index(ch.gfid, ch.client, ch.handle) {
        Some(idx) => Some(idx),
        None if ch.client == 0 => None,
        None => return Err(ENODEV),
    };
    let mut scratch_pending = PendingPdbWrite::NONE;
    let pending_write = match ch_idx {
        Some(idx) => &mut gpu.vf.pending_pdb_writes[idx],
        None => &mut scratch_pending,
    };
    let pdb_flush_pending = &mut gpu.vf.slots[ch.gfid].pdb_flush_pending;
    if pending_write.active {
        *pdb_flush_pending = true;
        gpu.mem.wr64_confirmed(pending_write.addr, pending_write.value)?;
        *pending_write = PendingPdbWrite::NONE;
    }
    for off in [0x200, 0x210].into_iter().chain((0..64).map(|sc| 0x2a0 + sc * 16)) {
        let addr = ch.instance.address(off, 8).ok_or(EIO)?;
        let entry = check_pdb_entry(gpu.mem.rd64_checked(addr))?;
        if off == 0x210 && entry & 4 != 0 {
            continue;
        }
        let spa = entry & 0xff_ffff_f000;
        if entry & 3 == 0 && spa >= slot.base && spa - slot.base < slot.bytes {
            let patched = (entry & !0xff_ffff_f000) | (spa - slot.base);
            *pdb_flush_pending = true;
            *pending_write = PendingPdbWrite { addr, value: patched, rev: 0, active: true };
            gpu.mem.wr64_confirmed(addr, patched)?;
            *pending_write = PendingPdbWrite::NONE;
        }
    }
    let root_addr = ch.instance.address(0x200, 8).ok_or(EIO)?;
    let root = check_pdb_entry(gpu.mem.rd64_checked(root_addr))?;
    let vf = &mut gpu.vf;
    if root & 3 == 0
        && let Some(pde3) = slot.spa(root & 0xff_ffff_f000, 1)
        && let Some(vas_idx) = vf.find_vas_for_pde3_index(ch.gfid, pde3)
    {
        let split = vf.va_spaces.len();
        let (space, pending_write) = if vas_idx < split {
            (&vf.va_spaces[vas_idx], &mut vf.pending_vas_pde_writes[vas_idx])
        } else {
            let j = vas_idx - split;
            (
                &vf.device_default_vas[j],
                &mut vf.pending_default_vas_pde_writes[j],
            )
        };
        if convert_vf_reserved_pdes_to_gpa(
            &gpu.mem,
            &mut vf.slots[ch.gfid].pdb_flush_pending,
            pending_write,
            space.backing_rev,
            slot,
            space.reserved_va_lo,
            &space.reserved_levels,
            None,
        )? {
            let virt_tag = (space.reserved_va_lo >> 20) as u32;
            trace(gpu, 119, ch.gfid.get(), virt_tag);
        }
    }
    Ok(())
}

/// Holds again every channel on `runlist` whose hold its channel RAM has not confirmed, and returns whether all of
/// them are now confirmed: until they are, the runlist stays unpublished, whichever VF's channel publishes it and
/// whichever channel on it is being freed, since a submit could schedule such a channel by a USERD its record no
/// longer follows.
fn confirm_runlist_holds(vf: &mut VfSession, ram: &impl ChannelRam, runlist: u32) -> bool {
    let unconfirmed = |ch: &VfChannel| {
        let held = matches!(ch.userd_hold, UserdHold::Unconfirmed { .. });
        ch.client != 0 && ch.runlist == runlist && held
    };
    for i in 0..vf.channels.0.len() {
        let ch = vf.channels.0[i];
        if unconfirmed(&ch) {
            vf.disable_unfollowed_channel(ram, ch.gfid, ch.client, ch.handle);
        }
    }
    !vf.channels.0.iter().any(unconfirmed)
}

/// Reads the runlist submit registers (`BASE_LO`, `BASE_HI`, `SUBMIT`) using checked MMIO reads
/// and rejects an unavailable-device all-ones readback (`u32::MAX`) while keeping a valid empty
/// runlist (`base == 0`, `count == 0`) distinct from a read failure.
fn read_runlist_submit(ram: &impl ChannelRam, pri: u32) -> Result<(u32, u32, u32), i32> {
    let lo = ram.read(pri + 0x80).map_err(|_| EIO)?;
    let hi = ram.read(pri + 0x84).map_err(|_| EIO)?;
    let submit = ram.read(pri + 0x88).map_err(|_| EIO)?;
    if lo == u32::MAX || hi == u32::MAX || submit == u32::MAX {
        return Err(EIO);
    }
    Ok((lo, hi, submit))
}

/// Rejects an all-ones (`0xffffffff`) runlist entry word readback as an unreadable MMIO read so
/// an unreadable runlist entry can never pass the GFID/USERD patch scan unpatched.
fn check_runlist_word(word: Result<u32, i32>) -> Result<u32, i32> {
    match word {
        Ok(u32::MAX) => Err(EIO),
        other => other,
    }
}

fn read_runlist_pair(mem: &crate::ga10x_mem::Ga10xMem, addr: u64) -> Result<(u32, u32), i32> {
    let pair = mem.rd64_checked(addr)?;
    let lo = check_runlist_word(Ok(pair as u32))?;
    let hi = check_runlist_word(Ok((pair >> 32) as u32))?;
    Ok((lo, hi))
}

/// Patches and resubmits `runlist` for its VF channels. A channel whose hold stays unconfirmed refuses it.
#[inline(never)]
fn patch_vf_runlist_gfids(gpu: &mut Ga10xGpu, runlist: u32) -> Result<(), i32> {
    let regs = gpu.mem.regs;
    if !confirm_runlist_holds(&mut gpu.vf, &regs, runlist) {
        return Err(EIO);
    }
    let state = &mut gpu.vf.runlists[runlist as usize];
    let r = state.pri;
    let (lo, hi, submit) = read_runlist_submit(&regs, r)?;
    let base = (u64::from(hi & 0xff) << 32) | u64::from(lo & !0xfff);
    let count = u64::from(submit & 0xffff);
    if base == 0 {
        return if state.pending { Err(EIO) } else { Ok(()) };
    }
    // A CHID names its VF, so a runlist entry is looked up in that VF's channel and client partitions alone.
    let (channels, clients) = (&gpu.vf.channels, &gpu.vf.clients);
    let lookup = |chid| {
        let gfid = gfid_for_chid(chid)?;
        channels
            .of(gfid)
            .iter()
            .find(|ch| ch.client != 0 && ch.chid == chid && ch.runlist == runlist)
            .filter(|ch| {
                ch.check_live(&gpu.objs).is_ok()
                    && clients[VfSession::client_partition(gfid)].iter().any(|c| c.handle == ch.client && c.is_active())
            })
    };
    let mut changed = false;
    for i in 0..count {
        let addr = base + i * 16;
        let (e0, e1) = read_runlist_pair(&gpu.mem, addr)?;
        if e0 & 1 != 0 {
            let n = u64::from(e1 & 0xff).min(count - i - 1);
            let mut member = None;
            for j in 1..=n {
                let entry = addr + j * 16;
                let (m0, _) = read_runlist_pair(&gpu.mem, entry)?;
                if m0 & 1 == 0 {
                    let (m2, _) = read_runlist_pair(&gpu.mem, entry + 8)?;
                    member = lookup(m2 & 0xfff);
                    if member.is_some() {
                        break;
                    }
                }
            }
            if let Some(ch) = member {
                let header = encode_tsg_gfid(e0, ch.gfid.get() as u8);
                if header != e0 {
                    preempt_vf_runlist(regs, state, &mut changed)?;
                    gpu.mem.wr64_confirmed(addr, u64::from(e1) << 32 | u64::from(header))?;
                }
            }
            continue;
        }
        let (e2, e3) = read_runlist_pair(&gpu.mem, addr + 8)?;
        let Some(ch) = lookup(e2 & 0xfff) else {
            continue;
        };
        if ch.userd_lost || ch.userd_update != UserdUpdate::Followed {
            continue;
        }
        let Some((userd, inst)) = ch.runlist_addresses() else {
            continue;
        };
        let replacement = [
            (userd as u32 & !0xff) | (e0 & 0xff),
            (e1 & !0xff) | ((userd >> 32) as u32 & 0xff),
            (inst as u32 & !0xfff) | (e2 & 0xfff),
            (inst >> 32) as u32,
        ];
        if replacement != [e0, e1, e2, e3] {
            preempt_vf_runlist(regs, state, &mut changed)?;
            gpu.mem.wr64_confirmed(addr, u64::from(replacement[1]) << 32 | u64::from(replacement[0]))?;
            gpu.mem.wr64_confirmed(addr + 8, u64::from(replacement[3]) << 32 | u64::from(replacement[2]))?;
        }
    }
    state.complete_patch(|| {
        if !crate::ga10x_gsp::poll_busy(5_000, || regs.rd(r + 0x98) & (1 << 21) == 0) {
            return Err(ETIMEDOUT);
        }
        gpu.mem.fb_flush()?;
        invalidate_tlb(&gpu.mem, 0)?;
        let mut io = bar0(gpu.pci);
        io.write32(r + 0x80, lo).map_err(|_| EIO)?;
        io.write32(r + 0x84, hi).map_err(|_| EIO)?;
        io.write32(r + 0x88, submit).map_err(|_| EIO)?;
        crate::ga10x_gsp::poll_busy(2_000, || regs.rd(r + 0x8c) & 0x100_0000 == 0)
            .then_some(())
            .ok_or(ETIMEDOUT)
    })
}

/// Readies `runlist` for the firmware FREE of channels on it by publishing a patch that left it pending. While a
/// channel's hold on it is unconfirmed, whether or not that channel is being freed, the runlist stays unpublished and
/// the FREE goes ahead without it: freeing never waits for a peer's hold, a refused FREE leaves no held channel
/// scheduled by a USERD its record no longer follows, and each channel's backing goes only once its FREE is confirmed.
#[inline(never)]
fn complete_pending_vf_runlist(gpu: &mut Ga10xGpu, runlist: u32) -> Result<(), i32> {
    let regs = gpu.mem.regs;
    if gpu.vf.runlists[runlist as usize].pending && confirm_runlist_holds(&mut gpu.vf, &regs, runlist) {
        patch_vf_runlist_gfids(gpu, runlist)?;
    }
    Ok(())
}

/// Readies `runlist` for new work of `gfid`: the channels a failed allocation of `gfid` left retiring are freed, a
/// pending publication is completed, and every hold on the runlist is confirmed again. Unlike a FREE, new work never
/// goes ahead while any hold on it stays unconfirmed, pending publication or not, since the publication it needs
/// would schedule that hold's stale USERD.
#[inline(never)]
fn ready_vf_runlist(gpu: &mut Ga10xGpu, gfid: Gfid, runlist: u32) -> Result<(), NvStatus> {
    for index in VfChannels::partition(gfid) {
        let ch = gpu.vf.channels[index];
        if ch.client != 0 && ch.runlist == runlist && ch.phase == VfChannelPhase::Retiring {
            let client_index = gpu.vf.client(gfid, ch.client).ok_or(status::INVALID_CLIENT)?;
            let status = free_vf_object(gpu, client_index, ch.parent, ch.handle);
            if status != NvStatus::OK {
                return Err(status);
            }
        }
    }
    complete_pending_vf_runlist(gpu, runlist).map_err(|err| rm_status(Err(err)))?;
    let regs = gpu.mem.regs;
    if gpu.vf.runlists[runlist as usize].pending || !confirm_runlist_holds(&mut gpu.vf, &regs, runlist) {
        return Err(status::INVALID_STATE);
    }
    Ok(())
}

fn preempt_vf_runlist(regs: Regs, runlist: &mut VfRunlist, changed: &mut bool) -> Result<(), i32> {
    if !*changed {
        let reg = runlist.pri + 0x98;
        bar0(regs.0).write32(reg, 0).map_err(|_| EIO)?;
        runlist.pending = true;
        if !crate::ga10x_gsp::poll_busy(5_000, || regs.rd(reg) & (1 << 21) == 0) {
            return Err(ETIMEDOUT);
        }
        *changed = true;
    }
    Ok(())
}

fn patch_vf_channel_hw_gfid(gpu: &mut Ga10xGpu, ch: VfChannel) -> bool {
    patch_vf_channel_pdb_gpa(gpu, ch).is_ok()
        && complete_vf_pdb_flush(gpu, ch.gfid).is_ok()
        && patch_vf_runlist_gfids(gpu, ch.runlist).is_ok()
}

fn complete_vf_pdb_flush(gpu: &mut Ga10xGpu, gfid: Gfid) -> Result<(), i32> {
    let mem = &gpu.mem;
    gpu.vf.slots[gfid].complete_pdb_flush(|| {
        mem.fb_flush()?;
        vf_tlb_invalidate(mem, gfid, 0)
    })
}

fn complete_vf_pending_page_updates(gpu: &mut Ga10xGpu, gfid: Gfid) -> Result<(), NvStatus> {
    if gpu.vf.pending_pde_copies[gfid].active() {
        return Err(status::INVALID_STATE);
    }
    complete_vf_pdb_flush(gpu, gfid).map_err(|err| rm_status(Err(err)))
}

fn complete_vf_control_publication_locked(gpu: &mut Ga10xGpu, gfid: Gfid) -> Result<(), i32> {
    let slot = gpu.vf.slot(gfid).ok_or(ENODEV)?;
    if let Some((client, handle)) = slot.control_publication {
        if gpu.vf.pending_pde_copies[gfid].active() {
            return Err(EIO);
        }
        let ch = gpu.vf.channel(gfid, client, handle).ok_or(ENODEV)?;
        if gpu.vf.active_client(gfid, client).is_err() || ch.check_live(&gpu.objs).is_err() {
            return Err(if ch.userd_lost {
                nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS
            } else {
                EIO
            });
        }
        if ch.userd_lost
            || ch.userd_update != UserdUpdate::Followed
            || matches!(ch.userd_hold, UserdHold::Unconfirmed { .. })
        {
            let regs = gpu.mem.regs;
            gpu.vf.disable_unfollowed_channel(&regs, gfid, client, handle);
        }
        match ch.userd_update {
            UserdUpdate::Followed => {}
            UserdUpdate::AwaitingReply(mark) if gpu.awaits_late_reply(mark) => return Err(EBUSY),
            update => {
                if let UserdUpdate::AwaitingReply(mark) = update {
                    gpu.release_late_reply(mark);
                    if let Some(i) = gpu.vf.channel_index(gfid, client, handle) {
                        gpu.vf.channels[i].userd_update = UserdUpdate::Unconfirmed;
                    }
                }
                follow_vf_userd_update(gpu, slot, gfid, client, handle)?.ok_or(ENODEV)?;
            }
        }
        let ch = gpu.vf.channel(gfid, client, handle).ok_or(ENODEV)?;
        if ch.userd_lost {
            return Err(nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS);
        }
        if ch.userd_update != UserdUpdate::Followed {
            return Err(EIO);
        }
        publish_followed_channel(gpu, ch)?;
        gpu.vf.slots[gfid].set_control_publication(None);
    }
    if gpu.vf.slots[gfid].page_directory_hold.is_some() {
        settle_page_directory_late_reply(gpu, gfid)?;
        return Err(EIO);
    }
    Ok(())
}

pub(crate) fn complete_vf_control_publication(gpu_id: u32, gfid: Gfid) -> Result<(), i32> {
    let _lock = NodeLockGuard::acquire();
    complete_vf_control_publication_locked(pf(gpu_id).ok_or(ENODEV)?, gfid)
}

pub(crate) fn take_vf_retired_control_publication_invalid_address(gpu_id: u32, gfid: Gfid) -> bool {
    let _lock = NodeLockGuard::acquire();
    pf(gpu_id)
        .filter(|gpu| gpu.vf.slot(gfid).is_some())
        .is_some_and(|gpu| core::mem::take(&mut gpu.vf.slots[gfid].control_publication_invalid_address))
}

#[inline(never)]
pub(crate) fn submit_vf_doorbell(
    gpu_id: u32,
    gfid: Gfid,
    guest_token: u32,
    submit: impl FnOnce(u32) -> Result<(), i32>,
) -> Result<(), i32> {
    let _lock = NodeLockGuard::acquire();
    submit_vf_doorbell_locked(pf(gpu_id).ok_or(EIO)?, gfid, guest_token, submit)
}

fn submit_vf_doorbell_locked(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    guest_token: u32,
    submit: impl FnOnce(u32) -> Result<(), i32>,
) -> Result<(), i32> {
    if gpu.vf.pending_pde_copies[gfid].active() {
        return Err(EIO);
    }
    complete_vf_control_publication_locked(gpu, gfid).map_err(|_| EIO)?;
    let i = gpu.vf.channel_for_token(gfid, guest_token).ok_or(EIO)?;
    let ch = gpu.vf.channels[i];
    ch.check_live(&gpu.objs).map_err(|_| EIO)?;
    if ch.userd_lost {
        return Err(EIO);
    }
    ready_vf_runlist(gpu, gfid, ch.runlist).map_err(|_| EIO)?;
    if ch.pdb_scan_on_submit {
        patch_vf_channel_pdb_gpa(gpu, ch)?;
    }
    complete_vf_pdb_flush(gpu, ch.gfid)?;
    patch_vf_runlist_gfids(gpu, ch.runlist)?;
    submit((ch.runlist << 16) | (ch.chid - gfid_chid_start(gfid)))?;
    gpu.vf.channels[i].pdb_scan_on_submit = false;
    Ok(())
}

#[inline(never)]
pub(crate) fn post_vf_doorbell_diag(
    gpu_id: u32,
    gfid: Gfid,
    guest_token: u32,
    hw_token: u32,
    write_ok: bool,
) {
    let _lock = NodeLockGuard::acquire();
    let Some(gpu) = pf(gpu_id) else { return };
    let Some(i) = gpu.vf.channel_for_token(gfid, guest_token) else {
        return;
    };
    let ch = gpu.vf.channels[i];
    if gpu.vf.stall_logs >= 8 {
        return;
    }
    let chram = gpu.vf.runlists[ch.runlist as usize].chram;
    let userd = ch.userd.address(0x88, 8);
    let (mut state, mut get, mut put) = (0, 0xdead_beef, 0xdead_beef);
    for _ in 0..20 {
        if chram != 0 {
            state = gpu.mem.regs.rd(chram + ch.chid * 4);
        }
        if state & 0x10 != 0 || !write_ok {
            break;
        }
        if let Some(addr) = userd {
            get = gpu.mem.rd32(addr);
            put = gpu.mem.rd32(addr + 4);
            if get == put {
                return;
            }
        } else if state & 0x0c != 0 {
            return;
        }
        unsafe { nv_rs_os_busy_us(100) };
    }
    if write_ok && state & 0x10 == 0 && state & 0x0c != 0 {
        return;
    }
    gpu.vf.stall_logs += 1;
    trace(gpu, 74, guest_token, hw_token | (u32::from(write_ok) << 31));
    trace(gpu, 76, state, ch.chid);
    trace(gpu, 79, get, put);
    for (tag, lo, hi) in [
        (86, 0x0010_0e30, 0x0010_0e60),
        (66, 0x0010_0e4c, 0x0010_0e50),
        (69, 0x0010_0e54, 0x0010_0e5c),
    ] {
        trace(gpu, tag, gpu.mem.regs.rd(lo), gpu.mem.regs.rd(hi));
    }
}

#[inline(never)]
fn forward_pf_control(
    gpu: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    out: &mut [u8],
) -> NvStatus {
    match gpu.rm_control_with_copyback(client, object, cmd, out) {
        Ok((0, true)) => NvStatus::OK,
        Ok((0, false)) => status::INVALID_STATE,
        Ok((st, _)) => NvStatus(st),
        Err(e) => rm_status(Err(e)),
    }
}

fn firmware_abi(gpu: &Ga10xGpu) -> nv_rs_core::rmapi::abi::Abi {
    if gpu.gmc() { nv_rs_core::rmapi::abi::Abi::Gmc } else { nv_rs_core::rmapi::abi::Abi::R580 }
}

/// The parameter size the firmware ABI's control table declares for `cmd`.
fn firmware_param_size(abi: nv_rs_core::rmapi::abi::Abi, cmd: u32) -> Option<usize> {
    nv_rs_core::rmapi::server::control_info_in(abi, cmd).map(|info| info.param_size as usize)
}

fn query_pf_ctrl_into(
    gpu: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    out: &mut [u8],
) -> NvStatus {
    zero(out);
    forward_pf_control(gpu, client, object, cmd, out)
}

#[inline(never)]
fn populate_vgpu_intr_tables_from_kernel(
    gpu: &mut Ga10xGpu,
    client: u32,
    subdev: u32,
    sd: &mut [u8],
    notif_count: usize,
) {
    let len = nv_rs_core::gpu::ga10x_gsp::intr_kernel_table_param_size(gpu.gmc());
    let mut p = ga10x_mem::params(len).ok();
    let mut max_notif_vec = 0u32;
    let table_info = p.as_mut().map(|p| p.get()).and_then(|table| {
        let answered = query_pf_ctrl_into(gpu, client, subdev, 0x2080_0a5c, table) == NvStatus::OK;
        answered.then(|| encode_vf_intr_tables(table, sd, notif_count)).flatten()
    });
    if let Some((static_cnt, table_len, max_static_vec, safe_gin, max_notif)) = table_info {
        max_notif_vec = max_notif;
        trace(
            gpu,
            91,
            (static_cnt << 16) | table_len,
            (max_static_vec << 16) | safe_gin,
        );
    } else {
        let abi = firmware_abi(gpu);
        for (cmd, out) in [(0x2080_170e, 0xbca0..0xbca0 + 0x208), (0x2080_170f, 0x12648..0x12648 + 0x40)] {
            let _ = query_static_layout(firmware_param_size(abi, cmd), StaticLayout::Prefix, &mut sd[out], |reply| {
                query_pf_ctrl_into(gpu, client, subdev, cmd, reply)
            });
        }
        for k in 0..notif_count {
            wr32(sd, 0x1580 + 4 + k * 8 + 4, u32::MAX);
        }
    }
    trace(
        gpu,
        90,
        rd32(sd, 0x1de0 + 0xd84),
        (notif_count as u32) | ((max_notif_vec & 0xffff) << 16),
    );
}

fn encode_vf_intr_tables(table: &[u8], sd: &mut [u8], notif_count: usize) -> Option<(u32, u32, u32, u32, u32)> {
    if table.len() < nv_rs_core::gpu::ga10x_gsp::INTR_KERNEL_TABLE_BYTES_580 {
        return None;
    }
    let subtree = &table[0x808..table.len().min(0x848)];
    let dst = &mut sd[0x12648..0x12688];
    copy(&mut dst[..subtree.len()], subtree);
    zero(&mut dst[subtree.len()..]);
    let mut max_notif_vec = 0;
    let table_len = (rd32(table, 0) as usize).min(128);
    let mut static_cnt = 0usize;
    let mut has_doorbell = false;
    let mut max_static_vec = 0u32;

    for i in 0..table_len {
        let eoff = 4 + i * 16;
        let eng_idx = u16::from_le_bytes([table[eoff], table[eoff + 1]]);
        let pmc_mask = rd32(&table, eoff + 4);
        let vec_stall = rd32(&table, eoff + 8);
        let vec_nonstall = rd32(&table, eoff + 12);
        let intr_type = match eng_idx {
            61 => 1,                                   // NV2080_INTR_TYPE_NON_REPLAYABLE_FAULT
            63 => 2, // NV2080_INTR_TYPE_NON_REPLAYABLE_FAULT_ERROR
            64 => 3, // NV2080_INTR_TYPE_INFO_FAULT
            59 => 4, // NV2080_INTR_TYPE_REPLAYABLE_FAULT
            62 => 5, // NV2080_INTR_TYPE_REPLAYABLE_FAULT_ERROR
            60 => 6, // NV2080_INTR_TYPE_ACCESS_CNTR
            1 => 7,  // NV2080_INTR_TYPE_TMR
            73 => 8, // NV2080_INTR_TYPE_CPU_DOORBELL
            160..=167 => 9 + u32::from(eng_idx - 160), // GR0..GR7_FECS_LOG
            _ => 0,
        };
        if intr_type != 0 && static_cnt < 32 {
            let v = if vec_stall < 256 {
                vec_stall
            } else if vec_nonstall < 256 {
                vec_nonstall
            } else {
                u32::MAX
            };
            if v < 256 && v > max_static_vec {
                max_static_vec = v;
            }
            if intr_type == 8 {
                has_doorbell = true;
            }
            let dst = 0xbca0 + 4 + static_cnt * 16;
            wr32(sd, dst, intr_type);
            wr32(sd, dst + 4, pmc_mask);
            wr32(sd, dst + 8, v);
            wr32(sd, dst + 12, v);
            static_cnt += 1;
        }
    }
    if !has_doorbell && static_cnt < 32 {
        let dst = 0xbca0 + 4 + static_cnt * 16;
        wr32(sd, dst, 8);
        wr32(sd, dst + 4, u32::MAX);
        wr32(sd, dst + 8, 129);
        wr32(sd, dst + 12, 129);
        static_cnt += 1;
    }
    wr32(sd, 0xbca0, static_cnt as u32);
    let safe_gin = table.get(0x848..0x84c).map_or(255, |gin| rd32(gin, 0).min(255));
    wr32(sd, 0xbca0 + 0x204, safe_gin);

    // Resolve temporary `mc_eng` tags stored in `sd[0x1580 + 4 + k*8 + 4]`
    // to actual `< 256` non-stall CPU leaf vectors from `0x2080_0a5c`.
    for k in 0..notif_count {
        let mc_eng = rd32(sd, 0x1580 + 4 + k * 8 + 4);
        let mut found = u32::MAX;
        for i in 0..table_len {
            let eoff = 4 + i * 16;
            let eng_idx = u32::from(u16::from_le_bytes([table[eoff], table[eoff + 1]]));
            if eng_idx == mc_eng {
                let vec_nonstall = rd32(&table, eoff + 12);
                if vec_nonstall < 256 {
                    found = vec_nonstall;
                }
                break;
            }
        }
        if found < 256 && found > max_notif_vec {
            max_notif_vec = found;
        }
        wr32(sd, 0x1580 + 4 + k * 8 + 4, found);
    }
    Some((static_cnt as u32, table_len as u32, max_static_vec, safe_gin, max_notif_vec))
}

fn ce_engine_type(ce_idx: usize) -> usize {
    if ce_idx < 10 { 0x09 + ce_idx } else { 0x34 + ce_idx - 10 }
}

/// Clears copy engines stubbed out by GSP-RM (`NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB`, no PCE assigned)
/// from the guest's `VGPU_STATIC_DATA.engineList` bitmask so guest RM / UVM never allocate channels
/// on an unmapped LCE (matching `kceUpdateClassDB_KERNEL` + `gpuUpdateEngineTable`).
fn mask_stubbed_ces(eng_mask: &mut [u64; 4], ce_stubbed: u32) {
    for i in 0..20usize {
        if ce_stubbed & (1u32 << i) != 0 {
            let engine = ce_engine_type(i);
            eng_mask[engine >> 6] &= !(1u64 << (engine & 63));
        }
    }
}

fn encode_vf_ce_caps(reply: &[u8], ce_stubbed: u32, sd: &mut [u8]) {
    copy(&mut sd[0xbf10..0xbf90], &reply[..0x80]);
    let present = rd64(reply, 0x80) & !u64::from(ce_stubbed);
    wr32(sd, 0xbf10 + 0x80, present as u32);
    for i in 0..20 {
        if present & (1 << i) != 0 {
            let off = 0xaf30 + i * 8;
            let engine = ce_engine_type(i);
            wr32(sd, off, engine as u32);
            copy(&mut sd[off + 4..off + 6], &reply[i * 2..i * 2 + 2]);
        }
    }
}

/// The GPC count of a firmware's per-engine floorsweeping block, from its stride. The fields are
/// gpcMask, tpcMask[G], tpcCount[G], physGpcMask, mmuPerGpc[G], tpcToPesMap[32], numPesPerGpc[G],
/// zcullMask[G], then on 620 physGfxGpcMask and numGfxTpc (620 `ctrl2080internal.h`): 376 bytes
/// is the R580 table's 12 GPCs (3008 / 8), 1424 the 620 SDK's 64. Any other layout is unknown.
fn floorsweeping_gpcs(stride: usize) -> Option<usize> {
    match stride {
        376 => Some(12),
        1424 => Some(64),
        _ => None,
    }
}

/// Re-lays one engine's floorsweeping block from `gpcs` GPCs to the guest's 64, zero-filling.
fn encode_floorsweeping(src: &[u8], gpcs: usize, dst: &mut [u8]) {
    const TPC_PER_GPC: usize = 32;
    zero(dst);
    let (mut from, mut to) = (0, 0);
    for (count, guest) in [(1, 1), (gpcs, 64), (gpcs, 64), (1, 1), (gpcs, 64), (TPC_PER_GPC, TPC_PER_GPC), (gpcs, 64), (gpcs, 64)] {
        copy(&mut dst[to..to + count * 4], &src[from..from + count * 4]);
        from += count * 4;
        to += guest * 4;
    }
}

/// How a guest static-data layout relates to the firmware's reply when the active firmware declares another size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaticLayout {
    /// The same layout on every firmware; any other size is refused.
    Same,
    /// The guest layout appends fields to the firmware's; the guest's extra bytes stay zero
    /// (`MC_GET_STATIC_INTR_TABLE`'s `disabledGinMessage`, `MC_GET_INTR_CATEGORY_SUBTREE_MAP`'s eighth category).
    Prefix,
    /// One block per GR engine, the guest's block extending the firmware's (`STATIC_KGR_GET_PPC_MASKS`: R580
    /// `_nv041042rm` sends 0x200 bytes and keeps 0x40 per engine, 16 GPC masks; 620 has 64).
    PerEngine,
}

/// Queries a static control at the size the active firmware declares (`firmware`) and lays the reply out in `out`,
/// the guest's layout.
fn query_static_layout(
    firmware: Option<usize>,
    layout: StaticLayout,
    out: &mut [u8],
    query: impl FnOnce(&mut [u8]) -> NvStatus,
) -> NvStatus {
    let Some(size) = firmware else {
        return NvStatus::NOT_SUPPORTED;
    };
    if size == out.len() {
        return query(out);
    }
    let converts = match layout {
        StaticLayout::Same => false,
        StaticLayout::Prefix => size < out.len(),
        StaticLayout::PerEngine => size < out.len() && size % GR_ENGINES == 0 && out.len() % GR_ENGINES == 0,
    };
    if !converts {
        return NvStatus::NOT_SUPPORTED;
    }
    let Ok(mut reply) = ga10x_mem::params(size) else {
        return status::NO_MEMORY;
    };
    let reply = reply.get();
    let st = query(reply);
    if st != NvStatus::OK {
        return st;
    }
    let (from, to) = match layout {
        StaticLayout::PerEngine => (size / GR_ENGINES, out.len() / GR_ENGINES),
        _ => (size, out.len()),
    };
    for (src, dst) in reply.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
        copy(&mut dst[..from], src);
        zero(&mut dst[from..]);
    }
    NvStatus::OK
}

/// What stock `kgraphicsLoadStaticInfo` (`_nv041042rm`) does when GSP-RM fails a GR static control.
#[derive(Clone, Copy)]
enum GrStatic {
    /// The load fails: the context buffers info (its own loader), the FECS record size and the PDB properties.
    Required,
    /// The load goes on without the control's data, so the guest's section stays zero.
    Optional,
}

/// The GR static info and the direct GR static controls, each failing the blob only where stock's GR load fails.
/// A size the active firmware does not declare, or a reply this layout cannot convert, always fails the blob.
fn populate_vf_direct_gr_static(
    gr: &mut [u8],
    gr_info: &mut [u8],
    firmware_size: impl Fn(u32) -> Option<usize>,
    mut query: impl FnMut(u32, &mut [u8]) -> NvStatus,
) -> Result<(), NvStatus> {
    let info = &mut gr[..GR_INFO_GUEST_BYTES];
    if query(STATIC_KGR_GET_INFO, gr_info) == NvStatus::OK {
        let guest = info.chunks_exact_mut(GR_INFO_GUEST_BYTES / GR_ENGINES);
        for (src, dst) in gr_info.chunks_exact(gr_info.len() / GR_ENGINES).zip(guest) {
            copy(&mut dst[..src.len()], src);
            zero(&mut dst[src.len()..]);
        }
    } else {
        zero(info);
    }
    let direct = [
        (0x14fe0, 0x00060, 0x2080_0a2e, StaticLayout::Same, GrStatic::Optional),
        (0x15040, 0x00800, 0x2080_0a30, StaticLayout::PerEngine, GrStatic::Optional),
        (0x15840, 0x00680, 0x2080_0a32, StaticLayout::Same, GrStatic::Required),
        (0x15ec0, 0x00048, 0x2080_0a34, StaticLayout::Same, GrStatic::Optional),
        (0x15f08, 0x03fe0, 0x2080_0b03, StaticLayout::Same, GrStatic::Optional),
        (0x1cb28, 0x00140, 0x2080_0a2c, StaticLayout::Same, GrStatic::Optional),
        (0x1cc68, 0x00020, 0x2080_0a3d, StaticLayout::Same, GrStatic::Required),
        (0x1cc88, 0x00100, 0x2080_0a3f, StaticLayout::Same, GrStatic::Optional),
        (0x1cd88, 0x00008, 0x2080_0a48, StaticLayout::Same, GrStatic::Required),
        (0x1cd90, 0x03fe0, 0x2080_0b05, StaticLayout::Same, GrStatic::Optional),
    ];
    for (off, size, cmd, layout, rule) in direct {
        let section = &mut gr[off..off + size];
        let mut answered = None;
        let st = query_static_layout(firmware_size(cmd), layout, section, |out| *answered.insert(query(cmd, out)));
        match (st, answered, rule) {
            (NvStatus::OK, ..) => {}
            (_, Some(_), GrStatic::Optional) => zero(section),
            _ => return Err(st),
        }
    }
    Ok(())
}

fn encode_vf_sm_order(reply: &[u8], out: &mut [u8]) {
    if reply.len() == SM_ORDER_GUEST_BYTES {
        copy(out, reply);
        return;
    }

    for (src, dst) in reply
        .chunks_exact(SM_ORDER_580_STRIDE)
        .zip(out.chunks_exact_mut(SM_ORDER_GUEST_STRIDE))
    {
        let src_counts = SM_ORDER_580_STRIDE - 4;
        let dst_counts = SM_ORDER_GUEST_STRIDE - 4;
        for (sm, guest) in src[..src_counts]
            .chunks_exact(SM_ORDER_580_ENTRY_BYTES)
            .zip(dst[..dst_counts].chunks_exact_mut(SM_ORDER_GUEST_ENTRY_BYTES))
        {
            // v2F_00 inserts virtualDpcId after virtualGpcId.
            copy(&mut guest[..10], &sm[..10]);
            zero(&mut guest[10..12]);
            copy(&mut guest[12..], &sm[10..]);
        }
        copy(&mut dst[dst_counts..], &src[src_counts..]);
    }
}

/// A guest device-info entry: `engineData[18]`, then the tail every firmware layout ends its entry with.
const DEVICE_INFO_GUEST_ENTRY: usize = 108;
/// `pbdmaIds[2]`, `pbdmaFaultIds[2]`, `numPbdmas` and `engineName[16]`, after the firmware's shorter `engineData`.
const DEVICE_INFO_TAIL: usize = 36;

/// The FIFO device-info pages (`0x2080_1112`, up to 32 firmware entries of `stride` bytes each) re-laid out into the
/// static blob's `VGPU_FIFO_GET_DEVICE_INFO_TABLE_v30_01` pages (`0x1de0 + page * 3468`), with the engine mask and
/// the notifier table they imply. The table must end on a page with `bMore` clear: a failed query, a page that
/// promises more without any entries, or a promise past the blob's eighth page fails the blob. Returns the notifier
/// count.
fn copy_vf_fifo_device_info(
    sd: &mut [u8],
    p: &mut [u8],
    stride: usize,
    eng_mask: &mut [u64; 4],
    mut query: impl FnMut(&mut [u8]) -> NvStatus,
) -> Result<usize, NvStatus> {
    let mut notif_count = 0usize;
    for iter in 0..8 {
        let base_idx = (iter * 32) as u32;
        let dst = 0x1de0 + iter * 3468;
        zero(p);
        wr32(p, 0, base_idx);
        let st = query(p);
        if st != NvStatus::OK {
            return Err(st);
        }
        let num_entries = (rd32(p, 4) as usize).min(32);
        let more = p[8];
        wr32(sd, dst, base_idx);
        for e in 0..num_entries {
            let (src, entry, head) = (12 + e * stride, dst + 4 + e * DEVICE_INFO_GUEST_ENTRY, stride - DEVICE_INFO_TAIL);
            copy(&mut sd[entry..entry + head], &p[src..src + head]);
            zero(&mut sd[entry + head..entry + DEVICE_INFO_GUEST_ENTRY - DEVICE_INFO_TAIL]);
            copy(&mut sd[entry + DEVICE_INFO_GUEST_ENTRY - DEVICE_INFO_TAIL..entry + DEVICE_INFO_GUEST_ENTRY], &p[src + head..src + stride]);
            let engine = rd32(p, src + 8);
            let mc = rd32(p, src + 32);
            if engine < 256 {
                eng_mask[(engine as usize) >> 6] |= 1 << (engine & 63);
            }
            if engine != 0 && notif_count < 256 && (0..notif_count).all(|i| rd32(sd, 0x1584 + i * 8) != engine) {
                wr32(sd, 0x1584 + notif_count * 8, engine);
                wr32(sd, 0x1588 + notif_count * 8, mc);
                notif_count += 1;
            }
        }
        wr32(sd, dst + 0xd84, num_entries as u32);
        sd[dst + 0xd88] = more;
        if more == 0 {
            return Ok(notif_count);
        }
        if num_entries == 0 {
            return Err(status::INVALID_STATE);
        }
    }
    Err(status::INVALID_STATE)
}

#[inline(never)]
pub(crate) fn populate_vgpu_static_blobs(
    gpu_id: u32,
    vram_bytes: u64,
    profile_name: &[u8; 64],
    fb_bus_width: u32,
    fbp_mask: u32,
    l2_cache_bytes: u32,
    sd: &mut [u8],
    gr: &mut [u8],
) -> bool {
    if sd.len() < 77_500 || gr.len() < 134_512 {
        return false;
    }
    let _lock = NodeLockGuard::acquire();
    let Some(gpu) = pf(gpu_id) else { return false };
    let Ok(geometry) = VmmuGeometry::read(&mut bar0(gpu.pci), ArchFamily::Ampere) else { return false };
    let info = &gpu.mem.info;
    let (client, dev, subdev, uuid) = (info.client, info.device, info.subdevice, info.uuid);
    if client == 0 || dev == 0 || subdev == 0 {
        return false;
    }

    zero(sd);
    zero(gr);

    // --- 1. GET_CONSOLIDATED_GR_STATIC_INFO (0x20d70 = 134,512 bytes) ---
    let sm_order_bytes = if gpu.gmc() {
        SM_ORDER_GUEST_BYTES
    } else {
        GR_ENGINES * SM_ORDER_580_STRIDE
    };
    let Ok((0, Some(reply))) =
        gpu.rm_control_in_scratch(client, subdev, GET_GLOBAL_SM_ORDER, sm_order_bytes, |_| {
            Ok(())
        })
    else {
        return false;
    };
    encode_vf_sm_order(reply, &mut gr[0x00fc0..0x00fc0 + SM_ORDER_GUEST_BYTES]);

    let abi = firmware_abi(gpu);
    let Some(info) = nv_rs_core::rmapi::server::control_info_in(abi, STATIC_KGR_GET_INFO) else {
        return false;
    };
    let Ok(mut gr_info) = ga10x_mem::params(info.param_size as usize) else {
        return false;
    };
    if populate_vf_direct_gr_static(gr, gr_info.get(), |cmd| firmware_param_size(abi, cmd), |cmd, out| {
        query_pf_ctrl_into(gpu, client, subdev, cmd, out)
    })
    .is_err()
    {
        return false;
    }
    // STATIC_KGR_GET_FLOORSWEEPING_MASKS at the active firmware's size, re-laid out per engine
    {
        let Some(info) = nv_rs_core::rmapi::server::control_info_in(abi, STATIC_KGR_GET_FLOORSWEEPING_MASKS) else {
            return false;
        };
        let Some(gpcs) = floorsweeping_gpcs(info.param_size as usize / GR_ENGINES) else {
            return false;
        };
        let Ok(mut p) = ga10x_mem::params(info.param_size as usize) else {
            return false;
        };
        let p = p.get();
        if query_pf_ctrl_into(gpu, client, subdev, STATIC_KGR_GET_FLOORSWEEPING_MASKS, p) != NvStatus::OK {
            return false;
        }
        let guest = &mut gr[0x19ee8..0x19ee8 + GR_ENGINES * FLOORSWEEPING_GUEST_STRIDE];
        for (src, dst) in p.chunks_exact(p.len() / GR_ENGINES).zip(guest.chunks_exact_mut(FLOORSWEEPING_GUEST_STRIDE)) {
            encode_floorsweeping(src, gpcs, dst);
        }
    }

    // --- 2. GET_STATIC_DATA (0x12ebc = 77,500 bytes) ---
    // Direct PF subdevice controls whose SDK layout == 620.73.04 wire layout:
    let _ = query_pf_ctrl_into(
        gpu,
        client,
        subdev,
        0x2080_0808,
        &mut sd[0x1118..0x1118 + 0x30],
    ); // BIOS_GET_SKU_INFO
    let _ = query_pf_ctrl_into(
        gpu,
        client,
        subdev,
        0x2080_01b0,
        &mut sd[0xbfc0..0xbfc0 + 0x504],
    ); // GPU_GET_CONSTRUCTED_FALCON_INFO
    let _ = query_pf_ctrl_into(
        gpu,
        client,
        subdev,
        0x2080_0a40,
        &mut sd[0xc4d0..0xc4d0 + 0x6004],
    ); // INTERNAL_GET_DEVICE_INFO_TABLE
    let _ = query_pf_ctrl_into(
        gpu,
        client,
        subdev,
        0x2080_0a1c,
        &mut sd[0x124d8..0x124d8 + 0x28],
    ); // INTERNAL_MEMSYS_GET_STATIC_CONFIG

    // CE_GET_ALL_CAPS (0x20802a0a) and the v2E_0A blob have caps at +0x00 and present at +0x80.
    let ce_stubbed = gpu.mem.effective_ce_stubbed();
    {
        let Ok(mut p) = ga10x_mem::params(136) else {
            return false;
        };
        let p = p.get();
        if query_pf_ctrl_into(gpu, client, subdev, 0x2080_2a0a, p) == NvStatus::OK {
            encode_vf_ce_caps(p, ce_stubbed, sd);
        }
    }

    // VGPU_FIFO_GET_DEVICE_INFO_TABLE_v30_01 (off=0x1de0, 8 * 3468 bytes) + build engineList bitmask.
    // SDK 0x20801112 layout: +0x00 baseIndex, +0x04 numEntries, +0x08 bMore, +0x0c entries[32] (108B each).
    // Wire v30_01 layout:   +0x00 baseIndex, +0x04 entries[32] (0xd80B), +0xd84 numEntries, +0xd88 bMore.
    let mut eng_mask = [0u64; 4];
    let stride = if gpu.gmc() {
        nv_rs_core::gpu::gsp_gmc::rm_layout::device_info_entry_bytes()
    } else {
        100
    };
    let Ok(mut entries) = ga10x_mem::params(12 + 32 * stride) else {
        return false;
    };
    let query = |p: &mut [u8]| forward_pf_control(gpu, client, subdev, 0x2080_1112, p);
    let Ok(notif_count) = copy_vf_fifo_device_info(sd, entries.get(), stride, &mut eng_mask, query) else {
        return false;
    };
    if notif_count > 0 {
        wr32(sd, 0x1580, notif_count as u32);
    }
    populate_vgpu_intr_tables_from_kernel(gpu, client, subdev, sd, notif_count);

    // NV2080_CTRL_GPU_GET_GID_INFO_PARAMS_v03_00 (off=0x1008, size=0x10c)
    wr32(sd, 0x1008, 0);
    wr32(sd, 0x1008 + 4, 0);
    if let Some(uuid) = uuid {
        wr32(sd, 0x1008 + 8, 16);
        copy(&mut sd[0x1008 + 12..0x1008 + 28], &uuid);
    }

    // NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS_v2B_02 (off=0x1148, size=0x388)
    wr32(sd, 0x1148, 1);
    wr64(sd, 0x1148 + 8, 0);
    wr64(sd, 0x1148 + 16, vram_bytes.saturating_sub(1));
    wr64(sd, 0x1148 + 24, 0);
    wr32(sd, 0x1148 + 32, 0);
    sd[0x1148 + 36] = 1; // supportCompressed
    sd[0x1148 + 37] = 1; // supportISO
    sd[0x1148 + 38] = 0; // bProtected

    // VGPU_STATIC_DATA_v2E_0C (off=0x1c8, size=0x228)
    let sd_off = 0x1c8usize;
    wr64(sd, sd_off, 0); // fbTaxLength
    wr64(sd, sd_off + 0x08, vram_bytes);
    wr32(sd, sd_off + 0x10, fb_bus_width);
    wr64(sd, sd_off + 0x18, u64::from(fbp_mask));
    wr32(sd, sd_off + 0x20, fbp_mask);
    wr64(sd, sd_off + 0x28, 0x3f); // ltcMask
    wr32(sd, sd_off + 0x30, 12); // ltsCount
    wr32(sd, sd_off + 0x34, 0); // subProcessIsolation
    wr32(sd, sd_off + 0x38, l2_cache_bytes);
    sd[sd_off + 0x3c] = 0; // poisonFuseEnabled
    sd[sd_off + 0x3d] = 1; // guestManagedHwAlloc
    copy(&mut sd[sd_off + 0x3e..sd_off + 0x3e + 64], profile_name);
    for i in 0..64usize {
        let ch = profile_name[i];
        sd[sd_off + 0x3e + 64 + i * 2] = ch;
        sd[sd_off + 0x3e + 64 + i * 2 + 1] = 0;
    }
    copy(
        &mut sd[sd_off + 0x3e + 192..sd_off + 0x3e + 256],
        profile_name,
    );
    sd[sd_off + 0x13e] = 1; // bSplitVasBetweenServerClientRm
    wr64(sd, sd_off + 0x140, 0x2000_0000); // maxSupportedPageSize (512M)
    sd[sd_off + 0x148] = 0; // bFlaSupported
    sd[sd_off + 0x149] = 1; // bPerRunlistChannelRamEnabled
    sd[sd_off + 0x14a] = 0; // bAtsSupported
    sd[sd_off + 0x14b] = 1; // bPerSubCtxheaderSupported
    let mut method = [0u8; 4];
    let _ = query_pf_ctrl_into(gpu, client, subdev, 0x2080_2a08, &mut method);
    let bytes = rd32(&method, 0).max(0x1000).saturating_add(0xfff) & !0xfff;
    wr32(sd, sd_off + 0x158, bytes);
    let mut caps = [0u8; 48];
    if query_pf_ctrl_into(gpu, client, dev, 0x0080_1109, &mut caps) == NvStatus::OK {
        copy(&mut sd[sd_off + 0x160..sd_off + 0x160 + 23], &caps[..23]);
    }
    mask_stubbed_ces(&mut eng_mask, ce_stubbed);
    for i in 0..4usize {
        wr64(sd, sd_off + 0x1f8 + i * 8, eng_mask[i]);
    }
    wr32(sd, sd_off + 0x218, 1_800_000); // maxGpcClkFreqKHz
    wr32(sd, sd_off + 0x21c, 7_500_000); // maxDramClkFreqKHz
    wr32(sd, sd_off + 0x220, 1_500_000); // maxNvdClkFreqKHz

    // VGPU_STATIC_PROPERTIES_v29_03 (off=0x1dc0, size=0x20)
    wr32(sd, 0x1dc0 + 0x08, VF_CHANNELS_PER_GFID as u32); // channelCount
    wr64(sd, 0x1dd0, geometry.segment_bytes());
    wr32(sd, 0x1dc0 + 0x18, 2); // firstAsyncCEIdx

    // VGPU_GET_LATENCY_BUFFER_SIZE_v27_02 (off=0xab40, 84 * 12 bytes = 1008)
    for eng in 0..84usize {
        let off = 0xab40 + eng * 12;
        wr32(sd, off, eng as u32);
        wr32(sd, off + 4, 1024); // gpEntries
        wr32(sd, off + 8, 4096); // pbEntries
    }

    // VGPU_FB_GET_LTC_INFO_FOR_FBP_v2D_03 (off=0xb160, 24 * 12 bytes = 288)
    // SDK 0x20801328 struct is 20 bytes (+ltsMask, +ltsCount at +0x0c/+0x10);
    // wire VGPU_FB_GET_LTC_INFO_FOR_FBP_v2D_03 uses the first 12 bytes (fbpIndex, ltcMask, ltcCount).
    for fbp in 0..24u32 {
        let mut ltc_sdk = [0u8; 20];
        wr32(&mut ltc_sdk, 0, fbp);
        let st = forward_pf_control(gpu, client, subdev, 0x2080_1328, &mut ltc_sdk);
        if st == NvStatus::OK {
            let off = 0xb160 + (fbp as usize) * 12;
            copy(&mut sd[off..off + 12], &ltc_sdk[..12]);
        } else {
            break;
        }
    }

    // NVA080_CTRL_VGPU_GET_CONFIG_PARAMS_v21_0C (off=0xb438, size=0x48)
    wr32(sd, 0xb438 + 0x08, 1); // cudaEnabled
    let vgpu_caps =
        (1u32 << 1) | (1u32 << 7) | (1u32 << 11) | (1u32 << 12) | (1u32 << 16) | (1u32 << 23);
    wr32(sd, 0xb438 + 0x34, vgpu_caps);
    wr32(sd, 0xb438 + 0x38, 7680 * 4320); // maxPixels
    wr32(sd, 0xb438 + 0x3c, 0x3); // uvmEnabledFeatures

    // VGPU_DISPLAYLESS_INFO_v2D_00 (off=0x12e88, size=0x34)
    wr32(sd, 0x12e88 + 0x00, 1); // heads.numHeads
    wr32(sd, 0x12e88 + 0x0c, 3840); // maxHResolution
    wr32(sd, 0x12e88 + 0x10, 2160); // maxVResolution

    true
}

fn reserved_pde_anchors(virt_lo: u64, levels: &ReservedPdeLevels) -> [Option<u64>; 3] {
    let indices = [
        (47, (virt_lo >> 47) & 3),
        (38, (virt_lo >> 38) & 0x1ff),
        (29, (virt_lo >> 29) & 0x1ff),
    ];
    indices.map(|(shift, idx)| {
        levels.iter().find_map(|&(addr, bytes, level)| {
            (addr != 0 && level == shift && (idx + 1) * 8 <= bytes).then_some(addr + idx * 8)
        })
    })
}

const PDE_ADDRESS: u64 = 0x0fff_ffff << 8;
const BIG_PDE_ADDRESS: u64 = 0x1fff_ffff << 4;
const VIDEO_APERTURE: u64 = 0x2;
const APERTURE: u64 = 0x6;

fn read_vf_reserved_pde_entry(mem: &Ga10xMem, addr: u64) -> Result<u64, i32> {
    check_pdb_entry(mem.rd64_checked(addr))
}

fn reconcile_vf_reserved_pdes(
    gpu: &mut Ga10xGpu,
    gfid: Gfid,
    slot: VfVmmuSlot,
    virt_lo: u64,
    levels: &ReservedPdeLevels,
    pre_entries: [u64; 3],
) -> Result<bool, i32> {
    let changed = convert_vf_reserved_pdes_to_gpa(
        &gpu.mem,
        &mut gpu.vf.slots[gfid].pdb_flush_pending,
        &mut gpu.vf.pending_pde_writes[gfid],
        0,
        slot,
        virt_lo,
        levels,
        Some(pre_entries),
    )?;
    if changed {
        trace(gpu, 119, gfid.get(), (virt_lo >> 20) as u32);
    }
    complete_vf_pdb_flush(gpu, gfid)?;
    Ok(changed)
}

#[inline(never)]
fn convert_vf_reserved_pdes_to_gpa(
    mem: &Ga10xMem,
    pending: &mut bool,
    pending_write: &mut PendingPdbWrite,
    expected_rev: u32,
    slot: VfVmmuSlot,
    virt_lo: u64,
    levels: &ReservedPdeLevels,
    pre_entries: Option<[u64; 3]>,
) -> Result<bool, i32> {
    let mut changed = false;
    if pending_write.active {
        if pending_write.rev == expected_rev {
            *pending = true;
            mem.wr64_confirmed(pending_write.addr, pending_write.value)?;
            changed = true;
        }
        *pending_write = PendingPdbWrite::NONE;
    }
    for &(spa, bytes, shift) in levels {
        if spa == 0 || !matches!(shift, 47 | 38 | 29 | 21) {
            continue;
        }
        let stride = if shift == 21 { 16 } else { 8 };
        for i in 0..(bytes / stride).min(512) {
            let addr = spa + i * stride;
            if shift == 21 {
                let big = read_vf_reserved_pde_entry(mem, addr)?;
                if matches!(big & 7, 1 | 2) {
                    changed |= rewrite_vf_pde_address(
                        mem,
                        slot,
                        addr,
                        big,
                        BIG_PDE_ADDRESS,
                        expected_rev,
                        pending,
                        pending_write,
                    )?;
                }
            }
            let addr = addr + stride - 8;
            let entry = read_vf_reserved_pde_entry(mem, addr)?;
            if entry & APERTURE == VIDEO_APERTURE {
                changed |= rewrite_vf_pde_address(
                    mem,
                    slot,
                    addr,
                    entry,
                    PDE_ADDRESS,
                    expected_rev,
                    pending,
                    pending_write,
                )?;
            }
        }
    }
    if let Some(pre) = pre_entries {
        for (addr, entry) in reserved_pde_anchors(virt_lo, levels).into_iter().zip(pre) {
            if let Some(addr) = addr
                && entry & APERTURE == VIDEO_APERTURE
                && (entry & PDE_ADDRESS) << 4 < slot.bytes
            {
                let current = read_vf_reserved_pde_entry(mem, addr)?;
                if current & APERTURE != VIDEO_APERTURE
                    || (current & PDE_ADDRESS) << 4 >= slot.bytes
                {
                    *pending = true;
                    *pending_write = PendingPdbWrite {
                        addr,
                        value: entry,
                        rev: expected_rev,
                        active: true,
                    };
                    mem.wr64_confirmed(addr, entry)?;
                    *pending_write = PendingPdbWrite::NONE;
                    changed = true;
                }
            }
        }
    }
    Ok(changed)
}

fn rewrite_vf_pde_address(
    mem: &Ga10xMem,
    slot: VfVmmuSlot,
    addr: u64,
    entry: u64,
    mask: u64,
    rev: u32,
    pending: &mut bool,
    pending_write: &mut PendingPdbWrite,
) -> Result<bool, i32> {
    let Some(rewritten) =
        nv_rs_core::gpu::sriov_vgpu::reserved_pde_to_gpa(entry, mask, slot.base, slot.bytes)
    else {
        return Ok(false);
    };
    *pending = true;
    *pending_write = PendingPdbWrite { addr, value: rewritten, rev, active: true };
    mem.wr64_confirmed(addr, rewritten)?;
    *pending_write = PendingPdbWrite::NONE;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::VF_MAP_MEMORY_DMA_BYTES;

    const G1: Gfid = Gfid::new(1).unwrap();
    const G2: Gfid = Gfid::new(2).unwrap();
    use nv_rs_core::{profile::v615_71_09, rmapi::control_table};

    fn ready_slot() -> VfVmmuSlot {
        struct GeometryRegisters;

        impl RegisterIo for GeometryRegisters {
            fn read32(&mut self, _: u32) -> Result<u32, NvStatus> {
                Ok((512 << 22) | 1)
            }

            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                unreachable!()
            }
        }

        let geometry = VmmuGeometry::read(&mut GeometryRegisters, ArchFamily::Ampere).unwrap();
        VfVmmuSlot {
            base: 0x1000_0000,
            bytes: 0x2000,
            ready: true,
            ..VfVmmuSlot::empty(geometry)
        }
    }

    #[test]
    fn a_full_sriov_method_buffer_passes_by_its_bar2_va_and_other_non_fb_descriptors_do_not() {
        use ChannelDescPlacement::*;
        assert_eq!(channel_desc_placement(3, 0x1000, 4), Ok(Virtual));
        assert_eq!(channel_desc_placement(3, 0x1000, 2), Ok(Framebuffer));
        assert_eq!(channel_desc_placement(3, 0, 4), Ok(Skip));
        for i in 0..3 {
            assert_eq!(channel_desc_placement(i, 0x1000, 4), Err(NvStatus::NOT_SUPPORTED));
            assert_eq!(channel_desc_placement(i, 0x1000, 1), Err(NvStatus::NOT_SUPPORTED));
        }
        assert_eq!(channel_desc_placement(3, 0x1000, 1), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(channel_desc_placement(4, 0x1000, 1), Ok(Skip));
        assert_eq!(channel_desc_placement(5, 0x1000, 2), Ok(Framebuffer));
    }

    #[test]
    fn channel_descriptors_and_accesses_fit_at_the_vf_boundary() {
        let slot = ready_slot();
        for (block_bytes, last_offset) in [(VF_CHANNEL_INSTANCE_BYTES, 0x690), (VF_CHANNEL_USERD_BYTES, 0x88)] {
            let at_end = slot.bytes - block_bytes;
            let backing = slot.channel_backing(at_end, block_bytes, block_bytes).unwrap();
            assert_eq!(backing.address(last_offset, 8), Some(slot.base + at_end + last_offset));
            assert_eq!(backing.address(block_bytes - 8, 8), Some(slot.base + slot.bytes - 8));
            assert_eq!(backing.address(block_bytes - 7, 8), None);
            assert_eq!(backing.address(u64::MAX, 8), None);
            assert!(slot.channel_backing(at_end, block_bytes - 1, block_bytes).is_none());
            assert!(slot.channel_backing(at_end + 8, block_bytes, block_bytes).is_none());
            assert!(slot.channel_backing(at_end, block_bytes + 8, block_bytes).is_none());
        }
        assert!(slot.channel_backing(slot.bytes - 0x100, 0x100, VF_CHANNEL_INSTANCE_BYTES).is_none());
        assert!(slot.channel_backing(slot.bytes - 0x80, 0x80, VF_CHANNEL_USERD_BYTES).is_none());
        assert_eq!(VfChannelBacking::EMPTY.address(0, 8), None);
    }

    #[test]
    fn a_chid_names_the_vf_whose_range_holds_it() {
        assert_eq!(gfid_for_chid(PF_CHIDS - 1), None);
        assert_eq!(gfid_for_chid(gfid_chid_start(G1)), Some(G1));
        assert_eq!(gfid_for_chid(gfid_chid_start(G2) - 1), Some(G1));
        assert_eq!(gfid_for_chid(gfid_chid_start(G2)), Some(G2));
        assert_eq!(gfid_for_chid(PF_CHIDS + (MAX_VF_VMMU_GFIDS as u32 - 1) * VF_CHIDS), None);
    }

    #[test]
    fn doorbell_channel_keys_include_the_vf_and_runlist() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = ready_slot();
        assert_eq!(vf.record_client_alloc(0, G1, 1, 1, Ok(0)), Ok(0));
        vf.channels[0] = VfChannel { gfid: G1, client: 1, runlist: 2, guest_chid: 4, ..vf.channels[0] };

        assert!(vf.channel_for_doorbell(G1, 2, 4).is_some());
        assert!(vf.channel_for_doorbell(G1, 3, 4).is_none());
        assert!(vf.channel_for_doorbell(G2, 2, 4).is_none());
        assert!(vf.channel_for_token(G1, (2 << 16) | 4).is_some());
        assert!(vf.channel_for_token(G1, (3 << 16) | 4).is_none());
        vf.channels[0].lifetime = RmObjectLifetime::FreeUnconfirmed;
        assert!(vf.channel_for_doorbell(G1, 2, 4).is_some());
        assert!(vf.channel_for_token(G1, (2 << 16) | 4).is_none());
    }

    #[test]
    fn framebuffer_gpa_and_spa_ranges_cannot_overlap() {
        assert!(vf_framebuffer_namespaces_disjoint(0x2000, 0x2000));
        assert!(!vf_framebuffer_namespaces_disjoint(0x1000, 0x2000));
    }

    #[test]
    fn failed_pdb_flush_stays_pending_until_retry_succeeds() {
        let mut slot = ready_slot();
        slot.pdb_flush_pending = true;
        assert_eq!(slot.complete_pdb_flush(|| Err(ETIMEDOUT)), Err(ETIMEDOUT));
        assert!(slot.pdb_flush_pending);
        assert_eq!(slot.complete_pdb_flush(|| Ok(())), Ok(()));
        assert!(!slot.pdb_flush_pending);
        assert_eq!(slot.complete_pdb_flush(|| panic!("published twice")), Ok(()));
    }

    #[test]
    fn ce_caps_blob_preserves_caps_and_present_mask() {
        let mut p = [0; 136];
        wr32(&mut p, 0, 0x0403_0201);
        wr32(&mut p, 0x7c, 0x0807_0605);
        p[20..22].copy_from_slice(&[0x10, 0x20]);
        wr64(&mut p, 0x80, (1 << 0) | (1 << 10) | (1 << 63));
        let mut sd = [0; 0xbf95];
        encode_vf_ce_caps(&p, 0, &mut sd);
        assert_eq!(rd32(&sd, 0xbf10), 0x0403_0201);
        assert_eq!(rd32(&sd, 0xbf8c), 0x0807_0605);
        assert_eq!(rd32(&sd, 0xbf90), (1 << 0) | (1 << 10));
        assert_eq!(sd[0xbf94], 0);
        assert_eq!(&sd[0xaf30..0xaf38], &[9, 0, 0, 0, 1, 2, 0, 0]);
        assert_eq!(&sd[0xaf38..0xaf40], &[0; 8]);
        assert_eq!(&sd[0xaf80..0xaf88], &[0x34, 0, 0, 0, 0x10, 0x20, 0, 0]);
    }

    #[test]
    fn stubbed_ces_are_cleared_from_vf_engine_list_and_ce_caps() {
        // GA106 exposes COPY0..4 (engine IDs 0x09..0x0d) in FIFO device info, but LCE 4
        // (CE4, bit 4 in stubbedCeMask) has no PCE assigned and must not be advertised to guests.
        let mut eng_mask = [0u64; 4];
        eng_mask[0] = (1 << 1) | (1 << 0x09) | (1 << 0x0a) | (1 << 0x0b) | (1 << 0x0c) | (1 << 0x0d);
        mask_stubbed_ces(&mut eng_mask, 1 << 4);
        assert_eq!(
            eng_mask[0],
            (1 << 1) | (1 << 0x09) | (1 << 0x0a) | (1 << 0x0b) | (1 << 0x0c),
            "COPY4 (0x0d) must be cleared when bit 4 is stubbed"
        );

        let mut p = [0; 136];
        p[8..10].copy_from_slice(&[0xaa, 0xbb]);
        wr64(&mut p, 0x80, 0x1f);
        let mut sd = [0; 0xbf95];
        encode_vf_ce_caps(&p, 1 << 4, &mut sd);
        assert_eq!(rd32(&sd, 0xbf90), 0x0f);
        assert_eq!(&sd[0xaf30 + 4 * 8..0xaf30 + 5 * 8], &[0; 8]);
    }

    #[test]
    fn effective_ce_stubbed_hides_legacy_split_copy4_when_ce_class_db_unconfirmed() {
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(0x710b, gsp, || {
                let gpu = ga10x::get(0x710b).unwrap();
                gpu.mem.info.engine_caps = [0x0000_3e02, 0, 0];
                gpu.mem.ce_class_db = false;
                gpu.mem.ce_stubbed = 1 << 2;
                assert!(!gpu.mem.exposed_engines().contains(0xd));
                assert_eq!(
                    gpu.mem.effective_ce_stubbed(),
                    (1 << 2) | nv_rs_core::gpu::gsp_split_turing::LEGACY_SPLIT_STUBBED_CE_MASK
                );
                gpu.mem.ce_class_db = true;
                assert!(gpu.mem.exposed_engines().contains(0xd));
                assert_eq!(gpu.mem.effective_ce_stubbed(), 1 << 2);
            });
        });
    }

    #[test]
    fn vf_set_page_directory_validates_vidmem_gpa_bounds_without_rewriting_to_spa() {
        let slot = VfVmmuSlot { base: 0x4000_0000, bytes: 0x8000_0000, ..ready_slot() };
        let mut vid = [0u8; 32];
        wr64(&mut vid, 0x00, 0x0012_3000);
        wr32(&mut vid, 0x08, 4);
        wr32(&mut vid, 0x0c, 0); // VIDMEM
        assert_eq!(validate_set_page_directory(slot, &vid), Ok(()));
        assert_eq!(rd64(&vid, 0x00), 0x0012_3000);

        let mut sys = [0u8; 32];
        wr64(&mut sys, 0x00, 0x0000_0001_2345_6000);
        wr32(&mut sys, 0x0c, 1); // SYSMEM_COH
        assert_eq!(validate_set_page_directory(slot, &sys), Ok(()));

        let mut oob = [0u8; 32];
        wr64(&mut oob, 0x00, 0x9000_0000);
        wr32(&mut oob, 0x0c, 0); // VIDMEM out of VF bounds
        assert_eq!(
            validate_set_page_directory(slot, &oob),
            Err(status::INVALID_ADDRESS)
        );
    }

    #[test]
    fn vf_binapi_108_and_109_mark_mediated_vf_licensed_for_unmodified_guest_cuda() {
        let mut reply = [0u8; 16];
        assert_eq!(vf_answer_license_control(0x2081_0108, NvStatus::OK, &mut reply), NvStatus::OK);
        assert_eq!(reply[0], 1);
        assert!(reply[1..].iter().all(|&b| b == 0));

        let mut failed = [0u8; 16];
        assert_eq!(
            vf_answer_license_control(0x2081_0108, NvStatus::NOT_SUPPORTED, &mut failed),
            NvStatus::NOT_SUPPORTED
        );
        assert_eq!(failed[0], 0);

        let mut state = [0xaa; 176];
        assert_eq!(
            vf_answer_license_control(0x2081_0109, NvStatus::NOT_SUPPORTED, &mut state),
            NvStatus::OK
        );
        assert_eq!(rd32(&state, 0), 2);
        assert!(state[4..].iter().all(|&b| b == 0));

        let mut other = [0u8; 16];
        assert_eq!(vf_answer_license_control(0x2080_0102, NvStatus::OK, &mut other), NvStatus::OK);
        assert_eq!(other[0], 0);
    }

    #[test]
    fn static_controls_are_asked_at_the_firmware_size_and_laid_out_for_the_guest() {
        let ask = |firmware: Option<usize>, layout, out: &mut [u8]| {
            query_static_layout(firmware, layout, out, |reply| {
                for (i, byte) in reply.iter_mut().enumerate() {
                    *byte = (i as u8).wrapping_add(1);
                }
                NvStatus::OK
            })
        };
        // STATIC_KGR_GET_PPC_MASKS: R580 replies 8 x 16 GPC masks, the guest has 8 x 64.
        let mut ppc = [0x55u8; 0x800];
        assert_eq!(ask(Some(0x200), StaticLayout::PerEngine, &mut ppc), NvStatus::OK);
        for (engine, block) in ppc.chunks_exact(0x100).enumerate() {
            assert!(block[..0x40].iter().enumerate().all(|(i, &b)| b == ((engine * 0x40 + i) as u8).wrapping_add(1)));
            assert_eq!(&block[0x40..], &[0; 0xc0]);
        }
        // MC_GET_STATIC_INTR_TABLE: R580 and 615 lack 620's trailing disabledGinMessage.
        let mut table = [0x55u8; 0x208];
        assert_eq!(ask(Some(0x204), StaticLayout::Prefix, &mut table), NvStatus::OK);
        assert_eq!((table[0], table[0x203], &table[0x204..]), (1, 4, &[0u8; 4][..]));
        // The same size passes through; a size with no declared conversion, or no size at all, is refused.
        let mut same = [0u8; 0x60];
        assert_eq!(ask(Some(0x60), StaticLayout::Same, &mut same), NvStatus::OK);
        assert_eq!(same[0x5f], 0x60);
        assert_eq!(ask(Some(0x40), StaticLayout::Same, &mut same), NvStatus::NOT_SUPPORTED);
        assert_eq!(ask(Some(0x80), StaticLayout::Prefix, &mut same), NvStatus::NOT_SUPPORTED);
        assert_eq!(ask(None, StaticLayout::Same, &mut same), NvStatus::NOT_SUPPORTED);
    }

    #[test]
    fn gr_statics_fail_the_blob_only_where_stock_s_gr_load_fails() {
        const OPTIONAL: [(u32, usize, usize); 7] = [
            (0x2080_0a2e, 0x14fe0, 0x00060),
            (0x2080_0a30, 0x15040, 0x00800),
            (0x2080_0a34, 0x15ec0, 0x00048),
            (0x2080_0b03, 0x15f08, 0x03fe0),
            (0x2080_0a2c, 0x1cb28, 0x00140),
            (0x2080_0a3f, 0x1cc88, 0x00100),
            (0x2080_0b05, 0x1cd90, 0x03fe0),
        ];
        let sizes = |cmd| firmware_param_size(nv_rs_core::rmapi::abi::Abi::Gmc, cmd);
        let mut gr = [0; 0x20d70];
        let mut info = [0; 0xe80];
        let failing = |failed: u32, st: NvStatus| move |cmd: u32, out: &mut [u8]| {
            out.fill(0x77);
            if cmd == failed { st } else { NvStatus::OK }
        };
        // GSP-RM on a GA106 refuses the SM issue throttle control; stock's GR load goes on without its data, as it
        // does for every other optional control and for any status, so the guest's section stays zero.
        for (cmd, off, size) in OPTIONAL.into_iter().chain([(STATIC_KGR_GET_INFO, 0, GR_INFO_GUEST_BYTES)]) {
            for st in [NvStatus::NOT_SUPPORTED, status::INVALID_STATE] {
                gr.fill(0x55);
                assert_eq!(populate_vf_direct_gr_static(&mut gr, &mut info, sizes, failing(cmd, st)), Ok(()));
                assert!(gr[off..off + size].iter().all(|&b| b == 0), "{cmd:#x}");
                assert_eq!(gr[0x1cc68], 0x77);
            }
        }
        // The context buffers info, the FECS record size and the PDB properties end stock's load.
        for cmd in [0x2080_0a32, 0x2080_0a3d, 0x2080_0a48] {
            for st in [NvStatus::NOT_SUPPORTED, status::INVALID_STATE] {
                assert_eq!(populate_vf_direct_gr_static(&mut gr, &mut info, sizes, failing(cmd, st)), Err(st));
            }
        }
        // Without the firmware's declared sizes no direct control can be asked.
        assert_eq!(
            populate_vf_direct_gr_static(&mut gr, &mut info, |_| None, |_, _| NvStatus::OK),
            Err(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(populate_vf_direct_gr_static(&mut gr, &mut info, sizes, |_, _| NvStatus::OK), Ok(()));
    }

    #[test]
    fn gr_static_info_uses_the_active_firmware_stride() {
        let sizes = |cmd| firmware_param_size(nv_rs_core::rmapi::abi::Abi::Gmc, cmd);
        let mut gr = [0x55; 0x20d70];
        let mut reply = [0; 0xe80];
        assert_eq!(
            populate_vf_direct_gr_static(&mut gr, &mut reply, sizes, |cmd, out| {
                if cmd == STATIC_KGR_GET_INFO {
                    assert_eq!(out.len(), 0xe80);
                    out[464..928].fill(0x42);
                }
                NvStatus::OK
            }),
            Ok(())
        );
        assert_eq!(&gr[504..968], &[0x42; 464]);
        assert_eq!(&gr[968..1008], &[0; 40]);
    }

    #[test]
    fn interrupt_table_580_and_later_tails_preserve_vectors() {
        let mut sd = [0x55; 0x12688];
        let mut table = [0; 0x850];
        wr32(&mut table, 0, 1);
        wr32(&mut table, 4, 73);
        wr32(&mut table, 12, 32);
        wr32(&mut table, 16, 42);
        table[0x808..0x848].fill(0x66);
        wr32(&mut table, 0x848, 37);

        wr32(&mut sd, 0x1588, 73);
        assert_eq!(encode_vf_intr_tables(&table[..0x840], &mut sd, 1), Some((1, 1, 32, 255, 42)));
        assert_eq!(rd32(&sd, 0x1588), 42);
        assert_eq!(rd32(&sd, 0xbca8 + 4), 32);
        assert_eq!(&sd[0x12648..0x12680], &[0x66; 56]);
        assert_eq!(&sd[0x12680..0x12688], &[0; 8]);

        wr32(&mut sd, 0x1588, 73);
        assert_eq!(encode_vf_intr_tables(&table, &mut sd, 1), Some((1, 1, 32, 37, 42)));
        assert_eq!(&sd[0x12648..0x12688], &[0x66; 64]);
    }

    #[test]
    fn retiring_slot_keeps_reservation_and_refuses_doorbells() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = ready_slot();
        vf.clients[0] = VfClient { gfid: G1, handle: 1, ..vf.clients[0] };
        let ch = &mut vf.channels[0];
        ch.client = 1;
        ch.gfid = G1;
        ch.chid = PF_CHIDS;
        ch.owned_method = 0x1000;
        assert!(vf.channel_for_token(G1, 0).is_some());

        let slot = vf.start_retiring(G1).unwrap();
        assert!(!slot.ready && !slot.scrubbing());
        assert_eq!(vf.start_retiring(G1).unwrap().bytes, slot.bytes);
        assert_eq!(vf.pf_chid_limit(), PF_CHIDS as usize);
        assert!(vf.slot(G1).is_none());
        assert!(vf.channel_for_token(G1, 0).is_none());
        assert_eq!(vf.channels[0].owned_method, 0x1000);
    }

    #[test]
    fn scrubbing_reservation_is_invisible_and_cannot_be_retired() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        static RESERVATION: VfReservation = VfReservation(AtomicU32::new(VF_RESERVATION_SCRUBBING));
        vf.slots[G1] = VfVmmuSlot { ready: false, reservation: Some(&RESERVATION), ..ready_slot() };
        assert!(vf.slot(G1).is_none());
        assert!(vf.start_retiring(G1).is_none());
        assert!(!RESERVATION.released());
        assert_eq!(vf.pf_chid_limit(), PF_CHIDS as usize);
    }

    #[test]
    fn pf_teardown_cancels_scrub_before_releasing_the_old_reservation() {
        static OLD: VfReservation = VfReservation(AtomicU32::new(VF_RESERVATION_SCRUBBING));
        static NEW: VfReservation = VfReservation(AtomicU32::new(VF_RESERVATION_SCRUBBING));
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = VfVmmuSlot {
            reservation: Some(&OLD),
            ready: false,
            scrub_flush_pending: true,
            ..ready_slot()
        };
        let scrubbing = vf.slots[G1];
        let mut writes = 0;
        assert!(!scrub_vf_framebuffer(scrubbing.base, 0x2_0000, |_, _| {
            if !scrubbing.scrubbing() {
                return false;
            }
            writes += 1;
            vf.cancel_scrubs();
            true
        }));
        assert_eq!(writes, 1);
        assert!(vf.start_retiring(G1).unwrap().scrub_flush_pending);
        assert!(!OLD.released());
        confirm_pf_vfs_reset(&mut vf);
        assert!(unprovision_vf_vmmu(7, G1, &OLD));
        vf.slots[G1] = VfVmmuSlot { reservation: Some(&NEW), ready: false, ..ready_slot() };
        assert!(!matches_reservation(&vf, G1, &OLD));
        assert!(matches_reservation(&vf, G1, &NEW));
        assert!(!NEW.released());
    }

    #[test]
    fn failed_scrub_flush_stays_pending_for_retirement() {
        let mut slot = VfVmmuSlot { scrub_flush_pending: true, ready: false, ..ready_slot() };
        assert_eq!(slot.complete_scrub_flush(|| Err(ETIMEDOUT)), Err(ETIMEDOUT));
        assert!(slot.scrub_flush_pending && !slot.ready);
        assert_eq!(slot.complete_scrub_flush(|| Ok(())), Ok(()));
        assert!(!slot.scrub_flush_pending);
    }

    #[test]
    fn a_vf_is_ready_once_its_vmmu_tlb_and_runlists_are_programmed() {
        struct VmmuRegisters {
            writes: usize,
        }

        impl RegisterIo for VmmuRegisters {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                Ok(if offset < 0x2000 { 0 } else { (512 << 22) | 1 })
            }

            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                self.writes += 1;
                Ok(())
            }
        }

        let geometry = ready_slot().geometry;
        let slot = VfVmmuSlot { base: 4 * geometry.segment_bytes(), bytes: geometry.segment_bytes(), ..ready_slot() };
        for invalidated in [Err(ETIMEDOUT), Ok(())] {
            let mut vf: VfSession = unsafe { core::mem::zeroed() };
            vf.slots[G1] = VfVmmuSlot { scrub_flush_pending: true, ready: false, ..slot };
            vf.runlists[0].pri = 0x1000;
            let mut io = VmmuRegisters { writes: 0 };
            let published = vf.publish_vmmu(&mut io, G1, slot, || Ok(()), || invalidated);
            assert_eq!((published, vf.slots[G1].ready), (invalidated.is_ok(), invalidated.is_ok()));
            assert!(vf.slots[G1].vmmu_started && !vf.slots[G1].scrub_flush_pending && io.writes != 0);
            assert_eq!(vf.runlists[0].configured_gfids != 0, invalidated.is_ok());
        }
    }

    #[test]
    fn failed_vf_runlist_configuration_preserves_the_pf_restore() {
        struct RunlistRegisters {
            rejected: u32,
        }

        impl RegisterIo for RunlistRegisters {
            fn read32(&mut self, _: u32) -> Result<u32, NvStatus> {
                Ok(0)
            }

            fn write32(&mut self, offset: u32, _: u32) -> Result<(), NvStatus> {
                if offset == self.rejected { Err(status::INVALID_STATE) } else { Ok(()) }
            }
        }

        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        let runlist = &mut vf.runlists[0];
        runlist.pri = 0x1000;
        let pf_register = runlist.pri + GA10X_RUNLIST_CFG;
        let mut io = RunlistRegisters { rejected: pf_register + 4 };
        assert_eq!(program_runlist_gfid(&mut io, runlist, G1), Err(status::INVALID_STATE));
        assert_eq!(runlist.config_reg, pf_register);
        assert_eq!(runlist.configured_gfids, 0);

        io.rejected = pf_register;
        assert_eq!(runlist.restore_gfid(&mut io, G1, true), Err(status::INVALID_STATE));
        assert_eq!(runlist.config_reg, pf_register);
        io.rejected = 0;
        assert_eq!(runlist.restore_gfid(&mut io, G1, true), Ok(()));
        assert_eq!(runlist.config_reg, 0);
    }

    #[test]
    fn channel_alloc_retains_backing_only_while_firmware_may_own_it() {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
        }

        let pci = unsafe { fixture_pci_create() };
        let mut sys: ga10x_objects::SysPool = unsafe { core::mem::zeroed() };
        sys.open(pci).unwrap();
        for (reply, status, retained) in [
            (Ok(NvStatus::OK.0), Ok(()), true),
            (Ok(status::NO_MEMORY.0), Err(status::NO_MEMORY), false),
            (Err((ETIMEDOUT, false)), Err(status::TIMEOUT), false),
            (Ok(status::TIMEOUT.0), Err(status::TIMEOUT), true),
            (Err((EIO, true)), Err(status::INVALID_STATE), true),
            (Err((ENOMEM, true)), Err(status::NO_MEMORY), true),
        ] {
            let mut vf: VfSession = unsafe { core::mem::zeroed() };
            vf.slots[G1] = ready_slot();
            vf.clients[0] = VfClient { gfid: G1, handle: 1, ..vf.clients[0] };
            let method  = sys.alloc(0x1000).unwrap();
            let ch      = VfChannel {
                client: 1,
                handle: 2,
                gfid: G1,
                chid: PF_CHIDS,
                owned_method: method,
                owned_method_bytes: 0x1000,
                ..vf.channels[0]
            };
            assert_eq!(vf.record_channel_alloc(0, ch, reply, &mut sys), status);
            assert_eq!(vf.channels[0].client != 0, retained, "{reply:?}");
            assert_eq!(vf.channels[0].lifetime == RmObjectLifetime::AllocUnconfirmed, retained && status.is_err(), "{reply:?}");
            assert_eq!(vf.channels[0].phase == VfChannelPhase::Retiring, retained && status.is_err(), "{reply:?}");
            assert_eq!(vf.channel_for_token(G1, 0).is_some(), status.is_ok(), "{reply:?}");

            if retained {
                let absence = if status.is_err() { NvStatus::OK } else { status::INVALID_OBJECT_HANDLE };
                assert_eq!(vf.confirm_free(0, ch.handle, Ok(status::INVALID_OBJECT_HANDLE.0)), absence);
            }

            let next = sys.alloc(0x1000).unwrap();
            assert_eq!(next != method, retained, "{reply:?}");
            sys.free(next, 0x1000);
            if retained {
                assert_eq!(vf.channels[0].chid, ch.chid);
                assert_eq!(vf.channels[0].owned_method, method);
                sys.free(method, 0x1000);
            }
        }
        assert!(sys.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn pending_channel_does_not_resolve_to_another_runlist() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = ready_slot();
        vf.clients[0] = VfClient { gfid: G1, handle: 1, ..vf.clients[0] };
        let ch = &mut vf.channels[0];
        ch.client = 1;
        ch.gfid = G1;
        vf.channels[1] = VfChannel {
            lifetime: RmObjectLifetime::AllocUnconfirmed,
            runlist: 1,
            ..*ch
        };
        assert!(vf.channel_for_token(G1, 0).is_some());
        assert!(vf.channel_for_token(G1, 1 << 16).is_none());
        vf.clients[0].root_lifetime = RmObjectLifetime::FreeUnconfirmed;
        assert!(vf.channel_for_token(G1, 0).is_none());
    }

    #[test]
    fn runlist_keeps_present_descriptors_at_gpa_zero() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        let ch = &mut vf.channels[0];
        let slot = ready_slot();
        ch.instance = slot.channel_backing(0, 0x1000, VF_CHANNEL_INSTANCE_BYTES).unwrap();
        assert_eq!(ch.runlist_addresses(), None);
        ch.userd = slot.channel_backing(0x1000, 0x200, VF_CHANNEL_USERD_BYTES).unwrap();
        assert_eq!(ch.runlist_addresses(), Some((0x1000, 0)));
        ch.instance = slot.channel_backing(0x1000, 0x1000, VF_CHANNEL_INSTANCE_BYTES).unwrap();
        ch.userd = slot.channel_backing(0, 0x200, VF_CHANNEL_USERD_BYTES).unwrap();
        assert_eq!(ch.runlist_addresses(), Some((0, 0x1000)));
    }

    #[test]
    fn failed_runlist_completion_stays_pending_until_retry_succeeds() {
        let mut runlist = VfRunlist {
            pri: 0,
            chram: 0,
            config: 0,
            config_reg: 0,
            configured_gfids: 0,
            pending: true,
        };
        assert_eq!(runlist.complete_patch(|| Err(EIO)), Err(EIO));
        assert!(runlist.pending);

        let mut submitted = false;
        assert_eq!(
            runlist.complete_patch(|| {
                submitted = true;
                Ok(())
            }),
            Ok(())
        );
        assert!(submitted);
        assert!(!runlist.pending);
        assert_eq!(
            runlist.complete_patch(|| panic!("completed runlist resubmitted")),
            Ok(())
        );
    }

    #[test]
    fn vf_free_only_recovers_runlists_referencing_the_object() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        let client = VfClient { gfid: G1, handle: 1, device: 2, ..vf.clients[0] };
        vf.channels[0] = VfChannel { client: 1, handle: 3, runlist: 1, ..vf.channels[0] };
        vf.channels[1] = VfChannel { client: 1, handle: 4, runlist: 2, ..vf.channels[1] };
        vf.channels[2] = VfChannel { client: 5, handle: 3, runlist: 3, ..vf.channels[2] };
        assert_eq!(vf.runlists_for_free(client, 3), 1 << 1);
        assert_eq!(vf.runlists_for_free(client, 1), (1 << 1) | (1 << 2));
        assert_eq!(vf.runlists_for_free(client, 8), 0);
    }

    #[test]
    fn root_free_timeout_requires_confirmation() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.clients[0] = VfClient { gfid: G1, handle: 1, device: 2, ..vf.clients[0] };
        assert_eq!(vf.confirm_free(0, 1, Err((ETIMEDOUT, false))), status::TIMEOUT);
        assert_eq!(vf.active_client(G1, 1), Ok(0));
        assert_eq!(vf.confirm_free(0, 1, Ok(status::INVALID_CLIENT.0)), status::INVALID_CLIENT);
        assert_eq!(vf.confirm_free(0, 1, Ok(status::TIMEOUT.0)), status::TIMEOUT);
        assert_eq!(vf.active_client(G1, 1), Err(status::INVALID_STATE));
        assert_eq!(vf.confirm_free(0, 1, Ok(status::INVALID_CLIENT.0)), NvStatus::OK);
    }

    #[test]
    fn temporary_vas_handle_stays_reserved_until_free_is_confirmed() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        let owner = &mut vf.clients[0];
        owner.handle = 1;
        owner.device = 2;
        let handle = VF_TEMPORARY_VAS_HANDLE;
        assert_eq!(owner.record_temporary_vas_alloc(2, Err((ETIMEDOUT, false))), Err(status::TIMEOUT));
        assert!(!owner.temporary_vas.tracked());
        assert_eq!(owner.record_temporary_vas_alloc(2, Err((ETIMEDOUT, true))), Err(status::TIMEOUT));
        assert_eq!(owner.temporary_vas.parent, 2);
        assert_eq!(owner.free_status(handle, Ok(status::INVALID_OBJECT_HANDLE.0), false), NvStatus::OK);
        assert!(!owner.temporary_vas.tracked());

        assert_eq!(owner.record_temporary_vas_alloc(2, Ok(0)), Ok(handle));
        assert_eq!(owner.free_status(handle, Err((ETIMEDOUT, false)), false), status::TIMEOUT);
        assert_eq!(owner.free_status(handle, Ok(status::INVALID_OBJECT_HANDLE.0), false), status::INVALID_OBJECT_HANDLE);
        assert_eq!(owner.free_status(handle, Ok(status::TIMEOUT.0), false), status::TIMEOUT);
        assert!(owner.temporary_vas.tracked());
        assert_eq!(owner.free_status(handle, Ok(status::INVALID_OBJECT_HANDLE.0), false), NvStatus::OK);
        assert!(!owner.temporary_vas.tracked());

        for ancestor in [owner.handle, owner.device] {
            assert_eq!(owner.record_temporary_vas_alloc(2, Ok(0)), Ok(handle));
            assert_eq!(owner.free_status(ancestor, Ok(0), false), NvStatus::OK);
            assert!(!owner.temporary_vas.tracked());
        }
    }

    #[test]
    fn guest_retirement_completes_when_unconfirmed_root_free_already_executed() {
        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [(0, &[][..]), (status::INVALID_CLIENT.0, &[][..])];
        crate::ga10x_gsp::with_test_function_replies(func::FREE, &replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let vf = &mut ga10x::get(gpu_id).unwrap().vf;
                vf.slots[gfid] = ready_slot();
                assert_eq!(vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));

                let mut request = [0; 16];
                wr32(&mut request, 0, client);
                wr32(&mut request, 8, client);
                assert_eq!(
                    forward_escape_gfid(gpu_id, Some(gfid), 0x29, &mut request, &mut []),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                assert!(ga10x::get(gpu_id).unwrap().vf.owns_client_handle(client));
                assert!(retire_vf_guest_session(gpu_id, gfid));
                assert!(!ga10x::get(gpu_id).unwrap().vf.owns_client_handle(client));
            });
        });
    }

    #[test]
    fn a_vf_reservation_already_cleared_can_finish_retirement() {
        crate::ga10x_gsp::with_test_function_replies(func::FREE, &[], |gsp| {
            ga10x::with_test_control_gpu(7, gsp, || {
                let retired = VfReservation(AtomicU32::new(VF_RESERVATION_RETIRED));
                assert!(unprovision_vf_vmmu(7, G1, &retired));
            });
        });
    }

    #[test]
    fn root_allocation_lost_reply_reserves_the_handle_until_free() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        assert_eq!(vf.record_client_alloc(0, G1, 9, 9, Err((ETIMEDOUT, false))), Err(status::TIMEOUT));
        assert!(!vf.owns_client_handle(9));

        assert_eq!(vf.record_client_alloc(0, G1, 9, 9, Err((ETIMEDOUT, true))), Err(status::TIMEOUT));
        assert_eq!(vf.client(G1, 9), Some(0));
        assert!(vf.owns_client_handle(9));
        assert_eq!(vf.active_client(G1, 9), Err(status::INVALID_STATE));
        assert_eq!(vf.client(G2, 9), None);
        assert_eq!(vf.confirm_free(0, 9, Ok(status::INVALID_CLIENT.0)), NvStatus::OK);
    }

    #[test]
    fn vf_client_reserves_one_device_until_confirmed_free() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        let owner = &mut vf.clients[0];
        owner.handle = 1;
        assert_eq!(owner.check_device_alloc(2), Ok(()));
        assert_eq!(owner.record_device_alloc(1, 2, Err((ETIMEDOUT, false))), status::TIMEOUT);
        assert!(owner.is_active());
        assert_eq!(owner.check_device_alloc(3), Ok(()));
        assert_eq!(owner.record_device_alloc(1, 2, Err((ETIMEDOUT, true))), status::TIMEOUT);
        assert!(!owner.is_active());
        assert_eq!(owner.check_device_alloc(3), Err(status::INSUFFICIENT_RESOURCES));
        assert_eq!(owner.free_status(2, Ok(status::INVALID_OBJECT_HANDLE.0), false), NvStatus::OK);
        assert!(owner.is_active());
        assert_eq!(owner.check_device_alloc(2), Ok(()));
        assert_eq!(owner.record_device_alloc(1, 2, Ok(0)), NvStatus::OK);
        assert_eq!(owner.check_device_alloc(2), Err(status::INSERT_DUPLICATE_NAME));
        assert_eq!(owner.check_device_alloc(3), Err(status::INSUFFICIENT_RESOURCES));
        assert_eq!(owner.device, 2);
    }

    #[test]
    fn second_device_allocation_never_reaches_firmware() {
        let (gpu_id, gfid, client) = (7, G1, 9);
        crate::ga10x_gsp::with_test_function_replies(func::GSP_RM_ALLOC, &[], |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let vf = &mut ga10x::get(gpu_id).unwrap().vf;
                vf.slots[gfid] = ready_slot();
                assert_eq!(vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                assert_eq!(vf.clients[0].record_device_alloc(client, 2, Ok(0)), NvStatus::OK);

                let mut request = [0; 32];
                wr32(&mut request, 0, client);
                wr32(&mut request, 4, client);
                wr32(&mut request, 8, 3);
                wr32(&mut request, 12, 0x80);
                assert_eq!(
                    forward_escape_gfid(gpu_id, Some(gfid), 0x2b, &mut request, &mut []),
                    Some(VfEscapeOutcome::Complete(status::INSUFFICIENT_RESOURCES))
                );
                assert_eq!(ga10x::get(gpu_id).unwrap().vf.clients[0].device, 2);
            });
        });
    }

    #[test]
    fn generic_vf_allocation_recognizes_all_rm_gpfifo_classes() {
        assert!(is_gpfifo_class(0xc76f));
        assert!(is_gpfifo_class(0xcb6f));
        assert!(!is_gpfifo_class(0xa06c));
    }

    #[test]
    fn two_vfs_use_the_same_guest_handles_in_separate_firmware_clients() {
        use crate::ga10x_gsp::test_sent_payload_word as sent;
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const DEVICE: u32 = 0xcaf0_0001;
        const UPDATE_CHANNEL_INFO: u32 = 0x2080_1116;
        let (fw1, fw2) = (0xc1d0_0000, 0xc1d0_0001);
        let mut control_reply = [0; RM_CONTROL_HEADER_BYTES + 32];
        wr32(&mut control_reply, 0x10, 32);
        wr32(&mut control_reply, RM_CONTROL_HEADER_BYTES, fw2);
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 120];
        let device_reply = |share: u32| {
            let mut reply = [0; RM_ALLOC_HEADER_BYTES + 56];
            wr32(&mut reply, RM_ALLOC_HEADER_BYTES + 4, share);
            reply
        };
        let device = device_reply(fw2);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &alloc_reply[..]),
            (func::GSP_RM_ALLOC, 0, &alloc_reply[..]),
            (func::GSP_RM_ALLOC, 0, &device[..]),
            (func::GSP_RM_CONTROL, 0, &control_reply[..]),
            (func::DUP_OBJECT, 0, &[0; 0x1c][..]),
            (func::FREE, 0, &[0; 16][..]),
        ];
        let escape = |gfid, code, top: &mut [u8], params: &mut [u8]| {
            forward_escape_gfid(GPU, Some(gfid), code, top, params)
        };
        let alloc = |client, parent, object, class| {
            let mut top = [0; 0x30];
            for (off, value) in [(0, client), (4, parent), (8, object), (12, class)] {
                wr32(&mut top, off, value);
            }
            top
        };
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.slots[G2] = ready_slot();
                for gfid in [G1, G2] {
                    let mut top = alloc(ROOT, 0, ROOT, 0x41);
                    assert_eq!(escape(gfid, 0x2b, &mut top, &mut []), Some(VfEscapeOutcome::Complete(NvStatus::OK)));
                    assert_eq!(rd32(&top, 0), ROOT);
                }
                let mut top = alloc(ROOT, ROOT, DEVICE, 0x80);
                let mut device = [0; 56];
                wr32(&mut device, 4, ROOT);
                assert_eq!(escape(G2, 0x2b, &mut top, &mut device), Some(VfEscapeOutcome::Complete(NvStatus::OK)));
                assert_eq!((rd32(&top, 0), rd32(&top, 4), rd32(&device, 4)), (ROOT, ROOT, ROOT));
                let mut top = [0; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, UPDATE_CHANNEL_INFO)] {
                    wr32(&mut top, off, value);
                }
                let channel = VfChannels::partition(G2).start;
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.channels[channel] = VfChannel { gfid: G2, client: fw2, handle: 0xcaf0_0030, ..gpu.vf.channels[channel] };
                let mut info = [0; 32];
                wr32(&mut info, 0, ROOT);
                wr32(&mut info, 4, 0xcaf0_0030);
                assert_eq!(
                    escape(G2, 0x2a, &mut top, &mut info),
                    Some(VfEscapeOutcome::Complete(status::INVALID_ADDRESS))
                );
                assert_eq!((rd32(&top, 0), rd32(&info, 0)), (ROOT, ROOT));
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.channels[channel].client = 0;
                gpu.vf.slots[G2].control_publication = None;

                let mut dup = [0; 0x1c];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, 0xcaf0_0010), (12, ROOT), (16, DEVICE)] {
                    wr32(&mut dup, off, value);
                }
                assert_eq!(escape(G2, 0x34, &mut dup, &mut []), Some(VfEscapeOutcome::Complete(NvStatus::OK)));
                assert_eq!((rd32(&dup, 0), rd32(&dup, 12)), (ROOT, ROOT));

                let mut foreign = alloc(ROOT, ROOT, 0xcaf0_0002, 0x80);
                let mut share = [0; 56];
                wr32(&mut share, 4, 0x1234);
                assert_eq!(
                    escape(G1, 0x2b, &mut foreign, &mut share),
                    Some(VfEscapeOutcome::Complete(status::INVALID_CLIENT))
                );
                assert_eq!(rd32(&share, 4), 0x1234);

                let mut free = [0; 0x10];
                for off in [0, 4, 8] {
                    wr32(&mut free, off, ROOT);
                }
                assert_eq!(escape(G1, 0x29, &mut free, &mut []), Some(VfEscapeOutcome::Complete(NvStatus::OK)));
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.firmware_client(G1, ROOT), Err(status::INVALID_CLIENT));
                assert_eq!(gpu.vf.firmware_client(G2, ROOT), Ok(fw2));
                let node = unsafe { &*rmapi.node };
                assert!(!node.server.client_exists(fw1) && node.server.client_exists(fw2));
            });
            for (index, client) in [(0, fw1), (1, fw2), (2, fw2)] {
                assert_eq!(sent(gsp, index, 0), client);
            }
            assert_eq!(sent(gsp, 2, RM_ALLOC_HEADER_BYTES + 4), fw2);
            assert_eq!((sent(gsp, 3, 0), sent(gsp, 3, RM_CONTROL_HEADER_BYTES)), (fw2, fw2));
            assert_eq!((sent(gsp, 4, 0), sent(gsp, 4, 12)), (fw2, fw2));
            assert_eq!((sent(gsp, 5, 0), sent(gsp, 5, 8)), (fw1, fw1));
        });
    }

    #[test]
    fn guest_handle_translation_covers_initialize_ctx_and_never_leaves_partial_rewrites() {
        use crate::ga10x_gsp::test_sent_payload_word as sent;
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0002;
        let fw = 0xc1d0_0000;
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 120];
        let mut control_reply = [0; RM_CONTROL_HEADER_BYTES + 0x38];
        wr32(&mut control_reply, 0x10, 0x38);
        wr32(&mut control_reply, RM_CONTROL_HEADER_BYTES + 4, fw);
        wr32(&mut control_reply, RM_CONTROL_HEADER_BYTES + 0x0c, fw);
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::GSP_RM_CONTROL, 0, &control_reply[..])];
        let top = |words: &[(usize, u32)]| {
            let mut top = [0; 0x30];
            for &(off, value) in words {
                wr32(&mut top, off, value);
            }
            top
        };
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.golden_done = true;
                let mut root = top(&[(0, ROOT), (4, 0), (8, ROOT), (12, 0x41)]);
                assert_eq!(forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []), Some(VfEscapeOutcome::Complete(NvStatus::OK)));

                let mut control = top(&[(0, ROOT), (4, SUBDEVICE), (8, CTRL_CMD_GPU_INITIALIZE_CTX)]);
                let mut params = [0; 0x38];
                wr32(&mut params, 4, ROOT);
                wr32(&mut params, 0x0c, ROOT);
                assert_eq!(forward_escape_gfid(GPU, Some(G1), 0x2a, &mut control, &mut params), Some(VfEscapeOutcome::Complete(NvStatus::OK)));
                assert_eq!((rd32(&control, 0), rd32(&params, 4), rd32(&params, 0x0c)), (ROOT, ROOT, ROOT));

                let mut dup = top(&[(0, ROOT), (4, ROOT), (8, 0xcaf0_0010), (12, 0x9999), (16, SUBDEVICE)]);
                let before = dup;
                assert_eq!(forward_escape_gfid(GPU, Some(G1), 0x34, &mut dup, &mut []), Some(VfEscapeOutcome::Complete(status::INVALID_CLIENT)));
                assert_eq!(dup[..0x18], before[..0x18]);

                let mut free = top(&[(0, ROOT), (4, ROOT), (8, fw)]);
                assert_eq!(forward_escape_gfid(GPU, Some(G1), 0x29, &mut free, &mut []), Some(VfEscapeOutcome::Complete(status::INVALID_OBJECT_HANDLE)));
                assert_eq!((rd32(&free, 0), rd32(&free, 8)), (ROOT, fw));
                assert_eq!(ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT), Ok(fw));
            });
            assert_eq!((sent(gsp, 0, 0), sent(gsp, 1, 0)), (fw, fw));
            assert_eq!((sent(gsp, 1, RM_CONTROL_HEADER_BYTES + 4), sent(gsp, 1, RM_CONTROL_HEADER_BYTES + 0x0c)), (fw, fw));
        });
    }

    #[test]
    fn a_vf_context_control_reaches_firmware_only_after_the_golden_context() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0002;
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 120];
        let mut ce_method_buffer = [0; RM_CONTROL_HEADER_BYTES + 4];
        wr32(&mut ce_method_buffer, 0x10, 4);
        wr32(&mut ce_method_buffer, RM_CONTROL_HEADER_BYTES, 0x1000);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0, &ce_method_buffer[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                for cmd in [CTRL_CMD_GPU_PROMOTE_CTX, CTRL_CMD_GPU_INITIALIZE_CTX] {
                    let mut control = [0; 0x30];
                    for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, cmd)] {
                        wr32(&mut control, off, value);
                    }
                    let mut params = [0; 0x38];
                    assert_eq!(
                        forward_escape_gfid(GPU, Some(G1), 0x2a, &mut control, &mut params),
                        Some(VfEscapeOutcome::Complete(status::NO_MEMORY))
                    );
                }
                assert!(!ga10x::get(GPU).unwrap().golden_done);
            });
        });
    }

    #[test]
    fn vf_context_control_retries_held_unpromoted_golden_cleanup_before_fecs_policy() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0002;
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 120];
        let mut ce_method_buffer = [0; RM_CONTROL_HEADER_BYTES + 4];
        wr32(&mut ce_method_buffer, 0x10, 4);
        wr32(&mut ce_method_buffer, RM_CONTROL_HEADER_BYTES, 0x1000);
        let free_ok = [0u8; 20];
        let replies = [
            (func::GSP_RM_ALLOC, 0, &alloc_reply[..]),
            // First retry: GOLD_CLIENT FREE times out -> held stays true, FECS backing stays intact.
            (func::FREE, status::TIMEOUT.0, &[][..]),
            // Second retry: GOLD_CLIENT FREE succeeds -> held clears, unused FECS buffer dropped,
            // then capture queries CE method buffer size and fails with NO_MEMORY on test GPU without VRAM heap.
            (func::FREE, 0, &free_ok[..]),
            (func::GSP_RM_CONTROL, 0, &ce_method_buffer[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.gr_global_pa[9] = 0x4000_0000;
                gpu.gr_global_size[9] = 0x20000;
                gpu.golden_done = false;
                gpu.golden_held.held = true;
                gpu.golden_fecs_promoted = false;
                let mut root = [0; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );

                // First context control retries GOLD_CLIENT FREE; on timeout, backing stays intact.
                let mut control = [0; 0x30];
                for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, CTRL_CMD_GPU_PROMOTE_CTX)] {
                    wr32(&mut control, off, value);
                }
                let mut params = [0; 0x38];
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut control, &mut params),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert!(gpu.golden_held.held);
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);

                // Second context control completes held cleanup and drops unused FECS_EVENT before capture.
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut control, &mut params),
                    Some(VfEscapeOutcome::Complete(status::NO_MEMORY))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert!(!gpu.golden_held.held);
                assert_eq!(gpu.gr_global_pa[9], 0);
                assert_eq!(gpu.gr_global_size[9], 0);

                // Incompatible promoted state is still rejected immediately without freeing backing.
                gpu.gr_global_pa[9] = 0x4000_0000;
                gpu.gr_global_size[9] = 0x20000;
                gpu.golden_fecs_promoted = true;
                gpu.golden_held.held = true;
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut control, &mut params),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert!(gpu.golden_held.held);
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);
            });
        });
    }

    #[test]
    fn the_interrupt_table_fallback_keeps_the_vf_notifier_engines_with_invalid_vectors() {
        const GPU: u32 = 7;
        let refused = [(func::GSP_RM_CONTROL, NvStatus::NOT_SUPPORTED.0, &[][..]); 3];
        crate::ga10x_gsp::with_test_rpc_replies(&refused, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let mut sd = [0; 0x12648 + 0x40];
                wr32(&mut sd, 0x1580, 2);
                for (k, (engine, tag)) in [(1, 0x10), (0x14, 0x11)].into_iter().enumerate() {
                    wr32(&mut sd, 0x1584 + k * 8, engine);
                    wr32(&mut sd, 0x1588 + k * 8, tag);
                }
                populate_vgpu_intr_tables_from_kernel(ga10x::get(GPU).unwrap(), 1, 2, &mut sd, 2);
                assert_eq!(rd32(&sd, 0x1580), 2);
                for (k, engine) in [1, 0x14].into_iter().enumerate() {
                    assert_eq!((rd32(&sd, 0x1584 + k * 8), rd32(&sd, 0x1588 + k * 8)), (engine, u32::MAX));
                }
            });
        });
    }

    #[test]
    fn control_pending_publication_fences_new_channel_control() {
        const GPU: u32 = 7;
        const GFID: Gfid = G1;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let vf = &mut ga10x::get(GPU).unwrap().vf;
                vf.clients[0] = VfClient { gfid: GFID, handle: 1, guest: 1, ..vf.clients[0] };
                let slot = &mut vf.slots[GFID];
                *slot = ready_slot();
                slot.control_publication = Some((1, 4));

                let mut top = [0; 0x20];
                wr32(&mut top, 0, 1);
                wr32(&mut top, 4, 4);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(GFID), 0x2a, &mut top, &mut []),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                assert_eq!(complete_vf_control_publication(GPU, GFID), Err(ENODEV));
                let slot = ga10x::get(GPU).unwrap().vf.slots[GFID];
                assert_eq!(slot.control_publication, Some((1, 4)));
            });
        });
    }

    #[test]
    fn reused_tsg_handle_waits_for_its_channel_subtree_to_retire() {
        let replies = [
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::STATE_IN_USE.0, &[][..]),
            (func::FREE, status::INVALID_OBJECT_HANDLE.0, &[][..]),
            (func::GSP_RM_CONTROL, status::NOT_SUPPORTED.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(7, gsp, || {
                let gpu = ga10x::get(7).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient { gfid: G1, handle: 1, device: 2, ..gpu.vf.clients[0] };
                gpu.vf.channels[0] = VfChannel {
                    gfid: G1, client: 1, handle: 4, parent: 3, ..gpu.vf.channels[0]
                };
                gpu.vf.channels[1] = VfChannel {
                    gfid: G1, client: 1, handle: 5, parent: 2, guest_chid: 1, ..gpu.vf.channels[1]
                };
                gpu.objs.record_test_tsg(1, 2, 3);
                assert_eq!(free_vf_object(gpu, 0, 2, 3), status::TIMEOUT);
                assert_eq!(gpu.vf.channels[0].check_live(&gpu.objs), Err(status::INVALID_STATE));
                assert_eq!(forward_vf_alloc(gpu, 0, 9, 3, 0xa06c, &mut []), status::INSERT_DUPLICATE_NAME);
                assert_eq!(forward_vf_alloc(gpu, 0, 2, 3, 0xa06c, &mut []), status::STATE_IN_USE);
                assert!(gpu.objs.vf_tsg_free_pending(1, 3));
                assert_eq!(gpu.vf.channels[0].client, 1);

                // The firmware confirms that the old subtree is absent before the next ALLOC path.
                assert_eq!(forward_vf_alloc(gpu, 0, 2, 3, 0xa06c, &mut []), status::NOT_SUPPORTED);
                assert!(!gpu.objs.vf_tsg_free_pending(1, 3));
                assert_eq!(gpu.vf.channels[0].client, 0);
                assert_eq!(gpu.vf.channels[1].client, 1);
            });
        });
    }

    #[test]
    fn unconfirmed_channel_and_device_frees_fence_only_owned_channels() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = ready_slot();
        vf.clients[0] = VfClient { gfid: G1, handle: 1, device: 2, ..vf.clients[0] };
        vf.channels[0] = VfChannel { gfid: G1, client: 1, handle: 3, ..vf.channels[0] };
        vf.channels[1] = VfChannel { gfid: G1, client: 1, handle: 4, guest_chid: 1, ..vf.channels[1] };
        assert!(vf.channel_for_token(G1, 0).is_some());
        assert_eq!(vf.confirm_free(0, 3, Ok(status::TIMEOUT.0)), status::TIMEOUT);
        assert!(vf.channel_for_token(G1, 0).is_none());
        assert!(vf.channel_for_token(G1, 1).is_some());
        assert_eq!(vf.confirm_free(0, 3, Ok(status::INVALID_OBJECT_HANDLE.0)), NvStatus::OK);
        assert_eq!(vf.confirm_free(0, 2, Err((EIO, true))), status::INVALID_STATE);
        assert!(vf.channel_for_token(G1, 1).is_none());
        assert_eq!(vf.active_client(G1, 1), Err(status::INVALID_STATE));
        assert_eq!(vf.confirm_free(0, 2, Ok(status::INVALID_OBJECT_HANDLE.0)), NvStatus::OK);
    }

    #[test]
    fn a_vf_work_submit_token_names_the_channel_the_doorbell_looks_up() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        vf.slots[G1] = ready_slot();
        vf.clients[0] = VfClient { gfid: G1, handle: 1, ..vf.clients[0] };
        let ch = VfChannel { gfid: G1, client: 1, handle: 3, runlist: 2, chid: PF_CHIDS + 5, guest_chid: 5, ..vf.channels[0] };
        vf.channels[0] = ch;
        assert_eq!(ch.work_submit_token(), 0x2_0005);
        assert_eq!(vf.channel_for_token(G1, ch.work_submit_token()).map(|i| vf.channels[i].handle), Some(3));
        let mut p = [0u8; 4];
        assert_eq!(VfParams(&mut p).put_u32(0, ch.work_submit_token()), Ok(()));
        assert_eq!(rd32(&p, 0), 0x2_0005);
        assert_eq!(VfParams(&mut p[..3]).put_u32(0, 1), Err(status::INVALID_PARAM_STRUCT));
    }

    #[test]
    fn a_zombie_subcontext_pdb_is_accepted_inside_the_vf_framebuffer() {
        let slot = ready_slot();
        let mut p = [0u8; 24];
        assert_eq!(check_vf_zombie_subctx_pdb(slot, &VfParams(&mut p)), Err(NvStatus::INVALID_ARGUMENT));
        wr64(&mut p, 8, 0x1000);
        wr32(&mut p, 0x10, 1);
        wr64(&mut p, 0, 0x8_0000_0000);
        assert_eq!(check_vf_zombie_subctx_pdb(slot, &VfParams(&mut p)), Ok(()));
        wr32(&mut p, 0x10, 2);
        assert_eq!(check_vf_zombie_subctx_pdb(slot, &VfParams(&mut p)), Err(status::INVALID_ADDRESS));
        wr64(&mut p, 0, 0x1000);
        assert_eq!(check_vf_zombie_subctx_pdb(slot, &VfParams(&mut p)), Ok(()));
        assert_eq!(check_vf_zombie_subctx_pdb(slot, &VfParams(&mut p[..16])), Err(status::INVALID_PARAM_STRUCT));
    }

    #[test]
    fn context_and_pde_controls_translate_framebuffer_and_pass_system_memory_through() {
        let slot = ready_slot();
        let mut init = [0; 0x38];
        wr32(&mut init, 0x20, 1);
        wr64(&mut init, 0x18, 0x1234_5000);
        wr64(&mut init, 0x30, 0x1000);
        assert_eq!(translate_context_control(slot, CTRL_CMD_GPU_INITIALIZE_CTX, &mut VfParams(&mut init)), Ok(()));
        assert_eq!(rd64(&init, 0x18), 0x1234_5000);
        wr32(&mut init, 0x20, 4);
        wr64(&mut init, 0x18, 0);
        assert_eq!(translate_context_control(slot, CTRL_CMD_GPU_INITIALIZE_CTX, &mut VfParams(&mut init)), Ok(()));
        assert_eq!(rd64(&init, 0x18), slot.base);

        let mut promote = [0; 0x30 + 2 * 32];
        wr32(&mut promote, 0x28, 2);
        wr64(&mut promote, 0x30, 0x1000);
        wr64(&mut promote, 0x30 + 16, 0x1000);
        wr64(&mut promote, 0x30 + 32, 0x5678_9000);
        wr64(&mut promote, 0x30 + 32 + 16, 0x1000);
        wr32(&mut promote, 0x30 + 32 + 24, 2);
        assert_eq!(translate_context_control(slot, CTRL_CMD_GPU_PROMOTE_CTX, &mut VfParams(&mut promote)), Ok(()));
        assert_eq!((rd64(&promote, 0x30), rd64(&promote, 0x30 + 32)), (slot.base + 0x1000, 0x5678_9000));
        wr64(&mut promote, 0x30, 0x1000);
        assert_eq!(
            translate_context_control(slot, CTRL_CMD_GPU_PROMOTE_CTX, &mut VfParams(&mut promote[..0x50])),
            Err(status::INVALID_PARAM_STRUCT)
        );

        let mut pdes = [0; COPY_PDES_BYTES];
        let mut levels = [(0, 0, 0); COPY_PDE_LEVELS];
        wr32(&mut pdes, 0x20, 7);
        assert_eq!(
            translate_reserved_pdes(slot, &mut pdes, &mut levels),
            Err(status::INVALID_PARAM_STRUCT)
        );
        wr32(&mut pdes, 0x20, 1);
        wr64(&mut pdes, 0x28, 0x9abc_d000);
        wr64(&mut pdes, 0x30, 0x1000);
        wr32(&mut pdes, 0x38, 2);
        assert_eq!(translate_reserved_pdes(slot, &mut pdes, &mut levels), Ok(()));
        assert_eq!(rd64(&pdes, 0x28), 0x9abc_d000);
        assert_eq!(levels[0], (0, 0, 0));
        wr32(&mut pdes, 0x38, 1);
        wr64(&mut pdes, 0x28, slot.bytes);
        assert_eq!(
            translate_reserved_pdes(slot, &mut pdes, &mut levels),
            Err(status::INVALID_ADDRESS)
        );
        wr64(&mut pdes, 0x28, 0x1000);
        pdes[0x3c] = 29;
        assert_eq!(translate_reserved_pdes(slot, &mut pdes, &mut levels), Ok(()));
        assert_eq!(rd64(&pdes, 0x28), slot.base + 0x1000);
        assert_eq!(levels[0], (slot.base + 0x1000, 0x1000, 29));
        assert!(levels[1..].iter().all(|level| *level == (0, 0, 0)));
    }

    #[test]
    fn reserved_pde_tracking_accepts_existing_handles_when_full() {
        let empty: GspVaSpace = unsafe { core::mem::zeroed() };
        let entry = GspVaSpace { client: 1, handle: 2, ..empty };
        assert_eq!(VfSession::tracking_index(&[entry, empty], 1, 3), Some(1));
        assert_eq!(VfSession::tracking_index(&[entry], 1, 3), None);
        assert_eq!(VfSession::tracking_index(&[entry], 1, 2), Some(0));
    }

    #[test]
    fn unconfirmed_pde_copy_reuses_only_the_original_request_and_anchors() {
        let mut pending: PendingPdeCopy = unsafe { core::mem::zeroed() };
        let request = [0; COPY_PDES_BYTES];
        assert_eq!(pending.retry_entries(1, 2, 2, &request), Ok(None));

        pending.record(1, 2, 2, &request, [0, 0, 0x201]);
        assert!(pending.active());
        assert!(!pending.permits_guest_free(1));
        assert!(pending.permits_guest_free(4));
        assert_eq!(pending.retry_entries(1, 2, 2, &request), Ok(Some([0, 0, 0x201])));
        assert_eq!(pending.retry_entries(1, 2, 3, &request), Err(status::INVALID_STATE));
        let mut other_request = request;
        other_request[0x18] = 1;
        assert_eq!(pending.retry_entries(1, 2, 2, &other_request), Err(status::INVALID_STATE));
        pending.clear();
        assert!(pending.permits_guest_free(1));
        assert_eq!(pending.retry_entries(1, 2, 2, &other_request), Ok(None));
    }

    #[test]
    fn failed_pramin_access_keeps_an_idle_vf_pde_copy_unconfirmed() {
        for (read_error_at, write_error) in [(u32::MAX, EIO), (1, 0)] {
            let (gpu_id, gfid, client) = (7, G1, 9);
            let slot = ready_slot();
            let pde = (slot.base >> 4) | VIDEO_APERTURE;
            let mut pramin = ga10x_mem::PraminFixture { pde, write_error, read_error_at, ..ga10x_mem::PraminFixture::default() };
            let mut request = [0; COPY_PDES_BYTES];
            wr32(&mut request, 0x20, 1);
            wr64(&mut request, 0x30, 8);
            wr32(&mut request, 0x38, 1);
            request[0x3c] = 29;
            let replies = [(0, &[0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES][..])];
            crate::ga10x_gsp::with_test_function_replies(func::GSP_RM_CONTROL, &replies, |gsp| {
                ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let gpu = ga10x::get(gpu_id).unwrap();
                    gpu.mem.regs = Regs((&raw mut pramin).cast());
                    gpu.vf.slots[gfid] = slot;
                    assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                    assert_eq!(forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 3, &mut VfParams(&mut request)), status::BUSY_RETRY);
                    let pending = &gpu.vf.pending_pde_copies[gfid];
                    assert!(pending.active() && pending.confirmed && !pending.published);
                    assert_eq!(gpu.vf.slots[gfid].pdb_flush_pending, write_error != 0);
                    assert_eq!(pramin.pde, pde);
                    assert_eq!(pramin.writes, 0);
                    assert_eq!(complete_vf_pending_page_updates(gpu, gfid), Err(status::INVALID_STATE));

                });
            });
        }
    }

    #[test]
    fn a_published_copy_whose_owner_free_is_refused_answers_its_retry_without_firmware() {
        let (gpu_id, gfid, client) = (7, G1, 9);
        let slot = ready_slot();
        let pde = (slot.base >> 4) | VIDEO_APERTURE;
        let mut pramin = ga10x_mem::PraminFixture { pde, write_error: EIO, read_error_at: u32::MAX, ..ga10x_mem::PraminFixture::default() };
        let mut request = [0; COPY_PDES_BYTES];
        wr32(&mut request, 0x20, 1);
        wr64(&mut request, 0x30, 8);
        wr32(&mut request, 0x38, 1);
        request[0x3c] = 29;
        let control = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        let replies = [(func::GSP_RM_CONTROL, 0, &control[..]), (func::FREE, status::INVALID_STATE.0, &[][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                let mut first = request;
                assert_eq!(forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 3, &mut VfParams(&mut first)), status::BUSY_RETRY);
                unsafe { (*gpu.mem.regs.0.cast::<ga10x_mem::PraminFixture>()).write_error = 0 };

                // The owner's FREE publishes the accepted copy, then firmware refuses the FREE.
                assert_eq!(free_vf_object_settling_copy(gpu, gfid, slot, 0, client, 3), status::INVALID_STATE);
                let pending = &gpu.vf.pending_pde_copies[gfid];
                assert!(pending.active() && pending.confirmed && pending.published);
                let writes = unsafe { (*gpu.mem.regs.0.cast::<ga10x_mem::PraminFixture>()).writes };

                // The identical retry is answered from the saved reply: no firmware request, no second publication.
                let mut retry = request;
                assert_eq!(forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 3, &mut VfParams(&mut retry)), NvStatus::OK);
                assert_eq!(unsafe { (*gpu.mem.regs.0.cast::<ga10x_mem::PraminFixture>()).writes }, writes);
                assert!(!gpu.vf.pending_pde_copies[gfid].active());
            });
        });
    }

    #[test]
    fn reserved_pde_copy_refuses_an_address_space_a_channel_runs_on() {
        let (gpu_id, client) = (7, 9);
        let slot = ready_slot();
        let root = slot.base + 0x1000;
        let mut pramin = ga10x_mem::PraminFixture { pde: 0x1000, read_error_at: u32::MAX, ..ga10x_mem::PraminFixture::default() };
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                gpu.vf.slots[G1] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, G1, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = 2;
                let space = GspVaSpace { client, pde3: root, gfid: G1, ..gpu.vf.va_spaces[0] };
                gpu.vf.va_spaces[0] = GspVaSpace { handle: 5, ..space };
                gpu.vf.device_default_vas[0] = GspVaSpace { handle: 2, ..space };
                let instance = VfChannelBacking { gpa: 0, spa: slot.base - 0x200, bytes: VF_CHANNEL_INSTANCE_BYTES };
                gpu.vf.channels[0] = VfChannel { gfid: G1, client, handle: 4, instance, ..gpu.vf.channels[0] };
                let mut request = [0; COPY_PDES_BYTES];
                for object in [5, 0] {
                    assert_eq!(forward_vf_copy_server_reserved_pdes(gpu, 0, slot, object, &mut VfParams(&mut request)), status::STATE_IN_USE);
                }
                assert!(!gpu.vf.pending_pde_copies[G1].active());
            });
        });
    }

    #[test]
    fn a_copy_that_timed_out_after_dispatch_is_fenced_and_reports_busy_retry() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};

        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &[0; RM_ALLOC_HEADER_BYTES + 56][..]),
            (func::GSP_RM_CONTROL, status::TIMEOUT.0, &[0; RM_CONTROL_HEADER_BYTES][..]),
            (func::FREE, 0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = 2;
                let mut request = [0; COPY_PDES_BYTES];
                let status = forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request));
                assert_eq!(status, status::BUSY_RETRY);
                let pending = &gpu.vf.pending_pde_copies[gfid];
                assert!(pending.active() && !pending.confirmed && !pending.published);
            });
        });
    }

    #[test]
    fn an_explicit_copy_with_no_levels_that_timed_out_after_dispatch_is_fenced() {
        use nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;

        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [(func::GSP_RM_CONTROL, status::TIMEOUT.0, &[0; RM_CONTROL_HEADER_BYTES][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                let mut request = [0; COPY_PDES_BYTES];
                let status = forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 3, &mut VfParams(&mut request));
                assert_eq!(status, status::BUSY_RETRY);
                let pending = &gpu.vf.pending_pde_copies[gfid];
                assert!(pending.active() && !pending.confirmed && !pending.published);
                gpu.vf.pending_pde_copies[gfid].clear();
            });
        });
    }

    #[test]
    fn a_retry_of_an_unconfirmed_copy_that_fails_before_dispatch_reports_busy_retry() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};

        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &[0; RM_ALLOC_HEADER_BYTES + 56][..]),
            (func::GSP_RM_CONTROL, status::TIMEOUT.0, &[0; RM_CONTROL_HEADER_BYTES][..]),
            (func::FREE, status::INVALID_STATE.0, &[][..]),
            (func::FREE, status::INVALID_STATE.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = 2;
                let mut request = [0; COPY_PDES_BYTES];
                assert_eq!(
                    forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request)),
                    status::BUSY_RETRY
                );
                assert!(gpu.vf.clients[0].temporary_vas.tracked());
                assert_eq!(
                    forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request)),
                    status::BUSY_RETRY
                );
                let pending = &gpu.vf.pending_pde_copies[gfid];
                assert!(pending.active() && !pending.confirmed && !pending.published);
            });
        });
    }

    #[test]
    fn a_retry_of_an_unconfirmed_copy_that_fails_in_preparation_reports_busy_retry() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};

        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &[0; RM_ALLOC_HEADER_BYTES + 56][..]),
            (func::GSP_RM_CONTROL, status::TIMEOUT.0, &[0; RM_CONTROL_HEADER_BYTES][..]),
            (func::FREE, 0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = 2;
                let mut request = [0; COPY_PDES_BYTES];
                assert_eq!(
                    forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request)),
                    status::BUSY_RETRY
                );
                gpu.vf.clients[0].device = 0;
                assert_eq!(
                    forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request)),
                    status::BUSY_RETRY
                );
                let mut other = [0; COPY_PDES_BYTES];
                other[0x3c] = 1;
                assert_eq!(
                    forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut other)),
                    status::OBJECT_NOT_FOUND
                );
                assert!(gpu.vf.pending_pde_copies[gfid].active());
            });
        });
    }

    #[test]
    fn a_published_copy_succeeds_and_the_host_retries_its_temporary_vas_free() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};

        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [
            (func::GSP_RM_ALLOC, 0, &[0; RM_ALLOC_HEADER_BYTES + 56][..]),
            (func::GSP_RM_CONTROL, 0, &[0; RM_CONTROL_HEADER_BYTES][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::INVALID_OBJECT_HANDLE.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = 2;
                let mut request = [0; COPY_PDES_BYTES];
                assert_eq!(forward_vf_copy_server_reserved_pdes(gpu, 0, slot, 0, &mut VfParams(&mut request)), NvStatus::OK);
                assert!(!gpu.vf.pending_pde_copies[gfid].active());
                assert!(gpu.vf.clients[0].temporary_vas.tracked());
                retry_vf_temporary_vas_frees(gpu, gfid);
                assert!(!gpu.vf.clients[0].temporary_vas.tracked());
            });
        });
    }

    #[test]
    fn pde_retry_reconciles_only_after_a_definite_firmware_reply() {
        assert!(PendingPdeCopy::should_reconcile(true, Ok(status::INVALID_OBJECT_HANDLE.0)));
        assert!(!PendingPdeCopy::should_reconcile(false, Ok(status::INVALID_OBJECT_HANDLE.0)));
        assert!(!PendingPdeCopy::should_reconcile(true, Ok(status::TIMEOUT.0)));
        assert!(!PendingPdeCopy::should_reconcile(true, Err((ENOMEM, false))));
        assert!(!PendingPdeCopy::should_reconcile(true, Err((EIO, true))));
    }

    #[test]
    fn a_reserved_pde_rewrite_that_does_not_read_back_stays_pending_for_the_retry() {
        use crate::ga10x_mem::PraminFixture;
        let slot = ready_slot();
        let spa_entry = (((slot.base + 0x1000) >> 4) & PDE_ADDRESS) | VIDEO_APERTURE;
        let mut memory = [0, spa_entry, 0, 0];
        let mut pramin = PraminFixture {
            read_error_at: u32::MAX,
            memory: memory.as_mut_ptr() as usize,
            memory_bytes: 32,
            drop_writes: true,
            ..PraminFixture::default()
        };
        let fixture = &raw mut pramin;
        let mut mem: Ga10xMem = unsafe { core::mem::zeroed() };
        mem.regs = Regs(fixture.cast());
        let mut levels: ReservedPdeLevels = [(0, 0, 0); COPY_PDE_LEVELS];
        levels[0] = (8, 8, 38);
        let mut pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Err(EIO)
        );
        assert!(pending);
        assert!(pending_write.active);
        unsafe { (*fixture).drop_writes = false };
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Ok(true)
        );
        assert!(!pending_write.active);
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Ok(false)
        );
        assert_eq!(memory[1], (0x1000 >> 4) | VIDEO_APERTURE);
    }

    #[test]
    fn reserved_pde_translation_tracks_all_wire_levels_and_requires_whole_anchors() {
        let slot = ready_slot();
        let mut pdes = [0; COPY_PDES_BYTES];
        let mut levels = [(0, 0, 0); COPY_PDE_LEVELS];
        wr32(&mut pdes, 0x20, COPY_PDE_LEVELS as u32);
        let last = 0x28 + 24 * (COPY_PDE_LEVELS - 1);
        wr64(&mut pdes, last + 8, 8);
        wr32(&mut pdes, last + 16, 1);
        pdes[last + 20] = 29;
        assert_eq!(translate_reserved_pdes(slot, &mut pdes, &mut levels), Ok(()));
        assert_eq!(levels[COPY_PDE_LEVELS - 1], (slot.base, 8, 29));
        assert_eq!(reserved_pde_anchors(0, &levels)[2], Some(slot.base));
        assert_eq!(reserved_pde_anchors(1 << 29, &levels)[2], None);

        wr64(&mut pdes, last, 0);
        wr64(&mut pdes, last + 8, 7);
        assert_eq!(translate_reserved_pdes(slot, &mut pdes, &mut levels), Err(status::INVALID_ADDRESS));
    }

    #[test]
    fn encodes_sm_order_using_the_firmware_and_guest_layouts() {
        let param_size = |table: &[control_table::ControlMethod]| {
            table
                .iter()
                .find(|method| method.id == GET_GLOBAL_SM_ORDER)
                .unwrap()
                .param_size as usize
        };
        let r580_size = param_size(&control_table::METHODS);
        let r615_size = param_size(v615_71_09::PROFILE.tables.methods);
        assert_eq!(r580_size, GR_ENGINES * SM_ORDER_580_STRIDE);
        assert_eq!(r615_size, SM_ORDER_GUEST_BYTES);

        let mut guest = std::vec![0; SM_ORDER_GUEST_BYTES];
        let mut r580 = std::vec![0; r580_size];
        for engine in 0..GR_ENGINES {
            let src = engine * SM_ORDER_580_STRIDE;
            let dst = engine * SM_ORDER_GUEST_STRIDE;
            for (field, byte) in r580[src..src + SM_ORDER_580_ENTRY_BYTES]
                .iter_mut()
                .enumerate()
            {
                *byte = (engine + field + 1) as u8;
            }
            wr32(
                &mut r580,
                src + SM_ORDER_580_STRIDE - 4,
                0x10001 + engine as u32,
            );
            guest[dst + 10] = 0xff;
        }
        encode_vf_sm_order(&r580, &mut guest);
        for engine in 0..GR_ENGINES {
            let src = engine * SM_ORDER_580_STRIDE;
            let dst = engine * SM_ORDER_GUEST_STRIDE;
            assert_eq!(&guest[dst..dst + 10], &r580[src..src + 10]);
            assert_eq!(&guest[dst + 10..dst + 12], &[0, 0]);
            assert_eq!(&guest[dst + 12..dst + 20], &r580[src + 10..src + 18]);
            assert_eq!(
                rd32(&guest, dst + SM_ORDER_GUEST_STRIDE - 4),
                0x10001 + engine as u32
            );
        }

        let r615 = std::vec![0xa5; r615_size];
        encode_vf_sm_order(&r615, &mut guest);
        assert_eq!(guest, r615);
    }

    #[test]
    fn vf_escape_checks_the_client_then_the_publication_then_the_vf_rule() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0020;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::FREE, 0, &[0; 16][..])];
        let escape = |code, top: &mut [u8], params: &mut [u8]| {
            forward_escape_gfid(GPU, Some(G1), code, top, params)
        };
        let complete = |st| Some(VfEscapeOutcome::Complete(st));
        let words = |values: &[(usize, u32)]| {
            let mut top = [0; 0x30];
            for &(off, value) in values {
                wr32(&mut top, off, value);
            }
            top
        };
        let control = |cmd| words(&[(0, ROOT), (4, SUBDEVICE), (8, cmd)]);
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut top = control(0x2080_0122);
                assert_eq!(escape(0x2a, &mut top, &mut []), complete(status::INVALID_CLIENT));
                let mut child = words(&[(0, ROOT), (4, ROOT), (8, 0xcaf0_0001), (12, 0x80)]);
                assert_eq!(escape(0x2b, &mut child, &mut [0; 56]), complete(status::INVALID_CLIENT));
                assert_eq!(ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT), Err(status::INVALID_CLIENT));

                let mut root = words(&[(0, ROOT), (4, 0), (8, ROOT), (12, 0x41)]);
                assert_eq!(escape(0x2b, &mut root, &mut []), complete(NvStatus::OK));

                ga10x::get(GPU).unwrap().vf.slots[G1].control_publication = Some((1, 4));
                let mut top = control(0x2080_0122);
                assert_eq!(escape(0x2a, &mut top, &mut []), complete(rm_status(Err(ENODEV))));
                ga10x::get(GPU).unwrap().vf.slots[G1].control_publication = None;

                for cmd in [0x2080_0122, 0xb06f_010d] {
                    let mut top = control(cmd);
                    assert_eq!(escape(0x2a, &mut top, &mut []), complete(NvStatus::NOT_SUPPORTED));
                    assert_eq!(rd32(&top, 0), ROOT);
                }
                let mut gpfifo = words(&[(0, ROOT), (4, ROOT), (8, 0xcaf0_0002), (12, 0xc76f)]);
                assert_eq!(escape(0x2b, &mut gpfifo, &mut []), complete(NvStatus::NOT_SUPPORTED));

                let mut free = words(&[(0, ROOT), (4, ROOT), (8, ROOT)]);
                assert_eq!(escape(0x29, &mut free[..0x10], &mut []), complete(NvStatus::OK));
            });
        });
    }

    #[test]
    fn a_failed_fifo_device_info_page_fails_the_static_blob() {
        let page = |p: &mut [u8], engine: u32, more: u8| {
            wr32(p, 4, 1);
            p[8] = more;
            wr32(p, 12 + 8, engine);
            NvStatus::OK
        };
        let mut sd = std::vec![0u8; nv_rs_core::vgpu_mediator::VGPU_STATIC_DATA_BYTES];
        let mut p = std::vec![0u8; 12 + 32 * 100];
        let mut mask = [0u64; 4];
        let first = copy_vf_fifo_device_info(&mut sd, &mut p, 100, &mut mask, |p| page(p, 1, 0));
        assert_eq!(first, Ok(1));
        assert_eq!(mask[0], 1 << 1);
        assert_eq!(copy_vf_fifo_device_info(&mut sd, &mut p, 100, &mut mask, |_| status::NOT_SUPPORTED), Err(status::NOT_SUPPORTED));
        let mut calls = 0;
        let promised = copy_vf_fifo_device_info(&mut sd, &mut p, 100, &mut mask, |p| {
            calls += 1;
            if calls == 1 { page(p, 2, 1) } else { status::TIMEOUT }
        });
        assert_eq!(promised, Err(status::TIMEOUT));
        let empty = copy_vf_fifo_device_info(&mut sd, &mut p, 100, &mut mask, |p| {
            p[8] = 1;
            NvStatus::OK
        });
        assert_eq!(empty, Err(status::INVALID_STATE));
        let endless = copy_vf_fifo_device_info(&mut sd, &mut p, 100, &mut mask, |p| page(p, 3, 1));
        assert_eq!(endless, Err(status::INVALID_STATE));
    }

    #[test]
    fn a_shorter_firmware_device_info_entry_keeps_its_tail_at_the_end_of_the_guest_entry() {
        for stride in [100usize, 104, 108] {
            let mut sd = std::vec![0xa5u8; nv_rs_core::vgpu_mediator::VGPU_STATIC_DATA_BYTES];
            let mut p = std::vec![0u8; 12 + 32 * stride];
            let mut mask = [0u64; 4];
            let page = |p: &mut [u8]| {
                wr32(p, 4, 1);
                for w in 0..stride / 4 {
                    wr32(p, 12 + w * 4, 0x100 + w as u32);
                }
                NvStatus::OK
            };
            assert_eq!(copy_vf_fifo_device_info(&mut sd, &mut p, stride, &mut mask, page), Ok(1));
            let entry = 0x1de0 + 4;
            let head = (stride - DEVICE_INFO_TAIL) / 4;
            for w in 0..18 {
                let want = if w < head { 0x100 + w as u32 } else { 0 };
                assert_eq!(rd32(&sd, entry + w * 4), want, "stride {stride} engineData[{w}]");
            }
            for w in 0..DEVICE_INFO_TAIL / 4 {
                assert_eq!(rd32(&sd, entry + 72 + w * 4), 0x100 + (head + w) as u32, "stride {stride} tail word {w}");
            }
        }
    }

    #[test]
    fn a_vf_carve_keeps_its_plugin_heap_above_the_internal_pool() {
        const SEG: u64 = 0x20_0000;
        let last = 0x4_0000_0000 - 1;
        let carve = vf_carve(SEG, 0x1_0000_0000, 0x1000_0000, last, 0x10_0000).unwrap();
        assert_eq!(carve, (0x3_0000_0000, 0x1_0000_0000, 0x3_0000_0000 - PLUGIN_HEAP_BYTES));
        let heap = carve.2;
        assert_eq!(vf_carve(SEG, 0x1_0000_0000, heap, last, 0x10_0000), Some(carve));
        assert_eq!(vf_carve(SEG, 0x1_0000_0000, heap + SEG, last, 0x10_0000), None);
    }

    #[test]
    fn a_shrunk_video_range_keeps_the_allocator_s_lower_bound() {
        use nv_rs_abi::{CardInfo, Wire};
        use nv_rs_core::rmapi::{gpu::GpuFacts, memory::VideoRegion, system::Gpu};
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let rmapi = crate::rmapi_node::test_rmapi_node();
                let node = unsafe { &mut *rmapi.node };
                let mut card = CardInfo::decode(&[0; CardInfo::SIZE]).unwrap();
                card.gpu_id = GPU;
                let facts = Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0));
                node.gpus.add(Gpu { card, extra: 0, excluded: false, attached: None, facts, opens: 0 }).unwrap();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.mem.info.heap_base = 0x20_0000;
                gpu.mem.client_base = 0x80_0000;
                publish_video_last(gpu, 0x7fff_ffff);
                let video = node.gpus.facts(GPU).unwrap().video;
                assert_eq!(video, Some(VideoRegion { base: 0x80_0000, last: 0x7fff_ffff }));
            });
        });
    }

    #[test]
    fn typed_vf_allocations_refuse_a_new_name_that_is_the_root() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::FREE, 0, &[0; 16][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let firmware = ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).unwrap();
                assert_ne!(firmware, ROOT);
                for name in [ROOT, firmware] {
                    let expected = if name == ROOT { status::INSERT_DUPLICATE_NAME } else { status::INVALID_OBJECT_HANDLE };
                    assert_eq!(
                        vf_alloc_memory_gsp(GPU, G1, ROOT, ROOT, name, 0x40, 0, 0, 0, 0x1000, 0, 0, 0, 0, &[]),
                        Some(expected)
                    );
                    assert_eq!(vf_alloc_channel_dma_gsp(GPU, G1, ROOT, ROOT, name, 0xc76f, 0, &[0; 0xd8]), Some((expected, 0)));
                }
                let mut free = [0; 0x10];
                for off in [0, 4, 8] {
                    wr32(&mut free, off, ROOT);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
            });
        });
    }

    #[test]
    fn a_new_root_allocation_takes_no_parent() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for (off, value) in [(0, ROOT), (4, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(status::OBJECT_NOT_FOUND))
                );
                assert!(ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).is_err());
                wr32(&mut root, 4, 0);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                assert!(ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).is_ok());

                // The same root again is a duplicate, before its parent is looked at.
                for parent in [0, ROOT] {
                    wr32(&mut root, 4, parent);
                    assert_eq!(
                        forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                        Some(VfEscapeOutcome::Complete(status::INSERT_DUPLICATE_NAME))
                    );
                }
            });
        });
    }

    #[test]
    fn a_moved_userd_is_followed_only_inside_the_vf() {
        let slot = ready_slot();
        let gpa = 0x1000;
        let userd = ramfc_userd(slot, slot.base + gpa).unwrap();
        assert_eq!((userd.gpa, userd.spa, userd.bytes), (gpa, slot.base + gpa, VF_CHANNEL_USERD_BYTES));
        assert!(ramfc_userd(slot, slot.base + gpa + 2).is_none());
        assert!(ramfc_userd(slot, slot.base - 0x200).is_none());
        assert!(ramfc_userd(slot, slot.base + slot.bytes).is_none());
    }

    #[test]
    fn a_root_named_only_by_a_valid_subcontext_is_in_use() {
        let slot = ready_slot();
        let roots = [slot.base + 0x1000, 0];
        let instance = |valid: u64, subcontext: u64| {
            move |off: u64| -> Result<u64, i32> {
                Ok(match off {
                    0x298 => valid,
                    0x2f0 => subcontext,
                    _ => 0x2,
                })
            }
        };
        assert_eq!(instance_uses_root(instance(1 << 5, 0x1000), slot, roots), Ok(true));
        assert_eq!(instance_uses_root(instance(0, 0x1000), slot, roots), Ok(false));
        assert_eq!(instance_uses_root(instance(1 << 5, 0x1002), slot, roots), Ok(false));
        assert_eq!(instance_uses_root(|_| Err(EIO), slot, roots), Err(EIO));
    }

    #[test]
    fn a_copy_retry_after_an_unconfirmed_root_free_reports_busy_retry_without_dispatch() {
        let (gpu_id, gfid, client) = (7, G1, 9);
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.pending_pde_copies[gfid].record(client, 3, 3, &[0; COPY_PDES_BYTES], [0; 3]);
                gpu.vf.clients[0].root_lifetime = RmObjectLifetime::FreeUnconfirmed;
                let mut top = [0; 0x20];
                for (off, value) in [(0, client), (4, 3), (8, CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES)] {
                    wr32(&mut top, off, value);
                }
                let mut request = [0; COPY_PDES_BYTES];
                let st = dispatch_vf_escape(gpu, gfid, slot, 0x2a, &mut top, &mut VfParams(&mut request));
                assert_eq!(st, status::BUSY_RETRY);
                request[0] = 1;
                let st = dispatch_vf_escape(gpu, gfid, slot, 0x2a, &mut top, &mut VfParams(&mut request));
                assert_eq!(st, status::INVALID_STATE);
                wr32(&mut top, 4, 4);
                request[0] = 0;
                let st = dispatch_vf_escape(gpu, gfid, slot, 0x2a, &mut top, &mut VfParams(&mut request));
                assert_eq!(st, status::INVALID_STATE);
                assert!(gpu.vf.pending_pde_copies[gfid].active());
            });
        });
    }

    #[test]
    fn a_failed_vf_invalidate_keeps_the_pdb_flush_pending() {
        use crate::ga10x_mem::{Ga10xMem, PraminFixture};

        let mut fixture = PraminFixture { invalidate_error: true, ..PraminFixture::default() };
        let mut bitmap = 0;
        let mut slot = ready_slot();
        slot.pdb_flush_pending = true;
        for (invalidate_error, expected) in [(true, Err(EIO)), (false, Ok(()))] {
            fixture.invalidate_error = invalidate_error;
            Ga10xMem::with_test_context_backing(&mut fixture, &mut bitmap, |mem| {
                let flushed = slot.complete_pdb_flush(|| {
                    mem.fb_flush()?;
                    vf_tlb_invalidate(mem, G1, 0)
                });
                assert_eq!(flushed, expected);
            });
            assert_eq!(slot.pdb_flush_pending, invalidate_error);
        }
        assert_eq!(fixture.invalidate_count, 2);
    }

    #[test]
    fn an_unconfirmed_pde_copy_is_retired_only_by_freeing_its_client_or_address_space() {
        let (gpu_id, gfid, client) = (7, G1, 9);
        let replies = [(func::FREE, 0, &[0; 16][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.pending_pde_copies[gfid].record(client, 3, 3, &[0; COPY_PDES_BYTES], [0; 3]);
                assert_eq!(free_vf_object_settling_copy(gpu, gfid, slot, 0, client, 7), status::INVALID_STATE);
                assert!(gpu.vf.pending_pde_copies[gfid].active());
                assert_eq!(free_vf_object_settling_copy(gpu, gfid, slot, 0, client, 3), NvStatus::OK);
                assert!(!gpu.vf.pending_pde_copies[gfid].active());
            });
        });
    }

    #[test]
    fn a_vf_tlb_invalidate_targets_the_guest_pdb_address() {
        let slot = ready_slot();
        assert_ne!(slot.base, 0);
        assert_eq!(slot.invalidate_pdb(0x1000, 0x8001_0005), Ok(0x1000));
        assert_eq!(slot.invalidate_pdb(0x1000, 0x8001_0007), Ok(0));
        assert_eq!(slot.invalidate_pdb(0, 0x8001_0005), Ok(0));
        assert_eq!(slot.invalidate_pdb(slot.bytes, 0x8001_0005), Err(status::INVALID_ADDRESS));
    }

    #[test]
    fn a_userd_move_the_record_cannot_follow_fails_and_holds_the_channel() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0020;
        const CHANNEL: u32 = 0xcaf0_0030;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let control_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES + 32];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::GSP_RM_CONTROL, 0, &control_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                gpu.vf.channels[0] = VfChannel { gfid: G1, client: firmware, handle: CHANNEL, ..gpu.vf.channels[0] };
                let mut top = [0; 0x20];
                for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, FIFO_UPDATE_CHANNEL_INFO)] {
                    wr32(&mut top, off, value);
                }
                let mut info = [0; 32];
                wr32(&mut info, 0, ROOT);
                wr32(&mut info, 4, CHANNEL);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                    Some(VfEscapeOutcome::Complete(status::INVALID_ADDRESS))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert!(gpu.vf.channels[0].userd_lost);
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((firmware, CHANNEL)));
                assert_eq!(
                    complete_vf_control_publication_locked(gpu, G1),
                    Err(nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS)
                );
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((firmware, CHANNEL)));
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.slots[G1].control_publication = None;
            });
        });
    }

    #[test]
    fn a_channel_info_update_with_an_unknown_outcome_holds_the_channel_until_ramfc_is_read_again() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0020;
        const CHANNEL: u32 = 0xcaf0_0030;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let control_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES + 32];
        // The guest gets the RPC's status, as stock does: GSP-RM's TIMEOUT, or the transport's failure to read a reply.
        for (unknown, returned) in
            [((status::TIMEOUT.0, &control_reply[..]), status::TIMEOUT), ((0, &[][..]), status::INVALID_STATE)]
        {
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::GSP_RM_CONTROL, unknown.0, unknown.1)];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                let userd = VfChannelBacking { gpa: 0x1000, spa: 0x2000, bytes: VF_CHANNEL_USERD_BYTES };
                gpu.vf.channels[0] = VfChannel { gfid: G1, client: firmware, handle: CHANNEL, userd, ..gpu.vf.channels[0] };
                let mut top = [0; 0x20];
                for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, FIFO_UPDATE_CHANNEL_INFO)] {
                    wr32(&mut top, off, value);
                }
                let mut info = [0; 32];
                wr32(&mut info, 0, ROOT);
                wr32(&mut info, 4, CHANNEL);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                    Some(VfEscapeOutcome::Complete(returned))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let ch = gpu.vf.channels[0];
                assert!(ch.userd_update == UserdUpdate::Unconfirmed && !ch.userd_lost && ch.userd.gpa == 0x1000);
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((firmware, CHANNEL)));

                // Completing the publication reads RAMFC again before the runlist is patched; a USERD the record
                // cannot follow keeps the channel fenced and signals INVALID_ADDRESS for the owed reply.
                assert_eq!(
                    complete_vf_control_publication_locked(gpu, G1),
                    Err(nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS)
                );
                let ch = gpu.vf.channels[0];
                assert!(ch.userd_update == UserdUpdate::Followed && ch.userd_lost);
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((firmware, CHANNEL)));
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.slots[G1].control_publication = None;
            });
        });
        }
    }

    #[test]
    fn a_channel_info_update_awaiting_its_late_reply_stays_fenced_and_is_not_sent_again() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0020;
        const CHANNEL: u32 = 0xcaf0_0030;
        let alloc_reply = [0; RM_ALLOC_HEADER_BYTES + 120];
        let late_reply = [0; RM_CONTROL_HEADER_BYTES + 32];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..]), (func::GSP_RM_CONTROL, 0, &late_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            gsp.test_post_replies(1);
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                let userd = VfChannelBacking { gpa: 0x1000, spa: 0x2000, bytes: VF_CHANNEL_USERD_BYTES };
                gpu.vf.channels[0] = VfChannel { gfid: G1, client: firmware, handle: CHANNEL, userd, ..gpu.vf.channels[0] };

                // The control goes out and the transport gives up on its reply: GSP-RM may still be applying it.
                gpu.test_gsp().test_send(func::GSP_RM_CONTROL, &[0; RM_CONTROL_HEADER_BYTES + 32]).unwrap();
                hold_unconfirmed_userd_update(gpu, G1, firmware, CHANNEL);
                assert!(matches!(gpu.vf.channels[0].userd_update, UserdUpdate::AwaitingReply(_)));

                // Until its late reply comes, the identical retry is answered without sending the control again,
                // and RAMFC is not read.
                let mut top = [0; 0x20];
                for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, FIFO_UPDATE_CHANNEL_INFO)] {
                    wr32(&mut top, off, value);
                }
                let mut info = [0; 32];
                wr32(&mut info, 0, ROOT);
                wr32(&mut info, 4, CHANNEL);
                let sent = gpu.test_gsp().test_rpc_seq();
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                    Some(VfEscapeOutcome::Complete(status::BUSY_RETRY))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.test_gsp().test_rpc_seq(), sent);
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Err(EBUSY));
                let ch = gpu.vf.channels[0];
                assert!(matches!(ch.userd_update, UserdUpdate::AwaitingReply(_)) && !ch.userd_lost);
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((firmware, CHANNEL)));

                // The late reply comes and is dropped, as stock drops it. The guest's identical retry first settles
                // the publication, reading RAMFC again; a USERD the record cannot follow refuses the retry before the
                // control is sent a second time.
                gpu.test_gsp().test_post_replies(2);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.test_gsp().test_rpc_seq(), sent);
                assert_eq!(gpu.test_gsp().test_watches(), 0);
                let ch = gpu.vf.channels[0];
                assert!(ch.userd_update == UserdUpdate::Followed && ch.userd_lost);
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.slots[G1].control_publication = None;
            });
        });
    }

    #[test]
    fn a_resubmitted_runlist_is_walked_through_every_submitted_entry() {
        use crate::ga10x_mem::PraminFixture;
        const GPU: u32 = 7;
        const ENTRIES: u32 = 300;
        const BASE: u32 = 0x1000;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let mut memory = [0u64; 0x3000 / 8];
                for read_error_at in [u32::MAX, 2 * 260] {
                    let mut pramin = PraminFixture {
                        read_error_at,
                        memory: memory.as_mut_ptr() as usize,
                        memory_bytes: 0x3000,
                        runlist_pri: 0x4000,
                        runlist_submit: [BASE, 0, ENTRIES],
                        ..PraminFixture::default()
                    };
                    gpu.mem.regs = Regs((&raw mut pramin).cast());
                    gpu.vf.runlists[1].pri = 0x4000;
                    let walked = patch_vf_runlist_gfids(gpu, 1);
                    let reads = pramin.reads;
                    if read_error_at == u32::MAX {
                        assert_eq!((walked, reads), (Ok(()), 2 * ENTRIES));
                    } else {
                        assert_eq!((walked, reads), (Err(EIO), read_error_at + 1));
                    }
                }
                gpu.vf.runlists[1].pri = 0;
                gpu.mem.regs = Regs(core::ptr::null_mut());
            });
        });
    }

    #[test]
    fn a_failed_submit_keeps_the_channel_pdb_scan_for_its_retry() {
        use crate::ga10x_mem::PraminFixture;
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let mut memory = [0u64; 0x1000 / 8];
                let mut pramin = PraminFixture {
                    read_error_at: u32::MAX,
                    runlist_pri: 0x2000,
                    memory: memory.as_mut_ptr() as usize,
                    memory_bytes: 0x1000,
                    ..PraminFixture::default()
                };
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                gpu.vf.runlists[0].pri = 0x2000;
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient { gfid: G1, handle: 1, ..gpu.vf.clients[0] };
                gpu.vf.channels[0] = VfChannel {
                    gfid: G1,
                    client: 1,
                    handle: 2,
                    chid: gfid_chid_start(G1),
                    instance: VfChannelBacking { gpa: 0x1000, spa: 0, bytes: 0x1000 },
                    pdb_scan_on_submit: true,
                    ..gpu.vf.channels[0]
                };
                let mut submitted = false;
                let fail = |_| {
                    submitted = true;
                    Err(EIO)
                };
                assert_eq!(submit_vf_doorbell_locked(gpu, G1, 0, fail), Err(EIO));
                assert!(submitted && gpu.vf.channels[0].pdb_scan_on_submit);
                assert_eq!(submit_vf_doorbell_locked(gpu, G1, 0, |_| Ok(())), Ok(()));
                assert!(!gpu.vf.channels[0].pdb_scan_on_submit);
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.clients[0] = VfClient { handle: 0, ..gpu.vf.clients[0] };
                gpu.vf.runlists[0].pri = 0;
                gpu.mem.regs = Regs(core::ptr::null_mut());
            });
        });
    }

    #[test]
    fn a_pdb_rewrite_that_does_not_read_back_keeps_the_channel_scan_pending() {
        use crate::ga10x_mem::PraminFixture;
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let slot = ready_slot();
                let mut memory = [0u64; 0x1000 / 8];
                memory[0x200 / 8] = slot.base + 0x1000;
                let mut pramin = PraminFixture {
                    read_error_at: u32::MAX,
                    memory: memory.as_mut_ptr() as usize,
                    memory_bytes: 0x1000,
                    drop_writes: true,
                    ..PraminFixture::default()
                };
                let fixture = &raw mut pramin;
                gpu.mem.regs = Regs(fixture.cast());
                gpu.vf.slots[G1] = slot;
                let ch = VfChannel {
                    gfid: G1,
                    instance: VfChannelBacking { gpa: 0x1000, spa: 0, bytes: 0x1000 },
                    ..gpu.vf.channels[0]
                };
                assert_eq!(patch_vf_channel_pdb_gpa(gpu, ch), Err(EIO));
                assert!(gpu.vf.slots[G1].pdb_flush_pending);
                unsafe { (*fixture).drop_writes = false };
                assert_eq!(patch_vf_channel_pdb_gpa(gpu, ch), Ok(()));
                assert_eq!(memory[0x200 / 8], 0x1000);
                gpu.mem.regs = Regs(core::ptr::null_mut());
            });
        });
    }

    #[test]
    fn a_ramfc_read_failure_keeps_the_channel_update_unconfirmed_and_its_publication_pending() {
        use crate::ga10x_mem::PraminFixture;
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let mut pramin = PraminFixture {
                    read_error_at: 0,
                    chram_reg: 0x4000 + 5 * 4,
                    chram_state: 2,
                    ..PraminFixture::default()
                };
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                gpu.vf.slots[G1] = ready_slot();
                assert_eq!(gpu.vf.record_client_alloc(0, G1, 1, 1, Ok(0)), Ok(0));
                gpu.vf.runlists[1].chram = 0x4000;
                let instance = VfChannelBacking { gpa: 0x1000, spa: 0x10_0000, bytes: 0x1000 };
                gpu.vf.channels[0] = VfChannel {
                    gfid: G1,
                    client: 1,
                    handle: 2,
                    runlist: 1,
                    chid: 5,
                    instance,
                    userd_update: UserdUpdate::Unconfirmed,
                    ..gpu.vf.channels[0]
                };
                gpu.vf.slots[G1].control_publication = Some((1, 2));
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Err(EIO));
                let ch = gpu.vf.channels[0];
                assert!(ch.userd_update == UserdUpdate::Unconfirmed && !ch.userd_lost && ch.userd_hold == UserdHold::Disabled);
                assert_eq!((pramin.reads, pramin.chram_state, pramin.chram_writes), (1, 0, 1));
                gpu.vf.runlists[1].chram = 0;
                assert_eq!(gpu.vf.slots[G1].control_publication, Some((1, 2)));
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.clients[0].handle = 0;
                gpu.vf.slots[G1].control_publication = None;
                gpu.mem.regs = Regs(core::ptr::null_mut());
            });
        });
    }

    #[test]
    fn freeing_a_channel_that_waits_on_a_late_reply_lets_its_watch_go() {
        use nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;
        const GPU: u32 = 7;
        let late_reply = [0; RM_CONTROL_HEADER_BYTES + 32];
        let replies = [(func::GSP_RM_CONTROL, 0, &late_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            gsp.test_post_replies(0);
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                assert_eq!(gpu.vf.record_client_alloc(0, G1, 9, 9, Ok(0)), Ok(0));
                let i = VfChannels::partition(G1).start;
                gpu.vf.channels[i] = VfChannel { gfid: G1, client: 9, handle: 3, ..gpu.vf.channels[i] };
                gpu.test_gsp().test_send(func::GSP_RM_CONTROL, &[0; RM_CONTROL_HEADER_BYTES + 32]).unwrap();
                hold_unconfirmed_userd_update(gpu, G1, 9, 3);
                assert_eq!(gpu.test_gsp().test_watches(), 1);
                release_vf_subtree_channels(gpu, 9, 3);
                assert_eq!(gpu.test_gsp().test_watches(), 0);
                assert_eq!(gpu.vf.slots[G1].control_publication, None);
                gpu.test_gsp().test_post_replies(1);
                gpu.drain_gsp_msgq();
            });
        });
    }

    #[test]
    fn ambiguous_page_directory_controls_hold_vf_state_until_confirmed_or_freed() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const DEVICE: u32 = 0xcaf0_0010;
        const VASPACE: u32 = 0xcaf0_0040;
        const OTHER_OBJ: u32 = 0xcaf0_0050;

        let alloc_reply = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let mut timeout_reply = [0u8; RM_CONTROL_HEADER_BYTES];
        wr32(&mut timeout_reply, 12, status::TIMEOUT.0);
        let ok_reply = [0u8; RM_CONTROL_HEADER_BYTES + 32];
        let short_reply = [0u8; RM_CONTROL_HEADER_BYTES - 1];
        let freed = [0u8; 16];

        // Case 1: SET_PAGE_DIRECTORY timeout -> holds VF state, blocks zombie PDB & publication,
        // then confirming SET_PAGE_DIRECTORY clears the hold.
        let replies_set = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &timeout_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &ok_reply[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_set, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let mut pramin = crate::ga10x_mem::PraminFixture::default();
                ga10x::get(GPU).unwrap().mem.regs = Regs((&raw mut pramin).cast());
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let firmware = ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).unwrap();

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_SET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }
                let mut set_params = [0u8; 32];
                wr64(&mut set_params, 0x00, 0x1000);
                wr32(&mut set_params, 0x10, VASPACE);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );

                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(
                    gpu.vf.slots[G1].page_directory_hold,
                    Some(VfPageDirectoryHold {
                        client: firmware,
                        device: DEVICE,
                        vaspace: VASPACE,
                        all_channels: false,
                        ch_id: 0,
                        late_reply: None,
                        free_pending: false,
                    })
                );
                assert!(gpu.vf.slots[G1].pdb_flush_pending);
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Err(EIO));

                // Zombie PDB control is blocked while page directory state is unconfirmed.
                let mut zombie_top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB)] {
                    wr32(&mut zombie_top, off, value);
                }
                let mut zombie_params = [0u8; 24];
                wr64(&mut zombie_params, 0, 0x1000);
                wr64(&mut zombie_params, 8, 0x1000);
                wr32(&mut zombie_params, 16, 2);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut zombie_top, &mut zombie_params),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );

                // Confirming SET_PAGE_DIRECTORY for the held (client, device, vaspace) settles the hold.
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.slots[G1].page_directory_hold, None);
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Ok(()));
            });
        });

        // Case 2: UNSET_PAGE_DIRECTORY with missing status header (EIO -> INVALID_STATE) holds VF
        // state; freeing an unrelated object keeps the hold, and VAS teardown retires it.
        let replies_unset = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &short_reply[..]),
            (func::FREE, 0u32, &freed[..]),
            (func::FREE, 0u32, &freed[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_unset, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let firmware = ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).unwrap();

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }
                let mut unset_params = [0u8; 8];
                wr32(&mut unset_params, 0x00, VASPACE);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut unset_params),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                assert_eq!(
                    ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold,
                    Some(VfPageDirectoryHold {
                        client: firmware,
                        device: DEVICE,
                        vaspace: VASPACE,
                        all_channels: true,
                        ch_id: 0,
                        late_reply: None,
                        free_pending: false,
                    })
                );

                // Freeing an unrelated object leaves the hold intact.
                let mut free_other = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, OTHER_OBJ)] {
                    wr32(&mut free_other, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_other, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.is_some());

                // Freeing the held VASpace retires the hold and marks pdb_flush_pending.
                ga10x::get(GPU).unwrap().vf.slots[G1].pdb_flush_pending = false;
                let mut free_vas = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, VASPACE)] {
                    wr32(&mut free_vas, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.slots[G1].page_directory_hold, None);
                assert!(gpu.vf.slots[G1].pdb_flush_pending);
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Ok(()));
            });
        });

        // Case 3: While awaiting a late reply on SET_PAGE_DIRECTORY, even a confirming
        // SET_PAGE_DIRECTORY returns BUSY_RETRY without sending a duplicate RPC.
        let replies_late = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &ok_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &ok_reply[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_late, |gsp| {
            gsp.test_post_replies(1);
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let mut pramin = crate::ga10x_mem::PraminFixture::default();
                ga10x::get(GPU).unwrap().mem.regs = Regs((&raw mut pramin).cast());
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                gpu.test_gsp()
                    .test_send(func::GSP_RM_CONTROL, &[0; RM_CONTROL_HEADER_BYTES + 32])
                    .unwrap();
                hold_unconfirmed_page_directory(gpu, G1, firmware, DEVICE, VASPACE, false, 0);
                assert_eq!(gpu.test_gsp().test_watches(), 1);

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_SET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }
                let mut set_params = [0u8; 32];
                wr64(&mut set_params, 0x00, 0x1000);
                wr32(&mut set_params, 0x10, VASPACE);

                let sent = gpu.test_gsp().test_rpc_seq();
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(status::BUSY_RETRY))
                );
                assert_eq!(ga10x::get(GPU).unwrap().test_gsp().test_rpc_seq(), sent);
                assert_eq!(complete_vf_control_publication_locked(ga10x::get(GPU).unwrap(), G1), Err(EBUSY));

                // Late reply arrives: settling drains reply #2 and clears the watch while keeping
                // the unconfirmed hold until a confirming SET_PAGE_DIRECTORY succeeds.
                ga10x::get(GPU).unwrap().test_gsp().test_post_replies(2);
                assert_eq!(complete_vf_control_publication_locked(ga10x::get(GPU).unwrap(), G1), Err(EIO));
                assert_eq!(ga10x::get(GPU).unwrap().test_gsp().test_watches(), 0);
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.is_some());

                // Now post reply #3 for the confirming SET_PAGE_DIRECTORY and verify it clears the hold.
                ga10x::get(GPU).unwrap().test_gsp().test_post_replies(3);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.slots[G1].page_directory_hold, None);
                assert_eq!(gpu.test_gsp().test_watches(), 0);
            });
        });

        // Case 4: An ALL_CHANNELS SET_PAGE_DIRECTORY hold cannot be cleared by a channel-scoped
        // SET_PAGE_DIRECTORY, only by an ALL_CHANNELS confirmation (or UNSET/FREE); and a
        // channel-scoped hold cannot be cleared by a SET_PAGE_DIRECTORY for a different chId.
        let replies_scope = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &ok_reply[..]), // confirming ALL_CHANNELS SET
            (func::GSP_RM_CONTROL, 0u32, &ok_reply[..]), // confirming chId=7 SET
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_scope, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let mut pramin = crate::ga10x_mem::PraminFixture::default();
                ga10x::get(GPU).unwrap().mem.regs = Regs((&raw mut pramin).cast());
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let firmware = ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).unwrap();

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_SET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }

                // 4a. Hold with ALL_CHANNELS set: a channel-scoped SET must be refused without
                // sending an RPC or clearing the hold.
                hold_unconfirmed_page_directory(
                    ga10x::get(GPU).unwrap(),
                    G1,
                    firmware,
                    DEVICE,
                    VASPACE,
                    true,
                    0,
                );
                let mut ch_set = [0u8; 32];
                wr64(&mut ch_set, 0x00, 0x1000);
                wr32(&mut ch_set, 0x10, VASPACE);
                wr32(&mut ch_set, 0x14, 7);
                let sent_before = ga10x::get(GPU).unwrap().test_gsp().test_rpc_seq();
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut ch_set),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                assert_eq!(ga10x::get(GPU).unwrap().test_gsp().test_rpc_seq(), sent_before);
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.is_some());

                // Confirming ALL_CHANNELS SET clears the ALL_CHANNELS hold.
                let mut all_set = [0u8; 32];
                wr64(&mut all_set, 0x00, 0x1000);
                wr32(&mut all_set, 0x0c, SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS);
                wr32(&mut all_set, 0x10, VASPACE);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut all_set),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                assert_eq!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold, None);

                // 4b. Channel-scoped hold (chId=7): a SET for chId=9 is refused and leaves the
                // hold intact; a SET for chId=7 clears it.
                hold_unconfirmed_page_directory(
                    ga10x::get(GPU).unwrap(),
                    G1,
                    firmware,
                    DEVICE,
                    VASPACE,
                    false,
                    7,
                );
                let mut other_ch_set = [0u8; 32];
                wr64(&mut other_ch_set, 0x00, 0x1000);
                wr32(&mut other_ch_set, 0x10, VASPACE);
                wr32(&mut other_ch_set, 0x14, 9);
                let sent_before = ga10x::get(GPU).unwrap().test_gsp().test_rpc_seq();
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut other_ch_set),
                    Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                );
                assert_eq!(ga10x::get(GPU).unwrap().test_gsp().test_rpc_seq(), sent_before);
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.is_some());

                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut ch_set),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                assert_eq!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold, None);
            });
        });
    }

    #[test]
    fn retried_held_vaspace_free_confirmed_absence_clears_page_directory_hold() {
        use nv_rs_core::gpu::gsp_rpc::{RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES};
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const DEVICE: u32 = 0xcaf0_0010;
        const VASPACE: u32 = 0xcaf0_0040;
        const OTHER_OBJ: u32 = 0xcaf0_0050;

        let alloc_reply = [0u8; RM_ALLOC_HEADER_BYTES + 120];
        let mut timeout_ctrl = [0u8; RM_CONTROL_HEADER_BYTES];
        wr32(&mut timeout_ctrl, 12, status::TIMEOUT.0);
        let mut not_found_free = [0u8; 16];
        wr32(&mut not_found_free, 12, status::OBJECT_NOT_FOUND.0);
        let mut timeout_free = [0u8; 16];
        wr32(&mut timeout_free, 12, status::TIMEOUT.0);

        let replies = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::GSP_RM_CONTROL, 0u32, &timeout_ctrl[..]),
            // 1. First FREE of VASPACE returning OBJECT_NOT_FOUND (no prior ambiguous FREE) keeps hold.
            (func::FREE, 0u32, &not_found_free[..]),
            // 2. Ambiguous FREE of VASPACE (timeout) arms free_pending while keeping hold.
            (func::FREE, 0u32, &timeout_free[..]),
            // 3. Unrelated FREE returning OBJECT_NOT_FOUND while free_pending is set keeps hold.
            (func::FREE, 0u32, &not_found_free[..]),
            // 4. Retried FREE of VASPACE returning OBJECT_NOT_FOUND confirms absence and clears hold.
            (func::FREE, 0u32, &not_found_free[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let firmware = ga10x::get(GPU).unwrap().vf.firmware_client(G1, ROOT).unwrap();

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_SET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }
                let mut set_params = [0u8; 32];
                wr64(&mut set_params, 0x00, 0x1000);
                wr32(&mut set_params, 0x10, VASPACE);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert_eq!(
                    ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold,
                    Some(VfPageDirectoryHold {
                        client: firmware,
                        device: DEVICE,
                        vaspace: VASPACE,
                        all_channels: false,
                        ch_id: 0,
                        late_reply: None,
                        free_pending: false,
                    })
                );

                let mut free_other = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, OTHER_OBJ)] {
                    wr32(&mut free_other, off, value);
                }
                let mut free_vas = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, VASPACE)] {
                    wr32(&mut free_vas, off, value);
                }

                // 1. First FREE of VASPACE returning OBJECT_NOT_FOUND without prior ambiguous FREE keeps hold.
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::OBJECT_NOT_FOUND))
                );
                assert!(!ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);

                // 2. Ambiguous FREE of VASPACE arms free_pending while keeping hold.
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);

                // 3. Unrelated OBJECT_NOT_FOUND still does not clear hold.
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_other, &mut []),
                    Some(VfEscapeOutcome::Complete(status::OBJECT_NOT_FOUND))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);

                // 4. Retried FREE of VASPACE returning OBJECT_NOT_FOUND confirms absence: clears hold
                // and keeps pdb_flush_pending set.
                ga10x::get(GPU).unwrap().vf.slots[G1].pdb_flush_pending = false;
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::OBJECT_NOT_FOUND))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.slots[G1].page_directory_hold, None);
                assert!(gpu.vf.slots[G1].pdb_flush_pending);
                assert_eq!(complete_vf_control_publication_locked(gpu, G1), Ok(()));
            });
        });

        // Unconfirmed retry reply (TIMEOUT) on held VASpace must NOT clear the hold.
        let replies_unconfirmed = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::FREE, 0u32, &timeout_free[..]),
            (func::FREE, 0u32, &timeout_free[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_unconfirmed, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                hold_unconfirmed_page_directory(gpu, G1, firmware, DEVICE, VASPACE, false, 0);

                let mut free_vas = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, VASPACE)] {
                    wr32(&mut free_vas, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);
            });
        });

        // Intervening confirming SET timing out replaces the hold while preserving free_pending
        // for the same (client, device, vaspace), so the next FREE OBJECT_NOT_FOUND still retires it.
        let replies_intervening_set = [
            (func::GSP_RM_ALLOC, 0u32, &alloc_reply[..]),
            (func::FREE, 0u32, &timeout_free[..]),
            (func::GSP_RM_CONTROL, 0u32, &timeout_ctrl[..]),
            (func::FREE, 0u32, &not_found_free[..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies_intervening_set, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();

                let mut root = [0u8; 0x30];
                for (off, value) in [(0, ROOT), (8, ROOT), (12, 0x41)] {
                    wr32(&mut root, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                hold_unconfirmed_page_directory(gpu, G1, firmware, DEVICE, VASPACE, false, 0);
                gpu.vf.slots[G1].pdb_flush_pending = false;

                let mut free_vas = [0u8; 0x10];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, VASPACE)] {
                    wr32(&mut free_vas, off, value);
                }
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);

                let mut top = [0u8; 0x20];
                for (off, value) in [(0, ROOT), (4, DEVICE), (8, CTRL_CMD_DMA_SET_PAGE_DIRECTORY)] {
                    wr32(&mut top, off, value);
                }
                let mut set_params = [0u8; 32];
                wr64(&mut set_params, 0x00, 0x1000);
                wr32(&mut set_params, 0x10, VASPACE);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut set_params),
                    Some(VfEscapeOutcome::Complete(status::TIMEOUT))
                );
                assert!(ga10x::get(GPU).unwrap().vf.slots[G1].page_directory_hold.unwrap().free_pending);

                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x29, &mut free_vas, &mut []),
                    Some(VfEscapeOutcome::Complete(status::OBJECT_NOT_FOUND))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.slots[G1].page_directory_hold, None);

                // Replacing a free_pending hold with a different VASpace starts fresh with free_pending = false.
                hold_unconfirmed_page_directory(gpu, G1, firmware, DEVICE, VASPACE, false, 0);
                gpu.vf.slots[G1].page_directory_hold.as_mut().unwrap().free_pending = true;
                hold_unconfirmed_page_directory(gpu, G1, firmware, DEVICE, OTHER_OBJ, false, 0);
                assert!(!gpu.vf.slots[G1].page_directory_hold.unwrap().free_pending);
            });
        });
    }

    #[test]
    fn a_channel_info_update_naming_a_channel_that_is_not_live_is_refused_before_gsp_rm() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        const SUBDEVICE: u32 = 0xcaf0_0020;
        const CHANNEL: u32 = 0xcaf0_0030;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                let gpu = ga10x::get(GPU).unwrap();
                let firmware = gpu.vf.firmware_client(G1, ROOT).unwrap();
                for (phase, lifetime) in [
                    (VfChannelPhase::Retiring, RmObjectLifetime::Live),
                    (VfChannelPhase::Allocated, RmObjectLifetime::FreeUnconfirmed),
                ] {
                    let gpu = ga10x::get(GPU).unwrap();
                    gpu.vf.channels[0] =
                        VfChannel { gfid: G1, client: firmware, handle: CHANNEL, phase, lifetime, ..gpu.vf.channels[0] };
                    let mut top = [0; 0x20];
                    for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, FIFO_UPDATE_CHANNEL_INFO)] {
                        wr32(&mut top, off, value);
                    }
                    let mut info = [0; 32];
                    wr32(&mut info, 0, ROOT);
                    wr32(&mut info, 4, CHANNEL);
                    assert_eq!(
                        forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                        Some(VfEscapeOutcome::Complete(status::INVALID_STATE))
                    );
                    let gpu = ga10x::get(GPU).unwrap();
                    assert!(!gpu.vf.channels[0].userd_lost);
                    assert_eq!(gpu.vf.slots[G1].control_publication, None);
                }
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                for named in [CHANNEL, CHANNEL + 1] {
                    let mut top = [0; 0x20];
                    for (off, value) in [(0, ROOT), (4, SUBDEVICE), (8, FIFO_UPDATE_CHANNEL_INFO)] {
                        wr32(&mut top, off, value);
                    }
                    let mut info = [0; 32];
                    wr32(&mut info, 0, ROOT);
                    wr32(&mut info, 4, named);
                    assert_eq!(
                        forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut info),
                        Some(VfEscapeOutcome::Complete(status::INVALID_CHANNEL))
                    );
                }
            });
        });
    }

    #[test]
    fn floorsweeping_masks_are_re_laid_out_from_the_firmware_gpc_count() {
        assert_eq!((floorsweeping_gpcs(376), floorsweeping_gpcs(1424), floorsweeping_gpcs(1356)), (Some(12), Some(64), None));
        let mut r580 = [0u8; 376];
        for (i, word) in r580.chunks_exact_mut(4).enumerate() {
            word.copy_from_slice(&(i as u32 + 1).to_le_bytes());
        }
        let mut guest = [0xffu8; FLOORSWEEPING_GUEST_STRIDE];
        encode_floorsweeping(&r580, 12, &mut guest);
        let word = |off: usize| rd32(&guest, off);
        assert_eq!(word(0), 1);
        assert_eq!((word(4), word(4 + 11 * 4), word(4 + 12 * 4)), (2, 13, 0));
        assert_eq!(word(260), 14);
        assert_eq!(word(516), 26);
        assert_eq!(word(520), 27);
        assert_eq!((word(776), word(776 + 31 * 4)), (39, 70));
        assert_eq!(word(904), 71);
        assert_eq!((word(1160), word(1160 + 11 * 4), word(1412)), (83, 94, 0));
        let sdk = [7u8; 1424];
        encode_floorsweeping(&sdk, 64, &mut guest);
        assert_eq!(&guest[..], &sdk[..FLOORSWEEPING_GUEST_STRIDE]);
    }

    #[test]
    fn a_vf_that_fills_its_client_partition_leaves_its_peers_theirs() {
        const GPU: u32 = 7;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                for i in VfSession::client_partition(G1) {
                    gpu.vf.clients[i] = VfClient { gfid: G1, handle: 0x100 + i as u32, guest: 0x100 + i as u32, ..gpu.vf.clients[i] };
                }
                assert_eq!(ensure_vf_client(gpu, G1, 0x1234_0001), Err(status::NO_MEMORY));
                let peer = ensure_vf_client(gpu, G2, 0x1234_0001).unwrap();
                assert!(VfSession::client_partition(G2).contains(&peer));
                assert!(VfSession::client_partition(G1).all(|i| gpu.vf.clients[i].gfid == G1));
                gpu.vf.clients = unsafe { core::mem::zeroed() };
            });
        });
    }

    /// A VF client GSP-RM creates under a handle a retired tree holds proves that tree's client gone, as a native
    /// client does: the tree goes before the guest's objects can take its handles.
    #[test]
    fn a_vf_client_under_a_retired_trees_handle_releases_that_tree_first() {
        const GPU: u32 = 7;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let reserve = || unsafe { rmapi_node::reserve_vf_firmware_client() }.unwrap();
                let (first, second) = (reserve(), reserve());
                unsafe {
                    rmapi_node::release_vf_firmware_client(first);
                    rmapi_node::release_vf_firmware_client(second);
                }
                let next = second + (second - first);
                crate::gsp_route::test_retire_device(GPU, next, 3);

                let gpu = ga10x::get(GPU).unwrap();
                let i = ensure_vf_client(gpu, G1, 0x1234_0001).unwrap();
                assert_eq!(gpu.vf.clients[i].handle, next);
                assert!(!crate::gsp_route::test_holds_retired(next, 3));
                gpu.vf.clients = unsafe { core::mem::zeroed() };
            });
        });
    }

    #[test]
    fn ensure_vf_client_skips_pending_pf_root_and_exhausts_bounded_search() {
        const GPU: u32 = 7;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                crate::gsp_route::test_clear_pending_roots_for_gpu(GPU);

                let reserve = || unsafe { rmapi_node::reserve_vf_firmware_client() }.unwrap();
                let (first, second) = (reserve(), reserve());
                unsafe {
                    rmapi_node::release_vf_firmware_client(first);
                    rmapi_node::release_vf_firmware_client(second);
                }
                let step = second - first;
                let blocked = second + step;
                let expected = blocked + step;
                assert!(crate::gsp_route::test_record_pending_root(GPU, blocked, 1, false));

                let gpu = ga10x::get(GPU).unwrap();
                let i = ensure_vf_client(gpu, G1, 0x1234_0001).unwrap();
                assert_eq!(gpu.vf.clients[i].handle, expected);
                assert!(crate::gsp_route::mirrored_client_exists(GPU, blocked));

                // Now block every candidate in the bounded search window with retired roots;
                // `ensure_vf_client` must return `INSUFFICIENT_RESOURCES` without sending an RPC.
                let mut seeded = [0u32; MAX_VF_CLIENT_CANDIDATES];
                let mut h = expected;
                for slot in &mut seeded {
                    h += step;
                    *slot = h;
                    assert!(crate::gsp_route::test_seed_retired_root(GPU, h, 1));
                }
                assert_eq!(
                    ensure_vf_client(gpu, G1, 0x1234_0002),
                    Err(status::INSUFFICIENT_RESOURCES)
                );

                for h in seeded {
                    crate::gsp_route::test_clear_client_mirrors(h);
                }
                crate::gsp_route::test_clear_pending_roots_for_gpu(GPU);
                gpu.vf.clients = unsafe { core::mem::zeroed() };
            });
        });
    }

    #[test]
    fn a_channel_whose_userd_is_not_followed_is_disabled_until_it_is() {
        use core::cell::Cell;
        #[derive(Default)]
        struct Ram {
            state: Cell<u32>,
            writes: Cell<u32>,
            fail_read: Cell<bool>,
            fail_write: Cell<bool>,
            ignore_write: Cell<bool>,
        }
        impl ChannelRam for Ram {
            fn read(&self, reg: u32) -> Result<u32, i32> {
                assert_eq!(reg, 0x4000 + 5 * 4);
                if self.fail_read.get() { Err(EIO) } else { Ok(self.state.get()) }
            }
            fn write(&self, reg: u32, value: u32) -> Result<(), i32> {
                assert_eq!(reg, 0x4000 + 5 * 4);
                let enabled = value == CHRAM_UPDATE_ENABLE_CHANNEL;
                assert!(enabled || value == CHRAM_UPDATE_DISABLE_CHANNEL);
                self.writes.set(self.writes.get() + 1);
                if !self.ignore_write.get() {
                    self.state.set(if enabled { CHRAM_ENABLE } else { 0 });
                }
                if self.fail_write.get() { Err(EIO) } else { Ok(()) }
            }
        }
        let mut vf = unsafe { crate::ga10x_gsp::Heap::<VfSession>::zeroed() }.unwrap();
        let vf = vf.get();
        vf.runlists[2].chram = 0x4000;
        let i = VfChannels::partition(G1).start;
        vf.channels[i] = VfChannel { gfid: G1, client: 1, handle: 3, runlist: 2, chid: 5, ..vf.channels[i] };
        let ram = Ram { state: Cell::new(CHRAM_ENABLE), ..Ram::default() };
        let hold = |vf: &mut VfSession| {
            vf.disable_unfollowed_channel(&ram, G1, 1, 3);
            vf.channels[i].userd_hold
        };
        assert_eq!(hold(vf), UserdHold::Disabled);
        assert_eq!(hold(vf), UserdHold::Disabled);
        assert_eq!((ram.state.get(), ram.writes.get()), (0, 1));

        // An enable that fails, or that does not take, is reported and leaves the channel disabled for the next attempt.
        ram.fail_write.set(true);
        ram.ignore_write.set(true);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Err(EIO));
        assert!(vf.channels[i].userd_hold == UserdHold::Disabled && ram.state.get() == 0);
        ram.fail_write.set(false);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Err(EIO));
        assert!(vf.channels[i].userd_hold == UserdHold::Disabled && ram.state.get() == 0);
        // An all-ones CHRAM readback (0xffffffff) must also be rejected before checking CHRAM_ENABLE.
        ram.state.set(u32::MAX);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Err(EIO));
        assert!(vf.channels[i].userd_hold == UserdHold::Disabled && ram.state.get() == u32::MAX);
        ram.ignore_write.set(false);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Ok(()));
        assert!(vf.channels[i].userd_hold == UserdHold::Open && ram.state.get() == CHRAM_ENABLE);

        // A channel RAM that cannot be read or returns all ones leaves the hold unconfirmed without
        // claiming hold ownership; once it reads the channel disabled, nothing was issued, so the
        // channel is not ours to enable.
        ram.fail_read.set(true);
        assert_eq!(hold(vf), UserdHold::Unconfirmed { written: false });
        ram.fail_read.set(false);
        ram.state.set(u32::MAX);
        assert_eq!(hold(vf), UserdHold::Unconfirmed { written: false });
        assert_eq!(ram.writes.get(), 5);
        ram.state.set(0);
        assert_eq!(hold(vf), UserdHold::Open);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Ok(()));
        assert_eq!((ram.state.get(), ram.writes.get()), (0, 5));

        // A disable whose write fails, or that does not take, stays unconfirmed and is issued again;
        // an all-ones read while already unconfirmed-written preserves `written` without issuing a
        // new write, and a disable that landed despite a failed write is still ours to enable again.
        ram.state.set(CHRAM_ENABLE);
        ram.ignore_write.set(true);
        assert_eq!(hold(vf), UserdHold::Unconfirmed { written: true });
        assert_eq!(ram.state.get(), CHRAM_ENABLE);
        ram.state.set(u32::MAX);
        assert_eq!(hold(vf), UserdHold::Unconfirmed { written: true });
        assert_eq!(ram.writes.get(), 6);
        ram.state.set(CHRAM_ENABLE);
        ram.ignore_write.set(false);
        ram.fail_write.set(true);
        assert_eq!(hold(vf), UserdHold::Unconfirmed { written: true });
        assert_eq!((ram.state.get(), ram.writes.get()), (0, 7));
        ram.fail_write.set(false);
        assert_eq!(hold(vf), UserdHold::Disabled);
        assert_eq!(ram.writes.get(), 7);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Ok(()));
        assert!(vf.channels[i].userd_hold == UserdHold::Open && ram.state.get() == CHRAM_ENABLE);
    }

    #[test]
    fn an_unconfirmed_hold_keeps_its_runlist_unpublished_for_every_vf_until_it_is_confirmed() {
        use core::cell::Cell;
        struct Ram(Cell<Option<u32>>);
        impl ChannelRam for Ram {
            fn read(&self, _: u32) -> Result<u32, i32> {
                self.0.get().ok_or(EIO)
            }
            fn write(&self, _: u32, _: u32) -> Result<(), i32> {
                Ok(())
            }
        }
        let mut vf = unsafe { crate::ga10x_gsp::Heap::<VfSession>::zeroed() }.unwrap();
        let vf = vf.get();
        vf.runlists[2].chram = 0x4000;
        let (i, peer) = (VfChannels::partition(G1).start, VfChannels::partition(G2).start);
        let hold = UserdHold::Unconfirmed { written: true };
        let ch = VfChannel { gfid: G1, client: 1, handle: 3, runlist: 2, chid: 5, userd_hold: hold, ..vf.channels[i] };
        vf.channels.0[i] = ch;
        vf.channels.0[peer] = VfChannel { gfid: G2, client: 1, handle: 4, runlist: 2, chid: 6, ..vf.channels[peer] };
        let ram = Ram(Cell::new(None));
        assert!(!confirm_runlist_holds(vf, &ram, 2));
        assert!(vf.channels[i].userd_hold == hold);
        assert!(confirm_runlist_holds(vf, &ram, 3));
        ram.0.set(Some(0));
        assert!(confirm_runlist_holds(vf, &ram, 2));
        assert!(vf.channels[i].userd_hold == UserdHold::Disabled);
    }

    #[test]
    fn a_peer_channel_publication_refuses_a_runlist_with_an_unconfirmed_hold() {
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let i = VfChannels::partition(G1).start;
                let hold = UserdHold::Unconfirmed { written: false };
                let ch = gpu.vf.channels[i];
                let ch = VfChannel { gfid: G1, client: 1, handle: 3, runlist: 2, userd_hold: hold, ..ch };
                gpu.vf.channels.0[i] = ch;
                assert_eq!(patch_vf_runlist_gfids(gpu, 2), Err(EIO));
                // Readying the runlist for a FREE leaves it unpublished rather than refusing the FREE.
                gpu.vf.runlists[2].pending = true;
                assert_eq!(complete_pending_vf_runlist(gpu, 2), Ok(()));
                assert!(gpu.vf.runlists[2].pending);
                gpu.vf.runlists[2].pending = false;
                gpu.vf.channels.0[i] = VfChannel { client: 0, ..gpu.vf.channels[i] };
            });
        });
    }

    /// Two VFs share a runlist that is ready to be submitted but for the peer's unconfirmed hold. FREEs of both VFs
    /// go ahead without submitting it, new work waits for it, and once no hold is left it is submitted.
    #[test]
    fn an_unconfirmed_hold_keeps_a_shared_runlist_unsubmitted_while_frees_go_ahead_and_new_work_waits() {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_mmio_enable();
            fn fixture_mmio_disable();
            fn fixture_mmio_program(offset: u64, value: u32);
            fn fixture_mmio_writes(offset: u64) -> u32;
        }
        const GPU: u32 = 7;
        const PRI: u32 = 0x2000;
        let confirmed = (func::FREE, 0, &[0u8; 16][..]);
        let replies = [confirmed, (func::FREE, status::STATE_IN_USE.0, &[][..]), confirmed];
        let writes = |offset: u32| unsafe { fixture_mmio_writes(u64::from(offset)) };
        let submits = || writes(PRI + 0x88);
        let pci = unsafe { fixture_pci_create() };
        unsafe {
            fixture_mmio_enable();
            fixture_mmio_program(u64::from(PRI + 0x80), 0x1000);
        }
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                gpu.pci = pci;
                gpu.mem.regs = crate::ga10x_gsp::Regs(pci);
                let held = UserdHold::Unconfirmed { written: true };
                // Firmware client handles are unique on a GPU; only the peer's hold is unconfirmed.
                let mut owners = [(G1, 1, UserdHold::Open, 0, 0), (G2, 4, held, 0, 0)];
                for (gfid, handle, hold, client_index, channel_index) in &mut owners {
                    *client_index = VfSession::client_partition(*gfid).start;
                    *channel_index = VfChannels::partition(*gfid).start;
                    gpu.vf.slots[*gfid] = ready_slot();
                    let client = gpu.vf.clients[*client_index];
                    gpu.vf.clients[*client_index] = VfClient { gfid: *gfid, handle: *handle, device: 2, ..client };
                    let ch = VfChannel { gfid: *gfid, client: *handle, handle: 3, ..gpu.vf.channels[*channel_index] };
                    gpu.vf.channels.0[*channel_index] = VfChannel { parent: 2, runlist: 2, userd_hold: *hold, ..ch };
                }
                gpu.vf.runlists[2] = VfRunlist { pri: PRI, pending: true, ..gpu.vf.runlists[2] };
                let sent_free = |gpu: &mut Ga10xGpu, index| {
                    [0, 4, 8].map(|off| crate::ga10x_gsp::test_sent_payload_word(gpu.test_gsp(), index, off))
                };
                let [(_, first_handle, _, first_client, first), (_, peer_handle, _, peer_client, peer)] = owners;

                assert_eq!(free_vf_object(gpu, first_client, 2, 3), NvStatus::OK);
                assert_eq!(sent_free(gpu, 0), [first_handle, 2, 3]);
                assert_eq!(gpu.vf.channels[first].client, 0);
                assert!(gpu.vf.runlists[2].pending && submits() == 0);
                assert_eq!(ready_vf_runlist(gpu, G1, 2), Err(status::INVALID_STATE));
                assert!(gpu.vf.runlists[2].pending && submits() == 0);

                // A FREE the firmware refuses keeps its channel held and the runlist unsubmitted, and so does its
                // retry, readied while that channel is still held.
                assert_eq!(free_vf_object(gpu, peer_client, 2, 3), status::STATE_IN_USE);
                assert_eq!(sent_free(gpu, 1), [peer_handle, 2, 3]);
                assert!(gpu.vf.channels[peer].client == peer_handle && gpu.vf.channels[peer].userd_hold == held);
                assert!(gpu.vf.runlists[2].pending && submits() == 0);
                assert_eq!(free_vf_object(gpu, peer_client, 2, 3), NvStatus::OK);
                assert_eq!(sent_free(gpu, 2), [peer_handle, 2, 3]);
                assert!(gpu.vf.runlists[2].pending && submits() == 0);

                // With no hold left, new work submits the same runlist.
                assert_eq!(ready_vf_runlist(gpu, G1, 2), Ok(()));
                assert_eq!((gpu.vf.runlists[2].pending, writes(PRI + 0x80), submits()), (false, 1, 1));
            });
        });
        unsafe {
            fixture_mmio_disable();
            assert_eq!(fixture_pci_close(pci), 0);
        }
    }

    /// Drives random sequences over four channels of two VFs sharing one runlist: FREEs the firmware confirms or
    /// refuses, holds whose channel RAM confirms them or keeps them unconfirmed, and new work of either VF. After every
    /// step:
    /// 1. a FREE reaches the firmware and returns its status whatever any hold is, and a confirmed FREE releases its
    ///    channel;
    /// 2. the runlist is never submitted while a live channel on it keeps an unconfirmed hold, so no FREE or new work
    ///    publishes a runlist that would schedule a stale USERD;
    /// 3. new work is refused exactly while the runlist stays pending;
    /// 4. once no live channel keeps a hold its channel RAM cannot confirm, new work submits the runlist.
    #[test]
    fn a_shared_runlist_is_submitted_only_with_every_live_hold_confirmed_under_any_free_and_hold_sequence() {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_mmio_enable();
            fn fixture_mmio_disable();
            fn fixture_mmio_program(offset: u64, value: u32);
            fn fixture_mmio_writes(offset: u64) -> u32;
        }
        #[derive(Clone, Copy)]
        enum Step {
            Free(usize, bool),
            Chram(usize, u32),
            Work(Gfid),
        }
        const GPU: u32 = 7;
        const PRI: u32 = 0x2000;
        const CHRAM: u32 = 0x4000;
        const STEPS: usize = 24;
        const OWNERS: [(Gfid, u32, u32); 4] = [(G1, 1, 3), (G1, 1, 5), (G2, 4, 3), (G2, 4, 5)];
        let holds = [
            UserdHold::Open,
            UserdHold::Disabled,
            UserdHold::Unconfirmed { written: false },
            UserdHold::Unconfirmed { written: true },
        ];
        let confirmed = (func::FREE, 0, &[0u8; 16][..]);
        let refused = (func::FREE, status::STATE_IN_USE.0, &[][..]);
        let submits = || unsafe { fixture_mmio_writes(u64::from(PRI + 0x88)) };
        let (mut refused_work, mut refused_published, mut submitted_after_hold) = (0, 0, 0);
        let pci = unsafe { fixture_pci_create() };
        for seed in 1..=300u64 {
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut below = |n: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % n
            };
            let mut live = [true; 4];
            let mut steps = [Step::Work(G1); STEPS];
            let mut replies = [confirmed; STEPS];
            let mut frees = 0;
            for step in &mut steps {
                let k = below(4) as usize;
                *step = match below(4) {
                    0 if live[k] && frees < 6 => {
                        let ok = below(2) == 0;
                        live[k] &= !ok;
                        replies[frees] = if ok { confirmed } else { refused };
                        frees += 1;
                        Step::Free(k, ok)
                    }
                    1 | 2 => Step::Chram(k, [0, CHRAM_ENABLE][below(2) as usize]),
                    _ => Step::Work(OWNERS[k].0),
                };
            }
            let initial = [0; 4].map(|_| (holds[below(4) as usize], [0, CHRAM_ENABLE][below(2) as usize]));
            let published = below(2) == 0;
            unsafe {
                fixture_mmio_enable();
                fixture_mmio_program(u64::from(PRI + 0x80), 0x1000);
            }
            crate::ga10x_gsp::with_test_rpc_replies(&replies[..frees], |gsp| {
                ga10x::with_test_control_gpu(GPU, gsp, || {
                    let gpu = ga10x::get(GPU).unwrap();
                    gpu.pci = pci;
                    gpu.mem.regs = crate::ga10x_gsp::Regs(pci);
                    let mut index = [(0, 0); 4];
                    let mut chram = [0; 4];
                    for (k, &(gfid, handle, object)) in OWNERS.iter().enumerate() {
                        let (client_index, channel_index) =
                            (VfSession::client_partition(gfid).start, VfChannels::partition(gfid).start + k % 2);
                        index[k] = (client_index, channel_index);
                        gpu.vf.slots[gfid] = ready_slot();
                        let client = gpu.vf.clients[client_index];
                        gpu.vf.clients[client_index] = VfClient { gfid, handle, device: 2, ..client };
                        let (hold, value) = initial[k];
                        let ch = VfChannel { gfid, client: handle, handle: object, ..gpu.vf.channels[channel_index] };
                        let ch = VfChannel { parent: 2, runlist: 2, chid: k as u32 + 1, userd_hold: hold, ..ch };
                        gpu.vf.channels.0[channel_index] = ch;
                        chram[k] = value;
                        unsafe { fixture_mmio_program(u64::from(CHRAM + (k as u32 + 1) * 4), value) };
                    }
                    gpu.vf.runlists[2] = VfRunlist { pri: PRI, chram: CHRAM, pending: !published, ..gpu.vf.runlists[2] };
                    let mut sent = 0;
                    for step in steps {
                        let before = submits();
                        match step {
                            Step::Free(k, ok) => {
                                let (client_index, channel_index) = index[k];
                                let (_, handle, object) = OWNERS[k];
                                let st = free_vf_object(gpu, client_index, 2, object);
                                let word = |off| crate::ga10x_gsp::test_sent_payload_word(gpu.test_gsp(), sent, off);
                                assert_eq!([0, 4, 8].map(word), [handle, 2, object], "seed {seed}");
                                sent += 1;
                                assert_eq!(st, if ok { NvStatus::OK } else { status::STATE_IN_USE }, "seed {seed}");
                                assert_eq!(gpu.vf.channels[channel_index].client, if ok { 0 } else { handle });
                            }
                            Step::Chram(k, value) => {
                                chram[k] = value;
                                unsafe { fixture_mmio_program(u64::from(CHRAM + (k as u32 + 1) * 4), value) };
                            }
                            Step::Work(gfid) => {
                                let stuck = (0..4).any(|k| {
                                    let ch = gpu.vf.channels[index[k].1];
                                    let held = matches!(ch.userd_hold, UserdHold::Unconfirmed { .. });
                                    ch.client != 0 && held && chram[k] != 0
                                });
                                let result = ready_vf_runlist(gpu, gfid, 2);
                                let pending = gpu.vf.runlists[2].pending;
                                let unconfirmed = (0..4).any(|k| {
                                    let ch = gpu.vf.channels[index[k].1];
                                    ch.client != 0 && matches!(ch.userd_hold, UserdHold::Unconfirmed { .. })
                                });
                                assert_eq!(result.is_err(), pending || unconfirmed, "seed {seed}");
                                if result.is_err() {
                                    assert_eq!(result, Err(status::INVALID_STATE), "seed {seed}");
                                    refused_work += 1;
                                    refused_published += u32::from(!pending);
                                }
                                assert!(stuck || !pending, "seed {seed}: no hold left, yet the runlist stays pending");
                            }
                        }
                        let unconfirmed = (0..4).any(|k| {
                            let ch = gpu.vf.channels[index[k].1];
                            ch.client != 0 && matches!(ch.userd_hold, UserdHold::Unconfirmed { .. })
                        });
                        if submits() != before {
                            assert!(!unconfirmed, "seed {seed}: submitted beside an unconfirmed hold");
                            let held = initial.iter().any(|h| matches!(h.0, UserdHold::Unconfirmed { .. }));
                            submitted_after_hold += u32::from(held);
                        }
                    }
                    assert_eq!(sent as usize, frees);
                });
            });
            unsafe { fixture_mmio_disable() };
        }
        assert!(refused_work > 0 && refused_published > 0 && submitted_after_hold > 0);
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn an_unconfirmed_channel_hold_leaves_the_runlist_unpatched_and_the_publication_pending() {
        const GPU: u32 = 7;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = VfVmmuSlot { pdb_flush_pending: true, ..ready_slot() };
                for written in [false, true] {
                    let hold = UserdHold::Unconfirmed { written };
                    let ch = VfChannel { gfid: G1, client: 1, handle: 3, userd_hold: hold, ..gpu.vf.channels[0] };
                    assert_eq!(publish_followed_channel(gpu, ch), Err(EIO));
                    assert!(gpu.vf.slots[G1].pdb_flush_pending);
                }
            });
        });
    }

    #[test]
    fn an_accepted_userd_move_disables_the_channel_until_its_runlist_is_patched() {
        use core::cell::Cell;
        struct Ram(Cell<u32>);
        impl ChannelRam for Ram {
            fn read(&self, _: u32) -> Result<u32, i32> {
                Ok(self.0.get())
            }
            fn write(&self, _: u32, value: u32) -> Result<(), i32> {
                self.0.set(if value == CHRAM_UPDATE_ENABLE_CHANNEL { CHRAM_ENABLE } else { 0 });
                Ok(())
            }
        }
        let mut vf = unsafe { crate::ga10x_gsp::Heap::<VfSession>::zeroed() }.unwrap();
        let vf = vf.get();
        vf.runlists[2].chram = 0x4000;
        let i = VfChannels::partition(G1).start;
        let old = VfChannelBacking { gpa: 0x1000, spa: 0x10_1000, bytes: VF_CHANNEL_USERD_BYTES };
        let new = VfChannelBacking { gpa: 0x2000, ..old };
        vf.channels[i] = VfChannel { gfid: G1, client: 1, handle: 3, runlist: 2, chid: 5, userd: old, ..vf.channels[i] };
        let ram = Ram(Cell::new(CHRAM_ENABLE));

        let ch = vf.follow_userd(&ram, G1, 1, 3, Some(old)).unwrap();
        assert!(ch.userd_update == UserdUpdate::Followed && ch.userd_hold == UserdHold::Open && ram.0.get() == CHRAM_ENABLE);

        let ch = vf.follow_userd(&ram, G1, 1, 3, Some(new)).unwrap();
        assert!(ch.userd == new && !ch.userd_lost && ch.userd_hold == UserdHold::Disabled && ram.0.get() == 0);
        assert_eq!(vf.enable_followed_channel(&ram, G1, 1, 3), Ok(()));
        assert!(vf.channels[i].userd_hold == UserdHold::Open && ram.0.get() == CHRAM_ENABLE);

        let ch = vf.follow_userd(&ram, G1, 1, 3, None).unwrap();
        assert!(ch.userd == new && ch.userd_lost && ch.userd_hold == UserdHold::Disabled && ram.0.get() == 0);
    }

    #[test]
    fn a_vf_that_fills_its_channel_partition_leaves_its_peers_theirs() {
        let mut vf = unsafe { crate::ga10x_gsp::Heap::<VfSession>::zeroed() }.unwrap();
        let vf = vf.get();
        for i in VfChannels::partition(G1) {
            vf.channels[i] = VfChannel { gfid: G1, client: 1, handle: 0x100 + i as u32, ..vf.channels[i] };
        }
        vf.channels[VfChannels::partition(G1).start].phase = VfChannelPhase::Retiring;
        assert_eq!(vf.free_channel_slot(G1), Err(status::NO_FREE_FIFOS));
        assert_eq!(vf.free_channel_slot(G2), Ok(VfChannels::partition(G2).start));
        assert_eq!(VfChannels::partition(G2).len(), VF_CHANNELS_PER_GFID);
        vf.channels[VfChannels::partition(G1).end - 1].client = 0;
        assert_eq!(vf.free_channel_slot(G1), Ok(VfChannels::partition(G1).end - 1));
    }

    #[test]
    fn a_root_allocation_refused_by_a_gate_creates_no_firmware_root() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                let gpu = ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.slots[G1].control_publication = Some((1, 4));
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(rm_status(Err(ENODEV))))
                );
                let gpu = ga10x::get(GPU).unwrap();
                assert_eq!(gpu.vf.firmware_client(G1, ROOT), Err(status::INVALID_CLIENT));
                assert!(gpu.vf.clients.iter().all(|c| c.handle == 0));
                gpu.vf.slots[G1].control_publication = None;
                wr32(&mut root, 8, ROOT + 1);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(status::INVALID_OBJECT_HANDLE))
                );
                assert!(ga10x::get(GPU).unwrap().vf.clients.iter().all(|c| c.handle == 0));
            });
        });
    }

    #[test]
    fn a_dup_of_a_tracked_space_needs_room_to_track_the_duplicate() {
        let mut vf: VfSession = unsafe { core::mem::zeroed() };
        for (i, space) in vf.va_spaces.iter_mut().enumerate() {
            *space = GspVaSpace { client: 1, handle: 0x100 + i as u32, ..*space };
        }
        assert_eq!(vf.dup_tracking(1, 0x900, 1, 0x100), Err(status::NO_MEMORY));
        assert_eq!(vf.dup_tracking(1, 0x900, 1, 0x7777), Ok(None));
        vf.va_spaces[5].client = 0;
        assert_eq!(vf.dup_tracking(1, 0x900, 1, 0x100), Ok(Some((0, 5))));
    }

    #[test]
    fn short_guest_blocks_fail_the_escape_instead_of_panicking() {
        const GPU: u32 = 7;
        const ROOT: u32 = 0x1234_0001;
        let alloc_reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES + 120];
        let replies = [(func::GSP_RM_ALLOC, 0, &alloc_reply[..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let _pool = crate::rmapi_node::lock_test_engine_pool();
                let _rmapi = crate::rmapi_node::test_rmapi_node();
                ga10x::get(GPU).unwrap().vf.slots[G1] = ready_slot();
                for (escape, needed) in [(0x29, 0x10), (0x2a, 0x20), (0x2b, 0x20), (0x34, 0x1c), (0x57, 0x40), (0x58, 0x30)] {
                    let mut top = [0; 0x40];
                    assert_eq!(forward_escape_gfid(GPU, Some(G1), escape, &mut top[..needed - 1], &mut []), None);
                }
                let mut root = [0; 0x30];
                for off in [0, 8] {
                    wr32(&mut root, off, ROOT);
                }
                wr32(&mut root, 12, 0x41);
                assert_eq!(
                    forward_escape_gfid(GPU, Some(G1), 0x2b, &mut root, &mut []),
                    Some(VfEscapeOutcome::Complete(NvStatus::OK))
                );
                for cmd in [
                    FIFO_UPDATE_CHANNEL_INFO,
                    CTRL_CMD_GPU_INITIALIZE_CTX,
                    CTRL_CMD_GPU_PROMOTE_CTX,
                    CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
                ] {
                    for len in [1, 7] {
                        let mut top = [0; 0x20];
                        for (off, value) in [(0, ROOT), (4, 0xcaf0_0020), (8, cmd)] {
                            wr32(&mut top, off, value);
                        }
                        let mut params = [0; 8];
                        assert_eq!(
                            forward_escape_gfid(GPU, Some(G1), 0x2a, &mut top, &mut params[..len]),
                            Some(VfEscapeOutcome::Complete(status::INVALID_PARAM_STRUCT)),
                            "{cmd:#x} {len}"
                        );
                    }
                }
                ga10x::get(GPU).unwrap().vf.clients = unsafe { core::mem::zeroed() };
            });
        });
    }

    #[test]
    fn a_kind_override_r580_cannot_carry_is_refused_instead_of_dropped() {
        const GPU: u32 = 7;
        let map = MapMemoryDmaPayload {
            client: 1,
            device: 2,
            dma: 3,
            memory: 4,
            offset: 0,
            length: 0x1000,
            flags: NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES,
            dma_offset: 0,
        };
        let mut top = [0u8; VF_MAP_MEMORY_DMA_BYTES];
        VfMapMemoryDma { map, kind_override: 0xfe }.encode(&mut top).unwrap();
        crate::ga10x_gsp::with_test_rpc_replies(&[], |gsp| {
            ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                assert!(!gpu.gmc());
                assert_eq!(map_vf_memory_dma(gpu, &mut top), NvStatus::NOT_SUPPORTED);
            });
        });
        // 620's v2C_05 payload carries it in the v03_00 padding.
        let mut wire = [0u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
        assert_eq!(map.encode_v2c05(0xfe, &mut wire), Ok(MAP_MEMORY_DMA_PAYLOAD_BYTES));
        assert_eq!((rd32(&wire, 0x20), rd32(&wire, 0x24)), (NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES, 0xfe));
    }

    #[test]
    fn vf_map_memory_dma_takes_the_stock_gsp_payload_shape() {
        let map = MapMemoryDmaPayload {
            client: 0xc1d0_0001,
            device: 0xcaf0_0001,
            dma: 0xd0a0_0001,
            memory: 0x0e0e_0001,
            offset: 0x1000,
            length: 0x2_0000,
            flags: 0x55,
            dma_offset: 0x7f_0000_0000,
        };
        let mut top = [0u8; VF_MAP_MEMORY_DMA_BYTES];
        VfMapMemoryDma { map, kind_override: 6 }.encode(&mut top).unwrap();
        // `NVOS46_PARAMETERS`: flags2 +0x24, kindOverride +0x28, dmaOffset +0x30.
        assert_eq!((rd32(&top, 0x24), rd32(&top, 0x28), rd64(&top, 0x30)), (0, 6, 0x7f_0000_0000));
        let mut wire = [0xa5u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
        assert_eq!(VfMapMemoryDma::decode(&top).unwrap().map.encode(&mut wire), Ok(MAP_MEMORY_DMA_PAYLOAD_BYTES));
        // `_nv054844rm`: RPC +0x20.. is payload +0x00..: handles, offset, length, flags, dmaOffset.
        assert_eq!(
            (rd32(&wire, 0x00), rd32(&wire, 0x04), rd32(&wire, 0x08), rd32(&wire, 0x0c)),
            (0xc1d0_0001, 0xcaf0_0001, 0xd0a0_0001, 0x0e0e_0001)
        );
        assert_eq!((rd64(&wire, 0x10), rd64(&wire, 0x18), rd32(&wire, 0x20)), (0x1000, 0x2_0000, 0x55));
        assert_eq!((rd32(&wire, 0x24), rd64(&wire, 0x28), rd32(&wire, 0x30)), (0, 0x7f_0000_0000, 0));
        assert!(MapMemoryDmaPayload::decode(&wire[..MAP_MEMORY_DMA_PAYLOAD_BYTES - 1]).is_err());
        VfMapMemoryDma::set_dma_offset(&mut top, 0x40_0000).unwrap();
        assert_eq!(VfMapMemoryDma::dma_offset(&top), Ok(0x40_0000));
        assert!(VfMapMemoryDma::decode(&top[..VF_MAP_MEMORY_DMA_BYTES - 1]).is_err());
    }

    #[test]
    fn vf_r620_resized_control_translates_gpu_info_v2_for_580_gsp() {
        use nv_rs_core::rmapi::r620_translate as r620;
        let mut params = [0u8; 588];
        // 2 entries: a 580-known index with INDEX_FORWARD_TO_PHYSICAL (bit 31) and an R620-only index (0x46).
        wr32(&mut params, 0, 2);
        wr32(&mut params, 4, 0x8000_0001);
        wr32(&mut params, 12, 0x8000_0046);
        wr32(&mut params, 16, 0x1234_5678);
        let target = r620::target_580_size(r620::CMD_GPU_GET_INFO_V2, params.len()).unwrap();
        assert_eq!(target, 564);
        let mut seen_len = 0usize;
        let st = forward_vf_r620_resized_with(
            r620::CMD_GPU_GET_INFO_V2,
            target,
            &mut params,
            |len, req_resp, fill, on_reply| {
                seen_len = len;
                let mut buf = [0u8; 564];
                fill(req_resp, &mut buf[..len]).unwrap();
                assert_eq!(rd32(&buf, 0), 1);
                assert_eq!(rd32(&buf, 4), 0x8000_0001);
                // Physical RM clears bit 31 and writes data.
                wr32(&mut buf, 4, 0x0000_0001);
                wr32(&mut buf, 8, 0xdead_beef);
                on_reply(&buf[..len], req_resp).unwrap();
                NvStatus::OK
            },
        );
        assert_eq!(st, NvStatus::OK);
        assert_eq!(seen_len, 564);
        assert_eq!(rd32(&params, 4), 0x0000_0001);
        assert_eq!(rd32(&params, 8), 0xdead_beef);
        assert_eq!(rd32(&params, 12), 0x0000_0046);
        assert_eq!(rd32(&params, 16), 0);
    }

    #[test]
    fn vf_alloc_params_truncates_r620_tsg_and_ctxshare_for_580_gsp() {
        let mut tsg = [0u8; 32];
        assert_eq!(vf_alloc_params_for_firmware(false, 0xa06c, &mut tsg).len(), 20);
        assert_eq!(vf_alloc_params_for_firmware(true, 0xa06c, &mut tsg).len(), 32);
        let mut ctxshare = [0u8; 16];
        assert_eq!(vf_alloc_params_for_firmware(false, 0x9067, &mut ctxshare).len(), 12);
        assert_eq!(vf_alloc_params_for_firmware(true, 0x9067, &mut ctxshare).len(), 16);
        let mut other = [0u8; 32];
        assert_eq!(vf_alloc_params_for_firmware(false, 0x90f1, &mut other).len(), 32);
    }

    #[test]
    fn vf_answer_license_control_preserves_ok_payloads_and_only_zeroes_not_supported() {
        const CMD_108: u32 = nv_rs_core::rmapi::r620_translate::CMD_BINARY_API_108;
        const CMD_109: u32 = 0x2081_0109;

        // 0x2081_0108: OK with byte 0 == 0 sets byte 0 = 1 while preserving trailing bytes.
        let mut p108 = [0x5au8; 16];
        p108[0] = 0;
        assert_eq!(vf_answer_license_control(CMD_108, NvStatus::OK, &mut p108), NvStatus::OK);
        assert_eq!(p108[0], 1);
        assert!(p108[1..].iter().all(|&b| b == 0x5a));

        // 0x2081_0109: OK already reporting licensed (state == 2) is returned completely unchanged.
        let mut already_licensed = [0xabu8; 176];
        wr32(&mut already_licensed, 0, 2);
        assert_eq!(
            vf_answer_license_control(CMD_109, NvStatus::OK, &mut already_licensed),
            NvStatus::OK
        );
        assert_eq!(rd32(&already_licensed, 0), 2);
        assert!(already_licensed[4..].iter().all(|&b| b == 0xab));

        // 0x2081_0109: OK reporting unlicensed updates only the state word and preserves bytes 4..
        let mut ok_unlicensed = [0xcdu8; 176];
        wr32(&mut ok_unlicensed, 0, 1);
        assert_eq!(
            vf_answer_license_control(CMD_109, NvStatus::OK, &mut ok_unlicensed),
            NvStatus::OK
        );
        assert_eq!(rd32(&ok_unlicensed, 0), 2);
        assert!(ok_unlicensed[4..].iter().all(|&b| b == 0xcd));

        // 0x2081_0109: NOT_SUPPORTED fallback zeroes the buffer and sets state = 2.
        let mut not_supported = [0xefu8; 176];
        assert_eq!(
            vf_answer_license_control(CMD_109, NvStatus::NOT_SUPPORTED, &mut not_supported),
            NvStatus::OK
        );
        assert_eq!(rd32(&not_supported, 0), 2);
        assert!(not_supported[4..].iter().all(|&b| b == 0));

        // 0x2081_0109: other errors are returned unmodified.
        let mut err_buf = [0x33u8; 176];
        assert_eq!(
            vf_answer_license_control(CMD_109, status::INVALID_CLIENT, &mut err_buf),
            status::INVALID_CLIENT
        );
        assert!(err_buf.iter().all(|&b| b == 0x33));
    }

    #[test]
    fn vf_promote_fault_method_buffers_requires_live_tsg_with_promoted_buffers() {
        const GPU: u32 = 0x7109;
        const ROOT: u32 = 0xc1d0_0001;
        const DEV: u32 = 0x0080_0001;
        const TSG: u32 = 0xa06c_0001;
        let g1 = Gfid::new(1).unwrap();
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = ga10x::get(GPU).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[g1] = slot;
                gpu.vf.clients[0] = VfClient { gfid: g1, guest: ROOT, handle: ROOT, ..gpu.vf.clients[0] };

                let mut p = [0u8; 0x54];
                wr32(&mut p, 0x50, 2);

                // Unknown / non-TSG handle is rejected without sending any GSP-RM RPC.
                assert_eq!(
                    forward_vf_control(
                        gpu,
                        0,
                        slot,
                        0xbeef,
                        CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                        &mut VfParams(&mut p),
                    ),
                    status::INVALID_OBJECT_HANDLE
                );

                // A TSG without promoted method buffers is rejected.
                gpu.objs.record_test_tsg(ROOT, DEV, TSG);
                assert_eq!(
                    forward_vf_control(
                        gpu,
                        0,
                        slot,
                        TSG,
                        CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                        &mut VfParams(&mut p),
                    ),
                    status::INVALID_OBJECT_HANDLE
                );

                // A live TSG with promoted host-owned method buffers succeeds without re-promoting.
                gpu.objs.record_test_tsg_promoted(ROOT, DEV, TSG);
                assert_eq!(
                    forward_vf_control(
                        gpu,
                        0,
                        slot,
                        TSG,
                        CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                        &mut VfParams(&mut p),
                    ),
                    NvStatus::OK
                );
            });
        });
    }

    #[test]
    fn failed_first_vf_provision_rollback_preserves_pf_fecs_event_buffer() {
        static RESERVATION: VfReservation = VfReservation(AtomicU32::new(VF_RESERVATION_SCRUBBING));
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(0x710a, gsp, || {
                let gpu = crate::ga10x::get(0x710a).unwrap();
                gpu.gr_global_pa[9] = 0x4000_0000;
                gpu.gr_global_size[9] = 0x20000;
                gpu.golden_done = false;
                gpu.golden_fecs_promoted = false;

                // Held incomplete golden attempt or early FECS_EVENT promotion rejects VF reservation
                // up front without releasing the boot-time FECS_EVENT backing.
                gpu.golden_held.held = true;
                assert!(!reserve_vf_vmmu(gpu, G1, 0x1000_0000, &RESERVATION));
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);
                gpu.golden_held.held = false;
                gpu.golden_fecs_promoted = true;
                assert!(!reserve_vf_vmmu(gpu, G1, 0x1000_0000, &RESERVATION));
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);
                gpu.golden_fecs_promoted = false;

                // Reserving a VF suppresses golden FECS_EVENT promotion while keeping the boot buffer
                // intact so rollback restores ordinary PF golden capture with id 9.
                assert!(gpu.fecs_event_allows_vgpu_host());
                assert!(gpu.golden_promotes_fecs_event());
                RESERVATION.set_state(VF_RESERVATION_SCRUBBING);
                gpu.vf.slots[G1] = VfVmmuSlot {
                    reservation: Some(&RESERVATION),
                    ready: false,
                    ..ready_slot()
                };
                assert!(gpu.vgpu_host());
                assert!(!gpu.golden_promotes_fecs_event());
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);
                assert_eq!(gpu.gr_global_size[9], 0x20000);

                // Rollback clears the reservation; the PF keeps its boot-time FECS_EVENT allocation.
                gpu.vf.slots[G1].finish_retirement();
                assert!(!gpu.vgpu_host());
                assert_eq!(gpu.gr_global_pa[9], 0x4000_0000);
                assert_eq!(gpu.gr_global_size[9], 0x20000);
                assert!(gpu.golden_promotes_fecs_event());

                // Only after provisioning succeeds is the unused boot-time FECS_EVENT buffer dropped.
                assert!(gpu.prepare_fecs_event_for_vgpu_host());
                assert_eq!(gpu.gr_global_pa[9], 0);
                assert_eq!(gpu.gr_global_size[9], 0);
            });
        });
    }

    #[test]
    fn unreadable_ramfc_userd_keeps_publication_pending_and_retryable() {
        const GPU: u32 = 0x710b;
        const ROOT: u32 = 0x1234_0011;
        const CHANNEL: u32 = 0xcaf0_0040;
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[G1] = slot;
                let userd = VfChannelBacking { gpa: 0x1000, spa: slot.base + 0x1000, bytes: VF_CHANNEL_USERD_BYTES };
                let instance = VfChannelBacking { gpa: 0x2000, spa: slot.base + 0x2000, bytes: 0x1000 };
                gpu.vf.channels[0] = VfChannel {
                    gfid: G1,
                    client: ROOT,
                    handle: CHANNEL,
                    userd,
                    instance,
                    userd_update: UserdUpdate::Unconfirmed,
                    userd_lost: false,
                    ..gpu.vf.channels[0]
                };
                gpu.vf.slots[G1].control_publication = Some((ROOT, CHANNEL));

                // 1. A transient RAMFC read failure (explicit error or all-ones 32/64-bit readback)
                //    returns Err(EIO) without marking `userd_lost` or advancing `userd_update` to
                //    `Followed`, keeping publication retryable.
                for unreadable in [
                    Err(EIO),
                    Ok(u64::MAX),
                    Ok(u64::from(u32::MAX)),
                    Ok(u64::from(u32::MAX) << 32),
                ] {
                    assert_eq!(
                        follow_vf_userd_with(gpu, slot, G1, ROOT, CHANNEL, |_, _| unreadable).err(),
                        Some(EIO)
                    );
                    let ch = gpu.vf.channels[0];
                    assert_eq!(ch.userd_update, UserdUpdate::Unconfirmed);
                    assert!(!ch.userd_lost);
                    assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                }

                // 2. Once MMIO recovers, retrying reads the new valid VF USERD from RAMFC,
                //    updates `ch.userd`, and advances to `Followed` without `userd_lost`.
                let new_userd_spa = slot.base + 0x1800;
                let updated = follow_vf_userd_with(gpu, slot, G1, ROOT, CHANNEL, |_, _| Ok(new_userd_spa))
                    .unwrap()
                    .unwrap();
                assert_eq!(updated.userd_update, UserdUpdate::Followed);
                assert!(!updated.userd_lost);
                assert_eq!(updated.userd.spa, new_userd_spa);

                // 3. A successfully read USERD outside the VF still marks `userd_lost` and `Followed`.
                let lost = follow_vf_userd_with(gpu, slot, G1, ROOT, CHANNEL, |_, _| Ok(0x00ff_ffff_fe00))
                    .unwrap()
                    .unwrap();
                assert_eq!(lost.userd_update, UserdUpdate::Followed);
                assert!(lost.userd_lost);

                gpu.vf.channels[0] = VfChannel { client: 0, ..gpu.vf.channels[0] };
                gpu.vf.slots[G1].control_publication = None;
            });
        });
    }

    #[test]
    fn read_runlist_submit_rejects_errors_and_all_ones_while_allowing_empty_runlist() {
        struct MockRunlistRam {
            lo: Result<u32, i32>,
            hi: Result<u32, i32>,
            submit: Result<u32, i32>,
        }
        impl ChannelRam for MockRunlistRam {
            fn read(&self, reg: u32) -> Result<u32, i32> {
                match reg {
                    0x1080 => self.lo,
                    0x1084 => self.hi,
                    0x1088 => self.submit,
                    _ => Err(EIO),
                }
            }
            fn write(&self, _reg: u32, _value: u32) -> Result<(), i32> {
                Ok(())
            }
        }

        // Valid empty runlist (base == 0, count == 0) is accepted.
        let empty = MockRunlistRam { lo: Ok(0), hi: Ok(0), submit: Ok(0) };
        assert_eq!(read_runlist_submit(&empty, 0x1000), Ok((0, 0, 0)));

        // Valid populated runlist is accepted.
        let populated = MockRunlistRam { lo: Ok(0x0010_0001), hi: Ok(0x1), submit: Ok(4) };
        assert_eq!(read_runlist_submit(&populated, 0x1000), Ok((0x0010_0001, 0x1, 4)));

        // Checked MMIO read error is rejected.
        let io_err = MockRunlistRam { lo: Err(-19), hi: Ok(0), submit: Ok(0) };
        assert_eq!(read_runlist_submit(&io_err, 0x1000), Err(EIO));

        // Unavailable-device all-ones readback is rejected before scanning.
        let all_ones = MockRunlistRam { lo: Ok(u32::MAX), hi: Ok(u32::MAX), submit: Ok(u32::MAX) };
        assert_eq!(read_runlist_submit(&all_ones, 0x1000), Err(EIO));
        let partial_ones = MockRunlistRam { lo: Ok(0x0010_0000), hi: Ok(0), submit: Ok(u32::MAX) };
        assert_eq!(read_runlist_submit(&partial_ones, 0x1000), Err(EIO));
    }

    #[test]
    fn unconfirmed_copy_explicit_vas_free_retry_confirms_absence_and_clears_fence() {
        const GPU: u32 = 0x710c;
        const ROOT: u32 = 0x1234_0055;
        const DEV: u32 = 0x0080_0055;
        const VAS: u32 = 0x90f1_0055;
        let replies = [
            (func::FREE, status::OBJECT_NOT_FOUND.0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::OBJECT_NOT_FOUND.0, &[][..]),
            (func::FREE, status::TIMEOUT.0, &[][..]),
            (func::FREE, status::INVALID_OBJECT_HANDLE.0, &[][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                let slot = ready_slot();
                gpu.vf.slots[G1] = slot;
                gpu.vf.clients[0] = VfClient {
                    gfid: G1,
                    guest: ROOT,
                    handle: ROOT,
                    device: DEV,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                gpu.vf.va_spaces[0] = GspVaSpace {
                    gfid: G1,
                    client: ROOT,
                    handle: VAS,
                    pde3: 0x1000,
                    ..gpu.vf.va_spaces[0]
                };
                let req = [0u8; COPY_PDES_BYTES];
                gpu.vf.pending_pde_copies[G1].record(ROOT, VAS, VAS, &req, [0; 3]);

                // 1. First FREE returning OBJECT_NOT_FOUND without a prior ambiguous FREE is
                //    rejected and leaves the COPY fence active.
                assert_eq!(
                    free_vf_object_settling_copy(gpu, G1, slot, 0, DEV, VAS),
                    status::OBJECT_NOT_FOUND
                );
                assert!(gpu.vf.pending_pde_copies[G1].active());
                assert!(!gpu.vf.pending_pde_copies[G1].free_pending);
                assert_eq!(gpu.vf.va_spaces[0].client, ROOT);

                // 2. Ambiguous FREE (timeout) records `free_pending = true` on the pending COPY.
                assert_eq!(
                    free_vf_object_settling_copy(gpu, G1, slot, 0, DEV, VAS),
                    status::TIMEOUT
                );
                assert!(gpu.vf.pending_pde_copies[G1].active());
                assert!(gpu.vf.pending_pde_copies[G1].free_pending);

                // 3. Matching retry FREE returning OBJECT_NOT_FOUND confirms absence, returns OK,
                //    and clears both `free_pending` and the COPY fence.
                assert_eq!(
                    free_vf_object_settling_copy(gpu, G1, slot, 0, DEV, VAS),
                    NvStatus::OK
                );
                assert!(!gpu.vf.pending_pde_copies[G1].active());
                assert!(!gpu.vf.pending_pde_copies[G1].free_pending);
                assert_eq!(gpu.vf.va_spaces[0].client, 0);

                // 4. Repeat for INVALID_OBJECT_HANDLE on retry.
                gpu.vf.va_spaces[0] = GspVaSpace {
                    gfid: G1,
                    client: ROOT,
                    handle: VAS,
                    pde3: 0x1000,
                    ..gpu.vf.va_spaces[0]
                };
                gpu.vf.pending_pde_copies[G1].record(ROOT, VAS, VAS, &req, [0; 3]);
                assert_eq!(
                    free_vf_object_settling_copy(gpu, G1, slot, 0, DEV, VAS),
                    status::TIMEOUT
                );
                assert!(gpu.vf.pending_pde_copies[G1].free_pending);
                assert_eq!(
                    free_vf_object_settling_copy(gpu, G1, slot, 0, DEV, VAS),
                    NvStatus::OK
                );
                assert!(!gpu.vf.pending_pde_copies[G1].active());
                assert!(!gpu.vf.pending_pde_copies[G1].free_pending);
                assert_eq!(gpu.vf.va_spaces[0].client, 0);

                gpu.vf.clients[0].handle = 0;
            });
        });
    }

    #[test]
    fn check_runlist_word_rejects_all_ones_and_io_errors() {
        assert_eq!(check_runlist_word(Ok(0)), Ok(0));
        assert_eq!(check_runlist_word(Ok(0x0000_0001)), Ok(0x0000_0001));
        assert_eq!(check_runlist_word(Ok(0xffff_fffe)), Ok(0xffff_fffe));
        assert_eq!(check_runlist_word(Ok(u32::MAX)), Err(EIO));
        assert_eq!(check_runlist_word(Err(-19)), Err(-19));
    }

    #[test]
    fn patch_vf_pdb_entries_propagates_read_and_write_errors_and_keeps_flush_pending() {
        let slot_base = 0x1000_0000u64;
        let slot_bytes = 0x0400_0000u64;
        let instance = VfChannelBacking {
            gpa: 0x2000,
            spa: slot_base + 0x2000,
            bytes: 0x1000,
        };

        // Valid readable entry needing no translation (sysmem aperture = 2) succeeds without setting flush.
        let mut flush_pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        let mut writes = 0usize;
        assert_eq!(
            patch_vf_pdb_entries(
                slot_base,
                slot_bytes,
                instance,
                &mut flush_pending,
                &mut pending_write,
                |_| Ok(0x0002_0002),
                |_, _| {
                    writes += 1;
                    Ok(())
                },
            ),
            Ok(())
        );
        assert!(!flush_pending);
        assert!(!pending_write.active);
        assert_eq!(writes, 0);

        // All-ones low or high half or IO error fails before publication.
        assert_eq!(check_pdb_entry(Ok(u64::from(u32::MAX))), Err(EIO));
        assert_eq!(check_pdb_entry(Ok(u64::from(u32::MAX) << 32)), Err(EIO));
        assert_eq!(check_pdb_entry(Err(-19)), Err(-19));
        let mut flush_pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        assert_eq!(
            patch_vf_pdb_entries(
                slot_base,
                slot_bytes,
                instance,
                &mut flush_pending,
                &mut pending_write,
                |addr| {
                    if addr == instance.spa + 0x200 {
                        Ok(u64::from(u32::MAX))
                    } else {
                        Ok(0)
                    }
                },
                |_, _| Ok(()),
            ),
            Err(EIO)
        );
        assert!(!flush_pending);
        assert!(!pending_write.active);

        // Confirmed write failure propagates error and retains pdb_flush_pending and pending_write for retry.
        let mut flush_pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        let mut wrote_first = false;
        let res = patch_vf_pdb_entries(
            slot_base,
            slot_bytes,
            instance,
            &mut flush_pending,
            &mut pending_write,
            |addr| {
                if addr == instance.spa + 0x200 || addr == instance.spa + 0x2a0 {
                    Ok((slot_base + 0x4000) | 0x0000_0000)
                } else {
                    Ok(0x0002_0002)
                }
            },
            |addr, patched| {
                assert_eq!(patched, 0x4000);
                if addr == instance.spa + 0x200 {
                    wrote_first = true;
                    Ok(())
                } else {
                    Err(EIO)
                }
            },
        );
        assert_eq!(res, Err(EIO));
        assert!(wrote_first);
        assert!(flush_pending);
        assert_eq!(
            pending_write,
            PendingPdbWrite { addr: instance.spa + 0x2a0, value: 0x4000, rev: 0, active: true }
        );

        // Half-written PDB (low dword written, high dword failed) leaves a mixed value outside the
        // VF slot range; retry must finish the recorded write before scanning and clear pending_write
        // only after the confirmed write succeeds.
        let high_slot_base = 0x2_4000_0000u64;
        let high_instance = VfChannelBacking {
            gpa: 0x2000,
            spa: high_slot_base + 0x2000,
            bytes: 0x1000,
        };
        let pdb_addr = high_instance.spa + 0x200;
        let mem_pdb = core::cell::Cell::new(high_slot_base + 0x1000);
        let mut flush_pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        let res = patch_vf_pdb_entries(
            high_slot_base,
            slot_bytes,
            high_instance,
            &mut flush_pending,
            &mut pending_write,
            |addr| Ok(if addr == pdb_addr { mem_pdb.get() } else { 0x0002_0002 }),
            |addr, patched| {
                assert_eq!(addr, pdb_addr);
                assert_eq!(patched, 0x1000);
                // Simulate low-dword write succeeding while high-dword write fails.
                mem_pdb.set((mem_pdb.get() & 0xffff_ffff_0000_0000) | u64::from(patched as u32));
                Err(EIO)
            },
        );
        assert_eq!(res, Err(EIO));
        assert_eq!(mem_pdb.get(), 0x2_0000_1000); // mixed entry outside [high_slot_base, high_slot_base + slot_bytes)
        assert!(flush_pending);
        assert!(pending_write.active);

        // Retry repairs the mixed entry and clears pending_write once confirmed.
        let res_retry = patch_vf_pdb_entries(
            high_slot_base,
            slot_bytes,
            high_instance,
            &mut flush_pending,
            &mut pending_write,
            |addr| Ok(if addr == pdb_addr { mem_pdb.get() } else { 0x0002_0002 }),
            |addr, patched| {
                assert_eq!(addr, pdb_addr);
                mem_pdb.set(patched);
                Ok(())
            },
        );
        assert_eq!(res_retry, Ok(()));
        assert_eq!(mem_pdb.get(), 0x1000);
        assert!(!pending_write.active);
    }

    #[test]
    fn work_submit_doorbell_preserves_invalid_address_across_channel_release() {
        const GPU: u32 = 0x710c;
        const ROOT: u32 = 0x1234_0012;
        const CHANNEL: u32 = 0xcaf0_0041;
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    let slot = ready_slot();
                    gpu.vf.slots[G1] = slot;
                    gpu.vf.clients[0] = VfClient { gfid: G1, guest: ROOT, handle: ROOT, ..gpu.vf.clients[0] };
                    let userd = VfChannelBacking { gpa: 0x1000, spa: slot.base + 0x1000, bytes: VF_CHANNEL_USERD_BYTES };
                    let instance = VfChannelBacking { gpa: 0x2000, spa: slot.base + 0x2000, bytes: 0x1000 };
                    let idx = VfChannels::partition(G1).start;
                    gpu.vf.channels[idx] = VfChannel {
                        gfid: G1,
                        client: ROOT,
                        handle: CHANNEL,
                        userd,
                        instance,
                        userd_update: UserdUpdate::Followed,
                        userd_lost: true,
                        ..gpu.vf.channels[idx]
                    };
                    gpu.vf.slots[G1].set_control_publication(Some((ROOT, CHANNEL)));
                }

                // 1. Work-submit doorbell hits the pending publication with `userd_lost` and
                //    returns EIO without submitting work.
                let mut submitted = false;
                assert_eq!(
                    submit_vf_doorbell(GPU, G1, 0, |_| {
                        submitted = true;
                        Ok(())
                    }),
                    Err(EIO)
                );
                assert!(!submitted);
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                }
                assert!(!take_vf_retired_control_publication_invalid_address(GPU, G1));

                // 2. While the channel's FREE is unconfirmed, `complete_vf_control_publication`
                //    still surfaces the known INVALID_ADDRESS error without clearing the latch,
                //    whereas a non-live channel without `userd_lost` returns EIO.
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    let idx = VfChannels::partition(G1).start;
                    gpu.vf.channels[idx].lifetime = RmObjectLifetime::FreeUnconfirmed;
                }
                assert_eq!(
                    complete_vf_control_publication(GPU, G1),
                    Err(nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS)
                );
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                    let idx = VfChannels::partition(G1).start;
                    gpu.vf.channels[idx].userd_lost = false;
                }
                assert_eq!(complete_vf_control_publication(GPU, G1), Err(EIO));
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                    let idx = VfChannels::partition(G1).start;
                    gpu.vf.channels[idx].userd_lost = true;
                    gpu.vf.channels[idx].lifetime = RmObjectLifetime::Live;
                }

                // 3. Channel teardown clears the latch and preserves the terminal INVALID_ADDRESS
                //    result until the mediator consumes it once.
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    release_vf_subtree_channels(gpu, ROOT, CHANNEL);
                    assert_eq!(gpu.vf.slots[G1].control_publication, None);
                }
                assert!(take_vf_retired_control_publication_invalid_address(GPU, G1));
                assert!(!take_vf_retired_control_publication_invalid_address(GPU, G1));

                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    gpu.vf.clients[0] = VfClient { handle: 0, ..gpu.vf.clients[0] };
                }
            });
        });
    }

    #[test]
    fn unconfirmed_root_or_device_free_blocks_control_publication_without_enabling_channel() {
        const GPU: u32 = 0x710d;
        const ROOT: u32 = 0x1234_0013;
        const DEVICE: u32 = 0xcaf0_0023;
        const CHANNEL: u32 = 0xcaf0_0042;
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                for (unconfirmed_root, release_object) in [(true, ROOT), (false, DEVICE)] {
                    {
                        let gpu = crate::ga10x::get(GPU).unwrap();
                        let slot = ready_slot();
                        gpu.vf.slots[G1] = slot;
                        gpu.vf.clients[0] = VfClient {
                            gfid: G1,
                            guest: ROOT,
                            handle: ROOT,
                            device: DEVICE,
                            root_lifetime: if unconfirmed_root {
                                RmObjectLifetime::FreeUnconfirmed
                            } else {
                                RmObjectLifetime::Live
                            },
                            device_lifetime: if unconfirmed_root {
                                RmObjectLifetime::Live
                            } else {
                                RmObjectLifetime::FreeUnconfirmed
                            },
                            ..gpu.vf.clients[0]
                        };
                        let userd = VfChannelBacking {
                            gpa: 0x1000,
                            spa: slot.base + 0x1000,
                            bytes: VF_CHANNEL_USERD_BYTES,
                        };
                        let instance = VfChannelBacking {
                            gpa: 0x2000,
                            spa: slot.base + 0x2000,
                            bytes: 0x1000,
                        };
                        let idx = VfChannels::partition(G1).start;
                        gpu.vf.channels[idx] = VfChannel {
                            gfid: G1,
                            client: ROOT,
                            handle: CHANNEL,
                            userd,
                            instance,
                            userd_update: UserdUpdate::Followed,
                            userd_hold: UserdHold::Disabled,
                            userd_lost: false,
                            lifetime: RmObjectLifetime::Live,
                            ..gpu.vf.channels[idx]
                        };
                        gpu.vf.slots[G1].set_control_publication(Some((ROOT, CHANNEL)));
                    }

                    // While the owning root or device FREE is unconfirmed, publication must fail
                    // with EIO (when USERD is not lost) without enabling the channel or clearing
                    // the publication latch.
                    {
                        let gpu = crate::ga10x::get(GPU).unwrap();
                        assert_eq!(complete_vf_control_publication_locked(gpu, G1), Err(EIO));
                        assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                        let idx = VfChannels::partition(G1).start;
                        assert_eq!(gpu.vf.channels[idx].userd_hold, UserdHold::Disabled);

                        // If `userd_lost` is already known, surface CONTROL_PUBLICATION_INVALID_ADDRESS
                        // without touching CHRAM/RAMFC or clearing the latch.
                        gpu.vf.channels[idx].userd_lost = true;
                        assert_eq!(
                            complete_vf_control_publication_locked(gpu, G1),
                            Err(nv_rs_core::vgpu_mediator::CONTROL_PUBLICATION_INVALID_ADDRESS)
                        );
                        assert_eq!(gpu.vf.slots[G1].control_publication, Some((ROOT, CHANNEL)));
                        assert_eq!(gpu.vf.channels[idx].userd_hold, UserdHold::Disabled);

                        // Confirmed teardown of the root/device still clears the latch and
                        // preserves the terminal INVALID_ADDRESS result.
                        release_vf_subtree_channels(gpu, ROOT, release_object);
                        assert_eq!(gpu.vf.slots[G1].control_publication, None);
                    }
                    assert!(take_vf_retired_control_publication_invalid_address(GPU, G1));
                    assert!(!take_vf_retired_control_publication_invalid_address(GPU, G1));

                    {
                        let gpu = crate::ga10x::get(GPU).unwrap();
                        gpu.vf.clients[0] = VfClient {
                            handle: 0,
                            device: 0,
                            root_lifetime: RmObjectLifetime::Live,
                            device_lifetime: RmObjectLifetime::Live,
                            ..gpu.vf.clients[0]
                        };
                    }
                }
            });
        });
    }

    #[test]
    fn cancelled_vf_scrub_after_last_window_does_not_publish() {
        static RESERVATION: VfReservation = VfReservation(AtomicU32::new(VF_RESERVATION_SCRUBBING));
        const GPU: u32 = 0x710b;
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                RESERVATION.set_state(VF_RESERVATION_SCRUBBING);
                let slot = VfVmmuSlot {
                    reservation: Some(&RESERVATION),
                    ready: false,
                    scrub_flush_pending: true,
                    ..ready_slot()
                };
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    gpu.vf.slots[G1] = slot;
                    // Quarantine or teardown cancels scrubs after the last zero window completes.
                    gpu.vf.cancel_scrubs();
                    assert_eq!(RESERVATION.state(), VF_RESERVATION_OWNED);
                }
                assert!(pf(GPU).is_some());
                assert_eq!(
                    finish_provision_vf_vmmu(GPU, G1, slot, &RESERVATION, true),
                    VfProvision::Retiring
                );
                let gpu = crate::ga10x::get(GPU).unwrap();
                assert!(gpu.vf.slot(G1).is_none());
                assert!(!gpu.vf.slots[G1].ready);
                assert!(matches_reservation(&gpu.vf, G1, &RESERVATION));
                assert!(!RESERVATION.released());
                gpu.vf.slots[G1].finish_retirement();
            });
        });
    }

    #[test]
    fn typed_channel_alloc_rejects_non_gpfifo_classes_before_firmware_rpc() {
        const GPU: u32 = 0x710c;
        const ROOT: u32 = 0xc1d0_1201;
        const DEV: u32 = 0x0080_1201;
        const CH: u32 = 0xc76f_1201;
        // Confirm every translated Ada/Hopper channel class is accepted by the classifier.
        for gpfifo in [0xc56f, 0xc76f, 0xc86f, 0xc96f, 0xca6f, 0xcb6f] {
            assert!(is_gpfifo_class(gpfifo));
        }
        let replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                {
                    let gpu = crate::ga10x::get(GPU).unwrap();
                    gpu.vf.slots[G1] = ready_slot();
                    gpu.vf.clients[0] = VfClient {
                        handle: ROOT,
                        guest: ROOT,
                        device: DEV,
                        gfid: G1,
                        root_lifetime: RmObjectLifetime::Live,
                        device_lifetime: RmObjectLifetime::Live,
                        pending_device: VfChildObject::EMPTY,
                        temporary_vas: VfChildObject::EMPTY,
                    };
                }
                assert!(pf(GPU).is_some());
                for non_channel in [0xa06c, 0x90f1, 0x0040, 0x0080, 0xc7b5] {
                    assert_eq!(
                        vf_alloc_channel_dma_gsp(GPU, G1, ROOT, DEV, CH, non_channel, 0, &[0; 0xd8]),
                        Some((status::INVALID_CLASS, 0))
                    );
                }
                let gpu = crate::ga10x::get(GPU).unwrap();
                assert!(gpu.vf.channels.of(G1).iter().all(|ch| ch.client == 0));
            });
        });
    }

    #[test]
    fn reserved_pde_scan_and_snapshot_reject_all_ones_read_and_repair_split_write() {
        use crate::ga10x_mem::PraminFixture;

        let slot = VfVmmuSlot { base: 0x12_0000_0000, bytes: 0x2000, ..ready_slot() };
        // Unreadable all-ones entry in PDE0 big/small slots and in pre-COPY snapshot must fail with EIO.
        let mut memory = [0, 0, u64::MAX, 0];
        let mut pramin = PraminFixture {
            read_error_at: u32::MAX,
            memory: memory.as_mut_ptr() as usize,
            memory_bytes: 32,
            ..PraminFixture::default()
        };
        let fixture = &raw mut pramin;
        let mut mem: Ga10xMem = unsafe { core::mem::zeroed() };
        mem.regs = Regs(fixture.cast());
        assert_eq!(read_vf_reserved_pde_entry(&mem, 16), Err(EIO));

        let mut levels: ReservedPdeLevels = [(0, 0, 0); COPY_PDE_LEVELS];
        levels[0] = (16, 16, 21);
        let mut pending = false;
        let mut pending_write = PendingPdbWrite::NONE;
        // All-ones in both halves or either 32-bit half of `big` fails before PDE format checks.
        for sentinel in [u64::MAX, 0x0000_0000_ffff_ffff, 0xffff_ffff_0000_0000] {
            memory[2] = sentinel;
            assert_eq!(read_vf_reserved_pde_entry(&mem, 16), Err(EIO));
            assert_eq!(
                convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
                Err(EIO)
            );
        }
        // Valid non-video `big` (0) is skipped; all-ones in either half of `entry` fails before PDE format checks.
        memory[2] = 0;
        for sentinel in [u64::MAX, 0x0000_0000_ffff_ffff, 0xffff_ffff_0000_0000] {
            memory[3] = sentinel;
            assert_eq!(read_vf_reserved_pde_entry(&mem, 24), Err(EIO));
            assert_eq!(
                convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
                Err(EIO)
            );
        }
        // Valid non-video entries are still skipped cleanly.
        memory[3] = 0x0000_0004;
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Ok(false)
        );

        // Split write on SPA >= 64 GiB (0x12_0000_1000 -> GPA 0x1000): low dword lands while
        // high dword stays stale, leaving a mixed entry outside the VF span. Retry must replay
        // the intended GPA value from `pending_write` and clear it only once confirmed.
        let spa_entry = (((slot.base + 0x1000) >> 4) & PDE_ADDRESS) | VIDEO_APERTURE;
        let gpa_entry = ((0x1000u64 >> 4) & PDE_ADDRESS) | VIDEO_APERTURE;
        memory[1] = spa_entry;
        levels[0] = (8, 8, 38);
        unsafe { (*fixture).drop_writes = true };
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Err(EIO)
        );
        assert!(pending);
        assert_eq!(pending_write, PendingPdbWrite { addr: 8, value: gpa_entry, rev: 0, active: true });
        // Corrupt the table entry to the mixed low/high half-written word outside slot.base.
        memory[1] = (spa_entry & 0xffff_ffff_0000_0000) | u64::from(gpa_entry as u32);
        unsafe { (*fixture).drop_writes = false };
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(&mem, &mut pending, &mut pending_write, 0, slot, 0, &levels, None),
            Ok(true)
        );
        assert!(!pending_write.active);
        assert_eq!(memory[1], gpa_entry);
    }

    #[test]
    fn vf_alloc_memory_rejects_mismatched_page_count_before_rpc() {
        const GPU: u32 = 0x710d;
        const ROOT: u32 = 0xc1d0_1301;
        const DEV: u32 = 0x0080_1301;
        const MEM: u32 = 0x0040_1301;
        let one_pte = 1u64.to_le_bytes();

        // Mismatched page_count must fail with INVALID_ARGUMENT before sending any RPC.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                assert_eq!(
                    vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 1, 0, 0, 0, &[]),
                    Some(NvStatus::INVALID_ARGUMENT)
                );
                assert_eq!(
                    vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 0, 0, 0, 0, &one_pte),
                    Some(NvStatus::INVALID_ARGUMENT)
                );
                assert_eq!(
                    vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 2, 0, 0, 0, &one_pte),
                    Some(NvStatus::INVALID_ARGUMENT)
                );
            });
        });

        // Matching page_count == ptes proceeds to ALLOC_MEMORY RPC.
        let ok_reply = [(func::ALLOC_MEMORY, 0u32, &[0u8; 0x38][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                assert_eq!(
                    vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 1, 0, 0, 0, &one_pte),
                    Some(NvStatus::OK)
                );
            });
        });
    }

    #[test]
    fn vf_alloc_memory_rejects_nonzero_idr_before_rpc() {
        const GPU: u32 = 0x710f;
        const ROOT: u32 = 0xc1d0_1302;
        const DEV: u32 = 0x0080_1302;
        const MEM: u32 = 0x0040_1302;
        let one_pte = 1u64.to_le_bytes();

        // Any nonzero PTE indirection (`idr`) must fail with NOT_SUPPORTED before sending an RPC,
        // even when `page_count` matches the supplied PTE entry count.
        let no_replies: [(u32, u32, &[u8]); 0] = [];
        crate::ga10x_gsp::with_test_rpc_replies(&no_replies, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                for idr in [1u32, 2, 3, 4] {
                    assert_eq!(
                        vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 1, 0, 0, idr, &one_pte),
                        Some(NvStatus::NOT_SUPPORTED)
                    );
                    assert_eq!(
                        vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 0, 0, 0, idr, &[]),
                        Some(NvStatus::NOT_SUPPORTED)
                    );
                }
            });
        });

        // Direct flat PTE descriptor (`idr == 0`) proceeds to ALLOC_MEMORY RPC.
        let ok_reply = [(func::ALLOC_MEMORY, 0u32, &[0u8; 0x38][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_reply, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                assert_eq!(
                    vf_alloc_memory_gsp(GPU, G1, ROOT, DEV, MEM, 0x40, 0, 0, 0, 0x1000, 1, 0, 0, 0, &one_pte),
                    Some(NvStatus::OK)
                );
            });
        });
    }

    #[test]
    fn free_vf_object_clears_vas_pending_pde_write_isolated_from_other_spaces() {
        const GPU: u32 = 0x710e;
        const ROOT: u32 = 0xc1d0_1401;
        const DEV: u32 = 0x0080_1401;
        const VAS_A: u32 = 0x90f1_1401;
        const VAS_B: u32 = 0x90f1_1402;

        let ok_free = [(func::FREE, 0u32, &[0u8; 16][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_free, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                gpu.vf.va_spaces[0] = GspVaSpace {
                    client: ROOT,
                    handle: VAS_A,
                    pde3: 0x1_0000,
                    gfid: G1,
                    ..gpu.vf.va_spaces[0]
                };
                gpu.vf.va_spaces[1] = GspVaSpace {
                    client: ROOT,
                    handle: VAS_B,
                    pde3: 0x2_0000,
                    gfid: G1,
                    ..gpu.vf.va_spaces[1]
                };
                // Simulate an interrupted doorbell-time reserved-PDE write on VAS_A and another on VAS_B.
                gpu.vf.pending_vas_pde_writes[0] =
                    PendingPdbWrite { addr: 0x1_0008, value: 0xdead_0002, rev: 0, active: true };
                gpu.vf.pending_vas_pde_writes[1] =
                    PendingPdbWrite { addr: 0x2_0008, value: 0xbeef_0002, rev: 0, active: true };
                // Copy-path replay record is separate and unaffected.
                assert!(!gpu.vf.pending_pde_writes[G1].active);

                assert_eq!(free_vf_object(gpu, 0, DEV, VAS_A), NvStatus::OK);
                assert_eq!(gpu.vf.va_spaces[0].client, 0);
                assert!(!gpu.vf.pending_vas_pde_writes[0].active);
                assert!(gpu.vf.pending_vas_pde_writes[1].active);
                assert_eq!(gpu.vf.va_spaces[1].client, ROOT);
            });
        });
    }

    #[test]
    fn freeing_duplicated_va_space_preserves_pde_replay_until_last_alias_freed() {
        const GPU: u32 = 0x710f;
        const ROOT: u32 = 0xc1d0_1501;
        const DEV: u32 = 0x0080_1501;
        const VAS_A: u32 = 0x90f1_1501;
        const VAS_B: u32 = 0x90f1_1502;
        const VAS_OTHER: u32 = 0x90f1_1503;

        let ok_frees = [
            (func::FREE, 0u32, &[0u8; 16][..]),
            (func::FREE, 0u32, &[0u8; 16][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&ok_frees, |gsp| {
            crate::ga10x::with_test_control_gpu(GPU, gsp, || {
                let gpu = crate::ga10x::get(GPU).unwrap();
                gpu.vf.slots[G1] = ready_slot();
                gpu.vf.clients[0] = VfClient {
                    handle: ROOT,
                    guest: ROOT,
                    device: DEV,
                    gfid: G1,
                    root_lifetime: RmObjectLifetime::Live,
                    device_lifetime: RmObjectLifetime::Live,
                    pending_device: VfChildObject::EMPTY,
                    temporary_vas: VfChildObject::EMPTY,
                };
                let rev_a = gpu.vf.next_vas_backing_rev();
                gpu.vf.va_spaces[0] = GspVaSpace {
                    client: ROOT,
                    handle: VAS_A,
                    pde3: 0x1_0000,
                    gfid: G1,
                    backing_rev: rev_a,
                    ..gpu.vf.va_spaces[0]
                };
                // Duplicate VAS_A -> VAS_B (same root & backing_rev).
                let dup = gpu.vf.dup_tracking(ROOT, VAS_B, ROOT, VAS_A).unwrap().unwrap();
                gpu.vf.duplicate_tracked_space(ROOT, VAS_B, dup);
                assert_eq!(dup, (0, 1));
                assert_eq!(gpu.vf.va_spaces[1].backing_rev, rev_a);

                // Distinct root VAS_OTHER remains isolated.
                let rev_other = gpu.vf.next_vas_backing_rev();
                gpu.vf.va_spaces[2] = GspVaSpace {
                    client: ROOT,
                    handle: VAS_OTHER,
                    pde3: 0x2_0000,
                    gfid: G1,
                    backing_rev: rev_other,
                    ..gpu.vf.va_spaces[2]
                };

                let replay_a =
                    PendingPdbWrite { addr: 0x1_0008, value: 0xdead_0002, rev: rev_a, active: true };
                let replay_other = PendingPdbWrite {
                    addr: 0x2_0008,
                    value: 0xbeef_0002,
                    rev: rev_other,
                    active: true,
                };
                gpu.vf.pending_vas_pde_writes[0] = replay_a;
                gpu.vf.pending_vas_pde_writes[2] = replay_other;

                // Confirmed FREE of VAS_A must transfer its pending replay to surviving alias VAS_B.
                assert_eq!(free_vf_object(gpu, 0, DEV, VAS_A), NvStatus::OK);
                assert_eq!(gpu.vf.va_spaces[0].client, 0);
                assert!(!gpu.vf.pending_vas_pde_writes[0].active);
                assert_eq!(gpu.vf.va_spaces[1].client, ROOT);
                assert_eq!(gpu.vf.pending_vas_pde_writes[1], replay_a);
                assert_eq!(gpu.vf.pending_vas_pde_writes[2], replay_other);

                // Confirmed FREE of the last alias VAS_B discards the replay while keeping VAS_OTHER.
                assert_eq!(free_vf_object(gpu, 0, DEV, VAS_B), NvStatus::OK);
                assert_eq!(gpu.vf.va_spaces[1].client, 0);
                assert!(!gpu.vf.pending_vas_pde_writes[1].active);
                assert_eq!(gpu.vf.va_spaces[2].client, ROOT);
                assert_eq!(gpu.vf.pending_vas_pde_writes[2], replay_other);
            });
        });
    }

    #[test]
    fn earlier_dup_alias_does_not_shadow_active_pde_replay_on_later_alias() {
        const ROOT: u32 = 0xc1d0_1511;
        const VAS_ORIG: u32 = 0x90f1_1511;
        const VAS_DUP: u32 = 0x90f1_1512;

        let mut vf = unsafe { crate::ga10x_gsp::Heap::<VfSession>::zeroed() }.unwrap();
        let vf = vf.get();
        let rev = vf.next_vas_backing_rev();
        // Original alias sits in slot 1 with an active replay; slot 0 is free.
        vf.va_spaces[1] = GspVaSpace {
            client: ROOT,
            handle: VAS_ORIG,
            pde3: 0x3_0000,
            gfid: G1,
            backing_rev: rev,
            ..vf.va_spaces[1]
        };
        let replay = PendingPdbWrite {
            addr: 0x3_0008,
            value: 0xfeed_0002,
            rev,
            active: true,
        };
        vf.pending_vas_pde_writes[1] = replay;

        // Same-root DUP lands in earlier free slot 0 with an empty replay slot.
        let dup = vf.dup_tracking(ROOT, VAS_DUP, ROOT, VAS_ORIG).unwrap().unwrap();
        assert_eq!(dup, (1, 0));
        vf.duplicate_tracked_space(ROOT, VAS_DUP, dup);
        assert!(!vf.pending_vas_pde_writes[0].active);

        // Channel scan lookup must select the alias carrying the active replay (slot 1).
        let idx = vf.find_vas_for_pde3_index(G1, 0x3_0000).unwrap();
        assert_eq!(idx, 1);
        assert_eq!(vf.va_spaces[idx].handle, VAS_ORIG);
        assert_eq!(vf.pending_vas_pde_writes[idx], replay);
    }

    #[test]
    fn stale_pde_replay_from_prior_backing_revision_is_not_replayed() {
        use crate::ga10x_mem::PraminFixture;

        let slot = VfVmmuSlot { base: 0x12_0000_0000, bytes: 0x4000, ..ready_slot() };
        let mut memory = [0x1111_2222_3333_4444u64, 0, 0, 0];
        let mut pramin = PraminFixture {
            read_error_at: u32::MAX,
            memory: memory.as_mut_ptr() as usize,
            memory_bytes: 32,
            ..PraminFixture::default()
        };
        let fixture = &raw mut pramin;
        let mut mem: Ga10xMem = unsafe { core::mem::zeroed() };
        mem.regs = Regs(fixture.cast());

        // Suppose an earlier backing revision (rev = 1) recorded a deferred write targeting offset 0,
        // and the space has since moved to rev = 2 with new lower levels at offset 8.
        let mut levels: ReservedPdeLevels = [(0, 0, 0); COPY_PDE_LEVELS];
        levels[0] = (8, 8, 38);
        let spa_entry = (((slot.base + 0x2000) >> 4) & PDE_ADDRESS) | VIDEO_APERTURE;
        let gpa_entry = ((0x2000u64 >> 4) & PDE_ADDRESS) | VIDEO_APERTURE;
        memory[1] = spa_entry;

        let mut pending = false;
        let mut pending_write =
            PendingPdbWrite { addr: 0, value: 0xdead_beef_cafe_0002, rev: 1, active: true };
        assert_eq!(
            convert_vf_reserved_pdes_to_gpa(
                &mem,
                &mut pending,
                &mut pending_write,
                2,
                slot,
                0,
                &levels,
                None,
            ),
            Ok(true)
        );
        // The stale rev=1 write was discarded without clobbering repurposed memory[0],
        // while the new rev=2 lower level at memory[1] was translated cleanly.
        assert_eq!(memory[0], 0x1111_2222_3333_4444u64);
        assert_eq!(memory[1], gpa_entry);
        assert!(!pending_write.active);
    }

    #[test]
    fn ambiguous_copy_preserves_surviving_alias_revision_and_replay() {
        use crate::ga10x_mem::PraminFixture;
        use nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;

        let (gpu_id, gfid, client) = (7, G1, 9);
        let target_vas = 3u32;
        let alias_vas = 4u32;
        let slot = ready_slot();
        let pde = (slot.base >> 4) | VIDEO_APERTURE;
        let mut pramin = PraminFixture {
            pde,
            read_error_at: u32::MAX,
            ..PraminFixture::default()
        };
        let replies = [(
            func::GSP_RM_CONTROL,
            status::TIMEOUT.0,
            &[0; RM_CONTROL_HEADER_BYTES][..],
        )];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                let pde3 = slot.base;
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));

                // Seed two same-root aliases sharing `(gfid, pde3)` with an active replay on the alias.
                let old_rev = gpu.vf.next_vas_backing_rev();
                let mut old_levels: ReservedPdeLevels = [(0, 0, 0); COPY_PDE_LEVELS];
                old_levels[0] = (pde3, 8, 29);
                gpu.vf.va_spaces[0] = GspVaSpace {
                    client,
                    handle: target_vas,
                    pde3,
                    gfid,
                    backing_rev: old_rev,
                    reserved_va_lo: 0x1000_0000,
                    reserved_levels: [(0, 0, 0); COPY_PDE_LEVELS],
                };
                store_reserved_pde_levels(&mut gpu.vf.va_spaces[0].reserved_levels, &old_levels);
                gpu.vf.va_spaces[1] = GspVaSpace {
                    client,
                    handle: alias_vas,
                    pde3,
                    gfid,
                    backing_rev: old_rev,
                    reserved_va_lo: 0x1000_0000,
                    reserved_levels: [(0, 0, 0); COPY_PDE_LEVELS],
                };
                store_reserved_pde_levels(&mut gpu.vf.va_spaces[1].reserved_levels, &old_levels);
                let saved_replay = PendingPdbWrite {
                    addr: pde3,
                    value: 0xdead_beef_cafe_0003,
                    rev: old_rev,
                    active: true,
                };
                gpu.vf.pending_vas_pde_writes[1] = saved_replay;

                // Send a COPY on `target_vas` with same root GPA `0` and different reserved span/shift
                // that times out ambiguously.
                let mut request = [0u8; COPY_PDES_BYTES];
                wr64(&mut request, 0x10, 0x2000_0000);
                wr32(&mut request, 0x20, 1);
                wr64(&mut request, 0x28, 0);
                wr64(&mut request, 0x30, 8);
                wr32(&mut request, 0x38, 1);
                request[0x3c] = 38;
                let st = forward_vf_copy_server_reserved_pdes(
                    gpu,
                    0,
                    slot,
                    target_vas,
                    &mut VfParams(&mut request),
                );
                assert_eq!(st, status::BUSY_RETRY);
                assert!(gpu.vf.pending_pde_copies[gfid].active());

                // Surviving alias must retain its old revision, levels, and pending replay until
                // backing replacement is confirmed.
                assert_eq!(gpu.vf.va_spaces[1].backing_rev, old_rev);
                assert_eq!(gpu.vf.va_spaces[1].reserved_va_lo, 0x1000_0000);
                assert_eq!(gpu.vf.va_spaces[1].reserved_levels[0], old_levels[0]);
                assert_eq!(gpu.vf.pending_vas_pde_writes[1].active, saved_replay.active);
                assert_eq!(gpu.vf.pending_vas_pde_writes[1].addr, saved_replay.addr);
                assert_eq!(gpu.vf.pending_vas_pde_writes[1].value, saved_replay.value);
                assert_eq!(gpu.vf.pending_vas_pde_writes[1].rev, saved_replay.rev);
                gpu.vf.pending_pde_copies[gfid].clear();
            });
        });
    }

    #[test]
    fn freeing_unconfirmed_copy_target_reconciles_applied_backing_for_surviving_alias() {
        use crate::ga10x_mem::PraminFixture;
        use nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;

        let (gpu_id, gfid, client) = (7, G1, 9);
        let target_vas = 3u32;
        let alias_vas = 4u32;
        let slot = ready_slot();
        // Start with an already-GPA entry before COPY, then simulate GSP-RM applying the timed-out
        // COPY by writing an SPA video-aperture PDE entry into VRAM before FREE completes.
        let gpa_entry = VIDEO_APERTURE;
        let spa_entry = ((slot.base + 0x1000) >> 4) | VIDEO_APERTURE;
        let expected_gpa = (0x1000u64 >> 4) | VIDEO_APERTURE;
        let mut pramin = PraminFixture {
            pde: gpa_entry,
            read_error_at: u32::MAX,
            ..PraminFixture::default()
        };
        let replies = [
            (
                func::GSP_RM_CONTROL,
                status::TIMEOUT.0,
                &[0; RM_CONTROL_HEADER_BYTES][..],
            ),
            (func::FREE, 0u32, &[0; 24][..]),
        ];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                gpu.mem.regs = Regs((&raw mut pramin).cast());
                let pde3 = slot.base;
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));

                let old_rev = gpu.vf.next_vas_backing_rev();
                let mut old_levels: ReservedPdeLevels = [(0, 0, 0); COPY_PDE_LEVELS];
                old_levels[0] = (pde3, 8, 29);
                gpu.vf.va_spaces[0] = GspVaSpace {
                    client,
                    handle: target_vas,
                    pde3,
                    gfid,
                    backing_rev: old_rev,
                    reserved_va_lo: 0x1000_0000,
                    reserved_levels: [(0, 0, 0); COPY_PDE_LEVELS],
                };
                store_reserved_pde_levels(&mut gpu.vf.va_spaces[0].reserved_levels, &old_levels);
                gpu.vf.va_spaces[1] = GspVaSpace {
                    client,
                    handle: alias_vas,
                    pde3,
                    gfid,
                    backing_rev: old_rev,
                    reserved_va_lo: 0x1000_0000,
                    reserved_levels: [(0, 0, 0); COPY_PDE_LEVELS],
                };
                store_reserved_pde_levels(&mut gpu.vf.va_spaces[1].reserved_levels, &old_levels);
                gpu.vf.pending_vas_pde_writes[1] = PendingPdbWrite {
                    addr: pde3,
                    value: 0xdead_beef_cafe_0003,
                    rev: old_rev,
                    active: true,
                };

                // Ambiguous COPY on `target_vas` with new reserved_va_lo and shift 38.
                let mut request = [0u8; COPY_PDES_BYTES];
                wr64(&mut request, 0x10, 0x2000_0000);
                wr32(&mut request, 0x20, 1);
                wr64(&mut request, 0x28, 0);
                wr64(&mut request, 0x30, 8);
                wr32(&mut request, 0x38, 1);
                request[0x3c] = 38;
                let st = forward_vf_copy_server_reserved_pdes(
                    gpu,
                    0,
                    slot,
                    target_vas,
                    &mut VfParams(&mut request),
                );
                assert_eq!(st, status::BUSY_RETRY);
                assert!(gpu.vf.pending_pde_copies[gfid].active());

                // Simulate GSP-RM having applied the timed-out COPY (writing an SPA PDE entry).
                pramin.pde = spa_entry;

                // Freeing `target_vas` without retrying COPY must convert the applied SPA entry,
                // advance the surviving alias's revision/levels, drop its stale replay, and clear
                // the COPY fence.
                assert_eq!(
                    free_vf_object_settling_copy(gpu, gfid, slot, 0, client, target_vas),
                    NvStatus::OK
                );
                assert!(!gpu.vf.pending_pde_copies[gfid].active());
                assert_eq!(pramin.pde, expected_gpa);
                assert_ne!(gpu.vf.va_spaces[1].backing_rev, old_rev);
                assert_eq!(gpu.vf.va_spaces[1].reserved_va_lo, 0x2000_0000);
                assert_eq!(gpu.vf.va_spaces[1].reserved_levels[0], (pde3, 8, 38));
                assert!(!gpu.vf.pending_vas_pde_writes[1].active);
            });
        });
    }

    #[test]
    fn confirmed_copy_to_explicit_vas_is_settled_by_device_free() {
        let (gpu_id, gfid, client) = (7, G1, 0xc1d1_a301u32);
        let device = 0xd001u32;
        let child_vas = 0x5001u32;
        let slot = ready_slot();
        let replies = [(func::FREE, 0u32, &[0; 24][..])];
        crate::ga10x_gsp::with_test_rpc_replies(&replies, |gsp| {
            ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let gpu = ga10x::get(gpu_id).unwrap();
                gpu.vf.slots[gfid] = slot;
                assert_eq!(gpu.vf.record_client_alloc(0, gfid, client, client, Ok(0)), Ok(0));
                gpu.vf.clients[0].device = device;
                gpu.vf.va_spaces[0] = GspVaSpace {
                    client,
                    handle: child_vas,
                    pde3: slot.base,
                    gfid,
                    backing_rev: gpu.vf.next_vas_backing_rev(),
                    reserved_va_lo: 0x1000_0000,
                    reserved_levels: [(0, 0, 0); COPY_PDE_LEVELS],
                };
                gpu.vf.pending_pde_copies[gfid] = PendingPdeCopy {
                    client,
                    object: child_vas,
                    handle: child_vas,
                    request: [0; COPY_PDES_BYTES],
                    pre_entries: [0; 3],
                    confirmed_status: 0,
                    confirmed: true,
                    published: true,
                    free_pending: false,
                    response: [0; 0x28],
                };

                assert!(gpu.vf.pending_pde_copies[gfid].active());
                assert_eq!(
                    free_vf_object_settling_copy(gpu, gfid, slot, 0, client, device),
                    NvStatus::OK
                );
                assert!(
                    !gpu.vf.pending_pde_copies[gfid].active(),
                    "device FREE must settle a confirmed pending COPY targeting its explicit child VAS"
                );
                assert_eq!(gpu.vf.va_spaces[0].client, 0);
            });
        });
    }
}
