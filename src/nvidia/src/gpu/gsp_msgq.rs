//! NVIDIA 620.73.04 (`msgq` v2.0 + MCTP/NVDM + GMCAPI) and 580.178.04 (`SWAP_RX`)
//! GSP-RM sysmem shared-memory message queue, `RMARGS` (`GSP_ARGUMENTS_CACHED`),
//! `LIBOS_ARGS` (`LibosMemoryRegionInitArgument[]`), `GSP_SET_SYSTEM_INFO`, and
//! GSP CPU sequencer core ops.
//!
//! Wire layouts match NVIDIA open-gpu-kernel-modules 620.73.04 (MIT) `src/nvidia/`:
//! - `src/libraries/msgq/msgq.c` & `inc/libraries/msgq/msgq_priv.h` (`msgq` v2.0)
//! - `src/kernel/gpu/gsp/message_queue_cpu.c` & `inc/kernel/gpu/gsp/message_queue_priv.h`
//! - `inc/kernel/gpu/gsp/gsp_init_args.h` (`sizeof(GSP_ARGUMENTS_CACHED) == 200`)
//! - `src/kernel/gpu/gsp/kernel_gsp.c` (`_setupLogBufferBaremetal`, `kgspSetupLibosInitArgs_IMPL`)

use crate::gpu::gsp_boot::{
    program_libos_boot_args_addr, LibosMemoryRegionInitArgument, LibosMemoryRegionKind,
    LibosMemoryRegionLoc,
};
use crate::gpu::gsp_hs_falcon::{
    flcn_off, is_riscv_active_ga102, reset_falcon_ga102, reset_into_riscv_ga102,
    start_falcon_cpu_tu102, wait_falcon_halt, FalconRegs, NV_PGC6_BSI_SECURE_SCRATCH_14,
    NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
};
use crate::gpu::gsp_rpc::{
    mctp_create_nvdm_header, mctp_create_transport_header, mctp_header_version, nvdm_header_type,
    nvdm_header_vendor_id, pack_message, unpack_message, ContinuationSplitter, RpcHeader,
    MCTP_HEADER_VERSION_1, MCTP_MAGIC, MCTP_MAGIC_SEEN, MCTP_MSG_HEADER_VENDOR_ID_NV,
    MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES, MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI,
    NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, RPC_HEADER_BYTES,
};
use crate::gpu::gsp_sequencer::opcode;
use crate::gpu::nvkv::{GmcApiHeader, GMCAPI_HEADER_BYTES};
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// Default command queue bytes (`0x40000` = 256 KiB = 1 header page + 63 message pages).
pub const GSP_CMDQ_BYTES: usize = 0x4_0000;
/// 580.178.04 status queue bytes (`0x40000` = 256 KiB = 1 header page + 63 message pages).
pub const GSP_STATQ_BYTES: usize = 0x4_0000;
/// 620.73.04 status queue bytes (`0x80000` = 512 KiB = 1 header page + 127 message pages).
pub const GSP_STATQ_BYTES_620: usize = 0x8_0000;
/// Shared queue page-table size (`0x1000` = 4 KiB, holds up to 512 64-bit page addresses).
pub const GSP_QUEUE_PT_BYTES: usize = 0x1000;
/// Total shared queue buffer size for 580 (`0x81000` = 516 KiB = 129 pages).
pub const GSP_SHARED_QUEUE_BYTES: usize = GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES + GSP_STATQ_BYTES;
/// Total shared queue buffer size for 620 (`0xc1000` = 772 KiB = 193 pages).
pub const GSP_SHARED_QUEUE_BYTES_620: usize =
    GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES + GSP_STATQ_BYTES_620;
/// Total 4 KiB pages in the 620 shared queue (`1 + 64 + 128 = 193`).
pub const GSP_SHARED_QUEUE_PAGES_620: u32 = (GSP_SHARED_QUEUE_BYTES_620 / MSG_PAGE_BYTES) as u32;
/// Offset of `cmdq` inside the shared queue buffer (`0x1000`).
pub const GSP_CMDQ_OFFSET: usize = GSP_QUEUE_PT_BYTES;
/// Offset of `statq` inside the shared queue buffer (`0x41000`).
pub const GSP_STATQ_OFFSET: usize = GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES;

/// `msgq` v2.0 header version (620.73.04 `msgq_priv.h`).
pub const MSGQ_VERSION_MAJOR_620: u16 = 2;
pub const MSGQ_VERSION_MINOR_620: u16 = 0;

/// 580 `msgqTxHeader.flags` bit 0 (`MSGQ_FLAGS_SWAP_RX = 1`).
pub const MSGQ_FLAGS_SWAP_RX: u32 = 1;
pub const MSGQ_RX_HDR_OFF: usize = 0x20;
pub const MSGQ_ENTRY_OFF: usize = 0x1000;
pub const MSGQ_MSG_COUNT: u32 = ((GSP_CMDQ_BYTES - MSGQ_ENTRY_OFF) / MSG_PAGE_BYTES) as u32;
pub const MSGQ_STATQ_MSG_COUNT_620: u32 =
    ((GSP_STATQ_BYTES_620 - MSGQ_ENTRY_OFF) / MSG_PAGE_BYTES) as u32;

/// Maximum `mctpPayloadSize` in 620.73.04 (`queueElementSizeMax = 16 * 4 KiB = 64 KiB`).
pub const GSP_QUEUE_ELEM_SIZE_MAX_620: usize = 16 * MSG_PAGE_BYTES;

/// `GSP_ARGUMENTS_MAGIC_VALUE` (`' ' << 24 | 'P' << 16 | 'S' << 8 | 'G'`).
pub const GSP_ARGUMENTS_MAGIC_VALUE: u32 = 0x2050_5347;
/// Exact `sizeof(GSP_ARGUMENTS_CACHED)` in 620.73.04 (`gsp_init_args.h`).
pub const GSP_ARGUMENTS_CACHED_BYTES_620: usize = 200;
pub const GSP_ARGUMENTS_FLAG_STACK_IN_DMEM: u64 = 0x02;

/// Exact 580 `rpcGspSetSystemInfo_v17_00` payload size (`0x3a8` = 936 bytes).
pub const GSP_SET_SYSTEM_INFO_BYTES: usize = 0x3a8;
/// Exact 580 `rpcGetGspStaticInfo_v14_00` (`0x41`) payload size (`0x700` = 1792 bytes).
pub const GSP_STATIC_INFO_BYTES: usize = 0x700;
/// Default LIBOS log buffer size (64 KiB).
pub const LIBOS_LOG_BUFFER_BYTES: usize = 0x1_0000;
/// 580 LIBOS3 `LOGINIT` buffer size (`4 KiB`).
pub const LIBOS3_LOGINIT_BYTES: usize = 0x1000;
/// 620 LIBOS3 `LOGROOT` / `LOGRMON` buffer size (`4 KiB`).
pub const LIBOS3_SMALL_LOG_BYTES: usize = 0x1000;
/// 620 `GSP_OOM_REPORT_BUFFER_SIZE` (`16 KiB`, `gsp_oom_report.h`).
pub const GSP_OOM_REPORT_BYTES: usize = 0x4000;
/// 620 `rmStateMonitorBuffer` size (`4 KiB`, `kernel_gsp.c:5240`).
pub const RM_STATE_MONITOR_BYTES: usize = 0x1000;

/// Parsed subset of 580.178.04 `GspStaticConfigInfo` (`0x700` bytes from `GET_GSP_STATIC_INFO = 0x41`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspStaticInfo {
    pub gpu_uuid: [u8; 16],
    pub gpu_name: [u8; 64],
    pub gpu_short_name: [u8; 64],
    pub chip_sub_rev: u8,
}

impl GspStaticInfo {
    pub const fn empty() -> Self {
        Self {
            gpu_uuid: [0; 16],
            gpu_name: [0; 64],
            gpu_short_name: [0; 64],
            chip_sub_rev: 0,
        }
    }

    pub fn parse_into(buf: &[u8], out: &mut Self) -> bool {
        if buf.len() < GSP_STATIC_INFO_BYTES {
            return false;
        }
        copy_bytes_novec(&mut out.gpu_uuid, &buf[0x24..0x34]);
        copy_bytes_novec(&mut out.gpu_name, &buf[0x56c..0x5ac]);
        copy_bytes_novec(&mut out.gpu_short_name, &buf[0x5ac..0x5ec]);
        out.chip_sub_rev = 0;
        true
    }

    pub fn parse(buf: &[u8]) -> Option<Self> {
        let mut info = Self::empty();
        if Self::parse_into(buf, &mut info) {
            Some(info)
        } else {
            None
        }
    }
}

/// Classification of an RM ioctl escape when a live GSP-RM session is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspEscapeRoute {
    LocalOnly,
    ForwardGsp,
    FreeRootBoth,
}

/// Decides whether an RM ioctl escape stays in CPU-RM (`ControlNode`) or forwards to GSP-RM.
pub fn classify_gsp_escape(escape: u32, top: &[u8]) -> GspEscapeRoute {
    match escape {
        0x29 if top.len() >= 0x10 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 8);
            if client != 0 && object == client {
                GspEscapeRoute::FreeRootBoth
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x2a if top.len() >= 0x20 => {
            let cmd = rd_u32_le(top, 8);
            let cls = cmd >> 16;
            // In R620 (`g_subdevice_nvoc.c`), `0x20800110` (`GPU_GET_NAME_STRING`),
            // `0x20800111` (`GPU_GET_SHORT_NAME_STRING`), `0x20801701` (`MC_GET_ARCH_INFO`),
            // and `0x20801303` (`FB_GET_INFO_V2`) lack `RMCTRL_FLAGS_ROUTE_TO_PHYSICAL` (`0x40`)
            // and are serviced locally in CPU-RM from cached GSP static config and BAR/PCI facts (`resource.c:264`).
            // `0x00da` (`NV_SEMAPHORE_SURFACE`), `0x00de` (`RM_USER_SHARED_DATA`), and
            // `0x00fe` (`NV_MEMORY_MAPPER`) are CPU-RM-only objects.
            if cls == 0x0000
                || cls == 0x00da
                || cls == 0x00de
                || cls == 0x00fe
                || cls == 0xcb33
                || matches!(
                    cmd,
                    0x2080_0110 | 0x2080_0111 | 0x2080_1701 | 0x2080_1303 | 0x2080_3d07
                )
            {
                GspEscapeRoute::LocalOnly
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x2b if top.len() >= 0x20 => {
            let class = rd_u32_le(top, 12);
            if matches!(
                class,
                0x0000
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
            ) {
                GspEscapeRoute::LocalOnly
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x34 if top.len() >= 0x1c => GspEscapeRoute::ForwardGsp,
        0x41 if top.len() >= 0x38 => GspEscapeRoute::ForwardGsp,
        // Bare-metal GSP-RM uses split VAS management (`memNeedRpcAlloc == false`):
        // 0x57 (`MAP_MEMORY_DMA`) and 0x58 (`UNMAP_MEMORY_DMA`) run locally in CPU-RM.
        0x57 | 0x58 => GspEscapeRoute::LocalOnly,
        _ => GspEscapeRoute::LocalOnly,
    }
}

/// Computes the userspace parameter `(address, length)` to copy in `nv_rs_rmapi_prepare`.
pub fn gsp_prepare_params_range(
    escape: u32,
    top: &[u8],
    max_params: usize,
) -> Result<Option<(u64, usize)>, NvStatus> {
    if classify_gsp_escape(escape, top) != GspEscapeRoute::ForwardGsp {
        return Ok(None);
    }
    match escape {
        0x2a if top.len() >= 0x20 => {
            let addr = u64::from_le_bytes([
                top[16], top[17], top[18], top[19], top[20], top[21], top[22], top[23],
            ]);
            let len = rd_u32_le(top, 24) as usize;
            if (len != 0) != (addr != 0) || len > max_params {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            Ok(Some((addr, len)))
        }
        0x2b if top.len() >= 0x30 => {
            let addr = u64::from_le_bytes([
                top[16], top[17], top[18], top[19], top[20], top[21], top[22], top[23],
            ]);
            let len = rd_u32_le(top, 32) as usize;
            if addr == 0 {
                if len != 0 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                return Ok(Some((0, 0)));
            }
            if len == 0 {
                return Ok(None);
            }
            if len > max_params {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            Ok(Some((addr, len)))
        }
        _ => Ok(None),
    }
}

#[inline]
fn rd_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn rd_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn wr_u16_le(buf: &mut [u8], off: usize, val: u16) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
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
    let mut i = 0;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

#[inline]
fn copy_bytes_novec(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i < n {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

#[inline]
fn zero_bytes_novec(dst: &mut [u8]) {
    let mut i = 0;
    while i < dst.len() {
        dst[i] = core::hint::black_box(0);
        i += 1;
    }
}

/// Live sysmem-backed GSP-RM message queue supporting BOTH R620 (`msgq` v2.0 + MCTP+NVDM)
/// and R580 (`SWAP_RX` = 1) protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysmemGspQueue {
    pub cmdq_off: usize,
    pub statq_off: usize,
    pub cmdq_count: u32,
    pub statq_count: u32,
    pub statq_entry_off: usize,
    pub statq_rx_hdr_off: usize,
    pub statq_swap_rx: bool,
    pub statq_linked: bool,
    pub tx_write_ptr: u32,
    pub tx_read_ptr: u32,
    pub rx_write_ptr: u32,
    pub rx_read_ptr: u32,
    pub tx_seq: u32,
    pub rx_seq: u32,
    pub gmc_seq: u64,
}

impl SysmemGspQueue {
    pub const fn new() -> Self {
        Self {
            cmdq_off: GSP_CMDQ_OFFSET,
            statq_off: GSP_STATQ_OFFSET,
            cmdq_count: MSGQ_MSG_COUNT,
            statq_count: 0,
            statq_entry_off: MSGQ_ENTRY_OFF,
            statq_rx_hdr_off: MSGQ_RX_HDR_OFF,
            statq_swap_rx: true,
            statq_linked: false,
            tx_write_ptr: 0,
            tx_read_ptr: 0,
            rx_write_ptr: 0,
            rx_read_ptr: 0,
            tx_seq: 0,
            rx_seq: 0,
            gmc_seq: 0,
        }
    }

    // ------------------------------------------------------------------------
    // R620 (`msgq` v2.0 + BAR0 head/tail registers + MCTP/NVDM)
    // ------------------------------------------------------------------------

    /// Initializes `cmdq`'s 32-byte `msgqTxHeader` v2.0 in `shared_mem` and writes
    /// `NV_PGSP_QUEUE_HEAD(0) = 0`, matching `msgqTxCreate` (`msgq.c:80`).
    pub fn init_cmdq_620(
        &mut self,
        shared_mem: &mut [u8],
        io: &mut impl RegisterIo,
    ) -> Result<(), NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut shared_mem[self.cmdq_off..self.cmdq_off + MSG_PAGE_BYTES]);
        // `msgqTxHeader` v2.0 (`msgq_priv.h:82`):
        //   +0x00: u16 versionMajor = 2
        //   +0x02: u16 versionMinor = 0
        //   +0x04: u32 size = 0x40000
        //   +0x08: u32 msgSize = 0x1000
        //   +0x0c: u32 msgCount = 63
        //   +0x10: u32 entryOff = 0x1000
        //   +0x14..+0x20: reserved[3] = 0
        wr_u16_le(shared_mem, self.cmdq_off, MSGQ_VERSION_MAJOR_620);
        wr_u16_le(shared_mem, self.cmdq_off + 0x02, MSGQ_VERSION_MINOR_620);
        wr_u32_le(shared_mem, self.cmdq_off + 0x04, GSP_CMDQ_BYTES as u32);
        wr_u32_le(shared_mem, self.cmdq_off + 0x08, MSG_PAGE_BYTES as u32);
        wr_u32_le(shared_mem, self.cmdq_off + 0x0c, self.cmdq_count);
        wr_u32_le(shared_mem, self.cmdq_off + 0x10, MSGQ_ENTRY_OFF as u32);
        self.tx_write_ptr = 0;
        self.tx_read_ptr = 0;
        self.rx_write_ptr = 0;
        self.rx_read_ptr = 0;
        self.tx_seq = 0;
        self.rx_seq = 0;
        self.gmc_seq = 0;
        self.statq_linked = false;
        self.statq_swap_rx = false;
        io.write32(NV_PGSP_QUEUE_HEAD_0, 0)?;
        Ok(())
    }

    /// Attempts to link to GSP's v2.0 status queue header at `statq + 0x00` (`msgqRxLink`),
    /// writing `NV_PGSP_MSGQ_TAIL(0) = 0` once valid.
    pub fn try_link_statq_620(
        &mut self,
        shared_mem: &[u8],
        io: &mut impl RegisterIo,
    ) -> Result<bool, NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let base = self.statq_off;
        let ver_maj = rd_u16_le(shared_mem, base);
        let size = rd_u32_le(shared_mem, base + 0x04);
        let msg_size = rd_u32_le(shared_mem, base + 0x08);
        let msg_count = rd_u32_le(shared_mem, base + 0x0c);
        let entry_off = rd_u32_le(shared_mem, base + 0x10) as usize;
        if size == 0 || msg_size == 0 || msg_count == 0 {
            return Ok(false);
        }
        if ver_maj != MSGQ_VERSION_MAJOR_620
            || msg_size as usize != MSG_PAGE_BYTES
            || (size as usize) > GSP_STATQ_BYTES_620
            || entry_off < 32
            || entry_off > (size as usize) - MSG_PAGE_BYTES
            || msg_count != ((size as usize - entry_off) / MSG_PAGE_BYTES) as u32
        {
            return Err(NvStatus(0x25));
        }
        self.statq_count = msg_count;
        self.statq_entry_off = entry_off;
        self.statq_swap_rx = false;
        self.statq_linked = true;
        self.rx_read_ptr = 0;
        self.rx_write_ptr = 0;
        io.write32(NV_PGSP_MSGQ_TAIL_0, 0)?;
        Ok(true)
    }

    /// Reads `NV_PGSP_QUEUE_TAIL(0)` and returns free slots (`msgqTxGetFreeSpace`, `msgq.c:288`).
    fn cmdq_free_slots_620(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let mut new_read = io.read32(NV_PGSP_CMDQ_TAIL_0)?;
        if self.tx_write_ptr.wrapping_sub(new_read) > self.cmdq_count {
            if new_read == 0 && self.tx_write_ptr.wrapping_sub(self.tx_read_ptr) == self.cmdq_count
            {
                new_read = self.tx_write_ptr;
            } else {
                new_read = self.tx_read_ptr;
            }
        }
        self.tx_read_ptr = new_read;
        Ok(self
            .cmdq_count
            .saturating_sub(self.tx_write_ptr.wrapping_sub(self.tx_read_ptr)))
    }

    /// Reads `NV_PGSP_MSGQ_HEAD(0)` and returns available entries (`msgqRxGetReadAvailable`, `msgq.c:403`).
    fn statq_avail_620(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let mut new_write = io.read32(NV_PGSP_MSGQ_HEAD_0)?;
        if new_write.wrapping_sub(self.rx_read_ptr) > self.statq_count {
            if new_write == 0
                && self.rx_write_ptr.wrapping_sub(self.rx_read_ptr) == self.statq_count
            {
                new_write = self.rx_read_ptr;
            } else {
                new_write = self.rx_write_ptr;
            }
        }
        self.rx_write_ptr = new_write;
        Ok(self.rx_write_ptr.wrapping_sub(self.rx_read_ptr))
    }

    /// Sends one raw NVDM over MCTP frame (`nvdm_type`, `nvdm_payload`) in `shared_mem` and
    /// advances `NV_PGSP_QUEUE_HEAD(0)`. `nvdm_payload` is e.g. `RpcHeader + body` (for `0x25`)
    /// or `GmcApiHeader + body` (for `0x26`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_nvdm_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        nvdm_type: u8,
        nvdm_payload: &[u8],
        mut sync_write: impl FnMut(),
    ) -> Result<(), NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let total = MSG_ELEM_HDR_620_NO_ENC
            .checked_add(nvdm_payload.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > GSP_QUEUE_ELEM_SIZE_MAX_620 || total > scratch.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let n_elements = total.div_ceil(MSG_PAGE_BYTES) as u32;
        if n_elements == 0 || self.cmdq_free_slots_620(io)? < n_elements {
            return Err(NvStatus(0x1a)); // NV_ERR_BUSY_RETRY / INSUFFICIENT_RESOURCES
        }

        zero_bytes_novec(&mut scratch[..MSG_ELEM_HDR_620_NO_ENC]);
        wr_u32_le(scratch, 0x00, MCTP_MAGIC);
        wr_u32_le(scratch, 0x04, total as u32);
        wr_u32_le(scratch, 0x08, mctp_create_transport_header(1, 1, 0, 0, 0));
        wr_u32_le(scratch, 0x0c, mctp_create_nvdm_header(nvdm_type));
        wr_u32_le(scratch, 0x10, nvdm_payload.len() as u32);
        wr_u32_le(scratch, 0x14, 0);
        copy_bytes_novec(&mut scratch[MSG_ELEM_HDR_620_NO_ENC..total], nvdm_payload);

        let mut rem = &scratch[..total];
        for i in 0..n_elements {
            let slot = self.tx_write_ptr.wrapping_add(i) % self.cmdq_count;
            let dst_off = self.cmdq_off + MSGQ_ENTRY_OFF + (slot as usize) * MSG_PAGE_BYTES;
            let chunk = rem.len().min(MSG_PAGE_BYTES);
            copy_bytes_novec(&mut shared_mem[dst_off..dst_off + chunk], &rem[..chunk]);
            if chunk < MSG_PAGE_BYTES {
                zero_bytes_novec(&mut shared_mem[dst_off + chunk..dst_off + MSG_PAGE_BYTES]);
            }
            rem = &rem[chunk..];
        }

        sync_write();
        self.tx_write_ptr = self.tx_write_ptr.wrapping_add(n_elements);
        io.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr)?;
        Ok(())
    }

    /// Sends one R620 `NVDM_TYPE_RM_RPC` (`0x25`) packet (`RpcHeader + payload`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_one_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        sync_write: impl FnMut(),
    ) -> Result<u32, NvStatus> {
        let total = RPC_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > nvdm_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let seq = self.tx_seq;
        let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
        rpc.encode(&mut nvdm_buf[..RPC_HEADER_BYTES])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        copy_bytes_novec(&mut nvdm_buf[RPC_HEADER_BYTES..total], payload);
        self.send_nvdm_620(
            shared_mem,
            scratch,
            io,
            NVDM_TYPE_RM_RPC,
            &nvdm_buf[..total],
            sync_write,
        )?;
        self.tx_seq = seq.wrapping_add(1);
        Ok(seq)
    }

    /// Sends an arbitrarily sized R620 `NVDM_TYPE_RM_RPC` (`0x25`), fragmenting with
    /// `CONTINUATION_RECORD` (`0x47`) whenever payload exceeds `max_rpc_bytes`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_fragmented_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        mut sync_write: impl FnMut(),
    ) -> Result<(u32, u32), NvStatus> {
        let start_seq = self.tx_seq;
        let mut splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let mut packets = 0u32;
        while let Some((hdr, chunk)) = splitter.next_chunk() {
            let _ = self.send_rpc_one_620(
                shared_mem,
                scratch,
                nvdm_buf,
                io,
                hdr.function,
                chunk,
                gfid,
                &mut sync_write,
            )?;
            packets += 1;
        }
        Ok((start_seq, packets))
    }

    /// Sends one R620 `NVDM_TYPE_GMCAPI` (`0x26`) command (`GmcApiHeader + payload`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_gmcapi_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        command: u32,
        payload: &[u8],
        max_response_size: u32,
        sync_write: impl FnMut(),
    ) -> Result<u64, NvStatus> {
        let total = GMCAPI_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > nvdm_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let seq = self.gmc_seq;
        let hdr = GmcApiHeader::request(command, payload.len() as u32, seq, max_response_size);
        hdr.encode(&mut nvdm_buf[..GMCAPI_HEADER_BYTES])?;
        copy_bytes_novec(&mut nvdm_buf[GMCAPI_HEADER_BYTES..total], payload);
        self.send_nvdm_620(
            shared_mem,
            scratch,
            io,
            NVDM_TYPE_GMCAPI,
            &nvdm_buf[..total],
            sync_write,
        )?;
        self.gmc_seq = seq.wrapping_add(1);
        Ok(seq)
    }

    /// Polls `statq` in `shared_mem` for the next 620.73.04 MCTP+NVDM message
    /// (`GspMsgQueueReceiveStatus`, `message_queue_cpu.c:634`).
    ///
    /// On success returns `Some((nvdm_type, nvdm_payload_len))` where the payload sits in
    /// `scratch[MSG_ELEM_HDR_620_NO_ENC .. MSG_ELEM_HDR_620_NO_ENC + nvdm_payload_len]`.
    #[inline(never)]
    pub fn recv_one_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        mut sync_read: impl FnMut(),
        mut sync_write: impl FnMut(),
    ) -> Result<Option<(u8, usize)>, NvStatus> {
        if !self.statq_linked || self.statq_count == 0 {
            return Ok(None);
        }
        for _ignore in 0..16u32 {
            let avail = self.statq_avail_620(io)?;
            if avail == 0 {
                return Ok(None);
            }
            sync_read();
            let first_slot = self.rx_read_ptr % self.statq_count;
            let first_off =
                self.statq_off + self.statq_entry_off + (first_slot as usize) * MSG_PAGE_BYTES;
            if scratch.len() < MSG_PAGE_BYTES || first_off + MSG_PAGE_BYTES > shared_mem.len() {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            copy_bytes_novec(
                &mut scratch[..MSG_PAGE_BYTES],
                &shared_mem[first_off..first_off + MSG_PAGE_BYTES],
            );

            let mctp_magic = rd_u32_le(scratch, 0x00);
            let mctp_payload_size = rd_u32_le(scratch, 0x04) as usize;
            let mctp_hdr = rd_u32_le(scratch, 0x08);
            let nvdm_hdr = rd_u32_le(scratch, 0x0c);
            let nvdm_size = rd_u32_le(scratch, 0x10) as usize;

            if !(MSG_ELEM_HDR_620_NO_ENC..=GSP_QUEUE_ELEM_SIZE_MAX_620).contains(&mctp_payload_size)
            {
                return Err(NvStatus(0x2f));
            }
            let n_elements = mctp_payload_size.div_ceil(MSG_PAGE_BYTES) as u32;
            if (n_elements as usize) * MSG_PAGE_BYTES > scratch.len() {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            if n_elements > avail && self.statq_avail_620(io)? < n_elements {
                return Err(NvStatus(0x2f));
            }
            for i in 1..n_elements {
                let slot = self.rx_read_ptr.wrapping_add(i) % self.statq_count;
                let src_off =
                    self.statq_off + self.statq_entry_off + (slot as usize) * MSG_PAGE_BYTES;
                let dst_off = (i as usize) * MSG_PAGE_BYTES;
                copy_bytes_novec(
                    &mut scratch[dst_off..dst_off + MSG_PAGE_BYTES],
                    &shared_mem[src_off..src_off + MSG_PAGE_BYTES],
                );
            }

            if mctp_magic == MCTP_MAGIC_SEEN {
                self.rx_read_ptr = self.rx_read_ptr.wrapping_add(n_elements);
                io.write32(NV_PGSP_MSGQ_TAIL_0, self.rx_read_ptr)?;
                continue;
            }
            if mctp_magic != MCTP_MAGIC
                || mctp_header_version(mctp_hdr) != MCTP_HEADER_VERSION_1 as u8
                || nvdm_header_vendor_id(nvdm_hdr) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16
                || MSG_ELEM_HDR_620_NO_ENC + nvdm_size > mctp_payload_size
            {
                return Err(NvStatus(0x2f));
            }

            // Mark message seen (`MCTP_MAGIC_SEEN`) and advance RX tail (`message_queue_cpu.c:775,814`).
            wr_u32_le(shared_mem, first_off, MCTP_MAGIC_SEEN);
            sync_write();
            self.rx_read_ptr = self.rx_read_ptr.wrapping_add(n_elements);
            io.write32(NV_PGSP_MSGQ_TAIL_0, self.rx_read_ptr)?;
            let nvdm_type = nvdm_header_type(nvdm_hdr);
            return Ok(Some((nvdm_type, nvdm_size)));
        }
        Err(NvStatus(0x2f))
    }

    // ------------------------------------------------------------------------
    // R580 legacy (`SWAP_RX = 1`) — preserved for backwards compatibility
    // ------------------------------------------------------------------------

    pub fn init_cmdq(&mut self, shared_mem: &mut [u8]) -> Result<(), NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut shared_mem[self.cmdq_off..self.cmdq_off + MSG_PAGE_BYTES]);
        wr_u32_le(shared_mem, self.cmdq_off, 0);
        wr_u32_le(shared_mem, self.cmdq_off + 0x04, GSP_CMDQ_BYTES as u32);
        wr_u32_le(shared_mem, self.cmdq_off + 0x08, MSG_PAGE_BYTES as u32);
        wr_u32_le(shared_mem, self.cmdq_off + 0x0c, self.cmdq_count);
        wr_u32_le(shared_mem, self.cmdq_off + 0x10, 0);
        wr_u32_le(shared_mem, self.cmdq_off + 0x14, MSGQ_FLAGS_SWAP_RX);
        wr_u32_le(shared_mem, self.cmdq_off + 0x18, MSGQ_RX_HDR_OFF as u32);
        wr_u32_le(shared_mem, self.cmdq_off + 0x1c, MSGQ_ENTRY_OFF as u32);
        wr_u32_le(shared_mem, self.cmdq_off + MSGQ_RX_HDR_OFF, 0);
        self.tx_write_ptr = 0;
        self.rx_read_ptr = 0;
        self.tx_seq = 0;
        self.rx_seq = 0;
        self.statq_linked = false;
        self.statq_swap_rx = true;
        Ok(())
    }

    pub fn try_link_statq(&mut self, shared_mem: &[u8]) -> Result<bool, NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let base = self.statq_off;
        let version = rd_u32_le(shared_mem, base);
        let size = rd_u32_le(shared_mem, base + 0x04);
        let msg_size = rd_u32_le(shared_mem, base + 0x08);
        let msg_count = rd_u32_le(shared_mem, base + 0x0c);
        let flags = rd_u32_le(shared_mem, base + 0x14);
        let rx_hdr_off = rd_u32_le(shared_mem, base + 0x18) as usize;
        let entry_off = rd_u32_le(shared_mem, base + 0x1c) as usize;
        if size == 0 || msg_size == 0 || msg_count == 0 {
            return Ok(false);
        }
        if version != 0
            || msg_size as usize != MSG_PAGE_BYTES
            || (size as usize) > GSP_STATQ_BYTES
            || entry_off < MSG_PAGE_BYTES
            || entry_off + (msg_count as usize) * MSG_PAGE_BYTES > (size as usize)
        {
            return Err(NvStatus(0x25));
        }
        self.statq_count = msg_count;
        self.statq_entry_off = entry_off;
        self.statq_rx_hdr_off = if rx_hdr_off >= 0x20 && rx_hdr_off + 4 <= MSG_PAGE_BYTES {
            rx_hdr_off
        } else {
            MSGQ_RX_HDR_OFF
        };
        self.statq_swap_rx = (flags & MSGQ_FLAGS_SWAP_RX) != 0;
        self.statq_linked = true;
        Ok(true)
    }

    fn cmdq_read_ptr(&self, shared_mem: &[u8]) -> u32 {
        if !self.statq_linked {
            0
        } else if self.statq_swap_rx {
            rd_u32_le(shared_mem, self.statq_off + self.statq_rx_hdr_off) % self.cmdq_count
        } else {
            rd_u32_le(shared_mem, self.cmdq_off + MSGQ_RX_HDR_OFF) % self.cmdq_count
        }
    }

    fn cmdq_free_slots(&self, shared_mem: &[u8]) -> u32 {
        let r = self.cmdq_read_ptr(shared_mem);
        let used = (self.tx_write_ptr + self.cmdq_count - r) % self.cmdq_count;
        self.cmdq_count.saturating_sub(1 + used)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_one_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        mut ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        mut sync_write: impl FnMut(),
    ) -> Result<u32, NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let seq = self.tx_seq;
        let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
        let (total_len, elem_count) =
            pack_message(scratch, seq, &rpc, payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if elem_count == 0 || self.cmdq_free_slots(shared_mem) < elem_count {
            return Err(NvStatus(0x1a));
        }
        let mut rem = &scratch[..total_len];
        let mut slot = self.tx_write_ptr % self.cmdq_count;
        while !rem.is_empty() {
            let dst_off = self.cmdq_off + MSGQ_ENTRY_OFF + (slot as usize) * MSG_PAGE_BYTES;
            let chunk = rem.len().min(MSG_PAGE_BYTES);
            copy_bytes_novec(&mut shared_mem[dst_off..dst_off + chunk], &rem[..chunk]);
            if chunk < MSG_PAGE_BYTES {
                zero_bytes_novec(&mut shared_mem[dst_off + chunk..dst_off + MSG_PAGE_BYTES]);
            }
            rem = &rem[chunk..];
            slot = (slot + 1) % self.cmdq_count;
        }
        sync_write();
        wr_u32_le(shared_mem, self.cmdq_off + 0x10, slot);
        sync_write();
        self.tx_write_ptr = slot;
        self.tx_seq = seq.wrapping_add(1);
        ring_doorbell()?;
        Ok(seq)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_fragmented_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        mut ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        mut sync_write: impl FnMut(),
    ) -> Result<(u32, u32), NvStatus> {
        let start_seq = self.tx_seq;
        let mut splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let mut packets = 0u32;
        while let Some((hdr, chunk)) = splitter.next_chunk() {
            let _ = self.send_one_580(
                shared_mem,
                scratch,
                hdr.function,
                chunk,
                gfid,
                &mut ring_doorbell,
                &mut sync_write,
            )?;
            packets += 1;
        }
        Ok((start_seq, packets))
    }

    #[inline(never)]
    pub fn recv_one_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        mut sync_read: impl FnMut(),
        mut sync_write: impl FnMut(),
    ) -> Result<Option<(u32, RpcHeader, usize)>, NvStatus> {
        if !self.statq_linked || self.statq_count == 0 {
            return Ok(None);
        }
        sync_read();
        let w = rd_u32_le(shared_mem, self.statq_off + 0x10) % self.statq_count;
        let pending = (w + self.statq_count - self.rx_read_ptr) % self.statq_count;
        if pending == 0 {
            return Ok(None);
        }
        let first_off =
            self.statq_off + self.statq_entry_off + (self.rx_read_ptr as usize) * MSG_PAGE_BYTES;
        if scratch.len() < MSG_PAGE_BYTES || first_off + MSG_PAGE_BYTES > shared_mem.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        copy_bytes_novec(
            &mut scratch[..MSG_PAGE_BYTES],
            &shared_mem[first_off..first_off + MSG_PAGE_BYTES],
        );
        let elem_count = rd_u32_le(scratch, 0x28);
        if elem_count == 0
            || elem_count > pending
            || (elem_count as usize) * MSG_PAGE_BYTES > scratch.len()
        {
            return Err(NvStatus(0x2f));
        }
        for i in 1..(elem_count as usize) {
            let slot = (self.rx_read_ptr + i as u32) % self.statq_count;
            let src_off = self.statq_off + self.statq_entry_off + (slot as usize) * MSG_PAGE_BYTES;
            let dst_off = i * MSG_PAGE_BYTES;
            copy_bytes_novec(
                &mut scratch[dst_off..dst_off + MSG_PAGE_BYTES],
                &shared_mem[src_off..src_off + MSG_PAGE_BYTES],
            );
        }
        let frame_bytes = (elem_count as usize) * MSG_PAGE_BYTES;
        let (seq, rpc, payload) =
            unpack_message(&scratch[..frame_bytes]).map_err(|_| NvStatus(0x2f))?;
        let payload_len = payload.len();
        let new_read = (self.rx_read_ptr + elem_count) % self.statq_count;
        let read_ptr_off = if self.statq_swap_rx {
            self.cmdq_off + MSGQ_RX_HDR_OFF
        } else {
            self.statq_off + self.statq_rx_hdr_off
        };
        wr_u32_le(shared_mem, read_ptr_off, new_read);
        sync_write();
        self.rx_read_ptr = new_read;
        self.rx_seq = seq.wrapping_add(1);
        Ok(Some((seq, rpc, payload_len)))
    }
}

impl Default for SysmemGspQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// Populates the 4 KiB `RMARGS` (`GSP_ARGUMENTS_CACHED`) page for 620.73.04 (`sizeof = 200`,
/// verified directly against `gsp_init_args.h` + `kgspPopulateGspRmInitArgs_IMPL`).
#[allow(clippy::too_many_arguments)]
pub fn write_gsp_rm_init_args_620(
    out_page: &mut [u8],
    shared_mem_phys_addr: u64,
    page_table_entry_count: u32,
    cmd_queue_offset: u64,
    stat_queue_offset: u64,
    rm_state_monitor_pa: u64,
    rm_state_monitor_size: u64,
    bindata_radix3_pa: u64,
    bindata_size: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < GSP_ARGUMENTS_CACHED_BYTES_620 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(out_page);
    wr_u32_le(out_page, 0x00, GSP_ARGUMENTS_MAGIC_VALUE);
    wr_u16_le(out_page, 0x04, GSP_ARGUMENTS_CACHED_BYTES_620 as u16);
    wr_u64_le(out_page, 0x08, GSP_ARGUMENTS_FLAG_STACK_IN_DMEM);
    // MESSAGE_QUEUE_INIT_ARGUMENTS at +0x10 (64 bytes):
    wr_u64_le(out_page, 0x10, 0); // flags = 0 (unencrypted)
    wr_u64_le(out_page, 0x18, shared_mem_phys_addr);
    wr_u64_le(out_page, 0x20, cmd_queue_offset);
    wr_u64_le(out_page, 0x28, stat_queue_offset);
    wr_u32_le(out_page, 0x30, MSG_ELEM_HDR_620_NO_ENC as u32);
    wr_u32_le(out_page, 0x34, MSG_PAGE_BYTES as u32);
    wr_u32_le(out_page, 0x38, GSP_QUEUE_ELEM_SIZE_MAX_620 as u32);
    wr_u32_le(out_page, 0x3c, 4); // queueHeaderAlign
    wr_u32_le(out_page, 0x40, 12); // queueElementAlign = RM_PAGE_SHIFT
    wr_u32_le(out_page, 0x44, page_table_entry_count);
    // rmStateMonitorBufferArgs at +0x88 (136)
    wr_u64_le(out_page, 0x88, rm_state_monitor_pa);
    wr_u64_le(out_page, 0x90, rm_state_monitor_size);
    // bindataArgs at +0x98 (152)
    wr_u64_le(out_page, 0x98, bindata_radix3_pa);
    wr_u64_le(out_page, 0xa0, bindata_size);
    Ok(())
}

/// Populates the 4 KiB `RMARGS` (`GSP_ARGUMENTS_CACHED`) page for 580.178.04.
pub fn write_gsp_rm_init_args(
    out_page: &mut [u8],
    shared_mem_phys_addr: u64,
    page_table_entry_count: u32,
    cmd_queue_offset: u64,
    stat_queue_offset: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 0x60 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(out_page);
    wr_u64_le(out_page, 0x00, shared_mem_phys_addr);
    wr_u32_le(out_page, 0x08, page_table_entry_count);
    wr_u64_le(out_page, 0x10, cmd_queue_offset);
    wr_u64_le(out_page, 0x18, stat_queue_offset);
    out_page[0x30] = 1;
    Ok(())
}

/// Populates page 0 of a contiguous LIBOS log buffer (`LOGINIT`, `LOGINTR`, `LOGRM`, ...):
/// - `+0x00..+0x08`: `0u64` (initial `put` pointer)
/// - `+0x08 + i*8`: `base_dma + i * 0x1000` (so `pTaskLogBuffer[1] == base_dma`, matching
///   both 580 `_setupLogBufferBaremetal` and 620 `kernel_gsp.c:4661`!)
pub fn init_libos_log_page_table(
    page0: &mut [u8],
    base_dma: u64,
    log_bytes: usize,
) -> Result<(), NvStatus> {
    let num_pages = log_bytes.div_ceil(MSG_PAGE_BYTES);
    let table_end = 8usize
        .checked_add(num_pages.checked_mul(8).ok_or(NvStatus::INVALID_ARGUMENT)?)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if page0.len() < MSG_PAGE_BYTES || table_end > MSG_PAGE_BYTES || num_pages == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(&mut page0[..MSG_PAGE_BYTES]);
    let mut i = 0usize;
    while i < num_pages {
        wr_u64_le(
            page0,
            8 + i * 8,
            base_dma.wrapping_add((i as u64) * (MSG_PAGE_BYTES as u64)),
        );
        i += 1;
    }
    Ok(())
}

/// Populates the 4 KiB `LibosMemoryRegionInitArgument[]` page for 620.73.04 LIBOS3
/// (`LOGINIT`, `LOGINTR`, `LOGRM`, `LOGMNOC`, `LOGDBG`, `LOGROOT`, `LOGRMON`, `LOGKRNL`, `RMARGS`, `OOMRPT`, 0).
#[allow(clippy::too_many_arguments)]
pub fn write_libos_init_args_v3_620(
    out_page: &mut [u8],
    loginit_dma: u64,
    logintr_dma: u64,
    logrm_dma: u64,
    logmnoc_dma: u64,
    logdbg_dma: u64,
    logroot_dma: u64,
    logrmon_dma: u64,
    logkrnl_dma: u64,
    rmargs_dma: u64,
    oom_report_dma: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 11 * 32 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(out_page);
    let log_sz = LIBOS_LOG_BUFFER_BYTES as u64;
    let entries = [
        // LOGINIT MUST be first (`kernel_gsp.c:8342`)
        LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            loginit_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGINTR\0",
            logintr_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRM\0\0\0",
            logrm_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGMNOC\0",
            logmnoc_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGDBG\0\0",
            logdbg_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGROOT\0",
            logroot_dma,
            LIBOS3_SMALL_LOG_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRMON\0",
            logrmon_dma,
            LIBOS3_SMALL_LOG_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGKRNL\0",
            logkrnl_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"RMARGS\0\0",
            rmargs_dma,
            MSG_PAGE_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"OOMRPT\0\0",
            oom_report_dma,
            GSP_OOM_REPORT_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
    ];
    for (idx, e) in entries.iter().enumerate() {
        let base = idx * 32;
        wr_u64_le(out_page, base, e.id8);
        wr_u64_le(out_page, base + 0x08, e.pa);
        wr_u64_le(out_page, base + 0x10, e.size);
        out_page[base + 0x18] = e.kind;
        out_page[base + 0x19] = e.loc;
    }
    Ok(())
}

/// Populates the 4 KiB `LibosMemoryRegionInitArgument[]` page for 580 LIBOS3 (`GA10x`/`AD10x`).
#[allow(clippy::too_many_arguments)]
pub fn write_libos_init_args_v3(
    out_page: &mut [u8],
    logintr_dma: u64,
    logrm_dma: u64,
    logmnoc_dma: u64,
    logdbg_dma: u64,
    logroot_dma: u64,
    loginit_dma: u64,
    logkrnl_dma: u64,
    rmargs_dma: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 9 * 32 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes_novec(out_page);
    let log_sz = LIBOS_LOG_BUFFER_BYTES as u64;
    let entries = [
        LibosMemoryRegionInitArgument::new(
            *b"LOGINTR\0",
            logintr_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRM\0\0\0",
            logrm_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGMNOC\0",
            logmnoc_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGDBG\0\0",
            logdbg_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGROOT\0",
            logroot_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            loginit_dma,
            LIBOS3_LOGINIT_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGKRNL\0",
            logkrnl_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"RMARGS\0\0",
            rmargs_dma,
            MSG_PAGE_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
    ];
    for (idx, e) in entries.iter().enumerate() {
        let base = idx * 32;
        wr_u64_le(out_page, base, e.id8);
        wr_u64_le(out_page, base + 0x08, e.pa);
        wr_u64_le(out_page, base + 0x10, e.size);
        out_page[base + 0x18] = e.kind;
        out_page[base + 0x19] = e.loc;
    }
    Ok(())
}

/// Host PCI & system metadata for 580 `GSP_SET_SYSTEM_INFO` (`0x3a8` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspSystemInfoParams {
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subvendor_id: u16,
    pub subdevice_id: u16,
    pub revision_id: u8,
    pub is_primary: bool,
    pub max_user_va: u64,
    pub host_page_size: u64,
    pub notify_op_shared_surface_phys_addr: u64,
}

impl GspSystemInfoParams {
    pub const fn domain_bus_dev_fn(&self) -> u64 {
        ((self.domain as u64) << 32)
            | ((self.bus as u64) << 8)
            | (((self.device & 0x1f) as u64) << 3)
            | ((self.function & 0x7) as u64)
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<usize, NvStatus> {
        if out.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut out[..GSP_SET_SYSTEM_INFO_BYTES]);
        wr_u64_le(out, 0x00, self.gpu_phys_addr);
        wr_u64_le(out, 0x08, self.gpu_phys_fb_addr);
        wr_u64_le(out, 0x10, self.gpu_phys_inst_addr);
        wr_u64_le(out, 0x18, 0);
        wr_u64_le(out, 0x20, self.domain_bus_dev_fn());
        wr_u64_le(out, 0x28, 0);
        wr_u64_le(out, 0x30, self.notify_op_shared_surface_phys_addr);
        wr_u64_le(out, 0x48, self.max_user_va);
        wr_u32_le(out, 0x50, 0x0008_8000);
        wr_u32_le(out, 0x54, 0x0000_1000);
        wr_u32_le(
            out,
            0x58,
            (u32::from(self.device_id) << 16) | u32::from(self.vendor_id),
        );
        wr_u32_le(
            out,
            0x5c,
            (u32::from(self.subdevice_id) << 16) | u32::from(self.subvendor_id),
        );
        wr_u32_le(out, 0x60, u32::from(self.revision_id));
        out[0x68] = u8::from(self.is_primary);
        wr_u64_le(out, 0x398, self.host_page_size);
        Ok(GSP_SET_SYSTEM_INFO_BYTES)
    }
}

/// Executes a GSP CPU Sequencer `CORE_*` opcode (`5..=8`) on GA102/GA106.
#[inline(never)]
pub fn execute_gsp_sequencer_core_op(
    io: &mut impl RegisterIo,
    op: u32,
    libos_args_dma: u64,
    boot_app_version: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), NvStatus> {
    let gsp = FalconRegs::GA102_GSP;
    let sec2 = FalconRegs::GA102_SEC2;
    match op {
        opcode::CORE_RESET => {
            reset_falcon_ga102(io, gsp, 200_000, &mut delay_us)?;
            let fbif_ctl = io.read32(gsp.fbif_base + flcn_off::FBIF_CTL)?;
            io.write32(gsp.fbif_base + flcn_off::FBIF_CTL, fbif_ctl | (1 << 7))?;
            io.write32(gsp.reg_base + flcn_off::DMACTL, 0)?;
            Ok(())
        }
        opcode::CORE_START => start_falcon_cpu_tu102(io, gsp),
        opcode::CORE_WAIT_FOR_HALT => wait_falcon_halt(io, gsp, 200_000, &mut delay_us),
        opcode::CORE_RESUME => {
            reset_into_riscv_ga102(io, gsp, 200_000, &mut delay_us)?;
            program_libos_boot_args_addr(io, libos_args_dma)?;
            start_falcon_cpu_tu102(io, sec2)?;
            let mut reloaded = false;
            for _ in 0..400_000u32 {
                let s14 = io.read32(NV_PGC6_BSI_SECURE_SCRATCH_14)?;
                if (s14 & NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE) != 0 {
                    reloaded = true;
                    break;
                }
                delay_us(10);
            }
            let sec2_mb0 = io.read32(sec2.reg_base + flcn_off::MAILBOX0)?;
            if !reloaded || sec2_mb0 != 0 {
                return Err(NvStatus(0x65));
            }
            io.write32(gsp.reg_base + flcn_off::FALCON_OS, boot_app_version)?;
            if !is_riscv_active_ga102(io, gsp)? {
                return Err(NvStatus(0x55));
            }
            Ok(())
        }
        _ => Err(NvStatus::INVALID_ARGUMENT),
    }
}

/// Payload offset inside a single-packet 580.178.04 scratch buffer.
pub const MSG_580_PAYLOAD_OFFSET: usize = MSG_ELEM_HEADER_BYTES + 32;
/// Payload offset inside a 620.73.04 MCTP+NVDM scratch buffer (`24B` header).
pub const MSG_620_NVDM_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC;
/// Payload offset inside a 620.73.04 `NVDM_TYPE_RM_RPC` scratch buffer (`24B + 32B`).
pub const MSG_620_RPC_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
/// Payload offset inside a 620.73.04 `NVDM_TYPE_GMCAPI` scratch buffer (`24B + 40B`).
pub const MSG_620_GMCAPI_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::nvkv::{cmd as gmc_cmd, sc_key, NvkvWriter, R620GspStaticConfig};
    extern crate std;
    use std::vec;

    struct DummyIo {
        cmd_head: u32,
        cmd_tail: u32,
        msg_head: u32,
        msg_tail: u32,
    }

    impl RegisterIo for DummyIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                NV_PGSP_MSGQ_HEAD_0 => Ok(self.msg_head),
                NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                NV_PGSP_QUEUE_HEAD_0 => self.cmd_head = value,
                NV_PGSP_CMDQ_TAIL_0 => self.cmd_tail = value,
                NV_PGSP_MSGQ_HEAD_0 => self.msg_head = value,
                NV_PGSP_MSGQ_TAIL_0 => self.msg_tail = value,
                _ => {}
            }
            Ok(())
        }
    }

    #[test]
    fn r620_msgq_v2_ring_wrap_and_gmcapi_frame_work() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 99,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 99,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Verify msgqTxHeader v2.0 at cmdq + 0
        assert_eq!(rd_u16_le(&shared, GSP_CMDQ_OFFSET), 2);
        assert_eq!(rd_u16_le(&shared, GSP_CMDQ_OFFSET + 2), 0);
        assert_eq!(rd_u32_le(&shared, GSP_CMDQ_OFFSET + 4), 0x4_0000);
        assert_eq!(rd_u32_le(&shared, GSP_CMDQ_OFFSET + 8), 0x1000);
        assert_eq!(rd_u32_le(&shared, GSP_CMDQ_OFFSET + 12), 63);
        assert_eq!(rd_u32_le(&shared, GSP_CMDQ_OFFSET + 16), 0x1000);
        assert_eq!(io.cmd_head, 0);

        // Before GSP writes statq header, try_link_statq_620 returns Ok(false).
        assert!(!q.try_link_statq_620(&shared, &mut io).unwrap());

        // Simulate GSP writing v2.0 statq header (512 KiB = 127 entries).
        wr_u16_le(&mut shared, GSP_STATQ_OFFSET, 2);
        wr_u16_le(&mut shared, GSP_STATQ_OFFSET + 2, 0);
        wr_u32_le(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        wr_u32_le(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        wr_u32_le(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        wr_u32_le(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(q.try_link_statq_620(&shared, &mut io).unwrap());
        assert_eq!(io.msg_tail, 0);
        assert_eq!(q.statq_count, 127);

        // Send a multi-page GMCAPI_CMD_GSP_INIT (5000B > 4096B -> 2 elements) across ring wrap!
        q.tx_write_ptr = 62;
        io.cmd_head = 62;
        io.cmd_tail = 62;
        let big_payload = vec![0xabu8; 5000];
        let seq = q
            .send_gmcapi_620(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                gmc_cmd::GSP_INIT,
                &big_payload,
                49152,
                || {},
            )
            .unwrap();
        assert_eq!(seq, 0);
        assert_eq!(io.cmd_head, 64); // 62 + 2 monotonic!
                                     // Slot 62 holds page 0 (MCTP magic + GMCAPI_HEADER + first bytes), slot 0 holds wrapped page 1!
        let slot62 = GSP_CMDQ_OFFSET + MSGQ_ENTRY_OFF + 62 * MSG_PAGE_BYTES;
        let slot0 = GSP_CMDQ_OFFSET + MSGQ_ENTRY_OFF;
        assert_eq!(rd_u32_le(&shared, slot62), MCTP_MAGIC);
        assert_eq!(rd_u32_le(&shared, slot62 + 4), 24 + 40 + 5000);
        assert_eq!(shared[slot0], 0xab);

        // Simulate GSP sending a multi-page GMCAPI response wrapping across statq slot 126 -> slot 0,
        // preceded by a stale MCTP_MAGIC_SEEN slot at 125!
        q.rx_read_ptr = 125;
        io.msg_tail = 125;
        let slot125 = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + 125 * MSG_PAGE_BYTES;
        wr_u32_le(&mut shared, slot125, MCTP_MAGIC_SEEN);
        wr_u32_le(&mut shared, slot125 + 4, 64);

        let mut nvkv_out = vec![0u8; 256];
        let mut nw = NvkvWriter::new(&mut nvkv_out);
        nw.set_string8(0, sc_key::GPU_NAME_STRING, b"RTX 3060")
            .unwrap();
        let nvkv_len = nw.bytes_written();
        let gmc_rep = GmcApiHeader::response(gmc_cmd::GSP_INIT, nvkv_len as u32, seq, 0);
        let nvdm_len = GMCAPI_HEADER_BYTES + nvkv_len;
        let total_mctp = MSG_ELEM_HDR_620_NO_ENC + nvdm_len;

        let slot126 = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + 126 * MSG_PAGE_BYTES;
        wr_u32_le(&mut shared, slot126, MCTP_MAGIC);
        wr_u32_le(&mut shared, slot126 + 4, total_mctp as u32);
        wr_u32_le(
            &mut shared,
            slot126 + 8,
            mctp_create_transport_header(1, 1, 0, 0, 0),
        );
        wr_u32_le(
            &mut shared,
            slot126 + 12,
            mctp_create_nvdm_header(NVDM_TYPE_GMCAPI),
        );
        wr_u32_le(&mut shared, slot126 + 16, nvdm_len as u32);
        gmc_rep
            .encode(
                &mut shared[slot126 + MSG_ELEM_HDR_620_NO_ENC
                    ..slot126 + MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES],
            )
            .unwrap();
        shared[slot126 + MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES
            ..slot126 + MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES + nvkv_len]
            .copy_from_slice(&nvkv_out[..nvkv_len]);
        io.msg_head = 127;

        let (nvdm_t, rlen) = q
            .recv_one_620(&mut shared, &mut scratch, &mut io, || {}, || {})
            .unwrap()
            .unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_GMCAPI);
        assert_eq!(rlen, nvdm_len);
        // Verify MCTP_MAGIC_SEEN was stamped back into slot 126 and tail advanced to 127
        assert_eq!(rd_u32_le(&shared, slot126), MCTP_MAGIC_SEEN);
        assert_eq!(io.msg_tail, 127);

        let dec_hdr = GmcApiHeader::decode(
            &scratch
                [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + GMCAPI_HEADER_BYTES],
        )
        .unwrap();
        assert!(dec_hdr.is_response());
        assert_eq!(dec_hdr.command_id(), gmc_cmd::GSP_INIT);
        let mut cfg = R620GspStaticConfig::empty();
        R620GspStaticConfig::decode_into(
            &scratch[MSG_620_GMCAPI_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + rlen],
            &mut cfg,
        )
        .unwrap();
        assert_eq!(&cfg.gpu_name[..9], b"RTX 3060\0");
    }

    #[test]
    fn r620_gsp_arguments_cached_and_libos3_layout_match_620_headers() {
        let mut rmargs = [0u8; MSG_PAGE_BYTES];
        write_gsp_rm_init_args_620(
            &mut rmargs,
            0x1_2345_0000,
            193,
            0x1000,
            0x41000,
            0x2_0000_0000,
            0x1000,
            0x3_0000_0000,
            56_128_512,
        )
        .unwrap();
        assert_eq!(rd_u32_le(&rmargs, 0x00), GSP_ARGUMENTS_MAGIC_VALUE);
        assert_eq!(rd_u16_le(&rmargs, 0x04), 200);
        assert_eq!(
            u64::from_le_bytes(rmargs[0x08..0x10].try_into().unwrap()),
            GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0x18..0x20].try_into().unwrap()),
            0x1_2345_0000
        );
        assert_eq!(rd_u32_le(&rmargs, 0x30), 24);
        assert_eq!(rd_u32_le(&rmargs, 0x38), 0x1_0000);
        assert_eq!(rd_u32_le(&rmargs, 0x44), 193);
        assert_eq!(
            u64::from_le_bytes(rmargs[0x88..0x90].try_into().unwrap()),
            0x2_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0x98..0xa0].try_into().unwrap()),
            0x3_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0xa0..0xa8].try_into().unwrap()),
            56_128_512
        );

        let mut libos = [0u8; MSG_PAGE_BYTES];
        write_libos_init_args_v3_620(
            &mut libos, 0x1_0000, 0x2_0000, 0x3_0000, 0x4_0000, 0x5_0000, 0x6_0000, 0x7_0000,
            0x8_0000, 0x9_0000, 0xa_0000,
        )
        .unwrap();
        // Entry 0 must be LOGINIT
        assert_eq!(
            u64::from_le_bytes(libos[0x08..0x10].try_into().unwrap()),
            0x1_0000
        );
        // Entry 6 is LOGRMON (size 0x1000)
        assert_eq!(
            u64::from_le_bytes(libos[6 * 32 + 0x10..6 * 32 + 0x18].try_into().unwrap()),
            0x1000
        );
        // Entry 9 is OOMRPT (pa 0xa_0000, size 0x4000)
        assert_eq!(
            u64::from_le_bytes(libos[9 * 32 + 0x08..9 * 32 + 0x10].try_into().unwrap()),
            0xa_0000
        );
        assert_eq!(
            u64::from_le_bytes(libos[9 * 32 + 0x10..9 * 32 + 0x18].try_into().unwrap()),
            0x4000
        );
        // Entry 10 is zero terminator
        assert_eq!(
            u64::from_le_bytes(libos[10 * 32..10 * 32 + 8].try_into().unwrap()),
            0
        );
    }

    #[test]
    fn classify_gsp_escape_routes_cpu_rm_subdevice_controls_locally() {
        let make_ctrl_top = |cmd: u32, size: u32| -> [u8; 0x20] {
            let mut top = [0u8; 0x20];
            wr_u32_le(&mut top, 0x00, 0xc1d0_0001);
            wr_u32_le(&mut top, 0x04, 0x0002_0001);
            wr_u32_le(&mut top, 0x08, cmd);
            wr_u32_le(&mut top, 0x10, 0x7ffe_1000);
            wr_u32_le(&mut top, 0x18, size);
            top
        };

        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0110, 68)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0111, 64)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1701, 16)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1303, 1028)),
            GspEscapeRoute::LocalOnly
        );
        // Physical GSP-RM controls keep forwarding over the sysmem command queue.
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0102, 564)),
            GspEscapeRoute::ForwardGsp
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1803, 200)),
            GspEscapeRoute::ForwardGsp
        );
        // CPU-RM-only SemaphoreSurface (0x00da) and UserSharedData (0x00de) route locally.
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00da_0001, 8)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00de_0001, 8)),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_da = [0u8; 0x30];
        wr_u32_le(&mut alloc_da, 0x0c, 0x00da);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_da),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_fe = [0u8; 0x30];
        wr_u32_le(&mut alloc_fe, 0x0c, 0x00fe);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_fe),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_70 = [0u8; 0x30];
        wr_u32_le(&mut alloc_70, 0x0c, 0x0070);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_70),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00fe_0101, 229392)),
            GspEscapeRoute::LocalOnly
        );
    }
}
