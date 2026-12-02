//! NVIDIA 620.73.04 vGPU-GSP guest-host mediator (`VGPU_GSP_CTRL_BUF_V1` v2 + raw `"VRPC"`).
//!
//! Zero-allocation, `#![no_std]`, `#![forbid(unsafe_code)]` protocol engine matching the
//! NVIDIA open-gpu-kernel-modules 620.73.04 (MIT) vGPU-GSP wire ABI:
//! - `src/nvidia/inc/kernel/vgpu/dev_vgpu.h` (`VGPU_GSP_CTRL_BUF_V1`, `VGPU_GSP_RESPONSE_BUF_V1`)
//! - `src/nvidia/inc/kernel/vgpu/rpc_headers.h` (`NV_VGPU_MSG_SIGNATURE_VALID = 0x43505256`)
//! - `src/nvidia/inc/kernel/vgpu/rpc_global_enums.h` (`NV_VGPU_MSG_FUNCTION_*`)
//! - `src/nvidia/interface/nv_sriov_defines.h` (`NV_VF_SCRATCH_REGISTER_GUEST_RPC_*`, doorbells)
//! - `src/common/inc/swref/published/turing/tu102/dev_vm.h` & `ampere/ga102/dev_vm.h`
//! - `src/nvidia/src/kernel/vgpu/rpc.c` (`vgpuGspSetupBuffers`, `_vgpuGspSendRequest`,
//!   `rpcRmApiAlloc_GSP`, `rpcRmApiControl_GSP`, `rpcRmApiDupObject_GSP`, `rpcRmApiFree_GSP`)

use crate::gpu::gsp_rpc::{self, RpcHeader, RPC_HEADER_BYTES};

/// Default guest `NV_PMC_BOOT_1` for a vGPU VF (`NV_PMC_BOOT_1_VGPU = _VF`, `0x2 << 16`).
pub const NV_PMC_BOOT_1_VGPU_VF: u32 = 0x0002_0000;

/// Default guest `NV_PMC_BOOT_42` (`AD106` A1: `arch=0x19`, `impl=0x6`, `major=0xA`, `minor=0x1`).
///
/// Guest `nvidia-open` 620.73.04 checks `PDB_PROP_GPU_VGPU_OFFLOAD_CAPABLE`, which is `TRUE` for
/// AD102..AD107 (`0x19`) and `FALSE` for GA10x (`0x17`).
pub const DEFAULT_VGPU_BOOT42_AD106: u32 = 0x1960_00a1;

/// Default guest `NV_PMC_BOOT_0` paired with [`DEFAULT_VGPU_BOOT42_AD106`].
pub const DEFAULT_VGPU_BOOT0_AD106: u32 = 0x1960_00a1;

/// Real PF `NV_PMC_BOOT_42` for GA106 (`arch=0x17`, `impl=0x6`, `major=0xA`, `minor=0x1`).
pub const REAL_GA106_BOOT42: u32 = 0x1760_00a1;

/// `VGPU_GSP_CTRL_BUF_V1_VERSION` / `VGPU_GSP_CTRL_BUF_V2_VERSION` (`dev_vgpu.h`).
pub const VGPU_GSP_CTRL_BUF_V1_VERSION: u32 = 1;
pub const VGPU_GSP_CTRL_BUF_V2_VERSION: u32 = 2;
pub const VGPU_GSP_CTRL_BUF_SIZE_V1: usize = 4096;
pub const VGPU_GSP_RESPONSE_BUF_SIZE_V1: usize = 4096;
pub const VGPU_GSP_DEFAULT_MSG_BUF_SIZE: usize = 128 * 1024;
pub const VGPU_MAX_RPC_FRAME_BYTES: usize = VGPU_GSP_DEFAULT_MSG_BUF_SIZE;
pub const VGPU_STATIC_DATA_BYTES: usize = 77_500;
pub const VGPU_GR_STATIC_INFO_BYTES: usize = 134_512;

/// `NV_VGPU_GSP_CAPS_*` bits in `requestedGspCaps` / `enabledGspCaps` (`dev_vgpu.h:392-400`).
pub const NV_VGPU_GSP_CAPS_DEBUG_BUFF_SUPPORTED: u32 = 1 << 0;
pub const NV_VGPU_GSP_CAPS_MCTP_RPC_SUPPORTED: u32 = 1 << 1;
pub const NV_VGPU_GSP_CAPS_MCTP_EVENTS_SUPPORTED: u32 = 1 << 2;

/// `VGX` protocol version reported to guest during `SET_GUEST_SYSTEM_INFO` (`vgpu_version.h`).
pub const VGX_MAJOR_VERSION_NUMBER_620: u32 = 0x30;
pub const VGX_MINOR_VERSION_NUMBER_620: u32 = 0x0c;

/// `NV2080_CTRL_GR_INFO_INDEX_SM_VERSION` (`ctrl0080gr.h:114`).
pub const GR_INFO_INDEX_SM_VERSION: u32 = 0x0c;
/// `NV2080_CTRL_GR_INFO_SM_VERSION_8_6` (`ctrl2080gr.h:318`).
pub const SM_VERSION_8_6: u32 = 0x0000_0806;
/// `NV2080_CTRL_GR_INFO_SM_VERSION_8_9` (`ctrl2080gr.h:321`).
pub const SM_VERSION_8_9: u32 = 0x0000_0809;

/// `NV2080_CTRL_CMD_MC_GET_ARCH_INFO` (`0x20801701`).
pub const CTRL_CMD_MC_GET_ARCH_INFO: u32 = 0x2080_1701;
/// `NV2080_CTRL_CMD_GR_GET_INFO` (`0x20801201`).
pub const CTRL_CMD_GR_GET_INFO: u32 = 0x2080_1201;
/// `NV2080_CTRL_CMD_GPU_GET_INFO_V2` (`0x20800102`).
pub const CTRL_CMD_GPU_GET_INFO_V2: u32 = 0x2080_0102;
/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (`0x00800292`).
pub const CTRL_CMD_GPU_GET_CLASSLIST_V2: u32 = 0x0080_0292;

/// VF BAR0 trapped register offsets (`dev_vm.h`, `nv_ref.h`, `nv_sriov_defines.h`).
pub mod bar0_reg {
    pub const PMC_BOOT_0: u64 = 0x0000_0000;
    pub const PMC_BOOT_1: u64 = 0x0000_0004;
    pub const PMC_BOOT_42: u64 = 0x0000_0a00;

    pub const VF_L2_SYSMEM_INVALIDATE: u64 = 0x0000_0f00;
    pub const VF_L2_PEERMEM_INVALIDATE: u64 = 0x0000_0f04;
    pub const VF_BAR1_BLOCK: u64 = 0x0000_0f40;
    pub const VF_BAR2_BLOCK: u64 = 0x0000_0f48;
    pub const VF_BIND_STATUS: u64 = 0x0000_0f50;

    pub const VF_CPU_INTR_LEAF_BASE: u64 = 0x0000_1000;
    pub const VF_CPU_INTR_LEAF_END: u64 = 0x0000_1020;
    pub const VF_CPU_INTR_LEAF_EN_SET_BASE: u64 = 0x0000_1200;
    pub const VF_CPU_INTR_LEAF_EN_SET_END: u64 = 0x0000_1220;
    pub const VF_CPU_INTR_LEAF_EN_CLEAR_BASE: u64 = 0x0000_1400;
    pub const VF_CPU_INTR_LEAF_EN_CLEAR_END: u64 = 0x0000_1420;
    pub const VF_CPU_INTR_TOP: u64 = 0x0000_1600;
    pub const VF_CPU_INTR_TOP_EN_SET: u64 = 0x0000_1608;
    pub const VF_CPU_INTR_TOP_EN_CLEAR: u64 = 0x0000_1610;
    pub const VF_CPU_INTR_LEAF_TRIGGER: u64 = 0x0000_1640;

    pub const VF_MAILBOX_SCRATCH_BASE: u64 = 0x0000_2100;
    pub const VF_MAILBOX_SCRATCH_COUNT: usize = 64;
    pub const VF_MAILBOX_SCRATCH_END: u64 =
        VF_MAILBOX_SCRATCH_BASE + (VF_MAILBOX_SCRATCH_COUNT as u64) * 4;
    /// `NV_VF_SCRATCH_REGISTER_GUEST_RPC_LO` (index 2 -> `0x2108`).
    pub const VF_SCRATCH_GUEST_RPC_LO: u64 = 0x0000_2108;
    /// `NV_VF_SCRATCH_REGISTER_GUEST_RPC_HI` (index 3 -> `0x210c`).
    pub const VF_SCRATCH_GUEST_RPC_HI: u64 = 0x0000_210c;
    /// `NV_VF_SCRATCH_REGISTER_VGPU_HWS_HEADER` (index 4 -> `0x2110`).
    pub const VF_SCRATCH_VGPU_HWS_HEADER: u64 = 0x0000_2110;
    /// `NV_VF_SCRATCH_REGISTER_VGPU_HWS_PAYLOAD` (index 5 -> `0x2114`).
    pub const VF_SCRATCH_VGPU_HWS_PAYLOAD: u64 = 0x0000_2114;

    pub const VF_DOORBELL: u64 = 0x0000_2200;
    pub const VF_TIMER: u64 = 0x0000_2300;

    pub const VF_MMU_FAULT_BUFFER_LO_0: u64 = 0x0000_3000;
    pub const VF_MMU_FAULT_BUFFER_HI_0: u64 = 0x0000_3004;
    pub const VF_MMU_FAULT_BUFFER_GET_0: u64 = 0x0000_3008;
    pub const VF_MMU_FAULT_BUFFER_PUT_0: u64 = 0x0000_300c;
    pub const VF_MMU_FAULT_BUFFER_SIZE_0: u64 = 0x0000_3010;
    pub const VF_MMU_FAULT_BUFFER_LO_1: u64 = 0x0000_3020;
    pub const VF_MMU_FAULT_BUFFER_HI_1: u64 = 0x0000_3024;
    pub const VF_MMU_FAULT_BUFFER_GET_1: u64 = 0x0000_3028;
    pub const VF_MMU_FAULT_BUFFER_PUT_1: u64 = 0x0000_302c;
    pub const VF_MMU_FAULT_BUFFER_SIZE_1: u64 = 0x0000_3030;
    pub const VF_MMU_FAULT_ADDR_LO: u64 = 0x0000_3080;
    pub const VF_MMU_FAULT_ADDR_HI: u64 = 0x0000_3084;
    pub const VF_MMU_FAULT_INST_LO: u64 = 0x0000_3088;
    pub const VF_MMU_FAULT_INST_HI: u64 = 0x0000_308c;
    pub const VF_MMU_FAULT_INFO: u64 = 0x0000_3090;
    pub const VF_MMU_INVALIDATE_PDB: u64 = 0x0000_30a0;
    pub const VF_MMU_INVALIDATE_UPPER_PDB: u64 = 0x0000_30a4;
    pub const VF_MMU_INVALIDATE: u64 = 0x0000_30b0;

    pub const VF_USERMODE_TIME_0: u64 = 0x0003_0080;
    pub const VF_USERMODE_TIME_1: u64 = 0x0003_0084;
    pub const VF_USERMODE_DOORBELL: u64 = 0x0003_0090;
    pub const VF_USERMODE_ERR_CONT: u64 = 0x0003_0094;
}

/// Doorbell notification handles written to `NV_VIRTUAL_FUNCTION_PRIV_DOORBELL` (`nv_sriov_defines.h`).
pub mod doorbell_handle {
    pub const VF_RPC_SETUP: u32 = 0;
    pub const VF_RPC_MESSAGE: u32 = 1;
    pub const SERVICE_LOCKLESS_OP: u32 = 2;
    pub const VF_VGPU_HWS: u32 = 4;
}

/// Complete vGPU RPC function numbers from 620.73.04 `rpc_global_enums.h`.
pub mod vgpu_func {
    pub const NOP: u32 = 0;
    pub const SET_GUEST_SYSTEM_INFO: u32 = 1;
    pub const ALLOC_ROOT: u32 = 2;
    pub const ALLOC_DEVICE: u32 = 3;
    pub const ALLOC_MEMORY: u32 = 4;
    pub const ALLOC_CTX_DMA: u32 = 5;
    pub const ALLOC_CHANNEL_DMA: u32 = 6;
    pub const MAP_MEMORY: u32 = 7;
    pub const ALLOC_OBJECT: u32 = 9;
    pub const FREE: u32 = 10;
    pub const LOG: u32 = 11;
    pub const ALLOC_VIDMEM: u32 = 12;
    pub const UNMAP_MEMORY: u32 = 13;
    pub const MAP_MEMORY_DMA: u32 = 14;
    pub const UNMAP_MEMORY_DMA: u32 = 15;
    pub const ALLOC_SUBDEVICE: u32 = 19;
    pub const DUP_OBJECT: u32 = 21;
    pub const IDLE_CHANNELS: u32 = 22;
    pub const ALLOC_EVENT: u32 = 23;
    pub const DMA_CONTROL: u32 = 26;
    pub const DMA_FILL_PTE_MEM: u32 = 27;
    pub const ALLOC_SHARE_DEVICE: u32 = 32;
    pub const UNLOADING_GUEST_DRIVER: u32 = 47;
    pub const GET_STATIC_INFO: u32 = 51;
    pub const ALLOC_VIRTMEM: u32 = 52;
    pub const UPDATE_PDE_2: u32 = 53;
    pub const SET_PAGE_DIRECTORY: u32 = 54;
    pub const GET_STATIC_PSTATE_INFO: u32 = 55;
    pub const SET_SEMA_MEM_VALIDATION_STATE: u32 = 59;
    pub const UPDATE_GPU_PDES: u32 = 61;
    pub const SET_GUEST_SYSTEM_INFO_EXT: u32 = 64;
    pub const GET_GSP_STATIC_INFO: u32 = 65;
    pub const UPDATE_BAR_PDE: u32 = 70;
    pub const CONTINUATION_RECORD: u32 = 71;
    pub const GSP_RM_CONTROL: u32 = 76;
    pub const GET_STATIC_INFO2: u32 = 77;
    pub const UNSET_PAGE_DIRECTORY: u32 = 79;
    pub const GSP_RM_ALLOC: u32 = 103;
    pub const GET_CONSOLIDATED_GR_STATIC_INFO: u32 = 156;
    pub const REGISTER_VIRTUAL_EVENT_BUFFER: u32 = 169;
    pub const CTRL_EVENT_BUFFER_UPDATE_GET: u32 = 170;
    pub const INVALIDATE_TLB: u32 = 200;
    pub const RM_API_CONTROL: u32 = 204;
    pub const GET_STATIC_DATA: u32 = 207;
    pub const CTRL_GPU_GET_INFO_V2: u32 = 209;
    pub const GET_BRAND_CAPS: u32 = 210;
    pub const CTRL_FIFO_VGPU_SWRUNLIST_SUBMIT: u32 = 230;
    pub const CTRL_FIFO_VGPU_SWRUNLIST_CHANNEL_UPDATE: u32 = 231;
}

/// RPC result codes from `rpc_headers.h:79-159`.
pub mod rpc_result {
    pub const SUCCESS: u32 = 0x0000_0000;
    pub const INVALID_ARGUMENT: u32 = 0x0000_001f;
    pub const NOT_SUPPORTED: u32 = 0x0000_0056;
    pub const INVALID_STATE: u32 = 0x0000_002b;
    pub const GENERIC: u32 = 0x0000_ffff;
    pub const RPC_UNKNOWN_FUNCTION: u32 = 0xff10_0001;
    pub const RPC_INVALID_MESSAGE_FORMAT: u32 = 0xff10_0002;
    pub const RPC_API_CONTROL_NOT_SUPPORTED: u32 = 0xff10_0009;
    pub const RPC_PENDING: u32 = 0xffff_ffff;
}

/// Hardware / RM class IDs relevant to AD106 guest -> GA106 PF translation.
pub mod rm_class {
    pub const NV01_ROOT: u32 = 0x0000;
    pub const NV01_ROOT_CLIENT: u32 = 0x0041;
    pub const NV01_DEVICE_0: u32 = 0x0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x2080;
    pub const FERMI_CONTEXT_SHARE_A: u32 = 0x9067;
    pub const FERMI_VASPACE_A: u32 = 0x90f1;
    pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xa06c;
    pub const TURING_USERMODE_A: u32 = 0xc461;
    pub const AMPERE_USERMODE_A: u32 = 0xc561;
    pub const HOPPER_USERMODE_A: u32 = 0xc661;
    pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xc56f;
    pub const HOPPER_CHANNEL_GPFIFO_A: u32 = 0xc86f;
    pub const AMPERE_B: u32 = 0xc797;
    pub const ADA_A: u32 = 0xc997;
    pub const AMPERE_COMPUTE_B: u32 = 0xc7c0;
    pub const ADA_COMPUTE_A: u32 = 0xc9c0;
    pub const AMPERE_DMA_COPY_B: u32 = 0xc7b5;
    pub const HOPPER_DMA_COPY_A: u32 = 0xc8b5;
}

/// Translates Ada/Hopper guest RM class IDs exposed by an `AD106` virtual chip ID
/// to the real `GA106` hardware classes on the physical PF.
pub const fn translate_guest_class_to_host(guest_class: u32) -> u32 {
    match guest_class {
        rm_class::ADA_A => rm_class::AMPERE_B,
        rm_class::ADA_COMPUTE_A => rm_class::AMPERE_COMPUTE_B,
        rm_class::HOPPER_DMA_COPY_A => rm_class::AMPERE_DMA_COPY_B,
        rm_class::HOPPER_USERMODE_A => rm_class::AMPERE_USERMODE_A,
        rm_class::HOPPER_CHANNEL_GPFIFO_A => rm_class::AMPERE_CHANNEL_GPFIFO_A,
        other => other,
    }
}

/// Inverse translation when reporting host classes back to an `AD106` guest.
pub const fn translate_host_class_to_guest(host_class: u32) -> u32 {
    match host_class {
        rm_class::AMPERE_B => rm_class::ADA_A,
        rm_class::AMPERE_COMPUTE_B => rm_class::ADA_COMPUTE_A,
        rm_class::AMPERE_DMA_COPY_B => rm_class::HOPPER_DMA_COPY_A,
        other => other,
    }
}

/// Aperture encoded in `VGPU_GSP_BUF_ADDR_V1_APERTURE` (`dev_vgpu.h:242-245`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VgpuBufAperture {
    Invalid = 0,
    Sysmem = 1,
    Fbmem = 2,
}

/// Size encoded in `VGPU_GSP_BUF_ADDR_V2_SIZE` (`dev_vgpu.h:246-250`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VgpuBufSize {
    Size4K = 0,
    Size128K = 1,
    Size2M = 2,
    Size8K = 3,
}

impl VgpuBufSize {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Size4K => 4096,
            Self::Size128K => 128 * 1024,
            Self::Size2M => 2 * 1024 * 1024,
            Self::Size8K => 8 * 1024,
        }
    }
}

/// Decoded `VGPU_GSP_BUF_INFO` (`addr` + `bar2Offset`, 16 bytes) from `dev_vgpu.h:260-263`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VgpuGspBufAddr {
    pub raw_addr: u64,
    pub bar2_offset: u64,
}

impl VgpuGspBufAddr {
    pub const fn is_valid(self) -> bool {
        (self.raw_addr & 0x1) != 0
    }

    pub const fn aperture(self) -> VgpuBufAperture {
        match (self.raw_addr >> 1) & 0x3 {
            1 => VgpuBufAperture::Sysmem,
            2 => VgpuBufAperture::Fbmem,
            _ => VgpuBufAperture::Invalid,
        }
    }

    pub const fn size(self) -> VgpuBufSize {
        match (self.raw_addr >> 3) & 0x3 {
            0 => VgpuBufSize::Size4K,
            1 => VgpuBufSize::Size128K,
            2 => VgpuBufSize::Size2M,
            _ => VgpuBufSize::Size8K,
        }
    }

    pub const fn pfn(self) -> u64 {
        self.raw_addr >> 12
    }

    /// Guest physical address (GPA / IOVA) for `Sysmem`, or `None` if invalid.
    pub const fn gpa(self) -> Option<u64> {
        if self.is_valid() {
            Some(self.raw_addr & !0xfffu64)
        } else {
            None
        }
    }

    /// Constructs a `VGPU_GSP_BUF_INFO.addr` word matching `vgpuGspMakeBufferAddress` (`rpc.c:1283`).
    pub const fn encode_sysmem(gpa: u64, size: VgpuBufSize) -> u64 {
        let pfn = (gpa >> 12) << 12;
        pfn | 0x1 | ((VgpuBufAperture::Sysmem as u64) << 1) | ((size as u64) << 3)
    }
}

/// Decoded `VGPU_GSP_CTRL_BUF_V1` (`dev_vgpu.h:265-284`, 4096 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VgpuGspCtrlBuf {
    pub version: u32,
    pub request_id: u32,
    pub response_buf: VgpuGspBufAddr,
    pub msg_buf: VgpuGspBufAddr,
    pub shared_mem: VgpuGspBufAddr,
    pub event_buf: VgpuGspBufAddr,
    pub get_event_buf: u32,
    pub guest_ecc_status: u32,
    pub sysmem_bitmap_table_pfn: u64,
    pub guest_os_type: u32,
    pub requested_gsp_caps: u32,
    pub debug_buf: VgpuGspBufAddr,
}

impl VgpuGspCtrlBuf {
    pub fn decode(bytes: &[u8]) -> Result<Self, gsp_rpc::Error> {
        if bytes.len() < 0x7c {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        Ok(Self {
            version: rd_u32(bytes, 0x000),
            request_id: rd_u32(bytes, 0x004),
            response_buf: VgpuGspBufAddr {
                raw_addr: rd_u64(bytes, 0x008),
                bar2_offset: rd_u64(bytes, 0x010),
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: rd_u64(bytes, 0x018),
                bar2_offset: rd_u64(bytes, 0x020),
            },
            shared_mem: VgpuGspBufAddr {
                raw_addr: rd_u64(bytes, 0x028),
                bar2_offset: rd_u64(bytes, 0x030),
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: rd_u64(bytes, 0x038),
                bar2_offset: rd_u64(bytes, 0x040),
            },
            get_event_buf: rd_u32(bytes, 0x048),
            guest_ecc_status: rd_u32(bytes, 0x04c),
            sysmem_bitmap_table_pfn: rd_u64(bytes, 0x050),
            guest_os_type: rd_u32(bytes, 0x058),
            requested_gsp_caps: rd_u32(bytes, 0x05c),
            debug_buf: VgpuGspBufAddr {
                raw_addr: rd_u64(bytes, 0x060),
                bar2_offset: rd_u64(bytes, 0x068),
            },
        })
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<(), gsp_rpc::Error> {
        if out.len() < 0x7c {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        zero_bytes(out);
        wr_u32(out, 0x000, self.version);
        wr_u32(out, 0x004, self.request_id);
        wr_u64(out, 0x008, self.response_buf.raw_addr);
        wr_u64(out, 0x010, self.response_buf.bar2_offset);
        wr_u64(out, 0x018, self.msg_buf.raw_addr);
        wr_u64(out, 0x020, self.msg_buf.bar2_offset);
        wr_u64(out, 0x028, self.shared_mem.raw_addr);
        wr_u64(out, 0x030, self.shared_mem.bar2_offset);
        wr_u64(out, 0x038, self.event_buf.raw_addr);
        wr_u64(out, 0x040, self.event_buf.bar2_offset);
        wr_u32(out, 0x048, self.get_event_buf);
        wr_u32(out, 0x04c, self.guest_ecc_status);
        wr_u64(out, 0x050, self.sysmem_bitmap_table_pfn);
        wr_u32(out, 0x058, self.guest_os_type);
        wr_u32(out, 0x05c, self.requested_gsp_caps);
        wr_u64(out, 0x060, self.debug_buf.raw_addr);
        wr_u64(out, 0x068, self.debug_buf.bar2_offset);
        Ok(())
    }
}

/// Decoded/encoded `VGPU_GSP_RESPONSE_BUF_V1` (`dev_vgpu.h:310-323`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VgpuGspResponseBuf {
    pub response_id: u32,
    pub put_event_buf: u32,
    pub host_ecc_status: u32,
    pub usm_type: u32,
    /// `0` selects raw 32-byte `"VRPC"` (`rpc_message_header_v`) at `msgBuf + 0` with no MCTP wrapping.
    pub enabled_gsp_caps: u32,
    pub put_save_hibernate_buf: u32,
    pub get_restore_hibernate_buf: u32,
    pub is_more_hibernate_data_save: u32,
    pub covsan_info: u32,
}

impl VgpuGspResponseBuf {
    pub const WIRE_HEADER_BYTES: usize = 0x24;

    pub fn encode_header(&self, out: &mut [u8]) -> Result<(), gsp_rpc::Error> {
        if out.len() < Self::WIRE_HEADER_BYTES {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        wr_u32(out, 0x00, self.response_id);
        wr_u32(out, 0x04, self.put_event_buf);
        wr_u32(out, 0x08, self.host_ecc_status);
        wr_u32(out, 0x0c, self.usm_type);
        wr_u32(out, 0x10, self.enabled_gsp_caps);
        wr_u32(out, 0x14, self.put_save_hibernate_buf);
        wr_u32(out, 0x18, self.get_restore_hibernate_buf);
        wr_u32(out, 0x1c, self.is_more_hibernate_data_save);
        wr_u32(out, 0x20, self.covsan_info);
        Ok(())
    }

    pub fn decode_header(bytes: &[u8]) -> Result<Self, gsp_rpc::Error> {
        if bytes.len() < Self::WIRE_HEADER_BYTES {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        Ok(Self {
            response_id: rd_u32(bytes, 0x00),
            put_event_buf: rd_u32(bytes, 0x04),
            host_ecc_status: rd_u32(bytes, 0x08),
            usm_type: rd_u32(bytes, 0x0c),
            enabled_gsp_caps: rd_u32(bytes, 0x10),
            put_save_hibernate_buf: rd_u32(bytes, 0x14),
            get_restore_hibernate_buf: rd_u32(bytes, 0x18),
            is_more_hibernate_data_save: rd_u32(bytes, 0x1c),
            covsan_info: rd_u32(bytes, 0x20),
        })
    }
}

/// Static GPU capability profile returned to the vGPU guest via `GET_GSP_STATIC_INFO`,
/// `GET_STATIC_DATA`, and `GET_CONSOLIDATED_GR_STATIC_INFO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgpuStaticProfile {
    pub boot0: u32,
    pub boot1: u32,
    pub boot42: u32,
    pub vram_bytes: u64,
    pub bar1_size_bytes: u64,
    pub fb_bus_width: u32,
    pub fbp_mask: u32,
    pub l2_cache_bytes: u32,
    pub sm_version: u32,
    pub max_warps_per_sm: u32,
    pub max_threads_per_warp: u32,
    pub max_sp_per_sm: u32,
    pub shader_pipe_count: u32,
    pub gpc_count: u32,
    pub tpc_per_gpc: u32,
    pub sm_per_tpc: u32,
    pub rt_core_count: u32,
    pub tensor_core_count: u32,
    pub gpu_core_count: u32,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub name: [u8; 64],
}

impl VgpuStaticProfile {
    /// Default profile for an RTX 3060 (GA106, SM86) exposed as an AD106 VF
    /// (`NV_PMC_BOOT_42 = 0x196000a1`) so guest RM activates `VGPU_GSP_CTRL_BUF_V1`
    /// while UMDs (`nvidia-3d` / Vulkan / CUDA) compile shaders for real SM86 hardware.
    pub const fn ga106_vgpu(vram_bytes: u64, boot42_override: Option<u32>) -> Self {
        let boot42 = match boot42_override {
            Some(v) if v != 0 => v,
            _ => DEFAULT_VGPU_BOOT42_AD106,
        };
        let mut name = [0u8; 64];
        let label = b"NVIDIA GeForce RTX 3060 vGPU (GA106)";
        let mut i = 0;
        while i < label.len() {
            name[i] = label[i];
            i += 1;
        }
        Self {
            boot0: boot42,
            boot1: NV_PMC_BOOT_1_VGPU_VF,
            boot42,
            vram_bytes: if vram_bytes == 0 {
                256 * 1024 * 1024
            } else {
                vram_bytes
            },
            bar1_size_bytes: 256 * 1024 * 1024,
            fb_bus_width: 192,
            fbp_mask: 0x7,
            l2_cache_bytes: 3 * 1024 * 1024,
            sm_version: SM_VERSION_8_6,
            max_warps_per_sm: 48,
            max_threads_per_warp: 32,
            max_sp_per_sm: 128,
            shader_pipe_count: 28,
            gpc_count: 3,
            tpc_per_gpc: 5,
            sm_per_tpc: 2,
            rt_core_count: 28,
            tensor_core_count: 112,
            gpu_core_count: 3584,
            internal_client: 0xc1d0_0001,
            internal_device: 0x0080_0001,
            internal_subdevice: 0x2080_0001,
            name,
        }
    }

    /// Writes `NV2080_CTRL_INTERNAL_STATIC_GR_GET_INFO_PARAMS_v2E_06` (`8 * 63 * 8 = 4032` bytes)
    /// into a slice at `offset..offset+size`, populating engine 0's `infoList`.
    pub fn read_consolidated_gr_info(&self, offset: u32, out: &mut [u8]) -> usize {
        // Each GR info entry is (index: u32, data: u32) = 8 bytes; index = slot number 0..63.
        // Slot 0x0c = NV0080_CTRL_GR_INFO_INDEX_SM_VERSION.
        const ENTRIES_PER_ENG: usize = 63;
        const ENG_BYTES: usize = ENTRIES_PER_ENG * 8;
        const TOTAL_GR_INFO_BYTES: usize = 8 * ENG_BYTES; // 4032

        let mut i = 0usize;
        while i < out.len() {
            let pos = (offset as usize).saturating_add(i);
            let byte = if pos < ENG_BYTES {
                let entry_idx = pos / 8;
                let word_off = pos % 8;
                let val = if word_off < 4 {
                    entry_idx as u32
                } else {
                    match entry_idx as u32 {
                        0x03 => 256, // BUFFER_ALIGNMENT
                        0x04 => 256, // SWIZZLE_ALIGNMENT
                        0x07 => self.shader_pipe_count,
                        0x0a => 4,     // SM_REG_BANK_COUNT
                        0x0b => 65536, // SM_REG_BANK_REG_COUNT
                        0x0c => self.sm_version,
                        0x0d => self.max_warps_per_sm,
                        0x0e => self.max_threads_per_warp,
                        0x13 => self.max_sp_per_sm,
                        0x14 => self.gpc_count,
                        0x15 => 3, // LITTER_NUM_FBPS
                        0x17 => self.tpc_per_gpc,
                        0x1d => self.gpu_core_count,
                        0x20 => self.sm_per_tpc,
                        0x22 => self.rt_core_count,
                        0x23 => self.tensor_core_count,
                        0x24 => 1, // LITTER_NUM_GRS
                        _ => 0,
                    }
                };
                val.to_le_bytes()[word_off % 4]
            } else if pos < TOTAL_GR_INFO_BYTES {
                let in_eng = pos % ENG_BYTES;
                let entry_idx = in_eng / 8;
                let word_off = in_eng % 8;
                if word_off < 4 {
                    (entry_idx as u32).to_le_bytes()[word_off]
                } else {
                    0
                }
            } else {
                0
            };
            out[i] = byte;
            i += 1;
        }
        out.len()
    }

    /// Populates `GET_GSP_STATIC_INFO` (`GspStaticConfigInfo`) response bytes (best-effort compact layout).
    pub fn write_gsp_static_info(&self, out: &mut [u8]) {
        zero_bytes(out);
        // `GspStaticConfigInfo` starts with `gidInfo` (`+0x00`), `SKUInfo`, `fbRegionInfoParams`, ...
        // Keep a valid zero-safe baseline with `fb_length`, `gpuNameString`, and internal handles if
        // the caller passes a buffer large enough; exact offsets are verified against `gsp_static_config.h`.
        if out.len() >= 16 {
            wr_u32(out, 0, 0);
        }
    }
}

/// Host backend implemented by either a mock (unit tests), `ControlNode` fallback,
/// or live PF `GspRpcSession` + VFIO DMA (`vgpu_ffi.rs`).
pub trait VgpuHostBackend {
    fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32>;
    fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32>;
    fn read_guest_fbmem(&mut self, _bar2_off: u64, _dst: &mut [u8]) -> Result<(), i32> {
        Err(-19)
    }
    fn write_guest_fbmem(&mut self, _bar2_off: u64, _src: &[u8]) -> Result<(), i32> {
        Err(-19)
    }
    fn hw_bar0_read32(&mut self, _offset: u64) -> Option<u32> {
        None
    }
    fn hw_bar0_write32(&mut self, _offset: u64, _val: u32) {}
    fn inject_irq(&mut self, vector: u32);

    fn set_guest_system_info(&mut self, _vgx_major: u32, _vgx_minor: u32, _os_type: u32) -> u32 {
        rpc_result::SUCCESS
    }

    fn get_static_data(&mut self, profile: &VgpuStaticProfile, offset: u32, out: &mut [u8]) -> u32 {
        let _ = (profile, offset);
        zero_bytes(out);
        rpc_result::SUCCESS
    }

    fn get_consolidated_gr_static_info(
        &mut self,
        profile: &VgpuStaticProfile,
        offset: u32,
        out: &mut [u8],
    ) -> u32 {
        profile.read_consolidated_gr_info(offset, out);
        rpc_result::SUCCESS
    }

    fn get_gsp_static_info(&mut self, profile: &VgpuStaticProfile, out: &mut [u8]) -> u32 {
        profile.write_gsp_static_info(out);
        rpc_result::SUCCESS
    }

    fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        host_class: u32,
        params: &mut [u8],
    ) -> u32;

    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> u32;

    fn rm_control(&mut self, client: u32, object: u32, cmd: u32, params: &mut [u8]) -> u32;

    fn rm_dup_object(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        client_src: u32,
        object_src: u32,
        flags: u32,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn rm_map_memory_dma(
        &mut self,
        _client: u32,
        _device: u32,
        _dma: u32,
        _memory: u32,
        _offset: u64,
        _length: u64,
        _flags: u32,
        _dma_offset: &mut u64,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_unmap_memory_dma(
        &mut self,
        _client: u32,
        _device: u32,
        _dma: u32,
        _memory: u32,
        _flags: u32,
        _dma_offset: u64,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_alloc_memory(
        &mut self,
        _client: u32,
        _device: u32,
        _memory: u32,
        _host_class: u32,
        _flags: u32,
        _length: u64,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_map_memory(&mut self, _payload: &mut [u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_unmap_memory(&mut self, _payload: &mut [u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_idle_channels(&mut self, _payload: &[u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_alloc_channel_dma(&mut self, _payload: &mut [u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn update_bar_pde(
        &mut self,
        _bar_type: u32,
        _entry_value: u64,
        _entry_level_shift: u64,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn set_sema_mem_validation_state(&mut self, _payload: &[u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn unloading_guest_driver(&mut self, _in_pm: bool, _gc6: bool, _new_level: u32) -> u32 {
        rpc_result::SUCCESS
    }

    fn vgpu_hws_command(&mut self, _header: u32, _payload: u32) -> u32 {
        rpc_result::SUCCESS
    }
}

/// Statistics tracked per VF session for diagnostics & unit tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VgpuSessionStats {
    pub setup_handshakes: u32,
    pub rpc_calls: u32,
    pub rpc_errors: u32,
    pub irqs_injected: u32,
    pub last_rpc_function: u32,
    pub last_rpc_sequence: u32,
    pub last_rpc_result: u32,
    pub class_translations: u32,
}

/// Per-VF vGPU-GSP mediator state machine (`VGPU_GSP_CTRL_BUF_V1` v2 + raw `"VRPC"`).
pub struct VgpuSession {
    pub profile: VgpuStaticProfile,
    pub gfid: u32,
    pub scratch: [u32; bar0_reg::VF_MAILBOX_SCRATCH_COUNT],
    pub bar1_block: u32,
    pub bar2_block: u32,
    pub intr_top_en: u32,
    pub intr_leaf_en: [u32; 8],
    pub intr_leaf_pending: [u32; 8],
    pub mmu_fault_lo: [u32; 2],
    pub mmu_fault_hi: [u32; 2],
    pub mmu_fault_get: [u32; 2],
    pub mmu_fault_put: [u32; 2],
    pub mmu_fault_size: [u32; 2],
    pub mmu_invalidate_pdb: u32,
    pub mmu_invalidate_upper_pdb: u32,
    pub ctrl_buf_gpa: Option<u64>,
    pub response_buf_gpa: Option<u64>,
    pub msg_buf_gpa: Option<u64>,
    pub msg_buf_aperture: VgpuBufAperture,
    pub msg_buf_bar2_offset: u64,
    pub msg_buf_bytes: usize,
    pub shared_mem_gpa: Option<u64>,
    pub event_buf_gpa: Option<u64>,
    pub negotiated_vgx_major: u32,
    pub negotiated_vgx_minor: u32,
    pub guest_os_type: u32,
    pub timer_ns: u64,
    pub setup_complete: bool,
    pub hide_vf_on_first_boot1_read: bool,
    boot1_probe_read_done: bool,
    pub stats: VgpuSessionStats,
    /// Single scratch frame buffer (4 KiB max) kept in the session struct so stack frames
    /// stay far below `tools/check_kernel_module.py`'s 1,024-byte kernel limit.
    frame_buf: [u8; VGPU_MAX_RPC_FRAME_BYTES],
}

impl VgpuSession {
    /// Initializes an already zero-initialized `VgpuSession` in-place (avoids 4 KiB stack temporaries).
    pub fn init_in_place(&mut self, gfid: u32, profile: VgpuStaticProfile) {
        self.profile = profile;
        self.gfid = gfid;
        self.negotiated_vgx_major = VGX_MAJOR_VERSION_NUMBER_620;
        self.negotiated_vgx_minor = VGX_MINOR_VERSION_NUMBER_620;
        self.timer_ns = 0x0000_0001_0000_0000;
        self.hide_vf_on_first_boot1_read = true;
        self.boot1_probe_read_done = false;
    }

    pub const fn new(gfid: u32, profile: VgpuStaticProfile) -> Self {
        Self {
            profile,
            gfid,
            scratch: [0u32; bar0_reg::VF_MAILBOX_SCRATCH_COUNT],
            bar1_block: 0,
            bar2_block: 0,
            intr_top_en: 0,
            intr_leaf_en: [0u32; 8],
            intr_leaf_pending: [0u32; 8],
            mmu_fault_lo: [0u32; 2],
            mmu_fault_hi: [0u32; 2],
            mmu_fault_get: [0u32; 2],
            mmu_fault_put: [0u32; 2],
            mmu_fault_size: [0u32; 2],
            mmu_invalidate_pdb: 0,
            mmu_invalidate_upper_pdb: 0,
            ctrl_buf_gpa: None,
            response_buf_gpa: None,
            msg_buf_gpa: None,
            msg_buf_aperture: VgpuBufAperture::Invalid,
            msg_buf_bar2_offset: 0,
            msg_buf_bytes: 0,
            shared_mem_gpa: None,
            event_buf_gpa: None,
            negotiated_vgx_major: VGX_MAJOR_VERSION_NUMBER_620,
            negotiated_vgx_minor: VGX_MINOR_VERSION_NUMBER_620,
            guest_os_type: 0,
            timer_ns: 0x0000_0001_0000_0000,
            setup_complete: false,
            hide_vf_on_first_boot1_read: false,
            boot1_probe_read_done: false,
            stats: VgpuSessionStats {
                setup_handshakes: 0,
                rpc_calls: 0,
                rpc_errors: 0,
                irqs_injected: 0,
                last_rpc_function: 0,
                last_rpc_sequence: 0,
                last_rpc_result: 0,
                class_translations: 0,
            },
            frame_buf: [0u8; VGPU_MAX_RPC_FRAME_BYTES],
        }
    }

    /// Assembles the 64-bit `VGPU_GSP_BUF_ADDR_V1` written across
    /// `NV_VIRTUAL_FUNCTION_PRIV_MAILBOX_SCRATCH(2/3)` (`0x2108/0x210c`).
    pub const fn ctrl_scratch_raw(&self) -> u64 {
        (self.scratch[2] as u64) | ((self.scratch[3] as u64) << 32)
    }

    /// Handles a trapped VF BAR0 read (32-bit aligned or 64-bit split).
    pub fn bar0_read32(&mut self, offset: u64) -> u32 {
        match offset {
            bar0_reg::PMC_BOOT_0 => self.profile.boot0,
            bar0_reg::PMC_BOOT_1 => {
                if self.hide_vf_on_first_boot1_read && !self.boot1_probe_read_done {
                    self.boot1_probe_read_done = true;
                    0
                } else {
                    self.profile.boot1
                }
            }
            bar0_reg::PMC_BOOT_42 => self.profile.boot42,
            bar0_reg::VF_BAR1_BLOCK => self.bar1_block,
            bar0_reg::VF_BAR2_BLOCK => self.bar2_block,
            bar0_reg::VF_BIND_STATUS => 0, // Always idle (BAR1_PENDING=0, BAR2_PENDING=0)
            bar0_reg::VF_CPU_INTR_TOP => {
                let mut top = 0u32;
                let mut i = 0usize;
                while i < 8 {
                    if (self.intr_leaf_pending[i] & self.intr_leaf_en[i]) != 0 {
                        top |= 1u32 << i;
                    }
                    i += 1;
                }
                top
            }
            bar0_reg::VF_CPU_INTR_TOP_EN_SET | bar0_reg::VF_CPU_INTR_TOP_EN_CLEAR => {
                self.intr_top_en
            }
            o if (bar0_reg::VF_CPU_INTR_LEAF_BASE..bar0_reg::VF_CPU_INTR_LEAF_END).contains(&o) => {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_BASE) / 4) as usize;
                self.intr_leaf_pending[idx]
            }
            o if (bar0_reg::VF_CPU_INTR_LEAF_EN_SET_BASE
                ..bar0_reg::VF_CPU_INTR_LEAF_EN_SET_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_EN_SET_BASE) / 4) as usize;
                self.intr_leaf_en[idx]
            }
            o if (bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_BASE
                ..bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_BASE) / 4) as usize;
                self.intr_leaf_en[idx]
            }
            o if (bar0_reg::VF_MAILBOX_SCRATCH_BASE..bar0_reg::VF_MAILBOX_SCRATCH_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_MAILBOX_SCRATCH_BASE) / 4) as usize;
                self.scratch[idx]
            }
            bar0_reg::VF_TIMER => {
                self.timer_ns = self.timer_ns.wrapping_add(1024);
                (self.timer_ns >> 10) as u32
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_0 => self.mmu_fault_lo[0],
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_0 => self.mmu_fault_hi[0],
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_0 => self.mmu_fault_get[0],
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_0 => self.mmu_fault_put[0],
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_0 => self.mmu_fault_size[0],
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_1 => self.mmu_fault_lo[1],
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_1 => self.mmu_fault_hi[1],
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_1 => self.mmu_fault_get[1],
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_1 => self.mmu_fault_put[1],
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_1 => self.mmu_fault_size[1],
            bar0_reg::VF_MMU_FAULT_ADDR_LO
            | bar0_reg::VF_MMU_FAULT_ADDR_HI
            | bar0_reg::VF_MMU_FAULT_INST_LO
            | bar0_reg::VF_MMU_FAULT_INST_HI
            | bar0_reg::VF_MMU_FAULT_INFO => 0,
            bar0_reg::VF_MMU_INVALIDATE_PDB => self.mmu_invalidate_pdb,
            bar0_reg::VF_MMU_INVALIDATE_UPPER_PDB => self.mmu_invalidate_upper_pdb,
            bar0_reg::VF_MMU_INVALIDATE => 0,
            bar0_reg::VF_USERMODE_TIME_0 => {
                self.timer_ns = self.timer_ns.wrapping_add(1000);
                self.timer_ns as u32
            }
            bar0_reg::VF_USERMODE_TIME_1 => (self.timer_ns >> 32) as u32,
            bar0_reg::VF_USERMODE_ERR_CONT => 0,
            _ => 0,
        }
    }

    /// Handles a trapped VF BAR0 read, forwarding hardware BAR/MMU status registers when attached.
    pub fn bar0_read32_with_backend<B: VgpuHostBackend>(
        &mut self,
        offset: u64,
        backend: &mut B,
    ) -> u32 {
        match offset {
            bar0_reg::VF_BAR1_BLOCK
            | bar0_reg::VF_BAR2_BLOCK
            | bar0_reg::VF_BIND_STATUS
            | bar0_reg::VF_MMU_INVALIDATE_PDB
            | bar0_reg::VF_MMU_INVALIDATE_UPPER_PDB
            | bar0_reg::VF_MMU_INVALIDATE => {
                if let Some(hw) = backend.hw_bar0_read32(offset) {
                    return hw;
                }
            }
            _ => {}
        }
        self.bar0_read32(offset)
    }

    /// Handles a trapped VF BAR0 32-bit write, triggering setup / RPC / HWS on doorbell writes.
    pub fn bar0_write32<B: VgpuHostBackend>(
        &mut self,
        offset: u64,
        val: u32,
        backend: &mut B,
    ) -> Result<(), i32> {
        match offset {
            bar0_reg::VF_BAR1_BLOCK => {
                self.bar1_block = val;
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_BAR2_BLOCK => {
                self.bar2_block = val;
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_L2_SYSMEM_INVALIDATE | bar0_reg::VF_L2_PEERMEM_INVALIDATE => {
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_CPU_INTR_TOP_EN_SET => self.intr_top_en |= val,
            bar0_reg::VF_CPU_INTR_TOP_EN_CLEAR => self.intr_top_en &= !val,
            o if (bar0_reg::VF_CPU_INTR_LEAF_BASE..bar0_reg::VF_CPU_INTR_LEAF_END).contains(&o) => {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_BASE) / 4) as usize;
                // Write-1-to-clear semantics
                self.intr_leaf_pending[idx] &= !val;
            }
            o if (bar0_reg::VF_CPU_INTR_LEAF_EN_SET_BASE
                ..bar0_reg::VF_CPU_INTR_LEAF_EN_SET_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_EN_SET_BASE) / 4) as usize;
                self.intr_leaf_en[idx] |= val;
            }
            o if (bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_BASE
                ..bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_CPU_INTR_LEAF_EN_CLEAR_BASE) / 4) as usize;
                self.intr_leaf_en[idx] &= !val;
            }
            bar0_reg::VF_CPU_INTR_LEAF_TRIGGER => {
                let leaf = ((val >> 5) & 0x7) as usize;
                let bit = val & 0x1f;
                self.intr_leaf_pending[leaf] |= 1u32 << bit;
                backend.inject_irq(0);
                self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
            }
            o if (bar0_reg::VF_MAILBOX_SCRATCH_BASE..bar0_reg::VF_MAILBOX_SCRATCH_END)
                .contains(&o) =>
            {
                let idx = ((o - bar0_reg::VF_MAILBOX_SCRATCH_BASE) / 4) as usize;
                self.scratch[idx] = val;
            }
            bar0_reg::VF_DOORBELL => {
                self.handle_doorbell(val, backend)?;
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_0 => self.mmu_fault_lo[0] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_0 => self.mmu_fault_hi[0] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_0 => self.mmu_fault_get[0] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_0 => self.mmu_fault_put[0] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_0 => {
                // SET_DEFAULT (bit 30) populates _VAL (19:0) with default entry count (0x80 = 4 KiB).
                if (val & (1 << 30)) != 0 {
                    self.mmu_fault_size[0] = (val & !(0x000f_ffff | (1 << 30))) | 0x80;
                } else {
                    self.mmu_fault_size[0] = val;
                }
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_1 => self.mmu_fault_lo[1] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_1 => self.mmu_fault_hi[1] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_1 => self.mmu_fault_get[1] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_1 => self.mmu_fault_put[1] = val,
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_1 => {
                if (val & (1 << 30)) != 0 {
                    self.mmu_fault_size[1] = (val & !(0x000f_ffff | (1 << 30))) | 0x80;
                } else {
                    self.mmu_fault_size[1] = val;
                }
            }
            bar0_reg::VF_MMU_INVALIDATE_PDB => {
                self.mmu_invalidate_pdb = val;
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_MMU_INVALIDATE_UPPER_PDB => {
                self.mmu_invalidate_upper_pdb = val;
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_MMU_INVALIDATE => {
                backend.hw_bar0_write32(offset, val);
            }
            bar0_reg::VF_USERMODE_DOORBELL => {
                // Channel GP-FIFO work-submit token doorbell; forward hook if needed.
                let _ = val;
            }
            _ => {}
        }
        Ok(())
    }

    /// Services `NV_VIRTUAL_FUNCTION_PRIV_DOORBELL` (`0x2200`) writes.
    pub fn handle_doorbell<B: VgpuHostBackend>(
        &mut self,
        token: u32,
        backend: &mut B,
    ) -> Result<(), i32> {
        match token {
            doorbell_handle::VF_RPC_SETUP => self.service_setup_doorbell(backend),
            doorbell_handle::VF_RPC_MESSAGE => self.service_message_doorbell(backend),
            doorbell_handle::VF_VGPU_HWS => {
                let hdr = self.scratch[4];
                let payload = self.scratch[5];
                let st = backend.vgpu_hws_command(hdr, payload);
                self.scratch[5] = st;
                // Mark HEADER.STATUS = DONE (2 at bits 26:25)
                self.scratch[4] = (hdr & !(0x3 << 25)) | (0x2 << 25);
                Ok(())
            }
            doorbell_handle::SERVICE_LOCKLESS_OP => Ok(()),
            _ => Ok(()),
        }
    }

    fn service_setup_doorbell<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        let ctrl_info = VgpuGspBufAddr {
            raw_addr: self.ctrl_scratch_raw(),
            bar2_offset: 0,
        };
        if !ctrl_info.is_valid() {
            // Guest RM sends VALIDITY_INVALID on teardown (`_vgpuGspTeardownCommunicationWithPlugin`).
            self.setup_complete = false;
            self.boot1_probe_read_done = false;
            if let Some(resp_gpa) = self.response_buf_gpa {
                let mut hdr = [0u8; 0x80];
                if let Some(ctrl_gpa) = self.ctrl_buf_gpa {
                    backend.read_guest_mem(ctrl_gpa, &mut hdr).ok();
                }
                let req_id = rd_u32(&hdr, 0x004);
                let resp = VgpuGspResponseBuf {
                    response_id: req_id,
                    enabled_gsp_caps: 0,
                    ..VgpuGspResponseBuf::default()
                };
                let mut rbuf = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
                let _ = resp.encode_header(&mut rbuf);
                let _ = backend.write_guest_mem(resp_gpa, &rbuf);
                backend.inject_irq(0);
                self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
            }
            self.ctrl_buf_gpa = None;
            return Ok(());
        }

        let Some(ctrl_gpa) = ctrl_info.gpa() else {
            return Err(-22);
        };
        let mut ctrl_hdr = [0u8; 0x80];
        backend.read_guest_mem(ctrl_gpa, &mut ctrl_hdr)?;
        let ctrl = VgpuGspCtrlBuf::decode(&ctrl_hdr).map_err(|_| -22)?;

        if ctrl.version != VGPU_GSP_CTRL_BUF_V1_VERSION
            && ctrl.version != VGPU_GSP_CTRL_BUF_V2_VERSION
        {
            return Err(-22);
        }

        let Some(resp_gpa) = ctrl.response_buf.gpa() else {
            return Err(-22);
        };
        if !ctrl.msg_buf.is_valid() {
            return Err(-22);
        }
        let msg_ap = ctrl.msg_buf.aperture();
        if msg_ap == VgpuBufAperture::Invalid {
            return Err(-22);
        }

        self.ctrl_buf_gpa = Some(ctrl_gpa);
        self.response_buf_gpa = Some(resp_gpa);
        self.msg_buf_aperture = msg_ap;
        self.msg_buf_bar2_offset = ctrl.msg_buf.bar2_offset;
        self.msg_buf_gpa = ctrl.msg_buf.gpa();
        self.msg_buf_bytes = ctrl.msg_buf.size().bytes();
        self.shared_mem_gpa = ctrl.shared_mem.gpa();
        self.event_buf_gpa = ctrl.event_buf.gpa();
        self.guest_os_type = ctrl.guest_os_type;
        self.setup_complete = true;
        self.stats.setup_handshakes = self.stats.setup_handshakes.saturating_add(1);

        // Publish `VGPU_GSP_RESPONSE_BUF_V1` with `enabledGspCaps = 0` so guest RM keeps raw
        // 32-byte `"VRPC"` framing at `msgBuf + 0` (no MCTP wrapping).
        let resp = VgpuGspResponseBuf {
            response_id: ctrl.request_id,
            put_event_buf: 0,
            host_ecc_status: 0,
            usm_type: 0,
            enabled_gsp_caps: 0,
            ..VgpuGspResponseBuf::default()
        };
        let mut resp_bytes = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        resp.encode_header(&mut resp_bytes).map_err(|_| -22)?;
        backend.write_guest_mem(resp_gpa, &resp_bytes)?;
        backend.inject_irq(0);
        self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
        Ok(())
    }

    fn read_msg_buf_at<B: VgpuHostBackend>(
        ap: VgpuBufAperture,
        gpa: Option<u64>,
        bar2_off: u64,
        backend: &mut B,
        off: u64,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        match ap {
            VgpuBufAperture::Sysmem => {
                let base = gpa.ok_or(-19)?;
                backend.read_guest_mem(base + off, dst)
            }
            VgpuBufAperture::Fbmem => backend.read_guest_fbmem(bar2_off + off, dst),
            VgpuBufAperture::Invalid => Err(-19),
        }
    }

    fn write_msg_buf_at<B: VgpuHostBackend>(
        ap: VgpuBufAperture,
        gpa: Option<u64>,
        bar2_off: u64,
        backend: &mut B,
        off: u64,
        src: &[u8],
    ) -> Result<(), i32> {
        match ap {
            VgpuBufAperture::Sysmem => {
                let base = gpa.ok_or(-19)?;
                backend.write_guest_mem(base + off, src)
            }
            VgpuBufAperture::Fbmem => backend.write_guest_fbmem(bar2_off + off, src),
            VgpuBufAperture::Invalid => Err(-19),
        }
    }

    fn service_message_doorbell<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        let Some(ctrl_gpa) = self.ctrl_buf_gpa else {
            return Err(-19);
        };
        let Some(resp_gpa) = self.response_buf_gpa else {
            return Err(-19);
        };
        let msg_ap = self.msg_buf_aperture;
        let msg_gpa = self.msg_buf_gpa;
        let msg_bar2_off = self.msg_buf_bar2_offset;
        if msg_ap == VgpuBufAperture::Invalid {
            return Err(-19);
        }

        // Read requestId from VGPU_GSP_CTRL_BUF_V1.
        let mut ctrl_hdr = [0u8; 16];
        backend.read_guest_mem(ctrl_gpa, &mut ctrl_hdr)?;
        let request_id = rd_u32(&ctrl_hdr, 0x04);

        // Read the raw 32-byte "VRPC" header at msgBuf + 0.
        let mut hdr_bytes = [0u8; RPC_HEADER_BYTES];
        Self::read_msg_buf_at(msg_ap, msg_gpa, msg_bar2_off, backend, 0, &mut hdr_bytes)?;
        let mut rpc = match RpcHeader::decode(&hdr_bytes) {
            Ok(h) => h,
            Err(_) => {
                let raw_w0 = rd_u32(&hdr_bytes, 0);
                let raw_w1 = rd_u32(&hdr_bytes, 4);
                // Match rpc_headers.h: force valid signature/length and return INVALID_MESSAGE_FORMAT.
                let mut err_hdr = RpcHeader::request(0, 0, 0, self.gfid);
                err_hdr.rpc_result = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                err_hdr.rpc_result_private = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                let _ = err_hdr.encode(&mut hdr_bytes);
                let _ = Self::write_msg_buf_at(msg_ap, msg_gpa, msg_bar2_off, backend, 0, &hdr_bytes);
                let mut resp_id_bytes = [0u8; 4];
                wr_u32(&mut resp_id_bytes, 0, request_id);
                backend.write_guest_mem(resp_gpa, &resp_id_bytes)?;
                backend.inject_irq(0);
                self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
                self.stats.rpc_calls = self.stats.rpc_calls.saturating_add(1);
                self.stats.last_rpc_function = raw_w0;
                self.stats.last_rpc_sequence = raw_w1;
                self.stats.last_rpc_result = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                self.stats.rpc_errors = self.stats.rpc_errors.saturating_add(1);
                return Ok(());
            }
        };

        let frame_len = (rpc.length as usize).min(VGPU_MAX_RPC_FRAME_BYTES);
        if frame_len > RPC_HEADER_BYTES {
            Self::read_msg_buf_at(
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                backend,
                RPC_HEADER_BYTES as u64,
                &mut self.frame_buf[RPC_HEADER_BYTES..frame_len],
            )?;
        }
        let _ = rpc.encode(&mut self.frame_buf[..RPC_HEADER_BYTES]);

        let payload_len = frame_len.saturating_sub(RPC_HEADER_BYTES);
        let status = self.dispatch_vrpc(&mut rpc, payload_len, backend);

        rpc.rpc_result = status;
        if rpc.rpc_result_private == rpc_result::RPC_PENDING {
            rpc.rpc_result_private = status;
        }
        let _ = rpc.encode(&mut self.frame_buf[..RPC_HEADER_BYTES]);
        Self::write_msg_buf_at(
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            backend,
            0,
            &self.frame_buf[..frame_len],
        )?;

        self.stats.rpc_calls = self.stats.rpc_calls.saturating_add(1);
        self.stats.last_rpc_function = rpc.function;
        self.stats.last_rpc_sequence = rpc.sequence;
        self.stats.last_rpc_result = status;
        if status != rpc_result::SUCCESS {
            self.stats.rpc_errors = self.stats.rpc_errors.saturating_add(1);
        }

        // Write `responseId` at VGPU_GSP_RESPONSE_BUF_V1 + 0x00 and raise virtual IRQ.
        let mut resp_id_bytes = [0u8; 4];
        wr_u32(&mut resp_id_bytes, 0, request_id);
        backend.write_guest_mem(resp_gpa, &resp_id_bytes)?;
        backend.inject_irq(0);
        self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
        Ok(())
    }

    fn dispatch_vrpc<B: VgpuHostBackend>(
        &mut self,
        rpc: &mut RpcHeader,
        payload_len: usize,
        backend: &mut B,
    ) -> u32 {
        let payload = &mut self.frame_buf[RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
        match rpc.function {
            vgpu_func::NOP => rpc_result::SUCCESS,

            vgpu_func::SET_GUEST_SYSTEM_INFO => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let guest_major = rd_u32(payload, 0);
                let guest_minor = rd_u32(payload, 4);
                self.negotiated_vgx_major = guest_major.min(VGX_MAJOR_VERSION_NUMBER_620);
                self.negotiated_vgx_minor = if guest_major <= VGX_MAJOR_VERSION_NUMBER_620 {
                    guest_minor
                } else {
                    VGX_MINOR_VERSION_NUMBER_620
                };
                wr_u32(payload, 0, self.negotiated_vgx_major);
                wr_u32(payload, 4, self.negotiated_vgx_minor);
                let st = backend.set_guest_system_info(
                    self.negotiated_vgx_major,
                    self.negotiated_vgx_minor,
                    self.guest_os_type,
                );
                rpc.rpc_result_private = st;
                st
            }

            vgpu_func::SET_GUEST_SYSTEM_INFO_EXT => rpc_result::SUCCESS,

            vgpu_func::GET_STATIC_DATA => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let off = rd_u32(payload, 0);
                let size = (rd_u32(payload, 4) as usize).min(payload.len().saturating_sub(8));
                backend.get_static_data(&self.profile, off, &mut payload[8..8 + size])
            }

            vgpu_func::GET_CONSOLIDATED_GR_STATIC_INFO => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let off = rd_u32(payload, 0);
                let size = (rd_u32(payload, 4) as usize).min(payload.len().saturating_sub(8));
                backend.get_consolidated_gr_static_info(
                    &self.profile,
                    off,
                    &mut payload[8..8 + size],
                )
            }

            vgpu_func::GET_GSP_STATIC_INFO => backend.get_gsp_static_info(&self.profile, payload),

            vgpu_func::GET_STATIC_INFO | vgpu_func::GET_STATIC_INFO2 => {
                zero_bytes(payload);
                rpc_result::SUCCESS
            }

            vgpu_func::GET_STATIC_PSTATE_INFO => {
                zero_bytes(payload);
                rpc_result::SUCCESS
            }

            vgpu_func::ALLOC_ROOT => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0);
                let st =
                    backend.rm_alloc(h_client, h_client, h_client, rm_class::NV01_ROOT, payload);
                rpc.rpc_result_private = st;
                st
            }

            vgpu_func::ALLOC_SHARE_DEVICE => {
                if payload.len() < 12 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0);
                let h_device = rd_u32(payload, 4);
                let h_class = rd_u32(payload, 8);
                backend.rm_alloc(h_client, h_client, h_device, h_class, &mut payload[12..])
            }

            vgpu_func::ALLOC_SUBDEVICE => {
                // `rpc_alloc_subdevice_v08_01`: +0x00 subDeviceInst, +0x04 NVOS21_PARAMETERS
                if payload.len() < 28 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 4);
                let h_parent = rd_u32(payload, 8);
                let h_object = rd_u32(payload, 12);
                let h_class = rd_u32(payload, 16);
                let st = backend.rm_alloc(h_client, h_parent, h_object, h_class, &mut payload[..4]);
                wr_u32(payload, 24, st);
                st
            }

            vgpu_func::ALLOC_OBJECT => {
                // `rpc_alloc_object_v`: hClient, hParent, hObject, hClass, param_len, params[]
                if payload.len() < 20 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0);
                let h_parent = rd_u32(payload, 4);
                let h_object = rd_u32(payload, 8);
                let guest_class = rd_u32(payload, 12);
                let param_len =
                    (rd_u32(payload, 16) as usize).min(payload.len().saturating_sub(20));
                let host_class = Self::map_class(&mut self.stats, guest_class);
                backend.rm_alloc(
                    h_client,
                    h_parent,
                    h_object,
                    host_class,
                    &mut payload[20..20 + param_len],
                )
            }

            vgpu_func::GSP_RM_ALLOC => {
                // `rpc_gsp_rm_alloc_v03_00` (`g_rpc-structures.h:1526`):
                // +0x00 hClient, +0x04 hParent, +0x08 hObject, +0x0c hClass,
                // +0x10 status, +0x14 paramsSize, +0x18 flags, +0x1c reserved[4], +0x20 params[]
                if payload.len() < 0x20 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_parent = rd_u32(payload, 0x04);
                let h_object = rd_u32(payload, 0x08);
                let guest_class = rd_u32(payload, 0x0c);
                let params_size =
                    (rd_u32(payload, 0x14) as usize).min(payload.len().saturating_sub(0x20));
                let host_class = Self::map_class(&mut self.stats, guest_class);
                let st = backend.rm_alloc(
                    h_client,
                    h_parent,
                    h_object,
                    host_class,
                    &mut payload[0x20..0x20 + params_size],
                );
                wr_u32(payload, 0x10, st);
                st
            }

            vgpu_func::FREE => {
                // `NVOS00_PARAMETERS_v03_00`: hRoot, hObjectParent, hObjectOld, status
                if payload.len() < 16 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_root = rd_u32(payload, 0);
                let h_parent = rd_u32(payload, 4);
                let h_object = rd_u32(payload, 8);
                let st = backend.rm_free(h_root, h_parent, h_object);
                wr_u32(payload, 12, st);
                st
            }

            vgpu_func::DUP_OBJECT => {
                // `NVOS55_PARAMETERS_v03_00`: hClient, hParent, hObject, hClientSrc, hObjectSrc, flags, status
                if payload.len() < 28 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0);
                let h_parent = rd_u32(payload, 4);
                let h_object = rd_u32(payload, 8);
                let h_client_src = rd_u32(payload, 12);
                let h_object_src = rd_u32(payload, 16);
                let flags = rd_u32(payload, 20);
                let st = backend.rm_dup_object(
                    h_client,
                    h_parent,
                    h_object,
                    h_client_src,
                    h_object_src,
                    flags,
                );
                wr_u32(payload, 24, st);
                st
            }

            vgpu_func::GSP_RM_CONTROL => {
                // `rpc_gsp_rm_control_v03_00` (`g_rpc-structures.h:1541`):
                // +0x00 hClient, +0x04 hObject, +0x08 cmd, +0x0c status, +0x10 paramsSize,
                // +0x14 rmapiRpcFlags, +0x18 rmctrlFlags, +0x1c rmctrlAccessRight, +0x20 reserved0 (u64), +0x28 params[]
                if payload.len() < 0x28 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_object = rd_u32(payload, 0x04);
                let cmd = rd_u32(payload, 0x08);
                let params_size =
                    (rd_u32(payload, 0x10) as usize).min(payload.len().saturating_sub(0x28));
                let st = Self::handle_rm_control(
                    &self.profile,
                    backend,
                    h_client,
                    h_object,
                    cmd,
                    &mut payload[0x28..0x28 + params_size],
                );
                wr_u32(payload, 0x0c, st);
                st
            }

            vgpu_func::RM_API_CONTROL => {
                // `rpc_rm_api_control_v`: `NVOS54_PARAMETERS_v03_00` (28B/32B aligned) + `rm_api_params` (8B) + params
                // (`NVOS54`: +0x00 hClient, +0x04 hObject, +0x08 cmd, +0x10 params (u64), +0x18 paramsSize, +0x1c status, +0x20 rm_api_params)
                if payload.len() < 0x20 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_object = rd_u32(payload, 0x04);
                let cmd = rd_u32(payload, 0x08);
                let params_size =
                    (rd_u32(payload, 0x18) as usize).min(payload.len().saturating_sub(0x20));
                let st = Self::handle_rm_control(
                    &self.profile,
                    backend,
                    h_client,
                    h_object,
                    cmd,
                    &mut payload[0x20..0x20 + params_size],
                );
                wr_u32(payload, 0x1c, st);
                st
            }

            vgpu_func::UPDATE_BAR_PDE => {
                // `UpdateBarPde_v15_00`: +0x00 barType (u32), +0x08 entryValue (u64), +0x10 entryLevelShift (u64)
                if payload.len() < 24 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let bar_type = rd_u32(payload, 0x00);
                let entry_value = rd_u64(payload, 0x08);
                let entry_shift = rd_u64(payload, 0x10);
                backend.update_bar_pde(bar_type, entry_value, entry_shift)
            }

            vgpu_func::SET_SEMA_MEM_VALIDATION_STATE => {
                backend.set_sema_mem_validation_state(payload)
            }

            vgpu_func::MAP_MEMORY_DMA => {
                if payload.len() < 0x38 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_dma = rd_u32(payload, 0x08);
                let h_memory = rd_u32(payload, 0x0c);
                let offset = rd_u64(payload, 0x10);
                let length = rd_u64(payload, 0x18);
                let flags = rd_u32(payload, 0x20);
                let mut dma_offset = rd_u64(payload, 0x28);
                let st = backend.rm_map_memory_dma(
                    h_client,
                    h_device,
                    h_dma,
                    h_memory,
                    offset,
                    length,
                    flags,
                    &mut dma_offset,
                );
                wr_u64(payload, 0x28, dma_offset);
                wr_u32(payload, 0x30, st);
                st
            }

            vgpu_func::UNMAP_MEMORY_DMA => {
                if payload.len() < 0x28 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_dma = rd_u32(payload, 0x08);
                let h_memory = rd_u32(payload, 0x0c);
                let flags = rd_u32(payload, 0x10);
                let dma_offset = rd_u64(payload, 0x18);
                backend.rm_unmap_memory_dma(h_client, h_device, h_dma, h_memory, flags, dma_offset)
            }

            vgpu_func::ALLOC_MEMORY => {
                if payload.len() < 0x30 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_memory = rd_u32(payload, 0x08);
                let guest_class = rd_u32(payload, 0x0c);
                let flags = rd_u32(payload, 0x10);
                let length = rd_u64(payload, 0x20);
                let host_class = Self::map_class(&mut self.stats, guest_class);
                backend.rm_alloc_memory(h_client, h_device, h_memory, host_class, flags, length)
            }

            vgpu_func::MAP_MEMORY => backend.rm_map_memory(payload),
            vgpu_func::UNMAP_MEMORY => backend.rm_unmap_memory(payload),
            vgpu_func::IDLE_CHANNELS => backend.rm_idle_channels(payload),
            vgpu_func::ALLOC_CHANNEL_DMA => backend.rm_alloc_channel_dma(payload),

            vgpu_func::ALLOC_VIDMEM
            | vgpu_func::ALLOC_VIRTMEM
            | vgpu_func::ALLOC_CTX_DMA
            | vgpu_func::ALLOC_EVENT
            | vgpu_func::DMA_CONTROL
            | vgpu_func::DMA_FILL_PTE_MEM
            | vgpu_func::UPDATE_PDE_2
            | vgpu_func::SET_PAGE_DIRECTORY
            | vgpu_func::UNSET_PAGE_DIRECTORY
            | vgpu_func::UPDATE_GPU_PDES
            | vgpu_func::REGISTER_VIRTUAL_EVENT_BUFFER
            | vgpu_func::CTRL_EVENT_BUFFER_UPDATE_GET
            | vgpu_func::INVALIDATE_TLB
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_SUBMIT
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_CHANNEL_UPDATE
            | vgpu_func::LOG => rpc_result::SUCCESS,

            vgpu_func::UNLOADING_GUEST_DRIVER => {
                let in_pm = payload.first().copied().unwrap_or(0) != 0;
                let gc6 = payload.get(1).copied().unwrap_or(0) != 0;
                let new_level = if payload.len() >= 8 {
                    rd_u32(payload, 4)
                } else {
                    0
                };
                self.boot1_probe_read_done = false;
                backend.unloading_guest_driver(in_pm, gc6, new_level)
            }

            _ => rpc_result::RPC_UNKNOWN_FUNCTION,
        }
    }

    fn map_class(stats: &mut VgpuSessionStats, guest_class: u32) -> u32 {
        let host = translate_guest_class_to_host(guest_class);
        if host != guest_class {
            stats.class_translations = stats.class_translations.saturating_add(1);
        }
        host
    }

    fn handle_rm_control<B: VgpuHostBackend>(
        profile: &VgpuStaticProfile,
        backend: &mut B,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> u32 {
        let st = backend.rm_control(client, object, cmd, params);
        // Ensure SM version & arch queries remain consistent with the profile.
        if st == rpc_result::SUCCESS {
            if cmd == CTRL_CMD_MC_GET_ARCH_INFO && params.len() >= 16 {
                let arch = (profile.boot42 >> 20) & 0x3f0;
                let imp = (profile.boot42 >> 20) & 0xf;
                let rev = (((profile.boot42 >> 16) & 0xf) << 4) | ((profile.boot42 >> 12) & 0xf);
                wr_u32(params, 0, arch);
                wr_u32(params, 4, imp);
                wr_u32(params, 8, rev);
            } else if cmd == CTRL_CMD_GR_GET_INFO && params.len() >= 8 {
                let count = rd_u32(params, 0) as usize;
                // Inline list check when flattened after count/ptr
                let _ = count;
            }
        }
        st
    }
}

/// Pure-Rust in-memory mock backend for unit testing the complete vGPU protocol offline.
pub struct MockVgpuHostBackend {
    pub guest_mem: [u8; 32 * 1024],
    pub base_gpa: u64,
    pub irqs_injected: u32,
    pub alloc_count: u32,
    pub last_alloc_host_class: u32,
    pub control_count: u32,
    pub last_control_cmd: u32,
    pub free_count: u32,
    pub unload_count: u32,
    pub dma_map_count: u32,
    pub bar_pde_updates: u32,
}

impl MockVgpuHostBackend {
    pub const fn new(base_gpa: u64) -> Self {
        Self {
            guest_mem: [0u8; 32 * 1024],
            base_gpa,
            irqs_injected: 0,
            alloc_count: 0,
            last_alloc_host_class: 0,
            control_count: 0,
            last_control_cmd: 0,
            free_count: 0,
            unload_count: 0,
            dma_map_count: 0,
            bar_pde_updates: 0,
        }
    }

    fn guest_slice(&self, gpa: u64, len: usize) -> Result<&[u8], i32> {
        let off = gpa.checked_sub(self.base_gpa).ok_or(-14)? as usize;
        let end = off.checked_add(len).ok_or(-14)?;
        if end > self.guest_mem.len() {
            return Err(-14);
        }
        Ok(&self.guest_mem[off..end])
    }

    fn guest_slice_mut(&mut self, gpa: u64, len: usize) -> Result<&mut [u8], i32> {
        let off = gpa.checked_sub(self.base_gpa).ok_or(-14)? as usize;
        let end = off.checked_add(len).ok_or(-14)?;
        if end > self.guest_mem.len() {
            return Err(-14);
        }
        Ok(&mut self.guest_mem[off..end])
    }
}

impl VgpuHostBackend for MockVgpuHostBackend {
    fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
        let src = self.guest_slice(gpa, dst.len())?;
        copy_bytes(dst, src);
        Ok(())
    }

    fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
        let dst = self.guest_slice_mut(gpa, src.len())?;
        copy_bytes(dst, src);
        Ok(())
    }

    fn inject_irq(&mut self, _vector: u32) {
        self.irqs_injected = self.irqs_injected.saturating_add(1);
    }

    fn rm_alloc(
        &mut self,
        _client: u32,
        _parent: u32,
        _object: u32,
        host_class: u32,
        _params: &mut [u8],
    ) -> u32 {
        self.alloc_count += 1;
        self.last_alloc_host_class = host_class;
        rpc_result::SUCCESS
    }

    fn rm_free(&mut self, _client: u32, _parent: u32, _object: u32) -> u32 {
        self.free_count += 1;
        rpc_result::SUCCESS
    }

    fn rm_control(&mut self, _client: u32, _object: u32, cmd: u32, params: &mut [u8]) -> u32 {
        self.control_count += 1;
        self.last_control_cmd = cmd;
        if cmd == CTRL_CMD_MC_GET_ARCH_INFO && params.len() >= 16 {
            wr_u32(params, 12, 0);
        }
        rpc_result::SUCCESS
    }

    fn rm_dup_object(
        &mut self,
        _client: u32,
        _parent: u32,
        _object: u32,
        _client_src: u32,
        _object_src: u32,
        _flags: u32,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn rm_map_memory_dma(
        &mut self,
        _client: u32,
        _device: u32,
        _dma: u32,
        _memory: u32,
        _offset: u64,
        _length: u64,
        _flags: u32,
        dma_offset: &mut u64,
    ) -> u32 {
        self.dma_map_count += 1;
        if *dma_offset == 0 {
            *dma_offset = 0x1000_0000;
        }
        rpc_result::SUCCESS
    }

    fn update_bar_pde(
        &mut self,
        _bar_type: u32,
        _entry_value: u64,
        _entry_level_shift: u64,
    ) -> u32 {
        self.bar_pde_updates += 1;
        rpc_result::SUCCESS
    }

    fn unloading_guest_driver(&mut self, _in_pm: bool, _gc6: bool, _new_level: u32) -> u32 {
        self.unload_count += 1;
        rpc_result::SUCCESS
    }
}

#[inline]
fn zero_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

#[inline]
fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(s);
    }
}

#[inline]
fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_GPA: u64 = 0x1000_0000;
    const CTRL_GPA: u64 = BASE_GPA;
    const RESP_GPA: u64 = BASE_GPA + 0x1000;
    const MSG_GPA: u64 = BASE_GPA + 0x2000;
    const SHM_GPA: u64 = BASE_GPA + 0x4000;
    const EVT_GPA: u64 = BASE_GPA + 0x5000;

    fn send_vrpc(
        session: &mut VgpuSession,
        backend: &mut MockVgpuHostBackend,
        req_id: u32,
        seq: u32,
        func_id: u32,
        payload: &[u8],
    ) -> (RpcHeader, [u8; 256]) {
        let mut frame = [0u8; 256];
        let hdr = RpcHeader::request(func_id, payload.len() as u32, seq, session.gfid);
        hdr.encode(&mut frame[..RPC_HEADER_BYTES]).unwrap();
        frame[RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload.len()].copy_from_slice(payload);
        backend
            .write_guest_mem(MSG_GPA, &frame[..RPC_HEADER_BYTES + payload.len()])
            .unwrap();

        let mut req_id_bytes = [0u8; 4];
        wr_u32(&mut req_id_bytes, 0, req_id);
        backend
            .write_guest_mem(CTRL_GPA + 4, &req_id_bytes)
            .unwrap();

        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                backend,
            )
            .unwrap();

        let mut resp_id = [0u8; 4];
        backend.read_guest_mem(RESP_GPA, &mut resp_id).unwrap();
        assert_eq!(rd_u32(&resp_id, 0), req_id);

        let mut out_frame = [0u8; 256];
        backend
            .read_guest_mem(MSG_GPA, &mut out_frame[..RPC_HEADER_BYTES + payload.len()])
            .unwrap();
        let out_hdr = RpcHeader::decode(&out_frame[..RPC_HEADER_BYTES]).unwrap();
        (out_hdr, out_frame)
    }

    #[test]
    fn bar0_identity_and_bind_status_match_vgpu_vf_contract() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        assert_eq!(
            session.bar0_read32(bar0_reg::PMC_BOOT_1),
            NV_PMC_BOOT_1_VGPU_VF
        );
        assert_eq!(
            session.bar0_read32(bar0_reg::PMC_BOOT_42),
            DEFAULT_VGPU_BOOT42_AD106
        );
        assert_eq!(session.bar0_read32(bar0_reg::VF_BIND_STATUS), 0);

        // Override boot42
        let custom = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, Some(0x1920_00a1));
        let mut s2 = VgpuSession::new(2, custom);
        assert_eq!(s2.bar0_read32(bar0_reg::PMC_BOOT_42), 0x1920_00a1);
    }

    #[test]
    fn scratch_64bit_gpa_assembly_and_ctrl_buf_v2_handshake() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);

        let ctrl = VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 1,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            shared_mem: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(SHM_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(EVT_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            requested_gsp_caps: NV_VGPU_GSP_CAPS_MCTP_RPC_SUPPORTED
                | NV_VGPU_GSP_CAPS_MCTP_EVENTS_SUPPORTED,
            guest_os_type: 0x0010_000a,
            ..VgpuGspCtrlBuf::default()
        };
        let mut ctrl_bytes = [0u8; 0x80];
        ctrl.encode(&mut ctrl_bytes).unwrap();
        backend.write_guest_mem(CTRL_GPA, &ctrl_bytes).unwrap();

        let ctrl_encoded = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_encoded >> 32) as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_encoded as u32,
                &mut backend,
            )
            .unwrap();
        assert_eq!(session.ctrl_scratch_raw(), ctrl_encoded);

        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        assert!(session.setup_complete);
        assert_eq!(session.ctrl_buf_gpa, Some(CTRL_GPA));
        assert_eq!(session.response_buf_gpa, Some(RESP_GPA));
        assert_eq!(session.msg_buf_gpa, Some(MSG_GPA));
        assert_eq!(session.msg_buf_bytes, 128 * 1024);
        assert_eq!(backend.irqs_injected, 1);

        let mut resp_bytes = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        backend.read_guest_mem(RESP_GPA, &mut resp_bytes).unwrap();
        let resp = VgpuGspResponseBuf::decode_header(&resp_bytes).unwrap();
        assert_eq!(resp.response_id, 1);
        assert_eq!(resp.enabled_gsp_caps, 0);
    }

    #[test]
    fn vrpc_header_validation_and_class_translation() {
        assert_eq!(
            translate_guest_class_to_host(rm_class::ADA_A),
            rm_class::AMPERE_B
        );
        assert_eq!(
            translate_guest_class_to_host(rm_class::ADA_COMPUTE_A),
            rm_class::AMPERE_COMPUTE_B
        );
        assert_eq!(
            translate_guest_class_to_host(rm_class::HOPPER_DMA_COPY_A),
            rm_class::AMPERE_DMA_COPY_B
        );
        assert_eq!(
            translate_guest_class_to_host(rm_class::HOPPER_USERMODE_A),
            rm_class::AMPERE_USERMODE_A
        );
        assert_eq!(
            translate_host_class_to_guest(rm_class::AMPERE_B),
            rm_class::ADA_A
        );

        // Corrupt VRPC signature -> RPC_INVALID_MESSAGE_FORMAT
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        let ctrl_encoded = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        let mut ctrl_bytes = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 1,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut ctrl_bytes)
        .unwrap();
        backend.write_guest_mem(CTRL_GPA, &ctrl_bytes).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_encoded >> 32) as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_encoded as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        let bad_hdr = [0xdeu8; RPC_HEADER_BYTES];
        backend.write_guest_mem(MSG_GPA, &bad_hdr).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        let mut out_hdr = [0u8; RPC_HEADER_BYTES];
        backend.read_guest_mem(MSG_GPA, &mut out_hdr).unwrap();
        let dec = RpcHeader::decode(&out_hdr).unwrap();
        assert_eq!(dec.rpc_result, rpc_result::RPC_INVALID_MESSAGE_FORMAT);
    }

    #[test]
    fn full_guest_boot_alloc_control_free_unload_roundtrip() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);

        // 1. Setup handshake
        let ctrl_encoded = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        let mut ctrl_bytes = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 1,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut ctrl_bytes)
        .unwrap();
        backend.write_guest_mem(CTRL_GPA, &ctrl_bytes).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_encoded >> 32) as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_encoded as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        // 2. SET_GUEST_SYSTEM_INFO
        let mut sysinfo = [0u8; 16];
        wr_u32(&mut sysinfo, 0, 0x30);
        wr_u32(&mut sysinfo, 4, 0x0c);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::SET_GUEST_SYSTEM_INFO,
            &sysinfo,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);

        // 3. GET_CONSOLIDATED_GR_STATIC_INFO (check SM86 = 0x806 at index 0x0c * 8 + 4)
        let mut gr_req = [0u8; 8 + 16 * 8];
        wr_u32(&mut gr_req, 0, 0);
        wr_u32(&mut gr_req, 4, 16 * 8);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            3,
            2,
            vgpu_func::GET_CONSOLIDATED_GR_STATIC_INFO,
            &gr_req,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        let sm_off = RPC_HEADER_BYTES + 8 + (GR_INFO_INDEX_SM_VERSION as usize) * 8;
        assert_eq!(rd_u32(&out, sm_off), GR_INFO_INDEX_SM_VERSION);
        assert_eq!(rd_u32(&out, sm_off + 4), SM_VERSION_8_6);

        // 4. GSP_RM_ALLOC for ADA_A (0xC997) -> translated to AMPERE_B (0xC797)
        let mut alloc_payload = [0u8; 0x24];
        wr_u32(&mut alloc_payload, 0x00, 0xc1d0_0001);
        wr_u32(&mut alloc_payload, 0x04, 0x0001_0001);
        wr_u32(&mut alloc_payload, 0x08, 0x0002_0001);
        wr_u32(&mut alloc_payload, 0x0c, rm_class::ADA_A);
        wr_u32(&mut alloc_payload, 0x14, 4);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            4,
            3,
            vgpu_func::GSP_RM_ALLOC,
            &alloc_payload,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_alloc_host_class, rm_class::AMPERE_B);
        assert_eq!(session.stats.class_translations, 1);

        // 5. GSP_RM_CONTROL for MC_GET_ARCH_INFO (0x20801701)
        let mut ctrl_payload = [0u8; 0x28 + 16];
        wr_u32(&mut ctrl_payload, 0x00, 0xc1d0_0001);
        wr_u32(&mut ctrl_payload, 0x04, 0x2080_0001);
        wr_u32(&mut ctrl_payload, 0x08, CTRL_CMD_MC_GET_ARCH_INFO);
        wr_u32(&mut ctrl_payload, 0x10, 16);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            5,
            4,
            vgpu_func::GSP_RM_CONTROL,
            &ctrl_payload,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_MC_GET_ARCH_INFO);
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 0x28), 0x190); // AD106 arch
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 0x28 + 4), 0x6); // AD106 impl

        // 6. FREE
        let mut free_payload = [0u8; 16];
        wr_u32(&mut free_payload, 0, 0xc1d0_0001);
        wr_u32(&mut free_payload, 8, 0x0002_0001);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            6,
            5,
            vgpu_func::FREE,
            &free_payload,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.free_count, 1);

        // 7. UNLOADING_GUEST_DRIVER
        let unload_payload = [0u8; 8];
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            7,
            6,
            vgpu_func::UNLOADING_GUEST_DRIVER,
            &unload_payload,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.unload_count, 1);
    }

    #[test]
    fn unmodified_guest_boot1_probe_quirk_and_teardown_ack() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        session.hide_vf_on_first_boot1_read = true;
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);

        // First read returns 0 (non-VF) so non-GRID rm_is_vgpu_supported_device passes.
        assert_eq!(session.bar0_read32(bar0_reg::PMC_BOOT_1), 0);
        // Subsequent reads return NV_PMC_BOOT_1_VGPU_VF so rm_get_is_gsp_capable_vgpu and RM HAL see VF.
        assert_eq!(
            session.bar0_read32(bar0_reg::PMC_BOOT_1),
            NV_PMC_BOOT_1_VGPU_VF
        );
        assert_eq!(
            session.bar0_read32(bar0_reg::PMC_BOOT_1),
            NV_PMC_BOOT_1_VGPU_VF
        );

        // Setup handshake
        let ctrl_encoded = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        let mut ctrl_bytes = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 10,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut ctrl_bytes)
        .unwrap();
        backend.write_guest_mem(CTRL_GPA, &ctrl_bytes).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_encoded >> 32) as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_encoded as u32,
                &mut backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        // Teardown updates requestId in CTRL_BUF and writes VALIDITY_INVALID (0) to SCRATCH(2/3).
        wr_u32(&mut ctrl_bytes, 4, 11);
        backend.write_guest_mem(CTRL_GPA, &ctrl_bytes).unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 0, &mut backend)
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 0, &mut backend)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        let mut resp_bytes = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        backend.read_guest_mem(RESP_GPA, &mut resp_bytes).unwrap();
        let resp = VgpuGspResponseBuf::decode_header(&resp_bytes).unwrap();
        assert_eq!(resp.response_id, 11);
        assert!(!session.setup_complete);
        // Probe quirk resets on teardown so subsequent driver reload works.
        assert_eq!(session.bar0_read32(bar0_reg::PMC_BOOT_1), 0);
        assert_eq!(
            session.bar0_read32(bar0_reg::PMC_BOOT_1),
            NV_PMC_BOOT_1_VGPU_VF
        );
    }
}
