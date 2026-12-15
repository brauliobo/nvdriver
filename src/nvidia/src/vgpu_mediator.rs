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
use crate::le::idx::{put_u32 as wr_u32, put_u64 as wr_u64, u32 as rd_u32, u64 as rd_u64};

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

/// `NV01_EVENT_CLIENT_RM` (`nvos.h:445`): the event is notified to RM, not to a user client.
pub const NV01_EVENT_CLIENT_RM: u32 = 0x0400_0000;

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
/// `NV0080_CTRL_CMD_GPU_GET_BRAND_CAPS` (`0x00800294`).
pub const CTRL_CMD_GPU_GET_BRAND_CAPS: u32 = 0x0080_0294;
/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` (`0xc36f0108`).
pub const CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;
/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (`0xc36f010a`).
pub const CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX: u32 = 0xc36f_010a;
/// `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE` (`0xa06c0101`).
pub const CTRL_CMD_TSG_GPFIFO_SCHEDULE: u32 = 0xa06c_0101;
/// `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (`0xa06f0103`).
pub const CTRL_CMD_CH_GPFIFO_SCHEDULE: u32 = 0xa06f_0103;
/// `NVA06C_CTRL_CMD_PREEMPT` (`0xa06c0105`).
pub const CTRL_CMD_TSG_PREEMPT: u32 = 0xa06c_0105;
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (`0xa06c010a`).
pub const CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 0xa06c_010a;
/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080012b`).
pub const CTRL_CMD_GPU_PROMOTE_CTX: u32 = 0x2080_012b;
/// `NV2080_CTRL_CMD_GPU_EVICT_CTX` (`0x2080012c`).
pub const CTRL_CMD_GPU_EVICT_CTX: u32 = 0x2080_012c;
/// `NV2080_CTRL_CMD_GPU_INITIALIZE_CTX` (`0x2080012d`).
pub const CTRL_CMD_GPU_INITIALIZE_CTX: u32 = 0x2080_012d;
/// `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`0x20801303`).
pub const CTRL_CMD_FB_GET_INFO_V2: u32 = 0x2080_1303;
/// `NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO` (`0x20801219`).
pub const CTRL_CMD_GR_GET_CTX_BUFFER_INFO: u32 = 0x2080_1219;
/// `NV2080_CTRL_CMD_KGR_GET_CTX_BUFFER_PTES` (`0x20800a28`).
pub const CTRL_CMD_KGR_GET_CTX_BUFFER_PTES: u32 = 0x2080_0a28;
/// `NV2080_CTRL_CMD_FB_GET_FS_INFO` (`0x20801346`).
pub const CTRL_CMD_FB_GET_FS_INFO: u32 = 0x2080_1346;
/// `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO` (`0x20803801`).
pub const CTRL_CMD_GRMGR_GET_GR_FS_INFO: u32 = 0x2080_3801;
/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (`0x00801813`).
pub const CTRL_CMD_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;

/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (`0x00801814`).
pub const CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;

/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` (`0x20802a02`).
pub const CTRL_CMD_CE_GET_CE_PCE_MASK: u32 = 0x2080_2a02;
/// `NV9096_CTRL_CMD_GET_ZBC_CLEAR_TABLE` (`0x90960103`).
pub const CTRL_CMD_GET_ZBC_CLEAR_TABLE: u32 = 0x9096_0103;
/// `NV90E6_CTRL_CMD_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK` (`0x90e60102`).
pub const CTRL_CMD_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK: u32 = 0x90e6_0102;
/// `NV2080_CTRL_CMD_MC_SERVICE_INTERRUPTS` (`0x20801702`).
pub const CTRL_CMD_MC_SERVICE_INTERRUPTS: u32 = 0x2080_1702;
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` (`0x90f10106`).
pub const CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90f1_0106;
/// `NV0080_CTRL_CMD_DMA_SET_DEFAULT_VASPACE` (`0x00801812`).
pub const CTRL_CMD_DMA_SET_DEFAULT_VASPACE: u32 = 0x0080_1812;
/// `NVA06F_CTRL_CMD_STOP_CHANNEL` (`0xa06f010f`).
pub const CTRL_CMD_STOP_CHANNEL: u32 = 0xa06f_010f;
/// `NV2080_CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB` (`0x20801118`).
pub const CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB: u32 = 0x2080_1118;

/// `NV_CTRL_CPU_DOORBELL_VECTORID_VALUE_CONSTANT` (`dev_ctrl.h:35`), leaf 4 bit 1.
pub const VF_CPU_DOORBELL_VECTOR: u32 = 129;
pub const VF_CPU_DOORBELL_LEAF: usize = (VF_CPU_DOORBELL_VECTOR / 32) as usize;
pub const VF_CPU_DOORBELL_BIT: u32 = 1u32 << (VF_CPU_DOORBELL_VECTOR % 32);

/// Maximum `pRpc->maxRpcSize` (`RM_PAGE_SIZE`) for legacy single-packet RPC framing.
pub const VGPU_MAX_SINGLE_RPC_BYTES: usize = 4096;

/// Logical capacity of the raw (non-MCTP, `enabled_gsp_caps = 0`) vGPU event ring
/// (`4096 / sizeof(VGPU_EVENT_BUF_ENTRY) = 102`, matching NVIDIA 620.73.04 `vgpu_events.c`).
pub const VGPU_RAW_EVENT_RING_MAX_ENTRIES: u32 = (4096 / VgpuEventBufEntry::WIRE_BYTES) as u32;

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
    pub const CTRL_GET_ZBC_CLEAR_TABLE: u32 = 94;
    pub const CTRL_GPFIFO_SCHEDULE: u32 = 97;
    pub const CTRL_PREEMPT: u32 = 99;
    pub const GSP_RM_ALLOC: u32 = 103;
    pub const CTRL_GPU_PROMOTE_CTX: u32 = 111;
    pub const CTRL_GPU_INITIALIZE_CTX: u32 = 115;
    pub const CTRL_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 116;
    pub const CTRL_MC_SERVICE_INTERRUPTS: u32 = 119;
    pub const CTRL_DMA_SET_DEFAULT_VASPACE: u32 = 120;
    pub const CTRL_GET_CE_PCE_MASK: u32 = 121;
    pub const CTRL_FB_GET_INFO_V2: u32 = 142;
    pub const CTRL_GR_GET_CTX_BUFFER_INFO: u32 = 144;
    pub const CTRL_KGR_GET_CTX_BUFFER_PTES: u32 = 145;
    pub const CTRL_GPU_EVICT_CTX: u32 = 146;
    pub const CTRL_FB_GET_FS_INFO: u32 = 147;
    pub const CTRL_GRMGR_GET_GR_FS_INFO: u32 = 148;
    pub const CTRL_STOP_CHANNEL: u32 = 149;
    pub const CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB: u32 = 155;
    pub const GET_CONSOLIDATED_GR_STATIC_INFO: u32 = 156;
    pub const REGISTER_VIRTUAL_EVENT_BUFFER: u32 = 169;
    pub const CTRL_EVENT_BUFFER_UPDATE_GET: u32 = 170;
    pub const CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 175;
    pub const CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 186;
    pub const CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX: u32 = 187;
    pub const CTRL_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK: u32 = 189;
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
    pub const INVALID_ADDRESS: u32 = 0x0000_001e;
    pub const INVALID_ARGUMENT: u32 = 0x0000_001f;
    pub const INVALID_OBJECT_HANDLE: u32 = 0x0000_0033;
    pub const INVALID_PARAM_STRUCT: u32 = 0x0000_003a;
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

/// `VGPU_EVENT_BUF_ENTRY` (`dev_vgpu.h:160-186`, 40 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VgpuEventBufEntry {
    pub h_client: u32,
    pub h_object: u32,
    pub notify_index: u32,
    pub flags: u32,
    pub timestamp_lo: u32,
    pub timestamp_hi: u32,
    pub info32: u32,
    pub info16: u32,
    pub status: u32,
    pub rc_chid: u32,
}

impl VgpuEventBufEntry {
    pub const WIRE_BYTES: usize = 40;

    pub fn encode(&self, out: &mut [u8]) -> Result<(), gsp_rpc::Error> {
        if out.len() < Self::WIRE_BYTES {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        wr_u32(out, 0x00, self.h_client);
        wr_u32(out, 0x04, self.h_object);
        wr_u32(out, 0x08, self.notify_index);
        wr_u32(out, 0x0c, self.flags);
        wr_u32(out, 0x10, self.timestamp_lo);
        wr_u32(out, 0x14, self.timestamp_hi);
        wr_u32(out, 0x18, self.info32);
        wr_u32(out, 0x1c, self.info16);
        wr_u32(out, 0x20, self.status);
        wr_u32(out, 0x24, self.rc_chid);
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, gsp_rpc::Error> {
        if bytes.len() < Self::WIRE_BYTES {
            return Err(gsp_rpc::Error::BufferTooSmall);
        }
        Ok(Self {
            h_client: rd_u32(bytes, 0x00),
            h_object: rd_u32(bytes, 0x04),
            notify_index: rd_u32(bytes, 0x08),
            flags: rd_u32(bytes, 0x0c),
            timestamp_lo: rd_u32(bytes, 0x10),
            timestamp_hi: rd_u32(bytes, 0x14),
            info32: rd_u32(bytes, 0x18),
            info16: rd_u32(bytes, 0x1c),
            status: rd_u32(bytes, 0x20),
            rc_chid: rd_u32(bytes, 0x24),
        })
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

    /// Overrides the reported VF BAR1 aperture size (bytes) from host `pci_resource_len(pdev, 1)`.
    pub const fn with_bar1_size(mut self, bar1_size_bytes: u64) -> Self {
        if bar1_size_bytes != 0 {
            self.bar1_size_bytes = bar1_size_bytes;
        }
        self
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
}

/// Errno (`-EADDRNOTAVAIL`) returned by [`VgpuHostBackend::complete_control_publication`] when a
/// deferred RAMFC USERD follow determines that the channel's moved USERD is invalid (`userd_lost`).
/// The channel stays fenced (`control_publication` remains pending until channel teardown), while
/// the mediator rewrites the saved `SUCCESS` control reply to [`rpc_result::INVALID_ADDRESS`] and
/// delivers that definitive result to the guest without resending the control.
pub const CONTROL_PUBLICATION_INVALID_ADDRESS: i32 = -99;

/// Host backend implemented by either a mock (unit tests), `ControlNode` fallback,
/// or live PF `GspRpcSession` + VFIO DMA (`vgpu_ffi.rs`).
pub trait VgpuHostBackend {
    type SetupResponse;

    fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<Self::SetupResponse, i32>;
    fn finish_setup_response(&mut self, prepared: Self::SetupResponse, response: Option<&[u8]>);
    fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32>;
    fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32>;
    fn read_guest_fbmem(&mut self, _bar2_off: u64, _dst: &mut [u8]) -> Result<(), i32> {
        Err(-19)
    }
    fn write_guest_fbmem(&mut self, _bar2_off: u64, _src: &[u8]) -> Result<(), i32> {
        Err(-19)
    }
    fn hw_bar0_read32(&mut self, _offset: u64) -> Result<Option<u32>, i32> {
        Ok(None)
    }
    fn hw_bar0_write32(&mut self, _offset: u64, _val: u32) -> Result<(), i32> {
        Ok(())
    }
    fn inject_irq(&mut self, vector: u32);

    /// Called when a VF session is being retired (entering teardown or replaced by a new setup
    /// handshake) so the host backend cleanup owner can reclaim or reconcile VF-owned host RM/DMA
    /// state, including any completed backend operation whose RPC reply could not be delivered
    /// before retirement (`had_unpublished_reply == true`).
    fn on_session_retire(&mut self, _gfid: u32, _had_unpublished_reply: bool) -> Result<(), i32> {
        Ok(())
    }

    fn set_guest_system_info(&mut self, _vgx_major: u32, _vgx_minor: u32, _os_type: u32) -> u32 {
        rpc_result::SUCCESS
    }

    fn set_guest_system_info_ext(
        &mut self,
        _domain: u32,
        _bus: u16,
        _device: u16,
        _grid_build_csp: u32,
        _clk_enum_style: u32,
    ) -> u32 {
        rpc_result::SUCCESS
    }

    fn get_static_data(
        &mut self,
        _profile: &VgpuStaticProfile,
        _offset: u32,
        _out: &mut [u8],
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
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

    fn get_gsp_static_info(&mut self, _profile: &VgpuStaticProfile, _out: &mut [u8]) -> u32 {
        rpc_result::NOT_SUPPORTED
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

    /// Whether the PF still holds a control publication for this VF; its own latch is the only record.
    fn control_publication_pending(&self) -> bool;

    /// Whether the PF still holds an unpublished channel control (excluding any page-directory
    /// hold) for this VF. Defaults to [`Self::control_publication_pending`] for backends that do
    /// not separate channel publications from page-directory holds.
    fn channel_publication_pending(&self) -> bool {
        self.control_publication_pending()
    }

    /// Completes the PF's pending control publication. Success means the PF cleared its latch.
    fn complete_control_publication(&mut self) -> Result<(), i32>;

    /// Consumes a terminal `INVALID_ADDRESS` result preserved by the PF when channel cleanup
    /// cleared a pending channel publication whose USERD had already been discovered invalid.
    fn take_retired_control_publication_invalid_address(&mut self) -> bool;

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
        _kind_override: u32,
        _dma_offset: &mut u64,
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    #[allow(clippy::too_many_arguments)]
    fn rm_unmap_memory_dma(
        &mut self,
        _client: u32,
        _device: u32,
        _dma: u32,
        _memory: u32,
        _flags: u32,
        _dma_offset: u64,
        _size: u64,
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    #[allow(clippy::too_many_arguments)]
    fn rm_alloc_memory(
        &mut self,
        _client: u32,
        _device: u32,
        _memory: u32,
        _host_class: u32,
        _flags: u32,
        _pte_adjust: u32,
        _format: u32,
        _length: u64,
        _page_count: u32,
        _page_granularity: u32,
        _numa_node: i32,
        _idr: u32,
        _pte_bytes: &[u8],
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn rm_map_memory(&mut self, _payload: &mut [u8]) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn rm_unmap_memory(&mut self, _payload: &mut [u8]) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn rm_idle_channels(&mut self, _payload: &[u8]) -> u32 {
        rpc_result::SUCCESS
    }

    #[allow(clippy::too_many_arguments)]
    fn rm_alloc_channel_dma(
        &mut self,
        _client: u32,
        _device: u32,
        _channel: u32,
        _host_class: u32,
        _flags: u32,
        _params_v1f_04: &mut [u8],
        _chid_out: &mut u32,
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn update_bar_pde(
        &mut self,
        _bar_type: u32,
        _entry_value: u64,
        _entry_level_shift: u64,
    ) -> u32 {
        rpc_result::NOT_SUPPORTED
    }

    fn set_sema_mem_validation_state(&mut self, _payload: &[u8]) -> u32 {
        rpc_result::SUCCESS
    }

    fn unloading_guest_driver(&mut self, _in_pm: bool, _gc6: bool, _new_level: u32) -> u32 {
        rpc_result::SUCCESS
    }

    fn invalidate_tlb(&mut self, _pdb_gpa: u64, _reg_val: u32) -> u32 {
        rpc_result::NOT_SUPPORTED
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

/// The replies the mediator still owes the guest, each kept under its own request ID until the guest has it: the
/// saved reply of the last dispatched request, FREEs executed while that reply waits for publication, and the error
/// replies to newer requests refused unadmitted. A retry of any of them is answered from its own entry, and no
/// entry's retry or refusal touches another. An entry goes when its own acknowledgment completes, when the guest
/// acknowledges a newer one, or when a newer request is admitted, each of which shows the guest moved on from it.
/// A request whose reply the queue cannot keep is refused before anything is written, so no owed reply is replaced.
#[derive(Clone, Copy)]
struct RpcReplies {
    owed: [Option<OwedReply>; RPC_OWED_REPLIES],
    short_errors: [[u8; SHORT_ERROR_INLINE_BYTES]; RPC_OWED_REPLIES],
    next_age: u64,
}

/// One owed reply and the order in which it was recorded.
#[derive(Clone, Copy)]
struct OwedReply {
    reply: PendingRpcReply,
    body: ReplyBody,
    age: u64,
}

const SHORT_ERROR_INLINE_BYTES: usize = RPC_HEADER_BYTES + 0x28 + 32;

/// Where an owed reply's bytes live: a dispatched reply and an executed FREE keep their whole frame, an error reply is
/// its header alone. Only a saved reply waits for a control publication: a FREE publishes nothing, so its reply goes
/// at once whatever publication is still pending, which keeps fencing the next request's admission.
#[derive(Clone, Copy)]
enum ReplyBody {
    Saved(usize),
    Free(usize),
    Error([u8; RPC_HEADER_BYTES]),
    ShortError,
    FrameError(usize),
}

impl ReplyBody {
    /// The reply to a request the dispatcher ran in `frame`.
    const fn dispatched(function: u32, frame: usize) -> Self {
        if function == vgpu_func::FREE {
            Self::Free(frame)
        } else {
            Self::Saved(frame)
        }
    }

    const fn frame(&self) -> Option<usize> {
        match *self {
            Self::Saved(frame) | Self::Free(frame) | Self::FrameError(frame) => Some(frame),
            Self::Error(_) | Self::ShortError => None,
        }
    }
}

impl RpcReplies {
    const NONE: Self = Self {
        owed: [None; RPC_OWED_REPLIES],
        short_errors: [[0u8; SHORT_ERROR_INLINE_BYTES]; RPC_OWED_REPLIES],
        next_age: 0,
    };

    fn pending(&self) -> bool {
        self.owed.iter().any(Option::is_some)
    }

    fn has_room(&self) -> bool {
        self.owed.iter().any(Option::is_none)
    }

    /// Drops every owed reply by its tag alone, so the entries' payloads are never filled; true if any was owed.
    fn clear(&mut self) -> bool {
        self.drop_where(|_| true)
    }

    /// Drops the entries `abandoned` selects; true if any was owed.
    fn drop_where(&mut self, abandoned: impl Fn(&OwedReply) -> bool) -> bool {
        let mut dropped = false;
        for slot in &mut self.owed {
            if slot.as_ref().is_some_and(&abandoned) {
                *slot = None;
                dropped = true;
            }
        }
        dropped
    }

    /// Records a reply, or refuses it when the queue is full.
    fn record(&mut self, reply: PendingRpcReply, body: ReplyBody) -> Result<usize, i32> {
        let slot = self.owed.iter().position(Option::is_none).ok_or(-16)?;
        self.owed[slot] = Some(OwedReply {
            reply,
            body,
            age: self.next_age,
        });
        self.next_age += 1;
        Ok(slot)
    }

    /// Records a bounded inline error reply directly into the slot's parallel buffer (avoiding
    /// large stack copies or `memcpy` emissions in kernel builds), or refuses it when full.
    fn record_short_error(&mut self, reply: PendingRpcReply, bytes: &[u8]) -> Result<usize, i32> {
        let slot = self.owed.iter().position(Option::is_none).ok_or(-16)?;
        crate::le::idx::copy(&mut self.short_errors[slot][..bytes.len()], bytes);
        self.owed[slot] = Some(OwedReply {
            reply,
            body: ReplyBody::ShortError,
            age: self.next_age,
        });
        self.next_age += 1;
        Ok(slot)
    }

    /// The guest has the reply in `slot`: it goes, and so does every reply recorded before it, except that a FREE
    /// runs behind the saved reply while that reply waits for its publication, so the FREE's reply leaves it. True
    /// if any older reply was still owed.
    fn acknowledged(&mut self, slot: usize) -> bool {
        let Some((age, free)) = self.owed[slot]
            .as_ref()
            .map(|o| (o.age, matches!(o.body, ReplyBody::Free(_))))
        else {
            return false;
        };
        self.owed[slot] = None;
        self.drop_where(|o| o.age < age && !(free && matches!(o.body, ReplyBody::Saved(_))))
    }

    fn find(&self, request_id: u32) -> Option<usize> {
        self.owed
            .iter()
            .position(|o| o.as_ref().is_some_and(|o| o.reply.request_id == request_id))
    }

    fn saved(&self) -> Option<usize> {
        self.owed.iter().position(|o| {
            o.as_ref()
                .is_some_and(|o| matches!(o.body, ReplyBody::Saved(_)))
        })
    }

    /// Whether an owed reply holds `frame`.
    fn holds(&self, frame: usize) -> bool {
        self.owed
            .iter()
            .any(|o| o.as_ref().is_some_and(|o| o.body.frame() == Some(frame)))
    }

    fn spare_frames(&self) -> impl Iterator<Item = usize> + '_ {
        (0..RPC_FRAMES).filter(|&frame| !self.holds(frame))
    }
}

/// The session's request frames. Each owed reply that keeps its frame (the saved reply, and each FREE executed behind
/// it) holds its own, as a partly read continuation does, and a request is read only into a frame none of them holds,
/// its continuation records into the continuation's: with none spare, a new request waits (`-16`) until the guest has
/// one of those replies or completes the continuation, while a retry of any of them is still answered.
const RPC_FRAMES: usize = 3;

/// The replies owed at once: the saved reply, a recorded FREE, and error replies to the requests refused after them.
const RPC_OWED_REPLIES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingRpcReply {
    request_id: u32,
    reply_len: usize,
    stat_func: u32,
    stat_seq: u32,
    status: u32,
}

#[derive(Clone, Copy)]
struct PendingSetup {
    ctrl_gpa: u64,
    resp_gpa: u64,
    ctrl: VgpuGspCtrlBuf,
}

/// `NVOS00_PARAMETERS_v03_00`, a FREE's payload: hRoot, hObjectParent, hObjectOld, status.
const FREE_PARAMS_BYTES: usize = 16;

/// A single request frame the mediator reads whole: at least its header, within the negotiated `msgBuf` and the
/// largest frame.
const fn frame_len_valid(len: usize, msg_buf_bytes: usize) -> bool {
    len >= RPC_HEADER_BYTES && len <= msg_buf_bytes && len <= VGPU_MAX_RPC_FRAME_BYTES
}

/// A FREE frame carries its parameters; trailing bytes past them are allowed, as the dispatcher allows them.
const fn free_frame_valid(len: usize, msg_buf_bytes: usize) -> bool {
    frame_len_valid(len, msg_buf_bytes) && len - RPC_HEADER_BYTES >= FREE_PARAMS_BYTES
}

/// Whether `function` is a recognized vGPU RPC function handled by `dispatch_vrpc`.
const fn is_known_rpc_function(function: u32) -> bool {
    matches!(
        function,
        vgpu_func::NOP
            | vgpu_func::SET_GUEST_SYSTEM_INFO
            | vgpu_func::SET_GUEST_SYSTEM_INFO_EXT
            | vgpu_func::GET_STATIC_DATA
            | vgpu_func::GET_CONSOLIDATED_GR_STATIC_INFO
            | vgpu_func::GET_GSP_STATIC_INFO
            | vgpu_func::GET_STATIC_INFO
            | vgpu_func::GET_STATIC_INFO2
            | vgpu_func::GET_STATIC_PSTATE_INFO
            | vgpu_func::ALLOC_ROOT
            | vgpu_func::ALLOC_SHARE_DEVICE
            | vgpu_func::ALLOC_SUBDEVICE
            | vgpu_func::ALLOC_OBJECT
            | vgpu_func::ALLOC_EVENT
            | vgpu_func::GSP_RM_ALLOC
            | vgpu_func::FREE
            | vgpu_func::DUP_OBJECT
            | vgpu_func::GSP_RM_CONTROL
            | vgpu_func::RM_API_CONTROL
            | vgpu_func::UPDATE_BAR_PDE
            | vgpu_func::SET_SEMA_MEM_VALIDATION_STATE
            | vgpu_func::MAP_MEMORY_DMA
            | vgpu_func::UNMAP_MEMORY_DMA
            | vgpu_func::ALLOC_MEMORY
            | vgpu_func::MAP_MEMORY
            | vgpu_func::UNMAP_MEMORY
            | vgpu_func::IDLE_CHANNELS
            | vgpu_func::ALLOC_CHANNEL_DMA
            | vgpu_func::GET_BRAND_CAPS
            | vgpu_func::CTRL_GPFIFO_SCHEDULE
            | vgpu_func::CTRL_GPU_GET_INFO_V2
            | vgpu_func::CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN
            | vgpu_func::CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX
            | vgpu_func::CTRL_PREEMPT
            | vgpu_func::CTRL_GPU_PROMOTE_CTX
            | vgpu_func::CTRL_GPU_INITIALIZE_CTX
            | vgpu_func::CTRL_GPU_EVICT_CTX
            | vgpu_func::CTRL_FB_GET_INFO_V2
            | vgpu_func::CTRL_GR_GET_CTX_BUFFER_INFO
            | vgpu_func::CTRL_KGR_GET_CTX_BUFFER_PTES
            | vgpu_func::CTRL_FB_GET_FS_INFO
            | vgpu_func::CTRL_GRMGR_GET_GR_FS_INFO
            | vgpu_func::CTRL_GET_CE_PCE_MASK
            | vgpu_func::CTRL_GET_ZBC_CLEAR_TABLE
            | vgpu_func::CTRL_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK
            | vgpu_func::CTRL_MC_SERVICE_INTERRUPTS
            | vgpu_func::CTRL_VASPACE_COPY_SERVER_RESERVED_PDES
            | vgpu_func::CTRL_DMA_SET_DEFAULT_VASPACE
            | vgpu_func::CTRL_STOP_CHANNEL
            | vgpu_func::CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB
            | vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS
            | vgpu_func::SET_PAGE_DIRECTORY
            | vgpu_func::UNSET_PAGE_DIRECTORY
            | vgpu_func::LOG
            | vgpu_func::ALLOC_VIDMEM
            | vgpu_func::ALLOC_VIRTMEM
            | vgpu_func::ALLOC_CTX_DMA
            | vgpu_func::DMA_CONTROL
            | vgpu_func::DMA_FILL_PTE_MEM
            | vgpu_func::UPDATE_PDE_2
            | vgpu_func::UPDATE_GPU_PDES
            | vgpu_func::REGISTER_VIRTUAL_EVENT_BUFFER
            | vgpu_func::CTRL_EVENT_BUFFER_UPDATE_GET
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_SUBMIT
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_CHANNEL_UPDATE
            | vgpu_func::INVALIDATE_TLB
            | vgpu_func::UNLOADING_GUEST_DRIVER
    )
}

/// Minimum payload bytes required by `dispatch_vrpc` for `function`.
const fn min_payload_bytes(function: u32) -> usize {
    match function {
        vgpu_func::GET_BRAND_CAPS => 4,
        vgpu_func::SET_GUEST_SYSTEM_INFO
        | vgpu_func::GET_STATIC_DATA
        | vgpu_func::GET_CONSOLIDATED_GR_STATIC_INFO
        | vgpu_func::ALLOC_ROOT
        | vgpu_func::CTRL_GPU_GET_INFO_V2
        | vgpu_func::CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN
        | vgpu_func::CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX
        | vgpu_func::CTRL_PREEMPT
        | vgpu_func::CTRL_GPU_PROMOTE_CTX
        | vgpu_func::CTRL_GPU_INITIALIZE_CTX
        | vgpu_func::CTRL_GPU_EVICT_CTX
        | vgpu_func::CTRL_FB_GET_INFO_V2
        | vgpu_func::CTRL_GR_GET_CTX_BUFFER_INFO
        | vgpu_func::CTRL_KGR_GET_CTX_BUFFER_PTES
        | vgpu_func::CTRL_FB_GET_FS_INFO
        | vgpu_func::CTRL_GRMGR_GET_GR_FS_INFO
        | vgpu_func::CTRL_GET_CE_PCE_MASK
        | vgpu_func::CTRL_GET_ZBC_CLEAR_TABLE
        | vgpu_func::CTRL_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK
        | vgpu_func::CTRL_MC_SERVICE_INTERRUPTS
        | vgpu_func::CTRL_VASPACE_COPY_SERVER_RESERVED_PDES
        | vgpu_func::CTRL_DMA_SET_DEFAULT_VASPACE
        | vgpu_func::CTRL_STOP_CHANNEL
        | vgpu_func::CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB => 8,
        vgpu_func::INVALIDATE_TLB => 12,
        vgpu_func::CTRL_GPFIFO_SCHEDULE => 0x0d,
        vgpu_func::ALLOC_SHARE_DEVICE | vgpu_func::UNSET_PAGE_DIRECTORY => 0x10,
        vgpu_func::FREE => FREE_PARAMS_BYTES,
        vgpu_func::ALLOC_OBJECT | vgpu_func::UPDATE_BAR_PDE => 24,
        vgpu_func::DUP_OBJECT | vgpu_func::ALLOC_EVENT => 28,
        vgpu_func::GSP_RM_ALLOC | vgpu_func::RM_API_CONTROL => 0x20,
        vgpu_func::ALLOC_SUBDEVICE => 36,
        vgpu_func::GSP_RM_CONTROL => 0x28,
        vgpu_func::UNMAP_MEMORY_DMA => 0x2c,
        vgpu_func::SET_PAGE_DIRECTORY => 0x30,
        vgpu_func::MAP_MEMORY_DMA => 0x38,
        vgpu_func::ALLOC_MEMORY => 0x40,
        vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS => 8 + 0x54,
        vgpu_func::ALLOC_CHANNEL_DMA => 0xf4,
        vgpu_func::SET_GUEST_SYSTEM_INFO_EXT => 0x10c,
        _ => 0,
    }
}

/// A request frame the dispatcher admits: its length is within bounds and carries at least the
/// minimum payload required by `dispatch_vrpc`, so a short/malformed frame is refused unadmitted
/// instead of superseding the owed replies before the dispatcher rejects it.
const fn request_frame_valid(function: u32, len: usize, msg_buf_bytes: usize) -> bool {
    frame_len_valid(len, msg_buf_bytes) && len - RPC_HEADER_BYTES >= min_payload_bytes(function)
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
    pub shared_mem_aperture: VgpuBufAperture,
    pub shared_mem_bar2_offset: u64,
    pub shared_mem_bytes: usize,
    pub event_buf_gpa: Option<u64>,
    pub event_buf_aperture: VgpuBufAperture,
    pub event_buf_bar2_offset: u64,
    pub event_buf_bytes: usize,
    pub put_event_buf: u32,
    pub negotiated_vgx_major: u32,
    pub negotiated_vgx_minor: u32,
    pub guest_os_type: u32,
    pub guest_domain: u32,
    pub guest_bus: u16,
    pub guest_device: u16,
    pub guest_grid_build_csp: u32,
    pub guest_clk_domain_enum_style: u32,
    pub timer_ns: u64,
    pub setup_complete: bool,
    /// Set as soon as teardown begins so RPC dispatch and event injection immediately stop
    /// accessing retiring guest buffers even if the teardown acknowledgement write fails.
    pub teardown_pending: bool,
    /// Cached `requestId` captured on the first successful teardown read so retries always
    /// acknowledge the original teardown request even if the guest mutates `ctrl_buf`.
    teardown_request_id: Option<u32>,
    retirement_pending: Option<bool>,
    pending_setup: Option<PendingSetup>,
    pub hide_vf_on_first_boot1_read: bool,
    boot1_probe_read_done: bool,
    pub stats: VgpuSessionStats,
    replies: RpcReplies,
    /// Set if an unpublished RPC reply was abandoned when a newer `requestId` arrived,
    /// so session retirement still reports `had_unpublished_reply = true` to the backend.
    had_abandoned_rpc_reply: bool,
    large_rpc_active: bool,
    large_rpc_hdr: RpcHeader,
    large_rpc_expected: usize,
    large_rpc_received: usize,
    large_rpc_next_seq: u32,
    /// Request frames (128 KiB max each) kept in the session struct so stack frames stay far below
    /// `tools/check_kernel_module.py`'s 1,024-byte kernel limit: requests are read into and dispatched from
    /// `frames[staging]`, and an owed reply that holds a frame keeps it until the guest has that reply or it is
    /// superseded, as a partly read continuation keeps `frames[large_rpc_frame]`.
    frames: [[u8; VGPU_MAX_RPC_FRAME_BYTES]; RPC_FRAMES],
    staging: usize,
    large_rpc_frame: usize,
}

impl VgpuSession {
    /// Initializes an already zero-initialized `VgpuSession` in-place, building its profile there too,
    /// so neither the 4 KiB session nor the profile passes through a stack temporary.
    pub fn init_in_place(
        &mut self,
        gfid: u32,
        vram_bytes: u64,
        boot42_override: Option<u32>,
        bar1_size_bytes: u64,
    ) {
        self.profile = VgpuStaticProfile::ga106_vgpu(vram_bytes, boot42_override)
            .with_bar1_size(bar1_size_bytes);
        self.gfid = gfid;
        self.negotiated_vgx_major = VGX_MAJOR_VERSION_NUMBER_620;
        self.negotiated_vgx_minor = VGX_MINOR_VERSION_NUMBER_620;
        self.timer_ns = 0x0000_0001_0000_0000;
        self.setup_complete = false;
        self.teardown_pending = false;
        self.teardown_request_id = None;
        self.retirement_pending = None;
        self.pending_setup = None;
        self.hide_vf_on_first_boot1_read = true;
        self.boot1_probe_read_done = false;
        self.replies.clear();
        self.had_abandoned_rpc_reply = false;
        self.large_rpc_active = false;
        self.large_rpc_hdr = RpcHeader::request(0, 0, 0, gfid);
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
            shared_mem_aperture: VgpuBufAperture::Invalid,
            shared_mem_bar2_offset: 0,
            shared_mem_bytes: 0,
            event_buf_gpa: None,
            event_buf_aperture: VgpuBufAperture::Invalid,
            event_buf_bar2_offset: 0,
            event_buf_bytes: 0,
            put_event_buf: 0,
            negotiated_vgx_major: VGX_MAJOR_VERSION_NUMBER_620,
            negotiated_vgx_minor: VGX_MINOR_VERSION_NUMBER_620,
            guest_os_type: 0,
            guest_domain: 0,
            guest_bus: 0,
            guest_device: 0,
            guest_grid_build_csp: 0,
            guest_clk_domain_enum_style: 0,
            timer_ns: 0x0000_0001_0000_0000,
            setup_complete: false,
            teardown_pending: false,
            teardown_request_id: None,
            retirement_pending: None,
            pending_setup: None,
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
            replies: RpcReplies::NONE,
            had_abandoned_rpc_reply: false,
            large_rpc_active: false,
            large_rpc_hdr: RpcHeader::request(0, 0, 0, gfid),
            large_rpc_expected: 0,
            large_rpc_received: 0,
            large_rpc_next_seq: 0,
            frames: [[0u8; VGPU_MAX_RPC_FRAME_BYTES]; RPC_FRAMES],
            staging: 0,
            large_rpc_frame: 0,
        }
    }

    /// Returns `true` if a completed RPC reply is still awaiting guest acknowledgement.
    pub fn has_pending_rpc_reply(&self) -> bool {
        self.replies.pending()
    }

    fn has_unpublished_reply(&self) -> bool {
        self.replies.pending() || self.had_abandoned_rpc_reply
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
                        top |= 1u32 << (i / 2);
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
    ) -> Result<u32, i32> {
        match offset {
            bar0_reg::VF_BAR1_BLOCK
            | bar0_reg::VF_BAR2_BLOCK
            | bar0_reg::VF_BIND_STATUS
            | bar0_reg::VF_MMU_INVALIDATE_PDB
            | bar0_reg::VF_MMU_INVALIDATE_UPPER_PDB
            | bar0_reg::VF_MMU_INVALIDATE
            | bar0_reg::VF_USERMODE_TIME_0
            | bar0_reg::VF_USERMODE_TIME_1
            | bar0_reg::VF_USERMODE_DOORBELL
            | bar0_reg::VF_USERMODE_ERR_CONT => {
                if let Some(hw) = backend.hw_bar0_read32(offset)? {
                    return Ok(hw);
                }
            }
            _ => {}
        }
        Ok(self.bar0_read32(offset))
    }

    /// Handles a trapped VF BAR0 32-bit write, triggering setup / RPC / HWS on doorbell writes.
    pub fn bar0_write32<B: VgpuHostBackend>(
        &mut self,
        offset: u64,
        val: u32,
        backend: &mut B,
    ) -> Result<(), i32> {
        self.bar0_write32_masked(offset, val, u32::MAX, backend)
    }

    pub fn bar0_write32_masked<B: VgpuHostBackend>(
        &mut self,
        offset: u64,
        val: u32,
        mask: u32,
        backend: &mut B,
    ) -> Result<(), i32> {
        let val = val & mask;
        if mask != u32::MAX
            && (matches!(
                offset,
                bar0_reg::VF_DOORBELL
                    | bar0_reg::VF_CPU_INTR_LEAF_TRIGGER
                    | bar0_reg::VF_USERMODE_DOORBELL
                    | bar0_reg::VF_MMU_INVALIDATE
                    | bar0_reg::VF_L2_SYSMEM_INVALIDATE
                    | bar0_reg::VF_L2_PEERMEM_INVALIDATE
            ) || (matches!(
                offset,
                bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_0 | bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_1
            ) && (val & (1 << 30)) != 0))
        {
            return Err(-22);
        }
        let merge = |prev| (prev & !mask) | val;
        if let Some(shadow) = self.forwarded_shadow(offset) {
            let prev = match mask {
                u32::MAX => *shadow,
                _ => backend.hw_bar0_read32(offset)?.unwrap_or(*shadow),
            };
            let next = merge(prev);
            backend.hw_bar0_write32(offset, next)?;
            *shadow = next;
            return Ok(());
        }
        match offset {
            bar0_reg::VF_L2_SYSMEM_INVALIDATE
            | bar0_reg::VF_L2_PEERMEM_INVALIDATE
            | bar0_reg::VF_MMU_INVALIDATE => {
                backend.hw_bar0_write32(offset, val)?;
            }
            bar0_reg::VF_USERMODE_DOORBELL => {
                if !self.setup_complete || self.teardown_pending {
                    return Err(-19);
                }
                backend.hw_bar0_write32(offset, val)?;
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
                self.scratch[idx] = merge(self.scratch[idx]);
            }
            bar0_reg::VF_DOORBELL => {
                self.handle_doorbell(val, backend)?;
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_0 => {
                self.mmu_fault_lo[0] = merge(self.mmu_fault_lo[0])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_0 => {
                self.mmu_fault_hi[0] = merge(self.mmu_fault_hi[0])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_0 => {
                self.mmu_fault_get[0] = merge(self.mmu_fault_get[0])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_0 => {
                self.mmu_fault_put[0] = merge(self.mmu_fault_put[0])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_0 => {
                // SET_DEFAULT (bit 30) populates _VAL (19:0) with default entry count (0x80 = 4 KiB).
                if (val & (1 << 30)) != 0 {
                    self.mmu_fault_size[0] =
                        (merge(self.mmu_fault_size[0]) & !(0x000f_ffff | (1 << 30))) | 0x80;
                } else {
                    self.mmu_fault_size[0] = merge(self.mmu_fault_size[0]);
                }
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_LO_1 => {
                self.mmu_fault_lo[1] = merge(self.mmu_fault_lo[1])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_HI_1 => {
                self.mmu_fault_hi[1] = merge(self.mmu_fault_hi[1])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_GET_1 => {
                self.mmu_fault_get[1] = merge(self.mmu_fault_get[1])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_PUT_1 => {
                self.mmu_fault_put[1] = merge(self.mmu_fault_put[1])
            }
            bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_1 => {
                if (val & (1 << 30)) != 0 {
                    self.mmu_fault_size[1] =
                        (merge(self.mmu_fault_size[1]) & !(0x000f_ffff | (1 << 30))) | 0x80;
                } else {
                    self.mmu_fault_size[1] = merge(self.mmu_fault_size[1]);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The shadow of a register whose writes go through to the VF's hardware register.
    fn forwarded_shadow(&mut self, offset: u64) -> Option<&mut u32> {
        match offset {
            bar0_reg::VF_BAR1_BLOCK => Some(&mut self.bar1_block),
            bar0_reg::VF_BAR2_BLOCK => Some(&mut self.bar2_block),
            bar0_reg::VF_MMU_INVALIDATE_PDB => Some(&mut self.mmu_invalidate_pdb),
            bar0_reg::VF_MMU_INVALIDATE_UPPER_PDB => Some(&mut self.mmu_invalidate_upper_pdb),
            _ => None,
        }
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

    fn raise_vf_irq<B: VgpuHostBackend>(&mut self, leaf: usize, bit_mask: u32, backend: &mut B) {
        if leaf < self.intr_leaf_pending.len() {
            self.intr_leaf_pending[leaf] |= bit_mask;
        }
        backend.inject_irq(0);
        self.stats.irqs_injected = self.stats.irqs_injected.saturating_add(1);
    }

    /// Latches an arbitrary GPU interrupt vector in `VF_CPU_INTR_LEAF(i)` and injects virtual IRQ 0.
    pub fn inject_hw_vector<B: VgpuHostBackend>(&mut self, vector: u32, backend: &mut B) {
        let leaf = ((vector / 32) as usize).min(self.intr_leaf_pending.len() - 1);
        let bit = 1u32 << (vector % 32);
        self.raise_vf_irq(leaf, bit, backend);
    }

    /// Writes a `VGPU_EVENT_BUF_ENTRY` into `eventBuf` (SYSMEM or FBMEM), advances `putEventBuf`
    /// in `responseBuf`, latches `VF_CPU_DOORBELL_VECTOR` (leaf 4 bit 1), and raises IRQ 0.
    ///
    /// Uses the raw ring's logical capacity (`min(event_buf_bytes / 40, 102)` when
    /// `enabled_gsp_caps = 0`, matching NVIDIA 620.73.04 `vgpu_events.c`), checks the guest's
    /// `getEventBuf` cursor before enqueueing (returning `-EAGAIN` / `-11` when full), and
    /// advances `self.put_event_buf` only after `responseBuf.putEventBuf` is written.
    pub fn inject_vgpu_event<B: VgpuHostBackend>(
        &mut self,
        entry: &VgpuEventBufEntry,
        backend: &mut B,
    ) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        let ctrl_gpa = self.ctrl_buf_gpa.ok_or(-19)?;
        let resp_gpa = self.response_buf_gpa.ok_or(-19)?;
        if self.event_buf_aperture == VgpuBufAperture::Invalid
            || self.event_buf_bytes < VgpuEventBufEntry::WIRE_BYTES
        {
            return Err(-19);
        }
        let buf_entries = (self.event_buf_bytes / VgpuEventBufEntry::WIRE_BYTES) as u32;
        let max_entries = buf_entries.min(VGPU_RAW_EVENT_RING_MAX_ENTRIES);
        if max_entries < 2 {
            return Err(-22);
        }
        let mut get_bytes = [0u8; 4];
        backend.read_guest_mem(ctrl_gpa + 0x48, &mut get_bytes)?;
        let get_idx = rd_u32(&get_bytes, 0);
        if get_idx >= max_entries {
            return Err(-22);
        }
        let cur_idx = self.put_event_buf % max_entries;
        let next_put = (cur_idx + 1) % max_entries;
        if next_put == get_idx {
            // Ring is full; do not overwrite unread entries or collide PUT with GET.
            return Err(-11);
        }
        let mut raw = [0u8; VgpuEventBufEntry::WIRE_BYTES];
        entry.encode(&mut raw).map_err(|_| -22)?;
        Self::write_buf_at(
            self.event_buf_aperture,
            self.event_buf_gpa,
            self.event_buf_bar2_offset,
            self.event_buf_bytes,
            backend,
            u64::from(cur_idx) * (VgpuEventBufEntry::WIRE_BYTES as u64),
            &raw,
        )?;
        let mut put_bytes = [0u8; 4];
        wr_u32(&mut put_bytes, 0, next_put);
        backend.write_guest_mem(resp_gpa + 0x04, &put_bytes)?;
        self.put_event_buf = next_put;
        self.raise_vf_irq(VF_CPU_DOORBELL_LEAF, VF_CPU_DOORBELL_BIT, backend);
        Ok(())
    }

    pub fn read_shared_mem_at<B: VgpuHostBackend>(
        &self,
        backend: &mut B,
        off: u64,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        Self::read_buf_at(
            self.shared_mem_aperture,
            self.shared_mem_gpa,
            self.shared_mem_bar2_offset,
            self.shared_mem_bytes,
            backend,
            off,
            dst,
        )
    }

    pub fn write_shared_mem_at<B: VgpuHostBackend>(
        &self,
        backend: &mut B,
        off: u64,
        src: &[u8],
    ) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        Self::write_buf_at(
            self.shared_mem_aperture,
            self.shared_mem_gpa,
            self.shared_mem_bar2_offset,
            self.shared_mem_bytes,
            backend,
            off,
            src,
        )
    }

    pub fn read_event_buf_at<B: VgpuHostBackend>(
        &self,
        backend: &mut B,
        off: u64,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        Self::read_buf_at(
            self.event_buf_aperture,
            self.event_buf_gpa,
            self.event_buf_bar2_offset,
            self.event_buf_bytes,
            backend,
            off,
            dst,
        )
    }

    pub fn write_event_buf_at<B: VgpuHostBackend>(
        &self,
        backend: &mut B,
        off: u64,
        src: &[u8],
    ) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        Self::write_buf_at(
            self.event_buf_aperture,
            self.event_buf_gpa,
            self.event_buf_bar2_offset,
            self.event_buf_bytes,
            backend,
            off,
            src,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn buf_ranges_overlap(
        ap_a: VgpuBufAperture,
        gpa_a: Option<u64>,
        bar2_a: u64,
        len_a: usize,
        ap_b: VgpuBufAperture,
        gpa_b: Option<u64>,
        bar2_b: u64,
        len_b: usize,
    ) -> Result<bool, i32> {
        if ap_a == VgpuBufAperture::Invalid || ap_a != ap_b || len_a == 0 || len_b == 0 {
            return Ok(false);
        }
        let (base_a, base_b) = match ap_a {
            VgpuBufAperture::Sysmem => (gpa_a.ok_or(-22)?, gpa_b.ok_or(-22)?),
            VgpuBufAperture::Fbmem => (bar2_a, bar2_b),
            VgpuBufAperture::Invalid => return Ok(false),
        };
        let end_a = base_a.checked_add(len_a as u64).ok_or(-22)?;
        let end_b = base_b.checked_add(len_b as u64).ok_or(-22)?;
        Ok(base_a < end_b && base_b < end_a)
    }

    pub fn check_ioas_replacement(&self) -> Result<(), i32> {
        if self.ctrl_scratch_raw() != 0
            || self.ctrl_buf_gpa.is_some()
            || self.pending_setup.is_some()
            || self.teardown_pending
            || self.retirement_pending.is_some()
        {
            Err(-16)
        } else {
            Ok(())
        }
    }

    fn retire_session<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        let had_unpublished = self.has_unpublished_reply();
        if self.setup_complete || had_unpublished {
            self.retirement_pending = Some(had_unpublished);
            self.setup_complete = false;
            self.large_rpc_active = false;
            self.replies.clear();
            self.had_abandoned_rpc_reply = false;
        }
        if let Some(had_unpublished) = self.retirement_pending {
            backend.on_session_retire(self.gfid, had_unpublished)?;
            self.retirement_pending = None;
        }
        Ok(())
    }

    #[inline(never)]
    fn service_setup_doorbell<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        let ctrl_info = VgpuGspBufAddr {
            raw_addr: self.ctrl_scratch_raw(),
            bar2_offset: 0,
        };
        if !ctrl_info.is_valid() {
            // Guest RM sends VALIDITY_INVALID on teardown (`_vgpuGspTeardownCommunicationWithPlugin`).
            // Immediately fence RPC dispatch and event injection via `teardown_pending = true` and
            // `setup_complete = false` so retiring guest buffers cannot be used for new work even if
            // reading `requestId` or writing the teardown acknowledgement fails; keep ctrl/response
            // GPAs and the captured teardown `requestId` only until the acknowledgement is delivered.
            self.teardown_pending = true;
            self.pending_setup = None;
            let request = match (
                self.response_buf_gpa,
                self.ctrl_buf_gpa,
                self.teardown_request_id,
            ) {
                (Some(_), Some(ctrl_gpa), None) => {
                    let mut hdr = [0u8; 0x80];
                    backend.read_guest_mem(ctrl_gpa, &mut hdr).map(|()| {
                        self.teardown_request_id = Some(rd_u32(&hdr, 0x004));
                    })
                }
                _ => Ok(()),
            };
            self.retire_session(backend)?;
            request?;

            let had_resp = if let Some(resp_gpa) = self.response_buf_gpa {
                let resp = VgpuGspResponseBuf {
                    response_id: self.teardown_request_id.unwrap_or(0),
                    enabled_gsp_caps: 0,
                    ..VgpuGspResponseBuf::default()
                };
                let mut rbuf = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
                resp.encode_header(&mut rbuf).map_err(|_| -22)?;
                backend.write_guest_mem(resp_gpa, &rbuf)?;
                true
            } else {
                false
            };

            self.teardown_pending = false;
            self.teardown_request_id = None;
            self.boot1_probe_read_done = false;
            self.ctrl_buf_gpa = None;
            self.response_buf_gpa = None;
            self.msg_buf_aperture = VgpuBufAperture::Invalid;
            self.msg_buf_gpa = None;
            self.msg_buf_bar2_offset = 0;
            self.msg_buf_bytes = 0;
            self.shared_mem_aperture = VgpuBufAperture::Invalid;
            self.shared_mem_gpa = None;
            self.shared_mem_bar2_offset = 0;
            self.shared_mem_bytes = 0;
            self.event_buf_aperture = VgpuBufAperture::Invalid;
            self.event_buf_gpa = None;
            self.event_buf_bar2_offset = 0;
            self.event_buf_bytes = 0;
            self.put_event_buf = 0;
            // The guest cleared only VALID: the old address bits would refuse the next IOAS
            // replacement although teardown is complete.
            self.scratch[2] = 0;
            self.scratch[3] = 0;
            if had_resp {
                self.raise_vf_irq(VF_CPU_DOORBELL_LEAF, VF_CPU_DOORBELL_BIT, backend);
            }
            return Ok(());
        }

        if self.teardown_pending {
            // Do not allow a replacement setup to overwrite old ctrl/response GPAs
            // before the pending teardown acknowledgement has been delivered.
            return Err(-16);
        }
        let Some(ctrl_gpa) = ctrl_info.gpa() else {
            return Err(-22);
        };
        let mut ctrl_hdr = [0u8; 0x80];
        backend.read_guest_mem(ctrl_gpa, &mut ctrl_hdr)?;
        let ctrl = VgpuGspCtrlBuf::decode(&ctrl_hdr).map_err(|_| -22)?;
        if self.pending_setup.is_some_and(|pending| {
            pending.ctrl_gpa == ctrl_gpa && pending.ctrl.request_id == ctrl.request_id
        }) {
            return self.publish_setup_ack(backend);
        }
        self.pending_setup = None;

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

        let new_msg_bytes = ctrl.msg_buf.size().bytes();
        if new_msg_bytes < RPC_HEADER_BYTES {
            return Err(-22);
        }
        let new_shared_ap = if ctrl.shared_mem.is_valid() {
            ctrl.shared_mem.aperture()
        } else {
            VgpuBufAperture::Invalid
        };
        let new_shared_bytes = if ctrl.shared_mem.is_valid() {
            ctrl.shared_mem.size().bytes()
        } else {
            0
        };
        let new_event_ap = if ctrl.event_buf.is_valid() {
            ctrl.event_buf.aperture()
        } else {
            VgpuBufAperture::Invalid
        };
        let new_event_bytes = if ctrl.event_buf.is_valid() {
            ctrl.event_buf.size().bytes()
        } else {
            0
        };

        // Reject any pairwise overlap among the guest control, response, message,
        // shared-memory, and event buffers within the same aperture so event, response,
        // or shared-memory writes cannot corrupt RPC frames or response headers.
        let ctrl_bytes = ctrl_info.size().bytes().max(0x80);
        let resp_bytes = ctrl
            .response_buf
            .size()
            .bytes()
            .max(VgpuGspResponseBuf::WIRE_HEADER_BYTES);
        let bufs = [
            (VgpuBufAperture::Sysmem, Some(ctrl_gpa), 0u64, ctrl_bytes),
            (VgpuBufAperture::Sysmem, Some(resp_gpa), 0u64, resp_bytes),
            (
                msg_ap,
                ctrl.msg_buf.gpa(),
                ctrl.msg_buf.bar2_offset,
                new_msg_bytes,
            ),
            (
                new_shared_ap,
                ctrl.shared_mem.gpa(),
                ctrl.shared_mem.bar2_offset,
                new_shared_bytes,
            ),
            (
                new_event_ap,
                ctrl.event_buf.gpa(),
                ctrl.event_buf.bar2_offset,
                new_event_bytes,
            ),
        ];
        for i in 0..bufs.len() {
            for j in (i + 1)..bufs.len() {
                if Self::buf_ranges_overlap(
                    bufs[i].0, bufs[i].1, bufs[i].2, bufs[i].3, bufs[j].0, bufs[j].1, bufs[j].2,
                    bufs[j].3,
                )? {
                    return Err(-22);
                }
            }
        }

        self.pending_setup = Some(PendingSetup {
            ctrl_gpa,
            resp_gpa,
            ctrl,
        });
        self.publish_setup_ack(backend)
    }

    #[inline(never)]
    fn publish_setup_ack<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        let PendingSetup {
            ctrl_gpa,
            resp_gpa,
            ctrl,
        } = self.pending_setup.ok_or(-22)?;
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
        if self.setup_complete || self.retirement_pending.is_some() {
            let prepared = backend.prepare_setup_response(resp_gpa, resp_bytes.len())?;
            let retired = self.retire_session(backend);
            backend.finish_setup_response(prepared, retired.is_ok().then_some(&resp_bytes));
            retired?;
        } else {
            backend.write_guest_mem(resp_gpa, &resp_bytes)?;
        }
        self.pending_setup = None;

        // Commit the acknowledged setup before raising the IRQ.
        self.ctrl_buf_gpa = Some(ctrl_gpa);
        self.response_buf_gpa = Some(resp_gpa);
        self.msg_buf_aperture = ctrl.msg_buf.aperture();
        self.msg_buf_bar2_offset = ctrl.msg_buf.bar2_offset;
        self.msg_buf_gpa = ctrl.msg_buf.gpa();
        self.msg_buf_bytes = ctrl.msg_buf.size().bytes();
        self.shared_mem_aperture = if ctrl.shared_mem.is_valid() {
            ctrl.shared_mem.aperture()
        } else {
            VgpuBufAperture::Invalid
        };
        self.shared_mem_bar2_offset = ctrl.shared_mem.bar2_offset;
        self.shared_mem_gpa = ctrl.shared_mem.gpa();
        self.shared_mem_bytes = if ctrl.shared_mem.is_valid() {
            ctrl.shared_mem.size().bytes()
        } else {
            0
        };
        self.event_buf_aperture = if ctrl.event_buf.is_valid() {
            ctrl.event_buf.aperture()
        } else {
            VgpuBufAperture::Invalid
        };
        self.event_buf_bar2_offset = ctrl.event_buf.bar2_offset;
        self.event_buf_gpa = ctrl.event_buf.gpa();
        self.event_buf_bytes = if ctrl.event_buf.is_valid() {
            ctrl.event_buf.size().bytes()
        } else {
            0
        };
        self.put_event_buf = 0;
        self.guest_os_type = ctrl.guest_os_type;
        self.large_rpc_active = false;
        self.replies.clear();
        self.had_abandoned_rpc_reply = false;
        self.teardown_pending = false;
        self.teardown_request_id = None;
        self.setup_complete = true;
        self.stats.setup_handshakes = self.stats.setup_handshakes.saturating_add(1);
        self.raise_vf_irq(VF_CPU_DOORBELL_LEAF, VF_CPU_DOORBELL_BIT, backend);
        Ok(())
    }

    fn check_buf_range(buf_bytes: usize, off: u64, len: usize) -> Result<(), i32> {
        let off_usize = usize::try_from(off).map_err(|_| -22)?;
        let end = off_usize.checked_add(len).ok_or(-22)?;
        if end > buf_bytes {
            return Err(-22);
        }
        Ok(())
    }

    fn read_buf_at<B: VgpuHostBackend>(
        ap: VgpuBufAperture,
        gpa: Option<u64>,
        bar2_off: u64,
        buf_bytes: usize,
        backend: &mut B,
        off: u64,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        match Self::buf_addr(ap, gpa, bar2_off, buf_bytes, off, dst.len())? {
            (VgpuBufAperture::Sysmem, addr) => backend.read_guest_mem(addr, dst),
            (_, addr) => backend.read_guest_fbmem(addr, dst),
        }
    }

    /// Where [`Self::read_buf_at`] / [`Self::write_buf_at`] access `len` bytes at `off`: the range is checked
    /// against `buf_bytes`, then resolved in guest system memory (`gpa`, -19 without one) or the guest's BAR2
    /// framebuffer window (`bar2_off`); -22 when the address or its end overflows, -19 for an invalid aperture.
    fn buf_addr(
        ap: VgpuBufAperture,
        gpa: Option<u64>,
        bar2_off: u64,
        buf_bytes: usize,
        off: u64,
        len: usize,
    ) -> Result<(VgpuBufAperture, u64), i32> {
        Self::check_buf_range(buf_bytes, off, len)?;
        let len_u64 = u64::try_from(len).map_err(|_| -22)?;
        let base = match ap {
            VgpuBufAperture::Sysmem => gpa.ok_or(-19)?,
            VgpuBufAperture::Fbmem => bar2_off,
            VgpuBufAperture::Invalid => return Err(-19),
        };
        let addr = base.checked_add(off).ok_or(-22)?;
        let _ = addr.checked_add(len_u64).ok_or(-22)?;
        Ok((ap, addr))
    }

    fn write_buf_at<B: VgpuHostBackend>(
        ap: VgpuBufAperture,
        gpa: Option<u64>,
        bar2_off: u64,
        buf_bytes: usize,
        backend: &mut B,
        off: u64,
        src: &[u8],
    ) -> Result<(), i32> {
        match Self::buf_addr(ap, gpa, bar2_off, buf_bytes, off, src.len())? {
            (VgpuBufAperture::Sysmem, addr) => backend.write_guest_mem(addr, src),
            (_, addr) => backend.write_guest_fbmem(addr, src),
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Whether `msgBuf` already holds exactly `expected`, read back in bounded chunks.
    #[inline(never)]
    fn buf_holds<B: VgpuHostBackend>(
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        backend: &mut B,
        expected: &[u8],
    ) -> bool {
        if expected.is_empty() || expected.len() > msg_buf_bytes {
            return false;
        }
        let mut chunk = [0u8; 64];
        expected.chunks(chunk.len()).enumerate().all(|(i, want)| {
            let got = &mut chunk[..want.len()];
            let off = (i * 64) as u64;
            Self::read_buf_at(
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                backend,
                off,
                got,
            )
            .is_ok()
                && crate::le::idx::eq(got, want)
        })
    }

    /// Puts a reply into `msgBuf` for every request kind alike: the reply is rewritten so a mutation during a retry
    /// window is repaired, and if `msgBuf` can no longer be written the reply still counts as placed only when a
    /// bounded readback finds it intact there.
    fn place_reply<B: VgpuHostBackend>(
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        backend: &mut B,
        reply: &[u8],
    ) -> Result<(), i32> {
        match Self::write_buf_at(
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            backend,
            0,
            reply,
        ) {
            Err(_)
                if Self::buf_holds(
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    backend,
                    reply,
                ) =>
            {
                Ok(())
            }
            placed => placed,
        }
    }

    /// Rewrites a saved control reply in place with a definitive error `status` when deferred
    /// channel publication determines that the moved USERD is invalid (`INVALID_ADDRESS`).
    fn rewrite_saved_control_reply_status(&mut self, slot: usize, status: u32) {
        let Some(owed) = self.replies.owed[slot].as_mut() else {
            return;
        };
        let ReplyBody::Saved(frame) = owed.body else {
            return;
        };
        let reply_len = owed.reply.reply_len;
        let func = owed.reply.stat_func;
        owed.reply.status = status;
        let buf = &mut self.frames[frame][..reply_len];
        if buf.len() >= RPC_HEADER_BYTES {
            if let Ok(mut hdr) = RpcHeader::decode(&buf[..RPC_HEADER_BYTES]) {
                hdr.rpc_result = status;
                if hdr.rpc_result_private == rpc_result::SUCCESS {
                    hdr.rpc_result_private = status;
                }
                let _ = hdr.encode(&mut buf[..RPC_HEADER_BYTES]);
            }
            let payload = &mut buf[RPC_HEADER_BYTES..];
            match func {
                vgpu_func::GSP_RM_CONTROL if payload.len() >= 0x28 => wr_u32(payload, 0x0c, status),
                vgpu_func::RM_API_CONTROL if payload.len() >= 0x20 => wr_u32(payload, 0x1c, status),
                _ => {}
            }
        }
    }

    /// Records `INVALID_ADDRESS` on an owed saved `SUCCESS` control reply when deferred
    /// publication discovers that the moved USERD is invalid.
    fn record_invalid_address_on_saved_control(&mut self) {
        if let Some(slot) = self.replies.saved()
            && self.replies.owed[slot]
                .as_ref()
                .is_some_and(|o| o.reply.status == rpc_result::SUCCESS)
        {
            self.rewrite_saved_control_reply_status(slot, rpc_result::INVALID_ADDRESS);
        }
    }

    /// Completes pending control publication for a non-settling request, recording
    /// `INVALID_ADDRESS` against any owed saved `SUCCESS` control reply before returning
    /// the error to refuse the intervening request.
    fn try_complete_control_publication<B: VgpuHostBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<(), i32> {
        if let Err(err) = backend.complete_control_publication() {
            if err == CONTROL_PUBLICATION_INVALID_ADDRESS {
                self.record_invalid_address_on_saved_control();
            }
            return Err(err);
        }
        Ok(())
    }

    /// Delivers the owed reply in `slot`. A successful saved reply waits for its control publication at the PF, so
    /// the guest never learns of a channel it cannot schedule yet; every other reply is definite and goes at once,
    /// and the publication still fences the next request's admission. A frame-held reply keeps its recorded length:
    /// an executed FREE's bytes past its parameters are the request's own. Once the guest has it, the replies owed
    /// to older requests are superseded.
    #[allow(clippy::too_many_arguments)]
    fn publish_owed_reply<B: VgpuHostBackend>(
        &mut self,
        slot: usize,
        backend: &mut B,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        resp_gpa: u64,
    ) -> Result<(), i32> {
        let Some(owed) = self.replies.owed[slot].as_ref() else {
            return Ok(());
        };
        let mut reply = owed.reply;
        if let ReplyBody::Saved(_) = owed.body
            && reply.status == rpc_result::SUCCESS
            && backend.channel_publication_pending()
            && let Err(err) = backend.complete_control_publication()
        {
            if err == CONTROL_PUBLICATION_INVALID_ADDRESS {
                self.rewrite_saved_control_reply_status(slot, rpc_result::INVALID_ADDRESS);
                reply.status = rpc_result::INVALID_ADDRESS;
            } else if backend.channel_publication_pending() {
                return Err(err);
            }
        }
        let Some(owed) = self.replies.owed[slot].as_ref() else {
            return Ok(());
        };
        let bytes = match &owed.body {
            ReplyBody::Saved(frame) | ReplyBody::Free(frame) | ReplyBody::FrameError(frame) => {
                &self.frames[*frame][..reply.reply_len]
            }
            ReplyBody::Error(header) => &header[..],
            ReplyBody::ShortError => &self.replies.short_errors[slot][..reply.reply_len],
        };
        Self::place_reply(msg_ap, msg_gpa, msg_bar2_off, msg_buf_bytes, backend, bytes)?;
        self.acknowledge(backend, resp_gpa, reply)?;
        if self.replies.acknowledged(slot) {
            self.had_abandoned_rpc_reply = true;
        }
        Ok(())
    }

    /// Records `reply` as owed before its first write, so a retry after either a `msgBuf` or `responseId` I/O
    /// failure resumes publication without running the request again, then delivers it. A reply the queue cannot
    /// keep is refused before anything is written.
    #[allow(clippy::too_many_arguments)]
    fn record_and_publish<B: VgpuHostBackend>(
        &mut self,
        reply: PendingRpcReply,
        body: ReplyBody,
        backend: &mut B,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        resp_gpa: u64,
    ) -> Result<(), i32> {
        let slot = self.replies.record(reply, body)?;
        self.publish_owed_reply(
            slot,
            backend,
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            resp_gpa,
        )
    }

    /// Publishes `reply`'s requestId once its bytes are in `msgBuf`, and signals the guest.
    fn acknowledge<B: VgpuHostBackend>(
        &mut self,
        backend: &mut B,
        resp_gpa: u64,
        reply: PendingRpcReply,
    ) -> Result<(), i32> {
        let mut resp_id_bytes = [0u8; 4];
        wr_u32(&mut resp_id_bytes, 0, reply.request_id);
        backend.write_guest_mem(resp_gpa, &resp_id_bytes)?;
        self.raise_vf_irq(VF_CPU_DOORBELL_LEAF, VF_CPU_DOORBELL_BIT, backend);
        self.stats.rpc_calls = self.stats.rpc_calls.saturating_add(1);
        self.stats.last_rpc_function = reply.stat_func;
        self.stats.last_rpc_sequence = reply.stat_seq;
        self.stats.last_rpc_result = reply.status;
        if reply.status != rpc_result::SUCCESS {
            self.stats.rpc_errors = self.stats.rpc_errors.saturating_add(1);
        }
        Ok(())
    }

    /// A well-formed FREE behind a saved reply whose control publication is still pending at the PF runs in `frame`,
    /// which holds neither an owed reply nor an active continuation, and then keeps its whole declared reply. It ends
    /// any partly read continuation only after reading the complete FREE payload, so a payload read failure leaves
    /// the continuation intact. If the PF reports that publication cleared (the FREE retired its channel), the saved
    /// reply goes; otherwise it stays for a retry of its own request. Every older owed reply stays until the guest
    /// has this one.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn free_behind_saved_reply<B: VgpuHostBackend>(
        &mut self,
        mut rpc: RpcHeader,
        frame: usize,
        request_id: u32,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        resp_gpa: u64,
        backend: &mut B,
    ) -> Result<(), i32> {
        let reply_len = rpc.length as usize;
        // The whole declared frame is read, as the dispatcher reads it, before clearing any
        // continuation or freeing anything.
        Self::read_buf_at(
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            backend,
            RPC_HEADER_BYTES as u64,
            &mut self.frames[frame][RPC_HEADER_BYTES..reply_len],
        )?;
        self.large_rpc_active = false;
        let channel_pub_was_pending = backend.channel_publication_pending();
        let (header, params) = self.frames[frame].split_at_mut(RPC_HEADER_BYTES);
        let status = backend.rm_free(rd_u32(params, 0), rd_u32(params, 4), rd_u32(params, 8));
        wr_u32(params, 12, status);
        rpc.rpc_result = status;
        if rpc.rpc_result_private == rpc_result::RPC_PENDING {
            rpc.rpc_result_private = status;
        }
        rpc.encode(header).map_err(|_| -22)?;
        if channel_pub_was_pending && !backend.channel_publication_pending() {
            if backend.take_retired_control_publication_invalid_address() {
                self.record_invalid_address_on_saved_control();
            } else if self.replies.drop_where(|o| {
                matches!(o.body, ReplyBody::Saved(_)) && o.reply.status == rpc_result::SUCCESS
            }) {
                self.had_abandoned_rpc_reply = true;
            }
        }
        let reply = PendingRpcReply {
            request_id,
            reply_len,
            stat_func: rpc.function,
            stat_seq: rpc.sequence,
            status,
        };
        self.record_and_publish(
            reply,
            ReplyBody::Free(frame),
            backend,
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            resp_gpa,
        )
    }

    /// Answers a request the mediator refuses unadmitted with a header-only error reply, a definite failure that
    /// waits for no control publication. It joins the owed replies, so the ones owed to older requests stay for
    /// their retries until the guest has it, and only once it has joined them does it end a partly read
    /// continuation: a refusal the queue cannot keep (`-16`) leaves the owed replies and any continuation as they were.
    #[allow(clippy::too_many_arguments)]
    fn write_rpc_error_and_ack<B: VgpuHostBackend>(
        &mut self,
        backend: &mut B,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        resp_gpa: u64,
        request_id: u32,
        mut err_hdr: RpcHeader,
        stat_func: u32,
        stat_seq: u32,
        status: u32,
    ) -> Result<(), i32> {
        err_hdr.length = RPC_HEADER_BYTES as u32;
        err_hdr.rpc_result = status;
        err_hdr.rpc_result_private = status;
        let mut header = [0u8; RPC_HEADER_BYTES];
        err_hdr.encode(&mut header).map_err(|_| -22)?;
        let reply = PendingRpcReply {
            request_id,
            reply_len: RPC_HEADER_BYTES,
            stat_func,
            stat_seq,
            status,
        };
        let slot = self.replies.record(reply, ReplyBody::Error(header))?;
        self.large_rpc_active = false;
        self.publish_owed_reply(
            slot,
            backend,
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            resp_gpa,
        )
    }

    /// A FREE arriving behind a saved reply whose control publication the PF still holds. Its whole frame is the
    /// header and `NVOS00_PARAMETERS_v03_00` (`rpc_free_v03_00`), so a header declaring exactly that length describes
    /// a complete FREE. It runs here whenever the owed replies have room for its reply and a spare frame that does
    /// not hold an active continuation; otherwise it falls through to staging (which returns `-16` if no non-continuation
    /// frame is available, preserving the continuation). Returns its header and that frame.
    fn free_behind_pending_publication<B: VgpuHostBackend>(
        &self,
        hdr: &[u8],
        msg_buf_bytes: usize,
        backend: &B,
    ) -> Option<(RpcHeader, usize)> {
        let free = RpcHeader::decode(hdr).ok().filter(|h| {
            h.function == vgpu_func::FREE && free_frame_valid(h.length as usize, msg_buf_bytes)
        })?;
        let continuation = self.large_rpc_active.then_some(self.large_rpc_frame);
        let frame = self
            .replies
            .spare_frames()
            .find(|&f| Some(f) != continuation)?;
        (self.replies.has_room()
            && self.replies.saved().is_some()
            && backend.control_publication_pending())
        .then_some((free, frame))
    }

    /// A continuation record is read into the partly read continuation's frame, and any other request into a frame
    /// neither an owed reply nor that continuation holds, so each stays intact (for a retry of its own request, or for
    /// the continuation's next record) until the new request is admitted or answered. With no such frame the request
    /// waits (`-16`) before any payload probe and the publication stays as it is. Before an ordinary request is read,
    /// the saved reply's control publication must complete at the PF; until it does, the request is refused unread with
    /// that error. A candidate confirming page-directory request stages into a spare frame without requiring generic
    /// completion first so it can reach PF admission while a `TIMEOUT` reply is still owed.
    #[allow(clippy::too_many_arguments)]
    fn stage_beside_owed_replies<B: VgpuHostBackend>(
        &mut self,
        decoded_hdr: Option<RpcHeader>,
        continuing: bool,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        backend: &mut B,
    ) -> Result<(), i32> {
        let continuation = self.large_rpc_active.then_some(self.large_rpc_frame);
        if let (true, Some(frame)) = (continuing, continuation) {
            self.staging = frame;
        } else if self.replies.holds(self.staging) || continuation == Some(self.staging) {
            self.staging = self
                .replies
                .spare_frames()
                .find(|&f| Some(f) != continuation)
                .ok_or(-16)?;
        }
        if self.replies.saved().is_some()
            && backend.control_publication_pending()
            && !self.header_may_settle_publication(
                decoded_hdr,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                backend,
            )?
        {
            self.try_complete_control_publication(backend)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn header_may_settle_publication<B: VgpuHostBackend>(
        &self,
        hdr: Option<RpcHeader>,
        msg_ap: VgpuBufAperture,
        msg_gpa: Option<u64>,
        msg_bar2_off: u64,
        msg_buf_bytes: usize,
        backend: &mut B,
    ) -> Result<bool, i32> {
        if self.replies.saved().is_none() || !backend.control_publication_pending() {
            return Ok(false);
        }
        let Some(h) = hdr else {
            return Ok(false);
        };
        if !request_frame_valid(h.function, h.length as usize, msg_buf_bytes) {
            return Ok(false);
        }
        if h.function == vgpu_func::CONTINUATION_RECORD {
            return Ok(self.large_rpc_active
                && h.sequence == self.large_rpc_next_seq
                && self.request_may_settle_publication(self.large_rpc_hdr.function));
        }
        if h.function == vgpu_func::FREE {
            return Ok(free_frame_valid(h.length as usize, msg_buf_bytes));
        }
        if matches!(
            h.function,
            vgpu_func::SET_PAGE_DIRECTORY | vgpu_func::UNSET_PAGE_DIRECTORY
        ) {
            return Ok(true);
        }
        if matches!(
            h.function,
            vgpu_func::GSP_RM_CONTROL | vgpu_func::RM_API_CONTROL
        ) {
            let mut cmd_bytes = [0u8; 4];
            Self::read_buf_at(
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                backend,
                (RPC_HEADER_BYTES + 0x08) as u64,
                &mut cmd_bytes,
            )?;
            let cmd = u32::from_le_bytes(cmd_bytes);
            return Ok(matches!(
                cmd,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY | CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY
            ));
        }
        Ok(false)
    }

    fn short_page_directory_control_reply_len(
        &self,
        function: u32,
        payload_len: usize,
    ) -> Option<usize> {
        if !matches!(
            function,
            vgpu_func::GSP_RM_CONTROL | vgpu_func::RM_API_CONTROL
        ) {
            return None;
        }
        let (hdr_len, size_off) = if function == vgpu_func::GSP_RM_CONTROL {
            (0x28usize, 0x10usize)
        } else {
            (0x20usize, 0x18usize)
        };
        if payload_len < hdr_len {
            return None;
        }
        let payload = &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
        let cmd = rd_u32(payload, 0x08);
        let min_params = match cmd {
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY => Some(32usize),
            CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY => Some(8usize),
            _ => None,
        }?;
        let avail_params_size = payload_len.saturating_sub(hdr_len);
        let declared_params_size = rd_u32(payload, size_off) as usize;
        let effective_params_size = declared_params_size.min(avail_params_size);
        (effective_params_size < min_params)
            .then_some(RPC_HEADER_BYTES + hdr_len + effective_params_size)
    }

    fn request_may_settle_publication(&self, function: u32) -> bool {
        if matches!(
            function,
            vgpu_func::FREE | vgpu_func::SET_PAGE_DIRECTORY | vgpu_func::UNSET_PAGE_DIRECTORY
        ) {
            return true;
        }
        if matches!(
            function,
            vgpu_func::GSP_RM_CONTROL | vgpu_func::RM_API_CONTROL
        ) {
            let cmd = rd_u32(&self.frames[self.staging], RPC_HEADER_BYTES + 0x08);
            return matches!(
                cmd,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY | CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY
            );
        }
        false
    }

    /// Admits a fully validated request for dispatch. Any control publication still pending at the PF completes
    /// first, except for a FREE or confirming page-directory control, which the PF admits while a compatible
    /// hold is pending and which retires that hold. Only that publication or the PF's confirmed FREE/control
    /// clears the PF-owned latch. An ordinary admitted request supersedes every owed reply and any partly read
    /// continuation; a recovery candidate bypassing a pending PF publication while replies are owed verifies
    /// reply capacity first so owed replies stay intact until the guest acknowledges the candidate's response.
    fn admit_request<B: VgpuHostBackend>(
        &mut self,
        function: u32,
        backend: &mut B,
    ) -> Result<(), i32> {
        let may_settle = self.request_may_settle_publication(function);
        let pub_pending = backend.control_publication_pending();
        if !may_settle && pub_pending {
            self.try_complete_control_publication(backend)?;
        }
        let retain_owed = may_settle && pub_pending && self.replies.pending();
        if retain_owed {
            if !self.replies.has_room() {
                return Err(-16);
            }
        } else if self.replies.clear() {
            self.had_abandoned_rpc_reply = true;
        }
        self.large_rpc_active = false;
        Ok(())
    }

    fn service_message_doorbell<B: VgpuHostBackend>(&mut self, backend: &mut B) -> Result<(), i32> {
        if self.teardown_pending || !self.setup_complete {
            return Err(-19);
        }
        let Some(ctrl_gpa) = self.ctrl_buf_gpa else {
            return Err(-19);
        };
        let Some(resp_gpa) = self.response_buf_gpa else {
            return Err(-19);
        };
        let msg_ap = self.msg_buf_aperture;
        let msg_gpa = self.msg_buf_gpa;
        let msg_bar2_off = self.msg_buf_bar2_offset;
        let msg_buf_bytes = self.msg_buf_bytes;
        if msg_ap == VgpuBufAperture::Invalid || msg_buf_bytes < RPC_HEADER_BYTES {
            return Err(-19);
        }

        // Read requestId from VGPU_GSP_CTRL_BUF_V1.
        let mut ctrl_hdr = [0u8; 16];
        backend.read_guest_mem(ctrl_gpa, &mut ctrl_hdr)?;
        let request_id = rd_u32(&ctrl_hdr, 0x04);

        // A retry of a request the mediator still owes a reply is answered from that reply's own entry.
        if let Some(slot) = self.replies.find(request_id) {
            return self.publish_owed_reply(
                slot,
                backend,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
            );
        }

        // Read the raw 32-byte "VRPC" header at msgBuf + 0.
        let mut hdr_bytes = [0u8; RPC_HEADER_BYTES];
        Self::read_buf_at(
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            backend,
            0,
            &mut hdr_bytes,
        )?;
        if let Some((free, frame)) =
            self.free_behind_pending_publication(&hdr_bytes, msg_buf_bytes, backend)
        {
            return self.free_behind_saved_reply(
                free,
                frame,
                request_id,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
                backend,
            );
        }
        let decoded_hdr = RpcHeader::decode(&hdr_bytes).ok();
        let continuing = decoded_hdr.is_some_and(|h| h.function == vgpu_func::CONTINUATION_RECORD);
        self.stage_beside_owed_replies(
            decoded_hdr,
            continuing,
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            backend,
        )?;
        let mut rpc = match RpcHeader::decode(&hdr_bytes) {
            Ok(h) => h,
            Err(_) => {
                let raw_w0 = rd_u32(&hdr_bytes, 0);
                let raw_w1 = rd_u32(&hdr_bytes, 4);
                let err_hdr = RpcHeader::request(0, 0, 0, self.gfid);
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    err_hdr,
                    raw_w0,
                    raw_w1,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
        };

        if rpc.function == vgpu_func::CONTINUATION_RECORD {
            if !self.large_rpc_active || rpc.sequence != self.large_rpc_next_seq {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }

            let rpc_len = rpc.length as usize;
            let remaining = self
                .large_rpc_expected
                .saturating_sub(self.large_rpc_received);
            if rpc_len < RPC_HEADER_BYTES || rpc_len > msg_buf_bytes {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
            let chunk_len = rpc_len - RPC_HEADER_BYTES;
            let fits = chunk_len <= remaining
                && self
                    .large_rpc_received
                    .checked_add(chunk_len)
                    .is_some_and(|end| end <= VGPU_MAX_RPC_FRAME_BYTES);
            if !fits {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
            if chunk_len > 0 {
                Self::read_buf_at(
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    backend,
                    RPC_HEADER_BYTES as u64,
                    &mut self.frames[self.staging]
                        [self.large_rpc_received..self.large_rpc_received + chunk_len],
                )?;
            }
            if chunk_len == remaining {
                self.admit_request(self.large_rpc_hdr.function, backend)?;
            }
            self.large_rpc_received += chunk_len;
            self.large_rpc_next_seq = self.large_rpc_next_seq.wrapping_add(1);

            if self.large_rpc_received < self.large_rpc_expected {
                // Wait for subsequent CONTINUATION_RECORD chunks before dispatching.
                return Ok(());
            }

            let mut primary_hdr = self.large_rpc_hdr;
            let payload_len = self.large_rpc_received.saturating_sub(RPC_HEADER_BYTES);
            let status = self.dispatch_vrpc(&mut primary_hdr, payload_len, backend);

            primary_hdr.rpc_result = status;
            if primary_hdr.rpc_result_private == rpc_result::RPC_PENDING {
                primary_hdr.rpc_result_private = status;
            }
            // Write the full reassembled reply contiguously into `msgBuf` (up to negotiated
            // `msg_buf_bytes`) so bidirectional fragmented RPCs (`GSP_RM_CONTROL`, `ALLOC_OBJECT`)
            // deliver output bytes past 4096 in a single guest-compatible transfer.
            let write_len = self.large_rpc_received.min(msg_buf_bytes);
            primary_hdr.length = write_len as u32;
            let _ = primary_hdr.encode(&mut self.frames[self.staging][..RPC_HEADER_BYTES]);
            let reply = PendingRpcReply {
                request_id,
                reply_len: write_len,
                stat_func: primary_hdr.function,
                stat_seq: primary_hdr.sequence,
                status,
            };
            return self.record_and_publish(
                reply,
                ReplyBody::dispatched(primary_hdr.function, self.staging),
                backend,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
            );
        }

        let frame_len = rpc.length as usize;
        if !request_frame_valid(rpc.function, frame_len, msg_buf_bytes) {
            return self.write_rpc_error_and_ack(
                backend,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
                request_id,
                rpc,
                rpc.function,
                rpc.sequence,
                rpc_result::RPC_INVALID_MESSAGE_FORMAT,
            );
        }
        if frame_len > RPC_HEADER_BYTES {
            Self::read_buf_at(
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                backend,
                RPC_HEADER_BYTES as u64,
                &mut self.frames[self.staging][RPC_HEADER_BYTES..frame_len],
            )?;
        }
        let _ = rpc.encode(&mut self.frames[self.staging][..RPC_HEADER_BYTES]);

        // Extend frame read/write length beyond fixed `rpc.length` for `RM_API_CONTROL` (204)
        // (`0x20 + paramsSize`) and `GSP_RM_ALLOC` (103) (`0x20 + paramsSize`) (`rpc.c:6019, 11773`).
        // The two messages only differ in where the params size lives.
        let control_offset = if frame_len >= RPC_HEADER_BYTES + 0x20 {
            match rpc.function {
                vgpu_func::RM_API_CONTROL => Some(0x18),
                vgpu_func::GSP_RM_ALLOC => Some(0x14),
                _ => None,
            }
        } else {
            None
        };
        let mut effective_len = frame_len;
        if let Some(params_offset) = control_offset {
            let params_size = rd_u32(
                &self.frames[self.staging][RPC_HEADER_BYTES..],
                params_offset,
            ) as usize;
            let Some(full_len) = (RPC_HEADER_BYTES + 0x20)
                .checked_add(params_size)
                .map(|n| n.max(frame_len))
            else {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            };
            if full_len > msg_buf_bytes || full_len > VGPU_MAX_RPC_FRAME_BYTES {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
            if full_len > frame_len {
                Self::read_buf_at(
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    backend,
                    frame_len as u64,
                    &mut self.frames[self.staging][frame_len..full_len],
                )?;
                effective_len = full_len;
            }
        } else {
            // Check whether `_issueRpcLarge` / `_issuePteDescRpc` fragmented this RPC across
            // subsequent `CONTINUATION_RECORD` (71) messages.
            let expected_total = if rpc.function == vgpu_func::ALLOC_MEMORY
                && frame_len >= RPC_HEADER_BYTES + 0x40
            {
                let pte_count =
                    (rd_u32(&self.frames[self.staging][RPC_HEADER_BYTES..], 0x38) >> 16) as usize;
                Some((RPC_HEADER_BYTES + 0x40 + pte_count.saturating_mul(8), false))
            } else if rpc.function == vgpu_func::GSP_RM_CONTROL
                && frame_len >= VGPU_MAX_SINGLE_RPC_BYTES
                && frame_len >= RPC_HEADER_BYTES + 0x28
            {
                let params_size =
                    rd_u32(&self.frames[self.staging][RPC_HEADER_BYTES..], 0x10) as usize;
                Some(((RPC_HEADER_BYTES + 0x28).saturating_add(params_size), true))
            } else if rpc.function == vgpu_func::ALLOC_OBJECT
                && frame_len >= VGPU_MAX_SINGLE_RPC_BYTES
                && frame_len >= RPC_HEADER_BYTES + 0x18
            {
                let param_len =
                    rd_u32(&self.frames[self.staging][RPC_HEADER_BYTES..], 0x10) as usize;
                Some(((RPC_HEADER_BYTES + 0x18).saturating_add(param_len), true))
            } else {
                None
            };

            if let Some((total, needs_full_reply)) = expected_total {
                if total > frame_len {
                    let max_allowed = if needs_full_reply {
                        msg_buf_bytes.min(VGPU_MAX_RPC_FRAME_BYTES)
                    } else {
                        VGPU_MAX_RPC_FRAME_BYTES
                    };
                    if total <= max_allowed {
                        if self.large_rpc_active {
                            return Err(-16);
                        }
                        self.large_rpc_active = true;
                        self.large_rpc_frame = self.staging;
                        self.large_rpc_hdr = rpc;
                        self.large_rpc_expected = total;
                        self.large_rpc_received = frame_len;
                        self.large_rpc_next_seq = rpc.sequence.wrapping_add(1);
                        return Ok(());
                    }
                    return self.write_rpc_error_and_ack(
                        backend,
                        msg_ap,
                        msg_gpa,
                        msg_bar2_off,
                        msg_buf_bytes,
                        resp_gpa,
                        request_id,
                        rpc,
                        rpc.function,
                        rpc.sequence,
                        rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                    );
                }
            }
        }

        let payload_len = effective_len.saturating_sub(RPC_HEADER_BYTES);
        if rpc.function == vgpu_func::ALLOC_OBJECT && payload_len >= 24 {
            let payload =
                &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
            let declared_param_len = rd_u32(payload, 0x10) as usize;
            let avail_param_len = payload_len - 24;
            if declared_param_len > avail_param_len {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
        }
        if rpc.function == vgpu_func::GSP_RM_CONTROL && payload_len >= 0x28 {
            let payload =
                &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
            let declared_params_size = rd_u32(payload, 0x10) as usize;
            let avail_params_size = payload_len - 0x28;
            if declared_params_size > avail_params_size {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT,
                );
            }
        }
        if rpc.function == vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS
            && payload_len >= 8 + 0x54
        {
            let payload =
                &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
            if rd_u32(payload, 8 + 0x50) > 2 {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::INVALID_ARGUMENT,
                );
            }
        }
        if rpc.function == vgpu_func::IDLE_CHANNELS {
            let malformed = if payload_len < 12 {
                true
            } else {
                let payload =
                    &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
                (rd_u32(payload, 8) as usize) > (payload_len - 12) / 12
            };
            if malformed {
                return self.write_rpc_error_and_ack(
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                    request_id,
                    rpc,
                    rpc.function,
                    rpc.sequence,
                    rpc_result::INVALID_ARGUMENT,
                );
            }
        }

        if let Some(reply_len) =
            self.short_page_directory_control_reply_len(rpc.function, payload_len)
        {
            if !self.replies.has_room() {
                return Err(-16);
            }
            self.large_rpc_active = false;
            let status = self.dispatch_vrpc(&mut rpc, payload_len, backend);
            rpc.length = reply_len as u32;
            rpc.rpc_result = status;
            if rpc.rpc_result_private == rpc_result::RPC_PENDING {
                rpc.rpc_result_private = status;
            }
            let _ = rpc.encode(&mut self.frames[self.staging][..RPC_HEADER_BYTES]);
            let reply = PendingRpcReply {
                request_id,
                reply_len,
                stat_func: rpc.function,
                stat_seq: rpc.sequence,
                status,
            };
            let slot = self
                .replies
                .record_short_error(reply, &self.frames[self.staging][..reply_len])?;
            return self.publish_owed_reply(
                slot,
                backend,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
            );
        }

        if rpc.function == vgpu_func::SET_GUEST_SYSTEM_INFO && payload_len >= 8 {
            let payload =
                &self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
            if (rd_u32(payload, 0), rd_u32(payload, 4))
                < (VGX_MAJOR_VERSION_NUMBER_620, VGX_MINOR_VERSION_NUMBER_620)
            {
                rpc.rpc_result = rpc_result::NOT_SUPPORTED;
                rpc.rpc_result_private = rpc_result::NOT_SUPPORTED;
                let _ = rpc.encode(&mut self.frames[self.staging][..RPC_HEADER_BYTES]);
                let reply = PendingRpcReply {
                    request_id,
                    reply_len: effective_len,
                    stat_func: rpc.function,
                    stat_seq: rpc.sequence,
                    status: rpc_result::NOT_SUPPORTED,
                };
                let slot = if effective_len <= SHORT_ERROR_INLINE_BYTES {
                    self.replies
                        .record_short_error(reply, &self.frames[self.staging][..effective_len])?
                } else {
                    self.replies
                        .record(reply, ReplyBody::FrameError(self.staging))?
                };
                self.large_rpc_active = false;
                return self.publish_owed_reply(
                    slot,
                    backend,
                    msg_ap,
                    msg_gpa,
                    msg_bar2_off,
                    msg_buf_bytes,
                    resp_gpa,
                );
            }
        }

        if !is_known_rpc_function(rpc.function) {
            return self.write_rpc_error_and_ack(
                backend,
                msg_ap,
                msg_gpa,
                msg_bar2_off,
                msg_buf_bytes,
                resp_gpa,
                request_id,
                rpc,
                rpc.function,
                rpc.sequence,
                rpc_result::RPC_UNKNOWN_FUNCTION,
            );
        }

        self.admit_request(rpc.function, backend)?;
        let status = self.dispatch_vrpc(&mut rpc, payload_len, backend);

        rpc.rpc_result = status;
        if rpc.rpc_result_private == rpc_result::RPC_PENDING {
            rpc.rpc_result_private = status;
        }
        let _ = rpc.encode(&mut self.frames[self.staging][..RPC_HEADER_BYTES]);
        let reply = PendingRpcReply {
            request_id,
            reply_len: effective_len,
            stat_func: rpc.function,
            stat_seq: rpc.sequence,
            status,
        };
        self.record_and_publish(
            reply,
            ReplyBody::dispatched(rpc.function, self.staging),
            backend,
            msg_ap,
            msg_gpa,
            msg_bar2_off,
            msg_buf_bytes,
            resp_gpa,
        )
    }

    fn dispatch_vrpc<B: VgpuHostBackend>(
        &mut self,
        rpc: &mut RpcHeader,
        payload_len: usize,
        backend: &mut B,
    ) -> u32 {
        let payload =
            &mut self.frames[self.staging][RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload_len];
        match rpc.function {
            vgpu_func::NOP => rpc_result::SUCCESS,

            vgpu_func::SET_GUEST_SYSTEM_INFO => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                if (rd_u32(payload, 0), rd_u32(payload, 4))
                    < (VGX_MAJOR_VERSION_NUMBER_620, VGX_MINOR_VERSION_NUMBER_620)
                {
                    rpc.rpc_result_private = rpc_result::NOT_SUPPORTED;
                    return rpc_result::NOT_SUPPORTED;
                }
                self.negotiated_vgx_major = VGX_MAJOR_VERSION_NUMBER_620;
                self.negotiated_vgx_minor = VGX_MINOR_VERSION_NUMBER_620;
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

            vgpu_func::SET_GUEST_SYSTEM_INFO_EXT => {
                // `rpc_set_guest_system_info_ext_v30_06`:
                // +0x000 guestDriverBranch[0x100], +0x100 domain(u32), +0x104 bus(u16),
                // +0x106 device(u16), +0x108 gridBuildCsp(u32), +0x10c bGuestClkDomainEnumStyleEnabled(u32)
                if payload.len() < 0x10c {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                self.guest_domain = rd_u32(payload, 0x100);
                self.guest_bus = u16::from_le_bytes([payload[0x104], payload[0x105]]);
                self.guest_device = u16::from_le_bytes([payload[0x106], payload[0x107]]);
                self.guest_grid_build_csp = rd_u32(payload, 0x108);
                self.guest_clk_domain_enum_style = if payload.len() >= 0x110 {
                    rd_u32(payload, 0x10c)
                } else {
                    0
                };
                backend.set_guest_system_info_ext(
                    self.guest_domain,
                    self.guest_bus,
                    self.guest_device,
                    self.guest_grid_build_csp,
                    self.guest_clk_domain_enum_style,
                )
            }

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

            vgpu_func::GET_STATIC_INFO
            | vgpu_func::GET_STATIC_INFO2
            | vgpu_func::GET_STATIC_PSTATE_INFO => rpc_result::NOT_SUPPORTED,

            vgpu_func::ALLOC_ROOT => {
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0);
                let st = backend.rm_alloc(h_client, 0, h_client, rm_class::NV01_ROOT, payload);
                rpc.rpc_result_private = st;
                st
            }

            vgpu_func::ALLOC_SHARE_DEVICE => {
                // `rpc_alloc_share_device_v03_00` (`g_rpc-structures.h:355-361`):
                // +0x00 hClient, +0x04 hDevice, +0x08 hClass, +0x0c pad[4], +0x10 NV_DEVICE_ALLOCATION_PARAMETERS_v03_00 (48 B).
                if payload.len() < 0x10 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_class = rd_u32(payload, 0x08);
                let wire = &payload[0x10..];
                // Repack `NV_DEVICE_ALLOCATION_PARAMETERS_v03_00` (48 B) -> SDK `NV0080_ALLOC_PARAMETERS` (56 B).
                let mut sdk_dev = [0u8; 56];
                if wire.len() >= 48 {
                    wr_u32(&mut sdk_dev, 0x00, 0); // deviceId = 0
                    wr_u32(&mut sdk_dev, 0x04, rd_u32(wire, 0x08)); // hClientShare
                    wr_u32(&mut sdk_dev, 0x08, rd_u32(wire, 0x0c)); // hTargetClient
                    wr_u32(&mut sdk_dev, 0x0c, rd_u32(wire, 0x10)); // hTargetDevice
                    wr_u32(&mut sdk_dev, 0x10, rd_u32(wire, 0x14)); // flags
                    wr_u64(&mut sdk_dev, 0x18, rd_u64(wire, 0x18)); // vaSpaceSize
                    wr_u32(&mut sdk_dev, 0x30, rd_u32(wire, 0x20)); // vaMode
                }
                backend.rm_alloc(h_client, h_client, h_device, h_class, &mut sdk_dev)
            }

            vgpu_func::ALLOC_SUBDEVICE => {
                // `rpc_alloc_subdevice_v08_01` (`g_rpc-structures.h:243-247`):
                // +0x00 subDeviceInst, +0x04 pad[4], +0x08 hRoot, +0x0c hObjectParent,
                // +0x10 hObjectNew, +0x14 hClass, +0x18 pAllocParms(u64), +0x20 status.
                if payload.len() < 36 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x08);
                let h_parent = rd_u32(payload, 0x0c);
                let h_object = rd_u32(payload, 0x10);
                let h_class = rd_u32(payload, 0x14);
                let st = backend.rm_alloc(h_client, h_parent, h_object, h_class, &mut payload[..4]);
                wr_u32(payload, 0x20, st);
                st
            }

            vgpu_func::ALLOC_OBJECT => {
                // `rpc_alloc_object_v2C_01` (`g_rpc-structures.h:191-199`):
                // +0x00 hClient, +0x04 hParent, +0x08 hObject, +0x0c hClass,
                // +0x10 param_len, +0x14 pad[4], +0x18 params[]
                if payload.len() < 24 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_parent = rd_u32(payload, 0x04);
                let h_object = rd_u32(payload, 0x08);
                let guest_class = rd_u32(payload, 0x0c);
                let declared_param_len = rd_u32(payload, 0x10) as usize;
                let avail_param_len = payload.len().saturating_sub(24);
                if declared_param_len > avail_param_len {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let param_len = declared_param_len;
                let host_class = Self::map_class(&mut self.stats, guest_class);
                if host_class == rm_class::FERMI_VASPACE_A && param_len >= 32 {
                    // Repack `alloc_object_FERMI_VASPACE_A_v2B_04` (40 B) -> SDK `NV_VASPACE_ALLOCATION_PARAMETERS` (56 B).
                    let wire = &mut payload[24..24 + param_len];
                    let mut sdk_vas = [0u8; 56];
                    wr_u32(&mut sdk_vas, 0x00, rd_u32(wire, 0x00)); // index
                    wr_u32(&mut sdk_vas, 0x04, rd_u32(wire, 0x04)); // flags
                    wr_u64(&mut sdk_vas, 0x08, rd_u64(wire, 0x08)); // vaSize
                    wr_u32(&mut sdk_vas, 0x20, rd_u32(wire, 0x10)); // bigPageSize
                    wr_u64(&mut sdk_vas, 0x28, rd_u64(wire, 0x18)); // vaBase
                    if wire.len() >= 36 {
                        wr_u32(&mut sdk_vas, 0x30, rd_u32(wire, 0x20)); // pasid
                    }
                    let st =
                        backend.rm_alloc(h_client, h_parent, h_object, host_class, &mut sdk_vas);
                    if st == rpc_result::SUCCESS {
                        wr_u64(wire, 0x08, rd_u64(&sdk_vas, 0x08));
                        wr_u64(wire, 0x18, rd_u64(&sdk_vas, 0x28));
                    }
                    st
                } else if host_class == rm_class::KEPLER_CHANNEL_GROUP_A && declared_param_len == 12
                {
                    // Repack `param_KEPLER_CHANNEL_GROUP_A` (12 B: hObjectError, hVASpace, engineType;
                    // `rpc.c:2852-2861`) -> SDK `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (32 B on R620;
                    // `vf_alloc_params_for_firmware` truncates the zeroed tail to 20 B on R580).
                    let wire = &payload[24..24 + 12];
                    let mut sdk_tsg = [0u8; 32];
                    wr_u32(&mut sdk_tsg, 0x00, rd_u32(wire, 0x00)); // hObjectError
                    wr_u32(&mut sdk_tsg, 0x08, rd_u32(wire, 0x04)); // hVASpace
                    wr_u32(&mut sdk_tsg, 0x0c, rd_u32(wire, 0x08)); // engineType
                    backend.rm_alloc(h_client, h_parent, h_object, host_class, &mut sdk_tsg)
                } else {
                    backend.rm_alloc(
                        h_client,
                        h_parent,
                        h_object,
                        host_class,
                        &mut payload[24..24 + param_len],
                    )
                }
            }

            vgpu_func::ALLOC_EVENT => {
                // `rpc_alloc_event_v03_00` (`g_rpc-structures.h:268-277`): +0x00 hClient,
                // +0x04 hParentClient, +0x08 hChannel, +0x0c hObject, +0x10 hEvent, +0x14 hClass,
                // +0x18 notifyIndex. Allocated as `NV_RM_RPC_ALLOC_EVENT` does on a firmware client
                // (`rpc.h:340-351`): `NV0005_ALLOC_PARAMETERS` with the RM-client notify bit, no data.
                if payload.len() < 0x1c {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let mut event = [0u8; 24];
                wr_u32(&mut event, 0x00, rd_u32(payload, 0x04));
                wr_u32(&mut event, 0x08, rd_u32(payload, 0x14));
                wr_u32(
                    &mut event,
                    0x0c,
                    rd_u32(payload, 0x18) | NV01_EVENT_CLIENT_RM,
                );
                backend.rm_alloc(
                    rd_u32(payload, 0x00),
                    rd_u32(payload, 0x0c),
                    rd_u32(payload, 0x10),
                    rd_u32(payload, 0x14),
                    &mut event,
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
                if payload.len() < FREE_PARAMS_BYTES {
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
                let declared_params_size = rd_u32(payload, 0x10) as usize;
                let avail_params_size = payload.len().saturating_sub(0x28);
                if declared_params_size > avail_params_size {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let params_size = declared_params_size;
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
                // `NVOS46_PARAMETERS_v2C_05` (`g_sdk-structures.h`):
                // +0x00 hClient, +0x04 hDevice, +0x08 hDma, +0x0c hMemory,
                // +0x10 offset (u64), +0x18 length (u64), +0x20 flags (u32),
                // +0x24 kindOverride (u32), +0x28 dmaOffset (u64), +0x30 status (u32).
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
                let kind_override = rd_u32(payload, 0x24);
                let mut dma_offset = rd_u64(payload, 0x28);
                let st = backend.rm_map_memory_dma(
                    h_client,
                    h_device,
                    h_dma,
                    h_memory,
                    offset,
                    length,
                    flags,
                    kind_override,
                    &mut dma_offset,
                );
                wr_u64(payload, 0x28, dma_offset);
                wr_u32(payload, 0x30, st);
                st
            }

            vgpu_func::UNMAP_MEMORY_DMA => {
                // `NVOS47_PARAMETERS_v2C_05` (`g_sdk-structures.h:384-394`):
                // +0x00 hClient, +0x04 hDevice, +0x08 hDma, +0x0c hMemory,
                // +0x10 flags, +0x18 dmaOffset, +0x20 size, +0x28 status.
                if payload.len() < 0x2c {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_dma = rd_u32(payload, 0x08);
                let h_memory = rd_u32(payload, 0x0c);
                let flags = rd_u32(payload, 0x10);
                let dma_offset = rd_u64(payload, 0x18);
                let size = rd_u64(payload, 0x20);
                let st = backend.rm_unmap_memory_dma(
                    h_client, h_device, h_dma, h_memory, flags, dma_offset, size,
                );
                wr_u32(payload, 0x28, st);
                st
            }

            vgpu_func::ALLOC_MEMORY => {
                // `rpc_alloc_memory_v30_0A` (`g_rpc-structures.h:110-124`):
                // +0x00 hClient, +0x04 hDevice, +0x08 hMemory, +0x0c hClass, +0x10 flags,
                // +0x14 pteAdjust, +0x18 format, +0x20 length, +0x28 pageCount,
                // +0x2c pageArrayGranularity, +0x30 numaNode, +0x38 pteDesc (idr/length), +0x40 pte_pde[].
                if payload.len() < 0x40 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_memory = rd_u32(payload, 0x08);
                let guest_class = rd_u32(payload, 0x0c);
                let flags = rd_u32(payload, 0x10);
                let pte_adjust = rd_u32(payload, 0x14);
                let format = rd_u32(payload, 0x18);
                let length = rd_u64(payload, 0x20);
                let page_count = rd_u32(payload, 0x28);
                let page_granularity = rd_u32(payload, 0x2c);
                let numa_node = rd_u32(payload, 0x30) as i32;
                let pte_desc_word = rd_u32(payload, 0x38);
                let idr = pte_desc_word & 0x3;
                let pte_count = ((pte_desc_word >> 16) & 0xffff) as usize;
                let avail = payload.len().saturating_sub(0x40);
                let pte_len = pte_count.saturating_mul(8).min(avail);
                let host_class = Self::map_class(&mut self.stats, guest_class);
                backend.rm_alloc_memory(
                    h_client,
                    h_device,
                    h_memory,
                    host_class,
                    flags,
                    pte_adjust,
                    format,
                    length,
                    page_count,
                    page_granularity,
                    numa_node,
                    idr,
                    &payload[0x40..0x40 + pte_len],
                )
            }

            vgpu_func::MAP_MEMORY => backend.rm_map_memory(payload),
            vgpu_func::UNMAP_MEMORY => backend.rm_unmap_memory(payload),
            vgpu_func::IDLE_CHANNELS => backend.rm_idle_channels(payload),
            vgpu_func::ALLOC_CHANNEL_DMA => {
                // `rpc_alloc_channel_dma_v1F_04` (`g_rpc-structures.h:128-137`):
                // +0x00 hClient, +0x04 hDevice, +0x08 hChannel, +0x0c hClass, +0x10 flags,
                // +0x18 NV_CHANNEL_ALLOC_PARAMS_v1F_04 (216 B), +0xf0 chid(u32).
                if payload.len() < 0xf4 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                let h_channel = rd_u32(payload, 0x08);
                let guest_class = rd_u32(payload, 0x0c);
                let flags = rd_u32(payload, 0x10);
                let host_class = Self::map_class(&mut self.stats, guest_class);
                let mut chid = rd_u32(payload, 0xf0);
                let st = backend.rm_alloc_channel_dma(
                    h_client,
                    h_device,
                    h_channel,
                    host_class,
                    flags,
                    &mut payload[0x18..0xf0],
                    &mut chid,
                );
                wr_u32(payload, 0xf0, chid);
                st
            }

            vgpu_func::GET_BRAND_CAPS => {
                if payload.len() < 4 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let st = backend.rm_control(
                    self.profile.internal_client,
                    self.profile.internal_device,
                    CTRL_CMD_GPU_GET_BRAND_CAPS,
                    &mut payload[..4],
                );
                if st == rpc_result::NOT_SUPPORTED
                    || st == rpc_result::RPC_API_CONTROL_NOT_SUPPORTED
                {
                    wr_u32(payload, 0, 0);
                    rpc_result::SUCCESS
                } else {
                    st
                }
            }

            vgpu_func::CTRL_GPFIFO_SCHEDULE => {
                // `rpc_ctrl_gpfifo_schedule_v1A_0A`: +0x00 hClient, +0x04 hObject, +0x08 cmd,
                // +0x0c bEnable (`NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS_v03_00`).
                // Physical GSP-RM expects full 3-byte `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS`:
                // { bEnable, bSkipSubmit=0, bSkipEnable=0 }.
                if payload.len() < 0x0d {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_object = rd_u32(payload, 0x04);
                let cmd = rd_u32(payload, 0x08);
                let ctrl_cmd = if cmd != 0 {
                    cmd
                } else {
                    CTRL_CMD_CH_GPFIFO_SCHEDULE
                };
                let mut sched_params = [payload[0x0c], 0u8, 0u8];
                let st = Self::handle_rm_control(
                    &self.profile,
                    backend,
                    h_client,
                    h_object,
                    ctrl_cmd,
                    &mut sched_params,
                );
                payload[0x0c] = sched_params[0];
                st
            }

            vgpu_func::CTRL_GPU_GET_INFO_V2
            | vgpu_func::CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN
            | vgpu_func::CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX
            | vgpu_func::CTRL_PREEMPT
            | vgpu_func::CTRL_GPU_PROMOTE_CTX
            | vgpu_func::CTRL_GPU_INITIALIZE_CTX
            | vgpu_func::CTRL_GPU_EVICT_CTX
            | vgpu_func::CTRL_FB_GET_INFO_V2
            | vgpu_func::CTRL_GR_GET_CTX_BUFFER_INFO
            | vgpu_func::CTRL_KGR_GET_CTX_BUFFER_PTES
            | vgpu_func::CTRL_FB_GET_FS_INFO
            | vgpu_func::CTRL_GRMGR_GET_GR_FS_INFO
            | vgpu_func::CTRL_GET_CE_PCE_MASK
            | vgpu_func::CTRL_GET_ZBC_CLEAR_TABLE
            | vgpu_func::CTRL_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK
            | vgpu_func::CTRL_MC_SERVICE_INTERRUPTS
            | vgpu_func::CTRL_VASPACE_COPY_SERVER_RESERVED_PDES
            | vgpu_func::CTRL_DMA_SET_DEFAULT_VASPACE
            | vgpu_func::CTRL_STOP_CHANNEL
            | vgpu_func::CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB => {
                // Standard `rpc_ctrl_*` wire layout: +0x00 hClient, +0x04 hObject, +0x08 ctrlParams[]
                if payload.len() < 8 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_object = rd_u32(payload, 0x04);
                let cmd = match rpc.function {
                    vgpu_func::CTRL_GPU_GET_INFO_V2 => CTRL_CMD_GPU_GET_INFO_V2,
                    vgpu_func::CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN => {
                        CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
                    }
                    vgpu_func::CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX => {
                        CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX
                    }
                    vgpu_func::CTRL_PREEMPT => CTRL_CMD_TSG_PREEMPT,
                    vgpu_func::CTRL_GPU_PROMOTE_CTX => CTRL_CMD_GPU_PROMOTE_CTX,
                    vgpu_func::CTRL_GPU_INITIALIZE_CTX => CTRL_CMD_GPU_INITIALIZE_CTX,
                    vgpu_func::CTRL_GPU_EVICT_CTX => CTRL_CMD_GPU_EVICT_CTX,
                    vgpu_func::CTRL_FB_GET_INFO_V2 => CTRL_CMD_FB_GET_INFO_V2,
                    vgpu_func::CTRL_GR_GET_CTX_BUFFER_INFO => CTRL_CMD_GR_GET_CTX_BUFFER_INFO,
                    vgpu_func::CTRL_KGR_GET_CTX_BUFFER_PTES => CTRL_CMD_KGR_GET_CTX_BUFFER_PTES,
                    vgpu_func::CTRL_FB_GET_FS_INFO => CTRL_CMD_FB_GET_FS_INFO,
                    vgpu_func::CTRL_GRMGR_GET_GR_FS_INFO => CTRL_CMD_GRMGR_GET_GR_FS_INFO,
                    vgpu_func::CTRL_GET_CE_PCE_MASK => CTRL_CMD_CE_GET_CE_PCE_MASK,
                    vgpu_func::CTRL_GET_ZBC_CLEAR_TABLE => CTRL_CMD_GET_ZBC_CLEAR_TABLE,
                    vgpu_func::CTRL_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK => {
                        CTRL_CMD_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK
                    }
                    vgpu_func::CTRL_MC_SERVICE_INTERRUPTS => CTRL_CMD_MC_SERVICE_INTERRUPTS,
                    vgpu_func::CTRL_VASPACE_COPY_SERVER_RESERVED_PDES => {
                        CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES
                    }
                    vgpu_func::CTRL_DMA_SET_DEFAULT_VASPACE => CTRL_CMD_DMA_SET_DEFAULT_VASPACE,
                    vgpu_func::CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB => {
                        CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB
                    }
                    _ => CTRL_CMD_STOP_CHANNEL,
                };
                Self::handle_rm_control(
                    &self.profile,
                    backend,
                    h_client,
                    h_object,
                    cmd,
                    &mut payload[8..],
                )
            }

            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS => {
                // `rpc_ctrl_internal_promote_fault_method_buffers_v1E_07`:
                // +0x00 hClient, +0x04 hObject, +0x08 NVA06C_CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS_PARAMS
                // (`methodBufferMemdesc[2]` 64 B, `bar2Addr[2]` 16 B, `numValidEntries` at +0x50).
                // The host (`ga10x_objects::tsg_alloc`) already allocates and promotes host-DMA-accessible
                // fault method buffers to GSP-RM when `KEPLER_CHANNEL_GROUP_A` (`0xa06c`) is created.
                // Route through `backend.rm_control` with `0xa06c_010a` so the host verifies that
                // `(hClient, hObject)` names a live TSG owned by this VF with promoted method buffers,
                // returning `SUCCESS` for valid targets without re-promoting and rejecting unknown or
                // non-TSG handles.
                if payload.len() < 8 + 0x54 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_object = rd_u32(payload, 0x04);
                let num_entries = rd_u32(payload, 8 + 0x50);
                if num_entries > 2 {
                    return rpc_result::INVALID_ARGUMENT;
                }
                backend.rm_control(
                    h_client,
                    h_object,
                    CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                    &mut payload[8..8 + 0x54],
                )
            }

            vgpu_func::SET_PAGE_DIRECTORY => {
                // `rpc_set_page_directory_v1E_05` (`g_rpc-structures.h:458-464`):
                // +0x00 hClient, +0x04 hDevice, +0x08 pasid, +0x0c pad[4],
                // +0x10 NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS (32 B).
                if payload.len() < 0x30 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                backend.rm_control(
                    h_client,
                    h_device,
                    CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                    &mut payload[0x10..0x30],
                )
            }

            vgpu_func::UNSET_PAGE_DIRECTORY => {
                // `rpc_unset_page_directory_v1E_05` (`g_rpc-structures.h:468-473`):
                // +0x00 hClient, +0x04 hDevice,
                // +0x08 NV0080_CTRL_DMA_UNSET_PAGE_DIRECTORY_PARAMS (8 B).
                if payload.len() < 0x10 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let h_client = rd_u32(payload, 0x00);
                let h_device = rd_u32(payload, 0x04);
                backend.rm_control(
                    h_client,
                    h_device,
                    CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                    &mut payload[0x08..0x10],
                )
            }

            vgpu_func::LOG => rpc_result::SUCCESS,

            vgpu_func::ALLOC_VIDMEM
            | vgpu_func::ALLOC_VIRTMEM
            | vgpu_func::ALLOC_CTX_DMA
            | vgpu_func::DMA_CONTROL
            | vgpu_func::DMA_FILL_PTE_MEM
            | vgpu_func::UPDATE_PDE_2
            | vgpu_func::UPDATE_GPU_PDES
            | vgpu_func::REGISTER_VIRTUAL_EVENT_BUFFER
            | vgpu_func::CTRL_EVENT_BUFFER_UPDATE_GET
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_SUBMIT
            | vgpu_func::CTRL_FIFO_VGPU_SWRUNLIST_CHANNEL_UPDATE => rpc_result::NOT_SUPPORTED,

            vgpu_func::INVALIDATE_TLB => {
                if payload.len() < 12 {
                    return rpc_result::RPC_INVALID_MESSAGE_FORMAT;
                }
                let pdb_gpa = u64::from_le_bytes([
                    payload[0], payload[1], payload[2], payload[3], payload[4], payload[5],
                    payload[6], payload[7],
                ]);
                let reg_val = rd_u32(payload, 8);
                backend.invalidate_tlb(pdb_gpa, reg_val)
            }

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

const SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS: u32 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MockPageDirectoryHold {
    client: u32,
    device: u32,
    vaspace: u32,
    all_channels: bool,
    ch_id: u32,
}

impl MockPageDirectoryHold {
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

/// How [`MockVgpuHostBackend`] models the transport/firmware outcome of a page-directory control,
/// decoupled from the wire `control_status` so pre-publication timeouts, firmware-returned
/// `TIMEOUT`, and post-publication wait failures (timeout or non-timeout) can be tested
/// independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MockPageDirectoryOutcome {
    /// Normal firmware reply: `control_status` is returned directly. Only `NV_ERR_TIMEOUT`
    /// (`0x0000_0065`) is ambiguous and establishes a hold (with no late reply outstanding
    /// because firmware already replied); `SUCCESS` clears any covered hold.
    FirmwareReply,
    /// Received firmware reply that is ambiguous/unusable (e.g. missing RM status header ->
    /// `INVALID_STATE`): ignores `control_status` (including non-`SUCCESS` values) and always
    /// returns `INVALID_STATE`, records a hold, and leaves
    /// `page_directory_reply_outstanding = false` so a covering retry can recover without
    /// waiting for a late reply. Use [`Self::FirmwareReply`] to inject a definite firmware
    /// rejection.
    AmbiguousReceivedReply,
    /// Pre-publication transport failure (e.g. command-queue timeout before submit): returns
    /// `control_status` if non-`SUCCESS` (else `TIMEOUT` `0x65`) without creating a new hold,
    /// clearing an existing hold, or marking a late reply outstanding.
    PrePublicationError,
    /// Post-publication wait failure (timeout or non-timeout wait error): returns
    /// `control_status` if non-`SUCCESS` (else `TIMEOUT` `0x65`), marks the reply
    /// stale/outstanding, and creates a hold regardless of `control_status`.
    PostPublicationWaitFailure,
}

/// Raw engine selector from `NV_CHANNEL_ALLOC_PARAMS` (`+0x30`) or TSG `engineType` (`+0x0c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MockEngineSelector(u32);

/// Resolved PF runlist ID used as the CHID uniqueness key in `MockVgpuHostBackend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MockRunlistId(u32);

impl MockEngineSelector {
    const fn effective(self, tsg_engine: Option<Self>) -> Self {
        match self.0 {
            0 => match tsg_engine {
                Some(e) => e,
                None => Self(1),
            },
            _ => self,
        }
    }
}

/// A live channel tracked by `MockVgpuHostBackend` (64-slot capacity per GFID matching PF
/// `VF_CHANNELS_PER_GFID`), storing both its device and optional TSG parent plus runlist/CHIDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MockLiveChannel {
    client: u32,
    device: u32,
    tsg: u32,
    handle: u32,
    runlist: MockRunlistId,
    phys_chid: u32,
    guest_chid: u32,
}

/// Pure-Rust in-memory mock backend for unit testing the complete vGPU protocol offline.
pub struct MockVgpuHostBackend {
    pub guest_mem: [u8; 32 * 1024],
    pub fb_mem: [u8; 32 * 1024],
    pub base_gpa: u64,
    pub irqs_injected: u32,
    pub alloc_count: u32,
    pub last_alloc_host_class: u32,
    pub last_alloc_params_len: usize,
    pub last_alloc_handles: (u32, u32, u32),
    pub last_alloc_params_head: [u8; 24],
    pub last_alloc_vas_va_base: u64,
    pub last_alloc_dev_va_mode: u32,
    pub alloc_mem_count: u32,
    pub last_alloc_mem_ptes: usize,
    pub last_alloc_mem_first_pfn: u64,
    pub alloc_chan_count: u32,
    pub last_chan_chid: u32,
    pub idle_chan_count: u32,
    pub control_count: u32,
    pub control_publication_error: i32,
    pub page_directory_outcome: MockPageDirectoryOutcome,
    /// Status every control returns.
    control_status: u32,
    publication_pending: bool,
    userd_lost: bool,
    retired_control_publication_invalid_address: bool,
    /// The (client, object) whose FREE retires the pending publication.
    publication_owner: (u32, u32),
    /// Active page-directory hold `(client, device, vaspace, channel scope)`, distinct from
    /// channel `publication_pending`.
    page_directory_hold: Option<MockPageDirectoryHold>,
    /// Whether the staged `SET_PAGE_DIRECTORY` late reply for `page_directory_hold` is still
    /// outstanding (`true`, PF returns `BUSY_RETRY` on covering SET and `-16` on generic
    /// completion) or has arrived (`false`, PF accepts covering SET and returns `-5` on generic
    /// completion until the hold clears).
    pub page_directory_reply_outstanding: bool,
    /// Status a FREE returns; a refused FREE retires nothing, so it leaves a pending publication pending.
    free_status: u32,
    /// A guest read at this address fails, as an unmapped page would.
    fail_read_gpa: Option<u64>,
    /// A guest write at this address fails, as an unmapped page would.
    fail_write_gpa: Option<u64>,
    pub last_control_cmd: u32,
    pub last_control_params_len: usize,
    pub last_sched_params: [u8; 3],
    pub free_count: u32,
    pub unload_count: u32,
    pub dma_map_count: u32,
    pub last_dma_map_kind_override: u32,
    pub dma_unmap_count: u32,
    pub bar_pde_updates: u32,
    pub hw_doorbell_writes: u32,
    pub last_hw_doorbell_val: u32,
    pub hw_read_error: i32,
    pub hw_write_error: i32,
    pub hw_invalidate_pdb: u32,
    pub sysinfo_ext_count: u32,
    /// Live `(client, parent, object, engine)` TSG handles allocated via `KEPLER_CHANNEL_GROUP_A`
    /// (`0xa06c`), matching the PF's `MAX_TRACKED_TSGS` (256) tracking capacity.
    promoted_tsgs: [(u32, u32, u32, MockEngineSelector); crate::gpu_nice::MAX_TRACKED_TSGS],
    /// Live channel handles allocated via `rm_alloc_channel_dma`
    /// (64-slot capacity per GFID matching PF `VF_CHANNELS_PER_GFID`).
    live_channels: [Option<MockLiveChannel>; 64],
    /// Guest clients allocated via `NV01_ROOT` or `NV01_ROOT_CLIENT` (16-slot capacity matching PF).
    registered_clients: [u32; 16],
    /// Explicit PF engine-selector -> runlist topology table (64 entries matching `Ga10xGpu::runlist`).
    /// `None` marks an unavailable engine selector; strict channel allocation rejects unmapped
    /// selectors (and selectors `>= 64`) with `INVALID_STATE` before reserving a CHID.
    engine_runlists: [Option<MockRunlistId>; 64],
    /// VF framebuffer reservation size in bytes used by strict channel instance-backing validation
    /// (defaults to `self.fb_mem.len() as u64`).
    pub fb_limit_bytes: u64,
    /// When set, non-root allocs and controls enforce client registration before dispatch,
    /// matching `vf_session::forward_guest_escape`.
    pub enforce_registered_clients: bool,
    /// When set, `FIFO_UPDATE_CHANNEL_INFO` (`0x2080_1116`) requires the named `(client, channel)`
    /// handle to be live, returning `INVALID_CHANNEL` before latching publication otherwise.
    pub enforce_live_channels: bool,
}

impl MockVgpuHostBackend {
    pub const fn new(base_gpa: u64) -> Self {
        let mut engine_runlists = [None; 64];
        engine_runlists[1] = Some(MockRunlistId(0));
        Self {
            guest_mem: [0u8; 32 * 1024],
            fb_mem: [0u8; 32 * 1024],
            base_gpa,
            irqs_injected: 0,
            alloc_count: 0,
            last_alloc_host_class: 0,
            last_alloc_params_len: 0,
            last_alloc_handles: (0, 0, 0),
            last_alloc_params_head: [0; 24],
            last_alloc_vas_va_base: 0,
            last_alloc_dev_va_mode: 0,
            alloc_mem_count: 0,
            last_alloc_mem_ptes: 0,
            last_alloc_mem_first_pfn: 0,
            alloc_chan_count: 0,
            last_chan_chid: 0,
            idle_chan_count: 0,
            control_count: 0,
            control_publication_error: 0,
            page_directory_outcome: MockPageDirectoryOutcome::FirmwareReply,
            control_status: rpc_result::SUCCESS,
            publication_pending: false,
            userd_lost: false,
            retired_control_publication_invalid_address: false,
            publication_owner: (0, 0),
            page_directory_hold: None,
            page_directory_reply_outstanding: false,
            free_status: rpc_result::SUCCESS,
            fail_read_gpa: None,
            fail_write_gpa: None,
            last_control_cmd: 0,
            last_control_params_len: 0,
            last_sched_params: [0u8; 3],
            free_count: 0,
            unload_count: 0,
            dma_map_count: 0,
            last_dma_map_kind_override: 0,
            dma_unmap_count: 0,
            bar_pde_updates: 0,
            hw_doorbell_writes: 0,
            last_hw_doorbell_val: 0,
            hw_read_error: 0,
            hw_write_error: 0,
            hw_invalidate_pdb: 0,
            sysinfo_ext_count: 0,
            promoted_tsgs: [(0, 0, 0, MockEngineSelector(0)); crate::gpu_nice::MAX_TRACKED_TSGS],
            live_channels: [None; 64],
            registered_clients: [0; 16],
            engine_runlists,
            fb_limit_bytes: 32 * 1024,
            enforce_registered_clients: false,
            enforce_live_channels: false,
        }
    }

    /// Configures the runlist ID for an engine selector (`0..64`) in the strict mock topology.
    pub fn set_engine_runlist(&mut self, engine: usize, runlist: Option<u32>) {
        if let Some(slot) = self.engine_runlists.get_mut(engine) {
            *slot = runlist.map(MockRunlistId);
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
    type SetupResponse = usize;

    fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<usize, i32> {
        self.guest_slice(gpa, len)?;
        Ok((gpa - self.base_gpa) as usize)
    }

    fn finish_setup_response(&mut self, offset: usize, response: Option<&[u8]>) {
        if let Some(response) = response {
            copy_bytes(
                &mut self.guest_mem[offset..offset + response.len()],
                response,
            );
        }
    }

    fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
        if self.fail_read_gpa.is_some_and(|bad| {
            bad.checked_sub(gpa)
                .is_some_and(|off| off < dst.len() as u64)
        }) {
            return Err(-14);
        }
        let src = self.guest_slice(gpa, dst.len())?;
        copy_bytes(dst, src);
        Ok(())
    }

    fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
        if self.fail_write_gpa == Some(gpa) {
            return Err(-14);
        }
        let dst = self.guest_slice_mut(gpa, src.len())?;
        copy_bytes(dst, src);
        Ok(())
    }

    fn read_guest_fbmem(&mut self, bar2_off: u64, dst: &mut [u8]) -> Result<(), i32> {
        let off = bar2_off as usize;
        let end = off.checked_add(dst.len()).ok_or(-14)?;
        if end > self.fb_mem.len() {
            return Err(-14);
        }
        copy_bytes(dst, &self.fb_mem[off..end]);
        Ok(())
    }

    fn write_guest_fbmem(&mut self, bar2_off: u64, src: &[u8]) -> Result<(), i32> {
        let off = bar2_off as usize;
        let end = off.checked_add(src.len()).ok_or(-14)?;
        if end > self.fb_mem.len() {
            return Err(-14);
        }
        copy_bytes(&mut self.fb_mem[off..end], src);
        Ok(())
    }

    fn hw_bar0_read32(&mut self, offset: u64) -> Result<Option<u32>, i32> {
        if self.hw_read_error != 0 {
            return Err(self.hw_read_error);
        }
        Ok(match offset {
            bar0_reg::VF_USERMODE_TIME_0 => Some(0x1234_5678),
            bar0_reg::VF_USERMODE_TIME_1 => Some(0x0000_00ab),
            bar0_reg::VF_USERMODE_ERR_CONT => Some(0x0000_0001),
            bar0_reg::VF_USERMODE_DOORBELL => Some(self.last_hw_doorbell_val),
            bar0_reg::VF_MMU_INVALIDATE_PDB => Some(self.hw_invalidate_pdb),
            _ => None,
        })
    }

    fn hw_bar0_write32(&mut self, offset: u64, val: u32) -> Result<(), i32> {
        if self.hw_write_error != 0 {
            return Err(self.hw_write_error);
        }
        match offset {
            bar0_reg::VF_USERMODE_DOORBELL => {
                self.hw_doorbell_writes = self.hw_doorbell_writes.saturating_add(1);
                self.last_hw_doorbell_val = val;
            }
            bar0_reg::VF_MMU_INVALIDATE_PDB => self.hw_invalidate_pdb = val,
            _ => {}
        }
        Ok(())
    }

    fn inject_irq(&mut self, _vector: u32) {
        self.irqs_injected = self.irqs_injected.saturating_add(1);
    }

    fn set_guest_system_info_ext(
        &mut self,
        _domain: u32,
        _bus: u16,
        _device: u16,
        _grid_build_csp: u32,
        _clk_enum_style: u32,
    ) -> u32 {
        self.sysinfo_ext_count += 1;
        rpc_result::SUCCESS
    }

    fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        host_class: u32,
        params: &mut [u8],
    ) -> u32 {
        self.alloc_count += 1;
        self.last_alloc_host_class = host_class;
        self.last_alloc_params_len = params.len();
        self.last_alloc_handles = (client, parent, object);
        let head = params.len().min(24);
        self.last_alloc_params_head = [0; 24];
        crate::le::idx::copy(&mut self.last_alloc_params_head[..head], &params[..head]);
        if matches!(host_class, rm_class::NV01_ROOT | rm_class::NV01_ROOT_CLIENT) {
            if object != client {
                return crate::rmapi::status::INVALID_OBJECT_HANDLE.0;
            }
            if client != 0 && self.registered_clients.contains(&client) {
                return crate::rmapi::status::INSERT_DUPLICATE_NAME.0;
            }
            if parent != 0 {
                return crate::rmapi::status::OBJECT_NOT_FOUND.0;
            }
            if client == 0 {
                return crate::rmapi::status::INVALID_CLIENT.0;
            }
            if let Some(slot) = self.registered_clients.iter_mut().find(|&&mut c| c == 0) {
                *slot = client;
            } else {
                return crate::rmapi::status::NO_MEMORY.0;
            }
        } else {
            if self.enforce_registered_clients
                && (client == 0 || !self.registered_clients.contains(&client))
            {
                return crate::rmapi::status::INVALID_CLIENT.0;
            }
            if host_class == rm_class::FERMI_VASPACE_A && params.len() >= 56 {
                self.last_alloc_vas_va_base = rd_u64(params, 0x28);
            } else if host_class == rm_class::NV01_DEVICE_0 && params.len() >= 56 {
                self.last_alloc_dev_va_mode = rd_u32(params, 0x30);
            } else if host_class == rm_class::KEPLER_CHANNEL_GROUP_A {
                if object == 0 {
                    return rpc_result::INVALID_ARGUMENT;
                }
                if self
                    .promoted_tsgs
                    .iter()
                    .any(|&(c, _, o, _)| o != 0 && c == client && o == object)
                {
                    return crate::rmapi::status::INSERT_DUPLICATE_NAME.0;
                }
                let engine = MockEngineSelector(if params.len() >= 16 {
                    rd_u32(params, 12)
                } else {
                    0
                });
                if let Some(slot) = self.promoted_tsgs.iter_mut().find(|s| s.2 == 0) {
                    *slot = (client, parent, object, engine);
                } else {
                    return crate::rmapi::status::INVALID_STATE.0;
                }
            }
        }
        rpc_result::SUCCESS
    }

    fn rm_free(&mut self, client: u32, _parent: u32, object: u32) -> u32 {
        self.free_count += 1;
        if self.free_status == rpc_result::SUCCESS {
            let mut retires_publication = self.publication_pending
                && self.publication_owner.0 == client
                && (object == self.publication_owner.1 || object == client);
            for slot in &mut self.live_channels {
                if let Some(ch) = *slot
                    && ch.client == client
                    && (ch.handle == object
                        || ch.device == object
                        || (ch.tsg != 0 && ch.tsg == object)
                        || object == client)
                {
                    if self.publication_pending && self.publication_owner == (ch.client, ch.handle)
                    {
                        retires_publication = true;
                    }
                    *slot = None;
                }
            }
            if retires_publication {
                self.publication_pending = false;
                self.retired_control_publication_invalid_address =
                    core::mem::take(&mut self.userd_lost);
            }
            if self.page_directory_hold.is_some_and(|hold| {
                hold.client == client
                    && (object == client
                        || object == hold.device
                        || (hold.vaspace != 0 && object == hold.vaspace))
            }) {
                self.page_directory_hold = None;
                self.page_directory_reply_outstanding = false;
            }
            for slot in &mut self.promoted_tsgs {
                if slot.2 != 0
                    && slot.0 == client
                    && (slot.2 == object || slot.1 == object || object == client)
                {
                    *slot = (0, 0, 0, MockEngineSelector(0));
                }
            }
            if object == client {
                for slot in &mut self.registered_clients {
                    if *slot == client {
                        *slot = 0;
                    }
                }
            }
        }
        self.free_status
    }

    fn control_publication_pending(&self) -> bool {
        self.publication_pending || self.page_directory_hold.is_some()
    }

    fn channel_publication_pending(&self) -> bool {
        self.publication_pending
    }

    fn complete_control_publication(&mut self) -> Result<(), i32> {
        if self.publication_pending {
            if self.userd_lost {
                return Err(CONTROL_PUBLICATION_INVALID_ADDRESS);
            }
            if self.control_publication_error != 0 {
                if self.control_publication_error == CONTROL_PUBLICATION_INVALID_ADDRESS {
                    self.userd_lost = true;
                }
                return Err(self.control_publication_error);
            }
            self.publication_pending = false;
            self.userd_lost = false;
            self.retired_control_publication_invalid_address = false;
        }
        if self.page_directory_hold.is_some() {
            return Err(if self.page_directory_reply_outstanding {
                -16
            } else {
                -5
            });
        }
        Ok(())
    }

    fn on_session_retire(&mut self, _gfid: u32, _had_unpublished_reply: bool) -> Result<(), i32> {
        self.registered_clients = [0; 16];
        self.promoted_tsgs = [(0, 0, 0, MockEngineSelector(0)); crate::gpu_nice::MAX_TRACKED_TSGS];
        self.live_channels = [None; 64];
        self.publication_pending = false;
        self.userd_lost = false;
        self.retired_control_publication_invalid_address = false;
        self.publication_owner = (0, 0);
        self.page_directory_hold = None;
        self.page_directory_reply_outstanding = false;
        Ok(())
    }

    fn take_retired_control_publication_invalid_address(&mut self) -> bool {
        core::mem::take(&mut self.retired_control_publication_invalid_address)
    }

    fn rm_control(&mut self, client: u32, object: u32, cmd: u32, params: &mut [u8]) -> u32 {
        self.control_count += 1;
        self.last_control_cmd = cmd;
        self.last_control_params_len = params.len();
        if cmd == CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS {
            if self.enforce_registered_clients
                && (client == 0 || !self.registered_clients.contains(&client))
            {
                return crate::rmapi::status::INVALID_CLIENT.0;
            }
            if params.len() < 0x54 {
                return rpc_result::INVALID_PARAM_STRUCT;
            }
            if rd_u32(params, 0x50) > 2 {
                return rpc_result::INVALID_ARGUMENT;
            }
            return if object != 0
                && self
                    .promoted_tsgs
                    .iter()
                    .any(|&(c, _, o, _)| o != 0 && c == client && o == object)
            {
                self.control_status
            } else {
                rpc_result::INVALID_OBJECT_HANDLE
            };
        }
        if matches!(
            cmd,
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY | CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY
        ) {
            if self.enforce_registered_clients
                && (client == 0 || !self.registered_clients.contains(&client))
            {
                return crate::rmapi::status::INVALID_CLIENT.0;
            }
            // The PF completes a pending channel publication before it admits a page-directory
            // recovery control. A failed completion refuses the request with the PF's `rm_status`
            // mapping.
            if self.publication_pending
                && let Err(err) = self.complete_control_publication()
            {
                return match err {
                    -12 => crate::rmapi::status::NO_MEMORY.0,
                    -16 => crate::rmapi::status::BUSY_RETRY.0,
                    -110 => crate::rmapi::status::TIMEOUT.0,
                    _ => crate::rmapi::status::INVALID_STATE.0,
                };
            }
            let (vaspace, all_channels, ch_id) = if cmd == CTRL_CMD_DMA_SET_PAGE_DIRECTORY {
                if params.len() < 32 {
                    if self.page_directory_hold.is_some() {
                        return if self.page_directory_reply_outstanding {
                            crate::rmapi::status::BUSY_RETRY.0
                        } else {
                            crate::rmapi::status::INVALID_STATE.0
                        };
                    }
                    return rpc_result::INVALID_PARAM_STRUCT;
                }
                let all_channels =
                    (rd_u32(params, 0x0c) & SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS) != 0;
                let ch_id = if all_channels {
                    0
                } else {
                    rd_u32(params, 0x14)
                };
                (rd_u32(params, 0x10), all_channels, ch_id)
            } else {
                if params.len() < 8 {
                    if self.page_directory_hold.is_some() {
                        return if self.page_directory_reply_outstanding {
                            crate::rmapi::status::BUSY_RETRY.0
                        } else {
                            crate::rmapi::status::INVALID_STATE.0
                        };
                    }
                    return rpc_result::INVALID_PARAM_STRUCT;
                }
                (rd_u32(params, 0x00), true, 0)
            };
            if let Some(held) = self.page_directory_hold {
                if self.page_directory_reply_outstanding {
                    return crate::rmapi::status::BUSY_RETRY.0;
                }
                if !held.covered_by(client, object, vaspace, all_channels, ch_id) {
                    return crate::rmapi::status::INVALID_STATE.0;
                }
            }
            if cmd == CTRL_CMD_DMA_SET_PAGE_DIRECTORY && (rd_u32(params, 0x0c) & 0x3) == 0 {
                let pdb_gpa = rd_u64(params, 0x00);
                if pdb_gpa
                    .checked_add(0x1000)
                    .is_none_or(|end| end > self.fb_limit_bytes)
                {
                    return crate::rmapi::status::INVALID_ADDRESS.0;
                }
            }
            match self.page_directory_outcome {
                MockPageDirectoryOutcome::PrePublicationError => {
                    return if self.control_status != rpc_result::SUCCESS {
                        self.control_status
                    } else {
                        crate::rmapi::status::TIMEOUT.0
                    };
                }
                MockPageDirectoryOutcome::FirmwareReply => {
                    if self.control_status == rpc_result::SUCCESS {
                        self.page_directory_hold = None;
                        self.page_directory_reply_outstanding = false;
                    } else if self.control_status == 0x0000_0065 {
                        self.page_directory_hold = Some(MockPageDirectoryHold {
                            client,
                            device: object,
                            vaspace,
                            all_channels,
                            ch_id,
                        });
                        self.page_directory_reply_outstanding = false;
                    }
                    return self.control_status;
                }
                MockPageDirectoryOutcome::AmbiguousReceivedReply => {
                    self.page_directory_hold = Some(MockPageDirectoryHold {
                        client,
                        device: object,
                        vaspace,
                        all_channels,
                        ch_id,
                    });
                    self.page_directory_reply_outstanding = false;
                    return crate::rmapi::status::INVALID_STATE.0;
                }
                MockPageDirectoryOutcome::PostPublicationWaitFailure => {
                    self.page_directory_hold = Some(MockPageDirectoryHold {
                        client,
                        device: object,
                        vaspace,
                        all_channels,
                        ch_id,
                    });
                    self.page_directory_reply_outstanding = true;
                    return if self.control_status != rpc_result::SUCCESS {
                        self.control_status
                    } else {
                        crate::rmapi::status::TIMEOUT.0
                    };
                }
            }
        }
        const CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO: u32 = 0x2080_1116;
        if cmd == CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO {
            if self.enforce_registered_clients
                && (client == 0 || !self.registered_clients.contains(&client))
            {
                return crate::rmapi::status::INVALID_CLIENT.0;
            }
            if self.enforce_registered_clients || self.enforce_live_channels {
                if self.enforce_registered_clients && params.len() >= 4 {
                    let ch_client = rd_u32(params, 0);
                    if ch_client != 0 && !self.registered_clients.contains(&ch_client) {
                        return crate::rmapi::status::INVALID_CLIENT.0;
                    }
                }
                if params.len() < 8 {
                    return rpc_result::INVALID_PARAM_STRUCT;
                }
                let (ch_client, ch_handle) = (rd_u32(params, 0), rd_u32(params, 4));
                if self.enforce_live_channels
                    && (ch_client == 0
                        || ch_handle == 0
                        || !self
                            .live_channels
                            .iter()
                            .flatten()
                            .any(|ch| ch.client == ch_client && ch.handle == ch_handle))
                {
                    return crate::rmapi::status::INVALID_CHANNEL.0;
                }
                if self.enforce_registered_clients && ch_client == 0 {
                    return crate::rmapi::status::INVALID_CLIENT.0;
                }
            }
        }
        self.publication_pending = self.control_publication_error != 0;
        self.userd_lost = false;
        self.retired_control_publication_invalid_address = false;
        self.publication_owner = if cmd == CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO && params.len() >= 8 {
            (rd_u32(params, 0), rd_u32(params, 4))
        } else {
            (client, object)
        };
        if cmd == CTRL_CMD_MC_GET_ARCH_INFO && params.len() >= 16 {
            wr_u32(params, 12, 0);
        } else if cmd == CTRL_CMD_CH_GPFIFO_SCHEDULE && params.len() >= 3 {
            self.last_sched_params = [params[0], params[1], params[2]];
        } else if cmd == CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN && params.len() >= 4 {
            wr_u32(params, 0, 0x0002_0007);
        } else if cmd == CTRL_CMD_CE_GET_CE_PCE_MASK && params.len() >= 8 {
            wr_u32(params, 4, 0x0000_000f);
        } else if cmd == CTRL_CMD_GPU_GET_BRAND_CAPS && params.len() >= 4 {
            wr_u32(params, 0, 0x0000_0001);
        } else if params.len() >= 4600 {
            // Mutate bytes past the first 4096-byte record to test fragmented bidirectional replies.
            wr_u32(params, 60, 0xcafe_babe);
            wr_u32(params, 4500, 0xfeed_face);
        } else if params.len() >= 64 {
            // Echo a marker beyond byte 8 to verify RM_API_CONTROL / GSP_RM_ALLOC full frame copies.
            wr_u32(params, 60, 0xcafe_babe);
        }
        self.control_status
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
        kind_override: u32,
        dma_offset: &mut u64,
    ) -> u32 {
        self.dma_map_count += 1;
        self.last_dma_map_kind_override = kind_override;
        if *dma_offset == 0 {
            *dma_offset = 0x1000_0000;
        }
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
        _size: u64,
    ) -> u32 {
        self.dma_unmap_count += 1;
        rpc_result::SUCCESS
    }

    fn rm_alloc_memory(
        &mut self,
        _client: u32,
        _device: u32,
        _memory: u32,
        host_class: u32,
        _flags: u32,
        _pte_adjust: u32,
        _format: u32,
        _length: u64,
        _page_count: u32,
        _page_granularity: u32,
        _numa_node: i32,
        _idr: u32,
        pte_bytes: &[u8],
    ) -> u32 {
        self.alloc_mem_count += 1;
        self.last_alloc_host_class = host_class;
        self.last_alloc_mem_ptes = pte_bytes.len() / 8;
        if pte_bytes.len() >= 8 {
            self.last_alloc_mem_first_pfn = rd_u64(pte_bytes, 0);
        }
        rpc_result::SUCCESS
    }

    fn rm_idle_channels(&mut self, _payload: &[u8]) -> u32 {
        self.idle_chan_count += 1;
        rpc_result::SUCCESS
    }

    fn rm_alloc_channel_dma(
        &mut self,
        client: u32,
        device: u32,
        channel: u32,
        host_class: u32,
        _flags: u32,
        params_v1f_04: &mut [u8],
        chid_out: &mut u32,
    ) -> u32 {
        self.alloc_chan_count += 1;
        self.last_alloc_host_class = host_class;
        if (self.enforce_registered_clients || self.enforce_live_channels) && client == 0 {
            return crate::rmapi::status::INVALID_CLIENT.0;
        }
        if self.enforce_registered_clients && !self.registered_clients.contains(&client) {
            return crate::rmapi::status::INVALID_CLIENT.0;
        }
        if self.enforce_live_channels && channel == 0 {
            return rpc_result::INVALID_ARGUMENT;
        }
        if self.enforce_live_channels && channel == client {
            return crate::rmapi::status::INSERT_DUPLICATE_NAME.0;
        }
        if self.enforce_live_channels && !crate::rmapi::gpu::is_gpfifo_class(host_class) {
            return crate::rmapi::status::INVALID_CLASS.0;
        }
        if self.enforce_live_channels && params_v1f_04.len() < 0xd8 {
            return rpc_result::INVALID_ARGUMENT;
        }
        const VF_TEMPORARY_VAS_HANDLE: u32 = 0x7f00_0001;
        let group = if params_v1f_04.len() >= 0x9c {
            rd_u32(params_v1f_04, 0x98)
        } else {
            0
        };
        let group_or_device = if group != 0 { group } else { device };
        if self.enforce_live_channels {
            if channel != 0
                && self
                    .live_channels
                    .iter()
                    .flatten()
                    .any(|ch| ch.client == client && ch.handle == channel)
            {
                return crate::rmapi::status::INVALID_STATE.0;
            }
            if group_or_device == VF_TEMPORARY_VAS_HANDLE {
                return crate::rmapi::status::INVALID_STATE.0;
            }
            if channel == VF_TEMPORARY_VAS_HANDLE {
                return crate::rmapi::status::INSERT_DUPLICATE_NAME.0;
            }
        }
        let resolved_tsg = self
            .promoted_tsgs
            .iter()
            .find(|&&(c, _, o, _)| o != 0 && c == client && o == group_or_device)
            .copied();
        let tsg = if resolved_tsg.is_some() && group != 0 {
            group
        } else {
            0
        };
        let raw_engine = MockEngineSelector(if params_v1f_04.len() >= 0x34 {
            rd_u32(params_v1f_04, 0x30)
        } else {
            0
        });
        let effective_engine = raw_engine.effective(resolved_tsg.map(|t| t.3));
        const VF_RUNLIST_SLOTS: u32 = 16;
        let runlist = if self.enforce_live_channels {
            let Some(rl) = self
                .engine_runlists
                .get(effective_engine.0 as usize)
                .copied()
                .flatten()
                .filter(|rl| rl.0 < VF_RUNLIST_SLOTS)
            else {
                return crate::rmapi::status::INVALID_STATE.0;
            };
            rl
        } else {
            self.engine_runlists
                .get(effective_engine.0 as usize)
                .copied()
                .flatten()
                .unwrap_or(MockRunlistId(effective_engine.0))
        };
        let (assigned_phys_chid, assigned_chid) = if self.enforce_live_channels {
            const VF_DOORBELL_CHID_MASK: u32 = 0xfff;
            const VF_CHIDS: u32 = 256;
            const VF_CHANNEL_INSTANCE_BYTES: u64 = 0x1000;
            const ADDR_FBMEM: u32 = 2;
            let requested_chid = *chid_out;
            if channel != 0 && !self.live_channels.iter().any(Option::is_none) {
                return crate::rmapi::status::NO_FREE_FIFOS.0;
            }
            if requested_chid != u32::MAX {
                if requested_chid > VF_DOORBELL_CHID_MASK {
                    return rpc_result::INVALID_ARGUMENT;
                }
                if self
                    .live_channels
                    .iter()
                    .flatten()
                    .any(|ch| ch.runlist == runlist && ch.guest_chid == requested_chid)
                {
                    return crate::rmapi::status::INSERT_DUPLICATE_NAME.0;
                }
            }
            let Some(phys_chid) = (0..VF_CHIDS).find(|&cand| {
                (requested_chid != u32::MAX
                    || !self
                        .live_channels
                        .iter()
                        .flatten()
                        .any(|ch| ch.runlist == runlist && ch.guest_chid == cand))
                    && !self.live_channels.iter().flatten().any(|ch| {
                        ch.phys_chid == cand
                            || (ch.phys_chid / 8 == cand / 8 && ch.client != client)
                    })
            }) else {
                return crate::rmapi::status::NO_FREE_FIFOS.0;
            };
            let chid = if requested_chid == u32::MAX {
                phys_chid
            } else {
                requested_chid
            };
            let inst_gpa = rd_u64(params_v1f_04, 0x38);
            let inst_bytes = rd_u64(params_v1f_04, 0x40);
            let inst_aperture = rd_u32(params_v1f_04, 0x48);
            if inst_bytes == 0 {
                return crate::rmapi::status::INVALID_ADDRESS.0;
            }
            if inst_aperture != ADDR_FBMEM {
                return crate::rmapi::status::NOT_SUPPORTED.0;
            }
            let Some(inst_end) = inst_gpa.checked_add(inst_bytes) else {
                return crate::rmapi::status::INVALID_ADDRESS.0;
            };
            if inst_bytes < VF_CHANNEL_INSTANCE_BYTES
                || !inst_gpa.is_multiple_of(VF_CHANNEL_INSTANCE_BYTES)
                || inst_end > self.fb_limit_bytes
            {
                return crate::rmapi::status::INVALID_ADDRESS.0;
            }
            (phys_chid, chid)
        } else {
            (7, 7)
        };
        if channel != 0 {
            if self
                .live_channels
                .iter()
                .flatten()
                .any(|ch| ch.client == client && ch.handle == channel)
            {
                if self.enforce_live_channels {
                    return crate::rmapi::status::INVALID_STATE.0;
                }
            } else if let Some(slot) = self.live_channels.iter_mut().find(|s| s.is_none()) {
                *slot = Some(MockLiveChannel {
                    client,
                    device,
                    tsg,
                    handle: channel,
                    runlist,
                    phys_chid: assigned_phys_chid,
                    guest_chid: assigned_chid,
                });
            } else {
                return crate::rmapi::status::NO_FREE_FIFOS.0;
            }
        }
        *chid_out = assigned_chid;
        self.last_chan_chid = assigned_chid;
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

#[cfg(test)]
mod tests {
    #[test]
    fn narrow_bar0_write_uses_register_byte_enables() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(0);
        session.intr_leaf_pending[0] = 0x0101;
        session
            .bar0_write32_masked(bar0_reg::VF_CPU_INTR_LEAF_BASE, 1, 0xff, &mut backend)
            .unwrap();
        assert_eq!(session.intr_leaf_pending[0], 0x0100);

        session.scratch[0] = 0x1234_abcd;
        session
            .bar0_write32_masked(
                bar0_reg::VF_MAILBOX_SCRATCH_BASE,
                0x5600,
                0xff00,
                &mut backend,
            )
            .unwrap();
        assert_eq!(session.scratch[0], 0x1234_56cd);
    }

    #[test]
    fn narrow_write_to_a_forwarded_register_keeps_the_hardware_bytes_it_does_not_address() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(0);
        backend.hw_invalidate_pdb = 0x1234_5678;
        session
            .bar0_write32_masked(
                bar0_reg::VF_MMU_INVALIDATE_PDB,
                0xab00,
                0xff00,
                &mut backend,
            )
            .unwrap();
        assert_eq!(backend.hw_invalidate_pdb, 0x1234_ab78);
        assert_eq!(session.mmu_invalidate_pdb, 0x1234_ab78);
        assert_eq!(
            session.bar0_read32_with_backend(bar0_reg::VF_MMU_INVALIDATE_PDB, &mut backend),
            Ok(0x1234_ab78)
        );
    }

    #[test]
    fn failed_hardware_bar0_write_leaves_mediated_state_unchanged() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(0);
        backend.hw_write_error = -19;
        assert_eq!(
            session.bar0_write32(bar0_reg::VF_BAR2_BLOCK, 2, &mut backend),
            Err(-19)
        );
        assert_eq!(session.bar2_block, 0);
        session.setup_complete = true;
        assert_eq!(
            session.bar0_write32(bar0_reg::VF_USERMODE_DOORBELL, 7, &mut backend),
            Err(-19)
        );
    }

    use super::*;

    const BASE_GPA: u64 = 0x1000_0000;
    const CTRL_GPA: u64 = BASE_GPA;
    const RESP_GPA: u64 = BASE_GPA + 0x1000;
    const SHM_GPA: u64 = BASE_GPA + 0x2000;
    const EVT_GPA: u64 = BASE_GPA + 0x3000;
    const MSG_GPA: u64 = BASE_GPA + 0x4000;

    fn send_vrpc(
        session: &mut VgpuSession,
        backend: &mut impl VgpuHostBackend,
        req_id: u32,
        seq: u32,
        func_id: u32,
        payload: &[u8],
    ) -> (RpcHeader, [u8; 512]) {
        let mut frame = [0u8; 512];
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

        let mut out_frame = [0u8; 512];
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
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::SET_GUEST_SYSTEM_INFO,
            &guest_system_info(0x30, 0x0c),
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

    fn setup_test_session(session: &mut VgpuSession, backend: &mut MockVgpuHostBackend) {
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
            shared_mem: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(SHM_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(EVT_GPA, VgpuBufSize::Size4K),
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
                backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_encoded as u32,
                backend,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                backend,
            )
            .unwrap();
    }

    fn guest_system_info(major: u32, minor: u32) -> [u8; 16] {
        let mut sysinfo = [0u8; 16];
        wr_u32(&mut sysinfo, 0, major);
        wr_u32(&mut sysinfo, 4, minor);
        sysinfo
    }

    #[test]
    fn an_older_guest_vgx_version_is_refused_with_its_own_version_left_in_the_reply() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(1 << 30, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        for (seq, (major, minor)) in [(0x2b, 0x13), (0x30, 0x0b)].into_iter().enumerate() {
            let (reply, out) = send_vrpc(
                &mut session,
                &mut backend,
                2 + seq as u32,
                1 + seq as u32,
                vgpu_func::SET_GUEST_SYSTEM_INFO,
                &guest_system_info(major, minor),
            );
            assert_eq!(
                (reply.rpc_result, reply.rpc_result_private),
                (rpc_result::NOT_SUPPORTED, rpc_result::NOT_SUPPORTED)
            );
            assert_eq!(
                (
                    rd_u32(&out, RPC_HEADER_BYTES),
                    rd_u32(&out, RPC_HEADER_BYTES + 4)
                ),
                (major, minor)
            );
        }
    }

    #[test]
    fn a_newer_guest_vgx_version_is_answered_with_the_620_version() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(1 << 30, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let (reply, out) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::SET_GUEST_SYSTEM_INFO,
            &guest_system_info(0x31, 0x02),
        );
        assert_eq!(reply.rpc_result, rpc_result::SUCCESS);
        assert_eq!(
            (
                rd_u32(&out, RPC_HEADER_BYTES),
                rd_u32(&out, RPC_HEADER_BYTES + 4)
            ),
            (0x30, 0x0c)
        );
        assert_eq!(
            (session.negotiated_vgx_major, session.negotiated_vgx_minor),
            (0x30, 0x0c)
        );
    }

    #[test]
    fn alloc_event_is_allocated_as_an_rm_notified_event_of_the_guest_object() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let mut event = [0u8; 0x1c];
        wr_u32(&mut event, 0x00, 0xc1d0_0001);
        wr_u32(&mut event, 0x04, 0xc1d0_0002);
        wr_u32(&mut event, 0x08, 0xcafe_0001);
        wr_u32(&mut event, 0x0c, 0x2080_0001);
        wr_u32(&mut event, 0x10, 0x0079_0001);
        wr_u32(&mut event, 0x14, 0x7e);
        wr_u32(&mut event, 0x18, 0x13);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::ALLOC_EVENT,
            &event,
        );

        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_alloc_host_class, 0x7e);
        assert_eq!(
            backend.last_alloc_handles,
            (0xc1d0_0001, 0x2080_0001, 0x0079_0001)
        );
        let p = &backend.last_alloc_params_head;
        assert_eq!(backend.last_alloc_params_len, 24);
        assert_eq!(rd_u32(p, 0x00), 0xc1d0_0002);
        assert_eq!(rd_u32(p, 0x04), 0);
        assert_eq!(rd_u32(p, 0x08), 0x7e);
        assert_eq!(rd_u32(p, 0x0c), 0x13 | NV01_EVENT_CLIENT_RM);
        assert_eq!(rd_u64(p, 0x10), 0);
    }

    #[test]
    fn two_mock_vfs_keep_their_profiles_and_guest_buffers_independent() {
        let mib = 1 << 20;
        let mut a = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(2048 * mib, None));
        let mut b = VgpuSession::new(2, VgpuStaticProfile::ga106_vgpu(4096 * mib, None));
        let mut a_mem = MockVgpuHostBackend::new(BASE_GPA);
        let mut b_mem = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut a, &mut a_mem);
        setup_test_session(&mut b, &mut b_mem);
        assert_eq!(a.profile.vram_bytes, 2048 * mib);
        assert_eq!(b.profile.vram_bytes, 4096 * mib);
        assert_eq!(a.ctrl_buf_gpa, b.ctrl_buf_gpa);

        let unload = [0u8; 8];
        let (reply, _) = send_vrpc(
            &mut a,
            &mut a_mem,
            2,
            1,
            vgpu_func::UNLOADING_GUEST_DRIVER,
            &unload,
        );
        assert_eq!(reply.rpc_result, rpc_result::SUCCESS);
        assert_eq!(a_mem.unload_count, 1);
        assert_eq!(b_mem.unload_count, 0);
        assert!(b.setup_complete);

        let mut a = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(1024 * mib, None));
        setup_test_session(&mut a, &mut a_mem);
        assert_eq!(a.profile.vram_bytes, 1024 * mib);
        assert_eq!(b.profile.vram_bytes, 4096 * mib);
    }

    #[test]
    fn alloc_structs_offsets_and_extended_control_alloc_framing() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. ALLOC_SHARE_DEVICE (32): params at +0x10, repacked into NV0080_ALLOC_PARAMETERS (56B).
        let mut share_dev = [0u8; 0x40];
        wr_u32(&mut share_dev, 0x00, 0xc1d0_0001);
        wr_u32(&mut share_dev, 0x04, 0x0080_0001);
        wr_u32(&mut share_dev, 0x08, rm_class::NV01_DEVICE_0);
        // NV_DEVICE_ALLOCATION_PARAMETERS_v03_00 at +0x10: vaMode at +0x20 (so payload +0x30).
        wr_u32(&mut share_dev, 0x30, 2);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::ALLOC_SHARE_DEVICE,
            &share_dev,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_alloc_host_class, rm_class::NV01_DEVICE_0);
        assert_eq!(backend.last_alloc_params_len, 56);
        assert_eq!(backend.last_alloc_dev_va_mode, 2);

        // 2. ALLOC_SUBDEVICE (19): hClient@0x08, status@0x20.
        let mut subdev = [0u8; 40];
        wr_u32(&mut subdev, 0x00, 0);
        wr_u32(&mut subdev, 0x08, 0xc1d0_0001);
        wr_u32(&mut subdev, 0x0c, 0x0080_0001);
        wr_u32(&mut subdev, 0x10, 0x2080_0001);
        wr_u32(&mut subdev, 0x14, rm_class::NV20_SUBDEVICE_0);
        wr_u32(&mut subdev, 0x20, 0xdead_beef);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            3,
            2,
            vgpu_func::ALLOC_SUBDEVICE,
            &subdev,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_alloc_host_class, rm_class::NV20_SUBDEVICE_0);
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 0x20), rpc_result::SUCCESS);

        // 3. ALLOC_OBJECT (9) for FERMI_VASPACE_A: params at +0x18, repacked to 56B SDK struct.
        let mut obj = [0u8; 24 + 40];
        wr_u32(&mut obj, 0x00, 0xc1d0_0001);
        wr_u32(&mut obj, 0x04, 0x0080_0001);
        wr_u32(&mut obj, 0x08, 0x90f1_0001);
        wr_u32(&mut obj, 0x0c, rm_class::FERMI_VASPACE_A);
        wr_u32(&mut obj, 0x10, 40);
        wr_u64(&mut obj, 24 + 0x18, 0x0000_0001_0000_0000); // vaBase
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            4,
            3,
            vgpu_func::ALLOC_OBJECT,
            &obj,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_alloc_host_class, rm_class::FERMI_VASPACE_A);
        assert_eq!(backend.last_alloc_params_len, 56);
        assert_eq!(backend.last_alloc_vas_va_base, 0x0000_0001_0000_0000);

        // 3b. Register guest client 0xc1d0_0001 before allocating TSG 0xa06c_0001 so the fixture
        // follows PF client-resolution ordering, then ALLOC_OBJECT (9) for KEPLER_CHANNEL_GROUP_A:
        // 12B wire struct repacked to 32B SDK struct.
        assert_eq!(
            backend.rm_alloc(
                0xc1d0_0001,
                0,
                0xc1d0_0001,
                rm_class::NV01_ROOT_CLIENT,
                &mut []
            ),
            rpc_result::SUCCESS
        );
        backend.enforce_registered_clients = true;
        let mut tsg_obj = [0u8; 24 + 12];
        wr_u32(&mut tsg_obj, 0x00, 0xc1d0_0001);
        wr_u32(&mut tsg_obj, 0x04, 0x0080_0001);
        wr_u32(&mut tsg_obj, 0x08, 0xa06c_0001);
        wr_u32(&mut tsg_obj, 0x0c, rm_class::KEPLER_CHANNEL_GROUP_A);
        wr_u32(&mut tsg_obj, 0x10, 12);
        wr_u32(&mut tsg_obj, 24, 0x0000_0011); // hObjectError
        wr_u32(&mut tsg_obj, 24 + 0x04, 0x90f1_0001); // hVASpace
        wr_u32(&mut tsg_obj, 24 + 0x08, 0x0000_0001); // engineType (GR0)
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            40,
            30,
            vgpu_func::ALLOC_OBJECT,
            &tsg_obj,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(
            backend.last_alloc_host_class,
            rm_class::KEPLER_CHANNEL_GROUP_A
        );
        assert_eq!(backend.last_alloc_params_len, 32);
        assert_eq!(rd_u32(&backend.last_alloc_params_head, 0x00), 0x0000_0011);
        assert_eq!(rd_u32(&backend.last_alloc_params_head, 0x04), 0);
        assert_eq!(rd_u32(&backend.last_alloc_params_head, 0x08), 0x90f1_0001);
        assert_eq!(rd_u32(&backend.last_alloc_params_head, 0x0c), 0x0000_0001);

        // 3c. CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS (175) after TSG alloc.
        let mut promote_mthd = [0u8; 8 + 0x58];
        // Unregistered client must be rejected with INVALID_CLIENT before TSG lookup.
        wr_u32(&mut promote_mthd, 0x00, 0xdead);
        wr_u32(&mut promote_mthd, 0x04, 0xbeef);
        wr_u32(&mut promote_mthd, 8 + 0x50, 2); // numValidEntries = 2
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            41,
            31,
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &promote_mthd,
        );
        assert_eq!(h.rpc_result, crate::rmapi::status::INVALID_CLIENT.0);
        assert_eq!(
            backend.last_control_cmd,
            CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS
        );

        // Registered client with unknown / non-TSG target must return INVALID_OBJECT_HANDLE.
        wr_u32(&mut promote_mthd, 0x00, 0xc1d0_0001);
        wr_u32(&mut promote_mthd, 0x04, 0xbeef);
        wr_u32(&mut promote_mthd, 8 + 0x50, 2); // numValidEntries = 2
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            415,
            315,
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &promote_mthd,
        );
        assert_eq!(h.rpc_result, rpc_result::INVALID_OBJECT_HANDLE);
        assert_eq!(
            backend.last_control_cmd,
            CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS
        );

        // Live allocated TSG with promoted host-owned buffers succeeds.
        wr_u32(&mut promote_mthd, 0x00, 0xc1d0_0001);
        wr_u32(&mut promote_mthd, 0x04, 0xa06c_0001);
        wr_u32(&mut promote_mthd, 8 + 0x50, 2); // numValidEntries = 2
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            42,
            32,
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &promote_mthd,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        wr_u32(&mut promote_mthd, 8 + 0x50, 3); // invalid numValidEntries
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            43,
            33,
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &promote_mthd,
        );
        assert_eq!(h.rpc_result, rpc_result::INVALID_ARGUMENT);

        // 4. RM_API_CONTROL (204): fixed rpc.length = 72, real params at payload+0x20 (> 8 bytes!).
        let mut frame = [0u8; 256];
        let hdr = RpcHeader::request(vgpu_func::RM_API_CONTROL, 40, 4, 1);
        hdr.encode(&mut frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut frame, RPC_HEADER_BYTES + 0x04, 0x2080_0001);
        wr_u32(&mut frame, RPC_HEADER_BYTES + 0x08, 0x2080_9999);
        wr_u32(&mut frame, RPC_HEADER_BYTES + 0x18, 64); // paramsSize = 64
        wr_u32(&mut frame, RPC_HEADER_BYTES + 0x1c, 0xffff_ffff);
        backend
            .write_guest_mem(MSG_GPA, &frame[..RPC_HEADER_BYTES + 0x20 + 64])
            .unwrap();
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 5);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        assert_eq!(backend.last_control_params_len, 64);
        let mut out_buf = [0u8; 256];
        backend
            .read_guest_mem(MSG_GPA, &mut out_buf[..RPC_HEADER_BYTES + 0x20 + 64])
            .unwrap();
        assert_eq!(
            rd_u32(&out_buf, RPC_HEADER_BYTES + 0x1c),
            rpc_result::SUCCESS
        );
        assert_eq!(rd_u32(&out_buf, RPC_HEADER_BYTES + 0x20 + 60), 0xcafe_babe);

        // 5. GSP_RM_ALLOC (103): fixed rpc.length = 64, real paramsSize = 48 at payload+0x20.
        let mut gsp_alloc = [0u8; 256];
        let hdr = RpcHeader::request(vgpu_func::GSP_RM_ALLOC, 32, 5, 1);
        hdr.encode(&mut gsp_alloc[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut gsp_alloc, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut gsp_alloc, RPC_HEADER_BYTES + 0x04, 0x0080_0001);
        wr_u32(&mut gsp_alloc, RPC_HEADER_BYTES + 0x08, 0xc997_0001);
        wr_u32(&mut gsp_alloc, RPC_HEADER_BYTES + 0x0c, rm_class::ADA_A);
        wr_u32(&mut gsp_alloc, RPC_HEADER_BYTES + 0x14, 48);
        backend
            .write_guest_mem(MSG_GPA, &gsp_alloc[..RPC_HEADER_BYTES + 0x20 + 48])
            .unwrap();
        wr_u32(&mut req_id, 0, 6);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        assert_eq!(backend.last_alloc_host_class, rm_class::AMPERE_B);
        assert_eq!(backend.last_alloc_params_len, 48);

        // 6. UNMAP_MEMORY_DMA (15): status written at +0x28.
        let mut unmap = [0u8; 48];
        wr_u32(&mut unmap, 0x00, 0xc1d0_0001);
        wr_u64(&mut unmap, 0x20, 0x2000);
        wr_u32(&mut unmap, 0x28, 0xdead_beef);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            7,
            6,
            vgpu_func::UNMAP_MEMORY_DMA,
            &unmap,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.dma_unmap_count, 1);
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 0x28), rpc_result::SUCCESS);

        // 7. CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB (155) -> RM control 0x20801118 (24B params).
        let mut zombie = [0u8; 8 + 24];
        wr_u32(&mut zombie, 0x00, 0xc1d0_0001);
        wr_u32(&mut zombie, 0x04, 0x2080_0001);
        wr_u64(&mut zombie, 0x08, 0x0010_0000); // base
        wr_u64(&mut zombie, 0x10, 0x1000); // size
        wr_u32(&mut zombie, 0x18, 2); // ADDR_FBMEM
        wr_u32(&mut zombie, 0x1c, 1); // UNCACHED
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            8,
            7,
            vgpu_func::CTRL_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB,
            &zombie,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(
            backend.last_control_cmd,
            CTRL_CMD_FIFO_SETUP_VF_ZOMBIE_SUBCTX_PDB
        );
        assert_eq!(backend.last_control_params_len, 24);
    }

    #[test]
    fn continuation_record_reassembles_large_alloc_memory() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 600 PTEs -> payload = 0x40 + 600*8 = 4864 bytes -> total = 32 + 4864 = 4896 (> 4096).
        let pte_count = 600usize;
        let total_len = RPC_HEADER_BYTES + 0x40 + pte_count * 8;
        let mut full = [0u8; 5120];
        let p_hdr = RpcHeader::request(
            vgpu_func::ALLOC_MEMORY,
            (total_len - RPC_HEADER_BYTES) as u32,
            10,
            1,
        );
        p_hdr.encode(&mut full[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut full, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x04, 0x0080_0001);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x08, 0x0040_0001);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x0c, 0x0040);
        wr_u64(
            &mut full,
            RPC_HEADER_BYTES + 0x20,
            (pte_count as u64) * 4096,
        );
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x28, pte_count as u32);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x38, (pte_count as u32) << 16);
        for i in 0..pte_count {
            wr_u64(
                &mut full,
                RPC_HEADER_BYTES + 0x40 + i * 8,
                0x1000 + i as u64,
            );
        }

        // Packet 0: first 4096 bytes with rpc.length = 4096.
        let mut pkt0 = [0u8; 4096];
        pkt0.copy_from_slice(&full[..4096]);
        let mut pkt0_hdr = p_hdr;
        pkt0_hdr.length = 4096;
        pkt0_hdr.encode(&mut pkt0[..RPC_HEADER_BYTES]).unwrap();
        backend.write_guest_mem(MSG_GPA, &pkt0).unwrap();
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 20);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        // Not dispatched yet: responseId must still be 1 (from setup).
        assert_eq!(backend.alloc_mem_count, 0);
        let mut resp_id = [0u8; 4];
        backend.read_guest_mem(RESP_GPA, &mut resp_id).unwrap();
        assert_eq!(rd_u32(&resp_id, 0), 1);

        // Packet 1: CONTINUATION_RECORD with remaining 800 bytes.
        let rem = total_len - 4096;
        let mut pkt1 = [0u8; 1024];
        let c_hdr = RpcHeader::request(vgpu_func::CONTINUATION_RECORD, rem as u32, 11, 1);
        c_hdr.encode(&mut pkt1[..RPC_HEADER_BYTES]).unwrap();
        pkt1[RPC_HEADER_BYTES..RPC_HEADER_BYTES + rem].copy_from_slice(&full[4096..total_len]);
        backend
            .write_guest_mem(MSG_GPA, &pkt1[..RPC_HEADER_BYTES + rem])
            .unwrap();
        wr_u32(&mut req_id, 0, 21);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();

        assert_eq!(backend.alloc_mem_count, 1);
        assert_eq!(backend.last_alloc_mem_ptes, pte_count);
        assert_eq!(backend.last_alloc_mem_first_pfn, 0x1000);
        backend.read_guest_mem(RESP_GPA, &mut resp_id).unwrap();
        assert_eq!(rd_u32(&resp_id, 0), 21);
        assert_ne!(
            session.intr_leaf_pending[VF_CPU_DOORBELL_LEAF] & VF_CPU_DOORBELL_BIT,
            0
        );
    }

    #[test]
    fn fbmem_shared_event_buffers_and_dma_control_and_usermode_doorbell() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);

        // Setup with sharedMem and eventBuf in ADDR_FBMEM (aperture=2).
        let fb_shared_addr =
            0x1000_0000u64 | 0x1 | (2u64 << 1) | ((VgpuBufSize::Size8K as u64) << 3);
        let fb_event_addr =
            0x1001_0000u64 | 0x1 | (2u64 << 1) | ((VgpuBufSize::Size4K as u64) << 3);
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
            shared_mem: VgpuGspBufAddr {
                raw_addr: fb_shared_addr,
                bar2_offset: 0x1000,
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: fb_event_addr,
                bar2_offset: 0x3000,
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

        assert_eq!(session.shared_mem_aperture, VgpuBufAperture::Fbmem);
        assert_eq!(session.shared_mem_bar2_offset, 0x1000);
        assert_eq!(session.event_buf_aperture, VgpuBufAperture::Fbmem);
        assert_eq!(session.event_buf_bar2_offset, 0x3000);

        // Write to FBMEM sharedMem and inject an event into FBMEM eventBuf.
        session
            .write_shared_mem_at(&mut backend, 0x90, &[0x03, 0, 0, 0])
            .unwrap();
        let mut pstate_read = [0u8; 4];
        backend.read_guest_fbmem(0x1090, &mut pstate_read).unwrap();
        assert_eq!(pstate_read, [0x03, 0, 0, 0]);

        let evt = VgpuEventBufEntry {
            h_client: 0xc1d0_0001,
            h_object: 0x2080_0001,
            notify_index: 1,
            flags: (4u32 << 16) | 1,
            status: 0,
            ..VgpuEventBufEntry::default()
        };
        session.inject_vgpu_event(&evt, &mut backend).unwrap();
        assert_eq!(session.put_event_buf, 1);
        let mut raw_evt = [0u8; VgpuEventBufEntry::WIRE_BYTES];
        backend.read_guest_fbmem(0x3000, &mut raw_evt).unwrap();
        assert_eq!(VgpuEventBufEntry::decode(&raw_evt).unwrap(), evt);

        // Verify VF_USERMODE_DOORBELL (0x30090) & 0x30080..0x30094 forwarding.
        session
            .bar0_write32(bar0_reg::VF_USERMODE_DOORBELL, 0x0002_0007, &mut backend)
            .unwrap();
        assert_eq!(backend.hw_doorbell_writes, 1);
        assert_eq!(backend.last_hw_doorbell_val, 0x0002_0007);
        assert_eq!(
            session.bar0_read32_with_backend(bar0_reg::VF_USERMODE_TIME_0, &mut backend),
            Ok(0x1234_5678)
        );
        backend.hw_read_error = -5;
        assert_eq!(
            session.bar0_read32_with_backend(bar0_reg::VF_USERMODE_TIME_0, &mut backend),
            Err(-5)
        );
        backend.hw_read_error = 0;
        assert_eq!(
            session
                .bar0_read32_with_backend(bar0_reg::VF_USERMODE_DOORBELL, &mut backend)
                .unwrap(),
            0x0002_0007
        );

        // Verify SET_GUEST_SYSTEM_INFO_EXT (64) & rpcDmaControl_wrapper commands (210, 186, 121, 97, 209, 142, 144, 145).
        let mut ext = [0u8; 0x110];
        wr_u32(&mut ext, 0x100, 0x0001);
        ext[0x104] = 0x07;
        ext[0x106] = 0x04;
        wr_u32(&mut ext, 0x10c, 1);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::SET_GUEST_SYSTEM_INFO_EXT,
            &ext,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.sysinfo_ext_count, 1);
        assert_eq!(session.guest_clk_domain_enum_style, 1);

        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            3,
            2,
            vgpu_func::GET_BRAND_CAPS,
            &[0u8; 4],
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES), 1);

        let mut token_req = [0u8; 12];
        wr_u32(&mut token_req, 0, 0xc1d0_0001);
        wr_u32(&mut token_req, 4, 0xc56f_0001);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            4,
            3,
            vgpu_func::CTRL_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &token_req,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 8), 0x0002_0007);

        let mut sched_req = [0u8; 16];
        wr_u32(&mut sched_req, 0, 0xc1d0_0001);
        wr_u32(&mut sched_req, 4, 0xc56f_0001);
        wr_u32(&mut sched_req, 8, CTRL_CMD_CH_GPFIFO_SCHEDULE);
        sched_req[12] = 1;
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            5,
            4,
            vgpu_func::CTRL_GPFIFO_SCHEDULE,
            &sched_req,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_CH_GPFIFO_SCHEDULE);

        let mut chan_req = [0u8; 0xf4];
        wr_u32(&mut chan_req, 0x00, 0xc1d0_0001);
        wr_u32(&mut chan_req, 0x04, 0x0080_0001);
        wr_u32(&mut chan_req, 0x08, 0xc86f_0001);
        wr_u32(&mut chan_req, 0x0c, rm_class::HOPPER_CHANNEL_GPFIFO_A);
        let (h, out) = send_vrpc(
            &mut session,
            &mut backend,
            6,
            5,
            vgpu_func::ALLOC_CHANNEL_DMA,
            &chan_req,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(
            backend.last_alloc_host_class,
            rm_class::AMPERE_CHANNEL_GPFIFO_A
        );
        assert_eq!(rd_u32(&out, RPC_HEADER_BYTES + 0xf0), 7);
    }

    #[test]
    fn event_ring_geometry_full_check_cursor_atomicity_and_buffer_bounds() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);

        // Configure 128 KiB event buffer, 4 KiB shared memory; raw ring still caps at 102 entries.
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
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            shared_mem: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(SHM_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(BASE_GPA + 0x5000, VgpuBufSize::Size128K),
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

        // Accessor bounds: ending exactly at 4096 succeeds; crossing 4096 fails.
        let mut b1 = [0u8; 1];
        assert!(session
            .read_shared_mem_at(&mut backend, 4095, &mut b1)
            .is_ok());
        let mut b2 = [0u8; 2];
        assert_eq!(
            session.read_shared_mem_at(&mut backend, 4095, &mut b2),
            Err(-22)
        );
        assert_eq!(
            session.write_shared_mem_at(&mut backend, 4095, &b2),
            Err(-22)
        );

        // Enqueue 101 events (slots 0..=100, PUT=101) while guest GET=0 -> 102nd fails with -EAGAIN.
        let evt = VgpuEventBufEntry {
            h_client: 1,
            h_object: 2,
            ..VgpuEventBufEntry::default()
        };
        for expected_put in 1..VGPU_RAW_EVENT_RING_MAX_ENTRIES {
            session.inject_vgpu_event(&evt, &mut backend).unwrap();
            assert_eq!(session.put_event_buf, expected_put);
        }
        assert_eq!(session.inject_vgpu_event(&evt, &mut backend), Err(-11));
        assert_eq!(session.put_event_buf, VGPU_RAW_EVENT_RING_MAX_ENTRIES - 1);

        // Once guest advances GET to 1, PUT wraps 101 -> 0 cleanly (never 102!).
        let mut get_one = [0u8; 4];
        wr_u32(&mut get_one, 0, 1);
        backend.write_guest_mem(CTRL_GPA + 0x48, &get_one).unwrap();
        session.inject_vgpu_event(&evt, &mut backend).unwrap();
        assert_eq!(session.put_event_buf, 0);

        // Negotiated 4 KiB msgBuf rejects frames > 4096 bytes instead of truncating.
        let mut hdr_bytes = [0u8; RPC_HEADER_BYTES];
        let mut big_hdr = RpcHeader::request(vgpu_func::NOP, 4128 - RPC_HEADER_BYTES as u32, 1, 1);
        big_hdr.length = 4128;
        big_hdr.encode(&mut hdr_bytes).unwrap();
        backend.write_guest_mem(MSG_GPA, &hdr_bytes).unwrap();
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 2);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        backend.read_guest_mem(MSG_GPA, &mut hdr_bytes).unwrap();
        assert_eq!(
            RpcHeader::decode(&hdr_bytes).unwrap().rpc_result,
            rpc_result::RPC_INVALID_MESSAGE_FORMAT
        );
    }

    #[test]
    fn fragmented_bidirectional_control_kind_override_schedule_padding_and_fail_closed_defaults() {
        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. MAP_MEMORY_DMA passes kindOverride at +0x24.
        let mut dma_map = [0u8; 0x38];
        wr_u32(&mut dma_map, 0x00, 0xc1d0_0001);
        wr_u32(&mut dma_map, 0x24, 0x0000_0006); // kindOverride = KIND_GENERIC_MEMORY
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            2,
            1,
            vgpu_func::MAP_MEMORY_DMA,
            &dma_map,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_dma_map_kind_override, 0x06);

        // 2. CTRL_GPFIFO_SCHEDULE ignores nonzero alignment padding at +0x0d/+0x0e.
        let mut sched = [0u8; 16];
        wr_u32(&mut sched, 0, 0xc1d0_0001);
        wr_u32(&mut sched, 4, 0xc56f_0001);
        wr_u32(&mut sched, 8, CTRL_CMD_CH_GPFIFO_SCHEDULE);
        sched[0x0c] = 1;
        sched[0x0d] = 0xaa;
        sched[0x0e] = 0xbb;
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            3,
            2,
            vgpu_func::CTRL_GPFIFO_SCHEDULE,
            &sched,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_sched_params, [1, 0, 0]);

        // 3. SET_PAGE_DIRECTORY / UNSET_PAGE_DIRECTORY forward to 0x0080_1813 / 0x0080_1814.
        let mut set_pd = [0u8; 0x30];
        wr_u32(&mut set_pd, 0x00, 0xc1e0_0001);
        wr_u32(&mut set_pd, 0x04, 0x0080_0001);
        wr_u64(&mut set_pd, 0x10, 0x2000);
        wr_u32(&mut set_pd, 0x18, 4);
        wr_u32(&mut set_pd, 0x1c, 0);
        wr_u32(&mut set_pd, 0x20, 0x90f1_0001);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            4,
            3,
            vgpu_func::SET_PAGE_DIRECTORY,
            &set_pd,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_DMA_SET_PAGE_DIRECTORY);
        assert_eq!(backend.last_control_params_len, 32);

        let mut unset_pd = [0u8; 0x10];
        wr_u32(&mut unset_pd, 0x00, 0xc1e0_0001);
        wr_u32(&mut unset_pd, 0x04, 0x0080_0001);
        wr_u32(&mut unset_pd, 0x08, 0x90f1_0001);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            40,
            39,
            vgpu_func::UNSET_PAGE_DIRECTORY,
            &unset_pd,
        );
        assert_eq!(h.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY);
        assert_eq!(backend.last_control_params_len, 8);

        // Unimplemented state-changing RPCs & default static-data stubs return NOT_SUPPORTED.
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            41,
            40,
            vgpu_func::UPDATE_PDE_2,
            &[0u8; 16],
        );
        assert_eq!(h.rpc_result, rpc_result::NOT_SUPPORTED);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            5,
            4,
            vgpu_func::REGISTER_VIRTUAL_EVENT_BUFFER,
            &[0u8; 16],
        );
        assert_eq!(h.rpc_result, rpc_result::NOT_SUPPORTED);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            6,
            5,
            vgpu_func::GET_STATIC_DATA,
            &[0u8; 16],
        );
        assert_eq!(h.rpc_result, rpc_result::NOT_SUPPORTED);
        let (h, _) = send_vrpc(
            &mut session,
            &mut backend,
            7,
            6,
            vgpu_func::GET_GSP_STATIC_INFO,
            &[0u8; 16],
        );
        assert_eq!(h.rpc_result, rpc_result::NOT_SUPPORTED);

        // 4. Fragmented bidirectional GSP_RM_CONTROL (>4096 bytes) returns output tail past 4096.
        let params_size = 4600usize;
        let total_len = RPC_HEADER_BYTES + 0x28 + params_size;
        let mut full = [0u8; 5120];
        let p_hdr = RpcHeader::request(
            vgpu_func::GSP_RM_CONTROL,
            (total_len - RPC_HEADER_BYTES) as u32,
            20,
            1,
        );
        p_hdr.encode(&mut full[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut full, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x04, 0x2080_0001);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x08, 0x2080_9999);
        wr_u32(&mut full, RPC_HEADER_BYTES + 0x10, params_size as u32);

        let mut pkt0 = [0u8; 4096];
        pkt0.copy_from_slice(&full[..4096]);
        let mut pkt0_hdr = p_hdr;
        pkt0_hdr.length = 4096;
        pkt0_hdr.encode(&mut pkt0[..RPC_HEADER_BYTES]).unwrap();
        backend.write_guest_mem(MSG_GPA, &pkt0).unwrap();
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 30);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();

        // Oversized continuation (rem + 8) is rejected without dispatching.
        let rem = total_len - 4096;
        let mut bad_pkt1 = [0u8; 1024];
        let bad_c_hdr = RpcHeader::request(vgpu_func::CONTINUATION_RECORD, (rem + 8) as u32, 21, 1);
        bad_c_hdr.encode(&mut bad_pkt1[..RPC_HEADER_BYTES]).unwrap();
        backend
            .write_guest_mem(MSG_GPA, &bad_pkt1[..RPC_HEADER_BYTES + rem + 8])
            .unwrap();
        wr_u32(&mut req_id, 0, 31);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let ctrl_before = backend.control_count;
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        assert_eq!(backend.control_count, ctrl_before);
        let mut err_hdr_bytes = [0u8; RPC_HEADER_BYTES];
        backend.read_guest_mem(MSG_GPA, &mut err_hdr_bytes).unwrap();
        assert_eq!(
            RpcHeader::decode(&err_hdr_bytes).unwrap().rpc_result,
            rpc_result::RPC_INVALID_MESSAGE_FORMAT
        );

        // Resend packet 0 + exact-length continuation -> reply contains backend bytes past 4096.
        backend.write_guest_mem(MSG_GPA, &pkt0).unwrap();
        wr_u32(&mut req_id, 0, 32);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();
        let mut pkt1 = [0u8; 1024];
        let c_hdr = RpcHeader::request(vgpu_func::CONTINUATION_RECORD, rem as u32, 21, 1);
        c_hdr.encode(&mut pkt1[..RPC_HEADER_BYTES]).unwrap();
        pkt1[RPC_HEADER_BYTES..RPC_HEADER_BYTES + rem].copy_from_slice(&full[4096..total_len]);
        backend
            .write_guest_mem(MSG_GPA, &pkt1[..RPC_HEADER_BYTES + rem])
            .unwrap();
        wr_u32(&mut req_id, 0, 33);
        backend.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut backend,
            )
            .unwrap();

        let mut reply = [0u8; 5120];
        backend
            .read_guest_mem(MSG_GPA, &mut reply[..total_len])
            .unwrap();
        let reply_hdr = RpcHeader::decode(&reply[..RPC_HEADER_BYTES]).unwrap();
        assert_eq!(reply_hdr.rpc_result, rpc_result::SUCCESS);
        assert_eq!(reply_hdr.length as usize, total_len);
        assert_eq!(rd_u32(&reply, RPC_HEADER_BYTES + 0x28 + 60), 0xcafe_babe);
        assert_eq!(rd_u32(&reply, RPC_HEADER_BYTES + 0x28 + 4500), 0xfeed_face);
    }

    #[test]
    fn a_free_reaches_the_pf_while_a_control_publication_is_pending() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let mut frame = [0; RPC_HEADER_BYTES + 0x28 + 16];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 1, 1)
            .encode(&mut frame[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 8, CTRL_CMD_MC_GET_ARCH_INFO);
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 0x10, 16);
        backend.write_guest_mem(MSG_GPA, &frame).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
            .unwrap();
        backend.control_publication_error = -5;
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));

        let mut control = frame;
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 2, 1)
            .encode(&mut control[..RPC_HEADER_BYTES])
            .unwrap();
        backend.write_guest_mem(MSG_GPA, &control).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &28u32.to_le_bytes())
            .unwrap();
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));
        assert!(session.has_pending_rpc_reply());

        let mut free = [0; RPC_HEADER_BYTES + 16];
        RpcHeader::request(vgpu_func::FREE, 16, 3, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        backend.write_guest_mem(MSG_GPA, &free).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &29u32.to_le_bytes())
            .unwrap();
        assert_eq!(session.service_message_doorbell(&mut backend), Ok(()));
        assert_eq!(backend.free_count, 1);
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 29);
    }

    #[test]
    fn a_free_that_never_reaches_the_pf_leaves_the_publication_fenced_for_the_next_request() {
        for free_payload in [0, 13, VGPU_MAX_RPC_FRAME_BYTES as u32] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            let mut frame = [0; RPC_HEADER_BYTES + 0x28 + 16];
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 1, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut frame[RPC_HEADER_BYTES..], 8, CTRL_CMD_MC_GET_ARCH_INFO);
            wr_u32(&mut frame[RPC_HEADER_BYTES..], 0x10, 16);
            backend.write_guest_mem(MSG_GPA, &frame).unwrap();
            backend
                .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
                .unwrap();
            backend.control_publication_error = -5;
            assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));

            let mut free = [0; RPC_HEADER_BYTES + 13];
            RpcHeader::request(vgpu_func::FREE, free_payload, 2, 1)
                .encode(&mut free[..RPC_HEADER_BYTES])
                .unwrap();
            backend.write_guest_mem(MSG_GPA, &free).unwrap();
            backend
                .write_guest_mem(CTRL_GPA + 4, &28u32.to_le_bytes())
                .unwrap();
            let _ = session.service_message_doorbell(&mut backend);
            assert_eq!(backend.free_count, 0);
            assert!(backend.control_publication_pending());

            let mut control = frame;
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 3, 1)
                .encode(&mut control[..RPC_HEADER_BYTES])
                .unwrap();
            backend.write_guest_mem(MSG_GPA, &control).unwrap();
            backend
                .write_guest_mem(CTRL_GPA + 4, &29u32.to_le_bytes())
                .unwrap();
            assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));
            assert_eq!(backend.control_count, 1);
            assert!(backend.control_publication_pending());
        }
    }

    #[test]
    fn a_request_refused_behind_a_saved_reply_leaves_that_reply_for_its_retry() {
        const LEN: usize = RPC_HEADER_BYTES + 0x28 + 16;
        let control = |request: u32, cmd: u32| {
            let mut frame = [0u8; LEN];
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, request, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut frame[RPC_HEADER_BYTES..], 8, cmd);
            wr_u32(&mut frame[RPC_HEADER_BYTES..], 0x10, 16);
            frame
        };

        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&control(1, CTRL_CMD_MC_GET_ARCH_INFO)),
                27
            ),
            Ok(())
        );
        let mut expected = [0u8; LEN];
        expected.copy_from_slice(backend.guest_slice(MSG_GPA, LEN).unwrap());

        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&control(1, CTRL_CMD_MC_GET_ARCH_INFO)),
                27
            ),
            Err(-5)
        );
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&control(2, 0x2080_0101)),
                28
            ),
            Err(-5)
        );
        let mut short_free = [0xa5u8; LEN];
        RpcHeader::request(vgpu_func::FREE, 13, 3, 1)
            .encode(&mut short_free[..RPC_HEADER_BYTES])
            .unwrap();
        assert_eq!(
            ring(&mut session, &mut backend, Some(&short_free), 29),
            Err(-5)
        );
        assert!(session.has_pending_rpc_reply());

        backend.control_publication_error = 0;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert_eq!(backend.guest_slice(MSG_GPA, LEN).unwrap(), &expected[..]);
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_free_that_fails_or_the_pf_refuses_leaves_the_saved_reply_for_its_retry() {
        const LEN: usize = RPC_HEADER_BYTES + 0x28 + 16;

        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Ok(())
        );
        let mut expected = [0u8; LEN];
        expected.copy_from_slice(backend.guest_slice(MSG_GPA, LEN).unwrap());

        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );

        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        backend.fail_read_gpa = Some(MSG_GPA + RPC_HEADER_BYTES as u64);
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Err(-14));
        assert!(backend.free_count == 0 && session.has_pending_rpc_reply());
        backend.fail_read_gpa = None;

        backend.free_status = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Ok(()));
        assert_eq!(backend.free_count, 1);
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        assert_eq!(
            rd_u32(
                backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap(),
                0x10
            ),
            rpc_result::RPC_INVALID_MESSAGE_FORMAT
        );
        assert!(backend.control_publication_pending() && session.has_pending_rpc_reply());

        backend.control_publication_error = 0;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert_eq!(backend.guest_slice(MSG_GPA, LEN).unwrap(), &expected[..]);
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_free_whose_response_write_fails_is_answered_from_its_record_on_retry() {
        for failing in [MSG_GPA, RESP_GPA] {
            let control = arch_info_control(1);
            let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
            RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
                .encode(&mut free[..RPC_HEADER_BYTES])
                .unwrap();

            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.control_publication_error = -5;
            assert_eq!(
                ring(&mut session, &mut backend, Some(&control), 27),
                Err(-5)
            );

            backend.free_status = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
            backend.write_guest_mem(MSG_GPA, &free).unwrap();
            backend.fail_write_gpa = Some(failing);
            assert_eq!(ring(&mut session, &mut backend, None, 28), Err(-14));
            backend.fail_write_gpa = None;
            assert!(session.has_pending_rpc_reply());
            // A retry of the older CONTROL that still cannot publish leaves the FREE's record alone.
            assert_eq!(ring(&mut session, &mut backend, None, 27), Err(-5));
            // A CONTROL the publication fence refuses in between leaves the FREE's record for its retry.
            let mut refused = control;
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 3, 1)
                .encode(&mut refused[..RPC_HEADER_BYTES])
                .unwrap();
            assert_eq!(
                ring(&mut session, &mut backend, Some(&refused), 29),
                Err(-5)
            );
            backend.write_guest_mem(MSG_GPA, &free).unwrap();
            backend.free_status = rpc_result::SUCCESS;
            assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
            assert_eq!(backend.free_count, 1);
            assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
            assert_eq!(
                rd_u32(
                    backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap(),
                    0x10
                ),
                rpc_result::RPC_INVALID_MESSAGE_FORMAT
            );
            assert!(session.has_pending_rpc_reply());

            backend.control_publication_error = 0;
            assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
            assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
            assert_eq!(backend.control_count, 1);
        }
    }

    fn arch_info_control(seq: u32) -> [u8; RPC_HEADER_BYTES + 0x28 + 16] {
        let mut control = [0u8; RPC_HEADER_BYTES + 0x28 + 16];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, seq, 1)
            .encode(&mut control[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(
            &mut control[RPC_HEADER_BYTES..],
            8,
            CTRL_CMD_MC_GET_ARCH_INFO,
        );
        wr_u32(&mut control[RPC_HEADER_BYTES..], 0x10, 16);
        control
    }

    fn ring(
        session: &mut VgpuSession,
        backend: &mut MockVgpuHostBackend,
        frame: Option<&[u8]>,
        id: u32,
    ) -> Result<(), i32> {
        if let Some(frame) = frame {
            backend.write_guest_mem(MSG_GPA, frame).unwrap();
        }
        backend
            .write_guest_mem(CTRL_GPA + 4, &id.to_le_bytes())
            .unwrap();
        session.service_message_doorbell(backend)
    }

    #[test]
    fn freeing_another_object_leaves_the_control_publication_pending() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );

        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        // Another client frees an object with the same handle as the control's owner.
        wr_u32(&mut free[RPC_HEADER_BYTES..], 0, 7);
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        assert!(backend.control_publication_pending() && session.has_pending_rpc_reply());

        // The publication still cannot complete, so request 27 is not published yet.
        assert_eq!(ring(&mut session, &mut backend, None, 27), Err(-5));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        backend.control_publication_error = 0;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_new_request_that_cannot_be_read_leaves_the_saved_reply_for_its_retry() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );
        backend.control_publication_error = 0;

        // The publication completes and request 28's header is readable, but its payload is not.
        backend.fail_read_gpa = Some(MSG_GPA + RPC_HEADER_BYTES as u64);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(2)), 28),
            Err(-14)
        );
        backend.fail_read_gpa = None;
        assert!(session.has_pending_rpc_reply());

        // Request 27 is still answered from its saved reply, without a second control.
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Ok(())
        );
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        assert_eq!(backend.control_count, 1);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(2)), 28),
            Ok(())
        );
        assert_eq!(backend.control_count, 2);
    }

    #[test]
    fn a_final_continuation_that_cannot_be_read_leaves_the_free_record_for_its_retry() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );

        // FREE 28 runs behind the saved reply, but its responseId cannot be written.
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Err(-14));
        backend.fail_write_gpa = None;
        assert_eq!(backend.free_count, 1);
        backend.control_publication_error = 0;

        // A fragmented CONTROL starts, and its final continuation cannot be read.
        let params_size = 5000usize;
        let first_len = VGPU_MAX_SINGLE_RPC_BYTES;
        let cont_payload_len = RPC_HEADER_BYTES + 0x28 + params_size - first_len;
        let mut first = [0u8; VGPU_MAX_SINGLE_RPC_BYTES];
        RpcHeader::request(
            vgpu_func::GSP_RM_CONTROL,
            (first_len - RPC_HEADER_BYTES) as u32,
            20,
            1,
        )
        .encode(&mut first[..RPC_HEADER_BYTES])
        .unwrap();
        wr_u32(&mut first, RPC_HEADER_BYTES + 8, CTRL_CMD_MC_GET_ARCH_INFO);
        wr_u32(&mut first, RPC_HEADER_BYTES + 0x10, params_size as u32);
        assert_eq!(ring(&mut session, &mut backend, Some(&first), 29), Ok(()));
        let mut last = [0u8; 2048];
        RpcHeader::request(
            vgpu_func::CONTINUATION_RECORD,
            cont_payload_len as u32,
            21,
            1,
        )
        .encode(&mut last[..RPC_HEADER_BYTES])
        .unwrap();
        backend.fail_read_gpa = Some(MSG_GPA + RPC_HEADER_BYTES as u64);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&last[..RPC_HEADER_BYTES + cont_payload_len]),
                30
            ),
            Err(-14)
        );
        backend.fail_read_gpa = None;

        // FREE 28 is still answered from its record, without freeing again.
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        assert_eq!(backend.free_count, 1);
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_free_with_trailing_bytes_behind_a_saved_reply_is_read_whole_and_retires_once() {
        let control = arch_info_control(1);
        let mut free = [0x5au8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES + 100];
        free[RPC_HEADER_BYTES..RPC_HEADER_BYTES + FREE_PARAMS_BYTES].fill(0);
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32 + 100, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.write_guest_mem(MSG_GPA, &control).unwrap();
        backend.control_publication_error = -5;
        backend
            .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
            .unwrap();
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));

        // A tail that cannot be read fails the FREE before anything is freed.
        backend.write_guest_mem(MSG_GPA, &free).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &28u32.to_le_bytes())
            .unwrap();
        backend.fail_read_gpa = Some(MSG_GPA + (RPC_HEADER_BYTES + FREE_PARAMS_BYTES + 60) as u64);
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-14));
        assert_eq!(backend.free_count, 0);
        backend.fail_read_gpa = None;

        // Read whole, it retires the publication with one rm_free and is answered.
        assert_eq!(session.service_message_doorbell(&mut backend), Ok(()));
        assert_eq!(
            (
                backend.free_count,
                rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0)
            ),
            (1, 28)
        );
        assert!(!backend.control_publication_pending() && !session.has_pending_rpc_reply());
        let reply = backend.guest_slice(MSG_GPA, free.len()).unwrap();
        assert_eq!(
            RpcHeader::decode(&reply[..RPC_HEADER_BYTES])
                .unwrap()
                .length as usize,
            free.len()
        );
        assert_eq!(
            &reply[RPC_HEADER_BYTES + FREE_PARAMS_BYTES..],
            &free[RPC_HEADER_BYTES + FREE_PARAMS_BYTES..]
        );
    }

    #[test]
    fn a_failed_control_that_latches_the_publication_is_answered_and_fences_the_next_request() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_STATE;
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-14)
        );
        backend.fail_write_gpa = None;

        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        let reply =
            RpcHeader::decode(backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap()).unwrap();
        assert_eq!(reply.rpc_result, rpc_result::INVALID_STATE);
        assert!(backend.control_publication_pending() && !session.has_pending_rpc_reply());

        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(2)), 28),
            Err(-5)
        );
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_dispatched_free_is_answered_while_an_unrelated_publication_stays_pending() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_STATE;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Ok(())
        );
        assert!(backend.control_publication_pending() && !session.has_pending_rpc_reply());

        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free[RPC_HEADER_BYTES..], 0, 7);
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Ok(()));
        let (id, reply) = answered(&mut backend);
        assert_eq!(
            (id, reply.function, reply.rpc_result),
            (28, vgpu_func::FREE, rpc_result::SUCCESS)
        );
        assert_eq!(backend.free_count, 1);
        assert!(backend.control_publication_pending() && !session.has_pending_rpc_reply());

        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(3)), 29),
            Err(-5)
        );
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn a_padded_free_retry_restores_its_whole_reply_without_freeing_again() {
        let mut free = [0x5au8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES + 100];
        free[RPC_HEADER_BYTES..RPC_HEADER_BYTES + FREE_PARAMS_BYTES].fill(0);
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32 + 100, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );

        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Err(-14));
        backend.fail_write_gpa = None;
        let tail = MSG_GPA + (RPC_HEADER_BYTES + FREE_PARAMS_BYTES + 60) as u64;
        backend.write_guest_mem(tail, &[0xee]).unwrap();

        assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
        assert_eq!(
            (
                backend.free_count,
                rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0)
            ),
            (1, 28)
        );
        let reply = backend.guest_slice(MSG_GPA, free.len()).unwrap();
        assert_eq!(
            &reply[RPC_HEADER_BYTES + FREE_PARAMS_BYTES..],
            &free[RPC_HEADER_BYTES + FREE_PARAMS_BYTES..]
        );
    }

    #[test]
    fn an_unacknowledged_error_reply_leaves_the_saved_reply_for_its_retry() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let control = arch_info_control(1);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&control), 27),
            Err(-5)
        );
        backend.control_publication_error = 0;

        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&[0xee; RPC_HEADER_BYTES]),
                28
            ),
            Err(-14)
        );
        backend.fail_write_gpa = None;

        assert_eq!(ring(&mut session, &mut backend, Some(&control), 27), Ok(()));
        assert_eq!(
            (
                backend.control_count,
                rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0)
            ),
            (1, 27)
        );
        assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);
    }

    fn oversized(function: u32, seq: u32) -> [u8; RPC_HEADER_BYTES] {
        let mut frame = [0u8; RPC_HEADER_BYTES];
        RpcHeader::request(function, VGPU_MAX_RPC_FRAME_BYTES as u32, seq, 1)
            .encode(&mut frame)
            .unwrap();
        frame
    }

    /// An `RM_API_CONTROL` or `GSP_RM_ALLOC` whose outer length is valid but whose embedded `paramsSize` asks for more
    /// than the message buffer: it is refused only once its parameters are read.
    fn bounded_oversized(function: u32, seq: u32) -> [u8; RPC_HEADER_BYTES + 0x20] {
        let mut frame = [0u8; RPC_HEADER_BYTES + 0x20];
        RpcHeader::request(function, 0x20, seq, 1)
            .encode(&mut frame[..RPC_HEADER_BYTES])
            .unwrap();
        let params_size = if function == vgpu_func::RM_API_CONTROL {
            0x18
        } else {
            0x14
        };
        wr_u32(
            &mut frame[RPC_HEADER_BYTES..],
            params_size,
            VGPU_MAX_RPC_FRAME_BYTES as u32,
        );
        frame
    }

    fn answered(backend: &mut MockVgpuHostBackend) -> (u32, RpcHeader) {
        let id = rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0);
        (
            id,
            RpcHeader::decode(backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap()).unwrap(),
        )
    }

    #[test]
    fn every_unacknowledged_error_reply_stays_answerable_by_its_own_request() {
        for newer in [
            [0xee; RPC_HEADER_BYTES],
            oversized(vgpu_func::ALLOC_OBJECT, 6),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.fail_write_gpa = Some(RESP_GPA);
            let older = oversized(vgpu_func::GSP_RM_CONTROL, 5);
            assert_eq!(ring(&mut session, &mut backend, Some(&older), 28), Err(-14));
            assert_eq!(ring(&mut session, &mut backend, Some(&newer), 29), Err(-14));
            backend.fail_write_gpa = None;

            // msgBuf holds 29's error header; the retry of 28 is answered from 28's own entry, not by parsing it.
            assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
            let (id, reply) = answered(&mut backend);
            assert_eq!(
                (id, reply.function, reply.sequence),
                (28, vgpu_func::GSP_RM_CONTROL, 5)
            );
            assert_eq!(reply.rpc_result, rpc_result::RPC_INVALID_MESSAGE_FORMAT);
            assert_eq!(ring(&mut session, &mut backend, None, 29), Ok(()));
            let (id, reply) = answered(&mut backend);
            assert_eq!(
                (id, reply.rpc_result),
                (29, rpc_result::RPC_INVALID_MESSAGE_FORMAT)
            );
            assert!(!session.has_pending_rpc_reply());
            assert_eq!((backend.control_count, session.stats.rpc_errors), (0, 2));
        }
    }

    #[test]
    fn a_short_free_is_refused_unadmitted_and_leaves_a_recorded_free_for_its_retry() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_STATE;
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-14)
        );
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        backend.free_status = rpc_result::INVALID_STATE;
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 28), Err(-14));
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert!(backend.control_publication_pending());

        let mut short = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES - 3];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32 - 3, 3, 1)
            .encode(&mut short[..RPC_HEADER_BYTES])
            .unwrap();
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(ring(&mut session, &mut backend, Some(&short), 29), Err(-14));
        backend.fail_write_gpa = None;

        backend.free_status = rpc_result::SUCCESS;
        assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
        let (id, reply) = answered(&mut backend);
        assert_eq!(
            (id, reply.function, reply.rpc_result),
            (28, vgpu_func::FREE, rpc_result::INVALID_STATE)
        );
        assert_eq!(backend.free_count, 1);
        assert_eq!(ring(&mut session, &mut backend, None, 29), Ok(()));
        let (id, reply) = answered(&mut backend);
        assert_eq!(
            (id, reply.rpc_result),
            (29, rpc_result::RPC_INVALID_MESSAGE_FORMAT)
        );
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(backend.free_count, 1);
    }

    #[test]
    fn short_non_free_payloads_are_refused_unadmitted_preserving_owed_replies() {
        for (function, short_payload_len) in [
            (vgpu_func::ALLOC_ROOT, 7usize),
            (vgpu_func::SET_GUEST_SYSTEM_INFO, 7),
            (vgpu_func::ALLOC_SHARE_DEVICE, 0x0f),
            (vgpu_func::GSP_RM_CONTROL, 0x27),
            (vgpu_func::RM_API_CONTROL, 0x1f),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);

            // Request 27 executes, but its responseId acknowledgement fails so its reply stays owed.
            backend.fail_write_gpa = Some(RESP_GPA);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
                Err(-14)
            );
            let calls_after_27 = backend.control_count;

            // Request 28 has a valid header but a too-short payload, and its error ack also fails.
            let mut short_frame = [0u8; RPC_HEADER_BYTES + 0x28];
            let frame_len = RPC_HEADER_BYTES + short_payload_len;
            RpcHeader::request(function, short_payload_len as u32, 2, 1)
                .encode(&mut short_frame[..RPC_HEADER_BYTES])
                .unwrap();
            assert_eq!(
                ring(
                    &mut session,
                    &mut backend,
                    Some(&short_frame[..frame_len]),
                    28
                ),
                Err(-14)
            );
            backend.fail_write_gpa = None;

            // Reply 27 must still be queued and retrievable on retry without re-dispatching.
            assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
            let (id, reply) = answered(&mut backend);
            assert_eq!((id, reply.rpc_result), (27, rpc_result::SUCCESS));
            assert_eq!(backend.control_count, calls_after_27);

            // Request 28's error reply is also retrievable.
            assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
            let (id, reply) = answered(&mut backend);
            assert_eq!(
                (id, reply.rpc_result),
                (28, rpc_result::RPC_INVALID_MESSAGE_FORMAT)
            );
            assert!(!session.has_pending_rpc_reply());
        }
    }

    #[test]
    fn a_request_whose_reply_the_owed_queue_cannot_keep_is_refused_before_anything_is_written() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.fail_write_gpa = Some(RESP_GPA);
        let ids = 20..20 + RPC_OWED_REPLIES as u32;
        for id in ids.clone() {
            let frame = oversized(vgpu_func::GSP_RM_CONTROL, id);
            assert_eq!(ring(&mut session, &mut backend, Some(&frame), id), Err(-14));
        }
        backend.fail_write_gpa = None;
        let refused = oversized(vgpu_func::ALLOC_OBJECT, 99);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&refused), 99),
            Err(-16)
        );
        assert_eq!(
            backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap(),
            &refused[..]
        );

        for id in ids {
            assert_eq!(ring(&mut session, &mut backend, None, id), Ok(()));
            let (answered_id, reply) = answered(&mut backend);
            assert_eq!((answered_id, reply.sequence), (id, id));
        }
        assert!(!session.has_pending_rpc_reply());
    }

    fn free_of(client: u32, seq: u32) -> [u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES] {
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, seq, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free[RPC_HEADER_BYTES..], 0, client);
        free
    }

    const PTES: usize = 600;
    const FRAGMENTED_BYTES: usize = RPC_HEADER_BYTES + 0x40 + PTES * 8;

    /// An `ALLOC_MEMORY` of `PTES` pages split as `_issuePteDescRpc` sends it: a 4 KiB first frame, then the rest as
    /// one `CONTINUATION_RECORD`.
    fn alloc_memory_fragments(
        seq: u32,
    ) -> ([u8; 4096], [u8; RPC_HEADER_BYTES + FRAGMENTED_BYTES - 4096]) {
        let mut full = [0u8; FRAGMENTED_BYTES];
        let params = &mut full[RPC_HEADER_BYTES..];
        wr_u32(params, 0, 0xc1d0_0001);
        wr_u32(params, 0x04, 0x0080_0001);
        wr_u32(params, 0x08, 0x0040_0001);
        wr_u32(params, 0x0c, 0x0040);
        wr_u64(params, 0x20, PTES as u64 * 4096);
        wr_u32(params, 0x28, PTES as u32);
        wr_u32(params, 0x38, (PTES as u32) << 16);
        for i in 0..PTES {
            wr_u64(params, 0x40 + i * 8, 0x1000 + i as u64);
        }
        let mut first = [0u8; 4096];
        first.copy_from_slice(&full[..4096]);
        RpcHeader::request(
            vgpu_func::ALLOC_MEMORY,
            4096 - RPC_HEADER_BYTES as u32,
            seq,
            1,
        )
        .encode(&mut first[..RPC_HEADER_BYTES])
        .unwrap();
        let mut rest = [0u8; RPC_HEADER_BYTES + FRAGMENTED_BYTES - 4096];
        RpcHeader::request(
            vgpu_func::CONTINUATION_RECORD,
            (FRAGMENTED_BYTES - 4096) as u32,
            seq + 1,
            1,
        )
        .encode(&mut rest[..RPC_HEADER_BYTES])
        .unwrap();
        rest[RPC_HEADER_BYTES..].copy_from_slice(&full[4096..]);
        (first, rest)
    }

    #[test]
    fn a_free_behind_a_pending_publication_takes_the_last_spare_frame() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 27),
            Err(-5)
        );
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_of(7, 2)), 28),
            Err(-14)
        );
        backend.fail_write_gpa = None;
        assert_eq!(session.replies.spare_frames().count(), 1);

        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_of(8, 3)), 29),
            Ok(())
        );
        assert_eq!((backend.free_count, answered(&mut backend).0), (2, 29));
        assert!(backend.control_publication_pending());
        backend.control_publication_error = 0;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Ok(()));
        assert_eq!(
            (
                answered(&mut backend).0,
                backend.control_count,
                backend.free_count
            ),
            (27, 1, 2)
        );
    }

    /// The partly read continuation: its progress and the bytes read so far.
    fn continuation(session: &VgpuSession) -> (bool, usize, usize, u32, u64) {
        let read = &session.frames[session.large_rpc_frame][..session.large_rpc_received];
        let digest = read.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        (
            session.large_rpc_active,
            session.large_rpc_expected,
            session.large_rpc_received,
            session.large_rpc_next_seq,
            if session.large_rpc_active { digest } else { 0 },
        )
    }

    /// A request refused with an error reply the full queue cannot keep (`-16`) leaves a partly read continuation and
    /// its bytes for the remaining record, whether its header fails to decode or its embedded `paramsSize` exceeds the
    /// message buffer once its parameters are read.
    #[test]
    fn an_error_reply_the_full_queue_refuses_leaves_a_partly_read_continuation_to_complete() {
        let refused: [&[u8]; 3] = [
            &[0xee; RPC_HEADER_BYTES],
            &bounded_oversized(vgpu_func::RM_API_CONTROL, 11),
            &bounded_oversized(vgpu_func::GSP_RM_ALLOC, 11),
        ];
        for request in refused {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.fail_write_gpa = Some(RESP_GPA);
            for id in 20..20 + RPC_OWED_REPLIES as u32 {
                assert_eq!(
                    ring(
                        &mut session,
                        &mut backend,
                        Some(&[0xee; RPC_HEADER_BYTES]),
                        id
                    ),
                    Err(-14)
                );
            }
            backend.fail_write_gpa = None;
            let (first, rest) = alloc_memory_fragments(10);
            assert_eq!(ring(&mut session, &mut backend, Some(&first), 30), Ok(()));
            let partly_read = continuation(&session);
            assert!(partly_read.0);

            assert_eq!(
                ring(&mut session, &mut backend, Some(request), 31),
                Err(-16)
            );
            assert_eq!(continuation(&session), partly_read);
            // The guest has the oldest error reply, which frees its entry for the continuation's reply.
            assert_eq!(ring(&mut session, &mut backend, None, 20), Ok(()));
            assert_eq!(answered(&mut backend).0, 20);
            assert_eq!(ring(&mut session, &mut backend, Some(&rest), 32), Ok(()));
            assert_eq!(
                (backend.alloc_mem_count, backend.last_alloc_mem_ptes),
                (1, PTES)
            );
            assert_eq!(answered(&mut backend).0, 32);
        }
    }

    struct Xorshift(u64);

    impl Xorshift {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// Each owed reply as (request id, frame it keeps, whether it is an error reply).
    fn owed(session: &VgpuSession) -> [Option<(u32, Option<usize>, bool)>; RPC_OWED_REPLIES] {
        session.replies.owed.map(|o| {
            o.map(|o| {
                (
                    o.reply.request_id,
                    o.body.frame(),
                    matches!(
                        o.body,
                        ReplyBody::Error(_) | ReplyBody::ShortError | ReplyBody::FrameError(_)
                    ),
                )
            })
        })
    }

    fn dispatched(backend: &MockVgpuHostBackend) -> u32 {
        backend.control_count + backend.free_count + backend.alloc_mem_count
    }

    /// Drives random request sequences (new requests of each kind, retries of owed replies, fragmented requests and
    /// their continuations, refused and failed acknowledgments, publications the PF holds) and checks the owed
    /// replies and the request frames after every doorbell:
    /// 1. the owed replies keep distinct frames, never more than `RPC_FRAMES`, and never the continuation's frame;
    /// 2. a retry of an owed reply is answered from its own entry without dispatching again;
    /// 3. a request refused because no entry or frame is free (`-16`) changes no owed reply, no continuation and no
    ///    acknowledgment;
    /// 4. an owed reply goes only when the guest acknowledges a reply or a newer request is admitted;
    /// 5. a FREE behind a pending publication runs whenever an entry and any frame are free;
    /// 6. a new request with no frame to be read into waits (`-16`), whether or not the publication would fail.
    #[test]
    fn owed_replies_and_request_frames_keep_their_invariants_under_any_request_sequence() {
        let control = arch_info_control(1);
        let (first, rest) = alloc_memory_fragments(10);
        let invalid = [0xee; RPC_HEADER_BYTES];
        let oversized_control = oversized(vgpu_func::GSP_RM_CONTROL, 5);
        let bounded = [
            bounded_oversized(vgpu_func::RM_API_CONTROL, 6),
            bounded_oversized(vgpu_func::GSP_RM_ALLOC, 6),
        ];
        let frees = [free_of(0, 2), free_of(7, 2)];
        let mut ran_free_on_last_frame = false;
        let mut refused_beside_continuation = false;
        let mut bounded_refused_beside_continuation = false;
        let mut waited_beside_failing_publication = false;
        for seed in 1..=1000u64 {
            let mut rng = Xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            let mut replies = [None::<[u8; RPC_HEADER_BYTES]>; 64];
            let mut next_id = 99u32;
            for _ in 0..64 {
                backend.fail_write_gpa = None;
                backend
                    .write_guest_mem(RESP_GPA, &u32::MAX.to_le_bytes())
                    .unwrap();
                backend.fail_write_gpa = (rng.below(2) == 0).then_some(RESP_GPA);
                backend.control_publication_error = if rng.below(3) == 0 { -5 } else { 0 };
                let before = owed(&session);
                let before_continuation = continuation(&session);
                let before_dispatched = dispatched(&backend);
                session.had_abandoned_rpc_reply = false;
                let owed_ids = before.iter().flatten().map(|o| o.0);
                let op = rng.below(8);
                let retry = (op == 6)
                    .then(|| owed_ids.clone().nth(rng.below(4) as usize))
                    .flatten();
                let id = retry.unwrap_or_else(|| {
                    next_id += 1;
                    next_id
                });
                let frame: Option<&[u8]> = match op {
                    0 => Some(&control),
                    1 => Some(&frees[rng.below(2) as usize]),
                    2 => Some(&invalid),
                    3 => Some(&oversized_control),
                    4 => Some(&first),
                    5 => Some(&rest),
                    7 => Some(&bounded[rng.below(2) as usize]),
                    _ => None,
                };
                let free_may_run = op == 1
                    && session.replies.has_room()
                    && session.replies.saved().is_some()
                    && backend.control_publication_pending()
                    && session.replies.spare_frames().next().is_some();
                let last_frame = session.replies.spare_frames().count() == 1;
                let continuation_frame =
                    session.large_rpc_active.then_some(session.large_rpc_frame);
                let exhausted = matches!(op, 0 | 2 | 3 | 7)
                    && session
                        .replies
                        .spare_frames()
                        .all(|f| Some(f) == continuation_frame);
                let failing_publication =
                    backend.control_publication_pending() && backend.control_publication_error != 0;

                let result = ring(&mut session, &mut backend, frame, id);
                let after = owed(&session);
                let acknowledged = rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0) != u32::MAX;
                let redispatched = dispatched(&backend) != before_dispatched;
                let superseded = session.had_abandoned_rpc_reply;
                let header: [u8; RPC_HEADER_BYTES] = backend
                    .guest_slice(MSG_GPA, RPC_HEADER_BYTES)
                    .unwrap()
                    .try_into()
                    .unwrap();

                let frames = after.iter().flatten().filter_map(|o| o.1);
                assert!(frames.clone().count() <= RPC_FRAMES, "seed {seed}");
                for (i, f) in frames.clone().enumerate() {
                    assert!(
                        frames.clone().skip(i + 1).all(|g| g != f),
                        "seed {seed}: frame {f} kept twice"
                    );
                    assert!(
                        !(session.large_rpc_active && f == session.large_rpc_frame),
                        "seed {seed}"
                    );
                }
                if let (Some(retried), Ok(())) = (retry, result) {
                    assert_eq!(
                        rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0),
                        retried,
                        "seed {seed}"
                    );
                    assert!(
                        !redispatched,
                        "seed {seed}: retry of {retried} dispatched again"
                    );
                    if let Some(reply) = replies[(retried - 100) as usize] {
                        assert_eq!(
                            header, reply,
                            "seed {seed}: retry of {retried} not answered from its entry"
                        );
                    }
                }
                if exhausted {
                    assert_eq!(
                        result,
                        Err(-16),
                        "seed {seed}: a request with no frame did not wait"
                    );
                    waited_beside_failing_publication |=
                        failing_publication && session.replies.saved().is_some();
                }
                if result == Err(-16) {
                    assert_eq!(after, before, "seed {seed}");
                    assert_eq!(continuation(&session), before_continuation, "seed {seed}");
                    assert!(!acknowledged, "seed {seed}");
                    refused_beside_continuation |= before_continuation.0;
                    bounded_refused_beside_continuation |= before_continuation.0 && op == 7;
                }
                for gone in before
                    .iter()
                    .flatten()
                    .filter(|o| !after.contains(&Some(**o)))
                {
                    assert!(
                        acknowledged || superseded,
                        "seed {seed}: reply {} dropped unacknowledged",
                        gone.0
                    );
                }
                if free_may_run {
                    assert_eq!(
                        dispatched(&backend),
                        before_dispatched + 1,
                        "seed {seed}: FREE waited"
                    );
                    ran_free_on_last_frame |= last_frame;
                }
                for (rid, _, error) in after
                    .iter()
                    .flatten()
                    .filter(|o| !before.contains(&Some(**o)))
                {
                    if *error || *rid == id && op == 1 {
                        replies[(*rid - 100) as usize] = Some(header);
                    }
                }
            }
        }
        assert_eq!(
            (
                ran_free_on_last_frame,
                refused_beside_continuation,
                bounded_refused_beside_continuation,
                waited_beside_failing_publication
            ),
            (true, true, true, true)
        );
    }

    #[test]
    fn a_recorded_free_outlives_an_unacknowledged_error_reply_to_a_newer_request() {
        let control = arch_info_control(1);
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        for error_reply_first in [false, true] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.write_guest_mem(MSG_GPA, &control).unwrap();
            backend.control_publication_error = -5;
            assert_eq!(ring(&mut session, &mut backend, None, 27), Err(-5));
            backend.write_guest_mem(MSG_GPA, &free).unwrap();
            backend.fail_write_gpa = Some(RESP_GPA);
            assert_eq!(ring(&mut session, &mut backend, None, 28), Err(-14));

            backend
                .write_guest_mem(MSG_GPA, &[0xee; RPC_HEADER_BYTES])
                .unwrap();
            assert_eq!(ring(&mut session, &mut backend, None, 29), Err(-14));
            backend.fail_write_gpa = None;
            if error_reply_first {
                assert_eq!(ring(&mut session, &mut backend, None, 29), Ok(()));
                assert!(!session.has_pending_rpc_reply());
            } else {
                assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
                assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
                assert_eq!(ring(&mut session, &mut backend, None, 29), Ok(()));
            }
            assert_eq!(backend.free_count, 1);
        }
    }

    #[test]
    fn a_recorded_free_awaiting_its_response_id_is_a_pending_reply() {
        let control = arch_info_control(1);
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.write_guest_mem(MSG_GPA, &control).unwrap();
        backend.control_publication_error = -5;
        backend
            .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
            .unwrap();
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));

        // The FREE retires the publication, so the CONTROL reply goes; only the FREE's record is left.
        backend.write_guest_mem(MSG_GPA, &free).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &28u32.to_le_bytes())
            .unwrap();
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-14));
        assert!(!backend.control_publication_pending());
        assert!(session.has_pending_rpc_reply());
        backend.fail_write_gpa = None;
        assert_eq!(session.service_message_doorbell(&mut backend), Ok(()));
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(backend.free_count, 1);
    }

    #[test]
    fn a_free_whose_reply_is_intact_in_an_unwritable_msgbuf_completes_with_its_response_id() {
        let control = arch_info_control(1);
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.write_guest_mem(MSG_GPA, &control).unwrap();
        backend.control_publication_error = -5;
        assert_eq!(ring(&mut session, &mut backend, None, 27), Err(-5));

        backend.write_guest_mem(MSG_GPA, &free).unwrap();
        backend.free_status = rpc_result::RPC_INVALID_MESSAGE_FORMAT;
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(ring(&mut session, &mut backend, None, 28), Err(-14));
        backend.fail_write_gpa = Some(MSG_GPA);
        assert_eq!(ring(&mut session, &mut backend, None, 28), Ok(()));
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 28);
        assert_eq!(backend.free_count, 1);

        // A FREE reply that is not intact in msgBuf is not acknowledged.
        let mut other = free;
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 3, 1)
            .encode(&mut other[..RPC_HEADER_BYTES])
            .unwrap();
        backend.fail_write_gpa = None;
        backend.write_guest_mem(MSG_GPA, &other).unwrap();
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(ring(&mut session, &mut backend, None, 29), Err(-14));
        backend.fail_write_gpa = None;
        backend.write_guest_mem(MSG_GPA, &[0xee; 8]).unwrap();
        backend.fail_write_gpa = Some(MSG_GPA);
        assert_eq!(ring(&mut session, &mut backend, None, 29), Err(-14));
        assert_eq!(backend.free_count, 2);
    }

    #[test]
    fn a_rejected_free_leaves_the_pending_publication_fenced() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let mut frame = [0; RPC_HEADER_BYTES + 0x28 + 16];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 1, 1)
            .encode(&mut frame[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 8, CTRL_CMD_MC_GET_ARCH_INFO);
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 0x10, 16);
        backend.write_guest_mem(MSG_GPA, &frame).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
            .unwrap();
        backend.control_publication_error = -5;
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));

        let mut free = [0; RPC_HEADER_BYTES + 13];
        RpcHeader::request(vgpu_func::FREE, 13, 2, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        backend.write_guest_mem(MSG_GPA, &free).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &28u32.to_le_bytes())
            .unwrap();
        let _ = session.service_message_doorbell(&mut backend);
        assert_eq!(backend.free_count, 0);

        let mut control = frame;
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 3, 1)
            .encode(&mut control[..RPC_HEADER_BYTES])
            .unwrap();
        backend.write_guest_mem(MSG_GPA, &control).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &29u32.to_le_bytes())
            .unwrap();
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn accepted_control_reply_waits_for_hardware_publication_without_replay() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let mut frame = [0; RPC_HEADER_BYTES + 0x28 + 16];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28 + 16, 1, 1)
            .encode(&mut frame[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 8, CTRL_CMD_MC_GET_ARCH_INFO);
        wr_u32(&mut frame[RPC_HEADER_BYTES..], 0x10, 16);
        backend.write_guest_mem(MSG_GPA, &frame).unwrap();
        backend
            .write_guest_mem(CTRL_GPA + 4, &27u32.to_le_bytes())
            .unwrap();

        backend.control_publication_error = -5;
        assert_eq!(session.service_message_doorbell(&mut backend), Err(-5));
        assert!(session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);
        assert_ne!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        assert_eq!(backend.guest_slice(MSG_GPA, frame.len()).unwrap(), frame);

        backend.control_publication_error = 0;
        assert_eq!(session.service_message_doorbell(&mut backend), Ok(()));
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);
        assert_eq!(rd_u32(backend.guest_slice(RESP_GPA, 4).unwrap(), 0), 27);
        let reply =
            RpcHeader::decode(backend.guest_slice(MSG_GPA, RPC_HEADER_BYTES).unwrap()).unwrap();
        assert_eq!(reply.rpc_result, rpc_result::SUCCESS);
    }

    #[test]
    fn ioas_replacement_requires_guest_addresses_to_be_retired() {
        let mut session =
            VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        assert_eq!(session.check_ioas_replacement(), Ok(()));
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 8, &mut backend)
            .unwrap();
        assert_eq!(session.check_ioas_replacement(), Err(-16));

        setup_test_session(&mut session, &mut backend);
        assert_eq!(session.check_ioas_replacement(), Err(-16));
        for register in [
            bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
            bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
        ] {
            session.bar0_write32(register, 0, &mut backend).unwrap();
        }
        assert_eq!(session.check_ioas_replacement(), Err(-16));
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();
        assert_eq!(session.check_ioas_replacement(), Ok(()));
    }

    #[test]
    fn teardown_that_clears_only_valid_leaves_no_stale_address_bits() {
        let mut session =
            VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        let lo = session.ctrl_scratch_raw() as u32;
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, lo & !1, &mut backend)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();
        assert_eq!(session.ctrl_scratch_raw(), 0);
        assert_eq!(session.check_ioas_replacement(), Ok(()));
    }

    #[test]
    fn setup_replaces_pending_ack_for_a_different_request() {
        let mut session =
            VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let stale_resp_gpa = BASE_GPA + 0x6000;
        session.setup_complete = false;
        session.pending_setup = Some(PendingSetup {
            ctrl_gpa: CTRL_GPA,
            resp_gpa: stale_resp_gpa,
            ctrl: VgpuGspCtrlBuf {
                request_id: 99,
                ..VgpuGspCtrlBuf::default()
            },
        });

        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut backend,
            )
            .unwrap();

        let mut stale_resp = [0; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        backend
            .read_guest_mem(stale_resp_gpa, &mut stale_resp)
            .unwrap();
        assert_eq!(stale_resp, [0; VgpuGspResponseBuf::WIRE_HEADER_BYTES]);
        assert_eq!(session.response_buf_gpa, Some(RESP_GPA));
        assert!(session.setup_complete);
        assert!(session.pending_setup.is_none());
    }

    #[test]
    fn setup_replacement_and_teardown_retry_failed_acks() {
        struct FailRespWriteBackend {
            inner: MockVgpuHostBackend,
            fail_write_gpa: Option<u64>,
        }
        impl VgpuHostBackend for FailRespWriteBackend {
            type SetupResponse = usize;

            fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<usize, i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.prepare_setup_response(gpa, len)
            }

            fn finish_setup_response(&mut self, offset: usize, response: Option<&[u8]>) {
                self.inner.finish_setup_response(offset, response);
            }

            fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
                self.inner.read_guest_mem(gpa, dst)
            }
            fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.write_guest_mem(gpa, src)
            }
            fn inject_irq(&mut self, vector: u32) {
                self.inner.inject_irq(vector);
            }
            fn rm_alloc(&mut self, c: u32, p: u32, o: u32, hc: u32, params: &mut [u8]) -> u32 {
                self.inner.rm_alloc(c, p, o, hc, params)
            }
            fn rm_free(&mut self, c: u32, p: u32, o: u32) -> u32 {
                self.inner.rm_free(c, p, o)
            }
            fn rm_control(&mut self, c: u32, o: u32, cmd: u32, params: &mut [u8]) -> u32 {
                self.inner.rm_control(c, o, cmd, params)
            }
            fn control_publication_pending(&self) -> bool {
                self.inner.control_publication_pending()
            }
            fn channel_publication_pending(&self) -> bool {
                self.inner.channel_publication_pending()
            }
            fn complete_control_publication(&mut self) -> Result<(), i32> {
                self.inner.complete_control_publication()
            }
            fn take_retired_control_publication_invalid_address(&mut self) -> bool {
                self.inner
                    .take_retired_control_publication_invalid_address()
            }
            fn rm_dup_object(&mut self, c: u32, p: u32, o: u32, cs: u32, os: u32, f: u32) -> u32 {
                self.inner.rm_dup_object(c, p, o, cs, os, f)
            }
        }

        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut mock = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut mock);
        let handshakes_a = session.stats.setup_handshakes;

        let resp_b_gpa = BASE_GPA + 0x6000;
        let ctrl_b_gpa = BASE_GPA + 0x7000;
        let mut ctrl_b = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 99,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(resp_b_gpa, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut ctrl_b)
        .unwrap();
        mock.write_guest_mem(ctrl_b_gpa, &ctrl_b).unwrap();
        let mut fb = FailRespWriteBackend {
            inner: mock,
            fail_write_gpa: Some(resp_b_gpa),
        };
        let ctrl_b_raw = VgpuGspBufAddr::encode_sysmem(ctrl_b_gpa, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_b_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                ctrl_b_raw as u32,
                &mut fb,
            )
            .unwrap();
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-5)
        );
        assert_eq!(session.response_buf_gpa, Some(RESP_GPA));
        assert_eq!(session.msg_buf_bytes, 128 * 1024);
        assert_eq!(session.stats.setup_handshakes, handshakes_a);
        assert!(session.pending_setup.is_some());
        let (reply, _) = send_vrpc(
            &mut session,
            &mut fb,
            20,
            1,
            vgpu_func::SET_GUEST_SYSTEM_INFO,
            &guest_system_info(VGX_MAJOR_VERSION_NUMBER_620, VGX_MINOR_VERSION_NUMBER_620),
        );
        assert_eq!(reply.rpc_result, rpc_result::SUCCESS);
        assert!(session.setup_complete);
        assert_eq!(session.ctrl_buf_gpa, Some(CTRL_GPA));
        ctrl_b.fill(0);
        wr_u32(&mut ctrl_b, 4, 99);
        fb.inner.write_guest_mem(ctrl_b_gpa, &ctrl_b).unwrap();
        fb.fail_write_gpa = None;
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();
        assert!(session.setup_complete);
        assert!(session.pending_setup.is_none());
        assert_eq!(session.response_buf_gpa, Some(resp_b_gpa));
        assert_eq!(session.stats.setup_handshakes, handshakes_a + 1);
        let mut ack = [0; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        fb.inner.read_guest_mem(resp_b_gpa, &mut ack).unwrap();
        assert_eq!(
            VgpuGspResponseBuf::decode_header(&ack).unwrap().response_id,
            99
        );

        // Teardown with failing response write returns Err and keeps ctrl/resp GPAs for retry.
        let mut ctrl_td = [0u8; 0x80];
        wr_u32(&mut ctrl_td, 4, 77);
        fb.inner.write_guest_mem(ctrl_b_gpa, &ctrl_td).unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 0, &mut fb)
            .unwrap();
        fb.fail_write_gpa = Some(resp_b_gpa);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-5)
        );
        assert_eq!(session.ctrl_buf_gpa, Some(ctrl_b_gpa));
        assert_eq!(session.response_buf_gpa, Some(resp_b_gpa));
        assert!(session.teardown_pending);
        assert!(!session.setup_complete);
        assert_eq!(session.check_ioas_replacement(), Err(-16));
        // While teardown is pending, neither RPC dispatch, event injection, direct shared/event
        // buffer accessors, nor a replacement setup may touch retiring buffers or overwrite
        // pending teardown handshake addresses.
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-19)
        );
        assert_eq!(
            session.inject_vgpu_event(&VgpuEventBufEntry::default(), &mut fb),
            Err(-19)
        );
        let mut scratch_byte = [0u8; 1];
        assert_eq!(
            session.read_shared_mem_at(&mut fb, 0, &mut scratch_byte),
            Err(-19)
        );
        assert_eq!(session.write_shared_mem_at(&mut fb, 0, &[0x5au8]), Err(-19));
        assert_eq!(
            session.read_event_buf_at(&mut fb, 0, &mut scratch_byte),
            Err(-19)
        );
        assert_eq!(session.write_event_buf_at(&mut fb, 0, &[0x5au8]), Err(-19));
        // Mutate requestId on ctrl_b_gpa to 99 while teardown ack is pending and attempt a valid
        // replacement setup -> must fail with -EBUSY (-16), and the subsequent teardown retry
        // must still acknowledge the originally captured requestId=77 (not 99).
        fb.fail_write_gpa = None;
        let mut mutated_req = [0u8; 4];
        wr_u32(&mut mutated_req, 0, 99);
        fb.inner
            .write_guest_mem(ctrl_b_gpa + 4, &mutated_req)
            .unwrap();
        fb.inner.write_guest_mem(CTRL_GPA, &ctrl_b).unwrap();
        let alt_ctrl_raw = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (alt_ctrl_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_LO,
                alt_ctrl_raw as u32,
                &mut fb,
            )
            .unwrap();
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-16)
        );
        assert!(session.teardown_pending);
        assert_eq!(session.ctrl_buf_gpa, Some(ctrl_b_gpa));
        assert_eq!(session.response_buf_gpa, Some(resp_b_gpa));

        // Restore invalid scratch and retry teardown after transient error -> succeeds and
        // writes exact original requestId=77 (ignoring mutated 99), clearing both GPAs.
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();
        assert!(!session.teardown_pending);
        assert_eq!(session.ctrl_buf_gpa, None);
        assert_eq!(session.response_buf_gpa, None);
        let mut rbuf = [0u8; VgpuGspResponseBuf::WIRE_HEADER_BYTES];
        fb.inner.read_guest_mem(resp_b_gpa, &mut rbuf).unwrap();
        assert_eq!(
            VgpuGspResponseBuf::decode_header(&rbuf)
                .unwrap()
                .response_id,
            77
        );

        // Setup must reject overlapping msgBuf and sharedMem/eventBuf ranges in the same aperture.
        let mut overlap_ctrl = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 101,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            shared_mem: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA + 0x1000, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut overlap_ctrl)
        .unwrap();
        fb.inner.write_guest_mem(CTRL_GPA, &overlap_ctrl).unwrap();
        let ctrl_raw = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, ctrl_raw as u32, &mut fb)
            .unwrap();
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-22)
        );
        // Setup must also reject overlapping responseBuf and sysmem eventBuf ranges.
        let mut resp_event_overlap = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 102,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size128K),
                bar2_offset: 0,
            },
            event_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut resp_event_overlap)
        .unwrap();
        fb.inner
            .write_guest_mem(CTRL_GPA, &resp_event_overlap)
            .unwrap();
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-22)
        );
        assert!(!session.setup_complete);
    }

    #[test]
    fn error_ack_retry_publishes_response_id_without_dispatching_reply() {
        struct UnloadCountingBackend {
            inner: MockVgpuHostBackend,
            fail_write_gpa: Option<u64>,
            unload_calls: u32,
        }
        impl VgpuHostBackend for UnloadCountingBackend {
            type SetupResponse = usize;

            fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<usize, i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.prepare_setup_response(gpa, len)
            }

            fn finish_setup_response(&mut self, offset: usize, response: Option<&[u8]>) {
                self.inner.finish_setup_response(offset, response);
            }

            fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
                self.inner.read_guest_mem(gpa, dst)
            }
            fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.write_guest_mem(gpa, src)
            }
            fn inject_irq(&mut self, vector: u32) {
                self.inner.inject_irq(vector);
            }
            fn rm_alloc(&mut self, c: u32, p: u32, o: u32, hc: u32, params: &mut [u8]) -> u32 {
                self.inner.rm_alloc(c, p, o, hc, params)
            }
            fn rm_free(&mut self, c: u32, p: u32, o: u32) -> u32 {
                self.inner.rm_free(c, p, o)
            }
            fn rm_control(&mut self, c: u32, o: u32, cmd: u32, params: &mut [u8]) -> u32 {
                self.inner.rm_control(c, o, cmd, params)
            }
            fn control_publication_pending(&self) -> bool {
                self.inner.control_publication_pending()
            }
            fn channel_publication_pending(&self) -> bool {
                self.inner.channel_publication_pending()
            }
            fn complete_control_publication(&mut self) -> Result<(), i32> {
                self.inner.complete_control_publication()
            }
            fn take_retired_control_publication_invalid_address(&mut self) -> bool {
                self.inner
                    .take_retired_control_publication_invalid_address()
            }
            fn rm_dup_object(&mut self, c: u32, p: u32, o: u32, cs: u32, os: u32, f: u32) -> u32 {
                self.inner.rm_dup_object(c, p, o, cs, os, f)
            }
            fn unloading_guest_driver(&mut self, _in_pm: bool, _gc6: bool, _new_level: u32) -> u32 {
                self.unload_calls += 1;
                rpc_result::SUCCESS
            }
        }

        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut fb = UnloadCountingBackend {
            inner: MockVgpuHostBackend::new(BASE_GPA),
            fail_write_gpa: None,
            unload_calls: 0,
        };
        // Negotiate a 4 KiB msgBuf so a 4,128-byte UNLOADING_GUEST_DRIVER frame is rejected.
        let mut ctrl_buf = [0u8; 0x80];
        VgpuGspCtrlBuf {
            version: VGPU_GSP_CTRL_BUF_V2_VERSION,
            request_id: 1,
            response_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(RESP_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            msg_buf: VgpuGspBufAddr {
                raw_addr: VgpuGspBufAddr::encode_sysmem(MSG_GPA, VgpuBufSize::Size4K),
                bar2_offset: 0,
            },
            ..VgpuGspCtrlBuf::default()
        }
        .encode(&mut ctrl_buf)
        .unwrap();
        fb.write_guest_mem(CTRL_GPA, &ctrl_buf).unwrap();
        let ctrl_raw = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, ctrl_raw as u32, &mut fb)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();

        // Send oversized UNLOADING_GUEST_DRIVER (4,128 B > 4 KiB) with responseId write failing.
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 55);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let mut bad_hdr = [0u8; RPC_HEADER_BYTES];
        RpcHeader::request(vgpu_func::UNLOADING_GUEST_DRIVER, 4128, 9, 1)
            .encode(&mut bad_hdr)
            .unwrap();
        fb.write_guest_mem(MSG_GPA, &bad_hdr).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert_eq!(fb.unload_calls, 0);

        // Retry same request_id=55 after I/O recovers: must publish responseId without
        // dispatching the 32-byte error reply written into msgBuf as an unload request.
        fb.fail_write_gpa = None;
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.unload_calls, 0);
        assert_eq!(session.stats.rpc_errors, 1);
        assert_eq!(
            session.stats.last_rpc_result,
            rpc_result::RPC_INVALID_MESSAGE_FORMAT
        );
        let mut resp_id_out = [0u8; 4];
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 55);

        // A genuinely new request (request_id=56) still runs normal validation and dispatch.
        wr_u32(&mut req_id, 0, 56);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let mut good_hdr = [0u8; RPC_HEADER_BYTES];
        RpcHeader::request(
            vgpu_func::UNLOADING_GUEST_DRIVER,
            RPC_HEADER_BYTES as u32,
            10,
            1,
        )
        .encode(&mut good_hdr)
        .unwrap();
        fb.write_guest_mem(MSG_GPA, &good_hdr).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.unload_calls, 1);
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 56);

        // Separate case: submit a genuinely new request (request_id=58) IMMEDIATELY after
        // request_id=57's error-ack responseId write fails (while pending_rpc_reply is STILL set).
        // Request 58 must clear stale pending state, dispatch exactly once, and publish responseId=58.
        wr_u32(&mut req_id, 0, 57);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.write_guest_mem(MSG_GPA, &bad_hdr).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert!(session.replies.find(57).is_some());
        fb.fail_write_gpa = None;
        wr_u32(&mut req_id, 0, 58);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.write_guest_mem(MSG_GPA, &good_hdr).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.unload_calls, 2);
        assert!(!session.has_pending_rpc_reply());
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 58);
    }

    #[test]
    fn dispatched_rpc_and_continuation_retry_publish_without_redispatching() {
        struct StrictOnceBackend {
            inner: MockVgpuHostBackend,
            fail_write_gpa: Option<u64>,
            free_calls: u32,
            ctrl_calls: u32,
            retire_events: [(u32, bool); 4],
            retire_count: usize,
            fail_retirement: bool,
        }
        impl VgpuHostBackend for StrictOnceBackend {
            type SetupResponse = usize;

            fn prepare_setup_response(&mut self, gpa: u64, len: usize) -> Result<usize, i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.prepare_setup_response(gpa, len)
            }

            fn finish_setup_response(&mut self, offset: usize, response: Option<&[u8]>) {
                self.inner.finish_setup_response(offset, response);
            }

            fn read_guest_mem(&mut self, gpa: u64, dst: &mut [u8]) -> Result<(), i32> {
                self.inner.read_guest_mem(gpa, dst)
            }
            fn write_guest_mem(&mut self, gpa: u64, src: &[u8]) -> Result<(), i32> {
                if self.fail_write_gpa == Some(gpa) {
                    return Err(-5);
                }
                self.inner.write_guest_mem(gpa, src)
            }
            fn inject_irq(&mut self, vector: u32) {
                self.inner.inject_irq(vector);
            }
            fn on_session_retire(
                &mut self,
                gfid: u32,
                had_unpublished_reply: bool,
            ) -> Result<(), i32> {
                if self.fail_retirement {
                    return Err(-16);
                }
                if self.retire_count < self.retire_events.len() {
                    self.retire_events[self.retire_count] = (gfid, had_unpublished_reply);
                    self.retire_count += 1;
                }
                Ok(())
            }
            fn rm_alloc(&mut self, c: u32, p: u32, o: u32, hc: u32, params: &mut [u8]) -> u32 {
                self.inner.rm_alloc(c, p, o, hc, params)
            }
            fn rm_free(&mut self, _c: u32, _p: u32, _o: u32) -> u32 {
                self.free_calls += 1;
                if self.free_calls == 1 {
                    rpc_result::SUCCESS
                } else {
                    // Any duplicate dispatch fails, matching non-idempotent RM FREE.
                    rpc_result::INVALID_STATE
                }
            }
            fn control_publication_pending(&self) -> bool {
                false
            }
            fn complete_control_publication(&mut self) -> Result<(), i32> {
                Ok(())
            }
            fn take_retired_control_publication_invalid_address(&mut self) -> bool {
                false
            }
            fn rm_control(&mut self, _c: u32, _o: u32, _cmd: u32, params: &mut [u8]) -> u32 {
                self.ctrl_calls += 1;
                if self.ctrl_calls != 1 {
                    return rpc_result::INVALID_STATE;
                }
                // Write a sentinel past the 4 KiB boundary in the continuation output buffer.
                if params.len() >= 5000 {
                    wr_u32(params, 4500, 0x1357_9bdf);
                }
                rpc_result::SUCCESS
            }
            fn rm_dup_object(&mut self, c: u32, p: u32, o: u32, cs: u32, os: u32, f: u32) -> u32 {
                self.inner.rm_dup_object(c, p, o, cs, os, f)
            }
        }

        let profile = VgpuStaticProfile::ga106_vgpu(256 * 1024 * 1024, None);
        let mut session = VgpuSession::new(1, profile);
        let mut fb = StrictOnceBackend {
            inner: MockVgpuHostBackend::new(BASE_GPA),
            fail_write_gpa: None,
            free_calls: 0,
            ctrl_calls: 0,
            retire_events: [(0, false); 4],
            retire_count: 0,
            fail_retirement: false,
        };
        let mut ctrl_buf = [0u8; 0x80];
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
        .encode(&mut ctrl_buf)
        .unwrap();
        fb.write_guest_mem(CTRL_GPA, &ctrl_buf).unwrap();
        let ctrl_raw = VgpuGspBufAddr::encode_sysmem(CTRL_GPA, VgpuBufSize::Size4K);
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, ctrl_raw as u32, &mut fb)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();

        // 1. Single-frame FREE RPC: fail responseId write -> retry must NOT call rm_free again.
        let mut req_id = [0u8; 4];
        wr_u32(&mut req_id, 0, 81);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let mut free_frame = [0u8; RPC_HEADER_BYTES + 16];
        RpcHeader::request(vgpu_func::FREE, 16, 1, 1)
            .encode(&mut free_frame[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0xc1d0_0002);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0xc1d0_0003);
        fb.write_guest_mem(MSG_GPA, &free_frame).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert_eq!(fb.free_calls, 1);
        fb.fail_write_gpa = None;
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.free_calls, 1);
        assert_eq!(session.stats.last_rpc_result, rpc_result::SUCCESS);
        let mut resp_id_out = [0u8; 4];
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 81);

        // 2. Completed continuation GSP_RM_CONTROL (> 4 KiB): fail msgBuf reply write first,
        //    then fail responseId write -> retries resume publication and deliver output bytes
        //    past 4096 while calling rm_control strictly once.
        let params_size = 5000usize;
        let total_len = RPC_HEADER_BYTES + 0x28 + params_size;
        let first_len = VGPU_MAX_SINGLE_RPC_BYTES;
        let cont_payload_len = total_len - first_len;

        // First fragment
        wr_u32(&mut req_id, 0, 82);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let mut frag1 = [0u8; VGPU_MAX_SINGLE_RPC_BYTES];
        RpcHeader::request(
            vgpu_func::GSP_RM_CONTROL,
            (first_len - RPC_HEADER_BYTES) as u32,
            20,
            1,
        )
        .encode(&mut frag1[..RPC_HEADER_BYTES])
        .unwrap();
        wr_u32(&mut frag1, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut frag1, RPC_HEADER_BYTES + 4, 0xc1d0_0002);
        wr_u32(&mut frag1, RPC_HEADER_BYTES + 8, 0x2080_9999);
        wr_u32(&mut frag1, RPC_HEADER_BYTES + 0x10, params_size as u32);
        fb.write_guest_mem(MSG_GPA, &frag1).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.ctrl_calls, 0);

        // Final continuation fragment: fail msgBuf reply write first!
        wr_u32(&mut req_id, 0, 83);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        let mut frag2 = [0u8; 2048];
        let frag2_len = RPC_HEADER_BYTES + cont_payload_len;
        RpcHeader::request(
            vgpu_func::CONTINUATION_RECORD,
            cont_payload_len as u32,
            21,
            1,
        )
        .encode(&mut frag2[..RPC_HEADER_BYTES])
        .unwrap();
        fb.write_guest_mem(MSG_GPA, &frag2[..frag2_len]).unwrap();
        fb.fail_write_gpa = Some(MSG_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert_eq!(fb.ctrl_calls, 1);

        // Retry 1: msgBuf succeeds, responseId fails.
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert_eq!(fb.ctrl_calls, 1);

        // Retry 2: even if msgBuf was clobbered while responseId was pending, retry rewrites
        // the saved reply frame before publishing responseId, keeping output past 4096 intact.
        fb.fail_write_gpa = None;
        fb.write_guest_mem(MSG_GPA, &[0xeeu8; 64]).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.ctrl_calls, 1);
        assert_eq!(session.stats.last_rpc_result, rpc_result::SUCCESS);
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 83);
        let mut out_reply = [0u8; 6144];
        fb.read_guest_mem(MSG_GPA, &mut out_reply[..total_len])
            .unwrap();
        let out_hdr = RpcHeader::decode(&out_reply[..RPC_HEADER_BYTES]).unwrap();
        assert_eq!(out_hdr.rpc_result, rpc_result::SUCCESS);
        assert_eq!(
            rd_u32(&out_reply, RPC_HEADER_BYTES + 0x28 + 4500),
            0x1357_9bdf
        );

        // 3. Retiring a session while an RPC reply is still unpublished notifies `on_session_retire`
        //    with `had_unpublished_reply = true` so the backend can reconcile host state.
        wr_u32(&mut req_id, 0, 84);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.write_guest_mem(MSG_GPA, &free_frame).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert!(session.has_pending_rpc_reply());
        fb.fail_write_gpa = None;
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 0, &mut fb)
            .unwrap();
        fb.fail_retirement = true;
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb
            ),
            Err(-16)
        );
        assert!(!session.setup_complete);
        assert_eq!(fb.retire_count, 0);
        assert_eq!(
            session.bar0_write32(bar0_reg::VF_USERMODE_DOORBELL, 7, &mut fb),
            Err(-19)
        );
        wr_u32(&mut req_id, 0, 93);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.fail_retirement = false;
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(fb.retire_count, 1);
        assert_eq!(fb.retire_events[0], (1, true));
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 84);

        // 4. Re-setup session: test readback-verified retry when msgBuf becomes unwritable
        //    after the reply was written (succeeds when intact, fails when mutated), and
        //    test abandoned RPC completion reporting on retirement after a different requestId.
        fb.write_guest_mem(CTRL_GPA, &ctrl_buf).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_SCRATCH_GUEST_RPC_HI,
                (ctrl_raw >> 32) as u32,
                &mut fb,
            )
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, ctrl_raw as u32, &mut fb)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();

        // 4a. Attempt 1 writes reply to msgBuf, fails responseId. Guest mutates msgBuf while
        //     msgBuf writes also fail -> retry must reject ack and keep pending_rpc_reply.
        let prev_free_calls = fb.free_calls;
        wr_u32(&mut req_id, 0, 85);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.write_guest_mem(MSG_GPA, &free_frame).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert_eq!(fb.free_calls, prev_free_calls + 1);
        let mut saved_reply = [0u8; RPC_HEADER_BYTES + 16];
        fb.read_guest_mem(MSG_GPA, &mut saved_reply).unwrap();
        // Corrupt a byte in msgBuf and fail writes to MSG_GPA -> readback mismatch blocks ack.
        fb.fail_write_gpa = None;
        fb.write_guest_mem(MSG_GPA, &[0x99u8; 4]).unwrap();
        fb.fail_write_gpa = Some(MSG_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert!(session.has_pending_rpc_reply());
        // Restore exact saved reply bytes in msgBuf while keeping MSG_GPA unwritable ->
        // bounded readback confirms intact reply and publishes responseId without redispatch.
        fb.fail_write_gpa = None;
        fb.write_guest_mem(MSG_GPA, &saved_reply).unwrap();
        fb.fail_write_gpa = Some(MSG_GPA);
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.free_calls, prev_free_calls + 1);
        assert!(!session.has_pending_rpc_reply());
        fb.read_guest_mem(RESP_GPA, &mut resp_id_out).unwrap();
        assert_eq!(rd_u32(&resp_id_out, 0), 85);

        // 4b. Abandon an unpublished reply by issuing a different requestId that completes
        //     cleanly, then retire session -> `on_session_retire` must still receive `true`.
        wr_u32(&mut req_id, 0, 86);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.fail_write_gpa = None;
        fb.write_guest_mem(MSG_GPA, &free_frame).unwrap();
        fb.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            session.bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            ),
            Err(-5)
        );
        assert!(session.has_pending_rpc_reply());
        // New requestId 87 abandons 86's pending reply and completes normally.
        fb.fail_write_gpa = None;
        wr_u32(&mut req_id, 0, 87);
        fb.write_guest_mem(CTRL_GPA + 4, &req_id).unwrap();
        fb.write_guest_mem(MSG_GPA, &free_frame).unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_MESSAGE,
                &mut fb,
            )
            .unwrap();
        assert!(!session.has_pending_rpc_reply());
        // Teardown must still report `had_unpublished_reply = true` due to abandoned req 86.
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_HI, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(bar0_reg::VF_SCRATCH_GUEST_RPC_LO, 0, &mut fb)
            .unwrap();
        session
            .bar0_write32(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                &mut fb,
            )
            .unwrap();
        assert_eq!(fb.retire_count, 2);
        assert_eq!(fb.retire_events[1], (1, true));
    }

    #[test]
    fn competing_fragmented_first_fragment_returns_ebusy_without_replacing_active_continuation() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // Start a fragmented ALLOC_MEMORY at sequence 10.
        let (first_10, rest_10) = alloc_memory_fragments(10);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&first_10), 100),
            Ok(())
        );
        let active = continuation(&session);
        assert!(active.0);
        assert_eq!(active.3, 11);

        // Send a competing fragmented ALLOC_MEMORY first fragment at sequence 20.
        // Must return -16 without replacing the active continuation record.
        let (first_20, _rest_20) = alloc_memory_fragments(20);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&first_20), 101),
            Err(-16)
        );
        assert_eq!(continuation(&session), active);

        // The original continuation record at sequence 11 still completes cleanly.
        assert_eq!(
            ring(&mut session, &mut backend, Some(&rest_10), 102),
            Ok(())
        );
        assert_eq!(
            (backend.alloc_mem_count, backend.last_alloc_mem_ptes),
            (1, PTES)
        );
        assert_eq!(answered(&mut backend).0, 102);

        // A fully validated non-fragmented replacement request still supersedes an active continuation.
        let (first_30, _rest_30) = alloc_memory_fragments(30);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&first_30), 103),
            Ok(())
        );
        assert!(continuation(&session).0);

        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        let mut hdr = RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 40, 1);
        hdr.rpc_result = rpc_result::RPC_PENDING;
        hdr.rpc_result_private = rpc_result::RPC_PENDING;
        hdr.encode(&mut free_frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x0000_0080);

        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 104),
            Ok(())
        );
        assert!(!continuation(&session).0);
        assert_eq!(backend.free_count, 1);
        assert_eq!(answered(&mut backend).0, 104);
    }

    #[test]
    fn alloc_memory_incomplete_60b_header_is_rejected_without_staging_continuation() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 60-byte (0x3c) ALLOC_MEMORY payload with pte_count = 0 is shorter than the 0x40-byte
        // fixed header and must be rejected instead of staged as a continuation.
        let mut short_alloc = [0u8; RPC_HEADER_BYTES + 0x3c];
        let mut hdr = RpcHeader::request(vgpu_func::ALLOC_MEMORY, 0x3c, 10, 1);
        hdr.rpc_result = rpc_result::RPC_PENDING;
        hdr.rpc_result_private = rpc_result::RPC_PENDING;
        hdr.encode(&mut short_alloc[..RPC_HEADER_BYTES]).unwrap();

        assert_eq!(
            ring(&mut session, &mut backend, Some(&short_alloc), 200),
            Ok(())
        );
        assert!(!continuation(&session).0);
        let (ack_id, resp_hdr) = answered(&mut backend);
        assert_eq!(ack_id, 200);
        assert_eq!(resp_hdr.rpc_result, rpc_result::RPC_INVALID_MESSAGE_FORMAT);

        // A subsequent valid fragmented ALLOC_MEMORY starts cleanly without hitting -16.
        let (first, rest) = alloc_memory_fragments(11);
        assert_eq!(ring(&mut session, &mut backend, Some(&first), 201), Ok(()));
        assert!(continuation(&session).0);
        assert_eq!(ring(&mut session, &mut backend, Some(&rest), 202), Ok(()));
        assert!(!continuation(&session).0);
        assert_eq!(
            (backend.alloc_mem_count, backend.last_alloc_mem_ptes),
            (1, PTES)
        );
    }

    #[test]
    fn malformed_promotion_and_idle_channels_rejected_before_admission_preserving_owed_free_reply()
    {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. Issue a FREE whose responseId acknowledgement fails so its reply stays owed.
        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        let mut hdr = RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 1, 1);
        hdr.rpc_result = rpc_result::RPC_PENDING;
        hdr.rpc_result_private = rpc_result::RPC_PENDING;
        hdr.encode(&mut free_frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x0000_0080);
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 300),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);

        // 2. Send a promotion request with numValidEntries = 3 (> 2); its error ack also fails.
        let mut promo = [0u8; RPC_HEADER_BYTES + 8 + 0x54];
        let mut phdr = RpcHeader::request(
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            (8 + 0x54) as u32,
            2,
            1,
        );
        phdr.rpc_result = rpc_result::RPC_PENDING;
        phdr.rpc_result_private = rpc_result::RPC_PENDING;
        phdr.encode(&mut promo[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut promo, RPC_HEADER_BYTES + 8 + 0x50, 3);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&promo), 301),
            Err(-14)
        );

        // 3. Send a header-only IDLE_CHANNELS (payload_len < 12).
        let mut idle_short = [0u8; RPC_HEADER_BYTES];
        let mut ihdr = RpcHeader::request(vgpu_func::IDLE_CHANNELS, 0, 3, 1);
        ihdr.rpc_result = rpc_result::RPC_PENDING;
        ihdr.rpc_result_private = rpc_result::RPC_PENDING;
        ihdr.encode(&mut idle_short[..RPC_HEADER_BYTES]).unwrap();
        assert_eq!(
            ring(&mut session, &mut backend, Some(&idle_short), 302),
            Err(-14)
        );

        // 4. Send an IDLE_CHANNELS with count = 1 but only 12 payload bytes (0 entries fit).
        let mut idle_bad_count = [0u8; RPC_HEADER_BYTES + 12];
        let mut ihdr2 = RpcHeader::request(vgpu_func::IDLE_CHANNELS, 12, 4, 1);
        ihdr2.rpc_result = rpc_result::RPC_PENDING;
        ihdr2.rpc_result_private = rpc_result::RPC_PENDING;
        ihdr2
            .encode(&mut idle_bad_count[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut idle_bad_count, RPC_HEADER_BYTES + 8, 1);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&idle_bad_count), 303),
            Err(-14)
        );
        backend.fail_write_gpa = None;

        // 5. Resending the original FREE request_id must still hit the owed-reply cache and NOT
        //    re-invoke `backend.rm_free`, and every refused request's error reply is retrievable
        //    with its original function, sequence, and status.
        assert_eq!(ring(&mut session, &mut backend, None, 300), Ok(()));
        assert_eq!(backend.free_count, 1);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.sequence, resp.rpc_result),
            (300, vgpu_func::FREE, 1, rpc_result::SUCCESS)
        );

        for (req_id, expected_fn, expected_seq) in [
            (
                301,
                vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                2,
            ),
            (302, vgpu_func::IDLE_CHANNELS, 3),
            (303, vgpu_func::IDLE_CHANNELS, 4),
        ] {
            assert_eq!(ring(&mut session, &mut backend, None, req_id), Ok(()));
            let (id, resp) = answered(&mut backend);
            assert_eq!(
                (id, resp.function, resp.sequence, resp.rpc_result),
                (
                    req_id,
                    expected_fn,
                    expected_seq,
                    rpc_result::INVALID_ARGUMENT
                )
            );
        }
    }

    #[test]
    fn narrow_writes_to_write_triggered_registers_are_rejected() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        assert!(session.setup_complete);
        let initial_setups = session.stats.setup_handshakes;
        let initial_irqs = session.stats.irqs_injected;
        let initial_doorbell_writes = backend.hw_doorbell_writes;
        backend.hw_write_error = -5;

        // Any sub-dword write to a write-triggered register must be rejected with -EINVAL (-22)
        // before touching the backend or triggering side effects.
        for (reg, val, mask) in [
            (bar0_reg::VF_DOORBELL, 0, 0x0000_ff00),
            (
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                0x0000_00ff,
            ),
            (bar0_reg::VF_CPU_INTR_LEAF_TRIGGER, 0x0000_0100, 0x0000_ff00),
            (bar0_reg::VF_USERMODE_DOORBELL, 0x0000_0001, 0x0000_00ff),
            (bar0_reg::VF_MMU_INVALIDATE, 0x0000_0001, 0x0000_ffff),
            (bar0_reg::VF_L2_SYSMEM_INVALIDATE, 0x0000_0001, 0x0000_00ff),
            (bar0_reg::VF_L2_PEERMEM_INVALIDATE, 0x0000_0001, 0x0000_00ff),
        ] {
            assert_eq!(
                session.bar0_write32_masked(reg, val, mask, &mut backend),
                Err(-22)
            );
        }
        assert!(session.setup_complete);
        assert_eq!(session.stats.setup_handshakes, initial_setups);
        assert_eq!(session.stats.irqs_injected, initial_irqs);
        assert_eq!(backend.hw_doorbell_writes, initial_doorbell_writes);
        backend.hw_write_error = 0;

        // Full 32-bit writes still succeed and trigger normally.
        assert_eq!(
            session.bar0_write32_masked(
                bar0_reg::VF_DOORBELL,
                doorbell_handle::VF_RPC_SETUP,
                u32::MAX,
                &mut backend,
            ),
            Ok(())
        );
        assert_eq!(session.stats.setup_handshakes, initial_setups + 1);

        // Fault-buffer SIZE registers: narrow writes that set SET_DEFAULT (bit 30) are rejected,
        // while narrow writes to ordinary fields and full-width SET_DEFAULT writes succeed.
        for (idx, reg) in [
            (0usize, bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_0),
            (1usize, bar0_reg::VF_MMU_FAULT_BUFFER_SIZE_1),
        ] {
            session.mmu_fault_size[idx] = 0x0000_0040;
            // Narrow write setting bit 30 (SET_DEFAULT) -> rejected with -EINVAL (-22), state unchanged.
            assert_eq!(
                session.bar0_write32_masked(reg, 1 << 30, 0xff00_0000, &mut backend),
                Err(-22)
            );
            assert_eq!(session.mmu_fault_size[idx], 0x0000_0040);
            // Narrow write updating ordinary fields (no SET_DEFAULT) -> allowed.
            assert_eq!(
                session.bar0_write32_masked(reg, 0x0000_0055, 0x0000_00ff, &mut backend),
                Ok(())
            );
            assert_eq!(session.mmu_fault_size[idx], 0x0000_0055);
            // Full-width SET_DEFAULT write -> resets size field to default 0x80.
            assert_eq!(
                session.bar0_write32_masked(reg, (1 << 31) | (1 << 30), u32::MAX, &mut backend),
                Ok(())
            );
            assert_eq!(session.mmu_fault_size[idx], (1 << 31) | 0x80);
        }
    }

    #[test]
    fn owner_free_clearing_latch_preserves_owed_control_error_when_both_acks_fail() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let (h_client, h_ch) = (0xc1d0_0001u32, 0x0000_0042u32);
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_STATE;
        backend.fail_write_gpa = Some(RESP_GPA);

        // 1. CONTROL returns an error while leaving the PF publication latch set, and its
        //    responseId write fails so the error reply stays owed.
        let mut ctrl = [0u8; RPC_HEADER_BYTES + 0x28];
        let mut chdr = RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28, 1, 1);
        chdr.rpc_result = rpc_result::RPC_PENDING;
        chdr.rpc_result_private = rpc_result::RPC_PENDING;
        chdr.encode(&mut ctrl[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut ctrl, RPC_HEADER_BYTES, h_client);
        wr_u32(&mut ctrl, RPC_HEADER_BYTES + 4, h_ch);
        wr_u32(&mut ctrl, RPC_HEADER_BYTES + 8, CTRL_CMD_MC_GET_ARCH_INFO);
        assert_eq!(ring(&mut session, &mut backend, Some(&ctrl), 400), Err(-14));
        assert_eq!(backend.control_count, 1);
        assert!(backend.control_publication_pending());

        // 2. Owner FREE runs behind the saved CONTROL error, clears the publication latch, and
        //    its own responseId write also fails.
        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        let mut fhdr = RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1);
        fhdr.rpc_result = rpc_result::RPC_PENDING;
        fhdr.rpc_result_private = rpc_result::RPC_PENDING;
        fhdr.encode(&mut free_frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, h_client);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, h_client);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, h_ch);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 401),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);
        assert!(!backend.control_publication_pending());

        // 3. Guest retries the CONTROL request_id: must return the recorded CONTROL error
        //    instead of re-reading msgBuf or dispatching again.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 400), Ok(()));
        assert_eq!(backend.control_count, 1);
        let (ack_id, resp_hdr) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp_hdr.rpc_result),
            (400, rpc_result::INVALID_STATE)
        );
    }

    #[test]
    fn truncated_tsg_alloc_object_rejected_before_admission_preserving_owed_reply() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. Create an owed FREE reply by failing responseId write.
        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        let mut fhdr = RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 1, 1);
        fhdr.rpc_result = rpc_result::RPC_PENDING;
        fhdr.rpc_result_private = rpc_result::RPC_PENDING;
        fhdr.encode(&mut free_frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x0000_0080);
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 500),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);

        // 2. Send a truncated KEPLER_CHANNEL_GROUP_A ALLOC_OBJECT declaring 32 param bytes but
        //    supplying only 12 bytes.
        let mut trunc = [0u8; RPC_HEADER_BYTES + 24 + 12];
        let mut ahdr = RpcHeader::request(vgpu_func::ALLOC_OBJECT, 24 + 12, 2, 1);
        ahdr.rpc_result = rpc_result::RPC_PENDING;
        ahdr.rpc_result_private = rpc_result::RPC_PENDING;
        ahdr.encode(&mut trunc[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut trunc, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut trunc, RPC_HEADER_BYTES + 0x04, 0x0000_0080);
        wr_u32(&mut trunc, RPC_HEADER_BYTES + 0x08, 0x0000_0090);
        wr_u32(
            &mut trunc,
            RPC_HEADER_BYTES + 0x0c,
            rm_class::KEPLER_CHANNEL_GROUP_A,
        );
        wr_u32(&mut trunc, RPC_HEADER_BYTES + 0x10, 32); // declares 32, only 12 present
        assert_eq!(
            ring(&mut session, &mut backend, Some(&trunc), 501),
            Err(-14)
        );
        assert_eq!(backend.alloc_count, 0);

        // 3. Both the owed FREE reply and the rejected ALLOC_OBJECT error are intact.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 500), Ok(()));
        assert_eq!(backend.free_count, 1);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.sequence, resp.rpc_result),
            (500, vgpu_func::FREE, 1, rpc_result::SUCCESS)
        );

        assert_eq!(ring(&mut session, &mut backend, None, 501), Ok(()));
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.sequence, resp.rpc_result),
            (
                501,
                vgpu_func::ALLOC_OBJECT,
                2,
                rpc_result::RPC_INVALID_MESSAGE_FORMAT
            )
        );
        assert_eq!(backend.alloc_count, 0);
    }

    #[test]
    fn mock_rejected_promotion_does_not_latch_control_publication() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        backend.control_publication_error = -5;

        // 1. Send a promotion request for an untracked TSG handle.
        let mut promo = [0u8; RPC_HEADER_BYTES + 8 + 0x54];
        let mut phdr = RpcHeader::request(
            vgpu_func::CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            (8 + 0x54) as u32,
            1,
            1,
        );
        phdr.rpc_result = rpc_result::RPC_PENDING;
        phdr.rpc_result_private = rpc_result::RPC_PENDING;
        phdr.encode(&mut promo[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut promo, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut promo, RPC_HEADER_BYTES + 4, 0x0000_0099);
        wr_u32(&mut promo, RPC_HEADER_BYTES + 8 + 0x50, 1);
        assert_eq!(ring(&mut session, &mut backend, Some(&promo), 600), Ok(()));
        assert_eq!(backend.control_count, 1);
        assert!(!backend.control_publication_pending());
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.rpc_result),
            (600, rpc_result::INVALID_OBJECT_HANDLE)
        );

        // 2. Next non-FREE request must still dispatch instead of failing with -5.
        let mut nop = [0u8; RPC_HEADER_BYTES];
        let mut nhdr = RpcHeader::request(vgpu_func::NOP, 0, 2, 1);
        nhdr.rpc_result = rpc_result::RPC_PENDING;
        nhdr.rpc_result_private = rpc_result::RPC_PENDING;
        nhdr.encode(&mut nop[..RPC_HEADER_BYTES]).unwrap();
        assert_eq!(ring(&mut session, &mut backend, Some(&nop), 601), Ok(()));
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!((ack_id, resp.rpc_result), (601, rpc_result::SUCCESS));
    }

    #[test]
    fn truncated_gsp_rm_control_and_non_tsg_alloc_rejected_before_admission_preserving_owed_reply()
    {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. Create an owed FREE reply by failing responseId write.
        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        let mut fhdr = RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 1, 1);
        fhdr.rpc_result = rpc_result::RPC_PENDING;
        fhdr.rpc_result_private = rpc_result::RPC_PENDING;
        fhdr.encode(&mut free_frame[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0xc1d0_0001);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x0000_0080);
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 700),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);

        // 2. Send a truncated GSP_RM_CONTROL with the 0x28-byte prefix declaring paramsSize = 16
        //    but carrying 0 parameter bytes.
        let mut trunc_ctrl = [0u8; RPC_HEADER_BYTES + 0x28];
        let mut chdr = RpcHeader::request(vgpu_func::GSP_RM_CONTROL, 0x28, 2, 1);
        chdr.rpc_result = rpc_result::RPC_PENDING;
        chdr.rpc_result_private = rpc_result::RPC_PENDING;
        chdr.encode(&mut trunc_ctrl[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut trunc_ctrl, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut trunc_ctrl, RPC_HEADER_BYTES + 4, 0x0000_0042);
        wr_u32(
            &mut trunc_ctrl,
            RPC_HEADER_BYTES + 8,
            CTRL_CMD_MC_GET_ARCH_INFO,
        );
        wr_u32(&mut trunc_ctrl, RPC_HEADER_BYTES + 0x10, 16);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&trunc_ctrl), 701),
            Err(-14)
        );
        assert_eq!(backend.control_count, 0);

        // 3. Send a truncated non-TSG ALLOC_OBJECT (FERMI_VASPACE_A) declaring 40 param bytes
        //    but carrying 0 parameter bytes.
        let mut trunc_alloc = [0u8; RPC_HEADER_BYTES + 24];
        let mut ahdr = RpcHeader::request(vgpu_func::ALLOC_OBJECT, 24, 3, 1);
        ahdr.rpc_result = rpc_result::RPC_PENDING;
        ahdr.rpc_result_private = rpc_result::RPC_PENDING;
        ahdr.encode(&mut trunc_alloc[..RPC_HEADER_BYTES]).unwrap();
        wr_u32(&mut trunc_alloc, RPC_HEADER_BYTES, 0xc1d0_0001);
        wr_u32(&mut trunc_alloc, RPC_HEADER_BYTES + 0x04, 0x0000_0080);
        wr_u32(&mut trunc_alloc, RPC_HEADER_BYTES + 0x08, 0x0000_0091);
        wr_u32(
            &mut trunc_alloc,
            RPC_HEADER_BYTES + 0x0c,
            rm_class::FERMI_VASPACE_A,
        );
        wr_u32(&mut trunc_alloc, RPC_HEADER_BYTES + 0x10, 40);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&trunc_alloc), 702),
            Err(-14)
        );
        assert_eq!(backend.alloc_count, 0);

        // 4. Owed FREE reply and both rejected error replies must remain retrievable.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 700), Ok(()));
        assert_eq!(backend.free_count, 1);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.sequence, resp.rpc_result),
            (700, vgpu_func::FREE, 1, rpc_result::SUCCESS)
        );

        for (req_id, expected_fn, expected_seq) in [
            (701, vgpu_func::GSP_RM_CONTROL, 2),
            (702, vgpu_func::ALLOC_OBJECT, 3),
        ] {
            assert_eq!(ring(&mut session, &mut backend, None, req_id), Ok(()));
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.sequence, resp.rpc_result),
                (
                    req_id,
                    expected_fn,
                    expected_seq,
                    rpc_result::RPC_INVALID_MESSAGE_FORMAT
                )
            );
        }
        assert_eq!(backend.control_count, 0);
        assert_eq!(backend.alloc_count, 0);
    }

    #[test]
    fn rm_api_control_page_directory_recovery_bypasses_publication_gate_unlike_unrelated_controls()
    {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let build_rm_api = |cmd: u32, client: u32, obj: u32, params_size: u32, seq: u32| {
            let mut buf = [0u8; RPC_HEADER_BYTES + 0x20 + 32];
            RpcHeader::request(vgpu_func::RM_API_CONTROL, 0x20 + params_size, seq, 1)
                .encode(&mut buf[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut buf, RPC_HEADER_BYTES, client);
            wr_u32(&mut buf, RPC_HEADER_BYTES + 0x04, obj);
            wr_u32(&mut buf, RPC_HEADER_BYTES + 0x08, cmd);
            wr_u32(&mut buf, RPC_HEADER_BYTES + 0x18, params_size);
            buf
        };
        let build_set_rm_api =
            |client: u32, obj: u32, vaspace: u32, all_channels: bool, ch_id: u32, seq: u32| {
                let mut buf = build_rm_api(CTRL_CMD_DMA_SET_PAGE_DIRECTORY, client, obj, 32, seq);
                let flags = if all_channels {
                    SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS
                } else {
                    0
                };
                wr_u32(&mut buf, RPC_HEADER_BYTES + 0x20 + 0x0c, flags);
                wr_u32(&mut buf, RPC_HEADER_BYTES + 0x20 + 0x10, vaspace);
                wr_u32(&mut buf, RPC_HEADER_BYTES + 0x20 + 0x14, ch_id);
                buf
            };
        let build_unset_rm_api = |client: u32, obj: u32, vaspace: u32, seq: u32| {
            let mut buf = build_rm_api(CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY, client, obj, 8, seq);
            wr_u32(&mut buf, RPC_HEADER_BYTES + 0x20, vaspace);
            buf
        };

        // 1. Unrelated channel publication pending: unrelated RM_API_CONTROL stays behind the
        //    mediator gate, while a page-directory RM_API_CONTROL reaches the PF, attempts
        //    publication completion, fails when completion fails, and proceeds once completion
        //    succeeds (driven through the control path, not a direct complete_control_publication).
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_STATE;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 800),
            Ok(())
        );
        assert!(backend.publication_pending && backend.page_directory_hold.is_none());
        assert!(!session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);

        let unrelated = build_rm_api(CTRL_CMD_MC_GET_ARCH_INFO, 0x11, 0x22, 16, 2);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&unrelated[..RPC_HEADER_BYTES + 0x20 + 16]),
                801
            ),
            Err(-5)
        );
        assert_eq!(backend.control_count, 1);

        backend.control_status = rpc_result::SUCCESS;
        let set_rm_api = build_set_rm_api(0x11, 0x22, 0x33, false, 7, 3);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rm_api), 802),
            Ok(())
        );
        assert_eq!(backend.control_count, 2);
        assert_eq!(
            answered(&mut backend).1.rpc_result,
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.publication_pending && backend.control_publication_pending());

        // A transient EBUSY (-16) completion failure maps to BUSY_RETRY (0x03) as on the PF.
        backend.control_publication_error = -16;
        let set_rm_api_busy = build_set_rm_api(0x11, 0x22, 0x33, false, 7, 4);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rm_api_busy), 803),
            Ok(())
        );
        assert_eq!(backend.control_count, 3);
        assert_eq!(
            answered(&mut backend).1.rpc_result,
            crate::rmapi::status::BUSY_RETRY.0
        );
        assert!(backend.publication_pending && backend.control_publication_pending());

        // Once generic publication completion can succeed, driving SET_PAGE_DIRECTORY through
        // the control path completes the channel publication and lets the request proceed.
        backend.control_publication_error = 0;
        let set_after_pub_ok = build_set_rm_api(0x11, 0x22, 0x33, false, 7, 5);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_after_pub_ok), 804),
            Ok(())
        );
        assert_eq!(backend.control_count, 4);
        assert_eq!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert!(!backend.publication_pending && !backend.control_publication_pending());

        // 2. Seed a scoped page-directory hold (distinct from channel publication).
        let held = MockPageDirectoryHold {
            client: 0x11,
            device: 0x22,
            vaspace: 0x33,
            all_channels: false,
            ch_id: 7,
        };
        backend.control_publication_error = -5;
        backend.page_directory_hold = Some(held);
        assert!(!backend.publication_pending && backend.control_publication_pending());

        // An unrelated RM_API_CONTROL stays behind the publication gate.
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&unrelated[..RPC_HEADER_BYTES + 0x20 + 16]),
                805
            ),
            Err(-5)
        );
        assert_eq!(backend.control_count, 4);

        // Same client and device, different VASpace SET does not cover the hold: returns error
        // and leaves the hold intact.
        backend.control_status = rpc_result::SUCCESS;
        let diff_vas = build_set_rm_api(0x11, 0x22, 0x44, true, 0, 6);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&diff_vas), 806),
            Ok(())
        );
        assert_eq!(backend.control_count, 5);
        assert_ne!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.page_directory_hold, Some(held));

        // Same client, device, and VASpace, different channel SET also leaves the hold intact.
        let diff_ch = build_set_rm_api(0x11, 0x22, 0x33, false, 8, 7);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&diff_ch), 807),
            Ok(())
        );
        assert_eq!(backend.control_count, 6);
        assert_ne!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.page_directory_hold, Some(held));

        // A confirming RM_API_CONTROL with SET_PAGE_DIRECTORY covering the held scope bypasses
        // the gate and clears the page-directory hold.
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rm_api), 808),
            Ok(())
        );
        assert_eq!(backend.control_count, 7);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_DMA_SET_PAGE_DIRECTORY);
        assert_eq!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert!(!backend.control_publication_pending());

        // Re-seed an all-channels hold: a single-channel SET does not cover it, while UNSET for
        // the held (client, device, vaspace) covers and clears it.
        let held_all = MockPageDirectoryHold {
            client: 0x11,
            device: 0x22,
            vaspace: 0x33,
            all_channels: true,
            ch_id: 0,
        };
        backend.page_directory_hold = Some(held_all);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rm_api), 809),
            Ok(())
        );
        assert_eq!(backend.control_count, 8);
        assert_ne!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert_eq!(backend.page_directory_hold, Some(held_all));

        let unset_rm_api = build_unset_rm_api(0x11, 0x22, 0x33, 8);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&unset_rm_api[..RPC_HEADER_BYTES + 0x20 + 8]),
                810
            ),
            Ok(())
        );
        assert_eq!(backend.control_count, 9);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY);
        assert_eq!(answered(&mut backend).1.rpc_result, rpc_result::SUCCESS);
        assert!(!backend.control_publication_pending());
    }

    #[test]
    fn confirming_page_directory_reaches_pf_while_timeout_reply_is_owed() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. First SET_PAGE_DIRECTORY returns TIMEOUT, leaves PF page-directory hold pending,
        //    and its responseId write fails so the Saved error reply remains owed.
        backend.control_publication_error = -5;
        backend.control_status = 0x0000_0065; // NV_ERR_TIMEOUT
        backend.fail_write_gpa = Some(RESP_GPA);
        let mut set_rpc = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 1, 1)
            .encode(&mut set_rpc[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES + 0x04, 0x22);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rpc), 900),
            Err(-14)
        );
        backend.fail_write_gpa = None;
        assert_eq!(
            backend.page_directory_hold,
            Some(MockPageDirectoryHold {
                client: 0x11,
                device: 0x22,
                vaspace: 0,
                all_channels: false,
                ch_id: 0,
            })
        );
        assert!(backend.control_publication_pending() && session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);

        // 2. An ordinary request is still blocked by generic control publication completion.
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(2)), 901),
            Err(-5)
        );
        assert_eq!(backend.control_count, 1);

        // 3. A confirming SET_PAGE_DIRECTORY whose payload read fails leaves the saved TIMEOUT
        //    reply intact without calling the PF backend.
        let mut confirm_set = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 3, 1)
            .encode(&mut confirm_set[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut confirm_set, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut confirm_set, RPC_HEADER_BYTES + 0x04, 0x22);
        backend.fail_read_gpa = Some(MSG_GPA + RPC_HEADER_BYTES as u64);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&confirm_set), 902),
            Err(-14)
        );
        backend.fail_read_gpa = None;
        assert_eq!(backend.control_count, 1);
        assert!(session.has_pending_rpc_reply());

        // 4. Now the confirming SET_PAGE_DIRECTORY with a new request_id stages in a spare frame,
        //    bypasses generic completion, and reaches the PF backend directly.
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&confirm_set), 902),
            Ok(())
        );
        assert_eq!(backend.control_count, 2);
        assert_eq!(backend.last_control_cmd, CTRL_CMD_DMA_SET_PAGE_DIRECTORY);
        assert!(!backend.control_publication_pending());
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (902, vgpu_func::SET_PAGE_DIRECTORY, rpc_result::SUCCESS)
        );
    }

    #[test]
    fn refused_page_directory_recovery_preserves_owed_timeout_reply() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let build_set = |client: u32, device: u32, seq: u32| {
            let mut buf = [0u8; RPC_HEADER_BYTES + 0x30];
            RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, seq, 1)
                .encode(&mut buf[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut buf, RPC_HEADER_BYTES, client);
            wr_u32(&mut buf, RPC_HEADER_BYTES + 0x04, device);
            buf
        };

        // 1. Original SET_PAGE_DIRECTORY for (0x11, 0x22) times out and its responseId write fails.
        backend.control_publication_error = -5;
        backend.control_status = 0x0000_0065; // NV_ERR_TIMEOUT
        backend.fail_write_gpa = Some(RESP_GPA);
        let orig_set = build_set(0x11, 0x22, 1);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&orig_set), 910),
            Err(-14)
        );
        let expected_hold = Some(MockPageDirectoryHold {
            client: 0x11,
            device: 0x22,
            vaspace: 0,
            all_channels: false,
            ch_id: 0,
        });
        assert_eq!(backend.page_directory_hold, expected_hold);
        assert_eq!(backend.control_count, 1);

        // 2. A non-covering SET_PAGE_DIRECTORY for (0x11, 0x99) reaches the PF, is refused with
        //    INVALID_STATE, and its responseId write also fails. Both replies stay owed.
        backend.control_status = rpc_result::SUCCESS;
        let non_covering = build_set(0x11, 0x99, 2);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&non_covering), 911),
            Err(-14)
        );
        assert_eq!(backend.control_count, 2);
        assert_eq!(backend.page_directory_hold, expected_hold);

        // 3. Writes recover: retrying the original request ID replays the TIMEOUT reply without
        //    re-dispatching to the PF.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 910), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (910, vgpu_func::SET_PAGE_DIRECTORY, 0x0000_0065)
        );

        // 4. Retrying the refusal's request ID replays INVALID_STATE without re-dispatching.
        assert_eq!(ring(&mut session, &mut backend, None, 911), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                911,
                vgpu_func::SET_PAGE_DIRECTORY,
                crate::rmapi::status::INVALID_STATE.0
            )
        );
        assert!(!session.has_pending_rpc_reply());

        // 5. Repeat refusal with failed ack, then confirm a covering SET_PAGE_DIRECTORY still
        //    recovers without acknowledging either older reply first.
        backend.fail_write_gpa = Some(RESP_GPA);
        backend.control_status = 0x0000_0065;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&orig_set), 912),
            Err(-14)
        );
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&non_covering), 913),
            Err(-14)
        );
        backend.fail_write_gpa = None;
        let covering = build_set(0x11, 0x22, 3);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&covering), 914),
            Ok(())
        );
        assert_eq!(backend.page_directory_hold, None);
        assert!(!session.has_pending_rpc_reply());
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (914, vgpu_func::SET_PAGE_DIRECTORY, rpc_result::SUCCESS)
        );

        // 6. When all 4 owed-reply slots are full (even with a spare frame left), a recovery
        //    candidate returns -16 before dispatching to the PF so no owed reply is lost.
        backend.fail_write_gpa = Some(RESP_GPA);
        backend.control_status = 0x0000_0065;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&orig_set), 915),
            Err(-14)
        );
        // Slot 2: FREE behind pending hold (uses frame 1).
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_of(0x99, 4)), 916),
            Err(-14)
        );
        // Slots 3 & 4: malformed RM_API_CONTROL(SET_PAGE_DIRECTORY) with oversized paramsSize
        // produces header-only Error replies (no frames held, frame 2 stays spare).
        let mut bad_rm_api = [0u8; RPC_HEADER_BYTES + 0x20];
        RpcHeader::request(vgpu_func::RM_API_CONTROL, 0x20, 5, 1)
            .encode(&mut bad_rm_api[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(
            &mut bad_rm_api,
            RPC_HEADER_BYTES + 0x08,
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
        );
        wr_u32(&mut bad_rm_api, RPC_HEADER_BYTES + 0x18, 0x1000_0000);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&bad_rm_api), 917),
            Err(-14)
        );
        assert_eq!(
            ring(&mut session, &mut backend, Some(&bad_rm_api), 918),
            Err(-14)
        );
        let dispatches_before = backend.control_count;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&covering), 919),
            Err(-16)
        );
        assert_eq!(backend.control_count, dispatches_before);
        // Original TIMEOUT reply 915 is still retrievable once writes recover.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 915), Ok(()));
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (915, vgpu_func::SET_PAGE_DIRECTORY, 0x0000_0065)
        );
    }

    #[test]
    fn control_command_probe_checks_frame_availability_before_reading_payload() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. Hold frame 0 with an owed TIMEOUT reply from SET_PAGE_DIRECTORY.
        backend.control_publication_error = -5;
        backend.control_status = 0x0000_0065;
        backend.fail_write_gpa = Some(RESP_GPA);
        let mut set_rpc = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 1, 1)
            .encode(&mut set_rpc[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES + 0x04, 0x22);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rpc), 920),
            Err(-14)
        );

        // 2. Hold frames 1 and 2 with two owed FREE replies so all 3 frames are occupied.
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_of(0x99, 2)), 921),
            Err(-14)
        );
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_of(0x98, 3)), 922),
            Err(-14)
        );
        backend.fail_write_gpa = None;
        assert_eq!(backend.control_count, 1);

        // 3. An RM_API_CONTROL whose header is readable but command word is unreadable must return
        //    -16 (no spare frame) without probing the payload.
        let mut rm_api = [0u8; RPC_HEADER_BYTES + 0x20 + 32];
        RpcHeader::request(vgpu_func::RM_API_CONTROL, 0x20 + 32, 4, 1)
            .encode(&mut rm_api[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(
            &mut rm_api,
            RPC_HEADER_BYTES + 0x08,
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
        );
        wr_u32(&mut rm_api, RPC_HEADER_BYTES + 0x18, 32);
        backend.fail_read_gpa = Some(MSG_GPA + (RPC_HEADER_BYTES + 0x08) as u64);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&rm_api), 923),
            Err(-16)
        );
        assert_eq!(backend.control_count, 1);
    }

    #[test]
    fn refused_page_directory_after_channel_publication_clears_preserves_owed_reply() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.enforce_registered_clients = true;

        // 0. Register guest client 0x11 via ALLOC_ROOT so the PF resolves it before checking
        //    publication and UNSET validity.
        let mut alloc_root = [0u8; RPC_HEADER_BYTES + 8];
        RpcHeader::request(vgpu_func::ALLOC_ROOT, 8, 1, 1)
            .encode(&mut alloc_root[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut alloc_root, RPC_HEADER_BYTES, 0x11);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&alloc_root), 929),
            Ok(())
        );
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (929, vgpu_func::ALLOC_ROOT, rpc_result::SUCCESS)
        );

        // 1. A channel update CONTROL (`FIFO_UPDATE_CHANNEL_INFO`) for a live channel (0x33) owned
        //    by registered client 0x11 succeeds in firmware, but hardware publication fails so its
        //    Saved SUCCESS reply stays owed before writing to the guest.
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::SUCCESS;
        let mut ch_update = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, (0x28 + 0x20) as u32, 2, 1)
            .encode(&mut ch_update[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut ch_update, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x10, 0x20);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28, 0x11);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28 + 0x04, 0x33);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&ch_update), 930),
            Err(-5)
        );
        assert!(backend.publication_pending && backend.control_publication_pending());
        assert_eq!(backend.publication_owner, (0x11, 0x33));
        assert!(session.has_pending_rpc_reply());
        assert_eq!(backend.control_count, 1);

        // 2. Guest submits a well-framed RM_API_CONTROL for UNSET_PAGE_DIRECTORY with a complete
        //    8-byte parameter block for the registered client. The PF completes the channel
        //    publication first, then rejects the UNSET with INVALID_OBJECT_HANDLE. Writing
        //    responseId also fails.
        backend.control_publication_error = 0;
        backend.control_status = rpc_result::INVALID_OBJECT_HANDLE;
        backend.fail_write_gpa = Some(RESP_GPA);
        let mut refused_unset = [0u8; RPC_HEADER_BYTES + 0x28];
        RpcHeader::request(vgpu_func::RM_API_CONTROL, 0x28, 3, 1)
            .encode(&mut refused_unset[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut refused_unset, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut refused_unset, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(
            &mut refused_unset,
            RPC_HEADER_BYTES + 0x08,
            CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
        );
        wr_u32(&mut refused_unset, RPC_HEADER_BYTES + 0x18, 8);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&refused_unset), 931),
            Err(-14)
        );
        assert_eq!(backend.control_count, 2);
        assert!(!backend.publication_pending && !backend.control_publication_pending());

        // 3. Writes recover: retrying the channel request ID still delivers its saved SUCCESS
        //    reply without re-dispatching the CONTROL.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 930), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (930, vgpu_func::GSP_RM_CONTROL, rpc_result::SUCCESS)
        );

        // 4. Retrying the refused UNSET request ID delivers its refusal without re-dispatching.
        assert_eq!(ring(&mut session, &mut backend, None, 931), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                931,
                vgpu_func::RM_API_CONTROL,
                rpc_result::INVALID_OBJECT_HANDLE
            )
        );
        assert!(!session.has_pending_rpc_reply());
    }

    #[test]
    fn short_page_directory_control_params_refused_before_admission_preserves_owed_reply() {
        for (func, hdr_len, size_off, status_off, cmd, short_len) in [
            (
                vgpu_func::RM_API_CONTROL,
                0x20usize,
                0x18usize,
                0x1cusize,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                0u32,
            ),
            (
                vgpu_func::RM_API_CONTROL,
                0x20usize,
                0x18usize,
                0x1cusize,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                16u32,
            ),
            (
                vgpu_func::GSP_RM_CONTROL,
                0x28usize,
                0x10usize,
                0x0cusize,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                4u32,
            ),
            (
                vgpu_func::GSP_RM_CONTROL,
                0x28usize,
                0x10usize,
                0x0cusize,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                28u32,
            ),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.enforce_registered_clients = true;

            // 1. Reply 935 is owed with no pending channel publication (e.g. responseId write failed).
            backend.control_status = rpc_result::SUCCESS;
            backend.fail_write_gpa = Some(RESP_GPA);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&arch_info_control(1)), 935),
                Err(-14)
            );
            assert!(!backend.control_publication_pending());
            assert_eq!(backend.control_count, 1);

            // 2. Short page-directory control for an UNALLOCATED client preserves PF error
            //    precedence (INVALID_CLIENT before INVALID_PARAM_STRUCT), keeps owed reply 935
            //    intact when refusal responseId write fails, and writes the embedded status.
            let payload_len = hdr_len + short_len as usize;
            let mut frame_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 32];
            let frame = &mut frame_buf[..RPC_HEADER_BYTES + payload_len];
            RpcHeader::request(func, payload_len as u32, 2, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(frame, RPC_HEADER_BYTES, 0x99);
            wr_u32(frame, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(frame, RPC_HEADER_BYTES + 0x08, cmd);
            wr_u32(frame, RPC_HEADER_BYTES + size_off, short_len);
            wr_u32(
                frame,
                RPC_HEADER_BYTES + status_off,
                rpc_result::RPC_PENDING,
            );
            assert_eq!(ring(&mut session, &mut backend, Some(frame), 936), Err(-14));
            assert_eq!(backend.control_count, 2);

            // 3. Writes recover: retrying 935 delivers its saved SUCCESS reply, and retrying
            //    936 delivers INVALID_CLIENT in both RPC header and embedded status without
            //    re-dispatching.
            backend.fail_write_gpa = None;
            assert_eq!(ring(&mut session, &mut backend, None, 935), Ok(()));
            assert_eq!(backend.control_count, 2);
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result),
                (935, vgpu_func::GSP_RM_CONTROL, rpc_result::SUCCESS)
            );

            assert_eq!(ring(&mut session, &mut backend, None, 936), Ok(()));
            assert_eq!(backend.control_count, 2);
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (
                    ack_id,
                    resp.function,
                    resp.rpc_result,
                    resp.rpc_result_private
                ),
                (
                    936,
                    func,
                    crate::rmapi::status::INVALID_CLIENT.0,
                    crate::rmapi::status::INVALID_CLIENT.0,
                )
            );
            let mut embedded = [0u8; 4];
            backend
                .read_guest_mem(
                    MSG_GPA + (RPC_HEADER_BYTES + status_off) as u64,
                    &mut embedded,
                )
                .unwrap();
            assert_eq!(
                u32::from_le_bytes(embedded),
                crate::rmapi::status::INVALID_CLIENT.0
            );
            assert!(!session.has_pending_rpc_reply());

            // 4. Register client 0x11 and repeat: owed reply 937 stays intact while the PF
            //    rejects the short parameter block with INVALID_PARAM_STRUCT in both RPC header
            //    and embedded status.
            let mut alloc_root = [0u8; RPC_HEADER_BYTES + 8];
            RpcHeader::request(vgpu_func::ALLOC_ROOT, 8, 3, 1)
                .encode(&mut alloc_root[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut alloc_root, RPC_HEADER_BYTES, 0x11);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&alloc_root), 9360),
                Ok(())
            );
            let _ = answered(&mut backend);

            backend.fail_write_gpa = Some(RESP_GPA);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&arch_info_control(4)), 937),
                Err(-14)
            );
            assert_eq!(backend.control_count, 3);

            RpcHeader::request(func, payload_len as u32, 5, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(frame, RPC_HEADER_BYTES, 0x11);
            wr_u32(frame, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(frame, RPC_HEADER_BYTES + 0x08, cmd);
            wr_u32(frame, RPC_HEADER_BYTES + size_off, short_len);
            wr_u32(
                frame,
                RPC_HEADER_BYTES + status_off,
                rpc_result::RPC_PENDING,
            );
            assert_eq!(ring(&mut session, &mut backend, Some(frame), 938), Err(-14));
            assert_eq!(backend.control_count, 4);

            backend.fail_write_gpa = None;
            assert_eq!(ring(&mut session, &mut backend, None, 937), Ok(()));
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result),
                (937, vgpu_func::GSP_RM_CONTROL, rpc_result::SUCCESS)
            );

            assert_eq!(ring(&mut session, &mut backend, None, 938), Ok(()));
            assert_eq!(backend.control_count, 4);
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (
                    ack_id,
                    resp.function,
                    resp.rpc_result,
                    resp.rpc_result_private
                ),
                (
                    938,
                    func,
                    rpc_result::INVALID_PARAM_STRUCT,
                    rpc_result::INVALID_PARAM_STRUCT,
                )
            );
            backend
                .read_guest_mem(
                    MSG_GPA + (RPC_HEADER_BYTES + status_off) as u64,
                    &mut embedded,
                )
                .unwrap();
            assert_eq!(
                u32::from_le_bytes(embedded),
                rpc_result::INVALID_PARAM_STRUCT
            );
            assert!(!session.has_pending_rpc_reply());
        }
    }

    #[test]
    fn published_channel_reply_delivers_despite_later_page_directory_hold() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.enforce_registered_clients = true;
        backend.enforce_live_channels = true;
        //    prerequisites when registration enforcement is active.
        let mut alloc_root = [0u8; RPC_HEADER_BYTES + 8];
        RpcHeader::request(vgpu_func::ALLOC_ROOT, 8, 1, 1)
            .encode(&mut alloc_root[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut alloc_root, RPC_HEADER_BYTES, 0x11);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&alloc_root), 937),
            Ok(())
        );
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (937, vgpu_func::ALLOC_ROOT, rpc_result::SUCCESS)
        );

        let mut alloc_dev = [0u8; RPC_HEADER_BYTES + 0x10 + 48];
        RpcHeader::request(vgpu_func::ALLOC_SHARE_DEVICE, (0x10 + 48) as u32, 2, 1)
            .encode(&mut alloc_dev[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut alloc_dev, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut alloc_dev, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(
            &mut alloc_dev,
            RPC_HEADER_BYTES + 0x08,
            rm_class::NV01_DEVICE_0,
        );
        assert_eq!(
            ring(&mut session, &mut backend, Some(&alloc_dev), 938),
            Ok(())
        );
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (938, vgpu_func::ALLOC_SHARE_DEVICE, rpc_result::SUCCESS)
        );

        let mut alloc_vas = [0u8; RPC_HEADER_BYTES + 24 + 40];
        RpcHeader::request(vgpu_func::ALLOC_OBJECT, (24 + 40) as u32, 3, 1)
            .encode(&mut alloc_vas[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut alloc_vas, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut alloc_vas, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(&mut alloc_vas, RPC_HEADER_BYTES + 0x08, 0x33);
        wr_u32(
            &mut alloc_vas,
            RPC_HEADER_BYTES + 0x0c,
            rm_class::FERMI_VASPACE_A,
        );
        wr_u32(&mut alloc_vas, RPC_HEADER_BYTES + 0x10, 40);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&alloc_vas), 939),
            Ok(())
        );
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (939, vgpu_func::ALLOC_OBJECT, rpc_result::SUCCESS)
        );

        // 1. Require channel 0x34 to exist before FIFO_UPDATE_CHANNEL_INFO can succeed, matching
        //    PF `live_vf_channel` -> `INVALID_CHANNEL` ordering.
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::SUCCESS;
        let mut ch_update = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
        RpcHeader::request(vgpu_func::GSP_RM_CONTROL, (0x28 + 0x20) as u32, 4, 1)
            .encode(&mut ch_update[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut ch_update, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x10, 0x20);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28, 0x11);
        wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28 + 0x04, 0x34);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&ch_update), 9395),
            Ok(())
        );
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                9395,
                vgpu_func::GSP_RM_CONTROL,
                crate::rmapi::status::INVALID_CHANNEL.0
            )
        );
        assert!(!backend.channel_publication_pending());

        // Allocate channel 0x34 under (0x11, 0x22) with a valid NV_CHANNEL_ALLOC_PARAMS block
        // (including nonzero FB instance backing at +0x38..+0x4c); now FIFO_UPDATE_CHANNEL_INFO
        // succeeds in firmware and latches hardware publication.
        let mut chid = 0u32;
        let mut ch_alloc_params = [0u8; 0xd8];
        wr_u32(&mut ch_alloc_params, 0x30, 1);
        wr_u64(&mut ch_alloc_params, 0x38, 0x1000);
        wr_u64(&mut ch_alloc_params, 0x40, 0x1000);
        wr_u32(&mut ch_alloc_params, 0x48, 2); // ADDR_FBMEM
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(chid, 0);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&ch_update), 940),
            Err(-5)
        );
        assert!(backend.channel_publication_pending());
        assert_eq!(backend.control_count, 2);

        // While the channel itself is unpublished, retrying 940 stays blocked.
        assert_eq!(ring(&mut session, &mut backend, None, 940), Err(-5));
        assert_eq!(backend.control_count, 2);

        // 2. A SET_PAGE_DIRECTORY for registered client 0x11, device 0x22, VASpace 0x33, and a
        //    valid page-directory address passes admission without dropping 940. The PF completes
        //    the channel publication, then SET times out and creates a page-directory hold whose
        //    staged late reply is still outstanding. Writing SET's responseId fails, leaving both
        //    940 and 941 owed.
        backend.control_publication_error = 0;
        backend.control_status = 0x0000_0065; // NV_ERR_TIMEOUT
        backend.page_directory_outcome = MockPageDirectoryOutcome::PostPublicationWaitFailure;
        backend.fail_write_gpa = Some(RESP_GPA);
        let mut set_rpc = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 5, 1)
            .encode(&mut set_rpc[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u64(&mut set_rpc, RPC_HEADER_BYTES + 0x10, 0x2000);
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES + 0x10 + 0x08, 1);
        wr_u32(&mut set_rpc, RPC_HEADER_BYTES + 0x10 + 0x10, 0x33);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rpc), 941),
            Err(-14)
        );
        assert_eq!(backend.control_count, 3);
        assert!(!backend.channel_publication_pending());
        assert!(backend.control_publication_pending());
        assert!(backend.page_directory_hold.is_some());
        assert!(backend.page_directory_reply_outstanding);

        // 3. Guest memory becomes writable. Retrying 940 delivers the already-published channel
        //    SUCCESS reply without re-dispatching, even though the later page-directory hold
        //    is still active on the PF.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 940), Ok(()));
        assert_eq!(backend.control_count, 3);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (940, vgpu_func::GSP_RM_CONTROL, rpc_result::SUCCESS)
        );
        assert!(backend.page_directory_hold.is_some());

        // 4. Retrying 941 delivers its TIMEOUT reply without re-dispatching.
        assert_eq!(ring(&mut session, &mut backend, None, 941), Ok(()));
        assert_eq!(backend.control_count, 3);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (941, vgpu_func::SET_PAGE_DIRECTORY, 0x0000_0065)
        );
        assert!(!session.has_pending_rpc_reply());

        // 5. While the staged reply is still outstanding, generic completion returns -16 (EBUSY)
        //    even if a stale channel `control_publication_error` is armed, and both a non-covering
        //    and a covering SET_PAGE_DIRECTORY return BUSY_RETRY without clearing the hold.
        backend.control_publication_error = -5;
        let mut non_covering_set_rpc = set_rpc;
        wr_u32(
            &mut non_covering_set_rpc,
            RPC_HEADER_BYTES + 0x10 + 0x10,
            0x44,
        );
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(3)), 942),
            Err(-16)
        );
        assert_eq!(backend.control_count, 3);
        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&non_covering_set_rpc),
                9425
            ),
            Ok(())
        );
        assert_eq!(backend.control_count, 4);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                9425,
                vgpu_func::SET_PAGE_DIRECTORY,
                crate::rmapi::status::BUSY_RETRY.0
            )
        );
        assert!(backend.page_directory_hold.is_some());
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rpc), 943),
            Ok(())
        );
        assert_eq!(backend.control_count, 5);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                943,
                vgpu_func::SET_PAGE_DIRECTORY,
                crate::rmapi::status::BUSY_RETRY.0
            )
        );
        assert!(backend.page_directory_hold.is_some());

        // 6. Once the late reply arrives, generic completion returns -5 (-EIO) while the hold
        //    remains (unaffected by channel `control_publication_error`), the same non-covering
        //    SET_PAGE_DIRECTORY returns INVALID_STATE, and a covering SET_PAGE_DIRECTORY succeeds
        //    and clears the hold.
        backend.page_directory_reply_outstanding = false;
        backend.control_publication_error = -16;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(4)), 944),
            Err(-5)
        );
        backend.control_publication_error = 0;
        assert_eq!(backend.control_count, 5);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&non_covering_set_rpc),
                9445
            ),
            Ok(())
        );
        assert_eq!(backend.control_count, 6);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (
                9445,
                vgpu_func::SET_PAGE_DIRECTORY,
                crate::rmapi::status::INVALID_STATE.0
            )
        );
        assert!(backend.page_directory_hold.is_some());
        assert_eq!(
            ring(&mut session, &mut backend, Some(&set_rpc), 945),
            Ok(())
        );
        assert_eq!(backend.control_count, 7);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (945, vgpu_func::SET_PAGE_DIRECTORY, rpc_result::SUCCESS)
        );
        assert!(backend.page_directory_hold.is_none());
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(5)), 946),
            Ok(())
        );
        assert_eq!(backend.control_count, 8);
    }

    #[test]
    fn bypass_free_payload_read_failure_preserves_active_continuation() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. Create a saved reply with pending control publication (frame 0).
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&arch_info_control(1)), 950),
            Err(-5)
        );
        assert!(session.has_pending_rpc_reply());

        // 2. Seed an active large-RPC continuation in frame 1 (spare frame 2 remains free).
        let cont_frame = session
            .replies
            .spare_frames()
            .next()
            .expect("spare frame for continuation");
        session.large_rpc_active = true;
        session.large_rpc_frame = cont_frame;
        session.frames[cont_frame][..4].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

        // 3. Send a bypass FREE whose header is readable (at offset 0) but whose payload read
        //    fails (at offset RPC_HEADER_BYTES).
        let mut free_rpc = [0u8; RPC_HEADER_BYTES + 16];
        RpcHeader::request(vgpu_func::FREE, 16, 2, 1)
            .encode(&mut free_rpc[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free_rpc, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut free_rpc, RPC_HEADER_BYTES + 4, 0x22);
        wr_u32(&mut free_rpc, RPC_HEADER_BYTES + 8, 0x33);
        backend.write_guest_mem(MSG_GPA, &free_rpc).unwrap();
        backend.fail_read_gpa = Some(MSG_GPA + RPC_HEADER_BYTES as u64);

        assert_eq!(ring(&mut session, &mut backend, None, 951), Err(-14));
        assert_eq!(backend.free_count, 0);
        // The active continuation and its bytes must remain intact.
        assert!(session.large_rpc_active);
        assert_eq!(session.large_rpc_frame, cont_frame);
        assert_eq!(&session.frames[cont_frame][..4], &[0xde, 0xad, 0xbe, 0xef]);

        // 4. When all non-continuation frames are held by owed replies, a bypass FREE must
        //    return -16 and preserve the continuation rather than overwriting its frame.
        backend.fail_read_gpa = None;
        let last_spare = session
            .replies
            .spare_frames()
            .find(|&f| f != cont_frame)
            .expect("second spare frame");
        let extra = PendingRpcReply {
            request_id: 952,
            reply_len: RPC_HEADER_BYTES,
            stat_func: vgpu_func::FREE,
            stat_seq: 99,
            status: rpc_result::SUCCESS,
        };
        session
            .replies
            .record(extra, ReplyBody::Free(last_spare))
            .unwrap();
        assert_eq!(ring(&mut session, &mut backend, None, 953), Err(-16));
        assert_eq!(backend.free_count, 0);
        assert!(session.large_rpc_active);
        assert_eq!(session.large_rpc_frame, cont_frame);
        assert_eq!(&session.frames[cont_frame][..4], &[0xde, 0xad, 0xbe, 0xef]);
    }

    #[test]
    fn mock_zero_free_does_not_clear_zero_vaspace_page_directory_hold() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.page_directory_hold = Some(MockPageDirectoryHold {
            client: 0x11,
            device: 0x22,
            vaspace: 0,
            ch_id: 0,
            all_channels: false,
        });
        assert_eq!(backend.rm_free(0x11, 0, 0), rpc_result::SUCCESS);
        assert!(backend.page_directory_hold.is_some());

        // Freeing the device or client still clears the hold.
        assert_eq!(backend.rm_free(0x11, 0x11, 0x22), rpc_result::SUCCESS);
        assert!(backend.page_directory_hold.is_none());
    }

    #[test]
    fn covering_set_ack_failure_preserves_original_timeout_reply() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        let build_set = |seq: u32, all_channels: bool, ch_id: u32| {
            let mut rpc = [0u8; RPC_HEADER_BYTES + 0x30];
            RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, seq, 1)
                .encode(&mut rpc[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut rpc, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut rpc, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(
                &mut rpc,
                RPC_HEADER_BYTES + 0x1c,
                if all_channels {
                    SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS
                } else {
                    0
                },
            );
            wr_u32(&mut rpc, RPC_HEADER_BYTES + 0x20, 0x44);
            wr_u32(&mut rpc, RPC_HEADER_BYTES + 0x24, ch_id);
            rpc
        };

        // 1. Original SET times out AND its responseId write fails, leaving its TIMEOUT reply owed.
        backend.control_status = 0x0000_0065;
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&build_set(1, false, 7)),
                960
            ),
            Err(-14)
        );
        assert_eq!(backend.control_count, 1);
        assert_eq!(
            backend.page_directory_hold,
            Some(MockPageDirectoryHold {
                client: 0x11,
                device: 0x22,
                vaspace: 0x44,
                all_channels: false,
                ch_id: 7,
            })
        );

        // 2. A covering all-channel SET succeeds at the PF (clearing the hold), but its
        //    responseId write also fails after writing SUCCESS into msgBuf.
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(
                &mut session,
                &mut backend,
                Some(&build_set(2, true, 0)),
                961
            ),
            Err(-14)
        );
        assert_eq!(backend.control_count, 2);
        assert!(backend.page_directory_hold.is_none());

        // 3. Writes recover: retrying the original request ID (960) MUST still replay its saved
        //    TIMEOUT reply instead of re-dispatching from msgBuf.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 960), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (960, vgpu_func::SET_PAGE_DIRECTORY, 0x0000_0065)
        );

        // 4. Retrying the covering request ID (961) delivers its saved SUCCESS reply and finishes.
        assert_eq!(ring(&mut session, &mut backend, None, 961), Ok(()));
        assert_eq!(backend.control_count, 2);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (961, vgpu_func::SET_PAGE_DIRECTORY, rpc_result::SUCCESS)
        );
        assert!(!session.has_pending_rpc_reply());
    }

    #[test]
    fn mock_covering_set_timeout_widens_hold_while_definite_rejection_keeps_scope() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        let mut ch7_params = [0u8; 32];
        wr_u32(&mut ch7_params, 0x10, 0x44);
        wr_u32(&mut ch7_params, 0x14, 7);

        let mut all_ch_params = [0u8; 32];
        wr_u32(
            &mut all_ch_params,
            0x0c,
            SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS,
        );
        wr_u32(&mut all_ch_params, 0x10, 0x44);

        // 1. Channel-7 SET times out -> establishes channel-7 hold.
        backend.control_status = 0x0000_0065;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut ch7_params),
            0x0000_0065
        );
        assert_eq!(
            backend.page_directory_hold,
            Some(MockPageDirectoryHold {
                client: 0x11,
                device: 0x22,
                vaspace: 0x44,
                all_channels: false,
                ch_id: 7,
            })
        );

        // 2. Definite rejection of covering all-channel SET keeps the narrower channel-7 hold
        //    even when channel-publication completion error is nonzero.
        backend.control_publication_error = -5;
        backend.control_status = rpc_result::INVALID_ARGUMENT;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                &mut all_ch_params
            ),
            rpc_result::INVALID_ARGUMENT
        );
        assert_eq!(
            backend.page_directory_hold,
            Some(MockPageDirectoryHold {
                client: 0x11,
                device: 0x22,
                vaspace: 0x44,
                all_channels: false,
                ch_id: 7,
            })
        );

        // 3. Ambiguous timeout of covering all-channel SET replaces the hold with all-channel scope.
        backend.control_status = 0x0000_0065;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                &mut all_ch_params
            ),
            0x0000_0065
        );
        assert!(backend.page_directory_hold.unwrap().all_channels);

        // 4. A narrower channel-7 SET is now rejected with PF status::INVALID_STATE (0x40).
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut ch7_params),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.page_directory_hold.is_some());

        // 5. All-channel SET clears the widened hold.
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                &mut all_ch_params
            ),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());
    }

    #[test]
    fn deferred_invalid_userd_delivers_invalid_address_and_keeps_channel_fenced() {
        for (func, hdr_len, status_off) in [
            (vgpu_func::GSP_RM_CONTROL, 0x28usize, 0x0cusize),
            (vgpu_func::RM_API_CONTROL, 0x20usize, 0x1cusize),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);

            let frame_len = RPC_HEADER_BYTES + hdr_len + 0x20;
            let mut frame_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
            let frame = &mut frame_buf[..frame_len];
            RpcHeader::request(func, (hdr_len + 0x20) as u32, 7, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(frame, RPC_HEADER_BYTES, 0x11);
            wr_u32(frame, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(frame, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
            if func == vgpu_func::GSP_RM_CONTROL {
                wr_u32(frame, RPC_HEADER_BYTES + 0x10, 0x20);
            } else {
                wr_u32(frame, RPC_HEADER_BYTES + 0x18, 0x20);
            }
            wr_u32(frame, RPC_HEADER_BYTES + hdr_len, 0x11);
            wr_u32(frame, RPC_HEADER_BYTES + hdr_len + 0x04, 0x33);

            // 1. First attempt: firmware accepts control, RAMFC read transiently fails (-5),
            //    leaving publication pending and the reply unpublished.
            backend.control_publication_error = -5;
            assert_eq!(ring(&mut session, &mut backend, Some(frame), 41), Err(-5));
            assert!(backend.control_publication_pending());
            assert!(session.has_pending_rpc_reply());
            assert_eq!(backend.control_count, 1);

            // 2. Retry: deferred RAMFC read finds an invalid USERD (CONTROL_PUBLICATION_INVALID_ADDRESS).
            //    Mediator rewrites the saved reply to INVALID_ADDRESS and delivers it without resending
            //    the control, while the channel remains fenced.
            backend.control_publication_error = CONTROL_PUBLICATION_INVALID_ADDRESS;
            assert_eq!(ring(&mut session, &mut backend, None, 41), Ok(()));
            assert_eq!(backend.control_count, 1);
            assert!(!session.has_pending_rpc_reply());
            assert!(backend.control_publication_pending());

            let (resp_id, reply_hdr) = answered(&mut backend);
            assert_eq!(resp_id, 41);
            assert_eq!(reply_hdr.rpc_result, rpc_result::INVALID_ADDRESS);
            assert_eq!(reply_hdr.rpc_result_private, rpc_result::INVALID_ADDRESS);
            let mut reply_payload_buf = [0u8; 0x28];
            let reply_payload = &mut reply_payload_buf[..hdr_len];
            backend
                .read_guest_mem(MSG_GPA + RPC_HEADER_BYTES as u64, reply_payload)
                .unwrap();
            assert_eq!(
                rd_u32(reply_payload, status_off),
                rpc_result::INVALID_ADDRESS
            );

            // 3. Subsequent non-FREE request stays fenced until channel teardown.
            let next_len = RPC_HEADER_BYTES + hdr_len + 16;
            let mut next_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 16];
            let next = &mut next_buf[..next_len];
            RpcHeader::request(func, (hdr_len + 16) as u32, 8, 1)
                .encode(&mut next[..RPC_HEADER_BYTES])
                .unwrap();
            assert_eq!(
                ring(&mut session, &mut backend, Some(next), 42),
                Err(CONTROL_PUBLICATION_INVALID_ADDRESS)
            );
            assert_eq!(backend.control_count, 1);
        }
    }

    #[test]
    fn ordinary_request_discovering_invalid_userd_preserves_control_reply_across_failed_free_ack() {
        for (func, hdr_len, status_off) in [
            (vgpu_func::GSP_RM_CONTROL, 0x28usize, 0x0cusize),
            (vgpu_func::RM_API_CONTROL, 0x20usize, 0x1cusize),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);

            let frame_len = RPC_HEADER_BYTES + hdr_len + 0x20;
            let mut frame_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
            let frame = &mut frame_buf[..frame_len];
            RpcHeader::request(func, (hdr_len + 0x20) as u32, 7, 1)
                .encode(&mut frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(frame, RPC_HEADER_BYTES, 0x11);
            wr_u32(frame, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(frame, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
            if func == vgpu_func::GSP_RM_CONTROL {
                wr_u32(frame, RPC_HEADER_BYTES + 0x10, 0x20);
            } else {
                wr_u32(frame, RPC_HEADER_BYTES + 0x18, 0x20);
            }
            wr_u32(frame, RPC_HEADER_BYTES + hdr_len, 0x11);
            wr_u32(frame, RPC_HEADER_BYTES + hdr_len + 0x04, 0x33);

            // 1. CONTROL 41 succeeds in firmware, but initial publication fails transiently (-5).
            backend.control_publication_error = -5;
            assert_eq!(ring(&mut session, &mut backend, Some(frame), 41), Err(-5));
            assert!(backend.control_publication_pending());
            assert!(session.has_pending_rpc_reply());
            assert_eq!(backend.control_count, 1);

            // 2. An ordinary intervening request discovers CONTROL_PUBLICATION_INVALID_ADDRESS
            //    during staging: it is still refused, and CONTROL 41's owed reply is rewritten
            //    to INVALID_ADDRESS.
            backend.control_publication_error = CONTROL_PUBLICATION_INVALID_ADDRESS;
            let other_len = RPC_HEADER_BYTES + hdr_len + 16;
            let mut other_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 16];
            let other = &mut other_buf[..other_len];
            RpcHeader::request(func, (hdr_len + 16) as u32, 8, 1)
                .encode(&mut other[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(other, RPC_HEADER_BYTES, 0x11);
            wr_u32(other, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(other, RPC_HEADER_BYTES + 0x08, CTRL_CMD_MC_GET_ARCH_INFO);
            if func == vgpu_func::GSP_RM_CONTROL {
                wr_u32(other, RPC_HEADER_BYTES + 0x10, 16);
            } else {
                wr_u32(other, RPC_HEADER_BYTES + 0x18, 16);
            }
            assert_eq!(
                ring(&mut session, &mut backend, Some(other), 42),
                Err(CONTROL_PUBLICATION_INVALID_ADDRESS)
            );
            assert_eq!(backend.control_count, 1);
            assert!(backend.control_publication_pending());
            assert!(session.has_pending_rpc_reply());

            // 3. A matching FREE clears publication, but its responseId write fails. Because
            //    CONTROL 41's owed reply already recorded INVALID_ADDRESS (not unresolved
            //    SUCCESS), the FREE does not retire it.
            let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
            RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 9, 1)
                .encode(&mut free[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut free, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut free, RPC_HEADER_BYTES + 4, 0);
            wr_u32(&mut free, RPC_HEADER_BYTES + 8, 0x33);
            backend.write_guest_mem(MSG_GPA, &free).unwrap();
            backend.fail_write_gpa = Some(RESP_GPA);
            assert_eq!(ring(&mut session, &mut backend, None, 43), Err(-14));
            assert_eq!(backend.free_count, 1);
            assert!(!backend.control_publication_pending());
            assert!(session.has_pending_rpc_reply());

            // 4. Retrying CONTROL 41 still delivers INVALID_ADDRESS without resending CONTROL.
            backend.fail_write_gpa = None;
            assert_eq!(ring(&mut session, &mut backend, None, 41), Ok(()));
            assert_eq!(backend.control_count, 1);
            let (resp_id, reply_hdr) = answered(&mut backend);
            assert_eq!(resp_id, 41);
            assert_eq!(reply_hdr.rpc_result, rpc_result::INVALID_ADDRESS);
            assert_eq!(reply_hdr.rpc_result_private, rpc_result::INVALID_ADDRESS);
            let mut reply_payload_buf = [0u8; 0x28];
            let reply_payload = &mut reply_payload_buf[..hdr_len];
            backend
                .read_guest_mem(MSG_GPA + RPC_HEADER_BYTES as u64, reply_payload)
                .unwrap();
            assert_eq!(
                rd_u32(reply_payload, status_off),
                rpc_result::INVALID_ADDRESS
            );
        }
    }

    #[test]
    fn work_submit_doorbell_discovering_invalid_userd_preserves_control_reply_across_failed_free_ack(
    ) {
        for (func, hdr_len, status_off) in [
            (vgpu_func::GSP_RM_CONTROL, 0x28usize, 0x0cusize),
            (vgpu_func::RM_API_CONTROL, 0x20usize, 0x1cusize),
        ] {
            for free_object in [0x33u32, 0x11u32] {
                let mut session =
                    VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
                let mut backend = MockVgpuHostBackend::new(BASE_GPA);
                setup_test_session(&mut session, &mut backend);

                let frame_len = RPC_HEADER_BYTES + hdr_len + 0x20;
                let mut frame_buf = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
                let frame = &mut frame_buf[..frame_len];
                RpcHeader::request(func, (hdr_len + 0x20) as u32, 7, 1)
                    .encode(&mut frame[..RPC_HEADER_BYTES])
                    .unwrap();
                wr_u32(frame, RPC_HEADER_BYTES, 0x11);
                wr_u32(frame, RPC_HEADER_BYTES + 0x04, 0x22);
                wr_u32(frame, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
                if func == vgpu_func::GSP_RM_CONTROL {
                    wr_u32(frame, RPC_HEADER_BYTES + 0x10, 0x20);
                } else {
                    wr_u32(frame, RPC_HEADER_BYTES + 0x18, 0x20);
                }
                wr_u32(frame, RPC_HEADER_BYTES + hdr_len, 0x11);
                wr_u32(frame, RPC_HEADER_BYTES + hdr_len + 0x04, 0x33);

                // 1. CONTROL 41 succeeds in firmware, but initial publication fails transiently (-5).
                backend.control_publication_error = -5;
                assert_eq!(ring(&mut session, &mut backend, Some(frame), 41), Err(-5));
                assert!(backend.control_publication_pending());
                assert!(session.has_pending_rpc_reply());
                assert_eq!(backend.control_count, 1);

                // 2. A work-submit doorbell discovers CONTROL_PUBLICATION_INVALID_ADDRESS on the PF
                //    (setting `userd_lost` and returning EIO/-5) without updating the mediator's owed
                //    SUCCESS reply yet. Once recorded, clearing `control_publication_error` must not
                //    clear `userd_lost` or let publication succeed before owner FREE.
                backend.control_publication_error = CONTROL_PUBLICATION_INVALID_ADDRESS;
                assert_eq!(
                    backend.complete_control_publication().map_err(|_| -5),
                    Err(-5)
                );
                assert!(backend.userd_lost);
                backend.control_publication_error = 0;
                assert_eq!(
                    backend.complete_control_publication(),
                    Err(CONTROL_PUBLICATION_INVALID_ADDRESS)
                );
                assert!(backend.userd_lost);
                assert!(backend.control_publication_pending());
                assert!(session.has_pending_rpc_reply());

                // 3. Freeing the outer subdevice target (0x22) or an unrelated object (0x99) does
                //    not clear the publication latch or retire `userd_lost`: ownership belongs to
                //    the channel named in FIFO_UPDATE_CHANNEL_INFO parameters (0x33) or its root.
                for (seq, req_id, unrelated_object) in [(8u32, 42u32, 0x22u32), (9, 43, 0x99)] {
                    let mut unrelated_free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
                    RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, seq, 1)
                        .encode(&mut unrelated_free[..RPC_HEADER_BYTES])
                        .unwrap();
                    wr_u32(&mut unrelated_free, RPC_HEADER_BYTES, 0x11);
                    wr_u32(&mut unrelated_free, RPC_HEADER_BYTES + 4, 0);
                    wr_u32(&mut unrelated_free, RPC_HEADER_BYTES + 8, unrelated_object);
                    assert_eq!(
                        ring(&mut session, &mut backend, Some(&unrelated_free), req_id),
                        Ok(())
                    );
                    assert!(backend.control_publication_pending());
                    assert!(backend.userd_lost);
                    assert!(session.has_pending_rpc_reply());
                }
                assert_eq!(backend.free_count, 2);

                // 4. The owner's FREE (either the parameter-named channel 0x33 or root 0x11)
                //    clears the PF latch while preserving the terminal INVALID_ADDRESS result, and
                //    its responseId write fails (-14). The mediator rewrites CONTROL 41's owed
                //    reply to INVALID_ADDRESS instead of dropping it.
                let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
                RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 10, 1)
                    .encode(&mut free[..RPC_HEADER_BYTES])
                    .unwrap();
                wr_u32(&mut free, RPC_HEADER_BYTES, 0x11);
                wr_u32(&mut free, RPC_HEADER_BYTES + 4, 0);
                wr_u32(&mut free, RPC_HEADER_BYTES + 8, free_object);
                backend.write_guest_mem(MSG_GPA, &free).unwrap();
                backend.fail_write_gpa = Some(RESP_GPA);
                assert_eq!(ring(&mut session, &mut backend, None, 44), Err(-14));
                assert_eq!(backend.free_count, 3);
                assert!(!backend.control_publication_pending());
                assert!(session.has_pending_rpc_reply());

                // 5. Retrying CONTROL 41 still delivers INVALID_ADDRESS without resending CONTROL.
                backend.fail_write_gpa = None;
                assert_eq!(ring(&mut session, &mut backend, None, 41), Ok(()));
                assert_eq!(backend.control_count, 1);
                let (resp_id, reply_hdr) = answered(&mut backend);
                assert_eq!(resp_id, 41);
                assert_eq!(reply_hdr.rpc_result, rpc_result::INVALID_ADDRESS);
                assert_eq!(reply_hdr.rpc_result_private, rpc_result::INVALID_ADDRESS);
                let mut reply_payload_buf = [0u8; 0x28];
                let reply_payload = &mut reply_payload_buf[..hdr_len];
                backend
                    .read_guest_mem(MSG_GPA + RPC_HEADER_BYTES as u64, reply_payload)
                    .unwrap();
                assert_eq!(
                    rd_u32(reply_payload, status_off),
                    rpc_result::INVALID_ADDRESS
                );
            }
        }
    }

    #[test]
    fn fragmented_dma_set_continuation_bypasses_pending_pd_hold() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        session.msg_buf_bytes = 8192;
        backend.control_publication_error = -5;

        // 1. Original SET_PAGE_DIRECTORY returns TIMEOUT and fails responseId write -> owed reply
        //    with pending page-directory hold.
        let mut orig_set = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 1, 1)
            .encode(&mut orig_set[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut orig_set, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut orig_set, RPC_HEADER_BYTES + 0x04, 0x22);
        backend.fail_write_gpa = Some(RESP_GPA);
        backend.control_status = 0x0000_0065;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&orig_set), 1001),
            Err(-14)
        );
        assert!(backend.control_publication_pending());

        // 2. Fragmented GSP_RM_CONTROL for DMA_SET_PAGE_DIRECTORY: first 4096-byte chunk declares
        //    params_size = 4096 (total 4096 + 0x28 + 32 > 4096), followed by final CONTINUATION_RECORD.
        let total_params = 4096u32;
        let mut first_chunk = [0u8; VGPU_MAX_SINGLE_RPC_BYTES];
        RpcHeader::request(
            vgpu_func::GSP_RM_CONTROL,
            (VGPU_MAX_SINGLE_RPC_BYTES - RPC_HEADER_BYTES) as u32,
            2,
            1,
        )
        .encode(&mut first_chunk[..RPC_HEADER_BYTES])
        .unwrap();
        wr_u32(&mut first_chunk, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut first_chunk, RPC_HEADER_BYTES + 0x04, 0x22);
        wr_u32(
            &mut first_chunk,
            RPC_HEADER_BYTES + 0x08,
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
        );
        wr_u32(&mut first_chunk, RPC_HEADER_BYTES + 0x10, total_params);

        backend.fail_write_gpa = None;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&first_chunk), 1002),
            Ok(())
        );
        assert!(session.large_rpc_active);

        const REMAINING: usize = (RPC_HEADER_BYTES + 0x28 + 4096) - VGPU_MAX_SINGLE_RPC_BYTES;
        let mut cont = [0u8; RPC_HEADER_BYTES + REMAINING];
        RpcHeader::request(vgpu_func::CONTINUATION_RECORD, REMAINING as u32, 3, 1)
            .encode(&mut cont[..RPC_HEADER_BYTES])
            .unwrap();
        let before = backend.control_count;
        assert_eq!(ring(&mut session, &mut backend, Some(&cont), 1003), Ok(()));
        assert_eq!(backend.control_count, before + 1);
        let (ack_id, reply_hdr) = answered(&mut backend);
        assert_eq!(
            (ack_id, reply_hdr.function, reply_hdr.rpc_result),
            (1003, vgpu_func::GSP_RM_CONTROL, rpc_result::SUCCESS)
        );
    }

    #[test]
    fn full_queue_complete_free_returns_ebusy_instead_of_generic_completion_error() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);
        backend.control_publication_error = -5;
        backend.fail_write_gpa = Some(RESP_GPA);
        backend.control_status = 0x0000_0065;

        let mut orig_set = [0u8; RPC_HEADER_BYTES + 0x30];
        RpcHeader::request(vgpu_func::SET_PAGE_DIRECTORY, 0x30, 1, 1)
            .encode(&mut orig_set[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut orig_set, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut orig_set, RPC_HEADER_BYTES + 0x04, 0x22);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&orig_set), 1101),
            Err(-14)
        );

        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 2, 1)
            .encode(&mut free_frame[..RPC_HEADER_BYTES])
            .unwrap();
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 1102),
            Err(-14)
        );

        let mut bad_rm_api = [0u8; RPC_HEADER_BYTES + 0x20];
        RpcHeader::request(vgpu_func::RM_API_CONTROL, 0x20, 3, 1)
            .encode(&mut bad_rm_api[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(
            &mut bad_rm_api,
            RPC_HEADER_BYTES + 0x08,
            CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
        );
        wr_u32(&mut bad_rm_api, RPC_HEADER_BYTES + 0x18, 0x1000_0000);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&bad_rm_api), 1103),
            Err(-14)
        );
        assert_eq!(
            ring(&mut session, &mut backend, Some(&bad_rm_api), 1104),
            Err(-14)
        );

        // Queue is now full (4/4 owed replies) with 1 spare frame left.
        // A validated complete FREE must return -16 (capacity refusal), not -5.
        let frees_before = backend.free_count;
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 1105),
            Err(-16)
        );
        assert_eq!(backend.free_count, frees_before);

        // A malformed (short) FREE remains outside the recovery exception and hits -5.
        let mut short_free = [0u8; RPC_HEADER_BYTES + 4];
        RpcHeader::request(vgpu_func::FREE, 4, 4, 1)
            .encode(&mut short_free[..RPC_HEADER_BYTES])
            .unwrap();
        assert_eq!(
            ring(&mut session, &mut backend, Some(&short_free), 1106),
            Err(-5)
        );
    }

    #[test]
    fn unsupported_vgx_version_preserves_owed_free_until_acknowledged() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. FREE succeeds, but responseId write fails -> FREE reply stays owed.
        let mut free_frame = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 1, 1)
            .encode(&mut free_frame[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x22);
        backend.fail_write_gpa = Some(RESP_GPA);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free_frame), 1201),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);

        // 2. SET_GUEST_SYSTEM_INFO with unsupported VGX (0x30, 0x0b) also fails responseId write.
        let mut old_vgx = [0u8; RPC_HEADER_BYTES + 8];
        RpcHeader::request(vgpu_func::SET_GUEST_SYSTEM_INFO, 8, 2, 1)
            .encode(&mut old_vgx[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut old_vgx, RPC_HEADER_BYTES, 0x30);
        wr_u32(&mut old_vgx, RPC_HEADER_BYTES + 4, 0x0b);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&old_vgx), 1202),
            Err(-14)
        );

        // 3. Retrying the FREE request ID still delivers the original FREE reply without re-running it.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, None, 1201), Ok(()));
        assert_eq!(backend.free_count, 1);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (1201, vgpu_func::FREE, rpc_result::SUCCESS)
        );

        // 4. Retrying the SET_GUEST_SYSTEM_INFO request ID delivers NOT_SUPPORTED with original version fields.
        assert_eq!(ring(&mut session, &mut backend, None, 1202), Ok(()));
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (
                ack_id,
                resp.function,
                resp.rpc_result,
                resp.rpc_result_private
            ),
            (
                1202,
                vgpu_func::SET_GUEST_SYSTEM_INFO,
                rpc_result::NOT_SUPPORTED,
                rpc_result::NOT_SUPPORTED
            )
        );
        let mut ver = [0u8; 8];
        backend
            .read_guest_mem(MSG_GPA + RPC_HEADER_BYTES as u64, &mut ver)
            .unwrap();
        assert_eq!((rd_u32(&ver, 0), rd_u32(&ver, 4)), (0x30, 0x0b));
    }

    #[test]
    fn short_vgx_refusals_do_not_exhaust_request_frames() {
        for vgx_payload_len in [8usize, 16usize] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);

            // 1. One FREE and two unsupported 8-byte or 16-byte VGX requests all fail their
            //    responseId write.
            backend.fail_write_gpa = Some(RESP_GPA);
            let mut free_frame = [0u8; RPC_HEADER_BYTES + 16];
            RpcHeader::request(vgpu_func::FREE, 16, 1, 1)
                .encode(&mut free_frame[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut free_frame, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut free_frame, RPC_HEADER_BYTES + 4, 0x22);
            wr_u32(&mut free_frame, RPC_HEADER_BYTES + 8, 0x33);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&free_frame), 1210),
                Err(-14)
            );

            let mut old_vgx_buf = [0u8; RPC_HEADER_BYTES + 16];
            let old_vgx = &mut old_vgx_buf[..RPC_HEADER_BYTES + vgx_payload_len];
            RpcHeader::request(
                vgpu_func::SET_GUEST_SYSTEM_INFO,
                vgx_payload_len as u32,
                2,
                1,
            )
            .encode(&mut old_vgx[..RPC_HEADER_BYTES])
            .unwrap();
            wr_u32(old_vgx, RPC_HEADER_BYTES, 0x30);
            wr_u32(old_vgx, RPC_HEADER_BYTES + 4, 0x0b);
            if vgx_payload_len == 16 {
                wr_u32(old_vgx, RPC_HEADER_BYTES + 8, 0xdead_beef);
                wr_u32(old_vgx, RPC_HEADER_BYTES + 12, 0xfeed_face);
            }
            assert_eq!(
                ring(&mut session, &mut backend, Some(old_vgx), 1211),
                Err(-14)
            );

            RpcHeader::request(
                vgpu_func::SET_GUEST_SYSTEM_INFO,
                vgx_payload_len as u32,
                3,
                1,
            )
            .encode(&mut old_vgx[..RPC_HEADER_BYTES])
            .unwrap();
            assert_eq!(
                ring(&mut session, &mut backend, Some(old_vgx), 1212),
                Err(-14)
            );

            // 2. Restore response writes and submit a supported VGX negotiation with a fresh
            //    request ID without first replaying the refused IDs: frames must not be exhausted.
            backend.fail_write_gpa = None;
            let mut ok_vgx_buf = [0u8; RPC_HEADER_BYTES + 16];
            let ok_vgx = &mut ok_vgx_buf[..RPC_HEADER_BYTES + vgx_payload_len];
            RpcHeader::request(
                vgpu_func::SET_GUEST_SYSTEM_INFO,
                vgx_payload_len as u32,
                4,
                1,
            )
            .encode(&mut ok_vgx[..RPC_HEADER_BYTES])
            .unwrap();
            wr_u32(ok_vgx, RPC_HEADER_BYTES, VGX_MAJOR_VERSION_NUMBER_620);
            wr_u32(ok_vgx, RPC_HEADER_BYTES + 4, VGX_MINOR_VERSION_NUMBER_620);
            assert_eq!(ring(&mut session, &mut backend, Some(ok_vgx), 1213), Ok(()));
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result, resp.length),
                (
                    1213,
                    vgpu_func::SET_GUEST_SYSTEM_INFO,
                    rpc_result::SUCCESS,
                    (RPC_HEADER_BYTES + vgx_payload_len) as u32,
                )
            );
            assert!(!session.has_pending_rpc_reply());

            // 3. Also verify that replaying a 16-byte inline refusal preserves its full declared
            //    payload.
            if vgx_payload_len == 16 {
                backend.fail_write_gpa = Some(RESP_GPA);
                RpcHeader::request(vgpu_func::SET_GUEST_SYSTEM_INFO, 16, 5, 1)
                    .encode(&mut old_vgx[..RPC_HEADER_BYTES])
                    .unwrap();
                assert_eq!(
                    ring(&mut session, &mut backend, Some(old_vgx), 1214),
                    Err(-14)
                );
                backend.fail_write_gpa = None;
                // Overwrite the tail markers in guest msgBuf so replay must restore them.
                backend
                    .write_guest_mem(MSG_GPA + (RPC_HEADER_BYTES + 8) as u64, &[0u8; 8])
                    .unwrap();
                assert_eq!(ring(&mut session, &mut backend, None, 1214), Ok(()));
                let (ack_id, resp) = answered(&mut backend);
                assert_eq!(
                    (ack_id, resp.function, resp.rpc_result, resp.length),
                    (
                        1214,
                        vgpu_func::SET_GUEST_SYSTEM_INFO,
                        rpc_result::NOT_SUPPORTED,
                        (RPC_HEADER_BYTES + 16) as u32,
                    )
                );
                let mut tail = [0u8; 8];
                backend
                    .read_guest_mem(MSG_GPA + (RPC_HEADER_BYTES + 8) as u64, &mut tail)
                    .unwrap();
                assert_eq!(
                    (rd_u32(&tail, 0), rd_u32(&tail, 4)),
                    (0xdead_beef, 0xfeed_face)
                );
            }
        }
    }

    #[test]
    fn short_page_directory_refusals_do_not_exhaust_request_frames_for_recovery_free() {
        for (func, hdr_len, size_off, status_off) in [
            (vgpu_func::RM_API_CONTROL, 0x20usize, 0x18usize, 0x1cusize),
            (vgpu_func::GSP_RM_CONTROL, 0x28usize, 0x10usize, 0x0cusize),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.enforce_registered_clients = true;

            // Register client 0x11 via ALLOC_OBJECT(NV01_ROOT_CLIENT) to exercise both root classes.
            let mut alloc_root_client = [0u8; RPC_HEADER_BYTES + 24];
            RpcHeader::request(vgpu_func::ALLOC_OBJECT, 24, 1, 1)
                .encode(&mut alloc_root_client[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES + 0x04, 0);
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES + 0x08, 0x11);
            wr_u32(
                &mut alloc_root_client,
                RPC_HEADER_BYTES + 0x0c,
                rm_class::NV01_ROOT_CLIENT,
            );
            assert_eq!(
                ring(&mut session, &mut backend, Some(&alloc_root_client), 1220),
                Ok(())
            );
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result),
                (1220, vgpu_func::ALLOC_OBJECT, rpc_result::SUCCESS)
            );

            // 1. A channel CONTROL remains owed because publication returns -5 (holds 1 frame).
            backend.control_publication_error = -5;
            backend.control_status = rpc_result::SUCCESS;
            let mut ch_update = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, (0x28 + 0x20) as u32, 2, 1)
                .encode(&mut ch_update[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut ch_update, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x10, 0x20);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28, 0x11);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28 + 0x04, 0x33);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&ch_update), 1221),
                Err(-5)
            );

            // 2. Two short DMA UNSET controls fail their responseId writes. They must be stored
            //    inline (ShortError) rather than holding request frames.
            backend.fail_write_gpa = Some(RESP_GPA);
            let mut short_unset_buf = [0u8; RPC_HEADER_BYTES + 0x28];
            let short_unset = &mut short_unset_buf[..RPC_HEADER_BYTES + hdr_len];
            wr_u32(short_unset, RPC_HEADER_BYTES, 0x11);
            wr_u32(short_unset, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(
                short_unset,
                RPC_HEADER_BYTES + 0x08,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
            );
            wr_u32(short_unset, RPC_HEADER_BYTES + size_off, 0);
            for (seq, req_id) in [(3u32, 1222u32), (4, 1223)] {
                RpcHeader::request(func, hdr_len as u32, seq, 1)
                    .encode(&mut short_unset[..RPC_HEADER_BYTES])
                    .unwrap();
                wr_u32(
                    short_unset,
                    RPC_HEADER_BYTES + status_off,
                    rpc_result::RPC_PENDING,
                );
                assert_eq!(
                    ring(&mut session, &mut backend, Some(short_unset), req_id),
                    Err(-14)
                );
            }

            // 3. Writes recover: an owner FREE must still find a spare frame and reach rm_free
            //    without replaying either refusal first.
            backend.fail_write_gpa = None;
            let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
            RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 5, 1)
                .encode(&mut free[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut free, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut free, RPC_HEADER_BYTES + 0x04, 0);
            wr_u32(&mut free, RPC_HEADER_BYTES + 0x08, 0x33);
            assert_eq!(ring(&mut session, &mut backend, Some(&free), 1224), Ok(()));
            assert_eq!(backend.free_count, 1);
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result),
                (1224, vgpu_func::FREE, rpc_result::SUCCESS)
            );
            assert!(!backend.control_publication_pending());

            // 4. Also verify a short refusal replay restores both RPC header and embedded status
            //    from inline storage after guest msgBuf is clobbered.
            backend.fail_write_gpa = Some(RESP_GPA);
            RpcHeader::request(func, hdr_len as u32, 6, 1)
                .encode(&mut short_unset[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(
                short_unset,
                RPC_HEADER_BYTES + status_off,
                rpc_result::RPC_PENDING,
            );
            assert_eq!(
                ring(&mut session, &mut backend, Some(short_unset), 1225),
                Err(-14)
            );
            backend.fail_write_gpa = None;
            backend
                .write_guest_mem(
                    MSG_GPA + (RPC_HEADER_BYTES + status_off) as u64,
                    &0u32.to_le_bytes(),
                )
                .unwrap();
            assert_eq!(ring(&mut session, &mut backend, None, 1225), Ok(()));
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result, resp.length),
                (
                    1225,
                    func,
                    crate::rmapi::status::INVALID_PARAM_STRUCT.0,
                    (RPC_HEADER_BYTES + hdr_len) as u32,
                )
            );
            let mut emb = [0u8; 4];
            backend
                .read_guest_mem(MSG_GPA + (RPC_HEADER_BYTES + status_off) as u64, &mut emb)
                .unwrap();
            assert_eq!(
                u32::from_le_bytes(emb),
                crate::rmapi::status::INVALID_PARAM_STRUCT.0
            );
        }
    }

    #[test]
    fn mock_pf_rejects_malformed_and_duplicate_roots_before_registering_client() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.enforce_registered_clients = true;
        let mut params = [0u8; 32];

        // 1. Mismatched object != client -> INVALID_OBJECT_HANDLE, must not register client.
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x12, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::INVALID_OBJECT_HANDLE.0
        );
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x12, rm_class::NV01_ROOT, &mut []),
            crate::rmapi::status::INVALID_OBJECT_HANDLE.0
        );
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY, &mut params),
            crate::rmapi::status::INVALID_CLIENT.0
        );

        // 2. Nonzero parent -> OBJECT_NOT_FOUND, must not register client.
        assert_eq!(
            backend.rm_alloc(0x11, 0x99, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::OBJECT_NOT_FOUND.0
        );
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY, &mut params),
            crate::rmapi::status::INVALID_CLIENT.0
        );

        // 3. Zero client with zero object & zero parent -> INVALID_CLIENT.
        assert_eq!(
            backend.rm_alloc(0, 0, 0, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::INVALID_CLIENT.0
        );

        // 4. Valid root succeeds and registers client; duplicate root returns INSERT_DUPLICATE_NAME
        //    (even before parent check, matching PF `check_new_root` order).
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );
        assert_eq!(
            backend.rm_alloc(0x11, 0x99, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT, &mut []),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );

        // 5. Capacity full for a valid new root returns NO_MEMORY.
        for c in 0x12u32..(0x12 + 15) {
            assert_eq!(
                backend.rm_alloc(c, 0, c, rm_class::NV01_ROOT, &mut []),
                rpc_result::SUCCESS
            );
        }
        assert_eq!(
            backend.rm_alloc(0x99, 0, 0x99, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::NO_MEMORY.0
        );
    }

    #[test]
    fn mock_session_retire_clears_registrations_tsgs_and_publication_state() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.enforce_registered_clients = true;
        setup_test_session(&mut session, &mut backend);

        // Allocate root 0x11 and a TSG under it, plus record a pending page-directory hold.
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );
        // Duplicate before retirement fails.
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                0xa06c_0001,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            rpc_result::SUCCESS
        );
        backend.control_status = 0x0000_0065;
        backend.page_directory_outcome = MockPageDirectoryOutcome::PostPublicationWaitFailure;
        let mut set_params = [0u8; 32];
        wr_u32(&mut set_params, 0x10, 0x33);
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            0x0000_0065
        );
        assert!(backend.control_publication_pending());
        assert!(backend.page_directory_reply_outstanding);

        // Complete teardown: session retires and clears mock session-owned state.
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

        assert!(!backend.control_publication_pending());
        assert!(!backend.page_directory_reply_outstanding);
        assert!(backend.page_directory_hold.is_none());

        // Fresh setup: the same root handle 0x11 succeeds, while old TSG is gone.
        setup_test_session(&mut session, &mut backend);
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );
        backend.control_status = rpc_result::SUCCESS;
        // Short parameter blocks must be rejected before TSG lookup.
        assert_eq!(
            backend.rm_control(
                0x11,
                0xa06c_0001,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut []
            ),
            rpc_result::INVALID_PARAM_STRUCT
        );
        let mut promote_params = [0u8; 0x54];
        wr_u32(&mut promote_params, 0x50, 2);
        assert_eq!(
            backend.rm_control(
                0x11,
                0xa06c_0001,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut promote_params
            ),
            rpc_result::INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn mock_tsg_alloc_enforces_tracking_capacity_boundary() {
        const CAP: u32 = crate::gpu_nice::MAX_TRACKED_TSGS as u32;
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.enforce_registered_clients = true;
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );
        let mut promote_params = [0u8; 0x54];
        wr_u32(&mut promote_params, 0x50, 2);

        for i in 0..CAP {
            assert_eq!(
                backend.rm_alloc(
                    0x11,
                    0x22,
                    0xa06c_0001 + i,
                    rm_class::KEPLER_CHANNEL_GROUP_A,
                    &mut []
                ),
                rpc_result::SUCCESS
            );
            if i == 0 {
                // Duplicate live TSG must return INSERT_DUPLICATE_NAME without consuming a slot.
                assert_eq!(
                    backend.rm_alloc(
                        0x11,
                        0x22,
                        0xa06c_0001,
                        rm_class::KEPLER_CHANNEL_GROUP_A,
                        &mut []
                    ),
                    crate::rmapi::status::INSERT_DUPLICATE_NAME.0
                );
            }
        }
        // Duplicate at full capacity still returns INSERT_DUPLICATE_NAME before capacity check.
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                0xa06c_0001,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        // (CAP + 1)th distinct TSG must fail with INVALID_STATE (matching PF ENOSPC -> INVALID_STATE).
        let overflow_handle = 0xa06c_0001 + CAP;
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                overflow_handle,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        // Short parameter blocks are rejected before TSG lookup.
        assert_eq!(
            backend.rm_control(
                0x11,
                0xa06c_0001 + CAP - 1,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut []
            ),
            rpc_result::INVALID_PARAM_STRUCT
        );
        // Last tracked TSG promotes with a complete parameter block; rejected overflow TSG does not.
        assert_eq!(
            backend.rm_control(
                0x11,
                0xa06c_0001 + CAP - 1,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut promote_params
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(
            backend.rm_control(
                0x11,
                overflow_handle,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut promote_params
            ),
            rpc_result::INVALID_OBJECT_HANDLE
        );
        // Freeing one slot allows allocating and promoting a new TSG.
        assert_eq!(
            backend.rm_free(0x11, 0x22, 0xa06c_0001),
            rpc_result::SUCCESS
        );
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                overflow_handle,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(
            backend.rm_control(
                0x11,
                overflow_handle,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut promote_params
            ),
            rpc_result::SUCCESS
        );

        // Failed device FREE preserves child TSGs; confirmed device FREE releases all child TSGs.
        backend.free_status = crate::rmapi::status::INVALID_STATE.0;
        assert_eq!(
            backend.rm_free(0x11, 0x11, 0x22),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(
            backend.rm_control(
                0x11,
                overflow_handle,
                CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                &mut promote_params
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                0xa06c_0001,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            crate::rmapi::status::INVALID_STATE.0
        );

        backend.free_status = rpc_result::SUCCESS;
        assert_eq!(backend.rm_free(0x11, 0x11, 0x22), rpc_result::SUCCESS);
        // Every former child TSG of device 0x22 must be removed, not just overflow_handle.
        for handle in (0xa06c_0001 + 1..0xa06c_0001 + CAP).chain(core::iter::once(overflow_handle))
        {
            assert_eq!(
                backend.rm_control(
                    0x11,
                    handle,
                    CTRL_CMD_TSG_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                    &mut promote_params
                ),
                rpc_result::INVALID_OBJECT_HANDLE
            );
        }
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x22,
                0xa06c_0001,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut []
            ),
            rpc_result::SUCCESS
        );
    }

    #[test]
    fn mock_page_directory_transport_timeout_vs_ambiguous_result() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        let mut set_params = [0u8; 32];
        wr_u32(&mut set_params, 0x10, 0x33);

        // 1. Pre-publication timeout returns TIMEOUT without creating a hold or outstanding reply.
        backend.page_directory_outcome = MockPageDirectoryOutcome::PrePublicationError;
        backend.control_status = 0x0000_0065;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            0x0000_0065
        );
        assert!(backend.page_directory_hold.is_none());
        assert!(!backend.page_directory_reply_outstanding);
        assert_eq!(backend.complete_control_publication(), Ok(()));

        // 2. Firmware-returned TIMEOUT establishes a hold without an outstanding late reply, so
        //    the next covering SET clears the hold immediately.
        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = 0x0000_0065;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            0x0000_0065
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(!backend.page_directory_reply_outstanding);
        assert_eq!(backend.complete_control_publication(), Err(-5));

        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());

        // 3. Post-publication wait timeout marks reply outstanding; covering SET returns
        //    BUSY_RETRY until the late reply settles, then succeeds and clears hold.
        backend.page_directory_outcome = MockPageDirectoryOutcome::PostPublicationWaitFailure;
        backend.control_status = 0x0000_0065;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            0x0000_0065
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(backend.page_directory_reply_outstanding);
        assert_eq!(backend.complete_control_publication(), Err(-16));

        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            crate::rmapi::status::BUSY_RETRY.0
        );
        assert!(backend.page_directory_hold.is_some());

        backend.page_directory_reply_outstanding = false;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());

        // 4. Received-but-ambiguous reply (e.g. UNSET_PAGE_DIRECTORY missing RM status header)
        //    always returns INVALID_STATE (even if control_status holds a prior definite
        //    rejection) and records a hold with no late reply outstanding; an unrelated request
        //    remains fenced, while a covering retry clears the hold without simulating a late
        //    reply.
        let mut unset_params = [0u8; 8];
        wr_u32(&mut unset_params, 0x00, 0x33);
        let mut other_set_params = [0u8; 32];
        wr_u32(&mut other_set_params, 0x10, 0x44);
        backend.page_directory_outcome = MockPageDirectoryOutcome::AmbiguousReceivedReply;
        backend.control_status = rpc_result::INVALID_ARGUMENT;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                &mut unset_params
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(!backend.page_directory_reply_outstanding);
        assert_eq!(backend.complete_control_publication(), Err(-5));
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                &mut other_set_params
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        // Pre-publication failure on a covering retry with default SUCCESS control_status must
        // still return a failure status and preserve the existing settled hold.
        backend.page_directory_outcome = MockPageDirectoryOutcome::PrePublicationError;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                &mut unset_params
            ),
            crate::rmapi::status::TIMEOUT.0
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(!backend.page_directory_reply_outstanding);
        // Covering retry with a successful firmware reply clears the hold immediately without
        // needing a late-reply drain.
        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
                &mut unset_params
            ),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());

        // 5. Post-publication non-timeout wait error (e.g. INVALID_STATE) marks the reply
        //    stale/outstanding independent of status 0x65, and a PostPublicationWaitFailure with
        //    default SUCCESS control_status still reports a failure status.
        backend.page_directory_outcome = MockPageDirectoryOutcome::PostPublicationWaitFailure;
        backend.control_status = crate::rmapi::status::INVALID_STATE.0;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(backend.page_directory_reply_outstanding);
        assert_eq!(backend.complete_control_publication(), Err(-16));

        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            crate::rmapi::status::BUSY_RETRY.0
        );
        backend.page_directory_reply_outstanding = false;
        // Post-publication wait failure on a settled covering retry with default SUCCESS status
        // must not clear the hold early and must record the new outstanding reply.
        backend.page_directory_outcome = MockPageDirectoryOutcome::PostPublicationWaitFailure;
        backend.control_status = rpc_result::SUCCESS;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            crate::rmapi::status::TIMEOUT.0
        );
        assert!(backend.page_directory_hold.is_some());
        assert!(backend.page_directory_reply_outstanding);
        backend.page_directory_reply_outstanding = false;
        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut set_params),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());
    }

    #[test]
    fn mock_read_fault_bounds_and_pd_hold_fb_pdb_validation() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        let mut one = [0u8; 1];

        // Read-fault injection must not overflow on a 1-byte read at u64::MAX.
        backend.fail_read_gpa = Some(u64::MAX);
        assert_eq!(backend.read_guest_mem(u64::MAX, &mut one), Err(-14));
        backend.fail_read_gpa = Some(BASE_GPA);
        assert_eq!(backend.read_guest_mem(u64::MAX, &mut one), Err(-14));
        assert_eq!(backend.read_guest_mem(BASE_GPA, &mut one), Err(-14));
        assert_eq!(backend.read_guest_mem(BASE_GPA + 1, &mut one), Ok(()));
        backend.fail_read_gpa = None;

        // Framebuffer PDB range validation must reject out-of-range PDBs before clearing a hold.
        backend.fb_limit_bytes = 0x4000;
        let mut hold_params = [0u8; 32];
        wr_u64(&mut hold_params, 0x00, 0x1000);
        wr_u32(&mut hold_params, 0x08, 1);
        wr_u32(&mut hold_params, 0x0c, 0); // VIDMEM
        wr_u32(&mut hold_params, 0x10, 0x33);
        backend.page_directory_outcome = MockPageDirectoryOutcome::AmbiguousReceivedReply;
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                &mut hold_params
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.page_directory_hold.is_some());

        backend.page_directory_outcome = MockPageDirectoryOutcome::FirmwareReply;
        backend.control_status = rpc_result::SUCCESS;

        // PDB starting at fb_limit_bytes must return INVALID_ADDRESS and keep the hold active.
        let mut at_limit = hold_params;
        wr_u64(&mut at_limit, 0x00, 0x4000);
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut at_limit),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert!(backend.page_directory_hold.is_some());

        // PDB straddling fb_limit_bytes must also return INVALID_ADDRESS and keep the hold active.
        let mut straddling = hold_params;
        wr_u64(&mut straddling, 0x00, 0x3800);
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut straddling),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert!(backend.page_directory_hold.is_some());

        // PDB ending exactly at fb_limit_bytes (0x3000 + 0x1000 == 0x4000) clears the hold.
        let mut exact_end = hold_params;
        wr_u64(&mut exact_end, 0x00, 0x3000);
        assert_eq!(
            backend.rm_control(0x11, 0x22, CTRL_CMD_DMA_SET_PAGE_DIRECTORY, &mut exact_end),
            rpc_result::SUCCESS
        );
        assert!(backend.page_directory_hold.is_none());
    }

    #[test]
    fn mock_fifo_update_client_order_channel_capacity_and_device_free_publication_retire() {
        const CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO: u32 = 0x2080_1116;
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.enforce_registered_clients = true;
        backend.enforce_live_channels = true;
        assert_eq!(
            backend.rm_alloc(0x11, 0, 0x11, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );
        let mut dev_params = [0u8; 56];
        assert_eq!(
            backend.rm_alloc(0x11, 0x11, 0x22, rm_class::NV01_DEVICE_0, &mut dev_params),
            rpc_result::SUCCESS
        );

        let mut ch_alloc_params = [0u8; 0xd8];
        wr_u32(&mut ch_alloc_params, 0x30, 1);
        backend.fb_limit_bytes = 0x2000;
        // Client resolution must run before root-name, class, or parameter-length checks (matching PF).
        let mut unreg_chid = 0xdead_beefu32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x99,
                0x22,
                0x34,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                0,
                &mut [],
                &mut unreg_chid,
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert_eq!(unreg_chid, 0xdead_beef);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x99,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut [],
                &mut unreg_chid,
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert_eq!(unreg_chid, 0xdead_beef);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x99,
                0x22,
                0x99,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut [],
                &mut unreg_chid,
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert_eq!(unreg_chid, 0xdead_beef);
        assert_eq!(backend.live_channels.iter().flatten().count(), 0);

        // Channel handle matching the guest root must fail with INSERT_DUPLICATE_NAME immediately
        // after client resolution and before class, length, or parent validation.
        let mut root_dup_chid = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x11,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                0,
                &mut [],
                &mut root_dup_chid,
            ),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        assert_eq!(root_dup_chid, u32::MAX);
        let mut root_dup_parent_params = ch_alloc_params;
        wr_u64(&mut root_dup_parent_params, 0x38, 0x1000);
        wr_u64(&mut root_dup_parent_params, 0x40, 0x1000);
        wr_u32(&mut root_dup_parent_params, 0x48, 2); // ADDR_FBMEM
        wr_u32(&mut root_dup_parent_params, 0x98, 0x7f00_0001);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x11,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut root_dup_parent_params,
                &mut root_dup_chid,
            ),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        assert_eq!(root_dup_chid, u32::MAX);
        wr_u32(&mut root_dup_parent_params, 0x98, 0);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x11,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut root_dup_parent_params,
                &mut root_dup_chid,
            ),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        assert_eq!(root_dup_chid, u32::MAX);
        assert_eq!(backend.live_channels.iter().flatten().count(), 0);

        // Missing, undersized, misaligned, out-of-bounds, or non-framebuffer instance backing must
        // fail before taking a slot or mutating chid_out (use automatic CHID u32::MAX so any early
        // CHID write would clobber it to 0).
        let mut no_inst_chid = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut no_inst_chid,
            ),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert_eq!(no_inst_chid, u32::MAX);
        // Non-framebuffer (sysmem) aperture must fail with NOT_SUPPORTED.
        wr_u64(&mut ch_alloc_params, 0x38, 0x1000);
        wr_u64(&mut ch_alloc_params, 0x40, 0x1000);
        wr_u32(&mut ch_alloc_params, 0x48, 1); // ADDR_SYSMEM
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut no_inst_chid,
            ),
            crate::rmapi::status::NOT_SUPPORTED.0
        );
        assert_eq!(no_inst_chid, u32::MAX);
        // Nonzero undersized framebuffer descriptor (< 0x1000) must fail with INVALID_ADDRESS.
        wr_u64(&mut ch_alloc_params, 0x38, 0x1000);
        wr_u64(&mut ch_alloc_params, 0x40, 1);
        wr_u32(&mut ch_alloc_params, 0x48, 2); // ADDR_FBMEM
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut no_inst_chid,
            ),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert_eq!(no_inst_chid, u32::MAX);
        // Misaligned framebuffer base within fb_limit_bytes must fail with INVALID_ADDRESS.
        wr_u64(&mut ch_alloc_params, 0x38, 0x1);
        wr_u64(&mut ch_alloc_params, 0x40, 0x1000);
        wr_u32(&mut ch_alloc_params, 0x48, 2); // ADDR_FBMEM
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut no_inst_chid,
            ),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert_eq!(no_inst_chid, u32::MAX);
        // Framebuffer descriptor starting inside and extending past fb_limit_bytes (0x2000) must
        // fail with INVALID_ADDRESS without mutating chid_out or inserting a channel.
        wr_u64(&mut ch_alloc_params, 0x38, 0x1000);
        wr_u64(&mut ch_alloc_params, 0x40, 0x2000);
        wr_u32(&mut ch_alloc_params, 0x48, 2); // ADDR_FBMEM
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut no_inst_chid,
            ),
            crate::rmapi::status::INVALID_ADDRESS.0
        );
        assert_eq!(no_inst_chid, u32::MAX);
        assert_eq!(backend.live_channels.iter().flatten().count(), 0);
        // Descriptor ending exactly at fb_limit_bytes (0x1000 + 0x1000 == 0x2000) is valid.
        wr_u64(&mut ch_alloc_params, 0x38, 0x1000);
        wr_u64(&mut ch_alloc_params, 0x40, 0x1000);
        wr_u32(&mut ch_alloc_params, 0x48, 2); // ADDR_FBMEM

        // Unmapped engine selector (>= 64 or absent from engine_runlists) must fail with
        // INVALID_STATE before reserving a CHID, leaving chid_out and channel table unchanged.
        let mut unmapped_eng_params = ch_alloc_params;
        wr_u32(&mut unmapped_eng_params, 0x30, 0x40);
        let mut unmapped_chid = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut unmapped_eng_params,
                &mut unmapped_chid,
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(unmapped_chid, u32::MAX);
        wr_u32(&mut unmapped_eng_params, 0x30, 2);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut unmapped_eng_params,
                &mut unmapped_chid,
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(unmapped_chid, u32::MAX);
        // Mapped runlist outside the PF's 16-slot VF runlist table must also fail with
        // INVALID_STATE before reserving a CHID, leaving chid_out and channel table unchanged.
        backend.set_engine_runlist(3, Some(16));
        wr_u32(&mut unmapped_eng_params, 0x30, 3);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut unmapped_eng_params,
                &mut unmapped_chid,
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(unmapped_chid, u32::MAX);
        assert_eq!(backend.live_channels.iter().flatten().count(), 0);
        backend.set_engine_runlist(3, None);
        // Confirm physical CHID 0 was not consumed by rejected unmapped-engine requests.
        let mut first_auto_chid = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut first_auto_chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(first_auto_chid, 0);
        assert_eq!(backend.rm_free(0x11, 0x22, 0x34), rpc_result::SUCCESS);

        // Reserved temporary VAS handle as hChannelGroup must fail with INVALID_STATE without
        // consuming a CHID or channel slot.
        let mut bad_group_params = ch_alloc_params;
        wr_u32(&mut bad_group_params, 0x98, 0x7f00_0001);
        let mut bad_group_chid = 7u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut bad_group_params,
                &mut bad_group_chid,
            ),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert_eq!(bad_group_chid, 7);

        // Non-GPFIFO classes must be rejected with INVALID_CLASS before checking params length or
        // reserving a tracking slot, leaving chid_out and live_channels unchanged so the same
        // handle can subsequently be allocated with a valid GPFIFO class.
        let mut bad_class_chid = 0xdead_beefu32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                0,
                &mut [],
                &mut bad_class_chid,
            ),
            crate::rmapi::status::INVALID_CLASS.0
        );
        assert_eq!(bad_class_chid, 0xdead_beef);
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                0,
                &mut ch_alloc_params,
                &mut bad_class_chid,
            ),
            crate::rmapi::status::INVALID_CLASS.0
        );
        assert_eq!(bad_class_chid, 0xdead_beef);
        let mut probe_rejected = [0u8; 0x20];
        wr_u32(&mut probe_rejected, 0, 0x11);
        wr_u32(&mut probe_rejected, 4, 0x34);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut probe_rejected
            ),
            crate::rmapi::status::INVALID_CHANNEL.0
        );

        // Short channel alloc params must fail before taking a slot.
        let mut chid = 0xdead_beefu32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut [],
                &mut chid,
            ),
            rpc_result::INVALID_ARGUMENT
        );
        assert_eq!(chid, 0xdead_beef);

        // Fill all 64 per-VF channel tracking slots with distinct requested guest CHIDs; a
        // duplicate CHID on the same runlist must return INSERT_DUPLICATE_NAME without consuming
        // a slot, and the 65th must return NO_FREE_FIFOS without writing chid_out.
        for i in 0..64u32 {
            let mut out_chid = i;
            assert_eq!(
                backend.rm_alloc_channel_dma(
                    0x11,
                    0x22,
                    0x34 + i,
                    rm_class::AMPERE_CHANNEL_GPFIFO_A,
                    0,
                    &mut ch_alloc_params,
                    &mut out_chid,
                ),
                rpc_result::SUCCESS
            );
            assert_eq!(out_chid, i);
            if i == 0 {
                let mut dup_chid = 0u32;
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x900,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut ch_alloc_params,
                        &mut dup_chid,
                    ),
                    crate::rmapi::status::INSERT_DUPLICATE_NAME.0
                );
                assert_eq!(dup_chid, 0);
                // Engine selector 0 without a TSG resolves to engine 1 / the same runlist as 1.
                let mut default_eng_params = ch_alloc_params;
                wr_u32(&mut default_eng_params, 0x30, 0);
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x901,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut default_eng_params,
                        &mut dup_chid,
                    ),
                    crate::rmapi::status::INSERT_DUPLICATE_NAME.0
                );
                assert_eq!(dup_chid, 0);
                // Two distinct engine selectors mapped to the same runlist (engine 3 -> runlist 0)
                // collide on explicit CHID 0.
                backend.set_engine_runlist(3, Some(0));
                let mut shared_rl_params = ch_alloc_params;
                wr_u32(&mut shared_rl_params, 0x30, 3);
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x903,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut shared_rl_params,
                        &mut dup_chid,
                    ),
                    crate::rmapi::status::INSERT_DUPLICATE_NAME.0
                );
                assert_eq!(dup_chid, 0);
                // A genuinely distinct mapped runlist (engine 2 -> runlist 1) may reuse explicit CHID 0.
                backend.set_engine_runlist(2, Some(1));
                let mut other_rl_params = ch_alloc_params;
                wr_u32(&mut other_rl_params, 0x30, 2);
                let mut other_rl_chid = 0u32;
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x902,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut other_rl_params,
                        &mut other_rl_chid,
                    ),
                    rpc_result::SUCCESS
                );
                assert_eq!(other_rl_chid, 0);
                assert_eq!(backend.rm_free(0x11, 0x22, 0x902), rpc_result::SUCCESS);
                // A tracked TSG with engineType == 0 preserves engine 0 when channel selector is 0
                // (never falling back to engine 1): unmapped engine 0 fails with INVALID_STATE, and
                // mapping engine 0 to distinct runlist 2 allows explicit CHID 0.
                let mut tsg0_params = [0u8; 0x20];
                wr_u32(&mut tsg0_params, 12, 0); // engineType = 0
                assert_eq!(
                    backend.rm_alloc(
                        0x11,
                        0x22,
                        0x904,
                        rm_class::KEPLER_CHANNEL_GROUP_A,
                        &mut tsg0_params
                    ),
                    rpc_result::SUCCESS
                );
                let mut tsg0_ch_params = ch_alloc_params;
                wr_u32(&mut tsg0_ch_params, 0x30, 0);
                wr_u32(&mut tsg0_ch_params, 0x98, 0x904);
                let mut tsg0_chid = 0u32;
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x905,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut tsg0_ch_params,
                        &mut tsg0_chid,
                    ),
                    crate::rmapi::status::INVALID_STATE.0
                );
                assert_eq!(tsg0_chid, 0);
                backend.set_engine_runlist(0, Some(2));
                assert_eq!(
                    backend.rm_alloc_channel_dma(
                        0x11,
                        0x22,
                        0x905,
                        rm_class::AMPERE_CHANNEL_GPFIFO_A,
                        0,
                        &mut tsg0_ch_params,
                        &mut tsg0_chid,
                    ),
                    rpc_result::SUCCESS
                );
                assert_eq!(tsg0_chid, 0);
                assert_eq!(backend.rm_free(0x11, 0x22, 0x904), rpc_result::SUCCESS);
                backend.set_engine_runlist(0, None);
            }
        }
        let mut overflow_chid = 64u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34 + 64,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut overflow_chid,
            ),
            crate::rmapi::status::NO_FREE_FIFOS.0
        );
        assert_eq!(overflow_chid, 64);

        // Free one channel and confirm its CHID (63) becomes reusable and passes
        // FIFO_UPDATE_CHANNEL_INFO.
        assert_eq!(backend.rm_free(0x11, 0x22, 0x34 + 63), rpc_result::SUCCESS);
        let mut reused_chid = 63u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x22,
                0x34 + 64,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut reused_chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(reused_chid, 63);

        // Validate both FIFO_UPDATE_CHANNEL_INFO clients in PF order (outer client first, then
        // embedded client whenever its word is present, then channel word / live channel), leaving
        // publication unlatched on every refusal.
        backend.control_publication_error = CONTROL_PUBLICATION_INVALID_ADDRESS;
        let mut update_short_unreg = [0u8; 4];
        wr_u32(&mut update_short_unreg, 0, 0x99);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_short_unreg
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert!(!backend.channel_publication_pending());

        let mut update_short_reg = [0u8; 4];
        wr_u32(&mut update_short_reg, 0, 0x11);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_short_reg
            ),
            rpc_result::INVALID_PARAM_STRUCT
        );
        assert!(!backend.channel_publication_pending());
        let mut update_live = [0u8; 0x20];
        wr_u32(&mut update_live, 0, 0x11);
        wr_u32(&mut update_live, 4, 0x34 + 64);
        assert_eq!(
            backend.rm_control(
                0x99,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_live
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert!(!backend.channel_publication_pending());

        let mut update_unreg_emb = [0u8; 0x20];
        wr_u32(&mut update_unreg_emb, 0, 0x99);
        wr_u32(&mut update_unreg_emb, 4, 0x34 + 64);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_unreg_emb
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert!(!backend.channel_publication_pending());

        let mut update_missing_ch = [0u8; 0x20];
        wr_u32(&mut update_missing_ch, 0, 0x11);
        wr_u32(&mut update_missing_ch, 4, 0x34 + 63);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_missing_ch
            ),
            crate::rmapi::status::INVALID_CHANNEL.0
        );
        assert!(!backend.channel_publication_pending());

        // Valid outer + embedded clients and live channel latch publication.
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_live
            ),
            rpc_result::SUCCESS
        );
        assert!(backend.channel_publication_pending());
        assert_eq!(
            backend.complete_control_publication(),
            Err(CONTROL_PUBLICATION_INVALID_ADDRESS)
        );
        assert!(backend.userd_lost);

        // Refused device FREE and unrelated device FREE preserve both live channel and latch.
        backend.free_status = crate::rmapi::status::INVALID_STATE.0;
        assert_eq!(
            backend.rm_free(0x11, 0x11, 0x22),
            crate::rmapi::status::INVALID_STATE.0
        );
        assert!(backend.channel_publication_pending());

        backend.free_status = rpc_result::SUCCESS;
        assert_eq!(backend.rm_free(0x11, 0x11, 0x23), rpc_result::SUCCESS);
        assert!(backend.channel_publication_pending());

        // Confirmed device FREE removes child channels, clears publication latch, and preserves
        // terminal INVALID_ADDRESS from lost USERD.
        assert_eq!(backend.rm_free(0x11, 0x11, 0x22), rpc_result::SUCCESS);
        assert!(!backend.channel_publication_pending());
        assert!(backend.take_retired_control_publication_invalid_address());
        assert_eq!(backend.complete_control_publication(), Ok(()));
        assert_eq!(
            backend.rm_control(
                0x11,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_live
            ),
            crate::rmapi::status::INVALID_CHANNEL.0
        );

        // Confirmed TSG FREE also removes child channels, clears publication latch, preserves
        // terminal INVALID_ADDRESS from lost USERD, and releases the channel's CHID for reuse.
        // Allocate a fresh live device parent (0x24) under client 0x11 after freeing 0x22.
        let mut tsg_dev_params = [0u8; 56];
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x11,
                0x24,
                rm_class::NV01_DEVICE_0,
                &mut tsg_dev_params
            ),
            rpc_result::SUCCESS
        );
        // Non-TSG hChannelGroup must NOT be recorded as a TSG parent, so freeing that allocated
        // non-TSG object preserves the channel and its pending publication.
        let mut non_tsg_obj_params = [0u8; 56];
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x24,
                0x9999,
                rm_class::FERMI_VASPACE_A,
                &mut non_tsg_obj_params
            ),
            rpc_result::SUCCESS
        );
        let mut non_tsg_params = ch_alloc_params;
        wr_u32(&mut non_tsg_params, 0x98, 0x9999);
        let mut non_tsg_chid = 77u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x24,
                0x3ff,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut non_tsg_params,
                &mut non_tsg_chid,
            ),
            rpc_result::SUCCESS
        );
        let mut update_non_tsg = [0u8; 0x20];
        wr_u32(&mut update_non_tsg, 0, 0x11);
        wr_u32(&mut update_non_tsg, 4, 0x3ff);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x24,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_non_tsg
            ),
            rpc_result::SUCCESS
        );
        assert!(backend.channel_publication_pending());
        assert_eq!(backend.rm_free(0x11, 0x24, 0x9999), rpc_result::SUCCESS);
        assert!(backend.channel_publication_pending());
        assert_eq!(backend.rm_free(0x11, 0x24, 0x3ff), rpc_result::SUCCESS);
        assert!(!backend.channel_publication_pending());

        let mut tsg_params = [0u8; 0x20];
        wr_u32(&mut tsg_params, 12, 1); // engineType = 1
        assert_eq!(
            backend.rm_alloc(
                0x11,
                0x24,
                0x25,
                rm_class::KEPLER_CHANNEL_GROUP_A,
                &mut tsg_params
            ),
            rpc_result::SUCCESS
        );
        let mut tsg_ch_params = ch_alloc_params;
        wr_u32(&mut tsg_ch_params, 0x98, 0x25);
        let mut tsg_chid = 100u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x24,
                0x400,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut tsg_ch_params,
                &mut tsg_chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(tsg_chid, 100);
        // Automatic CHID assignment skips physical slot 0 occupied by explicit guest CHID 100.
        let mut auto_chid = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x24,
                0x402,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut auto_chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(auto_chid, 1);
        assert_eq!(backend.rm_free(0x11, 0x24, 0x402), rpc_result::SUCCESS);

        let mut update_tsg_ch = [0u8; 0x20];
        wr_u32(&mut update_tsg_ch, 0, 0x11);
        wr_u32(&mut update_tsg_ch, 4, 0x400);
        assert_eq!(
            backend.rm_control(
                0x11,
                0x24,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_tsg_ch
            ),
            rpc_result::SUCCESS
        );
        assert!(backend.channel_publication_pending());
        assert_eq!(
            backend.complete_control_publication(),
            Err(CONTROL_PUBLICATION_INVALID_ADDRESS)
        );
        assert!(backend.userd_lost);
        assert_eq!(backend.rm_free(0x11, 0x24, 0x25), rpc_result::SUCCESS);
        assert!(!backend.channel_publication_pending());
        assert!(backend.take_retired_control_publication_invalid_address());
        assert_eq!(backend.complete_control_publication(), Ok(()));
        assert_eq!(
            backend.rm_control(
                0x11,
                0x24,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_tsg_ch
            ),
            crate::rmapi::status::INVALID_CHANNEL.0
        );
        // After TSG FREE, physical slot 0 is free again so automatic assignment returns 0.
        let mut auto_reused = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x24,
                0x403,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut auto_reused,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(auto_reused, 0);
        assert_eq!(backend.rm_free(0x11, 0x24, 0x403), rpc_result::SUCCESS);
        let mut reused_tsg_chid = 100u32;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x11,
                0x24,
                0x401,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut reused_tsg_chid,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(reused_tsg_chid, 100);

        // With enforce_registered_clients=false and enforce_live_channels=true, client==0 must be
        // rejected (matching FIFO_UPDATE_CHANNEL_INFO), while a nonzero synthetic client occupies
        // slots, participates in duplicate CHID checks, and resolves in FIFO_UPDATE_CHANNEL_INFO.
        let mut synth_backend = MockVgpuHostBackend::new(BASE_GPA);
        synth_backend.enforce_live_channels = true;
        let mut z_chid0 = u32::MAX;
        assert_eq!(
            synth_backend.rm_alloc_channel_dma(
                0,
                0x22,
                0x100,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut z_chid0,
            ),
            crate::rmapi::status::INVALID_CLIENT.0
        );
        assert_eq!(z_chid0, u32::MAX);
        assert_eq!(synth_backend.live_channels.iter().flatten().count(), 0);
        let mut s_chid1 = 5u32;
        assert_eq!(
            synth_backend.rm_alloc_channel_dma(
                0x77,
                0x22,
                0x100,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut s_chid1,
            ),
            rpc_result::SUCCESS
        );
        let mut s_chid_dup = 5u32;
        assert_eq!(
            synth_backend.rm_alloc_channel_dma(
                0x77,
                0x22,
                0x101,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut s_chid_dup,
            ),
            crate::rmapi::status::INSERT_DUPLICATE_NAME.0
        );
        let mut s_chid2 = 6u32;
        assert_eq!(
            synth_backend.rm_alloc_channel_dma(
                0x77,
                0x22,
                0x102,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_alloc_params,
                &mut s_chid2,
            ),
            rpc_result::SUCCESS
        );
        assert_eq!(synth_backend.live_channels.iter().flatten().count(), 2);
        let mut update_synth = [0u8; 0x20];
        wr_u32(&mut update_synth, 0, 0x77);
        wr_u32(&mut update_synth, 4, 0x100);
        assert_eq!(
            synth_backend.rm_control(
                0x77,
                0x22,
                CTRL_CMD_FIFO_UPDATE_CHANNEL_INFO,
                &mut update_synth
            ),
            rpc_result::SUCCESS
        );
    }

    #[test]
    fn padded_short_page_directory_refusals_do_not_exhaust_recovery_frames() {
        for (func, hdr_len, size_off, status_off) in [
            (vgpu_func::RM_API_CONTROL, 0x20usize, 0x18usize, 0x1cusize),
            (vgpu_func::GSP_RM_CONTROL, 0x28usize, 0x10usize, 0x0cusize),
        ] {
            let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut backend = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut session, &mut backend);
            backend.enforce_registered_clients = true;

            let mut alloc_root_client = [0u8; RPC_HEADER_BYTES + 24];
            RpcHeader::request(vgpu_func::ALLOC_OBJECT, 24, 1, 1)
                .encode(&mut alloc_root_client[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES + 0x04, 0);
            wr_u32(&mut alloc_root_client, RPC_HEADER_BYTES + 0x08, 0x11);
            wr_u32(
                &mut alloc_root_client,
                RPC_HEADER_BYTES + 0x0c,
                rm_class::NV01_ROOT_CLIENT,
            );
            assert_eq!(
                ring(&mut session, &mut backend, Some(&alloc_root_client), 1320),
                Ok(())
            );

            // 1. A channel CONTROL remains owed because publication returns -5 (holds 1 frame).
            backend.control_publication_error = -5;
            backend.control_status = rpc_result::SUCCESS;
            let mut ch_update = [0u8; RPC_HEADER_BYTES + 0x28 + 0x20];
            RpcHeader::request(vgpu_func::GSP_RM_CONTROL, (0x28 + 0x20) as u32, 2, 1)
                .encode(&mut ch_update[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut ch_update, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x08, 0x2080_1116);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x10, 0x20);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28, 0x11);
            wr_u32(&mut ch_update, RPC_HEADER_BYTES + 0x28 + 0x04, 0x33);
            assert_eq!(
                ring(&mut session, &mut backend, Some(&ch_update), 1321),
                Err(-5)
            );

            // 2. Two padded short DMA UNSET controls (paramsSize = 0, total length 112 > 104)
            //    fail their responseId writes. They must stay frame-independent (ShortError).
            backend.fail_write_gpa = Some(RESP_GPA);
            let mut padded_unset = [0u8; 112];
            wr_u32(&mut padded_unset, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut padded_unset, RPC_HEADER_BYTES + 0x04, 0x22);
            wr_u32(
                &mut padded_unset,
                RPC_HEADER_BYTES + 0x08,
                CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY,
            );
            wr_u32(&mut padded_unset, RPC_HEADER_BYTES + size_off, 0);
            for (seq, req_id) in [(3u32, 1322u32), (4, 1323)] {
                RpcHeader::request(func, (padded_unset.len() - RPC_HEADER_BYTES) as u32, seq, 1)
                    .encode(&mut padded_unset[..RPC_HEADER_BYTES])
                    .unwrap();
                wr_u32(
                    &mut padded_unset,
                    RPC_HEADER_BYTES + status_off,
                    rpc_result::RPC_PENDING,
                );
                assert_eq!(
                    ring(&mut session, &mut backend, Some(&padded_unset), req_id),
                    Err(-14)
                );
            }

            // 3. Writes recover: an owner FREE must still find a spare frame and reach rm_free
            //    without replaying either refusal first.
            backend.fail_write_gpa = None;
            let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
            RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 5, 1)
                .encode(&mut free[..RPC_HEADER_BYTES])
                .unwrap();
            wr_u32(&mut free, RPC_HEADER_BYTES, 0x11);
            wr_u32(&mut free, RPC_HEADER_BYTES + 4, 0x22);
            wr_u32(&mut free, RPC_HEADER_BYTES + 8, 0x33);
            assert_eq!(ring(&mut session, &mut backend, Some(&free), 1324), Ok(()));
            assert_eq!(backend.free_count, 1);
            let (ack_id, resp) = answered(&mut backend);
            assert_eq!(
                (ack_id, resp.function, resp.rpc_result),
                (1324, vgpu_func::FREE, rpc_result::SUCCESS)
            );

            // Replaying one of the padded refusals (on a fresh session) preserves embedded status
            // and wire-required header length without consuming a request frame.
            let mut s2 = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
            let mut b2 = MockVgpuHostBackend::new(BASE_GPA);
            setup_test_session(&mut s2, &mut b2);
            assert_eq!(ring(&mut s2, &mut b2, Some(&padded_unset), 1325), Ok(()));
            let (ack2, resp2) = answered(&mut b2);
            assert_eq!(
                (ack2, resp2.function, resp2.length, resp2.rpc_result),
                (
                    1325,
                    func,
                    (RPC_HEADER_BYTES + hdr_len) as u32,
                    rpc_result::INVALID_PARAM_STRUCT,
                )
            );
            let mut embedded = [0u8; 4];
            b2.read_guest_mem(
                MSG_GPA + (RPC_HEADER_BYTES + status_off) as u64,
                &mut embedded,
            )
            .unwrap();
            assert_eq!(
                u32::from_le_bytes(embedded),
                rpc_result::INVALID_PARAM_STRUCT
            );
        }
    }

    #[test]
    fn unknown_rpc_function_preserves_owed_free_until_refusal_acknowledged() {
        let mut session = VgpuSession::new(1, VgpuStaticProfile::ga106_vgpu(256 << 20, None));
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        setup_test_session(&mut session, &mut backend);

        // 1. FREE executes on backend, but its responseId write fails -> reply remains owed.
        backend.fail_write_gpa = Some(RESP_GPA);
        let mut free = [0u8; RPC_HEADER_BYTES + FREE_PARAMS_BYTES];
        RpcHeader::request(vgpu_func::FREE, FREE_PARAMS_BYTES as u32, 1, 1)
            .encode(&mut free[..RPC_HEADER_BYTES])
            .unwrap();
        wr_u32(&mut free, RPC_HEADER_BYTES, 0x11);
        wr_u32(&mut free, RPC_HEADER_BYTES + 4, 0x22);
        wr_u32(&mut free, RPC_HEADER_BYTES + 8, 0x33);
        assert_eq!(
            ring(&mut session, &mut backend, Some(&free), 1401),
            Err(-14)
        );
        assert_eq!(backend.free_count, 1);

        // 2. Unknown RPC function with empty payload also fails its responseId write.
        //    Because it is rejected before admit_request, the owed FREE must remain queued.
        let mut unknown = [0u8; RPC_HEADER_BYTES];
        RpcHeader::request(0xdead_beef, 0, 2, 1)
            .encode(&mut unknown[..RPC_HEADER_BYTES])
            .unwrap();
        assert_eq!(
            ring(&mut session, &mut backend, Some(&unknown), 1402),
            Err(-14)
        );

        // 3. Writes recover: retrying the original FREE replays its owed reply without re-invoking rm_free.
        backend.fail_write_gpa = None;
        assert_eq!(ring(&mut session, &mut backend, Some(&free), 1401), Ok(()));
        assert_eq!(backend.free_count, 1);
        let (ack_id, resp) = answered(&mut backend);
        assert_eq!(
            (ack_id, resp.function, resp.rpc_result),
            (1401, vgpu_func::FREE, rpc_result::SUCCESS)
        );

        // 4. Recognized NOP still uses normal admission and returns SUCCESS.
        let mut nop = [0u8; RPC_HEADER_BYTES];
        RpcHeader::request(vgpu_func::NOP, 0, 3, 1)
            .encode(&mut nop[..RPC_HEADER_BYTES])
            .unwrap();
        assert_eq!(ring(&mut session, &mut backend, Some(&nop), 1403), Ok(()));
        let (ack_nop, resp_nop) = answered(&mut backend);
        assert_eq!(
            (ack_nop, resp_nop.function, resp_nop.rpc_result),
            (1403, vgpu_func::NOP, rpc_result::SUCCESS)
        );
    }

    #[test]
    fn strict_channel_alloc_rejects_zero_handle_without_assigning_chid() {
        let mut backend = MockVgpuHostBackend::new(BASE_GPA);
        backend.enforce_registered_clients = true;
        backend.enforce_live_channels = true;
        backend.engine_runlists[0] = Some(MockRunlistId(0));
        assert_eq!(
            backend.rm_alloc(0x77, 0, 0x77, rm_class::NV01_ROOT_CLIENT, &mut []),
            rpc_result::SUCCESS
        );

        let mut ch_params = [0u8; 0xd8];
        wr_u64(&mut ch_params, 0x38, 0x1000);
        wr_u64(&mut ch_params, 0x40, 0x1000);
        wr_u32(&mut ch_params, 0x48, 2); // ADDR_FBMEM

        // Zero handle must be rejected before assigning a CHID or inserting a live record.
        let mut chid_zero = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x77,
                0x22,
                0,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_params,
                &mut chid_zero,
            ),
            rpc_result::INVALID_ARGUMENT
        );
        assert_eq!(chid_zero, u32::MAX);
        assert_eq!(backend.live_channels.iter().flatten().count(), 0);

        // Fresh nonzero handle succeeds, assigns a CHID, and inserts a matching live record.
        let mut chid_ok = u32::MAX;
        assert_eq!(
            backend.rm_alloc_channel_dma(
                0x77,
                0x22,
                0x100,
                rm_class::AMPERE_CHANNEL_GPFIFO_A,
                0,
                &mut ch_params,
                &mut chid_ok,
            ),
            rpc_result::SUCCESS
        );
        assert_ne!(chid_ok, u32::MAX);
        assert_eq!(backend.live_channels.iter().flatten().count(), 1);
        let rec = backend.live_channels.iter().flatten().next().unwrap();
        assert_eq!(
            (rec.client, rec.handle, rec.guest_chid),
            (0x77, 0x100, chid_ok)
        );
    }
}
