//! NVIDIA 620.73.04 NVKV encoder/decoder, `GMCAPI_HEADER` (40B), `GMCAPI_CMD_GSP_INIT`
//! (`NVGMC_SI_*` -> `NVGMC_SC_*`), `GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER`,
//! `GMCAPI_CMD_EXEC_HS_BINARY`, and `GMCAPI_CMD_GSP_SUSPEND`.
//!
//! All opcodes, bitfields, key IDs, and header offsets match the NVIDIA
//! open-gpu-kernel-modules 620.73.04 (MIT) `src/nvidia/` wire ABI:
//! - `inc/libraries/nvkv/nvkv.h` & `src/libraries/nvkv/nvkv.c`
//! - `interface/gmcapi/{gmcapi_base.h,gmcapi_table.h,gmcapi_gsp.h,gmcapi_system_info.h,gmcapi_system_info_unstable.h,gmcapi_gsp_config.h}`
//! - `src/kernel/gpu/gsp/kernel_gsp.c` (`_kgspEncodeSystemInfo`, `_kgspDecodeGspStaticInfo`)

use nv_rs_abi::NvStatus;

/// `sizeof(GMCAPI_HEADER)` = 40 bytes (`gmcapi_base.h`).
pub const GMCAPI_HEADER_BYTES: usize = 40;
pub const GMCAPI_HEADER_COMMAND_ID_MASK: u32 = 0x00ff_ffff;
pub const GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE: u32 = 0x0100_0000;

/// Exact 620.73.04 `GMCAPI_COMMANDS` (`gmcapi_table.h`).
pub mod cmd {
    pub const GSP_INIT: u32 = 0x0001_0001;
    pub const EXEC_GENERIC_BOOTLOADER: u32 = 0x0001_0002;
    pub const EXEC_HS_BINARY: u32 = 0x0001_0003;
    pub const GSP_SUSPEND: u32 = 0x0001_0004;
    pub const GSP_RESUME_DONE: u32 = 0x0001_0005;
    pub const BOOTLOAD_GSP_VGPU_PLUGIN_TASK: u32 = 0x0002_0020;
    pub const SHUTDOWN_GSP_VGPU_PLUGIN_TASK: u32 = 0x0002_0021;
    pub const CLEANUP_GSP_VGPU_PLUGIN_RESOURCES: u32 = 0x0002_0023;
}

/// `NVGMC_VGPU_BOOTLOAD_*` NVKV keys (`gmcapi_vgpu.h`).
pub mod vgpu_bootload_key {
    pub const DBDF: u16 = 0x0001;
    pub const GFID: u16 = 0x0002;
    pub const VGPU_TYPE: u16 = 0x0003;
    pub const VM_PID: u16 = 0x0004;
    pub const SWIZZ_ID: u16 = 0x0005;
    pub const NUM_CHANNELS: u16 = 0x0006;
    pub const NUM_PLUGIN_CHANNELS: u16 = 0x0007;
    pub const GUEST_FB_SEGMENT_COUNT: u16 = 0x0008;
    pub const OPTIONS: u16 = 0x1000;
    pub const CHANNEL_MAPPING: u16 = 0x1001;
    pub const GUEST_FB_SEGMENT_PHYS_ADDR_LIST: u16 = 0x1002;
    pub const GUEST_FB_SEGMENT_LENGTH_LIST: u16 = 0x1003;
    pub const PLUGIN_HEAP_MEMORY_PHYS_ADDR: u16 = 0x1004;
    pub const PLUGIN_HEAP_MEMORY_LENGTH: u16 = 0x1005;
    pub const CTRL_BUFF_OFFSET: u16 = 0x1006;
    pub const INIT_TASK_LOG_BUFF_OFFSET: u16 = 0x1007;
    pub const INIT_TASK_LOG_BUFF_SIZE: u16 = 0x1008;
    pub const VGPU_TASK_LOG_BUFF_OFFSET: u16 = 0x1009;
    pub const VGPU_TASK_LOG_BUFF_SIZE: u16 = 0x100a;
    pub const KERNEL_LOG_BUFF_OFFSET: u16 = 0x100b;
    pub const KERNEL_LOG_BUFF_SIZE: u16 = 0x100c;
    pub const MIG_RM_HEAP_MEMORY_PHYS_ADDR: u16 = 0x100d;
    pub const MIG_RM_HEAP_MEMORY_LENGTH: u16 = 0x100e;
}

/// Bit positions for `NVGMC_VGPU_BOOTLOAD_OPTIONS` (`gmcapi_vgpu.h`).
pub mod vgpu_bootload_options {
    pub const DEVICE_PROFILING_ENABLED: u64 = 1 << 0;
    pub const DISABLE_DEFAULT_SMC_EXEC_PART_RESTORE: u64 = 1 << 1;
}

/// `GmcApiGspSuspendParams.flags` (`gmcapi_gsp.h`).
pub mod suspend_flags {
    pub const PM_TRANSITION: u64 = 1 << 0;
    pub const GC6_ENTERING: u64 = 1 << 1;
    pub const HIBERNATE: u64 = 1 << 2;
    pub const FAST: u64 = 1 << 3;
    pub const FORCE: u64 = 1 << 4;
}

/// NVKV 4-bit opcodes (`nvkv.h`).
pub mod opcode {
    pub const IMM32: u8 = 0x0;
    pub const SEQ32: u8 = 0x1;
    pub const SEQ64: u8 = 0x2;
    pub const ARRAY8: u8 = 0x3;
    pub const ARRAY32: u8 = 0x4;
    pub const ARRAY64: u8 = 0x5;
}

/// `NVGMC_SI_*` system info keys (`gmcapi_system_info.h` & `gmcapi_system_info_unstable.h`).
pub mod si_key {
    pub const PCI_DEVICE_ID: u16 = 0x0001;
    pub const PCI_SUB_DEVICE_ID: u16 = 0x0002;
    pub const PCI_REVISION_ID: u16 = 0x0003;

    pub const PCI_CONFIG_MIRROR_BASE: u16 = 0x0010;
    pub const PCI_CONFIG_MIRROR_SIZE: u16 = 0x0011;

    pub const PCIE_ATOMICS_CPL_DEV_CAP_MASK: u16 = 0x0020;

    pub const CHIPSET: u16 = 0x0030;
    pub const CHIPSET_L1SS_ENABLE: u16 = 0x0031;

    pub const HYPERVISOR_TYPE: u16 = 0x0040;
    pub const VIRTUAL_CONFIG_BITS: u16 = 0x0041;

    pub const PCIE_POWER_CONTROL_VALUE: u16 = 0x0050;
    pub const PF0_DEVICE_CONTROL2_REG: u16 = 0x0051;
    pub const PCIE_LINK_CAP: u16 = 0x0052;

    pub const GRID_BUILD_CSP: u16 = 0x0060;

    pub const HOST_ARCH: u16 = 0x0070;
    pub const HOST_OS_TYPE: u16 = 0x0071;
    pub const HOST_PAGE_SIZE: u16 = 0x0078;

    pub const VF_TOTAL_VFS: u16 = 0x0080;
    pub const VF_FIRST_VF_OFFSET: u16 = 0x0081;

    pub const FHB_BUSINFO_REVISION_ID: u16 = 0x0090;
    pub const CHIPSET_BUSINFO_REVISION_ID: u16 = 0x0091;

    pub const DEFAULT_TIMEOUT_US_VGPU: u16 = 0x00a0;
    pub const DEFAULT_TIMEOUT_US_GRAPHICS_MODE: u16 = 0x00a1;
    pub const DEFAULT_TIMEOUT_US_COMPUTE_MODE: u16 = 0x00a2;

    pub const PCIE_FLAGS: u16 = 0x1000;
    pub const PLATFORM_FLAGS: u16 = 0x1001;
    pub const FEATURE_FLAGS: u16 = 0x1002;
    pub const VF_FLAGS: u16 = 0x1003;

    pub const GPU_PHYS_ADDR: u16 = 0x1010;
    pub const GPU_PHYS_FB_ADDR: u16 = 0x1011;
    pub const GPU_PHYS_INST_ADDR: u16 = 0x1012;
    pub const GPU_PHYS_IO_ADDR: u16 = 0x1013;

    pub const NV_DOMAIN_BUS_DEVICE_FUNC: u16 = 0x1020;
    pub const SIM_ACCESS_BUF_PHYS_ADDR: u16 = 0x1021;
    pub const NOTIFY_OP_SHARED_SURF_PHYS_ADDR: u16 = 0x1022;

    pub const PCIE_ATOMICS_OP_MASK: u16 = 0x1030;
    pub const CONSOLE_MEM_SIZE: u16 = 0x1031;
    pub const MAX_USER_VA: u16 = 0x1032;
    pub const CL_FLAGS: u16 = 0x1033;

    pub const SYS_TIMER_OFFSET_NS: u16 = 0x1040;

    pub const VF_FIRST_BAR0_ADDRESS: u16 = 0x1050;
    pub const VF_FIRST_BAR1_ADDRESS: u16 = 0x1051;
    pub const VF_FIRST_BAR2_ADDRESS: u16 = 0x1052;

    pub const FHB_BUSINFO: u16 = 0x1090;
    pub const CHIPSET_BUSINFO: u16 = 0x1091;

    pub const KERNEL_DRIVER_NAME: u16 = 0x1100;
    pub const KERNEL_DRIVER_VERSION_STRING: u16 = 0x1101;
    pub const KERNEL_DRIVER_CHANGELIST: u16 = 0x1102;

    pub const UNSTABLE_INTERFACE_SUPPORT: u16 = 0x1110;

    pub const REGKEY_NAME: u16 = 0x3070;
    pub const REGKEY_VALUE_U32: u16 = 0x3071;
    pub const REGKEY_VALUE_STRING: u16 = 0x3072;
    pub const REGKEY_VALUE_BINARY: u16 = 0x3073;
}

/// `NVGMC_SC_*` static config response keys (`gmcapi_gsp_config.h`).
pub mod sc_key {
    pub const SKU_BOARD_ID: u16 = 0x0001;
    pub const SKU_CONFIG_VERSION: u16 = 0x0002;
    pub const SKU_BUSINESS_CYCLE: u16 = 0x0003;
    pub const CHIP_SUB_REV: u16 = 0x0004;
    pub const EMULATION_REV1: u16 = 0x0005;

    pub const FB_REGION_COUNT: u16 = 0x0010;
    pub const FB_REGION_PERFORMANCE: u16 = 0x0011;
    pub const FB_REGION_FLAGS: u16 = 0x0012;
    pub const FB_REGION_TAG: u16 = 0x0013;

    pub const PDI: u16 = 0x0020;

    pub const GC6_RTD3_TOTAL_BOARD_POWER: u16 = 0x0030;
    pub const GC6_RTD3_PERST_DELAY: u16 = 0x0031;

    pub const VBIOS_SUB_VENDOR: u16 = 0x0050;
    pub const VBIOS_SUB_DEVICE: u16 = 0x0051;
    pub const VBIOS_REVISION: u16 = 0x0052;
    pub const VBIOS_OEM_REVISION: u16 = 0x0053;

    pub const SRIOV_MAX_GFID: u16 = 0x0200;
    pub const VGX_VERSION: u16 = 0x0210;

    pub const INTERNAL_CLIENT_HANDLE: u16 = 0x0ff0;
    pub const INTERNAL_DEVICE_HANDLE: u16 = 0x0ff1;
    pub const INTERNAL_SUBDEVICE_HANDLE: u16 = 0x0ff2;

    pub const BRANDING: u16 = 0x1000;
    pub const MISC_FEATURES: u16 = 0x1001;
    pub const POWER_FEATURES: u16 = 0x1002;

    pub const FB_LENGTH: u16 = 0x1010;
    pub const FB_REGION_BASE: u16 = 0x1011;
    pub const FB_REGION_LIMIT: u16 = 0x1012;
    pub const FB_REGION_RESERVED: u16 = 0x1013;

    pub const BAR1_PDE_BASE: u16 = 0x1020;
    pub const BAR2_PDE_BASE: u16 = 0x1021;

    pub const ECID_INFO: u16 = 0x1040;
    pub const VMMU_SEGMENT_SIZE: u16 = 0x1050;

    pub const WPR_LAYOUT_NON_WPR_HEAP_OFFSET: u16 = 0x1080;
    pub const WPR_LAYOUT_FRTS_OFFSET: u16 = 0x1081;

    pub const ENGINE_MASK: u16 = 0x1100;

    pub const SRIOV_BAR0_SIZE: u16 = 0x1200;
    pub const SRIOV_BAR1_SIZE: u16 = 0x1201;
    pub const SRIOV_BAR2_SIZE: u16 = 0x1202;

    pub const GPU_NAME_STRING: u16 = 0x2000;
    pub const GPU_SHORT_NAME_STRING: u16 = 0x2001;
    pub const GPU_GID_SHA1: u16 = 0x2002;
}

/// 40-byte `GMCAPI_HEADER` (`gmcapi_base.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmcApiHeader {
    pub command: u32,
    pub size: u32,
    pub sequence: u64,
    /// `max_response_size` on requests; `NV_STATUS` on responses.
    pub param: u32,
}

impl GmcApiHeader {
    pub const fn request(command: u32, size: u32, sequence: u64, max_response_size: u32) -> Self {
        Self {
            command: command & GMCAPI_HEADER_COMMAND_ID_MASK,
            size,
            sequence,
            param: max_response_size,
        }
    }

    pub const fn response(command: u32, size: u32, sequence: u64, status: u32) -> Self {
        Self {
            command: (command & GMCAPI_HEADER_COMMAND_ID_MASK)
                | GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE,
            size,
            sequence,
            param: status,
        }
    }

    pub const fn is_response(&self) -> bool {
        (self.command & GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE) != 0
    }

    pub const fn command_id(&self) -> u32 {
        self.command & GMCAPI_HEADER_COMMAND_ID_MASK
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<(), NvStatus> {
        if out.len() < GMCAPI_HEADER_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        wr_u32_le(out, 0x00, self.command);
        wr_u32_le(out, 0x04, self.size);
        wr_u64_le(out, 0x08, self.sequence);
        wr_u32_le(out, 0x10, self.param);
        let mut i = 0x14;
        while i < GMCAPI_HEADER_BYTES {
            out[i] = core::hint::black_box(0);
            i += 1;
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < GMCAPI_HEADER_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(Self {
            command: rd_u32_le(bytes, 0x00),
            size: rd_u32_le(bytes, 0x04),
            sequence: rd_u64_le(bytes, 0x08),
            param: rd_u32_le(bytes, 0x10),
        })
    }
}

/// Zero-allocation NVKV encoder writing 64-bit little-endian instructions into a byte buffer.
pub struct NvkvWriter<'a> {
    buf: &'a mut [u8],
    byte_pos: usize,
}

impl<'a> NvkvWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, byte_pos: 0 }
    }

    pub const fn bytes_written(&self) -> usize {
        self.byte_pos
    }

    fn push_u64(&mut self, word: u64) -> Result<(), NvStatus> {
        if self.byte_pos + 8 > self.buf.len() {
            return Err(NvStatus(0x02));
        }
        wr_u64_le(self.buf, self.byte_pos, word);
        self.byte_pos += 8;
        Ok(())
    }

    const fn hdr_word(op: u8, idx: u16, key: u16, count_or_imm: u32) -> u64 {
        (key as u64)
            | (((idx & 0x0fff) as u64) << 16)
            | (((op & 0x0f) as u64) << 28)
            | ((count_or_imm as u64) << 32)
    }

    pub fn set_imm32(&mut self, idx: u16, key: u16, val: u32) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(opcode::IMM32, idx, key, val))
    }

    pub fn set_seq32(&mut self, idx: u16, first_key: u16, vals: &[u32]) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(
            opcode::SEQ32,
            idx,
            first_key,
            vals.len() as u32,
        ))?;
        let mut i = 0usize;
        while i < vals.len() {
            let lo = u64::from(vals[i]);
            let hi = if i + 1 < vals.len() {
                u64::from(vals[i + 1])
            } else {
                0
            };
            self.push_u64(lo | (hi << 32))?;
            i += 2;
        }
        Ok(())
    }

    pub fn set_seq64(&mut self, idx: u16, first_key: u16, vals: &[u64]) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(
            opcode::SEQ64,
            idx,
            first_key,
            vals.len() as u32,
        ))?;
        for &v in vals {
            self.push_u64(v)?;
        }
        Ok(())
    }

    pub fn set_array8(&mut self, idx: u16, key: u16, bytes: &[u8]) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(opcode::ARRAY8, idx, key, bytes.len() as u32))?;
        let count64 = bytes.len().div_ceil(8);
        let needed = count64 * 8;
        if self.byte_pos + needed > self.buf.len() {
            return Err(NvStatus(0x02));
        }
        let mut i = 0usize;
        while i < bytes.len() {
            self.buf[self.byte_pos + i] = core::hint::black_box(bytes[i]);
            i += 1;
        }
        while i < needed {
            self.buf[self.byte_pos + i] = core::hint::black_box(0);
            i += 1;
        }
        self.byte_pos += needed;
        Ok(())
    }

    /// Encodes a NUL-terminated ASCII string (`NVKV_SET_STRING8` includes trailing NUL in count).
    pub fn set_string8(&mut self, idx: u16, key: u16, s: &[u8]) -> Result<(), NvStatus> {
        let str_len = s.iter().position(|&b| b == 0).unwrap_or(s.len());
        let total = str_len + 1;
        self.push_u64(Self::hdr_word(opcode::ARRAY8, idx, key, total as u32))?;
        let count64 = total.div_ceil(8);
        let needed = count64 * 8;
        if self.byte_pos + needed > self.buf.len() {
            return Err(NvStatus(0x02));
        }
        let mut i = 0usize;
        while i < str_len {
            self.buf[self.byte_pos + i] = core::hint::black_box(s[i]);
            i += 1;
        }
        while i < needed {
            self.buf[self.byte_pos + i] = core::hint::black_box(0);
            i += 1;
        }
        self.byte_pos += needed;
        Ok(())
    }

    pub fn set_array32(&mut self, idx: u16, key: u16, vals: &[u32]) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(opcode::ARRAY32, idx, key, vals.len() as u32))?;
        let mut i = 0usize;
        while i < vals.len() {
            let lo = u64::from(vals[i]);
            let hi = if i + 1 < vals.len() {
                u64::from(vals[i + 1])
            } else {
                0
            };
            self.push_u64(lo | (hi << 32))?;
            i += 2;
        }
        Ok(())
    }

    pub fn set_array64(&mut self, idx: u16, key: u16, vals: &[u64]) -> Result<(), NvStatus> {
        self.push_u64(Self::hdr_word(opcode::ARRAY64, idx, key, vals.len() as u32))?;
        for &v in vals {
            self.push_u64(v)?;
        }
        Ok(())
    }
}

/// Decoded NVKV item value passed to [`decode_nvkv`].
#[derive(Clone, Copy, Debug)]
pub enum NvkvItem<'a> {
    U32(u32),
    U64(u64),
    Array8(&'a [u8]),
    Array32(&'a [u8]),
    Array64(&'a [u8]),
}

/// Zero-allocation NVKV decoder matching `nvkvDecode` (`nvkv.c`).
pub fn decode_nvkv<'a, F>(bytes: &'a [u8], mut handler: F) -> Result<(), NvStatus>
where
    F: FnMut(u16, u16, NvkvItem<'a>) -> bool,
{
    if !(bytes.len() as u64).is_multiple_of(8) {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut off = 0usize;
    while off + 8 <= bytes.len() {
        let word = rd_u64_le(bytes, off);
        off += 8;
        let key = (word & 0xffff) as u16;
        let idx = ((word >> 16) & 0x0fff) as u16;
        let op = ((word >> 28) & 0x0f) as u8;
        let count_or_imm = (word >> 32) as u32;

        match op {
            opcode::IMM32 => {
                if !handler(idx, key, NvkvItem::U32(count_or_imm)) {
                    return Ok(());
                }
            }
            opcode::SEQ32 => {
                let n = count_or_imm as usize;
                let count64 = n.div_ceil(2);
                let data_bytes = count64.checked_mul(8).ok_or(NvStatus(0x25))?;
                if off + data_bytes > bytes.len() {
                    return Err(NvStatus(0x25));
                }
                for i in 0..n {
                    let v = rd_u32_le(bytes, off + i * 4);
                    let cur_key = key.wrapping_add(i as u16);
                    if !handler(idx, cur_key, NvkvItem::U32(v)) {
                        return Ok(());
                    }
                }
                off += data_bytes;
            }
            opcode::SEQ64 => {
                let n = count_or_imm as usize;
                let data_bytes = n.checked_mul(8).ok_or(NvStatus(0x25))?;
                if off + data_bytes > bytes.len() {
                    return Err(NvStatus(0x25));
                }
                for i in 0..n {
                    let v = rd_u64_le(bytes, off + i * 8);
                    let cur_key = key.wrapping_add(i as u16);
                    if !handler(idx, cur_key, NvkvItem::U64(v)) {
                        return Ok(());
                    }
                }
                off += data_bytes;
            }
            opcode::ARRAY8 => {
                let n = count_or_imm as usize;
                let count64 = n.div_ceil(8);
                let data_bytes = count64.checked_mul(8).ok_or(NvStatus(0x25))?;
                if off + data_bytes > bytes.len() {
                    return Err(NvStatus(0x25));
                }
                if !handler(idx, key, NvkvItem::Array8(&bytes[off..off + n])) {
                    return Ok(());
                }
                off += data_bytes;
            }
            opcode::ARRAY32 => {
                let n = count_or_imm as usize;
                let raw_bytes = n.checked_mul(4).ok_or(NvStatus(0x25))?;
                let count64 = raw_bytes.div_ceil(8);
                let data_bytes = count64.checked_mul(8).ok_or(NvStatus(0x25))?;
                if off + data_bytes > bytes.len() {
                    return Err(NvStatus(0x25));
                }
                if !handler(idx, key, NvkvItem::Array32(&bytes[off..off + raw_bytes])) {
                    return Ok(());
                }
                off += data_bytes;
            }
            opcode::ARRAY64 => {
                let n = count_or_imm as usize;
                let data_bytes = n.checked_mul(8).ok_or(NvStatus(0x25))?;
                if off + data_bytes > bytes.len() {
                    return Err(NvStatus(0x25));
                }
                if !handler(idx, key, NvkvItem::Array64(&bytes[off..off + data_bytes])) {
                    return Ok(());
                }
                off += data_bytes;
            }
            _ => return Err(NvStatus(0x24)),
        }
    }
    Ok(())
}

/// R620 `GMCAPI_CMD_GSP_INIT` system-info parameters (`_kgspEncodeSystemInfo` in `kernel_gsp.c`).
#[derive(Clone, Copy, Debug)]
pub struct R620SystemInfo {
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
    pub enable_resizable_bar: bool,
    pub enable_dyn_bar1_p2p: bool,
    pub unpriv_profiling: bool,
    pub disable_ecc: bool,
    pub sriov_total_vfs: u32,
    pub sriov_first_vf_offset: u32,
    pub sriov_vf_flags: u64,
    pub vf_first_bar0: u64,
    pub vf_first_bar1: u64,
    pub vf_first_bar2: u64,
}

impl R620SystemInfo {
    pub const fn domain_bus_dev_fn(&self) -> u64 {
        ((self.domain as u64) << 32)
            | ((self.bus as u64) << 8)
            | (((self.device & 0x1f) as u64) << 3)
            | ((self.function & 0x7) as u64)
    }

    /// Encodes the NVKV payload for `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`).
    pub fn encode_nvkv(&self, out: &mut [u8]) -> Result<usize, NvStatus> {
        let mut w = NvkvWriter::new(out);
        let pci_dev = (u32::from(self.device_id) << 16) | u32::from(self.vendor_id);
        let pci_sub = (u32::from(self.subdevice_id) << 16) | u32::from(self.subvendor_id);
        w.set_seq32(
            0,
            si_key::PCI_DEVICE_ID,
            &[pci_dev, pci_sub, u32::from(self.revision_id)],
        )?;
        w.set_seq64(
            0,
            si_key::GPU_PHYS_ADDR,
            &[
                self.gpu_phys_addr,
                self.gpu_phys_fb_addr,
                self.gpu_phys_inst_addr,
                0,
            ],
        )?;
        w.set_seq64(
            0,
            si_key::NV_DOMAIN_BUS_DEVICE_FUNC,
            &[self.domain_bus_dev_fn()],
        )?;
        w.set_imm32(0, si_key::HOST_ARCH, 1)?; // NVGMC_SI_HOST_ARCH_X86_64
        w.set_imm32(0, si_key::HOST_OS_TYPE, 1)?; // NVGMC_SI_HOST_OS_TYPE_UNIX
        w.set_seq32(
            0,
            si_key::PCI_CONFIG_MIRROR_BASE,
            &[0x0008_8000, 0x0000_1000],
        )?;
        if self.notify_op_shared_surface_phys_addr != 0 {
            w.set_seq64(
                0,
                si_key::NOTIFY_OP_SHARED_SURF_PHYS_ADDR,
                &[self.notify_op_shared_surface_phys_addr],
            )?;
        }
        w.set_seq64(0, si_key::CONSOLE_MEM_SIZE, &[0, self.max_user_va])?;
        w.set_imm32(0, si_key::HOST_PAGE_SIZE, self.host_page_size as u32)?;
        w.set_seq32(
            0,
            si_key::DEFAULT_TIMEOUT_US_VGPU,
            &[1_800_000, 4_000_000, 30_000_000],
        )?;
        let hypervisor_type = if self.sriov_total_vfs > 0 { 3 } else { 4 }; // OS_HYPERVISOR_KVM (3) on vGPU host, OS_HYPERVISOR_UNKNOWN (4) otherwise
        w.set_seq32(0, si_key::HYPERVISOR_TYPE, &[hypervisor_type, 0])?;
        w.set_seq32(
            0,
            si_key::VF_TOTAL_VFS,
            &[self.sriov_total_vfs, self.sriov_first_vf_offset],
        )?;
        w.set_seq64(
            0,
            si_key::VF_FIRST_BAR0_ADDRESS,
            &[self.vf_first_bar0, self.vf_first_bar1, self.vf_first_bar2],
        )?;
        w.set_seq64(0, si_key::SYS_TIMER_OFFSET_NS, &[0])?;
        w.set_imm32(0, si_key::GRID_BUILD_CSP, 0)?;

        let pcie_flags = (1u64 << 1) | (1u64 << 2); // FLR_SUPPORTED | 64B_BAR0_SUPPORTED
        let platform_flags = (if self.is_primary { 1u64 << 2 } else { 0 })
            | (if self.sriov_total_vfs > 0 {
                1u64 << 3 // NVGMC_SI_PLATFORM_FLAGS_IS_GRID_BUILD
            } else {
                0
            });
        let feature_flags = (1u64 << 8) | (1u64 << 4); // DEFAULT_CHANNEL_INTERLEAVED_SCHED | CLOCK_BOOST_SUPPORTED
        let vf_flags = self.sriov_vf_flags;
        w.set_seq64(
            0,
            si_key::PCIE_FLAGS,
            &[pcie_flags, platform_flags, feature_flags, vf_flags],
        )?;

        w.set_string8(0, si_key::KERNEL_DRIVER_NAME, b"NVRM")?;
        w.set_string8(0, si_key::KERNEL_DRIVER_VERSION_STRING, b"620.73.04")?;
        w.set_imm32(0, si_key::KERNEL_DRIVER_CHANGELIST, 39357056)?;
        w.set_imm32(0, si_key::UNSTABLE_INTERFACE_SUPPORT, 0x3)?; // RPC | EVENTS

        // Registry overrides encoded via NVGMC_SI_REGKEY_NAME + NVGMC_SI_REGKEY_VALUE_U32
        let mut emit_dword = |name: &[u8], val: u32| -> Result<(), NvStatus> {
            w.set_string8(0, si_key::REGKEY_NAME, name)?;
            w.set_imm32(0, si_key::REGKEY_VALUE_U32, val)
        };
        if self.enable_resizable_bar {
            emit_dword(b"RMResizableBar", 1)?;
        }
        if self.enable_dyn_bar1_p2p {
            emit_dword(b"RmDynamicBar1P2P", 1)?;
        }
        if self.unpriv_profiling {
            emit_dword(b"RmProfilingAdminOnly", 0)?;
        }
        if self.disable_ecc {
            emit_dword(b"RMEnableEcc", 0)?;
        }
        // Let GSP-RM allocate and promote GR global and per-context buffers itself
        // instead of requiring CPU-RM NV2080_CTRL_CMD_GPU_PROMOTE_CTX before GR object alloc.
        emit_dword(b"RMSetClientRMAllocatedCtxBuffer", 0)?;
        if self.sriov_total_vfs > 0 {
            emit_dword(b"RMSetSriovMode", 1)?;
            emit_dword(b"RmEnableVgpuGspSingleVmMode", 1)?;
        }

        Ok(w.bytes_written())
    }
}

/// One FB region reported in `NVGMC_SC_FB_REGION_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvgmcFbRegion {
    pub base: u64,
    pub limit: u64,
    pub reserved: u64,
    pub performance: u32,
    pub flags: u32,
    pub tag: u32,
}

impl NvgmcFbRegion {
    pub const fn empty() -> Self {
        Self {
            base: 0,
            limit: 0,
            reserved: 0,
            performance: 0,
            flags: 0,
            tag: 0,
        }
    }
}

pub const MAX_NVGMC_FB_REGIONS: usize = 16;

/// Decoded `NVGMC_SC_*` static config response from `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R620GspStaticConfig {
    pub gpu_uuid: [u8; 16],
    pub gpu_name: [u8; 64],
    pub gpu_short_name: [u8; 64],
    pub chip_sub_rev: u8,
    pub fb_length: u64,
    pub non_wpr_heap_offset: u64,
    pub frts_offset: u64,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub sriov_max_gfid: u32,
    pub sriov_bar0_size: u64,
    pub sriov_bar1_size: u64,
    pub sriov_bar2_size: u64,
    pub vmmu_segment_size: u64,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub fb_region_count: u32,
    pub fb_regions: [NvgmcFbRegion; MAX_NVGMC_FB_REGIONS],
}

impl R620GspStaticConfig {
    pub const fn empty() -> Self {
        Self {
            gpu_uuid: [0; 16],
            gpu_name: [0; 64],
            gpu_short_name: [0; 64],
            chip_sub_rev: 0,
            fb_length: 0,
            non_wpr_heap_offset: 0,
            frts_offset: 0,
            bar1_pde_base: 0,
            bar2_pde_base: 0,
            sriov_max_gfid: 0,
            sriov_bar0_size: 0,
            sriov_bar1_size: 0,
            sriov_bar2_size: 0,
            vmmu_segment_size: 0,
            internal_client: 0,
            internal_device: 0,
            internal_subdevice: 0,
            fb_region_count: 0,
            fb_regions: [NvgmcFbRegion::empty(); MAX_NVGMC_FB_REGIONS],
        }
    }

    pub fn decode_into(bytes: &[u8], out: &mut Self) -> Result<(), NvStatus> {
        let mut i = 0usize;
        while i < 16 {
            out.gpu_uuid[i] = core::hint::black_box(0);
            i += 1;
        }
        i = 0;
        while i < 64 {
            out.gpu_name[i] = core::hint::black_box(0);
            out.gpu_short_name[i] = core::hint::black_box(0);
            i += 1;
        }
        out.chip_sub_rev = 0;
        out.fb_length = 0;
        out.non_wpr_heap_offset = 0;
        out.frts_offset = 0;
        out.bar1_pde_base = 0;
        out.bar2_pde_base = 0;
        out.sriov_max_gfid = 0;
        out.sriov_bar0_size = 0;
        out.sriov_bar1_size = 0;
        out.sriov_bar2_size = 0;
        out.vmmu_segment_size = 0;
        out.internal_client = 0;
        out.internal_device = 0;
        out.internal_subdevice = 0;
        out.fb_region_count = 0;
        for r in out.fb_regions.iter_mut() {
            *r = NvgmcFbRegion::empty();
        }

        decode_nvkv(bytes, |idx, key, item| {
            let reg_idx = idx as usize;
            match (key, item) {
                (sc_key::GPU_GID_SHA1, NvkvItem::Array8(b)) => {
                    copy_bytes_novec(&mut out.gpu_uuid, b);
                }
                (sc_key::GPU_NAME_STRING, NvkvItem::Array8(b)) => {
                    copy_bytes_novec(&mut out.gpu_name, b);
                }
                (sc_key::GPU_SHORT_NAME_STRING, NvkvItem::Array8(b)) => {
                    copy_bytes_novec(&mut out.gpu_short_name, b);
                }
                (sc_key::CHIP_SUB_REV, NvkvItem::U32(v)) => out.chip_sub_rev = v as u8,
                (sc_key::FB_LENGTH, NvkvItem::U64(v)) => out.fb_length = v,
                (sc_key::WPR_LAYOUT_NON_WPR_HEAP_OFFSET, NvkvItem::U64(v)) => {
                    out.non_wpr_heap_offset = v;
                }
                (sc_key::WPR_LAYOUT_FRTS_OFFSET, NvkvItem::U64(v)) => out.frts_offset = v,
                (sc_key::BAR1_PDE_BASE, NvkvItem::U64(v)) => out.bar1_pde_base = v,
                (sc_key::BAR2_PDE_BASE, NvkvItem::U64(v)) => out.bar2_pde_base = v,
                (sc_key::SRIOV_MAX_GFID, NvkvItem::U32(v)) => out.sriov_max_gfid = v,
                (sc_key::SRIOV_BAR0_SIZE, NvkvItem::U64(v)) => out.sriov_bar0_size = v,
                (sc_key::SRIOV_BAR1_SIZE, NvkvItem::U64(v)) => out.sriov_bar1_size = v,
                (sc_key::SRIOV_BAR2_SIZE, NvkvItem::U64(v)) => out.sriov_bar2_size = v,
                (sc_key::VMMU_SEGMENT_SIZE, NvkvItem::U64(v)) => out.vmmu_segment_size = v,
                (sc_key::INTERNAL_CLIENT_HANDLE, NvkvItem::U32(v)) => out.internal_client = v,
                (sc_key::INTERNAL_DEVICE_HANDLE, NvkvItem::U32(v)) => out.internal_device = v,
                (sc_key::INTERNAL_SUBDEVICE_HANDLE, NvkvItem::U32(v)) => out.internal_subdevice = v,
                (sc_key::FB_REGION_COUNT, NvkvItem::U32(v)) => {
                    out.fb_region_count = v.min(MAX_NVGMC_FB_REGIONS as u32);
                }
                (sc_key::FB_REGION_BASE, NvkvItem::U64(v)) if reg_idx < MAX_NVGMC_FB_REGIONS => {
                    out.fb_regions[reg_idx].base = v;
                }
                (sc_key::FB_REGION_LIMIT, NvkvItem::U64(v)) if reg_idx < MAX_NVGMC_FB_REGIONS => {
                    out.fb_regions[reg_idx].limit = v;
                }
                (sc_key::FB_REGION_RESERVED, NvkvItem::U64(v))
                    if reg_idx < MAX_NVGMC_FB_REGIONS =>
                {
                    out.fb_regions[reg_idx].reserved = v;
                }
                (sc_key::FB_REGION_PERFORMANCE, NvkvItem::U32(v))
                    if reg_idx < MAX_NVGMC_FB_REGIONS =>
                {
                    out.fb_regions[reg_idx].performance = v;
                }
                (sc_key::FB_REGION_FLAGS, NvkvItem::U32(v)) if reg_idx < MAX_NVGMC_FB_REGIONS => {
                    out.fb_regions[reg_idx].flags = v;
                }
                (sc_key::FB_REGION_TAG, NvkvItem::U32(v)) if reg_idx < MAX_NVGMC_FB_REGIONS => {
                    out.fb_regions[reg_idx].tag = v;
                }
                _ => {}
            }
            true
        })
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

#[inline]
fn copy_bytes_novec(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    while i < n {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn nvkv_all_opcodes_roundtrip_exact() {
        let mut buf = vec![0u8; 512];
        let mut w = NvkvWriter::new(&mut buf);
        w.set_imm32(0, 0x0070, 1).unwrap();
        w.set_seq32(2, 0x0001, &[0x1111_2222, 0x3333_4444, 0x5555_6666])
            .unwrap();
        w.set_seq64(0, 0x1010, &[0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00])
            .unwrap();
        w.set_string8(0, 0x2000, b"RTX 3060").unwrap();
        w.set_array32(1, 0x0210, &[10, 20, 30]).unwrap();
        w.set_array64(3, 0x1100, &[0xaa, 0xbb]).unwrap();
        let len = w.bytes_written();
        assert_eq!(len % 8, 0);

        let mut seen: Vec<(u16, u16, u64)> = Vec::new();
        let mut seen_str = Vec::new();
        let mut seen_arr32 = Vec::new();
        let mut seen_arr64 = Vec::new();
        decode_nvkv(&buf[..len], |idx, key, item| {
            match item {
                NvkvItem::U32(v) => seen.push((idx, key, u64::from(v))),
                NvkvItem::U64(v) => seen.push((idx, key, v)),
                NvkvItem::Array8(b) => seen_str = b.to_vec(),
                NvkvItem::Array32(b) => seen_arr32 = b.to_vec(),
                NvkvItem::Array64(b) => seen_arr64 = b.to_vec(),
            }
            true
        })
        .unwrap();

        assert_eq!(
            seen,
            vec![
                (0, 0x0070, 1),
                (2, 0x0001, 0x1111_2222),
                (2, 0x0002, 0x3333_4444),
                (2, 0x0003, 0x5555_6666),
                (0, 0x1010, 0x1122_3344_5566_7788),
                (0, 0x1011, 0x99aa_bbcc_ddee_ff00),
            ]
        );
        assert_eq!(seen_str, b"RTX 3060\0");
        assert_eq!(seen_arr32.len(), 12);
        assert_eq!(seen_arr64.len(), 16);
    }

    #[test]
    fn gmcapi_header_and_gsp_init_roundtrip() {
        let hdr = GmcApiHeader::request(cmd::GSP_INIT, 256, 7, 49152);
        let mut hbuf = [0u8; GMCAPI_HEADER_BYTES];
        hdr.encode(&mut hbuf).unwrap();
        let dec = GmcApiHeader::decode(&hbuf).unwrap();
        assert_eq!(dec, hdr);
        assert!(!dec.is_response());
        assert_eq!(dec.command_id(), cmd::GSP_INIT);

        let si = R620SystemInfo {
            gpu_phys_addr: 0xf600_0000,
            gpu_phys_fb_addr: 0x40_0000_0000,
            gpu_phys_inst_addr: 0x44_0000_0000,
            domain: 0,
            bus: 1,
            device: 0,
            function: 0,
            vendor_id: 0x10de,
            device_id: 0x2504,
            subvendor_id: 0x1462,
            subdevice_id: 0x397d,
            revision_id: 0xa1,
            is_primary: true,
            max_user_va: 0x7fff_ffff_f000,
            host_page_size: 4096,
            notify_op_shared_surface_phys_addr: 0x1_0000_0000,
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: true,
            unpriv_profiling: true,
            disable_ecc: false,
            sriov_total_vfs: 0,
            sriov_first_vf_offset: 0,
            sriov_vf_flags: 0,
            vf_first_bar0: 0,
            vf_first_bar1: 0,
            vf_first_bar2: 0,
        };
        let mut tx = vec![0u8; 4096];
        let n = si.encode_nvkv(&mut tx).unwrap();
        let mut found_driver_ver = Vec::new();
        let mut found_dev_id = 0u32;
        decode_nvkv(&tx[..n], |_, key, item| {
            match (key, item) {
                (si_key::PCI_DEVICE_ID, NvkvItem::U32(v)) => found_dev_id = v,
                (si_key::KERNEL_DRIVER_VERSION_STRING, NvkvItem::Array8(b)) => {
                    found_driver_ver = b.to_vec();
                }
                _ => {}
            }
            true
        })
        .unwrap();
        assert_eq!(found_dev_id, 0x2504_10de);
        assert_eq!(found_driver_ver, b"620.73.04\0");

        // Build synthetic NVGMC_SC response and decode into R620GspStaticConfig
        let mut rx = vec![0u8; 1024];
        let mut rw = NvkvWriter::new(&mut rx);
        let uuid: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        rw.set_array8(0, sc_key::GPU_GID_SHA1, &uuid).unwrap();
        rw.set_string8(0, sc_key::GPU_NAME_STRING, b"NVIDIA GeForce RTX 3060")
            .unwrap();
        rw.set_seq64(0, sc_key::FB_LENGTH, &[12u64 << 30]).unwrap();
        rw.set_seq64(0, sc_key::WPR_LAYOUT_NON_WPR_HEAP_OFFSET, &[0x2_f000_0000])
            .unwrap();
        rw.set_seq64(0, sc_key::BAR1_PDE_BASE, &[0x2_efe0_0000])
            .unwrap();
        rw.set_seq64(0, sc_key::BAR2_PDE_BASE, &[0x2_efc0_0000])
            .unwrap();
        rw.set_imm32(0, sc_key::FB_REGION_COUNT, 1).unwrap();
        rw.set_seq64(0, sc_key::FB_REGION_BASE, &[0, 0x2_efff_ffff, 0])
            .unwrap();
        rw.set_imm32(0, sc_key::SRIOV_MAX_GFID, 8).unwrap();
        let rx_len = rw.bytes_written();

        let mut cfg = R620GspStaticConfig::empty();
        R620GspStaticConfig::decode_into(&rx[..rx_len], &mut cfg).unwrap();
        assert_eq!(cfg.gpu_uuid, uuid);
        assert_eq!(&cfg.gpu_name[..24], b"NVIDIA GeForce RTX 3060\0");
        assert_eq!(cfg.fb_length, 12u64 << 30);
        assert_eq!(cfg.non_wpr_heap_offset, 0x2_f000_0000);
        assert_eq!(cfg.bar1_pde_base, 0x2_efe0_0000);
        assert_eq!(cfg.bar2_pde_base, 0x2_efc0_0000);
        assert_eq!(cfg.fb_region_count, 1);
        assert_eq!(cfg.fb_regions[0].base, 0);
        assert_eq!(cfg.fb_regions[0].limit, 0x2_efff_ffff);
        assert_eq!(cfg.sriov_max_gfid, 8);
    }
}
