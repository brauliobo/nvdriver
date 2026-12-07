//! GA102/GA106 HS-Falcon FWSEC/Booter boot sequence, R620 `GMCAPI_CMD_GSP_INIT`
//! and R580 `SWAP_RX` sysmem shared-queue transport, and GSP-RM FB topology probing.
//!
//! Adapted to all L1/L2 API contracts:
//! - `#663` (`nvkv`): explicit `R620SystemInfo` fields (`gpu_phys_io_addr`, `host_arch`,
//!   `pci_config_mirror_{base,size}`, `flr_supported`, `bar0_64b_supported`,
//!   `console_mem_size`, `hypervisor_type`, `is_grid_build`); staging decode +
//!   `R620GspStaticConfig::validate_for_install()` + `has_fields()`.
//! - `#664` (`gsp_hs_falcon`) & `#703` (`gsp_msgq`): fail-closed handling of
//!   `HsFalconExecError::Unquiesced` across `execute_hs_falcon_ga102`,
//!   `handle_exec_hs_binary_ga102`, `handle_exec_generic_bootloader_ga102`, and
//!   `execute_gsp_sequencer_core_op` (never releasing DMA backing or session slots
//!   when quiescence is unconfirmed).
//! - `#702` (`rmapi`): `FbTopology` probing including `NV2080_CTRL_FB_INFO_INDEX_LTS_COUNT` (`0x23`).

use super::{
    copy_bytes_novec, gsp_abi, rd_u32_le, rd_u64_le, status_errno, wr_u32_le, zero_bytes_novec,
    GspWorkspace, LiveGspSession, GSP_BOOT_POLL_ITERS, GSP_RPC_POLL_ITERS, NOTE_GSP_SEQ_CMDS,
    NOTE_GSP_STAGE,
};
use crate::{
    dma::LinuxDma,
    gpu::{GpuLease, LockedGpuRegisters},
};
use core::{ffi::c_void, ptr, ptr::NonNull};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::ArchFamily,
        ga10x_gsp::{pci_config_mirror_for_family, HYPERVISOR_UNKNOWN},
        gsp_boot::{
            calculate_wpr_heap_size, init_wpr_meta_tu102, program_libos_boot_args_addr, riscv_reg,
            verify_frts_wpr2, GspFirmwareChipFamily, Tu102WprInputs,
        },
        gsp_hs_falcon::{
            decode_usable_fb_size_gp102, execute_hs_falcon_ga102, flcn_off,
            handle_exec_generic_bootloader_ga102, handle_exec_hs_binary_ga102, is_debug_mode_ga100,
            is_riscv_active_ga102, pack_kind, parse_fwsec_from_vbios, patch_booter_signature,
            patch_fwsec_frts_image, patch_fwsec_sb_image, read_gsp_ucode_fuse_version_ga100,
            read_sec2_ucode_fuse_version_ga100, reset_falcon_ga102, reset_into_riscv_ga102,
            BooterHeader, BooterPatchMeta, FalconRegs, GenericBlDesc, GspBootPack,
            GspLoadExecGenericBootloaderParams, GspLoadExecHsBinaryParams, HsFalconExecError,
            HsFalconExecParams, RiscvBootDesc,
        },
        gsp_image::{self, GspFwRelease},
        gsp_msgq::{
            execute_gsp_sequencer_core_op, init_libos_log_page_table, write_gsp_rm_init_args,
            write_gsp_rm_init_args_620, write_libos_init_args_v3, write_libos_init_args_v3_620,
            GspStaticInfo, GspSystemInfoParams, SysmemGspQueue, GSP_CMDQ_OFFSET,
            GSP_OOM_REPORT_BYTES, GSP_QUEUE_ELEM_SIZE_MAX_620, GSP_SHARED_QUEUE_PAGES_620,
            GSP_STATIC_INFO_BYTES, GSP_STATQ_OFFSET, LIBOS3_LOGINIT_BYTES, LIBOS3_SMALL_LOG_BYTES,
            LIBOS_LOG_BUFFER_BYTES, MSG_580_PAYLOAD_OFFSET, MSG_620_NVDM_PAYLOAD_OFFSET,
            MSG_620_RPC_PAYLOAD_OFFSET, RM_STATE_MONITOR_BYTES,
        },
        gsp_rpc::{
            event, func, ContinuationAssembler, GspAbiVersion, GspUnlockRegistryConfig, RpcHeader,
            MSG_ELEM_HDR_620_NO_ENC, MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC,
            NV_PGSP_QUEUE_HEAD_0, RPC_HEADER_BYTES, RPC_MAX_LENGTH,
        },
        gsp_sequencer::{execute_rpc_sequencer, SequencerHost},
        nvkv::{
            cmd as gmcapi_cmd, host_arch, sc_present, GmcApiHeader, R620GspStaticConfig,
            R620SystemInfo, GMCAPI_HEADER_BYTES,
        },
        registers::RegisterIo,
    },
};

use nv_rs_core::gpu::gsp_msgq::{
    GSP_CMDQ_BYTES, GSP_SHARED_QUEUE_BYTES, GSP_SHARED_QUEUE_BYTES_620, GSP_STATQ_BYTES,
    GSP_STATQ_BYTES_620,
};
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;

pub(super) const GSP_WPR_META_DMA_BYTES: u64 = 0x1000;
pub(super) const REG_PFB_CSTATUS: u32 = 0x0010_0ce0;
pub(super) const REG_PFB_NISO_FLUSH_SYSMEM_ADDR: u32 = 0x0010_0c10;
pub(super) const REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: u32 = 0x0010_0c40;
pub(super) const REG_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5f04;
pub(super) const VBIOS_MAX_BYTES: usize = 0x10_0000;
pub(super) const R620_MAX_STATIC_INFO_BYTES: u32 = 48 * 1024;

static mut GSP_BOOT_FW_BUF: [u8; 256] = [0; 256];
static mut GSP_BOOT_FW_LEN: usize = 0;

/// Sets an optional `request_firmware` path override for `<chip>_boot.fw` (`gsp_boot_fw` param).
#[allow(dead_code)]
pub fn set_gsp_boot_fw_override(bytes: &[u8]) {
    unsafe {
        let dst = ptr::addr_of_mut!(GSP_BOOT_FW_BUF).cast::<u8>();
        let n = bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(bytes.len())
            .min(255);
        let mut i = 0usize;
        while i < n {
            ptr::write_volatile(dst.add(i), bytes[i]);
            i += 1;
        }
        ptr::write_volatile(dst.add(n), 0);
        *ptr::addr_of_mut!(GSP_BOOT_FW_LEN) = n;
    }
}

#[cfg(test)]
pub(super) fn gsp_boot_fw_override_bytes() -> &'static [u8] {
    unsafe {
        let len = *ptr::addr_of!(GSP_BOOT_FW_LEN);
        core::slice::from_raw_parts(ptr::addr_of!(GSP_BOOT_FW_BUF).cast::<u8>(), len)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct NvRsGspPciInfo {
    pub bar0_phys: u64,
    pub bar1_phys: u64,
    pub bar2_phys: u64,
    pub max_user_va: u64,
    pub host_page_size: u64,
    pub domain: u32,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subvendor_id: u16,
    pub subdevice_id: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub revision_id: u8,
    pub is_primary: u8,
    pub pad: [u8; 3],
}

/// Extra PCI/host capability fields queried via `nv_rs_ga10x_pci_info` for `#663` `R620SystemInfo`.
#[derive(Clone, Copy)]
pub(super) struct Ga10xExtraPciInfo {
    pub gpu_phys_io_addr: u64,
    pub flr_supported: bool,
    pub bar0_64b_supported: bool,
    pub hypervisor_type: u32,
}

impl Default for Ga10xExtraPciInfo {
    fn default() -> Self {
        Self {
            gpu_phys_io_addr: 0,
            flr_supported: false,
            bar0_64b_supported: false,
            hypervisor_type: HYPERVISOR_UNKNOWN,
        }
    }
}

unsafe extern "C" {
    fn nv_rs_firmware_request(
        pci: *mut c_void,
        name: *const u8,
        data: *mut *const u8,
        size: *mut usize,
        handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_write32_unless_suspend_revoked(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_set_tensor_fp32_rate(gpu_id: u32, rate: u8);
    fn nv_rs_dyn_bar1_p2p() -> bool;
    fn nv_rs_unpriv_profiling() -> bool;
    fn nv_rs_disable_ecc() -> bool;

    fn nv_rs_gsp_radix3_alloc(
        pci: *mut c_void,
        fw_bytes: *const u8,
        fw_len: usize,
        out_lvl0_dma: *mut u64,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_gsp_radix3_free(handle: *mut c_void);

    fn nv_rs_gsp_queue_alloc(
        pci: *mut c_void,
        cmdq_bytes: u32,
        statq_bytes: u32,
        out_pt_dma: *mut u64,
        out_vmap: *mut *mut u8,
        out_total_bytes: *mut usize,
        out_pt_entries: *mut u32,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_gsp_queue_sync_write(handle: *mut c_void);
    fn nv_rs_gsp_queue_sync_write_range(handle: *mut c_void, byte_off: usize, len: usize);
    fn nv_rs_gsp_queue_sync_page(handle: *mut c_void, byte_off: usize);
    fn nv_rs_gsp_queue_sync_read(handle: *mut c_void);
    fn nv_rs_gsp_queue_sync_read_range(handle: *mut c_void, byte_off: usize, len: usize);
    fn nv_rs_gsp_queue_free(handle: *mut c_void);

    fn nv_rs_gsp_pci_info(pci: *mut c_void, out: *mut NvRsGspPciInfo) -> i32;
    fn nv_rs_gsp_read_vbios(
        pci: *mut c_void,
        dst: *mut u8,
        max_bytes: usize,
        out_bytes: *mut usize,
    ) -> i32;
    fn nv_rs_gsp_log(pci: *mut c_void, stage: u32, a: u32, b: u32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut crate::ga10x_gsp::PciInfo) -> i32;
}

#[inline]
pub(super) unsafe fn gsp_log(pci: *mut c_void, stage: u32, a: u32, b: u32) {
    unsafe {
        nv_rs_gsp_log(pci, stage, a, b);
    }
}

#[inline]
pub(super) unsafe fn gsp_queue_sync_write(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe { nv_rs_gsp_queue_sync_write(handle) };
    }
}

#[inline]
pub(super) unsafe fn gsp_queue_sync_write_range(handle: *mut c_void, off: usize, len: usize) {
    if !handle.is_null() {
        unsafe { nv_rs_gsp_queue_sync_write_range(handle, off, len) };
    }
}

#[inline]
pub(super) unsafe fn gsp_queue_sync_page(handle: *mut c_void, off: usize) {
    if !handle.is_null() {
        unsafe { nv_rs_gsp_queue_sync_page(handle, off) };
    }
}

#[inline]
pub(super) unsafe fn gsp_queue_sync_read(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe { nv_rs_gsp_queue_sync_read(handle) };
    }
}

#[inline]
pub(super) unsafe fn gsp_queue_sync_read_range(handle: *mut c_void, off: usize, len: usize) {
    if !handle.is_null() {
        unsafe { nv_rs_gsp_queue_sync_read_range(handle, off, len) };
    }
}

#[inline]
pub(super) unsafe fn query_gsp_pci_info(pci: *mut c_void, out: &mut NvRsGspPciInfo) -> i32 {
    unsafe { nv_rs_gsp_pci_info(pci, out) }
}

/// Clears `REG_PFB_NISO_FLUSH_SYSMEM_ADDR` and `REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI` and
/// flushes the posted MMIO writes with a BAR0 readback. Returns `true` only when both
/// writes and the flush readback succeed on a present device (`val != u32::MAX`).
#[inline(never)]
pub(super) unsafe fn clear_sysmem_flush_regs(pci: *mut c_void) -> bool {
    if pci.is_null() {
        return false;
    }
    let w_lo = unsafe { nv_rs_pci_write32(pci, u64::from(REG_PFB_NISO_FLUSH_SYSMEM_ADDR), 0) };
    let w_hi = unsafe { nv_rs_pci_write32(pci, u64::from(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI), 0) };
    let mut rd_val = 0u32;
    let rd = unsafe { nv_rs_pci_read32(pci, 0, &mut rd_val) };
    w_lo == 0 && w_hi == 0 && rd == 0 && rd_val != u32::MAX
}

/// Queries extended PCI/host metadata (`bar[5]` I/O BAR, FLR, 64-bit BAR0, hypervisor type)
/// into `out` without placing `crate::ga10x_gsp::PciInfo` on the caller's stack frame.
#[inline(never)]
pub(super) unsafe fn query_ga10x_extra_pci_info(pci: *mut c_void, out: &mut Ga10xExtraPciInfo) {
    *out = Ga10xExtraPciInfo::default();
    #[cfg(not(nv_rs_edu_guest))]
    {
        let mut raw = crate::ga10x_gsp::PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(pci, &mut raw) } == 0 {
            out.gpu_phys_io_addr = if (raw.io_bars & (1 << 5)) != 0 {
                raw.bar[5]
            } else {
                0
            };
            out.flr_supported = raw.flr_supported != 0;
            out.bar0_64b_supported = raw.bar0_64b != 0;
            out.hypervisor_type = raw.hypervisor_type;
        }
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = pci;
}

#[inline]
unsafe fn gsp_read_vbios(
    pci: *mut c_void,
    dst: *mut u8,
    max_bytes: usize,
    out_bytes: *mut usize,
) -> i32 {
    unsafe { nv_rs_gsp_read_vbios(pci, dst, max_bytes, out_bytes) }
}

#[inline]
pub(super) fn log_dma_addr(pci: *mut c_void, tag: u32, dma_addr: u64) {
    unsafe {
        gsp_log(pci, tag, (dma_addr >> 32) as u32, dma_addr as u32);
    }
}

/// Structured GA102/GA106 boot execution error preserving `#664`/`#703` fail-closed
/// quiescence state so callers never free DMA backing or release a session slot when
/// Falcon quiescence is unconfirmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BootExecError {
    pub errno: i32,
    pub unquiesced: bool,
}

impl BootExecError {
    #[inline]
    pub const fn quiesced(errno: i32) -> Self {
        Self {
            errno,
            unquiesced: false,
        }
    }

    #[inline]
    pub const fn unquiesced(errno: i32) -> Self {
        Self {
            errno,
            unquiesced: true,
        }
    }

    #[inline]
    pub fn from_hs(err: HsFalconExecError) -> Self {
        match err {
            HsFalconExecError::Quiesced(st) | HsFalconExecError::InvalidInput(st) => Self {
                errno: status_errno(st),
                unquiesced: false,
            },
            HsFalconExecError::Unquiesced { cleanup_err, .. } => Self {
                errno: status_errno(cleanup_err),
                unquiesced: true,
            },
        }
    }
}

impl From<i32> for BootExecError {
    #[inline]
    fn from(errno: i32) -> Self {
        Self::quiesced(errno)
    }
}

pub(super) fn boot_pack_candidates(family: GspFirmwareChipFamily) -> &'static [&'static [u8]] {
    match family {
        GspFirmwareChipFamily::Tu10x => &[
            b"nvidia/nvdriver/tu102_boot.fw\0",
            b"nvidia-rs/620.73.04/tu102_boot.fw\0",
            b"nvidia-rs/580.178.04/tu102_boot.fw\0",
        ],
        GspFirmwareChipFamily::Tu11x => &[
            b"nvidia/nvdriver/tu116_boot.fw\0",
            b"nvidia-rs/620.73.04/tu116_boot.fw\0",
            b"nvidia-rs/580.178.04/tu116_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ga100 => &[
            b"nvidia/nvdriver/ga100_boot.fw\0",
            b"nvidia-rs/620.73.04/ga100_boot.fw\0",
            b"nvidia-rs/580.178.04/ga100_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ga10x => &[
            b"nvidia/nvdriver/ga102_boot.fw\0",
            b"nvidia-rs/620.73.04/ga102_boot.fw\0",
            b"nvidia-rs/580.178.04/ga102_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ad10x => &[
            b"nvidia/nvdriver/ad102_boot.fw\0",
            b"nvidia-rs/620.73.04/ad102_boot.fw\0",
            b"nvidia-rs/580.178.04/ad102_boot.fw\0",
        ],
        GspFirmwareChipFamily::Null
        | GspFirmwareChipFamily::Gh100
        | GspFirmwareChipFamily::Gb10x
        | GspFirmwareChipFamily::Gb20x
        | GspFirmwareChipFamily::Gb10y
        | GspFirmwareChipFamily::Gb20y => &[],
    }
}

pub(super) struct LoadedFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    pub size: usize,
}

impl LoadedFirmware {
    unsafe fn request_name(pci: *mut c_void, name: &[u8]) -> Result<Self, i32> {
        unsafe {
            let mut data = ptr::null();
            let mut size = 0usize;
            let mut handle = ptr::null_mut();
            let err =
                nv_rs_firmware_request(pci, name.as_ptr(), &mut data, &mut size, &mut handle);
            if err != 0 {
                return Err(err);
            }
            let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
            else {
                if !handle.is_null() {
                    nv_rs_firmware_release(handle);
                }
                return Err(-5);
            };
            Ok(Self { handle, data, size })
        }
    }

    pub(super) unsafe fn request_gsp(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<(Self, Option<Self>, GspAbiVersion, GspFwRelease), i32> {
        unsafe {
            let preferred = gsp_abi();
            let mut ver_buf = [0u8; 64];
            let ver_len = crate::rmapi_node::configured_driver_version(&mut ver_buf);
            let mut last = -95;
            for release in gsp_image::releases_for_abi_with_hint(preferred, &ver_buf[..ver_len])
                .into_iter()
                .flatten()
            {
                let Some(name) = gsp_image::firmware_filename_cstr_for_release(family, release)
                else {
                    continue;
                };
                match Self::request_name(pci, name) {
                    Ok(fw) => {
                        if preferred == GspAbiVersion::R620 {
                            let Some(uc_name) =
                                gsp_image::ucodes_filename_cstr_for_release(family, release)
                            else {
                                continue;
                            };
                            match Self::request_name(pci, uc_name) {
                                Ok(uc) => return Ok((fw, Some(uc), preferred, release)),
                                Err(err) => {
                                    last = err;
                                    continue;
                                }
                            }
                        }
                        return Ok((fw, None, preferred, release));
                    }
                    Err(err) => last = err,
                }
            }
            if preferred == GspAbiVersion::R620 {
                for &release in gsp_image::releases_for_abi(GspAbiVersion::R580) {
                    let Some(name) = gsp_image::firmware_filename_cstr_for_release(family, release)
                    else {
                        continue;
                    };
                    if let Ok(fw) = Self::request_name(pci, name) {
                        return Ok((fw, None, GspAbiVersion::R580, release));
                    }
                }
            }
            Err(last)
        }
    }

    pub(super) unsafe fn request_boot_pack(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<Self, i32> {
        let candidates = boot_pack_candidates(family);
        if candidates.is_empty() {
            return Err(-95);
        }
        unsafe {
            let ov_len = *ptr::addr_of!(GSP_BOOT_FW_LEN);
            if ov_len > 0 {
                let ov = core::slice::from_raw_parts(
                    ptr::addr_of!(GSP_BOOT_FW_BUF).cast::<u8>(),
                    ov_len + 1,
                );
                return Self::request_name(pci, ov);
            }
            let mut last = -2;
            for &cand in candidates {
                match Self::request_name(pci, cand) {
                    Ok(fw) => return Ok(fw),
                    Err(e) => last = e,
                }
            }
            Err(last)
        }
    }

    pub(super) fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

pub(super) struct Radix3Owned {
    handle: *mut c_void,
    pub lvl0_dma: u64,
}

impl Radix3Owned {
    pub(super) fn allocate(pci: *mut c_void, fwimage: &[u8]) -> Result<Self, i32> {
        let mut lvl0_dma = 0u64;
        let mut handle = ptr::null_mut();
        let err = unsafe {
            nv_rs_gsp_radix3_alloc(
                pci,
                fwimage.as_ptr(),
                fwimage.len(),
                &mut lvl0_dma,
                &mut handle,
            )
        };
        if err != 0 || handle.is_null() {
            return Err(if err != 0 { err } else { -12 });
        }
        Ok(Self { handle, lvl0_dma })
    }
}

impl Drop for Radix3Owned {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            unsafe {
                nv_rs_gsp_radix3_free(h);
            }
        }
    }
}

pub(super) struct SharedQueueOwned {
    pub handle: *mut c_void,
    pub pt_dma: u64,
    vmap: *mut u8,
    total_bytes: usize,
    pub pt_entries: u32,
}

impl SharedQueueOwned {
    pub(super) const fn empty() -> Self {
        Self {
            handle: ptr::null_mut(),
            pt_dma: 0,
            vmap: ptr::null_mut(),
            total_bytes: 0,
            pt_entries: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn from_test_slice(buf: &mut [u8]) -> Self {
        Self {
            handle: ptr::null_mut(),
            pt_dma: 0,
            vmap: buf.as_mut_ptr(),
            total_bytes: buf.len(),
            pt_entries: 0,
        }
    }

    pub(super) fn allocate(pci: *mut c_void, abi: GspAbiVersion) -> Result<Self, i32> {
        let (statq_bytes, min_total) = match abi {
            GspAbiVersion::R620 => (GSP_STATQ_BYTES_620 as u32, GSP_SHARED_QUEUE_BYTES_620),
            GspAbiVersion::R580 => (GSP_STATQ_BYTES as u32, GSP_SHARED_QUEUE_BYTES),
        };
        let mut q = Self::empty();
        let err = unsafe {
            nv_rs_gsp_queue_alloc(
                pci,
                GSP_CMDQ_BYTES as u32,
                statq_bytes,
                &mut q.pt_dma,
                &mut q.vmap,
                &mut q.total_bytes,
                &mut q.pt_entries,
                &mut q.handle,
            )
        };
        if err != 0 || q.handle.is_null() || q.vmap.is_null() || q.total_bytes < min_total {
            q.free_now();
            return Err(if err != 0 { err } else { -12 });
        }
        Ok(q)
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.vmap.is_null() || self.total_bytes == 0 {
            &mut []
        } else {
            unsafe { core::slice::from_raw_parts_mut(self.vmap, self.total_bytes) }
        }
    }

    pub(super) fn sync_write(&self) {
        unsafe { gsp_queue_sync_write(self.handle) };
    }

    pub(super) fn free_now(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            self.vmap = ptr::null_mut();
            self.total_bytes = 0;
            unsafe {
                nv_rs_gsp_queue_free(h);
            }
        }
    }
}

pub(super) struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    pub(super) fn allocate(len: usize) -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(len) }.cast::<u8>();
        NonNull::new(raw).map(|ptr| Self { ptr, len }).ok_or(-12)
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr().cast()) };
    }
}

pub(super) struct DmaBuffer {
    pub backing: Backing,
    pub mapping: DeviceMapping,
}

impl DmaBuffer {
    pub(super) fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
        let aligned = (bytes.max(0x1000) + 0xfff) & !0xfff;
        let backing = dma.allocate(aligned, 0x1000).map_err(|e| e.0)?;
        let mapping = match dma.map(&backing) {
            Ok(m) => m,
            Err(e) => {
                let _ = dma.release(&backing);
                return Err(e.0);
            }
        };
        Ok(Self { backing, mapping })
    }

    pub(super) fn write_all(&self, dma: &mut LinuxDma, data: &[u8]) -> Result<(), i32> {
        unsafe { dma.write_backing(&self.backing, 0, data).map_err(|e| e.0)? };
        dma.flush_backing(&self.backing).map_err(|e| e.0)
    }

    pub(super) fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}

pub(super) trait GspCallHost: SequencerHost {
    fn log_gsp(&self, _stage: u32, _a: u32, _b: u32) {}
    fn handle_gmcapi(&mut self, _cid: u32, _body: &[u8]) -> Result<(), NvStatus> {
        Ok(())
    }
    fn is_unquiesced(&self) -> bool {
        false
    }
    fn is_suspend_revoked(&self) -> bool {
        false
    }
}

/// Low-level register bus abstracted so native boot's revocation-checked BAR0 wrapper
/// can be shared verbatim between production `LockedGpuRegisters` and host unit tests.
pub(super) trait RevocationCheckedBus {
    fn read_reg(&mut self, offset: u32) -> Result<u32, i32>;
    fn write_reg_unless_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32>;
    fn is_suspend_revoked(&self) -> bool;
}

impl RevocationCheckedBus for LockedGpuRegisters {
    #[inline]
    fn read_reg(&mut self, offset: u32) -> Result<u32, i32> {
        self.read(offset)
    }

    #[inline]
    fn write_reg_unless_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.write_unless_suspend_revoked(offset, value)
    }

    #[inline]
    fn is_suspend_revoked(&self) -> bool {
        super::pci_is_suspend_dma_revoked(self.pci_token())
    }
}

/// Raw PCI-token [`RevocationCheckedBus`] adapter for teardown paths that hold
/// `GspSessionsGuard` without an active `LockedGpuRegisters` guard.
pub(super) struct PciTokenBus {
    pci: *mut c_void,
}

impl PciTokenBus {
    #[inline]
    pub(super) fn new(pci: *mut c_void) -> Self {
        Self { pci }
    }
}

impl RevocationCheckedBus for PciTokenBus {
    #[inline]
    fn read_reg(&mut self, offset: u32) -> Result<u32, i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(rc)
        }
    }

    #[inline]
    fn write_reg_unless_revoked(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        let rc =
            unsafe { nv_rs_pci_write32_unless_suspend_revoked(self.pci, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline]
    fn is_suspend_revoked(&self) -> bool {
        super::pci_is_suspend_dma_revoked(self.pci)
    }
}

/// `RegisterIo` wrapper over `LockedGpuRegisters` (or a mock bus in tests) used during
/// native GSP boot.
///
/// Serializes every BAR0 write against `nv_rs_pci_revoke_bus_master_for_suspend` via
/// `nv_rs_pci_write32_unless_suspend_revoked` (under `nv_rs_pci->access`) and checks
/// revocation before every BAR0 read so a lost-device suspend stops native boot before
/// Falcon DMA/CPU startup (or aborts any in-flight poll immediately) without stalling
/// suspend behind `GspSessionsGuard`.
pub(super) struct RevocationCheckedRegisters<'a, B: RevocationCheckedBus = LockedGpuRegisters> {
    bus: &'a mut B,
    pub(super) revoked: bool,
}

impl<'a, B: RevocationCheckedBus> RevocationCheckedRegisters<'a, B> {
    pub(super) fn new(bus: &'a mut B) -> Self {
        let revoked = bus.is_suspend_revoked();
        Self { bus, revoked }
    }

    pub(super) fn read(&mut self, offset: u32) -> Result<u32, i32> {
        if self.revoked || self.bus.is_suspend_revoked() {
            self.revoked = true;
            return Err(-5);
        }
        self.bus.read_reg(offset)
    }

    pub(super) fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        if self.revoked {
            return Err(-5);
        }
        match self.bus.write_reg_unless_revoked(offset, value) {
            Ok(()) => Ok(()),
            Err(err) => {
                if err == -5 || err == -19 || self.bus.is_suspend_revoked() {
                    self.revoked = true;
                }
                Err(err)
            }
        }
    }
}

impl<B: RevocationCheckedBus> RegisterIo for RevocationCheckedRegisters<'_, B> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.read(offset).map_err(|_| NvStatus(0x40))
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write(offset, value).map_err(|_| NvStatus(0x40))
    }
}

/// BAR0 + sequencer host operating over revocation-checked `LockedGpuRegisters` during boot.
pub(super) struct BootBar0Host<'a, 'b> {
    pub regs: &'a mut RevocationCheckedRegisters<'b>,
    pub reg_save_area: [u32; 8],
    pub libos_args_dma: u64,
    pub boot_app_version: u32,
    pub unquiesced: bool,
}

impl RegisterIo for BootBar0Host<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
}

impl SequencerHost for BootBar0Host<'_, '_> {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }
    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }
    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        execute_gsp_sequencer_core_op(
            self.regs,
            op,
            self.libos_args_dma,
            self.boot_app_version,
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
        .map_err(|err| {
            if matches!(err, HsFalconExecError::Unquiesced { .. }) {
                self.unquiesced = true;
            }
            err.status()
        })
    }
}

impl GspCallHost for BootBar0Host<'_, '_> {
    fn is_unquiesced(&self) -> bool {
        self.unquiesced
    }
    fn is_suspend_revoked(&self) -> bool {
        self.regs.revoked || self.regs.bus.is_suspend_revoked()
    }
}

/// Live PCI BAR0 + sequencer host used by `LiveGspSession` under `GspSessionsGuard`.
pub(super) struct GspPciHost {
    pub pci: *mut c_void,
    reg_save_area: [u32; 8],
    libos_args_dma: u64,
    boot_app_version: u32,
    bl_desc: Option<GenericBlDesc>,
    bl_img_ptr: *const u8,
    bl_img_len: usize,
    pub unquiesced: bool,
    check_suspend_revoked: bool,
    pub revoked: bool,
}

impl GspPciHost {
    pub(super) fn new(pci: *mut c_void) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: 0,
            boot_app_version: 0,
            bl_desc: None,
            bl_img_ptr: ptr::null(),
            bl_img_len: 0,
            unquiesced: false,
            check_suspend_revoked: false,
            revoked: false,
        }
    }

    pub(super) fn with_ws(pci: *mut c_void, ws: &GspWorkspace) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: ws.libos_args_dma,
            boot_app_version: ws.boot_app_version,
            bl_desc: ws.bl_desc,
            bl_img_ptr: ws.bl_img.as_ptr(),
            bl_img_len: ws.bl_img_len,
            unquiesced: false,
            check_suspend_revoked: false,
            revoked: false,
        }
    }

    /// Creates a `GspPciHost` whose BAR0 writes serialize against suspend DMA
    /// revocation via `nv_rs_pci_write32_unless_suspend_revoked` (under `p->access`)
    /// and whose reads/polls abort immediately once `suspend_dma_revoked` is observed.
    pub(super) fn with_ws_revocation_checked(pci: *mut c_void, ws: &GspWorkspace) -> Self {
        let mut h = Self::with_ws(pci, ws);
        h.check_suspend_revoked = true;
        h.revoked = super::pci_is_suspend_dma_revoked(pci);
        h
    }
}

impl RegisterIo for GspPciHost {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        if self.check_suspend_revoked && (self.revoked || super::pci_is_suspend_dma_revoked(self.pci))
        {
            self.revoked = true;
            return Err(NvStatus(0x40));
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(NvStatus(0x40))
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let rc = if self.check_suspend_revoked {
            if self.revoked {
                return Err(NvStatus(0x40));
            }
            let r = unsafe {
                nv_rs_pci_write32_unless_suspend_revoked(self.pci, u64::from(offset), value)
            };
            if r == -5 || r == -19 || super::pci_is_suspend_dma_revoked(self.pci) {
                self.revoked = true;
            }
            r
        } else {
            unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) }
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
}

impl SequencerHost for GspPciHost {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }

    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        let pci = self.pci;
        let libos_args = self.libos_args_dma;
        let app_ver = self.boot_app_version;
        let mut raw_io = GspPciHost::new(pci);
        raw_io.check_suspend_revoked = self.check_suspend_revoked;
        raw_io.revoked = self.revoked;
        let res = execute_gsp_sequencer_core_op(&mut raw_io, op, libos_args, app_ver, |us| unsafe {
            nv_rs_os_busy_us(us)
        })
        .map_err(|err| {
            if matches!(err, HsFalconExecError::Unquiesced { .. }) {
                self.unquiesced = true;
            }
            err.status()
        });
        if raw_io.revoked {
            self.revoked = true;
        }
        res
    }
}

impl GspCallHost for GspPciHost {
    fn log_gsp(&self, stage: u32, a: u32, b: u32) {
        if !self.pci.is_null() {
            unsafe { gsp_log(self.pci, stage, a, b) };
        }
    }

    fn is_unquiesced(&self) -> bool {
        self.unquiesced
    }

    fn is_suspend_revoked(&self) -> bool {
        self.check_suspend_revoked && (self.revoked || super::pci_is_suspend_dma_revoked(self.pci))
    }

    fn handle_gmcapi(&mut self, cid: u32, body: &[u8]) -> Result<(), NvStatus> {
        match cid {
            gmcapi_cmd::EXEC_GENERIC_BOOTLOADER => {
                let bl_params = GspLoadExecGenericBootloaderParams::parse(body)?;
                let bl_desc = self.bl_desc.ok_or(NvStatus::INVALID_ARGUMENT)?;
                if self.bl_img_ptr.is_null() || self.bl_img_len == 0 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let bl_img =
                    unsafe { core::slice::from_raw_parts(self.bl_img_ptr, self.bl_img_len) };
                let pci = self.pci;
                let libos_args = self.libos_args_dma;
                let app_ver = self.boot_app_version;
                let mut raw_io = GspPciHost::new(pci);
                raw_io.check_suspend_revoked = self.check_suspend_revoked;
                raw_io.revoked = self.revoked;
                let res = handle_exec_generic_bootloader_ga102(
                    &mut raw_io,
                    &bl_params,
                    &bl_desc,
                    bl_img,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
                .map_err(|err| {
                    if matches!(err, HsFalconExecError::Unquiesced { .. }) {
                        self.unquiesced = true;
                    }
                    err.status()
                });
                if raw_io.revoked {
                    self.revoked = true;
                }
                res
            }
            gmcapi_cmd::EXEC_HS_BINARY => {
                let hs_params = GspLoadExecHsBinaryParams::parse(body)?;
                let pci = self.pci;
                let libos_args = self.libos_args_dma;
                let app_ver = self.boot_app_version;
                let mut raw_io = GspPciHost::new(pci);
                raw_io.check_suspend_revoked = self.check_suspend_revoked;
                raw_io.revoked = self.revoked;
                let res = handle_exec_hs_binary_ga102(
                    &mut raw_io,
                    &hs_params,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
                .map_err(|err| {
                    if matches!(err, HsFalconExecError::Unquiesced { .. }) {
                        self.unquiesced = true;
                    }
                    err.status()
                });
                if raw_io.revoked {
                    self.revoked = true;
                }
                res
            }
            _ => Ok(()),
        }
    }
}

/// Sends one synchronous RM RPC over `SysmemGspQueue` (dispatched by `abi`: R620 MCTP+NVDM or R580).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sysmem_rpc_call<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    scratch: &mut [u8],
    nvdm_buf: &mut [u8],
    function: u32,
    tx_payload: &[u8],
    rx_out: &mut [u8],
    expected_rx_len: usize,
    max_polls: u32,
) -> Result<(NvStatus, usize), NvStatus> {
    sysmem_rpc_call_tracked(
        abi,
        queue,
        shared,
        host,
        scratch,
        nvdm_buf,
        function,
        tx_payload,
        rx_out,
        expected_rx_len,
        max_polls,
    )
    .map_err(|(st, _)| st)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sysmem_rpc_call_tracked<H: GspCallHost>(
    abi: GspAbiVersion,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    scratch: &mut [u8],
    nvdm_buf: &mut [u8],
    function: u32,
    tx_payload: &[u8],
    rx_out: &mut [u8],
    expected_rx_len: usize,
    max_polls: u32,
) -> Result<(NvStatus, usize), (NvStatus, bool)> {
    if host.is_unquiesced() || host.is_suspend_revoked() {
        return Err((NvStatus(0x40), false));
    }
    let q_handle = shared.handle;
    let shared_mem = shared.as_mut_slice();
    let (start_seq, _packets) = match abi {
        GspAbiVersion::R620 => queue.send_rpc_fragmented_620_ranged(
            shared_mem,
            scratch,
            nvdm_buf,
            host,
            function,
            tx_payload,
            0,
            GSP_QUEUE_ELEM_SIZE_MAX_620 - MSG_ELEM_HDR_620_NO_ENC - RPC_HEADER_BYTES,
            |off, len| unsafe { gsp_queue_sync_write_range(q_handle, off, len) },
        )?,
        GspAbiVersion::R580 => queue.send_fragmented_580_tracked(
            shared_mem,
            scratch,
            function,
            tx_payload,
            0,
            RPC_MAX_LENGTH,
            || host.write32(NV_PGSP_QUEUE_HEAD_0, 0),
            || unsafe { gsp_queue_sync_write(q_handle) },
        )?,
    };

    let cap = expected_rx_len.min(rx_out.len());
    let mut asm = ContinuationAssembler::new(function, start_seq, cap);
    let polls = max_polls.max(1);
    let sync_r = || unsafe { gsp_queue_sync_read(q_handle) };
    let sync_r_range =
        |off: usize, len: usize| unsafe { gsp_queue_sync_read_range(q_handle, off, len) };
    let sync_w_page = |off: usize| unsafe { gsp_queue_sync_page(q_handle, off) };

    // Spin briefly before calling udelay (matching stock `kgspRecvPoll_IMPL`'s `osSpinLoop()`),
    // keeping the full `polls * 10 us` wall-time budget for long boot/unload RPCs while also
    // bounding total occupied + empty receives so a flood of unrelated events/sequencer/stale
    // messages cannot livelock the caller.
    let mut empty_spin = 0u32;
    let mut delay_polls = 0u32;
    let mut occupied_msgs = 0u32;
    while delay_polls.saturating_add(occupied_msgs) < polls {
        if host.is_suspend_revoked() {
            return Err((NvStatus(0x40), true));
        }
        let shared_mem = shared.as_mut_slice();
        match abi {
            GspAbiVersion::R620 => {
                let recv = queue
                    .recv_one_620_ranged(shared_mem, scratch, host, sync_r_range, sync_w_page)
                    .map_err(|e| (e, true))?;
                match recv {
                    Some((nvdm_type, nvdm_len)) => {
                        occupied_msgs = occupied_msgs.saturating_add(1);
                        if nvdm_type == NVDM_TYPE_GMCAPI {
                            let gmc_slice = &scratch[MSG_620_NVDM_PAYLOAD_OFFSET
                                ..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                            if let Ok(hdr) = GmcApiHeader::decode(gmc_slice) {
                                let cid = hdr.command_id();
                                host.log_gsp(89, cid, hdr.param);
                                if !hdr.is_response() {
                                    let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                                    host.handle_gmcapi(cid, body).map_err(|e| (e, true))?;
                                }
                            } else {
                                host.log_gsp(89, 0x6d63_ffff, nvdm_len as u32);
                            }
                            continue;
                        }
                        if nvdm_type != NVDM_TYPE_RM_RPC {
                            host.log_gsp(89, 0x6e76_0000 | u32::from(nvdm_type), nvdm_len as u32);
                            continue;
                        }
                        let rpc = RpcHeader::decode(
                            &scratch[MSG_620_NVDM_PAYLOAD_OFFSET
                                ..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                        )
                        .map_err(|_| (NvStatus(0x2f), true))?;
                        if rpc.length as usize > nvdm_len {
                            return Err((NvStatus(0x2f), true));
                        }
                        let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            host.log_gsp(89, 0x1002_0000, plen as u32);
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch
                                    [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                            )
                            .map_err(|e| (e, true))?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            let ev_off = MSG_620_RPC_PAYLOAD_OFFSET;
                            if rpc.function == event::RC_TRIGGERED && plen >= 0x28 {
                                let eng = rd_u32_le(scratch, ev_off);
                                let chid = rd_u32_le(scratch, ev_off + 0x04);
                                let xid = rd_u32_le(scratch, ev_off + 0x10);
                                let fault_lo = rd_u32_le(scratch, ev_off + 0x1c);
                                let fault_hi = rd_u32_le(scratch, ev_off + 0x20);
                                let fault_ty = rd_u32_le(scratch, ev_off + 0x24);
                                host.log_gsp(89, 0xee00_1004, xid);
                                host.log_gsp(89, (eng << 16) | (chid & 0xffff), fault_ty);
                                host.log_gsp(89, fault_hi, fault_lo);
                            } else if rpc.function == event::OS_ERROR_LOG && plen >= 0x10 {
                                let xid = rd_u32_le(scratch, ev_off);
                                let chid = rd_u32_le(scratch, ev_off + 0x0c);
                                host.log_gsp(89, 0xee00_1006, (xid << 16) | (chid & 0xffff));
                            } else {
                                host.log_gsp(89, 0xee00_0000 | rpc.function, rpc.rpc_result);
                            }
                            continue;
                        }
                        if !asm.received_primary() && queue.consume_stale_reply(&rpc, start_seq) {
                            host.log_gsp(89, 0x25ee_0000 | (rpc.function & 0xffff), rpc.sequence);
                            continue;
                        }
                        let done = asm
                            .push(
                                &rpc,
                                &scratch
                                    [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                                &mut rx_out[..cap],
                            )
                            .map_err(|_| {
                                host.log_gsp(89, 0x2500_0000 | rpc.function, rpc.sequence);
                                (NvStatus(0x25), true)
                            })?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => {
                        if empty_spin < 512 {
                            empty_spin += 1;
                            core::hint::spin_loop();
                        } else if empty_spin < 712 {
                            empty_spin += 1;
                            host.delay_us(1);
                        } else {
                            delay_polls += 1;
                            host.delay_us(10);
                        }
                    }
                }
            }
            GspAbiVersion::R580 => {
                let recv = queue
                    .recv_one_580(shared_mem, scratch, sync_r, sync_w_page)
                    .map_err(|e| (e, true))?;
                match recv {
                    Some((_seq, rpc, plen)) => {
                        occupied_msgs = occupied_msgs.saturating_add(1);
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                            )
                            .map_err(|e| (e, true))?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            continue;
                        }
                        if !asm.received_primary() && queue.consume_stale_reply(&rpc, start_seq) {
                            host.log_gsp(89, 0x25ee_0000 | (rpc.function & 0xffff), rpc.sequence);
                            continue;
                        }
                        let done = asm
                            .push(
                                &rpc,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                                &mut rx_out[..cap],
                            )
                            .map_err(|_| (NvStatus(0x25), true))?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => {
                        if empty_spin < 512 {
                            empty_spin += 1;
                            core::hint::spin_loop();
                        } else if empty_spin < 712 {
                            empty_spin += 1;
                            host.delay_us(1);
                        } else {
                            delay_polls += 1;
                            host.delay_us(10);
                        }
                    }
                }
            }
        }
    }
    queue.record_stale_request(
        function,
        start_seq,
        asm.expected_seq(),
        asm.received_primary(),
    );
    host.log_gsp(89, 0x6500_0000 | function, start_seq);
    Err((NvStatus(0x65), true))
}

#[allow(dead_code)]
#[inline(never)]
pub(super) fn dump_libos_log_tail(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    buf: &DmaBuffer,
    buf_bytes: usize,
    scratch: &mut [u8],
    tag: u32,
) {
    let read_len = buf_bytes.min(scratch.len());
    if read_len < 64 {
        return;
    }
    let slice = &mut scratch[..read_len];
    if unsafe { dma.read_backing(&buf.backing, 0, slice) }.is_err() {
        return;
    }
    let cap = ((slice.len() >> 3) - 1) as u64;
    let put = rd_u64_le(slice, 0);
    unsafe { gsp_log(pci, tag, 0xffff_0000 | (tag & 0xffff), put as u32) };
    let mut cur = put;
    let floor = put.saturating_sub(cap);
    for idx in 0..24u32 {
        if cur < floor + 2 {
            break;
        }
        let meta_idx = 1 + ((cur - 2) % cap) as usize;
        let meta = rd_u64_le(slice, meta_idx * 8);
        let qwords = (meta >> 48) & 0xff;
        if !(2..=22).contains(&qwords) || cur < floor + qwords {
            break;
        }
        let base = cur - qwords;
        let arg0 = if qwords > 2 {
            let a0_idx = 1 + (base % cap) as usize;
            rd_u64_le(slice, a0_idx * 8)
        } else {
            0
        };
        let arg1 = if qwords > 3 {
            let a1_idx = 1 + ((base + 1) % cap) as usize;
            rd_u64_le(slice, a1_idx * 8)
        } else {
            0
        };
        unsafe {
            gsp_log(pci, tag, (meta >> 32) as u32, meta as u32);
            gsp_log(
                pci,
                tag + 200,
                (idx << 24) | ((arg0 >> 32) as u32 & 0x00ff_ffff),
                arg0 as u32,
            );
            if qwords > 3 {
                gsp_log(
                    pci,
                    tag + 220,
                    (idx << 24) | ((arg1 >> 32) as u32 & 0x00ff_ffff),
                    arg1 as u32,
                );
            }
        }
        cur = base;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_booter_dma_into(
    dma: &mut LinuxDma,
    pack: &GspBootPack<'_>,
    debug_mode: bool,
    fuse_ver: u32,
    is_load: bool,
    wpr_meta_dma: u64,
    out_buf: &mut Option<DmaBuffer>,
    out_params: &mut Option<HsFalconExecParams>,
) -> Result<(), i32> {
    let (k_hdr, k_img, k_sig, k_loc, k_meta, k_num) = match (is_load, debug_mode) {
        (true, false) => (
            pack_kind::LOAD_HDR_PROD,
            pack_kind::LOAD_IMG_PROD,
            pack_kind::LOAD_SIG_PROD,
            pack_kind::LOAD_PATCH_LOC,
            pack_kind::LOAD_PATCH_META,
            pack_kind::LOAD_NUM_SIGS,
        ),
        (true, true) => (
            pack_kind::LOAD_HDR_DBG,
            pack_kind::LOAD_IMG_DBG,
            pack_kind::LOAD_SIG_DBG,
            pack_kind::LOAD_PATCH_LOC,
            pack_kind::LOAD_PATCH_META,
            pack_kind::LOAD_NUM_SIGS,
        ),
        (false, false) => (
            pack_kind::UNLOAD_HDR_PROD,
            pack_kind::UNLOAD_IMG_PROD,
            pack_kind::UNLOAD_SIG_PROD,
            pack_kind::UNLOAD_PATCH_LOC,
            pack_kind::UNLOAD_PATCH_META,
            pack_kind::UNLOAD_NUM_SIGS,
        ),
        (false, true) => (
            pack_kind::UNLOAD_HDR_DBG,
            pack_kind::UNLOAD_IMG_DBG,
            pack_kind::UNLOAD_SIG_DBG,
            pack_kind::UNLOAD_PATCH_LOC,
            pack_kind::UNLOAD_PATCH_META,
            pack_kind::UNLOAD_NUM_SIGS,
        ),
    };
    let hdr_b = pack.section(k_hdr).ok_or(-22)?;
    let img_b = pack.section(k_img).ok_or(-22)?;
    let sig_b = pack.section(k_sig).ok_or(-22)?;
    let loc_b = pack.section(k_loc).ok_or(-22)?;
    let meta_b = pack.section(k_meta).ok_or(-22)?;
    let num_b = pack.section(k_num).ok_or(-22)?;
    if loc_b.len() < 4 || num_b.len() < 4 {
        return Err(-22);
    }
    let hdr = BooterHeader::parse(hdr_b).map_err(status_errno)?;
    let meta = BooterPatchMeta::parse(meta_b).map_err(status_errno)?;
    let patch_loc = rd_u32_le(loc_b, 0);
    let num_sigs = rd_u32_le(num_b, 0);

    let imem_off = usize::try_from(hdr.app_code_offset).map_err(|_| -22)?;
    let imem_sz = usize::try_from(hdr.app_code_size).map_err(|_| -22)?;
    let dmem_off = usize::try_from(hdr.os_data_offset).map_err(|_| -22)?;
    let dmem_sz = usize::try_from(hdr.os_data_size).map_err(|_| -22)?;
    let imem_end = imem_off.checked_add(imem_sz).ok_or(-22)?;
    let dmem_end = dmem_off.checked_add(dmem_sz).ok_or(-22)?;
    if imem_end > img_b.len() || dmem_end > img_b.len() {
        return Err(-22);
    }
    let imem_dma_sz = imem_sz.checked_add(0xff).ok_or(-22)? & !0xff;
    let dmem_dma_sz = dmem_sz.checked_add(0xff).ok_or(-22)? & !0xff;
    let imem_dma_end = imem_off.checked_add(imem_dma_sz).ok_or(-22)?;
    let dmem_dma_end = dmem_off.checked_add(dmem_dma_sz).ok_or(-22)?;
    let staged_len = img_b.len().max(imem_dma_end).max(dmem_dma_end);

    let mut tmp = HeapBuf::allocate(staged_len)?;
    zero_bytes_novec(tmp.as_mut_slice());
    copy_bytes_novec(&mut tmp.as_mut_slice()[..img_b.len()], img_b);
    patch_booter_signature(
        &mut tmp.as_mut_slice()[..img_b.len()],
        sig_b,
        num_sigs,
        patch_loc,
        fuse_ver,
    )
    .map_err(status_errno)?;

    let buf = DmaBuffer::allocate(dma, staged_len as u64)?;
    if let Err(e) = buf.write_all(dma, tmp.as_mut_slice()) {
        buf.release(dma);
        return Err(e);
    }
    let img_dma = buf.mapping.address;
    let (mb0_in, mb1_in) = if is_load {
        (wpr_meta_dma as u32, (wpr_meta_dma >> 32) as u32)
    } else {
        (0xff, 0xff)
    };
    *out_buf = Some(buf);
    *out_params = Some(HsFalconExecParams::from_booter(
        img_dma, &hdr, &meta, patch_loc, mb0_in, mb1_in,
    ));
    Ok(())
}

/// Fail-closed DMA release helper for `execute_hs_falcon_ga102` outcomes (`#664`):
/// - `Ok(_)` / `Err(Quiesced(_))` / `Err(InvalidInput(_))` -> safe to release `fwsec_dma`.
/// - `Err(Unquiesced { .. })` -> MUST keep `fwsec_dma` pinned (do NOT unmap/free) so a
///   still-active Falcon DMA engine can never access freed/reused host memory.
#[inline(never)]
fn handle_fwsec_dma_after_exec(
    dma: &mut LinuxDma,
    fwsec_dma: DmaBuffer,
    res: &Result<nv_rs_core::gpu::gsp_hs_falcon::HsFalconOutcome, HsFalconExecError>,
) {
    match res {
        Ok(_)
        | Err(HsFalconExecError::Quiesced(_))
        | Err(HsFalconExecError::InvalidInput(_)) => {
            fwsec_dma.release(dma);
        }
        Err(HsFalconExecError::Unquiesced { .. }) => {
            // Fail closed: keep the DMA mapping pinned (`DmaBuffer` has no `Drop`).
            let _ = fwsec_dma;
        }
    }
}

#[inline(never)]
pub(super) fn ensure_wpr2_frts_ga102(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut RevocationCheckedRegisters<'_>,
    frts_offset: u64,
    frts_size: u64,
) -> Result<(), BootExecError> {
    if regs.revoked || super::pci_is_suspend_dma_revoked(pci) {
        regs.revoked = true;
        return Err(BootExecError {
            errno: -5,
            unquiesced: true,
        });
    }
    let wpr2_hi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .map_err(status_errno)?;
    if (wpr2_hi >> 4) != 0 {
        unsafe { gsp_log(pci, 50, wpr2_hi, 0) };
        verify_frts_wpr2(regs, frts_offset, true).map_err(status_errno)?;
        return Ok(());
    }
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        unsafe { gsp_log(pci, 51, rc as u32, vbios_len as u32) };
        return Err(BootExecError::quiesced(if rc != 0 { rc } else { -5 }));
    }
    let vbios = &vbios_buf.as_mut_slice()[..vbios_len];
    unsafe { gsp_log(pci, 51, vbios_len as u32, rd_u32_le(vbios, 0)) };
    let desc = match parse_fwsec_from_vbios(vbios) {
        Ok(d) => {
            unsafe { gsp_log(pci, 53, d.image_offset as u32, d.image_size as u32) };
            d
        }
        Err(st) => {
            unsafe { gsp_log(pci, 53, 0x8000_0000 | st.0, vbios_len as u32) };
            return Err(BootExecError::quiesced(status_errno(st)));
        }
    };
    let fuse_ver =
        read_gsp_ucode_fuse_version_ga100(regs, u32::from(desc.ucode_id)).map_err(status_errno)?;

    let mut fwsec_tmp = HeapBuf::allocate(desc.image_size)?;
    copy_bytes_novec(
        fwsec_tmp.as_mut_slice(),
        &vbios[desc.image_offset..desc.image_offset + desc.image_size],
    );
    if let Err(st) = patch_fwsec_frts_image(
        fwsec_tmp.as_mut_slice(),
        vbios,
        &desc,
        fuse_ver,
        frts_offset,
        frts_size,
    ) {
        unsafe {
            gsp_log(
                pci,
                54,
                0x8000_0000 | st.0,
                (fuse_ver << 16) | u32::from(desc.sig_versions),
            )
        };
        return Err(BootExecError::quiesced(status_errno(st)));
    }
    unsafe { gsp_log(pci, 54, fuse_ver, u32::from(desc.sig_versions)) };

    let fwsec_dma = DmaBuffer::allocate(dma, desc.image_size as u64)?;
    log_dma_addr(pci, 118, fwsec_dma.mapping.address);
    if let Err(e) = fwsec_dma.write_all(dma, fwsec_tmp.as_mut_slice()) {
        fwsec_dma.release(dma);
        return Err(BootExecError::quiesced(e));
    }
    let exec = HsFalconExecParams {
        image_dma: fwsec_dma.mapping.address,
        imem_off: 0,
        imem_size: desc.imem_load_size,
        imem_pa: desc.imem_phys_base,
        imem_va: desc.imem_virt_base,
        dmem_off: desc.imem_load_size,
        dmem_size: desc.dmem_load_size,
        dmem_pa: desc.dmem_phys_base,
        dmem_va: u32::MAX,
        pkc_data_offset: desc.pkc_data_offset,
        engine_id_mask: u32::from(desc.engine_id_mask),
        ucode_id: desc.ucode_id,
        mailbox0_in: 0,
        mailbox1_in: 0,
        max_poll_iters: 200_000,
    };
    let out = execute_hs_falcon_ga102(regs, FalconRegs::GA102_GSP, &exec, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    handle_fwsec_dma_after_exec(dma, fwsec_dma, &out);
    let out = out.map_err(BootExecError::from_hs)?;
    let scratch_e = regs.read32(0x0000_1438).unwrap_or(0);
    unsafe { gsp_log(pci, 52, out.mailbox0, scratch_e) };
    if (scratch_e >> 16) != 0 {
        return Err(BootExecError::quiesced(-5));
    }
    verify_frts_wpr2(regs, frts_offset, true).map_err(status_errno)?;
    let wlo = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0);
    let whi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0);
    unsafe { gsp_log(pci, 55, wlo, whi) };
    Ok(())
}

#[inline(never)]
pub(super) fn run_fwsec_sb_ga102<B: RevocationCheckedBus>(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut RevocationCheckedRegisters<'_, B>,
) -> Result<(), BootExecError> {
    if regs.revoked || super::pci_is_suspend_dma_revoked(pci) {
        regs.revoked = true;
        return Err(BootExecError {
            errno: -5,
            unquiesced: true,
        });
    }
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        return Err(BootExecError::quiesced(if rc != 0 { rc } else { -5 }));
    }
    let vbios = &vbios_buf.as_mut_slice()[..vbios_len];
    let desc = parse_fwsec_from_vbios(vbios).map_err(status_errno)?;
    let fuse_ver =
        read_gsp_ucode_fuse_version_ga100(regs, u32::from(desc.ucode_id)).map_err(status_errno)?;

    let mut fwsec_tmp = HeapBuf::allocate(desc.image_size)?;
    copy_bytes_novec(
        fwsec_tmp.as_mut_slice(),
        &vbios[desc.image_offset..desc.image_offset + desc.image_size],
    );
    patch_fwsec_sb_image(fwsec_tmp.as_mut_slice(), vbios, &desc, fuse_ver).map_err(status_errno)?;

    let fwsec_dma = DmaBuffer::allocate(dma, desc.image_size as u64)?;
    log_dma_addr(pci, 118, fwsec_dma.mapping.address);
    if let Err(e) = fwsec_dma.write_all(dma, fwsec_tmp.as_mut_slice()) {
        fwsec_dma.release(dma);
        return Err(BootExecError::quiesced(e));
    }
    let exec = HsFalconExecParams {
        image_dma: fwsec_dma.mapping.address,
        imem_off: 0,
        imem_size: desc.imem_load_size,
        imem_pa: desc.imem_phys_base,
        imem_va: desc.imem_virt_base,
        dmem_off: desc.imem_load_size,
        dmem_size: desc.dmem_load_size,
        dmem_pa: desc.dmem_phys_base,
        dmem_va: u32::MAX,
        pkc_data_offset: desc.pkc_data_offset,
        engine_id_mask: u32::from(desc.engine_id_mask),
        ucode_id: desc.ucode_id,
        mailbox0_in: flcn_off::FLCN_ERR_BINARY_NOT_STARTED,
        mailbox1_in: 0,
        max_poll_iters: 200_000,
    };
    let pre_s234 = regs.read32(0x0011_8234).unwrap_or(0);
    let pre_s1454 = regs.read32(0x0000_1454).unwrap_or(0);
    unsafe { gsp_log(pci, 48, pre_s234, pre_s1454) };
    let _ = reset_falcon_ga102(regs, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    if regs.revoked {
        fwsec_dma.release(dma);
        return Err(BootExecError {
            errno: -5,
            unquiesced: true,
        });
    }
    let pre_gsp_dbg = regs.read32(0x0011_0094).unwrap_or(0);
    let pre_gsp_exci = regs.read32(0x0011_00d0).unwrap_or(0);
    let pre_gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    let pre_gsp_b190 = regs.read32(0x0011_1190).unwrap_or(0);
    unsafe {
        gsp_log(pci, 73, pre_gsp_exci, pre_gsp_dbg);
        gsp_log(pci, 74, pre_gsp_sctl, pre_gsp_b190);
    }
    let out = execute_hs_falcon_ga102(regs, FalconRegs::GA102_GSP, &exec, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    handle_fwsec_dma_after_exec(dma, fwsec_dma, &out);
    let out = out.map_err(|e| {
        let mut be = BootExecError::from_hs(e);
        if regs.revoked {
            be.unquiesced = true;
        }
        be
    })?;
    let s128 = regs.read32(0x0011_8128).unwrap_or(0);
    let s234 = regs.read32(0x0011_8234).unwrap_or(0);
    let s1454 = regs.read32(0x0000_1454).unwrap_or(0);
    let gsp_cpuctl = regs.read32(0x0011_0100).unwrap_or(0);
    let gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    unsafe {
        gsp_log(
            pci,
            56,
            out.mailbox0,
            (s1454 << 16) | (s234 & 0xff) | ((s128 & 1) << 8),
        );
        if (s234 & 0xff) != 0xff {
            gsp_log(pci, 49, gsp_cpuctl, gsp_sctl);
            let exci = regs.read32(0x0011_00d0).unwrap_or(0);
            let dbginfo = regs.read32(0x0011_0094).unwrap_or(0);
            let bvec = regs.read32(0x0011_0104).unwrap_or(0);
            let brom_180 = regs.read32(0x0011_1180).unwrap_or(0);
            let brom_190 = regs.read32(0x0011_1190).unwrap_or(0);
            let brom_194 = regs.read32(0x0011_1194).unwrap_or(0);
            let s1450 = regs.read32(0x0000_1450).unwrap_or(0);
            gsp_log(pci, 75, exci, dbginfo);
            gsp_log(pci, 76, bvec, brom_180);
            gsp_log(pci, 77, brom_190, brom_194);
            gsp_log(
                pci,
                78,
                s1450,
                u32::from(desc.engine_id_mask) | (u32::from(desc.ucode_id) << 16),
            );
        }
    }
    Ok(())
}

/// Builds an `#663`-compliant `R620SystemInfo` with explicit host architecture, PCI config
/// mirror window, I/O BAR, FLR/64-bit BAR0 flags, console memory size, hypervisor type, and
/// GRID build flag.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_r620_system_info(
    p: &NvRsGspPciInfo,
    extra: &Ga10xExtraPciInfo,
    fw_family: GspFirmwareChipFamily,
    fw_release: GspFwRelease,
    notify_op_addr: u64,
    enable_dyn_bar1_p2p: bool,
    unpriv_profiling: bool,
    disable_ecc: bool,
    is_grid_build: bool,
) -> R620SystemInfo {
    let (drv_ver, drv_cl) = match fw_release {
        GspFwRelease::V620_85_02 => ("620.85.02", 39540525u32),
        GspFwRelease::V620_73_04 => ("620.73.04", 39357056u32),
        _ => ("620.70.06", 39357056u32),
    };
    let (pci_config_mirror_base, pci_config_mirror_size) = pci_config_mirror_for_family(fw_family);
    let cur_host_arch = if cfg!(target_arch = "aarch64") {
        host_arch::AARCH64
    } else {
        host_arch::X86_64
    };
    R620SystemInfo {
        gpu_phys_addr: p.bar0_phys,
        gpu_phys_fb_addr: p.bar1_phys,
        gpu_phys_inst_addr: p.bar2_phys,
        gpu_phys_io_addr: extra.gpu_phys_io_addr,
        domain: p.domain,
        bus: p.bus,
        device: p.device,
        function: p.function,
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        subvendor_id: p.subvendor_id,
        subdevice_id: p.subdevice_id,
        revision_id: p.revision_id,
        host_arch: cur_host_arch,
        pci_config_mirror_base,
        pci_config_mirror_size,
        flr_supported: extra.flr_supported,
        bar0_64b_supported: extra.bar0_64b_supported,
        is_primary: p.is_primary != 0,
        console_mem_size: 0,
        max_user_va: p.max_user_va,
        host_page_size: p.host_page_size,
        notify_op_shared_surface_phys_addr: notify_op_addr,
        enable_resizable_bar: true,
        enable_dyn_bar1_p2p,
        unpriv_profiling,
        disable_ecc,
        hypervisor_type: extra.hypervisor_type,
        is_grid_build,
        sriov_total_vfs: 0,
        sriov_first_vf_offset: 0,
        sriov_vf_flags: 0,
        vf_first_bar0: 0,
        vf_first_bar1: 0,
        vf_first_bar2: 0,
        driver_version: drv_ver,
        driver_changelist: drv_cl,
    }
}

/// Copies a validated `R620GspStaticConfig` into `dst` field-by-field without generating
/// a stack temporary or `memcpy` relocation.
#[inline(never)]
fn copy_static_config_620(dst: &mut R620GspStaticConfig, src: &R620GspStaticConfig) {
    copy_bytes_novec(&mut dst.gpu_uuid, &src.gpu_uuid);
    copy_bytes_novec(&mut dst.gpu_name, &src.gpu_name);
    copy_bytes_novec(&mut dst.gpu_short_name, &src.gpu_short_name);
    dst.chip_sub_rev = src.chip_sub_rev;
    dst.fb_length = src.fb_length;
    dst.non_wpr_heap_offset = src.non_wpr_heap_offset;
    dst.frts_offset = src.frts_offset;
    dst.bar1_pde_base = src.bar1_pde_base;
    dst.bar2_pde_base = src.bar2_pde_base;
    dst.sriov_max_gfid = src.sriov_max_gfid;
    dst.sriov_bar0_size = src.sriov_bar0_size;
    dst.sriov_bar1_size = src.sriov_bar1_size;
    dst.sriov_bar2_size = src.sriov_bar2_size;
    dst.vmmu_segment_size = src.vmmu_segment_size;
    dst.internal_client = src.internal_client;
    dst.internal_device = src.internal_device;
    dst.internal_subdevice = src.internal_subdevice;
    dst.fb_region_count = src.fb_region_count;
    let mut i = 0usize;
    while i < dst.fb_regions.len() {
        dst.fb_regions[i].base = core::hint::black_box(src.fb_regions[i].base);
        dst.fb_regions[i].limit = src.fb_regions[i].limit;
        dst.fb_regions[i].reserved = src.fb_regions[i].reserved;
        dst.fb_regions[i].performance = src.fb_regions[i].performance;
        dst.fb_regions[i].flags = src.fb_regions[i].flags;
        dst.fb_regions[i].tag = src.fb_regions[i].tag;
        dst.fb_region_present[i] = core::hint::black_box(src.fb_region_present[i]);
        i += 1;
    }
    dst.present_fields = src.present_fields;
}

/// Decodes an R620 `GMCAPI_CMD_GSP_INIT` NVKV static-config payload into `staging`,
/// validates completeness via `#663`'s `validate_for_install()` before mutating live session
/// state, and projects explicitly present (`has_fields`) identity fields into `dst_common`.
#[inline(never)]
pub(super) fn install_validated_r620_static_config(
    payload: &[u8],
    staging: &mut R620GspStaticConfig,
    dst_620: &mut R620GspStaticConfig,
    dst_common: &mut GspStaticInfo,
) -> Result<(), NvStatus> {
    R620GspStaticConfig::decode_into(payload, staging)?;
    staging.validate_for_install()?;
    copy_static_config_620(dst_620, staging);
    zero_bytes_novec(&mut dst_common.gpu_uuid);
    zero_bytes_novec(&mut dst_common.gpu_name);
    zero_bytes_novec(&mut dst_common.gpu_short_name);
    dst_common.chip_sub_rev = 0;
    if dst_620.has_fields(sc_present::GPU_UUID) {
        copy_bytes_novec(&mut dst_common.gpu_uuid, &dst_620.gpu_uuid);
    }
    if dst_620.has_fields(sc_present::GPU_NAME) {
        copy_bytes_novec(&mut dst_common.gpu_name, &dst_620.gpu_name);
    }
    if dst_620.has_fields(sc_present::GPU_SHORT_NAME) {
        copy_bytes_novec(&mut dst_common.gpu_short_name, &dst_620.gpu_short_name);
    }
    if dst_620.has_fields(sc_present::CHIP_SUB_REV) {
        dst_common.chip_sub_rev = dst_620.chip_sub_rev;
    }
    dst_common.internal_client = dst_620.internal_client;
    dst_common.internal_subdevice = dst_620.internal_subdevice;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootPollStep<T> {
    Ready(T),
    Pending,
    ContinueNow,
}

/// Polls `step` up to `max_iters` times, aborting immediately with
/// `BootExecError::unquiesced(-5)` (`-EIO`) if `is_revoked()` becomes true instead
/// of spinning for the full boot poll timeout while holding `GspSessionsGuard`.
#[inline]
pub(super) fn poll_until_ready_or_revoked<T>(
    max_iters: u32,
    mut is_revoked: impl FnMut() -> bool,
    mut step: impl FnMut() -> Result<BootPollStep<T>, BootExecError>,
    mut delay: impl FnMut(),
) -> Result<Option<T>, BootExecError> {
    for _ in 0..max_iters {
        if is_revoked() {
            return Err(BootExecError::unquiesced(-5));
        }
        match step()? {
            BootPollStep::Ready(val) => return Ok(Some(val)),
            BootPollStep::Pending => delay(),
            BootPollStep::ContinueNow => {}
        }
    }
    Ok(None)
}

/// R620 init handshake: links `statq` v2.0, sends `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`),
/// and services async `EXEC_GENERIC_BOOTLOADER` (`0x0001_0002`), `EXEC_HS_BINARY` (`0x0001_0003`),
/// and `GSP_RUN_CPU_SEQUENCER` (`0x1002`) until the `GMCAPI_CMD_GSP_INIT` response arrives.
#[inline(never)]
pub(super) fn run_gsp_init_620_live(
    pci: *mut c_void,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    host: &mut BootBar0Host<'_, '_>,
) -> Result<u32, BootExecError> {
    let q_handle = session.shared.handle;
    let linked = poll_until_ready_or_revoked(
        GSP_BOOT_POLL_ITERS,
        || super::pci_is_suspend_dma_revoked(pci),
        || {
            unsafe { gsp_queue_sync_read(q_handle) };
            match session
                .queue
                .try_link_statq_620(session.shared.as_mut_slice(), host)
            {
                Ok(true) => Ok(BootPollStep::Ready(())),
                Ok(false) => Ok(BootPollStep::Pending),
                Err(e) => Err(BootExecError {
                    errno: status_errno(e),
                    unquiesced: host.unquiesced
                        || host.regs.revoked
                        || super::pci_is_suspend_dma_revoked(pci),
                }),
            }
        },
        || unsafe { nv_rs_os_busy_us(10) },
    )?
    .is_some();
    if !linked {
        unsafe { gsp_log(pci, 70, 0xffff_fffe, 0) };
        return Err(BootExecError::quiesced(-110));
    }
    unsafe { gsp_log(pci, 71, session.queue.statq_count, 620) };

    let notify_op_addr = session.notify_op_dma.as_ref().ok_or(-12)?.mapping.address;
    let is_grid_build = crate::hypervisor::BuildProduct::current()
        .is_ok_and(|product| product.is_vgx_hyper());
    let si = build_r620_system_info(
        &state.pci_info,
        &state.extra_pci,
        session.fw_family,
        session.fw_release,
        notify_op_addr,
        unsafe { nv_rs_dyn_bar1_p2p() },
        unsafe { nv_rs_unpriv_profiling() },
        unsafe { nv_rs_disable_ecc() },
        is_grid_build,
    );
    let si_len = si.encode_nvkv(&mut state.tx_payload).map_err(status_errno)?;
    let init_seq = session
        .queue
        .send_gmcapi_620(
            session.shared.as_mut_slice(),
            &mut state.scratch,
            &mut state.nvdm_buf,
            host,
            gmcapi_cmd::GSP_INIT,
            &state.tx_payload[..si_len],
            R620_MAX_STATIC_INFO_BYTES,
            || unsafe { gsp_queue_sync_write(q_handle) },
        )
        .map_err(|e| BootExecError {
            errno: status_errno(e),
            unquiesced: host.unquiesced
                || host.regs.revoked
                || super::pci_is_suspend_dma_revoked(pci),
        })?;

    let mut seq_cmds = 0u32;
    if let Some(done_seq_cmds) = poll_until_ready_or_revoked(
        GSP_BOOT_POLL_ITERS,
        || super::pci_is_suspend_dma_revoked(pci),
        || {
            let recv = session
                .queue
                .recv_one_620(
                    session.shared.as_mut_slice(),
                    &mut state.scratch,
                    host,
                    || unsafe { gsp_queue_sync_read(q_handle) },
                    |off| unsafe { gsp_queue_sync_page(q_handle, off) },
                )
                .map_err(|e| BootExecError {
                    errno: status_errno(e),
                    unquiesced: host.unquiesced
                        || host.regs.revoked
                        || super::pci_is_suspend_dma_revoked(pci),
                })?;
            match recv {
                Some((NVDM_TYPE_GMCAPI, nvdm_len)) => {
                    let gmc_slice = &state.scratch
                        [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                    let hdr = GmcApiHeader::decode(gmc_slice).map_err(status_errno)?;
                    let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                    let cid = hdr.command_id();
                    if hdr.is_response() && cid == gmcapi_cmd::GSP_INIT && hdr.sequence == init_seq
                    {
                        if hdr.param != 0 {
                            unsafe { gsp_log(pci, 73, hdr.param, seq_cmds) };
                            return Err(BootExecError::quiesced(status_errno(NvStatus(hdr.param))));
                        }
                        let pay_len = hdr.size as usize;
                        if pay_len > body.len() {
                            return Err(BootExecError::quiesced(status_errno(NvStatus(0x2f))));
                        }
                        install_validated_r620_static_config(
                            &body[..pay_len],
                            &mut state.staging_static_info_620,
                            &mut session.static_info_620,
                            &mut session.static_info,
                        )
                        .map_err(status_errno)?;
                        session.has_static_info = true;
                        let uuid_w0 = rd_u32_le(&session.static_info.gpu_uuid, 0);
                        unsafe {
                            gsp_log(pci, 80, 0, uuid_w0);
                            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
                            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
                        }
                        return Ok(BootPollStep::Ready(seq_cmds));
                    } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_GENERIC_BOOTLOADER {
                        let bl_params = GspLoadExecGenericBootloaderParams::parse(body)
                            .map_err(status_errno)?;
                        let bl_desc = state.bl_desc.ok_or(-22)?;
                        let bl_img = &state.bl_img[..state.bl_img_len];
                        handle_exec_generic_bootloader_ga102(
                            host.regs,
                            &bl_params,
                            &bl_desc,
                            bl_img,
                            host.libos_args_dma,
                            host.boot_app_version,
                            |us| unsafe { nv_rs_os_busy_us(us) },
                        )
                        .map_err(BootExecError::from_hs)?;
                        seq_cmds = seq_cmds.saturating_add(1);
                    } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_HS_BINARY {
                        let hs_params =
                            GspLoadExecHsBinaryParams::parse(body).map_err(status_errno)?;
                        handle_exec_hs_binary_ga102(
                            host.regs,
                            &hs_params,
                            host.libos_args_dma,
                            host.boot_app_version,
                            |us| unsafe { nv_rs_os_busy_us(us) },
                        )
                        .map_err(BootExecError::from_hs)?;
                        seq_cmds = seq_cmds.saturating_add(1);
                    } else {
                        unsafe { gsp_log(pci, 72, hdr.command, hdr.size) };
                    }
                    Ok(BootPollStep::ContinueNow)
                }
                Some((NVDM_TYPE_RM_RPC, nvdm_len)) => {
                    let rpc = RpcHeader::decode(
                        &state.scratch
                            [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                    )
                    .map_err(|_| NvStatus(0x2f))
                    .map_err(status_errno)?;
                    if rpc.length as usize > nvdm_len {
                        return Err(BootExecError::quiesced(status_errno(NvStatus(0x2f))));
                    }
                    let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = match execute_rpc_sequencer(
                            host,
                            &state.scratch
                                [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                        ) {
                            Ok(ran) => ran,
                            Err(st) => {
                                return Err(BootExecError {
                                    errno: status_errno(st),
                                    unquiesced: host.unquiesced,
                                });
                            }
                        };
                        seq_cmds = seq_cmds.saturating_add(ran);
                    }
                    Ok(BootPollStep::ContinueNow)
                }
                Some(_) => Ok(BootPollStep::ContinueNow),
                None => Ok(BootPollStep::Pending),
            }
        },
        || unsafe { nv_rs_os_busy_us(10) },
    )? {
        return Ok(done_seq_cmds);
    }
    let rx_head = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_HEAD_0)
        .unwrap_or(u32::MAX);
    let cmd_tail = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_CMDQ_TAIL_0)
        .unwrap_or(u32::MAX);
    unsafe { gsp_log(pci, 70, rx_head, cmd_tail) };
    Err(BootExecError::quiesced(-110))
}

#[inline(never)]
pub(super) fn wait_gsp_init_done_live(
    pci: *mut c_void,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut BootBar0Host<'_, '_>,
    scratch: &mut [u8],
) -> Result<u32, BootExecError> {
    let q_handle = shared.handle;
    let linked = poll_until_ready_or_revoked(
        GSP_BOOT_POLL_ITERS,
        || super::pci_is_suspend_dma_revoked(pci),
        || {
            unsafe { gsp_queue_sync_read(q_handle) };
            match queue.try_link_statq(shared.as_mut_slice()) {
                Ok(true) => Ok(BootPollStep::Ready(())),
                Ok(false) => Ok(BootPollStep::Pending),
                Err(e) => Err(BootExecError::quiesced(status_errno(e))),
            }
        },
        || unsafe { nv_rs_os_busy_us(10) },
    )?
    .is_some();
    if !linked {
        return Err(BootExecError::quiesced(-110));
    }
    unsafe { gsp_log(pci, 71, queue.statq_count, 580) };

    let mut seq_cmds = 0u32;
    if let Some(done_seq_cmds) = poll_until_ready_or_revoked(
        GSP_BOOT_POLL_ITERS,
        || super::pci_is_suspend_dma_revoked(pci),
        || {
            let recv = queue
                .recv_one_580(
                    shared.as_mut_slice(),
                    scratch,
                    || unsafe { gsp_queue_sync_read(q_handle) },
                    |off| unsafe { gsp_queue_sync_page(q_handle, off) },
                )
                .map_err(status_errno)?;
            match recv {
                Some((_seq, rpc, plen)) => {
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = match execute_rpc_sequencer(
                            host,
                            &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                        ) {
                            Ok(ran) => ran,
                            Err(st) => {
                                return Err(BootExecError {
                                    errno: status_errno(st),
                                    unquiesced: host.unquiesced,
                                });
                            }
                        };
                        seq_cmds = seq_cmds.saturating_add(ran);
                    } else if rpc.function == event::GSP_INIT_DONE {
                        unsafe { gsp_log(pci, 73, rpc.rpc_result, seq_cmds) };
                        if rpc.rpc_result != 0 {
                            return Err(BootExecError::quiesced(status_errno(NvStatus(
                                rpc.rpc_result,
                            ))));
                        }
                        return Ok(BootPollStep::Ready(seq_cmds));
                    }
                    Ok(BootPollStep::ContinueNow)
                }
                None => Ok(BootPollStep::Pending),
            }
        },
        || unsafe { nv_rs_os_busy_us(10) },
    )? {
        return Ok(done_seq_cmds);
    }
    Err(BootExecError::quiesced(-110))
}

#[inline(never)]
pub(super) fn allocate_session_dma_buffers(
    session: &mut LiveGspSession,
    dma: &mut LinuxDma,
) -> Result<(), i32> {
    session.wpr_dma = Some(DmaBuffer::allocate(dma, GSP_WPR_META_DMA_BYTES)?);
    session.rmargs_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.libos_args_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.loginit_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logintr_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logrm_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logmnoc_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.logdbg_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    let logroot_bytes = if session.abi == GspAbiVersion::R620 {
        LIBOS3_SMALL_LOG_BYTES
    } else {
        LIBOS_LOG_BUFFER_BYTES
    };
    session.logroot_dma = Some(DmaBuffer::allocate(dma, logroot_bytes as u64)?);
    session.logrmon_dma = Some(DmaBuffer::allocate(dma, LIBOS3_SMALL_LOG_BYTES as u64)?);
    session.logkrnl_dma = Some(DmaBuffer::allocate(dma, LIBOS_LOG_BUFFER_BYTES as u64)?);
    session.oom_report_dma = Some(DmaBuffer::allocate(dma, GSP_OOM_REPORT_BYTES as u64)?);
    session.rm_state_monitor_dma = Some(DmaBuffer::allocate(dma, RM_STATE_MONITOR_BYTES as u64)?);
    session.notify_op_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.crash_report_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    session.sysmem_flush_dma = Some(DmaBuffer::allocate(dma, MSG_PAGE_BYTES as u64)?);
    Ok(())
}

#[inline(never)]
fn log_session_dma_layout(
    pci: *mut c_void,
    session: &LiveGspSession,
    radix3_lvl0_dma: u64,
    ucodes_lvl0_dma: u64,
    boot_dma_addr: u64,
    sig_dma_addr: u64,
) {
    if let Some(ref b) = session.wpr_dma {
        log_dma_addr(pci, 100, b.mapping.address);
    }
    if let Some(ref b) = session.rmargs_dma {
        log_dma_addr(pci, 101, b.mapping.address);
    }
    if let Some(ref b) = session.libos_args_dma {
        log_dma_addr(pci, 102, b.mapping.address);
    }
    log_dma_addr(pci, 103, session.shared.pt_dma);
    if let Some(ref b) = session.loginit_dma {
        log_dma_addr(pci, 104, b.mapping.address);
    }
    if let Some(ref b) = session.logintr_dma {
        log_dma_addr(pci, 105, b.mapping.address);
    }
    if let Some(ref b) = session.logrm_dma {
        log_dma_addr(pci, 106, b.mapping.address);
    }
    if let Some(ref b) = session.logmnoc_dma {
        log_dma_addr(pci, 107, b.mapping.address);
    }
    if let Some(ref b) = session.logdbg_dma {
        log_dma_addr(pci, 108, b.mapping.address);
    }
    if let Some(ref b) = session.logroot_dma {
        log_dma_addr(pci, 109, b.mapping.address);
    }
    if let Some(ref b) = session.logrmon_dma {
        log_dma_addr(pci, 110, b.mapping.address);
    }
    if let Some(ref b) = session.logkrnl_dma {
        log_dma_addr(pci, 111, b.mapping.address);
    }
    if let Some(ref b) = session.oom_report_dma {
        log_dma_addr(pci, 112, b.mapping.address);
    }
    if let Some(ref b) = session.rm_state_monitor_dma {
        log_dma_addr(pci, 113, b.mapping.address);
    }
    if let Some(ref b) = session.notify_op_dma {
        log_dma_addr(pci, 114, b.mapping.address);
    }
    if let Some(ref b) = session.crash_report_dma {
        log_dma_addr(pci, 115, b.mapping.address);
    }
    log_dma_addr(pci, 116, radix3_lvl0_dma);
    if ucodes_lvl0_dma != 0 {
        log_dma_addr(pci, 117, ucodes_lvl0_dma);
    }
    log_dma_addr(pci, 119, boot_dma_addr);
    log_dma_addr(pci, 120, sig_dma_addr);
}

#[inline(never)]
fn maybe_unlock_ada_tensor(guard: &mut RevocationCheckedRegisters<'_>, gpu_id: u32) {
    use nv_rs_core::gpu::ada_tensor_unlock::{
        probe_tensor_speed_select, try_unlock_tensor_fp32_acc, AdaUnlockStatus, TensorFp32Rate,
    };
    let probe = probe_tensor_speed_select(guard);
    let mut final_rate = probe.rate;
    if unsafe { nv_rs_unlock_ada_tensor() } {
        match try_unlock_tensor_fp32_acc(guard) {
            AdaUnlockStatus::Unlocked {
                ss0_after,
                ss1_after,
                ..
            } => {
                final_rate = TensorFp32Rate::Full;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 1, probe.plm, ss0_after, ss1_after);
                }
            }
            AdaUnlockStatus::AlreadyUnlocked => {
                final_rate = TensorFp32Rate::Full;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 2, probe.plm, probe.ss0, probe.ss1);
                }
            }
            AdaUnlockStatus::PlmLocked { plm } => unsafe {
                nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, probe.ss0, probe.ss1);
            },
            AdaUnlockStatus::UnsupportedArch { arch } => unsafe {
                nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0);
            },
            AdaUnlockStatus::BusError => {
                final_rate = TensorFp32Rate::Unknown;
                unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0);
                }
            }
        }
    }
    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        nv_rs_rmapi_set_tensor_fp32_rate(gpu_id, final_rate as u8);
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = final_rate;
}

/// Decodes and validates usable framebuffer size from a checked `REG_PFB_CSTATUS` read.
/// Propagates MMIO read errors and rejects decoded sizes below 64 MiB (`-EINVAL`) rather
/// than fabricating a default size that could place `frts_offset` past physical VRAM.
#[inline]
pub(super) fn validated_fb_size_from_cstatus(cstatus_read: Result<u32, i32>) -> Result<u64, i32> {
    let local_mem_range = cstatus_read?;
    let decoded_fb = decode_usable_fb_size_gp102(local_mem_range);
    if decoded_fb < (64u64 << 20) {
        return Err(-22);
    }
    Ok(decoded_fb)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stage_wpr_and_init_rpcs(
    pci: *mut c_void,
    guard: &mut RevocationCheckedRegisters<'_>,
    dma: &mut LinuxDma,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    radix3_lvl0_dma: u64,
    fwimage_len: u64,
    ucodes_lvl0_dma: u64,
    ucodes_len: u64,
    boot_dma_addr: u64,
    boot_img_len: u64,
    boot_desc: &RiscvBootDesc,
    sig_dma_addr: u64,
    sig_len: u64,
) -> Result<(), i32> {
    let fb_size = validated_fb_size_from_cstatus(guard.read(REG_PFB_CSTATUS))?;
    // Program a live 4 KiB sysmem flush page (`kmemsysProgramSysmemFlushBuffer_GA100`)
    // before any Falcon/GSP boot so stale IOVAs left in `0x100c10`/`0x100c40` from a
    // prior driver load cannot trigger periodic AMD-Vi/DMAR read faults on FB flushes.
    // Latch `sysmem_flush_programmed` before writing so any partial write error forces
    // teardown to clear the register pair (or retain `sysmem_flush_dma`) before freeing.
    if let Some(ref flush) = session.sysmem_flush_dma {
        let shifted = flush.mapping.address >> 8;
        let lo = shifted as u32;
        let hi = ((shifted >> 32) as u32) & 0x7f;
        session.sysmem_flush_programmed = true;
        guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, hi)?;
        guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, lo)?;
    }
    let fb_mb = (fb_size >> 20) as u32;
    let vga_reg = guard.read(REG_PDISP_VGA_WORKSPACE_BASE).unwrap_or(0);
    let vga_workspace_offset = if (vga_reg & (1 << 3)) != 0 {
        Some(u64::from(vga_reg & !0xff) << 8)
    } else {
        None
    };

    let gsp_fw_heap_size = match session.abi {
        GspAbiVersion::R620 => {
            // Exact 620.73.04 `_kgspCalculateFwHeapSize` on GA10x:
            // os_carveout=7M + base_rm=8M + ucode_reclaim=55M + per_gb(96K) + client_alloc(96M)
            // clamped to [37 MiB, 220 MiB] inside 256 MiB pre-scrubbed top-of-FB.
            let gb_ceil = (fb_size.wrapping_add(0x3fff_ffff) >> 30) as u32;
            let per_gb = (gb_ceil.saturating_mul(96 << 10) + 0xf_ffff) & !0xf_ffff;
            let raw =
                (7u64 << 20) + (8u64 << 20) + (55u64 << 20) + (96u64 << 20) + u64::from(per_gb);
            raw.clamp(37u64 << 20, 220u64 << 20)
        }
        GspAbiVersion::R580 => {
            calculate_wpr_heap_size(fb_size, 0, 88, 256, u32::MAX, 0x0160_0000, 0)
        }
    };

    let (crash_report_addr, crash_report_size) =
        if matches!(session.family, ArchFamily::Blackwell2 | ArchFamily::Rubin) {
            let addr = session
                .crash_report_dma
                .as_ref()
                .ok_or(-12)?
                .mapping
                .address;
            (addr, MSG_PAGE_BYTES as u32)
        } else {
            (0, 0)
        };
    let wpr_inp = Tu102WprInputs {
        fb_size,
        vga_workspace_offset,
        fb_cap_offset: None,
        top_reserved_size: 0,
        frts_size: 0x10_0000,
        sysmem_addr_of_radix3_elf: radix3_lvl0_dma,
        size_of_radix3_elf: fwimage_len,
        sysmem_addr_of_bootloader: boot_dma_addr,
        size_of_bootloader: boot_img_len,
        bootloader_code_offset: u64::from(boot_desc.code_offset),
        bootloader_data_offset: u64::from(boot_desc.data_offset),
        bootloader_manifest_offset: u64::from(boot_desc.manifest_offset),
        sysmem_addr_of_signature: sig_dma_addr,
        size_of_signature: sig_len,
        non_wpr_heap_size: 0x10_0000,
        gsp_fw_heap_size,
        sysmem_addr_of_crash_report: crash_report_addr,
        size_of_crash_report: crash_report_size,
        vf_partition_count: 0,
        boost_clocks: true,
    };
    state.wpr_meta = init_wpr_meta_tu102(&wpr_inp).ok_or(-22)?;
    state
        .wpr_meta
        .write_le_bytes(&mut state.wpr_bytes)
        .ok_or(-22)?;
    session
        .wpr_dma
        .as_ref()
        .ok_or(-12)?
        .write_all(dma, &state.wpr_bytes)?;

    let init_log = |buf: &Option<DmaBuffer>,
                    bytes: usize,
                    dma: &mut LinuxDma,
                    tmp: &mut [u8]|
     -> Result<u64, i32> {
        let b = buf.as_ref().ok_or(-12)?;
        let addr = b.mapping.address;
        init_libos_log_page_table(tmp, addr, bytes).map_err(status_errno)?;
        b.write_all(dma, tmp)?;
        Ok(addr)
    };
    let logintr_addr = init_log(
        &session.logintr_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logrm_addr = init_log(
        &session.logrm_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logmnoc_addr = init_log(
        &session.logmnoc_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logdbg_addr = init_log(
        &session.logdbg_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;
    let logroot_bytes = if session.abi == GspAbiVersion::R620 {
        LIBOS3_SMALL_LOG_BYTES
    } else {
        LIBOS_LOG_BUFFER_BYTES
    };
    let logroot_addr = init_log(
        &session.logroot_dma,
        logroot_bytes,
        dma,
        &mut state.page_tmp,
    )?;
    let loginit_addr = init_log(
        &session.loginit_dma,
        if session.abi == GspAbiVersion::R620 {
            LIBOS_LOG_BUFFER_BYTES
        } else {
            LIBOS3_LOGINIT_BYTES
        },
        dma,
        &mut state.page_tmp,
    )?;
    let logkrnl_addr = init_log(
        &session.logkrnl_dma,
        LIBOS_LOG_BUFFER_BYTES,
        dma,
        &mut state.page_tmp,
    )?;

    let rmargs_addr = session.rmargs_dma.as_ref().ok_or(-12)?.mapping.address;
    let q_handle = session.shared.handle;

    if session.abi == GspAbiVersion::R620 {
        let logrmon_addr = init_log(
            &session.logrmon_dma,
            LIBOS3_SMALL_LOG_BYTES,
            dma,
            &mut state.page_tmp,
        )?;
        let oom_addr = session.oom_report_dma.as_ref().ok_or(-12)?.mapping.address;
        let rm_mon_addr = session
            .rm_state_monitor_dma
            .as_ref()
            .ok_or(-12)?
            .mapping
            .address;

        session
            .queue
            .init_cmdq_620(session.shared.as_mut_slice(), guard)
            .map_err(status_errno)?;
        session.shared.sync_write();

        write_gsp_rm_init_args_620(
            &mut state.page_tmp,
            session.shared.pt_dma,
            GSP_SHARED_QUEUE_PAGES_620,
            GSP_CMDQ_OFFSET as u64,
            GSP_STATQ_OFFSET as u64,
            rm_mon_addr,
            RM_STATE_MONITOR_BYTES as u64,
            ucodes_lvl0_dma,
            ucodes_len,
        )
        .map_err(status_errno)?;
        session
            .rmargs_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;

        write_libos_init_args_v3_620(
            &mut state.page_tmp,
            loginit_addr,
            logintr_addr,
            logrm_addr,
            logmnoc_addr,
            logdbg_addr,
            logroot_addr,
            logrmon_addr,
            logkrnl_addr,
            rmargs_addr,
            oom_addr,
        )
        .map_err(status_errno)?;
        session
            .libos_args_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;
    } else {
        session
            .queue
            .init_cmdq(session.shared.as_mut_slice())
            .map_err(status_errno)?;
        write_gsp_rm_init_args(
            &mut state.page_tmp,
            session.shared.pt_dma,
            session.shared.pt_entries,
            GSP_CMDQ_OFFSET as u64,
            GSP_STATQ_OFFSET as u64,
        )
        .map_err(status_errno)?;
        session
            .rmargs_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;
        write_libos_init_args_v3(
            &mut state.page_tmp,
            logintr_addr,
            logrm_addr,
            logmnoc_addr,
            logdbg_addr,
            logroot_addr,
            loginit_addr,
            logkrnl_addr,
            rmargs_addr,
        )
        .map_err(status_errno)?;
        session
            .libos_args_dma
            .as_ref()
            .ok_or(-12)?
            .write_all(dma, &state.page_tmp)?;

        let notify_op_addr = session.notify_op_dma.as_ref().ok_or(-12)?.mapping.address;
        let p = state.pci_info;
        let sys_params = GspSystemInfoParams {
            gpu_phys_addr: p.bar0_phys,
            gpu_phys_fb_addr: p.bar1_phys,
            gpu_phys_inst_addr: p.bar2_phys,
            domain: p.domain,
            bus: p.bus,
            device: p.device,
            function: p.function,
            vendor_id: p.vendor_id,
            device_id: p.device_id,
            subvendor_id: p.subvendor_id,
            subdevice_id: p.subdevice_id,
            revision_id: p.revision_id,
            is_primary: p.is_primary != 0,
            max_user_va: p.max_user_va,
            host_page_size: p.host_page_size,
            notify_op_shared_surface_phys_addr: notify_op_addr,
        };
        let sys_len = sys_params
            .encode(&mut state.tx_payload)
            .map_err(status_errno)?;
        let _ = session
            .queue
            .send_one_580(
                session.shared.as_mut_slice(),
                &mut state.scratch,
                func::GSP_SET_SYSTEM_INFO,
                &state.tx_payload[..sys_len],
                0,
                || Ok(()),
                || unsafe { gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;

        let reg_cfg = GspUnlockRegistryConfig {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
            unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
            disable_ecc: unsafe { nv_rs_disable_ecc() },
        };
        let reg_len =
            nv_rs_core::gpu::gsp_rpc::pack_unlock_registry(reg_cfg, &mut state.tx_payload)
                .map_err(|_| -22)?;
        let _ = session
            .queue
            .send_one_580(
                session.shared.as_mut_slice(),
                &mut state.scratch,
                func::SET_REGISTRY,
                &state.tx_payload[..reg_len],
                0,
                || Ok(()),
                || unsafe { gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;
        session.shared.sync_write();
    }

    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2);
        gsp_log(pci, 20, fb_mb, (state.wpr_meta.frts_offset >> 20) as u32);
    }
    log_session_dma_layout(
        pci,
        session,
        radix3_lvl0_dma,
        ucodes_lvl0_dma,
        boot_dma_addr,
        sig_dma_addr,
    );
    Ok(())
}

#[inline(never)]
fn stage_execute_and_wait_gsp(
    pci: *mut c_void,
    guard: &mut RevocationCheckedRegisters<'_>,
    dma: &mut LinuxDma,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    boot_app_version: u32,
) -> Result<u32, BootExecError> {
    if guard.revoked || super::pci_is_suspend_dma_revoked(pci) {
        guard.revoked = true;
        return Err(BootExecError {
            errno: -5,
            unquiesced: true,
        });
    }
    let pre_wlo = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0)
        >> 4;
    let pre_whi = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0)
        >> 4;
    let frts_lo_4k = (state.wpr_meta.frts_offset >> 12) as u32;
    unsafe { gsp_log(pci, 57, pre_wlo, pre_whi) };
    if pre_whi != 0 && pre_wlo < frts_lo_4k {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            if let Err(e) = run_fwsec_sb_ga102(pci, dma, guard) {
                if e.unquiesced {
                    return Err(e);
                }
            }
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_SEC2, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us);
                });
            match ul_res {
                Ok(o) => {
                    unsafe { gsp_log(pci, 58, o.mailbox0, o.mailbox1) };
                }
                Err(e) => {
                    unsafe { gsp_log(pci, 58, 0x8000_0000 | e.status().0, 0) };
                    if matches!(e, HsFalconExecError::Unquiesced { .. }) {
                        return Err(BootExecError::from_hs(e));
                    }
                }
            }
        }
    }

    ensure_wpr2_frts_ga102(
        pci,
        dma,
        guard,
        state.wpr_meta.frts_offset,
        state.wpr_meta.frts_size,
    )?;

    reset_into_riscv_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    })
    .map_err(status_errno)?;
    let libos_addr = session.libos_args_dma.as_ref().ok_or(-12)?.mapping.address;
    program_libos_boot_args_addr(guard, libos_addr).map_err(status_errno)?;

    let bl_params = *state.booter_load_params.as_ref().ok_or(-22)?;
    let mut bl_out =
        execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &bl_params, |us| unsafe {
            nv_rs_os_busy_us(us)
        })
        .map_err(BootExecError::from_hs)?;
    unsafe { gsp_log(pci, 60, bl_out.mailbox0, bl_out.mailbox1) };
    if bl_out.mailbox0 == 0x29 {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            if let Err(e) = run_fwsec_sb_ga102(pci, dma, guard) {
                if e.unquiesced {
                    return Err(e);
                }
            }
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us)
                });
            match ul_res {
                Ok(o) if o.mailbox0 == 0 => {
                    ensure_wpr2_frts_ga102(
                        pci,
                        dma,
                        guard,
                        state.wpr_meta.frts_offset,
                        state.wpr_meta.frts_size,
                    )?;
                    reset_into_riscv_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    })
                    .map_err(status_errno)?;
                    program_libos_boot_args_addr(guard, libos_addr).map_err(status_errno)?;
                    bl_out = execute_hs_falcon_ga102(
                        guard,
                        FalconRegs::GA102_SEC2,
                        &bl_params,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    )
                    .map_err(BootExecError::from_hs)?;
                }
                Err(e @ HsFalconExecError::Unquiesced { .. }) => {
                    return Err(BootExecError::from_hs(e));
                }
                _ => {}
            }
        }
    }
    if bl_out.mailbox0 != 0 {
        return Err(BootExecError::quiesced(-5));
    }

    guard
        .write32(riscv_reg::NV_PGSP_FALCON_OS, boot_app_version)
        .map_err(status_errno)?;
    let riscv_active = is_riscv_active_ga102(guard, FalconRegs::GA102_GSP).unwrap_or(false);
    let br_ret = guard.read32(0x0011_165c).unwrap_or(0);
    unsafe { gsp_log(pci, 61, u32::from(riscv_active), br_ret) };

    let mut host = BootBar0Host {
        regs: guard,
        reg_save_area: [0; 8],
        libos_args_dma: libos_addr,
        boot_app_version,
        unquiesced: false,
    };
    state.libos_args_dma = libos_addr;
    state.boot_app_version = boot_app_version;

    let init_res = match session.abi {
        GspAbiVersion::R620 => run_gsp_init_620_live(pci, session, state, &mut host),
        GspAbiVersion::R580 => match wait_gsp_init_done_live(
            pci,
            &mut session.queue,
            &mut session.shared,
            &mut host,
            &mut state.scratch,
        ) {
            Err(e) => Err(e),
            Ok(seq_cmds) => {
                zero_bytes_novec(&mut state.tx_payload[..GSP_STATIC_INFO_BYTES]);
                match sysmem_rpc_call(
                    GspAbiVersion::R580,
                    &mut session.queue,
                    &mut session.shared,
                    &mut host,
                    &mut state.scratch,
                    &mut state.nvdm_buf,
                    func::GET_GSP_STATIC_INFO,
                    &state.tx_payload[..GSP_STATIC_INFO_BYTES],
                    &mut state.rx_payload,
                    GSP_STATIC_INFO_BYTES,
                    GSP_RPC_POLL_ITERS,
                ) {
                    Err(st) => Err(BootExecError {
                        errno: status_errno(st),
                        unquiesced: host.unquiesced,
                    }),
                    Ok((st_info, info_len)) => {
                        if st_info == NvStatus::OK
                            && GspStaticInfo::parse_into(
                                &state.rx_payload[..info_len],
                                &mut session.static_info,
                            )
                        {
                            session.has_static_info = true;
                        }
                        unsafe {
                            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
                            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
                        }
                        if st_info != NvStatus::OK {
                            Err(BootExecError {
                                errno: status_errno(st_info),
                                unquiesced: host.unquiesced,
                            })
                        } else if !session.has_static_info {
                            Err(BootExecError {
                                errno: status_errno(nv_rs_core::rmapi::status::INVALID_DATA),
                                unquiesced: host.unquiesced,
                            })
                        } else {
                            Ok(seq_cmds)
                        }
                    }
                }
            }
        },
    };

    if let Err(mut err) = init_res {
        if host.unquiesced || host.regs.revoked || super::pci_is_suspend_dma_revoked(pci) {
            err.unquiesced = true;
        }
        // If the Falcon is already unquiesced, fail closed immediately rather than
        // starting a secondary unload sequence against an unconfirmed engine.
        if !err.unquiesced {
            if let Some(ul_params) = session.booter_unload_params {
                let gsp_reset_ok = reset_falcon_ga102(
                    host.regs,
                    FalconRegs::GA102_GSP,
                    200_000,
                    |us| unsafe {
                        nv_rs_os_busy_us(us);
                    },
                )
                .is_ok();
                if !gsp_reset_ok {
                    err.unquiesced = true;
                }
                if !err.unquiesced {
                    if let Err(sb_err) = run_fwsec_sb_ga102(pci, dma, host.regs) {
                        if sb_err.unquiesced {
                            err.unquiesced = true;
                        }
                    }
                }
                if !err.unquiesced {
                    let ul_res = execute_hs_falcon_ga102(
                        host.regs,
                        FalconRegs::GA102_SEC2,
                        &ul_params,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    );
                    let unload_ok = match ul_res {
                        Ok(o) => {
                            unsafe { gsp_log(pci, 91, o.mailbox0, o.mailbox1) };
                            o.mailbox0 == 0
                        }
                        Err(er) => {
                            unsafe { gsp_log(pci, 91, 0x8000_0000 | er.status().0, 0) };
                            if matches!(er, HsFalconExecError::Unquiesced { .. }) {
                                err.unquiesced = true;
                            }
                            false
                        }
                    };
                    let wpr2_cleared = matches!(
                        host.regs.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI),
                        Ok(v) if (v >> 4) == 0
                    );
                    if !unload_ok || !wpr2_cleared {
                        err.unquiesced = true;
                    }
                }
            }
        }
        return Err(err);
    }
    init_res
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ga102_boot_sequence(
    lease: &GpuLease,
    pci: *mut c_void,
    dma: &mut LinuxDma,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    pack: &GspBootPack<'_>,
    signature: &[u8],
    radix3_lvl0_dma: u64,
    fwimage_len: u64,
    ucodes_lvl0_dma: u64,
    ucodes_len: u64,
) -> Result<u32, BootExecError> {
    let res: Result<u32, BootExecError> = (|| {
        allocate_session_dma_buffers(session, dma)?;

        if let (Some(bl_d), Some(bl_i)) = (
            pack.section(pack_kind::SEC2_BL_DESC),
            pack.section(pack_kind::SEC2_BL_IMG),
        ) {
            state.bl_desc = GenericBlDesc::parse(bl_d).ok();
            let n = bl_i.len().min(state.bl_img.len());
            copy_bytes_novec(&mut state.bl_img[..n], &bl_i[..n]);
            state.bl_img_len = n;
        }

        let s_dma = DmaBuffer::allocate(dma, signature.len() as u64)?;
        let s_addr = s_dma.mapping.address;
        session.boot_sig_dma = Some(s_dma);
        if let Some(ref b) = session.boot_sig_dma {
            b.write_all(dma, signature)?;
        }

        if super::pci_is_suspend_dma_revoked(pci) {
            return Err(BootExecError {
                errno: -5,
                unquiesced: true,
            });
        }
        let mut raw_guard = unsafe { lease.lock_register_io() }?;
        let mut guard = RevocationCheckedRegisters::new(&mut raw_guard);
        maybe_unlock_ada_tensor(&mut guard, session.gpu_id);

        let debug_mode = is_debug_mode_ga100(&mut guard).map_err(status_errno)?;
        let (k_bdesc, k_bimg) = if debug_mode {
            (pack_kind::BOOT_DESC_DBG, pack_kind::BOOT_IMG_DBG)
        } else {
            (pack_kind::BOOT_DESC_PROD, pack_kind::BOOT_IMG_PROD)
        };
        let boot_desc =
            RiscvBootDesc::parse(pack.section(k_bdesc).ok_or(-22)?).map_err(status_errno)?;
        let boot_img = pack.section(k_bimg).ok_or(-22)?;
        let b_dma = DmaBuffer::allocate(dma, boot_img.len() as u64)?;
        let b_addr = b_dma.mapping.address;
        session.boot_img_dma = Some(b_dma);
        if let Some(ref b) = session.boot_img_dma {
            b.write_all(dma, boot_img)?;
        }

        let meta_load =
            BooterPatchMeta::parse(pack.section(pack_kind::LOAD_PATCH_META).ok_or(-22)?)
                .map_err(status_errno)?;
        let sec2_fuse_load = read_sec2_ucode_fuse_version_ga100(&mut guard, meta_load.ucode_id)
            .map_err(status_errno)?;
        let meta_unload =
            BooterPatchMeta::parse(pack.section(pack_kind::UNLOAD_PATCH_META).ok_or(-22)?)
                .map_err(status_errno)?;
        let sec2_fuse_unload = read_sec2_ucode_fuse_version_ga100(&mut guard, meta_unload.ucode_id)
            .map_err(status_errno)?;
        unsafe {
            gsp_log(
                pci,
                10,
                u32::from(debug_mode),
                (sec2_fuse_unload << 16) | (sec2_fuse_load & 0xffff),
            );
        }

        let wpr_meta_addr = session.wpr_dma.as_ref().ok_or(-12)?.mapping.address;
        prepare_booter_dma_into(
            dma,
            pack,
            debug_mode,
            sec2_fuse_load,
            true,
            wpr_meta_addr,
            &mut session.booter_load_dma,
            &mut state.booter_load_params,
        )?;
        prepare_booter_dma_into(
            dma,
            pack,
            debug_mode,
            sec2_fuse_unload,
            false,
            wpr_meta_addr,
            &mut session.booter_unload_dma,
            &mut session.booter_unload_params,
        )?;
        if let Some(ref b) = session.booter_load_dma {
            log_dma_addr(pci, 121, b.mapping.address);
        }
        if let Some(ref b) = session.booter_unload_dma {
            log_dma_addr(pci, 122, b.mapping.address);
        }

        stage_wpr_and_init_rpcs(
            pci,
            &mut guard,
            dma,
            session,
            state,
            radix3_lvl0_dma,
            fwimage_len,
            ucodes_lvl0_dma,
            ucodes_len,
            b_addr,
            boot_img.len() as u64,
            &boot_desc,
            s_addr,
            signature.len() as u64,
        )?;

        let exec_res =
            stage_execute_and_wait_gsp(pci, &mut guard, dma, session, state, boot_desc.app_version);
        if guard.revoked || super::pci_is_suspend_dma_revoked(pci) {
            return Err(BootExecError {
                errno: -5,
                unquiesced: true,
            });
        }
        exec_res
    })();

    // On a successful boot, GSP is executing out of WPR2 and no longer reads the boot image,
    // signature, or booter-load buffers. On boot failure (especially `Unquiesced`), retain
    // them in `session` until `session.teardown_inner()` confirms quiescence.
    if res.is_ok() {
        if let Some(b) = session.booter_load_dma.take() {
            b.release(dma);
        }
        if let Some(b) = session.boot_img_dma.take() {
            b.release(dma);
        }
        if let Some(b) = session.boot_sig_dma.take() {
            b.release(dma);
        }
    }
    res
}

pub(super) const FB_TOPOLOGY_V2_BYTES: usize = 1028;

/// `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`0x2080_1303`) indices queried for `FbTopology`,
/// including `#702`'s `NV2080_CTRL_FB_INFO_INDEX_LTS_COUNT` (`0x23`).
pub(super) const FB_TOPOLOGY_INDICES: [u32; 8] = [
    0x04, // FBP_COUNT
    0x0b, // BUS_WIDTH
    0x0d, // RAM_TYPE
    0x1a, // FBP_MASK
    0x1b, // L2CACHE_SIZE
    0x22, // LTC_COUNT
    0x23, // LTS_COUNT
    0x2b, // LTC_MASK
];

/// Encodes the 8-index `NV2080_CTRL_CMD_FB_GET_INFO_V2` query payload into `dst`.
pub(super) fn encode_fb_topology_query(dst: &mut [u8]) -> bool {
    if dst.len() < FB_TOPOLOGY_V2_BYTES {
        return false;
    }
    zero_bytes_novec(&mut dst[..FB_TOPOLOGY_V2_BYTES]);
    wr_u32_le(dst, 0, FB_TOPOLOGY_INDICES.len() as u32);
    for (i, &idx) in FB_TOPOLOGY_INDICES.iter().enumerate() {
        wr_u32_le(dst, 4 + i * 8, idx);
    }
    true
}

/// Decodes the 8-index `NV2080_CTRL_CMD_FB_GET_INFO_V2` response payload into `FbTopology`.
pub(super) fn decode_fb_topology_reply(
    params: &[u8],
    bank_swizzle_alignment: Option<u32>,
) -> Option<nv_rs_core::rmapi::gpu::FbTopology> {
    if params.len() < 4 + FB_TOPOLOGY_INDICES.len() * 8 {
        return None;
    }
    let fbp_count = rd_u32_le(params, 8);
    let bus_width = rd_u32_le(params, 16);
    let ram_type = rd_u32_le(params, 24);
    let fbp_mask = rd_u32_le(params, 32);
    let l2_size = rd_u32_le(params, 40);
    let ltc_count = rd_u32_le(params, 48);
    let lts_count = rd_u32_le(params, 56);
    let ltc_mask = rd_u32_le(params, 64);
    if bus_width == 0 {
        return None;
    }
    Some(nv_rs_core::rmapi::gpu::FbTopology {
        bus_width,
        ram_type,
        fbp_count,
        fbp_mask,
        ltc_count,
        ltc_mask,
        lts_count,
        l2_size,
        bank_swizzle_alignment,
    })
}

/// Outcome of the boot-time GSP FB topology probe.
///
/// Separates ordinary probe failures on a live PCI lease (`Fallback`, preserving
/// boot with static/default FB geometry) from suspend DMA revocation / unquiesced
/// cancellation (`Cancelled`, which MUST abort boot and retain DMA fail-closed).
#[cfg(any(not(nv_rs_edu_guest), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopologyProbeOutcome {
    Probed(nv_rs_core::rmapi::gpu::FbTopology),
    Fallback,
    Cancelled,
}

/// Core state machine for [`probe_gsp_fb_topology`], parameterized over a mutable context
/// plus the main topology RPC and optional swizzle-query RPC so unit tests can verify
/// distinct `Cancelled` vs `Fallback` handling across every revocation window.
#[cfg(any(not(nv_rs_edu_guest), test))]
pub(super) fn run_topology_probe_sequence<Ctx, FRevoked, FMain, FSwizzle>(
    ctx: &mut Ctx,
    mut is_revoked: FRevoked,
    run_main: FMain,
    run_swizzle: FSwizzle,
) -> TopologyProbeOutcome
where
    FRevoked: FnMut(&Ctx) -> bool,
    FMain: FnOnce(&mut Ctx) -> Result<[u8; 4 + FB_TOPOLOGY_INDICES.len() * 8], bool>,
    FSwizzle: FnOnce(&mut Ctx) -> Result<Option<u32>, bool>,
{
    if is_revoked(ctx) {
        return TopologyProbeOutcome::Cancelled;
    }
    let main_reply = match run_main(ctx) {
        Ok(reply) => reply,
        Err(cancelled) => {
            return if cancelled || is_revoked(ctx) {
                TopologyProbeOutcome::Cancelled
            } else {
                TopologyProbeOutcome::Fallback
            };
        }
    };
    if is_revoked(ctx) {
        return TopologyProbeOutcome::Cancelled;
    }
    let bank_swizzle_alignment = match run_swizzle(ctx) {
        Ok(swizzle) => {
            if is_revoked(ctx) {
                return TopologyProbeOutcome::Cancelled;
            }
            swizzle
        }
        Err(cancelled) => {
            if cancelled || is_revoked(ctx) {
                return TopologyProbeOutcome::Cancelled;
            }
            None
        }
    };
    match decode_fb_topology_reply(&main_reply, bank_swizzle_alignment) {
        Some(topo) => TopologyProbeOutcome::Probed(topo),
        None => TopologyProbeOutcome::Fallback,
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
pub(super) fn probe_gsp_fb_topology(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
) -> TopologyProbeOutcome {
    if session.hs_unquiesced || super::pci_is_suspend_dma_revoked(session.pci) {
        session.latch_unquiesced();
        if super::pci_is_suspend_dma_revoked(session.pci) {
            session.boot_cancelled = true;
        }
        return TopologyProbeOutcome::Cancelled;
    }
    let (ic, isub) = if session.abi == GspAbiVersion::R620 {
        (
            session.static_info_620.internal_client,
            session.static_info_620.internal_subdevice,
        )
    } else {
        (
            session.static_info.internal_client,
            session.static_info.internal_subdevice,
        )
    };
    if ic == 0 || isub == 0 || session.pci.is_null() {
        return TopologyProbeOutcome::Fallback;
    }
    let base = RM_CONTROL_HEADER_BYTES;
    if base + FB_TOPOLOGY_V2_BYTES > ws.tx_payload.len()
        || base + FB_TOPOLOGY_V2_BYTES > ws.rx_payload.len()
    {
        return TopologyProbeOutcome::Fallback;
    }
    if !encode_fb_topology_query(&mut ws.tx_payload[base..base + FB_TOPOLOGY_V2_BYTES]) {
        return TopologyProbeOutcome::Fallback;
    }
    let pci = session.pci;
    let mut ctx = (session, ws);
    let outcome = run_topology_probe_sequence(
        &mut ctx,
        |_| super::pci_is_suspend_dma_revoked(pci),
        |(session, ws)| {
            let mut host = GspPciHost::with_ws_revocation_checked(pci, ws);
            let res = super::send_gsp_rm_control_in_ws(
                session,
                &mut host,
                ws,
                ic,
                isub,
                0x2080_1303,
                FB_TOPOLOGY_V2_BYTES,
            );
            let cancelled =
                host.unquiesced || host.revoked || super::pci_is_suspend_dma_revoked(pci);
            if cancelled {
                session.latch_unquiesced();
                if host.revoked || super::pci_is_suspend_dma_revoked(pci) {
                    session.boot_cancelled = true;
                }
                return Err(true);
            }
            let Ok((NvStatus::OK, rx_len)) = res else {
                return Err(false);
            };
            if rx_len < base + 4 + FB_TOPOLOGY_INDICES.len() * 8 {
                return Err(false);
            }
            // Snapshot the 8-entry response before reusing `ws.rx_payload` for the optional swizzle query.
            let mut main_reply = [0u8; 4 + FB_TOPOLOGY_INDICES.len() * 8];
            let main_reply_len = main_reply.len();
            copy_bytes_novec(&mut main_reply, &ws.rx_payload[base..base + main_reply_len]);
            Ok(main_reply)
        },
        |(session, ws)| {
            if session.hs_unquiesced || super::pci_is_suspend_dma_revoked(pci) {
                session.latch_unquiesced();
                if super::pci_is_suspend_dma_revoked(pci) {
                    session.boot_cancelled = true;
                }
                return Err(true);
            }
            zero_bytes_novec(&mut ws.tx_payload[base..base + FB_TOPOLOGY_V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, 1);
            wr_u32_le(&mut ws.tx_payload, base + 4, 0x06); // BANK_SWIZZLE_ALIGNMENT
            let mut host_sw = GspPciHost::with_ws_revocation_checked(pci, ws);
            let sw_res = super::send_gsp_rm_control_in_ws(
                session,
                &mut host_sw,
                ws,
                ic,
                isub,
                0x2080_1303,
                FB_TOPOLOGY_V2_BYTES,
            );
            let cancelled =
                host_sw.unquiesced || host_sw.revoked || super::pci_is_suspend_dma_revoked(pci);
            if cancelled {
                session.latch_unquiesced();
                if host_sw.revoked || super::pci_is_suspend_dma_revoked(pci) {
                    session.boot_cancelled = true;
                }
                return Err(true);
            }
            match sw_res {
                Ok((NvStatus::OK, sw_len)) if sw_len >= base + 12 => {
                    Ok(Some(rd_u32_le(&ws.rx_payload, base + 8)))
                }
                _ => Err(false),
            }
        },
    );
    let (session, _) = ctx;
    if outcome == TopologyProbeOutcome::Cancelled {
        session.latch_unquiesced();
        if super::pci_is_suspend_dma_revoked(pci) {
            session.boot_cancelled = true;
        }
    }
    outcome
}

pub(super) const fn resolved_abi_tag(abi: GspAbiVersion) -> u32 {
    match abi {
        GspAbiVersion::R580 => 580,
        GspAbiVersion::R620 => 620,
    }
}
