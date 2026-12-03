//! Live Turing–Blackwell GSP-RM firmware loader, GA102/GA106 SEC2/FWSEC boot driver,
//! R620 (`msgq` v2.0 + MCTP/NVDM + GMCAPI/NVKV) and R580 (`SWAP_RX`) sysmem shared
//! queue transport, clean WPR2 teardown, and persistent RPC forwarding bridge.

use crate::{
    dma::LinuxDma,
    gpu::{GpuLease, LockedGpuRegisters},
};
use core::{ffi::c_void, mem, ptr, ptr::NonNull};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::{ArchFamily, BootId},
        gsp_boot::{
            calculate_wpr_heap_size, init_wpr_meta_tu102, program_libos_boot_args_addr, riscv_reg,
            verify_frts_wpr2, GspFirmwareChipFamily, GspFwWprMeta, Tu102WprInputs,
        },
        gsp_hs_falcon::{
            decode_usable_fb_size_gp102, execute_hs_falcon_ga102, flcn_off,
            handle_exec_generic_bootloader_ga102, handle_exec_hs_binary_ga102, is_debug_mode_ga100,
            is_riscv_active_ga102, pack_kind, parse_fwsec_from_vbios, patch_booter_signature,
            patch_fwsec_frts_image, patch_fwsec_sb_image, read_gsp_ucode_fuse_version_ga100,
            read_sec2_ucode_fuse_version_ga100, reset_falcon_ga102, reset_into_riscv_ga102,
            BooterHeader, BooterPatchMeta, FalconRegs, GenericBlDesc, GspBootPack,
            GspLoadExecGenericBootloaderParams, GspLoadExecHsBinaryParams, HsFalconExecParams,
            RiscvBootDesc,
        },
        gsp_image::{self, GspFirmware, GspFwRelease},
        gsp_msgq::{
            execute_gsp_sequencer_core_op, init_libos_log_page_table, write_gsp_rm_init_args,
            write_gsp_rm_init_args_620, write_libos_init_args_v3, write_libos_init_args_v3_620,
            GspStaticInfo, GspSystemInfoParams, SysmemGspQueue, GSP_CMDQ_BYTES, GSP_CMDQ_OFFSET,
            GSP_OOM_REPORT_BYTES, GSP_QUEUE_ELEM_SIZE_MAX_620, GSP_SHARED_QUEUE_BYTES,
            GSP_SHARED_QUEUE_BYTES_620, GSP_SHARED_QUEUE_PAGES_620, GSP_STATIC_INFO_BYTES,
            GSP_STATQ_BYTES, GSP_STATQ_BYTES_620, GSP_STATQ_OFFSET, LIBOS3_LOGINIT_BYTES,
            LIBOS3_SMALL_LOG_BYTES, LIBOS_LOG_BUFFER_BYTES, MSG_580_PAYLOAD_OFFSET,
            MSG_620_NVDM_PAYLOAD_OFFSET, MSG_620_RPC_PAYLOAD_OFFSET, RM_STATE_MONITOR_BYTES,
        },
        gsp_rpc::{
            event, func, ContinuationAssembler, DupObjectPayload, FreePayload, GspAbiVersion,
            GspPostNocatRecord, GspUnlockRegistryConfig, MapMemoryDmaPayload, RmAllocHeader,
            RmControlHeader, RpcHeader, UnloadingGuestDriverPayload, ALLOC_ROOT_PAYLOAD_BYTES,
            DEFAULT_GSP_ABI, DUP_OBJECT_PAYLOAD_BYTES, FREE_PAYLOAD_BYTES,
            MAP_MEMORY_DMA_PAYLOAD_BYTES, MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES,
            MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC, NV_PGSP_QUEUE_HEAD_0,
            RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, RPC_MAX_LENGTH,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        },
        gsp_sequencer::{execute_rpc_sequencer, SequencerHost},
        gsp_transport::{self, RingIndices, PRIMARY_QUEUE_ID},
        nvkv::{
            cmd as gmcapi_cmd, vgpu_bootload_key, vgpu_bootload_options, GmcApiHeader, NvkvWriter,
            R620GspStaticConfig, R620SystemInfo, GMCAPI_HEADER_BYTES,
        },
        registers::RegisterIo,
    },
};

const GSP_RING_PAGES: u32 = 4;
const GSP_SCRATCH_BYTES: usize = GSP_QUEUE_ELEM_SIZE_MAX_620;
/// Maximum payload bytes buffered in the heap-allocated `GspWorkspace` per RPC call.
pub const GSP_MAX_RPC_PAYLOAD: usize = 0x2_0000 + MSG_PAGE_BYTES;
const MAX_GSP_CLIENTS: usize = 64;
pub const GSP_PACKET_MAX_RPC_BYTES: usize = MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES;
const GSP_WPR_META_DMA_BYTES: u64 = 0x1000;
const GSP_DEFAULT_FB_SIZE: u64 = 12u64 << 30;
const GSP_BOOT_POLL_ITERS: u32 = 1_500_000;
const GSP_RPC_POLL_ITERS: u32 = 600_000;
const REG_PFB_CSTATUS: u32 = 0x0010_0ce0;
const REG_PFB_NISO_FLUSH_SYSMEM_ADDR: u32 = 0x0010_0c10;
const REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: u32 = 0x0010_0c40;
const REG_PDISP_VGA_WORKSPACE_BASE: u32 = 0x0062_5f04;
const MAX_GSP_SESSIONS: usize = 8;
const VBIOS_MAX_BYTES: usize = 0x10_0000;
const R620_MAX_STATIC_INFO_BYTES: u32 = 48 * 1024;

const NOTE_GSP_STAGE: u32 = 0x4753_0001;
const NOTE_GSP_FAMILY: u32 = 0x4753_0002;
const NOTE_GSP_FW_STATUS: u32 = 0x4753_0003;
const NOTE_GSP_SEQ_CMDS: u32 = 0x4753_0004;
const NOTE_GSP_UNLOAD: u32 = 0x4753_0005;

static mut GSP_ABI: GspAbiVersion = DEFAULT_GSP_ABI;
static mut NEXT_GSP_CLIENT_HANDLE: u32 = 0xc1d0_0001;
static mut GSP_BOOT_FW_BUF: [u8; 256] = [0; 256];
static mut GSP_BOOT_FW_LEN: usize = 0;

/// Sets the active GSP-RM wire protocol ABI (`620` -> `R620`, `580` -> `R580`).
pub fn set_gsp_abi(abi: GspAbiVersion) {
    unsafe {
        *ptr::addr_of_mut!(GSP_ABI) = abi;
    }
}

/// Returns the active GSP-RM wire protocol ABI.
pub fn gsp_abi() -> GspAbiVersion {
    unsafe { *ptr::addr_of!(GSP_ABI) }
}

/// Sets an optional `request_firmware` path override for `ga102_boot.fw` (`gsp_boot_fw` module param).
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvRsGspPciInfo {
    bar0_phys: u64,
    bar1_phys: u64,
    bar2_phys: u64,
    max_user_va: u64,
    host_page_size: u64,
    vf_bar0_phys: u64,
    vf_bar1_phys: u64,
    vf_bar2_phys: u64,
    domain: u32,
    sriov_total_vfs: u32,
    sriov_first_vf_offset: u32,
    sriov_vf_flags: u32,
    vendor_id: u16,
    device_id: u16,
    subvendor_id: u16,
    subdevice_id: u16,
    bus: u8,
    device: u8,
    function: u8,
    revision_id: u8,
    is_primary: u8,
    pad: [u8; 3],
}

extern "C" {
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
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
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
    fn nv_rs_gsp_queue_sync_read(handle: *mut c_void);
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
    fn nv_rs_runtime_park(pci: *mut c_void);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rm_api_lock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rm_api_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_current_tgid() -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_kernel_write(token: u64, offset: u64, bytes: *const u8, length: usize)
        -> u32;
}

#[inline]
fn log_dma_addr(pci: *mut c_void, tag: u32, dma_addr: u64) {
    unsafe {
        nv_rs_gsp_log(pci, tag, (dma_addr >> 32) as u32, dma_addr as u32);
    }
}

#[inline]
fn zero_bytes_novec(dst: &mut [u8]) {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = core::hint::black_box(0);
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

fn boot_pack_candidates(family: GspFirmwareChipFamily) -> [&'static [u8]; 3] {
    match family {
        GspFirmwareChipFamily::Tu10x => [
            b"nvidia/nvdriver/tu102_boot.fw\0",
            b"nvidia-rs/620.73.04/tu102_boot.fw\0",
            b"nvidia-rs/580.178.04/tu102_boot.fw\0",
        ],
        GspFirmwareChipFamily::Tu11x => [
            b"nvidia/nvdriver/tu116_boot.fw\0",
            b"nvidia-rs/620.73.04/tu116_boot.fw\0",
            b"nvidia-rs/580.178.04/tu116_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ga100 => [
            b"nvidia/nvdriver/ga100_boot.fw\0",
            b"nvidia-rs/620.73.04/ga100_boot.fw\0",
            b"nvidia-rs/580.178.04/ga100_boot.fw\0",
        ],
        GspFirmwareChipFamily::Ad10x => [
            b"nvidia/nvdriver/ad102_boot.fw\0",
            b"nvidia-rs/620.73.04/ad102_boot.fw\0",
            b"nvidia-rs/580.178.04/ad102_boot.fw\0",
        ],
        _ => [
            b"nvidia/nvdriver/ga102_boot.fw\0",
            b"nvidia-rs/620.73.04/ga102_boot.fw\0",
            b"nvidia-rs/580.178.04/ga102_boot.fw\0",
        ],
    }
}

struct LoadedFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedFirmware {
    unsafe fn request_name(pci: *mut c_void, name: &[u8]) -> Result<Self, i32> {
        let mut data = ptr::null();
        let mut size = 0usize;
        let mut handle = ptr::null_mut();
        let err = nv_rs_firmware_request(pci, name.as_ptr(), &mut data, &mut size, &mut handle);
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

    unsafe fn request_gsp(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<(Self, GspAbiVersion, GspFwRelease), i32> {
        let preferred = gsp_abi();
        let mut ver_buf = [0u8; 64];
        let ver_len = crate::rmapi_node::configured_driver_version(&mut ver_buf);
        let mut last = -95;
        for release in gsp_image::releases_for_abi_with_hint(preferred, &ver_buf[..ver_len])
            .into_iter()
            .flatten()
        {
            let Some(name) = gsp_image::firmware_filename_cstr_for_release(family, release) else {
                continue;
            };
            match Self::request_name(pci, name) {
                Ok(fw) => return Ok((fw, preferred, release)),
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
                    return Ok((fw, GspAbiVersion::R580, release));
                }
            }
        }
        Err(last)
    }

    unsafe fn request_boot_pack(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<Self, i32> {
        let ov_len = *ptr::addr_of!(GSP_BOOT_FW_LEN);
        if ov_len > 0 {
            let ov = core::slice::from_raw_parts(
                ptr::addr_of!(GSP_BOOT_FW_BUF).cast::<u8>(),
                ov_len + 1,
            );
            return Self::request_name(pci, ov);
        }
        let mut last = -2;
        for cand in boot_pack_candidates(family) {
            match Self::request_name(pci, cand) {
                Ok(fw) => return Ok(fw),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

struct Radix3Owned {
    handle: *mut c_void,
    lvl0_dma: u64,
}

impl Radix3Owned {
    fn allocate(pci: *mut c_void, fwimage: &[u8]) -> Result<Self, i32> {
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
            unsafe { nv_rs_gsp_radix3_free(h) };
        }
    }
}

struct SharedQueueOwned {
    handle: *mut c_void,
    pt_dma: u64,
    vmap: *mut u8,
    total_bytes: usize,
    pt_entries: u32,
}

impl SharedQueueOwned {
    const fn empty() -> Self {
        Self {
            handle: ptr::null_mut(),
            pt_dma: 0,
            vmap: ptr::null_mut(),
            total_bytes: 0,
            pt_entries: 0,
        }
    }

    fn allocate(pci: *mut c_void, abi: GspAbiVersion) -> Result<Self, i32> {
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

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.vmap, self.total_bytes) }
    }

    fn sync_write(&self) {
        if !self.handle.is_null() {
            unsafe { nv_rs_gsp_queue_sync_write(self.handle) };
        }
    }

    fn free_now(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            self.vmap = ptr::null_mut();
            self.total_bytes = 0;
            unsafe { nv_rs_gsp_queue_free(h) };
        }
    }
}

/// Heap-allocated workspace keeping kernel stack frames well below 1,024 bytes.
pub(crate) struct GspWorkspace {
    pci_info: NvRsGspPciInfo,
    booter_load_params: Option<HsFalconExecParams>,
    bl_desc: Option<GenericBlDesc>,
    bl_img: [u8; 1024],
    bl_img_len: usize,
    libos_args_dma: u64,
    boot_app_version: u32,
    wpr_meta: GspFwWprMeta,
    wpr_bytes: [u8; 256],
    page_tmp: [u8; MSG_PAGE_BYTES],
    scratch: [u8; GSP_SCRATCH_BYTES],
    nvdm_buf: [u8; GSP_SCRATCH_BYTES],
    tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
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

struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    fn allocate(len: usize) -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(len) }.cast::<u8>();
        NonNull::new(raw).map(|ptr| Self { ptr, len }).ok_or(-12)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr().cast()) };
    }
}

struct DmaBuffer {
    backing: Backing,
    mapping: DeviceMapping,
}

impl DmaBuffer {
    fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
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

    fn write_all(&self, dma: &mut LinuxDma, data: &[u8]) -> Result<(), i32> {
        unsafe { dma.write_backing(&self.backing, 0, data).map_err(|e| e.0)? };
        dma.flush_backing(&self.backing).map_err(|e| e.0)
    }

    fn read_u32(&self, dma: &LinuxDma, offset: u64) -> u32 {
        unsafe { dma.read_shared_word(&self.backing, &self.mapping, offset) }.unwrap_or(0)
    }

    fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}

trait GspCallHost: SequencerHost {
    fn log_gsp(&self, _stage: u32, _a: u32, _b: u32) {}
    fn handle_gmcapi(&mut self, _cid: u32, _body: &[u8]) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// BAR0 + sequencer host operating over `LockedGpuRegisters` during boot.
struct BootBar0Host<'a> {
    regs: &'a mut LockedGpuRegisters,
    reg_save_area: [u32; 8],
    libos_args_dma: u64,
    boot_app_version: u32,
}

impl RegisterIo for BootBar0Host<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
}

impl SequencerHost for BootBar0Host<'_> {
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
    }
}

impl GspCallHost for BootBar0Host<'_> {}

/// Live PCI BAR0 + sequencer host used by `LiveGspSession` under `nv_rs_rmapi_lock`.
struct GspPciHost {
    pci: *mut c_void,
    reg_save_area: [u32; 8],
    libos_args_dma: u64,
    boot_app_version: u32,
    bl_desc: Option<GenericBlDesc>,
    bl_img_ptr: *const u8,
    bl_img_len: usize,
}

impl GspPciHost {
    fn new(pci: *mut c_void) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: 0,
            boot_app_version: 0,
            bl_desc: None,
            bl_img_ptr: ptr::null(),
            bl_img_len: 0,
        }
    }

    fn with_ws(pci: *mut c_void, ws: &GspWorkspace) -> Self {
        Self {
            pci,
            reg_save_area: [0; 8],
            libos_args_dma: ws.libos_args_dma,
            boot_app_version: ws.boot_app_version,
            bl_desc: ws.bl_desc,
            bl_img_ptr: ws.bl_img.as_ptr(),
            bl_img_len: ws.bl_img_len,
        }
    }
}

impl RegisterIo for GspPciHost {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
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
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) };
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
        execute_gsp_sequencer_core_op(&mut raw_io, op, libos_args, app_ver, |us| unsafe {
            nv_rs_os_busy_us(us)
        })
    }
}

impl GspCallHost for GspPciHost {
    fn log_gsp(&self, stage: u32, a: u32, b: u32) {
        if !self.pci.is_null() {
            unsafe { nv_rs_gsp_log(self.pci, stage, a, b) };
        }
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
                handle_exec_generic_bootloader_ga102(
                    &mut raw_io,
                    &bl_params,
                    &bl_desc,
                    bl_img,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
            }
            gmcapi_cmd::EXEC_HS_BINARY => {
                let hs_params = GspLoadExecHsBinaryParams::parse(body)?;
                let pci = self.pci;
                let libos_args = self.libos_args_dma;
                let app_ver = self.boot_app_version;
                let mut raw_io = GspPciHost::new(pci);
                handle_exec_hs_binary_ga102(
                    &mut raw_io,
                    &hs_params,
                    libos_args,
                    app_ver,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                )
            }
            _ => Ok(()),
        }
    }
}

/// Pure, transport-agnostic GSP-RM RPC client engine operating on any `SequencerHost`
/// (retained for existing unit tests and offline verification).
pub struct GspRpcEngine {
    pub indices: RingIndices,
    pub max_poll_iters: u32,
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
}

impl GspRpcEngine {
    pub const fn new(indices: RingIndices, max_poll_iters: u32) -> Self {
        Self {
            indices,
            max_poll_iters,
            sequencer_cmds_executed: 0,
            nocat_records_seen: 0,
            last_nocat: None,
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            gsp_abi(),
        )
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
        let (start_seq, _packets) = match abi {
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
            )?,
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
            )?,
        };
        let cap = expected_rx_len.min(rx_out.len());
        let mut asm = ContinuationAssembler::new(function, start_seq, cap);
        let polls = self.max_poll_iters.max(1);
        let pstart = match abi {
            GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
            GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
        };
        for _ in 0..polls {
            let received = match abi {
                GspAbiVersion::R620 => gsp_transport::recv_rpc_620(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
                GspAbiVersion::R580 => gsp_transport::recv_rpc(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
            };
            match received {
                Some((rpc, plen)) => {
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = gsp_transport::dispatch_sequencer_event(
                            host,
                            &rpc,
                            &scratch[pstart..pstart + plen],
                        )?;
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
                    let done = asm
                        .push(&rpc, &scratch[pstart..pstart + plen], &mut rx_out[..cap])
                        .map_err(|_| NvStatus(0x25))?;
                    if done {
                        return Ok((asm.primary_status(), asm.received_bytes()));
                    }
                }
                None => host.delay_us(10),
            }
        }
        Err(NvStatus(0x65))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_root<H: SequencerHost>(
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
    ) -> Result<NvStatus, NvStatus> {
        if tx_buf.len() < ALLOC_ROOT_PAYLOAD_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, process_id);
        let copy_len = name.len().min(99);
        copy_bytes_novec(&mut tx_buf[0x08..0x08 + copy_len], &name[..copy_len]);
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::ALLOC_ROOT,
            &tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES],
            rx_buf,
            ALLOC_ROOT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control<H: SequencerHost>(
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
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_CONTROL_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, object);
        wr_u32_le(tx_buf, 0x08, cmd);
        wr_u32_le(tx_buf, 0x0c, 0);
        wr_u32_le(tx_buf, 0x10, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_CONTROL_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_CONTROL,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_CONTROL_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmControlHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_ALLOC_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_ALLOC_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, parent);
        wr_u32_le(tx_buf, 0x08, object);
        wr_u32_le(tx_buf, 0x0c, class);
        wr_u32_le(tx_buf, 0x10, 0);
        wr_u32_le(tx_buf, 0x14, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_ALLOC_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_ALLOC,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_ALLOC_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmAllocHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_free<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = FreePayload {
            client,
            parent: 0,
            object,
            status: 0,
        };
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::FREE,
            &tx_buf[..n],
            rx_buf,
            FREE_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_dup_object<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: DupObjectPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::DUP_OBJECT,
            &tx_buf[..n],
            rx_buf,
            DUP_OBJECT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_memory_dma<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: &mut MapMemoryDmaPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::MAP_MEMORY_DMA,
            &tx_buf[..n],
            rx_buf,
            MAP_MEMORY_DMA_PAYLOAD_BYTES,
        )?;
        if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
            if let Ok(decoded) = MapMemoryDmaPayload::decode(&rx_buf[..rx_len]) {
                payload.dma_offset = decoded.dma_offset;
            }
        }
        Ok(st)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn unloading_guest_driver<H: SequencerHost>(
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
    ) -> Result<NvStatus, NvStatus> {
        let payload = UnloadingGuestDriverPayload {
            in_pm_transition,
            gc6_entering,
            new_level,
        };
        let n = payload
            .encode_v1(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::UNLOADING_GUEST_DRIVER,
            &tx_buf[..n],
            rx_buf,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        )?;
        Ok(st)
    }
}

/// Sends one synchronous RM RPC over `SysmemGspQueue` (dispatched by `abi`: R620 MCTP+NVDM or R580).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sysmem_rpc_call<H: GspCallHost>(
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
    let q_handle = shared.handle;
    let shared_mem = shared.as_mut_slice();
    let (start_seq, _packets) = match abi {
        GspAbiVersion::R620 => queue.send_rpc_fragmented_620(
            shared_mem,
            scratch,
            nvdm_buf,
            host,
            function,
            tx_payload,
            0,
            GSP_QUEUE_ELEM_SIZE_MAX_620 - MSG_ELEM_HDR_620_NO_ENC - RPC_HEADER_BYTES,
            || unsafe {
                if !q_handle.is_null() {
                    nv_rs_gsp_queue_sync_write(q_handle);
                }
            },
        )?,
        GspAbiVersion::R580 => queue.send_fragmented_580(
            shared_mem,
            scratch,
            function,
            tx_payload,
            0,
            RPC_MAX_LENGTH,
            || host.write32(NV_PGSP_QUEUE_HEAD_0, 0),
            || unsafe {
                if !q_handle.is_null() {
                    nv_rs_gsp_queue_sync_write(q_handle);
                }
            },
        )?,
    };

    let cap = expected_rx_len.min(rx_out.len());
    let mut asm = ContinuationAssembler::new(function, start_seq, cap);
    let polls = max_polls.max(1);
    let sync_r = || unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_read(q_handle);
        }
    };
    let sync_w = || unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_write(q_handle);
        }
    };

    for _ in 0..polls {
        let shared_mem = shared.as_mut_slice();
        match abi {
            GspAbiVersion::R620 => {
                let recv = queue.recv_one_620(shared_mem, scratch, host, sync_r, sync_w)?;
                match recv {
                    Some((nvdm_type, nvdm_len)) => {
                        if nvdm_type == NVDM_TYPE_GMCAPI {
                            let gmc_slice = &scratch[MSG_620_NVDM_PAYLOAD_OFFSET
                                ..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                            if let Ok(hdr) = GmcApiHeader::decode(gmc_slice) {
                                let cid = hdr.command_id();
                                host.log_gsp(89, cid, hdr.param);
                                if !hdr.is_response() {
                                    let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                                    host.handle_gmcapi(cid, body)?;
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
                        .map_err(|_| NvStatus(0x2f))?;
                        let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            host.log_gsp(89, 0x1002_0000, plen as u32);
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch
                                    [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                            )?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            let ev_off = MSG_620_RPC_PAYLOAD_OFFSET;
                            if rpc.function == event::RC_TRIGGERED && plen >= 0x28 {
                                let eng = rd_u32_le(scratch, ev_off + 0x00);
                                let chid = rd_u32_le(scratch, ev_off + 0x04);
                                let xid = rd_u32_le(scratch, ev_off + 0x10);
                                let fault_lo = rd_u32_le(scratch, ev_off + 0x1c);
                                let fault_hi = rd_u32_le(scratch, ev_off + 0x20);
                                let fault_ty = rd_u32_le(scratch, ev_off + 0x24);
                                host.log_gsp(89, 0xee00_1004, xid);
                                host.log_gsp(89, (eng << 16) | (chid & 0xffff), fault_ty);
                                host.log_gsp(89, fault_hi, fault_lo);
                            } else if rpc.function == event::OS_ERROR_LOG && plen >= 0x10 {
                                let xid = rd_u32_le(scratch, ev_off + 0x00);
                                let chid = rd_u32_le(scratch, ev_off + 0x0c);
                                host.log_gsp(89, 0xee00_1006, (xid << 16) | (chid & 0xffff));
                            } else {
                                host.log_gsp(89, 0xee00_0000 | rpc.function, rpc.rpc_result);
                            }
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
                                NvStatus(0x25)
                            })?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => host.delay_us(10),
                }
            }
            GspAbiVersion::R580 => {
                let recv = queue.recv_one_580(shared_mem, scratch, sync_r, sync_w)?;
                match recv {
                    Some((_seq, rpc, plen)) => {
                        if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                            let _ = execute_rpc_sequencer(
                                host,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                            )?;
                            continue;
                        }
                        if rpc.function >= event::FIRST_EVENT {
                            continue;
                        }
                        let done = asm
                            .push(
                                &rpc,
                                &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                                &mut rx_out[..cap],
                            )
                            .map_err(|_| NvStatus(0x25))?;
                        if done {
                            return Ok((asm.primary_status(), asm.received_bytes()));
                        }
                    }
                    None => host.delay_us(10),
                }
            }
        }
    }
    host.log_gsp(89, 0x6500_0000 | function, start_seq);
    Err(NvStatus(0x65))
}

#[inline(never)]
fn dump_libos_log_tail(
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
    unsafe { nv_rs_gsp_log(pci, tag, 0xffff_0000 | (tag & 0xffff), put as u32) };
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
            nv_rs_gsp_log(pci, tag, (meta >> 32) as u32, meta as u32);
            nv_rs_gsp_log(
                pci,
                tag + 200,
                (idx << 24) | ((arg0 >> 32) as u32 & 0x00ff_ffff),
                arg0 as u32,
            );
            if qwords > 3 {
                nv_rs_gsp_log(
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
fn send_gmcapi_sync_620<H: GspCallHost>(
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut H,
    scratch: &mut [u8],
    nvdm_buf: &mut [u8],
    command: u32,
    payload: &[u8],
    max_response_size: u32,
    max_polls: u32,
) -> Result<NvStatus, NvStatus> {
    let q_handle = shared.handle;
    let shared_mem = shared.as_mut_slice();
    let seq = queue.send_gmcapi_620(
        shared_mem,
        scratch,
        nvdm_buf,
        host,
        command,
        payload,
        max_response_size,
        || unsafe {
            if !q_handle.is_null() {
                nv_rs_gsp_queue_sync_write(q_handle);
            }
        },
    )?;
    let sync_r = || unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_read(q_handle);
        }
    };
    let sync_w = || unsafe {
        if !q_handle.is_null() {
            nv_rs_gsp_queue_sync_write(q_handle);
        }
    };
    let polls = max_polls.max(1);
    for _ in 0..polls {
        let shared_mem = shared.as_mut_slice();
        match queue.recv_one_620(shared_mem, scratch, host, sync_r, sync_w)? {
            Some((NVDM_TYPE_GMCAPI, nvdm_len)) => {
                let gmc_slice = &scratch
                    [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                if let Ok(hdr) = GmcApiHeader::decode(gmc_slice) {
                    let cid = hdr.command_id();
                    if hdr.is_response() && cid == command && hdr.sequence == seq {
                        return Ok(NvStatus(hdr.param));
                    }
                    if !hdr.is_response() {
                        host.log_gsp(89, 0x6d00_0000 | (cid & 0xffff), hdr.param);
                        let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                        host.handle_gmcapi(cid, body)?;
                    }
                }
            }
            Some((NVDM_TYPE_RM_RPC, nvdm_len)) => {
                if let Ok(rpc) = RpcHeader::decode(
                    &scratch[MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                ) {
                    let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let _ = execute_rpc_sequencer(
                            host,
                            &scratch[MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                        )?;
                    } else {
                        let w0 = if plen >= 4 {
                            rd_u32_le(scratch, MSG_620_RPC_PAYLOAD_OFFSET)
                        } else {
                            plen as u32
                        };
                        host.log_gsp(89, 0xee00_0000 | (rpc.function & 0xffff), w0);
                    }
                }
            }
            Some(_) => {}
            None => host.delay_us(10),
        }
    }
    host.log_gsp(89, 0x6501_0000 | (command & 0xffff), seq as u32);
    Err(NvStatus(0x65))
}

const MAX_GSP_VA_SPACES: usize = 32;
const MAX_GSP_TSGS: usize = 32;
const MAX_GSP_CHANNELS: usize = 64;
const MAX_VRAM_FREE_BLOCKS: usize = 128;
const SPLIT_VAS_SERVER_VA_START: u64 = 0x1_0000_0000;
const SPLIT_VAS_SERVER_VA_SIZE: u64 = 0x2000_0000;
const PRAMIN_WIN_REG: u32 = 0x1700;
const PRAMIN_BASE: u32 = 0x70_0000;
const UFLUSH_FB_FLUSH_REG: u32 = 0x7_0000;
const VF_MMU_INVALIDATE_PDB_REG: u32 = 0x00b8_30a0;
const VF_MMU_INVALIDATE_UPPER_PDB_REG: u32 = 0x00b8_30a4;
const VF_MMU_INVALIDATE_REG: u32 = 0x00b8_30b0;

#[derive(Clone, Copy)]
struct GspVaSpace {
    client: u32,
    handle: u32,
    pde3: u64,
    gfid: u32,
    reserved_va_lo: u64,
    reserved_levels: [(u64, u64, u8); 4],
}

impl GspVaSpace {
    const fn empty() -> Self {
        Self {
            client: 0,
            handle: 0,
            pde3: 0,
            gfid: 0,
            reserved_va_lo: 0,
            reserved_levels: [(0, 0, 0); 4],
        }
    }
}

#[derive(Clone, Copy)]
struct GspTsg {
    client: u32,
    handle: u32,
    grp_id: u32,
    engine_type: u32,
    mthdbuf: [u64; 2],
    mthdbuf_size: u64,
    error_ctx: u32,
    ecc_error_ctx: u32,
}

impl GspTsg {
    const fn empty() -> Self {
        Self {
            client: 0,
            handle: 0,
            grp_id: 0,
            engine_type: 0,
            mthdbuf: [0; 2],
            mthdbuf_size: 0,
            error_ctx: 0,
            ecc_error_ctx: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct GspChannel {
    client: u32,
    handle: u32,
    chid: u32,
    guest_chid: u32,
    runlist_id: u32,
    engine_type: u32,
    internal_grp_id: u32,
    notif_index: u32,
    err_gfid: u32,
    err_has: bool,
    err_is_video: bool,
    err_tok_or_phys: u64,
    err_off: u64,
    err_len: u64,
    inst_vram: u64,
    inst_gpa: u64,
    inst_is_sysmem: bool,
    userd_spa: u64,
    userd_gpa: u64,
    userd_is_sysmem: bool,
    mthdbuf: u64,
    mthdbuf_size: u64,
}

#[derive(Clone, Copy)]
struct GspComputeObj {
    client: u32,
    handle: u32,
    chid: u32,
}

impl GspComputeObj {
    const fn empty() -> Self {
        Self {
            client: 0,
            handle: 0,
            chid: 0,
        }
    }
}

const fn is_compute_class(class: u32) -> bool {
    matches!(
        class,
        0xb0c0
            | 0xb1c0
            | 0xc0c0
            | 0xc1c0
            | 0xc3c0
            | 0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
    )
}

impl GspChannel {
    const fn empty() -> Self {
        Self {
            client: 0,
            handle: 0,
            chid: 0,
            guest_chid: 0,
            runlist_id: 0,
            engine_type: 0,
            internal_grp_id: 0,
            notif_index: 1,
            err_gfid: 0,
            err_has: false,
            err_is_video: false,
            err_tok_or_phys: 0,
            err_off: 0,
            err_len: 0,
            inst_vram: 0,
            inst_gpa: 0,
            inst_is_sysmem: false,
            userd_spa: 0,
            userd_gpa: 0,
            userd_is_sysmem: false,
            mthdbuf: 0,
            mthdbuf_size: 0,
        }
    }
}

const MAX_RM_ENGINE_TYPES: usize = 64;
const RUNLIST_UNSET: u32 = u32::MAX;
const MAX_VF_VMMU_GFIDS: usize = 32;
const REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE: u32 = 0x001f_0000;
const REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE: u32 = 0x001f_4000;
const REG_PFB_PRI_MMU_HYPERVISOR_CTL_TU102: u32 = 0x0010_0ed0;
const REG_PFB_PRI_MMU_VMMU_CFG0_TU102: u32 = 0x0010_0ef8;
const REG_PFB_FBHUB_VMMU_CFG0_TU102: u32 = 0x0000_a0d4;
const REG_PFB_PRI_MMU_HYPERVISOR_CTL_GH100: u32 = 0x001f_a5d0;
const REG_PFB_PRI_MMU_VMMU_CFG0_GH100: u32 = 0x001f_a5f8;
const VMMU_DEFAULT_SEG_BYTES: u64 = 64 * 1024 * 1024;
const PF_CHID_COUNT: u32 = 128;
const VF_CHID_COUNT: u32 = 256;
const NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA10X_OFF: u32 = 0x300;
const NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA100_OFF: u32 = 0x280;

#[inline]
const fn vf_chid_window(gfid: u32) -> (u32, u32) {
    if gfid == 0 {
        (0, PF_CHID_COUNT)
    } else {
        (PF_CHID_COUNT + (gfid - 1) * VF_CHID_COUNT, VF_CHID_COUNT)
    }
}

#[inline]
const fn vmmu_uses_turing_regs(family: ArchFamily) -> bool {
    matches!(
        family,
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada
    )
}

#[inline]
const fn vmmu_hypervisor_ctl_reg(family: ArchFamily) -> u32 {
    if vmmu_uses_turing_regs(family) {
        REG_PFB_PRI_MMU_HYPERVISOR_CTL_TU102
    } else {
        REG_PFB_PRI_MMU_HYPERVISOR_CTL_GH100
    }
}

#[inline]
const fn vmmu_cfg0_reg(family: ArchFamily) -> u32 {
    if vmmu_uses_turing_regs(family) {
        REG_PFB_PRI_MMU_VMMU_CFG0_TU102
    } else {
        REG_PFB_PRI_MMU_VMMU_CFG0_GH100
    }
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VfVmmuSlot {
    active: bool,
    plugin_bootloaded: bool,
    base: u64,
    bytes: u64,
    seg_sz: u64,
    start_seg: u32,
    n_segs: u32,
    zombie_subctx_pdb: u64,
    zombie_subctx_size: u64,
}

impl VfVmmuSlot {
    const fn empty() -> Self {
        Self {
            active: false,
            plugin_bootloaded: false,
            base: 0,
            bytes: 0,
            seg_sz: 0,
            start_seg: 0,
            n_segs: 0,
            zombie_subctx_pdb: 0,
            zombie_subctx_size: 0,
        }
    }
}

/// Persistent live GSP-RM RPC session for one Turing–Blackwell GPU.
/// Exposed `pub` so Phase 3 vGPU mediators can forward guest RM RPCs onto the host GSP session.
pub struct LiveGspSession {
    pub active: bool,
    pub gpu_id: u32,
    pub pci: *mut c_void,
    pub family: ArchFamily,
    pub abi: GspAbiVersion,
    pub queue: SysmemGspQueue,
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
    booter_unload_dma: Option<DmaBuffer>,
    booter_unload_params: Option<HsFalconExecParams>,
    pub has_static_info: bool,
    pub static_info: GspStaticInfo,
    pub static_info_620: R620GspStaticConfig,
    registered_clients: [u32; MAX_GSP_CLIENTS],
    vram_floor: u64,
    vram_cursor: u64,
    vram_free_blocks: [(u64, u64); MAX_VRAM_FREE_BLOCKS],
    bar1_identity_base: u64,
    vf_vmmu_provisioned: u32,
    vf_vmmu_base: u64,
    vf_vmmu_slots: [VfVmmuSlot; MAX_VF_VMMU_GFIDS],
    fault_mthdbuf_size: u32,
    va_spaces: [GspVaSpace; MAX_GSP_VA_SPACES],
    device_default_vas: [GspVaSpace; MAX_GSP_VA_SPACES],
    vf_devices: [(u32, u32); MAX_GSP_CLIENTS],
    tsgs: [GspTsg; MAX_GSP_TSGS],
    channels: [GspChannel; MAX_GSP_CHANNELS],
    compute_objs: [GspComputeObj; MAX_GSP_CHANNELS],
    engine_runlists: [u32; MAX_RM_ENGINE_TYPES],
    runlist_pri_bases: [u32; 16],
    chram_pri_bases: [u32; 16],
    engine_runlists_loaded: bool,
}

impl LiveGspSession {
    const fn empty() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pci: ptr::null_mut(),
            family: ArchFamily::Ampere,
            abi: DEFAULT_GSP_ABI,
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
            booter_unload_dma: None,
            booter_unload_params: None,
            has_static_info: false,
            static_info: GspStaticInfo::empty(),
            static_info_620: R620GspStaticConfig::empty(),
            registered_clients: [0; MAX_GSP_CLIENTS],
            vram_floor: 0,
            vram_cursor: 0,
            vram_free_blocks: [(0, 0); MAX_VRAM_FREE_BLOCKS],
            bar1_identity_base: 0,
            vf_vmmu_provisioned: 0,
            vf_vmmu_base: 0,
            vf_vmmu_slots: [VfVmmuSlot::empty(); MAX_VF_VMMU_GFIDS],
            fault_mthdbuf_size: 0,
            va_spaces: [GspVaSpace::empty(); MAX_GSP_VA_SPACES],
            device_default_vas: [GspVaSpace::empty(); MAX_GSP_VA_SPACES],
            vf_devices: [(0, 0); MAX_GSP_CLIENTS],
            tsgs: [GspTsg::empty(); MAX_GSP_TSGS],
            channels: [GspChannel::empty(); MAX_GSP_CHANNELS],
            compute_objs: [GspComputeObj::empty(); MAX_GSP_CHANNELS],
            engine_runlists: [RUNLIST_UNSET; MAX_RM_ENGINE_TYPES],
            runlist_pri_bases: [0; 16],
            chram_pri_bases: [0; 16],
            engine_runlists_loaded: false,
        }
    }

    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        let size = (bytes.max(0x1000) + 0xfff) & !0xfff;
        for slot in self.vram_free_blocks.iter_mut() {
            let (base, len) = *slot;
            if len >= size && (base & (align - 1)) == 0 {
                if len == size {
                    *slot = (0, 0);
                } else {
                    *slot = (base + size, len - size);
                }
                return Some(base);
            }
        }
        let next = self.vram_cursor.checked_sub(size)? & !(align - 1);
        if next < self.vram_floor || self.vram_floor == 0 {
            return None;
        }
        self.vram_cursor = next;
        Some(next)
    }

    fn free_vram(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 || addr < self.vram_floor {
            return;
        }
        let size = (bytes + 0xfff) & !0xfff;
        if addr == self.vram_cursor {
            self.vram_cursor = self.vram_cursor.saturating_add(size);
            return;
        }
        for slot in self.vram_free_blocks.iter_mut() {
            if slot.1 != 0 {
                if slot.0 + slot.1 == addr {
                    slot.1 += size;
                    return;
                }
                if addr + size == slot.0 {
                    slot.0 = addr;
                    slot.1 += size;
                    return;
                }
            }
        }
        for slot in self.vram_free_blocks.iter_mut() {
            if slot.1 == 0 {
                *slot = (addr, size);
                return;
            }
        }
    }

    fn usable_video_base(&self) -> u64 {
        let n = (self.static_info_620.fb_region_count as usize)
            .min(self.static_info_620.fb_regions.len());
        let mut best = (0u64, 0u64);
        for r in &self.static_info_620.fb_regions[..n] {
            if r.reserved == 0 && r.limit > r.base {
                let r_end = r.limit.saturating_add(1);
                if r_end.saturating_sub(r.base) > best.1.saturating_sub(best.0) {
                    best = (r.base, r_end);
                }
            }
        }
        if best.1 > best.0 + 0x500_0000 {
            best.0
        } else {
            0
        }
    }

    fn vf_vmmu_spa_for_gpa(&self, gfid: u32, gpa: u64) -> Option<u64> {
        if gfid == 0 || (gfid as usize) >= MAX_VF_VMMU_GFIDS {
            return None;
        }
        let slot = self.vf_vmmu_slots[gfid as usize];
        if slot.active && gpa < slot.bytes {
            slot.base.checked_add(gpa)
        } else {
            None
        }
    }

    fn lowest_active_vf_base(&self) -> Option<u64> {
        let mut min_base: Option<u64> = None;
        for slot in self.vf_vmmu_slots.iter() {
            if slot.active {
                min_base = Some(match min_base {
                    Some(cur) => cur.min(slot.base),
                    None => slot.base,
                });
            }
        }
        min_base
    }
    fn record_va_space(&mut self, client: u32, handle: u32, pde3: u64) {
        self.record_va_space_reserved(client, handle, 0, pde3, 0, [(0, 0, 0); 4]);
    }

    fn record_va_space_reserved(
        &mut self,
        client: u32,
        handle: u32,
        gfid: u32,
        pde3: u64,
        reserved_va_lo: u64,
        reserved_levels: [(u64, u64, u8); 4],
    ) {
        if client == 0 || handle == 0 || pde3 == 0 {
            return;
        }
        for s in self.va_spaces.iter_mut() {
            if s.client == client && s.handle == handle {
                s.pde3 = pde3;
                s.gfid = gfid;
                s.reserved_va_lo = reserved_va_lo;
                s.reserved_levels = reserved_levels;
                return;
            }
        }
        for s in self.va_spaces.iter_mut() {
            if s.client == 0 {
                *s = GspVaSpace {
                    client,
                    handle,
                    pde3,
                    gfid,
                    reserved_va_lo,
                    reserved_levels,
                };
                return;
            }
        }
    }

    fn find_va_space_pdb(&self, client: u32, handle: u32) -> Option<u64> {
        self.va_spaces
            .iter()
            .find(|s| s.client == client && s.handle == handle && s.pde3 != 0)
            .map(|s| s.pde3)
    }

    fn record_device_default_vas(&mut self, client: u32, device: u32, pde3: u64) {
        self.record_device_default_vas_reserved(client, device, 0, pde3, 0, [(0, 0, 0); 4]);
    }

    fn record_device_default_vas_reserved(
        &mut self,
        client: u32,
        device: u32,
        gfid: u32,
        pde3: u64,
        reserved_va_lo: u64,
        reserved_levels: [(u64, u64, u8); 4],
    ) {
        if client == 0 || device == 0 || pde3 == 0 {
            return;
        }
        for s in self.device_default_vas.iter_mut() {
            if s.client == client && s.handle == device {
                s.pde3 = pde3;
                s.gfid = gfid;
                s.reserved_va_lo = reserved_va_lo;
                s.reserved_levels = reserved_levels;
                return;
            }
        }
        for s in self.device_default_vas.iter_mut() {
            if s.client == 0 {
                *s = GspVaSpace {
                    client,
                    handle: device,
                    pde3,
                    gfid,
                    reserved_va_lo,
                    reserved_levels,
                };
                return;
            }
        }
    }

    fn find_device_default_vas_pdb(&self, client: u32, device: u32) -> Option<u64> {
        self.device_default_vas
            .iter()
            .find(|s| s.client == client && (device == 0 || s.handle == device) && s.pde3 != 0)
            .map(|s| s.pde3)
    }

    fn find_vf_vas_by_pde3(&self, gfid: u32, pde3: u64) -> Option<(u64, [(u64, u64, u8); 4])> {
        if gfid == 0 || pde3 == 0 {
            return None;
        }
        self.va_spaces
            .iter()
            .chain(self.device_default_vas.iter())
            .find(|s| s.client != 0 && s.gfid == gfid && s.pde3 == pde3)
            .map(|s| (s.reserved_va_lo, s.reserved_levels))
    }

    fn record_vf_device(&mut self, client: u32, device: u32) {
        if client == 0 || device == 0 {
            return;
        }
        for slot in self.vf_devices.iter_mut() {
            if slot.0 == client {
                slot.1 = device;
                return;
            }
        }
        for slot in self.vf_devices.iter_mut() {
            if slot.0 == 0 {
                *slot = (client, device);
                return;
            }
        }
    }

    fn find_vf_device(&self, client: u32) -> Option<u32> {
        self.vf_devices
            .iter()
            .find(|&&(c, d)| c == client && d != 0)
            .map(|&(_, d)| d)
    }

    fn next_grp_id(&self) -> Option<u32> {
        // Skip id 0 (`KFIFO_NUM_GSP_RESERVED_TSGS = 1`).
        for id in 1..1024u32 {
            let used_tsg = self.tsgs.iter().any(|t| t.client != 0 && t.grp_id == id);
            let used_bare = self
                .channels
                .iter()
                .any(|c| c.client != 0 && c.internal_grp_id == id);
            if !used_tsg && !used_bare {
                return Some(id);
            }
        }
        None
    }

    fn record_tsg(&mut self, tsg: GspTsg) {
        for slot in self.tsgs.iter_mut() {
            if slot.client == tsg.client && slot.handle == tsg.handle {
                *slot = tsg;
                return;
            }
        }
        for slot in self.tsgs.iter_mut() {
            if slot.client == 0 {
                *slot = tsg;
                return;
            }
        }
    }

    fn find_tsg(&self, client: u32, handle: u32) -> Option<GspTsg> {
        self.tsgs
            .iter()
            .find(|t| t.client == client && t.handle == handle)
            .copied()
    }

    fn next_chid_in_range(&self, client: u32, start: u32, end: u32) -> Option<u32> {
        let mut id = start;
        while id < end {
            let blk = id / 8;
            let conflict = self
                .channels
                .iter()
                .any(|c| c.client != 0 && c.client != client && (c.chid / 8) == blk);
            if conflict {
                id = (blk + 1) * 8;
                continue;
            }
            if !self.channels.iter().any(|c| c.client != 0 && c.chid == id) {
                return Some(id);
            }
            id += 1;
        }
        None
    }

    fn next_chid(&self, client: u32) -> Option<u32> {
        // Skip ChID 0 (`KFIFO_NUM_GSP_RESERVED_CHANNELS = 1`).
        self.next_chid_in_range(client, 1, PF_CHID_COUNT)
    }

    fn record_channel(&mut self, ch: GspChannel) {
        for slot in self.channels.iter_mut() {
            if slot.client == ch.client && slot.handle == ch.handle {
                *slot = ch;
                return;
            }
        }
        for slot in self.channels.iter_mut() {
            if slot.client == 0 {
                *slot = ch;
                return;
            }
        }
    }

    fn find_channel_mut(&mut self, client: u32, handle: u32) -> Option<&mut GspChannel> {
        self.channels
            .iter_mut()
            .find(|c| c.client == client && c.handle == handle)
    }

    fn find_channel_by_chid(&self, chid: u32) -> Option<GspChannel> {
        self.channels
            .iter()
            .find(|c| c.client != 0 && c.chid == chid)
            .copied()
    }

    fn record_compute_obj(&mut self, client: u32, handle: u32, chid: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        for slot in self.compute_objs.iter_mut() {
            if slot.client == client && slot.handle == handle {
                slot.chid = chid;
                return;
            }
        }
        for slot in self.compute_objs.iter_mut() {
            if slot.client == 0 {
                *slot = GspComputeObj {
                    client,
                    handle,
                    chid,
                };
                return;
            }
        }
    }

    fn find_compute_obj_chid(&self, client: u32, handle: u32) -> Option<u32> {
        self.compute_objs
            .iter()
            .find(|o| o.client == client && o.handle == handle)
            .map(|o| o.chid)
    }

    fn remove_object_tracking(&mut self, client: u32, object: u32) {
        for s in self.va_spaces.iter_mut() {
            if s.client == client && s.handle == object {
                *s = GspVaSpace::empty();
            }
        }
        for s in self.device_default_vas.iter_mut() {
            if s.client == client && s.handle == object {
                *s = GspVaSpace::empty();
            }
        }
        for d in self.vf_devices.iter_mut() {
            if d.0 == client && d.1 == object {
                *d = (0, 0);
            }
        }
        let mut freed_tsg = ([0u64; 2], 0u64);
        for t in self.tsgs.iter_mut() {
            if t.client == client && t.handle == object {
                freed_tsg = (t.mthdbuf, t.mthdbuf_size);
                *t = GspTsg::empty();
            }
        }
        if freed_tsg.1 != 0 {
            self.free_vram(freed_tsg.0[0], freed_tsg.1);
            self.free_vram(freed_tsg.0[1], freed_tsg.1);
        }
        let mut freed_ch = (0u64, 0u64, 0u64);
        for c in self.channels.iter_mut() {
            if c.client == client && c.handle == object {
                freed_ch = (c.inst_vram, c.mthdbuf, c.mthdbuf_size);
                *c = GspChannel::empty();
            }
        }
        if freed_ch.0 != 0 {
            self.free_vram(freed_ch.0, 0x1000);
        }
        if freed_ch.1 != 0 && freed_ch.2 != 0 {
            self.free_vram(freed_ch.1, freed_ch.2);
        }
        for o in self.compute_objs.iter_mut() {
            if o.client == client && o.handle == object {
                *o = GspComputeObj::empty();
            }
        }
    }

    fn purge_client_tracking(&mut self, client: u32) {
        for s in self.va_spaces.iter_mut() {
            if s.client == client {
                *s = GspVaSpace::empty();
            }
        }
        for s in self.device_default_vas.iter_mut() {
            if s.client == client {
                *s = GspVaSpace::empty();
            }
        }
        for d in self.vf_devices.iter_mut() {
            if d.0 == client {
                *d = (0, 0);
            }
        }
        for idx in 0..self.tsgs.len() {
            if self.tsgs[idx].client == client {
                let (mb, sz) = (self.tsgs[idx].mthdbuf, self.tsgs[idx].mthdbuf_size);
                self.tsgs[idx] = GspTsg::empty();
                if sz != 0 {
                    self.free_vram(mb[0], sz);
                    self.free_vram(mb[1], sz);
                }
            }
        }
        for idx in 0..self.channels.len() {
            if self.channels[idx].client == client {
                let (inst, mb, sz) = (
                    self.channels[idx].inst_vram,
                    self.channels[idx].mthdbuf,
                    self.channels[idx].mthdbuf_size,
                );
                self.channels[idx] = GspChannel::empty();
                if inst != 0 {
                    self.free_vram(inst, 0x1000);
                }
                if mb != 0 && sz != 0 {
                    self.free_vram(mb, sz);
                }
            }
        }
        for o in self.compute_objs.iter_mut() {
            if o.client == client {
                *o = GspComputeObj::empty();
            }
        }
    }

    fn has_client(&self, client: u32) -> bool {
        client != 0 && self.registered_clients.contains(&client)
    }

    fn record_client(&mut self, client: u32) {
        if client == 0 || self.has_client(client) {
            return;
        }
        for slot in self.registered_clients.iter_mut() {
            if *slot == 0 {
                *slot = client;
                return;
            }
        }
    }

    fn remove_client(&mut self, client: u32) -> bool {
        if client == 0 {
            return false;
        }
        let mut found = false;
        for slot in self.registered_clients.iter_mut() {
            if *slot == client {
                *slot = 0;
                found = true;
            }
        }
        found
    }

    #[inline(never)]
    fn ensure_client_registered(
        &mut self,
        client: u32,
        host: &mut GspPciHost,
        ws: &mut GspWorkspace,
    ) -> Result<(), NvStatus> {
        const NV0000_ALLOC_PARAMS_BYTES: usize = 0x78;
        const TOTAL_BYTES: usize = RM_ALLOC_HEADER_BYTES + NV0000_ALLOC_PARAMS_BYTES;
        if client == 0 || self.has_client(client) {
            return Ok(());
        }
        if TOTAL_BYTES > ws.tx_payload.len() || TOTAL_BYTES > ws.rx_payload.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut ws.tx_payload[..TOTAL_BYTES]);
        wr_u32_le(&mut ws.tx_payload, 0x00, client);
        wr_u32_le(&mut ws.tx_payload, 0x04, 0);
        wr_u32_le(&mut ws.tx_payload, 0x08, 0);
        wr_u32_le(&mut ws.tx_payload, 0x0c, 0);
        wr_u32_le(&mut ws.tx_payload, 0x10, 0);
        wr_u32_le(&mut ws.tx_payload, 0x14, NV0000_ALLOC_PARAMS_BYTES as u32);
        wr_u32_le(&mut ws.tx_payload, RM_ALLOC_HEADER_BYTES, client);
        wr_u32_le(
            &mut ws.tx_payload,
            RM_ALLOC_HEADER_BYTES + 0x04,
            0xffff_ffff,
        );
        let (rpc_st, rx_len) = match sysmem_rpc_call(
            self.abi,
            &mut self.queue,
            &mut self.shared,
            host,
            &mut ws.scratch,
            &mut ws.nvdm_buf,
            func::GSP_RM_ALLOC,
            &ws.tx_payload[..TOTAL_BYTES],
            &mut ws.rx_payload,
            TOTAL_BYTES,
            GSP_RPC_POLL_ITERS,
        ) {
            Ok(v) => v,
            Err(e) => {
                if e == NvStatus(0x65) {
                    dump_gsp_timeout_once(self, host, ws);
                }
                return Err(e);
            }
        };
        if rpc_st != NvStatus::OK {
            return Err(rpc_st);
        }
        if rx_len >= RM_ALLOC_HEADER_BYTES {
            let hdr_st = NvStatus(rd_u32_le(&ws.rx_payload, 0x10));
            if hdr_st != NvStatus::OK {
                return Err(hdr_st);
            }
        }
        self.record_client(client);
        Ok(())
    }

    #[inline(never)]
    fn free_client_if_registered(&mut self, client: u32) {
        if !self.active
            || self.pci.is_null()
            || self.workspace.is_null()
            || !self.remove_client(client)
        {
            return;
        }
        let ws = unsafe { &mut *self.workspace };
        let mut host = GspPciHost::with_ws(self.pci, ws);
        // Preempt any live TSGs owned by this client (`NVA06C_CTRL_CMD_PREEMPT`,
        // `bWait=1`, `bManualTimeout=1`, `timeoutUs=500_000`) before freeing the
        // client and unmapping IOMMU DMA pages in `close_full`.
        let mut tsg_handles = [0u32; MAX_GSP_TSGS];
        let mut tsg_count = 0usize;
        for t in self.tsgs.iter() {
            if t.client == client && t.handle != 0 && tsg_count < tsg_handles.len() {
                tsg_handles[tsg_count] = t.handle;
                tsg_count += 1;
            }
        }
        for &h_tsg in &tsg_handles[..tsg_count] {
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + 8]);
            ws.tx_payload[base] = 1; // bWait
            ws.tx_payload[base + 1] = 1; // bManualTimeout
            wr_u32_le(&mut ws.tx_payload, base + 4, 500_000);
            let _ = send_gsp_rm_control_in_ws(self, &mut host, ws, client, h_tsg, 0xa06c_0105, 8);
        }
        let payload = FreePayload {
            client,
            parent: 0,
            object: client,
            status: 0,
        };
        if let Ok(n) = payload.encode(&mut ws.tx_payload) {
            let st = sysmem_rpc_call(
                self.abi,
                &mut self.queue,
                &mut self.shared,
                &mut host,
                &mut ws.scratch,
                &mut ws.nvdm_buf,
                func::FREE,
                &ws.tx_payload[..n],
                &mut ws.rx_payload,
                FREE_PAYLOAD_BYTES,
                GSP_RPC_POLL_ITERS,
            )
            .map(|(s, _)| s)
            .unwrap_or_else(|e| e);
            if st != NvStatus::OK {
                unsafe { nv_rs_gsp_log(self.pci, 93, client, st.0) };
            }
        }
        host_flush_bus(&mut host);
        host_flush_tlb_ga102_all(&mut host);
        self.purge_client_tracking(client);
    }

    /// Forwards a raw RM RPC (`NVDM_TYPE_RM_RPC`) on this live session (used by host & Phase 3 vGPU).
    #[inline(never)]
    pub fn forward_raw_rpc(
        &mut self,
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
    ) -> Result<(NvStatus, usize), NvStatus> {
        if !self.active || self.pci.is_null() || self.workspace.is_null() {
            return Err(nv_rs_core::rmapi::status::INVALID_STATE);
        }
        let ws = unsafe { &mut *self.workspace };
        let mut host = GspPciHost::with_ws(self.pci, ws);
        sysmem_rpc_call(
            self.abi,
            &mut self.queue,
            &mut self.shared,
            &mut host,
            &mut ws.scratch,
            &mut ws.nvdm_buf,
            function,
            tx_payload,
            rx_out,
            rx_out.len(),
            GSP_RPC_POLL_ITERS,
        )
    }

    #[inline(never)]
    fn teardown(&mut self) {
        self.vf_vmmu_provisioned = 0;
        self.vf_vmmu_base = 0;
        for slot in self.vf_vmmu_slots.iter_mut() {
            *slot = VfVmmuSlot::empty();
        }
        if self.active && !self.pci.is_null() && !self.workspace.is_null() {
            let ws = unsafe { &mut *self.workspace };
            let mut host = GspPciHost::with_ws(self.pci, ws);
            let note_val = match self.abi {
                GspAbiVersion::R620 => {
                    // Exact 620.73.04 `kgspUnloadRm_IMPL`: fire-and-forget `GMCAPI_CMD_GSP_SUSPEND` (0x0001_0004)
                    // with 8-byte `GmcApiGspSuspendParams { flags = 0 }`.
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
                        || unsafe {
                            if !q_handle.is_null() {
                                nv_rs_gsp_queue_sync_write(q_handle);
                            }
                        },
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
            unsafe {
                nv_rs_bringup_note(self.pci, NOTE_GSP_UNLOAD, note_val);
                nv_rs_gsp_log(self.pci, 90, note_val, 0);
            }

            // Wait for `NV_PGSP_FALCON_MAILBOX0 & 0x8000_0000 != 0` (`_kgspIsProcessorSuspended`),
            // draining any pending status queue events (`kgspWaitForProcessorSuspend_TU102(..., NV_TRUE)`).
            let q_handle = self.shared.handle;
            for _ in 0..200_000u32 {
                if self.abi == GspAbiVersion::R620 {
                    let _ = self.queue.recv_one_620(
                        self.shared.as_mut_slice(),
                        &mut ws.scratch,
                        &mut host,
                        || unsafe {
                            if !q_handle.is_null() {
                                nv_rs_gsp_queue_sync_read(q_handle);
                            }
                        },
                        || unsafe {
                            if !q_handle.is_null() {
                                nv_rs_gsp_queue_sync_write(q_handle);
                            }
                        },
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

            // Exact `kgspTeardown_TU102`: `reset_falcon(GSP)` -> `FWSEC-SB` (`0x19`) ->
            // SEC2 `BooterUnload` (`0xff/0xff`) -> verify `WPR2_ADDR_HI[31:4] == 0`.
            if let Some(params) = self.booter_unload_params {
                let _ =
                    reset_falcon_ga102(&mut host, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                if let Some(dma) = self.dma.as_mut() {
                    let _ = run_fwsec_sb_ga102(self.pci, dma, &mut host);
                }
                let res = execute_hs_falcon_ga102(
                    &mut host,
                    FalconRegs::GA102_SEC2,
                    &params,
                    |us| unsafe { nv_rs_os_busy_us(us) },
                );
                let (mb0, mb1) = match res {
                    Ok(o) => (o.mailbox0, o.mailbox1),
                    Err(e) => (0x8000_0000 | e.0, 0),
                };
                let whi_after = host
                    .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
                    .unwrap_or(0);
                unsafe {
                    nv_rs_gsp_log(self.pci, 91, mb0, mb1);
                    nv_rs_gsp_log(self.pci, 92, whi_after >> 4, 0);
                };
            }
        }
        self.shared.free_now();
        if let Some(mut dma) = self.dma.take() {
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
            let _ = dma.close_in_place();
        }
        drop(self.ucodes_radix3.take());
        drop(self.fw_radix3.take());
        if !self.pci.is_null() {
            let _ = unsafe { nv_rs_pci_bus_master(self.pci, false) };
        }
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        self.booter_unload_params = None;
        self.has_static_info = false;
        let mut idx = 0usize;
        while idx < self.registered_clients.len() {
            self.registered_clients[idx] = core::hint::black_box(0);
            idx += 1;
        }
        self.vram_floor = core::hint::black_box(0);
        self.vram_cursor = core::hint::black_box(0);
        idx = 0;
        while idx < self.vram_free_blocks.len() {
            self.vram_free_blocks[idx].0 = core::hint::black_box(0);
            self.vram_free_blocks[idx].1 = core::hint::black_box(0);
            idx += 1;
        }
        self.bar1_identity_base = core::hint::black_box(0);
        self.fault_mthdbuf_size = core::hint::black_box(0);
        idx = 0;
        while idx < self.va_spaces.len() {
            self.va_spaces[idx].client = core::hint::black_box(0);
            self.va_spaces[idx].handle = core::hint::black_box(0);
            self.va_spaces[idx].pde3 = core::hint::black_box(0);
            self.va_spaces[idx].gfid = core::hint::black_box(0);
            self.va_spaces[idx].reserved_va_lo = core::hint::black_box(0);
            let mut l = 0usize;
            while l < 4 {
                self.va_spaces[idx].reserved_levels[l].0 = core::hint::black_box(0);
                self.va_spaces[idx].reserved_levels[l].1 = core::hint::black_box(0);
                self.va_spaces[idx].reserved_levels[l].2 = core::hint::black_box(0);
                l += 1;
            }
            idx += 1;
        }
        idx = 0;
        while idx < self.device_default_vas.len() {
            self.device_default_vas[idx].client = core::hint::black_box(0);
            self.device_default_vas[idx].handle = core::hint::black_box(0);
            self.device_default_vas[idx].pde3 = core::hint::black_box(0);
            self.device_default_vas[idx].gfid = core::hint::black_box(0);
            self.device_default_vas[idx].reserved_va_lo = core::hint::black_box(0);
            let mut l = 0usize;
            while l < 4 {
                self.device_default_vas[idx].reserved_levels[l].0 = core::hint::black_box(0);
                self.device_default_vas[idx].reserved_levels[l].1 = core::hint::black_box(0);
                self.device_default_vas[idx].reserved_levels[l].2 = core::hint::black_box(0);
                l += 1;
            }
            idx += 1;
        }
        idx = 0;
        while idx < self.tsgs.len() {
            self.tsgs[idx].client = core::hint::black_box(0);
            self.tsgs[idx].handle = core::hint::black_box(0);
            self.tsgs[idx].grp_id = core::hint::black_box(0);
            self.tsgs[idx].engine_type = core::hint::black_box(0);
            self.tsgs[idx].mthdbuf[0] = core::hint::black_box(0);
            self.tsgs[idx].mthdbuf[1] = core::hint::black_box(0);
            self.tsgs[idx].mthdbuf_size = core::hint::black_box(0);
            self.tsgs[idx].error_ctx = core::hint::black_box(0);
            self.tsgs[idx].ecc_error_ctx = core::hint::black_box(0);
            idx += 1;
        }
        idx = 0;
        while idx < self.channels.len() {
            self.channels[idx].client = core::hint::black_box(0);
            self.channels[idx].handle = core::hint::black_box(0);
            self.channels[idx].chid = core::hint::black_box(0);
            self.channels[idx].engine_type = core::hint::black_box(0);
            self.channels[idx].internal_grp_id = core::hint::black_box(0);
            self.channels[idx].notif_index = core::hint::black_box(1);
            self.channels[idx].err_has = core::hint::black_box(false);
            self.channels[idx].err_is_video = core::hint::black_box(false);
            self.channels[idx].err_tok_or_phys = core::hint::black_box(0);
            self.channels[idx].err_off = core::hint::black_box(0);
            self.channels[idx].err_len = core::hint::black_box(0);
            idx += 1;
        }
        idx = 0;
        while idx < self.compute_objs.len() {
            self.compute_objs[idx].client = core::hint::black_box(0);
            self.compute_objs[idx].handle = core::hint::black_box(0);
            self.compute_objs[idx].chid = core::hint::black_box(0);
            idx += 1;
        }
        idx = 0;
        while idx < self.engine_runlists.len() {
            self.engine_runlists[idx] = core::hint::black_box(RUNLIST_UNSET);
            idx += 1;
        }
        self.engine_runlists_loaded = core::hint::black_box(false);
        self.active = false;
        self.gpu_id = 0;
        self.pci = ptr::null_mut();
    }
}

#[inline(never)]
fn host_pramin_write32(host: &mut GspPciHost, phys: u64, val: u32) {
    let saved = host.read32(PRAMIN_WIN_REG).unwrap_or(0);
    let _ = host.write32(PRAMIN_WIN_REG, (phys >> 16) as u32);
    let _ = host.write32(PRAMIN_BASE + (phys as u32 & 0xffff), val);
    let _ = host.write32(PRAMIN_WIN_REG, saved);
}

#[inline(never)]
fn host_pramin_read32(host: &mut GspPciHost, phys: u64) -> u32 {
    let saved = host.read32(PRAMIN_WIN_REG).unwrap_or(0);
    let _ = host.write32(PRAMIN_WIN_REG, (phys >> 16) as u32);
    let val = host
        .read32(PRAMIN_BASE + (phys as u32 & 0xffff))
        .unwrap_or(0);
    let _ = host.write32(PRAMIN_WIN_REG, saved);
    val
}

#[inline(never)]
fn host_pramin_read64(host: &mut GspPciHost, phys: u64) -> u64 {
    let lo = host_pramin_read32(host, phys);
    let hi = host_pramin_read32(host, phys + 4);
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline(never)]
fn host_pramin_write64(host: &mut GspPciHost, phys: u64, val: u64) {
    host_pramin_write32(host, phys, val as u32);
    host_pramin_write32(host, phys + 4, (val >> 32) as u32);
}

#[inline(never)]
fn host_pramin_zero(host: &mut GspPciHost, phys: u64, bytes: u64) {
    let saved = host.read32(PRAMIN_WIN_REG).unwrap_or(0);
    let mut off = 0u64;
    let mut cur_win = u32::MAX;
    while off < bytes {
        let addr = phys + off;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            let _ = host.write32(PRAMIN_WIN_REG, win);
            cur_win = win;
        }
        let _ = host.write32(PRAMIN_BASE + (addr as u32 & 0xffff), 0);
        off += 4;
    }
    let _ = host.write32(PRAMIN_WIN_REG, saved);
}

#[inline(never)]
fn host_flush_bus(host: &mut GspPciHost) {
    let _ = host.write32(0x7_0010, 1);
    for _ in 0..10_000 {
        if host.read32(0x7_0010).unwrap_or(0) & 3 == 0 {
            break;
        }
    }
    let _ = host.write32(0x7_0004, 1);
    for _ in 0..10_000 {
        if host.read32(0x7_0004).unwrap_or(0) & 3 == 0 {
            break;
        }
    }
    let _ = host.write32(UFLUSH_FB_FLUSH_REG, 1);
    for _ in 0..10_000 {
        if host.read32(UFLUSH_FB_FLUSH_REG).unwrap_or(0) & 3 == 0 {
            break;
        }
    }
}

#[inline(never)]
fn host_flush_tlb_ga102_all(host: &mut GspPciHost) {
    for reg in [0x0010_0cbc_u32, VF_MMU_INVALIDATE_REG] {
        for _ in 0..10_000 {
            if host.read32(reg).unwrap_or(0) & 0x8000_0000 == 0 {
                break;
            }
        }
        // TRIGGER(31) | ACK_GLOBALLY(8:7=1) | SYS_MEMBAR(6=1) | ALL_PDB(1=1) | ALL_VA(0=1)
        let _ = host.write32(reg, 0x8000_00c3);
        for _ in 0..10_000 {
            if host.read32(reg).unwrap_or(0) & 0x8000_0000 == 0 {
                break;
            }
        }
    }
}

#[inline(never)]
fn host_flush_tlb_ga102(host: &mut GspPciHost, pde3: u64) {
    if pde3 == 0 {
        return;
    }
    let pdb_lo = (((pde3 >> 12) as u32) & 0x0fff_ffff) << 4;
    let pdb_hi = ((pde3 >> 40) & 0xf_ffff) as u32;
    for (pdb_reg, upper_reg, inv_reg) in [
        (0x0010_0cb8_u32, 0x0010_0cec_u32, 0x0010_0cbc_u32),
        (
            VF_MMU_INVALIDATE_PDB_REG,
            VF_MMU_INVALIDATE_UPPER_PDB_REG,
            VF_MMU_INVALIDATE_REG,
        ),
    ] {
        for _ in 0..10_000 {
            if host.read32(inv_reg).unwrap_or(0) & 0x8000_0000 == 0 {
                break;
            }
        }
        let _ = host.write32(pdb_reg, pdb_lo);
        let _ = host.write32(upper_reg, pdb_hi);
        // TRIGGER(31) | ACK_GLOBALLY(8:7=1) | SYS_MEMBAR(6=1) | ALL_VA(0=1)
        let _ = host.write32(inv_reg, 0x8000_00c1);
        for _ in 0..10_000 {
            if host.read32(inv_reg).unwrap_or(0) & 0x8000_0000 == 0 {
                break;
            }
        }
    }
}

struct SessionV2Host<'a> {
    session: &'a mut LiveGspSession,
    host: GspPciHost,
    gpu_id: u32,
    os_token: u64,
}

impl nv_rs_core::mmu::v2_map::V2TableHost for SessionV2Host<'_> {
    fn read32(&mut self, phys: u64) -> u32 {
        host_pramin_read32(&mut self.host, phys)
    }

    fn write32(&mut self, phys: u64, val: u32) {
        host_pramin_write32(&mut self.host, phys, val);
    }

    fn zero(&mut self, phys: u64, bytes: u64) {
        host_pramin_zero(&mut self.host, phys, bytes);
    }

    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        self.session.alloc_vram(bytes, align)
    }

    fn sysmem_dma(&mut self, page_index: u64) -> Option<u64> {
        let mut phys = 0u64;
        #[cfg(not(nv_rs_edu_guest))]
        let st =
            unsafe { nv_rs_rmapi_os_page_dma(self.gpu_id, self.os_token, page_index, &mut phys) };
        #[cfg(nv_rs_edu_guest)]
        let st = {
            let _ = page_index;
            1u32
        };
        (st == 0).then_some(phys)
    }

    fn flush_and_invalidate(&mut self, pde3: u64) {
        host_flush_bus(&mut self.host);
        host_flush_tlb_ga102(&mut self.host, pde3);
    }
}

#[inline(never)]
pub(crate) fn allocated_vaspace_pdb(gpu_id: u32, client: u32, handle: u32) -> Option<u64> {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = if gpu_id == 0 {
        pool.sessions.iter().find(|s| s.active)
    } else {
        pool.sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id)
    }?;
    session.find_va_space_pdb(client, handle)
}

#[inline(never)]
pub(crate) fn allocated_device_default_pdb(gpu_id: u32, client: u32, device: u32) -> Option<u64> {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = if gpu_id == 0 {
        pool.sessions.iter().find(|s| s.active)
    } else {
        pool.sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id)
    }?;
    session.find_device_default_vas_pdb(client, device)
}

#[inline(never)]
pub(crate) fn find_compute_object_chid(
    gpu_id: u32,
    client: u32,
    handle: u32,
) -> Option<(u32, u32)> {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = if gpu_id == 0 {
        pool.sessions.iter().find(|s| s.active)
    } else {
        pool.sessions
            .iter()
            .find(|s| s.active && s.gpu_id == gpu_id)
    }?;
    session
        .find_compute_obj_chid(client, handle)
        .map(|chid| (session.gpu_id, chid))
}

#[inline(never)]
pub(crate) fn gsp_bar1_identity_base(gpu_id: u32) -> u64 {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter()
        .find(|s| s.active && (gpu_id == 0 || s.gpu_id == gpu_id))
    else {
        return 0;
    };
    session.bar1_identity_base
}

#[inline(never)]
fn setup_bar1_identity_gsp(session: &mut LiveGspSession, video_end: u64) {
    if session.pci.is_null() || video_end < 0x20_0000 {
        return;
    }
    let mut aperture = 0u64;
    if unsafe { nv_rs_pci_bar1_bytes(session.pci, &mut aperture) } != 0 || aperture <= 0x0800_0000 {
        return;
    }
    let mut host = GspPciHost::new(session.pci);
    let bar1_blk = host.read32(0x1704).unwrap_or(0);
    if (bar1_blk & 0x8000_0000) == 0 || (bar1_blk & 0x3000_0000) != 0 {
        return;
    }
    let bar1_inst = u64::from(bar1_blk & 0x0fff_ffff) << 12;
    let pdb_lo = host_pramin_read32(&mut host, bar1_inst + 0x200);
    let pdb_hi = host_pramin_read32(&mut host, bar1_inst + 0x204);
    let pde3 = if (pdb_lo & 0x3) == 0 {
        u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32)
    } else {
        session.static_info_620.bar1_pde_base
    };
    if pde3 == 0 {
        return;
    }
    let id_base = if aperture >= 0x1_0000_0000u64.saturating_add(video_end) {
        0x1_0000_0000u64
    } else if aperture > 0x4000_0000 {
        0x4000_0000u64
    } else {
        0x0800_0000u64
    };
    let end_va = id_base.saturating_add(video_end).min(aperture) & !0x1f_ffff;
    if end_va <= id_base {
        return;
    }

    let bar1_read_or_alloc = |session: &mut LiveGspSession,
                              host: &mut GspPciHost,
                              entry_addr: u64,
                              bytes: u64|
     -> Option<u64> {
        let existing = u64::from(host_pramin_read32(host, entry_addr))
            | (u64::from(host_pramin_read32(host, entry_addr + 4)) << 32);
        if (existing & 0x6) == 2 {
            Some(((existing >> 8) & 0x0fff_ffff) << 12)
        } else {
            let page = session.alloc_vram(bytes, 0x1000)?;
            host_pramin_zero(host, page, bytes);
            host_pramin_write64(host, entry_addr, ((page >> 12) << 8) | 2);
            Some(page)
        }
    };

    let bar1_kind = if session.family.uses_gsp_rm() {
        nv_rs_core::mmu::v2_map::KIND_GENERIC_MEMORY
    } else {
        nv_rs_core::mmu::v2_map::KIND_PITCH
    };
    let mut dir_va = id_base & !((1u64 << 29) - 1);
    while dir_va < end_va {
        let i3 = (dir_va >> 47) & 0x3;
        let Some(pde2) = bar1_read_or_alloc(session, &mut host, pde3 + i3 * 8, 0x1000) else {
            break;
        };
        let i2 = (dir_va >> 38) & 0x1ff;
        let Some(pde1) = bar1_read_or_alloc(session, &mut host, pde2 + i2 * 8, 0x1000) else {
            break;
        };
        let i1 = (dir_va >> 29) & 0x1ff;
        let Some(pde0) = bar1_read_or_alloc(session, &mut host, pde1 + i1 * 8, 0x2000) else {
            break;
        };
        for slot in 0..256u64 {
            let va = dir_va + (slot << 21);
            if va < id_base {
                continue;
            }
            if va >= end_va {
                break;
            }
            let phys = va - id_base;
            let pte_lo = nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, bar1_kind, false, false);
            host_pramin_write64(&mut host, pde0 + slot * 16, pte_lo);
            host_pramin_write64(&mut host, pde0 + slot * 16 + 8, 0);
        }
        dir_va += 1u64 << 29;
    }
    host_flush_bus(&mut host);
    host_flush_tlb_ga102(&mut host, pde3);
    session.bar1_identity_base = id_base;
    unsafe {
        nv_rs_gsp_log(
            session.pci,
            85,
            (pde3 >> 12) as u32,
            ((end_va - id_base) >> 20) as u32,
        )
    };
}

#[inline(never)]
pub(crate) fn map_vram_in_pdb(
    gpu_id: u32,
    pde3: u64,
    va_base: u64,
    vram_phys: u64,
    size: u64,
    pte_kind: u8,
) -> NvStatus {
    map_vram_in_pdb_full(
        gpu_id, pde3, va_base, vram_phys, size, pte_kind, false, false,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn map_vram_in_pdb_full(
    gpu_id: u32,
    pde3: u64,
    va_base: u64,
    vram_phys: u64,
    size: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> NvStatus {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return nv_rs_core::rmapi::status::INVALID_STATE;
    };
    if !session.active || session.pci.is_null() || pde3 == 0 {
        if !session.pci.is_null() {
            unsafe { nv_rs_gsp_log(session.pci, 94, 0xdead_0001, (va_base >> 12) as u32) };
        }
        return nv_rs_core::rmapi::status::INVALID_STATE;
    }
    let pci = session.pci;
    let mut adapter = SessionV2Host {
        session,
        host: GspPciHost::new(pci),
        gpu_id,
        os_token: 0,
    };
    let st = nv_rs_core::mmu::v2_map::map_vram_range(
        &mut adapter,
        pde3,
        va_base,
        vram_phys,
        size,
        pte_kind,
        read_only,
        volatile,
    );
    if st != NvStatus::OK {
        unsafe {
            nv_rs_gsp_log(
                pci,
                94,
                ((pde3 >> 12) as u32) | ((st.0 & 0xff) << 24),
                (va_base >> 12) as u32,
            );
        }
    }
    st
}

#[inline(never)]
pub(crate) fn map_sysmem_in_pdb(
    gpu_id: u32,
    pde3: u64,
    va_base: u64,
    os_token: u64,
    start_page: u64,
    page_count: u64,
) -> NvStatus {
    let default_kind = {
        let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
        let is_turing_plus = pool
            .sessions
            .iter()
            .find(|s| s.active && (gpu_id == 0 || s.gpu_id == gpu_id))
            .is_some_and(|s| s.family.uses_gsp_rm());
        if is_turing_plus {
            nv_rs_core::mmu::v2_map::KIND_GENERIC_MEMORY
        } else {
            nv_rs_core::mmu::v2_map::KIND_PITCH
        }
    };
    map_sysmem_in_pdb_full(
        gpu_id,
        pde3,
        va_base,
        os_token,
        start_page,
        page_count,
        default_kind,
        false,
        true,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn map_sysmem_in_pdb_full(
    gpu_id: u32,
    pde3: u64,
    va_base: u64,
    os_token: u64,
    start_page: u64,
    page_count: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> NvStatus {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return nv_rs_core::rmapi::status::INVALID_STATE;
    };
    if !session.active || session.pci.is_null() || pde3 == 0 {
        if !session.pci.is_null() {
            unsafe { nv_rs_gsp_log(session.pci, 94, 0xdead_0001, (va_base >> 12) as u32) };
        }
        return nv_rs_core::rmapi::status::INVALID_STATE;
    }
    let pci = session.pci;
    let mut adapter = SessionV2Host {
        session,
        host: GspPciHost::new(pci),
        gpu_id,
        os_token,
    };
    let st = nv_rs_core::mmu::v2_map::map_sysmem_range(
        &mut adapter,
        pde3,
        va_base,
        start_page,
        page_count,
        pte_kind,
        read_only,
        volatile,
    );
    if st != NvStatus::OK {
        unsafe {
            nv_rs_gsp_log(
                pci,
                94,
                0x8000_0000 | ((pde3 >> 12) as u32) | ((st.0 & 0xff) << 24),
                (va_base >> 12) as u32,
            );
        }
    }
    st
}

#[inline(never)]
pub(crate) fn unmap_in_pdb(gpu_id: u32, pde3: u64, va_base: u64, size: u64) -> NvStatus {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return nv_rs_core::rmapi::status::INVALID_STATE;
    };
    if !session.active || session.pci.is_null() || pde3 == 0 {
        if !session.pci.is_null() {
            unsafe { nv_rs_gsp_log(session.pci, 94, 0xdead_0001, (va_base >> 12) as u32) };
        }
        return nv_rs_core::rmapi::status::INVALID_STATE;
    }
    let pci = session.pci;
    let mut adapter = SessionV2Host {
        session,
        host: GspPciHost::new(pci),
        gpu_id,
        os_token: 0,
    };
    nv_rs_core::mmu::v2_map::unmap_range(&mut adapter, pde3, va_base, size)
}

struct GspSessionPool {
    sessions: [LiveGspSession; MAX_GSP_SESSIONS],
}

impl GspSessionPool {
    const fn new() -> Self {
        Self {
            sessions: [const { LiveGspSession::empty() }; MAX_GSP_SESSIONS],
        }
    }

    fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveGspSession> {
        if gpu_id == 0 {
            self.sessions.iter_mut().find(|s| s.active)
        } else {
            self.sessions
                .iter_mut()
                .find(|s| s.active && s.gpu_id == gpu_id)
        }
    }

    fn any_active(&self) -> bool {
        self.sessions.iter().any(|s| s.active)
    }

    fn has_active(&self, gpu_id: u32) -> bool {
        self.sessions
            .iter()
            .any(|s| s.active && (gpu_id == 0 || s.gpu_id == gpu_id))
    }

    fn has_session(&self, gpu_id: u32) -> bool {
        self.sessions
            .iter()
            .any(|s| s.active && (gpu_id == 0 || s.gpu_id == gpu_id))
    }

    #[inline(never)]
    fn acquire_slot(&mut self, gpu_id: u32) -> Result<&mut LiveGspSession, i32> {
        let mut idx = None;
        for (i, s) in self.sessions.iter_mut().enumerate() {
            if s.active && s.gpu_id == gpu_id {
                s.teardown();
                idx = Some(i);
                break;
            }
        }
        if idx.is_none() {
            for (i, s) in self.sessions.iter().enumerate() {
                if !s.active {
                    idx = Some(i);
                    break;
                }
            }
        }
        let i = idx.ok_or(-12)?;
        self.sessions[i].teardown();
        Ok(&mut self.sessions[i])
    }
}

static mut GSP_SESSIONS: GspSessionPool = GspSessionPool::new();

pub fn has_active_session(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_active(gpu_id) }
}

#[inline(never)]
pub fn log_vgpu_gsp_trace(gpu_id: u32, stage: u32, a: u32, b: u32) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if let Some(session) = pool.by_gpu_mut(gpu_id) {
        if !session.pci.is_null() {
            unsafe { nv_rs_gsp_log(session.pci, stage, a, b) };
        }
    }
}

pub fn has_session_for(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_session(gpu_id) }
}

pub fn any_active_session() -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).any_active() }
}

/// Returns a mutable reference to the active `LiveGspSession` for `gpu_id` (0 = first active).
/// Caller must hold `nv_rs_rm_api_lock`.
pub unsafe fn active_session_mut(gpu_id: u32) -> Option<&'static mut LiveGspSession> {
    (*ptr::addr_of_mut!(GSP_SESSIONS)).by_gpu_mut(gpu_id)
}

pub fn static_info_uuid(gpu_id: u32) -> Option<[u8; 16]> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.by_gpu_mut(gpu_id)
        .filter(|s| s.has_static_info)
        .map(|s| s.static_info.gpu_uuid)
}

pub fn static_info_name(gpu_id: u32) -> Option<[u8; 64]> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.by_gpu_mut(gpu_id)
        .filter(|s| s.has_static_info)
        .map(|s| s.static_info.gpu_name)
}

pub fn static_info_short_name(gpu_id: u32) -> Option<[u8; 64]> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.by_gpu_mut(gpu_id)
        .filter(|s| s.has_static_info)
        .map(|s| s.static_info.gpu_short_name)
}

pub fn static_info_subrevision(gpu_id: u32) -> Option<u8> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    pool.by_gpu_mut(gpu_id)
        .filter(|s| s.has_static_info)
        .map(|s| s.static_info.chip_sub_rev)
}

#[inline(never)]
pub fn free_client_on_all_sessions(client: u32) {
    if client == 0 {
        return;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if session.active {
            session.free_client_if_registered(client);
        }
    }
}

#[inline(never)]
pub fn teardown_gsp_rm(gpu_id: u32) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if let Some(session) = pool.by_gpu_mut(gpu_id) {
        session.teardown();
    }
}

#[inline(never)]
pub fn teardown_all_gsp_sessions() {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if session.active {
            session.teardown();
        }
    }
}

fn next_client_handle() -> u32 {
    unsafe {
        let h = *ptr::addr_of!(NEXT_GSP_CLIENT_HANDLE);
        *ptr::addr_of_mut!(NEXT_GSP_CLIENT_HANDLE) = h.wrapping_add(1).max(0xc1d0_0001);
        h
    }
}

const fn has_embedded_user_ptr(cmd: u32) -> bool {
    matches!(
        cmd,
        0x0041_0110
            | 0x0073_0120
            | 0x0080_0201
            | 0x0080_1102
            | 0x0080_1104
            | 0x0080_1301
            | 0x0080_1401
            | 0x0080_1701
            | 0x0080_170d
            | 0x0080_180f
            | 0x2080_0122
            | 0x2080_0123
            | 0x2080_0124
            | 0x2080_016e
            | 0x2080_01e8
            | 0x2080_0610
            | 0x2080_0802
            | 0x2080_0803
            | 0x2080_0806
            | 0x2080_1201
            | 0x2080_1802
            | 0x2080_2204
            | 0x2080_2402
            | 0x2080_2a01
            | 0x402c_0102
            | 0x402c_0105
            | 0x83de_0315
            | 0x83de_0316
            | 0x83de_0326
            | 0x83de_0327
            | 0xa0bc_0101
            | 0xb06f_010c
            | 0xb06f_010d
    )
}

#[inline(never)]
fn read_ptimer_ns(host: &mut GspPciHost) -> u64 {
    for _ in 0..8u32 {
        let hi1 = host.read32(0x9410).unwrap_or(0);
        let lo = host.read32(0x9400).unwrap_or(0);
        let hi2 = host.read32(0x9410).unwrap_or(0);
        if hi1 == hi2 {
            return (u64::from(hi1) << 32) | u64::from(lo);
        }
    }
    0
}

#[inline(never)]
fn send_gsp_rm_control_in_ws(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params_len: usize,
) -> Result<(NvStatus, usize), NvStatus> {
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
    let (rpc_st, rx_len) = sysmem_rpc_call(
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
    )?;
    let mut ctrl_st = rpc_st;
    if rx_len >= RM_CONTROL_HEADER_BYTES {
        let hdr_st = NvStatus(rd_u32_le(&ws.rx_payload, 0x0c));
        if ctrl_st == NvStatus::OK {
            ctrl_st = hdr_st;
        }
    }
    Ok((ctrl_st, rx_len))
}

#[inline(never)]
#[allow(clippy::too_many_arguments, dead_code)]
fn dispatch_gsp_rm_control(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    dispatch_gsp_rm_control_gfid(session, host, ws, 0, client, object, cmd, params, nested)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_gsp_rm_control_gfid(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    gfid: u32,
    client: u32,
    object: u32,
    cmd: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    if cmd == 0x2080_0406 {
        if params.len() < 264 {
            return nv_rs_core::rmapi::status::INVALID_PARAM_STRUCT;
        }
        let source = params[0];
        let count = params[1];
        if count > 16 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if (source >> 4) == 1 {
            return NvStatus::NOT_SUPPORTED;
        }
        if (source >> 4) != 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        let n = match source {
            1 | 2 => usize::from(count),
            3 => 1,
            _ => return NvStatus::NOT_SUPPORTED,
        };
        for i in 0..n {
            let gpu_ns = read_ptimer_ns(host);
            let off = 8 + i * 16;
            wr_u64_le(params, off, gpu_ns);
            wr_u64_le(params, off + 8, gpu_ns);
        }
        return NvStatus::OK;
    }

    if gfid > 0 && cmd == 0x0080_0294 && client == 0xc1d0_0001 && object == 0x0080_0001 {
        let ic = session.static_info_620.internal_client;
        let id = session.static_info_620.internal_device;
        let total = RM_CONTROL_HEADER_BYTES.saturating_add(params.len());
        if ic != 0 && id != 0 && total <= ws.tx_payload.len() {
            copy_bytes_novec(&mut ws.tx_payload[RM_CONTROL_HEADER_BYTES..total], params);
            return match send_gsp_rm_control_in_ws(session, host, ws, ic, id, cmd, params.len()) {
                Ok((st, rx_len)) => {
                    if rx_len >= RM_CONTROL_HEADER_BYTES {
                        if let Ok((_hdr, out_p)) =
                            RmControlHeader::decode(&ws.rx_payload[..rx_len])
                        {
                            copy_bytes_novec(params, out_p);
                        }
                    }
                    st
                }
                Err(e) => e,
            };
        }
    }

    if let Err(e) = session.ensure_client_registered(client, host, ws) {
        return e;
    }

    match cmd {
        0x2080_1201 if params.len() >= 32 => {
            const V2_BYTES: usize = 528;
            let count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            if list_ptr == 0 || count == 0 || count > 63 || nested.len() < count * 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, count as u32);
            copy_bytes_novec(
                &mut ws.tx_payload[base + 4..base + 4 + count * 8],
                &nested[..count * 8],
            );
            copy_bytes_novec(&mut ws.tx_payload[base + 512..base + 528], &params[16..32]);
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_1228,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 + count * 8 {
                        copy_bytes_novec(
                            &mut nested[..count * 8],
                            &ws.rx_payload[base + 4..base + 4 + count * 8],
                        );
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_121b if params.len() >= 0x2404 => {
            let (static_bytes, engine0_sm_bytes, engine0_bytes, max_sm, elem_bytes, out_hdr_bytes) =
                if session.abi == GspAbiVersion::R620 {
                    if params.len() < 0x2804 {
                        return nv_rs_core::rmapi::status::INVALID_PARAM_STRUCT;
                    }
                    (
                        81_952usize,
                        0x2800usize,
                        0x2804usize,
                        512u16,
                        20usize,
                        0x2804usize,
                    )
                } else {
                    (
                        0x8720usize,
                        0x10e0usize,
                        0x10e4usize,
                        240u16,
                        18usize,
                        0x2404usize,
                    )
                };
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + static_bytes]);
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_0a22,
                static_bytes,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + engine0_bytes {
                        let raw_sm = u16::from_le_bytes([
                            ws.rx_payload[base + engine0_sm_bytes],
                            ws.rx_payload[base + engine0_sm_bytes + 1],
                        ]);
                        let num_tpc = u16::from_le_bytes([
                            ws.rx_payload[base + engine0_sm_bytes + 2],
                            ws.rx_payload[base + engine0_sm_bytes + 3],
                        ]);
                        let num_sm = raw_sm.min(max_sm);
                        let copy_len = usize::from(num_sm) * elem_bytes;
                        zero_bytes_novec(&mut params[..out_hdr_bytes]);
                        copy_bytes_novec(
                            &mut params[..copy_len],
                            &ws.rx_payload[base..base + copy_len],
                        );
                        let sm_off = out_hdr_bytes - 4;
                        params[sm_off] = (num_sm & 0xff) as u8;
                        params[sm_off + 1] = (num_sm >> 8) as u8;
                        params[sm_off + 2] = (num_tpc & 0xff) as u8;
                        params[sm_off + 3] = (num_tpc >> 8) as u8;
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_1802 if params.len() >= 16 => {
            const V2_BYTES: usize = 420;
            let count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            if list_ptr == 0 || count == 0 || count > 52 || nested.len() < count * 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, count as u32);
            copy_bytes_novec(
                &mut ws.tx_payload[base + 4..base + 4 + count * 8],
                &nested[..count * 8],
            );
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_1823,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 + count * 8 {
                        copy_bytes_novec(
                            &mut nested[..count * 8],
                            &ws.rx_payload[base + 4..base + 4 + count * 8],
                        );
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_0802 if params.len() >= 16 => {
            const V2_BYTES: usize = 124;
            let count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            if list_ptr == 0 || count == 0 || count > 15 || nested.len() < count * 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, count as u32);
            copy_bytes_novec(
                &mut ws.tx_payload[base + 4..base + 4 + count * 8],
                &nested[..count * 8],
            );
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_0810,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 + count * 8 {
                        copy_bytes_novec(
                            &mut nested[..count * 8],
                            &ws.rx_payload[base + 4..base + 4 + count * 8],
                        );
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x0080_0201 if params.len() >= 16 => {
            const V2_BYTES: usize = 804;
            let req_count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x0080_0292,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 {
                        let avail = (rd_u32_le(&ws.rx_payload, base) as usize).min(200);
                        if list_ptr == 0 {
                            wr_u32_le(params, 0, avail as u32);
                        } else {
                            let n = req_count.min(avail).min(nested.len() / 4);
                            if rx_len >= base + 4 + n * 4 {
                                copy_bytes_novec(
                                    &mut nested[..n * 4],
                                    &ws.rx_payload[base + 4..base + 4 + n * 4],
                                );
                            }
                            wr_u32_le(params, 0, n as u32);
                        }
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x0080_1301 | 0x0080_1401 | 0x0080_1701 if params.len() >= 16 => {
            let max_v2 = if cmd == 0x0080_1701 { 2usize } else { 3usize };
            let tbl_sz = rd_u32_le(params, 0) as usize;
            let tbl_ptr = rd_u64_le(params, 8);
            if tbl_ptr == 0 || tbl_sz == 0 || tbl_sz > 64 || nested.len() < tbl_sz {
                return NvStatus::INVALID_ARGUMENT;
            }
            let v2_cmd = match cmd {
                0x0080_1301 => 0x0080_1307,
                0x0080_1401 => 0x0080_1402,
                _ => 0x0080_1713,
            };
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + max_v2]);
            match send_gsp_rm_control_in_ws(session, host, ws, client, object, v2_cmd, max_v2) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK {
                        let avail = rx_len.saturating_sub(base).min(max_v2);
                        let n = tbl_sz.min(avail);
                        copy_bytes_novec(&mut nested[..n], &ws.rx_payload[base..base + n]);
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x0080_1102 if params.len() >= 16 => {
            const V2_BYTES: usize = 48;
            let tbl_sz = rd_u32_le(params, 0) as usize;
            let tbl_ptr = rd_u64_le(params, 8);
            if tbl_ptr == 0 || tbl_sz == 0 || tbl_sz > 64 || nested.len() < tbl_sz {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x0080_1109,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK {
                        let avail = rx_len.saturating_sub(base).min(23);
                        let n = tbl_sz.min(avail);
                        copy_bytes_novec(&mut nested[..n], &ws.rx_payload[base..base + n]);
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x0080_1104 if params.len() >= 16 => {
            const V2_BYTES: usize = 528;
            let count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            if list_ptr == 0 || count == 0 || count > 63 || nested.len() < count * 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, count as u32);
            copy_bytes_novec(
                &mut ws.tx_payload[base + 4..base + 4 + count * 8],
                &nested[..count * 8],
            );
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x0080_1110,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 + count * 8 {
                        copy_bytes_novec(
                            &mut nested[..count * 8],
                            &ws.rx_payload[base + 4..base + 4 + count * 8],
                        );
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_0123 if params.len() >= 16 => {
            const V2_BYTES: usize = 340;
            let req_count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_0170,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 {
                        let avail = (rd_u32_le(&ws.rx_payload, base) as usize).min(0x54);
                        if list_ptr == 0 {
                            wr_u32_le(params, 0, avail as u32);
                        } else {
                            let n = req_count.min(avail).min(nested.len() / 4);
                            if rx_len >= base + 4 + n * 4 {
                                copy_bytes_novec(
                                    &mut nested[..n * 4],
                                    &ws.rx_payload[base + 4..base + 4 + n * 4],
                                );
                            }
                            wr_u32_le(params, 0, n as u32);
                        }
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_1301 if params.len() >= 16 => {
            const V2_BYTES: usize = 1028;
            let count = rd_u32_le(params, 0) as usize;
            let list_ptr = rd_u64_le(params, 8);
            if list_ptr == 0 || count == 0 || count > 128 || nested.len() < count * 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let base = RM_CONTROL_HEADER_BYTES;
            zero_bytes_novec(&mut ws.tx_payload[base..base + V2_BYTES]);
            wr_u32_le(&mut ws.tx_payload, base, count as u32);
            copy_bytes_novec(
                &mut ws.tx_payload[base + 4..base + 4 + count * 8],
                &nested[..count * 8],
            );
            match send_gsp_rm_control_in_ws(
                session,
                host,
                ws,
                client,
                object,
                0x2080_1303,
                V2_BYTES,
            ) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 4 + count * 8 {
                        copy_bytes_novec(
                            &mut nested[..count * 8],
                            &ws.rx_payload[base + 4..base + 4 + count * 8],
                        );
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0x2080_2a03 if params.len() == 8 => {
            let base = RM_CONTROL_HEADER_BYTES;
            copy_bytes_novec(&mut ws.tx_payload[base..base + 8], params);
            match send_gsp_rm_control_in_ws(session, host, ws, client, object, 0x2080_2a07, 8) {
                Ok((st, rx_len)) => {
                    if st == NvStatus::OK && rx_len >= base + 8 {
                        copy_bytes_novec(params, &ws.rx_payload[base..base + 8]);
                    }
                    st
                }
                Err(e) => e,
            }
        }
        0xc36f_010a if params.len() >= 4 => {
            let notif_idx = rd_u32_le(params, 0);
            // Clobbering the RC error slot (index 0) is forbidden (`kernel_channel.c:4216`).
            if notif_idx == 0 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let Some(req_bytes) = notif_idx
                .checked_add(1)
                .and_then(|n| u64::from(n).checked_mul(16))
            else {
                return NvStatus(0x5b); // NV_ERR_OUT_OF_RANGE
            };
            let Some(ch) = session.find_channel_mut(client, object) else {
                return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
            };
            if !ch.err_has {
                return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
            }
            if req_bytes > ch.err_len {
                return NvStatus(0x5b); // NV_ERR_OUT_OF_RANGE
            }
            ch.notif_index = notif_idx;
            NvStatus::OK
        }
        0xc36f_0108 if params.len() >= 4 => {
            let Some(ch) = session.find_channel_mut(client, object).copied() else {
                return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
            };
            let runlist_id = resolve_runlist_id(session, host, ws, client, ch.engine_type);
            let out_chid = if gfid > 0 { ch.guest_chid } else { ch.chid };
            let token = ((runlist_id & 0x7f) << 16) | (out_chid & 0xfff);
            wr_u32_le(params, 0, token);
            let notif_off_bytes = u64::from(ch.notif_index).saturating_mul(16);
            if ch.err_has && notif_off_bytes.saturating_add(16) <= ch.err_len {
                let time_ns = read_ptimer_ns(host);
                let mut notif = [0u8; 16];
                wr_u64_le(&mut notif, 0, time_ns);
                wr_u32_le(&mut notif, 8, token);
                // info16 = 0, status = 0xffff (_IN_PROGRESS_TRUE | _VALUE_0x7FFF)
                notif[12] = 0;
                notif[13] = 0;
                notif[14] = 0xff;
                notif[15] = 0xff;
                if ch.err_is_video {
                    let phys = ch.err_tok_or_phys + ch.err_off + notif_off_bytes;
                    host_pramin_write32(host, phys + 8, token);
                    host_pramin_write32(host, phys + 4, (time_ns >> 32) as u32);
                    host_pramin_write32(host, phys, time_ns as u32);
                    host_pramin_write32(host, phys + 12, 0xffff_0000);
                    host_flush_bus(host);
                } else if ch.err_gfid == 0 {
                    #[cfg(not(nv_rs_edu_guest))]
                    let _ = unsafe {
                        nv_rs_rmapi_os_kernel_write(
                            ch.err_tok_or_phys,
                            ch.err_off + notif_off_bytes,
                            notif.as_ptr(),
                            16,
                        )
                    };
                }
            }
            NvStatus::OK
        }
        0x2080_1118 if gfid > 0 => {
            if params.len() < 24 {
                return nv_rs_core::rmapi::status::INVALID_PARAM_STRUCT;
            }
            let gpa = rd_u64_le(params, 0x00);
            let size = rd_u64_le(params, 0x08);
            let addr_space = rd_u32_le(params, 0x10);
            if size == 0 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let pdb_spa = if addr_space == 2 {
                let Some(start_spa) = translate_vf_gpa_to_spa(session, host, ws, gfid, gpa) else {
                    return nv_rs_core::rmapi::status::INVALID_ADDRESS;
                };
                let Some(end_gpa) = gpa.checked_add(size - 1) else {
                    return nv_rs_core::rmapi::status::INVALID_ADDRESS;
                };
                if translate_vf_gpa_to_spa(session, host, ws, gfid, end_gpa).is_none() {
                    return nv_rs_core::rmapi::status::INVALID_ADDRESS;
                }
                start_spa
            } else {
                gpa
            };
            if (gfid as usize) < MAX_VF_VMMU_GFIDS {
                session.vf_vmmu_slots[gfid as usize].zombie_subctx_pdb = pdb_spa;
                session.vf_vmmu_slots[gfid as usize].zombie_subctx_size = size;
            }
            NvStatus::OK
        }
        0x90f1_0106 if gfid > 0 => {
            forward_vf_copy_server_reserved_pdes(session, host, ws, gfid, client, object, params)
        }
        _ => {
            if has_embedded_user_ptr(cmd) || !nested.is_empty() {
                return NvStatus::NOT_SUPPORTED;
            }
            let total = RM_CONTROL_HEADER_BYTES.saturating_add(params.len());
            if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
                return NvStatus::INVALID_ARGUMENT;
            }
            copy_bytes_novec(&mut ws.tx_payload[RM_CONTROL_HEADER_BYTES..total], params);
            // Translate VF FBMEM GPAs -> PF SPAs for context init/promote controls.
            if gfid > 0 {
                let base = RM_CONTROL_HEADER_BYTES;
                if cmd == 0x2080_012d && params.len() >= 0x30 {
                    let phys_attr = rd_u32_le(&ws.tx_payload, base + 0x20);
                    let size = rd_u64_le(&ws.tx_payload, base + 0x28);
                    if size != 0 && (phys_attr & 0x3) == 0 {
                        let gpa = rd_u64_le(&ws.tx_payload, base + 0x18);
                        if let Some(spa) = translate_vf_gpa_to_spa(session, host, ws, gfid, gpa) {
                            wr_u64_le(&mut ws.tx_payload, base + 0x18, spa);
                        } else {
                            return nv_rs_core::rmapi::status::INVALID_ADDRESS;
                        }
                    }
                } else if cmd == 0x2080_012b && params.len() >= 0x30 {
                    let entry_count =
                        (rd_u32_le(&ws.tx_payload, base + 0x28) as usize).min((params.len() - 0x30) / 32);
                    unsafe {
                        nv_rs_gsp_log(
                            session.pci,
                            111,
                            (rd_u32_le(&ws.tx_payload, base + 0x10) & 0xffff) | ((entry_count as u32) << 16),
                            rd_u32_le(&ws.tx_payload, base + 0x08),
                        );
                    }
                    for i in 0..entry_count {
                        let off = base + 0x30 + i * 32;
                        let size = rd_u64_le(&ws.tx_payload, off + 0x10);
                        let phys_attr = rd_u32_le(&ws.tx_payload, off + 0x18);
                        let vaddr = rd_u64_le(&ws.tx_payload, off + 0x08);
                        let meta = rd_u32_le(&ws.tx_payload, off + 0x1c);
                        unsafe {
                            nv_rs_gsp_log(
                                session.pci,
                                112,
                                ((i as u32) << 24) | (meta & 0x00ff_ffff),
                                vaddr as u32,
                            );
                            nv_rs_gsp_log(
                                session.pci,
                                113,
                                (vaddr >> 32) as u32,
                                size as u32,
                            );
                        }
                        if size != 0 && (phys_attr & 0x3) == 0 {
                            let gpa = rd_u64_le(&ws.tx_payload, off);
                            if let Some(spa) = translate_vf_gpa_to_spa(session, host, ws, gfid, gpa)
                            {
                                wr_u64_le(&mut ws.tx_payload, off, spa);
                            } else {
                                return nv_rs_core::rmapi::status::INVALID_ADDRESS;
                            }
                        }
                    }
                }
            }
            match send_gsp_rm_control_in_ws(session, host, ws, client, object, cmd, params.len()) {
                Ok((st, rx_len)) => {
                    if gfid > 0 && st == NvStatus::OK {
                        if (cmd == 0x2080_012b || cmd == 0x2080_012d) && params.len() >= 0x14 {
                            let base = RM_CONTROL_HEADER_BYTES;
                            let h_chan_client = rd_u32_le(&ws.tx_payload, base + 0x0c);
                            let h_obj = rd_u32_le(&ws.tx_payload, base + 0x10);
                            let is_tsg = session.find_tsg(h_chan_client, h_obj).is_some();
                            for idx in 0..session.channels.len() {
                                let c = session.channels[idx];
                                if c.client != 0
                                    && c.err_gfid == gfid
                                    && c.client == h_chan_client
                                    && (c.handle == h_obj || is_tsg)
                                {
                                    patch_vf_channel_hw_gfid(session, host, c.chid);
                                }
                            }
                        } else if cmd == 0xa06c_0103 {
                            for idx in 0..session.channels.len() {
                                let c = session.channels[idx];
                                if c.client == client && c.err_gfid == gfid {
                                    patch_vf_channel_hw_gfid(session, host, c.chid);
                                }
                            }
                        } else if let Some(ch) = session.find_channel_mut(client, object).copied() {
                            patch_vf_channel_hw_gfid(session, host, ch.chid);
                            if cmd == 0xa06f_0103 && ch.runlist_id == 0 && ch.inst_vram != 0 {
                                let pdb_lo = host_pramin_read32(host, ch.inst_vram + 0x200);
                                let pdb_hi = host_pramin_read32(host, ch.inst_vram + 0x204);
                                let wfi_lo = host_pramin_read32(host, ch.inst_vram + 0x210);
                                let wfi_hi = host_pramin_read32(host, ch.inst_vram + 0x214);
                                let sc0_lo = host_pramin_read32(host, ch.inst_vram + 0x2a0);
                                let sc0_hi = host_pramin_read32(host, ch.inst_vram + 0x2a4);
                                let sc_val = host_pramin_read32(host, ch.inst_vram + 0x298);
                                let mthd_lo = host_pramin_read32(host, ch.inst_vram + 0x220);
                                let mthd_hi = host_pramin_read32(host, ch.inst_vram + 0x224);
                                unsafe {
                                    nv_rs_gsp_log(session.pci, 114, pdb_lo, pdb_hi);
                                    nv_rs_gsp_log(session.pci, 115, wfi_lo, wfi_hi);
                                    nv_rs_gsp_log(session.pci, 116, sc0_lo, sc0_hi);
                                    nv_rs_gsp_log(session.pci, 117, sc_val, ch.chid);
                                    nv_rs_gsp_log(session.pci, 118, mthd_lo, mthd_hi);
                                }
                                let slot = session.vf_vmmu_slots[gfid as usize];
                                let pdb_gpa =
                                    (u64::from(pdb_hi & 0xff) << 32) | u64::from(pdb_lo & !0xfffu32);
                                if slot.active && pdb_gpa < slot.bytes {
                                    let pde3_spa = slot.base + pdb_gpa;
                                    let e3 = host_pramin_read64(host, pde3_spa);
                                    let pde2_gpa = ((e3 >> 8) & 0x0fff_ffffu64) << 12;
                                    let mut e2 = 0u64;
                                    let mut e1_9 = 0u64;
                                    if (e3 & 0x6) == 2 && pde2_gpa < slot.bytes {
                                        e2 = host_pramin_read64(host, slot.base + pde2_gpa);
                                        let pde1_gpa = ((e2 >> 8) & 0x0fff_ffffu64) << 12;
                                        if (e2 & 0x6) == 2 && pde1_gpa < slot.bytes {
                                            e1_9 = host_pramin_read64(
                                                host,
                                                slot.base + pde1_gpa + 9 * 8,
                                            );
                                        }
                                    }
                                    unsafe {
                                        nv_rs_gsp_log(session.pci, 119, e3 as u32, (e3 >> 32) as u32);
                                        nv_rs_gsp_log(session.pci, 119, e2 as u32, (e2 >> 32) as u32);
                                        nv_rs_gsp_log(
                                            session.pci,
                                            119,
                                            e1_9 as u32,
                                            (e1_9 >> 32) as u32,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if gfid > 0 && st != NvStatus::OK && st != NvStatus::NOT_SUPPORTED {
                        unsafe { nv_rs_gsp_log(session.pci, 88, cmd, st.0) };
                    }
                    if rx_len >= RM_CONTROL_HEADER_BYTES {
                        if let Ok((_hdr, out_p)) = RmControlHeader::decode(&ws.rx_payload[..rx_len])
                        {
                            copy_bytes_novec(params, out_p);
                        }
                    }
                    #[cfg(not(nv_rs_edu_guest))]
                    if gfid == 0 && cmd == 0x2080_1303 && st == NvStatus::OK && params.len() >= 12 {
                        if let Some(free_kib) =
                            unsafe { crate::rmapi_node::gsp_video_free_kib(session.gpu_id) }
                        {
                            let count = (rd_u32_le(params, 0) as usize).min((params.len() - 4) / 8);
                            let mut heap_kib = None;
                            for i in 0..count {
                                if rd_u32_le(params, 4 + i * 8) == 0x09 {
                                    heap_kib = Some(rd_u32_le(params, 8 + i * 8));
                                }
                            }
                            let capped = match heap_kib {
                                Some(h) => free_kib.min(h),
                                None => free_kib,
                            };
                            for i in 0..count {
                                if rd_u32_le(params, 4 + i * 8) == 0x16 {
                                    wr_u32_le(params, 8 + i * 8, capped);
                                }
                            }
                        }
                    }
                    st
                }
                Err(e) => e,
            }
        }
    }
}

#[inline(never)]
fn forward_vf_copy_server_reserved_pdes(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    gfid: u32,
    client: u32,
    object: u32,
    params: &mut [u8],
) -> NvStatus {
    const COPY_PDES_BYTES: usize = 184;
    if params.len() < COPY_PDES_BYTES {
        return nv_rs_core::rmapi::status::INVALID_PARAM_STRUCT;
    }
    let base = RM_CONTROL_HEADER_BYTES;
    let total = base.saturating_add(params.len());
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return NvStatus::INVALID_ARGUMENT;
    }

    // On VF (`IS_VIRTUAL_WITH_SRIOV` true, `IS_GSP_CLIENT` false), `gpu_vaspace.c:3518`
    // skips allocating a temp `FERMI_VASPACE_A` and passes `hVASpace == 0` for the
    // device-default VASpace; physical GSP-RM requires a real `0x90f1` (`index=3`) handle.
    let (target_vas, tmp_h_device) = if object != 0 {
        (object, None)
    } else {
        let Some(h_device) = session.find_vf_device(client) else {
            return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
        };
        let tmp_vas = if h_device == 0x7f00_0001 {
            0x7f00_0002u32
        } else {
            0x7f00_0001u32
        };
        let mut va_params = [0u8; 56];
        wr_u32_le(&mut va_params, 0, 3); // NV_VASPACE_ALLOCATION_INDEX_GPU_DEVICE
        let alloc_st = forward_gsp_rm_alloc_raw(
            session,
            host,
            ws,
            client,
            h_device,
            tmp_vas,
            0x90f1,
            &mut va_params,
        );
        if alloc_st != NvStatus::OK {
            unsafe { nv_rs_gsp_log(session.pci, 86, alloc_st.0, 0xdead_0081) };
            return alloc_st;
        }
        (tmp_vas, Some(h_device))
    };

    copy_bytes_novec(&mut ws.tx_payload[base..total], params);
    let virt_lo = rd_u64_le(&ws.tx_payload, base + 0x10);
    let count = (rd_u32_le(&ws.tx_payload, base + 0x20) as usize).min(6);
    let mut lvl_spas = [(0u64, 0u64, 0u8); 4];
    let mut xlat_ok = true;
    for i in 0..count {
        let off = base + 0x28 + i * 24;
        let size = rd_u64_le(&ws.tx_payload, off + 0x08);
        let aperture = rd_u32_le(&ws.tx_payload, off + 0x10);
        let shift = ws.tx_payload[off + 0x14];
        if size != 0 && aperture == 1 {
            let gpa = rd_u64_le(&ws.tx_payload, off);
            if let Some(spa) = session.vf_vmmu_spa_for_gpa(gfid, gpa) {
                wr_u64_le(&mut ws.tx_payload, off, spa);
                if i < 4 {
                    lvl_spas[i] = (spa, size, shift);
                }
            } else {
                xlat_ok = false;
                break;
            }
        }
    }
    let pde3_spa = if xlat_ok && count > 0 && rd_u32_le(&ws.tx_payload, base + 0x28 + 0x10) == 1 {
        rd_u64_le(&ws.tx_payload, base + 0x28)
    } else {
        0
    };
    let mut pre_entries = [0u64; 3];
    if xlat_ok {
        let idxs = [
            (47u8, (virt_lo >> 47) & 0x3),
            (38u8, (virt_lo >> 38) & 0x1ff),
            (29u8, (virt_lo >> 29) & 0x1ff),
        ];
        for (k, &(target_shift, slot_idx)) in idxs.iter().enumerate() {
            for &(spa, sz, shift) in lvl_spas.iter() {
                if spa != 0 && shift == target_shift && slot_idx * 8 < sz {
                    pre_entries[k] = host_pramin_read64(host, spa + slot_idx * 8);
                    break;
                }
            }
        }
    }

    let st = if !xlat_ok {
        nv_rs_core::rmapi::status::INVALID_ADDRESS
    } else {
        match send_gsp_rm_control_in_ws(
            session,
            host,
            ws,
            client,
            target_vas,
            0x90f1_0106,
            params.len(),
        ) {
            Ok((s, rx_len)) => {
                if rx_len >= RM_CONTROL_HEADER_BYTES {
                    if let Ok((_hdr, out_p)) = RmControlHeader::decode(&ws.rx_payload[..rx_len]) {
                        copy_bytes_novec(params, out_p);
                    }
                }
                s
            }
            Err(e) => e,
        }
    };

    if st == NvStatus::OK {
        let _ = convert_vf_reserved_pdes_to_gpa(
            session,
            host,
            gfid,
            virt_lo,
            &lvl_spas,
            Some(&pre_entries),
        );
    }

    if let Some(h_device) = tmp_h_device {
        let free_payload = FreePayload {
            client,
            parent: h_device,
            object: target_vas,
            status: 0,
        };
        if let Ok(n) = free_payload.encode(&mut ws.tx_payload) {
            let _ = sysmem_rpc_call(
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
        }
        if st == NvStatus::OK && pde3_spa != 0 {
            session.record_device_default_vas_reserved(
                client,
                h_device,
                gfid,
                pde3_spa,
                virt_lo,
                lvl_spas,
            );
        }
    } else if st == NvStatus::OK && pde3_spa != 0 {
        session.record_va_space_reserved(client, target_vas, gfid, pde3_spa, virt_lo, lvl_spas);
    }

    if st != NvStatus::OK {
        unsafe { nv_rs_gsp_log(session.pci, 88, 0x90f1_0106, st.0) };
    }
    st
}

#[inline(never)]
fn forward_gsp_rm_alloc_raw(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> NvStatus {
    let total = RM_ALLOC_HEADER_BYTES.saturating_add(params.len());
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return NvStatus::INVALID_ARGUMENT;
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_ALLOC_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, parent);
    wr_u32_le(&mut ws.tx_payload, 0x08, object);
    wr_u32_le(&mut ws.tx_payload, 0x0c, class);
    wr_u32_le(&mut ws.tx_payload, 0x10, 0);
    wr_u32_le(&mut ws.tx_payload, 0x14, params.len() as u32);
    copy_bytes_novec(&mut ws.tx_payload[RM_ALLOC_HEADER_BYTES..total], params);
    match sysmem_rpc_call(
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
    ) {
        Ok((rpc_st, rx_len)) => {
            let mut alloc_st = rpc_st;
            if rx_len >= RM_ALLOC_HEADER_BYTES {
                if let Ok((hdr, out_p)) = RmAllocHeader::decode(&ws.rx_payload[..rx_len]) {
                    copy_bytes_novec(params, out_p);
                    if alloc_st == NvStatus::OK {
                        alloc_st = NvStatus(hdr.status);
                    }
                }
            }
            alloc_st
        }
        Err(e) => e,
    }
}

#[inline(never)]
fn setup_split_vas_after_alloc(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    h_vaspace: u32,
    params: &[u8],
) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::OK;
    }
    let index = rd_u32_le(params, 0);
    let flags = rd_u32_le(params, 4);
    // SplitVAS applies to new GPU VA spaces (index == 0) that are not externally owned (flag bit 3).
    if index != 0 || (flags & 0x8) != 0 {
        return NvStatus::OK;
    }
    let Some(pde3) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde2) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde1) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde0) = session.alloc_vram(0x2000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    host_pramin_zero(host, pde3, 0x1000);
    host_pramin_zero(host, pde2, 0x1000);
    host_pramin_zero(host, pde1, 0x1000);
    host_pramin_zero(host, pde0, 0x2000);
    // Cover [0x1_0000_0000 .. 0x1_1fff_ffff]: i3=0, i2=0, i1=8.
    host_pramin_write64(host, pde3, ((pde2 >> 12) << 8) | 2);
    host_pramin_write64(host, pde2, ((pde1 >> 12) << 8) | 2);
    host_pramin_write64(host, pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
    host_flush_bus(host);

    // NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES (0x90f1_0106, 184 bytes)
    const COPY_PDES_BYTES: usize = 184;
    let base = RM_CONTROL_HEADER_BYTES;
    zero_bytes_novec(&mut ws.tx_payload[base..base + COPY_PDES_BYTES]);
    wr_u64_le(&mut ws.tx_payload, base + 0x08, 0x20_0000); // pageSize = 2 MiB
    wr_u64_le(&mut ws.tx_payload, base + 0x10, SPLIT_VAS_SERVER_VA_START);
    wr_u64_le(
        &mut ws.tx_payload,
        base + 0x18,
        SPLIT_VAS_SERVER_VA_START + SPLIT_VAS_SERVER_VA_SIZE - 1,
    );
    wr_u32_le(&mut ws.tx_payload, base + 0x20, 4); // numLevelsToCopy
                                                   // levels[6] at +40 (0x28), each 24 bytes: phys@0, size@8, aperture@16 (1=VIDEO), pageShift@20
    let lvls = [
        (pde3, 32u64, 47u8),
        (pde2, 0x1000u64, 38u8),
        (pde1, 0x1000u64, 29u8),
        (pde0, 0x1000u64, 21u8),
    ];
    for (i, &(phys, sz, shift)) in lvls.iter().enumerate() {
        let off = base + 40 + i * 24;
        wr_u64_le(&mut ws.tx_payload, off, phys);
        wr_u64_le(&mut ws.tx_payload, off + 8, sz);
        wr_u32_le(&mut ws.tx_payload, off + 16, 1); // GMMU_APERTURE_VIDEO
        ws.tx_payload[off + 20] = shift;
    }
    let st = match send_gsp_rm_control_in_ws(
        session,
        host,
        ws,
        client,
        h_vaspace,
        0x90f1_0106,
        COPY_PDES_BYTES,
    ) {
        Ok((s, _)) => s,
        Err(e) => e,
    };
    if st == NvStatus::OK {
        session.record_va_space(client, h_vaspace, pde3);
    }
    unsafe { nv_rs_gsp_log(session.pci, 86, st.0, (pde3 >> 12) as u32) };
    st
}

#[inline(never)]
fn setup_split_device_default_vas_after_alloc(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    h_device: u32,
    params: &[u8],
) -> NvStatus {
    let va_mode = if params.len() >= 52 {
        rd_u32_le(params, 48)
    } else {
        0
    };
    if va_mode == 2 {
        return NvStatus::OK;
    }
    let h_client_share = if params.len() >= 8 {
        rd_u32_le(params, 4)
    } else {
        0
    };
    if h_client_share != 0 && h_client_share != client {
        if let Some(shared_pde3) = session.find_device_default_vas_pdb(h_client_share, 0) {
            session.record_device_default_vas(client, h_device, shared_pde3);
            return NvStatus::OK;
        }
    }
    let Some(pde3) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde2) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde1) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(pde0) = session.alloc_vram(0x2000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    host_pramin_zero(host, pde3, 0x1000);
    host_pramin_zero(host, pde2, 0x1000);
    host_pramin_zero(host, pde1, 0x1000);
    host_pramin_zero(host, pde0, 0x2000);
    host_pramin_write64(host, pde3, ((pde2 >> 12) << 8) | 2);
    host_pramin_write64(host, pde2, ((pde1 >> 12) << 8) | 2);
    host_pramin_write64(host, pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
    host_flush_bus(host);

    // Match `gvaspaceCopyServerRmReservedPdesToServerRm_IMPL` (`gpu_vaspace.c:3518`):
    // temporarily alloc `0x90f1` with `NV_VASPACE_ALLOCATION_INDEX_GPU_DEVICE` (3),
    // send `0x90f1_0106` (`COPY_SERVER_RESERVED_PDES`), then free the temp handle.
    let tmp_vas = if h_device == 0x7f00_0001 {
        0x7f00_0002u32
    } else {
        0x7f00_0001u32
    };
    let mut va_params = [0u8; 56];
    wr_u32_le(&mut va_params, 0, 3); // NV_VASPACE_ALLOCATION_INDEX_GPU_DEVICE
    let alloc_st = forward_gsp_rm_alloc_raw(
        session,
        host,
        ws,
        client,
        h_device,
        tmp_vas,
        0x90f1,
        &mut va_params,
    );
    if alloc_st != NvStatus::OK {
        unsafe { nv_rs_gsp_log(session.pci, 86, alloc_st.0, 0xdead_0080) };
        return alloc_st;
    }

    const COPY_PDES_BYTES: usize = 184;
    let base = RM_CONTROL_HEADER_BYTES;
    zero_bytes_novec(&mut ws.tx_payload[base..base + COPY_PDES_BYTES]);
    wr_u64_le(&mut ws.tx_payload, base + 0x08, 0x20_0000);
    wr_u64_le(&mut ws.tx_payload, base + 0x10, SPLIT_VAS_SERVER_VA_START);
    wr_u64_le(
        &mut ws.tx_payload,
        base + 0x18,
        SPLIT_VAS_SERVER_VA_START + SPLIT_VAS_SERVER_VA_SIZE - 1,
    );
    wr_u32_le(&mut ws.tx_payload, base + 0x20, 4);
    let lvls = [
        (pde3, 32u64, 47u8),
        (pde2, 0x1000u64, 38u8),
        (pde1, 0x1000u64, 29u8),
        (pde0, 0x1000u64, 21u8),
    ];
    for (i, &(phys, sz, shift)) in lvls.iter().enumerate() {
        let off = base + 40 + i * 24;
        wr_u64_le(&mut ws.tx_payload, off, phys);
        wr_u64_le(&mut ws.tx_payload, off + 8, sz);
        wr_u32_le(&mut ws.tx_payload, off + 16, 1);
        ws.tx_payload[off + 20] = shift;
    }
    let st = match send_gsp_rm_control_in_ws(
        session,
        host,
        ws,
        client,
        tmp_vas,
        0x90f1_0106,
        COPY_PDES_BYTES,
    ) {
        Ok((s, _)) => s,
        Err(e) => e,
    };
    let free_payload = FreePayload {
        client,
        parent: h_device,
        object: tmp_vas,
        status: 0,
    };
    if let Ok(n) = free_payload.encode(&mut ws.tx_payload) {
        let _ = sysmem_rpc_call(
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
    }
    if st == NvStatus::OK {
        session.record_device_default_vas(client, h_device, pde3);
    }
    unsafe { nv_rs_gsp_log(session.pci, 86, st.0, (pde3 >> 12) as u32) };
    st
}

#[inline(never)]
fn ensure_fault_mthdbuf_size(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
) -> u32 {
    if session.fault_mthdbuf_size != 0 {
        return session.fault_mthdbuf_size;
    }
    let mut size = 0x1000u32;
    #[cfg(not(nv_rs_edu_guest))]
    if let Some(subdev) =
        unsafe { crate::rmapi_node::lookup_first_subdevice(client, session.gpu_id) }
    {
        let base = RM_CONTROL_HEADER_BYTES;
        zero_bytes_novec(&mut ws.tx_payload[base..base + 4]);
        if let Ok((NvStatus::OK, rx_len)) =
            send_gsp_rm_control_in_ws(session, host, ws, client, subdev, 0x2080_2a08, 4)
        {
            if rx_len >= base + 4 {
                let queried = rd_u32_le(&ws.rx_payload, base);
                if queried >= 0x1000 {
                    size = queried;
                }
            }
        }
    }
    let aligned = (size + 0xfff) & !0xfff;
    session.fault_mthdbuf_size = aligned;
    aligned
}

#[inline(never)]
fn resolve_runlist_id(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    engine_type: u32,
) -> u32 {
    let idx = engine_type as usize;
    if !session.engine_runlists_loaded {
        #[cfg(not(nv_rs_edu_guest))]
        let target = unsafe { crate::rmapi_node::lookup_first_subdevice(client, session.gpu_id) }
            .map(|subdev| (client, subdev))
            .or_else(|| {
                let ic = session.static_info_620.internal_client;
                let isub = session.static_info_620.internal_subdevice;
                if ic != 0 && isub != 0 {
                    Some((ic, isub))
                } else {
                    None
                }
            });
        #[cfg(nv_rs_edu_guest)]
        let target: Option<(u32, u32)> = None;
        if let Some((q_client, q_subdev)) = target {
            const DEVINFO_BYTES: usize = 3468;
            const ENTRY_STRIDE: usize = 108;
            let base = RM_CONTROL_HEADER_BYTES;
            let mut base_index = 0u32;
            while base_index < 256 {
                zero_bytes_novec(&mut ws.tx_payload[base..base + DEVINFO_BYTES]);
                wr_u32_le(&mut ws.tx_payload, base, base_index);
                match send_gsp_rm_control_in_ws(
                    session,
                    host,
                    ws,
                    q_client,
                    q_subdev,
                    0x2080_1112,
                    DEVINFO_BYTES,
                ) {
                    Ok((NvStatus::OK, rx_len)) if rx_len >= base + 12 => {
                        session.engine_runlists_loaded = true;
                        let num = (rd_u32_le(&ws.rx_payload, base + 4) as usize).min(32);
                        let b_more = ws.rx_payload[base + 8] != 0;
                        for e in 0..num {
                            let eoff = base + 12 + e * ENTRY_STRIDE;
                            if eoff + 60 > rx_len {
                                break;
                            }
                            let rm_eng = rd_u32_le(&ws.rx_payload, eoff + 8) as usize;
                            let rl = rd_u32_le(&ws.rx_payload, eoff + 12);
                            let rl_pri = rd_u32_le(&ws.rx_payload, eoff + 44);
                            let chram_pri = rd_u32_le(&ws.rx_payload, eoff + 56);
                            if rm_eng < MAX_RM_ENGINE_TYPES {
                                session.engine_runlists[rm_eng] = rl;
                            }
                            if (rl as usize) < session.runlist_pri_bases.len() {
                                if rl_pri != 0 {
                                    session.runlist_pri_bases[rl as usize] = rl_pri;
                                }
                                if chram_pri != 0 {
                                    session.chram_pri_bases[rl as usize] = chram_pri;
                                }
                            }
                        }
                        if !b_more || num == 0 {
                            break;
                        }
                        base_index = base_index.saturating_add(32);
                    }
                    _ => break,
                }
            }
        }
    }
    if idx < MAX_RM_ENGINE_TYPES && session.engine_runlists[idx] != RUNLIST_UNSET {
        session.engine_runlists[idx]
    } else {
        0
    }
}

#[inline(never)]
fn alloc_tsg_gsp(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 32 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let Some(grp_id) = session.next_grp_id() else {
        return nv_rs_core::rmapi::status::NO_FREE_FIFOS;
    };
    let mb_sz = u64::from(ensure_fault_mthdbuf_size(session, host, ws, client));
    let Some(mb0) = session.alloc_vram(mb_sz, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let Some(mb1) = session.alloc_vram(mb_sz, 0x1000) else {
        session.free_vram(mb0, mb_sz);
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    host_pramin_zero(host, mb0, mb_sz);
    host_pramin_zero(host, mb1, mb_sz);
    host_flush_bus(host);

    let err_ctx = rd_u32_le(params, 0);
    let ecc_ctx = rd_u32_le(params, 4);
    let eng_type = rd_u32_le(params, 12);
    // NV_KERNELCHANNELGROUP_ALLOC_INTERNALFLAGS: _TSG_ID (15:0), _TSG_ID_VALID (16:16 = 1).
    wr_u32_le(params, 28, (1 << 16) | (grp_id & 0xffff));

    let st = forward_gsp_rm_alloc_raw(session, host, ws, client, parent, object, class, params);
    if st != NvStatus::OK {
        session.free_vram(mb0, mb_sz);
        session.free_vram(mb1, mb_sz);
        unsafe { nv_rs_gsp_log(session.pci, 88, st.0, grp_id) };
        return st;
    }

    // NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS (0xa06c_010a, 88 bytes)
    const PROMOTE_BYTES: usize = 88;
    let base = RM_CONTROL_HEADER_BYTES;
    zero_bytes_novec(&mut ws.tx_payload[base..base + PROMOTE_BYTES]);
    for (i, &mb) in [mb0, mb1].iter().enumerate() {
        let off = base + i * 32;
        wr_u64_le(&mut ws.tx_payload, off + 0x00, mb);
        wr_u64_le(&mut ws.tx_payload, off + 0x08, mb_sz);
        wr_u64_le(&mut ws.tx_payload, off + 0x10, 1); // alignment = 1
        wr_u32_le(&mut ws.tx_payload, off + 0x18, 2); // ADDR_FBMEM
        wr_u32_le(&mut ws.tx_payload, off + 0x1c, 1); // NV_MEMORY_UNCACHED
    }
    wr_u32_le(&mut ws.tx_payload, base + 80, 2); // numValidEntries = 2
    let p_st = match send_gsp_rm_control_in_ws(
        session,
        host,
        ws,
        client,
        object,
        0xa06c_010a,
        PROMOTE_BYTES,
    ) {
        Ok((s, _)) => s,
        Err(e) => e,
    };
    unsafe { nv_rs_gsp_log(session.pci, 88, p_st.0, grp_id | 0x8000_0000) };
    if p_st == NvStatus::OK {
        session.record_tsg(GspTsg {
            client,
            handle: object,
            grp_id,
            engine_type: eng_type,
            mthdbuf: [mb0, mb1],
            mthdbuf_size: mb_sz,
            error_ctx: err_ctx,
            ecc_error_ctx: ecc_ctx,
        });
    } else {
        session.free_vram(mb0, mb_sz);
        session.free_vram(mb1, mb_sz);
    }
    p_st
}

struct ChannelMemDescInfo {
    is_ctxdma: bool,
    is_video: bool,
    tok_or_phys: u64,
    dma_off: u64,
    gpu_addr: u64,
    len: u64,
    as_type: u32,
    cache: u32,
}

#[inline(never)]
fn resolve_channel_mem_desc(gpu_id: u32, client: u32, handle: u32) -> Option<ChannelMemDescInfo> {
    #[cfg(not(nv_rs_edu_guest))]
    {
        let (is_ctxdma, is_video, _mem_gpu, token_or_off, dma_off, len) =
            unsafe { crate::rmapi_node::lookup_context_dma_or_memory(client, handle) }?;
        if is_video {
            Some(ChannelMemDescInfo {
                is_ctxdma,
                is_video: true,
                tok_or_phys: token_or_off,
                dma_off: 0,
                gpu_addr: token_or_off,
                len,
                as_type: 2,
                cache: 1,
            })
        } else {
            let mut dma = 0u64;
            let rc = unsafe {
                nv_rs_rmapi_os_page_dma(gpu_id, token_or_off, dma_off / 0x1000, &mut dma)
            };
            if rc != 0 {
                return None;
            }
            Some(ChannelMemDescInfo {
                is_ctxdma,
                is_video: false,
                tok_or_phys: token_or_off,
                dma_off,
                gpu_addr: dma + (dma_off & 0xfff),
                len,
                as_type: 1,
                cache: 0,
            })
        }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, client, handle);
        None
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn alloc_channel_gsp(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    admin: bool,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 376 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let Some(chid) = session.next_chid(client) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    let in_flags = rd_u32_le(params, 20);
    let runqueue = ((in_flags >> 4) & 1) as usize;
    let tsg_opt = session.find_tsg(client, parent);
    let internal_grp_id = if tsg_opt.is_none() {
        let Some(gid) = session.next_grp_id() else {
            return nv_rs_core::rmapi::status::NO_FREE_FIFOS;
        };
        gid
    } else {
        0
    };
    let Some(inst_vram) = session.alloc_vram(0x1000, 0x1000) else {
        return nv_rs_core::rmapi::status::NO_MEMORY;
    };
    host_pramin_zero(host, inst_vram, 0x1000);
    host_flush_bus(host);

    // Resolve USERD from hUserdMemory[0] (+36) & userdOffset[0] (+72).
    let h_userd = rd_u32_le(params, 36);
    let userd_off = rd_u64_le(params, 72);
    if h_userd == 0 {
        return NvStatus::INVALID_ARGUMENT;
    }
    #[cfg(not(nv_rs_edu_guest))]
    let userd_info = unsafe { crate::rmapi_node::lookup_memory(client, h_userd) };
    #[cfg(nv_rs_edu_guest)]
    let userd_info: Option<(bool, u32, u64, u64, u8)> = None;
    let Some((userd_is_vid, _ugpu, userd_tok, userd_mem_sz, _)) = userd_info else {
        return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
    };
    if userd_off.saturating_add(512) > userd_mem_sz {
        return nv_rs_core::rmapi::status::INVALID_ADDRESS;
    }
    let (userd_base, userd_as, userd_cache) = if userd_is_vid {
        (userd_tok + userd_off, 2u32, 1u32)
    } else {
        let mut dma = 0u64;
        #[cfg(not(nv_rs_edu_guest))]
        let rc = unsafe {
            nv_rs_rmapi_os_page_dma(session.gpu_id, userd_tok, userd_off / 0x1000, &mut dma)
        };
        #[cfg(nv_rs_edu_guest)]
        let rc = 1u32;
        if rc != 0 {
            return nv_rs_core::rmapi::status::INVALID_ADDRESS;
        }
        (dma + (userd_off & 0xfff), 1u32, 0u32)
    };

    // Fault method buffer (from TSG or allocated for device-parented channel).
    let (mb_base, mb_sz, mb_owned) = if let Some(ref t) = tsg_opt {
        (t.mthdbuf[runqueue.min(1)], t.mthdbuf_size, 0u64)
    } else {
        let sz = u64::from(ensure_fault_mthdbuf_size(session, host, ws, client));
        let Some(mb) = session.alloc_vram(sz, 0x1000) else {
            session.free_vram(inst_vram, 0x1000);
            return nv_rs_core::rmapi::status::NO_MEMORY;
        };
        host_pramin_zero(host, mb, sz);
        host_flush_bus(host);
        (mb, sz, mb)
    };

    // Error notifier & ECC error notifier.
    let h_err = {
        let h = rd_u32_le(params, 0);
        if h != 0 {
            h
        } else {
            tsg_opt.map_or(0, |t| t.error_ctx)
        }
    };
    let h_ecc = {
        let h = rd_u32_le(params, 148);
        if h != 0 {
            h
        } else {
            tsg_opt.map_or(0, |t| t.ecc_error_ctx)
        }
    };

    let mut err_has = false;
    let mut err_is_video = false;
    let mut err_tok_or_phys = 0u64;
    let mut err_off = 0u64;
    let mut err_len = 0u64;
    let err_type = if h_err == 0 {
        zero_bytes_novec(&mut params[256..280]);
        1u32 // ERROR_NOTIFIER_TYPE_NONE
    } else if let Some(d) = resolve_channel_mem_desc(session.gpu_id, client, h_err) {
        wr_u64_le(params, 256, d.gpu_addr);
        wr_u64_le(params, 264, d.len);
        wr_u32_le(params, 272, d.as_type);
        wr_u32_le(params, 276, d.cache);
        err_has = true;
        err_is_video = d.is_video;
        err_tok_or_phys = d.tok_or_phys;
        err_off = d.dma_off;
        err_len = d.len;
        if d.is_ctxdma {
            2
        } else {
            3
        }
    } else {
        return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
    };

    let ecc_type = if h_ecc == 0 {
        zero_bytes_novec(&mut params[280..304]);
        1u32 // ERROR_NOTIFIER_TYPE_NONE
    } else if let Some(d) = resolve_channel_mem_desc(session.gpu_id, client, h_ecc) {
        wr_u64_le(params, 280, d.gpu_addr);
        wr_u64_le(params, 288, d.len);
        wr_u32_le(params, 296, d.as_type);
        wr_u32_le(params, 300, d.cache);
        if d.is_ctxdma {
            2
        } else {
            3
        }
    } else {
        return nv_rs_core::rmapi::status::OBJECT_NOT_FOUND;
    };

    let chan_eng_type = {
        let raw = rd_u32_le(params, 136);
        if raw != 0 {
            raw
        } else {
            tsg_opt.map_or(1, |t| t.engine_type)
        }
    };

    // Clear hObjectBuffer (+4) & hPhysChannelGroup (+248).
    wr_u32_le(params, 4, 0);
    wr_u32_le(params, 248, 0);
    // Sync ChID via NVOS04_FLAGS_CHANNEL_USERD_INDEX_*.
    let chid_mask = (1 << 11) | (1 << 21) | (0x1ff << 12) | (0x7 << 8);
    let new_flags =
        (in_flags & !chid_mask) | (1 << 21) | (((chid / 8) & 0x1ff) << 12) | ((chid & 0x7) << 8);
    wr_u32_le(params, 20, new_flags);

    // instanceMem (+152), userdMem (+176), ramfcMem (+200), mthdbufMem (+224)
    wr_u64_le(params, 152, inst_vram);
    wr_u64_le(params, 160, 0x1000);
    wr_u32_le(params, 168, 2); // ADDR_FBMEM
    wr_u32_le(params, 172, 1); // NV_MEMORY_UNCACHED

    wr_u64_le(params, 176, userd_base);
    wr_u64_le(params, 184, 512);
    wr_u32_le(params, 192, userd_as);
    wr_u32_le(params, 196, userd_cache);

    wr_u64_le(params, 200, inst_vram);
    wr_u64_le(params, 208, 512);
    wr_u32_le(params, 216, 2);
    wr_u32_le(params, 220, 1);

    wr_u64_le(params, 224, mb_base);
    wr_u64_le(params, 232, mb_sz);
    wr_u32_le(params, 240, 2);
    wr_u32_le(params, 244, 1);

    let priv_lvl = if admin { 1u32 } else { 0u32 };
    let mut internal_flags = (priv_lvl & 3) | ((err_type & 3) << 2) | ((ecc_type & 3) << 4);
    if internal_grp_id != 0 {
        internal_flags |= (1 << 24) | ((internal_grp_id & 0xffff) << 8);
    }
    wr_u32_le(params, 252, internal_flags);

    #[cfg(not(nv_rs_edu_guest))]
    let pid = unsafe { nv_rs_current_tgid() };
    #[cfg(nv_rs_edu_guest)]
    let pid = 1000u32;
    wr_u32_le(params, 304, pid.max(1));
    wr_u32_le(params, 308, 0);

    let st = forward_gsp_rm_alloc_raw(session, host, ws, client, parent, object, class, params);
    if st == NvStatus::OK {
        session.record_channel(GspChannel {
            client,
            handle: object,
            chid,
            guest_chid: chid,
            runlist_id: 0,
            engine_type: chan_eng_type,
            internal_grp_id,
            notif_index: 1,
            err_gfid: 0,
            err_has,
            err_is_video,
            err_tok_or_phys,
            err_off,
            err_len,
            inst_vram,
            inst_gpa: 0,
            inst_is_sysmem: false,
            userd_spa: 0,
            userd_gpa: 0,
            userd_is_sysmem: false,
            mthdbuf: mb_owned,
            mthdbuf_size: if mb_owned != 0 { mb_sz } else { 0 },
        });
    } else {
        session.free_vram(inst_vram, 0x1000);
        if mb_owned != 0 {
            session.free_vram(mb_owned, mb_sz);
        }
    }
    unsafe { nv_rs_gsp_log(session.pci, 87, st.0, chid) };
    st
}

#[inline(never)]
fn forward_alloc_escape(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    gfid: u32,
    admin: bool,
    top: &mut [u8],
    params: &mut [u8],
) -> NvStatus {
    let mut client = rd_u32_le(top, 0);
    let parent = rd_u32_le(top, 4);
    let mut object = rd_u32_le(top, 8);
    let class = rd_u32_le(top, 12);
    if class == 0x0000 || class == 0x0041 {
        if client == 0 {
            client = if object != 0 {
                object
            } else {
                next_client_handle()
            };
        }
        if object == 0 {
            object = client;
        }
        return match session.ensure_client_registered(client, host, ws) {
            Ok(()) => {
                wr_u32_le(top, 0, client);
                wr_u32_le(top, 8, object);
                NvStatus::OK
            }
            Err(e) => e,
        };
    }
    if let Err(e) = session.ensure_client_registered(client, host, ws) {
        return e;
    }
    if class == 0xa06c {
        return alloc_tsg_gsp(session, host, ws, client, parent, object, class, params);
    }
    if matches!(
        class,
        0xc36f | 0xc46f | 0xc56f | 0xc76f | 0xc86f | 0xc96f | 0xca6f | 0xcb6f
    ) {
        return alloc_channel_gsp(
            session, host, ws, admin, client, parent, object, class, params,
        );
    }
    let st = forward_gsp_rm_alloc_raw(session, host, ws, client, parent, object, class, params);
    if st == NvStatus::OK && class == 0x90f1 {
        if gfid == 0 {
            let pde_st = setup_split_vas_after_alloc(session, host, ws, client, object, params);
            if pde_st != NvStatus::OK {
                return pde_st;
            }
        }
    } else if st == NvStatus::OK && class == 0x80 {
        if gfid > 0 {
            session.record_vf_device(client, object);
        } else {
            let pde_st =
                setup_split_device_default_vas_after_alloc(session, host, ws, client, object, params);
            if pde_st != NvStatus::OK {
                return pde_st;
            }
        }
    } else if st == NvStatus::OK && is_compute_class(class) {
        let chid = session
            .find_channel_mut(client, parent)
            .map_or(1, |c| c.chid);
        session.record_compute_obj(client, object, chid);
    }
    st
}

/// Forwards an RM ioctl escape (`ALLOC` `0x2b`, `CONTROL` `0x2a`, `FREE` `0x29`,
/// `DUP_OBJECT` `0x34`, `IDLE_CHANNELS` `0x41`) over the live GSP-RM sysmem command queue.
#[inline(never)]
pub fn forward_escape(
    gpu_id: u32,
    escape: u32,
    admin: bool,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<NvStatus> {
    forward_escape_gfid(gpu_id, 0, escape, admin, top, params, nested)
}

/// Forwards an RM ioctl escape on behalf of PF (`gfid == 0`) or a specific SR-IOV VF (`gfid > 0`).
#[inline(never)]
pub fn forward_escape_gfid(
    gpu_id: u32,
    gfid: u32,
    escape: u32,
    admin: bool,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<NvStatus> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    match escape {
        0x29 if top.len() >= 0x10 => {
            let client = rd_u32_le(top, 0);
            let parent = rd_u32_le(top, 4);
            let object = rd_u32_le(top, 8);
            if client != 0 && object == client {
                session.free_client_if_registered(client);
                return None;
            }
            if !session.has_client(client) {
                return None;
            }
            let payload = FreePayload {
                client,
                parent,
                object,
                status: 0,
            };
            let st = match payload.encode(&mut ws.tx_payload) {
                Ok(n) => sysmem_rpc_call(
                    session.abi,
                    &mut session.queue,
                    &mut session.shared,
                    &mut host,
                    &mut ws.scratch,
                    &mut ws.nvdm_buf,
                    func::FREE,
                    &ws.tx_payload[..n],
                    &mut ws.rx_payload,
                    FREE_PAYLOAD_BYTES,
                    GSP_RPC_POLL_ITERS,
                )
                .map(|(s, _)| s)
                .unwrap_or_else(|e| e),
                Err(_) => NvStatus::INVALID_ARGUMENT,
            };
            session.remove_object_tracking(client, object);
            wr_u32_le(top, 12, st.0);
            Some(st)
        }
        0x2a if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 4);
            let cmd = rd_u32_le(top, 8);
            let st = dispatch_gsp_rm_control_gfid(
                session,
                &mut host,
                ws,
                gfid,
                client,
                object,
                cmd,
                params,
                nested,
            );
            wr_u32_le(top, 28, st.0);
            Some(st)
        }
        0x2b if top.len() >= 0x20 => {
            let status_off = if top.len() >= 0x30 { 40 } else { 28 };
            let st = forward_alloc_escape(session, &mut host, ws, gfid, admin, top, params);
            wr_u32_le(top, status_off, st.0);
            Some(st)
        }
        0x34 if top.len() >= 0x1c => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 8);
            let client_src = rd_u32_le(top, 12);
            let object_src = rd_u32_le(top, 16);
            let st = if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
                e
            } else if let Err(e) = session.ensure_client_registered(client_src, &mut host, ws) {
                e
            } else {
                let payload = DupObjectPayload {
                    client,
                    parent: rd_u32_le(top, 4),
                    object,
                    client_src,
                    object_src,
                    flags: rd_u32_le(top, 20),
                    status: 0,
                };
                match payload.encode(&mut ws.tx_payload) {
                    Ok(n) => sysmem_rpc_call(
                        session.abi,
                        &mut session.queue,
                        &mut session.shared,
                        &mut host,
                        &mut ws.scratch,
                        &mut ws.nvdm_buf,
                        func::DUP_OBJECT,
                        &ws.tx_payload[..n],
                        &mut ws.rx_payload,
                        DUP_OBJECT_PAYLOAD_BYTES,
                        GSP_RPC_POLL_ITERS,
                    )
                    .map(|(s, _)| s)
                    .unwrap_or_else(|e| e),
                    Err(_) => NvStatus::INVALID_ARGUMENT,
                }
            };
            if st == NvStatus::OK {
                if let Some(pde3) = session.find_va_space_pdb(client_src, object_src) {
                    session.record_va_space(client, object, pde3);
                }
            }
            wr_u32_le(top, 24, st.0);
            Some(st)
        }
        0x57 if top.len() >= 0x40 => {
            let client = rd_u32_le(top, 0x00);
            let st = if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
                e
            } else {
                let payload = MapMemoryDmaPayload {
                    client,
                    device: rd_u32_le(top, 0x04),
                    dma: rd_u32_le(top, 0x08),
                    memory: rd_u32_le(top, 0x0c),
                    offset: rd_u64_le(top, 0x10),
                    length: rd_u64_le(top, 0x18),
                    flags: rd_u32_le(top, 0x20),
                    dma_offset: rd_u64_le(top, 0x28),
                };
                match payload.encode(&mut ws.tx_payload) {
                    Ok(n) => match sysmem_rpc_call(
                        session.abi,
                        &mut session.queue,
                        &mut session.shared,
                        &mut host,
                        &mut ws.scratch,
                        &mut ws.nvdm_buf,
                        func::MAP_MEMORY_DMA,
                        &ws.tx_payload[..n],
                        &mut ws.rx_payload,
                        MAP_MEMORY_DMA_PAYLOAD_BYTES,
                        GSP_RPC_POLL_ITERS,
                    ) {
                        Ok((s, rx_len)) => {
                            if s == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
                                if let Ok(decoded) =
                                    MapMemoryDmaPayload::decode(&ws.rx_payload[..rx_len])
                                {
                                    wr_u64_le(top, 0x28, decoded.dma_offset);
                                }
                            }
                            s
                        }
                        Err(e) => e,
                    },
                    Err(_) => NvStatus::INVALID_ARGUMENT,
                }
            };
            wr_u32_le(top, 0x38, st.0);
            Some(st)
        }
        0x58 if top.len() >= 0x30 => {
            let client = rd_u32_le(top, 0x00);
            let st = if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
                e
            } else {
                let req_len = if session.abi == GspAbiVersion::R620 {
                    0x30usize
                } else {
                    0x28usize
                };
                zero_bytes_novec(&mut ws.tx_payload[..req_len]);
                copy_bytes_novec(&mut ws.tx_payload[..req_len], &top[..req_len]);
                if session.abi == GspAbiVersion::R620 {
                    wr_u32_le(&mut ws.tx_payload, 0x28, 0);
                }
                sysmem_rpc_call(
                    session.abi,
                    &mut session.queue,
                    &mut session.shared,
                    &mut host,
                    &mut ws.scratch,
                    &mut ws.nvdm_buf,
                    func::UNMAP_MEMORY_DMA,
                    &ws.tx_payload[..req_len],
                    &mut ws.rx_payload,
                    req_len,
                    GSP_RPC_POLL_ITERS,
                )
                .map(|(s, _)| s)
                .unwrap_or_else(|e| e)
            };
            wr_u32_le(top, 0x28, st.0);
            Some(st)
        }
        0x41 if top.len() >= 0x38 => {
            let client = rd_u32_le(top, 0x00);
            let device = rd_u32_le(top, 0x04);
            let channel = rd_u32_le(top, 0x08);
            let num_channels = rd_u32_le(top, 0x0c);
            let flags = rd_u32_le(top, 0x28);
            let timeout = rd_u32_le(top, 0x2c);
            let st = match (flags >> 4) & 0xf {
                0 => {
                    let n = num_channels as usize;
                    let total = 12usize.saturating_add(n.saturating_mul(12));
                    if n == 0 {
                        NvStatus::OK
                    } else if params.len() < n.saturating_mul(12) || total > ws.tx_payload.len() {
                        NvStatus::INVALID_ARGUMENT
                    } else if (0..n).any(|i| rd_u32_le(params, i * 4) != client) {
                        // OpenRM kernel_idle_channels.c:148 (`hClient != phClients[chanIdx]`)
                        NvStatus(0x1b)
                    } else if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
                        e
                    } else {
                        zero_bytes_novec(&mut ws.tx_payload[..total]);
                        wr_u32_le(&mut ws.tx_payload, 0x00, flags);
                        wr_u32_le(&mut ws.tx_payload, 0x04, timeout);
                        wr_u32_le(&mut ws.tx_payload, 0x08, num_channels);
                        for i in 0..n {
                            let c = rd_u32_le(params, i * 4);
                            let d = rd_u32_le(params, n * 4 + i * 4);
                            let ch = rd_u32_le(params, n * 8 + i * 4);
                            wr_u32_le(&mut ws.tx_payload, 12 + i * 12, c);
                            wr_u32_le(&mut ws.tx_payload, 16 + i * 12, d);
                            wr_u32_le(&mut ws.tx_payload, 20 + i * 12, ch);
                        }
                        sysmem_rpc_call(
                            session.abi,
                            &mut session.queue,
                            &mut session.shared,
                            &mut host,
                            &mut ws.scratch,
                            &mut ws.nvdm_buf,
                            func::IDLE_CHANNELS,
                            &ws.tx_payload[..total],
                            &mut ws.rx_payload,
                            12,
                            GSP_RPC_POLL_ITERS,
                        )
                        .map(|(s, _)| s)
                        .unwrap_or_else(|e| e)
                    }
                }
                1 => {
                    if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
                        e
                    } else {
                        zero_bytes_novec(&mut ws.tx_payload[..24]);
                        wr_u32_le(&mut ws.tx_payload, 0x00, flags);
                        wr_u32_le(&mut ws.tx_payload, 0x04, timeout);
                        wr_u32_le(&mut ws.tx_payload, 0x08, 1);
                        wr_u32_le(&mut ws.tx_payload, 0x0c, client);
                        wr_u32_le(&mut ws.tx_payload, 0x10, device);
                        wr_u32_le(&mut ws.tx_payload, 0x14, channel);
                        sysmem_rpc_call(
                            session.abi,
                            &mut session.queue,
                            &mut session.shared,
                            &mut host,
                            &mut ws.scratch,
                            &mut ws.nvdm_buf,
                            func::IDLE_CHANNELS,
                            &ws.tx_payload[..24],
                            &mut ws.rx_payload,
                            12,
                            GSP_RPC_POLL_ITERS,
                        )
                        .map(|(s, _)| s)
                        .unwrap_or_else(|e| e)
                    }
                }
                _ => nv_rs_core::rmapi::status::INVALID_FLAGS,
            };
            wr_u32_le(top, 0x30, st.0);
            Some(st)
        }
        _ => None,
    }
}

#[inline(never)]
fn query_pf_ctrl_into(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    out: &mut [u8],
) -> NvStatus {
    let base = RM_CONTROL_HEADER_BYTES;
    let plen = out.len();
    if base.saturating_add(plen) > ws.tx_payload.len() {
        return NvStatus::INVALID_ARGUMENT;
    }
    zero_bytes_novec(&mut ws.tx_payload[base..base + plen]);
    match send_gsp_rm_control_in_ws(session, host, ws, client, object, cmd, plen) {
        Ok((st, rx_len)) => {
            if st == NvStatus::OK && rx_len > base {
                let copy_len = (rx_len - base).min(plen);
                copy_bytes_novec(&mut out[..copy_len], &ws.rx_payload[base..base + copy_len]);
            } else if st != NvStatus::OK {
                unsafe { nv_rs_gsp_log(session.pci, 88, cmd, st.0) };
            }
            st
        }
        Err(e) => {
            unsafe { nv_rs_gsp_log(session.pci, 89, cmd, e.0) };
            e
        }
    }
}

#[inline(never)]
fn query_pf_ctrl_with_u32_in(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    object: u32,
    cmd: u32,
    in_u32: u32,
    out: &mut [u8],
) -> NvStatus {
    let base = RM_CONTROL_HEADER_BYTES;
    let plen = out.len();
    if plen < 4 || base.saturating_add(plen) > ws.tx_payload.len() {
        return NvStatus::INVALID_ARGUMENT;
    }
    zero_bytes_novec(&mut ws.tx_payload[base..base + plen]);
    wr_u32_le(&mut ws.tx_payload, base, in_u32);
    match send_gsp_rm_control_in_ws(session, host, ws, client, object, cmd, plen) {
        Ok((st, rx_len)) => {
            if st == NvStatus::OK && rx_len > base {
                let copy_len = (rx_len - base).min(plen);
                copy_bytes_novec(&mut out[..copy_len], &ws.rx_payload[base..base + copy_len]);
            } else if st != NvStatus::OK {
                unsafe { nv_rs_gsp_log(session.pci, 88, cmd, st.0) };
            }
            st
        }
        Err(e) => {
            unsafe { nv_rs_gsp_log(session.pci, 89, cmd, e.0) };
            e
        }
    }
}

#[inline(never)]
fn populate_vgpu_intr_tables_from_kernel(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    subdev: u32,
    sd: &mut [u8],
    notif_count: usize,
) {
    const BASE: usize = RM_CONTROL_HEADER_BYTES;
    const KTBL_SZ: usize = 0x850;
    zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + KTBL_SZ]);
    let mut has_kernel_intr = false;
    let mut max_notif_vec = 0u32;

    if let Ok((NvStatus::OK, rx_len)) =
        send_gsp_rm_control_in_ws(session, host, ws, client, subdev, 0x2080_0a5c, KTBL_SZ)
    {
        if rx_len >= BASE + KTBL_SZ {
            has_kernel_intr = true;
            copy_bytes_novec(
                &mut sd[0x12648..0x12648 + 0x40],
                &ws.rx_payload[BASE + 0x808..BASE + 0x848],
            );
            let table_len = (rd_u32_le(&ws.rx_payload, BASE) as usize).min(128);
            let mut static_cnt = 0usize;
            let mut has_doorbell = false;
            let mut max_static_vec = 0u32;

            for i in 0..table_len {
                let eoff = BASE + 4 + i * 16;
                let eng_idx = u16::from_le_bytes([ws.rx_payload[eoff], ws.rx_payload[eoff + 1]]);
                let pmc_mask = rd_u32_le(&ws.rx_payload, eoff + 4);
                let vec_stall = rd_u32_le(&ws.rx_payload, eoff + 8);
                let vec_nonstall = rd_u32_le(&ws.rx_payload, eoff + 12);
                let intr_type = match eng_idx {
                    61 => 1,  // NV2080_INTR_TYPE_NON_REPLAYABLE_FAULT
                    63 => 2,  // NV2080_INTR_TYPE_NON_REPLAYABLE_FAULT_ERROR
                    64 => 3,  // NV2080_INTR_TYPE_INFO_FAULT
                    59 => 4,  // NV2080_INTR_TYPE_REPLAYABLE_FAULT
                    62 => 5,  // NV2080_INTR_TYPE_REPLAYABLE_FAULT_ERROR
                    60 => 6,  // NV2080_INTR_TYPE_ACCESS_CNTR
                    1 => 7,   // NV2080_INTR_TYPE_TMR
                    73 => 8,  // NV2080_INTR_TYPE_CPU_DOORBELL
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
                    wr_u32_le(sd, dst, intr_type);
                    wr_u32_le(sd, dst + 4, pmc_mask);
                    wr_u32_le(sd, dst + 8, v);
                    wr_u32_le(sd, dst + 12, v);
                    static_cnt += 1;
                }
            }
            if !has_doorbell && static_cnt < 32 {
                let dst = 0xbca0 + 4 + static_cnt * 16;
                wr_u32_le(sd, dst, 8);
                wr_u32_le(sd, dst + 4, u32::MAX);
                wr_u32_le(sd, dst + 8, 129);
                wr_u32_le(sd, dst + 12, 129);
                static_cnt += 1;
            }
            wr_u32_le(sd, 0xbca0, static_cnt as u32);
            let raw_gin = rd_u32_le(&ws.rx_payload, BASE + 0x848);
            let safe_gin = if raw_gin < 256 { raw_gin } else { 255 };
            wr_u32_le(sd, 0xbca0 + 0x204, safe_gin);

            // Resolve temporary `mc_eng` tags stored in `sd[0x1580 + 4 + k*8 + 4]`
            // to actual `< 256` non-stall CPU leaf vectors from `0x2080_0a5c`.
            for k in 0..notif_count {
                let mc_eng = rd_u32_le(sd, 0x1580 + 4 + k * 8 + 4);
                let mut found = u32::MAX;
                for i in 0..table_len {
                    let eoff = BASE + 4 + i * 16;
                    let eng_idx =
                        u32::from(u16::from_le_bytes([ws.rx_payload[eoff], ws.rx_payload[eoff + 1]]));
                    if eng_idx == mc_eng {
                        let vec_nonstall = rd_u32_le(&ws.rx_payload, eoff + 12);
                        if vec_nonstall < 256 {
                            found = vec_nonstall;
                        }
                        break;
                    }
                }
                if found < 256 && found > max_notif_vec {
                    max_notif_vec = found;
                }
                wr_u32_le(sd, 0x1580 + 4 + k * 8 + 4, found);
            }
            unsafe {
                nv_rs_gsp_log(
                    session.pci,
                    91,
                    ((static_cnt as u32) << 16) | (table_len as u32),
                    (max_static_vec << 16) | (safe_gin & 0xffff),
                );
            }
        }
    }

    if !has_kernel_intr {
        let _ = query_pf_ctrl_into(
            session,
            host,
            ws,
            client,
            subdev,
            0x2080_170d,
            &mut sd[0x1580..0x1580 + 0x804],
        );
        let _ = query_pf_ctrl_into(
            session,
            host,
            ws,
            client,
            subdev,
            0x2080_170e,
            &mut sd[0xbca0..0xbca0 + 0x208],
        );
        let _ = query_pf_ctrl_into(
            session,
            host,
            ws,
            client,
            subdev,
            0x2080_170f,
            &mut sd[0x12648..0x12648 + 0x40],
        );
        for k in 0..notif_count {
            wr_u32_le(sd, 0x1580 + 4 + k * 8 + 4, u32::MAX);
        }
    }
    unsafe {
        nv_rs_gsp_log(
            session.pci,
            90,
            rd_u32_le(sd, 0x1de0 + 0xd84),
            (notif_count as u32) | ((max_notif_vec & 0xffff) << 16),
        );
    }
}

/// Populates the 620.73.04 `GET_STATIC_DATA` (77,500 B) and `GET_CONSOLIDATED_GR_STATIC_INFO`
/// (134,512 B) wire blobs from the live PF `GspRpcSession` + VF profile overrides.
#[inline(never)]
pub fn populate_vgpu_static_blobs(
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
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    if !session.active
        || !session.has_static_info
        || session.pci.is_null()
        || session.workspace.is_null()
    {
        return false;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let client = session.static_info_620.internal_client;
    let dev = session.static_info_620.internal_device;
    let subdev = session.static_info_620.internal_subdevice;
    if client == 0 || dev == 0 || subdev == 0 {
        return false;
    }

    zero_bytes_novec(sd);
    zero_bytes_novec(gr);

    // --- 1. GET_CONSOLIDATED_GR_STATIC_INFO (0x20d70 = 134,512 bytes) ---
    let gr_direct: [(usize, usize, u32); 12] = [
        (0x00000, 0x00fc0, 0x2080_0a2a), // STATIC_KGR_GET_INFO
        (0x00fc0, 0x14020, 0x2080_0a22), // STATIC_KGR_GET_GLOBAL_SM_ORDER
        (0x14fe0, 0x00060, 0x2080_0a2e), // STATIC_KGR_GET_ROP_INFO
        (0x15040, 0x00800, 0x2080_0a30), // STATIC_KGR_GET_PPC_MASKS
        (0x15840, 0x00680, 0x2080_0a32), // STATIC_KGR_GET_CONTEXT_BUFFERS_INFO
        (0x15ec0, 0x00048, 0x2080_0a34), // STATIC_KGR_GET_SM_ISSUE_RATE_MODIFIER
        (0x15f08, 0x03fe0, 0x2080_0b03), // STATIC_KGR_GET_SM_ISSUE_RATE_MODIFIER_V2
        (0x1cb28, 0x00140, 0x2080_0a2c), // STATIC_KGR_GET_ZCULL_INFO
        (0x1cc68, 0x00020, 0x2080_0a3d), // STATIC_KGR_GET_FECS_RECORD_SIZE
        (0x1cc88, 0x00100, 0x2080_0a3f), // STATIC_KGR_GET_FECS_TRACE_DEFINES
        (0x1cd88, 0x00008, 0x2080_0a48), // STATIC_KGR_GET_PDB_PROPERTIES
        (0x1cd90, 0x03fe0, 0x2080_0b05), // STATIC_KGR_GET_SM_ISSUE_THROTTLE_CTRL
    ];
    for &(off, sz, cmd) in gr_direct.iter() {
        let _ = query_pf_ctrl_into(
            session,
            &mut host,
            ws,
            client,
            subdev,
            cmd,
            &mut gr[off..off + sz],
        );
    }
    // STATIC_KGR_GET_FLOORSWEEPING_MASKS: SDK stride 1424 -> wire v30_00 stride 1416 (8 engines)
    {
        const SDK_SZ: usize = 11_392;
        const BASE: usize = RM_CONTROL_HEADER_BYTES;
        zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + SDK_SZ]);
        if let Ok((NvStatus::OK, rx_len)) =
            send_gsp_rm_control_in_ws(session, &mut host, ws, client, subdev, 0x2080_0a26, SDK_SZ)
        {
            if rx_len >= BASE + SDK_SZ {
                for e in 0..8usize {
                    let src = BASE + e * 1424;
                    let dst = 0x19ee8 + e * 1416;
                    copy_bytes_novec(&mut gr[dst..dst + 1416], &ws.rx_payload[src..src + 1416]);
                }
            }
        }
    }

    // --- 2. GET_STATIC_DATA (0x12ebc = 77,500 bytes) ---
    // Direct PF subdevice controls whose SDK layout == 620.73.04 wire layout:
    let _ = query_pf_ctrl_into(
        session,
        &mut host,
        ws,
        client,
        subdev,
        0x2080_0808,
        &mut sd[0x1118..0x1118 + 0x30],
    ); // BIOS_GET_SKU_INFO
    let _ = query_pf_ctrl_into(
        session,
        &mut host,
        ws,
        client,
        subdev,
        0x2080_01b0,
        &mut sd[0xbfc0..0xbfc0 + 0x504],
    ); // GPU_GET_CONSTRUCTED_FALCON_INFO
    let _ = query_pf_ctrl_into(
        session,
        &mut host,
        ws,
        client,
        subdev,
        0x2080_0a40,
        &mut sd[0xc4d0..0xc4d0 + 0x6004],
    ); // INTERNAL_GET_DEVICE_INFO_TABLE
    let _ = query_pf_ctrl_into(
        session,
        &mut host,
        ws,
        client,
        subdev,
        0x2080_0a1c,
        &mut sd[0x124d8..0x124d8 + 0x28],
    ); // INTERNAL_MEMSYS_GET_STATIC_CONFIG

    // CE_GET_ALL_CAPS (0x20802a0a): SDK has present(4B) + capsTbl[32][4](128B);
    // wire v2E_0A has ceCaps[32](128B) at +0x00, present(4B) at +0x80.
    {
        const BASE: usize = RM_CONTROL_HEADER_BYTES;
        zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + 136]);
        if let Ok((NvStatus::OK, rx_len)) =
            send_gsp_rm_control_in_ws(session, &mut host, ws, client, subdev, 0x2080_2a0a, 136)
        {
            if rx_len >= BASE + 132 {
                copy_bytes_novec(
                    &mut sd[0xbf10..0xbf10 + 128],
                    &ws.rx_payload[BASE + 4..BASE + 132],
                );
                copy_bytes_novec(
                    &mut sd[0xbf10 + 128..0xbf10 + 132],
                    &ws.rx_payload[BASE..BASE + 4],
                );
            }
        }
    }

    // VGPU_FIFO_GET_DEVICE_INFO_TABLE_v30_01 (off=0x1de0, 8 * 3468 bytes) + build engineList bitmask.
    // SDK 0x20801112 layout: +0x00 baseIndex, +0x04 numEntries, +0x08 bMore, +0x0c entries[32] (108B each).
    // Wire v30_01 layout:   +0x00 baseIndex, +0x04 entries[32] (0xd80B), +0xd84 numEntries, +0xd88 bMore.
    let mut eng_mask = [0u64; 4];
    let mut notif_count = 0usize;
    for iter in 0..8usize {
        const BASE: usize = RM_CONTROL_HEADER_BYTES;
        const SDK_SZ: usize = 3468;
        let base_idx = (iter * 32) as u32;
        let dst_off = 0x1de0 + iter * SDK_SZ;
        zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + SDK_SZ]);
        wr_u32_le(&mut ws.tx_payload, BASE, base_idx);
        let Ok((st, rx_len)) =
            send_gsp_rm_control_in_ws(session, &mut host, ws, client, subdev, 0x2080_1112, SDK_SZ)
        else {
            break;
        };
        if st != NvStatus::OK || rx_len < BASE + 12 {
            if st != NvStatus::OK {
                unsafe { nv_rs_gsp_log(session.pci, 88, 0x2080_1112, st.0) };
            }
            break;
        }
        let num_entries = (rd_u32_le(&ws.rx_payload, BASE + 4) as usize).min(32);
        let b_more = ws.rx_payload[BASE + 8];
        wr_u32_le(sd, dst_off, base_idx);
        let entries_bytes = (num_entries * 108).min(rx_len.saturating_sub(BASE + 12));
        if entries_bytes > 0 {
            copy_bytes_novec(
                &mut sd[dst_off + 4..dst_off + 4 + entries_bytes],
                &ws.rx_payload[BASE + 12..BASE + 12 + entries_bytes],
            );
        }
        wr_u32_le(sd, dst_off + 0xd84, num_entries as u32);
        sd[dst_off + 0xd88] = b_more;
        for e in 0..num_entries {
            let eoff = dst_off + 4 + e * 108;
            let nv2080_eng = rd_u32_le(sd, eoff + 8);
            let mc_eng = rd_u32_le(sd, eoff + 32);
            if (nv2080_eng as usize) < 256 {
                eng_mask[(nv2080_eng as usize) >> 6] |= 1u64 << ((nv2080_eng as usize) & 63);
            }
            if nv2080_eng != 0 && notif_count < 256 {
                let mut dup = false;
                for prev in 0..notif_count {
                    if rd_u32_le(sd, 0x1580 + 4 + prev * 8) == nv2080_eng {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    wr_u32_le(sd, 0x1580 + 4 + notif_count * 8, nv2080_eng);
                    // Temporarily tag with `mc_eng`; resolved below from `0x2080_0a5c`.
                    wr_u32_le(sd, 0x1580 + 4 + notif_count * 8 + 4, mc_eng);
                    notif_count += 1;
                }
            }
        }
        if b_more == 0 || num_entries == 0 {
            break;
        }
    }
    if notif_count > 0 {
        wr_u32_le(sd, 0x1580, notif_count as u32);
    }
    populate_vgpu_intr_tables_from_kernel(
        session,
        &mut host,
        ws,
        client,
        subdev,
        sd,
        notif_count,
    );

    // NV2080_CTRL_GPU_GET_GID_INFO_PARAMS_v03_00 (off=0x1008, size=0x10c)
    wr_u32_le(sd, 0x1008, 0);
    wr_u32_le(sd, 0x1008 + 4, 0);
    wr_u32_le(sd, 0x1008 + 8, 16);
    copy_bytes_novec(
        &mut sd[0x1008 + 12..0x1008 + 28],
        &session.static_info_620.gpu_uuid,
    );

    // NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS_v2B_02 (off=0x1148, size=0x388)
    wr_u32_le(sd, 0x1148, 1);
    wr_u64_le(sd, 0x1148 + 8, 0);
    wr_u64_le(sd, 0x1148 + 16, vram_bytes.saturating_sub(1));
    wr_u64_le(sd, 0x1148 + 24, 0);
    wr_u32_le(sd, 0x1148 + 32, 0);
    sd[0x1148 + 36] = 1; // supportCompressed
    sd[0x1148 + 37] = 1; // supportISO
    sd[0x1148 + 38] = 0; // bProtected

    // VGPU_STATIC_DATA_v2E_0C (off=0x1c8, size=0x228)
    let sd_off = 0x1c8usize;
    wr_u64_le(sd, sd_off, 0); // fbTaxLength
    wr_u64_le(sd, sd_off + 0x08, vram_bytes);
    wr_u32_le(sd, sd_off + 0x10, fb_bus_width);
    wr_u64_le(sd, sd_off + 0x18, u64::from(fbp_mask));
    wr_u32_le(sd, sd_off + 0x20, fbp_mask);
    wr_u64_le(sd, sd_off + 0x28, 0x3f); // ltcMask
    wr_u32_le(sd, sd_off + 0x30, 12); // ltsCount
    wr_u32_le(sd, sd_off + 0x34, 0); // subProcessIsolation
    wr_u32_le(sd, sd_off + 0x38, l2_cache_bytes);
    sd[sd_off + 0x3c] = 0; // poisonFuseEnabled
    sd[sd_off + 0x3d] = 1; // guestManagedHwAlloc
    copy_bytes_novec(&mut sd[sd_off + 0x3e..sd_off + 0x3e + 64], profile_name);
    for i in 0..64usize {
        let ch = profile_name[i];
        sd[sd_off + 0x3e + 64 + i * 2] = ch;
        sd[sd_off + 0x3e + 64 + i * 2 + 1] = 0;
    }
    copy_bytes_novec(
        &mut sd[sd_off + 0x3e + 192..sd_off + 0x3e + 256],
        profile_name,
    );
    sd[sd_off + 0x13e] = 1; // bSplitVasBetweenServerClientRm
    wr_u64_le(sd, sd_off + 0x140, 0x2000_0000); // maxSupportedPageSize (512M)
    sd[sd_off + 0x148] = 0; // bFlaSupported
    sd[sd_off + 0x149] = 1; // bPerRunlistChannelRamEnabled
    sd[sd_off + 0x14a] = 0; // bAtsSupported
    sd[sd_off + 0x14b] = 1; // bPerSubCtxheaderSupported
    let fault_mthdbuf_bytes = {
        const BASE: usize = RM_CONTROL_HEADER_BYTES;
        let mut sz = 0x1000u32;
        zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + 4]);
        if let Ok((NvStatus::OK, rx_len)) =
            send_gsp_rm_control_in_ws(session, &mut host, ws, client, subdev, 0x2080_2a08, 4)
        {
            if rx_len >= BASE + 4 {
                let queried = rd_u32_le(&ws.rx_payload, BASE);
                if queried >= 0x1000 {
                    sz = (queried + 0xfff) & !0xfff;
                }
            }
        }
        unsafe { nv_rs_gsp_log(session.pci, 92, sz, 0) };
        sz
    };
    wr_u32_le(sd, sd_off + 0x158, fault_mthdbuf_bytes); // ceFaultMethodBufferDepth
                                      // grCapsBits[23] from NV0080_CTRL_CMD_GR_GET_CAPS_V2 (0x00801109, 48 bytes on dev)
    {
        const BASE: usize = RM_CONTROL_HEADER_BYTES;
        zero_bytes_novec(&mut ws.tx_payload[BASE..BASE + 48]);
        if let Ok((NvStatus::OK, rx_len)) =
            send_gsp_rm_control_in_ws(session, &mut host, ws, client, dev, 0x0080_1109, 48)
        {
            if rx_len >= BASE + 23 {
                copy_bytes_novec(
                    &mut sd[sd_off + 0x160..sd_off + 0x160 + 23],
                    &ws.rx_payload[BASE..BASE + 23],
                );
            }
        }
    }
    for i in 0..4usize {
        wr_u64_le(sd, sd_off + 0x1f8 + i * 8, eng_mask[i]);
    }
    wr_u32_le(sd, sd_off + 0x218, 1_800_000); // maxGpcClkFreqKHz
    wr_u32_le(sd, sd_off + 0x21c, 7_500_000); // maxDramClkFreqKHz
    wr_u32_le(sd, sd_off + 0x220, 1_500_000); // maxNvdClkFreqKHz

    // VGPU_STATIC_PROPERTIES_v29_03 (off=0x1dc0, size=0x20)
    wr_u32_le(sd, 0x1dc0 + 0x08, 64); // channelCount
    let (vmmu_seg, _) = read_hw_vmmu_cfg0(
        &mut host,
        session.family,
        session.static_info_620.vmmu_segment_size,
    );
    wr_u64_le(sd, 0x1dc0 + 0x10, vmmu_seg);
    wr_u32_le(sd, 0x1dc0 + 0x18, 2); // firstAsyncCEIdx

    // VGPU_GET_LATENCY_BUFFER_SIZE_v27_02 (off=0xab40, 84 * 12 bytes = 1008)
    for eng in 0..84usize {
        let off = 0xab40 + eng * 12;
        wr_u32_le(sd, off, eng as u32);
        wr_u32_le(sd, off + 4, 1024); // gpEntries
        wr_u32_le(sd, off + 8, 4096); // pbEntries
    }

    // VGPU_CE_GET_CAPS_V2_v24_09 (off=0xaf30, 64 * 8 bytes = 512)
    for i in 0..64usize {
        let off = 0xaf30 + i * 8;
        wr_u32_le(sd, off, (9 + i) as u32); // NV2080_ENGINE_TYPE_COPY0 + i
        sd[off + 4] = 0x0f; // basic copy caps (SWIZZLE | P2P | GRCE | SYS2SYSMEM)
    }

    // VGPU_FB_GET_LTC_INFO_FOR_FBP_v2D_03 (off=0xb160, 24 * 12 bytes = 288)
    // SDK 0x20801328 struct is 20 bytes (+ltsMask, +ltsCount at +0x0c/+0x10);
    // wire VGPU_FB_GET_LTC_INFO_FOR_FBP_v2D_03 uses the first 12 bytes (fbpIndex, ltcMask, ltcCount).
    for fbp in 0..24u32 {
        let mut ltc_sdk = [0u8; 20];
        let st = query_pf_ctrl_with_u32_in(
            session,
            &mut host,
            ws,
            client,
            subdev,
            0x2080_1328,
            fbp,
            &mut ltc_sdk,
        );
        if st == NvStatus::OK {
            let off = 0xb160 + (fbp as usize) * 12;
            copy_bytes_novec(&mut sd[off..off + 12], &ltc_sdk[..12]);
        } else {
            break;
        }
    }

    // NVA080_CTRL_VGPU_GET_CONFIG_PARAMS_v21_0C (off=0xb438, size=0x48)
    wr_u32_le(sd, 0xb438 + 0x08, 1); // cudaEnabled
    let vgpu_caps =
        (1u32 << 1) | (1u32 << 7) | (1u32 << 11) | (1u32 << 12) | (1u32 << 16) | (1u32 << 23);
    wr_u32_le(sd, 0xb438 + 0x34, vgpu_caps);
    wr_u32_le(sd, 0xb438 + 0x38, 7680 * 4320); // maxPixels
    wr_u32_le(sd, 0xb438 + 0x3c, 0x3); // uvmEnabledFeatures

    // VGPU_DISPLAYLESS_INFO_v2D_00 (off=0x12e88, size=0x34)
    wr_u32_le(sd, 0x12e88 + 0x00, 1); // heads.numHeads
    wr_u32_le(sd, 0x12e88 + 0x0c, 3840); // maxHResolution
    wr_u32_le(sd, 0x12e88 + 0x10, 2160); // maxVResolution

    true
}

#[inline(never)]
fn read_hw_vmmu_cfg0(host: &mut GspPciHost, family: ArchFamily, static_seg_sz: u64) -> (u64, u32) {
    let cfg0_reg = vmmu_cfg0_reg(family);
    if let Ok(cfg0) = host.read32(cfg0_reg) {
        if cfg0 != 0xffff_ffff
            && (cfg0 & 0xfff0_0000) != 0xbadf_0000
            && (cfg0 & 0xfff0_0000) != 0xbad0_0000
        {
            let seg_code = cfg0 & 0x7;
            let segs_per_gfid = if vmmu_uses_turing_regs(family) {
                // `gsp_ga10x.bin` (`0x1319d48`): `srliw a0, cfg0, 22`
                cfg0 >> 22
            } else {
                (cfg0 >> 16) & 0xffff
            };
            if seg_code <= 5 && segs_per_gfid != 0 {
                let hw_seg_sz = (32u64 * 1024 * 1024) << seg_code;
                return (hw_seg_sz, segs_per_gfid);
            }
        }
    }
    let fallback = if static_seg_sz != 0 {
        static_seg_sz
    } else {
        VMMU_DEFAULT_SEG_BYTES
    };
    (fallback, 512)
}

#[inline(never)]
fn translate_vf_gpa_to_spa(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    gfid: u32,
    gpa: u64,
) -> Option<u64> {
    if gfid == 0 {
        return Some(gpa);
    }
    if let Some(spa) = session.vf_vmmu_spa_for_gpa(gfid, gpa) {
        return Some(spa);
    }
    // Fallback via PF GSP-RM `NV2080_CTRL_CMD_INTERNAL_VMMU_GET_SPA_FOR_GPA_ENTRIES` (0x20800a57).
    let client = session.static_info_620.internal_client;
    let subdev = session.static_info_620.internal_subdevice;
    if client == 0 || subdev == 0 {
        return None;
    }
    const PARAMS_SZ: usize = 2056;
    let base = RM_CONTROL_HEADER_BYTES;
    if base + PARAMS_SZ > ws.tx_payload.len() {
        return None;
    }
    zero_bytes_novec(&mut ws.tx_payload[base..base + PARAMS_SZ]);
    wr_u32_le(&mut ws.tx_payload, base + 0x00, gfid);
    wr_u32_le(&mut ws.tx_payload, base + 0x04, 1);
    wr_u64_le(&mut ws.tx_payload, base + 0x08, gpa & !0xfff);
    match send_gsp_rm_control_in_ws(session, host, ws, client, subdev, 0x2080_0a57, PARAMS_SZ) {
        Ok((NvStatus::OK, rx_len)) if rx_len >= base + 0x410 => {
            let spa_page = rd_u64_le(&ws.rx_payload, base + 0x408);
            if spa_page != 0 {
                Some(spa_page | (gpa & 0xfff))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline(never)]
fn forward_gsp_rm_alloc_in_ws(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params_len: usize,
) -> NvStatus {
    let total = RM_ALLOC_HEADER_BYTES.saturating_add(params_len);
    if total > ws.tx_payload.len() || total > ws.rx_payload.len() {
        return NvStatus::INVALID_ARGUMENT;
    }
    zero_bytes_novec(&mut ws.tx_payload[..RM_ALLOC_HEADER_BYTES]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, parent);
    wr_u32_le(&mut ws.tx_payload, 0x08, object);
    wr_u32_le(&mut ws.tx_payload, 0x0c, class);
    wr_u32_le(&mut ws.tx_payload, 0x10, 0);
    wr_u32_le(&mut ws.tx_payload, 0x14, params_len as u32);
    match sysmem_rpc_call(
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
    ) {
        Ok((rpc_st, rx_len)) => {
            let mut alloc_st = rpc_st;
            if rx_len >= RM_ALLOC_HEADER_BYTES {
                if let Ok((hdr, _)) = RmAllocHeader::decode(&ws.rx_payload[..rx_len]) {
                    if alloc_st == NvStatus::OK {
                        alloc_st = NvStatus(hdr.status);
                    }
                }
            }
            alloc_st
        }
        Err(e) => e,
    }
}

#[inline(never)]
fn dump_gsp_timeout_once(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
) {
    static mut DUMPED: bool = false;
    unsafe {
        if *ptr::addr_of!(DUMPED) {
            return;
        }
        *ptr::addr_of_mut!(DUMPED) = true;
    }
    let pci = session.pci;
    let r_cpuctl = host.read32(riscv_reg::NV_PRISCV_RISCV_CPUCTL).unwrap_or(0);
    let f_cpuctl = host.read32(0x0011_0100).unwrap_or(0);
    let mb0 = host.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0).unwrap_or(0);
    let mb1 = host.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX1).unwrap_or(0);
    let cmdq_h = host.read32(NV_PGSP_QUEUE_HEAD_0).unwrap_or(0);
    let cmdq_t = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_CMDQ_TAIL_0)
        .unwrap_or(0);
    let msgq_h = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_HEAD_0)
        .unwrap_or(0);
    let msgq_t = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_TAIL_0)
        .unwrap_or(0);
    unsafe {
        nv_rs_gsp_log(pci, 130, r_cpuctl, f_cpuctl);
        nv_rs_gsp_log(pci, 131, mb0, mb1);
        nv_rs_gsp_log(
            pci,
            134,
            (cmdq_h << 16) | (cmdq_t & 0xffff),
            (msgq_h << 16) | (msgq_t & 0xffff),
        );
    }
    if let Some(ref mut dma) = session.dma {
        if let Some(ref b) = session.logrm_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 102);
        }
        if let Some(ref b) = session.logkrnl_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 103);
        }
        if let Some(ref b) = session.logintr_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 105);
        }
        if let Some(ref b) = session.crash_report_dma {
            let c0 = b.read_u32(dma, 0);
            let c1 = b.read_u32(dma, 4);
            unsafe { nv_rs_gsp_log(pci, 139, c0, c1) };
        }
    }
}

#[inline(never)]
fn dump_bootload_timeout_diag(
    session: &mut LiveGspSession,
    host: &mut GspPciHost,
    ws: &mut GspWorkspace,
    plugin_heap: u64,
) {
    let pci = session.pci;
    let r_cpuctl = host.read32(riscv_reg::NV_PRISCV_RISCV_CPUCTL).unwrap_or(0);
    let f_cpuctl = host.read32(0x0011_0100).unwrap_or(0);
    let mb0 = host.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0).unwrap_or(0);
    let mb1 = host.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX1).unwrap_or(0);
    let irqstat = host.read32(0x0011_0008).unwrap_or(0);
    let br_ret = host.read32(0x0011_165c).unwrap_or(0);
    let priv_err = host.read32(0x0011_141c).unwrap_or(0);
    let uflush = host.read32(UFLUSH_FB_FLUSH_REG).unwrap_or(0);
    let cmdq_h = host.read32(NV_PGSP_QUEUE_HEAD_0).unwrap_or(0);
    let cmdq_t = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_CMDQ_TAIL_0)
        .unwrap_or(0);
    let msgq_h = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_HEAD_0)
        .unwrap_or(0);
    let msgq_t = host
        .read32(nv_rs_core::gpu::gsp_rpc::NV_PGSP_MSGQ_TAIL_0)
        .unwrap_or(0);
    let ctrl_ver = host_pramin_read32(host, plugin_heap + 0x1000);
    let ctrl_seq = host_pramin_read32(host, plugin_heap + 0x1008);
    let resp_recv = host_pramin_read32(host, plugin_heap + 0x2000);
    let resp_proc = host_pramin_read32(host, plugin_heap + 0x2004);
    let init_log_put = host_pramin_read32(host, plugin_heap + 0x1_0000);
    let vgpu_log_put = host_pramin_read32(host, plugin_heap + 0x1_4000);
    let kern_log_put = host_pramin_read32(host, plugin_heap + 0x1_8000);
    unsafe {
        nv_rs_gsp_log(pci, 130, r_cpuctl, f_cpuctl);
        nv_rs_gsp_log(pci, 131, mb0, mb1);
        nv_rs_gsp_log(pci, 132, irqstat, br_ret);
        nv_rs_gsp_log(pci, 133, priv_err, uflush);
        nv_rs_gsp_log(pci, 134, (cmdq_h << 16) | (cmdq_t & 0xffff), (msgq_h << 16) | (msgq_t & 0xffff));
        nv_rs_gsp_log(pci, 135, ctrl_ver, ctrl_seq);
        nv_rs_gsp_log(pci, 136, resp_recv, resp_proc);
        nv_rs_gsp_log(pci, 137, init_log_put, (vgpu_log_put << 16) | (kern_log_put & 0xffff));
    }
    if let Some(ref mut dma) = session.dma {
        if let Some(ref b) = session.logrm_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 102);
        }
        if let Some(ref b) = session.logkrnl_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 103);
        }
        if let Some(ref b) = session.loginit_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 104);
        }
        if let Some(ref b) = session.logintr_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 105);
        }
        if let Some(ref b) = session.logdbg_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS_LOG_BUFFER_BYTES, &mut ws.rx_payload, 108);
        }
        if let Some(ref b) = session.logroot_dma {
            let sz = if session.abi == GspAbiVersion::R620 {
                LIBOS3_SMALL_LOG_BYTES
            } else {
                LIBOS_LOG_BUFFER_BYTES
            };
            dump_libos_log_tail(pci, dma, b, sz, &mut ws.rx_payload, 109);
        }
        if let Some(ref b) = session.logrmon_dma {
            dump_libos_log_tail(pci, dma, b, LIBOS3_SMALL_LOG_BYTES, &mut ws.rx_payload, 110);
        }
        if let Some(ref b) = session.oom_report_dma {
            let o0 = b.read_u32(dma, 0);
            let o1 = b.read_u32(dma, 4);
            unsafe { nv_rs_gsp_log(pci, 138, o0, o1) };
        }
        if let Some(ref b) = session.crash_report_dma {
            let c0 = b.read_u32(dma, 0);
            let c1 = b.read_u32(dma, 4);
            unsafe { nv_rs_gsp_log(pci, 139, c0, c1) };
        }
    }
}

/// Provisions SR-IOV VMMU segment mappings in PF hardware / GSP-RM for `gfid`.
#[inline(never)]
pub fn provision_vf_vmmu(gpu_id: u32, gfid: u32, vram_bytes: u64) -> bool {
    if gfid == 0 || (gfid as usize) >= MAX_VF_VMMU_GFIDS || vram_bytes == 0 {
        return false;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return false;
    }
    if session.vf_vmmu_slots[gfid as usize].active {
        return true;
    }

    let ws = unsafe { &mut *session.workspace };
    let family = session.family;
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let (seg_sz, segs_per_gfid) =
        read_hw_vmmu_cfg0(&mut host, family, session.static_info_620.vmmu_segment_size);
    let dwords_per_gfid = segs_per_gfid.div_ceil(32).clamp(1, 32);

    let plugin_heap_bytes: u64 = 0x400_0000;
    let vf_bytes = vram_bytes.div_ceil(seg_sz) * seg_sz;
    let ceiling = session
        .lowest_active_vf_base()
        .unwrap_or(session.vram_floor);
    if ceiling <= vf_bytes + plugin_heap_bytes {
        return false;
    }
    let vf_base = ceiling.saturating_sub(vf_bytes) & !(seg_sz - 1);
    let plugin_heap = vf_base.saturating_sub(plugin_heap_bytes) & !(seg_sz - 1);
    if plugin_heap < 0x1000_0000 {
        return false;
    }
    let start_seg = (vf_base / seg_sz) as u32;
    let n_segs = (vf_bytes / seg_sz) as u32;
    if n_segs == 0 || start_seg.saturating_add(n_segs) > segs_per_gfid {
        return false;
    }

    #[cfg(not(nv_rs_edu_guest))]
    unsafe {
        let usable_base = session.usable_video_base();
        if plugin_heap > usable_base + 0x20_0000 {
            crate::rmapi_node::set_gsp_video_region(gpu_id, usable_base, plugin_heap - 1);
        }
    }

    // Zero top/bottom VF FB regions (BAR2 inst_blk/PDB at top, msgBuf at bottom)
    // and the GSP vGPU plugin heap control/log header region.
    host_pramin_zero(&mut host, vf_base, 0x2_0000);
    if vf_bytes > 0x4_0000 {
        host_pramin_zero(&mut host, vf_base + vf_bytes - 0x4_0000, 0x4_0000);
    }
    host_pramin_zero(&mut host, plugin_heap, 0x2_0000);
    host_flush_bus(&mut host);

    let pde3 = session.static_info_620.bar1_pde_base;

    // Program hardware SR-IOV VMMU registers (`0x0010_0ed0` / `0x001f_0000` on Turing/Ampere/Ada,
    // `0x001f_a5d0` / `0x001f_0000` / `0x001f_4000` on Hopper/Blackwell/Rubin) when CPU-accessible.
    let hyp_ctl_reg = vmmu_hypervisor_ctl_reg(family);
    let hyp_ctl = host.read32(hyp_ctl_reg).unwrap_or(0);
    let hyp_enable_bits = if vmmu_uses_turing_regs(family) {
        0x101u32 // bit 0 + bit 8 (`0x1319d70` in `gsp_ga10x.bin`)
    } else {
        0x1u32
    };
    if (hyp_ctl & hyp_enable_bits) != hyp_enable_bits
        && hyp_ctl != u32::MAX
        && (hyp_ctl & 0xfff0_0000) != 0xbadf_0000
        && (hyp_ctl & 0xfff0_0000) != 0xbad0_0000
    {
        let _ = host.write32(hyp_ctl_reg, hyp_ctl | hyp_enable_bits);
    }
    let hyp_ctl_post = host.read32(hyp_ctl_reg).unwrap_or(0);
    let end_seg = start_seg + n_segs;
    let first_dw = start_seg >> 5;
    let last_dw = (end_seg - 1) >> 5;
    let mut before_lo = 0u32;
    let mut after_lo = 0u32;
    for dw_idx in first_dw..=last_dw {
        if dw_idx >= dwords_per_gfid {
            break;
        }
        let lo = if dw_idx == first_dw { start_seg & 31 } else { 0 };
        let hi = if dw_idx == last_dw {
            (end_seg - 1) & 31
        } else {
            31
        };
        let bits = hi - lo + 1;
        let word_mask = if bits == 32 {
            u32::MAX
        } else {
            ((1u32 << bits) - 1) << lo
        };
        let slot_dw = gfid * dwords_per_gfid + dw_idx;
        let tbl_reg = REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + slot_dw * 4;
        let cur_tbl = host.read32(tbl_reg).unwrap_or(0);
        let _ = host.write32(tbl_reg, cur_tbl | word_mask);
        if !vmmu_uses_turing_regs(family) {
            let val_reg = REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE + slot_dw * 4;
            let valid_cur = host.read32(val_reg).unwrap_or(0xffff_ffff);
            if (valid_cur & word_mask) != word_mask && (valid_cur & 0xfff0_0000) != 0xbadf_0000 {
                let _ = host.write32(val_reg, valid_cur | word_mask);
            }
        }
        let post_tbl = host.read32(tbl_reg).unwrap_or(0);
        if dw_idx == first_dw {
            before_lo = cur_tbl;
            after_lo = post_tbl;
        }
    }
    host_flush_bus(&mut host);
    host_flush_tlb_ga102_all(&mut host);
    if pde3 != 0 {
        host_flush_tlb_ga102(&mut host, pde3);
    }
    unsafe {
        nv_rs_gsp_log(session.pci, 101, before_lo, after_lo);
        nv_rs_gsp_log(session.pci, 102, hyp_ctl, hyp_ctl_post);
        nv_rs_gsp_log(
            session.pci,
            103,
            (dwords_per_gfid << 16) | (start_seg & 0xffff),
            (n_segs << 16) | ((seg_sz >> 20) as u32 & 0xffff),
        );
    }

    let mut plugin_bootloaded = false;
    // 620.73.04 `gsp_ga10x.bin` only initializes the libos PRNG vtable (`0x4182728`) for
    // `NV_PMC_BOOT_42` arch >= 0x18 (AD10x+); on GA10x (0x17) `BOOTLOAD_GSP_VGPU_PLUGIN_TASK`
    // traps on `ebreak` inside `vgpu.elf` partition loader (`0x19aea7a -> 0x193954c`).
    if session.abi == GspAbiVersion::R620 && !matches!(session.family, ArchFamily::Ampere) {
        let p = ws.pci_info;
        let first_off = if p.sriov_first_vf_offset != 0 {
            p.sriov_first_vf_offset
        } else {
            4
        };
        let pf_bdf16 = (u32::from(p.bus) << 8) | (u32::from(p.device) << 3) | u32::from(p.function);
        let vf_bdf16 = pf_bdf16.wrapping_add(first_off).wrapping_add(gfid - 1);
        let dbdf = ((p.domain & 0xffff) << 16) | (vf_bdf16 & 0xffff);
        let kv_len = {
            let mut w = NvkvWriter::new(&mut ws.tx_payload);
            let enc = (|| -> Result<usize, NvStatus> {
                w.set_seq32(0, vgpu_bootload_key::DBDF, &[dbdf, gfid, 0, 1])?;
                w.set_seq32(0, vgpu_bootload_key::SWIZZ_ID, &[0xffff_ffff, 64, 4])?;
                w.set_array64(0, vgpu_bootload_key::CHANNEL_MAPPING, &[])?;
                w.set_imm32(0, vgpu_bootload_key::GUEST_FB_SEGMENT_COUNT, 1)?;
                w.set_array64(0, vgpu_bootload_key::GUEST_FB_SEGMENT_PHYS_ADDR_LIST, &[vf_base])?;
                w.set_array64(0, vgpu_bootload_key::GUEST_FB_SEGMENT_LENGTH_LIST, &[vf_bytes])?;
                w.set_seq64(
                    0,
                    vgpu_bootload_key::PLUGIN_HEAP_MEMORY_PHYS_ADDR,
                    &[plugin_heap, plugin_heap_bytes, 0x1000],
                )?;
                w.set_seq64(
                    0,
                    vgpu_bootload_key::INIT_TASK_LOG_BUFF_OFFSET,
                    &[
                        plugin_heap + 0x1_0000,
                        0x4000,
                        plugin_heap + 0x1_4000,
                        0x4000,
                    ],
                )?;
                w.set_seq64(
                    0,
                    vgpu_bootload_key::KERNEL_LOG_BUFF_OFFSET,
                    &[plugin_heap + 0x1_8000, 0x4000],
                )?;
                w.set_seq64(
                    0,
                    vgpu_bootload_key::OPTIONS,
                    &[vgpu_bootload_options::DISABLE_DEFAULT_SMC_EXEC_PART_RESTORE],
                )?;
                Ok(w.bytes_written())
            })();
            enc.unwrap_or(0)
        };
        if kv_len > 0 {
            let st_boot = match send_gmcapi_sync_620(
                &mut session.queue,
                &mut session.shared,
                &mut host,
                &mut ws.scratch,
                &mut ws.nvdm_buf,
                gmcapi_cmd::BOOTLOAD_GSP_VGPU_PLUGIN_TASK,
                &ws.tx_payload[..kv_len],
                0,
                GSP_RPC_POLL_ITERS,
            ) {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if st_boot == 0 {
                plugin_bootloaded = true;
                if pde3 != 0 {
                    host_flush_tlb_ga102(&mut host, pde3);
                }
            } else {
                unsafe { nv_rs_gsp_log(session.pci, 101, st_boot, (plugin_heap >> 12) as u32) };
                dump_bootload_timeout_diag(session, &mut host, ws, plugin_heap);
                if st_boot == 0x65 {
                    return false;
                }
            }
            if st_boot == 0 {
                unsafe { nv_rs_gsp_log(session.pci, 101, st_boot, (plugin_heap >> 12) as u32) };
            }
        }
    }
    let client = session.static_info_620.internal_client;
    let subdev = session.static_info_620.internal_subdevice;
    if client != 0 && subdev != 0 {
        const PARAMS_SZ: usize = 2056;
        let base = RM_CONTROL_HEADER_BYTES;
        if base + PARAMS_SZ <= ws.tx_payload.len() {
            zero_bytes_novec(&mut ws.tx_payload[base..base + PARAMS_SZ]);
            wr_u32_le(&mut ws.tx_payload, base + 0x00, gfid);
            wr_u32_le(&mut ws.tx_payload, base + 0x04, 1);
            wr_u64_le(&mut ws.tx_payload, base + 0x08, 0);
            let (st_vmmu, spa0) = match send_gsp_rm_control_in_ws(
                session,
                &mut host,
                ws,
                client,
                subdev,
                0x2080_0a57,
                PARAMS_SZ,
            ) {
                Ok((s, rx_len)) => {
                    let spa = if rx_len >= base + 0x410 {
                        rd_u64_le(&ws.rx_payload, base + 0x408)
                    } else {
                        0
                    };
                    (s.0, spa)
                }
                Err(e) => (e.0, 0),
            };
            unsafe {
                nv_rs_gsp_log(session.pci, 100, st_vmmu, (spa0 >> 12) as u32);
            }
        }
    }

    session.vf_vmmu_base = vf_base;
    session.vf_vmmu_provisioned |= 1u32 << gfid;
    session.vf_vmmu_slots[gfid as usize] = VfVmmuSlot {
        active: true,
        plugin_bootloaded,
        base: vf_base,
        bytes: vf_bytes,
        seg_sz,
        start_seg,
        n_segs,
        zombie_subctx_pdb: 0,
        zombie_subctx_size: 0,
    };

    if client != 0 && subdev != 0 {
        let _ = resolve_runlist_id(session, &mut host, ws, client, 1);
    }
    program_all_vf_runlist_virtual_channel_cfgs(session, &mut host, gfid, true);

    true
}

/// Unprovisions SR-IOV VMMU mappings and optional GSP plugin state for `gfid` on VF detach.
#[inline(never)]
pub fn unprovision_vf_vmmu(gpu_id: u32, gfid: u32) -> bool {
    if gfid == 0 || (gfid as usize) >= MAX_VF_VMMU_GFIDS {
        return false;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    let slot = session.vf_vmmu_slots[gfid as usize];
    if !slot.active {
        return false;
    }
    session.vf_vmmu_slots[gfid as usize] = VfVmmuSlot::empty();
    session.vf_vmmu_provisioned &= !(1u32 << gfid);
    session.vf_vmmu_base = session.lowest_active_vf_base().unwrap_or(0);

    if session.active && !session.pci.is_null() && !session.workspace.is_null() {
        let ws = unsafe { &mut *session.workspace };
        let mut host = GspPciHost::with_ws(session.pci, ws);
        if slot.plugin_bootloaded {
            if session.abi == GspAbiVersion::R620 {
                let mut req = [0u8; 4];
                wr_u32_le(&mut req, 0, gfid);
                let q_handle = session.shared.handle;
                let _ = session.queue.send_gmcapi_620(
                    session.shared.as_mut_slice(),
                    &mut ws.scratch,
                    &mut ws.nvdm_buf,
                    &mut host,
                    gmcapi_cmd::SHUTDOWN_GSP_VGPU_PLUGIN_TASK,
                    &req,
                    0,
                    || unsafe {
                        if !q_handle.is_null() {
                            nv_rs_gsp_queue_sync_write(q_handle);
                        }
                    },
                );
                let _ = send_gmcapi_sync_620(
                    &mut session.queue,
                    &mut session.shared,
                    &mut host,
                    &mut ws.scratch,
                    &mut ws.nvdm_buf,
                    gmcapi_cmd::CLEANUP_GSP_VGPU_PLUGIN_RESOURCES,
                    &req,
                    0,
                    GSP_RPC_POLL_ITERS,
                );
            }
            let client = session.static_info_620.internal_client;
            let subdev = session.static_info_620.internal_subdevice;
            if client != 0 && subdev != 0 {
                let base = RM_CONTROL_HEADER_BYTES;
                if base + 4 <= ws.tx_payload.len() {
                    wr_u32_le(&mut ws.tx_payload, base, gfid);
                    let _ = send_gsp_rm_control_in_ws(
                        session,
                        &mut host,
                        ws,
                        client,
                        subdev,
                        0x2080_4002,
                        4,
                    );
                }
            }
        }
        if slot.n_segs > 0 {
            let (_, segs_per_gfid) =
                read_hw_vmmu_cfg0(&mut host, session.family, session.static_info_620.vmmu_segment_size);
            let dwords_per_gfid = segs_per_gfid.div_ceil(32).clamp(1, 32);
            let end_seg = slot.start_seg + slot.n_segs;
            let first_dw = slot.start_seg >> 5;
            let last_dw = (end_seg - 1) >> 5;
            for dw_idx in first_dw..=last_dw {
                if dw_idx >= dwords_per_gfid {
                    break;
                }
                let lo = if dw_idx == first_dw {
                    slot.start_seg & 31
                } else {
                    0
                };
                let hi = if dw_idx == last_dw {
                    (end_seg - 1) & 31
                } else {
                    31
                };
                let bits = hi - lo + 1;
                let word_mask = if bits == 32 {
                    u32::MAX
                } else {
                    ((1u32 << bits) - 1) << lo
                };
                let tbl_reg =
                    REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + (gfid * dwords_per_gfid + dw_idx) * 4;
                let cur_tbl = host.read32(tbl_reg).unwrap_or(0);
                let _ = host.write32(tbl_reg, cur_tbl & !word_mask);
            }
            host_flush_bus(&mut host);
            host_flush_tlb_ga102_all(&mut host);
            let pde3 = session.static_info_620.bar1_pde_base;
            if pde3 != 0 {
                host_flush_tlb_ga102(&mut host, pde3);
            }
        }
        clear_all_vf_runlist_virtual_channel_cfgs(session, &mut host, gfid);
        #[cfg(not(nv_rs_edu_guest))]
        {
            let new_end = if let Some(b) = session.lowest_active_vf_base() {
                b.saturating_sub(0x400_0000)
            } else {
                session.vram_floor
            };
            let usable_base = session.usable_video_base();
            if new_end > usable_base + 0x20_0000 {
                unsafe { crate::rmapi_node::set_gsp_video_region(gpu_id, usable_base, new_end - 1) };
            }
        }
    }
    true
}

/// Forwards a VF `ALLOC_MEMORY` (`0x04`) RPC (`rpc_alloc_memory_v30_0A`) to PF GSP-RM,
/// translating `NV01_MEMORY_LOCAL_*` VF GPAs to PF SPAs via the GFID's VMMU mapping.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn vf_alloc_memory_gsp(
    gpu_id: u32,
    gfid: u32,
    client: u32,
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
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
        return Some(e);
    }

    let num_ptes = pte_bytes.len() / 8;
    let is_r620 = session.abi == GspAbiVersion::R620;
    let hdr_bytes = if is_r620 { 0x40usize } else { 0x38usize };
    let total = hdr_bytes.saturating_add(num_ptes.saturating_mul(8));
    if total > ws.tx_payload.len() {
        return Some(NvStatus::INVALID_ARGUMENT);
    }

    zero_bytes_novec(&mut ws.tx_payload[..hdr_bytes]);
    wr_u32_le(&mut ws.tx_payload, 0x00, client);
    wr_u32_le(&mut ws.tx_payload, 0x04, device);
    wr_u32_le(&mut ws.tx_payload, 0x08, memory);
    wr_u32_le(&mut ws.tx_payload, 0x0c, class);
    wr_u32_le(&mut ws.tx_payload, 0x10, flags);
    wr_u32_le(&mut ws.tx_payload, 0x14, pte_adjust);
    wr_u32_le(&mut ws.tx_payload, 0x18, format);
    wr_u64_le(&mut ws.tx_payload, 0x20, length);
    wr_u32_le(&mut ws.tx_payload, 0x28, page_count);
    let pte_desc_off = if is_r620 {
        wr_u32_le(&mut ws.tx_payload, 0x2c, page_granularity);
        wr_u32_le(&mut ws.tx_payload, 0x30, numa_node as u32);
        0x38usize
    } else {
        0x30usize
    };
    let pte_desc_word = (idr & 0x3) | (((num_ptes as u32) & 0xffff) << 16);
    wr_u32_le(&mut ws.tx_payload, pte_desc_off, pte_desc_word);

    let is_fbmem = matches!(class, 0x0040 | 0x00c2 | 0x00c3);
    for i in 0..num_ptes {
        let pfn = rd_u64_le(pte_bytes, i * 8);
        let out_pfn = if is_fbmem && gfid > 0 {
            let gpa = pfn << 12;
            let Some(spa) = translate_vf_gpa_to_spa(session, &mut host, ws, gfid, gpa) else {
                return Some(nv_rs_core::rmapi::status::INVALID_ADDRESS);
            };
            spa >> 12
        } else {
            pfn
        };
        wr_u64_le(&mut ws.tx_payload, hdr_bytes + i * 8, out_pfn);
    }

    let st = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        &mut host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::ALLOC_MEMORY,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        hdr_bytes,
        GSP_RPC_POLL_ITERS,
    )
    .map(|(s, _)| s)
    .unwrap_or_else(|e| e);
    Some(st)
}

/// Forwards a VF `ALLOC_CHANNEL_DMA` (`0x06`, `NV_CHANNEL_ALLOC_PARAMS_v1F_04`) RPC
/// into PF GSP-RM (`alloc_channel_gsp` path) with VF GPA -> PF SPA translation, returning `(status, chid)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn vf_alloc_channel_dma_gsp(
    gpu_id: u32,
    gfid: u32,
    client: u32,
    device: u32,
    channel: u32,
    class: u32,
    guest_chid: u32,
    params_v1f_04: &[u8],
) -> Option<(NvStatus, u32)> {
    if params_v1f_04.len() < 0xd8 {
        return Some((NvStatus::INVALID_ARGUMENT, 0));
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    if let Err(e) = session.ensure_client_registered(client, &mut host, ws) {
        return Some((e, 0));
    }
    let (vf_chid_base, vf_chid_count) = vf_chid_window(gfid);
    let chid_start = if gfid == 0 { 1 } else { vf_chid_base };
    let Some(chid) = session.next_chid_in_range(client, chid_start, vf_chid_base + vf_chid_count) else {
        return Some((nv_rs_core::rmapi::status::NO_MEMORY, 0));
    };
    let effective_guest_chid = if guest_chid == u32::MAX {
        chid.saturating_sub(vf_chid_base)
    } else {
        guest_chid
    };

    let h_phys_grp = rd_u32_le(params_v1f_04, 0x98);
    let tsg_opt = if h_phys_grp != 0 {
        session.find_tsg(client, h_phys_grp)
    } else {
        session.find_tsg(client, device)
    };
    let parent_handle = if tsg_opt.is_some() && h_phys_grp != 0 {
        h_phys_grp
    } else {
        device
    };
    let internal_grp_id = if tsg_opt.is_none() {
        let Some(gid) = session.next_grp_id() else {
            return Some((nv_rs_core::rmapi::status::NO_FREE_FIFOS, 0));
        };
        gid
    } else {
        0
    };

    // Translate the 6 NV_MEMORY_DESC_PARAMS_v18_01 descriptors from `v1F_04`.
    let desc_map: [(usize, usize); 6] = [
        (0x38, 152), // instanceMem
        (0x68, 176), // userdMem
        (0x50, 200), // ramfcMem
        (0x80, 224), // mthdbufMem
        (0xa8, 256), // errorNotifierMem
        (0xc0, 280), // eccErrorNotifierMem
    ];
    let mut inst_size = rd_u64_le(params_v1f_04, 0x38 + 8);
    let mut mb_size = rd_u64_le(params_v1f_04, 0x80 + 8);
    let err_len = rd_u64_le(params_v1f_04, 0xa8 + 8);
    let ecc_len = rd_u64_le(params_v1f_04, 0xc0 + 8);
    let mut err_is_video = false;
    let mut err_phys = 0u64;

    let raw_eng_type = rd_u32_le(params_v1f_04, 0x30);
    let chan_eng_type = if raw_eng_type != 0 {
        raw_eng_type
    } else {
        tsg_opt.map_or(1, |t| t.engine_type)
    };
    let pf_runlist = resolve_runlist_id(session, &mut host, ws, client, chan_eng_type);

    const SDK_LEN: usize = 376;
    let base = RM_ALLOC_HEADER_BYTES;
    if base + SDK_LEN > ws.tx_payload.len() {
        return Some((NvStatus::INVALID_ARGUMENT, 0));
    }
    zero_bytes_novec(&mut ws.tx_payload[base..base + SDK_LEN]);

    let mut inst_spa = 0u64;
    let mut inst_gpa = 0u64;
    let mut inst_is_sysmem = false;
    let mut userd_spa = 0u64;
    let mut userd_gpa = 0u64;
    let mut userd_is_sysmem = false;
    let mut err_is_sysmem_vf = false;
    let mut ecc_is_sysmem_vf = false;
    for (idx, &(src_off, dst_off)) in desc_map.iter().enumerate() {
        let raw_base = rd_u64_le(params_v1f_04, src_off);
        let sz = rd_u64_le(params_v1f_04, src_off + 8);
        let as_type = rd_u32_le(params_v1f_04, src_off + 16);
        let cache = rd_u32_le(params_v1f_04, src_off + 20);
        if gfid > 0 && idx == 4 && sz != 0 && as_type != 2 {
            // Do not pass guest SYSMEM GPA to PF GSP-RM (`0x108d6d00c` PF IOMMU fault on RC);
            // retain guest GPA in `GspChannel` and pass `ERROR_NOTIFIER_TYPE_NONE` to GSP-RM.
            err_is_video = false;
            err_phys = raw_base;
            err_is_sysmem_vf = true;
            continue;
        }
        if gfid > 0 && idx == 5 && sz != 0 && as_type != 2 {
            ecc_is_sysmem_vf = true;
            continue;
        }
        let translated = if sz != 0 && as_type == 2 && gfid > 0 {
            let Some(spa) = translate_vf_gpa_to_spa(session, &mut host, ws, gfid, raw_base) else {
                return Some((nv_rs_core::rmapi::status::INVALID_ADDRESS, 0));
            };
            spa
        } else {
            raw_base
        };
        if idx == 0 && sz != 0 {
            inst_spa = translated;
            inst_gpa = raw_base;
            inst_is_sysmem = as_type != 2;
        }
        if idx == 1 && sz != 0 {
            userd_gpa = raw_base;
            userd_is_sysmem = as_type != 2;
            if as_type == 2 {
                userd_spa = translated;
            }
        }
        if idx == 4 && sz != 0 {
            err_is_video = as_type == 2;
            err_phys = translated;
        }
        wr_u64_le(&mut ws.tx_payload, base + dst_off, translated);
        wr_u64_le(&mut ws.tx_payload, base + dst_off + 8, sz);
        wr_u32_le(&mut ws.tx_payload, base + dst_off + 16, as_type);
        wr_u32_le(&mut ws.tx_payload, base + dst_off + 20, cache);
    }

    if inst_size == 0 {
        let Some(inst_vram) = session.alloc_vram(0x1000, 0x1000) else {
            return Some((nv_rs_core::rmapi::status::NO_MEMORY, 0));
        };
        inst_spa = inst_vram;
        inst_gpa = inst_vram;
        inst_is_sysmem = false;
        host_pramin_zero(&mut host, inst_vram, 0x1000);
        host_flush_bus(&mut host);
        wr_u64_le(&mut ws.tx_payload, base + 152, inst_vram);
        wr_u64_le(&mut ws.tx_payload, base + 160, 0x1000);
        wr_u32_le(&mut ws.tx_payload, base + 168, 2);
        wr_u32_le(&mut ws.tx_payload, base + 172, 1);
        wr_u64_le(&mut ws.tx_payload, base + 200, inst_vram);
        wr_u64_le(&mut ws.tx_payload, base + 208, 512);
        wr_u32_le(&mut ws.tx_payload, base + 216, 2);
        wr_u32_le(&mut ws.tx_payload, base + 220, 1);
        inst_size = 0x1000;
    }
    let _ = inst_size;

    let in_flags = rd_u32_le(params_v1f_04, 0x14);
    let runqueue = ((in_flags >> 4) & 1) as usize;
    if mb_size == 0 {
        let (mb_base, alloc_mb_sz) = if let Some(ref t) = tsg_opt {
            (t.mthdbuf[runqueue.min(1)], t.mthdbuf_size)
        } else {
            let sz = u64::from(ensure_fault_mthdbuf_size(session, &mut host, ws, client));
            let Some(mb) = session.alloc_vram(sz, 0x1000) else {
                return Some((nv_rs_core::rmapi::status::NO_MEMORY, 0));
            };
            host_pramin_zero(&mut host, mb, sz);
            host_flush_bus(&mut host);
            (mb, sz)
        };
        wr_u64_le(&mut ws.tx_payload, base + 224, mb_base);
        wr_u64_le(&mut ws.tx_payload, base + 232, alloc_mb_sz);
        wr_u32_le(&mut ws.tx_payload, base + 240, 2);
        wr_u32_le(&mut ws.tx_payload, base + 244, 1);
        mb_size = alloc_mb_sz;
    }
    let _ = mb_size;

    let h_err = if err_is_sysmem_vf {
        0
    } else {
        rd_u32_le(params_v1f_04, 0x00)
    };
    let h_ecc = if ecc_is_sysmem_vf {
        0
    } else {
        rd_u32_le(params_v1f_04, 0x34)
    };
    let gpfifo_off = rd_u64_le(params_v1f_04, 0x08);
    let gpfifo_entries = rd_u32_le(params_v1f_04, 0x10);
    let h_ctx_share = rd_u32_le(params_v1f_04, 0x18);
    let h_vaspace = rd_u32_le(params_v1f_04, 0x1c);
    let h_userd = rd_u32_le(params_v1f_04, 0x20);
    let userd_off = rd_u64_le(params_v1f_04, 0x28);
    let subdev_id = rd_u32_le(params_v1f_04, 0x9c);

    let chid_mask = (1 << 11) | (1 << 21) | (0x1ff << 12) | (0x7 << 8);
    let new_flags = (in_flags & !chid_mask)
        | (1 << 21)
        | (((chid / 8) & 0x1ff) << 12)
        | ((chid & 0x7) << 8);

    let err_type = if err_len != 0 && !err_is_sysmem_vf {
        3u32
    } else {
        1u32
    };
    let ecc_type = if ecc_len != 0 && !ecc_is_sysmem_vf {
        3u32
    } else {
        1u32
    };
    let mut internal_flags = (1u32 & 3) | ((err_type & 3) << 2) | ((ecc_type & 3) << 4);
    if internal_grp_id != 0 {
        internal_flags |= (1 << 24) | ((internal_grp_id & 0xffff) << 8);
    }

    wr_u32_le(&mut ws.tx_payload, base + 0, h_err);
    wr_u32_le(&mut ws.tx_payload, base + 4, 0);
    wr_u64_le(&mut ws.tx_payload, base + 8, gpfifo_off);
    wr_u32_le(&mut ws.tx_payload, base + 16, gpfifo_entries);
    wr_u32_le(&mut ws.tx_payload, base + 20, new_flags);
    wr_u32_le(&mut ws.tx_payload, base + 24, h_ctx_share);
    wr_u32_le(&mut ws.tx_payload, base + 28, h_vaspace);
    wr_u32_le(&mut ws.tx_payload, base + 36, h_userd);
    wr_u64_le(&mut ws.tx_payload, base + 72, userd_off);
    wr_u32_le(&mut ws.tx_payload, base + 136, chan_eng_type);
    wr_u32_le(&mut ws.tx_payload, base + 144, subdev_id);
    wr_u32_le(&mut ws.tx_payload, base + 148, h_ecc);
    wr_u32_le(&mut ws.tx_payload, base + 248, 0);
    wr_u32_le(&mut ws.tx_payload, base + 252, internal_flags);

    #[cfg(not(nv_rs_edu_guest))]
    let pid = unsafe { nv_rs_current_tgid() };
    #[cfg(nv_rs_edu_guest)]
    let pid = 1000u32;
    wr_u32_le(&mut ws.tx_payload, base + 304, pid.max(1));
    wr_u32_le(&mut ws.tx_payload, base + 308, 0);

    let st = forward_gsp_rm_alloc_in_ws(
        session,
        &mut host,
        ws,
        client,
        parent_handle,
        channel,
        class,
        SDK_LEN,
    );
    if st == NvStatus::OK {
        session.record_channel(GspChannel {
            client,
            handle: channel,
            chid,
            guest_chid: effective_guest_chid,
            runlist_id: pf_runlist,
            engine_type: chan_eng_type,
            internal_grp_id,
            notif_index: 1,
            err_gfid: gfid,
            err_has: err_len != 0,
            err_is_video,
            err_tok_or_phys: err_phys,
            err_off: 0,
            err_len,
            inst_vram: inst_spa,
            inst_gpa,
            inst_is_sysmem,
            userd_spa,
            userd_gpa,
            userd_is_sysmem,
            mthdbuf: 0,
            mthdbuf_size: 0,
        });
        if gfid > 0 && (pf_runlist as usize) < session.runlist_pri_bases.len() {
            let rl_pri = session.runlist_pri_bases[pf_runlist as usize];
            program_vf_runlist_virtual_channel_cfg(session.pci, &mut host, rl_pri, gfid, false);
        }
        patch_vf_channel_hw_gfid(session, &mut host, chid);
    }
    unsafe {
        nv_rs_gsp_log(session.pci, 87, st.0, chid);
        nv_rs_gsp_log(session.pci, 75, (pf_runlist << 16) | chid, effective_guest_chid);
        nv_rs_gsp_log(
            session.pci,
            81,
            rd_u64_le(params_v1f_04, 0x68) as u32,
            userd_spa as u32,
        );
        nv_rs_gsp_log(
            session.pci,
            82,
            rd_u64_le(params_v1f_04, 0x38) as u32,
            inst_spa as u32,
        );
        nv_rs_gsp_log(
            session.pci,
            83,
            rd_u64_le(params_v1f_04, 0x80) as u32,
            (rd_u64_le(params_v1f_04, 0x80) >> 32) as u32,
        );
        nv_rs_gsp_log(
            session.pci,
            83,
            rd_u32_le(params_v1f_04, 0x90),
            rd_u64_le(params_v1f_04, 0x88) as u32,
        );
    }
    Some((st, effective_guest_chid))
}

/// Converts PF SPAs inside VF `COPY_SERVER_RESERVED_PDES` tables back to VF GPAs
/// so `GFID > 0` hardware VMMU walks never hit out-of-range PF SPAs in `PDE3/PDE2/PDE1/PDE0`.
#[inline(never)]
fn convert_vf_reserved_pdes_to_gpa(
    session: &LiveGspSession,
    host: &mut GspPciHost,
    gfid: u32,
    virt_lo: u64,
    levels: &[(u64, u64, u8)],
    pre_entries: Option<&[u64; 3]>,
) -> bool {
    if gfid == 0 || (gfid as usize) >= MAX_VF_VMMU_GFIDS {
        return false;
    }
    let slot = session.vf_vmmu_slots[gfid as usize];
    if !slot.active || slot.bytes == 0 {
        return false;
    }
    let mut changed = false;
    for &(spa, sz, shift) in levels.iter() {
        if spa == 0 || sz == 0 {
            continue;
        }
        if shift == 47 || shift == 38 || shift == 29 {
            let n_ent = (sz / 8).min(512);
            for idx in 0..n_ent {
                let addr = spa + idx * 8;
                let entry = host_pramin_read64(host, addr);
                if (entry & 0x6) == 0x2 {
                    let pa = ((entry >> 8) & 0x0fff_ffffu64) << 12;
                    if pa >= slot.base && pa < slot.base + slot.bytes {
                        let gpa = pa - slot.base;
                        let new_entry = (entry & !(0x0fff_ffffu64 << 8)) | ((gpa >> 12) << 8);
                        host_pramin_write64(host, addr, new_entry);
                        changed = true;
                    }
                }
            }
        } else if shift == 21 {
            let n_ent = (sz / 16).min(512);
            for idx in 0..n_ent {
                let addr = spa + idx * 16;
                let big = host_pramin_read64(host, addr);
                if ((big & 0x1) == 0 && (big & 0x6) == 0x2)
                    || ((big & 0x1) != 0 && (big & 0x6) == 0x0)
                {
                    let pa = ((big >> 4) & 0x1fff_ffffu64) << 8;
                    if pa >= slot.base && pa < slot.base + slot.bytes {
                        let gpa = pa - slot.base;
                        let new_big = (big & !(0x1fff_ffffu64 << 4)) | ((gpa >> 8) << 4);
                        host_pramin_write64(host, addr, new_big);
                        changed = true;
                    }
                }
                let small = host_pramin_read64(host, addr + 8);
                if (small & 0x6) == 0x2 {
                    let pa = ((small >> 8) & 0x0fff_ffffu64) << 12;
                    if pa >= slot.base && pa < slot.base + slot.bytes {
                        let gpa = pa - slot.base;
                        let new_small = (small & !(0x0fff_ffffu64 << 8)) | ((gpa >> 12) << 8);
                        host_pramin_write64(host, addr + 8, new_small);
                        changed = true;
                    }
                }
            }
        }
    }
    if let Some(pre) = pre_entries {
        let idxs = [
            (47u8, (virt_lo >> 47) & 0x3, pre[0]),
            (38u8, (virt_lo >> 38) & 0x1ff, pre[1]),
            (29u8, (virt_lo >> 29) & 0x1ff, pre[2]),
        ];
        for &(target_shift, slot_idx, pre_val) in idxs.iter() {
            if (pre_val & 0x6) == 0x2 {
                let pre_pa = ((pre_val >> 8) & 0x0fff_ffffu64) << 12;
                if pre_pa < slot.bytes {
                    for &(spa, sz, shift) in levels.iter() {
                        if spa != 0 && shift == target_shift && slot_idx * 8 < sz {
                            let cur = host_pramin_read64(host, spa + slot_idx * 8);
                            let cur_pa = ((cur >> 8) & 0x0fff_ffffu64) << 12;
                            if (cur & 0x6) != 0x2 || cur_pa >= slot.bytes {
                                host_pramin_write64(host, spa + slot_idx * 8, pre_val);
                                changed = true;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    if changed {
        host_flush_bus(host);
        let _ = host.write32(0x0010_0e68, gfid << 26);
        host_flush_tlb_ga102_all(host);
        let _ = host.write32(0x0010_0e68, 0);
        unsafe { nv_rs_gsp_log(session.pci, 119, gfid, (virt_lo >> 20) as u32) };
    }
    changed
}

/// Converts `NV_RAMIN_PAGE_DIR_BASE` (`0x200`), `NV_RAMIN_SC_PAGE_DIR_BASE(0..63)` (`0x2a0..0x6a0`),
/// and `NV_RAMRL_ENTRY` (`INST_PTR`, `USERD_PTR`, `GFID`) for a PF-allocated VF channel (`err_gfid > 0`)
/// so hardware executes the channel under its VF's `GFID` (using hardware VMMU for `ADDR_FBMEM`
/// and the VF PCIe Requester ID for `ADDR_SYSMEM`).
#[inline(never)]
fn patch_vf_channel_pdb_gpa(session: &LiveGspSession, host: &mut GspPciHost, ch: GspChannel) -> bool {
    if ch.err_gfid == 0 || (ch.err_gfid as usize) >= MAX_VF_VMMU_GFIDS || ch.inst_vram == 0 {
        return false;
    }
    let slot = session.vf_vmmu_slots[ch.err_gfid as usize];
    if !slot.active || slot.bytes == 0 {
        return false;
    }
    let mut patched = false;
    let mut convert_at = |off: u64, require_phys_wfi: bool| {
        let lo = host_pramin_read32(host, ch.inst_vram + off);
        let hi = host_pramin_read32(host, ch.inst_vram + off + 4);
        if require_phys_wfi && (lo & 0x4) != 0 {
            return;
        }
        if (lo & 0x3) == 0 {
            let cur_pa = (u64::from(hi & 0xff) << 32) | u64::from(lo & !0xfffu32);
            if cur_pa >= slot.base && cur_pa < slot.base + slot.bytes {
                let gpa = cur_pa - slot.base;
                let new_lo = ((gpa as u32) & !0xfffu32) | (lo & 0xfffu32);
                let new_hi = (hi & !0xffu32) | (((gpa >> 32) as u32) & 0xffu32);
                host_pramin_write32(host, ch.inst_vram + off, new_lo);
                host_pramin_write32(host, ch.inst_vram + off + 4, new_hi);
                patched = true;
            }
        }
    };
    convert_at(0x200, false);
    convert_at(0x210, true);
    for sc in 0..64u64 {
        convert_at(0x2a0 + sc * 16, false);
    }
    let pdb_lo = host_pramin_read32(host, ch.inst_vram + 0x200);
    let pdb_hi = host_pramin_read32(host, ch.inst_vram + 0x204);
    if (pdb_lo & 0x3) == 0 {
        let pdb_gpa = (u64::from(pdb_hi & 0xff) << 32) | u64::from(pdb_lo & !0xfffu32);
        if pdb_gpa < slot.bytes {
            let pdb_spa = slot.base + pdb_gpa;
            if let Some((va_lo, levels)) = session.find_vf_vas_by_pde3(ch.err_gfid, pdb_spa) {
                if convert_vf_reserved_pdes_to_gpa(session, host, ch.err_gfid, va_lo, &levels, None) {
                    patched = true;
                }
            }
        }
    }
    patched
}

#[inline(never)]
fn patch_vf_runlist_gfids(session: &LiveGspSession, host: &mut GspPciHost, rl_id: u32) -> bool {
    let rl_idx = rl_id as usize;
    if rl_idx >= session.runlist_pri_bases.len() {
        return false;
    }
    let rl_pri = session.runlist_pri_bases[rl_idx];
    if rl_pri == 0 {
        return false;
    }
    let rl_base_lo = host.read32(rl_pri + 0x80).unwrap_or(0);
    let rl_base_hi = host.read32(rl_pri + 0x84).unwrap_or(0);
    let rl_submit = host.read32(rl_pri + 0x88).unwrap_or(0);
    let rl_pa = ((u64::from(rl_base_hi & 0xff)) << 32) | u64::from(rl_base_lo & !0xfffu32);
    let n_ent = (rl_submit & 0xffff).min(256);
    if rl_pa == 0 || n_ent == 0 {
        return false;
    }

    let mut any_patched = false;
    let mut preempted = false;
    let mut idx = 0u64;
    while idx < u64::from(n_ent) {
        let ent_pa = rl_pa + idx * 16;
        let e0 = host_pramin_read32(host, ent_pa);
        if (e0 & 0x1) != 0 {
            // TSG header entry: scan its `tsg_len` channel entries; if any belongs to a VF,
            // set `NV_RAMRL_ENTRY_TSG_GFID` (`e0[11:4]`) to that VF's `err_gfid`.
            let tsg_e1 = host_pramin_read32(host, ent_pa + 4);
            let tsg_len = u64::from(tsg_e1 & 0xff).min(u64::from(n_ent) - idx - 1);
            let mut tsg_gfid = 0u32;
            for sub in 1..=tsg_len {
                let ce0 = host_pramin_read32(host, rl_pa + (idx + sub) * 16);
                if (ce0 & 0x1) == 0 {
                    let ce2 = host_pramin_read32(host, rl_pa + (idx + sub) * 16 + 8);
                    if let Some(vc) = session.find_channel_by_chid(ce2 & 0xfff) {
                        if vc.err_gfid > 0 && vc.runlist_id == rl_id {
                            tsg_gfid = vc.err_gfid;
                            break;
                        }
                    }
                }
            }
            if tsg_gfid > 0 {
                let new_tsg_e0 = (e0 & !0x0ff0u32) | ((tsg_gfid & 0xff) << 4);
                if e0 != new_tsg_e0 {
                    if !preempted {
                        let _ = host.write32(rl_pri + 0x98, 0);
                        for _ in 0..500 {
                            if (host.read32(rl_pri + 0x98).unwrap_or(0) & (1 << 21)) == 0 {
                                break;
                            }
                            unsafe { nv_rs_os_busy_us(10) };
                        }
                        preempted = true;
                    }
                    host_pramin_write32(host, ent_pa, new_tsg_e0);
                    any_patched = true;
                }
            }
            idx += 1;
            continue;
        }
        let e1 = host_pramin_read32(host, ent_pa + 4);
        let e2 = host_pramin_read32(host, ent_pa + 8);
        let e3 = host_pramin_read32(host, ent_pa + 12);
        let entry_chid = e2 & 0xfff;
        let Some(vc) = session.find_channel_by_chid(entry_chid) else {
            idx += 1;
            continue;
        };
        if vc.err_gfid == 0 || (vc.err_gfid as usize) >= MAX_VF_VMMU_GFIDS || vc.runlist_id != rl_id
        {
            idx += 1;
            continue;
        }
        let slot = session.vf_vmmu_slots[vc.err_gfid as usize];
        if !slot.active || slot.bytes == 0 {
            idx += 1;
            continue;
        }
        // With `NV_RAMRL_ENTRY_TSG_GFID = vc.err_gfid`, hardware translates `USERD_PTR`
        // and `INST_PTR` for `ADDR_FBMEM` through the VF's VMMU, so `NV_RAMRL_ENTRY_CHAN`
        // must hold the VF GPAs (without modifying `e3` high bits).
        let userd_hw = if vc.userd_gpa != 0 {
            vc.userd_gpa
        } else {
            vc.userd_spa
        };
        let inst_hw = if vc.inst_gpa != 0 {
            vc.inst_gpa
        } else {
            vc.inst_vram
        };
        if userd_hw == 0 || inst_hw == 0 {
            idx += 1;
            continue;
        }
        let new_e0 = ((userd_hw as u32) & !0xffu32) | (e0 & 0xffu32);
        let new_e1 = (e1 & !0xffu32) | (((userd_hw >> 32) as u32) & 0xffu32);
        let new_e2 = ((inst_hw as u32) & !0xfffu32) | (entry_chid & 0xfffu32);
        let new_e3 = (inst_hw >> 32) as u32;
        if (e0, e1, e2, e3) != (new_e0, new_e1, new_e2, new_e3) {
            unsafe { nv_rs_gsp_log(session.pci, 62, 0x00e2_0000 | entry_chid, e2) };
            unsafe { nv_rs_gsp_log(session.pci, 63, 0x00e3_0000 | entry_chid, e3) };
            if !preempted {
                let _ = host.write32(rl_pri + 0x98, 0); // NV_RUNLIST_PREEMPT_TYPE_RUNLIST (0)
                for _ in 0..500 {
                    if (host.read32(rl_pri + 0x98).unwrap_or(0) & (1 << 21)) == 0 {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(10) };
                }
                preempted = true;
            }
            host_pramin_write32(host, ent_pa, new_e0);
            host_pramin_write32(host, ent_pa + 4, new_e1);
            host_pramin_write32(host, ent_pa + 8, new_e2);
            host_pramin_write32(host, ent_pa + 12, new_e3);
            any_patched = true;
        }
        idx += 1;
    }

    if any_patched {
        let pre_info = host.read32(rl_pri + 0x8c).unwrap_or(0);
        host_flush_bus(host);
        host_flush_tlb_ga102_all(host);
        let _ = host.write32(rl_pri + 0x80, rl_base_lo);
        let _ = host.write32(rl_pri + 0x84, rl_base_hi);
        let _ = host.write32(rl_pri + 0x88, rl_submit);
        for _ in 0..200 {
            if (host.read32(rl_pri + 0x8c).unwrap_or(0) & 0x100_0000) == 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(10) };
        }
        let post_info = host.read32(rl_pri + 0x8c).unwrap_or(0);
        unsafe { nv_rs_gsp_log(session.pci, 73, rl_pri, (pre_info & 0xffff) | ((post_info & 0xffff) << 16)) };
    }
    any_patched
}

#[inline(never)]
fn detect_runlist_vchid_cfg_off(pci: *mut c_void, host: &mut GspPciHost, rl_pri: u32, log_probe: bool) -> u32 {
    let r300 = host.read32(rl_pri + NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA10X_OFF).unwrap_or(0);
    let r304 = host.read32(rl_pri + NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA10X_OFF + 4).unwrap_or(0);
    let r280 = host.read32(rl_pri + NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA100_OFF).unwrap_or(0);
    let r284 = host.read32(rl_pri + NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA100_OFF + 4).unwrap_or(0);
    if log_probe {
        unsafe {
            nv_rs_gsp_log(pci, 70, rl_pri, r300);
            nv_rs_gsp_log(pci, 70, r304, r280);
            nv_rs_gsp_log(pci, 70, r284, 0);
        }
    }
    if (r280 & 0x8000_0000) != 0 && (r300 & 0x8000_0000) == 0 {
        NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA100_OFF
    } else {
        NV_RUNLIST_VIRTUAL_CHANNEL_CFG_GA10X_OFF
    }
}

#[inline(never)]
fn program_vf_runlist_virtual_channel_cfg(
    pci: *mut c_void,
    host: &mut GspPciHost,
    rl_pri: u32,
    gfid: u32,
    log_probe: bool,
) {
    if rl_pri == 0 || gfid == 0 || gfid >= 64 {
        return;
    }
    let cfg_off = detect_runlist_vchid_cfg_off(pci, host, rl_pri, log_probe);
    let orig0 = host.read32(rl_pri + cfg_off).unwrap_or(0);
    let max_chids = if (orig0 & 0x1fff) != 0 {
        (orig0 & 0x1fff) + 1
    } else {
        2048
    };
    let pf_count = PF_CHID_COUNT.min(max_chids);
    let want_cfg0 = 0x8000_0000u32 | ((pf_count.saturating_sub(1)) & 0x1fff);
    let (vf_off, vf_cnt) = vf_chid_window(gfid);
    if vf_off >= max_chids {
        return;
    }
    let eff_cnt = vf_cnt.min(max_chids.saturating_sub(vf_off));
    let want_cfg_vf =
        0x8000_0000u32 | ((vf_off & 0xfff) << 16) | ((eff_cnt.saturating_sub(1)) & 0x1fff);

    if orig0 != want_cfg0 {
        let _ = host.write32(rl_pri + cfg_off, want_cfg0);
    }
    let cur_vf = host.read32(rl_pri + cfg_off + gfid * 4).unwrap_or(0);
    if cur_vf != want_cfg_vf {
        let _ = host.write32(rl_pri + cfg_off + gfid * 4, want_cfg_vf);
    }
    if log_probe || orig0 != want_cfg0 || cur_vf != want_cfg_vf {
        let post0 = host.read32(rl_pri + cfg_off).unwrap_or(0);
        let post_vf = host.read32(rl_pri + cfg_off + gfid * 4).unwrap_or(0);
        unsafe {
            nv_rs_gsp_log(pci, 71, rl_pri + cfg_off, post0);
            nv_rs_gsp_log(pci, 71, want_cfg_vf, post_vf);
        }
    }
}

#[inline(never)]
fn program_all_vf_runlist_virtual_channel_cfgs(
    session: &LiveGspSession,
    host: &mut GspPciHost,
    gfid: u32,
    log_probe: bool,
) {
    let mut logged_once = false;
    for idx in 0..session.runlist_pri_bases.len() {
        let rl_pri = session.runlist_pri_bases[idx];
        if rl_pri != 0 {
            let do_log = log_probe && !logged_once;
            program_vf_runlist_virtual_channel_cfg(session.pci, host, rl_pri, gfid, do_log);
            logged_once = true;
        }
    }
}

#[inline(never)]
fn clear_all_vf_runlist_virtual_channel_cfgs(
    session: &LiveGspSession,
    host: &mut GspPciHost,
    gfid: u32,
) {
    if gfid == 0 || gfid >= 64 {
        return;
    }
    for idx in 0..session.runlist_pri_bases.len() {
        let rl_pri = session.runlist_pri_bases[idx];
        if rl_pri != 0 {
            let cfg_off = detect_runlist_vchid_cfg_off(session.pci, host, rl_pri, false);
            let _ = host.write32(rl_pri + cfg_off + gfid * 4, 0);
        }
    }
}

#[inline(never)]
fn patch_vf_channel_hw_gfid(session: &LiveGspSession, host: &mut GspPciHost, chid: u32) {
    let Some(ch) = session.find_channel_by_chid(chid) else {
        return;
    };
    if ch.err_gfid == 0 {
        return;
    }
    if (ch.runlist_id as usize) < session.runlist_pri_bases.len() {
        let rl_pri = session.runlist_pri_bases[ch.runlist_id as usize];
        program_vf_runlist_virtual_channel_cfg(session.pci, host, rl_pri, ch.err_gfid, false);
    }
    let pdb_patched = patch_vf_channel_pdb_gpa(session, host, ch);
    let rl_patched = patch_vf_runlist_gfids(session, host, ch.runlist_id);
    if pdb_patched || rl_patched {
        let _ = host.write32(0x0010_0e68, ch.err_gfid << 26);
        host_flush_tlb_ga102_all(host);
        let _ = host.write32(0x0010_0e68, 0);
        unsafe {
            nv_rs_gsp_log(
                session.pci,
                73,
                (u32::from(pdb_patched) << 16) | (u32::from(rl_patched) << 8) | (ch.err_gfid & 0xff),
                (ch.runlist_id << 16) | (chid & 0xffff),
            )
        };
    }
}

fn find_vf_channel_by_token(
    session: &LiveGspSession,
    gfid: u32,
    guest_token: u32,
) -> Option<GspChannel> {
    let guest_chid = guest_token & 0xfff;
    let guest_runlist = (guest_token >> 16) & 0x7f;
    session
        .channels
        .iter()
        .find(|c| {
            c.client != 0
                && c.err_gfid == gfid
                && c.guest_chid == guest_chid
                && c.runlist_id == guest_runlist
        })
        .or_else(|| {
            session
                .channels
                .iter()
                .find(|c| c.client != 0 && c.err_gfid == gfid && c.guest_chid == guest_chid)
        })
        .copied()
}

/// Patches `NV_RAMIN` PDB + `NV_RAMRL_ENTRY_TSG_GFID` + `NV_RUNLIST_VIRTUAL_CHANNEL_CFG`
/// for the VF channel referenced by `guest_token` and returns the translated
/// `NV_VIRTUAL_FUNCTION_DOORBELL` value `((pf_runlist << 16) | vf_vchid)` where
/// `vf_vchid = pchid - vf_chid_offset`.
#[inline(never)]
pub fn prepare_vf_doorbell(gpu_id: u32, gfid: u32, guest_token: u32) -> Option<u32> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let Some(ch) = find_vf_channel_by_token(session, gfid, guest_token) else {
        unsafe { nv_rs_gsp_log(session.pci, 74, guest_token, 0xdead_0001) };
        return None;
    };
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    patch_vf_channel_hw_gfid(session, &mut host, ch.chid);
    let (vf_chid_base, _) = vf_chid_window(gfid);
    let vchid = ch.chid.saturating_sub(vf_chid_base);
    Some(((ch.runlist_id & 0x7f) << 16) | (vchid & 0xfff))
}

/// Checks channel status briefly after ringing real VF hardware `0x30090` and emits
/// bounded diagnostic logging only if the VF doorbell actually faults or stalls.
#[inline(never)]
pub fn post_vf_doorbell_diag(
    gpu_id: u32,
    gfid: u32,
    guest_token: u32,
    vf_hw_token: u32,
    vf_write_ok: bool,
) {
    static mut VF_DB_STALL_LOGS: u32 = 0;
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return;
    };
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return;
    }
    let Some(ch) = find_vf_channel_by_token(session, gfid, guest_token) else {
        return;
    };
    let rl_idx = ch.runlist_id as usize;
    let chram_base = if rl_idx < session.chram_pri_bases.len() {
        session.chram_pri_bases[rl_idx]
    } else {
        0
    };
    let rl_pri = if rl_idx < session.runlist_pri_bases.len() {
        session.runlist_pri_bases[rl_idx]
    } else {
        0
    };
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let mut chram_after_vf = 0u32;
    let mut userd_get = 0xdead_beefu32;
    let mut userd_put = 0xdead_beefu32;
    for _ in 0..20u32 {
        if chram_base != 0 {
            let _ = unsafe {
                nv_rs_pci_read32(
                    session.pci,
                    u64::from(chram_base) + u64::from(ch.chid) * 4,
                    &mut chram_after_vf,
                )
            };
        }
        if (chram_after_vf & 0x10) != 0 {
            break;
        }
        if ch.userd_spa != 0 {
            userd_get = host_pramin_read32(&mut host, ch.userd_spa + 0x88);
            userd_put = host_pramin_read32(&mut host, ch.userd_spa + 0x8c);
            if userd_get == userd_put {
                return;
            }
        } else if (chram_after_vf & 0x0c) != 0 {
            // Sysmem USERD channel is actively running without fault.
            return;
        }
        unsafe { nv_rs_os_busy_us(100) };
    }
    if vf_write_ok && (chram_after_vf & 0x10) == 0 && (chram_after_vf & 0x0c) != 0 {
        // Long-running compute/graphics kick still executing cleanly without fault.
        return;
    }
    let cnt = unsafe {
        let p = ptr::addr_of_mut!(VF_DB_STALL_LOGS);
        let cur = *p;
        *p = cur.saturating_add(1);
        cur
    };
    if cnt >= 8 {
        return;
    }
    let fault_put0 = host.read32(0x0010_0e30).unwrap_or(0xdead_beef);
    let fault_status = host.read32(0x0010_0e60).unwrap_or(0xdead_beef);
    let fault_addr_lo = host.read32(0x0010_0e4c).unwrap_or(0);
    let fault_addr_hi = host.read32(0x0010_0e50).unwrap_or(0);
    let fault_inst_lo = host.read32(0x0010_0e54).unwrap_or(0);
    let fault_info = host.read32(0x0010_0e5c).unwrap_or(0);
    let inst_pdb_lo = if ch.inst_vram != 0 {
        host_pramin_read32(&mut host, ch.inst_vram + 0x200)
    } else {
        0xdead_beef
    };
    let inst_gp_put = if ch.inst_vram != 0 {
        host_pramin_read32(&mut host, ch.inst_vram + 0x00)
    } else {
        0xdead_beef
    };
    if rl_pri != 0 {
        let rl_base_lo = host.read32(rl_pri + 0x80).unwrap_or(0);
        let rl_base_hi = host.read32(rl_pri + 0x84).unwrap_or(0);
        let rl_submit = host.read32(rl_pri + 0x88).unwrap_or(0);
        let rl_info = host.read32(rl_pri + 0x8c).unwrap_or(0);
        unsafe {
            nv_rs_gsp_log(session.pci, 60, rl_base_lo, rl_base_hi);
            nv_rs_gsp_log(session.pci, 61, rl_submit, rl_info);
        }
        let rl_pa = (u64::from(rl_base_hi & 0xff) << 32) | u64::from(rl_base_lo & !0xfffu32);
        let n_ent = (rl_submit & 0xff).min(8);
        if rl_pa != 0 {
            for idx in 0..u64::from(n_ent) {
                let e0 = host_pramin_read32(&mut host, rl_pa + idx * 16);
                let e1 = host_pramin_read32(&mut host, rl_pa + idx * 16 + 4);
                let e2 = host_pramin_read32(&mut host, rl_pa + idx * 16 + 8);
                let e3 = host_pramin_read32(&mut host, rl_pa + idx * 16 + 12);
                unsafe {
                    nv_rs_gsp_log(session.pci, 62, e0, e1);
                    nv_rs_gsp_log(session.pci, 63, e2, e3);
                }
            }
        }
        let p0 = host.read32(rl_pri + 0x10).unwrap_or(0);
        if (p0 & 0x8000_0000) != 0 && (p0 & 0xfff0_0000) != 0xbad0_0000 {
            let pb_pri = p0 & 0x03ff_fc00;
            let pb_100 = host.read32(pb_pri + 0x100).unwrap_or(0);
            let pb_104 = host.read32(pb_pri + 0x104).unwrap_or(0);
            let pb_108 = host.read32(pb_pri + 0x108).unwrap_or(0);
            let pb_148 = host.read32(pb_pri + 0x148).unwrap_or(0);
            let pb_048 = host.read32(pb_pri + 0x048).unwrap_or(0);
            let pb_04c = host.read32(pb_pri + 0x04c).unwrap_or(0);
            let pb_050 = host.read32(pb_pri + 0x050).unwrap_or(0);
            let pb_058 = host.read32(pb_pri + 0x058).unwrap_or(0);
            unsafe {
                nv_rs_gsp_log(session.pci, 93, pb_pri, pb_100);
                nv_rs_gsp_log(session.pci, 93, pb_104, pb_108);
                nv_rs_gsp_log(session.pci, 93, pb_148, pb_048);
                nv_rs_gsp_log(session.pci, 93, pb_04c, pb_050);
                nv_rs_gsp_log(session.pci, 93, pb_058, host.read32(rl_pri + 0x100).unwrap_or(0));
            }
        }
    }
    if ch.inst_vram != 0 {
        let gp48 = host_pramin_read32(&mut host, ch.inst_vram + 0x48);
        let gp4c = host_pramin_read32(&mut host, ch.inst_vram + 0x4c);
        let sci = host_pramin_read32(&mut host, ch.inst_vram + 0xfc);
        let pdb_hi = host_pramin_read32(&mut host, ch.inst_vram + 0x204);
        let fhub_vmmu = host.read32(0x0000_a0d4).unwrap_or(0);
        let mmu_vmmu = host.read32(0x0010_0ef8).unwrap_or(0);
        unsafe {
            nv_rs_gsp_log(session.pci, 84, gp48, gp4c);
            nv_rs_gsp_log(session.pci, 85, sci, pdb_hi);
            nv_rs_gsp_log(session.pci, 92, fhub_vmmu, mmu_vmmu);
        }
    }
    unsafe {
        nv_rs_gsp_log(
            session.pci,
            74,
            guest_token,
            vf_hw_token | (u32::from(vf_write_ok) << 31),
        );
        nv_rs_gsp_log(session.pci, 76, chram_after_vf, ch.chid);
        nv_rs_gsp_log(session.pci, 79, userd_get, userd_put);
        nv_rs_gsp_log(session.pci, 80, inst_pdb_lo, inst_gp_put);
        nv_rs_gsp_log(session.pci, 86, fault_put0, fault_status);
        nv_rs_gsp_log(session.pci, 66, fault_addr_lo, fault_addr_hi);
        nv_rs_gsp_log(session.pci, 69, fault_inst_lo, fault_info);
    }
}

/// Flushes hardware MMU TLB for a VF `INVALIDATE_TLB` (`0xc8`) RPC (`rpc_invalidate_tlb_v23_03`).
#[inline(never)]
pub fn vf_invalidate_tlb_gsp(
    gpu_id: u32,
    gfid: u32,
    pdb_gpa: u64,
    reg_val: u32,
) -> Option<NvStatus> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let all_pdb = (reg_val & 0x2) != 0 || pdb_gpa == 0;
    let _ = host.write32(0x0010_0e68, gfid << 26);
    if all_pdb {
        host_flush_tlb_ga102_all(&mut host);
    } else if let Some(pdb_spa) = translate_vf_gpa_to_spa(session, &mut host, ws, gfid, pdb_gpa) {
        host_flush_tlb_ga102(&mut host, pdb_spa);
    } else {
        host_flush_tlb_ga102_all(&mut host);
    }
    let _ = host.write32(0x0010_0e68, 0);
    unsafe { nv_rs_gsp_log(session.pci, 67, pdb_gpa as u32, reg_val) };
    Some(NvStatus::OK)
}

/// Forwards a VF `IDLE_CHANNELS` (`0x16`, `rpc_idle_channels_v03_00`) RPC to PF GSP-RM.
#[inline(never)]
pub fn vf_idle_channels_gsp(gpu_id: u32, payload: &[u8]) -> Option<NvStatus> {
    if payload.len() < 12 {
        return Some(NvStatus::INVALID_ARGUMENT);
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &mut *session.workspace };
    let mut host = GspPciHost::with_ws(session.pci, ws);
    let nchannels = rd_u32_le(payload, 8) as usize;
    let total = 12usize.saturating_add(nchannels.saturating_mul(12));
    if total > payload.len() || total > ws.tx_payload.len() {
        return Some(NvStatus::INVALID_ARGUMENT);
    }
    if nchannels > 0 {
        let first_client = rd_u32_le(payload, 12);
        if let Err(e) = session.ensure_client_registered(first_client, &mut host, ws) {
            return Some(e);
        }
    }
    copy_bytes_novec(&mut ws.tx_payload[..total], &payload[..total]);
    let st = sysmem_rpc_call(
        session.abi,
        &mut session.queue,
        &mut session.shared,
        &mut host,
        &mut ws.scratch,
        &mut ws.nvdm_buf,
        func::IDLE_CHANNELS,
        &ws.tx_payload[..total],
        &mut ws.rx_payload,
        12,
        GSP_RPC_POLL_ITERS,
    )
    .map(|(s, _)| s)
    .unwrap_or_else(|e| e);
    Some(st)
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110,
        _ => -5,
    }
}

pub const fn is_gsp_rm_arch(boot_id: &BootId) -> bool {
    match boot_id.arch_family() {
        Some(family) => family.uses_gsp_rm(),
        None => false,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_booter_dma_into(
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

    let mut tmp = HeapBuf::allocate(img_b.len())?;
    copy_bytes_novec(tmp.as_mut_slice(), img_b);
    patch_booter_signature(tmp.as_mut_slice(), sig_b, num_sigs, patch_loc, fuse_ver)
        .map_err(status_errno)?;

    let buf = DmaBuffer::allocate(dma, img_b.len() as u64)?;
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

#[inline(never)]
fn ensure_wpr2_frts_ga102(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut LockedGpuRegisters,
    frts_offset: u64,
    frts_size: u64,
) -> Result<(), i32> {
    let wpr2_hi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .map_err(status_errno)?;
    if (wpr2_hi >> 4) != 0 {
        unsafe { nv_rs_gsp_log(pci, 50, wpr2_hi, 0) };
        return Ok(());
    }
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        nv_rs_gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        unsafe { nv_rs_gsp_log(pci, 51, rc as u32, vbios_len as u32) };
        return Err(if rc != 0 { rc } else { -5 });
    }
    let vbios = &vbios_buf.as_mut_slice()[..vbios_len];
    unsafe { nv_rs_gsp_log(pci, 51, vbios_len as u32, rd_u32_le(vbios, 0)) };
    let desc = match parse_fwsec_from_vbios(vbios) {
        Ok(d) => {
            unsafe { nv_rs_gsp_log(pci, 53, d.image_offset as u32, d.image_size as u32) };
            d
        }
        Err(st) => {
            unsafe { nv_rs_gsp_log(pci, 53, 0x8000_0000 | st.0, vbios_len as u32) };
            return Err(status_errno(st));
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
            nv_rs_gsp_log(
                pci,
                54,
                0x8000_0000 | st.0,
                (fuse_ver << 16) | u32::from(desc.sig_versions),
            )
        };
        return Err(status_errno(st));
    }
    unsafe { nv_rs_gsp_log(pci, 54, fuse_ver, u32::from(desc.sig_versions)) };

    let fwsec_dma = DmaBuffer::allocate(dma, desc.image_size as u64)?;
    log_dma_addr(pci, 118, fwsec_dma.mapping.address);
    if let Err(e) = fwsec_dma.write_all(dma, fwsec_tmp.as_mut_slice()) {
        fwsec_dma.release(dma);
        return Err(e);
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
    fwsec_dma.release(dma);
    let out = out.map_err(status_errno)?;
    let scratch_e = regs.read32(0x0000_1438).unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 52, out.mailbox0, scratch_e) };
    if (scratch_e >> 16) != 0 {
        return Err(-5);
    }
    verify_frts_wpr2(regs, frts_offset, true).map_err(status_errno)?;
    let wlo = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0);
    let whi = regs
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 55, wlo, whi) };
    Ok(())
}

#[inline(never)]
fn run_fwsec_sb_ga102(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    regs: &mut impl RegisterIo,
) -> Result<(), i32> {
    let mut vbios_buf = HeapBuf::allocate(VBIOS_MAX_BYTES)?;
    let mut vbios_len = 0usize;
    let rc = unsafe {
        nv_rs_gsp_read_vbios(
            pci,
            vbios_buf.as_mut_slice().as_mut_ptr(),
            VBIOS_MAX_BYTES,
            &mut vbios_len,
        )
    };
    if rc != 0 || vbios_len < 512 {
        return Err(if rc != 0 { rc } else { -5 });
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
        return Err(e);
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
    unsafe { nv_rs_gsp_log(pci, 48, pre_s234, pre_s1454) };
    let _ = reset_falcon_ga102(regs, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    let pre_gsp_dbg = regs.read32(0x0011_0094).unwrap_or(0);
    let pre_gsp_exci = regs.read32(0x0011_00d0).unwrap_or(0);
    let pre_gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    let pre_gsp_b190 = regs.read32(0x0011_1190).unwrap_or(0);
    unsafe {
        nv_rs_gsp_log(pci, 73, pre_gsp_exci, pre_gsp_dbg);
        nv_rs_gsp_log(pci, 74, pre_gsp_sctl, pre_gsp_b190);
    }
    let out = execute_hs_falcon_ga102(regs, FalconRegs::GA102_GSP, &exec, |us| unsafe {
        nv_rs_os_busy_us(us);
    });
    fwsec_dma.release(dma);
    let out = out.map_err(status_errno)?;
    let s128 = regs.read32(0x0011_8128).unwrap_or(0);
    let s234 = regs.read32(0x0011_8234).unwrap_or(0);
    let s1454 = regs.read32(0x0000_1454).unwrap_or(0);
    let gsp_cpuctl = regs.read32(0x0011_0100).unwrap_or(0);
    let gsp_sctl = regs.read32(0x0011_0240).unwrap_or(0);
    unsafe {
        nv_rs_gsp_log(
            pci,
            56,
            out.mailbox0,
            (s1454 << 16) | (s234 & 0xff) | ((s128 & 1) << 8),
        );
        if (s234 & 0xff) != 0xff {
            nv_rs_gsp_log(pci, 49, gsp_cpuctl, gsp_sctl);
            let exci = regs.read32(0x0011_00d0).unwrap_or(0);
            let dbginfo = regs.read32(0x0011_0094).unwrap_or(0);
            let bvec = regs.read32(0x0011_0104).unwrap_or(0);
            let brom_180 = regs.read32(0x0011_1180).unwrap_or(0);
            let brom_190 = regs.read32(0x0011_1190).unwrap_or(0);
            let brom_194 = regs.read32(0x0011_1194).unwrap_or(0);
            let s1450 = regs.read32(0x0000_1450).unwrap_or(0);
            nv_rs_gsp_log(pci, 75, exci, dbginfo);
            nv_rs_gsp_log(pci, 76, bvec, brom_180);
            nv_rs_gsp_log(pci, 77, brom_190, brom_194);
            nv_rs_gsp_log(
                pci,
                78,
                s1450,
                u32::from(desc.engine_id_mask) | (u32::from(desc.ucode_id) << 16),
            );
        }
    }
    Ok(())
}

/// R620 init handshake: links `statq` v2.0, sends `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`),
/// and services async `EXEC_GENERIC_BOOTLOADER` (`0x0001_0002`), `EXEC_HS_BINARY` (`0x0001_0003`),
/// and `GSP_RUN_CPU_SEQUENCER` (`0x1002`) until the `GMCAPI_CMD_GSP_INIT` response arrives.
#[inline(never)]
fn run_gsp_init_620_live(
    pci: *mut c_void,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    host: &mut BootBar0Host<'_>,
) -> Result<u32, i32> {
    let q_handle = session.shared.handle;
    let mut linked = false;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        unsafe { nv_rs_gsp_queue_sync_read(q_handle) };
        match session
            .queue
            .try_link_statq_620(session.shared.as_mut_slice(), host)
        {
            Ok(true) => {
                linked = true;
                break;
            }
            Ok(false) => unsafe { nv_rs_os_busy_us(10) },
            Err(e) => return Err(status_errno(e)),
        }
    }
    if !linked {
        unsafe { nv_rs_gsp_log(pci, 70, 0xffff_fffe, 0) };
        return Err(-110);
    }
    unsafe { nv_rs_gsp_log(pci, 71, session.queue.statq_count, 620) };

    let notify_op_addr = session.notify_op_dma.as_ref().ok_or(-12)?.mapping.address;
    let p = state.pci_info;
    let si = R620SystemInfo {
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
        enable_resizable_bar: true,
        enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
        unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
        disable_ecc: unsafe { nv_rs_disable_ecc() },
        sriov_total_vfs: p.sriov_total_vfs,
        sriov_first_vf_offset: p.sriov_first_vf_offset,
        sriov_vf_flags: u64::from(p.sriov_vf_flags),
        vf_first_bar0: p.vf_bar0_phys,
        vf_first_bar1: p.vf_bar1_phys,
        vf_first_bar2: p.vf_bar2_phys,
    };
    let si_len = si
        .encode_nvkv(&mut state.tx_payload)
        .map_err(status_errno)?;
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
            || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
        )
        .map_err(status_errno)?;

    let mut seq_cmds = 0u32;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        let recv = session
            .queue
            .recv_one_620(
                session.shared.as_mut_slice(),
                &mut state.scratch,
                host,
                || unsafe { nv_rs_gsp_queue_sync_read(q_handle) },
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;
        match recv {
            Some((NVDM_TYPE_GMCAPI, nvdm_len)) => {
                let gmc_slice = &state.scratch
                    [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len];
                let hdr = GmcApiHeader::decode(gmc_slice).map_err(status_errno)?;
                let body = &gmc_slice[GMCAPI_HEADER_BYTES..];
                let cid = hdr.command_id();
                if hdr.is_response() && cid == gmcapi_cmd::GSP_INIT && hdr.sequence == init_seq {
                    if hdr.param != 0 {
                        unsafe { nv_rs_gsp_log(pci, 73, hdr.param, seq_cmds) };
                        return Err(status_errno(NvStatus(hdr.param)));
                    }
                    let pay_len = (hdr.size as usize).min(body.len());
                    R620GspStaticConfig::decode_into(
                        &body[..pay_len],
                        &mut session.static_info_620,
                    )
                    .map_err(status_errno)?;
                    copy_bytes_novec(
                        &mut session.static_info.gpu_uuid,
                        &session.static_info_620.gpu_uuid,
                    );
                    copy_bytes_novec(
                        &mut session.static_info.gpu_name,
                        &session.static_info_620.gpu_name,
                    );
                    copy_bytes_novec(
                        &mut session.static_info.gpu_short_name,
                        &session.static_info_620.gpu_short_name,
                    );
                    session.static_info.chip_sub_rev = session.static_info_620.chip_sub_rev;
                    session.has_static_info = true;
                    let uuid_w0 = rd_u32_le(&session.static_info.gpu_uuid, 0);
                    unsafe {
                        nv_rs_gsp_log(pci, 80, 0, uuid_w0);
                        nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
                        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
                    }
                    return Ok(seq_cmds);
                } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_GENERIC_BOOTLOADER {
                    let bl_params =
                        GspLoadExecGenericBootloaderParams::parse(body).map_err(status_errno)?;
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
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(1);
                } else if !hdr.is_response() && cid == gmcapi_cmd::EXEC_HS_BINARY {
                    let hs_params = GspLoadExecHsBinaryParams::parse(body).map_err(status_errno)?;
                    handle_exec_hs_binary_ga102(
                        host.regs,
                        &hs_params,
                        host.libos_args_dma,
                        host.boot_app_version,
                        |us| unsafe { nv_rs_os_busy_us(us) },
                    )
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(1);
                }
            }
            Some((NVDM_TYPE_RM_RPC, nvdm_len)) => {
                let rpc = RpcHeader::decode(
                    &state.scratch
                        [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + nvdm_len],
                )
                .map_err(|_| NvStatus(0x2f))
                .map_err(status_errno)?;
                let plen = (rpc.length as usize).saturating_sub(RPC_HEADER_BYTES);
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran = execute_rpc_sequencer(
                        host,
                        &state.scratch
                            [MSG_620_RPC_PAYLOAD_OFFSET..MSG_620_RPC_PAYLOAD_OFFSET + plen],
                    )
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(ran);
                }
            }
            Some(_) => {}
            None => unsafe { nv_rs_os_busy_us(10) },
        }
    }
    Err(-110)
}

#[inline(never)]
fn wait_gsp_init_done_live(
    pci: *mut c_void,
    queue: &mut SysmemGspQueue,
    shared: &mut SharedQueueOwned,
    host: &mut BootBar0Host<'_>,
    scratch: &mut [u8],
) -> Result<u32, i32> {
    let q_handle = shared.handle;
    let mut linked = false;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        unsafe { nv_rs_gsp_queue_sync_read(q_handle) };
        match queue.try_link_statq(shared.as_mut_slice()) {
            Ok(true) => {
                linked = true;
                break;
            }
            Ok(false) => unsafe { nv_rs_os_busy_us(10) },
            Err(e) => return Err(status_errno(e)),
        }
    }
    if !linked {
        return Err(-110);
    }
    unsafe { nv_rs_gsp_log(pci, 71, queue.statq_count, 580) };

    let mut seq_cmds = 0u32;
    for _ in 0..GSP_BOOT_POLL_ITERS {
        let recv = queue
            .recv_one_580(
                shared.as_mut_slice(),
                scratch,
                || unsafe { nv_rs_gsp_queue_sync_read(q_handle) },
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;
        match recv {
            Some((_seq, rpc, plen)) => {
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran = execute_rpc_sequencer(
                        host,
                        &scratch[MSG_580_PAYLOAD_OFFSET..MSG_580_PAYLOAD_OFFSET + plen],
                    )
                    .map_err(status_errno)?;
                    seq_cmds = seq_cmds.saturating_add(ran);
                } else if rpc.function == event::GSP_INIT_DONE {
                    unsafe { nv_rs_gsp_log(pci, 73, rpc.rpc_result, seq_cmds) };
                    if rpc.rpc_result != 0 {
                        return Err(status_errno(NvStatus(rpc.rpc_result)));
                    }
                    return Ok(seq_cmds);
                }
            }
            None => unsafe { nv_rs_os_busy_us(10) },
        }
    }
    Err(-110)
}

#[inline(never)]
fn allocate_session_dma_buffers(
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
fn maybe_unlock_ada_tensor(guard: &mut LockedGpuRegisters, gpu_id: u32) {
    if !unsafe { nv_rs_unlock_ada_tensor() } {
        return;
    }
    use nv_rs_core::gpu::ada_tensor_unlock::{try_unlock_ada_tensor, AdaUnlockStatus};
    match try_unlock_ada_tensor(guard) {
        AdaUnlockStatus::Unlocked {
            ss0_after,
            ss1_after,
            ..
        } => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 1, 0, ss0_after, ss1_after);
        },
        AdaUnlockStatus::AlreadyUnlocked => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 2, 0, 0, 0);
        },
        AdaUnlockStatus::PlmLocked { plm } => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, 0, 0);
        },
        AdaUnlockStatus::UnsupportedArch { arch } => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0);
        },
        AdaUnlockStatus::BusError => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0);
        },
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stage_wpr_and_init_rpcs(
    pci: *mut c_void,
    guard: &mut LockedGpuRegisters,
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
    let local_mem_range = guard.read(REG_PFB_CSTATUS).unwrap_or(0);
    // Program a live 4 KiB sysmem flush page (`kmemsysProgramSysmemFlushBuffer_GA100`)
    // before any Falcon/GSP boot so stale IOVAs left in `0x100c10`/`0x100c40` from a
    // prior driver load cannot trigger periodic AMD-Vi/DMAR read faults on FB flushes.
    if let Some(ref flush) = session.sysmem_flush_dma {
        let shifted = flush.mapping.address >> 8;
        let lo = shifted as u32;
        let hi = ((shifted >> 32) as u32) & 0x7f;
        let _ = guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, hi);
        let _ = guard.write(REG_PFB_NISO_FLUSH_SYSMEM_ADDR, lo);
    }
    let decoded_fb = decode_usable_fb_size_gp102(local_mem_range);
    let fb_size = if decoded_fb >= (64u64 << 20) {
        decoded_fb
    } else {
        GSP_DEFAULT_FB_SIZE
    };
    let fb_mb = (fb_size >> 20) as u32;
    let vga_reg = guard.read(REG_PDISP_VGA_WORKSPACE_BASE).unwrap_or(0);
    let vga_workspace_offset = if (vga_reg & (1 << 3)) != 0 {
        Some(u64::from(vga_reg & !0xff) << 8)
    } else {
        None
    };

    let vgpu_single_vm = session.abi == GspAbiVersion::R620 && state.pci_info.sriov_total_vfs > 0;
    let gsp_fw_heap_size = match session.abi {
        GspAbiVersion::R620 if vgpu_single_vm => {
            // 620.73.04 `kgspVgpuFwHeapSize_TU102` in Single-VM mode (`GSP_FW_HEAP_SIZE_VGPU_1VM`):
            // 174 MiB fits within GA10x 256 MiB pre-scrubbed top-of-FB while carving VF partition sub-heap.
            174u64 << 20
        }
        GspAbiVersion::R620 => {
            // Exact 620.73.04 `_kgspCalculateFwHeapSize` on GA10x:
            // os_carveout=7M + base_rm=8M + ucode_reclaim=55M + per_gb(96K) + client_alloc(96M)
            // clamped to [37 MiB, 265 MiB] and fitting inside 256 MiB pre-scrubbed top-of-FB.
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
        vf_partition_count: if vgpu_single_vm { 1 } else { 0 },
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
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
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
                || unsafe { nv_rs_gsp_queue_sync_write(q_handle) },
            )
            .map_err(status_errno)?;
        session.shared.sync_write();
    }

    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2);
        nv_rs_gsp_log(pci, 20, fb_mb, (state.wpr_meta.frts_offset >> 20) as u32);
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
    guard: &mut LockedGpuRegisters,
    dma: &mut LinuxDma,
    session: &mut LiveGspSession,
    state: &mut GspWorkspace,
    boot_app_version: u32,
) -> Result<u32, i32> {
    let pre_wlo = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
        .unwrap_or(0)
        >> 4;
    let pre_whi = guard
        .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        .unwrap_or(0)
        >> 4;
    let frts_lo_4k = (state.wpr_meta.frts_offset >> 12) as u32;
    unsafe { nv_rs_gsp_log(pci, 57, pre_wlo, pre_whi) };
    if pre_whi != 0 && pre_wlo < frts_lo_4k {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let _ = run_fwsec_sb_ga102(pci, dma, guard);
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_SEC2, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let pre_sec_rm = guard.read32(0x0084_0084).unwrap_or(0);
            let pre_sec_sctl = guard.read32(0x0084_0240).unwrap_or(0);
            let pre_sec_exci = guard.read32(0x0084_00d0).unwrap_or(0);
            let pre_sec_dbg = guard.read32(0x0084_0094).unwrap_or(0);
            let pre_sec_b190 = guard.read32(0x0084_1190).unwrap_or(0);
            let pre_sec_hw2 = guard.read32(0x0084_00f4).unwrap_or(0);
            let sec_rplm = guard.read32(0x0084_03c4).unwrap_or(0);
            let gsp_rplm = guard.read32(0x0011_03c4).unwrap_or(0);
            let pmc_en = guard.read32(0x0000_0200).unwrap_or(0);
            let mmu_wpr_ctrl = guard.read32(0x001f_a82c).unwrap_or(0);
            unsafe {
                nv_rs_gsp_log(pci, 67, pre_sec_rm, pre_sec_sctl);
                nv_rs_gsp_log(pci, 70, pre_sec_exci, pre_sec_dbg);
                nv_rs_gsp_log(pci, 71, pre_sec_b190, pre_sec_hw2);
                nv_rs_gsp_log(pci, 79, sec_rplm, gsp_rplm);
                nv_rs_gsp_log(pci, 81, pmc_en, mmu_wpr_ctrl);
            }
            for idx in 0..24u32 {
                let v = guard.read32(0x0000_1400 + idx * 4).unwrap_or(0);
                if v != 0 {
                    unsafe { nv_rs_gsp_log(pci, 82, idx, v) };
                }
            }
            for idx in 0..16u32 {
                let v = guard.read32(0x0011_8200 + idx * 4).unwrap_or(0);
                if v != 0 {
                    unsafe { nv_rs_gsp_log(pci, 83, idx, v) };
                }
            }
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us);
                });
            match ul_res {
                Ok(o) => {
                    unsafe { nv_rs_gsp_log(pci, 58, o.mailbox0, o.mailbox1) };
                    if o.mailbox0 != 0 {
                        let s234 = guard.read32(0x0011_8234).unwrap_or(0);
                        let s0f8 = guard.read32(0x0011_80f8).unwrap_or(0);
                        let gsp_ctl = guard.read32(0x0011_1388).unwrap_or(0);
                        let gsp_bcr = guard.read32(0x0011_1668).unwrap_or(0);
                        let sec_rm = guard.read32(0x0084_0084).unwrap_or(0);
                        let gsp_rm = guard.read32(0x0011_0084).unwrap_or(0);
                        let wlo = guard
                            .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)
                            .unwrap_or(0);
                        let whi = guard
                            .read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)
                            .unwrap_or(0);
                        let sec_cpuctl = guard.read32(0x0084_0100).unwrap_or(0);
                        let sec_sctl = guard.read32(0x0084_0240).unwrap_or(0);
                        let sec_exci = guard.read32(0x0084_00d0).unwrap_or(0);
                        let sec_bvec = guard.read32(0x0084_0104).unwrap_or(0);
                        let sec_b190 = guard.read32(0x0084_1190).unwrap_or(0);
                        let sec_b194 = guard.read32(0x0084_1194).unwrap_or(0);
                        let sec_dbg = guard.read32(0x0084_0094).unwrap_or(0);
                        let s238 = guard.read32(0x0011_8238).unwrap_or(0);
                        let gsp_perr = guard.read32(0x0011_141c).unwrap_or(0);
                        let s1438 = guard.read32(0x0000_1438).unwrap_or(0);
                        unsafe {
                            nv_rs_gsp_log(pci, 59, s234, s0f8);
                            nv_rs_gsp_log(pci, 62, gsp_ctl, gsp_bcr);
                            nv_rs_gsp_log(pci, 63, sec_rm, gsp_rm);
                            nv_rs_gsp_log(pci, 64, wlo, whi);
                            nv_rs_gsp_log(pci, 65, sec_cpuctl, sec_sctl);
                            nv_rs_gsp_log(pci, 66, gsp_perr, s1438);
                            nv_rs_gsp_log(pci, 68, sec_exci, sec_bvec);
                            nv_rs_gsp_log(pci, 69, sec_b190, sec_b194);
                            nv_rs_gsp_log(pci, 72, sec_dbg, s238);
                        }
                    }
                }
                Err(e) => unsafe { nv_rs_gsp_log(pci, 58, 0x8000_0000 | e.0, 0) },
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
        .map_err(status_errno)?;
    unsafe { nv_rs_gsp_log(pci, 60, bl_out.mailbox0, bl_out.mailbox1) };
    if bl_out.mailbox0 == 0x29 {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(guard, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let _ = run_fwsec_sb_ga102(pci, dma, guard);
            let ul_res =
                execute_hs_falcon_ga102(guard, FalconRegs::GA102_SEC2, &ul_params, |us| unsafe {
                    nv_rs_os_busy_us(us)
                });
            if let Ok(o) = ul_res {
                if o.mailbox0 == 0 {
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
                    .map_err(status_errno)?;
                }
            }
        }
    }
    if bl_out.mailbox0 != 0 {
        return Err(-5);
    }

    guard
        .write32(riscv_reg::NV_PGSP_FALCON_OS, boot_app_version)
        .map_err(status_errno)?;
    let riscv_active = is_riscv_active_ga102(guard, FalconRegs::GA102_GSP).unwrap_or(false);
    let br_ret = guard.read32(0x0011_165c).unwrap_or(0);
    unsafe { nv_rs_gsp_log(pci, 61, u32::from(riscv_active), br_ret) };

    let mut host = BootBar0Host {
        regs: guard,
        reg_save_area: [0; 8],
        libos_args_dma: libos_addr,
        boot_app_version,
    };
    state.libos_args_dma = libos_addr;
    state.boot_app_version = boot_app_version;

    let init_res = match session.abi {
        GspAbiVersion::R620 => run_gsp_init_620_live(pci, session, state, &mut host),
        GspAbiVersion::R580 => {
            let seq_cmds = wait_gsp_init_done_live(
                pci,
                &mut session.queue,
                &mut session.shared,
                &mut host,
                &mut state.scratch,
            )?;
            zero_bytes_novec(&mut state.tx_payload[..GSP_STATIC_INFO_BYTES]);
            let (st_info, info_len) = sysmem_rpc_call(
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
            )
            .map_err(status_errno)?;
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
                Err(status_errno(st_info))
            } else {
                Ok(seq_cmds)
            }
        }
    };

    if let Err(e) = init_res {
        if let Some(ul_params) = session.booter_unload_params {
            let _ = reset_falcon_ga102(host.regs, FalconRegs::GA102_GSP, 200_000, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
            let _ = run_fwsec_sb_ga102(pci, dma, host.regs);
            let ul_res = execute_hs_falcon_ga102(
                host.regs,
                FalconRegs::GA102_SEC2,
                &ul_params,
                |us| unsafe { nv_rs_os_busy_us(us) },
            );
            match ul_res {
                Ok(o) => unsafe { nv_rs_gsp_log(pci, 91, o.mailbox0, o.mailbox1) },
                Err(er) => unsafe { nv_rs_gsp_log(pci, 91, 0x8000_0000 | er.0, 0) },
            }
        }
        return Err(e);
    }
    init_res
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_ga102_boot_sequence(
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
) -> Result<u32, i32> {
    let mut sig_dma: Option<DmaBuffer> = None;
    let mut boot_dma: Option<DmaBuffer> = None;
    let mut booter_load_dma: Option<DmaBuffer> = None;

    let res = (|| -> Result<u32, i32> {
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
        s_dma.write_all(dma, signature)?;
        sig_dma = Some(s_dma);

        let mut guard = unsafe { lease.lock_register_io() }?;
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
        b_dma.write_all(dma, boot_img)?;
        boot_dma = Some(b_dma);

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
            nv_rs_gsp_log(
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
            &mut booter_load_dma,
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
        if let Some(ref b) = booter_load_dma {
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

        stage_execute_and_wait_gsp(pci, &mut guard, dma, session, state, boot_desc.app_version)
    })();

    if let Some(b) = booter_load_dma {
        b.release(dma);
    }
    if let Some(b) = boot_dma {
        b.release(dma);
    }
    if let Some(b) = sig_dma {
        b.release(dma);
    }
    res
}

/// Executes the Turing–Blackwell GSP-RM boot pipeline (R620 default, R580 fallback/compat)
/// and installs a persistent `LiveGspSession` when `level >= 9` (`runtime_engines=1`).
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
        nv_rs_gsp_log(pci, 1, fw_family as u32, level);
    }
    if level == 0 {
        return Err(-95);
    }
    if level >= 9 && has_session_for(unsafe { nv_rs_pci_gpu_id(pci) }) {
        return Ok(());
    }

    let (loaded_gsp, resolved_abi, resolved_release) =
        match unsafe { LoadedFirmware::request_gsp(pci, fw_family) } {
            Ok(ok) => {
                unsafe {
                    nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, ok.0.size as u32);
                    nv_rs_gsp_log(pci, 2, ok.0.size as u32, resolved_abi_tag(ok.1));
                }
                ok
            }
            Err(err) => {
                unsafe {
                    nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32);
                    nv_rs_gsp_log(pci, 2, err as u32, 0xffff);
                }
                return Err(err);
            }
        };

    let loaded_ucodes = if resolved_abi == GspAbiVersion::R620 {
        let ucodes_name =
            gsp_image::ucodes_filename_cstr_for_release(fw_family, resolved_release).ok_or(-95)?;
        Some(unsafe { LoadedFirmware::request_name(pci, ucodes_name) }?)
    } else {
        None
    };

    let loaded_pack = match unsafe { LoadedFirmware::request_boot_pack(pci, fw_family) } {
        Ok(p) => {
            unsafe { nv_rs_gsp_log(pci, 3, p.size as u32, 0) };
            p
        }
        Err(err) => {
            unsafe { nv_rs_gsp_log(pci, 3, err as u32, 0xffff) };
            return Err(err);
        }
    };

    let gsp_elf = GspFirmware::parse(loaded_gsp.bytes()).map_err(|_| -22)?;
    if !gsp_elf.validate_version(resolved_release.fw_version()) {
        unsafe { nv_rs_gsp_log(pci, 4, 0xbad0_0001, 0) };
        return Err(-22);
    }
    let fwimage = gsp_elf.fwimage().ok_or(-22)?;
    let signature = gsp_elf.signature_for(&profile, false).ok_or(-22)?;
    let pack = GspBootPack::parse(loaded_pack.bytes()).map_err(status_errno)?;

    let mut ws = HeapWorkspace::allocate()?;
    let pci_rc = unsafe { nv_rs_gsp_pci_info(pci, &mut ws.as_mut().pci_info) };
    if pci_rc != 0 {
        return Err(pci_rc);
    }

    let mut dma = match unsafe { LinuxDma::from_owned_pci(pci, 40) } {
        Ok(d) => d,
        Err(_) => unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?,
    };
    let bm_rc = unsafe { nv_rs_pci_bus_master(pci, true) };
    if bm_rc != 0 {
        let _ = dma.close_in_place();
        return Err(bm_rc);
    }
    let radix3 = match Radix3Owned::allocate(pci, fwimage) {
        Ok(r) => r,
        Err(e) => {
            let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
            let _ = dma.close_in_place();
            return Err(e);
        }
    };
    let (ucodes_radix3, ucodes_lvl0, ucodes_len) = if let Some(ref uc) = loaded_ucodes {
        let uc_bytes = uc.bytes();
        let r = match Radix3Owned::allocate(pci, uc_bytes) {
            Ok(r) => r,
            Err(e) => {
                drop(radix3);
                let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
                let _ = dma.close_in_place();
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
            drop(ucodes_radix3);
            drop(radix3);
            let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
            let _ = dma.close_in_place();
            return Err(e);
        }
    };

    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = match pool.acquire_slot(gpu_id) {
        Ok(s) => s,
        Err(e) => {
            let mut sh = shared;
            sh.free_now();
            drop(ucodes_radix3);
            drop(radix3);
            let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
            let _ = dma.close_in_place();
            return Err(e);
        }
    };
    session.gpu_id = gpu_id;
    session.pci = pci;
    session.family = family;
    session.abi = resolved_abi;
    session.shared = shared;
    let radix3_lvl0 = radix3.lvl0_dma;
    session.fw_radix3 = Some(radix3);
    session.ucodes_radix3 = ucodes_radix3;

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
    // mapped until `session.teardown()`.
    drop(loaded_ucodes);
    drop(loaded_pack);
    drop(loaded_gsp);
    session.dma = Some(dma);
    match boot_res {
        Ok(_seq_cmds) => {
            let non_wpr = if session.abi == GspAbiVersion::R620
                && session.static_info_620.non_wpr_heap_offset != 0
            {
                session.static_info_620.non_wpr_heap_offset
            } else {
                ws.as_mut().wpr_meta.non_wpr_heap_offset
            };
            let (usable_base, usable_end) = if session.abi == GspAbiVersion::R620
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
                if best.1 > best.0 + 0x500_0000 {
                    best
                } else {
                    (0, non_wpr.saturating_sub(0x100_0000))
                }
            } else {
                (0, non_wpr.saturating_sub(0x100_0000))
            };
            let vram_top = usable_end & !0xfff;
            let video_end = vram_top.saturating_sub(0x400_0000) & !0x1f_ffff;
            if vram_top > video_end + 0x10_0000 && video_end > usable_base + 0x10_0000 {
                session.vram_floor = video_end;
                session.vram_cursor = vram_top;
            }
            let mut bar1_blk = 0u32;
            let _ = unsafe { nv_rs_pci_read32(pci, 0x1704, &mut bar1_blk) };
            let mut fbhub_cfg0 = 0u32;
            let mut hyp_ctl = 0u32;
            let mut vmmu_cfg0 = 0u32;
            let mut vmmu_t0 = 0u32;
            let mut vmmu_t1 = 0u32;
            let _ = unsafe { nv_rs_pci_read32(pci, u64::from(REG_PFB_FBHUB_VMMU_CFG0_TU102), &mut fbhub_cfg0) };
            let _ = unsafe { nv_rs_pci_read32(pci, u64::from(vmmu_hypervisor_ctl_reg(family)), &mut hyp_ctl) };
            let _ = unsafe { nv_rs_pci_read32(pci, u64::from(vmmu_cfg0_reg(family)), &mut vmmu_cfg0) };
            let _ = unsafe { nv_rs_pci_read32(pci, u64::from(REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE), &mut vmmu_t0) };
            let _ = unsafe { nv_rs_pci_read32(pci, u64::from(REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + 0x20), &mut vmmu_t1) };
            unsafe {
                nv_rs_gsp_log(pci, 85, bar1_blk, (video_end >> 20) as u32);
                nv_rs_gsp_log(
                    pci,
                    95,
                    session.static_info_620.sriov_max_gfid,
                    (session.static_info_620.vmmu_segment_size >> 20) as u32,
                );
                nv_rs_gsp_log(pci, 96, fbhub_cfg0, hyp_ctl);
                nv_rs_gsp_log(pci, 97, vmmu_cfg0, vmmu_t0);
                nv_rs_gsp_log(pci, 98, vmmu_t1, ws.as_mut().pci_info.sriov_total_vfs);
                nv_rs_gsp_log(
                    pci,
                    99,
                    (usable_base >> 12) as u32,
                    (video_end >> 12) as u32,
                );
            }
            session.active = true;
            session.workspace = ws.into_raw();
            setup_bar1_identity_gsp(session, video_end);
            if level >= 9 {
                #[cfg(not(nv_rs_edu_guest))]
                unsafe {
                    nv_rs_rm_api_lock();
                    if video_end > usable_base + 0x20_0000 {
                        crate::rmapi_node::set_gsp_video_region(gpu_id, usable_base, video_end - 1);
                    }
                    if session.has_static_info {
                        crate::rmapi_node::set_gpu_gsp_static_info_by_id(
                            gpu_id,
                            session.static_info.gpu_uuid,
                            session.static_info.gpu_name,
                        );
                        crate::rmapi_node::set_gpu_gsp_extended_info_by_id(
                            gpu_id,
                            session.static_info.gpu_short_name,
                            session.static_info.chip_sub_rev,
                        );
                    }
                    nv_rs_runtime_park(pci);
                    nv_rs_rm_api_unlock();
                }
            } else {
                session.teardown();
            }
            Ok(())
        }
        Err(e) => {
            session.active = false;
            session.teardown();
            Err(e)
        }
    }
}

const fn resolved_abi_tag(abi: GspAbiVersion) -> u32 {
    match abi {
        GspAbiVersion::R580 => 580,
        GspAbiVersion::R620 => 620,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::{
        cmdq_head_reg, msgq_head_reg, pack_message, unpack_message, AllocRootPayload,
        ContinuationSplitter, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    };

    const TEST_RING_BYTES: usize = (GSP_RING_PAGES as usize) * MSG_PAGE_BYTES;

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

    fn push_gsp_reply(
        host: &mut MockGspHost,
        msgq: &mut [u8],
        msgq_head: &mut u32,
        func_id: u32,
        start_seq: u32,
        status: u32,
        payload: &[u8],
    ) {
        let mut split =
            ContinuationSplitter::new(func_id, payload, start_seq, 0, GSP_PACKET_MAX_RPC_BYTES)
                .unwrap();
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first = true;
        while let Some((mut hdr, chunk)) = split.next_chunk() {
            hdr.rpc_result = if first { status } else { 0 };
            hdr.rpc_result_private = 0;
            first = false;
            let (len, _) = pack_message(&mut frame, hdr.sequence, &hdr, chunk).unwrap();
            *msgq_head =
                gsp_transport::write_ring_pages(msgq, GSP_RING_PAGES, *msgq_head, &frame[..len])
                    .unwrap();
            host.set_reg(msgq_head_reg(0).unwrap(), *msgq_head);
        }
    }

    #[test]
    fn gsp_rpc_engine_end_to_end_and_continuation_roundtrip() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
        let mut cmdq = [0u8; TEST_RING_BYTES];
        let mut msgq = [0u8; TEST_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        let root_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::ALLOC_ROOT,
            0,
            0,
            &root_reply,
        );
        let st = eng
            .alloc_root(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                4242,
                b"cuda",
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(host.regs[MockGspHost::idx(cmdq_head_reg(0).unwrap())], 1);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 1);

        let (_seq, tx_rpc, tx_body) = unpack_message(&cmdq[..MSG_PAGE_BYTES]).unwrap();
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
            func::MAP_MEMORY_DMA,
            1,
            0,
            &mdma_reply,
        );
        let st = eng
            .map_memory_dma(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                &mut mdma,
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
            func::GSP_RM_CONTROL,
            2,
            0,
            &ctrl_reply[..total],
        );
        let st = eng
            .rm_control(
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
            func::UNLOADING_GUEST_DRIVER,
            unload_seq,
            0,
            &unload_reply,
        );
        let st = eng
            .unloading_guest_driver(
                &mut host,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                false,
                false,
                0,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        let _ = NV_PGSP_MSGQ_TAIL_0;
    }
}
