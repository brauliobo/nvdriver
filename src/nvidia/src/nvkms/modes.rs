//! Clean-room `#![no_std]` EDID 1.4 / CEA-861 mode parser and NVKMS timing
//! validator for `NVKMS_IOCTL_VALIDATE_MODE_INDEX` (`cmd = 7`) and
//! `NVKMS_IOCTL_VALIDATE_MODE` (`cmd = 8`).
//!
//! Designed for tiny kernel stack frames (`<= 256` B) with zero heap allocation
//! and zero `memcpy`/`memset` runtime dependencies.

use super::EINVAL;

/// Maximum pixel dimensions matching NVKMS / NvDisplay hardware limits.
pub const MAX_DISPLAY_WIDTH: u32 = 16384;
pub const MAX_DISPLAY_HEIGHT: u32 = 16384;
/// Maximum pixel clock in kHz (2.4 GHz covers 8K@60 / 4K@240 DSC).
pub const MAX_PIXEL_CLOCK_KHZ: u32 = 2_400_000;

/// Sync polarity / scan mode flags matching Linux DRM / NVKMS conventions.
pub const MODE_FLAG_PHSYNC: u32 = 1 << 0;
pub const MODE_FLAG_NHSYNC: u32 = 1 << 1;
pub const MODE_FLAG_PVSYNC: u32 = 1 << 2;
pub const MODE_FLAG_NVSYNC: u32 = 1 << 3;
pub const MODE_FLAG_INTERLACE: u32 = 1 << 4;

/// C-ABI mode timing descriptor shared with `nvidia_rs_modeset.c`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvkmsModeTiming {
    pub pixel_clock_khz: u32,
    pub hdisplay: u32,
    pub hsync_start: u32,
    pub hsync_end: u32,
    pub htotal: u32,
    pub vdisplay: u32,
    pub vsync_start: u32,
    pub vsync_end: u32,
    pub vtotal: u32,
    pub flags: u32,
    pub width_mm: u32,
    pub height_mm: u32,
    pub refresh_mhz: u32,
    pub preferred: u8,
    pub pad: [u8; 3],
}

/// Fallback VESA modes exposed when an EDID has no parseable timings.
const FALLBACK_MODES: [NvkmsModeTiming; 5] = [
    NvkmsModeTiming {
        pixel_clock_khz: 148_500,
        hdisplay: 1920,
        hsync_start: 2008,
        hsync_end: 2052,
        htotal: 2200,
        vdisplay: 1080,
        vsync_start: 1084,
        vsync_end: 1089,
        vtotal: 1125,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_000,
        preferred: 1,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 74_250,
        hdisplay: 1280,
        hsync_start: 1390,
        hsync_end: 1430,
        htotal: 1650,
        vdisplay: 720,
        vsync_start: 725,
        vsync_end: 730,
        vtotal: 750,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_000,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 65_000,
        hdisplay: 1024,
        hsync_start: 1048,
        hsync_end: 1184,
        htotal: 1344,
        vdisplay: 768,
        vsync_start: 771,
        vsync_end: 777,
        vtotal: 806,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_004,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 40_000,
        hdisplay: 800,
        hsync_start: 840,
        hsync_end: 968,
        htotal: 1056,
        vdisplay: 600,
        vsync_start: 601,
        vsync_end: 605,
        vtotal: 628,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 60_317,
        preferred: 0,
        pad: [0; 3],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 25_175,
        hdisplay: 640,
        hsync_start: 656,
        hsync_end: 752,
        htotal: 800,
        vdisplay: 480,
        vsync_start: 490,
        vsync_end: 492,
        vtotal: 525,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        refresh_mhz: 59_940,
        preferred: 0,
        pad: [0; 3],
    },
];

/// Validates a 128-byte EDID base block header and checksum.
pub fn edid_base_block_valid(edid: &[u8]) -> bool {
    if edid.len() < 128 {
        return false;
    }
    const HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
    let mut i = 0;
    while i < 8 {
        if edid[i] != HEADER[i] {
            return false;
        }
        i += 1;
    }
    let mut sum: u8 = 0;
    i = 0;
    while i < 128 {
        sum = sum.wrapping_add(edid[i]);
        i += 1;
    }
    sum == 0
}

/// Rounds the refresh rate to the nearest milli-Hz from the pixel clock (kHz) and raster totals.
pub const fn compute_refresh_mhz(pclk_khz: u32, htotal: u32, vtotal: u32) -> u32 {
    if pclk_khz == 0 || htotal == 0 || vtotal == 0 {
        return 0;
    }
    let denom = (htotal as u64) * (vtotal as u64);
    let num = (pclk_khz as u64) * 1_000_000u64;
    ((num + denom / 2) / denom) as u32
}

/// Validates mode timings against hardware resolution and pixel-clock limits.
pub const fn validate_mode_timing(
    m: &NvkmsModeTiming,
    max_w: u32,
    max_h: u32,
    max_pclk_khz: u32,
) -> Result<(), i32> {
    if m.pixel_clock_khz == 0 || m.pixel_clock_khz > max_pclk_khz {
        return Err(EINVAL);
    }
    if m.hdisplay == 0 || m.hdisplay > max_w || m.vdisplay == 0 || m.vdisplay > max_h {
        return Err(EINVAL);
    }
    if m.hsync_start <= m.hdisplay || m.hsync_end <= m.hsync_start || m.htotal <= m.hsync_end {
        return Err(EINVAL);
    }
    if m.htotal > 0x7fff || m.vtotal > 0x7fff {
        return Err(EINVAL);
    }
    if m.vsync_start <= m.vdisplay || m.vsync_end <= m.vsync_start || m.vtotal <= m.vsync_end {
        return Err(EINVAL);
    }
    Ok(())
}

/// Decodes an 18-byte EDID Detailed Timing Descriptor (DTD) into `NvkmsModeTiming`.
pub fn parse_dtd(
    dtd: &[u8],
    fallback_w_mm: u32,
    fallback_h_mm: u32,
    preferred: bool,
) -> Option<NvkmsModeTiming> {
    if dtd.len() < 18 {
        return None;
    }
    let pclk_10khz = u16::from_le_bytes([dtd[0], dtd[1]]) as u32;
    if pclk_10khz == 0 {
        return None;
    }
    let pixel_clock_khz = pclk_10khz * 10;
    let hactive = (dtd[2] as u32) | (((dtd[4] as u32) & 0xf0) << 4);
    let hblank = (dtd[3] as u32) | (((dtd[4] as u32) & 0x0f) << 8);
    let vactive = (dtd[5] as u32) | (((dtd[7] as u32) & 0xf0) << 4);
    let vblank = (dtd[6] as u32) | (((dtd[7] as u32) & 0x0f) << 8);
    let hsync_off = (dtd[8] as u32) | (((dtd[11] as u32) & 0xc0) << 2);
    let hsync_width = (dtd[9] as u32) | (((dtd[11] as u32) & 0x30) << 4);
    let vsync_off = (((dtd[10] as u32) & 0xf0) >> 4) | (((dtd[11] as u32) & 0x0c) << 2);
    let vsync_width = ((dtd[10] as u32) & 0x0f) | (((dtd[11] as u32) & 0x03) << 4);
    let w_mm = (dtd[12] as u32) | (((dtd[14] as u32) & 0xf0) << 4);
    let h_mm = (dtd[13] as u32) | (((dtd[14] as u32) & 0x0f) << 8);

    let mut flags = 0u32;
    if (dtd[17] & 0x80) != 0 {
        flags |= MODE_FLAG_INTERLACE;
    }
    if (dtd[17] & 0x18) == 0x18 {
        flags |= if (dtd[17] & 0x02) != 0 {
            MODE_FLAG_PHSYNC
        } else {
            MODE_FLAG_NHSYNC
        };
        flags |= if (dtd[17] & 0x04) != 0 {
            MODE_FLAG_PVSYNC
        } else {
            MODE_FLAG_NVSYNC
        };
    } else {
        flags |= MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    }

    let interlaced = (flags & MODE_FLAG_INTERLACE) != 0;
    let hsync_start = hactive.saturating_add(hsync_off);
    let hsync_end = hsync_start.saturating_add(hsync_width);
    let htotal = hactive.saturating_add(hblank);
    // EDID DTDs encode vertical active/blank/sync in field lines for interlaced modes;
    // normalize interlaced vertical dimensions to full frame lines (matching drm_edid / NVKMS).
    let v_scale = if interlaced { 2u32 } else { 1u32 };
    let vdisplay_frame = vactive.saturating_mul(v_scale);
    let vsync_start = vdisplay_frame.saturating_add(vsync_off.saturating_mul(v_scale));
    let vsync_end = vsync_start.saturating_add(vsync_width.saturating_mul(v_scale));
    let vtotal = vdisplay_frame
        .saturating_add(vblank.saturating_mul(v_scale))
        .saturating_add(if interlaced { 1 } else { 0 });

    let timing = NvkmsModeTiming {
        pixel_clock_khz,
        hdisplay: hactive,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay: vdisplay_frame,
        vsync_start,
        vsync_end,
        vtotal,
        flags,
        width_mm: if w_mm != 0 { w_mm } else { fallback_w_mm },
        height_mm: if h_mm != 0 { h_mm } else { fallback_h_mm },
        refresh_mhz: compute_refresh_mhz(
            pixel_clock_khz,
            htotal,
            if interlaced { vtotal / 2 } else { vtotal },
        ),
        preferred: if preferred { 1 } else { 0 },
        pad: [0; 3],
    };
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// Synthesizes CVT-reduced-blanking-style VESA timings for EDID Standard Timing entries.
fn synthesize_standard_timing(
    hdisplay: u32,
    vdisplay: u32,
    refresh_hz: u32,
    w_mm: u32,
    h_mm: u32,
) -> Option<NvkmsModeTiming> {
    if hdisplay < 320 || vdisplay < 200 || !(24..=240).contains(&refresh_hz) {
        return None;
    }
    let hsync_start = hdisplay + 48;
    let hsync_end = hsync_start + 32;
    let htotal = hdisplay + 160;
    let vsync_start = vdisplay + 3;
    let vsync_end = vsync_start + 6;
    let vtotal = vdisplay + 32;
    let pclk_khz = (((htotal as u64) * (vtotal as u64) * (refresh_hz as u64)) / 1000) as u32;
    let timing = NvkmsModeTiming {
        pixel_clock_khz: pclk_khz,
        hdisplay,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay,
        vsync_start,
        vsync_end,
        vtotal,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz: compute_refresh_mhz(pclk_khz, htotal, vtotal),
        preferred: 0,
        pad: [0; 3],
    };
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// Exact CTA-861 Short Video Descriptor (VIC) timing lookup for common desktop/TV modes.
fn cta_vic_timing(vic: u8, w_mm: u32, h_mm: u32) -> Option<NvkmsModeTiming> {
    // (pclk_khz, hdisp, hss, hse, htot, vdisp, vss, vse, vtot, flags)
    let (pclk, hd, hss, hse, ht, vd, vss, vse, vt, flags) = match vic {
        1 => (
            25_175,
            640,
            656,
            752,
            800,
            480,
            490,
            492,
            525,
            MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        ),
        2 | 3 => (
            27_000,
            720,
            736,
            798,
            858,
            480,
            489,
            495,
            525,
            MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        ),
        4 => (
            74_250,
            1280,
            1390,
            1430,
            1650,
            720,
            725,
            730,
            750,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        16 => (
            148_500,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        19 => (
            74_250,
            1280,
            1720,
            1760,
            1980,
            720,
            725,
            730,
            750,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        31 => (
            148_500,
            1920,
            2448,
            2492,
            2640,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        32 => (
            74_250,
            1920,
            2558,
            2602,
            2750,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        34 => (
            74_250,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        63 => (
            297_000,
            1920,
            2008,
            2052,
            2200,
            1080,
            1084,
            1089,
            1125,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        93 => (
            297_000,
            3840,
            5116,
            5204,
            5500,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        95 => (
            297_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        96 => (
            594_000,
            3840,
            4896,
            4984,
            5280,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        97 => (
            594_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        117 => (
            1_188_000,
            3840,
            4896,
            4984,
            5280,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        118 => (
            1_188_000,
            3840,
            4016,
            4104,
            4400,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        ),
        _ => return None,
    };
    // A short descriptor selects the fractional field rate for the 24, 30,
    // 48, 60 and 120 Hz formats. VICs 1 through 3 already have a nominal
    // clock for 59.94 Hz. Keep integer-only formats such as 50 Hz unchanged.
    let nominal_mhz = compute_refresh_mhz(pclk, ht, vt);
    let refresh_mhz = match nominal_mhz {
        24_000 => 23_976,
        30_000 => 29_970,
        48_000 => 47_950,
        60_000 => 59_940,
        120_000 => 119_880,
        _ => nominal_mhz,
    };
    // NVKMS rounds a progressive SVD's raster clock to the nearest 10 kHz.
    // The reply carries the table rate even when the rounded clock differs.
    let frame_pixels = u64::from(ht) * u64::from(vt);
    let clock_10khz = (frame_pixels * u64::from(refresh_mhz) + 5_000_000) / 10_000_000;
    Some(NvkmsModeTiming {
        pixel_clock_khz: (clock_10khz * 10) as u32,
        hdisplay: hd,
        hsync_start: hss,
        hsync_end: hse,
        htotal: ht,
        vdisplay: vd,
        vsync_start: vss,
        vsync_end: vse,
        vtotal: vt,
        flags,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz,
        preferred: 0,
        pad: [0; 3],
    })
}

/// Computes a 64-bit FNV-1a fingerprint across all selectable timing fields so distinct
/// modes (e.g. 1920x1080@60Hz vs 1920x1080@62Hz) are never merged while exact duplicates are.
fn mode_timing_hash(m: &NvkmsModeTiming) -> u64 {
    let fields = [
        m.pixel_clock_khz,
        m.hdisplay,
        m.hsync_start,
        m.hsync_end,
        m.htotal,
        m.vdisplay,
        m.vsync_start,
        m.vsync_end,
        m.vtotal,
        m.flags,
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < fields.len() {
        let bytes = fields[i].to_le_bytes();
        let mut b = 0;
        while b < 4 {
            h ^= bytes[b] as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            b += 1;
        }
        i += 1;
    }
    h
}

/// Compact exact-timing dedup state split into two 64-byte halves so LLVM emits inline
/// stores (zero `memset` calls) and keeps kernel stack usage minimal.
struct ModeSelector {
    target_index: u32,
    count: u32,
    seen_lo: [u32; 48],
    seen_hi: [u32; 48],
    seen_len: usize,
}

impl ModeSelector {
    #[inline(always)]
    fn new(target_index: u32) -> Self {
        Self {
            target_index,
            count: 0,
            // Initialize via `black_box(0)` so LLVM does not lower large stack array
            // zeroing into a `memset` libcall (disallowed in kernel-open/nvidia/nv-rust.o_binary).
            seen_lo: [core::hint::black_box(0u32); 48],
            seen_hi: [core::hint::black_box(0u32); 48],
            seen_len: 0,
        }
    }

    fn offer(&mut self, mode: NvkmsModeTiming, out: &mut NvkmsModeTiming) -> bool {
        let key = mode_timing_hash(&mode);
        let lo = key as u32;
        let hi = (key >> 32) as u32;
        let mut i = 0;
        while i < self.seen_len {
            if self.seen_lo[i] == lo && self.seen_hi[i] == hi {
                return false;
            }
            i += 1;
        }
        if self.seen_len < self.seen_lo.len() {
            self.seen_lo[self.seen_len] = lo;
            self.seen_hi[self.seen_len] = hi;
            self.seen_len += 1;
        }
        let selected = self.count == self.target_index;
        self.count += 1;
        if selected {
            *out = mode;
        }
        selected
    }
}

/// Enumerates EDID modes (base DTDs, CEA-861 extension DTDs, Standard Timings,
/// Established Timings, and VESA fallback) and writes mode `mode_index` into `out`.
///
/// Returns:
/// - `0` when `mode_index` is valid and written into `out`
/// - `1` when `mode_index >= total_modes` (`end = true` in `NVKMS_IOCTL_VALIDATE_MODE_INDEX`)
pub fn validate_mode_index_from_edid(
    edid: &[u8],
    mode_index: u32,
    out: &mut NvkmsModeTiming,
) -> i32 {
    // The fallback list is fixed and its five timings are distinct.
    fn fallback(index: u32, out: &mut NvkmsModeTiming) -> i32 {
        if let Some(mode) = FALLBACK_MODES.get(index as usize) {
            *out = *mode;
            0
        } else {
            1
        }
    }
    if !edid_base_block_valid(edid) {
        return fallback(mode_index, out);
    }
    let ext_blocks = (edid[126] as usize).min((edid.len() / 128).saturating_sub(1));
    // Four base DTDs, eight standard timings and three established timings
    // offer at most fifteen modes, even if the dedup table fills. The five
    // fallback modes also fit that bound. On a zero/one-extension EDID we
    // can reject impossible large indices without enumerating or hashing
    // modes. Count bytes conservatively, including data-block headers and
    // invalid SVDs; malformed checksums can only reduce the actual count.
    if mode_index >= 15 && ext_blocks <= 1 {
        let mut upper = 15u32;
        if ext_blocks == 1 && edid[128] == 0x02 {
            let start = u32::from(edid[130]).min(127);
            if start >= 4 {
                upper += (start - 4) + (127 - start) / 18;
            }
        }
        if mode_index >= upper {
            return 1;
        }
    }
    let mut sel = ModeSelector::new(mode_index);
    {
        let w_mm = (edid[21] as u32) * 10;
        let h_mm = (edid[22] as u32) * 10;

        // 1. Base-block Detailed Timing Descriptors (4 slots at bytes 54..126).
        let mut slot = 0usize;
        while slot < 4 {
            let off = 54 + slot * 18;
            if let Some(m) = parse_dtd(&edid[off..off + 18], w_mm, h_mm, slot == 0) {
                if sel.offer(m, out) {
                    return 0;
                }
            }
            slot += 1;
        }

        // 2. CEA-861 extension block DTDs (tag 0x02 at 128-byte boundaries).
        let mut ext = 0usize;
        while ext < ext_blocks {
            let base = 128 * (ext + 1);
            let blk = &edid[base..base + 128];
            let mut sum: u8 = 0;
            let mut b = 0;
            while b < 128 {
                sum = sum.wrapping_add(blk[b]);
                b += 1;
            }
            if sum == 0 && blk[0] == 0x02 {
                let dtd_start = (blk[2] as usize).min(127);
                // 2a. CTA-861 Data Block Collection (bytes 4..dtd_start): decode Video Data
                // Blocks (tag 2) Short Video Descriptors (VICs) for VIC-only modes (e.g. 4K60).
                let mut pos = 4usize;
                while pos < dtd_start {
                    let hdr = blk[pos];
                    let tag = (hdr >> 5) & 0x7;
                    let len = (hdr & 0x1f) as usize;
                    pos += 1;
                    let end = pos.saturating_add(len).min(dtd_start);
                    if tag == 2 {
                        let mut j = pos;
                        while j < end {
                            let svd = blk[j];
                            // CTA-861-G: 1..=64 mask bit 7 (native flag); 129..=192 also mask bit 7.
                            let vic = if (svd & 0x7f) <= 64 { svd & 0x7f } else { svd };
                            if let Some(m) = cta_vic_timing(vic, w_mm, h_mm) {
                                if sel.offer(m, out) {
                                    return 0;
                                }
                            }
                            j += 1;
                        }
                    }
                    pos = end;
                }
                // 2b. CTA-861 extension DTDs (bytes dtd_start..127).
                let mut dtd_off = dtd_start;
                while dtd_off >= 4 && dtd_off + 18 <= 127 {
                    if let Some(m) = parse_dtd(&blk[dtd_off..dtd_off + 18], w_mm, h_mm, false) {
                        if sel.offer(m, out) {
                            return 0;
                        }
                    }
                    dtd_off += 18;
                }
            }
            ext += 1;
        }

        // 3. Standard Timings (8 entries at bytes 38..54).
        let mut st = 0usize;
        while st < 8 {
            let b0 = edid[38 + st * 2];
            let b1 = edid[39 + st * 2];
            if !(b0 == 0x01 && b1 == 0x01) && b0 != 0x00 {
                let h = ((b0 as u32) + 31) * 8;
                let v = match (b1 >> 6) & 0x3 {
                    // VESA E-EDID Table 3.19: code 00 meant 1:1 before EDID 1.3.
                    0 if edid[18] == 1 && edid[19] < 3 => h,
                    0 => (h * 10) / 16,
                    1 => (h * 3) / 4,
                    2 => (h * 4) / 5,
                    _ => (h * 9) / 16,
                };
                let refresh = ((b1 & 0x3f) as u32) + 60;
                if let Some(m) = synthesize_standard_timing(h, v, refresh, w_mm, h_mm) {
                    if sel.offer(m, out) {
                        return 0;
                    }
                }
            }
            st += 1;
        }

        // 4. Established Timings (bytes 35..37).
        if (edid[36] & 0x08) != 0 {
            if sel.offer(FALLBACK_MODES[2], out) {
                return 0;
            } // 1024x768@60
        }
        if (edid[35] & 0x01) != 0 {
            if sel.offer(FALLBACK_MODES[3], out) {
                return 0;
            } // 800x600@60
        }
        if (edid[35] & 0x20) != 0 {
            if sel.offer(FALLBACK_MODES[4], out) {
                return 0;
            } // 640x480@60
        }
    }

    if sel.count == 0 {
        return fallback(mode_index, out);
    }
    1
}

/// Extracts monitor name string (EDID descriptor tag `0xfc`) into `out_name`.
pub fn extract_edid_monitor_name(edid: &[u8], out_name: &mut [u8]) -> usize {
    if !edid_base_block_valid(edid) || out_name.is_empty() {
        return 0;
    }
    let mut slot = 0usize;
    while slot < 4 {
        let off = 54 + slot * 18;
        if edid[off] == 0 && edid[off + 1] == 0 && edid[off + 2] == 0 && edid[off + 3] == 0xfc {
            let src = &edid[off + 5..off + 18];
            let mut len = 0usize;
            while len < src.len() && len + 1 < out_name.len() {
                let ch = src[len];
                if ch == b'\n' || ch == b'\r' || ch == 0 {
                    break;
                }
                out_name[len] = ch;
                len += 1;
            }
            while len > 0 && out_name[len - 1] == b' ' {
                len -= 1;
            }
            out_name[len] = 0;
            return len;
        }
        slot += 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exercise the bytes returned by the standalone modeset module.
    fn virtual_edid() -> [u8; 128] {
        let mut bytes = include_str!("../../../../kernel-open/nvidia-modeset/virtual_edid.inc")
            .trim_end()
            .trim_end_matches(',')
            .split(',')
            .map(|byte| u8::from_str_radix(byte.trim().strip_prefix("0x").unwrap(), 16).unwrap());
        let edid = core::array::from_fn(|_| bytes.next().expect("short virtual EDID"));
        assert!(bytes.next().is_none(), "long virtual EDID");
        edid
    }

    #[test]
    fn cta_short_video_descriptors_select_the_stock_clock_and_refresh() {
        let mut edid = [0u8; 256];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18..20].copy_from_slice(&[1, 4]);
        edid[38..54].fill(0x01);
        edid[126] = 1;
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        edid[128..133].copy_from_slice(&[2, 3, 6, 0, 0x41]);

        for (vic, clock_khz, refresh_mhz) in [
            (63, 296_700, 119_880),
            (63 | 0x80, 296_700, 119_880),
            (1, 25_170, 59_940),
            (2, 27_000, 59_940),
            (3, 27_000, 59_940),
            (4, 74_180, 59_940),
            (16, 148_350, 59_940),
            (19, 74_250, 50_000),
            (31, 148_500, 50_000),
            (32, 74_180, 23_976),
            (34, 74_180, 29_970),
            (93, 296_700, 23_976),
            (95, 296_700, 29_970),
            (96, 594_000, 50_000),
            (97, 593_410, 59_940),
            (117, 1_188_000, 100_000),
            (118, 1_186_810, 119_880),
        ] {
            edid[133] = vic;
            edid[255] = edid[128..255]
                .iter()
                .fold(0u8, |sum, &b| sum.wrapping_sub(b));
            let mut mode = NvkmsModeTiming::default();
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(
                (mode.pixel_clock_khz, mode.refresh_mhz),
                (clock_khz, refresh_mhz),
                "SVD {vic}"
            );
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
    }

    #[test]
    fn fixed_mode_virtual_edid_advertises_range_limits_only() {
        let edid = virtual_edid();
        assert_eq!(edid[24] & 1, 0, "continuous frequencies advertised");
        let (descriptors, _) = edid[54..126].as_chunks::<18>();
        let range = descriptors
            .iter()
            .find(|d| d[..4] == [0, 0, 0, 0xfd])
            .expect("display range limits descriptor");
        assert_eq!(range[10], 0x01, "fixed-mode display timing support");
    }

    #[test]
    fn virtual_edid_parses_1080p_preferred_and_standard_modes() {
        let edid = virtual_edid();
        assert!(edid_base_block_valid(&edid));
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(mode.pixel_clock_khz, 148_500);
        assert_eq!(mode.htotal, 2200);
        assert_eq!(mode.vtotal, 1125);
        assert_eq!(mode.preferred, 1);

        let mut count = 0u32;
        while validate_mode_index_from_edid(&edid, count, &mut mode) == 0 {
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            count += 1;
            assert!(count < 32);
        }
        assert!(count >= 5);

        let mut name = [0u8; 32];
        let nlen = extract_edid_monitor_name(&edid, &mut name);
        assert_eq!(&name[..nlen], b"NVDRIVER DP");
    }

    #[test]
    fn impossible_indices_leave_output_untouched() {
        let base_edid = virtual_edid();
        let sentinel = NvkmsModeTiming {
            pixel_clock_khz: 17,
            ..Default::default()
        };
        for index in [15, 63, u32::MAX] {
            let mut out = sentinel;
            assert_eq!(
                validate_mode_index_from_edid(&base_edid, index, &mut out),
                1
            );
            assert_eq!(out.pixel_clock_khz, 17);
        }
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&base_edid);
        edid[126] = 1;
        edid[127] = edid[127].wrapping_sub(1);
        edid[128] = 2;
        // Each possible DTD start byte, including malformed/truncated data.
        for start in 0..=255u8 {
            edid[130] = start;
            edid[255] = 0;
            edid[255] =
                0u8.wrapping_sub(edid[128..255].iter().fold(0u8, |a, &b| a.wrapping_add(b)));
            let mut out = sentinel;
            assert_eq!(validate_mode_index_from_edid(&edid, u32::MAX, &mut out), 1);
            assert_eq!(out.pixel_clock_khz, 17);
        }
    }

    #[test]
    fn fallback_modes_activate_when_edid_empty_or_corrupt() {
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&[], 0, &mut mode), 0);
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(validate_mode_index_from_edid(&[], 5, &mut mode), 1);

        let mut bad = virtual_edid();
        bad[127] ^= 0xff;
        assert!(!edid_base_block_valid(&bad));
        assert_eq!(validate_mode_index_from_edid(&bad, 0, &mut mode), 0);
    }

    #[test]
    fn detailed_timing_reports_the_nearest_millihertz() {
        let mut edid = virtual_edid();
        let mut mode = NvkmsModeTiming::default();
        // Use the fixture's 2200 by 1125 raster with clocks on either side
        // of a half-millihertz boundary and one exact integer refresh.
        for (clock_10khz, expected) in [(14_838u16, 59_952), (14_837, 59_947), (14_850, 60_000)] {
            edid[54..56].copy_from_slice(&clock_10khz.to_le_bytes());
            edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(mode.refresh_mhz, expected);
        }
    }

    #[test]
    fn validate_mode_timing_rejects_invalid_rasters() {
        let good = FALLBACK_MODES[0];
        assert_eq!(
            validate_mode_timing(
                &good,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Ok(())
        );
        let mut bad = good;
        bad.pixel_clock_khz = 0;
        assert_eq!(
            validate_mode_timing(
                &bad,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_h = good;
        bad_h.hsync_start = bad_h.hdisplay;
        assert_eq!(
            validate_mode_timing(
                &bad_h,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_tot = good;
        bad_tot.htotal = 0x8000;
        assert_eq!(
            validate_mode_timing(
                &bad_tot,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
    }

    #[test]
    fn distinct_refresh_rates_interlaced_dtd_and_cta_vic_modes_enumerate() {
        // 1. 1920x1080@60Hz and 1920x1080@62Hz must stay distinct while exact duplicates collapse.
        let mut sel = ModeSelector::new(1);
        let m60 = FALLBACK_MODES[0];
        let mut m62 = m60;
        m62.pixel_clock_khz = 153_450;
        m62.refresh_mhz = compute_refresh_mhz(m62.pixel_clock_khz, m62.htotal, m62.vtotal);
        let mut selected = NvkmsModeTiming::default();
        assert!(!sel.offer(m60, &mut selected));
        assert!(!sel.offer(m60, &mut selected)); // exact duplicate -> suppressed
        assert!(sel.offer(m62, &mut selected)); // distinct 62Hz -> preserved at index 1
        assert_eq!(sel.count, 2);
        assert_eq!(selected.pixel_clock_khz, 153_450);

        // 2. Interlaced 1080i DTD (540 field lines) normalizes to 1080 frame lines.
        let dtd_1080i: [u8; 18] = [
            0x01, 0x1d, // 74.25 MHz
            0x80, 0x18, 0x71, // hactive=1920, hblank=280
            0x1c, 0x16, 0x20, // vactive=540 (field), vblank=22 (field)
            0x58, 0x2c, // hsync_off=88, hsync_w=44
            0x25, 0x00, // vsync_off=2, vsync_w=5
            0x0f, 0x28, 0x21, 0x00, 0x00, 0x9e, // interlaced | digital separate +H +V
        ];
        let m1080i = parse_dtd(&dtd_1080i, 530, 300, false).expect("1080i DTD");
        assert_eq!(m1080i.hdisplay, 1920);
        assert_eq!(m1080i.vdisplay, 1080);
        assert_eq!(m1080i.vtotal, 1125);
        assert_ne!(m1080i.flags & MODE_FLAG_INTERLACE, 0);

        // 3. CTA-861 Video Data Block VIC-only 4K60 (VIC 97) enumerates even when base block has 1080p60.
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&virtual_edid());
        edid[126] = 1; // 1 extension block
        let mut sum: u8 = 0;
        for b in &edid[..127] {
            sum = sum.wrapping_add(*b);
        }
        edid[127] = 0u8.wrapping_sub(sum);
        // CTA extension block with Video Data Block containing VIC 97 (3840x2160@60Hz).
        edid[128] = 0x02; // CTA tag
        edid[129] = 0x03; // rev 3
        edid[130] = 6; // DTDs start at byte 6
        edid[131] = 0x00;
        edid[132] = (2 << 5) | 1; // Video Data Block, length 1
        edid[133] = 97; // VIC 97 = 3840x2160@60
        let mut esum: u8 = 0;
        for b in &edid[128..255] {
            esum = esum.wrapping_add(*b);
        }
        edid[255] = 0u8.wrapping_sub(esum);

        let mut found_4k = false;
        let mut idx = 0u32;
        let mut mode = NvkmsModeTiming::default();
        while validate_mode_index_from_edid(&edid, idx, &mut mode) == 0 && idx < 32 {
            if mode.hdisplay == 3840 && mode.vdisplay == 2160 && mode.pixel_clock_khz == 593_410 {
                found_4k = true;
            }
            idx += 1;
        }
        assert!(found_4k, "CTA VIC-only 4K60 must be enumerated");
    }

    #[test]
    fn standard_timing_aspect_zero_depends_on_edid_revision() {
        let mut edid = [0u8; 128];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18] = 1;
        edid[38..54].fill(0x01);
        edid[38] = 0x81; // 1280 horizontal pixels
        let mut mode = NvkmsModeTiming::default();
        for (revision, aspect, height) in [
            (2, 0x00, 1280),
            (3, 0x00, 800),
            (4, 0x00, 800),
            (2, 0x40, 960),
        ] {
            edid[19] = revision;
            edid[39] = aspect; // 60 Hz
            edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.vdisplay), (1280, height));
        }
    }
}
