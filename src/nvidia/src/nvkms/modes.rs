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
    pub source: u8,
    pub pad: [u8; 2],
}

// NvKmsValidateModeIndexReply::NvKmsModeSource in the public 580 NVKMS ABI.
const MODE_SOURCE_EDID: u8 = 1;
const MODE_SOURCE_VESA: u8 = 2;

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
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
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
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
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
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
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
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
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
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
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
        // The odd full-frame total includes both half-lines. Count both fields
        // in the numerator so integer division cannot discard a half-line.
        refresh_mhz: compute_refresh_mhz(pixel_clock_khz * v_scale, htotal, vtotal),
        preferred: if preferred { 1 } else { 0 },
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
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

/// Resolves assigned DMT rasters and synthesizes timings for the remaining standard codes.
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
    // VESA DMT 1.0 rev. 13. Only modes assigned a two-byte Standard Timing ID
    // use these fixed timings. Each row gives the pixel clock (kHz), horizontal
    // sync start/end/total, vertical sync start/end/total and sync polarities.
    const PP: u32 = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    const NN: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
    const NP: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC;
    let (pclk_khz, hsync_start, hsync_end, htotal, vsync_start, vsync_end, vtotal, flags) =
        match (hdisplay, vdisplay, refresh_hz) {
            (640, 400, 85) => (31_500, 672, 736, 832, 401, 404, 445, NP),
            // NVKMS's DMT lookup differs from its established VGA timing.
            (640, 480, 60) => (25_180, 648, 744, 800, 482, 484, 525, NN),
            (640, 480, 72) => (31_500, 664, 704, 832, 489, 492, 520, NN),
            (640, 480, 75) => (31_500, 656, 720, 840, 481, 484, 500, NN),
            (640, 480, 85) => (36_000, 696, 752, 832, 481, 484, 509, NN),
            (800, 600, 60) => (40_000, 840, 968, 1056, 601, 605, 628, PP),
            (800, 600, 72) => (50_000, 856, 976, 1040, 637, 643, 666, PP),
            (800, 600, 75) => (49_500, 816, 896, 1056, 601, 604, 625, PP),
            (800, 600, 85) => (56_250, 832, 896, 1048, 601, 604, 631, PP),
            (1024, 768, 60) => (65_000, 1048, 1184, 1344, 771, 777, 806, NN),
            (1024, 768, 70) => (75_000, 1048, 1184, 1328, 771, 777, 806, NN),
            (1024, 768, 75) => (78_750, 1040, 1136, 1312, 769, 772, 800, PP),
            (1024, 768, 85) => (94_500, 1072, 1168, 1376, 769, 772, 808, PP),
            (1152, 864, 75) => (108_000, 1216, 1344, 1600, 865, 868, 900, PP),
            (1280, 720, 60) => (74_250, 1390, 1430, 1650, 725, 730, 750, PP),
            (1280, 800, 60) => (83_500, 1352, 1480, 1680, 803, 809, 831, NP),
            (1280, 800, 75) => (106_500, 1360, 1488, 1696, 803, 809, 838, NP),
            (1280, 800, 85) => (122_500, 1360, 1496, 1712, 803, 809, 843, NP),
            (1280, 960, 60) => (108_000, 1376, 1488, 1800, 961, 964, 1000, PP),
            (1280, 960, 85) => (148_500, 1344, 1504, 1728, 961, 964, 1011, PP),
            (1280, 1024, 60) => (108_000, 1328, 1440, 1688, 1025, 1028, 1066, PP),
            (1280, 1024, 75) => (135_000, 1296, 1440, 1688, 1025, 1028, 1066, PP),
            (1280, 1024, 85) => (157_500, 1344, 1504, 1728, 1025, 1028, 1072, PP),
            (1400, 1050, 60) => (121_750, 1488, 1632, 1864, 1053, 1057, 1089, NP),
            (1400, 1050, 75) => (156_000, 1504, 1648, 1896, 1053, 1057, 1099, NP),
            (1400, 1050, 85) => (179_500, 1504, 1656, 1912, 1053, 1057, 1105, NP),
            (1440, 900, 60) => (106_500, 1520, 1672, 1904, 903, 909, 934, NP),
            (1440, 900, 75) => (136_750, 1536, 1688, 1936, 903, 909, 942, NP),
            (1440, 900, 85) => (157_000, 1544, 1696, 1952, 903, 909, 948, NP),
            (1600, 900, 60) => (108_000, 1624, 1704, 1800, 901, 904, 1000, PP),
            (1600, 1200, 60) => (162_000, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 65) => (175_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 70) => (189_000, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 75) => (202_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 85) => (229_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1680, 1050, 60) => (146_250, 1784, 1960, 2240, 1053, 1059, 1089, NP),
            (1680, 1050, 75) => (187_000, 1800, 1976, 2272, 1053, 1059, 1099, NP),
            (1680, 1050, 85) => (214_750, 1808, 1984, 2288, 1053, 1059, 1105, NP),
            (1792, 1344, 60) => (204_750, 1920, 2120, 2448, 1345, 1348, 1394, NP),
            (1792, 1344, 75) => (261_000, 1888, 2104, 2456, 1345, 1348, 1417, NP),
            (1856, 1392, 60) => (218_250, 1952, 2176, 2528, 1393, 1396, 1439, NP),
            (1856, 1392, 75) => (288_000, 1984, 2208, 2560, 1393, 1396, 1500, NP),
            (1920, 1080, 60) => (148_500, 2008, 2052, 2200, 1084, 1089, 1125, PP),
            (1920, 1200, 60) => (193_250, 2056, 2256, 2592, 1203, 1209, 1245, NP),
            (1920, 1200, 75) => (245_250, 2056, 2264, 2608, 1203, 1209, 1255, NP),
            (1920, 1200, 85) => (281_250, 2064, 2272, 2624, 1203, 1209, 1262, NP),
            (1920, 1440, 60) => (234_000, 2048, 2256, 2600, 1441, 1444, 1500, NP),
            (1920, 1440, 75) => (297_000, 2064, 2288, 2640, 1441, 1444, 1500, NP),
            (2048, 1152, 60) => (162_000, 2074, 2154, 2250, 1153, 1156, 1200, PP),
            _ => {
                let ht = hdisplay + 160;
                let vt = vdisplay + 32;
                let clock = (u64::from(ht) * u64::from(vt) * u64::from(refresh_hz) / 1000) as u32;
                (
                    clock,
                    hdisplay + 48,
                    hdisplay + 80,
                    ht,
                    vdisplay + 3,
                    vdisplay + 9,
                    vt,
                    MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC,
                )
            }
        };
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
        flags,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz: compute_refresh_mhz(pclk_khz, htotal, vtotal),
        preferred: 0,
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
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
    // CTA-861-G tables 1 and 2: all 2160p formats share a vertical raster,
    // an 88-pixel horizontal sync pulse, and positive sync polarity.
    let progressive_2160 = |clock, width, sync_start, total| {
        (
            clock,
            width,
            sync_start,
            sync_start + 88,
            total,
            2160,
            2168,
            2178,
            2250,
            MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        )
    };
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
        93 | 103 => progressive_2160(297_000, 3840, 5116, 5500),
        94 | 104 => progressive_2160(297_000, 3840, 4896, 5280),
        95 | 105 => progressive_2160(297_000, 3840, 4016, 4400),
        96 | 106 => progressive_2160(594_000, 3840, 4896, 5280),
        97 | 107 => progressive_2160(594_000, 3840, 4016, 4400),
        98 => progressive_2160(297_000, 4096, 5116, 5500),
        99 => progressive_2160(297_000, 4096, 5064, 5280),
        100 => progressive_2160(297_000, 4096, 4184, 4400),
        101 => progressive_2160(594_000, 4096, 5064, 5280),
        102 => progressive_2160(594_000, 4096, 4184, 4400),
        114 | 116 => progressive_2160(594_000, 3840, 5116, 5500),
        115 => progressive_2160(594_000, 4096, 5116, 5500),
        117 | 119 => progressive_2160(1_188_000, 3840, 4896, 5280),
        118 | 120 => progressive_2160(1_188_000, 3840, 4016, 4400),
        218 => progressive_2160(1_188_000, 4096, 4896, 5280),
        219 => progressive_2160(1_188_000, 4096, 4184, 4400),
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
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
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
            // Established EDID timings may reuse a built-in VESA timing template.
            out.source = MODE_SOURCE_EDID;
        }
        selected
    }
}

/// DisplayID Type I and Type VII share the 20-byte raster layout. Type I
/// clocks count 10 kHz units and Type VII clocks count 1 kHz units.
fn displayid_detailed_timing(
    d: &[u8; 20],
    clock_unit: u32,
    revision: u8,
    w_mm: u32,
    h_mm: u32,
) -> Option<NvkmsModeTiming> {
    // This path exposes ordinary progressive, non-stereo timings.
    if d[3] & 0x70 != 0 {
        return None;
    }
    let word = |lo, hi| u32::from(u16::from_le_bytes([lo, hi])) + 1;
    let clock = (u32::from_le_bytes([d[0], d[1], d[2], 0]) + 1) * clock_unit;
    let hdisplay = word(d[4], d[5]);
    let htotal = hdisplay + word(d[6], d[7]);
    let hsync_start = hdisplay + word(d[8], d[9] & 0x7f);
    let vdisplay = word(d[12], d[13]);
    let vtotal = vdisplay + word(d[14], d[15]);
    let vsync_start = vdisplay + word(d[16], d[17] & 0x7f);
    let hpol = if d[9] & 0x80 != 0 {
        MODE_FLAG_PHSYNC
    } else {
        MODE_FLAG_NHSYNC
    };
    let vpol = if d[17] & 0x80 != 0 {
        MODE_FLAG_PVSYNC
    } else {
        MODE_FLAG_NVSYNC
    };
    let timing = NvkmsModeTiming {
        pixel_clock_khz: clock,
        hdisplay,
        hsync_start,
        hsync_end: hsync_start + word(d[10], d[11]),
        htotal,
        vdisplay,
        vsync_start,
        vsync_end: vsync_start + word(d[18], d[19]),
        vtotal,
        flags: hpol | vpol,
        width_mm: w_mm,
        height_mm: h_mm,
        refresh_mhz: compute_refresh_mhz(clock, htotal, vtotal),
        // Type VII revision 2 reuses bit 7 for YCbCr 4:2:0 support.
        preferred: u8::from(revision < 2 && d[3] & 0x80 != 0),
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
    };
    validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .ok()?;
    Some(timing)
}

fn offer_displayid_modes(
    blk: &[u8],
    w_mm: u32,
    h_mm: u32,
    sel: &mut ModeSelector,
    out: &mut NvkmsModeTiming,
) -> bool {
    let end = 5 + usize::from(blk[2]);
    if end >= 127 || blk[1..=end].iter().fold(0u8, |a, b| a.wrapping_add(*b)) != 0 {
        return false;
    }
    let mut payload = &blk[5..end];
    while let [tag, revision, len, rest @ ..] = payload {
        let Some((data, next)) = rest.split_at_checked(usize::from(*len)) else {
            break;
        };
        payload = next;
        let clock_unit = match (blk[1] >> 4, tag) {
            (1, 0x03) => 10,
            // Handle the original 20-byte Type VII descriptor format.
            (2, 0x22) if revision & 0x70 == 0 => 1,
            _ => continue,
        };
        let (timings, remainder) = data.as_chunks::<20>();
        if !remainder.is_empty() {
            continue;
        }
        for d in timings {
            if let Some(m) = displayid_detailed_timing(d, clock_unit, revision & 7, w_mm, h_mm)
                && sel.offer(m, out)
            {
                return true;
            }
        }
    }
    false
}

/// Enumerates EDID modes (base DTDs, CTA and DisplayID extension timings, Standard Timings,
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
        } else if ext_blocks == 1 && edid[128] == 0x70 {
            upper += u32::from(edid[130]) / 20;
        }
        if mode_index >= upper {
            return 1;
        }
    }
    let mut sel = ModeSelector::new(mode_index);
    {
        // E-EDID 1.4 Table 3.12: a single nonzero byte encodes an aspect ratio.
        let (w_mm, h_mm) = match (edid[21], edid[22]) {
            (0, _) | (_, 0) => (0, 0),
            (w, h) => (u32::from(w) * 10, u32::from(h) * 10),
        };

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

        // 2. CTA or DisplayID timings in extension order.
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
            if sum == 0 && blk[0] == 0x70 && offer_displayid_modes(blk, w_mm, h_mm, &mut sel, out) {
                return 0;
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
    fn edid_size_requires_both_axes_unless_the_dtd_supplies_its_own() {
        for (size, expected) in [
            ([79, 0], (0, 0)),
            ([0, 79], (0, 0)),
            ([0, 0], (0, 0)),
            ([53, 30], (530, 300)),
        ] {
            let mut edid = virtual_edid();
            edid[21..23].copy_from_slice(&size);
            for (image_size, dtd_expected) in [([0, 0, 0], expected), ([8, 41, 0x21], (520, 297))] {
                edid[66..69].copy_from_slice(&image_size);
                edid[127] =
                    0u8.wrapping_sub(edid[..127].iter().fold(0u8, |a, b| a.wrapping_add(*b)));
                let mut mode = NvkmsModeTiming::default();
                assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
                assert_eq!((mode.width_mm, mode.height_mm), dtd_expected);
                assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
                assert_eq!((mode.width_mm, mode.height_mm), expected);
            }
        }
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
    fn displayid_detailed_rasters_are_available_by_mode_index() {
        // Type I timing from the v4l-utils lg-34gn850b-dp capture.
        let lg = [
            0x66, 0x38, 0x01, 0x86, 0x6f, 0x0d, 0xef, 0x00, 0x2f, 0x80, 0x1f, 0x00, 0x9f, 0x05,
            0x45, 0x00, 0x02, 0x00, 0x09, 0x00,
        ];
        for (version, tag, revision, clock, preferred) in [
            (0x12, 0x03, 1, 799_750u32, 1),
            (0x20, 0x22, 1, 799_751, 1),
            (0x20, 0x22, 2, 799_751, 0),
        ] {
            let mut edid = [0u8; 256];
            edid[..128].copy_from_slice(&virtual_edid());
            edid[35..126].fill(0);
            edid[126] = 1;
            let checksum =
                |b: &[u8]| 0u8.wrapping_sub(b.iter().fold(0u8, |a, v| a.wrapping_add(*v)));
            edid[127] = checksum(&edid[..127]);
            let ext = &mut edid[128..];
            ext[..8].copy_from_slice(&[0x70, version, 23, 0, 0, tag, revision, 20]);
            ext[8..28].copy_from_slice(&lg);
            if tag == 0x22 {
                ext[8..11].copy_from_slice(&(clock - 1).to_le_bytes()[..3]);
            }
            ext[28] = checksum(&ext[1..28]);
            ext[127] = checksum(&ext[..127]);
            let mut mode = NvkmsModeTiming::default();
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!((mode.pixel_clock_khz, mode.preferred), (clock, preferred));
            assert_eq!(
                (mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal),
                (3440, 3488, 3520, 3680)
            );
            assert_eq!(
                (mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal),
                (1440, 1443, 1453, 1510)
            );
            assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC);
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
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
    fn selected_mode_source_distinguishes_edid_from_builtin_timings() {
        let mut mode = NvkmsModeTiming::default();
        let mut edid = virtual_edid();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_EDID, 1));

        edid[35..126].fill(0);
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        for timing in [&[][..], &edid[..]] {
            for index in 0..5 {
                assert_eq!(validate_mode_index_from_edid(timing, index, &mut mode), 0);
                assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_VESA, 0));
            }
        }

        // The same 1024x768 timing comes from EDID when its established bit is set.
        edid[36] = 0x08;
        edid[127] = edid[127].wrapping_sub(0x08);
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.hdisplay, mode.vdisplay), (1024, 768));
        assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_EDID, 0));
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
        assert_eq!(m1080i.refresh_mhz, 60_000);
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
    fn cta_2160p_video_codes_enumerate_valid_rasters() {
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&virtual_edid());
        edid[126] = 1;
        edid[127] = edid[127].wrapping_sub(1);
        edid[128..133].copy_from_slice(&[2, 3, 6, 0, 0x41]);
        for (rate, stock_clock_and_rate, (total, wide_sync, cinema_sync), [wide, cinema, ultra]) in [
            (24, (296_700, 23_976), (5500, 5116, 5116), [93, 98, 103]),
            (25, (297_000, 25_000), (5280, 4896, 5064), [94, 99, 104]),
            (30, (296_700, 29_970), (4400, 4016, 4184), [95, 100, 105]),
            (48, (593_380, 47_950), (5500, 5116, 5116), [114, 115, 116]),
            (50, (594_000, 50_000), (5280, 4896, 5064), [96, 101, 106]),
            (60, (593_410, 59_940), (4400, 4016, 4184), [97, 102, 107]),
            (
                100,
                (1_188_000, 100_000),
                (5280, 4896, 4896),
                [117, 218, 119],
            ),
            (
                120,
                (1_186_810, 119_880),
                (4400, 4016, 4184),
                [118, 219, 120],
            ),
        ] {
            for (vic, width, sync) in [
                (wide, 3840, wide_sync),
                (cinema, 4096, cinema_sync),
                (ultra, 3840, wide_sync),
            ] {
                edid[133] = vic;
                edid[255] = edid[128..255]
                    .iter()
                    .fold(0u8, |sum, &b| sum.wrapping_sub(b));
                let mut mode = NvkmsModeTiming::default();
                assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
                assert_eq!(
                    (mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal),
                    (width, sync, sync + 88, total),
                    "VIC {vic}"
                );
                assert_eq!(
                    (mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal),
                    (2160, 2168, 2178, 2250)
                );
                assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
                let integer_clock_and_rate = (total * 2250 * rate / 1000, rate * 1000);
                assert!(
                    [integer_clock_and_rate, stock_clock_and_rate]
                        .contains(&(mode.pixel_clock_khz, mode.refresh_mhz)),
                    "VIC {vic}"
                );
                assert_eq!(
                    validate_mode_timing(
                        &mode,
                        MAX_DISPLAY_WIDTH,
                        MAX_DISPLAY_HEIGHT,
                        MAX_PIXEL_CLOCK_KHZ
                    ),
                    Ok(())
                );
            }
        }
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

    #[test]
    fn standard_and_established_vga_keep_their_distinct_rasters() {
        let mut edid = [0u8; 128];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18..20].copy_from_slice(&[1, 4]);
        edid[35] = 0x20; // Established 640x480 at 60 Hz
        edid[38..54].fill(0x01);
        edid[38..40].copy_from_slice(&[0x31, 0x40]); // Standard 640x480 at 60 Hz
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));

        let mut mode = NvkmsModeTiming::default();
        for (index, clock, hstart, hend, vstart, vend, refresh) in [
            (0, 25_180, 648, 744, 482, 484, 59_952),
            (1, 25_175, 656, 752, 490, 492, 59_940),
        ] {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.vdisplay), (640, 480));
            assert_eq!((mode.htotal, mode.vtotal), (800, 525));
            assert_eq!(mode.flags, MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC);
            assert_eq!(
                (
                    mode.pixel_clock_khz,
                    mode.hsync_start,
                    mode.hsync_end,
                    mode.vsync_start,
                    mode.vsync_end,
                    mode.refresh_mhz
                ),
                (clock, hstart, hend, vstart, vend, refresh)
            );
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 2, &mut mode), 1);
    }

    #[test]
    fn standard_timing_uses_the_assigned_dmt_raster() {
        let mut edid = virtual_edid();
        edid[35..126].fill(0);
        edid[38..40].copy_from_slice(&[0x81, 0x8f]); // DMT 0x24
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.pixel_clock_khz, 135_000);
        assert_eq!(
            [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
            [1280, 1296, 1440, 1688]
        );
        assert_eq!(
            [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
            [1024, 1025, 1028, 1066]
        );
        assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);

        // The DMT 0x10 standard code and established bit describe one identical mode.
        edid[38..40].copy_from_slice(&[0x61, 0x40]);
        edid[36] = 0x08;
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.pixel_clock_khz, 65_000);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
    }
}
