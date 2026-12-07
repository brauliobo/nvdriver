//! First GM107 graphics PLL operating point for the EVGA GTX 750 Ti
//! (10de:1380, 3842:3751). The 2,039,000 kHz VBIOS point drives the
//! graphics clock through a divide-by-two path. Its HUBK07 and HUBK06
//! targets use the ROM's 92% and 90% ratios.
//!
//! The caller must own exclusive clock, voltage and register access from
//! boost through restore, including against firmware and other clock owners.
//! The initial routes are checked against the captured board state. The
//! caller supplies the PCI identity from the same device as the backend and
//! retains its ownership until the saved state is restored or invalidated
//! by reset, removal, or loss of exclusive access.

use super::hbm_clock::is_bus_error;
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;

const BOOT0: u32 = 0x000000;
const PWM_PERIOD: u32 = 0x020340;
const PWM_DUTY: u32 = 0x020344;
const PWM_PENDING: u32 = 1 << 31;
const PERIOD: u32 = 96;
const BOOT_DUTY: u32 = 0x3a;
const BOOST_DUTY: u32 = 0x48; // 1.050 V per this board's voltage table
const VOLTAGE_SETTLE_US: u32 = 2_000;

const GPC_PLL: u32 = 0x137000;
const GPC_COEFF: u32 = 0x137004;
const GPC_SDM: u32 = 0x13700c;
const GPC_DETECTOR_SCALE: u32 = 0x137010;
const GPC_DETECTOR_CONTROL: u32 = 0x137014;
const GPC_UPDATE: u32 = 0x13701c;
const GPC_COMPLETION: u32 = 0x1328a0;
const UPDATE_SETUP: u32 = 1 << 22;
const UPDATE_TRIGGER: u32 = 1 << 31;
const UPDATE_DONE: u32 = 1 << 24;
const GPC_N: u32 = 36;
const DETECTOR_WRITE_ENABLE: u32 = 1 << 7;
const GPC_REF_SOURCE: u32 = 0x137120;
const GPC_REF_DIVIDER: u32 = 0x137140;
const GPC_SOURCE: u32 = 0x137160;
const GPC_DIVIDER: u32 = 0x1371d0;
const GPC_MUX_BIT: u32 = 1;

const MUX: u32 = 0x137100;
const HUBK07_PLL: u32 = 0x137040;
const HUBK07_REF_SOURCE: u32 = 0x137128;
const HUBK07_REF_DIVIDER: u32 = 0x137148;
const HUBK07_SOURCE: u32 = 0x137168;
const HUBK07_DIVIDER: u32 = 0x1371d8;
const HUBK07_MUX_BIT: u32 = 1 << 2;
const HUBK06_PLL: u32 = 0x1370e0;
const HUBK06_REF_SOURCE: u32 = 0x13713c;
const HUBK06_REF_DIVIDER: u32 = 0x13715c;
const HUBK06_SOURCE: u32 = 0x13717c;
const HUBK06_DIVIDER: u32 = 0x13726c;
const HUBK06_SOURCE_PLL: u32 = 1 << 8;
const HUBK06_SOURCE_DIVIDER: u32 = 1 << 30;
const SOURCE_PLL: u32 = 1 << 28;

const PLL_ENABLE: u32 = 1;
const PLL_SYNC: u32 = 1 << 2;
const PLL_DETECTOR: u32 = 1 << 5;
const PLL_LOCKED: u32 = 1 << 17;
const PLL_IDLE: u32 = 1 << 16;
const PLL_ACTIVE: u32 = PLL_ENABLE | PLL_SYNC | PLL_DETECTOR | PLL_LOCKED;
const PLL_LOCK_WAIT_US: u32 = 500;
const GPC_UPDATE_WAIT_US: u32 = 500;
const GPC_ENABLE_DELAY_US: u32 = 40;
const FALLBACK_DIVIDER: u32 = 0x81200202;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockError {
    UnsupportedBoard,
    Register { offset: u32, status: NvStatus },
    Readback { offset: u32, value: u32 },
    Timeout { offset: u32 },
}

#[derive(Debug, PartialEq, Eq)]
pub enum BoostError {
    Preflight(ClockError),
    Transition {
        cause: ClockError,
        recovery: Result<(), RestoreError>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Voltage,
    Gpc,
    HubK07,
    HubK06,
}

/// Fallback state for one transition on the GPU that produced it.
#[must_use = "retain this state until the graphics clocks are restored"]
#[derive(Debug, PartialEq, Eq)]
pub struct SavedGraphicsClock {
    hubk06_source: u32,
    hubk06_divider: u32,
    stage: Stage,
}

#[derive(Debug, PartialEq, Eq)]
pub struct RestoreError {
    pub cause: ClockError,
    pub saved: SavedGraphicsClock,
}

fn read(io: &mut impl RegisterIo, offset: u32) -> Result<u32, ClockError> {
    let value = io
        .read32(offset)
        .map_err(|status| ClockError::Register { offset, status })?;
    if is_bus_error(value) {
        return Err(ClockError::Readback { offset, value });
    }
    Ok(value)
}

fn write(io: &mut impl RegisterIo, offset: u32, value: u32) -> Result<(), ClockError> {
    io.write32(offset, value)
        .map_err(|status| ClockError::Register { offset, status })
}

fn check(
    io: &mut impl RegisterIo,
    offset: u32,
    mask: u32,
    expected: u32,
) -> Result<(), ClockError> {
    let value = read(io, offset)?;
    if value & mask != expected {
        return Err(ClockError::Readback { offset, value });
    }
    Ok(())
}

fn poll(
    io: &mut impl RegisterIo,
    offset: u32,
    mask: u32,
    expected: u32,
    wait_us: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), ClockError> {
    for _ in 0..wait_us {
        if read(io, offset)? & mask == expected {
            return Ok(());
        }
        delay_us(1);
    }
    check(io, offset, mask, expected).map_err(|error| match error {
        ClockError::Readback { value, .. } if !is_bus_error(value) => {
            ClockError::Timeout { offset }
        }
        other => other,
    })
}

fn change(io: &mut impl RegisterIo, offset: u32, mask: u32, bits: u32) -> Result<(), ClockError> {
    let old = read(io, offset)?;
    let new = (old & !mask) | bits;
    if old != new {
        write(io, offset, new)?;
    }
    Ok(())
}

fn set_voltage(
    io: &mut impl RegisterIo,
    duty: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), ClockError> {
    check(io, PWM_PERIOD, u32::MAX, PERIOD)?;
    poll(io, PWM_DUTY, PWM_PENDING, 0, VOLTAGE_SETTLE_US, delay_us)?;
    if read(io, PWM_DUTY)? != duty {
        write(io, PWM_PERIOD, PERIOD)?;
        write(io, PWM_DUTY, PWM_PENDING | duty)?;
        poll(io, PWM_DUTY, u32::MAX, duty, VOLTAGE_SETTLE_US, delay_us)?;
        delay_us(VOLTAGE_SETTLE_US);
    }
    check(io, PWM_PERIOD, u32::MAX, PERIOD)
}

fn capture(
    io: &mut impl RegisterIo,
    device_id: u16,
    subsystem_id: u32,
) -> Result<SavedGraphicsClock, ClockError> {
    if device_id != 0x1380 || subsystem_id != 0x3751_3842 {
        return Err(ClockError::UnsupportedBoard);
    }
    check(io, BOOT0, 0xfff0_0000, 0x1170_0000)?;
    for (offset, mask, value) in [
        (PWM_PERIOD, u32::MAX, PERIOD),
        (PWM_DUTY, u32::MAX, BOOT_DUTY),
        (MUX, GPC_MUX_BIT | HUBK07_MUX_BIT, 0),
        (GPC_PLL, u32::MAX, PLL_IDLE),
        (GPC_COEFF, u32::MAX, 0x21208),
        (GPC_SDM, u32::MAX, 0x0200_0000),
        (GPC_DETECTOR_SCALE, u32::MAX, 0x1910),
        (GPC_DETECTOR_CONTROL, u32::MAX, 0xe600_1e00),
        (GPC_UPDATE, u32::MAX, 0x4100_1f12),
        (GPC_REF_SOURCE, u32::MAX, 3),
        (GPC_REF_DIVIDER, u32::MAX, 0x8710_0606),
        (GPC_SOURCE, u32::MAX, 3),
        (GPC_DIVIDER, u32::MAX, FALLBACK_DIVIDER),
        (HUBK07_PLL, u32::MAX, PLL_IDLE),
        (HUBK07_REF_SOURCE, u32::MAX, 3),
        (HUBK07_REF_DIVIDER, u32::MAX, FALLBACK_DIVIDER),
        (HUBK07_SOURCE, u32::MAX, 0x2000_0003),
        (HUBK07_DIVIDER, u32::MAX, FALLBACK_DIVIDER),
        (HUBK06_PLL, u32::MAX, PLL_IDLE),
        (HUBK06_REF_SOURCE, u32::MAX, 3),
        (HUBK06_REF_DIVIDER, u32::MAX, FALLBACK_DIVIDER),
    ] {
        check(io, offset, mask, value)?;
    }
    let hubk06_source = read(io, HUBK06_SOURCE)?;
    let hubk06_divider = match hubk06_source {
        0x2000_0003 => FALLBACK_DIVIDER,
        0x6000_0003 => 0x8120_0002,
        value => {
            return Err(ClockError::Readback {
                offset: HUBK06_SOURCE,
                value,
            });
        }
    };
    check(io, HUBK06_DIVIDER, u32::MAX, hubk06_divider)?;
    Ok(SavedGraphicsClock {
        hubk06_source,
        hubk06_divider,
        stage: Stage::Voltage,
    })
}

fn set_detector_scale(io: &mut impl RegisterIo, scale: u32) -> Result<(), ClockError> {
    let control = read(io, GPC_DETECTOR_CONTROL)?;
    write(io, GPC_DETECTOR_CONTROL, control | DETECTOR_WRITE_ENABLE)?;
    let prior = read(io, GPC_DETECTOR_SCALE)?;
    write(io, GPC_DETECTOR_SCALE, (prior & !0x7f) | scale)?;
    write(io, GPC_DETECTOR_CONTROL, control)
}

fn enable_gpc(io: &mut impl RegisterIo, delay_us: &mut impl FnMut(u32)) -> Result<(), ClockError> {
    // The adaptive PLL starts with retained N=18 at P=2. The
    // post-mux divider write changes P to 1 before the N/SDM update.
    write(io, GPC_REF_DIVIDER, 0x8710_0606)?;
    write(io, GPC_REF_SOURCE, 3)?;
    let retained = read(io, GPC_COEFF)?;
    write(io, GPC_COEFF, retained)?;
    let limits = read(io, GPC_UPDATE)?;
    write(io, GPC_UPDATE, limits)?;

    let detector = read(io, GPC_DETECTOR_CONTROL)?;
    write(io, GPC_DETECTOR_CONTROL, detector | DETECTOR_WRITE_ENABLE)?;
    write(io, GPC_DETECTOR_SCALE, 0xe10)?;
    write(io, GPC_DETECTOR_CONTROL, detector)?;
    set_detector_scale(io, 25)?;
    write(io, GPC_DETECTOR_CONTROL, detector)?;

    write(io, GPC_PLL, PLL_IDLE | PLL_ENABLE)?;
    delay_us(GPC_ENABLE_DELAY_US);
    let control = PLL_IDLE | PLL_ENABLE | PLL_DETECTOR;
    write(io, GPC_PLL, control)?;
    write(io, GPC_PLL, control | PLL_SYNC)?;
    poll(
        io,
        GPC_PLL,
        PLL_ACTIVE,
        PLL_ACTIVE,
        PLL_LOCK_WAIT_US,
        delay_us,
    )?;
    change(io, MUX, GPC_MUX_BIT, GPC_MUX_BIT)?;
    check(io, MUX, GPC_MUX_BIT, GPC_MUX_BIT)?;
    change(io, GPC_SOURCE, SOURCE_PLL, SOURCE_PLL)?;
    write(io, GPC_COEFF, (retained & !(0x3f << 16)) | (1 << 16))?;
    set_detector_scale(io, 25)?;

    // Signed SDM +2048 is staged in the high byte and committed in the low
    // byte. The completion bit is independent of PLL lock.
    let sdm = read(io, GPC_SDM)?;
    write(io, GPC_UPDATE, limits | UPDATE_SETUP)?;
    write(io, GPC_SDM, (sdm & !0xff00) | 0x0800)?;
    change(io, GPC_COEFF, 0xff00, GPC_N << 8)?;
    write(io, GPC_UPDATE, limits | UPDATE_SETUP | UPDATE_TRIGGER)?;
    check(
        io,
        GPC_UPDATE,
        UPDATE_SETUP | UPDATE_TRIGGER,
        UPDATE_SETUP | UPDATE_TRIGGER,
    )?;
    delay_us(1);
    // The low byte echoes the applied N in the two stock captures. A
    // completion for the retained N must not be accepted for this update.
    poll(
        io,
        GPC_COMPLETION,
        UPDATE_DONE | 0xff,
        UPDATE_DONE | GPC_N,
        GPC_UPDATE_WAIT_US,
        delay_us,
    )?;
    write(io, GPC_SDM, (sdm & !0xffff) | 0x0808)?;
    write(io, GPC_UPDATE, limits | UPDATE_SETUP)?;
    write(io, GPC_UPDATE, limits)
}

fn enable_hub_pll(
    io: &mut impl RegisterIo,
    control: u32,
    ref_source: u32,
    ref_divider: u32,
    coeff: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), ClockError> {
    write(io, ref_divider, FALLBACK_DIVIDER)?;
    write(io, ref_source, 3)?;
    write(io, control + 4, coeff)?;
    write(io, control, PLL_IDLE | PLL_ENABLE)?;
    poll(
        io,
        control,
        PLL_LOCKED,
        PLL_LOCKED,
        PLL_LOCK_WAIT_US,
        delay_us,
    )?;
    write(io, control, PLL_IDLE | PLL_ENABLE | PLL_SYNC)?;
    check(io, control, PLL_ACTIVE, PLL_ENABLE | PLL_SYNC | PLL_LOCKED)
}

fn boost(
    io: &mut impl RegisterIo,
    saved: &mut SavedGraphicsClock,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), ClockError> {
    set_voltage(io, BOOST_DUTY, delay_us)?;

    saved.stage = Stage::Gpc;
    enable_gpc(io, delay_us)?;

    saved.stage = Stage::HubK07;
    enable_hub_pll(
        io,
        HUBK07_PLL,
        HUBK07_REF_SOURCE,
        HUBK07_REF_DIVIDER,
        0x12c13,
        delay_us,
    )?;
    change(io, MUX, HUBK07_MUX_BIT, HUBK07_MUX_BIT)?;
    check(io, MUX, HUBK07_MUX_BIT, HUBK07_MUX_BIT)?;
    change(io, HUBK07_SOURCE, SOURCE_PLL, SOURCE_PLL)?;

    saved.stage = Stage::HubK06;
    enable_hub_pll(
        io,
        HUBK06_PLL,
        HUBK06_REF_SOURCE,
        HUBK06_REF_DIVIDER,
        0x1220f,
        delay_us,
    )?;
    change(io, HUBK06_DIVIDER, 0x3f00, 0)?;
    change(
        io,
        HUBK06_SOURCE,
        HUBK06_SOURCE_DIVIDER,
        HUBK06_SOURCE_DIVIDER,
    )?;
    change(io, HUBK06_SOURCE, HUBK06_SOURCE_PLL, HUBK06_SOURCE_PLL)?;

    for (offset, mask, value) in [
        (GPC_COEFF, u32::MAX, 0x12408),
        (GPC_UPDATE, UPDATE_SETUP | UPDATE_TRIGGER, 0),
        (GPC_SDM, u32::MAX, 0x0200_0808),
        (GPC_PLL, PLL_ACTIVE, PLL_ACTIVE),
        (GPC_SOURCE, u32::MAX, 0x1000_0003),
        (HUBK07_PLL, PLL_ACTIVE, PLL_ENABLE | PLL_SYNC | PLL_LOCKED),
        (HUBK07_PLL + 4, u32::MAX, 0x12c13),
        (HUBK07_SOURCE, u32::MAX, 0x3000_0003),
        (HUBK06_PLL, PLL_ACTIVE, PLL_ENABLE | PLL_SYNC | PLL_LOCKED),
        (HUBK06_PLL + 4, u32::MAX, 0x1220f),
        (HUBK06_DIVIDER, u32::MAX, 0x8120_0002),
        (HUBK06_SOURCE, u32::MAX, 0x6000_0103),
        (
            MUX,
            GPC_MUX_BIT | HUBK07_MUX_BIT,
            GPC_MUX_BIT | HUBK07_MUX_BIT,
        ),
        (PWM_DUTY, u32::MAX, BOOST_DUTY),
    ] {
        check(io, offset, mask, value)?;
    }
    Ok(())
}

fn disable_pll(
    io: &mut impl RegisterIo,
    offset: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), ClockError> {
    let control = read(io, offset)?;
    if control & PLL_ACTIVE != 0 {
        change(io, offset, PLL_SYNC, 0)?;
        change(io, offset, PLL_ENABLE, 0)?;
        change(io, offset, PLL_DETECTOR, 0)?;
    }
    poll(io, offset, PLL_ACTIVE, 0, PLL_LOCK_WAIT_US, delay_us)
}

/// Selects the board's first graphics PLL point from its initial state.
/// Pass the subsystem device in bits 31:16 and subsystem vendor in bits 15:0.
/// The recovery result reports whether the fallback routes, GPC cleanup,
/// and restored PWM setting were confirmed after a transition failure.
/// Failed recovery returns the state needed to retry restore on the same GPU.
pub fn boost_gm107_p0(
    io: &mut impl RegisterIo,
    device_id: u16,
    subsystem_id: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<SavedGraphicsClock, BoostError> {
    let mut saved = capture(io, device_id, subsystem_id).map_err(BoostError::Preflight)?;
    if let Err(cause) = boost(io, &mut saved, &mut delay_us) {
        let recovery = restore_gm107_p0(io, saved, &mut delay_us);
        return Err(BoostError::Transition { cause, recovery });
    }
    Ok(saved)
}

/// Confirms the pre-boost routes and GPC cleanup before restoring the
/// voltage. An error before these checks pass leaves the last commanded
/// voltage in effect.
/// Restore consumes the saved state on success and returns it on error.
/// Use it only with the GPU and uninterrupted ownership that produced it.
/// The inactive PLL coefficients retain their programmed values.
pub fn restore_gm107_p0(
    io: &mut impl RegisterIo,
    saved: SavedGraphicsClock,
    mut delay_us: impl FnMut(u32),
) -> Result<(), RestoreError> {
    restore_routes_and_voltage(io, &saved, &mut delay_us)
        .map_err(|cause| RestoreError { cause, saved })
}

fn restore_routes_and_voltage(
    io: &mut impl RegisterIo,
    saved: &SavedGraphicsClock,
    mut delay_us: impl FnMut(u32),
) -> Result<(), ClockError> {
    if saved.stage >= Stage::HubK06 {
        change(io, HUBK06_SOURCE, HUBK06_SOURCE_PLL, 0)?;
        change(io, HUBK06_DIVIDER, 0x3f00, saved.hubk06_divider & 0x3f00)?;
        change(
            io,
            HUBK06_SOURCE,
            HUBK06_SOURCE_DIVIDER,
            saved.hubk06_source & HUBK06_SOURCE_DIVIDER,
        )?;
        check(io, HUBK06_SOURCE, u32::MAX, saved.hubk06_source)?;
        check(io, HUBK06_DIVIDER, u32::MAX, saved.hubk06_divider)?;
        disable_pll(io, HUBK06_PLL, &mut delay_us)?;
    }
    if saved.stage >= Stage::HubK07 {
        change(io, HUBK07_SOURCE, SOURCE_PLL, 0)?;
        change(io, MUX, HUBK07_MUX_BIT, 0)?;
        check(io, MUX, HUBK07_MUX_BIT, 0)?;
        check(io, HUBK07_SOURCE, u32::MAX, 0x2000_0003)?;
        check(io, HUBK07_DIVIDER, u32::MAX, FALLBACK_DIVIDER)?;
        disable_pll(io, HUBK07_PLL, &mut delay_us)?;
    }
    if saved.stage >= Stage::Gpc {
        change(io, GPC_SOURCE, SOURCE_PLL, 0)?;
        change(io, MUX, GPC_MUX_BIT, 0)?;
        check(io, MUX, GPC_MUX_BIT, 0)?;
        check(io, GPC_SOURCE, u32::MAX, 3)?;
        check(io, GPC_DIVIDER, u32::MAX, FALLBACK_DIVIDER)?;
        change(io, GPC_UPDATE, UPDATE_TRIGGER | UPDATE_SETUP, 0)?;
        change(io, GPC_DETECTOR_CONTROL, DETECTOR_WRITE_ENABLE, 0)?;
        check(io, GPC_UPDATE, UPDATE_TRIGGER | UPDATE_SETUP, 0)?;
        check(io, GPC_DETECTOR_CONTROL, DETECTOR_WRITE_ENABLE, 0)?;
        disable_pll(io, GPC_PLL, &mut delay_us)?;
    }
    check(io, MUX, GPC_MUX_BIT | HUBK07_MUX_BIT, 0)?;
    check(io, GPC_SOURCE, u32::MAX, 3)?;
    check(io, GPC_DIVIDER, u32::MAX, FALLBACK_DIVIDER)?;
    check(io, HUBK07_SOURCE, u32::MAX, 0x2000_0003)?;
    check(io, HUBK07_DIVIDER, u32::MAX, FALLBACK_DIVIDER)?;
    check(io, HUBK06_SOURCE, u32::MAX, saved.hubk06_source)?;
    check(io, HUBK06_DIVIDER, u32::MAX, saved.hubk06_divider)?;
    set_voltage(io, BOOT_DUTY, &mut delay_us)
}

#[cfg(test)]
#[path = "gm107_p0_boost_tests.rs"]
mod tests;
