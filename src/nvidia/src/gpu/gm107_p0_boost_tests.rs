extern crate std;

use super::*;
use std::collections::BTreeMap;
use std::vec::Vec;

// Native 405 MHz snapshot for GPC and HUBK07. HUBK06 comes from the
// initial stock guest transition at raw BAR0 lines 341489–341518.
const BASELINE: &[(u32, u32)] = &[
    (0x000000, 0x117000a2),
    (0x020340, 0x60),
    (0x020344, 0x3a),
    (0x137000, 0x10000),
    (0x137004, 0x21208),
    (0x13700c, 0x02000000),
    (0x137010, 0x1910),
    (0x137014, 0xe6001e00),
    (0x13701c, 0x41001f12),
    (0x1328a0, 0x01010012),
    (0x137120, 3),
    (0x137140, 0x87100606),
    (0x137160, 3),
    (0x1371d0, 0x81200202),
    (0x137100, 0),
    (0x137040, 0x10000),
    (0x137044, 0x14a1d),
    (0x137128, 3),
    (0x137148, 0x81200202),
    (0x137168, 0x20000003),
    (0x1371d8, 0x81200202),
    (0x1370e0, 0x10000),
    (0x1370e4, 0x14a01),
    (0x13713c, 3),
    (0x13715c, 0x81200202),
    (0x13717c, 0x20000003),
    (0x13726c, 0x81200202),
];

// Stock 580.178.04 native-state Unicorn replay for PWM/GPC and stock
// guest trace for HUBK07/HUBK06. Other members of the stock P-state
// batch have separate clock owners and are outside this test.
const INITIAL_WRITES: &[(u32, u32)] = &[
    (0x020340, 0x60),
    (0x020344, 0x80000048),
    (0x137140, 0x87100606),
    (0x137120, 0x3),
    (0x137004, 0x21208),
    (0x13701c, 0x41001f12),
    (0x137014, 0xe6001e80),
    (0x137010, 0xe10),
    (0x137014, 0xe6001e00),
    (0x137014, 0xe6001e80),
    (0x137010, 0xe19),
    (0x137014, 0xe6001e00),
    (0x137014, 0xe6001e00),
    (0x137000, 0x10001),
    (0x137000, 0x10021),
    (0x137000, 0x10025),
    (0x137100, 0x1),
    (0x137160, 0x10000003),
    (0x137004, 0x11208),
    (0x137014, 0xe6001e80),
    (0x137010, 0xe19),
    (0x137014, 0xe6001e00),
    (0x13701c, 0x41401f12),
    (0x13700c, 0x02000800),
    (0x137004, 0x12408),
    (0x13701c, 0xc1401f12),
    (0x13700c, 0x02000808),
    (0x13701c, 0x41401f12),
    (0x13701c, 0x41001f12),
    (0x137148, 0x81200202),
    (0x137128, 3),
    (0x137044, 0x12c13),
    (0x137040, 0x10001),
    (0x137040, 0x10005),
    (0x137100, 0x5),
    (0x137168, 0x30000003),
    (0x13715c, 0x81200202),
    (0x13713c, 3),
    (0x1370e4, 0x1220f),
    (0x1370e0, 0x10001),
    (0x1370e0, 0x10005),
    (0x13726c, 0x81200002),
    (0x13717c, 0x60000003),
    (0x13717c, 0x60000103),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Read(u32, u32),
    Write(u32, u32),
}

struct Io {
    regs: BTreeMap<u32, u32>,
    events: Vec<Event>,
    unlocked: Option<u32>,
    completion: u32,
    drop_write: Option<(u32, u32)>,
    fail_after_write: Option<usize>,
    write_count: usize,
}

impl Default for Io {
    fn default() -> Self {
        Self {
            regs: BASELINE.iter().copied().collect(),
            events: Vec::new(),
            unlocked: None,
            completion: 0x01080f24,
            drop_write: None,
            fail_after_write: None,
            write_count: 0,
        }
    }
}

impl RegisterIo for Io {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut value = self.regs[&offset];
        if matches!(offset, GPC_PLL | HUBK07_PLL | HUBK06_PLL)
            && value & PLL_ENABLE != 0
            && self.unlocked != Some(offset)
        {
            value |= PLL_LOCKED;
        }
        if offset == GPC_COMPLETION && self.regs[&GPC_UPDATE] & UPDATE_TRIGGER != 0 {
            value = self.completion;
        }
        self.events.push(Event::Read(offset, value));
        Ok(value)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.events.push(Event::Write(offset, value));
        self.write_count += 1;
        if self.drop_write != Some((offset, value)) {
            let reg = self.regs.get_mut(&offset).unwrap();
            *reg = match offset {
                GPC_PLL | HUBK07_PLL | HUBK06_PLL => value & !PLL_LOCKED,
                PWM_DUTY => value & !PWM_PENDING,
                _ => value,
            };
        }
        if self.fail_after_write == Some(self.write_count) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(())
    }
}

fn run(io: &mut Io) -> Result<SavedGraphicsClock, BoostError> {
    boost_gm107_p0(io, 0x1380, 0x3751_3842, |_| {})
}

fn assert_fallback(io: &Io) {
    for offset in [
        MUX,
        GPC_SOURCE,
        HUBK07_SOURCE,
        HUBK06_SOURCE,
        GPC_DIVIDER,
        HUBK07_DIVIDER,
        HUBK06_DIVIDER,
        GPC_PLL,
        HUBK07_PLL,
        HUBK06_PLL,
        GPC_UPDATE,
        GPC_DETECTOR_CONTROL,
        PWM_DUTY,
    ] {
        let expected = BASELINE.iter().find(|&&(key, _)| key == offset).unwrap().1;
        assert_eq!(io.regs[&offset], expected, "{offset:#x}");
    }
}

fn index(events: &[Event], event: Event) -> usize {
    events.iter().position(|item| *item == event).unwrap()
}

#[test]
fn first_point_matches_stock_order_and_restores_fallback_before_voltage() {
    let mut io = Io::default();
    let mut delays = Vec::new();
    let saved = boost_gm107_p0(&mut io, 0x1380, 0x3751_3842, |us| delays.push(us)).unwrap();
    let writes: Vec<_> = io
        .events
        .iter()
        .filter_map(|event| match *event {
            Event::Write(offset, value) => Some((offset, value)),
            Event::Read(..) => None,
        })
        .collect();
    assert_eq!(writes, INITIAL_WRITES);
    assert_eq!(delays, [VOLTAGE_SETTLE_US, GPC_ENABLE_DELAY_US, 1]);
    for (control, route, selected) in [
        (GPC_PLL, MUX, 1),
        (HUBK07_PLL, MUX, 5),
        (HUBK06_PLL, HUBK06_SOURCE, 0x60000103),
    ] {
        let select = index(&io.events, Event::Write(route, selected));
        assert!(io.events[..select].iter().any(
            |event| matches!(*event, Event::Read(o, v) if o == control && v & PLL_LOCKED != 0)
        ));
    }

    io.events.clear();
    restore_gm107_p0(&mut io, saved, |_| {}).unwrap();
    assert_fallback(&io);
    let voltage = index(&io.events, Event::Write(PWM_DUTY, PWM_PENDING | BOOT_DUTY));
    for (source, value, ctl) in [
        (HUBK06_SOURCE, 0x20000003, HUBK06_PLL),
        (HUBK07_SOURCE, 0x20000003, HUBK07_PLL),
        (GPC_SOURCE, 3, GPC_PLL),
    ] {
        let fallback = index(&io.events, Event::Read(source, value));
        let disabled = index(&io.events, Event::Read(ctl, PLL_IDLE));
        assert!(fallback < disabled && disabled < voltage);
    }
    assert!(index(&io.events, Event::Read(MUX, 0)) < voltage);
}

#[test]
fn restored_routes_do_not_make_retained_gpc_settings_safe_to_reuse() {
    let mut io = Io::default();
    let saved = run(&mut io).unwrap();
    restore_gm107_p0(&mut io, saved, |_| {}).unwrap();
    assert_fallback(&io);

    // These three values also persisted on the unbound EVGA board after
    // the native three-second trial restored the fallback routes.
    assert_eq!(io.regs[&GPC_COEFF], 0x12408);
    assert_eq!(io.regs[&GPC_SDM], 0x0200_0808);
    assert_eq!(io.regs[&GPC_DETECTOR_SCALE], 0xe19);
    io.events.clear();
    assert_eq!(
        run(&mut io).unwrap_err(),
        BoostError::Preflight(ClockError::Readback {
            offset: GPC_COEFF,
            value: 0x12408,
        })
    );
    assert!(io
        .events
        .iter()
        .all(|event| matches!(event, Event::Read(..))));
    assert_fallback(&io);
}

#[test]
fn an_unlocked_pll_is_never_selected() {
    for (control, route, selected) in [
        (GPC_PLL, MUX, 1),
        (HUBK07_PLL, MUX, 5),
        (HUBK06_PLL, HUBK06_SOURCE, 0x60000103),
    ] {
        let mut io = Io {
            unlocked: Some(control),
            ..Io::default()
        };
        assert_eq!(
            run(&mut io).unwrap_err(),
            BoostError::Transition {
                cause: ClockError::Timeout { offset: control },
                recovery: Ok(()),
            }
        );
        assert!(!io.events.contains(&Event::Write(route, selected)));
        assert_fallback(&io);
    }
}

#[test]
fn absent_or_stale_coefficient_completion_recovers_the_gpc_route() {
    for completion in [0x00080f12, 0x01010012] {
        let mut io = Io {
            completion,
            ..Io::default()
        };
        assert_eq!(
            run(&mut io).unwrap_err(),
            BoostError::Transition {
                cause: ClockError::Timeout {
                    offset: GPC_COMPLETION
                },
                recovery: Ok(()),
            }
        );
        assert!(!io
            .events
            .contains(&Event::Write(HUBK07_PLL, PLL_IDLE | PLL_ENABLE)));
        assert!(!io.events.contains(&Event::Write(GPC_SDM, 0x0200_0808)));
        assert_eq!(io.regs[&GPC_UPDATE] & (UPDATE_TRIGGER | UPDATE_SETUP), 0);
        assert_fallback(&io);
    }
}

#[test]
fn incomplete_fallback_keeps_voltage_raised_and_can_retry() {
    let mut io = Io {
        completion: 0,
        drop_write: Some((MUX, 0)),
        ..Io::default()
    };
    let BoostError::Transition {
        cause,
        recovery: Err(RestoreError {
            cause: recovery,
            saved,
        }),
    } = run(&mut io).unwrap_err()
    else {
        panic!("expected failed automatic restore");
    };
    assert_eq!(
        cause,
        ClockError::Timeout {
            offset: GPC_COMPLETION
        }
    );
    assert_eq!(
        recovery,
        ClockError::Readback {
            offset: MUX,
            value: 1
        }
    );
    assert_eq!(io.regs[&PWM_DUTY], BOOST_DUTY);
    assert_ne!(io.regs[&GPC_PLL] & PLL_ENABLE, 0);

    let failed = restore_gm107_p0(&mut io, saved, |_| {}).unwrap_err();
    assert_eq!(failed.cause, recovery);
    assert_eq!(io.regs[&PWM_DUTY], BOOST_DUTY);

    io.drop_write = None;
    restore_gm107_p0(&mut io, failed.saved, |_| {}).unwrap();
    assert_fallback(&io);
}

#[test]
fn dropped_gpc_cleanup_keeps_voltage_raised_and_can_retry() {
    let detector_enable = INITIAL_WRITES
        .iter()
        .position(|&(offset, value)| {
            offset == GPC_DETECTOR_CONTROL && value & DETECTOR_WRITE_ENABLE != 0
        })
        .unwrap();
    for (offset, cleared, armed, fail_after_write, transition_error) in [
        (
            GPC_UPDATE,
            0x4100_1f12,
            0xc140_1f12,
            None,
            ClockError::Timeout {
                offset: GPC_COMPLETION,
            },
        ),
        (
            GPC_DETECTOR_CONTROL,
            0xe600_1e00,
            0xe600_1e80,
            Some(detector_enable + 1),
            ClockError::Register {
                offset: GPC_DETECTOR_CONTROL,
                status: NvStatus::INVALID_ARGUMENT,
            },
        ),
    ] {
        let mut io = Io {
            completion: 0,
            drop_write: Some((offset, cleared)),
            fail_after_write,
            ..Io::default()
        };
        let BoostError::Transition {
            cause,
            recovery: Err(recovery),
        } = run(&mut io).unwrap_err()
        else {
            panic!("expected failed automatic restore for {offset:#x}");
        };
        assert_eq!(cause, transition_error);
        assert_eq!(
            recovery.cause,
            ClockError::Readback {
                offset,
                value: armed,
            }
        );
        assert_eq!(io.regs[&PWM_DUTY], BOOST_DUTY);

        io.drop_write = None;
        restore_gm107_p0(&mut io, recovery.saved, |_| {}).unwrap();
        assert_fallback(&io);
    }
}

#[test]
fn a_reported_write_failure_may_have_reached_the_device() {
    for write_count in 1..=INITIAL_WRITES.len() {
        let mut io = Io {
            fail_after_write: Some(write_count),
            ..Io::default()
        };
        let (offset, _) = INITIAL_WRITES[write_count - 1];
        assert_eq!(
            run(&mut io).unwrap_err(),
            BoostError::Transition {
                cause: ClockError::Register {
                    offset,
                    status: NvStatus::INVALID_ARGUMENT
                },
                recovery: Ok(()),
            },
            "write {write_count}"
        );
        assert_fallback(&io);
    }
}

#[test]
fn retained_hub_route_and_other_mux_bits_survive_restore() {
    let other_mux = 1 << 1;
    let mut io = Io::default();
    io.regs.insert(MUX, other_mux);
    io.regs.insert(HUBK06_SOURCE, 0x6000_0003);
    io.regs.insert(HUBK06_DIVIDER, 0x8120_0002);
    let saved = run(&mut io).unwrap();
    assert_eq!(io.regs[&MUX], other_mux | GPC_MUX_BIT | HUBK07_MUX_BIT);
    restore_gm107_p0(&mut io, saved, |_| {}).unwrap();
    assert_eq!(io.regs[&MUX], other_mux);
    assert_eq!(io.regs[&HUBK06_SOURCE], 0x6000_0003);
    assert_eq!(io.regs[&HUBK06_DIVIDER], 0x8120_0002);
    assert_eq!(io.regs[&PWM_DUTY], BOOT_DUTY);
}

#[test]
fn bus_error_and_unrecognized_baseline_fail_closed() {
    let mut io = Io {
        completion: 0xbad0_0100,
        ..Io::default()
    };
    assert_eq!(
        run(&mut io).unwrap_err(),
        BoostError::Transition {
            cause: ClockError::Readback {
                offset: GPC_COMPLETION,
                value: 0xbad0_0100
            },
            recovery: Ok(()),
        }
    );
    assert_fallback(&io);
    assert_eq!(
        boost_gm107_p0(&mut io, 0x13bd, 0x1160_10de, |_| {}).unwrap_err(),
        BoostError::Preflight(ClockError::UnsupportedBoard)
    );
    io = Io::default();
    io.regs.insert(HUBK06_SOURCE, 0xbad0_0100);
    assert_eq!(
        run(&mut io).unwrap_err(),
        BoostError::Preflight(ClockError::Readback {
            offset: HUBK06_SOURCE,
            value: 0xbad0_0100
        })
    );
    assert_eq!(io.write_count, 0);
}
