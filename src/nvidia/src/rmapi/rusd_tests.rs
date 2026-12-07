extern crate std;

use super::*;
use std::vec::Vec;

const GPU: u32 = 0x0100;
const OTHER: u32 = 0x0200;

/// GSP-RM stand-in: records every SET_DATA_POLL and answers `reply`.
struct Gsp {
    sent: Vec<(u32, PollRequest)>,
    reply: NvStatus,
}

impl Gsp {
    fn new() -> Self {
        Self {
            sent: Vec::new(),
            reply: status::OK,
        }
    }
    fn send(&mut self) -> impl FnMut(u32, PollRequest) -> NvStatus + '_ {
        |gpu, req| {
            self.sent.push((gpu, req));
            self.reply
        }
    }
}

fn req(mask: u64, interval_ms: u32) -> PollRequest {
    PollRequest { mask, interval_ms }
}

fn table() -> Table {
    let mut t = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    t
}

#[test]
fn parameter_blocks_match_the_615_headers() {
    let p = init_params(true, 0x1_2345_6000);
    assert_eq!(p[0], 1);
    assert_eq!(&p[1..8], &[0; 7]);
    assert_eq!(
        u64::from_le_bytes(p[8..16].try_into().unwrap()),
        0x1_2345_6000
    );
    assert_eq!(init_params(false, 0), [0; 16]);
    let p = set_data_poll_params(req(0x8000_0000_0000_0003, 250));
    assert_eq!(
        u64::from_le_bytes(p[0..8].try_into().unwrap()),
        0x8000_0000_0000_0003
    );
    assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 250);
    assert_eq!(&p[12..16], &[0; 4]);
    assert_eq!(shared_data_pages(), 1);
}

#[test]
fn control_sizes_and_flags_follow_the_615_tables() {
    use crate::rmapi::abi::Abi;
    use crate::rmapi::server::control_info_in;
    // (command, size, ROUTE_TO_PHYSICAL): the two internal controls go to GSP-RM, the kernel-side RM answers the rest
    for (cmd, size, physical) in [
        (
            cmd_init_user_shared_data(),
            INTERNAL_PARAMS_BYTES as u32,
            true,
        ),
        (cmd_set_data_poll(), INTERNAL_PARAMS_BYTES as u32, true),
        (CMD_REQUEST_DATA_POLL, 8, false),
        (CMD_REQUEST_POLL_INTERVAL, 4, false),
        (cmd_get_supported_features(), 4, false),
    ] {
        let m = control_info_in(Abi::Gmc, cmd).unwrap_or_else(|| panic!("{cmd:#010x}"));
        assert_eq!(m.param_size, size, "{cmd:#010x}");
        assert_eq!(m.flags & 0x40 != 0, physical, "{cmd:#010x}");
    }
    // 580 numbers the feature query differently and has no interval control
    assert!(control_info_in(Abi::R580, CMD_REQUEST_POLL_INTERVAL).is_none());
    assert_eq!(
        control_info_in(Abi::R580, 0x2080_81ea).map(|m| m.param_size),
        Some(4)
    );
}

#[test]
fn the_default_interval_follows_the_tesla_branding() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 1, false).unwrap();
    t.add_buffer(OTHER, 2, true).unwrap();
    let mut gsp = Gsp::new();
    assert_eq!(t.link(GPU, gsp.send()), status::OK);
    assert_eq!(t.link(OTHER, gsp.send()), status::OK);
    assert_eq!(gsp.sent, [(GPU, req(0, 500)), (OTHER, req(0, 100))]);
    assert_eq!(t.add_buffer(GPU, 3, false), Err(status::INVALID_STATE));
    assert!(t.is_buffer(GPU, 1) && !t.is_buffer(GPU, 2) && !t.is_buffer(OTHER, 1));
}

#[test]
fn an_object_without_a_buffer_is_not_supported() {
    let mut t: Table = Table::new();
    assert_eq!(t.add_object(GPU, 1, 2), status::NOT_SUPPORTED);
}

#[test]
fn allocation_masks_are_united_per_gpu() {
    let mut t = table();
    t.add_buffer(OTHER, 0x2000, false).unwrap();
    let mut gsp = Gsp::new();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    // an empty mask sends nothing
    assert_eq!(t.alloc_poll(1, 0x10, 0, gsp.send()), status::OK);
    assert!(gsp.sent.is_empty());
    assert_eq!(t.add_object(GPU, 1, 0x11), status::OK);
    assert_eq!(t.alloc_poll(1, 0x11, 0x5, gsp.send()), status::OK);
    assert_eq!(t.add_object(GPU, 2, 0x10), status::OK);
    assert_eq!(t.alloc_poll(2, 0x10, 0x6, gsp.send()), status::OK);
    // the same union again: nothing to send
    assert_eq!(t.add_object(GPU, 2, 0x11), status::OK);
    assert_eq!(t.alloc_poll(2, 0x11, 0x1, gsp.send()), status::OK);
    // another GPU's object does not count here
    assert_eq!(t.add_object(OTHER, 3, 0x10), status::OK);
    assert_eq!(t.alloc_poll(3, 0x10, 0x100, gsp.send()), status::OK);
    assert_eq!(
        gsp.sent,
        [
            (GPU, req(0x5, 500)),
            (GPU, req(0x7, 500)),
            (OTHER, req(0x100, 500))
        ]
    );
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0x7);
    assert_eq!(t.object_gpu(3, 0x10), Some(OTHER));
}

/// A status GSP-RM returned (`NV_ERR_INVALID_ARGUMENT`): a rejection, unlike the transport's [`UNCONFIRMED`].
const REFUSED: NvStatus = status::INVALID_ARGUMENT;

#[test]
fn a_refused_allocation_poll_drops_the_object_without_an_update() {
    let mut t = table();
    let mut gsp = Gsp::new();
    gsp.reply = REFUSED;
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.alloc_poll(1, 0x10, 0x3, gsp.send()), REFUSED);
    assert_eq!(t.object_gpu(1, 0x10), None);
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0);
    // the destructor of the failed object finds nothing to update
    t.remove_object(1, 0x10);
    assert!(!t.needs_reconcile());
}

#[test]
fn request_data_poll_restores_the_mask_on_failure() {
    let mut t = table();
    let mut gsp = Gsp::new();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.request_data_poll(1, 0x10, 0x3, gsp.send()), status::OK);
    // unchanged mask: nothing
    assert_eq!(t.request_data_poll(1, 0x10, 0x3, gsp.send()), status::OK);
    gsp.reply = REFUSED;
    assert_eq!(t.request_data_poll(1, 0x10, 0xf, gsp.send()), REFUSED);
    gsp.reply = status::OK;
    // the failed 0xf is not the object's mask: asking for 0x3 again sends nothing
    assert_eq!(t.request_data_poll(1, 0x10, 0x3, gsp.send()), status::OK);
    assert_eq!(gsp.sent, [(GPU, req(0x3, 500)), (GPU, req(0xf, 500))]);
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0x3);
    assert_eq!(
        t.request_data_poll(9, 9, 1, gsp.send()),
        status::INVALID_STATE
    );
}

#[test]
fn freed_objects_drop_out_of_the_union_once_reconciled() {
    let mut t = table();
    let mut gsp = Gsp::new();
    for (h, m) in [(0x10, 0x1), (0x11, 0x2)] {
        assert_eq!(t.add_object(GPU, 1, h), status::OK);
        assert_eq!(t.alloc_poll(1, h, m, gsp.send()), status::OK);
    }
    assert!(!t.needs_reconcile());
    t.remove_object(1, 0x11);
    assert!(t.needs_reconcile());
    t.reconcile(gsp.send());
    assert!(!t.needs_reconcile());
    t.remove_object(1, 0x10);
    t.reconcile(gsp.send());
    assert_eq!(
        gsp.sent,
        [
            (GPU, req(0x1, 500)),
            (GPU, req(0x3, 500)),
            (GPU, req(0x1, 500)),
            (GPU, req(0x0, 500))
        ]
    );
    // a failed reconcile update leaves the state at what GSP-RM accepted and stays pending; the next one that
    // goes through brings GSP-RM to the union (retry exhaustion: a_failed_reconcile_stays_pending_for_a_few_tries)
    assert_eq!(t.add_object(GPU, 1, 0x12), status::OK);
    assert_eq!(t.alloc_poll(1, 0x12, 0x4, gsp.send()), status::OK);
    gsp.reply = NvStatus(0x65);
    t.remove_object(1, 0x12);
    t.reconcile(gsp.send());
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0x4);
    assert!(t.needs_reconcile());
    gsp.reply = status::OK;
    t.reconcile(gsp.send());
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0x0);
    assert!(!t.needs_reconcile());
}

#[test]
fn poll_interval_requests_follow_the_stock_cases() {
    let mut t = table();
    let mut gsp = Gsp::new();
    for h in [0x10, 0x11] {
        assert_eq!(t.add_object(GPU, 1, h), status::OK);
    }
    assert_eq!(t.alloc_poll(1, 0x10, 0x1, gsp.send()), status::OK);
    // below the minimum (and not 0) is refused
    assert_eq!(
        t.request_poll_interval(1, 0x10, 99, gsp.send()),
        status::INVALID_ARGUMENT
    );
    // shorter than the global interval: sent with the last mask at once
    assert_eq!(
        t.request_poll_interval(1, 0x10, 200, gsp.send()),
        status::OK
    );
    // the other object asks for 300: the global 200 is shorter and not its own, nothing to send
    assert_eq!(
        t.request_poll_interval(1, 0x11, 300, gsp.send()),
        status::OK
    );
    // already polling at 200
    assert_eq!(
        t.request_poll_interval(1, 0x11, 200, gsp.send()),
        status::OK
    );
    // longer than the default counts as the default
    assert_eq!(
        t.request_poll_interval(1, 0x11, 5000, gsp.send()),
        status::OK
    );
    // the holder of the global interval relaxes it: the minimum over all objects again (both at default now)
    assert_eq!(t.request_poll_interval(1, 0x10, 0, gsp.send()), status::OK);
    assert_eq!(
        gsp.sent,
        [
            (GPU, req(0x1, 500)),
            (GPU, req(0x1, 200)),
            (GPU, req(0x1, 500))
        ]
    );
    // a refused shorter interval leaves the object's interval as it was
    gsp.reply = REFUSED;
    assert_eq!(t.request_poll_interval(1, 0x10, 150, gsp.send()), REFUSED);
    gsp.reply = status::OK;
    assert_eq!(
        t.request_poll_interval(1, 0x11, 150, gsp.send()),
        status::OK
    );
    t.remove_object(1, 0x11);
    t.reconcile(gsp.send());
    // 0x10 stayed at the default, so the global interval returns to it
    assert_eq!(gsp.sent.last(), Some(&(GPU, req(0x1, 500))));
}

#[test]
fn a_restarted_gsp_rm_is_linked_and_then_asked_for_the_union() {
    let mut t = table();
    let mut gsp = Gsp::new();
    // first boot: the init request only
    assert_eq!(t.link(GPU, gsp.send()), status::OK);
    assert_eq!(gsp.sent, [(GPU, req(0, 500))]);
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.alloc_poll(1, 0x10, 0x9, gsp.send()), status::OK);
    assert_eq!(
        t.request_poll_interval(1, 0x10, 100, gsp.send()),
        status::OK
    );
    // a freed object whose update could not be sent (GSP-RM down) ...
    assert_eq!(t.add_object(GPU, 1, 0x11), status::OK);
    assert_eq!(t.alloc_poll(1, 0x11, 0x30, gsp.send()), status::OK);
    t.remove_object(1, 0x11);
    gsp.reply = NvStatus(0x40);
    t.reconcile(gsp.send());
    gsp.reply = status::OK;
    gsp.sent.clear();
    // ... is not polled again by the next GSP-RM: init, then the live objects' union
    assert_eq!(t.link(GPU, gsp.send()), status::OK);
    assert_eq!(gsp.sent, [(GPU, req(0, 500)), (GPU, req(0x9, 100))]);
    // a failed init request is ignored as in the stock init path
    gsp.sent.clear();
    gsp.reply = NvStatus(0x40);
    assert_eq!(t.link(GPU, gsp.send()), NvStatus(0x40));
    assert_eq!(t.buffer(GPU).unwrap().last_mask, 0);
    // the refused union of the live objects stays pending: the next reconcile restores their polling
    assert!(t.needs_reconcile());
    gsp.reply = status::OK;
    gsp.sent.clear();
    t.reconcile(gsp.send());
    assert_eq!(gsp.sent, [(GPU, req(0x9, 100))]);
    assert!(!t.needs_reconcile());
    let b = t.take_buffer(GPU).unwrap();
    assert_eq!(b.pages, 0x1000);
    assert_eq!(t.buffer(GPU), None);
    assert_eq!(t.link(GPU, gsp.send()), status::NOT_SUPPORTED);
}

#[test]
fn a_retired_buffer_stays_out_of_every_release_path() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    let b = t.take_buffer(GPU).unwrap();
    // taken: no longer the GPU's buffer, so the last object mapping it may release it (GSP-RM stopped)
    assert!(!t.is_buffer(GPU, b.pages));
    // GSP-RM may still write it: retired, still seen as the buffer, while the GPU has none
    assert!(t.retire(GPU, b.pages));
    assert!(t.is_buffer(GPU, b.pages));
    assert!(!t.is_buffer(OTHER, b.pages));
    assert_eq!(t.buffer(GPU), None);
    // a new buffer of the same GPU is a separate one
    t.add_buffer(GPU, 0x2000, false).unwrap();
    assert!(t.is_buffer(GPU, 0x2000) && t.is_buffer(GPU, b.pages));
}

#[test]
fn a_buffer_retired_while_gsp_runs_is_never_unprotected() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    assert!(t.retire_buffer(GPU));
    assert_eq!(t.buffer(GPU), None);
    assert!(t.is_buffer(GPU, 0x1000));
    // nothing left to retire (the host allocator never runs out, so the no-room path is not reached here)
    assert!(!t.retire_buffer(GPU));
    assert!(t.is_buffer(GPU, 0x1000));
}

#[test]
fn an_unconfirmed_poll_request_is_sent_again_even_when_it_matches() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    let mut sent = std::vec::Vec::new();
    assert_eq!(
        t.request_data_poll(1, 0x10, 0x4, |_, r| {
            sent.push(r.mask);
            status::OK
        }),
        status::OK
    );
    // 0x8 may have reached GSP-RM without its answer: not a rejection, the object keeps 0x4, the state is unknown
    assert_eq!(
        t.request_data_poll(1, 0x10, 0x8, |_, r| {
            sent.push(r.mask);
            UNCONFIRMED
        }),
        UNCONFIRMED
    );
    // 0x4 again matches the object and last_mask, but GSP-RM may poll 0x8: it is sent
    assert_eq!(
        t.request_data_poll(1, 0x10, 0x4, |_, r| {
            sent.push(r.mask);
            status::OK
        }),
        status::OK
    );
    assert_eq!(sent, [0x4, 0x8, 0x4]);
    // confirmed: an equal request is answered without sending
    assert_eq!(
        t.request_data_poll(1, 0x10, 0x4, |_, _| panic!("sent")),
        status::OK
    );
}

#[test]
fn an_unconfirmed_allocation_leaves_a_pending_update() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.alloc_poll(1, 0x10, 0x4, |_, _| UNCONFIRMED), UNCONFIRMED);
    // the object is gone, but GSP-RM may poll 0x4: the GPU has an update pending without anyone's help
    assert_eq!(t.object_gpu(1, 0x10), None);
    assert!(t.needs_reconcile());
    let mut sent = std::vec::Vec::new();
    t.reconcile(|_, r| {
        sent.push(r.mask);
        status::OK
    });
    assert_eq!(sent, [0]);
    assert!(!t.needs_reconcile());
}

#[test]
fn a_failed_reconcile_stays_pending_for_a_few_tries() {
    let mut t: Table = Table::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.alloc_poll(1, 0x10, 0x4, |_, _| status::OK), status::OK);
    t.remove_object(1, 0x10);
    let mut tries = 0u8;
    while t.needs_reconcile() {
        t.reconcile(|_, _| {
            tries += 1;
            status::INVALID_STATE
        });
        assert!(tries <= RECONCILE_RETRIES);
    }
    assert_eq!(tries, RECONCILE_RETRIES);
    // GSP-RM still polls 0x4: the next request sends the union again
    assert_eq!(t.add_object(GPU, 2, 0x20), status::OK);
    let mut sent = std::vec::Vec::new();
    assert_eq!(
        t.request_data_poll(2, 0x20, 0x8, |_, r| {
            sent.push(r.mask);
            status::OK
        }),
        status::OK
    );
    assert_eq!(sent, [0x8]);
}

#[test]
fn a_dup_is_another_reference_to_the_same_object() {
    let mut t: Table = Table::new();
    let mut gsp = Gsp::new();
    t.add_buffer(GPU, 0x1000, false).unwrap();
    assert_eq!(t.add_object(GPU, 1, 0x10), status::OK);
    assert_eq!(t.add_alias(1, 0x10, 2, 0x20), status::OK);
    // the copy's controls act on the original's state
    assert_eq!(t.object_gpu(2, 0x20), Some(GPU));
    assert_eq!(t.request_data_poll(2, 0x20, 0x4, gsp.send()), status::OK);
    // the original goes: the copy carries the object on, nothing to reconcile
    t.remove_object(1, 0x10);
    assert_eq!(t.object_gpu(1, 0x10), None);
    assert_eq!(t.object_gpu(2, 0x20), Some(GPU));
    assert!(!t.needs_reconcile());
    // the last reference goes: the object leaves
    t.remove_object(2, 0x20);
    assert_eq!(t.object_gpu(2, 0x20), None);
    assert!(t.needs_reconcile());
    // a source that is no RUSD object needs no alias
    assert_eq!(t.add_alias(3, 0x30, 4, 0x40), status::OK);
    assert_eq!(t.object_gpu(4, 0x40), None);
}
