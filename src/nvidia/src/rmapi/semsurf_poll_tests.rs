//! Bounded differential check of semaphore-surface waiter polling (#1447), host tests only.
//!
//! Every trace drives three things in lockstep and compares them after each operation:
//! - the driver's own [`GpuClasses::poll_semsurf_waiters`] and its registration, cancellation and release paths,
//!   over mocked pages;
//! - [`Model`] with a scan of all slots: a second, list-based statement of the same delivery rules;
//! - [`Model`] behind [`Planner`], which visits only the waiters of the memory slots a notification named, and scans
//!   all slots whenever that might not be enough.
//!
//! Compared: all fields of the emitted waiters and their order, the waiter table by slot, and all bytes of the surfaces
//! (payload, threshold, maxSubmitted, and the unused ones). The slot a new waiter gets is copied from the driver's
//! table, not modelled.
//!
//! Not covered: kernel concurrency, GPU or DMA visibility, the fast waiter table of `gsp_route.rs`, callback queue
//! reservations, OS-event files, and whether any real provider reports every changed slot. That last one is an input
//! here (`Notice`), and `Planner` is not used by the driver.
//!
//! Run: `cargo test -p nv-rs-core --lib semsurf_poll_tests` (add `--release` for the optimized build).
use super::*;
use crate::rmapi::channel::NoEngine;
use crate::rmapi::memory::{MappingContext, OsMemory, OsToken};
use std::collections::{BTreeMap, BTreeSet};
use std::vec::Vec;

const MEMORIES: usize = 3;
/// Slots of each memory: more than the 16 thresholds one pass of the poll can update.
const SLOTS: usize = 20;
const BYTES: usize = SLOTS * SEMSURF_STRIDE as usize;
/// The 32-bit surface counts across a wrap of its payload.
const WRAP: u64 = 0xffff_fffe;
const CLIENT: u32 = 1;
const CALLBACK: u64 = 0xcafe_0000;
/// Fills the bytes of a slot that nothing may write: `+0x08..+0x10`, and `+0x04..+0x08` of a 32-bit payload.
const UNUSED: u8 = 0xa5;

fn token_of(memory: usize) -> OsToken {
    (memory + 1) as OsToken
}

fn memory_of(token: OsToken) -> usize {
    (token - 1) as usize
}

/// Pages of the surfaces. A busy memory refuses every read or write with `BUSY_RETRY`.
struct Pages {
    bytes: [[u8; BYTES]; MEMORIES],
    busy_read: [bool; MEMORIES],
    busy_write: [bool; MEMORIES],
}

impl Pages {
    fn load<const N: usize>(&self, pages: OsToken, offset: u64) -> Result<[u8; N], NvStatus> {
        let mem = memory_of(pages);
        if self.busy_read[mem] {
            return Err(status::BUSY_RETRY);
        }
        let at = offset as usize;
        Ok(self.bytes[mem][at..at + N].try_into().unwrap())
    }
}

impl OsMemory for Pages {
    fn kernel_read_u64_status(&mut self, _: u32, p: OsToken, at: u64) -> Result<u64, NvStatus> {
        self.load(p, at).map(u64::from_le_bytes)
    }
    fn kernel_read_u32_status(&mut self, _: u32, p: OsToken, at: u64) -> Result<u32, NvStatus> {
        self.load(p, at).map(u32::from_le_bytes)
    }
    fn kernel_write(&mut self, _: u32, p: OsToken, at: u64, bytes: &[u8]) -> NvStatus {
        let mem = memory_of(p);
        if self.busy_write[mem] {
            return status::BUSY_RETRY;
        }
        let at = at as usize;
        self.bytes[mem][at..at + bytes.len()].copy_from_slice(bytes);
        status::OK
    }
    fn kernel_cmpxchg_u64(
        &mut self,
        _: u32,
        p: OsToken,
        at: u64,
        expected: u64,
        desired: u64,
    ) -> Result<u64, NvStatus> {
        let mem = memory_of(p);
        if self.busy_write[mem] {
            return Err(status::BUSY_RETRY);
        }
        let at = at as usize;
        let prev = u64::from_le_bytes(self.bytes[mem][at..at + 8].try_into().unwrap());
        if prev == expected {
            self.bytes[mem][at..at + 8].copy_from_slice(&desired.to_le_bytes());
        }
        Ok(prev)
    }
    fn kernel_cmpxchg_u32(
        &mut self,
        _: u32,
        p: OsToken,
        at: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, NvStatus> {
        let mem = memory_of(p);
        if self.busy_write[mem] {
            return Err(status::BUSY_RETRY);
        }
        let at = at as usize;
        let prev = u32::from_le_bytes(self.bytes[mem][at..at + 4].try_into().unwrap());
        if prev == expected {
            self.bytes[mem][at..at + 4].copy_from_slice(&desired.to_le_bytes());
        }
        Ok(prev)
    }

    // Required by the trait; polling uses none of these.
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        unreachable!()
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {
        unreachable!("a surface release freed pages that another surface still pins")
    }
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        unreachable!()
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {
        unreachable!()
    }
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        unreachable!()
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {
        unreachable!()
    }
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        unreachable!()
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        unreachable!()
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        unreachable!()
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {
        unreachable!()
    }
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        unreachable!()
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        _: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        unreachable!()
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {
        unreachable!()
    }
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        unreachable!()
    }
    fn flush_gpu_cache(&mut self, _: u32) -> Result<(), NvStatus> {
        unreachable!()
    }
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        unreachable!()
    }
    fn unmap_video(&mut self, _: u32, _: u64) {
        unreachable!()
    }
}

#[derive(Clone, Copy)]
struct Surface {
    id: u32,
    memory: usize,
    wide: bool,
    monitored: bool,
}

/// The surfaces of a trace by position: one with thresholds, two over one memory, one with 32-bit payloads.
const MONITORED: usize = 0;
const PLAIN: usize = 1;
const ALIAS: usize = 2;
const NARROW: usize = 3;
const SURFACES: [(usize, bool, bool); 4] = [
    (0, true, true),
    (1, true, false),
    (1, true, false),
    (2, false, true),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiter {
    surface: u32,
    gpu: u32,
    index: u64,
    wait: u64,
    advance: u64,
    /// Unique in a trace: what an emission is recognized by, and the age of the waiter.
    tag: u64,
    callback: bool,
    satisfied: bool,
}

/// The client handle of surface `surface_id`.
fn handle_of(surface_id: u32) -> u32 {
    0x5000_0000 | surface_id
}

/// What the driver has to emit for the waiter `tag` of `gpu` on `surface_id`.
fn event_of(gpu: u32, surface_id: u32, tag: u64) -> FiredSemWaiter {
    FiredSemWaiter {
        gpu,
        client: CLIENT,
        handle: handle_of(surface_id),
        callback_fn: CALLBACK,
        callback_arg: tag,
        os_file: 0,
        status: status::OK,
    }
}

#[derive(Clone, Copy)]
struct Cell {
    payload: u64,
    threshold: u64,
    max: u64,
}

/// What a poll left behind that no later notification will name.
#[derive(Default)]
struct Outcome {
    fired: Vec<FiredSemWaiter>,
    visited: usize,
    debt: bool,
}

struct Model {
    surfaces: Vec<Surface>,
    waiters: BTreeMap<usize, Waiter>,
    pending_thresholds: BTreeSet<(usize, u64)>,
    cells: [[Cell; SLOTS]; MEMORIES],
    busy_read: [bool; MEMORIES],
    busy_write: [bool; MEMORIES],
}

impl Model {
    fn surface(&self, id: u32) -> Option<Surface> {
        self.surfaces.iter().find(|s| s.id == id).copied()
    }

    fn value(&self, s: Surface, index: u64) -> Option<u64> {
        let cell = self.cells[s.memory][index as usize];
        if self.busy_read[s.memory] {
            None
        } else if s.wide {
            Some(cell.payload)
        } else {
            // the last value up to maxSubmitted whose low half is the payload
            let behind = cell.max.wrapping_sub(cell.payload) & 0xffff_ffff;
            Some(cell.max.wrapping_sub(behind))
        }
    }

    fn store(&mut self, s: Surface, index: u64, value: u64) {
        let cell = &mut self.cells[s.memory][index as usize];
        if s.wide {
            cell.payload = value;
        } else {
            cell.max = cell.max.max(value);
            cell.payload = cell.payload >> 32 << 32 | value & 0xffff_ffff;
        }
    }

    /// Sets the threshold to the lowest wait left. False if the memory was busy.
    fn set_threshold(&mut self, s: Surface, index: u64) -> bool {
        if !s.monitored {
            return true;
        }
        let same = |w: &&Waiter| {
            self.surface(w.surface)
                .is_some_and(|ws| ws.memory == s.memory)
                && w.index == index
        };
        let lowest = self.waiters.values().filter(same).map(|w| w.wait).min();
        if self.busy_write[s.memory] {
            self.pending_thresholds.insert((s.memory, index));
            return false;
        }
        self.cells[s.memory][index as usize].threshold = lowest.unwrap_or(u64::MAX);
        self.pending_thresholds.remove(&(s.memory, index));
        true
    }

    fn flush_pending_thresholds(&mut self) {
        let pending: Vec<(usize, u64)> = self.pending_thresholds.iter().copied().collect();
        for (memory, index) in pending {
            let Some(s) = self
                .surfaces
                .iter()
                .find(|s| s.memory == memory && s.monitored)
                .copied()
            else {
                self.pending_thresholds.remove(&(memory, index));
                continue;
            };
            self.set_threshold(s, index);
        }
    }

    /// Delivers in `(wait_val, tag, slot)` order per `(memory, index)` group what is ready
    /// among `only`, or among all waiters.
    fn poll(&mut self, gpu: Option<u32>, room: usize, only: Option<&BTreeSet<usize>>) -> Outcome {
        self.flush_pending_thresholds();
        let mut end = Outcome::default();
        let mut advanced_passes = 0;
        let mut selected: BTreeSet<usize> = BTreeSet::new();
        loop {
            let slots: Vec<usize> = match only {
                Some(only) => only.iter().copied().collect(),
                None => self.waiters.keys().copied().collect(),
            };
            let mut touched: Vec<(Surface, u64)> = Vec::new();
            let (mut advanced, mut too_many) = (false, false);
            let mut visited: BTreeSet<usize> = BTreeSet::new();
            end.debt = false;
            for anchor in &slots {
                if end.fired.len() >= room || too_many {
                    break;
                }
                if !visited.insert(*anchor) {
                    continue;
                }
                let Some(&aw) = self.waiters.get(anchor) else {
                    continue;
                };
                let Some(anchor_s) = self.surface(aw.surface) else {
                    self.waiters.remove(anchor);
                    continue;
                };
                let mut group = std::vec![*anchor];
                let mut group_matches = selected.contains(anchor) || gpu.is_none_or(|g| g == 0);
                for &other in &slots {
                    if other <= *anchor || visited.contains(&other) {
                        continue;
                    }
                    let Some(&ow) = self.waiters.get(&other) else {
                        continue;
                    };
                    if ow.index != aw.index {
                        continue;
                    }
                    let Some(os) = self.surface(ow.surface) else {
                        self.waiters.remove(&other);
                        visited.insert(other);
                        continue;
                    };
                    if os.memory != anchor_s.memory {
                        continue;
                    }
                    visited.insert(other);
                    group.push(other);
                    if !group_matches {
                        group_matches = selected.contains(&other) || gpu.is_none_or(|g| g == 0);
                    }
                }
                end.visited += group.len();
                if !group_matches {
                    end.debt = true;
                    continue;
                }
                for &slot in &group {
                    selected.insert(slot);
                }
                let Some(cur) = self.value(anchor_s, aw.index) else {
                    end.debt = true;
                    continue;
                };
                for &slot in &group {
                    if let Some(w) = self.waiters.get_mut(&slot)
                        && cur >= w.wait
                    {
                        w.satisfied = true;
                    }
                }
                let mut ready: BTreeSet<usize> = group
                    .iter()
                    .copied()
                    .filter(|slot| self.waiters.get(slot).is_some_and(|w| w.satisfied))
                    .collect();
                while let Some(slot) = ready
                    .iter()
                    .filter_map(|&idx| self.waiters.get(&idx).map(|w| (w.wait, w.tag, idx)))
                    .min()
                    .map(|(_, _, idx)| idx)
                {
                    ready.remove(&slot);
                    if end.fired.len() >= room {
                        break;
                    }
                    let Some(&w) = self.waiters.get(&slot) else {
                        continue;
                    };
                    let Some(s) = self.surface(w.surface) else {
                        self.waiters.remove(&slot);
                        continue;
                    };
                    let new_dirty =
                        s.monitored && !touched.iter().any(|(t, i)| (t.id, *i) == (s.id, w.index));
                    if new_dirty && touched.len() == 16 {
                        too_many = true;
                        break;
                    }
                    if w.advance != 0 {
                        if self.busy_write[s.memory] {
                            end.debt = true;
                            break;
                        }
                        self.store(s, w.index, w.advance);
                        advanced = true;
                        for &gslot in &group {
                            if let Some(gw) = self.waiters.get_mut(&gslot)
                                && w.advance >= gw.wait
                            {
                                gw.satisfied = true;
                                if gslot != slot {
                                    ready.insert(gslot);
                                }
                            }
                        }
                    }
                    self.waiters.remove(&slot);
                    if new_dirty {
                        touched.push((s, w.index));
                    }
                    if w.callback {
                        end.fired.push(event_of(w.gpu, w.surface, w.tag));
                    }
                }
            }
            for (s, index) in touched {
                self.set_threshold(s, index);
            }
            if end.fired.len() >= room {
                end.debt = true;
                break;
            }
            if too_many {
                continue;
            }
            advanced_passes += 1;
            if !advanced {
                break;
            }
            if advanced_passes == 4 {
                end.debt = true;
                break;
            }
        }
        end.debt |= !self.pending_thresholds.is_empty();
        end
    }
}

/// How the provider reports a write to a memory slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Notice {
    Once,
    Twice,
    /// Lost, and the provider knows that something was.
    Lost,
}

/// The three rules that make a targeted poll safe. The negative controls turn off one each.
#[derive(Clone, Copy)]
struct Rules {
    /// A lost notification makes the coverage incomplete.
    admit_loss: bool,
    /// A changed slot is one of the memory, not of the surface it was reported for.
    by_memory: bool,
    /// Work that a poll left makes the next one a full scan.
    keep_debt: bool,
}

const SAFE: Rules = Rules {
    admit_loss: true,
    by_memory: true,
    keep_debt: true,
};

/// Chooses which waiters the next poll has to visit.
struct Planner {
    rules: Rules,
    changed: BTreeSet<(u32, u64)>,
    full: bool,
}

impl Planner {
    fn key(&self, s: Surface, index: u64) -> (u32, u64) {
        let owner = if self.rules.by_memory {
            s.memory as u32
        } else {
            s.id
        };
        (owner, index)
    }

    fn plan(&self, model: &Model) -> Option<BTreeSet<usize>> {
        let named = |w: &Waiter| {
            let s = model.surface(w.surface);
            s.is_some_and(|s| self.changed.contains(&self.key(s, w.index)))
        };
        let slots = model.waiters.iter().filter(|(_, w)| named(w));
        (!self.full).then(|| slots.map(|(&slot, _)| slot).collect())
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    /// surface, index, GPU, value, advance, whether it has a callback
    Register(usize, u64, u32, u64, u64, bool),
    /// surface, index, value
    Cancel(usize, u64, u64),
    /// surface the write is reported for, index, value
    Write(usize, u64, u64, Notice),
    /// GPU filter, room
    Poll(Option<u32>, usize),
    BusyRead(usize, bool),
    BusyWrite(usize, bool),
    /// Releases the alias and makes a new surface over the same memory.
    Recreate,
}

#[derive(Default)]
struct Counts {
    fired: usize,
    full: usize,
    targeted: usize,
    visited: usize,
    visited_by_scan: usize,
}

struct World {
    classes: GpuClasses<0>,
    pages: Pages,
    scan: Model,
    indexed: Model,
    planner: Planner,
    next_id: u32,
    next_tag: u64,
    counts: Counts,
}

impl World {
    fn new(rules: Rules) -> Self {
        let model = || {
            let cell = |monitored, payload| Cell {
                payload,
                threshold: if monitored { u64::MAX } else { 0 },
                max: 0,
            };
            Model {
                surfaces: Vec::new(),
                waiters: BTreeMap::new(),
                pending_thresholds: BTreeSet::new(),
                cells: [
                    [cell(true, 0); SLOTS],
                    [cell(false, 0); SLOTS],
                    [cell(true, u64::from_le_bytes([UNUSED; 8]) >> 32 << 32); SLOTS],
                ],
                busy_read: [false; MEMORIES],
                busy_write: [false; MEMORIES],
            }
        };
        let mut world = Self {
            classes: GpuClasses::new(),
            pages: Pages {
                bytes: [[0; BYTES]; MEMORIES],
                busy_read: [false; MEMORIES],
                busy_write: [false; MEMORIES],
            },
            scan: model(),
            indexed: model(),
            planner: Planner {
                rules,
                changed: BTreeSet::new(),
                full: false,
            },
            next_id: 1,
            next_tag: 1,
            counts: Counts::default(),
        };
        for (memory, bytes) in world.pages.bytes.iter_mut().enumerate() {
            for slot in bytes.chunks_mut(SEMSURF_STRIDE as usize) {
                slot[0x08..0x10].fill(UNUSED);
                if memory != SURFACES[PLAIN].0 {
                    slot[0x10..0x18].fill(0xff);
                }
                if memory == SURFACES[NARROW].0 {
                    slot[0x04..0x08].fill(UNUSED);
                }
            }
        }
        for position in 0..SURFACES.len() {
            world.create(position);
        }
        world
    }

    fn create(&mut self, position: usize) {
        let (memory, wide, monitored) = SURFACES[position];
        let id = self.next_id;
        self.next_id += 1;
        let sem_pin = 0x8000_0000 | id;
        let pin = memory::Object {
            client: 0,
            handle: sem_pin,
            gpu: 0,
            size: BYTES as u64,
            backing: memory::Backing::System {
                pages: token_of(memory),
                contiguous: true,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: true,
                shared: false,
                pte_kind: 0,
                spilled: false,
            },
            p2p: 0,
            device_read_only: false,
            duped: true,
        };
        assert!(self.classes.memory.insert(pin).is_ok());
        let entry = SemSurfEntry {
            id,
            memory_id: memory as u32 + 1,
            refcount: 1,
            gpu: 0,
            sem_pin,
            max_pin: if wide { 0 } else { sem_pin },
            payload_backing_tok: token_of(memory),
            same_as_sem: !wide,
            is_64bit: wide,
            monitored_fence: monitored,
        };
        assert!(self.classes.semsurfs.insert(entry).is_some());
        let surface = Surface {
            id,
            memory,
            wide,
            monitored,
        };
        for model in [&mut self.scan, &mut self.indexed] {
            if position < model.surfaces.len() {
                model.surfaces[position] = surface;
            } else {
                model.surfaces.push(surface);
            }
        }
    }

    fn register(&mut self, op: (usize, u64, u32, u64, u64, bool)) {
        let (position, index, gpu, wait, advance, callback) = op;
        let s = self.scan.surfaces[position];
        let tag = self.next_tag;
        self.next_tag += 1;
        let waiter = SemSurfWaiter {
            semsurf_id: s.id,
            gpu,
            client: CLIENT,
            handle: handle_of(s.id),
            index,
            wait_val: wait,
            new_val: advance,
            notify_handle: 0,
            callback_fn: if callback { CALLBACK } else { 0 },
            callback_arg: tag,
            os_record: 0,
            atomic_pinned: false,
            order: 0,
            satisfied: false,
        };
        let rec = self.classes.find_semsurf(s.id).unwrap();
        let slot = self
            .classes
            .add_semsurf_waiter(waiter)
            .expect("waiter registration succeeds");
        assert_eq!(
            self.classes
                .update_semsurf_threshold_or_defer(&rec, index, &mut self.pages),
            Ok(())
        );
        for model in [&mut self.scan, &mut self.indexed] {
            let new = Waiter {
                surface: s.id,
                gpu,
                index,
                wait,
                advance,
                tag,
                callback,
                satisfied: false,
            };
            assert!(model.waiters.insert(slot, new).is_none());
            let pending = !model.set_threshold(s, index);
            self.planner.full |= pending;
        }
        // its value may have been reached before
        self.planner.changed.insert(self.planner.key(s, index));
    }

    fn cancel(&mut self, position: usize, index: u64, wait: u64) {
        let s = self.scan.surfaces[position];
        let removed = self.classes.remove_semsurf_waiter(
            CLIENT,
            handle_of(s.id),
            index,
            wait,
            (0, Some(0)),
            &mut self.pages,
        );
        if removed {
            let rec = self.classes.find_semsurf(s.id).unwrap();
            self.classes
                .refresh_semsurf_threshold_after_removal(&rec, index, &mut self.pages);
        }
        for model in [&mut self.scan, &mut self.indexed] {
            let same = |w: &Waiter| (w.surface, w.index, w.wait) == (s.id, index, wait);
            let matching = model.waiters.iter().filter(|(_, w)| same(w));
            let oldest = matching.min_by_key(|(_, w)| w.tag).map(|(&slot, _)| slot);
            assert_eq!(oldest.is_some(), removed);
            if let Some(slot) = oldest {
                model.waiters.remove(&slot);
                model.set_threshold(s, index);
            }
        }
    }

    /// A write from outside the driver: it does not see the driver's refusals.
    fn write(&mut self, position: usize, index: u64, value: u64, notice: Notice) {
        let s = self.scan.surfaces[position];
        for model in [&mut self.scan, &mut self.indexed] {
            model.store(s, index, value);
        }
        let cell = self.scan.cells[s.memory][index as usize];
        let at = index as usize * SEMSURF_STRIDE as usize;
        let bytes = &mut self.pages.bytes[s.memory][at..];
        bytes[..8].copy_from_slice(&cell.payload.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&cell.max.to_le_bytes());
        let reports = match notice {
            Notice::Once => 1,
            Notice::Twice => 2,
            Notice::Lost => 0,
        };
        for _ in 0..reports {
            self.planner.changed.insert(self.planner.key(s, index));
        }
        self.planner.full |= notice == Notice::Lost && self.planner.rules.admit_loss;
    }

    fn poll(&mut self, gpu: Option<u32>, room: usize) -> bool {
        let mut out = [FiredSemWaiter::default(); 32];
        let count = self
            .classes
            .poll_semsurf_waiters(gpu, &mut self.pages, &mut out[..room]);
        let fired = &out[..count];

        let scan = self.scan.poll(gpu, room, None);
        assert_eq!(scan.fired, fired, "the full-scan model and the driver");

        let plan = self.planner.plan(&self.indexed);
        let indexed = self.indexed.poll(gpu, room, plan.as_ref());
        self.planner.changed.clear();
        self.planner.full = indexed.debt && self.planner.rules.keep_debt;
        if plan.is_some() {
            self.counts.targeted += 1;
            self.counts.visited += indexed.visited;
            self.counts.visited_by_scan += scan.visited;
        } else {
            self.counts.full += 1;
        }
        self.counts.fired += count;
        indexed.fired == fired
    }

    /// Whether a model has the driver's waiters and bytes.
    fn agrees(&self, model: &Model) -> bool {
        let table = self.classes.semsurf_waiters.iter().enumerate();
        let waiters = table.filter_map(|(slot, w)| {
            let w = (*w)?;
            // the same for all waiters, or given by the tag
            assert_eq!((w.client, w.handle), (CLIENT, handle_of(w.semsurf_id)));
            assert!(w.callback_fn == 0 || w.callback_fn == CALLBACK);
            assert_eq!((w.notify_handle, w.os_record), (0, 0));
            let waiter = Waiter {
                surface: w.semsurf_id,
                gpu: w.gpu,
                index: w.index,
                wait: w.wait_val,
                advance: w.new_val,
                tag: w.callback_arg,
                callback: w.callback_fn != 0,
                satisfied: w.satisfied,
            };
            Some((slot, waiter))
        });
        let cells = model.cells.iter().zip(&self.pages.bytes);
        waiters.eq(model.waiters.iter().map(|(&slot, &w)| (slot, w)))
            && cells.into_iter().all(|(cells, bytes)| {
                let slots = bytes.chunks(SEMSURF_STRIDE as usize);
                cells.iter().zip(slots).all(|(cell, slot)| {
                    slot[..8] == cell.payload.to_le_bytes()
                        && slot[0x08..0x10] == [UNUSED; 8]
                        && slot[0x10..0x18] == cell.threshold.to_le_bytes()
                        && slot[0x18..] == cell.max.to_le_bytes()
                })
            })
    }

    /// Performs `op`. The full-scan model must agree with the driver; returns whether the indexed one does.
    fn step(&mut self, op: Op) -> bool {
        let mut same = true;
        match op {
            Op::Register(s, index, gpu, wait, advance, callback) => {
                self.register((s, index, gpu, wait, advance, callback));
            }
            Op::Cancel(s, index, wait) => self.cancel(s, index, wait),
            Op::Write(s, index, value, notice) => self.write(s, index, value, notice),
            Op::Poll(gpu, room) => same = self.poll(gpu, room),
            Op::BusyRead(memory, busy) => {
                self.pages.busy_read[memory] = busy;
                self.scan.busy_read[memory] = busy;
                self.indexed.busy_read[memory] = busy;
            }
            Op::BusyWrite(memory, busy) => {
                self.pages.busy_write[memory] = busy;
                self.scan.busy_write[memory] = busy;
                self.indexed.busy_write[memory] = busy;
            }
            Op::Recreate => {
                let id = self.scan.surfaces[ALIAS].id;
                self.classes
                    .release_semsurf_ref(id, &mut self.pages, &mut NoEngine);
                for model in [&mut self.scan, &mut self.indexed] {
                    model.waiters.retain(|_, w| w.surface != id);
                }
                self.create(ALIAS);
            }
        }
        assert!(self.agrees(&self.scan), "the full-scan model after {op:?}");
        same && self.agrees(&self.indexed)
    }

    /// Runs a trace to its end, then polls with nothing busy until nothing more is delivered.
    /// Returns whether the indexed model agreed throughout.
    fn run(&mut self, trace: &[Op]) -> bool {
        let idle = (0..MEMORIES).flat_map(|m| [Op::BusyRead(m, false), Op::BusyWrite(m, false)]);
        for op in trace.iter().copied().chain(idle) {
            if !self.step(op) {
                return false;
            }
        }
        loop {
            let left = self.scan.waiters.len();
            if !self.step(Op::Poll(None, 32)) {
                return false;
            }
            if self.scan.waiters.len() == left {
                break;
            }
        }
        // whatever is left waits for a value that is not there yet
        self.scan.waiters.values().all(|w| {
            let s = self.scan.surface(w.surface).unwrap();
            self.scan.value(s, w.index).unwrap() < w.wait
        })
    }
}

#[test]
fn every_short_trace_agrees() {
    const LENGTH: u32 = 4;
    let ops = [
        Op::Register(MONITORED, 0, 0, 2, 3, true),
        Op::Register(MONITORED, 0, 1, 3, 0, true),
        Op::Register(PLAIN, 0, 0, 2, 4, true),
        Op::Register(ALIAS, 0, 0, 4, 0, true),
        Op::Cancel(MONITORED, 0, 3),
        Op::Write(MONITORED, 0, 2, Notice::Twice),
        Op::Write(MONITORED, 0, 0, Notice::Once),
        Op::Write(PLAIN, 0, 2, Notice::Once),
        Op::Write(PLAIN, 0, 4, Notice::Lost),
        Op::Poll(None, 8),
        Op::Poll(Some(0), 8),
        Op::Poll(None, 1),
        Op::BusyWrite(0, true),
        Op::Recreate,
    ];
    let mut fired = 0;
    for number in 0..ops.len().pow(LENGTH) {
        let digit = |place| ops[number / ops.len().pow(place) % ops.len()];
        let trace: Vec<Op> = (0..LENGTH).map(digit).collect();
        let mut world = World::new(SAFE);
        assert!(world.run(&trace), "{trace:?}");
        fired += world.counts.fired;
    }
    assert!(fired > 0);
}

#[test]
fn long_random_traces_agree() {
    let mut total = Counts::default();
    for seed in 1..=128u64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut below = |limit: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) % limit
        };
        let mut world = World::new(SAFE);
        let mut trace = Vec::new();
        for _ in 0..512 {
            let surface = below(4) as usize;
            let base = if surface == NARROW { WRAP } else { 0 };
            let index = below(3);
            let value = base + below(7);
            let op = match below(40) {
                0..=11 => {
                    let advance = [0, value + 1, value + 2][below(3) as usize];
                    let gpu = below(2) as u32;
                    Op::Register(surface, index, gpu, value, advance, below(4) != 0)
                }
                12 | 13 => Op::Cancel(surface, index, value),
                14..=23 => {
                    let notice = match below(16) {
                        0 => Notice::Lost,
                        1..=4 => Notice::Twice,
                        _ => Notice::Once,
                    };
                    Op::Write(surface, index, value, notice)
                }
                24..=35 => {
                    let gpu = [None, None, None, None, Some(0), Some(1)][below(6) as usize];
                    Op::Poll(gpu, [0, 1, 2, 8, 8, 8][below(6) as usize])
                }
                36 => Op::BusyRead(below(3) as usize, below(4) == 0),
                37 => Op::BusyWrite(below(3) as usize, below(4) == 0),
                _ => Op::Recreate,
            };
            trace.push(op);
        }
        assert!(world.run(&trace), "seed {seed}");
        total.fired += world.counts.fired;
        total.full += world.counts.full;
        total.targeted += world.counts.targeted;
        total.visited += world.counts.visited;
        total.visited_by_scan += world.counts.visited_by_scan;
    }
    std::println!(
        "{} fired, {} full scans, {} targeted polls that visited {} waiters instead of {}",
        total.fired,
        total.full,
        total.targeted,
        total.visited,
        total.visited_by_scan
    );
    // Neither way of polling may be missing from the traces, and the targeted one has to skip something.
    assert!(total.fired > 1000 && total.full > 1000 && total.targeted > 1000);
    assert!(total.visited < total.visited_by_scan);
}

/// More slots with thresholds become ready at once than a pass can update, and chains go deeper than four passes.
#[test]
fn threshold_overflow_and_the_pass_limit_agree() {
    let mut trace = Vec::new();
    for index in 0..SLOTS as u64 {
        trace.push(Op::Register(MONITORED, index, 0, 1, 0, true));
        trace.push(Op::Write(MONITORED, index, 1, Notice::Once));
    }
    trace.push(Op::Poll(None, 32));
    let mut world = World::new(SAFE);
    assert!(world.run(&trace));
    assert_eq!(world.counts.fired, SLOTS);

    // Each advance reaches the waiter in the slot before; PR #841 latches newly satisfied
    // waiters in the same group pass, delivering the entire 7-step chain in one poll.
    let chain = (1..=7).rev();
    let mut trace: Vec<Op> = chain
        .map(|value| Op::Register(PLAIN, 0, 0, value, value + 1, true))
        .collect();
    trace.push(Op::Write(PLAIN, 0, 1, Notice::Once));
    let mut world = World::new(SAFE);
    for op in trace {
        assert!(world.step(op));
    }
    assert!(world.step(Op::Poll(None, 32)));
    assert_eq!(world.counts.fired, 7);
    assert!(world.run(&[]));
    assert_eq!(world.counts.fired, 7);
}

/// A change of any byte of a slot is noticed.
#[test]
fn every_byte_of_a_slot_is_compared() {
    let mut world = World::new(SAFE);
    assert!(world.agrees(&world.scan));
    for memory in 0..MEMORIES {
        for at in 0..BYTES {
            world.pages.bytes[memory][at] ^= 1;
            assert!(!world.agrees(&world.scan), "byte {at:#x} of {memory}");
            world.pages.bytes[memory][at] ^= 1;
        }
    }
}

/// Each rule of the planner is needed: without it, a waiter that is ready stays in the table.
#[test]
fn without_any_one_rule_a_ready_waiter_is_missed() {
    let lost = [
        Op::Register(PLAIN, 0, 0, 2, 0, true),
        Op::Poll(None, 8),
        Op::Write(PLAIN, 0, 2, Notice::Lost),
        Op::Poll(None, 8),
    ];
    let aliased = [
        Op::Register(ALIAS, 0, 0, 2, 0, true),
        Op::Poll(None, 8),
        Op::Write(PLAIN, 0, 2, Notice::Once),
        Op::Poll(None, 8),
    ];
    let no_room = [
        Op::Register(PLAIN, 0, 0, 2, 0, true),
        Op::Register(PLAIN, 0, 0, 2, 0, true),
        Op::Write(PLAIN, 0, 2, Notice::Once),
        Op::Poll(None, 1),
        Op::Poll(None, 8),
    ];
    let other_gpu = [
        Op::Register(PLAIN, 0, 1, 2, 0, true),
        Op::Write(PLAIN, 0, 2, Notice::Once),
        Op::Poll(Some(1), 8),
        Op::Poll(None, 8),
    ];
    let busy = [
        Op::Register(PLAIN, 0, 0, 2, 0, true),
        Op::Write(PLAIN, 0, 2, Notice::Once),
        Op::BusyRead(1, true),
        Op::Poll(None, 8),
        Op::BusyRead(1, false),
        Op::Poll(None, 8),
    ];
    let admit_loss = Rules {
        admit_loss: false,
        ..SAFE
    };
    let by_memory = Rules {
        by_memory: false,
        ..SAFE
    };
    let keep_debt = Rules {
        keep_debt: false,
        ..SAFE
    };
    for (trace, broken) in [
        (&lost[..], admit_loss),
        (&aliased, by_memory),
        (&no_room, keep_debt),
        (&other_gpu, keep_debt),
        (&busy, keep_debt),
    ] {
        assert!(World::new(SAFE).run(trace), "{trace:?}");
        let mut world = World::new(broken);
        assert!(!world.run(trace), "{trace:?}");
        assert!(world.indexed.waiters.len() > world.scan.waiters.len());
    }
}
