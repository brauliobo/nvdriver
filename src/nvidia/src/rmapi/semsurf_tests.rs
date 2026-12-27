extern crate alloc;
extern crate std;
use super::gpu_tests::pr10_tests::{
    alloc_with, ga106, gv100_split, run_escape, TestEngine, TestOs,
};
use super::gpu_tests::{alloc, caller, device_block, root, v100, word, Node};
use super::{client::UserWrites, escape, gpu::*, node::Call, server::Caller, status};
use crate::rmapi::memory::{self, MappingContext, OsMemory, OsToken};
use alloc::vec;
use nv_rs_abi::NvStatus;
use std::{boxed::Box, vec::Vec};

macro_rules! forward_memory {
    ($($method:ident),+ $(,)?) => { $(forward_memory!(@method $method);)+ };
    (@method add_context) => {
        fn add_context(&mut self, c: &MappingContext) -> NvStatus {
            self.inner.add_context(c)
        }
    };
    (@method alloc_pages) => {
        fn alloc_pages(&mut self, g: u32, s: u64, a: u64, c: bool, ca: u32, n: i32) -> Result<OsToken, NvStatus> {
            self.inner.alloc_pages(g, s, a, c, ca, n)
        }
    };
    (@method check_atomic_backing) => {
        fn check_atomic_backing(&self, g: u32, p: OsToken, o: u64, l: u64) -> Result<(), NvStatus> {
            self.inner.check_atomic_backing(g, p, o, l)
        }
    };
    (@method flush_gpu_cache) => {
        fn flush_gpu_cache(&mut self, g: u32) -> Result<(), NvStatus> {
            self.inner.flush_gpu_cache(g)
        }
    };
    (@method free_pages) => {
        fn free_pages(&mut self, g: u32, p: OsToken, s: u64, c: bool, ca: u32) {
            self.inner.free_pages(g, p, s, c, ca);
        }
    };
    (@method kernel_cmpxchg_u32) => {
        fn kernel_cmpxchg_u32(&mut self, g: u32, p: OsToken, o: u64, e: u32, d: u32) -> Result<u32, NvStatus> {
            self.inner.kernel_cmpxchg_u32(g, p, o, e, d)
        }
    };
    (@method kernel_cmpxchg_u64) => {
        fn kernel_cmpxchg_u64(&mut self, g: u32, p: OsToken, o: u64, e: u64, d: u64) -> Result<u64, NvStatus> {
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
    };
    (@method kernel_map) => {
        fn kernel_map(&mut self, g: u32, p: OsToken, s: u64) -> Result<(), NvStatus> {
            self.inner.kernel_map(g, p, s)
        }
    };
    (@method kernel_read) => {
        fn kernel_read(&mut self, g: u32, p: OsToken, o: u64, b: &mut [u8]) -> NvStatus {
            self.inner.kernel_read(g, p, o, b)
        }
    };
    (@method kernel_read_u32_status) => {
        fn kernel_read_u32_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u32, NvStatus> {
            self.inner.kernel_read_u32_status(g, p, o)
        }
    };
    (@method kernel_read_u64) => {
        fn kernel_read_u64(&self, p: OsToken, o: u64) -> Option<u64> {
            self.inner.kernel_read_u64(p, o)
        }
    };
    (@method kernel_read_u64_status) => {
        fn kernel_read_u64_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u64, NvStatus> {
            self.inner.kernel_read_u64_status(g, p, o)
        }
    };
    (@method kernel_unmap) => {
        fn kernel_unmap(&mut self, g: u32, p: OsToken) {
            self.inner.kernel_unmap(g, p);
        }
    };
    (@method kernel_write) => {
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            self.inner.kernel_write(g, p, o, b)
        }
    };
    (@method lock_user_pages) => {
        fn lock_user_pages(&mut self, a: u64, l: u64, w: bool) -> Result<OsToken, NvStatus> {
            self.inner.lock_user_pages(a, l, w)
        }
    };
    (@method lookup_user_io) => {
        fn lookup_user_io(&mut self, a: u64, l: u64) -> NvStatus {
            self.inner.lookup_user_io(a, l)
        }
    };
    (@method map_video) => {
        fn map_video(&mut self, g: u32, o: u64, l: u64, f: i32) -> Result<u64, NvStatus> {
            self.inner.map_video(g, o, l, f)
        }
    };
    (@method match_offset) => {
        fn match_offset(&mut self, p: OsToken, a: u64) -> Option<u64> {
            self.inner.match_offset(p, a)
        }
    };
    (@method pin_atomic_backing) => {
        fn pin_atomic_backing(&mut self, g: u32, p: OsToken, o: u64, l: u64) -> Result<(), NvStatus> {
            self.inner.pin_atomic_backing(g, p, o, l)
        }
    };
    (@method post_os_event_file) => {
        fn post_os_event_file(&mut self, file: u64) {
            self.inner.post_os_event_file(file);
        }
    };
    (@method register_user_pages) => {
        fn register_user_pages(&mut self, g: u32, l: OsToken, s: u64, w: bool) -> Result<OsToken, NvStatus> {
            self.inner.register_user_pages(g, l, s, w)
        }
    };
    (@method reserve_page_tables) => {
        fn reserve_page_tables(&mut self, g: u32, a: u64, s: u64) -> NvStatus {
            self.inner.reserve_page_tables(g, a, s)
        }
    };
    (@method signal_event) => {
        fn signal_event(&mut self, notif_handle: u64) {
            self.inner.signal_event(notif_handle);
        }
    };
    (@method unlock_user_pages) => {
        fn unlock_user_pages(&mut self, p: OsToken, l: u64, w: bool) {
            self.inner.unlock_user_pages(p, l, w);
        }
    };
    (@method unmap_video) => {
        fn unmap_video(&mut self, g: u32, a: u64) {
            self.inner.unmap_video(g, a);
        }
    };
    (@method unpin_atomic_backing) => {
        fn unpin_atomic_backing(&mut self, g: u32, p: OsToken) {
            self.inner.unpin_atomic_backing(g, p);
        }
    };
    (@method unregister_user_pages) => {
        fn unregister_user_pages(&mut self, g: u32, p: OsToken, s: u64) {
            self.inner.unregister_user_pages(g, p, s);
        }
    };
    (@method user_map) => {
        fn user_map(&mut self, p: OsToken, o: u64, po: u32, l: u64, pr: u32) -> Result<u64, NvStatus> {
            self.inner.user_map(p, o, po, l, pr)
        }
    };
    (@method user_unmap) => {
        fn user_unmap(&mut self, p: OsToken, a: u64) {
            self.inner.user_unmap(p, a);
        }
    };
}

macro_rules! forward_page_memory {
    () => {
        forward_memory!(
            add_context,
            alloc_pages,
            flush_gpu_cache,
            free_pages,
            kernel_map,
            kernel_unmap,
            lock_user_pages,
            lookup_user_io,
            map_video,
            match_offset,
            register_user_pages,
            reserve_page_tables,
            unlock_user_pages,
            unmap_video,
            unregister_user_pages,
            user_map,
            user_unmap
        );
    };
}

macro_rules! typed_reads_from_u64 {
    ($($width:ident),+ $(,)?) => { $(typed_reads_from_u64!(@read $width);)+ };
    (@read u64) => {
        fn kernel_read_u64_status(&mut self, _: u32, pages: OsToken, offset: u64) -> Result<u64, NvStatus> {
            if offset & 7 != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            self.kernel_read_u64(pages, offset).ok_or(status::NOT_SUPPORTED)
        }
    };
    (@read u32) => {
        fn kernel_read_u32_status(&mut self, _: u32, pages: OsToken, offset: u64) -> Result<u32, NvStatus> {
            if offset & 3 != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            self.kernel_read_u64(pages, offset & !7)
                .map(|value| (value >> ((offset & 4) * 8)) as u32)
                .ok_or(status::NOT_SUPPORTED)
        }
    };
}

macro_rules! pin_via_backing_check {
    () => {
        fn pin_atomic_backing(
            &mut self,
            gpu: u32,
            pages: OsToken,
            offset: u64,
            len: u64,
        ) -> Result<(), NvStatus> {
            self.check_atomic_backing(gpu, pages, offset, len)
        }
    };
}

enum WriteOffsets {
    Exact(u64),
    Suffix(u64),
}

struct ThresholdWriteFault<'a> {
    inner: &'a mut TestOs,
    fail_token: OsToken,
    offsets: WriteOffsets,
    fail_status: NvStatus,
    cmpxchg_u32_status: Option<NvStatus>,
}

impl ThresholdWriteFault<'_> {
    fn fails_at(&self, pages: OsToken, offset: u64) -> bool {
        self.fail_status != status::OK
            && pages == self.fail_token
            && match self.offsets {
                WriteOffsets::Exact(failed_offset) => offset == failed_offset,
                WriteOffsets::Suffix(first_offset) => offset >= first_offset,
            }
    }
}

impl OsMemory for ThresholdWriteFault<'_> {
    forward_page_memory!();
    forward_memory!(
        check_atomic_backing,
        kernel_read,
        kernel_read_u64_status,
        kernel_read_u32_status,
        pin_atomic_backing,
        post_os_event_file,
        unpin_atomic_backing
    );

    fn schedule_semsurf_work(&mut self) {
        self.inner.schedule_semsurf_work();
    }

    fn kernel_write(&mut self, gpu: u32, pages: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
        self.inner.threshold_write_attempts.insert((pages, offset));
        if self.fails_at(pages, offset) {
            return self.fail_status;
        }
        self.inner.kernel_write(gpu, pages, offset, bytes)
    }

    fn kernel_cmpxchg_u64(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        expected: u64,
        desired: u64,
    ) -> Result<u64, NvStatus> {
        if self.fails_at(pages, offset) {
            self.inner.cas_attempts += 1;
            return Err(self.fail_status);
        }
        self.inner
            .kernel_cmpxchg_u64(gpu, pages, offset, expected, desired)
    }

    fn kernel_cmpxchg_u32(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, NvStatus> {
        if self.fails_at(pages, offset) {
            self.inner.cas_attempts += 1;
            return Err(self.cmpxchg_u32_status.unwrap_or(self.fail_status));
        }
        self.inner
            .kernel_cmpxchg_u32(gpu, pages, offset, expected, desired)
    }
}

struct SplitCasFault<'a> {
    inner: &'a mut TestOs,
    u64_cas_calls: u32,
    fail_payload_cas: bool,
    concurrent_raise_before_rollback: Option<(OsToken, u64, u64)>,
}
impl<'a> SplitCasFault<'a> {
    fn new(inner: &'a mut TestOs) -> Self {
        Self {
            inner,
            u64_cas_calls: 0,
            fail_payload_cas: true,
            concurrent_raise_before_rollback: None,
        }
    }
}

impl OsMemory for SplitCasFault<'_> {
    forward_page_memory!();
    forward_memory!(kernel_read, kernel_write, check_atomic_backing);
    typed_reads_from_u64!(u64, u32);
    pin_via_backing_check!();
    fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
        let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == pages)?;
        let off = offset as usize;
        Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
    }
    fn kernel_cmpxchg_u64(
        &mut self,
        g: u32,
        p: OsToken,
        o: u64,
        e: u64,
        d: u64,
    ) -> Result<u64, NvStatus> {
        self.u64_cas_calls += 1;
        if self.u64_cas_calls >= 2 {
            if let Some((rtok, roff, rval)) = self.concurrent_raise_before_rollback.take() {
                self.inner.write_u64(rtok, roff, rval);
            } else {
                return Err(status::INVALID_STATE);
            }
        }
        self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
    }
    fn kernel_cmpxchg_u32(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, NvStatus> {
        if self.fail_payload_cas {
            return Err(status::INVALID_STATE);
        }
        self.inner
            .kernel_cmpxchg_u32(gpu, pages, offset, expected, desired)
    }
}

fn sysmem_params(size: u64) -> [u8; memory::PARAMS] {
    let mut p = [0u8; memory::PARAMS];
    p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes()); // LOCATION_PCI
    p[64..72].copy_from_slice(&size.to_le_bytes());
    p
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ctrl_with_flags(
    node: &mut Node,
    os: &mut dyn OsMemory,
    eng: &mut dyn super::channel::Engine,
    who: Caller,
    client: u32,
    object: u32,
    cmd: u32,
    flags: u32,
    params: &mut [u8],
) -> u32 {
    let mut top = [0u8; 32];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&object.to_le_bytes());
    top[8..12].copy_from_slice(&cmd.to_le_bytes());
    top[12..16].copy_from_slice(&flags.to_le_bytes());
    if !params.is_empty() {
        top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    }
    run_escape(node, os, eng, who, escape::RM_CONTROL, &mut top, params)
}

pub(super) fn alloc_os_event_for(
    node: &mut Node,
    os: &mut TestOs,
    eng: &mut TestEngine,
    who: Caller,
    client: u32,
    fd: u32,
) -> u64 {
    let mut ev = [0u8; 16];
    ev[0..4].copy_from_slice(&client.to_le_bytes());
    ev[8..12].copy_from_slice(&fd.to_le_bytes());
    let mut writes = UserWrites::default();
    assert_eq!(
        node.execute_full(
            os,
            eng,
            &Call {
                caller: who,
                escape: crate::rmapi::event::ESC_ALLOC_OS_EVENT,
                control_node: true,
            },
            &mut ev,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(word(&ev, 12), 0);
    u64::from(fd)
}

fn free_os_event_for(
    node: &mut Node,
    os: &mut TestOs,
    eng: &mut TestEngine,
    who: Caller,
    client: u32,
    fd: u32,
) {
    let mut ev = [0u8; 16];
    ev[0..4].copy_from_slice(&client.to_le_bytes());
    ev[8..12].copy_from_slice(&fd.to_le_bytes());
    let mut writes = UserWrites::default();
    assert_eq!(
        node.execute_full(
            os,
            eng,
            &Call {
                caller: who,
                escape: crate::rmapi::event::ESC_FREE_OS_EVENT,
                control_node: true,
            },
            &mut ev,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(word(&ev, 12), 0);
}

fn free_handle(
    node: &mut Node,
    os: &mut dyn OsMemory,
    eng: &mut TestEngine,
    who: Caller,
    client: u32,
    parent: u32,
    handle: u32,
) -> u32 {
    let mut top = [0u8; 16];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&parent.to_le_bytes());
    top[8..12].copy_from_slice(&handle.to_le_bytes());
    run_escape(node, os, eng, who, escape::RM_FREE, &mut top, &mut [])
}

#[test]
fn sem_surf_construct_validation_pin_lifecycle_and_serialized_ref_memory_guard() {
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1101u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(101, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    // Allocate VRAM (0x3e/0x40), a 4 KiB sysmem, and an 8 KiB sysmem.
    let mut vid_p = [0u8; memory::PARAMS];
    vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
    vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            0x4001,
            memory::CLASS_VIDEO,
            &mut vid_p,
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            0x3e01,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x2000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            0x3e02,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );

    // Missing hSemaphoreMem -> OBJECT_NOT_FOUND.
    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        status::OBJECT_NOT_FOUND.0
    );

    // VRAM backing -> INVALID_ARGUMENT.
    da_p[0..4].copy_from_slice(&0x4001u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        status::INVALID_ARGUMENT.0
    );

    // On native 64-bit GPUs (Ampere+), ANY nonzero hMaxSubmittedMem — including h_max == h_sem
    // or a distinct handle — must be rejected with INVALID_PARAMETER BEFORE pinning either backing.
    da_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    for bad_max in [0xdead_beefu32, 0x4001, 0x3e02, 0x3e01] {
        da_p[4..8].copy_from_slice(&bad_max.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                0xda01,
                CLASS_SEMAPHORE_SURFACE,
                &mut da_p,
            ),
            status::INVALID_PARAMETER.0
        );
        assert!(node.classes.sem_surf(cl, 0xda01).is_none());
        assert!(node.classes.find_semsurf(1).is_none());
    }

    // Pre-Ampere split-mode GPU (semsurf_caps == 0) still validates hMaxSubmittedMem errors
    // (OBJECT_NOT_FOUND, INVALID_ARGUMENT on VRAM, BUFFER_TOO_SMALL).
    node.gpus.add(gv100_split(1, 0x0001_1011)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    da_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    da_p[4..8].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        status::OBJECT_NOT_FOUND.0
    );
    da_p[4..8].copy_from_slice(&0x4001u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        status::INVALID_ARGUMENT.0
    );
    da_p[4..8].copy_from_slice(&0x3e02u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        status::BUFFER_TOO_SMALL.0
    );

    // Valid 64-bit semaphore surface (hMaxSubmittedMem = 0).
    da_p[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        0
    );
    assert!(node.classes.sem_surf(cl, 0xda01).is_some());

    let entry = node.classes.find(cl, 0xda01).unwrap();
    let surface = node.classes.find_semsurf(entry.instance).unwrap();
    let slot_count = node.classes.semsurf_slot_count(&surface).unwrap();
    for index in [slot_count, u64::MAX] {
        let expected = status::INVALID_INDEX;
        assert_eq!(
            node.classes.set_semsurf_value(&surface, index, 1, &mut os),
            expected
        );
        assert_eq!(
            node.classes.set_semsurf_value(&surface, index, 1, &mut os),
            expected
        );
        assert_eq!(
            node.classes
                .pin_semsurf_atomic_backing(&surface, index, &mut os),
            Err(expected)
        );
        assert_eq!(
            node.classes.read_semsurf_value(&surface, index, &mut os),
            Err(expected)
        );
        for (cmd, size) in [(0x00da_0003, 32), (0x00da_0004, 16), (0x00da_0005, 24)] {
            let mut params = [0; 32];
            params[..8].copy_from_slice(&index.to_le_bytes());
            assert_eq!(
                ctrl_with_flags(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    0xda01,
                    cmd,
                    0,
                    &mut params[..size]
                ),
                expected.0
            );
        }
    }

    // 0x00da_0001 REF_MEMORY rejects CONTROL_FLAG_SERIALIZED with LIB_RM_VERSION_MISMATCH.
    let mut ref_p = [0u8; 8];
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0001,
            crate::rmapi::server::CONTROL_FLAG_SERIALIZED,
            &mut ref_p,
        ),
        status::LIB_RM_VERSION_MISMATCH.0
    );
    // Normal REF_MEMORY succeeds and returns a valid duplicated handle.
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0001,
            0,
            &mut ref_p,
        ),
        0
    );
    let ref_sem_h = word(&ref_p, 0);
    assert_ne!(ref_sem_h, 0);
    assert_eq!(word(&ref_p, 4), 0);

    // Free original 0x3e01 and ref_sem_h; backing must stay pinned by 0xda01 until 0xda01 is freed.
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, dev, 0x3e01),
        0
    );
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, dev, ref_sem_h),
        0
    );
    assert!(os.freed_pages.is_empty());
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, sub, 0xda01),
        0
    );
    assert!(node.classes.sem_surf(cl, 0xda01).is_none());
    assert_eq!(os.freed_pages.len(), 1);
}

#[test]
fn sem_surf_bind_unbind_channel_dup_and_fd_export_import() {
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1102u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who_a = caller(110, false, 1);
    let who_b = caller(111, false, 1);
    let mut os = TestOs::default();
    os.ctl_fds.push((7, 0xfd00_0007));
    let mut eng = TestEngine::active();

    let cl_a = root(&mut node, &who_a);
    let (st, dev_a) = alloc(&mut node, &who_a, cl_a, CLASS_DEVICE, &device_block(cl_a));
    assert_eq!(st, 0);
    let (st, sub_a) = alloc(&mut node, &who_a, dev_a, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            dev_a,
            0x3e01,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut super::channel::NoEngine,
            who_a,
            cl_a,
            sub_a,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p,
        ),
        0
    );

    // Mirror GSP channel group + Ampere channel so BIND_CHANNEL / UNBIND_CHANNEL work on GSP paths.
    assert_eq!(
        node.mirror_gsp_placeholder(&who_a, cl_a, dev_a, 0x6c01, 0xa06c),
        status::OK
    );
    assert_eq!(
        node.mirror_gsp_placeholder(&who_a, cl_a, 0x6c01, 0x6f01, 0xc76f),
        status::OK
    );

    // BIND_CHANNEL rejects non-channel handle and >8 notify indices.
    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&dev_a.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0002,
            0,
            &mut bind
        ),
        status::INVALID_OBJECT_HANDLE.0
    );
    bind[0..4].copy_from_slice(&0x6f01u32.to_le_bytes());
    bind[4..8].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0002,
            0,
            &mut bind
        ),
        status::INVALID_PARAMETER.0
    );

    // Bind notify indices [12, 13] -> registers (gpu_id, 12) and (gpu_id, 13) once.
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    bind[12..16].copy_from_slice(&13u32.to_le_bytes());
    for (cmd, count, expected) in [
        (0x00da_0002, 1u32, status::NOT_SUPPORTED),
        (0x00da_0002, 0, status::OK),
        (0x00da_0006, 0, status::OK),
    ] {
        bind[4..8].copy_from_slice(&count.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut super::channel::NoEngine,
                who_a,
                cl_a,
                0xda01,
                cmd,
                0,
                &mut bind,
            ),
            expected.0,
        );
    }
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0002,
            0,
            &mut bind
        ),
        0
    );
    assert_eq!(eng.semsurf_notify_regs, vec![(gpu_id, 12), (gpu_id, 13)]);
    assert!(eng.semsurf_notify_unregs.is_empty());

    // Second bind on the same channel returns INSERT_DUPLICATE_NAME without modifying the
    // stored binding or registering additional notify subscriptions (stock 580.178.04 parity).
    bind[12..16].copy_from_slice(&14u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0002,
            0,
            &mut bind
        ),
        status::INSERT_DUPLICATE_NAME.0
    );
    assert_eq!(eng.semsurf_notify_regs, vec![(gpu_id, 12), (gpu_id, 13)]);

    // First valid UNBIND_CHANNEL removes the FULL recorded binding [12, 13] regardless of
    // the request's indices (passing only [13]), unregistering BOTH 12 and 13!
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&13u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0006,
            0,
            &mut bind
        ),
        0
    );
    assert_eq!(eng.semsurf_notify_unregs, vec![(gpu_id, 12), (gpu_id, 13)]);

    // Second unbind on an already-unbound channel returns INVALID_OBJECT (stock parity).
    bind[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0006,
            0,
            &mut bind
        ),
        status::INVALID_OBJECT.0
    );

    // RM_DUP_OBJECT mirrors SemaphoreSurfaceEntry and pins backing.
    let mut dup_top = [0u8; 28];
    dup_top[0..4].copy_from_slice(&cl_a.to_le_bytes());
    dup_top[4..8].copy_from_slice(&sub_a.to_le_bytes());
    dup_top[8..12].copy_from_slice(&0xda02u32.to_le_bytes());
    dup_top[12..16].copy_from_slice(&cl_a.to_le_bytes());
    dup_top[16..20].copy_from_slice(&0xda01u32.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            escape::RM_DUP_OBJECT,
            &mut dup_top,
            &mut []
        ),
        0
    );
    assert!(node.classes.sem_surf(cl_a, 0xda02).is_some());

    // Stock `gpuresCopyConstruct` takes the GPU from the source for any parent, including
    // the client handle.
    let src_gpu = node.classes.find(cl_a, 0xda01).unwrap().gpu_id;
    assert_ne!(src_gpu, 0);
    assert_eq!(node.classes.find(cl_a, 0xda02).unwrap().gpu_id, src_gpu);
    let mut dup_client = dup_top;
    dup_client[4..8].copy_from_slice(&cl_a.to_le_bytes());
    dup_client[8..12].copy_from_slice(&0xda03u32.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            escape::RM_DUP_OBJECT,
            &mut dup_client,
            &mut []
        ),
        0
    );
    assert_eq!(node.classes.find(cl_a, 0xda03).unwrap().gpu_id, src_gpu);

    // Export 0xda01 to a POSIX FD, import into Client B, then close Client A:
    // Client B's imported surface must keep the backing pinned and record GPU dependency.
    let mut exp_p = [0u8; 24];
    exp_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // obj_type = 1
    exp_p[4..8].copy_from_slice(&dev_a.to_le_bytes());
    exp_p[12..16].copy_from_slice(&0xda01u32.to_le_bytes());
    exp_p[16..20].copy_from_slice(&7i32.to_le_bytes()); // fd = 7
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            cl_a,
            0x0000_3d05,
            0,
            &mut exp_p
        ),
        0
    );

    let cl_b = root(&mut node, &who_b);
    let (dev_b, sub_b) = (0x1002u32, 0x2002u32);
    let mut dev_b_p = device_block(cl_b);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            dev_b,
            CLASS_DEVICE,
            &mut dev_b_p,
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            dev_b,
            sub_b,
            CLASS_SUBDEVICE,
            &mut [0u8; 4],
        ),
        0
    );

    let mut imp_p = [0u8; 20];
    imp_p[0..4].copy_from_slice(&7i32.to_le_bytes());
    imp_p[4..8].copy_from_slice(&1u32.to_le_bytes());
    imp_p[12..16].copy_from_slice(&sub_b.to_le_bytes());
    imp_p[16..20].copy_from_slice(&0xdab1u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            0x0000_3d06,
            0,
            &mut imp_p
        ),
        0
    );
    assert!(node.classes.sem_surf(cl_b, 0xdab1).is_some());
    assert!(node.client_has_gpu_dependency(cl_b, gpu_id));
    let mut imp_client = imp_p;
    imp_client[12..16].copy_from_slice(&cl_b.to_le_bytes());
    imp_client[16..20].copy_from_slice(&0xdab2u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            0x0000_3d06,
            0,
            &mut imp_client
        ),
        0
    );
    assert_eq!(node.classes.find(cl_b, 0xdab2).unwrap().gpu_id, src_gpu);

    // Closing Client A + export FD still leaves backing pinned by Client B's imported 0xdab1.
    assert_eq!(node.close_full(&mut os, &mut eng, who_a.owner), 1);
    assert_eq!(node.close_full(&mut os, &mut eng, 0xfd00_0007), 0);
    assert!(os.freed_pages.is_empty());

    // Closing Client B releases the final pin and frees the sysmem pages.
    assert_eq!(node.close_full(&mut os, &mut eng, who_b.owner), 1);
    assert_eq!(os.freed_pages.len(), 1);
}

#[test]
fn sem_surf_waiter_signal_split_wrap_alias_chain_retry_and_event_callback() {
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1103u32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(120, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    // Two sysmem backings: tok 1 for 64-bit shared surface A+B, tok 2+3 for split 32-bit surface.
    for h in [0x3e01u32, 0x3e02, 0x3e03] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok1 = os.pages[0].0;
    let tok2 = os.pages[1].0;
    let tok3 = os.pages[2].0;

    // Allocate two alias 0x00da surfaces (0xda01, 0xda02) on tok1 (64-bit) + split surface 0xda03 (tok2, tok3).
    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda02,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p
        ),
        0
    );
    let mut split_p = [0u8; 16];
    split_p[0..4].copy_from_slice(&0x3e02u32.to_le_bytes());
    split_p[4..8].copy_from_slice(&0x3e03u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda03,
            CLASS_SEMAPHORE_SURFACE,
            &mut split_p
        ),
        0
    );

    // SET_VALUE writes both 5 and the lower value 4.
    let mut set_p = [0u8; 16];
    set_p[8..16].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0004,
            0,
            &mut set_p
        ),
        0
    );
    assert_eq!(os.read_u64(tok1, 0), 5);
    set_p[8..16].copy_from_slice(&4u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0004,
            0,
            &mut set_p
        ),
        status::OK.0
    );
    assert_eq!(os.read_u64(tok1, 0), 4);

    // Alias waiter chaining + OS event notification:
    // - waiter 1 on 0xda02: wait >= 10 -> write 20, notify ev1
    // - waiter 2 on 0xda01: wait >= 20 -> write 30, notify ev2
    // - waiter 3 on 0xda01: wait >= 25 (unregistered before signal)
    let fd1 = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 10);
    let fd2 = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 11);

    let mut reg = [0u8; 32];
    reg[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg[16..24].copy_from_slice(&20u64.to_le_bytes());
    reg[24..32].copy_from_slice(&fd1.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda02,
            0x00da_0003,
            0,
            &mut reg
        ),
        0
    );
    reg[8..16].copy_from_slice(&20u64.to_le_bytes());
    reg[16..24].copy_from_slice(&30u64.to_le_bytes());
    reg[24..32].copy_from_slice(&fd2.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0003,
            0,
            &mut reg
        ),
        0
    );
    reg[8..16].copy_from_slice(&25u64.to_le_bytes());
    reg[16..24].copy_from_slice(&0u64.to_le_bytes());
    reg[24..32].copy_from_slice(&fd2.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0003,
            0,
            &mut reg
        ),
        0
    );
    let mut unreg = [0u8; 24];
    unreg[8..16].copy_from_slice(&25u64.to_le_bytes());
    unreg[16..24].copy_from_slice(&fd2.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0005,
            0,
            &mut unreg
        ),
        0
    );

    // Signaling 0xda01 -> 10 fires alias waiter on 0xda02 (writes 20) which chains into 0xda01 (writes 30).
    set_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0004,
            0,
            &mut set_p
        ),
        0
    );
    assert_eq!(os.read_u64(tok1, 0), 30);
    assert_eq!(os.signaled_events, vec![fd1, fd2]);
    assert_eq!(os.posted_event_files, vec![who.owner, who.owner]);

    // GPU completion via semsurf_event_callback + retry without double-notify when write fails:
    os.signaled_events.clear();
    os.posted_event_files.clear();
    reg[8..16].copy_from_slice(&40u64.to_le_bytes());
    reg[16..24].copy_from_slice(&50u64.to_le_bytes());
    reg[24..32].copy_from_slice(&fd1.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda01,
            0x00da_0003,
            0,
            &mut reg
        ),
        0
    );
    // Simulate GPU advancing slot 0 to 40 directly in sysmem; fail the auto-update write once.
    // Notification must be withheld until the automatic advance succeeds.
    os.write_u64(tok1, 0, 40);
    os.fail_kernel_write = true;
    node.semsurf_event_callback(&mut os, gpu_id, 0);
    assert!(os.signaled_events.is_empty());
    assert!(os.posted_event_files.is_empty());
    assert_eq!(os.read_u64(tok1, 0), 40);

    // Retry with writes enabled: auto-update 50 is written and event is signaled exactly once.
    os.fail_kernel_write = false;
    node.semsurf_event_callback(&mut os, gpu_id, 0);
    assert_eq!(os.read_u64(tok1, 0), 50);
    assert_eq!(os.signaled_events, vec![fd1]);
    assert_eq!(os.posted_event_files, vec![who.owner]);
    // Subsequent callback does not double-signal.
    node.semsurf_event_callback(&mut os, gpu_id, 0);
    assert_eq!(os.signaled_events, vec![fd1]);
    assert_eq!(os.posted_event_files, vec![who.owner]);

    // Split 32-bit surface (0xda03) preserves upper 32 bits of maxSubmitted across wrap boundary.
    let high_val = 0x0000_0001_0000_0005u64;
    set_p[8..16].copy_from_slice(&high_val.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda03,
            0x00da_0004,
            0,
            &mut set_p
        ),
        0
    );
    assert_eq!(os.read_u64(tok2, 0) & 0xffff_ffff, 5);
    assert_eq!(os.read_u64(tok3, SEMSURF_MAX_SUBMITTED_OFF), high_val);
    // Simulate GPU counter at 0xffff_fffe while maxSubmitted is already 0x1_0000_0005:
    // read_semsurf_value_mut must compute 0x0_ffff_fffe (< 0x1_0000_0005) using saturating_sub.
    os.write_u64(tok2, 0, 0xffff_fffe);
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda03).unwrap().instance)
        .unwrap();
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut os),
        Ok(0xffff_fffe)
    );
}

#[test]
fn sem_surf_waiter_scoped_to_client_os_event_and_ignores_freed_event() {
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1104u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who_a = caller(130, false, 1);
    let who_b = caller(131, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl_a = root(&mut node, &who_a);
    let (st, dev_a) = alloc(&mut node, &who_a, cl_a, CLASS_DEVICE, &device_block(cl_a));
    assert_eq!(st, 0);
    let (st, sub_a) = alloc(&mut node, &who_a, dev_a, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            dev_a,
            0x3e01,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p
        ),
        0
    );

    let fd_a = alloc_os_event_for(&mut node, &mut os, &mut eng, who_a, cl_a, 42);
    let mut ev_obj_p = [0u8; 24];
    ev_obj_p[0..4].copy_from_slice(&cl_a.to_le_bytes());
    ev_obj_p[4..8].copy_from_slice(&sub_a.to_le_bytes());
    ev_obj_p[8..12].copy_from_slice(&0x79u32.to_le_bytes());
    ev_obj_p[12..16].copy_from_slice(&(12u32 | 0x0800_0000).to_le_bytes());
    ev_obj_p[16..24].copy_from_slice(&42u64.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0x7901,
            0x79,
            &mut ev_obj_p
        ),
        0
    );

    let cl_b = root(&mut node, &who_b);
    let (dev_b, sub_b) = (0x1002u32, 0x2002u32);
    let mut dev_b_p = device_block(cl_b);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            dev_b,
            CLASS_DEVICE,
            &mut dev_b_p,
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            dev_b,
            sub_b,
            CLASS_SUBDEVICE,
            &mut [0u8; 4],
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            dev_b,
            0x3e02,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    da_p[0..4].copy_from_slice(&0x3e02u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            sub_b,
            0xda02,
            CLASS_SEMAPHORE_SURFACE,
            &mut da_p
        ),
        0
    );

    // Client B cannot register Client A's event fd or RM event handle.
    let mut wait_p = [0u8; 32];
    wait_p[8..16].copy_from_slice(&5u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&fd_a.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            0xda02,
            0x00da_0003,
            0,
            &mut wait_p
        ),
        status::OBJECT_NOT_FOUND.0
    );
    wait_p[24..32].copy_from_slice(&0x7901u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            0xda02,
            0x00da_0003,
            0,
            &mut wait_p
        ),
        status::OBJECT_NOT_FOUND.0
    );

    // Client A's RM event handle is invalid until an OS event uses that descriptor.
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut wait_p
        ),
        status::OBJECT_NOT_FOUND.0
    );
    let collision_file = Caller {
        owner: 0x501,
        ..who_a
    };
    alloc_os_event_for(&mut node, &mut os, &mut eng, collision_file, cl_a, 0x7901);
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut wait_p
        ),
        0
    );
    let mut set_p = [0u8; 16];
    set_p[8..16].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0004,
            0,
            &mut set_p
        ),
        0
    );
    assert_eq!(os.posted_event_files, vec![collision_file.owner]);

    // Freeing the OsEvent before completion must prevent posting a stale file handle.
    os.posted_event_files.clear();
    wait_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&fd_a.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut wait_p
        ),
        0
    );
    free_os_event_for(&mut node, &mut os, &mut eng, who_a, cl_a, 42);
    set_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0004,
            0,
            &mut set_p
        ),
        0
    );
    assert!(os.posted_event_files.is_empty());
}

#[test]
fn sem_surf_pr729_review_regressions_layout_atomic_threshold_fd_and_refs() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MONITORED_FENCE_OFF};

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1105u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who_a = caller(140, false, 3);
    let who_b = caller(141, false, 3);
    let mut os = TestOs::default();
    os.ctl_fds.push((7, 0xfd00_0007));
    let mut eng = TestEngine::active();

    let cl_a = root(&mut node, &who_a);
    let (st, dev_a) = alloc(&mut node, &who_a, cl_a, CLASS_DEVICE, &device_block(cl_a));
    assert_eq!(st, 0);
    let (st, sub_a) = alloc(&mut node, &who_a, dev_a, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e01u32, 0x3e02, 0x3e03, 0x3e04] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                cl_a,
                dev_a,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_alias64 = os.pages[0].0;
    let tok_thresh = os.pages[1].0;
    let tok_split_sem = os.pages[2].0;
    let tok_split_max = os.pages[3].0;

    // 1) Native 64-bit GPU (Ampere+): nonzero `h_max` (including `h_sem == h_max`) is
    //    rejected with INVALID_PARAMETER before pinning, while `h_max == 0` creates a
    //    64-bit slot layout at +0x00 across both Bound::control and Node::control paths.
    let mut alias64_p = [0u8; 16];
    alias64_p[0..4].copy_from_slice(&0x3e01u32.to_le_bytes());
    alias64_p[4..8].copy_from_slice(&0x3e01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut alias64_p,
        ),
        status::INVALID_PARAMETER.0
    );
    alias64_p[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0xda01,
            CLASS_SEMAPHORE_SURFACE,
            &mut alias64_p,
        ),
        0
    );
    let sem_entry = node.classes.sem_surf(cl_a, 0xda01).copied().unwrap();
    assert!(!sem_entry.same_as_sem && sem_entry.is_64bit);
    let hi_val = 0x0000_0001_0000_0005u64;
    // Register waiter for 0x1_0000_0005 through Node::control (semsurf_waiters),
    // then write 0x1_0000_0005 via SET_VALUE and verify 64-bit slot layout + satisfaction!
    let fd_ev = alloc_os_event_for(&mut node, &mut os, &mut eng, who_a, cl_a, 50);
    let mut reg_hi = [0u8; 32];
    reg_hi[8..16].copy_from_slice(&hi_val.to_le_bytes());
    reg_hi[24..32].copy_from_slice(&fd_ev.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut reg_hi,
        ),
        0
    );
    let mut set_hi = [0u8; 16];
    set_hi[8..16].copy_from_slice(&hi_val.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0004,
            0,
            &mut set_hi,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_alias64, 0), hi_val);
    let rec_alias = node
        .classes
        .find_semsurf(node.classes.find(cl_a, 0xda01).unwrap().instance)
        .unwrap();
    assert_eq!(
        node.classes.read_semsurf_value(&rec_alias, 0, &mut os),
        Ok(hi_val)
    );
    assert_eq!(os.posted_event_files, vec![who_a.owner]);
    assert!(!node.classes.has_semsurf_waiters());

    // 2) Transient auto-write failure in service_user_semsurf_waiters withholds OS event
    // notification until retry succeeds; poll_semsurf_waiters then completes the write and
    // emits the completion event exactly once.
    os.posted_event_files.clear();
    let w_val = hi_val + 10;
    let w_new = hi_val + 20;
    let mut reg_retry = [0u8; 32];
    reg_retry[8..16].copy_from_slice(&w_val.to_le_bytes());
    reg_retry[16..24].copy_from_slice(&w_new.to_le_bytes());
    reg_retry[24..32].copy_from_slice(&fd_ev.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut reg_retry,
        ),
        0
    );
    os.write_u64(tok_alias64, 0, w_val);
    os.fail_kernel_write = true;
    node.classes
        .service_user_semsurf_waiters(Some(rec_alias.id), Some(0), None, &mut os);
    assert!(os.posted_event_files.is_empty());
    assert_eq!(os.read_u64(tok_alias64, 0), w_val);
    assert!(node.classes.has_semsurf_waiters());
    os.fail_kernel_write = false;
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        1
    );
    assert_eq!(fired[0].os_file, who_a.owner);
    assert_eq!(os.read_u64(tok_alias64, 0), w_new);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert_eq!(
        os.read_u64(tok_alias64, SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );

    // 3) A GPU release that advances the slot past a waiter's `new_value` between the read and
    // the store is overwritten, as stock `_semsurfSetValue` (`_nv016021rm`) stores the payload
    // unconditionally and leaves monotonic ordering to the client.
    // (a) 64-bit path (`service_user_semsurf_waiters`)
    let cur_slot = w_new;
    let wait_t = cur_slot + 10;
    let new_t = cur_slot + 20;
    let race_t = cur_slot + 35;
    let mut reg_ctrl = [0u8; 32];
    reg_ctrl[8..16].copy_from_slice(&wait_t.to_le_bytes());
    reg_ctrl[16..24].copy_from_slice(&new_t.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda01,
            0x00da_0003,
            0,
            &mut reg_ctrl,
        ),
        0
    );
    os.write_u64(tok_alias64, 0, wait_t);
    os.race_before_cmpxchg_u64 = Some((tok_alias64, 0, race_t));
    node.semsurf_event_callback(&mut os, gpu_id, 0);
    assert!(os.race_before_cmpxchg_u64.is_none());
    assert_eq!(os.read_u64(tok_alias64, 0), new_t);
    // (b) Split 32-bit surface (`service_user_semsurf_waiters`) on a pre-Ampere split-mode GPU.
    node.gpus.add(gv100_split(1, 0x0001_1051)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl_a);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who_a, cl_a, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who_a, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut split_p = [0u8; 16];
    split_p[0..4].copy_from_slice(&0x3e03u32.to_le_bytes());
    split_p[4..8].copy_from_slice(&0x3e04u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_split,
            0xda05,
            CLASS_SEMAPHORE_SURFACE,
            &mut split_p,
        ),
        0
    );
    let mut reg_split = [0u8; 32];
    reg_split[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg_split[16..24].copy_from_slice(&20u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda05,
            0x00da_0003,
            0,
            &mut reg_split,
        ),
        0
    );
    os.write_u64(tok_split_sem, 0, 10);
    os.write_u64(tok_split_max, SEMSURF_MAX_SUBMITTED_OFF, 30);
    os.race_before_cmpxchg_u32 = Some((tok_split_sem, 0, 30));
    node.semsurf_event_callback(&mut os, 0x0001_1051, 0);
    assert!(os.race_before_cmpxchg_u32.is_none());
    assert_eq!(os.read_u64(tok_split_sem, 0) & 0xffff_ffff, 20);
    assert_eq!(os.read_u64(tok_split_max, SEMSURF_MAX_SUBMITTED_OFF), 30);

    // 4) PRRT_kwDOV-kH5s7AZKJx: Independent surfaces sharing backing X preserve minimum
    // monitored-fence threshold across construction and completion.
    let mut thr_p = [0u8; 16];
    thr_p[0..4].copy_from_slice(&0x3e02u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0xda10,
            CLASS_SEMAPHORE_SURFACE,
            &mut thr_p,
        ),
        0
    );
    assert_eq!(
        os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );
    let mut reg_a = [0u8; 32];
    reg_a[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda10,
            0x00da_0003,
            0,
            &mut reg_a,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF), 10);
    // Constructing surface B on the same backing must NOT overwrite slot 0 threshold to u64::MAX.
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            sub_a,
            0xda11,
            CLASS_SEMAPHORE_SURFACE,
            &mut thr_p,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF), 10);
    // Waiter on B at 5 lowers threshold to 5; completing B's waiter must restore threshold to 10 (A's waiter).
    let mut reg_b = [0u8; 32];
    reg_b[8..16].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda11,
            0x00da_0003,
            0,
            &mut reg_b,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF), 5);
    let mut set_5 = [0u8; 16];
    set_5[8..16].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda11,
            0x00da_0004,
            0,
            &mut set_5,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF), 10);
    let mut set_10 = [0u8; 16];
    set_10[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            0xda10,
            0x00da_0004,
            0,
            &mut set_10,
        ),
        0
    );
    assert_eq!(
        os.read_u64(tok_thresh, SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );

    // 5) PRRT_kwDOV-kH5s7AZKJ0: Same-client descriptor (`fd`) match takes priority over serial match.
    let who_c = caller(142, false, 1);
    let cl_c = root(&mut node, &who_c);
    let (dev_c, sub_c) = (0x1003u32, 0x2003u32);
    let mut dev_c_p = device_block(cl_c);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            cl_c,
            dev_c,
            CLASS_DEVICE,
            &mut dev_c_p,
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            dev_c,
            sub_c,
            CLASS_SUBDEVICE,
            &mut [0u8; 4],
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            dev_c,
            0x3ec1,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let mut dac_p = [0u8; 16];
    dac_p[0..4].copy_from_slice(&0x3ec1u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            sub_c,
            0xdac1,
            CLASS_SEMAPHORE_SURFACE,
            &mut dac_p,
        ),
        0
    );
    // Create 3 OS event records for `cl_c` with distinct file tokens:
    // record 0: (serial=s1, fd=40, file=0x501)
    // record 1: (serial=s2, fd=41, file=0x502)
    // record 2: (serial=s3, fd=s2 as u32, file=0x503)
    let f1 = Caller {
        owner: 0x501,
        ..who_c
    };
    let f2 = Caller {
        owner: 0x502,
        ..who_c
    };
    let f3 = Caller {
        owner: 0x503,
        ..who_c
    };
    alloc_os_event_for(&mut node, &mut os, &mut eng, f1, cl_c, 40);
    alloc_os_event_for(&mut node, &mut os, &mut eng, f2, cl_c, 41);
    let s1 = node.classes.events.record(cl_c, 40).unwrap().serial;
    let s2 = node.classes.events.record(cl_c, 41).unwrap().serial;
    let _s3 = alloc_os_event_for(&mut node, &mut os, &mut eng, f3, cl_c, s2 as u32);
    // The fd selects file 0x503 even though file 0x502 has the same serial.
    os.posted_event_files.clear();
    let mut reg_fd = [0u8; 32];
    reg_fd[8..16].copy_from_slice(&3u64.to_le_bytes());
    reg_fd[24..32].copy_from_slice(&s2.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            0xdac1,
            0x00da_0003,
            0,
            &mut reg_fd,
        ),
        0
    );
    // A serial with no matching fd cannot register or unregister a waiter.
    let mut reg_ser = [0u8; 32];
    reg_ser[8..16].copy_from_slice(&4u64.to_le_bytes());
    reg_ser[24..32].copy_from_slice(&s1.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            0xdac1,
            0x00da_0003,
            0,
            &mut reg_ser,
        ),
        status::OBJECT_NOT_FOUND.0
    );
    let mut unregister = [0u8; 24];
    unregister[8..16].copy_from_slice(&3u64.to_le_bytes());
    unregister[16..24].copy_from_slice(&s1.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            0xdac1,
            0x00da_0005,
            0,
            &mut unregister
        ),
        status::OBJECT_NOT_FOUND.0
    );
    let mut set_3 = [0u8; 16];
    set_3[8..16].copy_from_slice(&3u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            0xdac1,
            0x00da_0004,
            0,
            &mut set_3,
        ),
        0
    );
    assert_eq!(os.posted_event_files, vec![0x503]);
    let mut set_4 = [0u8; 16];
    set_4[8..16].copy_from_slice(&4u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_c,
            cl_c,
            0xdac1,
            0x00da_0004,
            0,
            &mut set_4,
        ),
        0
    );
    assert_eq!(os.posted_event_files, vec![0x503]);

    // 6) PRRT_kwDOV-kH5s7AZKJy & PRRT_kwDOV-kH5s7AZKJ6:
    // Failed dup_object / import_slot must preserve source SemSurfEntry refcount;
    // export holds a semsurfs reference across source free -> import -> waiter -> release.
    let src_id = node.classes.find(cl_a, 0xda10).unwrap().instance;
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 1);
    node.classes.fail_sem_surf_copy = true;
    let mut dup_top = [0u8; 28];
    dup_top[0..4].copy_from_slice(&cl_a.to_le_bytes());
    dup_top[4..8].copy_from_slice(&sub_a.to_le_bytes());
    dup_top[8..12].copy_from_slice(&0xda99u32.to_le_bytes());
    dup_top[12..16].copy_from_slice(&cl_a.to_le_bytes());
    dup_top[16..20].copy_from_slice(&0xda10u32.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            escape::RM_DUP_OBJECT,
            &mut dup_top,
            &mut [],
        ),
        status::INSUFFICIENT_RESOURCES.0
    );
    node.classes.fail_sem_surf_copy = false;
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 1);

    // Export 0xda10 to FD 7 (refcount 1 -> 2), overwrite same export slot with 0xda10
    // (acquires new ref before releasing old ref -> stays 2), then fail import -> stays 2.
    let mut exp_p = [0u8; 24];
    exp_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    exp_p[4..8].copy_from_slice(&dev_a.to_le_bytes());
    exp_p[12..16].copy_from_slice(&0xda10u32.to_le_bytes());
    exp_p[16..20].copy_from_slice(&7i32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            cl_a,
            0x0000_3d05,
            0,
            &mut exp_p,
        ),
        0
    );
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 2);
    // Re-exporting the same surface into the same export slot via 0x3d0b acquires the new
    // reference before releasing the replaced export and preserves refcount == 2.
    let mut exp_multi = [0u8; 2128];
    exp_multi[0..4].copy_from_slice(&7i32.to_le_bytes());
    exp_multi[4..8].copy_from_slice(&dev_a.to_le_bytes());
    exp_multi[8..10].copy_from_slice(&1u16.to_le_bytes());
    exp_multi[0x4c..0x50].copy_from_slice(&0xda10u32.to_le_bytes());
    exp_multi[0x84c..0x84e].copy_from_slice(&1u16.to_le_bytes());
    exp_multi[0x84e..0x850].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_a,
            cl_a,
            cl_a,
            0x0000_3d0b,
            0,
            &mut exp_multi,
        ),
        0
    );
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 2);

    let cl_b = root(&mut node, &who_b);
    let (dev_b, sub_b) = (0x1002u32, 0x2002u32);
    let mut dev_b_p = device_block(cl_b);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            dev_b,
            CLASS_DEVICE,
            &mut dev_b_p,
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            dev_b,
            sub_b,
            CLASS_SUBDEVICE,
            &mut [0u8; 4],
        ),
        0
    );
    let mut imp_p = [0u8; 20];
    imp_p[0..4].copy_from_slice(&7i32.to_le_bytes());
    imp_p[4..8].copy_from_slice(&1u32.to_le_bytes());
    imp_p[12..16].copy_from_slice(&sub_b.to_le_bytes());
    imp_p[16..20].copy_from_slice(&0xdab1u32.to_le_bytes());
    node.classes.fail_sem_surf_copy = true;
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            0x0000_3d06,
            0,
            &mut imp_p,
        ),
        status::INSUFFICIENT_RESOURCES.0
    );
    node.classes.fail_sem_surf_copy = false;
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 2);

    // Free source handle 0xda10 (and close Client A) BEFORE importing into Client B!
    // Export FD 7 keeps `src_id` alive (refcount == 1) so later import + waiter succeed!
    assert_eq!(node.close_full(&mut os, &mut eng, who_a.owner), 1);
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 1);
    assert!(!os.freed_pages.contains(&tok_thresh));

    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            cl_b,
            0x0000_3d06,
            0,
            &mut imp_p,
        ),
        0
    );
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 2);
    let fd_b = alloc_os_event_for(&mut node, &mut os, &mut eng, who_b, cl_b, 60);
    os.posted_event_files.clear();
    let mut reg_imp = [0u8; 32];
    reg_imp[8..16].copy_from_slice(&20u64.to_le_bytes());
    reg_imp[16..24].copy_from_slice(&25u64.to_le_bytes());
    reg_imp[24..32].copy_from_slice(&fd_b.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            0xdab1,
            0x00da_0003,
            0,
            &mut reg_imp,
        ),
        0
    );
    let mut set_20 = [0u8; 16];
    set_20[8..16].copy_from_slice(&20u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who_b,
            cl_b,
            0xdab1,
            0x00da_0004,
            0,
            &mut set_20,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_thresh, 0), 25);
    assert_eq!(os.posted_event_files, vec![who_b.owner]);

    // Closing Client B drops refcount 2 -> 1 (export FD 7 still holds record + backing).
    assert_eq!(node.close_full(&mut os, &mut eng, who_b.owner), 1);
    assert_eq!(node.classes.find_semsurf(src_id).unwrap().refcount, 1);
    assert!(!os.freed_pages.contains(&tok_thresh));

    // Closing export FD 7 drops final reference (1 -> 0) and frees the backing memory.
    assert_eq!(node.close_full(&mut os, &mut eng, 0xfd00_0007), 0);
    assert!(node.classes.find_semsurf(src_id).is_none());
    assert!(os.freed_pages.contains(&tok_thresh));
}

#[test]
fn sem_surf_round2_default_cas_auto_notify_shared_layout_and_atomic_set_value() {
    use super::gpu::{SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE};
    use super::memory::{NoOs, OsMemory};

    // 1) Default OsMemory::kernel_cmpxchg_{u64,u32} must return NOT_SUPPORTED.
    assert_eq!(
        NoOs.kernel_cmpxchg_u64(0, 1, 0, 0, 1),
        Err(status::NOT_SUPPORTED)
    );
    assert_eq!(
        NoOs.kernel_cmpxchg_u32(0, 1, 0, 0, 1),
        Err(status::NOT_SUPPORTED)
    );

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1106u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(150, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e10u32, 0x3e11, 0x3e12, 0x3e13] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_a = os.pages[0].0;
    let tok_split_sem = os.pages[1].0;
    let tok_split_max1 = os.pages[2].0;

    // Create 64-bit semaphore surface on 0x3e10.
    let mut p64 = [0u8; 16];
    p64[0..4].copy_from_slice(&0x3e10u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda20,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64,
        ),
        0
    );

    // 2) REGISTER_WAITER with notificationHandle=0 raising the counter must notify
    // an already-registered userspace waiter on the same slot.
    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 70);
    os.posted_event_files.clear();
    let mut wait_a = [0u8; 32];
    wait_a[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait_a[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0003,
            0,
            &mut wait_a,
        ),
        0
    );
    assert!(os.posted_event_files.is_empty());
    // Register auto-update waiter (wait=0, new=10, notify=0): raises counter 0 -> 10
    // and immediately wakes wait_a!
    let mut auto_b = [0u8; 32];
    auto_b[8..16].copy_from_slice(&0u64.to_le_bytes());
    auto_b[16..24].copy_from_slice(&10u64.to_le_bytes());
    let id = node.classes.find(cl, 0xda20).unwrap().instance;
    node.classes.record_pending_semsurf_threshold(id, 1);
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0003,
            0,
            &mut auto_b,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_a, 0), 10);
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert!(node.classes.has_pending_semsurf_threshold_entry(tok_a, 1));
    node.classes.flush_pending_semsurf_thresholds(&mut os);

    // 3) Shared-backing layout compatibility + O(waiters + slots) multi-slot threshold init.
    // Nonzero hMaxSubmittedMem on native 64-bit Ampere GPU is rejected with INVALID_PARAMETER.
    let mut p_incompat = [0u8; 16];
    p_incompat[0..4].copy_from_slice(&0x3e10u32.to_le_bytes());
    p_incompat[4..8].copy_from_slice(&0x3e12u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda21,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_incompat,
        ),
        status::INVALID_PARAMETER.0
    );
    // Register waiters across multiple slots on 0xda20:
    // slot 0: waiters at 30 and 20 -> min 20
    // slot 3: waiters at 50 and 15 -> min 15
    for (slot_idx, wv) in [(0u64, 30u64), (0, 20), (3, 50), (3, 15)] {
        let mut reg = [0u8; 32];
        reg[0..8].copy_from_slice(&slot_idx.to_le_bytes());
        reg[8..16].copy_from_slice(&wv.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                0xda20,
                0x00da_0003,
                0,
                &mut reg,
            ),
            0
        );
    }
    // Compatible 64-bit alias (h_sem == 0x3e10, h_max == 0 on is_64bit GPU) is admitted and
    // preserves exact per-slot minimum thresholds while setting unused slots to u64::MAX.
    let mut p64_alias = [0u8; 16];
    p64_alias[0..4].copy_from_slice(&0x3e10u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda22,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64_alias,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 20);
    assert_eq!(
        os.read_u64(tok_a, SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );
    assert_eq!(
        os.read_u64(tok_a, 3 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
        15
    );

    // Split 32-bit surface compatibility checks on pre-Ampere split-mode GPU (semsurf_caps == 0):
    node.gpus.add(gv100_split(1, 0x0001_1052)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    // Split 32-bit surface on (0x3e11, 0x3e12):
    let mut p_split1 = [0u8; 16];
    p_split1[0..4].copy_from_slice(&0x3e11u32.to_le_bytes());
    p_split1[4..8].copy_from_slice(&0x3e12u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda30,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split1,
        ),
        0
    );
    // Split 32-bit surface on same sem (0x3e11) with DIFFERENT maxSubmitted (0x3e13) -> rejected.
    let mut p_split_bad_max = [0u8; 16];
    p_split_bad_max[0..4].copy_from_slice(&0x3e11u32.to_le_bytes());
    p_split_bad_max[4..8].copy_from_slice(&0x3e13u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda31,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split_bad_max,
        ),
        status::INVALID_ARGUMENT.0
    );
    // 64-bit surface on split 32-bit backing (0x3e11, 0) -> rejected.
    let mut p_split_as_64 = [0u8; 16];
    p_split_as_64[0..4].copy_from_slice(&0x3e11u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda32,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split_as_64,
        ),
        status::INVALID_ARGUMENT.0
    );
    // Compatible split 32-bit alias with SAME (0x3e11, 0x3e12) -> admitted.
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda33,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split1,
        ),
        0
    );

    // 4) SET_VALUE writes the requested value for both slot widths.
    // (a) 64-bit: slot 1 currently 0; SET_VALUE(0) succeeds.
    let mut sv = [0u8; 16];
    sv[0..8].copy_from_slice(&1u64.to_le_bytes());
    sv[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0004,
            0,
            &mut sv,
        ),
        0
    );
    // Raise slot 1 to 10, then simulate concurrent GPU advance to 50 before CAS of SET_VALUE(20):
    // the requested value replaces 50.
    sv[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0004,
            0,
            &mut sv,
        ),
        0
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_STRIDE), 10);
    let cas_start = os.cmpxchg_log.len();
    os.race_before_cmpxchg_u64 = Some((tok_a, SEMSURF_STRIDE, 50));
    sv[8..16].copy_from_slice(&20u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0004,
            0,
            &mut sv,
        ),
        status::OK.0
    );
    assert!(
        os.race_before_cmpxchg_u64.is_none(),
        "64-bit SET_VALUE must observe and consume the CAS race hook"
    );
    assert_eq!(
        os.cmpxchg_log[cas_start..],
        [
            (tok_a, SEMSURF_STRIDE, 8, 10, 20, false),
            (tok_a, SEMSURF_STRIDE, 8, 50, 20, true),
        ]
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_STRIDE), 20);
    // A subsequent decrease succeeds.
    sv[8..16].copy_from_slice(&19u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda20,
            0x00da_0004,
            0,
            &mut sv,
        ),
        status::OK.0
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_STRIDE), 19);

    // (b) Split 32-bit: set slot 0 to 10, then simulate concurrent GPU advance to 40
    // before CAS of SET_VALUE(25). The low word changes while maxSubmitted stays at 40.
    os.write_u64(tok_split_sem, 0, 10);
    os.write_u64(tok_split_max1, SEMSURF_MAX_SUBMITTED_OFF, 40);
    let cas_start = os.cmpxchg_log.len();
    os.race_before_cmpxchg_u32 = Some((tok_split_sem, 0, 40));
    let mut sv_split = [0u8; 16];
    sv_split[8..16].copy_from_slice(&25u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda30,
            0x00da_0004,
            0,
            &mut sv_split,
        ),
        status::OK.0
    );
    assert!(
        os.race_before_cmpxchg_u32.is_none(),
        "split 32-bit SET_VALUE must observe and consume the CAS race hook"
    );
    assert_eq!(
        os.cmpxchg_log[cas_start..],
        [
            (tok_split_sem, 0, 4, 10, 25, false),
            (tok_split_sem, 0, 4, 40, 25, true),
        ]
    );
    assert_eq!(os.read_u64(tok_split_sem, 0) & 0xffff_ffff, 25);
    assert_eq!(os.read_u64(tok_split_max1, SEMSURF_MAX_SUBMITTED_OFF), 40);
    sv_split[8..16].copy_from_slice(&24u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda30,
            0x00da_0004,
            0,
            &mut sv_split,
        ),
        status::OK.0
    );
    assert_eq!(os.read_u64(tok_split_sem, 0) & 0xffff_ffff, 24);
    assert_eq!(os.read_u64(tok_split_max1, SEMSURF_MAX_SUBMITTED_OFF), 40);
}

#[test]
fn sem_surf_round3_atomic_backing_split_epochs_reader_isolation_batch_and_max_aliasing() {
    use super::gpu::{
        FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE,
    };
    use super::memory::{MappingContext, NoOs, OsMemory, OsToken};

    // Default OsMemory::check_atomic_backing / pin_atomic_backing must return NOT_SUPPORTED.
    assert_eq!(
        NoOs.check_atomic_backing(0, 1, 0, 8),
        Err(status::NOT_SUPPORTED)
    );
    assert_eq!(
        NoOs.pin_atomic_backing(0, 1, 0, 8),
        Err(status::NOT_SUPPORTED)
    );

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1106u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(160, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e20u32, 0x3e21, 0x3e22, 0x3e23, 0x3e24, 0x3e25] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_64 = os.pages[0].0;
    let tok_x = os.pages[1].0;
    let tok_m1 = os.pages[2].0;
    let tok_y = os.pages[3].0;
    let tok_m2 = os.pages[4].0;
    let tok_z = os.pages[5].0;

    // Create 64-bit semaphore surface on 0x3e20 (tok_64) on Ampere and split surface
    // (0x3e21, 0x3e22) on a pre-Ampere split-mode GPU.
    node.gpus.add(gv100_split(1, 0x0001_1062)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut p64 = [0u8; 16];
    p64[0..4].copy_from_slice(&0x3e20u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda40,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64,
        ),
        0
    );
    let mut p_xm1 = [0u8; 16];
    p_xm1[0..4].copy_from_slice(&0x3e21u32.to_le_bytes());
    p_xm1[4..8].copy_from_slice(&0x3e22u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda41,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_xm1,
        ),
        0
    );

    // 1) Bounced (`needs_sync`) backings fall back to the bounced-aware `kernel_write`
    //    path for `SET_VALUE`, while supported coherent backings use host `cmpxchg`.
    os.write_u64(tok_64, 0, 10);
    os.non_atomic_tokens.push(tok_64);
    let mut sv_eq = [0u8; 16];
    sv_eq[8..16].copy_from_slice(&10u64.to_le_bytes());
    let log_before = os.write_log.len();
    let cas_before = os.cas_attempts;
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0004,
            0,
            &mut sv_eq,
        ),
        status::OK.0
    );
    assert_eq!(os.write_log[log_before..], [(tok_64, 0)]);
    assert_eq!(os.cas_attempts, cas_before);
    assert_eq!(os.read_u64(tok_64, 0), 10);

    for (surface, expected) in [(0xda40, 30u64), (0xda41, 0x1_0000_0025)] {
        os.write_u64(tok_x, 0, 10);
        os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 10);
        os.non_atomic_tokens.push(tok_m1);
        let mut ready_wait = [0u8; 32];
        ready_wait[8..16].copy_from_slice(&10u64.to_le_bytes());
        ready_wait[16..24].copy_from_slice(&expected.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                surface,
                0x00da_0003,
                0,
                &mut ready_wait
            ),
            status::OK.0
        );
        let rec = node
            .classes
            .find_semsurf(node.classes.find(cl, surface).unwrap().instance)
            .unwrap();
        assert_eq!(
            node.classes.read_semsurf_value(&rec, 0, &mut os),
            Ok(expected)
        );
        assert!(!node.classes.has_semsurf_waiters());
        os.non_atomic_tokens.pop();
    }
    os.write_u64(tok_64, 0, 10);

    // Split 32-bit `SET_VALUE` on bounced `max` backing raises `maxSubmitted` via
    // `kernel_write` while keeping atomic `sem` backing on `kernel_cmpxchg_u32`; a
    // subsequent equal/lower write on bounced `sem` backing updates only the low word
    // via `kernel_write`.
    os.write_u64(tok_x, 0, 10);
    os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.non_atomic_tokens.push(tok_m1);
    let mut sv_split_hi = [0u8; 16];
    sv_split_hi[8..16].copy_from_slice(&0x1_0000_0025u64.to_le_bytes());
    let log_before = os.write_log.len();
    let cas_split_before = os.cas_attempts;
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda41,
            0x00da_0004,
            0,
            &mut sv_split_hi,
        ),
        status::OK.0
    );
    assert_eq!(
        os.write_log[log_before..],
        [(tok_m1, SEMSURF_MAX_SUBMITTED_OFF)]
    );
    assert_eq!(os.cas_attempts, cas_split_before + 1);
    assert_eq!(
        os.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0025
    );
    assert_eq!(os.read_u64(tok_x, 0) & 0xffff_ffff, 0x25);

    os.non_atomic_tokens.clear();
    os.non_atomic_tokens.push(tok_x);
    let log_before = os.write_log.len();
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda41,
            0x00da_0004,
            0,
            &mut sv_eq,
        ),
        status::OK.0
    );
    assert_eq!(os.write_log[log_before..], [(tok_x, 0)]);
    assert_eq!(os.read_u64(tok_x, 0) & 0xffff_ffff, 10);
    assert_eq!(
        os.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0025
    );

    os.non_atomic_tokens.clear();
    os.non_atomic_tokens.push(tok_x);
    os.non_atomic_tokens.push(tok_m1);
    let cas_before = os.cas_attempts;
    os.write_u64(tok_x, 0, 10);
    os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 10);
    let mut sv_retry = [0u8; 16];
    sv_retry[8..16].copy_from_slice(&0x2_0000_0030u64.to_le_bytes());
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda41).unwrap().instance)
        .unwrap();
    let mut fault_os = ThresholdWriteFault {
        inner: &mut os,
        fail_token: tok_x,
        offsets: WriteOffsets::Exact(0),
        fail_status: status::BUSY_RETRY,
        cmpxchg_u32_status: None,
    };
    let mut set_split = |node: &mut Node, os: &mut ThresholdWriteFault<'_>| {
        ctrl_with_flags(
            node,
            os,
            &mut eng,
            who,
            cl,
            0xda41,
            0x00da_0004,
            0,
            &mut sv_retry,
        )
    };
    let log_before = fault_os.inner.write_log.len();
    assert_eq!(set_split(&mut node, &mut fault_os), status::BUSY_RETRY.0);
    assert_eq!(
        fault_os.inner.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF),
        10
    );
    let max_write = (tok_m1, SEMSURF_MAX_SUBMITTED_OFF);
    assert_eq!(
        fault_os.inner.write_log[log_before..],
        [max_write, max_write]
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut fault_os),
        Ok(10)
    );

    fault_os.fail_status = status::OK;
    assert_eq!(set_split(&mut node, &mut fault_os), status::OK.0);
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut fault_os),
        Ok(0x2_0000_0030)
    );
    assert_eq!(fault_os.inner.cas_attempts, cas_before);
    fault_os.inner.non_atomic_tokens.clear();
    fault_os.inner.write_u64(tok_x, 0, 10);
    fault_os
        .inner
        .write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 10);

    fault_os.fail_status = status::BUSY_RETRY;
    fault_os.cmpxchg_u32_status = Some(status::NOT_SUPPORTED);
    assert_eq!(set_split(&mut node, &mut fault_os), status::BUSY_RETRY.0);
    assert_eq!(
        fault_os.inner.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF),
        10
    );
    assert_eq!(fault_os.inner.cas_attempts, cas_before + 3);
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut fault_os),
        Ok(10)
    );

    // Equal SET_VALUE writes once per payload on supported coherent backing: one native 8-byte
    // payload CAS and one split 4-byte low-word CAS (without touching `maxSubmitted`).
    let writes_before = os.write_calls;
    let write_log_before = os.write_log.len();
    let cas_before = os.cmpxchg_log.len();
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0004,
            0,
            &mut sv_eq,
        ),
        0
    );
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda41,
            0x00da_0004,
            0,
            &mut sv_eq,
        ),
        0
    );
    assert_eq!(os.write_calls, writes_before + 2);
    assert_eq!(os.write_log.len(), write_log_before);
    assert_eq!(
        os.cmpxchg_log[cas_before..],
        [(tok_64, 0, 8, 10, 10, true), (tok_x, 0, 4, 10, 10, true),]
    );

    // 2) Auto-update REGISTER_WAITER on a non-atomic/bounced backing is rejected upfront
    //    with NOT_SUPPORTED and NOT enqueued.
    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 80);
    os.non_atomic_tokens.push(tok_64);
    let mut auto_wait = [0u8; 32];
    auto_wait[8..16].copy_from_slice(&20u64.to_le_bytes());
    auto_wait[16..24].copy_from_slice(&30u64.to_le_bytes());
    auto_wait[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0003,
            0,
            &mut auto_wait,
        ),
        status::NOT_SUPPORTED.0
    );
    assert!(!node.classes.has_semsurf_waiters());
    // Plain waiter (new_val == 0) is still accepted on non-atomic backing.
    let mut plain_wait = [0u8; 32];
    plain_wait[8..16].copy_from_slice(&20u64.to_le_bytes());
    plain_wait[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0003,
            0,
            &mut plain_wait,
        ),
        0
    );
    let mut unreg = [0u8; 24];
    unreg[8..16].copy_from_slice(&20u64.to_le_bytes());
    unreg[16..24].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0005,
            0,
            &mut unreg,
        ),
        0
    );
    os.non_atomic_tokens.clear();

    // A bounced backing applies the auto-update through `kernel_write`; a permanent failure of
    // that write retires the waiter during servicing/polling (no false completion event for an
    // unapplied auto-update, threshold refreshed, atomic pin released) instead of spinning.
    os.atomic_pins.clear();
    os.atomic_unpins.clear();
    os.posted_event_files.clear();
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0003,
            0,
            &mut auto_wait,
        ),
        0
    );
    assert_eq!(os.atomic_pins, vec![tok_64]);
    os.write_u64(tok_64, 0, 20);
    os.non_atomic_tokens.push(tok_64);
    os.threshold_write_attempts.clear();
    let mut fault = ThresholdWriteFault {
        inner: &mut os,
        fail_token: tok_64,
        offsets: WriteOffsets::Exact(0),
        fail_status: status::INVALID_STATE,
        cmpxchg_u32_status: None,
    };
    node.classes
        .service_user_semsurf_waiters(None, None, None, &mut fault);
    assert!(os.threshold_write_attempts.contains(&(tok_64, 0)));
    assert_eq!(os.read_u64(tok_64, 0), 20);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.posted_event_files, [who.owner]);
    assert_eq!(os.read_u64(tok_64, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert_eq!(os.atomic_unpins, vec![tok_64]);
    // Also verify poll_semsurf_waiters defense-in-depth retirement.
    os.non_atomic_tokens.clear();
    os.atomic_pins.clear();
    os.atomic_unpins.clear();
    os.write_u64(tok_64, 0, 10);
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda40,
            0x00da_0003,
            0,
            &mut auto_wait,
        ),
        0
    );
    os.write_u64(tok_64, 0, 20);
    os.non_atomic_tokens.push(tok_64);
    os.threshold_write_attempts.clear();
    let mut fault = ThresholdWriteFault {
        inner: &mut os,
        fail_token: tok_64,
        offsets: WriteOffsets::Exact(0),
        fail_status: status::INVALID_STATE,
        cmpxchg_u32_status: None,
    };
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes
            .poll_semsurf_waiters(None, &mut fault, &mut fired),
        1
    );
    assert!(os.threshold_write_attempts.contains(&(tok_64, 0)));
    assert_eq!(fired[0].status, status::INVALID_STATE);
    assert_eq!(os.posted_event_files, [who.owner, who.owner]);
    assert_eq!(os.read_u64(tok_64, 0), 20);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(tok_64, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert_eq!(os.atomic_unpins, vec![tok_64]);
    os.non_atomic_tokens.clear();

    // 3) Split-counter epoch-change race:
    //    max=0xffff_ffff, payload=0xffff_fffe advancing to max=0x1_0000_0002, payload=2
    //    after max1 read and before payload read during SET_VALUE(3):
    //    a reader retries the mixed (max=0xffff_ffff, payload=2) pair and returns the new epoch,
    //    and SET_VALUE(3) writes the low word and preserves the advanced maxSubmitted.
    let race = (
        tok_m1,
        SEMSURF_MAX_SUBMITTED_OFF,
        0x1_0000_0002,
        tok_x,
        0,
        2,
    );
    let rec_race = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda41).unwrap().instance)
        .unwrap();
    os.write_u64(tok_x, 0, 0xffff_fffe);
    os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 0xffff_ffff);
    os.race_after_max_read = Some(race);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_race, 0, &mut os),
        Ok(0x1_0000_0002)
    );
    assert!(os.race_after_max_read.is_none());
    os.write_u64(tok_x, 0, 0xffff_fffe);
    os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 0xffff_ffff);
    os.race_after_max_read = Some(race);
    let mut sv3 = [0u8; 16];
    sv3[8..16].copy_from_slice(&3u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda41,
            0x00da_0004,
            0,
            &mut sv3,
        ),
        status::OK.0
    );
    assert_eq!(os.read_u64(tok_x, 0) & 0xffff_ffff, 3);
    assert_eq!(
        os.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0002
    );

    // 4) Split-counter reader isolation during failed/rolled-back SET_VALUE(0x1_0000_0014)
    //    from 10: read_semsurf_value called mid-update (after maxSubmitted is raised to
    //    0x1_0000_0014 and before payload CAS fails and rolls back maxSubmitted to 10)
    //    must observe 10 (never 0x1_0000_000a / retracted progress!).
    os.write_u64(tok_x, 0, 10);
    os.write_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF, 10);
    let entry_split = node.classes.find(cl, 0xda41).unwrap();
    let rec_split = node.classes.find_semsurf(entry_split.instance).unwrap();

    struct MidUpdateReaderOs<'a> {
        inner: &'a mut TestOs,
        memory: &'a super::memory::Table,
        in_flight: &'a super::gpu::InFlightSplitGuard,
        rec: crate::rmapi::gpu::SemSurfEntry,
        max_tok: OsToken,
        observed_mid_read: Option<u64>,
        raw_max_mid: Option<u64>,
        fail_u32: bool,
    }
    impl OsMemory for MidUpdateReaderOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_write,
            check_atomic_backing,
            kernel_cmpxchg_u64
        );
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();
        fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == pages)?;
            let off = offset as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u32,
            d: u32,
        ) -> Result<u32, NvStatus> {
            // Capture what read_semsurf_value observes AFTER maxSubmitted was raised
            // and BEFORE payload CAS fails and rolls back maxSubmitted.
            self.raw_max_mid = Some(self.inner.read_u64(self.max_tok, SEMSURF_MAX_SUBMITTED_OFF));
            self.observed_mid_read = super::gpu::GpuClasses::<64>::read_semsurf_value_in(
                self.memory,
                self.in_flight,
                |_, _| None,
                &self.rec,
                0,
                self,
            )
            .ok();
            if self.fail_u32 {
                return Err(status::INVALID_STATE);
            }
            self.inner.kernel_cmpxchg_u32(g, p, o, e, d)
        }
    }
    {
        node.classes
            .test_with_split_parts(|memory, in_flight, failures| {
                let mut probe = MidUpdateReaderOs {
                    inner: &mut os,
                    memory,
                    in_flight,
                    rec: rec_split,
                    max_tok: tok_m1,
                    observed_mid_read: None,
                    raw_max_mid: None,
                    fail_u32: true,
                };
                assert_eq!(
                    super::gpu::GpuClasses::<64>::set_semsurf_value_in(
                        memory,
                        in_flight,
                        failures,
                        &rec_split,
                        0,
                        0x1_0000_0014,
                        &mut probe,
                    ),
                    status::INVALID_STATE
                );
                // Confirm maxSubmitted was raised in backing memory at the exact instant of
                // the mid-update read, yet read_semsurf_value still returned the prior value 10.
                assert_eq!(probe.raw_max_mid, Some(0x1_0000_0014));
                assert_eq!(probe.observed_mid_read, Some(10));
            });
    }
    // After rollback, both raw backing words and read_semsurf_value_mut remain 10.
    assert_eq!(os.read_u64(tok_m1, SEMSURF_MAX_SUBMITTED_OFF), 10);
    assert_eq!(os.read_u64(tok_x, 0) & 0xffff_ffff, 10);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 0, &mut os),
        Ok(10)
    );
    // And a subsequent valid SET_VALUE(0x1_0000_0014) succeeds cleanly.
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_split, 0, 0x1_0000_0014, &mut os),
        status::OK
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 0, &mut os),
        Ok(0x1_0000_0014)
    );

    // 5) service_user_semsurf_waiters with 20 (>= 17) monitored slots satisfied in one pass
    //    refreshes ALL 20 slot thresholds from 10 to 20 (and then to u64::MAX).
    let num_slots = 20u64;
    for slot_i in 0..num_slots {
        os.write_u64(tok_64, slot_i * SEMSURF_STRIDE, 0);
        for wv in [10u64, 20u64] {
            let mut reg = [0u8; 32];
            reg[0..8].copy_from_slice(&slot_i.to_le_bytes());
            reg[8..16].copy_from_slice(&wv.to_le_bytes());
            reg[24..32].copy_from_slice(&event_fd.to_le_bytes());
            assert_eq!(
                ctrl_with_flags(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    0xda40,
                    0x00da_0003,
                    0,
                    &mut reg,
                ),
                0
            );
        }
        assert_eq!(
            os.read_u64(
                tok_64,
                slot_i * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF
            ),
            10
        );
    }
    // Complete all 20 slots to 10 in one GPU completion and service all userspace waiters.
    for slot_i in 0..num_slots {
        os.write_u64(tok_64, slot_i * SEMSURF_STRIDE, 10);
    }
    node.classes
        .service_user_semsurf_waiters(None, None, None, &mut os);
    for slot_i in 0..num_slots {
        assert_eq!(
            os.read_u64(
                tok_64,
                slot_i * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF
            ),
            20,
            "slot {slot_i} threshold must refresh from 10 to 20 across batch overflow"
        );
    }
    for slot_i in 0..num_slots {
        os.write_u64(tok_64, slot_i * SEMSURF_STRIDE, 20);
    }
    node.classes
        .service_user_semsurf_waiters(None, None, None, &mut os);
    for slot_i in 0..num_slots {
        assert_eq!(
            os.read_u64(
                tok_64,
                slot_i * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF
            ),
            u64::MAX,
            "slot {slot_i} threshold must reset to u64::MAX after final waiter completes"
        );
    }
    assert!(!node.classes.has_semsurf_waiters());

    // 6) construct_semsurf rejects split counters sharing only maxSubmitted ((X, M1) vs (Y, M1))
    //    and cross-aliased sem/max, while admitting compatible (X, M1) aliases and
    //    independent (Y, M2) surfaces.
    let _ = (tok_y, tok_m2, tok_z);
    // (Y, M1) shares only maxSubmitted with existing (X, M1) -> rejected!
    let mut p_ym1 = [0u8; 16];
    p_ym1[0..4].copy_from_slice(&0x3e23u32.to_le_bytes());
    p_ym1[4..8].copy_from_slice(&0x3e22u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda42,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_ym1,
        ),
        status::INVALID_ARGUMENT.0
    );
    // Cross-alias: 64-bit on M1 (existing maxSubmitted) -> rejected!
    let mut p_m1_as_64 = [0u8; 16];
    p_m1_as_64[0..4].copy_from_slice(&0x3e22u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda43,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_m1_as_64,
        ),
        status::INVALID_ARGUMENT.0
    );
    // Cross-alias: (M1, Z) uses existing maxSubmitted as sem -> rejected!
    let mut p_m1z = [0u8; 16];
    p_m1z[0..4].copy_from_slice(&0x3e22u32.to_le_bytes());
    p_m1z[4..8].copy_from_slice(&0x3e25u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda44,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_m1z,
        ),
        status::INVALID_ARGUMENT.0
    );
    // Cross-alias: (Y, tok_64) uses existing 64-bit sem as maxSubmitted -> rejected!
    let mut p_y64 = [0u8; 16];
    p_y64[0..4].copy_from_slice(&0x3e23u32.to_le_bytes());
    p_y64[4..8].copy_from_slice(&0x3e20u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda45,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_y64,
        ),
        status::INVALID_ARGUMENT.0
    );
    // Compatible alias (X, M1) -> admitted!
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda46,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_xm1,
        ),
        0
    );
    // Independent (Y, M2) sharing neither word -> admitted!
    let mut p_ym2 = [0u8; 16];
    p_ym2[0..4].copy_from_slice(&0x3e23u32.to_le_bytes());
    p_ym2[4..8].copy_from_slice(&0x3e24u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda47,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_ym2,
        ),
        0
    );
}

#[test]
fn sem_surf_round4_poisoned_split_rollback_pin_guard_and_advance_before_notify() {
    use super::gpu::{
        FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE,
    };
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1106u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(170, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e40u32, 0x3e41, 0x3e42, 0x3e43, 0x3e44] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_raise_sem = os.pages[0].0;
    let tok_raise_max = os.pages[1].0;
    let tok_set_sem = os.pages[2].0;
    let tok_set_max = os.pages[3].0;
    let tok_64 = os.pages[4].0;

    // Allocate two split surfaces (0xda50 for the first split set, 0xda51 for
    // set_semsurf_value) on a pre-Ampere split-mode GPU and one 64-bit surface (0xda52).
    node.gpus.add(gv100_split(1, 0x0001_1061)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut p_raise = [0u8; 16];
    p_raise[0..4].copy_from_slice(&0x3e40u32.to_le_bytes());
    p_raise[4..8].copy_from_slice(&0x3e41u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda50,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_raise,
        ),
        0
    );
    let mut p_set = [0u8; 16];
    p_set[0..4].copy_from_slice(&0x3e42u32.to_le_bytes());
    p_set[4..8].copy_from_slice(&0x3e43u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xda51,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_set,
        ),
        0
    );
    let mut p_64 = [0u8; 16];
    p_64[0..4].copy_from_slice(&0x3e44u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda52,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_64,
        ),
        0
    );

    let rec_raise = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda50).unwrap().instance)
        .unwrap();
    let rec_set = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda51).unwrap().instance)
        .unwrap();
    let rec_64 = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda52).unwrap().instance)
        .unwrap();

    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 90);

    // 1a) `atomic_set_split_32`: BOTH payload CAS and maxSubmitted rollback CAS fail.
    // Slot 0 starts at 10; slot 1 starts at 7. Register a waiter on slot 0 for 15 (which
    // would falsely fire if readers reconstructed uncommitted 0x1_0000_000a!).
    os.write_u64(tok_raise_sem, 0, 10);
    os.write_u64(tok_raise_max, SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.write_u64(tok_raise_sem, SEMSURF_STRIDE, 7);
    os.write_u64(tok_raise_max, SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF, 7);
    let mut wait_15 = [0u8; 32];
    wait_15[8..16].copy_from_slice(&15u64.to_le_bytes());
    wait_15[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda50,
            0x00da_0003,
            0,
            &mut wait_15,
        ),
        0
    );
    {
        let mut df_os = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_raise, 0, 0x1_0000_0014, &mut df_os),
            status::INVALID_STATE
        );
        assert_eq!(df_os.u64_cas_calls, 2);
        // Raw memory still holds provisional maxSubmitted=0x1_0000_0014 and payload=10,
        // yet immutable read_semsurf_value on slot 0 MUST fail closed with INVALID_STATE
        // (never 0x1_0000_000a!), while unrelated slot 1 remains readable as Ok(7).
        assert_eq!(
            node.classes.peek_semsurf_value(&rec_raise, 0, &df_os),
            Err(status::INVALID_STATE)
        );
        assert_eq!(
            node.classes.peek_semsurf_value(&rec_raise, 1, &df_os),
            Ok(7)
        );
    }
    assert_eq!(
        os.read_u64(tok_raise_max, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0014
    );
    assert_eq!(os.read_u64(tok_raise_sem, 0) & 0xffff_ffff, 10);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_raise, 0, &mut os),
        Err(status::INVALID_STATE)
    );
    // The poisoned slot retires the waiter for 15 once, through the file's dataless event.
    os.posted_event_files.clear();
    node.classes
        .service_user_semsurf_waiters(Some(rec_raise.id), Some(0), None, &mut os);
    assert_eq!(os.posted_event_files.len(), 1);
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    // Unrelated slot 1 on the same surface remains readable via mutable path too.
    assert_eq!(
        node.classes.read_semsurf_value(&rec_raise, 1, &mut os),
        Ok(7)
    );

    let slot_off = 2 * SEMSURF_STRIDE;
    os.write_u64(tok_raise_sem, slot_off, 10);
    os.write_u64(tok_raise_max, slot_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.race_before_cmpxchg_u32 = Some((tok_raise_sem, slot_off, 30));
    let mut fault = SplitCasFault::new(&mut os);
    fault.fail_payload_cas = false;
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_raise, 2, 20, &mut fault),
        status::OK
    );
    assert!(fault.inner.race_before_cmpxchg_u32.is_none());
    assert_eq!(fault.u64_cas_calls, 1);
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_raise, 2, &fault),
        Ok(20)
    );

    // 1b) `atomic_set_split_32`: if a concurrent writer already raised
    // maxSubmitted past desired (`prev > desired`), rollback sees `Ok(prev > desired)`
    // and does NOT poison the slot.
    os.write_u64(tok_set_sem, 0, 10);
    os.write_u64(tok_set_max, SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut df_os = SplitCasFault::new(&mut os);
        df_os.concurrent_raise_before_rollback =
            Some((tok_set_max, SEMSURF_MAX_SUBMITTED_OFF, 0x1_0000_0030));
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_set, 0, 0x1_0000_0014, &mut df_os),
            status::INVALID_STATE
        );
        assert_eq!(df_os.u64_cas_calls, 2);
        assert_eq!(
            node.classes.peek_semsurf_value(&rec_set, 0, &df_os),
            Ok(0x1_0000_000a)
        );
    }
    assert_eq!(
        os.read_u64(tok_set_max, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0030
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_set, 0, &mut os),
        Ok(0x1_0000_000a)
    );

    // 1c) `atomic_set_split_32`: when BOTH payload CAS and rollback CAS fail,
    // slot 0 IS poisoned and subsequent reads return Err(status::INVALID_STATE).
    os.write_u64(tok_set_sem, 0, 10);
    os.write_u64(tok_set_max, SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut df_os = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_set, 0, 0x1_0000_0014, &mut df_os),
            status::INVALID_STATE
        );
        assert_eq!(df_os.u64_cas_calls, 2);
        assert_eq!(
            node.classes.peek_semsurf_value(&rec_set, 0, &df_os),
            Err(status::INVALID_STATE)
        );
    }
    assert_eq!(
        node.classes.read_semsurf_value(&rec_set, 0, &mut os),
        Err(status::INVALID_STATE)
    );

    // 2) REGISTER_WAITER atomic pin guard:
    //    - 0 < new_val <= wait_val is rejected upfront with INVALID_ARGUMENT without
    //      pinning atomic backing (matching stock 580.178.04 `semsurfCtrlCmdRegisterWaiter_IMPL`).
    //    - Deferred waiter with new_val == 0 succeeds on non-atomic backing without pinning.
    os.write_u64(tok_64, 0, 10);
    os.non_atomic_tokens.push(tok_64);
    os.atomic_pins.clear();
    os.atomic_unpins.clear();
    for bad_new in [15u64, 20u64] {
        let mut bad_wait = [0u8; 32];
        bad_wait[8..16].copy_from_slice(&20u64.to_le_bytes());
        bad_wait[16..24].copy_from_slice(&bad_new.to_le_bytes());
        bad_wait[24..32].copy_from_slice(&event_fd.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                0xda52,
                0x00da_0003,
                0,
                &mut bad_wait,
            ),
            status::INVALID_ARGUMENT.0
        );
    }
    assert!(os.atomic_pins.is_empty());
    let mut notify_only = [0u8; 32];
    notify_only[8..16].copy_from_slice(&20u64.to_le_bytes());
    notify_only[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda52,
            0x00da_0003,
            0,
            &mut notify_only,
        ),
        0
    );
    assert!(os.atomic_pins.is_empty());
    let mut unreg_only = [0u8; 24];
    unreg_only[8..16].copy_from_slice(&20u64.to_le_bytes());
    unreg_only[16..24].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda52,
            0x00da_0005,
            0,
            &mut unreg_only,
        ),
        0
    );
    assert!(os.atomic_unpins.is_empty());
    os.non_atomic_tokens.clear();

    // 3) `service_user_semsurf_waiters` with transient auto-update failure withholds OS
    //    event notification until a retry succeeds, then posts the event exactly once,
    //    releases the atomic pin, and refreshes the monitored-fence threshold.
    os.atomic_pins.clear();
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    let mut auto_reg = [0u8; 32];
    auto_reg[8..16].copy_from_slice(&25u64.to_le_bytes());
    auto_reg[16..24].copy_from_slice(&35u64.to_le_bytes());
    auto_reg[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda52,
            0x00da_0003,
            0,
            &mut auto_reg,
        ),
        0
    );
    assert_eq!(os.atomic_pins, vec![tok_64]);
    os.write_u64(tok_64, 0, 25);
    os.fail_kernel_write = true;
    node.classes
        .service_user_semsurf_waiters(Some(rec_64.id), Some(0), None, &mut os);
    // Transient failure: no event posted, pin retained, slot still at 25.
    assert!(os.signaled_events.is_empty());
    assert!(os.posted_event_files.is_empty());
    assert!(os.atomic_unpins.is_empty());
    assert_eq!(os.read_u64(tok_64, 0), 25);
    assert_eq!(os.read_u64(tok_64, SEMSURF_MONITORED_FENCE_OFF), 25);

    // Retry with writes enabled: advance commits to 35, event posted once, pin released,
    // threshold refreshed to u64::MAX.
    os.fail_kernel_write = false;
    node.classes
        .service_user_semsurf_waiters(Some(rec_64.id), Some(0), None, &mut os);
    assert_eq!(os.read_u64(tok_64, 0), 35);
    assert_eq!(os.signaled_events, vec![event_fd]);
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert_eq!(os.atomic_unpins, vec![tok_64]);
    assert_eq!(os.read_u64(tok_64, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    // Calling again does not duplicate the event.
    node.classes
        .service_user_semsurf_waiters(Some(rec_64.id), Some(0), None, &mut os);
    assert_eq!(os.signaled_events, vec![event_fd]);
    assert_eq!(os.posted_event_files, vec![who.owner]);
}

#[test]
fn sem_surf_round5_poison_slot_reservation_no_global_overflow_and_recovery() {
    use super::gpu::{SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_STRIDE};
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1107u32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(171, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e60u32, 0x3e61, 0x3e62, 0x3e63] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_a_sem = os.pages[0].0;
    let tok_a_max = os.pages[1].0;
    let tok_b_sem = os.pages[2].0;
    let tok_b_max = os.pages[3].0;

    let mut p_a = [0u8; 16];
    p_a[0..4].copy_from_slice(&0x3e60u32.to_le_bytes());
    p_a[4..8].copy_from_slice(&0x3e61u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda60,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_a,
        ),
        0
    );
    let mut p_b = [0u8; 16];
    p_b[0..4].copy_from_slice(&0x3e62u32.to_le_bytes());
    p_b[4..8].copy_from_slice(&0x3e63u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda61,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_b,
        ),
        0
    );

    let rec_a = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda60).unwrap().instance)
        .unwrap();
    let rec_b = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda61).unwrap().instance)
        .unwrap();

    for i in 0..9u64 {
        let off = i * SEMSURF_STRIDE;
        os.write_u64(tok_a_sem, off, 10);
        os.write_u64(tok_a_max, off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    }
    // Slot 9 on surface A has maxSubmitted=20 > payload=7 so desired=15 needs no bump.
    os.write_u64(tok_a_sem, 9 * SEMSURF_STRIDE, 7);
    os.write_u64(
        tok_a_max,
        9 * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF,
        20,
    );
    os.write_u64(tok_b_sem, 0, 42);
    os.write_u64(tok_b_max, SEMSURF_MAX_SUBMITTED_OFF, 42);
    os.write_u64(tok_b_sem, SEMSURF_STRIDE, 7);
    os.write_u64(tok_b_max, SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF, 20);

    // Fill all 8 poison slots across slots 0..8 of surface A (4 via raise, 4 via set_monotonic).
    for idx in 0..4u64 {
        let mut df = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_a, idx, 0x1_0000_0014, &mut df),
            status::INVALID_STATE
        );
        assert_eq!(df.u64_cas_calls, 2);
    }
    for idx in 4..8u64 {
        let mut df = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_a, idx, 0x1_0000_0014, &mut df),
            status::INVALID_STATE
        );
        assert_eq!(df.u64_cas_calls, 2);
    }

    // All 8 poisoned slots fail closed, while non-poisoned slot 8 on A and unrelated surface B
    // remain readable via both immutable and mutable paths (no global `poisoned_overflow` DoS!).
    {
        let df = SplitCasFault::new(&mut os);
        for idx in 0..8u64 {
            assert_eq!(
                node.classes.peek_semsurf_value(&rec_a, idx, &df),
                Err(status::INVALID_STATE)
            );
        }
        assert_eq!(node.classes.peek_semsurf_value(&rec_a, 8, &df), Ok(10));
        assert_eq!(node.classes.peek_semsurf_value(&rec_b, 0, &df), Ok(42));
        assert_eq!(node.classes.peek_semsurf_value(&rec_b, 1, &df), Ok(7));
    }
    for idx in 0..8u64 {
        assert_eq!(
            node.classes.read_semsurf_value(&rec_a, idx, &mut os),
            Err(status::INVALID_STATE)
        );
    }
    assert_eq!(node.classes.read_semsurf_value(&rec_a, 8, &mut os), Ok(10));
    assert_eq!(node.classes.read_semsurf_value(&rec_b, 0, &mut os), Ok(42));
    assert_eq!(node.classes.read_semsurf_value(&rec_b, 1, &mut os), Ok(7));

    // 9th distinct split update requiring a provisional `maxSubmitted` raise on the SAME
    // `maxSubmitted` backing (surface A slot 8) MUST be rejected upfront with
    // INSUFFICIENT_RESOURCES with ZERO backing writes (`os.write_calls` unchanged).
    let slot8_off = 8 * SEMSURF_STRIDE;
    let writes_before = os.write_calls;
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_a, 8, 0x1_0000_0050, &mut os),
        status::INSUFFICIENT_RESOURCES
    );
    assert_eq!(os.write_calls, writes_before);
    assert_eq!(
        os.read_u64(tok_a_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF),
        10
    );
    assert_eq!(os.read_u64(tok_a_sem, slot8_off) & 0xffff_ffff, 10);

    let writes_before = os.write_calls;
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_a, 8, 0x1_0000_0050, &mut os),
        status::INSUFFICIENT_RESOURCES
    );
    assert_eq!(os.write_calls, writes_before);

    let mut set_p = [0u8; 16];
    set_p[0..8].copy_from_slice(&8u64.to_le_bytes());
    set_p[8..16].copy_from_slice(&0x1_0000_0050u64.to_le_bytes());
    let writes_before = os.write_calls;
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xda60,
            0x00da_0004,
            0,
            &mut set_p,
        ),
        status::INSUFFICIENT_RESOURCES.0
    );
    assert_eq!(os.write_calls, writes_before);
    // Surface A slot 8 was never modified and remains readable and unpoisoned.
    assert_eq!(
        os.read_u64(tok_a_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF),
        10
    );
    assert_eq!(os.read_u64(tok_a_sem, slot8_off) & 0xffff_ffff, 10);
    assert_eq!(node.classes.read_semsurf_value(&rec_a, 8, &mut os), Ok(10));

    // A split update on surface A slot 9 where `desired <= cur_max` (no provisional
    // `maxSubmitted` write, so rollback cannot occur) still succeeds even while all 8 poison
    // slots for surface A's backing are full.
    assert_eq!(
        node.classes.set_semsurf_value(&rec_a, 9, 15, &mut os),
        status::OK
    );
    assert_eq!(node.classes.read_semsurf_value(&rec_a, 9, &mut os), Ok(15));

    // Per-backing poison scoping: unrelated surface B (on a distinct `maxSubmitted` backing)
    // STILL succeeds for provisional `maxSubmitted` raises even while surface A's 8 poison
    // slots are completely full!
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_b, 0, 0x1_0000_0050, &mut os),
        status::OK
    );
    {
        let df = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes.peek_semsurf_value(&rec_b, 0, &df),
            Ok(0x1_0000_0050)
        );
    }
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_b, 0, 0x2_0000_0060, &mut os),
        status::OK
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_b, 0, &mut os),
        Ok(0x2_0000_0060)
    );

    // Releasing surface A and its backings clears all 8 poisoned slots cleanly.
    for (parent, h) in [(sub, 0xda60u32), (dev, 0x3e60), (dev, 0x3e61)] {
        assert_eq!(
            free_handle(&mut node, &mut os, &mut eng, who, cl, parent, h),
            0
        );
    }
    node.classes.test_with_split_parts(|_, _, failures| {
        for idx in 0..8u64 {
            assert_eq!(
                super::gpu::GpuClasses::<64>::test_find_split_failure(
                    failures.as_slice(),
                    tok_a_max,
                    idx * SEMSURF_STRIDE,
                ),
                None,
                "backing A failure record at slot {idx} must be removed on release"
            );
        }
    });
    assert_eq!(
        node.classes.read_semsurf_value(&rec_b, 0, &mut os),
        Ok(0x2_0000_0060)
    );
}

#[test]
fn sem_surf_round5_seqlock_interleaving_rejects_provisional_rollback() {
    use super::gpu::{SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_STRIDE};
    use super::memory::{MappingContext, OsMemory, OsToken};
    use core::cell::{Cell, RefCell};

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1108u32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(172, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e70u32, 0x3e71] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_sem = os.pages[0].0;
    let tok_max = os.pages[1].0;

    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3e70u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3e71u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda70,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda70).unwrap().instance)
        .unwrap();

    os.write_u64(tok_sem, 0, 10);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 10);
    // Slot 1 starts at 10 for the poison-during-read seqlock sub-test.
    os.write_u64(tok_sem, SEMSURF_STRIDE, 10);
    os.write_u64(tok_max, SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF, 10);

    // Writer wrapper that lets maxSubmitted raise provisionally, checks that an in-flight
    // reader observes prior_value while `seq` is odd, fails payload CAS, and either rolls
    // back cleanly (`fail_rollback == false`) or poisons the slot (`fail_rollback == true`).
    struct WriterRaceOs<'a> {
        inner: &'a mut TestOs,
        memory: &'a super::memory::Table,
        in_flight: &'a super::gpu::InFlightSplitGuard,
        rec: super::gpu::SemSurfEntry,
        slot_idx: u64,
        max_tok: OsToken,
        fail_rollback: bool,
        u64_cas_calls: u32,
        saw_mid_max: Option<u64>,
        saw_mid_read: Option<u64>,
    }
    impl OsMemory for WriterRaceOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_write, check_atomic_backing);
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();
        fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == pages)?;
            let off = offset as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            self.u64_cas_calls += 1;
            if self.u64_cas_calls >= 2 && self.fail_rollback {
                return Err(status::INVALID_STATE);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: u32,
            _: u32,
        ) -> Result<u32, NvStatus> {
            let max_off = self.slot_idx * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF;
            self.saw_mid_max = Some(self.inner.read_u64(self.max_tok, max_off));
            self.saw_mid_read = super::gpu::GpuClasses::<64>::read_semsurf_value_in(
                self.memory,
                self.in_flight,
                |_, _| None,
                &self.rec,
                self.slot_idx,
                self,
            )
            .ok();
            Err(status::INVALID_STATE)
        }
    }

    // Reader wrapper that runs the writer AFTER the reader has already observed
    // `InFlightSplitGuard` idle (even `seq1`), and feeds the provisional `0x1_0000_0014`
    // for BOTH `max1` and `max2` on attempt 1 so only the seqlock `seq` check can catch
    // the race and force a retry.
    struct SeqlockInterleavingOs<'a, 'b> {
        inner: RefCell<&'b mut TestOs>,
        memory: &'a super::memory::Table,
        in_flight: &'a super::gpu::InFlightSplitGuard,
        failures: &'a RefCell<&'a mut super::slab::Slab<super::gpu::SplitSlotFailure, 0>>,
        rec: super::gpu::SemSurfEntry,
        slot_idx: u64,
        max_tok: OsToken,
        fail_rollback: bool,
        triggered: Cell<bool>,
        max_reads: Cell<u32>,
        writer_saw_mid_max: Cell<Option<u64>>,
        writer_saw_mid_read: Cell<Option<u64>>,
    }
    impl SeqlockInterleavingOs<'_, '_> {
        fn intercept_max_read(&self, pages: OsToken, offset: u64) -> Option<u64> {
            let expected_max_off = self.slot_idx * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF;
            if pages == self.max_tok && offset == expected_max_off {
                let n = self.max_reads.get() + 1;
                self.max_reads.set(n);
                if !self.triggered.replace(true) {
                    let mut inner = self.inner.borrow_mut();
                    let mut failures = self.failures.borrow_mut();
                    let mut writer_os = WriterRaceOs {
                        inner: &mut inner,
                        memory: self.memory,
                        in_flight: self.in_flight,
                        rec: self.rec,
                        slot_idx: self.slot_idx,
                        max_tok: self.max_tok,
                        fail_rollback: self.fail_rollback,
                        u64_cas_calls: 0,
                        saw_mid_max: None,
                        saw_mid_read: None,
                    };
                    assert_eq!(
                        super::gpu::GpuClasses::<64>::set_semsurf_value_in(
                            self.memory,
                            self.in_flight,
                            &mut failures,
                            &self.rec,
                            self.slot_idx,
                            0x1_0000_0014,
                            &mut writer_os,
                        ),
                        status::INVALID_STATE
                    );
                    self.writer_saw_mid_max.set(writer_os.saw_mid_max);
                    self.writer_saw_mid_read.set(writer_os.saw_mid_read);
                }
                // On attempt 1 (reads 1 & 2 = max1 & max2), feed the provisional
                // `0x1_0000_0014` that was live while the writer was mid-flight so
                // `max1 == max2` holds and only the seqlock check rejects attempt 1.
                if n <= 2 {
                    return Some(0x1_0000_0014);
                }
            }
            None
        }
    }
    impl OsMemory for SeqlockInterleavingOs<'_, '_> {
        typed_reads_from_u64!(u64, u32);
        fn alloc_pages(
            &mut self,
            g: u32,
            s: u64,
            a: u64,
            c: bool,
            ca: u32,
            n: i32,
        ) -> Result<OsToken, NvStatus> {
            self.inner.borrow_mut().alloc_pages(g, s, a, c, ca, n)
        }
        fn free_pages(&mut self, g: u32, p: OsToken, s: u64, c: bool, ca: u32) {
            self.inner.borrow_mut().free_pages(g, p, s, c, ca);
        }
        fn kernel_map(&mut self, g: u32, p: OsToken, s: u64) -> Result<(), NvStatus> {
            self.inner.borrow_mut().kernel_map(g, p, s)
        }
        fn kernel_unmap(&mut self, g: u32, p: OsToken) {
            self.inner.borrow_mut().kernel_unmap(g, p);
        }
        fn user_map(
            &mut self,
            p: OsToken,
            o: u64,
            po: u32,
            l: u64,
            pr: u32,
        ) -> Result<u64, NvStatus> {
            self.inner.borrow_mut().user_map(p, o, po, l, pr)
        }
        fn user_unmap(&mut self, p: OsToken, a: u64) {
            self.inner.borrow_mut().user_unmap(p, a);
        }
        fn match_offset(&mut self, p: OsToken, a: u64) -> Option<u64> {
            self.inner.borrow_mut().match_offset(p, a)
        }
        fn add_context(&mut self, c: &MappingContext) -> NvStatus {
            self.inner.borrow_mut().add_context(c)
        }
        fn lock_user_pages(&mut self, a: u64, l: u64, w: bool) -> Result<OsToken, NvStatus> {
            self.inner.borrow_mut().lock_user_pages(a, l, w)
        }
        fn unlock_user_pages(&mut self, p: OsToken, l: u64, w: bool) {
            self.inner.borrow_mut().unlock_user_pages(p, l, w);
        }
        fn lookup_user_io(&mut self, a: u64, l: u64) -> NvStatus {
            self.inner.borrow_mut().lookup_user_io(a, l)
        }
        fn register_user_pages(
            &mut self,
            g: u32,
            l: OsToken,
            s: u64,
            w: bool,
        ) -> Result<OsToken, NvStatus> {
            self.inner.borrow_mut().register_user_pages(g, l, s, w)
        }
        fn unregister_user_pages(&mut self, g: u32, p: OsToken, s: u64) {
            self.inner.borrow_mut().unregister_user_pages(g, p, s);
        }
        fn reserve_page_tables(&mut self, g: u32, a: u64, s: u64) -> NvStatus {
            self.inner.borrow_mut().reserve_page_tables(g, a, s)
        }
        fn flush_gpu_cache(&mut self, g: u32) -> Result<(), NvStatus> {
            self.inner.borrow_mut().flush_gpu_cache(g)
        }
        fn map_video(&mut self, g: u32, o: u64, l: u64, f: i32) -> Result<u64, NvStatus> {
            self.inner.borrow_mut().map_video(g, o, l, f)
        }
        fn unmap_video(&mut self, g: u32, a: u64) {
            self.inner.borrow_mut().unmap_video(g, a);
        }
        fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
            if let Some(v) = self.intercept_max_read(pages, offset) {
                return Some(v);
            }
            let inner = self.inner.borrow();
            let (_, buf) = inner.pages.iter().find(|(t, _)| *t == pages)?;
            let off = offset as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_read(&mut self, g: u32, p: OsToken, o: u64, b: &mut [u8]) -> NvStatus {
            if b.len() == 8 {
                if let Some(v) = self.intercept_max_read(p, o) {
                    b.copy_from_slice(&v.to_le_bytes());
                    return status::OK;
                }
            }
            self.inner.borrow_mut().kernel_read(g, p, o, b)
        }
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            self.inner.borrow_mut().kernel_write(g, p, o, b)
        }
    }

    // 1) Immutable `read_semsurf_value` (`read_split_consistent_ref`): reader checks guard
    //    idle before first read; writer activates guard, provisionally raises maxSubmitted
    //    to 0x1_0000_0014, and rolls back to 10; reader detects seq change, retries, and
    //    returns Ok(10) (never rolled-back provisional 0x1_0000_000a!).
    node.classes
        .test_with_split_parts(|memory, in_flight, failures| {
            let failures_cell = RefCell::new(failures);
            {
                let race_os = SeqlockInterleavingOs {
                    inner: RefCell::new(&mut os),
                    memory,
                    in_flight,
                    failures: &failures_cell,
                    rec,
                    slot_idx: 0,
                    max_tok: tok_max,
                    fail_rollback: false,
                    triggered: Cell::new(false),
                    max_reads: Cell::new(0),
                    writer_saw_mid_max: Cell::new(None),
                    writer_saw_mid_read: Cell::new(None),
                };
                assert_eq!(
                    super::gpu::GpuClasses::<64>::read_semsurf_value_in(
                        memory,
                        in_flight,
                        |mp, off| {
                            super::gpu::GpuClasses::<64>::test_find_split_failure(
                                failures_cell.borrow().as_slice(),
                                mp,
                                off,
                            )
                        },
                        &rec,
                        0,
                        &race_os,
                    ),
                    Ok(10)
                );
                assert_eq!(race_os.writer_saw_mid_max.get(), Some(0x1_0000_0014));
                assert_eq!(race_os.writer_saw_mid_read.get(), Some(10));
                assert_eq!(race_os.max_reads.get(), 4);
            }

            // 2) Mutable `read_semsurf_value_mut` (`read_split_consistent`): same interleaving!
            {
                let mut race_os = SeqlockInterleavingOs {
                    inner: RefCell::new(&mut os),
                    memory,
                    in_flight,
                    failures: &failures_cell,
                    rec,
                    slot_idx: 0,
                    max_tok: tok_max,
                    fail_rollback: false,
                    triggered: Cell::new(false),
                    max_reads: Cell::new(0),
                    writer_saw_mid_max: Cell::new(None),
                    writer_saw_mid_read: Cell::new(None),
                };
                assert_eq!(
                    super::gpu::GpuClasses::<64>::read_semsurf_value_in_mut_with_lookup(
                        memory,
                        in_flight,
                        |mp, off| {
                            super::gpu::GpuClasses::<64>::test_find_split_failure(
                                failures_cell.borrow().as_slice(),
                                mp,
                                off,
                            )
                        },
                        &rec,
                        0,
                        &mut race_os,
                    ),
                    Ok(10)
                );
                assert_eq!(race_os.writer_saw_mid_max.get(), Some(0x1_0000_0014));
                assert_eq!(race_os.writer_saw_mid_read.get(), Some(10));
                assert_eq!(race_os.max_reads.get(), 4);
            }

            // 3) If the interleaved writer fails rollback and poisons slot 1 while the reader
            //    was mid-read, the seqlock retry observes the committed poison slot and fails
            //    closed with `Err(status::INVALID_STATE)` rather than returning `0x1_0000_000a`.
            {
                let race_os = SeqlockInterleavingOs {
                    inner: RefCell::new(&mut os),
                    memory,
                    in_flight,
                    failures: &failures_cell,
                    rec,
                    slot_idx: 1,
                    max_tok: tok_max,
                    fail_rollback: true,
                    triggered: Cell::new(false),
                    max_reads: Cell::new(0),
                    writer_saw_mid_max: Cell::new(None),
                    writer_saw_mid_read: Cell::new(None),
                };
                assert_eq!(
                    super::gpu::GpuClasses::<64>::read_semsurf_value_in(
                        memory,
                        in_flight,
                        |mp, off| {
                            super::gpu::GpuClasses::<64>::test_find_split_failure(
                                failures_cell.borrow().as_slice(),
                                mp,
                                off,
                            )
                        },
                        &rec,
                        1,
                        &race_os,
                    ),
                    Err(status::INVALID_STATE)
                );
                assert_eq!(race_os.writer_saw_mid_max.get(), Some(0x1_0000_0014));
                assert_eq!(race_os.writer_saw_mid_read.get(), Some(10));
                // Attempt 1 read max1+max2 (2 reads), seqlock retried, attempt 2 failed closed
                // on `Poisoned` before reading backing memory again.
                assert_eq!(race_os.max_reads.get(), 2);
            }
        });
}

#[test]
fn sem_surf_round6_poison_keyed_only_to_max_submitted_backing() {
    use super::gpu::SEMSURF_MAX_SUBMITTED_OFF;
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(173, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    // Allocate sem_A (0x3e80), shared maxSubmitted (0x3e81), and sem_B (0x3e82).
    for h in [0x3e80u32, 0x3e81, 0x3e82] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_sem_a = os.pages[0].0;
    let tok_max_shared = os.pages[1].0;
    let tok_sem_b = os.pages[2].0;

    let mut p_a = [0u8; 16];
    p_a[0..4].copy_from_slice(&0x3e80u32.to_le_bytes());
    p_a[4..8].copy_from_slice(&0x3e81u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda80,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_a,
        ),
        0
    );
    let rec_a = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda80).unwrap().instance)
        .unwrap();
    os.write_u64(tok_sem_a, 0, 10);
    os.write_u64(tok_max_shared, SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.write_u64(tok_sem_b, 0, 10);

    // Poison slot 0 on `(sem_A, max_shared)` — provisional 0x1_0000_0014 stays on `max_shared`.
    {
        let mut pos = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_a, 0, 0x1_0000_0014, &mut pos),
            status::INVALID_STATE
        );
    }
    assert_eq!(
        os.read_u64(tok_max_shared, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0014
    );

    // Release surface A AND release payload backing `sem_A` while retaining `max_shared`.
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, sub, 0xda80),
        0
    );
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, dev, 0x3e80),
        0
    );

    // Pair retained `max_shared` with brand-new payload backing `sem_B`: poison MUST persist!
    let mut p_b = [0u8; 16];
    p_b[0..4].copy_from_slice(&0x3e82u32.to_le_bytes());
    p_b[4..8].copy_from_slice(&0x3e81u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda81,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_b,
        ),
        0
    );
    let rec_b = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda81).unwrap().instance)
        .unwrap();
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_b, 0, &os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_b, 0, &mut os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_b, 0, 0x2_0000_0000, &mut os),
        status::INVALID_STATE
    );
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec_b, 0, 0x2_0000_0000, &mut os),
        status::INVALID_STATE
    );

    // Final release of `max_shared` clears the poison entry cleanly.
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, sub, 0xda81),
        0
    );
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, dev, 0x3e81),
        0
    );
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max_shared,
                0,
            ),
            None
        );
    });

    // Shared-backing (`same_as_sem`) surface also clears poison when its shared backing frees.
    let mut p_shared = [0u8; 16];
    p_shared[0..4].copy_from_slice(&0x3e82u32.to_le_bytes());
    p_shared[4..8].copy_from_slice(&0x3e82u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda82,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_shared,
        ),
        0
    );
    let rec_s = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda82).unwrap().instance)
        .unwrap();
    os.write_u64(tok_sem_b, 0, 10);
    os.write_u64(tok_sem_b, SEMSURF_MAX_SUBMITTED_OFF, 10);
    assert_eq!(node.classes.peek_semsurf_value(&rec_s, 0, &os), Ok(10));
    {
        let mut pos = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_s, 0, 0x1_0000_0014, &mut pos),
            status::INVALID_STATE
        );
    }
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_s, 0, &os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, sub, 0xda82),
        0
    );
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, dev, 0x3e82),
        0
    );
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_sem_b,
                0,
            ),
            None
        );
    });
}

#[test]
fn sem_surf_round6_pending_rollback_recovery_on_busy_retry() {
    use super::gpu::{SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_STRIDE};
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110au32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(174, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3e90u32, 0x3e91] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_sem = os.pages[0].0;
    let tok_max = os.pages[1].0;
    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3e90u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3e91u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xda90,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xda90).unwrap().instance)
        .unwrap();
    for idx in 0..4u64 {
        let off = idx * SEMSURF_STRIDE;
        os.write_u64(tok_sem, off, 10);
        os.write_u64(tok_max, off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    }

    // Wrapper simulating pending DMA unmap (`BUSY_RETRY`) hitting AFTER the provisional
    // `maxSubmitted` CAS succeeded, causing both payload CAS and rollback CAS to return
    // `BUSY_RETRY`.
    struct BusyRollbackOs<'a> {
        inner: &'a mut TestOs,
        u64_cas_calls: u32,
    }
    impl OsMemory for BusyRollbackOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_write, check_atomic_backing);
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();
        fn kernel_read_u64(&self, p: OsToken, o: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == p)?;
            let off = o as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            self.u64_cas_calls += 1;
            if self.u64_cas_calls >= 2 {
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: u32,
            _: u32,
        ) -> Result<u32, NvStatus> {
            Err(status::BUSY_RETRY)
        }
    }

    // 1) Slot 0: `set_semsurf_value` hits BUSY_RETRY on payload + rollback -> PendingRollback.
    {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, 0, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
        assert_eq!(br.u64_cas_calls, 2);
    }
    assert_eq!(
        os.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0014
    );
    // Immutable read sees `PendingRollback` and returns `BUSY_RETRY` (never torn value or permanent poison).
    assert_eq!(
        node.classes.peek_semsurf_value(&rec, 0, &os),
        Err(status::BUSY_RETRY)
    );
    // While `tok_max` is still in `busy_retry_tokens`, mutable read also returns `BUSY_RETRY` and keeps `PendingRollback`.
    os.busy_retry_tokens.push(tok_max);
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut os),
        Err(status::BUSY_RETRY)
    );
    assert_eq!(
        os.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0014
    );
    // Once `BUSY_RETRY` clears, `read_semsurf_value_mut` automatically rolls back `maxSubmitted` to 10!
    os.busy_retry_tokens.clear();
    assert_eq!(node.classes.read_semsurf_value(&rec, 0, &mut os), Ok(10));
    assert_eq!(os.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF), 10);
    // Subsequent immutable read and split update succeed without releasing the surface!
    {
        let rd = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(node.classes.peek_semsurf_value(&rec, 0, &rd), Ok(10));
    }
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec, 0, 0x1_0000_0020, &mut os),
        status::OK
    );
    {
        let rd = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes.peek_semsurf_value(&rec, 0, &rd),
            Ok(0x1_0000_0020)
        );
    }

    // 2) Slot 1: `set_semsurf_value` enters `PendingRollback`, then directly recovers on retry.
    {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, 1, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
    }
    {
        let rd = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes.peek_semsurf_value(&rec, 1, &rd),
            Err(status::BUSY_RETRY)
        );
    }
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec, 1, 0x1_0000_0030, &mut os),
        status::OK
    );
    {
        let rd = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes.peek_semsurf_value(&rec, 1, &rd),
            Ok(0x1_0000_0030)
        );
    }

    // 3) Slot 2: `PendingRollback` directly recovers on subsequent `set_semsurf_value`.
    {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, 2, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
    }
    assert_eq!(
        node.classes
            .set_semsurf_value(&rec, 2, 0x1_0000_0040, &mut os),
        status::OK
    );
    {
        let rd = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes.peek_semsurf_value(&rec, 2, &rd),
            Ok(0x1_0000_0040)
        );
    }

    // 4) Slot 3: if deferred rollback later hits a permanent error (`INVALID_ARGUMENT`), it
    //    promotes `PendingRollback` -> permanent `Poisoned` (`INVALID_STATE`).
    {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, 3, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
    }
    let mut fault = ThresholdWriteFault {
        inner: &mut os,
        fail_token: tok_max,
        offsets: WriteOffsets::Exact(3 * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF),
        fail_status: status::INVALID_ARGUMENT,
        cmpxchg_u32_status: None,
    };
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 3, &mut fault),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes.peek_semsurf_value(&rec, 3, &os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 3, &mut os),
        Err(status::INVALID_STATE)
    );
}

#[test]
fn sem_surf_round6_waiter_busy_retry_retains_and_permanent_errors_retire() {
    use super::gpu::{
        FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE,
    };
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110bu32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(175, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 95);

    // Allocate 64-bit backing (0x3ea0) and split backings (0x3ea1 sem, 0x3ea2 max).
    for h in [0x3ea0u32, 0x3ea1, 0x3ea2] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_64 = os.pages[0].0;
    let tok_sem = os.pages[1].0;
    let tok_max = os.pages[2].0;

    let mut p_64 = [0u8; 16];
    p_64[0..4].copy_from_slice(&0x3ea0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdaa0,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_64
        ),
        0
    );
    node.gpus.add(gv100_split(1, 0x0001_10b1)).unwrap();
    node.gpu_open(1).unwrap();
    let mut dev_split_p = device_block(cl);
    dev_split_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_split) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_split_p);
    assert_eq!(st, 0);
    let (st, sub_split) = alloc(&mut node, &who, dev_split, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3ea1u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3ea2u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_split,
            0xdaa1,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split
        ),
        0
    );
    let rec_64 = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdaa0).unwrap().instance)
        .unwrap();
    let rec_split = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdaa1).unwrap().instance)
        .unwrap();

    // 1) `BUSY_RETRY` during `poll_semsurf_waiters` AND `service_user_semsurf_waiters` keeps
    //    the accepted auto-update waiter queued and completes it once `BUSY_RETRY` clears.
    os.write_u64(tok_64, 0, 5);
    os.write_u64(tok_64, SEMSURF_MONITORED_FENCE_OFF, u64::MAX);
    let mut reg = [0u8; 32];
    reg[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg[16..24].copy_from_slice(&20u64.to_le_bytes());
    reg[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdaa0,
            0x00da_0003,
            0,
            &mut reg
        ),
        0
    );
    assert!(node.classes.has_semsurf_waiters());
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();

    // Satisfy wait value while pending DMA unmap (`BUSY_RETRY`) is active on `tok_64`.
    os.write_u64(tok_64, 0, 10);
    os.busy_retry_tokens.push(tok_64);
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(node.classes.has_semsurf_waiters());
    assert!(os.atomic_unpins.is_empty());
    assert_eq!(os.read_u64(tok_64, 0), 10);

    node.classes
        .service_user_semsurf_waiters(Some(rec_64.id), Some(0), None, &mut os);
    assert!(node.classes.has_semsurf_waiters());
    assert!(os.signaled_events.is_empty());
    assert!(os.posted_event_files.is_empty());
    assert!(os.atomic_unpins.is_empty());

    // Clear pending DMA unmap: waiter completes, counter raises to 20, pin released, event fired.
    os.busy_retry_tokens.clear();
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        1
    );
    assert_eq!(fired[0].os_file, who.owner);
    assert_eq!(fired[0].status, status::OK);
    assert_eq!(os.signaled_events, [event_fd]);
    assert_eq!(os.posted_event_files, [who.owner]);
    assert_eq!(os.read_u64(tok_64, 0), 20);
    assert_eq!(os.atomic_unpins, vec![tok_64]);
    assert!(!node.classes.has_semsurf_waiters());

    // 2) A poisoned slot reports INVALID_STATE through either waiter service path.
    for idx in 0..9u64 {
        let off = idx * SEMSURF_STRIDE;
        os.write_u64(tok_sem, off, 10);
        os.write_u64(tok_max, off + SEMSURF_MAX_SUBMITTED_OFF, 10);
        os.write_u64(tok_sem, off + SEMSURF_MONITORED_FENCE_OFF, u64::MAX);
    }
    // Register a waiter on slot 0 for the poll path.
    let mut reg_s0 = [0u8; 32];
    reg_s0[8..16].copy_from_slice(&50u64.to_le_bytes());
    reg_s0[16..24].copy_from_slice(&60u64.to_le_bytes());
    reg_s0[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdaa1,
            0x00da_0003,
            0,
            &mut reg_s0
        ),
        0
    );
    // Pre-Ampere split surface has `monitored_fence == false`, so threshold stays u64::MAX.
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);

    // Register a second waiter on slot 1 (will be retired via `service_user_semsurf_waiters`).
    let mut reg_s1 = [0u8; 32];
    reg_s1[0..8].copy_from_slice(&1u64.to_le_bytes());
    reg_s1[8..16].copy_from_slice(&50u64.to_le_bytes());
    reg_s1[16..24].copy_from_slice(&60u64.to_le_bytes());
    reg_s1[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdaa1,
            0x00da_0003,
            0,
            &mut reg_s1
        ),
        0
    );

    // Also register an auto-update waiter on slot 8 (`wait_val=20, new_val=0x1_0000_0050`)
    // before poisoning slots 0..8 so slot 8 hits `INSUFFICIENT_RESOURCES` when satisfied!
    let mut reg_s8 = [0u8; 32];
    reg_s8[0..8].copy_from_slice(&8u64.to_le_bytes());
    reg_s8[8..16].copy_from_slice(&20u64.to_le_bytes());
    reg_s8[16..24].copy_from_slice(&0x1_0000_0050u64.to_le_bytes());
    reg_s8[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdaa1,
            0x00da_0003,
            0,
            &mut reg_s8
        ),
        0
    );

    let callback_handle = 0xdaa1;
    let callback_fn = 1;
    let callback_arg = 42;
    for (index, wait_val, new_val) in [(0, 50, 60), (8, 20, 0x1_0000_0050)] {
        node.classes
            .pin_semsurf_atomic_backing(&rec_split, index, &mut os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id: rec_split.id,
                gpu: node.classes.find(cl, callback_handle).unwrap().gpu_id,
                client: cl,
                handle: callback_handle,
                index,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn,
                callback_arg,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    }

    // Poison all 8 slots (0..8) on `tok_max`.
    for idx in 0..8u64 {
        let mut pf = SplitCasFault::new(&mut os);
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_split, idx, 0x1_0000_0014, &mut pf),
            status::INVALID_STATE
        );
    }

    // First retire slot 1's poisoned waiter via `service_user_semsurf_waiters(index=1)`.
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    node.classes
        .service_user_semsurf_waiters(Some(rec_split.id), Some(1), None, &mut os);
    assert_eq!(os.signaled_events, [event_fd]);
    assert_eq!(os.posted_event_files, [who.owner]);
    assert_eq!(os.atomic_unpins, vec![tok_sem, tok_max]);
    assert_eq!(
        os.read_u64(tok_sem, SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );

    // Now satisfy slot 8 (hits `INSUFFICIENT_RESOURCES` on auto-update raise) while slot 0
    // is permanently poisoned (`INVALID_STATE` on read), and poll!
    let slot8_off = 8 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot8_off, 20);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 20);
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    let mut reservations = 0;
    assert_eq!(
        node.classes
            .poll_ready_semsurf_waiters_with_callback_reservations(
                None,
                &mut os,
                fired.len(),
                |_| {
                    reservations += 1;
                    Some(reservations)
                },
                |i, completion, reservation| {
                    assert_eq!(reservation.is_some(), completion.callback_fn != 0);
                    fired[i] = completion;
                },
            ),
        4
    );
    assert_eq!(reservations, 2);
    // Per-(backing, index) grouping retires index 0's user+callback waiters together, then index 8's.
    assert_eq!(fired[0].callback_fn, 0);
    assert_eq!(fired[0].status, status::INVALID_STATE);
    assert_eq!(fired[2].callback_fn, 0);
    assert_eq!(fired[2].status, status::INSUFFICIENT_RESOURCES);
    for (completion, expected) in [fired[1], fired[3]]
        .iter()
        .zip([status::INVALID_STATE, status::INSUFFICIENT_RESOURCES])
    {
        assert_eq!(completion.status, expected);
        assert_eq!(completion.handle, callback_handle);
        assert_eq!(completion.callback_fn, callback_fn);
        assert_eq!(completion.callback_arg, callback_arg);
    }
    assert_eq!(os.signaled_events, [event_fd, event_fd]);
    assert_eq!(os.posted_event_files, [who.owner, who.owner]);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.atomic_unpins.len(), 8);
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert_eq!(
        os.read_u64(tok_sem, slot8_off + SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX
    );
    // Slot 8 counter was never bumped to 0x1_0000_0050.
    assert_eq!(
        os.read_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF),
        20
    );
    assert_eq!(os.read_u64(tok_sem, slot8_off) & 0xffff_ffff, 20);

    // Servicing slot 8 directly reports the same failure.
    os.write_u64(tok_sem, slot8_off, 10);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdaa1,
            0x00da_0003,
            0,
            &mut reg_s8
        ),
        0
    );
    assert!(node.classes.has_semsurf_waiters());
    os.write_u64(tok_sem, slot8_off, 20);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 20);
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    node.classes
        .service_user_semsurf_waiters(Some(rec_split.id), Some(8), None, &mut os);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.signaled_events, [event_fd]);
    assert_eq!(os.posted_event_files, [who.owner]);
    assert_eq!(
        os.read_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF),
        20
    );
    assert_eq!(os.read_u64(tok_sem, slot8_off) & 0xffff_ffff, 20);
    assert_eq!(os.atomic_unpins, vec![tok_sem, tok_max]);
}

#[test]
fn sem_surf_round7_pending_rollback_capacity_recovery_retains_waiters() {
    use super::gpu::{
        FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE,
    };
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110bu32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(176, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3eb0u32, 0x3eb1] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_sem = os.pages[0].0;
    let tok_max = os.pages[1].0;

    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3eb0u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3eb1u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdab0,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdab0).unwrap().instance)
        .unwrap();
    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 96);

    struct BusyRollbackOs<'a> {
        inner: &'a mut TestOs,
        u64_cas_calls: u32,
    }
    impl OsMemory for BusyRollbackOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_read_u64_status,
            kernel_read_u32_status,
            kernel_write,
            check_atomic_backing
        );
        pin_via_backing_check!();
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            self.u64_cas_calls += 1;
            if self.u64_cas_calls >= 2 {
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: u32,
            _: u32,
        ) -> Result<u32, NvStatus> {
            Err(status::BUSY_RETRY)
        }
    }

    // Adapter that lets `check_atomic_backing` and reads succeed while failing ONLY
    // rollback CAS calls on `tok_max` slots 0..8 with `BUSY_RETRY`, so
    // `try_reserve_split_failure` actually executes reclamation and returns `BUSY_RETRY`.
    struct BusySlot0To7RollbackOs<'a> {
        inner: &'a mut TestOs,
        tok_max: OsToken,
        rollback_cas_attempts: [u32; 8],
    }
    impl OsMemory for BusySlot0To7RollbackOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_read_u64_status,
            kernel_read_u32_status,
            kernel_write,
            check_atomic_backing,
            unpin_atomic_backing,
            signal_event,
            post_os_event_file,
            kernel_cmpxchg_u32
        );
        pin_via_backing_check!();
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            if p == self.tok_max && o < 8 * SEMSURF_STRIDE {
                let slot = (o / SEMSURF_STRIDE) as usize;
                self.rollback_cas_attempts[slot] += 1;
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
    }

    for idx in 0..9u64 {
        let off = idx * SEMSURF_STRIDE;
        os.write_u64(tok_sem, off, 10);
        os.write_u64(tok_max, off + SEMSURF_MAX_SUBMITTED_OFF, 10);
        os.write_u64(tok_sem, off + SEMSURF_MONITORED_FENCE_OFF, u64::MAX);
    }

    // Register a waiter on slot 8 (`wait_val=20, new_val=0x1_0000_0050`).
    let mut reg_s8 = [0u8; 32];
    reg_s8[0..8].copy_from_slice(&8u64.to_le_bytes());
    reg_s8[8..16].copy_from_slice(&20u64.to_le_bytes());
    reg_s8[16..24].copy_from_slice(&0x1_0000_0050u64.to_le_bytes());
    reg_s8[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdab0,
            0x00da_0003,
            0,
            &mut reg_s8,
        ),
        0
    );

    // Fill all 8 split-failure slots on `tok_max` (slots 0..8) with recoverable `PendingRollback`.
    for idx in 0..8u64 {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, idx, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
    }

    // Satisfy slot 8 while ONLY rollback CAS calls for slots 0..8 fail with `BUSY_RETRY`:
    // backing checks pass so `try_reserve_split_failure` actually runs, attempts rollback
    // reclamation on slots 0..8, and returns `BUSY_RETRY` so slot 8 stays queued!
    let slot8_off = 8 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot8_off, 20);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 20);
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    let mut fired = [FiredSemWaiter::default(); 4];
    {
        let mut blocked = BusySlot0To7RollbackOs {
            inner: &mut os,
            tok_max,
            rollback_cas_attempts: [0; 8],
        };
        assert_eq!(
            node.classes
                .poll_semsurf_waiters(None, &mut blocked, &mut fired),
            0
        );
        assert_eq!(blocked.rollback_cas_attempts, [1; 8]);
        assert!(node.classes.has_semsurf_waiters());

        node.classes
            .service_user_semsurf_waiters(Some(rec.id), Some(8), None, &mut blocked);
        assert_eq!(blocked.rollback_cas_attempts, [2; 8]);
        assert!(node.classes.has_semsurf_waiters());
    }
    assert!(os.signaled_events.is_empty());
    assert!(os.posted_event_files.is_empty());
    assert!(os.atomic_unpins.is_empty());
    // Raw maxSubmitted words for slots 0..8 are still provisional `0x1_0000_0014` while blocked.
    for idx in 0..8u64 {
        assert_eq!(
            os.read_u64(tok_max, idx * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF),
            0x1_0000_0014
        );
    }

    // Clear fault: `poll_semsurf_waiters` actively reclaims the `PendingRollback` slots on
    // `tok_max` and completes the slot-8 waiter exactly once!
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        1
    );
    assert_eq!(fired[0].os_file, who.owner);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.atomic_unpins, vec![tok_sem, tok_max]);
    // Check raw maxSubmitted words for slots 0..8 BEFORE any mutable read so we prove
    // capacity reclamation (not a later read) performed the rollbacks.
    for idx in 0..8u64 {
        assert_eq!(
            os.read_u64(tok_max, idx * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF),
            10
        );
    }
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 8, &mut os),
        Ok(0x1_0000_0050)
    );
    // All 8 previously PendingRollback slots were cleanly rolled back to 10.
    for idx in 0..8u64 {
        assert_eq!(node.classes.read_semsurf_value(&rec, idx, &mut os), Ok(10));
    }

    // Verify the same recovery via `service_user_semsurf_waiters`.
    os.write_u64(tok_sem, slot8_off, 10);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdab0,
            0x00da_0003,
            0,
            &mut reg_s8,
        ),
        0
    );
    for idx in 0..8u64 {
        let mut br = BusyRollbackOs {
            inner: &mut os,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec, idx, 0x1_0000_0014, &mut br),
            status::BUSY_RETRY
        );
    }
    os.write_u64(tok_sem, slot8_off, 20);
    os.write_u64(tok_max, slot8_off + SEMSURF_MAX_SUBMITTED_OFF, 20);
    os.atomic_unpins.clear();
    os.signaled_events.clear();
    os.posted_event_files.clear();
    node.classes
        .service_user_semsurf_waiters(Some(rec.id), Some(8), None, &mut os);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert_eq!(os.atomic_unpins, vec![tok_sem, tok_max]);
    for idx in 0..8u64 {
        assert_eq!(
            os.read_u64(tok_max, idx * SEMSURF_STRIDE + SEMSURF_MAX_SUBMITTED_OFF),
            10
        );
    }
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 8, &mut os),
        Ok(0x1_0000_0050)
    );
}

#[test]
fn sem_surf_round7_transient_no_memory_retains_waiters() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_STRIDE};
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110cu32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(177, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3ec0u32, 0x3ec1, 0x3ec2] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_64 = os.pages[0].0;
    let tok_sem = os.pages[1].0;
    let tok_max = os.pages[2].0;

    let mut p64 = [0u8; 16];
    p64[0..4].copy_from_slice(&0x3ec0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdac0,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64,
        ),
        0
    );
    let rec_64 = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdac0).unwrap().instance)
        .unwrap();

    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3ec1u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3ec2u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdac1,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec_split = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdac1).unwrap().instance)
        .unwrap();
    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 97);

    struct NoMemOs<'a> {
        inner: &'a mut TestOs,
        fail_read: bool,
        fail_cas: bool,
        allow_first_u64_cas: bool,
        u64_cas_calls: usize,
    }
    impl OsMemory for NoMemOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_write,
            check_atomic_backing,
            unpin_atomic_backing,
            signal_event,
            post_os_event_file
        );
        pin_via_backing_check!();
        fn kernel_read(&mut self, g: u32, p: OsToken, o: u64, b: &mut [u8]) -> NvStatus {
            if self.fail_read {
                return status::NO_MEMORY;
            }
            self.inner.kernel_read(g, p, o, b)
        }
        fn kernel_read_u64_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u64, NvStatus> {
            if self.fail_read {
                return Err(status::NO_MEMORY);
            }
            self.inner.kernel_read_u64_status(g, p, o)
        }
        fn kernel_read_u32_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u32, NvStatus> {
            if self.fail_read {
                return Err(status::NO_MEMORY);
            }
            self.inner.kernel_read_u32_status(g, p, o)
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            self.u64_cas_calls += 1;
            if self.allow_first_u64_cas && self.u64_cas_calls == 1 {
                return self.inner.kernel_cmpxchg_u64(g, p, o, e, d);
            }
            if self.fail_cas {
                return Err(status::NO_MEMORY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u32,
            d: u32,
        ) -> Result<u32, NvStatus> {
            if self.fail_cas {
                return Err(status::NO_MEMORY);
            }
            self.inner.kernel_cmpxchg_u32(g, p, o, e, d)
        }
    }

    // Register satisfied-to-be waiters on both 64-bit (`0xdac0`) and split (`0xdac1`).
    os.write_u64(tok_64, 0, 5);
    os.write_u64(tok_sem, 0, 5);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 5);
    let mut reg = [0u8; 32];
    reg[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg[16..24].copy_from_slice(&20u64.to_le_bytes());
    reg[24..32].copy_from_slice(&event_fd.to_le_bytes());
    for h in [0xdac0u32, 0xdac1] {
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                h,
                0x00da_0003,
                0,
                &mut reg
            ),
            0
        );
    }

    // Satisfy both slots.
    os.write_u64(tok_64, 0, 10);
    os.write_u64(tok_sem, 0, 10);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 10);

    // 1) Transient `NO_MEMORY` on read preserves `NO_MEMORY` and keeps waiters & pins intact.
    {
        let mut nm = NoMemOs {
            inner: &mut os,
            fail_read: true,
            fail_cas: false,
            allow_first_u64_cas: false,
            u64_cas_calls: 0,
        };
        assert_eq!(
            node.classes.read_semsurf_value(&rec_64, 0, &mut nm),
            Err(status::NO_MEMORY)
        );
        assert_eq!(
            node.classes.read_semsurf_value(&rec_split, 0, &mut nm),
            Err(status::NO_MEMORY)
        );
        let mut fired = [FiredSemWaiter::default(); 4];
        assert_eq!(
            node.classes.poll_semsurf_waiters(None, &mut nm, &mut fired),
            0
        );
        assert!(node.classes.has_semsurf_waiters());
        node.classes
            .service_user_semsurf_waiters(None, None, None, &mut nm);
        assert!(node.classes.has_semsurf_waiters());
    }
    assert!(os.atomic_unpins.is_empty());
    assert!(os.posted_event_files.is_empty());

    // 2) Transient `NO_MEMORY` on cmpxchg keeps waiters & pins intact in both loops.
    {
        let mut nm = NoMemOs {
            inner: &mut os,
            fail_read: false,
            fail_cas: true,
            allow_first_u64_cas: false,
            u64_cas_calls: 0,
        };
        let mut fired = [FiredSemWaiter::default(); 4];
        assert_eq!(
            node.classes.poll_semsurf_waiters(None, &mut nm, &mut fired),
            0
        );
        assert!(node.classes.has_semsurf_waiters());
        node.classes
            .service_user_semsurf_waiters(None, None, None, &mut nm);
        assert!(node.classes.has_semsurf_waiters());
    }
    assert!(os.atomic_unpins.is_empty());
    assert!(os.posted_event_files.is_empty());

    // 3) Once `NO_MEMORY` clears, both waiters raise their slots to 20 and complete cleanly!
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        2
    );
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(tok_64, 0), 20);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 0, &mut os),
        Ok(20)
    );
    assert_eq!(os.atomic_unpins.len(), 3);

    // 4) Split-counter `NO_MEMORY` mid-update: first `maxSubmitted` CAS succeeds, then
    //    payload CAS and rollback CAS both return `NO_MEMORY` -> records `PendingRollback`,
    //    keeps the waiter registered with no event posted, and once `NO_MEMORY` clears,
    //    recovery completes the waiter exactly once!
    let slot2_off = 2 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot2_off, 5);
    os.write_u64(tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF, 5);
    let mut reg_split2 = [0u8; 32];
    reg_split2[0..8].copy_from_slice(&2u64.to_le_bytes());
    reg_split2[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg_split2[16..24].copy_from_slice(&0x1_0000_0030u64.to_le_bytes());
    reg_split2[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdac1,
            0x00da_0003,
            0,
            &mut reg_split2,
        ),
        0
    );
    os.write_u64(tok_sem, slot2_off, 10);
    os.write_u64(tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.atomic_unpins.clear();
    os.posted_event_files.clear();
    {
        let mut nm_mid = NoMemOs {
            inner: &mut os,
            fail_read: false,
            fail_cas: true,
            allow_first_u64_cas: true,
            u64_cas_calls: 0,
        };
        let mut fired_mid = [FiredSemWaiter::default(); 4];
        assert_eq!(
            node.classes
                .poll_semsurf_waiters(None, &mut nm_mid, &mut fired_mid),
            0
        );
        // 1st u64 CAS raised `maxSubmitted` provisionally; 2nd u64 CAS was the rollback CAS.
        assert_eq!(nm_mid.u64_cas_calls, 2);
        assert!(node.classes.has_semsurf_waiters());
        node.classes
            .service_user_semsurf_waiters(Some(rec_split.id), Some(2), None, &mut nm_mid);
        assert!(node.classes.has_semsurf_waiters());
    }
    assert!(os.posted_event_files.is_empty());
    assert!(os.atomic_unpins.is_empty());
    assert_eq!(
        os.read_u64(tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0030
    );
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot2_off,
            ),
            Some(SplitSlotFailureKind::PendingRollback(SplitMaxRollback::atomic(10, 0x1_0000_0030))),
            "NO_MEMORY rollback failure must record PendingRollback with original and provisional maxSubmitted"
        );
    });
    // Clear `NO_MEMORY`: recovery completes the waiter exactly once!
    node.classes
        .service_user_semsurf_waiters(Some(rec_split.id), Some(2), None, &mut os);
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot2_off,
            ),
            None,
            "PendingRollback must be cleared after recovery completes"
        );
    });
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert_eq!(os.atomic_unpins, vec![tok_sem, tok_max]);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 2, &mut os),
        Ok(0x1_0000_0030)
    );
    // Re-running service/poll does not double-complete or post a second event.
    node.classes
        .service_user_semsurf_waiters(Some(rec_split.id), Some(2), None, &mut os);
    assert_eq!(os.posted_event_files.len(), 1);
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );

    // Also confirm `service_user_semsurf_waiters` completes after `NO_MEMORY` clears.
    let slot1_off = SEMSURF_STRIDE;
    os.write_u64(tok_64, slot1_off, 5);
    let mut reg1 = [0u8; 32];
    reg1[0..8].copy_from_slice(&1u64.to_le_bytes());
    reg1[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg1[16..24].copy_from_slice(&20u64.to_le_bytes());
    reg1[24..32].copy_from_slice(&event_fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0xdac0,
            0x00da_0003,
            0,
            &mut reg1,
        ),
        0
    );
    os.write_u64(tok_64, slot1_off, 10);
    {
        let mut nm = NoMemOs {
            inner: &mut os,
            fail_read: true,
            fail_cas: true,
            allow_first_u64_cas: false,
            u64_cas_calls: 0,
        };
        node.classes
            .service_user_semsurf_waiters(Some(rec_64.id), Some(1), None, &mut nm);
        assert!(node.classes.has_semsurf_waiters());
    }
    os.posted_event_files.clear();
    node.classes
        .service_user_semsurf_waiters(Some(rec_64.id), Some(1), None, &mut os);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert_eq!(os.read_u64(tok_64, slot1_off), 20);
}

#[test]
fn sem_surf_round7_cas_contention_exhaustion_retains_waiters() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MAX_SUBMITTED_OFF};
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110du32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(178, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3ed0u32, 0x3ed1, 0x3ed2] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_64 = os.pages[0].0;
    let tok_sem = os.pages[1].0;
    let tok_max = os.pages[2].0;

    let mut p64 = [0u8; 16];
    p64[0..4].copy_from_slice(&0x3ed0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdad0,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64,
        ),
        0
    );
    let rec_64 = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdad0).unwrap().instance)
        .unwrap();

    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3ed1u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3ed2u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdad1,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec_split = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdad1).unwrap().instance)
        .unwrap();
    let event_fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, cl, 98);

    // Mock OS that simulates GPU contention advancing the target slot by +1 before each CAS
    // so all 64 CAS attempts miss without reaching `desired`.
    struct ContendOs<'a> {
        inner: &'a mut TestOs,
        contend_u64_tok: Option<OsToken>,
        contend_u32_tok: Option<OsToken>,
    }
    impl OsMemory for ContendOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_read_u64_status,
            kernel_read_u32_status,
            kernel_write,
            check_atomic_backing
        );
        pin_via_backing_check!();
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            if self.contend_u64_tok == Some(p) {
                let next = self.inner.read_u64(p, o) + 1;
                self.inner.write_u64(p, o, next);
                return Ok(next);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
        fn kernel_cmpxchg_u32(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u32,
            d: u32,
        ) -> Result<u32, NvStatus> {
            if self.contend_u32_tok == Some(p) {
                let cur = self.inner.read_u64(p, o) as u32;
                let next = cur.wrapping_add(1);
                if let Some((_, buf)) = self.inner.pages.iter_mut().find(|(t, _)| *t == p) {
                    let off = o as usize;
                    buf[off..off + 4].copy_from_slice(&next.to_le_bytes());
                }
                return Ok(next);
            }
            self.inner.kernel_cmpxchg_u32(g, p, o, e, d)
        }
    }

    // Register auto-update waiters with high `new_val = 1000` on both 64-bit and split surfaces.
    os.write_u64(tok_64, 0, 5);
    os.write_u64(tok_sem, 0, 5);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 5);
    let mut reg = [0u8; 32];
    reg[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg[16..24].copy_from_slice(&1000u64.to_le_bytes());
    reg[24..32].copy_from_slice(&event_fd.to_le_bytes());
    for h in [0xdad0u32, 0xdad1] {
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                h,
                0x00da_0003,
                0,
                &mut reg
            ),
            0
        );
    }

    // Satisfy both slots at 10.
    os.write_u64(tok_64, 0, 10);
    os.write_u64(tok_sem, 0, 10);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 10);

    // Under 64-round CAS contention (both 64-bit and split payload CAS):
    // - Direct `set_semsurf_value` returns `BUSY_RETRY` (not `INVALID_STATE`).
    // - Split provisional `maxSubmitted` is cleanly rolled back (not left at 1000).
    // - Both `poll_semsurf_waiters` and `service_user_semsurf_waiters` retain the waiters!
    {
        let mut co = ContendOs {
            inner: &mut os,
            contend_u64_tok: Some(tok_64),
            contend_u32_tok: Some(tok_sem),
        };
        assert_eq!(
            node.classes.set_semsurf_value(&rec_64, 0, 1000, &mut co),
            status::BUSY_RETRY
        );
        assert_eq!(
            node.classes.set_semsurf_value(&rec_split, 0, 1000, &mut co),
            status::BUSY_RETRY
        );
        assert_eq!(co.inner.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF), 10);

        let mut fired = [FiredSemWaiter::default(); 4];
        assert_eq!(
            node.classes.poll_semsurf_waiters(None, &mut co, &mut fired),
            0
        );
        assert!(node.classes.has_semsurf_waiters());

        node.classes
            .service_user_semsurf_waiters(None, None, None, &mut co);
        assert!(node.classes.has_semsurf_waiters());
    }
    assert!(os.atomic_unpins.is_empty());
    assert!(os.posted_event_files.is_empty());

    // Also verify outer `maxSubmitted` CAS contention in split raise returns `BUSY_RETRY`.
    {
        let mut co_max = ContendOs {
            inner: &mut os,
            contend_u64_tok: Some(tok_max),
            contend_u32_tok: None,
        };
        assert_eq!(
            node.classes
                .set_semsurf_value(&rec_split, 0, 1000, &mut co_max),
            status::BUSY_RETRY
        );
    }

    // Once contention subsides, both waiters complete and raise their slots to 1000!
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        2
    );
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(tok_64, 0), 1000);
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 0, &mut os),
        Ok(1000)
    );
    assert_eq!(os.atomic_unpins.len(), 3);
}

#[test]
fn sem_surf_round8_typed_status_reads_and_mapper_signal_no_memory_retry() {
    use super::gpu::{SEMSURF_MAX_SUBMITTED_OFF, SEMSURF_STRIDE};
    let mut node = Box::new(Node::new());
    let gpu_id = 0x110eu32;
    node.gpus.add(gv100_split(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(179, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    for h in [0x3ee0u32, 0x3ee1, 0x3ee2] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_64 = os.pages[0].0;
    let tok_sem = os.pages[1].0;
    let tok_max = os.pages[2].0;

    let mut p64 = [0u8; 16];
    p64[0..4].copy_from_slice(&0x3ee0u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdae0,
            CLASS_SEMAPHORE_SURFACE,
            &mut p64,
        ),
        0
    );
    let rec_64 = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdae0).unwrap().instance)
        .unwrap();

    let mut p_split = [0u8; 16];
    p_split[0..4].copy_from_slice(&0x3ee1u32.to_le_bytes());
    p_split[4..8].copy_from_slice(&0x3ee2u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0xdae1,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_split,
        ),
        0
    );
    let rec_split = node
        .classes
        .find_semsurf(node.classes.find(cl, 0xdae1).unwrap().instance)
        .unwrap();

    // Adapter whose byte-oriented `kernel_read` panics, proving semaphore reads use the
    // single-access typed `kernel_read_u64_status` / `kernel_read_u32_status` methods
    // directly while still propagating transient `NO_MEMORY` and `BUSY_RETRY`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum RetryOp {
        CmpxchgU64 {
            tok: OsToken,
            off: u64,
            expected: u64,
            desired: u64,
            prev: u64,
        },
        Write {
            tok: OsToken,
            off: u64,
            len: usize,
        },
    }
    struct TypedOnlyOs<'a> {
        inner: &'a mut TestOs,
        read_status_override: Option<NvStatus>,
        fail_write_tok: Option<(OsToken, NvStatus)>,
        observe_max_on_fail: Option<(OsToken, u64)>,
        observed_max_at_fail: Option<u64>,
        cmpxchg_u64_override: Option<NvStatus>,
        u64_reads: usize,
        u32_reads: usize,
        ops: Vec<RetryOp>,
    }
    impl OsMemory for TypedOnlyOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_cmpxchg_u32);
        fn schedule_semsurf_work(&mut self) {
            self.inner.schedule_semsurf_work();
        }
        fn kernel_read(&mut self, _: u32, _: OsToken, _: u64, _: &mut [u8]) -> NvStatus {
            panic!("byte-oriented kernel_read must not be called for semaphore reads");
        }
        fn kernel_read_u64_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u64, NvStatus> {
            self.u64_reads += 1;
            if let Some(st) = self.read_status_override {
                return Err(st);
            }
            self.inner.kernel_read_u64_status(g, p, o)
        }
        fn kernel_read_u32_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u32, NvStatus> {
            self.u32_reads += 1;
            if let Some(st) = self.read_status_override {
                return Err(st);
            }
            self.inner.kernel_read_u32_status(g, p, o)
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            expected: u64,
            desired: u64,
        ) -> Result<u64, NvStatus> {
            if let Some(st) = self.cmpxchg_u64_override {
                return Err(st);
            }
            let prev = self.inner.kernel_cmpxchg_u64(g, p, o, expected, desired)?;
            self.ops.push(RetryOp::CmpxchgU64 {
                tok: p,
                off: o,
                expected,
                desired,
                prev,
            });
            Ok(prev)
        }
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            if let Some((tok, st)) = self.fail_write_tok {
                if tok == p {
                    if let Some((max_tok, max_off)) = self.observe_max_on_fail {
                        self.observed_max_at_fail = Some(self.inner.read_u64(max_tok, max_off));
                    }
                    return st;
                }
            }
            let st = self.inner.kernel_write(g, p, o, b);
            if st == status::OK {
                self.ops.push(RetryOp::Write {
                    tok: p,
                    off: o,
                    len: b.len(),
                });
            }
            st
        }
    }

    // Alignment rejection on typed status reads.
    assert_eq!(
        os.kernel_read_u64_status(gpu_id, tok_64, 4),
        Err(status::INVALID_ARGUMENT)
    );
    assert_eq!(
        os.kernel_read_u32_status(gpu_id, tok_sem, 2),
        Err(status::INVALID_ARGUMENT)
    );

    os.write_u64(tok_64, 0, 0x2_0000_0007);
    os.write_u64(tok_sem, 0, 10);
    os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 10);

    // 1) Reads use typed aligned `kernel_read_u64_status` / `kernel_read_u32_status`
    //    without ever calling byte `kernel_read`.
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: None,
            observe_max_on_fail: None,
            observed_max_at_fail: None,
            cmpxchg_u64_override: None,
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes.read_semsurf_value(&rec_64, 0, &mut to),
            Ok(0x2_0000_0007)
        );
        assert_eq!(to.u64_reads, 1);
        assert_eq!(to.u32_reads, 0);

        assert_eq!(
            node.classes.read_semsurf_value(&rec_split, 0, &mut to),
            Ok(10)
        );
        assert_eq!(to.u64_reads, 3);
        assert_eq!(to.u32_reads, 1);
    }

    // 2) Mapper signal (`write_semsurf_value`) retries on transient `NO_MEMORY` when reading
    //    `maxSubmitted` fails before either word is written, without modifying memory.
    let writes_before = os.write_calls;
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: Some(status::NO_MEMORY),
            fail_write_tok: None,
            observe_max_on_fail: None,
            observed_max_at_fail: None,
            cmpxchg_u64_override: None,
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 0, 0x1_0000_0042, &mut to),
            Err(status::NO_MEMORY)
        );
    }
    assert_eq!(
        os.write_calls, writes_before,
        "pre-write NO_MEMORY failure must perform zero backing writes"
    );
    assert_eq!(os.read_u64(tok_sem, 0), 10);
    assert_eq!(os.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF), 10);

    // Once `NO_MEMORY` clears, retrying the mapper signal succeeds cleanly.
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec_split, 0, 0x1_0000_0042, &mut os),
        Ok(())
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 0, &mut os),
        Ok(0x1_0000_0042)
    );

    // 3a) If `maxSubmitted` was already written and the subsequent payload write fails
    //     transiently with `NO_MEMORY` while CAS rollback succeeds cleanly,
    //     `write_semsurf_value` restores `maxSubmitted`, returns retryable `NO_MEMORY`,
    //     and a subsequent retry succeeds cleanly.
    let slot1_off = SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot1_off, 10);
    os.write_u64(tok_max, slot1_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: Some((tok_sem, status::NO_MEMORY)),
            observe_max_on_fail: Some((tok_max, slot1_off + SEMSURF_MAX_SUBMITTED_OFF)),
            observed_max_at_fail: None,
            cmpxchg_u64_override: None,
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 1, 0x1_0000_0099, &mut to),
            Err(status::NO_MEMORY)
        );
        assert_eq!(
            to.observed_max_at_fail,
            Some(0x1_0000_0099),
            "maxSubmitted must have advanced provisionally before the payload write failed"
        );
    }
    assert_eq!(os.read_u64(tok_sem, slot1_off), 10);
    assert_eq!(
        os.read_u64(tok_max, slot1_off + SEMSURF_MAX_SUBMITTED_OFF),
        10
    );
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot1_off,
            ),
            None,
            "successful CAS rollback must leave no failure entry"
        );
    });
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec_split, 1, 0x1_0000_0099, &mut os),
        Ok(())
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 1, &mut os),
        Ok(0x1_0000_0099)
    );

    // 3b) If the subsequent payload write fails permanently (`INVALID_ARGUMENT`) while
    //     CAS rollback succeeds, `write_semsurf_value` restores `maxSubmitted` and returns
    //     terminal `INVALID_STATE`.
    let slot1b_off = 4 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot1b_off, 10);
    os.write_u64(tok_max, slot1b_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: Some((tok_sem, status::INVALID_ARGUMENT)),
            observe_max_on_fail: Some((tok_max, slot1b_off + SEMSURF_MAX_SUBMITTED_OFF)),
            observed_max_at_fail: None,
            cmpxchg_u64_override: None,
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 4, 0x1_0000_00aa, &mut to),
            Err(status::INVALID_STATE)
        );
        assert_eq!(to.observed_max_at_fail, Some(0x1_0000_00aa));
    }
    assert_eq!(os.read_u64(tok_sem, slot1b_off), 10);
    assert_eq!(
        os.read_u64(tok_max, slot1b_off + SEMSURF_MAX_SUBMITTED_OFF),
        10
    );

    // 4) If both payload write AND rollback CAS fail transiently (`BUSY_RETRY`/`NO_MEMORY`),
    //    `write_semsurf_value` must record `PendingRollback` AND return the transient status
    //    (`BUSY_RETRY`) so queued mapper signals stay retryable instead of aborting the FIFO,
    //    readers never observe uncommitted provisional `maxSubmitted`, and retrying once clear
    //    recovers `PendingRollback` and completes the signal cleanly.
    let slot2_off = 2 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot2_off, 10);
    os.write_u64(tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: Some((tok_sem, status::NO_MEMORY)),
            observe_max_on_fail: Some((tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF)),
            observed_max_at_fail: None,
            cmpxchg_u64_override: Some(status::BUSY_RETRY),
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 2, 0x1_0000_0077, &mut to),
            Err(status::BUSY_RETRY)
        );
        assert_eq!(to.observed_max_at_fail, Some(0x1_0000_0077));
        assert_eq!(
            node.classes.read_semsurf_value(&rec_split, 2, &mut to),
            Err(status::BUSY_RETRY),
            "reader must not observe uncommitted provisional maxSubmitted while rollback is pending"
        );
    }
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot2_off,
            ),
            Some(SplitSlotFailureKind::PendingRollback(
                SplitMaxRollback::atomic(10, 0x1_0000_0077)
            )),
            "transient rollback failure in write_semsurf_value must record PendingRollback"
        );
    });
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_split, 2, &os),
        Err(status::BUSY_RETRY)
    );
    // Once the transient fault clears, retrying `write_semsurf_value` must first run the
    // recovery CAS restoring `maxSubmitted` from `0x1_0000_0077` back to `10`, and only then
    // advance `maxSubmitted` and commit the 32-bit payload.
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: None,
            observe_max_on_fail: None,
            observed_max_at_fail: None,
            cmpxchg_u64_override: None,
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 2, 0x1_0000_0077, &mut to),
            Ok(())
        );
        assert_eq!(
            to.ops,
            vec![
                RetryOp::CmpxchgU64 {
                    tok: tok_max,
                    off: slot2_off + SEMSURF_MAX_SUBMITTED_OFF,
                    expected: 0x1_0000_0077,
                    desired: 10,
                    prev: 0x1_0000_0077,
                },
                RetryOp::Write {
                    tok: tok_max,
                    off: slot2_off + SEMSURF_MAX_SUBMITTED_OFF,
                    len: 8,
                },
                RetryOp::Write {
                    tok: tok_sem,
                    off: slot2_off,
                    len: 4,
                },
            ],
            "retry must restore maxSubmitted from 0x1_0000_0077 to 10 via CAS before writing the payload"
        );
    }
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 2, &mut os),
        Ok(0x1_0000_0077)
    );
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot2_off,
            ),
            None
        );
    });

    let wakes_before = os.semsurf_work_wakes;
    let mut blocked = TypedOnlyOs {
        inner: &mut os,
        read_status_override: None,
        fail_write_tok: Some((tok_sem, status::NO_MEMORY)),
        observe_max_on_fail: None,
        observed_max_at_fail: None,
        cmpxchg_u64_override: Some(status::NO_MEMORY),
        u64_reads: 0,
        u32_reads: 0,
        ops: Vec::new(),
    };
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec_split, 2, 0x2_0000_0088, &mut blocked),
        Err(status::NO_MEMORY)
    );
    assert_eq!(blocked.inner.semsurf_work_wakes, wakes_before + 1);
    assert!(!node.classes.has_semsurf_waiters());
    assert!(node.classes.has_pending_semsurf_work());
    node.classes.drain_pending_semsurf_rollbacks(&mut blocked);
    assert!(node.classes.has_pending_semsurf_work());
    node.classes.drain_pending_semsurf_rollbacks(&mut os);
    assert!(!node.classes.has_pending_semsurf_work());
    assert_eq!(
        os.read_u64(tok_max, slot2_off + SEMSURF_MAX_SUBMITTED_OFF),
        0x1_0000_0077
    );

    // 5) A permanent rollback error (`INVALID_ARGUMENT`) poisons the slot
    //    so subsequent reads fail closed.
    let slot3_off = 3 * SEMSURF_STRIDE;
    os.write_u64(tok_sem, slot3_off, 10);
    os.write_u64(tok_max, slot3_off + SEMSURF_MAX_SUBMITTED_OFF, 10);
    {
        let mut to = TypedOnlyOs {
            inner: &mut os,
            read_status_override: None,
            fail_write_tok: Some((tok_sem, status::NO_MEMORY)),
            observe_max_on_fail: Some((tok_max, slot3_off + SEMSURF_MAX_SUBMITTED_OFF)),
            observed_max_at_fail: None,
            cmpxchg_u64_override: Some(status::INVALID_ARGUMENT),
            u64_reads: 0,
            u32_reads: 0,
            ops: Vec::new(),
        };
        assert_eq!(
            node.classes
                .write_semsurf_value(&rec_split, 3, 0x1_0000_0088, &mut to),
            Err(status::INVALID_STATE)
        );
        assert_eq!(to.observed_max_at_fail, Some(0x1_0000_0088));
    }
    node.classes.test_with_split_parts(|_, _, failures| {
        assert_eq!(
            super::gpu::GpuClasses::<64>::test_find_split_failure(
                failures.as_slice(),
                tok_max,
                slot3_off,
            ),
            Some(super::gpu::SplitSlotFailureKind::Poisoned),
            "permanent rollback failure in write_semsurf_value must record Poisoned"
        );
    });
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_split, 3, &os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, 3, &mut os),
        Err(status::INVALID_STATE)
    );

    let slot = 5;
    let sem_off = slot * SEMSURF_STRIDE;
    let max_off = sem_off + SEMSURF_MAX_SUBMITTED_OFF;
    let desired = 0x1_0000_00bb;
    os.write_u64(tok_sem, sem_off, 10);
    os.write_u64(tok_max, max_off, 10);
    os.non_atomic_tokens.push(tok_max);
    let log_before = os.write_log.len();
    let cas_before = os.cas_attempts;
    let mut fault = ThresholdWriteFault {
        inner: &mut os,
        fail_token: tok_sem,
        offsets: WriteOffsets::Exact(sem_off),
        fail_status: status::BUSY_RETRY,
        cmpxchg_u32_status: None,
    };
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec_split, slot, desired, &mut fault),
        Err(status::BUSY_RETRY)
    );
    assert_eq!(os.cas_attempts, cas_before + 1);
    assert_eq!(os.read_u64(tok_max, max_off), 10);
    assert_eq!(os.write_log[log_before..], [(tok_max, max_off); 2]);
    assert_eq!(
        node.classes.peek_semsurf_value(&rec_split, slot, &os),
        Ok(10)
    );
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec_split, slot, desired, &mut os),
        Ok(())
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec_split, slot, &mut os),
        Ok(desired)
    );
}

#[test]
fn round13_semsurf_threshold_busy_retry_deferred_without_losing_registration() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MONITORED_FENCE_OFF};
    struct BusyThresholdOs<'a> {
        inner: &'a mut TestOs,
        busy_writes_left: usize,
        write_status: NvStatus,
        busy_reads_left: usize,
        write_attempts: usize,
        read_attempts: usize,
    }
    impl OsMemory for BusyThresholdOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read_u64,
            check_atomic_backing,
            pin_atomic_backing,
            unpin_atomic_backing,
            kernel_cmpxchg_u64,
            kernel_cmpxchg_u32
        );
        typed_reads_from_u64!(u32);
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            self.write_attempts += 1;
            if self.busy_writes_left > 0 {
                self.busy_writes_left -= 1;
                return self.write_status;
            }
            self.inner.kernel_write(g, p, o, b)
        }
        fn kernel_read_u64_status(&mut self, g: u32, p: OsToken, o: u64) -> Result<u64, NvStatus> {
            self.read_attempts += 1;
            if self.busy_reads_left > 0 {
                self.busy_reads_left -= 1;
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_read_u64_status(g, p, o)
        }
    }

    let mut node = Box::new(Node::new());
    let gpu_id = 0x110eu32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(313, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let h_sem = 0x3ef0u32;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            h_sem,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let h_ss = 0xdae8u32;
    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            h_ss,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_p,
        ),
        0
    );
    let rec = node
        .classes
        .find_semsurf(node.classes.find(cl, h_ss).unwrap().instance)
        .unwrap();
    let tok_sem = match node.classes.memory.find(0, rec.sem_pin).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };
    os.write_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF, u64::MAX);

    // 1a) Transient BUSY_RETRY on writes (2 failures then OK) is retried by `lower_semsurf_threshold`.
    {
        let mut bos = BusyThresholdOs {
            inner: &mut os,
            write_status: status::BUSY_RETRY,
            busy_writes_left: 2,
            busy_reads_left: 0,
            write_attempts: 0,
            read_attempts: 0,
        };
        assert_eq!(
            node.classes.lower_semsurf_threshold(&rec, 0, 50, &mut bos),
            Ok(())
        );
        assert_eq!(bos.read_attempts, 1);
        assert_eq!(bos.write_attempts, 3);
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 50);

    // 1b) Read-only BUSY_RETRY (2 failures then returning 25): retries reads, performs no write,
    //     and leaves threshold at 25.
    os.write_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF, 25);
    {
        let mut bos = BusyThresholdOs {
            inner: &mut os,
            write_status: status::BUSY_RETRY,
            busy_writes_left: 0,
            busy_reads_left: 2,
            write_attempts: 0,
            read_attempts: 0,
        };
        assert_eq!(
            node.classes.lower_semsurf_threshold(&rec, 0, 50, &mut bos),
            Ok(())
        );
        assert_eq!(bos.read_attempts, 3);
        assert_eq!(bos.write_attempts, 0);
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 25);
    os.write_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF, u64::MAX);

    let mut ctrl_top = [0u8; 32];
    ctrl_top[0..4].copy_from_slice(&cl.to_le_bytes());
    ctrl_top[4..8].copy_from_slice(&h_ss.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    for (wait_value, new_value, write_status) in [
        (50u64, 0u64, status::BUSY_RETRY),
        (25, 35, status::NO_MEMORY),
    ] {
        let mut params = [0u8; 32];
        params[8..16].copy_from_slice(&wait_value.to_le_bytes());
        params[16..24].copy_from_slice(&new_value.to_le_bytes());
        let mut bos = BusyThresholdOs {
            inner: &mut os,
            write_status,
            busy_writes_left: 16,
            busy_reads_left: 0,
            write_attempts: 0,
            read_attempts: 0,
        };
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut params
            ),
            0
        );
        assert!(node.classes.has_semsurf_waiters());
        assert!(node.classes.has_pending_semsurf_threshold_entry(tok_sem, 0));
        let original = if wait_value == 50 { u64::MAX } else { 50 };
        assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), original);
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert_eq!(
            os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF),
            wait_value
        );
        assert!(!node.classes.has_pending_semsurf_thresholds());
    }
    let sem_mem = node.classes.memory.find(0, rec.sem_pin).unwrap();
    assert_eq!(
        node.classes
            .min_wait_val_for_backing(sem_mem.gpu, sem_mem.backing, 0),
        25
    );
    assert_eq!(os.atomic_pins, vec![tok_sem]);
    assert!(os.atomic_unpins.is_empty());

    let mut unreg_top = [0u8; 32];
    unreg_top[0..4].copy_from_slice(&cl.to_le_bytes());
    unreg_top[4..8].copy_from_slice(&h_ss.to_le_bytes());
    unreg_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
    unreg_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    unreg_top[24..28].copy_from_slice(&24u32.to_le_bytes());
    let mut unreg_p = [0u8; 24];
    unreg_p[8..16].copy_from_slice(&25u64.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_CONTROL,
            &mut unreg_top,
            &mut unreg_p
        ),
        0
    );
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 50);

    // 3) The last unregister leaves work queued until the threshold is restored.
    let mut fired = [FiredSemWaiter::default(); 2];
    {
        let mut bos = BusyThresholdOs {
            inner: &mut os,
            write_status: status::BUSY_RETRY,
            busy_writes_left: 32,
            busy_reads_left: 0,
            write_attempts: 0,
            read_attempts: 0,
        };
        unreg_p[8..16].copy_from_slice(&50u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut unreg_top,
                &mut unreg_p
            ),
            0
        );
        assert!(!node.classes.has_semsurf_waiters());
        assert!(node.classes.has_pending_semsurf_work());
        assert_eq!(
            node.classes
                .poll_semsurf_waiters(None, &mut bos, &mut fired),
            0
        );
        assert!(
            node.classes.has_pending_semsurf_work(),
            "pending threshold entry must remain queued while BUSY_RETRY persists"
        );
    }
    assert_eq!(os.atomic_pins.len(), os.atomic_unpins.len());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 50);
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(!node.classes.has_pending_semsurf_work());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
}

#[test]
fn round14_semsurf_pending_threshold_survives_alias_free_and_slab_oom() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MONITORED_FENCE_OFF};
    struct BusyWriteOs<'a> {
        inner: &'a mut TestOs,
        busy_writes_left: usize,
        repair_wakes: usize,
    }
    impl OsMemory for BusyWriteOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read_u64, kernel_read_u64_status);
        typed_reads_from_u64!(u32);
        fn schedule_semsurf_work(&mut self) {
            self.repair_wakes += 1;
        }
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            if self.busy_writes_left > 0 {
                self.busy_writes_left -= 1;
                return status::BUSY_RETRY;
            }
            self.inner.kernel_write(g, p, o, b)
        }
    }

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1111u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(316, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let h_sem = 0x3ef3u32;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            h_sem,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );

    // Allocate two alias monitored semaphore surfaces A and B sharing `h_sem`.
    let h_ss_a = 0xdaeau32;
    let h_ss_b = 0xdaebu32;
    for h_ss in [h_ss_a, h_ss_b] {
        let mut ss_p = [0u8; 16];
        ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_ss,
                CLASS_SEMAPHORE_SURFACE,
                &mut ss_p,
            ),
            0
        );
    }
    let rec_b = node
        .classes
        .find_semsurf(node.classes.find(cl, h_ss_b).unwrap().instance)
        .unwrap();
    let tok_sem = match node.classes.memory.find(0, rec_b.sem_pin).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };

    // Register waiter at 20 on surface A and waiter at 60 on alias surface B.
    for (h_ss, wv) in [(h_ss_a, 20u64), (h_ss_b, 60u64)] {
        let mut ctrl_top = [0u8; 32];
        ctrl_top[0..4].copy_from_slice(&cl.to_le_bytes());
        ctrl_top[4..8].copy_from_slice(&h_ss.to_le_bytes());
        ctrl_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        ctrl_top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut reg_p = [0u8; 32];
        reg_p[8..16].copy_from_slice(&wv.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut reg_p,
            ),
            0
        );
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);

    {
        let mut bos = BusyWriteOs {
            inner: &mut os,
            busy_writes_left: 64,
            repair_wakes: 0,
        };
        assert!(!node.classes.has_pending_semsurf_thresholds());
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&sub.to_le_bytes());
        free_top[8..12].copy_from_slice(&h_ss_a.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut [],
            ),
            0
        );
        assert!(
            node.classes.has_pending_semsurf_thresholds(),
            "freeing surface A must preserve deferred threshold refresh for surviving alias B"
        );
        assert_eq!(bos.repair_wakes, 1);
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);

    // Once BUSY_RETRY clears, polling updates the shared slot to surviving alias B's threshold (60).
    let mut fired = [FiredSemWaiter::default(); 2];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(!node.classes.has_pending_semsurf_thresholds());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 60);

    // (b) Simulate `pending_semsurf_thresholds` OOM on unregistering B's waiter:
    //     unregister still returns OK and sets the non-allocating rescan marker so
    //     threshold refresh is never lost under memory pressure.
    node.classes.fail_pending_semsurf_threshold_insert = true;
    {
        let mut bos = BusyWriteOs {
            inner: &mut os,
            busy_writes_left: 1024,
            repair_wakes: 0,
        };
        let mut unreg_top = [0u8; 32];
        unreg_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unreg_top[4..8].copy_from_slice(&h_ss_b.to_le_bytes());
        unreg_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        unreg_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        unreg_top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut unreg_p = [0u8; 24];
        unreg_p[8..16].copy_from_slice(&60u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut unreg_top,
                &mut unreg_p,
            ),
            0
        );
        assert!(
            node.classes.pending_semsurf_threshold_rescan_armed(),
            "OOM on pending_semsurf_thresholds insert must arm the non-allocating rescan marker"
        );
        assert!(
            !node.classes.has_pending_semsurf_threshold_entry(tok_sem, 0),
            "OOM fallback must not queue a pending_semsurf_thresholds entry for slot 0"
        );
        assert_eq!(
            node.classes.pending_semsurf_threshold_count(),
            0,
            "no per-slot pending_semsurf_thresholds entry should be queued on insert OOM"
        );
        assert!(node.classes.has_pending_semsurf_thresholds());
        // Polling while BUSY_RETRY persists must keep the rescan marker armed.
        assert_eq!(
            node.classes
                .poll_semsurf_waiters(None, &mut bos, &mut fired),
            0
        );
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
        assert!(node.classes.has_pending_semsurf_thresholds());
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 60);

    // Once BUSY_RETRY clears, rescan refreshes all monitored slots and clears the marker.
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert!(!node.classes.has_pending_semsurf_thresholds());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
}

#[test]
fn round15_semsurf_alias_teardown_batches_over_16_slots_and_rescan_flushes_aliases() {
    use super::gpu::{FiredSemWaiter, SEMSURF_MONITORED_FENCE_OFF, SEMSURF_STRIDE};
    struct BusyWriteOs<'a> {
        inner: &'a mut TestOs,
        busy_writes_left: usize,
    }
    impl OsMemory for BusyWriteOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read);
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            if self.busy_writes_left > 0 {
                self.busy_writes_left -= 1;
                return status::BUSY_RETRY;
            }
            self.inner.kernel_write(g, p, o, b)
        }
        fn kernel_write_retries_busy(&self) -> bool {
            true
        }
    }

    let mut node = Box::new(Node::new());
    let gpu_id = 0x1112u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(317, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let h_sem = 0x3ef6u32;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            h_sem,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let tok_sem = match node.classes.memory.find(cl, h_sem).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };

    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
    let (h_ss_a, h_ss_b, h_ss_c) = (0x4ef6u32, 0x4ef7u32, 0x4ef8u32);
    for h_ss in [h_ss_a, h_ss_b, h_ss_c] {
        let mut p = ss_p;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_ss,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            0
        );
    }

    let reg_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      eng: &mut TestEngine,
                      h_ss: u32,
                      slot: u64,
                      wait_val: u64| {
        let params_addr = 0x7ffe_2000u64;
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&params_addr.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&slot.to_le_bytes());
        p[8..16].copy_from_slice(&wait_val.to_le_bytes());
        let prep_call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        assert_eq!(
            node.prepare(&prep_call, &mut top),
            crate::rmapi::node::Step::Copy {
                address: params_addr,
                len: 32,
            }
        );
        assert_eq!(
            run_escape(node, os, eng, who, escape::RM_CONTROL, &mut top, &mut p),
            0
        );
    };

    // Register 20 distinct waiter slots (> 16 batch size) on surface A, plus surviving
    // alias waiters on B (slots 0 and 18) and C (slot 19).
    for slot in 0u64..20 {
        reg_waiter(&mut node, &mut os, &mut eng, h_ss_a, slot, 10 + slot);
    }
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_b, 0, 50);
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_b, 18, 70);
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_c, 19, 90);

    // Ordinary alias teardown of surface A with 20 dirty slots must batch-refresh all 20
    // slots directly WITHOUT arming `pending_semsurf_threshold_rescan`.
    let mut free_top = [0u8; 16];
    free_top[0..4].copy_from_slice(&cl.to_le_bytes());
    free_top[4..8].copy_from_slice(&sub.to_le_bytes());
    free_top[8..12].copy_from_slice(&h_ss_a.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_FREE,
            &mut free_top,
            &mut [],
        ),
        0
    );
    assert!(
        !node.classes.pending_semsurf_threshold_rescan_armed(),
        "ordinary >16-slot alias teardown must not arm full rescan"
    );
    assert!(!node.classes.has_pending_semsurf_thresholds());
    for slot in 0u64..20 {
        let expected = match slot {
            0 => 50,
            18 => 70,
            19 => 90,
            _ => u64::MAX,
        };
        assert_eq!(
            os.read_u64(tok_sem, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
            expected,
            "slot {slot} threshold mismatch after batched alias teardown"
        );
    }

    // Now trigger allocation-failure rescan while B and C both alias `tok_sem` with live
    // waiters on slots 18 and 19, and verify the linear rescan writes exact thresholds once
    // per unique backing and clears `pending_semsurf_threshold_rescan`.
    node.classes.fail_pending_semsurf_threshold_insert = true;
    {
        let mut bos = BusyWriteOs {
            inner: &mut os,
            busy_writes_left: 64,
        };
        let mut unreg_top = [0u8; 32];
        unreg_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unreg_top[4..8].copy_from_slice(&h_ss_b.to_le_bytes());
        unreg_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        unreg_top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
        unreg_top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut unreg_p = [0u8; 24];
        unreg_p[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg_p[8..16].copy_from_slice(&50u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut unreg_top,
                &mut unreg_p,
            ),
            0
        );
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
        assert_eq!(node.classes.pending_semsurf_threshold_count(), 0);
    }
    let writes_before = os.write_calls;
    let log_before = os.write_log.len();
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert!(!node.classes.has_pending_semsurf_thresholds());
    let expected_slots = (0x1000 / SEMSURF_STRIDE) as usize;
    assert_eq!(
        os.write_calls - writes_before,
        expected_slots,
        "deduplicated rescan must write each slot of the aliased backing exactly once"
    );
    let expected_writes: Vec<(super::memory::OsToken, u64)> = (0..expected_slots as u64)
        .map(|slot| (tok_sem, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF))
        .collect();
    assert_eq!(
        &os.write_log[log_before..],
        expected_writes.as_slice(),
        "deduplicated rescan must write every expected (backing_token, offset) slot exactly once"
    );
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert_eq!(
        os.read_u64(tok_sem, 18 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
        70
    );
    assert_eq!(
        os.read_u64(tok_sem, 19 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
        90
    );
}

#[test]
fn round15_semsurf_register_waiter_propagates_no_memory_from_atomic_pin() {
    struct OomPinOs<'a> {
        inner: &'a mut TestOs,
        fail_on_call: usize,
        pin_calls: usize,
        unpin_calls: usize,
        pinned_tokens: Vec<OsToken>,
        unpinned_tokens: Vec<OsToken>,
    }
    impl OsMemory for OomPinOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_write,
            kernel_read_u64_status,
            kernel_read_u32_status
        );
        fn pin_atomic_backing(
            &mut self,
            _gpu: u32,
            pages: OsToken,
            _offset: u64,
            _width: u64,
        ) -> Result<(), NvStatus> {
            self.pin_calls += 1;
            self.pinned_tokens.push(pages);
            if self.pin_calls == self.fail_on_call {
                return Err(status::NO_MEMORY);
            }
            Ok(())
        }
        fn unpin_atomic_backing(&mut self, _gpu: u32, pages: OsToken) {
            self.unpin_calls += 1;
            self.unpinned_tokens.push(pages);
        }
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(319, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let (h_sem, h_max) = (0x3efbu32, 0x3efcu32);
    for h in [h_sem, h_max] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let h_ss = 0x4efbu32;
    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
    ss_p[4..8].copy_from_slice(&h_max.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            h_ss,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_p,
        ),
        0
    );

    let tok_sem = match node.classes.memory.find(cl, h_sem).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system semaphore backing"),
    };
    let tok_max = match node.classes.memory.find(cl, h_max).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system maxSubmitted backing"),
    };
    assert_ne!(tok_sem, tok_max);

    // Fail the second pin (maxSubmitted backing) with NO_MEMORY: must roll back the first
    // pin (semaphore backing) and propagate `status::NO_MEMORY` unchanged (not `INVALID_STATE`).
    let mut oom_os = OomPinOs {
        inner: &mut os,
        fail_on_call: 2,
        pin_calls: 0,
        unpin_calls: 0,
        pinned_tokens: Vec::new(),
        unpinned_tokens: Vec::new(),
    };
    let params_addr = 0x7ffe_2000u64;
    let mut reg_top = [0u8; 32];
    reg_top[0..4].copy_from_slice(&cl.to_le_bytes());
    reg_top[4..8].copy_from_slice(&h_ss.to_le_bytes());
    reg_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    reg_top[16..24].copy_from_slice(&params_addr.to_le_bytes());
    reg_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut reg_p = [0u8; 32];
    reg_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg_p[16..24].copy_from_slice(&20u64.to_le_bytes());
    let prep_call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    assert_eq!(
        node.prepare(&prep_call, &mut reg_top),
        crate::rmapi::node::Step::Copy {
            address: params_addr,
            len: 32,
        }
    );
    assert_eq!(
        run_escape(
            &mut node,
            &mut oom_os,
            &mut eng,
            who,
            escape::RM_CONTROL,
            &mut reg_top,
            &mut reg_p,
        ),
        status::NO_MEMORY.0,
        "NO_MEMORY from waiter atomic backing pin must be propagated unchanged"
    );
    assert_eq!(oom_os.pin_calls, 2);
    assert_eq!(oom_os.pinned_tokens, vec![tok_sem, tok_max]);
    assert_eq!(
        oom_os.unpin_calls, 1,
        "first atomic backing pin must be rolled back when second pin fails with NO_MEMORY"
    );
    assert_eq!(
        oom_os.unpinned_tokens,
        vec![tok_sem],
        "rollback must unpin the first successfully pinned semaphore backing, not maxSubmitted"
    );
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn round16_semsurf_rescan_falls_back_allocation_free_on_scratch_oom() {
    struct TransientWriteOs<'a> {
        inner: &'a mut TestOs,
        allow_writes_before_busy: usize,
        busy_writes_left: usize,
    }
    impl OsMemory for TransientWriteOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_read_u64_status, kernel_read_u32_status);
        fn kernel_write(&mut self, g: u32, p: OsToken, o: u64, b: &[u8]) -> NvStatus {
            if self.allow_writes_before_busy > 0 {
                self.allow_writes_before_busy -= 1;
                return self.inner.kernel_write(g, p, o, b);
            }
            if self.busy_writes_left > 0 {
                self.busy_writes_left -= 1;
                return status::BUSY_RETRY;
            }
            self.inner.kernel_write(g, p, o, b)
        }
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0x1115)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(320, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let h_sem = 0x3efdu32;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            h_sem,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let tok_sem = match node.classes.memory.find(cl, h_sem).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };

    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
    let (h_ss_a, h_ss_b) = (0x4efdu32, 0x4efeu32);
    for h_ss in [h_ss_a, h_ss_b] {
        let mut p = ss_p;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_ss,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            0
        );
    }

    let reg_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      eng: &mut TestEngine,
                      h_ss: u32,
                      slot: u64,
                      wait_val: u64| {
        let params_addr = 0x7ffe_2000u64;
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&params_addr.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&slot.to_le_bytes());
        p[8..16].copy_from_slice(&wait_val.to_le_bytes());
        assert_eq!(
            run_escape(node, os, eng, who, escape::RM_CONTROL, &mut top, &mut p),
            0
        );
    };

    // Case 1: backings scratch allocation OOMs while surviving alias B waits on slot 0 at 20.
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_a, 0, 10);
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_b, 0, 20);
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 10);

    node.classes.fail_pending_semsurf_threshold_insert = true;
    {
        let mut bos = TransientWriteOs {
            inner: &mut os,
            allow_writes_before_busy: 0,
            busy_writes_left: 64,
        };
        let mut unreg_top = [0u8; 32];
        unreg_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unreg_top[4..8].copy_from_slice(&h_ss_a.to_le_bytes());
        unreg_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        unreg_top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
        unreg_top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut unreg_p = [0u8; 24];
        unreg_p[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg_p[8..16].copy_from_slice(&10u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut unreg_top,
                &mut unreg_p,
            ),
            0
        );
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 10);

    // Let slot 0 succeed and inject BUSY_RETRY on slot 1 for the rest of the flush; preserve
    // `log_before` across both the failing and recovery calls and verify recovery resumes at
    // slot 1 without rewriting slot 0.
    let expected_slots = (0x1000 / SEMSURF_STRIDE) as usize;
    let expected_writes: Vec<(super::memory::OsToken, u64)> = (0..expected_slots as u64)
        .map(|slot| (tok_sem, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF))
        .collect();
    let log_before = os.write_log.len();
    node.classes.fail_semsurf_rescan_backings = true;
    {
        let mut bos = TransientWriteOs {
            inner: &mut os,
            allow_writes_before_busy: 1,
            busy_writes_left: 64,
        };
        node.classes.flush_pending_semsurf_thresholds(&mut bos);
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    }
    assert_eq!(
        os.write_log.len() - log_before,
        1,
        "slot 0 must succeed before slot 1 hits BUSY_RETRY"
    );
    assert_eq!(
        os.write_log[log_before],
        (tok_sem, SEMSURF_MONITORED_FENCE_OFF)
    );
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);
    // Once OS writes succeed, backings-OOM fallback resumes at slot 1 in bounded
    // `MAX_UNBUFFERED_RESCAN_SLOTS` (64-slot) passes across the remaining 127 slots, updating
    // every expected `(token, offset)` slot exactly once without rewriting slot 0.
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(
        node.classes.pending_semsurf_threshold_rescan_armed(),
        "first 64-slot resumed unbuffered pass must pause mid-surface and keep rescan armed"
    );
    assert_eq!(
        os.write_log.len() - log_before,
        1 + super::gpu::MAX_UNBUFFERED_RESCAN_SLOTS
    );
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);
    assert_eq!(
        &os.write_log[log_before..],
        expected_writes.as_slice(),
        "backings-OOM fallback must resume at slot 1 and write every expected (token, offset) slot exactly once"
    );
    node.classes.fail_semsurf_rescan_backings = false;

    // Case 2: waiter-pair scratch allocation OOMs while surviving alias B waits on slot 0 at 30.
    reg_waiter(&mut node, &mut os, &mut eng, h_ss_b, 0, 30);
    {
        let mut bos = TransientWriteOs {
            inner: &mut os,
            allow_writes_before_busy: 0,
            busy_writes_left: 64,
        };
        let mut unreg_top = [0u8; 32];
        unreg_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unreg_top[4..8].copy_from_slice(&h_ss_b.to_le_bytes());
        unreg_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        unreg_top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
        unreg_top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut unreg_p = [0u8; 24];
        unreg_p[0..8].copy_from_slice(&0u64.to_le_bytes());
        unreg_p[8..16].copy_from_slice(&20u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut bos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut unreg_top,
                &mut unreg_p,
            ),
            0
        );
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    }
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);

    node.classes.fail_semsurf_rescan_waiters = true;
    let log_before_waiters = os.write_log.len();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(
        node.classes.pending_semsurf_threshold_rescan_armed(),
        "first waiter-OOM unbuffered pass must pause after 64 slots"
    );
    assert_eq!(
        os.write_log.len() - log_before_waiters,
        super::gpu::MAX_UNBUFFERED_RESCAN_SLOTS
    );
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 30);
    assert_eq!(
        &os.write_log[log_before_waiters..],
        expected_writes.as_slice(),
        "waiter-OOM fallback must write every expected (token, offset) slot exactly once"
    );
    node.classes.fail_semsurf_rescan_waiters = false;

    // Case 3: a new OOM rescan requested mid-way MUST NOT reset the in-progress cursor back
    // to slot 0 (which would starve later slots under continuous failures); instead it lets
    // the current pass finish slots 64..128 first and schedules a revisit pass over 0..128.
    node.classes.fail_semsurf_rescan_backings = true;
    let rec_b_id = node.classes.find(cl, h_ss_b).unwrap().instance;
    node.classes.record_pending_semsurf_threshold(rec_b_id, 0);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    let log_mid = os.write_log.len();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(
        &os.write_log[log_mid..],
        &expected_writes[..super::gpu::MAX_UNBUFFERED_RESCAN_SLOTS]
    );
    // Request a new OOM rescan mid-way: paused cursor stays at slot 64 and arms revisit.
    node.classes.record_pending_semsurf_threshold(rec_b_id, 0);
    let log_resume = os.write_log.len();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(
        node.classes.pending_semsurf_threshold_rescan_armed(),
        "finishing remaining slots 64..128 must keep rescan armed for revisit"
    );
    assert_eq!(
        &os.write_log[log_resume..],
        &expected_writes[super::gpu::MAX_UNBUFFERED_RESCAN_SLOTS..],
        "mid-rescan re-arm must finish remaining slots 64..128 before revisiting earlier slots"
    );
    let log_revisit = os.write_log.len();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(
        &os.write_log[log_revisit..],
        expected_writes.as_slice(),
        "revisit passes after finishing forward progress must rescan every slot 0..128"
    );
}

#[test]
fn round17_semsurf_native_64bit_rejects_max_mem_without_pinning_and_notify_subs() {
    let mut node = Box::new(Node::new());
    let gpu_id = 0x1117u32;
    let gpu_id_2 = 0x1118u32;
    node.gpus.add(ga106(0, gpu_id)).unwrap();
    node.gpus.add(ga106(1, gpu_id_2)).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(321, false, 0b11);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut dev2_block = device_block(cl);
    dev2_block[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev2) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev2_block);
    assert_eq!(st, 0);

    // 1) Native 64-bit Ampere rejects any nonzero hMaxSubmittedMem (both distinct and equal
    //    to hSemaphoreMem) with INVALID_PARAMETER BEFORE pinning either backing.
    for h in [0x3f01u32, 0x3f02u32] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_sem1 = match node.classes.memory.find(cl, 0x3f01).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing for 0x3f01"),
    };
    let tok_sem2 = match node.classes.memory.find(cl, 0x3f02).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing for 0x3f02"),
    };
    let pins_before = node.classes.memory.pin_export_calls;
    let mut p_distinct = [0u8; 16];
    p_distinct[0..4].copy_from_slice(&0x3f01u32.to_le_bytes());
    p_distinct[4..8].copy_from_slice(&0x3f02u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0x4f01,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_distinct,
        ),
        status::INVALID_PARAMETER.0
    );
    assert_eq!(
        node.classes.memory.pin_export_calls, pins_before,
        "rejected distinct hMaxSubmittedMem must never call pin_export"
    );
    assert_eq!(node.classes.memory.export_pin_count(), 0);
    let mut p_same = [0u8; 16];
    p_same[0..4].copy_from_slice(&0x3f01u32.to_le_bytes());
    p_same[4..8].copy_from_slice(&0x3f01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0x4f01,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_same,
        ),
        status::INVALID_PARAMETER.0
    );
    assert_eq!(
        node.classes.memory.pin_export_calls, pins_before,
        "rejected h_max == h_sem must never call pin_export"
    );
    assert_eq!(node.classes.memory.export_pin_count(), 0);
    // Freeing 0x3f02 and 0x3f01 each immediately releases its own OS token — proving neither
    // backing was pinned by either rejected construction.
    let mut free_top = [0u8; 16];
    free_top[0..4].copy_from_slice(&cl.to_le_bytes());
    free_top[4..8].copy_from_slice(&dev.to_le_bytes());
    free_top[8..12].copy_from_slice(&0x3f02u32.to_le_bytes());
    assert_eq!(os.kernel_read_u64_status(gpu_id, tok_sem2, 0), Ok(0));
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_FREE,
            &mut free_top,
            &mut [],
        ),
        0
    );
    assert_eq!(
        os.freed_pages,
        vec![tok_sem2],
        "freeing 0x3f02 must release tok_sem2 immediately"
    );
    assert_eq!(
        os.kernel_read_u64_status(gpu_id, tok_sem2, 0),
        Err(status::OBJECT_NOT_FOUND)
    );
    assert_eq!(
        os.kernel_write(gpu_id, tok_sem2, 0, &[0; 8]),
        status::OBJECT_NOT_FOUND
    );
    assert_eq!(
        os.kernel_cmpxchg_u64(gpu_id, tok_sem2, 0, 0, 1),
        Err(status::OBJECT_NOT_FOUND)
    );
    free_top[8..12].copy_from_slice(&0x3f01u32.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_FREE,
            &mut free_top,
            &mut [],
        ),
        0
    );
    assert_eq!(
        os.freed_pages,
        vec![tok_sem2, tok_sem1],
        "freeing 0x3f01 must release tok_sem1 immediately"
    );

    // Control: native 64-bit construction succeeds with hMaxSubmittedMem == 0 and acquires a pin.
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            0x3f01,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let mut p_ok = [0u8; 16];
    p_ok[0..4].copy_from_slice(&0x3f01u32.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            0x4f01,
            CLASS_SEMAPHORE_SURFACE,
            &mut p_ok,
        ),
        0
    );
    assert_eq!(node.classes.memory.pin_export_calls, pins_before + 1);
    assert_eq!(node.classes.memory.export_pin_count(), 1);

    // 2) Counted (gpu, notify_index) completion subscriptions across BIND_CHANNEL, duplicate
    //    bind rejection, rollback on engine failure, cross-GPU channel binding, full
    //    UNBIND_CHANNEL, and object teardown.
    let (ch1, ch2, ch_gpu2) = (0x6f11u32, 0x6f12u32, 0x6f13u32);
    assert_eq!(
        node.classes.insert_gsp_placeholder(cl, ch1, dev, 0xc76f),
        status::OK
    );
    assert_eq!(
        node.classes.insert_gsp_placeholder(cl, ch2, dev, 0xc76f),
        status::OK
    );
    assert_eq!(
        node.classes
            .insert_gsp_placeholder(cl, ch_gpu2, dev2, 0xc76f),
        status::OK
    );
    // Engine failure mid-list rolls back earlier index 12 and stores no binding.
    eng.fail_semsurf_notify_on = Some(13);
    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    bind[12..16].copy_from_slice(&13u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0002,
            0,
            &mut bind,
        ),
        status::INSUFFICIENT_RESOURCES.0
    );
    assert_eq!(eng.semsurf_notify_regs, vec![(gpu_id, 12)]);
    assert_eq!(eng.semsurf_notify_unregs, vec![(gpu_id, 12)]);
    eng.fail_semsurf_notify_on = None;
    eng.semsurf_notify_regs.clear();
    eng.semsurf_notify_unregs.clear();

    // Bind ch1 to [12, 13] -> registers 12 and 13 once (0 -> 1).
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0002,
            0,
            &mut bind,
        ),
        0
    );
    assert_eq!(eng.semsurf_notify_regs, vec![(gpu_id, 12), (gpu_id, 13)]);
    // Duplicate bind on ch1 returns INSERT_DUPLICATE_NAME without changing binding.
    bind[8..12].copy_from_slice(&15u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0002,
            0,
            &mut bind,
        ),
        status::INSERT_DUPLICATE_NAME.0
    );
    assert_eq!(eng.semsurf_notify_regs, vec![(gpu_id, 12), (gpu_id, 13)]);

    // Bind ch2 to [12, 14] -> shared index 12 is NOT double-registered (1 -> 2), 14 IS (0 -> 1).
    bind[0..4].copy_from_slice(&ch2.to_le_bytes());
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    bind[12..16].copy_from_slice(&14u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0002,
            0,
            &mut bind,
        ),
        0
    );
    assert_eq!(
        eng.semsurf_notify_regs,
        vec![(gpu_id, 12), (gpu_id, 13), (gpu_id, 14)]
    );

    // Cross-GPU channel bind: ch_gpu2 belongs to gpu_id_2 while 0x4f01 belongs to gpu_id.
    // The completion subscription must track under the channel's GPU (gpu_id_2).
    bind[0..4].copy_from_slice(&ch_gpu2.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0002,
            0,
            &mut bind,
        ),
        0
    );
    assert_eq!(
        eng.semsurf_notify_regs,
        vec![(gpu_id, 12), (gpu_id, 13), (gpu_id, 14), (gpu_id_2, 12)]
    );

    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(cl, 0x3f01).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let mut waiter = [0u8; 32];
    waiter[8..16].copy_from_slice(&5u64.to_le_bytes());
    waiter[16..24].copy_from_slice(&6u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0003,
            0,
            &mut waiter
        ),
        0
    );
    os.write_u64(pages, 0, 5);
    node.semsurf_event_callback(&mut os, gpu_id_2, 1);
    assert_eq!(os.read_u64(pages, 0), 6);
    assert!(!node.classes.has_semsurf_waiters());

    // Unbind ch1 passing only index [12]: removes FULL binding [12, 13] -> 13 drops 1 -> 0
    // (unregistered), 12 drops 2 -> 1 (still active via ch2).
    bind[0..4].copy_from_slice(&ch1.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0006,
            0,
            &mut bind,
        ),
        0
    );
    assert_eq!(eng.semsurf_notify_unregs, vec![(gpu_id, 13)]);
    // Repeating unbind on ch1 returns INVALID_OBJECT.
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            0x4f01,
            0x00da_0006,
            0,
            &mut bind,
        ),
        status::INVALID_OBJECT.0
    );

    // Freeing the semaphore surface releases ch2's remaining binding on gpu_id AND ch_gpu2's
    // cross-GPU binding on gpu_id_2.
    free_top[4..8].copy_from_slice(&sub.to_le_bytes());
    free_top[8..12].copy_from_slice(&0x4f01u32.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_FREE,
            &mut free_top,
            &mut [],
        ),
        0
    );
    assert_eq!(
        eng.semsurf_notify_unregs,
        vec![(gpu_id, 13), (gpu_id, 12), (gpu_id, 14), (gpu_id_2, 12)]
    );
}

#[test]
fn round18_resumed_rescan_preserves_pending_threshold_for_earlier_skipped_slots() {
    for test_unbuffered_resume in [true, false] {
        let mut node = Box::new(Node::new());
        node.gpus.add(ga106(0, 0x1119)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(323, true, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        let (h_sem, h_ss) = (0x3f30u32, 0x4f30u32);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h_sem,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
        let tok_sem = match node.classes.memory.find(cl, h_sem).unwrap().backing {
            super::memory::Backing::System { pages, .. } => pages,
            _ => panic!("expected system backing"),
        };
        let mut ss_p = [0u8; 16];
        ss_p[0..4].copy_from_slice(&h_sem.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_ss,
                CLASS_SEMAPHORE_SURFACE,
                &mut ss_p,
            ),
            0
        );
        let rec_id = node.classes.find(cl, h_ss).unwrap().instance;

        // Register waiters 10 and 20 on slot 0 -> threshold is 10.
        for wait_val in [10u64, 20u64] {
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&h_ss.to_le_bytes());
            top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            top[24..28].copy_from_slice(&32u32.to_le_bytes());
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&0u64.to_le_bytes());
            p[8..16].copy_from_slice(&wait_val.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    escape::RM_CONTROL,
                    &mut top,
                    &mut p
                ),
                0
            );
        }
        assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 10);

        // Arm full rescan (via OOM insert on slot 70) and pause it mid-surface at slot 64.
        node.classes.fail_pending_semsurf_threshold_insert = true;
        node.classes.record_pending_semsurf_threshold(rec_id, 70);
        node.classes.fail_pending_semsurf_threshold_insert = false;
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
        if test_unbuffered_resume {
            node.classes.fail_semsurf_rescan_backings = true;
        } else {
            node.classes.fail_semsurf_rescan_waiters = true;
        }
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(
            node.classes.pending_semsurf_threshold_rescan_armed(),
            "rescan must pause at slot 64"
        );
        if !test_unbuffered_resume {
            // Recover waiter scratch so the resumed pass runs buffered starting at slot 64.
            node.classes.fail_semsurf_rescan_waiters = false;
        }

        // Now unregister slot 0's waiter (10) while slot 0 fails transiently, queuing a
        // per-slot pending threshold entry for slot 0 WITHOUT resetting the rescan cursor.
        {
            let mut fos = ThresholdWriteFault {
                inner: &mut os,
                fail_token: tok_sem,
                offsets: WriteOffsets::Exact(SEMSURF_MONITORED_FENCE_OFF),
                fail_status: status::BUSY_RETRY,
                cmpxchg_u32_status: None,
            };
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&h_ss.to_le_bytes());
            top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
            top[24..28].copy_from_slice(&24u32.to_le_bytes());
            let mut p = [0u8; 24];
            p[0..8].copy_from_slice(&0u64.to_le_bytes());
            p[8..16].copy_from_slice(&10u64.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut fos,
                    &mut eng,
                    who,
                    escape::RM_CONTROL,
                    &mut top,
                    &mut p
                ),
                0
            );
            assert!(node.classes.has_pending_semsurf_threshold_entry(tok_sem, 0));

            // The direct retry takes one slot from the unbuffered rescan's shared budget.
            node.classes.flush_pending_semsurf_thresholds(&mut fos);
            if test_unbuffered_resume {
                assert!(node.classes.pending_semsurf_threshold_rescan_armed());
                node.classes.flush_pending_semsurf_thresholds(&mut fos);
            }
        }
        assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
        assert!(
            node.classes.has_pending_semsurf_threshold_entry(tok_sem, 0),
            "resumed rescan starting at slot 64 must not delete earlier slot 0 pending entry (unbuffered={test_unbuffered_resume})"
        );
        assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 10);

        // Recovery flush retries slot 0 and updates threshold to 20.
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(!node.classes.has_pending_semsurf_thresholds());
        assert_eq!(os.read_u64(tok_sem, SEMSURF_MONITORED_FENCE_OFF), 20);
    }
}

#[test]
fn round18_semsurf_lower_index_alias_and_construction_write_failure_preserve_threshold_refresh() {
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0x111a)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(324, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    // Allocate dummy surface in semsurfs[0] and target surface A in semsurfs[1].
    let (h_mem_dummy, h_mem_p) = (0x3f40u32, 0x3f41u32);
    let (h_ss_dummy, h_ss_a, h_ss_alias) = (0x4f40u32, 0x4f41u32, 0x4f42u32);
    for h in [h_mem_dummy, h_mem_p] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_p = match node.classes.memory.find(cl, h_mem_p).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };
    for (h_m, h_s) in [(h_mem_dummy, h_ss_dummy), (h_mem_p, h_ss_a)] {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&h_m.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_s,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            0
        );
    }

    // (a) Free dummy surface so semsurfs[0] is empty while target surface A sits at semsurfs[1].
    let mut free_top = [0u8; 16];
    free_top[0..4].copy_from_slice(&cl.to_le_bytes());
    free_top[4..8].copy_from_slice(&sub.to_le_bytes());
    free_top[8..12].copy_from_slice(&h_ss_dummy.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_FREE,
            &mut free_top,
            &mut [],
        ),
        0
    );

    // Register waiters on slot 100 (values 50 and 60) -> threshold = 50.
    let slot100_off = 100 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    for wait_val in [50u64, 60u64] {
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss_a.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&100u64.to_le_bytes());
        p[8..16].copy_from_slice(&wait_val.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut top,
                &mut p
            ),
            0
        );
    }
    assert_eq!(os.read_u64(tok_p, slot100_off), 50);

    // Unregister value 50 with pending-insert OOM -> arms full rescan; slot 100 stays 50.
    node.classes.fail_pending_semsurf_threshold_insert = true;
    {
        let mut fos = ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok_p,
            offsets: WriteOffsets::Exact(slot100_off),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        };
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss_a.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
        top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut p = [0u8; 24];
        p[0..8].copy_from_slice(&100u64.to_le_bytes());
        p[8..16].copy_from_slice(&50u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut fos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut top,
                &mut p
            ),
            0
        );
    }
    node.classes.fail_pending_semsurf_threshold_insert = false;
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());

    // Run one unbuffered pass (backings-OOM): pauses at semsurfs[1] slot 64; slot 100 is still 50.
    node.classes.fail_semsurf_rescan_backings = true;
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(os.read_u64(tok_p, slot100_off), 50);

    // Install a new monitored alias B for the same backing `tok_p`: it reuses semsurfs[0]
    // (a lower index than the paused cursor semsurfs[1]), while slot 100 write fails during
    // alias construction. Neither the paused rescan nor construction may drop slot 100.
    {
        let mut fos = ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok_p,
            offsets: WriteOffsets::Exact(slot100_off),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        };
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&h_mem_p.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut fos,
                &mut eng,
                who,
                cl,
                sub,
                h_ss_alias,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            0
        );
    }
    assert_eq!(os.read_u64(tok_p, slot100_off), 50);

    // Next flush must NOT skip semsurfs[1]'s unfinished slots 64..128 via `seen_earlier`!
    // Also seed a second slot in the unfinished range (slot 101, with NO per-slot retry entry)
    // so the resumed write log proves genuine rescan progress rather than only per-slot retry.
    let slot101_off = 101 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    os.write_u64(tok_p, slot101_off, 0xfeed_face);
    assert!(
        !node.classes.has_pending_semsurf_threshold_entry(tok_p, 101),
        "slot 101 must not have a per-slot retry entry"
    );
    assert_eq!(
        node.classes.pending_semsurf_threshold_count(),
        0,
        "failed construction threshold write must use rescan state without per-slot queue entries"
    );
    let log_resume = os.write_log.len();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert_eq!(
        os.write_log[log_resume..]
            .iter()
            .find(|&&(token, _)| token == tok_p),
        Some(&(tok_p, 64 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF))
    );
    assert!(
        os.write_log[log_resume..].contains(&(tok_p, slot100_off)),
        "resumed unbuffered pass must write unfinished slot 100 despite lower-index alias"
    );
    assert!(
        os.write_log[log_resume..].contains(&(tok_p, slot101_off)),
        "resumed unbuffered pass must advance through unfinished slot 101 without a per-slot retry entry"
    );
    assert_eq!(os.read_u64(tok_p, slot100_off), 60);
    assert_eq!(os.read_u64(tok_p, slot101_off), u64::MAX);
    // Drain any remaining revisit passes cleanly.
    for _ in 0..8 {
        if !node.classes.has_pending_semsurf_thresholds() {
            break;
        }
        node.classes.flush_pending_semsurf_thresholds(&mut os);
    }
    assert!(!node.classes.has_pending_semsurf_thresholds());
    node.classes.fail_semsurf_rescan_backings = false;

    // (b) Standalone failed threshold write during alias construction arms the resumable
    //     rescan state (starting from the first failed slot, with zero per-slot queue entries)
    //     and completes on recovery without rewriting earlier already-succeeded slots.
    let slot5_off = 5 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    let slot0_off = SEMSURF_MONITORED_FENCE_OFF;
    for (oom_insert, h_alias_extra) in [(false, 0x4f43u32), (true, 0x4f44u32)] {
        os.write_u64(tok_p, slot5_off, 0xdead_beef);
        node.classes.fail_pending_semsurf_threshold_insert = oom_insert;
        {
            let mut fos = ThresholdWriteFault {
                inner: &mut os,
                fail_token: tok_p,
                offsets: WriteOffsets::Exact(slot5_off),
                fail_status: status::NO_MEMORY,
                cmpxchg_u32_status: None,
            };
            let mut p = [0u8; 16];
            p[0..4].copy_from_slice(&h_mem_p.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut fos,
                    &mut eng,
                    who,
                    cl,
                    sub,
                    h_alias_extra,
                    CLASS_SEMAPHORE_SURFACE,
                    &mut p,
                ),
                0
            );
        }
        node.classes.fail_pending_semsurf_threshold_insert = false;
        assert_eq!(os.read_u64(tok_p, slot5_off), 0xdead_beef);
        assert!(
            node.classes.has_pending_semsurf_thresholds(),
            "failed threshold write during alias construction must arm retry (oom={oom_insert})"
        );
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
        assert_eq!(
            node.classes.pending_semsurf_threshold_count(),
            0,
            "construction must arm range rescan instead of queuing per-slot entries"
        );
        let log_rec = os.write_log.len();
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(!node.classes.has_pending_semsurf_thresholds());
        assert!(
            !os.write_log[log_rec..].contains(&(tok_p, slot0_off)),
            "rescan armed from failed slot 5 must not rewrite earlier succeeded slot 0"
        );
        assert!(os.write_log[log_rec..].contains(&(tok_p, slot5_off)));
        assert_eq!(os.read_u64(tok_p, slot5_off), u64::MAX);
    }
}

#[test]
fn round18_semsurf_rescan_retries_earlier_failed_backing_after_later_backing_pauses() {
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0x111b)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(325, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let (h_mem_a, h_mem_b) = (0x3f50u32, 0x3f51u32);
    let (h_ss_a, h_ss_b) = (0x4f50u32, 0x4f51u32);
    for h in [h_mem_a, h_mem_b] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let tok_a = match node.classes.memory.find(cl, h_mem_a).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing A"),
    };
    let tok_b = match node.classes.memory.find(cl, h_mem_b).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing B"),
    };
    assert!(tok_a < tok_b, "backing A must sort before backing B");
    for (h_m, h_s) in [(h_mem_a, h_ss_a), (h_mem_b, h_ss_b)] {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&h_m.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                h_s,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            0
        );
    }

    // Backing A waits on slot 0 at 10 and 20 (threshold = 10); Backing B waits at 30.
    for (h_s, val) in [(h_ss_a, 10u64), (h_ss_a, 20u64), (h_ss_b, 30u64)] {
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_s.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&0u64.to_le_bytes());
        p[8..16].copy_from_slice(&val.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut top,
                &mut p
            ),
            0
        );
    }
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 10);

    // Unregister A's waiter 10 under NO_MEMORY + pending-insert OOM -> arms rescan; A stays 10.
    node.classes.fail_pending_semsurf_threshold_insert = true;
    {
        let mut fos = ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok_a,
            offsets: WriteOffsets::Suffix(0),
            fail_status: status::NO_MEMORY,
            cmpxchg_u32_status: None,
        };
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss_a.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
        top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut p = [0u8; 24];
        p[0..8].copy_from_slice(&0u64.to_le_bytes());
        p[8..16].copy_from_slice(&10u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut fos,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut top,
                &mut p
            ),
            0
        );
    }
    node.classes.fail_pending_semsurf_threshold_insert = false;
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());

    // The first pass scans backing A. The second uses its budget on unbuffered backing B.
    node.classes.fail_semsurf_rescan_waiters_pages = tok_b;
    {
        let mut fos = ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok_a,
            offsets: WriteOffsets::Suffix(0),
            fail_status: status::NO_MEMORY,
            cmpxchg_u32_status: None,
        };
        for _ in 0..2 {
            node.classes.flush_pending_semsurf_thresholds(&mut fos);
        }
    }
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 10);

    // Once writes recover, the forward pass finishes B and leaves A armed for retry.
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(
        node.classes.pending_semsurf_threshold_rescan_armed(),
        "finishing paused backing B must keep rescan armed to revisit earlier failed backing A"
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 10);

    node.classes.fail_semsurf_rescan_waiters_pages = 0;
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 20);
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert!(!node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(os.read_u64(tok_b, SEMSURF_MONITORED_FENCE_OFF), 30);
}

#[test]
fn round19_semsurf_construct_failure_arms_range_rescan_without_per_slot_queue() {
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0x111b)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(326, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let h_mem = 0x3f60u32;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev,
            h_mem,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let tok = match node.classes.memory.find(cl, h_mem).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };

    // Fail slot 10 during construction while the preceding slots succeed.
    let slot10_off = 10 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    let slot20_off = 20 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    let slot127_off = 127 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    for slot in 0..128u64 {
        os.write_u64(
            tok,
            slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF,
            0x1111_0000 + slot,
        );
    }
    let h_ss = 0x4f60u32;
    for insert_fails in [true, false] {
        node.classes.fail_entry_insert = insert_fails;
        let mut fos = ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok,
            offsets: WriteOffsets::Exact(slot10_off),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        };
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&h_mem.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut fos,
                &mut eng,
                who,
                cl,
                sub,
                h_ss,
                CLASS_SEMAPHORE_SURFACE,
                &mut p,
            ),
            if insert_fails {
                status::INSUFFICIENT_RESOURCES.0
            } else {
                0
            }
        );
        assert_eq!(fos.inner.semsurf_work_wakes, usize::from(!insert_fails));
    }
    // Direct writes for slots 0..10 succeeded; slots 10..128 are deferred via range rescan
    // with ZERO per-slot entries in `pending_semsurf_thresholds`.
    for slot in 0..10u64 {
        assert_eq!(
            os.read_u64(tok, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
            u64::MAX
        );
    }
    assert_eq!(os.read_u64(tok, slot10_off), 0x1111_0000 + 10);
    assert_eq!(os.read_u64(tok, slot127_off), 0x1111_0000 + 127);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
    assert_eq!(
        node.classes.pending_semsurf_threshold_count(),
        0,
        "bulk construction failures must not populate per-slot retry queue"
    );

    os.write_u64(tok, slot20_off, 0x2222_0020);
    let log_flush = os.write_log.len();
    {
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&20u64.to_le_bytes());
        p[8..16].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut top,
                &mut p,
            ),
            0
        );
    }
    assert_eq!(&os.write_log[log_flush..], &[(tok, slot20_off)]);
    assert!(node.classes.has_pending_semsurf_thresholds());
    assert_eq!(os.read_u64(tok, slot20_off), 42);
    os.write_u64(tok, slot20_off, 0x2222_0020);
    let log_rescan = os.write_log.len();
    node.classes.fail_semsurf_rescan_backings = true;
    node.classes
        .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
            inner: &mut os,
            fail_token: tok,
            offsets: WriteOffsets::Exact(slot10_off),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        });
    assert_eq!(os.read_u64(tok, slot20_off), 0x2222_0020);
    assert!(node.classes.has_pending_semsurf_thresholds());
    for _ in 0..3 {
        let start = os.write_log.len();
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(os.write_log.len() - start <= MAX_UNBUFFERED_RESCAN_SLOTS);
    }
    assert!(os.write_log[log_rescan..].contains(&(tok, slot20_off)));
    assert!(!node.classes.has_pending_semsurf_thresholds());
    for slot in 0..10u64 {
        assert!(
            !os.write_log[log_flush..]
                .contains(&(tok, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF)),
            "already-succeeded slot {slot} must not be rewritten by range rescan"
        );
    }
    for slot in 10..128 {
        let offset = slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
        let expected = if slot == 20 { 42 } else { u64::MAX };
        assert_eq!(os.read_u64(tok, offset), expected, "slot {slot}");
    }
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub,
            h_ss + 1,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(h_mem),
        ),
        0
    );
    assert_eq!(os.semsurf_work_wakes, 1);
}

#[test]
fn round19_semsurf_failed_threshold_record_preserves_in_progress_rescan_forward_progress() {
    // Test both (false = unbuffered full-rescan cursor via backings OOM) and
    // (true = backing-level unbuffered cursor via waiter-pair OOM on backing B).
    for backing_level_pause in [false, true] {
        let mut node = Box::new(Node::new());
        node.gpus.add(ga106(0, 0x111b)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(327, true, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let (h_mem_a, h_mem_b) = (0x3f70u32, 0x3f71u32);
        let (h_ss_a, h_ss_b) = (0x4f70u32, 0x4f71u32);
        for h in [h_mem_a, h_mem_b] {
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_SYSTEM,
                    &mut sysmem_params(0x1000),
                ),
                0
            );
        }
        let tok_a = match node.classes.memory.find(cl, h_mem_a).unwrap().backing {
            super::memory::Backing::System { pages, .. } => pages,
            _ => panic!("expected system backing A"),
        };
        let tok_b = match node.classes.memory.find(cl, h_mem_b).unwrap().backing {
            super::memory::Backing::System { pages, .. } => pages,
            _ => panic!("expected system backing B"),
        };
        assert!(tok_a < tok_b);
        for (h_m, h_s) in [(h_mem_a, h_ss_a), (h_mem_b, h_ss_b)] {
            let mut p = [0u8; 16];
            p[0..4].copy_from_slice(&h_m.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    sub,
                    h_s,
                    CLASS_SEMAPHORE_SURFACE,
                    &mut p,
                ),
                0
            );
        }

        let slot0_off = SEMSURF_MONITORED_FENCE_OFF;
        let slot100_off = 100 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
        // Register waiters on A slot 0 (10, 20) and B slot 100 (50, 60).
        for (h_s, slot, val) in [
            (h_ss_a, 0u64, 10u64),
            (h_ss_a, 0u64, 20u64),
            (h_ss_b, 100u64, 50u64),
            (h_ss_b, 100u64, 60u64),
        ] {
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&h_s.to_le_bytes());
            top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            top[24..28].copy_from_slice(&32u32.to_le_bytes());
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&slot.to_le_bytes());
            p[8..16].copy_from_slice(&val.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    escape::RM_CONTROL,
                    &mut top,
                    &mut p,
                ),
                0
            );
        }
        assert_eq!(os.read_u64(tok_a, slot0_off), 10);
        assert_eq!(os.read_u64(tok_b, slot100_off), 50);

        // Unregister B slot 100 waiter 50 with pending-insert OOM -> arms rescan; B slot 100 stays 50.
        node.classes.fail_pending_semsurf_threshold_insert = true;
        {
            let mut fos = ThresholdWriteFault {
                inner: &mut os,
                fail_token: tok_b,
                offsets: WriteOffsets::Exact(slot100_off),
                fail_status: status::BUSY_RETRY,
                cmpxchg_u32_status: None,
            };
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&h_ss_b.to_le_bytes());
            top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
            top[24..28].copy_from_slice(&24u32.to_le_bytes());
            let mut p = [0u8; 24];
            p[0..8].copy_from_slice(&100u64.to_le_bytes());
            p[8..16].copy_from_slice(&50u64.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut fos,
                    &mut eng,
                    who,
                    escape::RM_CONTROL,
                    &mut top,
                    &mut p,
                ),
                0
            );
        }
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());

        // Advance rescan so it pauses at backing B slot 64 (having completed backing A).
        if backing_level_pause {
            node.classes.fail_semsurf_rescan_waiters_pages = tok_b;
            for _ in 0..2 {
                node.classes.flush_pending_semsurf_thresholds(&mut os);
            }
        } else {
            node.classes.fail_semsurf_rescan_backings = true;
            // 3 x 64-slot batches: A[0..64], A[64..128], B[0..64] -> paused at B slot 64.
            for _ in 0..3 {
                node.classes.flush_pending_semsurf_thresholds(&mut os);
            }
        }
        assert!(node.classes.pending_semsurf_threshold_rescan_armed());
        assert_eq!(os.read_u64(tok_b, slot100_off), 50);

        // Mid-pass failure on earlier backing A slot 0 (with pending-insert OOM) calls
        // `arm_semsurf_threshold_rescan()`. It MUST preserve the paused cursor at B slot 64!
        {
            let mut fos = ThresholdWriteFault {
                inner: &mut os,
                fail_token: tok_a,
                offsets: WriteOffsets::Exact(slot0_off),
                fail_status: status::NO_MEMORY,
                cmpxchg_u32_status: None,
            };
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&h_ss_a.to_le_bytes());
            top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_2100u64.to_le_bytes());
            top[24..28].copy_from_slice(&24u32.to_le_bytes());
            let mut p = [0u8; 24];
            p[0..8].copy_from_slice(&0u64.to_le_bytes());
            p[8..16].copy_from_slice(&10u64.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut fos,
                    &mut eng,
                    who,
                    escape::RM_CONTROL,
                    &mut top,
                    &mut p,
                ),
                0
            );
        }
        node.classes.fail_pending_semsurf_threshold_insert = false;
        assert_eq!(os.read_u64(tok_a, slot0_off), 10);

        // Next flush MUST continue forward on backing B slots 64..128 (updating B slot 100
        // to 60 without rewinding to backing A slot 0), and keep rescan armed for revisit.
        let log_forward = os.write_log.len();
        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(
            !os.write_log[log_forward..].contains(&(tok_a, slot0_off)),
            "mid-pass failure must not reset paused rescan back to earlier backing A (backing_level={backing_level_pause})"
        );
        assert!(
            os.write_log[log_forward..].contains(&(tok_b, slot100_off)),
            "paused rescan must advance forward to B slot 100 (backing_level={backing_level_pause})"
        );
        assert_eq!(os.read_u64(tok_b, slot100_off), 60);
        assert!(
            node.classes.pending_semsurf_threshold_rescan_armed(),
            "revisit must stay armed after finishing forward pass (backing_level={backing_level_pause})"
        );
        assert_eq!(os.read_u64(tok_a, slot0_off), 10);

        // Subsequent revisit passes update earlier backing A slot 0 to 20 and clear rescan.
        node.classes.fail_semsurf_rescan_waiters_pages = 0;
        for _ in 0..8 {
            if !node.classes.has_pending_semsurf_thresholds() {
                break;
            }
            node.classes.flush_pending_semsurf_thresholds(&mut os);
        }
        assert!(!node.classes.has_pending_semsurf_thresholds());
        assert_eq!(os.read_u64(tok_a, slot0_off), 20);
        assert_eq!(os.read_u64(tok_b, slot100_off), 60);
    }
}

#[test]
fn round20_gpu_teardown_retires_unsatisfied_auto_update_waiters_and_releases_pins() {
    use super::memory::OsToken;

    let mut node = Box::new(Node::new());
    let g_a = ga106(0, 0x111b);
    let g_b = ga106(1, 0x222c);
    let gpu_a = g_a.card.gpu_id;
    let gpu_b = g_b.card.gpu_id;
    node.gpus.add(g_a).unwrap();
    node.gpus.add(g_b).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();

    let who = caller(327, true, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();

    let cl = root(&mut node, &who);
    let dev_a_p = device_block(cl);
    let (st, dev_a) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_a_p);
    assert_eq!(st, 0);
    let (st, sub_a) = alloc(&mut node, &who, dev_a, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let mut dev_b_p = device_block(cl);
    dev_b_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (st, dev_b) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_b_p);
    assert_eq!(st, 0);
    let (st, sub_b) = alloc(&mut node, &who, dev_b, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    // Allocate sysmem backings and monitored semaphore surfaces on GPU A and GPU B.
    let (h_mem_a, h_mem_b) = (0x3fa1u32, 0x3fb1u32);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev_a,
            h_mem_a,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev_b,
            h_mem_b,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let tok_a = match node.classes.memory.find(cl, h_mem_a).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing A"),
    };
    let tok_b = match node.classes.memory.find(cl, h_mem_b).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing B"),
    };

    let (h_ss_a, h_ss_b) = (0x4fa1u32, 0x4fb1u32);
    let mut ss_a_p = [0u8; 16];
    ss_a_p[0..4].copy_from_slice(&h_mem_a.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_a,
            h_ss_a,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_a_p,
        ),
        0
    );
    let mut ss_b_p = [0u8; 16];
    ss_b_p[0..4].copy_from_slice(&h_mem_b.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_b,
            h_ss_b,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_b_p,
        ),
        0
    );

    // Register unsatisfied auto-update waiters (new_val > wait_val) on BOTH GPU A and GPU B.
    // Each auto-update waiter pins its backing against incompatible sync-required DMA.
    let register_auto_waiter = |node: &mut Node,
                                os: &mut TestOs,
                                eng: &mut TestEngine,
                                h_ss: u32,
                                wait_val: u64,
                                new_val: u64| {
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&cl.to_le_bytes());
        top[4..8].copy_from_slice(&h_ss.to_le_bytes());
        top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2200u64.to_le_bytes());
        top[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut p = [0u8; 32];
        p[0..8].copy_from_slice(&0u64.to_le_bytes()); // slot 0
        p[8..16].copy_from_slice(&wait_val.to_le_bytes());
        p[16..24].copy_from_slice(&new_val.to_le_bytes());
        assert_eq!(
            run_escape(node, os, eng, who, escape::RM_CONTROL, &mut top, &mut p),
            0
        );
    };
    register_auto_waiter(&mut node, &mut os, &mut eng, h_ss_a, 40, 41);
    register_auto_waiter(&mut node, &mut os, &mut eng, h_ss_b, 50, 51);

    let active_pins = |os: &TestOs, tok: OsToken| -> isize {
        let pins = os.atomic_pins.iter().filter(|&&t| t == tok).count();
        let unpins = os.atomic_unpins.iter().filter(|&&t| t == tok).count();
        pins as isize - unpins as isize
    };
    assert_eq!(
        active_pins(&os, tok_a),
        1,
        "GPU A auto-update waiter pins backing A"
    );
    assert_eq!(
        active_pins(&os, tok_b),
        1,
        "GPU B auto-update waiter pins backing B"
    );
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 40);
    assert_eq!(os.read_u64(tok_b, SEMSURF_MONITORED_FENCE_OFF), 50);

    // Simulate GSP session teardown on GPU A while the surface backing survives:
    // `retire_semsurf_waiters_for_gpu` must retire GPU A's unsatisfied waiter, release its
    // atomic backing pin (lifting the incompatible-DMA veto), reconcile its monitored
    // threshold back to u64::MAX, and leave GPU B's waiter and atomic pin untouched.
    let retired = node.retire_semsurf_waiters_for_gpu(gpu_a, &mut os);
    assert_eq!(retired, 1);
    assert_eq!(
        active_pins(&os, tok_a),
        0,
        "GPU A teardown must release auto-update atomic pin (lifting DMA veto)"
    );
    assert_eq!(
        os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF),
        u64::MAX,
        "GPU A monitored threshold must be reconciled after waiter retirement"
    );
    assert_eq!(
        active_pins(&os, tok_b),
        1,
        "surviving GPU B auto-update waiter pin must stay intact"
    );
    assert_eq!(
        os.read_u64(tok_b, SEMSURF_MONITORED_FENCE_OFF),
        50,
        "surviving GPU B monitored threshold must stay intact"
    );
    assert!(node.classes.has_semsurf_waiters());

    // Second teardown pass on GPU A is idempotent (no double-unpin).
    assert_eq!(node.retire_semsurf_waiters_for_gpu(gpu_a, &mut os), 0);
    assert_eq!(active_pins(&os, tok_a), 0);
    assert_eq!(
        os.atomic_unpins.iter().filter(|&&t| t == tok_a).count(),
        1,
        "teardown must not double-unpin retired waiter"
    );

    // Detach GPU A while a duplicate under GPU B's subdevice has a waiter on backing A. Stock
    // `gpuresCopyConstruct` keeps the source GPU on the duplicate, and `rmapiDelPendingDevices`
    // frees only GPU A's device subtree, so the duplicate and its waiter survive the detach.
    let alias = 0x4fa2u32;
    let mut dup = [0u8; 28];
    for (i, value) in [cl, sub_b, alias, cl, h_ss_a].into_iter().enumerate() {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_DUP_OBJECT,
            &mut dup,
            &mut []
        ),
        0
    );
    register_auto_waiter(&mut node, &mut os, &mut eng, h_ss_a, 70, 71);
    register_auto_waiter(&mut node, &mut os, &mut eng, alias, 80, 81);
    assert_eq!(active_pins(&os, tok_a), 2);
    let dup_entry = node.classes.find(cl, alias).unwrap();
    assert_eq!((dup_entry.parent, dup_entry.gpu_id), (sub_b, gpu_a));
    assert_eq!(node.detach_full(&mut os, &mut eng, gpu_a), 1);
    let dup_entry = node.classes.find(cl, alias).unwrap();
    assert_eq!((dup_entry.parent, dup_entry.gpu_id), (sub_b, gpu_a));
    assert_eq!(os.read_u64(tok_a, SEMSURF_MONITORED_FENCE_OFF), 80);
    assert_eq!(active_pins(&os, tok_a), 1);

    // GPU B completion does not service a duplicate that keeps GPU A.
    os.write_u64(tok_a, 0, 80);
    let mut fired = [FiredSemWaiter::default()];
    assert_eq!(
        node.classes
            .poll_semsurf_waiters(Some(gpu_b), &mut os, &mut fired),
        0
    );
    assert_eq!(os.read_u64(tok_a, 0), 80);
    assert_eq!(active_pins(&os, tok_a), 1);

    // Freeing the last reference removes its waiters (`semsurfDestruct`) and releases backing A.
    assert_eq!(
        free_handle(&mut node, &mut os, &mut eng, who, cl, sub_b, alias),
        0
    );
    assert_eq!(active_pins(&os, tok_a), 0);
    assert!(os.freed_pages.contains(&tok_a));
    assert_eq!(active_pins(&os, tok_b), 1);
    assert!(node.classes.has_semsurf_waiters());
}

#[test]
fn gsp_gpu_teardown_frees_duplicates_parented_under_the_gpu_whatever_their_source() {
    let mut node = Box::new(Node::new());
    let g_a = ga106(0, 0x111d);
    let g_b = ga106(1, 0x222d);
    let (gpu_a, gpu_b) = (g_a.card.gpu_id, g_b.card.gpu_id);
    node.gpus.add(g_a).unwrap();
    node.gpus.add(g_b).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(328, true, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let cl = root(&mut node, &who);
    let (_, sub_a) = subdevice_on(&mut node, &who, cl, 0);
    let (dev_b, sub_b) = subdevice_on(&mut node, &who, cl, 1);
    let (backing, surface, alias) = (0x3fc1u32, 0x4fc1u32, 0x4fc2u32);
    let mut params = sysmem_params(0x1000);
    let mut ss = surface_params(backing);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            dev_b,
            backing,
            memory::CLASS_SYSTEM,
            &mut params
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            sub_b,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss
        ),
        0
    );
    let tok = match node.classes.memory.find(cl, backing).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };
    let mut dup = [0u8; 28];
    for (i, value) in [cl, sub_a, alias, cl, surface].into_iter().enumerate() {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_DUP_OBJECT,
            &mut dup,
            &mut []
        ),
        0
    );
    let dup_entry = node.classes.find(cl, alias).unwrap();
    assert_eq!((dup_entry.parent, dup_entry.gpu_id), (sub_a, gpu_b));
    let nested = 0x4fc3u32;
    let mut dup = [0u8; 28];
    for (i, value) in [cl, alias, nested, cl, surface].into_iter().enumerate() {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_DUP_OBJECT,
            &mut dup,
            &mut []
        ),
        0
    );
    let nested_entry = node.classes.find(cl, nested).unwrap();
    assert_eq!((nested_entry.parent, nested_entry.gpu_id), (alias, gpu_b));
    // `sub_a` is depth 2 and `nested` depth 4: the chain fills depths 5 through `MAX_RESOURCE_DEPTH`.
    let chain = 0x4d00u32..(0x4d00 + u32::from(super::server::MAX_RESOURCE_DEPTH) - 4);
    for handle in chain.clone() {
        let parent = if handle == chain.start {
            nested
        } else {
            handle - 1
        };
        let mut dup = [0u8; 28];
        for (i, value) in [cl, parent, handle, cl, surface].into_iter().enumerate() {
            dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup,
                &mut []
            ),
            0
        );
    }
    let too_deep = chain.end;
    let mut dup = [0u8; 28];
    for (i, value) in [cl, too_deep - 1, too_deep, cl, surface]
        .into_iter()
        .enumerate()
    {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let st = run_escape(
        &mut node,
        &mut os,
        &mut eng,
        who,
        escape::RM_DUP_OBJECT,
        &mut dup,
        &mut [],
    );
    assert_eq!(st, status::INVALID_OBJECT_PARENT.0);
    assert!(node.classes.find(cl, too_deep).is_none());
    assert!(node.server.resource_meta(cl, too_deep).is_none());
    let mut top = [0u8; 32];
    top[0..4].copy_from_slice(&cl.to_le_bytes());
    top[4..8].copy_from_slice(&alias.to_le_bytes());
    top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    top[16..24].copy_from_slice(&0x7ffe_2200u64.to_le_bytes());
    top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut waiter = [0u8; 32];
    waiter[8..16].copy_from_slice(&40u64.to_le_bytes());
    waiter[16..24].copy_from_slice(&41u64.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_CONTROL,
            &mut top,
            &mut waiter
        ),
        0
    );
    assert!(node.classes.has_semsurf_waiters());
    assert_eq!(os.atomic_pins.iter().filter(|&&t| t == tok).count(), 1);

    // Stock `rmapiDelPendingDevices` frees GPU A's device subtree, which holds the duplicate.
    assert_eq!(node.detach_full(&mut os, &mut eng, gpu_a), 1);
    for handle in [sub_a, alias, nested].into_iter().chain(chain) {
        assert!(node.classes.find(cl, handle).is_none());
        assert!(node.server.resource_meta(cl, handle).is_none());
    }
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.atomic_unpins.iter().filter(|&&t| t == tok).count(), 1);
    assert_eq!(node.classes.find(cl, surface).unwrap().gpu_id, gpu_b);
}

fn dup_semsurf(
    node: &mut Node,
    os: &mut dyn OsMemory,
    who: Caller,
    cl: u32,
    parent: u32,
    handle: u32,
    src: u32,
) {
    let mut dup = [0u8; 28];
    for (i, value) in [cl, parent, handle, cl, src].into_iter().enumerate() {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut eng = TestEngine::active();
    assert_eq!(
        run_escape(
            node,
            os,
            &mut eng,
            who,
            escape::RM_DUP_OBJECT,
            &mut dup,
            &mut []
        ),
        0
    );
}

#[test]
fn semsurf_ownership_comes_only_from_a_device_and_cancels_on_the_owner_ring() {
    struct CancelOs<'a> {
        inner: &'a mut TestOs,
        canceled: Vec<(u32, u32, u32)>,
    }
    impl OsMemory for CancelOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read_u64_status, kernel_write);

        fn cancel_kernel_event(&mut self, gpu: u32, client: u32, handle: u32) {
            self.canceled.push((gpu, client, handle));
        }
    }

    let mut node = Box::new(Node::new());
    let g_a = ga106(0, 0x131d);
    let g_b = ga106(1, 0x232d);
    let (gpu_a, gpu_b) = (g_a.card.gpu_id, g_b.card.gpu_id);
    node.gpus.add(g_a).unwrap();
    node.gpus.add(g_b).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(329, true, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let cl = root(&mut node, &who);
    let (dev_a, sub_a) = subdevice_on(&mut node, &who, cl, 0);
    let (dev_b, sub_b) = subdevice_on(&mut node, &who, cl, 1);
    let (surface_a, surface_b) = (0x4e01u32, 0x4e02u32);
    for (device, sub, backing, surface) in [
        (dev_a, sub_a, 0x3e01u32, surface_a),
        (dev_b, sub_b, 0x3e02, surface_b),
    ] {
        let class_params = [
            (
                device,
                backing,
                memory::CLASS_SYSTEM,
                sysmem_params(0x1000).to_vec(),
            ),
            (
                sub,
                surface,
                CLASS_SEMAPHORE_SURFACE,
                surface_params(backing).to_vec(),
            ),
        ];
        for (parent, handle, class, mut params) in class_params {
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    parent,
                    handle,
                    class,
                    &mut params
                ),
                0
            );
        }
    }

    // An alias parented by the client sits outside every device and belongs to its source GPU A;
    // a duplicate of B's surface under that alias inherits no device and stays on its own GPU B.
    let (outside, child, under_a) = (0x4e03u32, 0x4e04u32, 0x4e05u32);
    dup_semsurf(&mut node, &mut os, who, cl, cl, outside, surface_a);
    dup_semsurf(&mut node, &mut os, who, cl, outside, child, surface_b);
    dup_semsurf(&mut node, &mut os, who, cl, sub_a, under_a, surface_b);
    assert_eq!(node.classes.gpu_owner(cl, outside), Some(gpu_a));
    assert_eq!(node.classes.gpu_owner(cl, child), Some(gpu_b));
    assert_eq!(node.classes.find(cl, under_a).unwrap().gpu_id, gpu_b);
    assert_eq!(node.classes.gpu_owner(cl, under_a), Some(gpu_a));

    // Freeing a duplicate cancels its callbacks on the ring of the GPU that queued them.
    let mut cancel_os = CancelOs {
        inner: &mut os,
        canceled: Vec::new(),
    };
    assert_eq!(
        free_handle(&mut node, &mut cancel_os, &mut eng, who, cl, sub_a, under_a),
        0
    );
    assert_eq!(cancel_os.canceled, [(gpu_a, cl, under_a)]);

    node.classes
        .remove_gpu_except(gpu_b, |_| false, &mut cancel_os, &mut eng);
    assert!(node.classes.find(cl, child).is_none());
    assert!(node.classes.find(cl, outside).is_some());
    assert!(cancel_os.canceled.contains(&(gpu_b, cl, child)));
}

#[test]
fn fd_import_refuses_a_handle_held_by_a_forwarded_device() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let exporter = caller(321, false, 1);
    let (source_client, source_surface, _) =
        monitored_surface(&mut node, &mut os, &mut eng, exporter);
    node.gpus.add(ga106(1, 0x141d)).unwrap();
    node.gpu_open(1).unwrap();
    let importer = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        ..caller(0, true, 0b11)
    };
    let client = root(&mut node, &importer);
    let (device, parent) = (0x1002, 0x2002);
    let mut device_params = device_block(client);
    device_params[..4].copy_from_slice(&1u32.to_le_bytes());
    for (handle, parent, class, params) in [
        (device, client, CLASS_DEVICE, device_params.as_mut_slice()),
        (parent, device, CLASS_SUBDEVICE, &mut [0; 4]),
    ] {
        assert_eq!(
            alloc_with(
                &mut node, &mut os, &mut eng, importer, client, parent, handle, class, params
            ),
            0
        );
    }
    let source = node.classes.find(source_client, source_surface).unwrap();

    // `on_gsp_legacy_object_alloc` records a forwarded device only in `classes`.
    let forwarded = 0x4f12u32;
    let mirror = Entry {
        handle: forwarded,
        parent: client,
        gpu_id: source.gpu_id,
        ..node.classes.find(client, device).unwrap()
    };
    node.classes.insert_entry(mirror).unwrap();

    let source_device = node
        .classes
        .find(source_client, source.parent)
        .unwrap()
        .parent;
    let fd = 9i32;
    os.ctl_fds.push((fd, 0xfd00_0009));
    let mut export = [0; 24];
    export[0..4].copy_from_slice(&1u32.to_le_bytes());
    export[4..8].copy_from_slice(&source_device.to_le_bytes());
    export[12..16].copy_from_slice(&source_surface.to_le_bytes());
    export[16..20].copy_from_slice(&fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            exporter,
            source_client,
            source_client,
            0x3d05,
            0,
            &mut export
        ),
        0
    );
    // Stock `clientValidateNewResourceHandle` looks the requested handle up in the client's
    // single resource map, which holds the forwarded device too.
    let mut import = [0; 20];
    import[0..4].copy_from_slice(&fd.to_le_bytes());
    import[4..8].copy_from_slice(&1u32.to_le_bytes());
    import[12..16].copy_from_slice(&parent.to_le_bytes());
    import[16..20].copy_from_slice(&forwarded.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            importer,
            client,
            client,
            0x3d06,
            0,
            &mut import
        ),
        status::INSERT_DUPLICATE_NAME.0
    );
    let held = node.classes.find(client, forwarded).unwrap();
    assert_eq!((held.kind, held.gpu_id), (Kind::Device, source.gpu_id));
    assert!(node.server.resource_meta(client, forwarded).is_none());
}

#[test]
fn gpu_teardown_frees_the_selected_slot_not_the_newest_holder_of_its_handle() {
    let mut node = Box::new(Node::new());
    let g_a = ga106(0, 0x151d);
    let g_b = ga106(1, 0x252d);
    let (gpu_a, gpu_b) = (g_a.card.gpu_id, g_b.card.gpu_id);
    node.gpus.add(g_a).unwrap();
    node.gpus.add(g_b).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(330, true, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let cl = root(&mut node, &who);
    let (dev_a, _) = subdevice_on(&mut node, &who, cl, 0);
    let (_, sub_b) = subdevice_on(&mut node, &who, cl, 1);
    let shared = 0x4f20u32;
    let mirror = Entry {
        handle: shared,
        parent: cl,
        ..node.classes.find(cl, dev_a).unwrap()
    };
    let newer = Entry {
        handle: shared,
        ..node.classes.find(cl, sub_b).unwrap()
    };
    node.classes.insert_entry(mirror).unwrap();
    node.classes.insert_entry(newer).unwrap();
    assert_eq!(node.classes.find(cl, shared).unwrap().gpu_id, gpu_b);

    node.classes
        .remove_gpu_except(gpu_a, |_| false, &mut os, &mut eng);
    let survivor = node.classes.find(cl, shared).unwrap();
    assert_eq!((survivor.kind, survivor.gpu_id), (Kind::Subdevice, gpu_b));
    assert!(node.classes.device_on(gpu_a).is_none());
}

#[test]
fn split_set_overwrites_a_payload_advanced_between_read_and_store() {
    use super::gpu::SEMSURF_MAX_SUBMITTED_OFF;

    let mut node = Box::new(Node::new());
    node.gpus.add(gv100_split(0, 0x0001_1061)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(329, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let cl = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, cl, 0);
    let (sem, max, surface) = (0x3e11u32, 0x3e12u32, 0xda61u32);
    for handle in [sem, max] {
        let mut params = sysmem_params(0x1000);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                device,
                handle,
                memory::CLASS_SYSTEM,
                &mut params
            ),
            0
        );
    }
    let token = |node: &Node, handle| match node.classes.memory.find(cl, handle).unwrap().backing {
        super::memory::Backing::System { pages, .. } => pages,
        _ => panic!("expected system backing"),
    };
    let (tok_sem, tok_max) = (token(&node, sem), token(&node, max));
    let mut ss = surface_params(sem);
    ss[4..8].copy_from_slice(&max.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            cl,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss
        ),
        0
    );

    // Stock `_semsurfSetValue` (`_nv016021rm`) takes the atomic max of `maxSubmitted` and then
    // stores the low word without comparing it, so a payload the GPU advanced to 25 after the
    // read is overwritten by 20, for SET_VALUE and for an already-signalled auto-update alike.
    let mut set = [0u8; 16];
    set[8..16].copy_from_slice(&20u64.to_le_bytes());
    let mut register = [0u8; 32];
    register[8..16].copy_from_slice(&5u64.to_le_bytes());
    register[16..24].copy_from_slice(&20u64.to_le_bytes());
    for (cmd, params) in [
        (0x00da_0004, &mut set[..]),
        (0x00da_0003, &mut register[..]),
    ] {
        os.write_u64(tok_sem, 0, 10);
        os.write_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF, 30);
        os.race_before_cmpxchg_u32 = Some((tok_sem, 0, 25));
        assert_eq!(
            ctrl_with_flags(&mut node, &mut os, &mut eng, who, cl, surface, cmd, 0, params),
            0
        );
        assert!(os.race_before_cmpxchg_u32.is_none());
        assert_eq!(os.read_u64(tok_sem, 0) & 0xffff_ffff, 20);
        assert_eq!(os.read_u64(tok_max, SEMSURF_MAX_SUBMITTED_OFF), 30);
    }
}

fn subdevice_on(node: &mut Node, who: &Caller, client: u32, minor: u32) -> (u32, u32) {
    let mut params = device_block(client);
    params[..4].copy_from_slice(&minor.to_le_bytes());
    let (st, device) = alloc(node, who, client, CLASS_DEVICE, &params);
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(node, who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    (device, subdevice)
}

pub(super) fn surface_params(backing: u32) -> [u8; 16] {
    let mut params = [0; 16];
    params[..4].copy_from_slice(&backing.to_le_bytes());
    params
}

fn monitored_surface(
    node: &mut Node,
    os: &mut TestOs,
    eng: &mut TestEngine,
    who: Caller,
) -> (u32, u32, OsToken) {
    node.gpus.add(ga106(0, 0x111c)).unwrap();
    node.gpu_open(0).unwrap();
    let client = root(node, &who);
    let (device, subdevice) = subdevice_on(node, &who, client, 0);
    let (backing, surface) = (0x3f01, 0x4f01);
    assert_eq!(
        alloc_with(
            node,
            os,
            eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            node,
            os,
            eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system backing");
    };
    (client, surface, pages)
}

#[test]
fn register_waiter_services_release_during_threshold_write() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = caller(321, false, 1);
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let fd = 21u32;
    alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, fd);

    let mut params = [0; 32];
    params[8..16].copy_from_slice(&30u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut params
        ),
        0
    );

    os.release_before_threshold_write = Some((pages, SEMSURF_MONITORED_FENCE_OFF, 10));
    params[8..16].copy_from_slice(&10u64.to_le_bytes());
    params[24..32].copy_from_slice(&u64::from(fd).to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut params
        ),
        0
    );
    assert_eq!(os.signaled_events, [u64::from(fd)]);
    assert_eq!(os.read_u64(pages, 0), 10);
    assert!(node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 30);
}

#[test]
fn semsurf_event_file_close_preserves_waiter_update() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = Caller {
        pid: 42,
        ..caller(321, false, 1)
    };
    let event_file = Caller {
        owner: who.owner + 1,
        ..who
    };
    let replacement_file = Caller {
        owner: who.owner + 2,
        ..who
    };
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let fd = 21;
    let notification = alloc_os_event_for(&mut node, &mut os, &mut eng, event_file, client, fd);
    let mut register = [0; 32];
    register[8..16].copy_from_slice(&10u64.to_le_bytes());
    register[16..24].copy_from_slice(&11u64.to_le_bytes());
    register[24..32].copy_from_slice(&notification.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut register,
        ),
        status::OK.0
    );

    assert_eq!(node.close_full(&mut os, &mut eng, event_file.owner), 0);
    assert!(node.classes.has_semsurf_waiters());
    assert!(os.atomic_unpins.is_empty());
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);
    alloc_os_event_for(&mut node, &mut os, &mut eng, replacement_file, client, fd);

    os.write_u64(pages, 0, 10);
    assert_eq!(
        node.classes
            .poll_semsurf_waiters(None, &mut os, &mut [FiredSemWaiter::default()]),
        0
    );
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, 0), 11);
    assert_eq!(os.atomic_unpins, [pages]);
    assert!(os.signaled_events.is_empty());
    assert!(os.posted_event_files.is_empty());
}

#[test]
fn unregister_waiter_releases_backing_after_os_event_free() {
    for reallocate_fd in [false, true] {
        let mut node = Box::new(Node::new());
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let who = caller(321, false, 1);
        let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
        let fd = 21;
        let notification = alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, fd);
        let control =
            |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, cmd, params: &mut [u8]| {
                ctrl_with_flags(node, os, eng, who, client, surface, cmd, 0, params)
            };

        let mut register = [0; 32];
        register[8..16].copy_from_slice(&10u64.to_le_bytes());
        register[16..24].copy_from_slice(&11u64.to_le_bytes());
        register[24..32].copy_from_slice(&notification.to_le_bytes());
        assert_eq!(
            control(&mut node, &mut os, &mut eng, 0x00da_0003, &mut register),
            status::OK.0
        );
        assert_eq!(os.atomic_pins, [pages]);
        assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);
        free_os_event_for(&mut node, &mut os, &mut eng, who, client, fd);
        if reallocate_fd {
            alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, fd);
        }

        let mut unregister = [0; 24];
        unregister[8..16].copy_from_slice(&register[8..16]);
        unregister[16..24].copy_from_slice(&register[24..32]);
        assert_eq!(
            control(&mut node, &mut os, &mut eng, 0x00da_0005, &mut unregister),
            status::OK.0
        );
        assert!(!node.classes.has_semsurf_waiters());
        assert_eq!(os.atomic_unpins, [pages]);
        assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    }
}

#[test]
fn register_waiter_removes_exact_registration_on_permanent_threshold_error() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = caller(321, false, 1);
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let mut params = [0; 32];
    params[8..16].copy_from_slice(&20u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut params
        ),
        0
    );

    os.fail_kernel_write = true;
    params[16..24].copy_from_slice(&30u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut params
        ),
        status::INVALID_STATE.0
    );
    assert_eq!(os.atomic_pins, [pages]);
    assert_eq!(os.atomic_unpins, [pages]);
    assert!(node.classes.has_semsurf_waiters());
    assert!(!node.classes.has_pending_semsurf_thresholds());
    assert_eq!(os.semsurf_work_wakes, 0);

    os.fail_kernel_write = false;
    os.write_u64(pages, 0, 20);
    assert_eq!(
        node.classes
            .poll_semsurf_waiters(None, &mut os, &mut [FiredSemWaiter::default()]),
        0
    );
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, 0), 20);
}

#[test]
fn unregister_waiter_repairs_threshold_after_permanent_write_error() {
    for queue_oom in [false, true] {
        let mut node = Box::new(Node::new());
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let who = caller(321, false, 1);
        let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
        let fd = 21u32;
        alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, fd);

        let mut wait = [0; 32];
        for (value, event) in [(30u64, 0), (10, u64::from(fd))] {
            wait[8..16].copy_from_slice(&value.to_le_bytes());
            wait[24..32].copy_from_slice(&event.to_le_bytes());
            assert_eq!(
                ctrl_with_flags(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    client,
                    surface,
                    0x00da_0003,
                    0,
                    &mut wait,
                ),
                0
            );
        }

        let threshold = SEMSURF_MONITORED_FENCE_OFF;
        os.write_u64(pages, threshold, 30);
        assert!(!node.classes.has_pending_semsurf_thresholds());
        let mut remove = [0; 24];
        remove[8..16].copy_from_slice(&30u64.to_le_bytes());
        node.classes.fail_pending_semsurf_threshold_insert = queue_oom;
        let mut fault = ThresholdWriteFault {
            inner: &mut os,
            fail_token: pages,
            offsets: WriteOffsets::Exact(threshold),
            fail_status: status::INVALID_STATE,
            cmpxchg_u32_status: None,
        };
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut fault,
                &mut eng,
                who,
                client,
                surface,
                0x00da_0005,
                0,
                &mut remove,
            ),
            0
        );
        node.classes.fail_pending_semsurf_threshold_insert = false;
        assert!(node.classes.has_pending_semsurf_thresholds());
        assert_eq!(fault.inner.semsurf_work_wakes, 1);
        node.classes.flush_pending_semsurf_thresholds(&mut fault);
        assert!(node.classes.has_pending_semsurf_thresholds());
        assert_eq!(os.read_u64(pages, threshold), 30);

        node.classes.flush_pending_semsurf_thresholds(&mut os);
        assert!(!node.classes.has_pending_semsurf_thresholds());
        assert_eq!(os.read_u64(pages, threshold), 10);
        os.write_u64(pages, 0, 10);
        node.semsurf_event_callback(&mut os, 0, 1);
        assert_eq!(os.signaled_events, [u64::from(fd)]);
        assert!(!node.classes.has_semsurf_waiters());
    }
}

#[test]
fn freeing_semsurf_alias_cancels_only_its_waiter() {
    struct CallbackOs<'a> {
        inner: &'a mut TestOs,
        canceled: Vec<(u32, u32, u32)>,
    }

    impl OsMemory for CallbackOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read_u64_status, kernel_write);

        fn supports_semsurf_callbacks(&self, _: u32) -> bool {
            true
        }

        fn read_kernel_callback_ex(&self, handle: u64) -> Option<(u64, u64)> {
            Some((2, handle))
        }

        fn cancel_kernel_event(&mut self, gpu: u32, client: u32, handle: u32) {
            self.canceled.push((gpu, client, handle));
        }
    }

    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        ..caller(0, true, 1)
    };
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let entry = node.classes.find(client, surface).unwrap();
    let alias = 0x4f02;
    let mut dup = [0; 28];
    for (i, word) in [client, entry.parent, alias, client, surface]
        .into_iter()
        .enumerate()
    {
        dup[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    assert_eq!(
        run_escape(
            &mut node,
            &mut os,
            &mut eng,
            who,
            escape::RM_DUP_OBJECT,
            &mut dup,
            &mut []
        ),
        0
    );
    let mut os = CallbackOs {
        inner: &mut os,
        canceled: Vec::new(),
    };

    for (handle, value) in [(alias, 10u64), (surface, 20)] {
        let mut wait = [0; 32];
        wait[8..16].copy_from_slice(&value.to_le_bytes());
        wait[24..32].copy_from_slice(&u64::from(handle).to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                handle,
                0x00da_0003,
                0,
                &mut wait
            ),
            0
        );
    }
    assert_eq!(os.inner.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);
    assert_eq!(
        free_handle(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            entry.parent,
            alias
        ),
        0
    );
    assert_eq!(os.canceled, [(entry.gpu_id, client, alias)]);
    assert_eq!(os.inner.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 20);

    os.inner.write_u64(pages, 0, 20);
    let mut fired = [FiredSemWaiter::default(); 2];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        1
    );
    assert_eq!(fired[0].handle, surface);
    assert_eq!(fired[0].callback_arg, u64::from(surface));
    assert_eq!(fired[0].status, status::OK);
}

#[test]
fn imported_semsurf_waiter_survives_source_detach_on_destination_callback_queue() {
    struct CallbackOs<'a> {
        inner: &'a mut TestOs,
        gpu: u32,
    }
    impl OsMemory for CallbackOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read_u64_status, kernel_write);

        fn supports_semsurf_callbacks(&self, gpu: u32) -> bool {
            self.gpu == gpu
        }

        fn read_kernel_callback_ex(&self, handle: u64) -> Option<(u64, u64)> {
            (handle == 1).then_some((2, 3))
        }
    }

    let destination_gpu = 0x111du32;
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let exporter = caller(321, false, 1);
    let (source_client, source_surface, pages) =
        monitored_surface(&mut node, &mut os, &mut eng, exporter);
    node.gpus.add(ga106(1, destination_gpu)).unwrap();
    node.gpu_open(1).unwrap();
    let importer = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        ..caller(0, true, 0b11)
    };
    let client = root(&mut node, &importer);
    let (device, parent) = (0x1002, 0x2002);
    let mut device_params = device_block(client);
    device_params[..4].copy_from_slice(&1u32.to_le_bytes());
    for (handle, parent, class, params) in [
        (device, client, CLASS_DEVICE, device_params.as_mut_slice()),
        (parent, device, CLASS_SUBDEVICE, &mut [0; 4]),
    ] {
        assert_eq!(
            alloc_with(
                &mut node, &mut os, &mut eng, importer, client, parent, handle, class, params
            ),
            0
        );
    }
    let source = node.classes.find(source_client, source_surface).unwrap();
    let source_device = node
        .classes
        .find(source_client, source.parent)
        .unwrap()
        .parent;
    let fd = 7i32;
    os.ctl_fds.push((fd, 0xfd00_0007));
    let mut export = [0; 24];
    export[0..4].copy_from_slice(&1u32.to_le_bytes());
    export[4..8].copy_from_slice(&source_device.to_le_bytes());
    export[12..16].copy_from_slice(&source_surface.to_le_bytes());
    export[16..20].copy_from_slice(&fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            exporter,
            source_client,
            source_client,
            0x3d05,
            0,
            &mut export,
        ),
        0
    );
    let imported = 0x4f02u32;
    let mut import = [0; 20];
    import[0..4].copy_from_slice(&fd.to_le_bytes());
    import[4..8].copy_from_slice(&1u32.to_le_bytes());
    import[12..16].copy_from_slice(&parent.to_le_bytes());
    import[16..20].copy_from_slice(&imported.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            importer,
            client,
            client,
            0x3d06,
            0,
            &mut import,
        ),
        0
    );
    // Stock `RmImportObject` dups the object (`pRmApi->DupObject`), and `gpuresCopyConstruct`
    // keeps the source GPU regardless of the destination parent.
    let alias = node.classes.find(client, imported).unwrap();
    assert_eq!(alias.instance, source.instance);
    assert_eq!(alias.gpu_id, source.gpu_id);
    assert_ne!(alias.gpu_id, destination_gpu);
    let mut wait = [0; 32];
    wait[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait[24..32].copy_from_slice(&1u64.to_le_bytes());
    let mut callback_os = CallbackOs {
        inner: &mut os,
        gpu: destination_gpu,
    };
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut callback_os,
            &mut eng,
            importer,
            client,
            imported,
            0x00da_0003,
            0,
            &mut wait,
        ),
        0
    );
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);
    os.write_u64(pages, 0, 10);

    let mut fired = [FiredSemWaiter::default()];
    assert_eq!(
        node.classes
            .poll_semsurf_waiters(Some(destination_gpu), &mut os, &mut fired),
        0
    );

    // `rmapiDelPendingDevices` frees only the source GPU's device subtrees: the import under the
    // destination subdevice survives with its waiter and the shared backing.
    assert_eq!(node.detach_full(&mut os, &mut eng, source.gpu_id), 1);
    node.gpus.remove(source.gpu_id).unwrap();
    let alias = node.classes.find(client, imported).unwrap();
    assert_eq!((alias.parent, alias.gpu_id), (parent, source.gpu_id));
    assert!(node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);

    // The waiter's callback queue is that of the GPU owning the import, which outlives it.
    let mut reserved = [0u32; 2];
    let mut fired = [FiredSemWaiter::default()];
    assert_eq!(
        node.classes
            .poll_ready_semsurf_waiters_with_callback_reservations(
                None,
                &mut os,
                fired.len(),
                |gpu| {
                    reserved[0] += 1;
                    reserved[1] = gpu;
                    Some(())
                },
                |i, waiter, reservation| {
                    assert!(reservation.is_some());
                    fired[i] = waiter;
                },
            ),
        1
    );
    assert_eq!(reserved, [1, destination_gpu]);
    assert_eq!((fired[0].client, fired[0].handle), (client, imported));
    assert_eq!(fired[0].status, status::OK);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_gpu_completion_services_alias_waiters_with_destination_reservations() {
    let (gpu, alias_gpu) = (0x1117, 0x1118);
    let mut node = Box::new(Node::new());
    for (minor, id) in [(0, gpu), (1, alias_gpu)] {
        node.gpus.add(ga106(minor, id)).unwrap();
        node.gpu_open(minor).unwrap();
    }
    let who = caller(321, false, 0b11);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let (_, alias_subdevice) = subdevice_on(&mut node, &who, client, 1);
    let (backing, surface, alias, channel) = (0x3f01, 0x4f01, 0x4f02, 0x6f11);
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    for (parent, handle) in [(subdevice, surface), (alias_subdevice, alias)] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                parent,
                handle,
                CLASS_SEMAPHORE_SURFACE,
                &mut surface_params(backing),
            ),
            0
        );
    }
    assert_eq!(node.classes.find(client, alias).unwrap().gpu_id, alias_gpu);
    assert_eq!(
        node.classes
            .insert_gsp_placeholder(client, channel, device, 0xc76f),
        status::OK
    );
    let mut bind = [0; 40];
    bind[0..4].copy_from_slice(&channel.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0002,
            0,
            &mut bind
        ),
        0
    );

    let event = alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, 90);
    let mut waiter = [0; 32];
    waiter[8..16].copy_from_slice(&5u64.to_le_bytes());
    waiter[16..24].copy_from_slice(&6u64.to_le_bytes());
    waiter[24..32].copy_from_slice(&event.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            alias,
            0x00da_0003,
            0,
            &mut waiter
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 5);
    os.write_u64(pages, 0, 5);
    node.semsurf_event_callback(&mut os, gpu, 1);
    assert_eq!(os.read_u64(pages, 0), 6);
    assert_eq!(os.posted_event_files, vec![who.owner]);
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert!(!node.classes.has_semsurf_waiters());

    let semsurf_id = node.classes.find(client, alias).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();
    for wait_val in [10, 11] {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, &mut os)
            .unwrap();
        assert!(node
            .classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu: alias_gpu,
                client,
                handle: alias,
                index: 0,
                wait_val,
                new_val: wait_val + 1,
                notify_handle: 1,
                callback_fn: 1,
                callback_arg: wait_val,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .is_ok());
    }
    node.classes
        .update_semsurf_threshold_or_defer(&rec, 0, &mut os)
        .unwrap();
    os.write_u64(pages, 0, 10);
    let mut fired = [FiredSemWaiter::default(); 2];
    assert_eq!(
        node.classes
            .poll_ready_semsurf_waiters_with_callback_reservations(
                Some(gpu),
                &mut os,
                fired.len(),
                |id| {
                    assert_eq!(id, alias_gpu);
                    None::<()>
                },
                |_, _, _| panic!("completion without a reservation"),
            ),
        0
    );
    assert_eq!(os.read_u64(pages, 0), 10);
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);

    for wait_val in [10, 11] {
        let mut available = Some(());
        assert_eq!(
            node.classes
                .poll_ready_semsurf_waiters_with_callback_reservations(
                    Some(gpu),
                    &mut os,
                    fired.len(),
                    |id| {
                        assert_eq!(id, alias_gpu);
                        available.take()
                    },
                    |i, completion, reservation| {
                        assert_eq!(reservation, Some(()));
                        fired[i] = completion;
                    },
                ),
            1
        );
        assert_eq!(fired[0].gpu, alias_gpu);
        assert_eq!(fired[0].callback_arg, wait_val);
        assert_eq!(os.read_u64(pages, 0), wait_val + 1);
    }
    assert!(!node.classes.has_pending_semsurf_work());
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
}

#[test]
fn native_semsurf_rejects_deferred_callback_before_pinning() {
    struct NativeOs<'a> {
        inner: &'a mut TestOs,
    }
    impl OsMemory for NativeOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read_u64,
            kernel_read_u64_status,
            kernel_read_u32_status
        );
        fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
            (addr == 1).then_some((2, 3))
        }
        fn pin_atomic_backing(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: u64,
        ) -> Result<(), NvStatus> {
            panic!("unsupported callback took an atomic pin")
        }
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        ..caller(0, true, 1)
    };
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x3f81;
    let surface = 0x4f81;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );

    let mut top = [0; 32];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&surface.to_le_bytes());
    top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut wait = [0; 32];
    wait[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait[16..24].copy_from_slice(&11u64.to_le_bytes());
    wait[24..32].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(
        run_escape(
            &mut node,
            &mut NativeOs { inner: &mut os },
            &mut eng,
            who,
            escape::RM_CONTROL,
            &mut top,
            &mut wait,
        ),
        status::NOT_SUPPORTED.0
    );
    assert!(!node.classes.has_pending_semsurf_work());
}

#[test]
fn unmonitored_alias_removal_reprograms_shared_threshold() {
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0xf01)).unwrap();
    node.gpus.add(v100(1)).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(330, true, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, monitored_parent) = subdevice_on(&mut node, &who, client, 0);
    let (_, unmonitored_parent) = subdevice_on(&mut node, &who, client, 1);
    let backing = 0x3f81;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000)
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory")
    };
    for (surface, parent, monitored) in [
        (0x4f81, monitored_parent, true),
        (0x4f82, unmonitored_parent, false),
    ] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                parent,
                surface,
                CLASS_SEMAPHORE_SURFACE,
                &mut surface_params(backing)
            ),
            0
        );
        let entry = node.classes.find(client, surface).unwrap();
        assert_eq!(
            node.classes
                .find_semsurf(entry.instance)
                .unwrap()
                .monitored_fence,
            monitored
        );
    }
    let mut register = |node: &mut Node, os: &mut TestOs, surface, wait: u64| {
        let mut params = [0; 32];
        params[8..16].copy_from_slice(&wait.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                node,
                os,
                &mut eng,
                who,
                client,
                surface,
                0x00da_0003,
                0,
                &mut params
            ),
            0
        );
    };
    register(&mut node, &mut os, 0x4f81, 40);
    register(&mut node, &mut os, 0x4f82, 10);
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 10);
    os.write_u64(pages, 0, 10);
    let mut fired = [FiredSemWaiter::default(); 2];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 40);

    register(&mut node, &mut os, 0x4f82, 20);
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 20);
    let mut params = [0; 24];
    params[8..16].copy_from_slice(&20u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            0x4f82,
            0x00da_0005,
            0,
            &mut params
        ),
        0
    );
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), 40);
    assert!(node.classes.has_semsurf_waiters());
}

fn threshold_rescan_surfaces<const N: usize>(
    sizes: [u64; N],
) -> (Box<Node>, TestOs, u32, [OsToken; N]) {
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, 0xf02)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(331, true, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, parent) = subdevice_on(&mut node, &who, client, 0);
    let mut tokens = [0; N];
    for (i, (token, size)) in tokens.iter_mut().zip(sizes).enumerate() {
        let backing = 0x3f83 + i as u32;
        let surface = 0x4f83 + i as u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                device,
                backing,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(size)
            ),
            0
        );
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                parent,
                surface,
                CLASS_SEMAPHORE_SURFACE,
                &mut surface_params(backing)
            ),
            0
        );
        let memory::Backing::System { pages, .. } =
            node.classes.memory.find(client, backing).unwrap().backing
        else {
            panic!("expected system memory")
        };
        *token = pages;
        for slot in 0..size / SEMSURF_STRIDE {
            os.write_u64(
                pages,
                slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF,
                17,
            );
        }
    }
    let id = node.classes.find(client, 0x4f83).unwrap().instance;
    (node, os, id, tokens)
}

#[test]
fn threshold_rescan_keeps_forward_progress_with_a_busy_backing() {
    for (unbuffered, fully_blocked, budget) in [
        (false, false, MAX_BUFFERED_RESCAN_SLOTS),
        (true, false, MAX_UNBUFFERED_RESCAN_SLOTS),
        (true, true, MAX_UNBUFFERED_RESCAN_SLOTS),
    ] {
        let (mut node, mut os, surface, [busy, healthy]) = threshold_rescan_surfaces([0x4000; 2]);
        node.classes.fail_pending_semsurf_threshold_insert = true;
        node.classes.record_pending_semsurf_threshold(surface, 0);
        node.classes.fail_pending_semsurf_threshold_insert = false;
        node.classes.fail_semsurf_rescan_backings = unbuffered;

        let mut healthy_slot = 0;
        for batch in 0..2 {
            let start = os.write_log.len();
            node.classes
                .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
                    inner: &mut os,
                    fail_token: busy,
                    offsets: if fully_blocked {
                        WriteOffsets::Suffix(SEMSURF_MONITORED_FENCE_OFF)
                    } else {
                        WriteOffsets::Exact(SEMSURF_MONITORED_FENCE_OFF)
                    },
                    fail_status: status::BUSY_RETRY,
                    cmpxchg_u32_status: None,
                });
            let mut writes = &os.write_log[start..];
            let (pages, start_slot, end_slot) = if unbuffered {
                let busy_writes = writes.partition_point(|&(pages, _)| pages == busy);
                if batch == 0 {
                    assert_eq!(busy_writes == 0, fully_blocked);
                    assert!(busy_writes < writes.len() && writes.len() < budget);
                } else {
                    assert_eq!(busy_writes, 0);
                    assert_eq!(writes.len(), budget);
                }
                writes = &writes[busy_writes..];
                let start = healthy_slot;
                healthy_slot += writes.len();
                (healthy, start, healthy_slot)
            } else {
                (busy, (batch * budget).max(1), (batch + 1) * budget)
            };
            let expected: Vec<_> = (start_slot..end_slot)
                .map(|slot| {
                    (
                        pages,
                        slot as u64 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF,
                    )
                })
                .collect();
            assert_eq!(writes, expected);
            assert_eq!(os.read_u64(busy, SEMSURF_MONITORED_FENCE_OFF), 17);
            if unbuffered {
                assert_eq!(os.read_u64(healthy, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
            }
            assert!(node.classes.has_pending_semsurf_thresholds());
        }
        for _ in 0..32 {
            if !node.classes.has_pending_semsurf_thresholds() {
                break;
            }
            node.classes.flush_pending_semsurf_thresholds(&mut os);
        }
        assert!(!node.classes.has_pending_semsurf_thresholds());
        for slot in 0..0x4000 / SEMSURF_STRIDE {
            assert_eq!(
                os.read_u64(busy, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
                u64::MAX,
                "busy slot {slot} (unbuffered={unbuffered})"
            );
            assert_eq!(
                os.read_u64(healthy, slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF),
                u64::MAX,
                "healthy slot {slot} (unbuffered={unbuffered})"
            );
        }
    }
}

#[test]
fn unbuffered_threshold_rescan_repairs_slots_after_a_blocked_slot() {
    for fail_status in [status::BUSY_RETRY, status::NO_MEMORY] {
        let mut node = Box::new(Node::new());
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let who = caller(331, false, 1);
        let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
        let first = SEMSURF_MONITORED_FENCE_OFF;
        let later = (MAX_UNBUFFERED_RESCAN_SLOTS as u64 + 1) * SEMSURF_STRIDE + first;
        os.write_u64(pages, first, 17);
        os.write_u64(pages, later, 19);
        let id = node.classes.find(client, surface).unwrap().instance;
        node.classes.fail_pending_semsurf_threshold_insert = true;
        node.classes.record_pending_semsurf_threshold(id, 0);
        node.classes.fail_pending_semsurf_threshold_insert = false;
        node.classes.fail_semsurf_rescan_backings = true;

        for _ in 0..3 {
            os.threshold_write_attempts.clear();
            node.classes
                .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
                    inner: &mut os,
                    fail_token: pages,
                    offsets: WriteOffsets::Exact(first),
                    fail_status,
                    cmpxchg_u32_status: None,
                });
            assert!(os.threshold_write_attempts.len() <= MAX_UNBUFFERED_RESCAN_SLOTS);
        }
        assert_eq!(os.read_u64(pages, first), 17);
        assert_eq!(os.read_u64(pages, later), u64::MAX);
        assert!(node.classes.has_pending_semsurf_thresholds());

        for _ in 0..4 {
            node.classes.flush_pending_semsurf_thresholds(&mut os);
        }
        assert!(!node.classes.has_pending_semsurf_thresholds());
        assert_eq!(os.read_u64(pages, first), u64::MAX);
    }
}

#[test]
fn unbuffered_threshold_rescan_retry_keeps_other_backings_bounded() {
    let size = 0x1000;
    let slots = size / SEMSURF_STRIDE;
    let (mut node, mut os, id, [a, b, c]) = threshold_rescan_surfaces([size, 0x4000, size]);
    let offset = |slot| slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    let a_failed = offset(slots - 16);
    let c_last = offset(slots - 1);
    os.write_u64(a, a_failed, 17);
    os.write_u64(c, c_last, 17);
    node.classes.fail_pending_semsurf_threshold_insert = true;
    node.classes.record_pending_semsurf_threshold(id, 0);
    node.classes.fail_pending_semsurf_threshold_insert = false;
    node.classes.fail_semsurf_rescan_backings = true;

    for _ in 0..16 {
        node.classes
            .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
                inner: &mut os,
                fail_token: a,
                offsets: WriteOffsets::Exact(a_failed),
                fail_status: status::BUSY_RETRY,
                cmpxchg_u32_status: None,
            });
        if os.read_u64(c, c_last) == u64::MAX {
            break;
        }
    }
    assert_eq!(os.read_u64(c, c_last), u64::MAX);
    assert_eq!(os.read_u64(a, a_failed), 17);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());

    os.write_u64(b, offset(0), 17);
    os.write_u64(c, offset(0), 17);
    os.threshold_write_attempts.clear();
    let before = os.write_log.len();
    node.classes
        .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
            inner: &mut os,
            fail_token: b,
            offsets: WriteOffsets::Suffix(offset(0)),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        });

    assert_eq!(os.read_u64(a, a_failed), u64::MAX);
    assert_eq!(os.read_u64(b, offset(0)), 17);
    assert_eq!(os.read_u64(c, offset(0)), u64::MAX);
    let b_attempts = os
        .threshold_write_attempts
        .iter()
        .filter(|&&(tok, _)| tok == b)
        .count();
    assert_eq!(b_attempts, 8);
    assert!(os.threshold_write_attempts.len() <= MAX_UNBUFFERED_RESCAN_SLOTS);
    let expected: Vec<_> = (slots - 16..slots)
        .map(|slot| (a, offset(slot)))
        .chain((0..MAX_UNBUFFERED_RESCAN_SLOTS as u64 - 16 - 8).map(|slot| (c, offset(slot))))
        .collect();
    assert_eq!(os.write_log[before..], expected);
}

#[test]
fn sparse_recorded_semsurf_threshold_retries_on_the_next_flush() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let (client, surface, pages) =
        monitored_surface(&mut node, &mut os, &mut eng, caller(331, false, 1));
    let id = node.classes.find(client, surface).unwrap().instance;
    let waiter = SemSurfWaiter {
        semsurf_id: id,
        gpu: 0,
        client,
        handle: surface,
        index: 0,
        wait_val: 1,
        new_val: 0,
        notify_handle: 0,
        callback_fn: 0,
        callback_arg: 0,
        os_record: 0,
        atomic_pinned: false,
        order: 0,
        satisfied: false,
    };
    for _ in 0..super::gpu::SEMSURF_WAITERS_PER_CLIENT {
        assert!(node.classes.add_semsurf_waiter(waiter).is_ok());
    }
    let offset = SEMSURF_MONITORED_FENCE_OFF;
    os.write_u64(pages, offset, 17);
    node.classes.record_pending_semsurf_threshold(id, 0);
    node.classes.record_pending_semsurf_threshold(id, 0);
    assert_eq!(node.classes.pending_semsurf_threshold_count(), 1);
    node.classes
        .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
            inner: &mut os,
            fail_token: pages,
            offsets: WriteOffsets::Exact(offset),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        });
    assert!(node.classes.has_pending_semsurf_threshold_entry(pages, 0));
    assert_eq!(os.read_u64(pages, offset), 17);

    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert_eq!(os.read_u64(pages, offset), 1);
    assert!(!node.classes.has_pending_semsurf_thresholds());
}

#[test]
fn recorded_semsurf_thresholds_resume_after_the_service_budget() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let (client, surface, pages) =
        monitored_surface(&mut node, &mut os, &mut eng, caller(331, false, 1));
    let id = node.classes.find(client, surface).unwrap().instance;
    let budget = MAX_UNBUFFERED_RESCAN_SLOTS as u64;
    for slot in 0..budget + 2 {
        node.classes.record_pending_semsurf_threshold(id, slot);
    }

    let start = os.write_log.len();
    let offset = |slot| slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    for (expected, pending) in [(1..budget, 3), (budget..budget + 2, 1)] {
        let before = os.write_log.len();
        node.classes
            .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
                inner: &mut os,
                fail_token: pages,
                offsets: WriteOffsets::Exact(offset(0)),
                fail_status: status::BUSY_RETRY,
                cmpxchg_u32_status: None,
            });
        assert_eq!(
            os.write_log[before..],
            expected
                .map(|slot| (pages, offset(slot)))
                .collect::<Vec<_>>()
        );
        assert_eq!(node.classes.pending_semsurf_threshold_count(), pending);
    }
    assert_eq!(os.write_log.len() - start, (budget + 1) as usize);
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    assert_eq!(os.write_log.last(), Some(&(pages, offset(0))));
    assert!(!node.classes.has_pending_semsurf_thresholds());
}

#[test]
fn recorded_semsurf_thresholds_share_the_rescan_budget() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let (client, surface, pages) =
        monitored_surface(&mut node, &mut os, &mut eng, caller(331, false, 1));
    let id = node.classes.find(client, surface).unwrap().instance;
    let budget = MAX_UNBUFFERED_RESCAN_SLOTS;
    for slot in budget..2 * budget {
        node.classes
            .record_pending_semsurf_threshold(id, slot as u64);
    }
    node.classes.fail_pending_semsurf_threshold_insert = true;
    node.classes.record_pending_semsurf_threshold(id, 0);
    node.classes.fail_pending_semsurf_threshold_insert = false;
    node.classes.fail_semsurf_rescan_backings = true;

    let offset = |slot| slot as u64 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    let before = os.write_log.len();
    node.classes
        .flush_pending_semsurf_thresholds(&mut ThresholdWriteFault {
            inner: &mut os,
            fail_token: pages,
            offsets: WriteOffsets::Exact(offset(budget)),
            fail_status: status::BUSY_RETRY,
            cmpxchg_u32_status: None,
        });
    let half = budget / 2;
    let expected: Vec<_> = (budget + 1..budget + half)
        .chain(0..half)
        .map(|slot| (pages, offset(slot)))
        .collect();
    assert_eq!(os.write_log[before..], expected);
    assert!(node
        .classes
        .has_pending_semsurf_threshold_entry(pages, budget as u64));
    assert_eq!(node.classes.pending_semsurf_threshold_count(), half + 1);
    assert!(node.classes.pending_semsurf_threshold_rescan_armed());
}

pub(super) fn assert_semsurf_allocation_without_notifications(
    node: &mut Node,
    who: Caller,
    client: u32,
    device: u32,
    subdevice: u32,
) {
    use super::channel::NoEngine;

    let mut os = TestOs::default();
    let (backing, surface) = (0x3f01, 0x4f01);
    assert_eq!(
        alloc_with(
            node,
            &mut os,
            &mut NoEngine,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        status::OK.0
    );
    assert_eq!(
        alloc_with(
            node,
            &mut os,
            &mut NoEngine,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        status::OK.0
    );
}

#[test]
fn gv100_can_allocate_semsurf_without_notifications() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(332, false, 1);
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    assert_semsurf_allocation_without_notifications(&mut node, who, client, device, subdevice);
}

#[test]
fn ref_memory_requires_a_surface_backing() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = caller(333, false, 1);
    let (client, surface, _) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let parent = node.classes.find(client, surface).unwrap().parent;
    let empty = surface + 1;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            parent,
            empty,
            CLASS_SEMAPHORE_SURFACE,
            &mut [0; 16],
        ),
        status::OK.0
    );
    let mut params = [0x55; 8];
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            empty,
            0x00da_0001,
            0,
            &mut params,
        ),
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(params, [0x55; 8]);
}

#[test]
fn removing_client_releases_semsurf_bindings_waiters_and_refs() {
    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = caller(334, false, 1);
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let entry = node.classes.find(client, surface).unwrap();
    let device = node.classes.find(client, entry.parent).unwrap().parent;
    let channel = 0x6f01u32;
    for handle in [channel, channel + 1] {
        assert_eq!(
            node.classes
                .insert_gsp_placeholder(client, handle, device, 0xc76f),
            status::OK
        );
    }
    let mut bind = [0; 40];
    bind[0..4].copy_from_slice(&channel.to_le_bytes());
    bind[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind[8..12].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0002,
            0,
            &mut bind,
        ),
        status::OK.0
    );
    bind[0..4].copy_from_slice(&(channel + 1).to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0006,
            0,
            &mut bind,
        ),
        status::INVALID_OBJECT.0
    );
    assert!(eng.semsurf_notify_unregs.is_empty());

    let alias = *node.classes.sem_surf(client, surface).unwrap();
    assert_eq!(
        node.classes
            .insert_sem_surf_copy_for(client, surface, &alias),
        status::INSERT_DUPLICATE_NAME
    );
    assert_eq!(
        node.classes
            .insert_sem_surf_copy_for(client, surface + 1, &alias),
        status::OBJECT_NOT_FOUND
    );

    let fd = alloc_os_event_for(&mut node, &mut os, &mut eng, who, client, 20);
    let mut wait = [0; 32];
    wait[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait[16..24].copy_from_slice(&11u64.to_le_bytes());
    wait[24..32].copy_from_slice(&fd.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut wait,
        ),
        status::OK.0
    );
    node.classes
        .record_pending_semsurf_threshold(entry.instance, 0);

    node.classes.remove_client(client, &mut os, &mut eng);
    assert_eq!(eng.semsurf_notify_regs, [(entry.gpu_id, 12)]);
    assert_eq!(eng.semsurf_notify_unregs, [(entry.gpu_id, 12)]);
    assert_eq!(os.atomic_pins, [pages]);
    assert_eq!(os.atomic_unpins, [pages]);
    assert_eq!(node.classes.events.os_event_count(), 0);
    assert_eq!(os.read_u64(pages, SEMSURF_MONITORED_FENCE_OFF), u64::MAX);
    assert!(!node.classes.has_pending_semsurf_work());
    assert!(node.classes.find_semsurf(entry.instance).is_none());
    assert!(node.classes.sem_surf(client, surface).is_none());
    assert!(node
        .classes
        .memory
        .find(0, 0x8000_0000 | entry.instance)
        .is_none());
}

#[test]
fn semsurf_waiter_quota_bounds_service_and_defers_high_failed_slot() {
    struct ReadFault<'a> {
        inner: &'a mut TestOs,
        failed_reads: usize,
    }

    impl OsMemory for ReadFault<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_cmpxchg_u64,
            kernel_write,
            check_atomic_backing,
            unpin_atomic_backing
        );

        fn kernel_read_u64_status(
            &mut self,
            gpu: u32,
            pages: OsToken,
            offset: u64,
        ) -> Result<u64, NvStatus> {
            if offset == 64 * SEMSURF_STRIDE {
                self.failed_reads += 1;
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_read_u64_status(gpu, pages, offset)
        }
    }

    let mut node = Box::new(Node::new());
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let who = caller(335, false, 1);
    let (client, surface, pages) = monitored_surface(&mut node, &mut os, &mut eng, who);
    let limit = SEMSURF_WAITERS_PER_CLIENT;
    let mut wait = [0; 32];
    wait[8..16].copy_from_slice(&10u64.to_le_bytes());
    for index in 0..=limit {
        wait[0..8].copy_from_slice(&((index % limit) as u64).to_le_bytes());
        let new_value = if index == 0 { 11u64 } else { 0 };
        wait[16..24].copy_from_slice(&new_value.to_le_bytes());
        assert_eq!(
            ctrl_with_flags(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                surface,
                0x00da_0003,
                0,
                &mut wait,
            ),
            if index < limit {
                status::OK.0
            } else {
                status::INSUFFICIENT_RESOURCES.0
            }
        );
    }
    os.write_u64(pages, 0, 10);
    os.write_u64(pages, 64 * SEMSURF_STRIDE, 10);
    let mut fault = ReadFault {
        inner: &mut os,
        failed_reads: 0,
    };
    node.classes
        .service_ready_user_semsurf_waiters(None, None, None, &mut fault);
    assert_eq!(fault.failed_reads, 1);
    assert_eq!(os.read_u64(pages, 0), 11);
    let threshold = 64 * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    assert_eq!(os.read_u64(pages, threshold), 10);
    node.classes
        .service_ready_user_semsurf_waiters(None, None, None, &mut os);
    assert_eq!(os.read_u64(pages, threshold), u64::MAX);
}

#[test]
fn two_blocked_first_page_backings_both_initialize_writable_suffixes() {
    struct TwoFirstPageFault<'a> {
        inner: &'a mut TestOs,
        first_a: OsToken,
        first_b: OsToken,
    }

    impl OsMemory for TwoFirstPageFault<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_read_u64_status, kernel_read_u32_status);

        fn schedule_semsurf_work(&mut self) {
            self.inner.schedule_semsurf_work();
        }

        fn kernel_write(
            &mut self,
            gpu: u32,
            pages: OsToken,
            offset: u64,
            bytes: &[u8],
        ) -> NvStatus {
            if (pages == self.first_a || pages == self.first_b) && offset < 0x1000 {
                return status::BUSY_RETRY;
            }
            self.inner.kernel_write(gpu, pages, offset, bytes)
        }
    }

    let size = 0x2000;
    let slots = size / SEMSURF_STRIDE;
    let per_page = 0x1000 / SEMSURF_STRIDE;
    let (mut node, mut os, id, [a, b]) = threshold_rescan_surfaces([size, size]);
    let offset = |slot| slot * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
    node.classes.fail_pending_semsurf_threshold_insert = true;
    node.classes.record_pending_semsurf_threshold(id, 0);
    node.classes.fail_pending_semsurf_threshold_insert = false;
    node.classes.fail_semsurf_rescan_backings = true;

    for _ in 0..12 {
        node.classes
            .flush_pending_semsurf_thresholds(&mut TwoFirstPageFault {
                inner: &mut os,
                first_a: a,
                first_b: b,
            });
    }

    for slot in per_page..slots {
        assert_eq!(
            os.read_u64(a, offset(slot)),
            u64::MAX,
            "backing A writable suffix slot {slot} was starved"
        );
        assert_eq!(
            os.read_u64(b, offset(slot)),
            u64::MAX,
            "backing B writable suffix slot {slot} was starved"
        );
    }
    assert_eq!(os.read_u64(a, offset(0)), 17);
    assert_eq!(os.read_u64(b, offset(0)), 17);

    for _ in 0..12 {
        node.classes.flush_pending_semsurf_thresholds(&mut os);
    }
    for slot in 0..per_page {
        assert_eq!(
            os.read_u64(a, offset(slot)),
            u64::MAX,
            "backing A first-page slot {slot}"
        );
        assert_eq!(
            os.read_u64(b, offset(slot)),
            u64::MAX,
            "backing B first-page slot {slot}"
        );
    }
}

#[test]
fn resources_stop_at_stock_max_depth_and_gpu_teardown_frees_the_deepest_from_both_tables() {
    let gpu = 0x111fu32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(321, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (_, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let size = crate::resources::parameter_size(0x2, true).unwrap() as usize;
    let ctxdma =
        |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, parent: u32, handle: u32| {
            let mut params = std::vec![0u8; size];
            alloc_with(node, os, eng, who, client, parent, handle, 0x2, &mut params)
        };
    // The client is depth 0, the device 1 and the subdevice 2: context DMAs fill depths 3 through `MAX_RESOURCE_DEPTH`.
    let max_handle = 0x0200 + u32::from(super::server::MAX_RESOURCE_DEPTH);
    let mut deepest = subdevice;
    for handle in 0x0203..=max_handle {
        assert_eq!(ctxdma(&mut node, &mut os, &mut eng, deepest, handle), 0);
        deepest = handle;
    }
    let overflow_alloc = max_handle + 1;
    let overflow_dup = max_handle + 2;
    assert_eq!(
        ctxdma(&mut node, &mut os, &mut eng, deepest, overflow_alloc),
        status::INVALID_OBJECT_PARENT.0
    );
    assert!(node.classes.find(client, overflow_alloc).is_none());
    assert!(node.server.resource_meta(client, overflow_alloc).is_none());
    let mut dup = [0u8; 28];
    for (i, value) in [client, deepest, overflow_dup, client, 0x0203]
        .into_iter()
        .enumerate()
    {
        dup[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let st = run_escape(
        &mut node,
        &mut os,
        &mut eng,
        who,
        escape::RM_DUP_OBJECT,
        &mut dup,
        &mut [],
    );
    assert_eq!(st, status::INVALID_OBJECT_PARENT.0);
    assert!(node.classes.find(client, overflow_dup).is_none());
    assert!(node.server.resource_meta(client, overflow_dup).is_none());

    let detached = crate::rmapi::slab::without_growth(|| node.detach_full(&mut os, &mut eng, gpu));
    assert_eq!(detached, 1);
    for handle in [subdevice, 0x0203, 0x0204, 0x0205, deepest] {
        assert!(node.classes.find(client, handle).is_none());
        assert!(node.server.resource_meta(client, handle).is_none());
    }
    assert!(node.classes.find(client, deepest).is_none());
    assert!(node.server.resource_meta(client, deepest).is_none());
    let mut control = [0; 40];
    let st = ctrl_with_flags(
        &mut node,
        &mut os,
        &mut eng,
        who,
        client,
        deepest,
        0x0002_0101,
        0,
        &mut control,
    );
    assert_eq!(st, status::OBJECT_NOT_FOUND.0);
    let (_, subdevice) = subdevice_on(&mut node, &who, client, 0);
    assert_eq!(ctxdma(&mut node, &mut os, &mut eng, subdevice, deepest), 0);
}

#[test]
fn semsurf_reversed_slot_waiters_snapshot_and_apply_in_ascending_wait_val_order() {
    let gpu = 0x111fu32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(410, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5100;
    let surface = 0x5101;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let semsurf_id = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();

    // 1. poll_ready_semsurf_waiters_with_callback_reservations:
    // Register B(20->40) first (lower slab slot), then A(10->30) (higher slab slot).
    let mut slots = [0usize; 2];
    for (i, (wait_val, new_val)) in [(20u64, 40u64), (10u64, 30u64)].into_iter().enumerate() {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, &mut os)
            .unwrap();
        slots[i] = node
            .classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu,
                client,
                handle: surface,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 1,
                callback_fn: 1,
                callback_arg: wait_val,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    }
    assert!(slots[0] < slots[1], "A must land in the higher slab slot");
    os.write_u64(pages, 0, 25);
    let mut fired = [FiredSemWaiter::default(); 2];
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 2);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(fired[1].callback_arg, 20);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, 0), 40);

    // 2. Snapshot satisfaction when an earlier waiter's new_val is below a later waiter's wait_val:
    // Counter starts at 50; B(20->40) in lower slot and A(10->15) in higher slot must both retire
    // in ascending wait_val order (A writes 15, then B writes 40).
    for (wait_val, new_val) in [(20u64, 40u64), (10u64, 15u64)] {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, &mut os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu,
                client,
                handle: surface,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 1,
                callback_fn: 1,
                callback_arg: wait_val,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    }
    os.write_u64(pages, 0, 50);
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 2);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(fired[1].callback_arg, 20);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, 0), 40);
}

#[test]
fn semsurf_user_waiters_reversed_slot_apply_in_ascending_wait_val_order() {
    let gpu = 0x111fu32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(411, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5110;
    let surface = 0x5111;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let semsurf_id = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();

    // Register B(20->40) first (lower slab slot), then A(10->30) (higher slab slot).
    let mut user_slots = [0usize; 2];
    for (i, (wait_val, new_val)) in [(20u64, 40u64), (10u64, 30u64)].into_iter().enumerate() {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, &mut os)
            .unwrap();
        user_slots[i] = node
            .classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu,
                client,
                handle: surface,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn: 0,
                callback_arg: 0,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    }
    assert!(
        user_slots[0] < user_slots[1],
        "A must land in the higher slab slot"
    );
    os.write_u64(pages, 0, 25);
    node.classes
        .service_ready_user_semsurf_waiters(Some(semsurf_id), Some(0), Some(gpu), &mut os);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.read_u64(pages, 0), 40);
}

#[test]
fn semsurf_retained_satisfied_waiter_survives_lower_new_val_in_poll_and_service() {
    struct BusyOnDesiredWriteOs<'a> {
        inner: &'a mut TestOs,
        fail_desired: u64,
    }
    impl OsMemory for BusyOnDesiredWriteOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_write, check_atomic_backing);
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();
        fn kernel_read_u64(&self, p: OsToken, o: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == p)?;
            let off = o as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            if d == self.fail_desired {
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
    }

    let gpu = 0x1120u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(412, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5120;
    let surface = 0x5121;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let semsurf_id = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();

    let register_pair = |node: &mut Node, os: &mut TestOs, callback_fn: u64| {
        for (wait_val, new_val) in [(20u64, 40u64), (10u64, 15u64)] {
            node.classes
                .pin_semsurf_atomic_backing(&rec, 0, os)
                .unwrap();
            node.classes
                .add_semsurf_waiter(SemSurfWaiter {
                    semsurf_id,
                    gpu,
                    client,
                    handle: surface,
                    index: 0,
                    wait_val,
                    new_val,
                    notify_handle: u64::from(callback_fn != 0),
                    callback_fn,
                    callback_arg: wait_val,
                    os_record: 0,
                    atomic_pinned: true,
                    order: 0,
                    satisfied: false,
                })
                .unwrap();
        }
        os.write_u64(pages, 0, 25);
    };

    // 1. Poll path: emit capacity = 1 stops after A (10->15); next poll still retires B (20->40).
    register_pair(&mut node, &mut os, 1);
    let mut fired = [FiredSemWaiter::default(); 2];
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            1,
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(os.read_u64(pages, 0), 15);
    assert!(node.classes.has_semsurf_waiters());

    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            1,
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 20);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. Poll path: reserve_callback returns None on B after A writes 15; next poll retires B.
    register_pair(&mut node, &mut os, 1);
    let mut grants = 1usize;
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| {
                if grants > 0 {
                    grants -= 1;
                    Some(())
                } else {
                    None
                }
            },
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(os.read_u64(pages, 0), 15);
    assert!(node.classes.has_semsurf_waiters());

    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 20);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 3. Poll path: transient BUSY_RETRY on B's write after A writes 15; next poll retires B.
    register_pair(&mut node, &mut os, 1);
    {
        let mut busy_os = BusyOnDesiredWriteOs {
            inner: &mut os,
            fail_desired: 40,
        };
        let emitted = node
            .classes
            .poll_ready_semsurf_waiters_with_callback_reservations(
                Some(gpu),
                &mut busy_os,
                fired.len(),
                |_| Some(()),
                |i, completion, _| fired[i] = completion,
            );
        assert_eq!(emitted, 1);
        assert_eq!(fired[0].callback_arg, 10);
    }
    assert_eq!(os.read_u64(pages, 0), 15);
    assert!(node.classes.has_semsurf_waiters());

    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 20);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 4. Service path: transient BUSY_RETRY on B's write after A writes 15; next service retires B.
    register_pair(&mut node, &mut os, 0);
    {
        let mut busy_os = BusyOnDesiredWriteOs {
            inner: &mut os,
            fail_desired: 40,
        };
        node.classes.service_ready_user_semsurf_waiters(
            Some(semsurf_id),
            Some(0),
            Some(gpu),
            &mut busy_os,
        );
    }
    assert_eq!(os.read_u64(pages, 0), 15);
    assert!(node.classes.has_semsurf_waiters());

    node.classes
        .service_ready_user_semsurf_waiters(Some(semsurf_id), Some(0), Some(gpu), &mut os);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_transient_failure_stops_same_slot_group_in_poll_and_service() {
    struct OneShotBusyOnDesiredWriteOs<'a> {
        inner: &'a mut TestOs,
        fail_desired: u64,
        failed_once: bool,
    }
    impl OsMemory for OneShotBusyOnDesiredWriteOs<'_> {
        forward_page_memory!();
        forward_memory!(kernel_read, kernel_write, check_atomic_backing);
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();
        fn kernel_read_u64(&self, p: OsToken, o: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == p)?;
            let off = o as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
        fn kernel_cmpxchg_u64(
            &mut self,
            g: u32,
            p: OsToken,
            o: u64,
            e: u64,
            d: u64,
        ) -> Result<u64, NvStatus> {
            if d == self.fail_desired && !self.failed_once {
                self.failed_once = true;
                return Err(status::BUSY_RETRY);
            }
            self.inner.kernel_cmpxchg_u64(g, p, o, e, d)
        }
    }

    let gpu = 0x1121u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(413, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5130;
    let surface = 0x5131;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let semsurf_id = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();

    let add_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      index: u64,
                      wait_val: u64,
                      new_val: u64,
                      callback_fn: u64| {
        node.classes
            .pin_semsurf_atomic_backing(&rec, index, os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu,
                client,
                handle: surface,
                index,
                wait_val,
                new_val,
                notify_handle: u64::from(callback_fn != 0),
                callback_fn,
                callback_arg: wait_val,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    };

    // 1. Poll path: A (10->15) hits a one-shot BUSY_RETRY while B (20->40) is also satisfied
    //    at counter 25. B must not write ahead of A on pass 1; pass 2 completes A then B -> 40.
    add_waiter(&mut node, &mut os, 0, 20, 40, 1);
    add_waiter(&mut node, &mut os, 0, 10, 15, 1);
    os.write_u64(pages, 0, 25);
    let mut fired = [FiredSemWaiter::default(); 2];
    {
        let mut busy_os = OneShotBusyOnDesiredWriteOs {
            inner: &mut os,
            fail_desired: 15,
            failed_once: false,
        };
        let emitted = node
            .classes
            .poll_ready_semsurf_waiters_with_callback_reservations(
                Some(gpu),
                &mut busy_os,
                fired.len(),
                |_| Some(()),
                |i, completion, _| fired[i] = completion,
            );
        assert_eq!(emitted, 0);
        assert!(busy_os.failed_once);
    }
    assert_eq!(os.read_u64(pages, 0), 25);
    assert!(node.classes.has_semsurf_waiters());

    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 2);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(fired[1].callback_arg, 20);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. Poll path: reserve_callback returns None for A (10->15); non-callback waiter B (20->40)
    //    on the same (backing, index) group must not run ahead of A.
    add_waiter(&mut node, &mut os, 0, 20, 40, 0);
    add_waiter(&mut node, &mut os, 0, 10, 15, 1);
    os.write_u64(pages, 0, 25);
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| None::<()>,
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 0);
    assert_eq!(os.read_u64(pages, 0), 25);
    assert!(node.classes.has_semsurf_waiters());

    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            fired.len(),
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 3. Service path: A (10->15) hits a one-shot BUSY_RETRY while B (20->40) is also satisfied
    //    at counter 25, and an unrelated slot 1 waiter C (5->50) succeeds and forces a second
    //    inner loop pass. B must still not run ahead of A on pass 1; pass 2 completes A then B -> 40.
    add_waiter(&mut node, &mut os, 0, 20, 40, 0);
    add_waiter(&mut node, &mut os, 0, 10, 15, 0);
    add_waiter(&mut node, &mut os, 1, 5, 50, 0);
    os.write_u64(pages, 0, 25);
    os.write_u64(pages, SEMSURF_STRIDE, 10);
    {
        let mut busy_os = OneShotBusyOnDesiredWriteOs {
            inner: &mut os,
            fail_desired: 15,
            failed_once: false,
        };
        node.classes.service_ready_user_semsurf_waiters(
            Some(semsurf_id),
            None,
            Some(gpu),
            &mut busy_os,
        );
        assert!(busy_os.failed_once);
    }
    assert_eq!(os.read_u64(pages, 0), 25);
    assert_eq!(os.read_u64(pages, SEMSURF_STRIDE), 50);
    assert!(node.classes.has_semsurf_waiters());

    node.classes
        .service_ready_user_semsurf_waiters(Some(semsurf_id), Some(0), Some(gpu), &mut os);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_register_waiter_latches_older_satisfied_waiter_before_lower_write() {
    let gpu = 0x1122u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(414, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5140;
    let surface = 0x5141;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };

    // Queue older waiter B (wait_val=20, new_val=40) while counter is 0.
    let mut reg_b = [0u8; 32];
    reg_b[0..8].copy_from_slice(&0u64.to_le_bytes());
    reg_b[8..16].copy_from_slice(&20u64.to_le_bytes());
    reg_b[16..24].copy_from_slice(&40u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut reg_b,
        ),
        0
    );
    assert!(node.classes.has_semsurf_waiters());

    // Producer advances counter to 25 (satisfying both B and incoming A).
    os.write_u64(pages, 0, 25);

    // Already-satisfied REGISTER_WAITER A (wait_val=10, new_val=15) lowers counter to 15,
    // but must preserve B's pre-write satisfaction so B still completes and writes 40.
    let cas_before = os.cmpxchg_log.len();
    let mut reg_a = [0u8; 32];
    reg_a[0..8].copy_from_slice(&0u64.to_le_bytes());
    reg_a[8..16].copy_from_slice(&10u64.to_le_bytes());
    reg_a[16..24].copy_from_slice(&15u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0003,
            0,
            &mut reg_a,
        ),
        0
    );
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [15, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_set_value_stops_user_waiter_behind_satisfied_kernel_callback_waiter() {
    let gpu = 0x1123u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(415, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5150;
    let surface = 0x5151;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let semsurf_id = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(semsurf_id).unwrap();

    let add_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      wait_val: u64,
                      new_val: u64,
                      callback_fn: u64,
                      callback_arg: u64| {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id,
                gpu,
                client,
                handle: surface,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn,
                callback_arg,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    };

    // 1. Kernel callback waiter A (10->30, lower slot) + user waiter B (20->40, higher slot)
    //    on the same backing+index. SET_VALUE 25 must not let B write 40 ahead of A.
    add_waiter(&mut node, &mut os, 10, 30, 0x1001, 10);
    add_waiter(&mut node, &mut os, 20, 40, 0, 0);

    let mut set_25 = [0u8; 16];
    set_25[0..8].copy_from_slice(&0u64.to_le_bytes());
    set_25[8..16].copy_from_slice(&25u64.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0004,
            0,
            &mut set_25,
        ),
        0
    );
    assert_eq!(os.read_u64(pages, 0), 25);
    assert!(node.classes.has_semsurf_waiters());

    let mut fired = [FiredSemWaiter::default(); 4];
    let cas_before = os.cmpxchg_log.len();
    let emitted = node
        .classes
        .poll_semsurf_waiters(Some(gpu), &mut os, &mut fired);
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_fn, 0x1001);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(fired[0].status, status::OK);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. User waiter U0 (5->12) precedes kernel waiter A (10->30), which precedes user waiter
    //    B (20->40). SET_VALUE 25 runs U0 (writing 12) and stops before A so B does not run
    //    ahead of A; the kernel poll then applies A (30) followed by B (40).
    os.write_u64(pages, 0, 0);
    add_waiter(&mut node, &mut os, 5, 12, 0, 0);
    add_waiter(&mut node, &mut os, 10, 30, 0x1002, 10);
    add_waiter(&mut node, &mut os, 20, 40, 0, 0);

    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0004,
            0,
            &mut set_25,
        ),
        0
    );
    assert_eq!(os.read_u64(pages, 0), 12);
    assert!(node.classes.has_semsurf_waiters());

    let cas_before = os.cmpxchg_log.len();
    let emitted = node
        .classes
        .poll_semsurf_waiters(Some(gpu), &mut os, &mut fired);
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_fn, 0x1002);
    assert_eq!(fired[0].callback_arg, 10);
    assert_eq!(fired[0].status, status::OK);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_gpu_filtered_poll_preserves_cross_gpu_shared_counter_order() {
    let gpu_a = 0x1124u32;
    let gpu_b = 0x1125u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu_a)).unwrap();
    node.gpus.add(ga106(1, gpu_b)).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(416, false, 3);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (dev_a, sub_a) = subdevice_on(&mut node, &who, client, 0);
    let (_dev_b, sub_b) = subdevice_on(&mut node, &who, client, 1);

    let backing = 0x5160;
    let backing_other = 0x5161;
    let surf_a = 0x5162;
    let surf_b = 0x5163;
    let surf_other = 0x5164;
    for handle in [backing, backing_other] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                dev_a,
                handle,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    for (subdev, surf, mem) in [
        (sub_a, surf_a, backing),
        (sub_b, surf_b, backing),
        (sub_a, surf_other, backing_other),
    ] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                subdev,
                surf,
                CLASS_SEMAPHORE_SURFACE,
                &mut surface_params(mem),
            ),
            0
        );
    }
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let memory::Backing::System {
        pages: pages_other, ..
    } = node
        .classes
        .memory
        .find(client, backing_other)
        .unwrap()
        .backing
    else {
        panic!("expected system memory");
    };
    let sid_a = node.classes.find(client, surf_a).unwrap().instance;
    let sid_b = node.classes.find(client, surf_b).unwrap().instance;
    let sid_other = node.classes.find(client, surf_other).unwrap().instance;
    let rec_a = node.classes.find_semsurf(sid_a).unwrap();
    let rec_b = node.classes.find_semsurf(sid_b).unwrap();
    let rec_other = node.classes.find_semsurf(sid_other).unwrap();

    let add_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      rec: &SemSurfEntry,
                      gpu: u32,
                      handle: u32,
                      wait_val: u64,
                      new_val: u64,
                      callback_fn: u64,
                      callback_arg: u64| {
        node.classes.pin_semsurf_atomic_backing(rec, 0, os).unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id: rec.id,
                gpu,
                client,
                handle,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn,
                callback_arg,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    };

    // 1. B (10->30, GPU B) in lower slot, A (20->40, GPU A) in higher slot.
    //    GPU A's filtered poll must run B then A, leaving 40 and preserving each destination GPU.
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 10, 30, 0x2001, 1);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 20, 40, 0x2002, 2);
    os.write_u64(pages, 0, 25);

    let cas_before = os.cmpxchg_log.len();
    let mut fired = [FiredSemWaiter::default(); 4];
    let emitted = node
        .classes
        .poll_semsurf_waiters(Some(gpu_a), &mut os, &mut fired);
    assert_eq!(emitted, 2);
    assert_eq!(fired[0].gpu, gpu_b);
    assert_eq!(fired[0].callback_fn, 0x2001);
    assert_eq!(fired[0].status, status::OK);
    assert_eq!(fired[1].gpu, gpu_a);
    assert_eq!(fired[1].callback_fn, 0x2002);
    assert_eq!(fired[1].status, status::OK);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. Reverse slot order: A (20->40, GPU A) in lower slot, B (10->30, GPU B) in higher slot.
    os.write_u64(pages, 0, 0);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 20, 40, 0x2003, 3);
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 10, 30, 0x2004, 4);
    os.write_u64(pages, 0, 25);

    let cas_before = os.cmpxchg_log.len();
    let emitted = node
        .classes
        .poll_semsurf_waiters(Some(gpu_a), &mut os, &mut fired);
    assert_eq!(emitted, 2);
    assert_eq!(fired[0].gpu, gpu_b);
    assert_eq!(fired[0].callback_fn, 0x2004);
    assert_eq!(fired[0].status, status::OK);
    assert_eq!(fired[1].gpu, gpu_a);
    assert_eq!(fired[1].callback_fn, 0x2003);
    assert_eq!(fired[1].status, status::OK);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 3. When earlier waiter B's destination GPU cannot reserve a callback slot, defer the shared
    //    group without completing A, while still completing an unrelated GPU A group.
    os.write_u64(pages, 0, 25);
    os.write_u64(pages_other, 0, 10);
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 10, 30, 0x2005, 5);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 20, 40, 0x2006, 6);
    add_waiter(
        &mut node, &mut os, &rec_other, gpu_a, surf_other, 5, 15, 0x2007, 7,
    );

    let mut reserved_gpus = Vec::new();
    let mut emitted_list = Vec::new();
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu_a),
            &mut os,
            4,
            |gpu| {
                reserved_gpus.push(gpu);
                (gpu == gpu_a).then_some(())
            },
            |_, f, _| emitted_list.push(f),
        );
    assert_eq!(emitted, 1);
    assert_eq!(emitted_list[0].gpu, gpu_a);
    assert_eq!(emitted_list[0].callback_fn, 0x2007);
    assert_eq!(emitted_list[0].status, status::OK);
    assert_eq!(os.read_u64(pages_other, 0), 15);
    assert_eq!(os.read_u64(pages, 0), 25);
    assert!(reserved_gpus.contains(&gpu_b));

    // Once GPU B can reserve again, the deferred shared group completes in order (30 -> 40)
    // with each callback reservation charged to its destination GPU.
    let cas_before = os.cmpxchg_log.len();
    let mut emitted_with_tokens = Vec::new();
    node.classes.flush_pending_semsurf_thresholds(&mut os);
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu_a),
            &mut os,
            4,
            Some,
            |_, f, tok| emitted_with_tokens.push((f, tok)),
        );
    assert_eq!(emitted, 2);
    assert_eq!(emitted_with_tokens[0].0.gpu, gpu_b);
    assert_eq!(emitted_with_tokens[0].0.callback_fn, 0x2005);
    assert_eq!(emitted_with_tokens[0].1, Some(gpu_b));
    assert_eq!(emitted_with_tokens[1].0.gpu, gpu_a);
    assert_eq!(emitted_with_tokens[1].0.callback_fn, 0x2006);
    assert_eq!(emitted_with_tokens[1].1, Some(gpu_a));
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 4. GPU-filtered user waiter service also preserves cross-GPU shared-counter order.
    os.write_u64(pages, 0, 25);
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 10, 30, 0, 0);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 20, 40, 0, 0);
    let cas_before = os.cmpxchg_log.len();
    node.classes
        .service_ready_user_semsurf_waiters(None, None, Some(gpu_a), &mut os);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 5. Chained cross-GPU completion: when the last GPU-A waiter completes in pass 1 and
    //    advances the counter to satisfy a GPU-B waiter on the same (backing, index), pass 2
    //    keeps that group eligible and completes GPU B in the same call.
    os.write_u64(pages, 0, 15);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 10, 30, 0x2008, 8);
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 20, 40, 0x2009, 9);
    let cas_before = os.cmpxchg_log.len();
    let mut chained = Vec::new();
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu_a),
            &mut os,
            4,
            Some,
            |_, f, tok| chained.push((f, tok)),
        );
    assert_eq!(emitted, 2);
    assert_eq!(chained[0].0.gpu, gpu_a);
    assert_eq!(chained[0].0.callback_fn, 0x2008);
    assert_eq!(chained[0].1, Some(gpu_a));
    assert_eq!(chained[1].0.gpu, gpu_b);
    assert_eq!(chained[1].0.callback_fn, 0x2009);
    assert_eq!(chained[1].1, Some(gpu_b));
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // Same chained cross-GPU progression for user waiters.
    os.write_u64(pages, 0, 15);
    add_waiter(&mut node, &mut os, &rec_a, gpu_a, surf_a, 10, 30, 0, 0);
    add_waiter(&mut node, &mut os, &rec_b, gpu_b, surf_b, 20, 40, 0, 0);
    let cas_before = os.cmpxchg_log.len();
    node.classes
        .service_ready_user_semsurf_waiters(None, None, Some(gpu_a), &mut os);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [30, 40]);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_higher_then_lower_auto_update_latches_intermediate_dependent_waiter() {
    let gpu = 0x1127u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(418, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5180;
    let surf = 0x5181;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surf,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let sid = node.classes.find(client, surf).unwrap().instance;
    let rec = node.classes.find_semsurf(sid).unwrap();

    let add_waiter = |node: &mut Node,
                      os: &mut TestOs,
                      wait_val: u64,
                      new_val: u64,
                      callback_fn: u64,
                      callback_arg: u64| {
        node.classes
            .pin_semsurf_atomic_backing(&rec, 0, os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id: rec.id,
                gpu,
                client,
                handle: surf,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn,
                callback_arg,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    };

    // 1. Callback poll: two initially ready waiters write 50 then 30; dependent waiter on 40
    //    is latched by the intermediate write of 50 and completes on pass 2 (writing 60).
    os.write_u64(pages, 0, 20);
    add_waiter(&mut node, &mut os, 10, 50, 0x3001, 1);
    add_waiter(&mut node, &mut os, 15, 30, 0x3002, 2);
    add_waiter(&mut node, &mut os, 40, 60, 0x3003, 3);
    let cas_before = os.cmpxchg_log.len();
    let mut fired = [FiredSemWaiter::default(); 4];
    let emitted = node.classes.poll_semsurf_waiters(None, &mut os, &mut fired);
    assert_eq!(emitted, 3);
    assert_eq!(fired[0].callback_fn, 0x3001);
    assert_eq!(fired[1].callback_fn, 0x3002);
    assert_eq!(fired[2].callback_fn, 0x3003);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [50, 30, 60]);
    assert_eq!(os.read_u64(pages, 0), 60);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. User waiter service: same intermediate-advance latching behavior.
    os.write_u64(pages, 0, 20);
    add_waiter(&mut node, &mut os, 10, 50, 0, 0);
    add_waiter(&mut node, &mut os, 15, 30, 0, 0);
    add_waiter(&mut node, &mut os, 40, 60, 0, 0);
    let cas_before = os.cmpxchg_log.len();
    node.classes
        .service_ready_user_semsurf_waiters(None, None, None, &mut os);
    let payload_writes: Vec<u64> = os.cmpxchg_log[cas_before..]
        .iter()
        .filter(|&&(tok, off, width, _, _, ok)| tok == pages && off == 0 && width == 8 && ok)
        .map(|&(_, _, _, _, desired, _)| desired)
        .collect();
    assert_eq!(payload_writes, [50, 30, 60]);
    assert_eq!(os.read_u64(pages, 0), 60);
    assert!(!node.classes.has_semsurf_waiters());

    // 3. Split 32-bit surface (GV100): intermediate write leaves a reconstructed value higher than
    //    `new_val` because `maxSubmitted` holds a higher epoch (`0x1_0000_0030`). Writing `0x20`
    //    produces reconstructed `0x1_0000_0020`, latching B (`wait = 0x1_0000_0010`) before C
    //    writes `0x60` (reconstructed `0x60`).
    let split_gpu = 0x1128u32;
    let mut split_node = Box::new(Node::new());
    split_node.gpus.add(gv100_split(0, split_gpu)).unwrap();
    split_node.gpu_open(0).unwrap();
    let split_client = root(&mut split_node, &who);
    let (split_dev, split_sub) = subdevice_on(&mut split_node, &who, split_client, 0);
    let split_backing = 0x5182;
    let split_surf = 0x5183;
    assert_eq!(
        alloc_with(
            &mut split_node,
            &mut os,
            &mut eng,
            who,
            split_client,
            split_dev,
            split_backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    let mut split_params = [0u8; 16];
    split_params[0..4].copy_from_slice(&split_backing.to_le_bytes());
    split_params[4..8].copy_from_slice(&split_backing.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut split_node,
            &mut os,
            &mut eng,
            who,
            split_client,
            split_sub,
            split_surf,
            CLASS_SEMAPHORE_SURFACE,
            &mut split_params,
        ),
        0
    );
    let memory::Backing::System {
        pages: split_pages, ..
    } = split_node
        .classes
        .memory
        .find(split_client, split_backing)
        .unwrap()
        .backing
    else {
        panic!("expected system memory");
    };
    let split_sid = split_node
        .classes
        .find(split_client, split_surf)
        .unwrap()
        .instance;
    let split_rec = split_node.classes.find_semsurf(split_sid).unwrap();
    assert!(!split_rec.is_64bit);

    let add_split_waiter = |node: &mut Node,
                            os: &mut TestOs,
                            wait_val: u64,
                            new_val: u64,
                            callback_fn: u64,
                            callback_arg: u64| {
        node.classes
            .pin_semsurf_atomic_backing(&split_rec, 0, os)
            .unwrap();
        node.classes
            .add_semsurf_waiter(SemSurfWaiter {
                semsurf_id: split_rec.id,
                gpu: split_gpu,
                client: split_client,
                handle: split_surf,
                index: 0,
                wait_val,
                new_val,
                notify_handle: 0,
                callback_fn,
                callback_arg,
                os_record: 0,
                atomic_pinned: true,
                order: 0,
                satisfied: false,
            })
            .unwrap();
    };

    // 3a. Callback poll on split surface: D (`wait = 0x1_0000_0028`) is above reconstructed
    //     `0x1_0000_0020` but below raw `maxSubmitted = 0x1_0000_0030`, so it must stay pending.
    os.write_u64(split_pages, 0, 0x40);
    os.write_u64(split_pages, SEMSURF_MAX_SUBMITTED_OFF, 0x1_0000_0030);
    add_split_waiter(&mut split_node, &mut os, 0x10, 0x20, 0x3101, 1);
    add_split_waiter(&mut split_node, &mut os, 0x18, 0x60, 0x3102, 2);
    add_split_waiter(&mut split_node, &mut os, 0x1_0000_0010, 0, 0x3103, 3);
    add_split_waiter(&mut split_node, &mut os, 0x1_0000_0028, 0, 0x3104, 4);
    let mut split_fired = [FiredSemWaiter::default(); 4];
    let split_emitted = split_node
        .classes
        .poll_semsurf_waiters(None, &mut os, &mut split_fired);
    assert_eq!(split_emitted, 3);
    assert_eq!(split_fired[0].callback_fn, 0x3101);
    assert_eq!(split_fired[1].callback_fn, 0x3102);
    assert_eq!(split_fired[2].callback_fn, 0x3103);
    assert_eq!(split_fired[2].status, status::OK);
    assert_eq!(os.read_u64(split_pages, 0) & 0xffff_ffff, 0x60);
    assert!(split_node.classes.has_semsurf_waiters());
    assert!(split_node.classes.remove_semsurf_waiter(
        split_client,
        split_surf,
        0,
        0x1_0000_0028,
        (0, Some(0)),
        &mut os,
    ));
    assert!(!split_node.classes.has_semsurf_waiters());

    // 3b. User waiter service on split surface: same check with D staying pending.
    os.write_u64(split_pages, 0, 0x40);
    os.write_u64(split_pages, SEMSURF_MAX_SUBMITTED_OFF, 0x1_0000_0030);
    add_split_waiter(&mut split_node, &mut os, 0x10, 0x20, 0, 0);
    add_split_waiter(&mut split_node, &mut os, 0x18, 0x60, 0, 0);
    add_split_waiter(&mut split_node, &mut os, 0x1_0000_0010, 0, 0, 0);
    add_split_waiter(&mut split_node, &mut os, 0x1_0000_0028, 0, 0, 0);
    split_node
        .classes
        .service_ready_user_semsurf_waiters(None, None, None, &mut os);
    assert_eq!(os.read_u64(split_pages, 0) & 0xffff_ffff, 0x60);
    assert!(split_node.classes.has_semsurf_waiters());
    assert!(split_node.classes.remove_semsurf_waiter(
        split_client,
        split_surf,
        0,
        0x1_0000_0028,
        (0, Some(0)),
        &mut os,
    ));
    assert!(!split_node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_refused_bind_does_not_arm_earlier_routable_notify_index() {
    let gpu = 0x1126u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(417, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    eng.unsupported_semsurf_notify = Some(0xffff);
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5170;
    let surface = 0x5171;
    let channel = 0x5172;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    assert_eq!(
        node.mirror_gsp_placeholder(&who, client, device, 0x6c01, 0xa06c),
        status::OK
    );
    assert_eq!(
        node.mirror_gsp_placeholder(&who, client, 0x6c01, channel, 0xc76f),
        status::OK
    );

    let mut bind = [0u8; 40];
    bind[0..4].copy_from_slice(&channel.to_le_bytes());
    bind[4..8].copy_from_slice(&2u32.to_le_bytes());
    bind[8..12].copy_from_slice(&0x0cu32.to_le_bytes());
    bind[12..16].copy_from_slice(&0xffffu32.to_le_bytes());
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            surface,
            0x00da_0002,
            0,
            &mut bind,
        ),
        status::NOT_SUPPORTED.0
    );
    assert!(
        eng.semsurf_notify_regs.is_empty(),
        "refused bind must not call register_semsurf_notify on earlier routable indices"
    );
}

#[test]
fn semsurf_intermediate_latch_joins_ready_mask_before_higher_waiter() {
    let gpu = 0x1127u32;
    let mut node = Box::new(Node::new());
    node.gpus.add(ga106(0, gpu)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(418, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);
    let backing = 0x5180;
    let surface = 0x5181;
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            device,
            backing,
            memory::CLASS_SYSTEM,
            &mut sysmem_params(0x1000),
        ),
        0
    );
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            surface,
            CLASS_SEMAPHORE_SURFACE,
            &mut surface_params(backing),
        ),
        0
    );
    let memory::Backing::System { pages, .. } =
        node.classes.memory.find(client, backing).unwrap().backing
    else {
        panic!("expected system memory");
    };
    let sid = node.classes.find(client, surface).unwrap().instance;
    let rec = node.classes.find_semsurf(sid).unwrap();

    let add_waiter =
        |node: &mut Node, os: &mut TestOs, wait_val: u64, new_val: u64, cb_fn: u64, cb_arg: u64| {
            node.classes
                .pin_semsurf_atomic_backing(&rec, 0, os)
                .unwrap();
            node.classes
                .add_semsurf_waiter(SemSurfWaiter {
                    semsurf_id: rec.id,
                    gpu,
                    client,
                    handle: surface,
                    index: 0,
                    wait_val,
                    new_val,
                    notify_handle: 0,
                    callback_fn: cb_fn,
                    callback_arg: cb_arg,
                    os_record: 0,
                    atomic_pinned: true,
                    order: 0,
                    satisfied: false,
                })
                .unwrap();
        };

    // 1. Poll path: B (wait 20, new 40) is pre-latched while callback reservation is unavailable,
    //    then counter drops below 10 and C (wait 18, new 30) + D (wait 10, new 19) are registered.
    //    When counter rises to 10, D stores 19 -> latches C -> C must fire BEFORE B so counter
    //    ends at 40 (not 30).
    os.write_u64(pages, 0, 20);
    add_waiter(&mut node, &mut os, 20, 40, 0x4102, 2);
    let mut fired = [FiredSemWaiter::default(); 4];
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            4,
            |_| None::<()>,
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 0);
    os.write_u64(pages, 0, 0);
    add_waiter(&mut node, &mut os, 18, 30, 0x4103, 3);
    add_waiter(&mut node, &mut os, 10, 19, 0x4104, 4);
    os.write_u64(pages, 0, 10);
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            4,
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 3);
    assert_eq!(fired[0].callback_fn, 0x4104); // D (wait 10 -> 19)
    assert_eq!(fired[1].callback_fn, 0x4103); // C (wait 18 -> 30)
    assert_eq!(fired[2].callback_fn, 0x4102); // B (wait 20 -> 40)
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());

    // 2. User service path: same B/C/D ordering when B was pre-latched by an earlier poll
    //    (callback waiter A consumes capacity 1, leaving user waiter B queued with `satisfied = true`).
    os.write_u64(pages, 0, 20);
    add_waiter(&mut node, &mut os, 5, 0, 0x4101, 1); // A (consumes capacity 1)
    add_waiter(&mut node, &mut os, 20, 40, 0, 0); // B (latched satisfied, left queued)
    let emitted = node
        .classes
        .poll_ready_semsurf_waiters_with_callback_reservations(
            Some(gpu),
            &mut os,
            1,
            |_| Some(()),
            |i, completion, _| fired[i] = completion,
        );
    assert_eq!(emitted, 1);
    assert_eq!(fired[0].callback_fn, 0x4101);
    assert!(node.classes.has_semsurf_waiters());
    os.write_u64(pages, 0, 0);
    add_waiter(&mut node, &mut os, 18, 30, 0, 0);
    add_waiter(&mut node, &mut os, 10, 19, 0, 0);
    os.write_u64(pages, 0, 10);
    node.classes
        .service_ready_user_semsurf_waiters(None, None, None, &mut os);
    assert_eq!(os.read_u64(pages, 0), 40);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn semsurf_bounced_payload_preserves_atomic_max_submitted_on_concurrent_raise() {
    struct ConcurrentMaxRaiseOs<'a> {
        inner: &'a mut TestOs,
        max_token: OsToken,
        injected: bool,
    }

    impl OsMemory for ConcurrentMaxRaiseOs<'_> {
        forward_page_memory!();
        forward_memory!(
            kernel_read,
            kernel_write,
            check_atomic_backing,
            kernel_cmpxchg_u32
        );
        typed_reads_from_u64!(u64, u32);
        pin_via_backing_check!();

        fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
            let (_, buf) = self.inner.pages.iter().find(|(t, _)| *t == pages)?;
            let off = offset as usize;
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }

        fn kernel_cmpxchg_u64(
            &mut self,
            gpu: u32,
            pages: OsToken,
            offset: u64,
            expected: u64,
            desired: u64,
        ) -> Result<u64, NvStatus> {
            if !self.injected && pages == self.max_token && offset == SEMSURF_MAX_SUBMITTED_OFF {
                self.injected = true;
                // Simulate another writer advancing maxSubmitted from 10 to 30 before our CAS.
                self.inner
                    .write_u64(self.max_token, SEMSURF_MAX_SUBMITTED_OFF, 30);
            }
            self.inner
                .kernel_cmpxchg_u64(gpu, pages, offset, expected, desired)
        }
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(8411, false, 1);
    let mut os = TestOs::default();
    let mut eng = TestEngine::active();
    let client = root(&mut node, &who);
    let (device, subdevice) = subdevice_on(&mut node, &who, client, 0);

    let (sem_h, max_h) = (0x501u32, 0x502u32);
    for h in [sem_h, max_h] {
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                client,
                device,
                h,
                memory::CLASS_SYSTEM,
                &mut sysmem_params(0x1000),
            ),
            0
        );
    }
    let memory::Backing::System { pages: sem_tok, .. } =
        node.classes.memory.find(client, sem_h).unwrap().backing
    else {
        panic!("expected system memory for payload");
    };
    let memory::Backing::System { pages: max_tok, .. } =
        node.classes.memory.find(client, max_h).unwrap().backing
    else {
        panic!("expected system memory for maxSubmitted");
    };

    let mut ss_params = [0u8; 16];
    ss_params[0..4].copy_from_slice(&sem_h.to_le_bytes());
    ss_params[4..8].copy_from_slice(&max_h.to_le_bytes());
    assert_eq!(
        alloc_with(
            &mut node,
            &mut os,
            &mut eng,
            who,
            client,
            subdevice,
            0xda99,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_params,
        ),
        status::OK.0
    );

    // Payload backing is bounced (rejects atomics), while maxSubmitted backing supports CAS.
    os.write_u64(sem_tok, 0, 10);
    os.write_u64(max_tok, SEMSURF_MAX_SUBMITTED_OFF, 10);
    os.non_atomic_tokens.push(sem_tok);

    let mut race_os = ConcurrentMaxRaiseOs {
        inner: &mut os,
        max_token: max_tok,
        injected: false,
    };
    let mut sv = [0u8; 16];
    sv[8..16].copy_from_slice(&20u64.to_le_bytes());
    let log_before = race_os.inner.write_log.len();
    assert_eq!(
        ctrl_with_flags(
            &mut node,
            &mut race_os,
            &mut eng,
            who,
            client,
            0xda99,
            0x00da_0004,
            0,
            &mut sv,
        ),
        status::OK.0
    );
    assert!(race_os.injected, "atomic maxSubmitted backing must use CAS");
    assert_eq!(
        race_os.inner.read_u64(max_tok, SEMSURF_MAX_SUBMITTED_OFF),
        30,
        "concurrent higher maxSubmitted must not be overwritten by desired=20"
    );
    assert_eq!(race_os.inner.read_u64(sem_tok, 0) & 0xffff_ffff, 20);
    assert_eq!(race_os.inner.write_log[log_before..], [(sem_tok, 0)]);
}
