#![allow(dead_code)]
#[path = "../../src/nvidia/kernel/dma.rs"]
mod dma;
#[path = "../../src/nvidia/kernel/gpu.rs"]
mod gpu;
#[path = "../../src/nvidia/kernel/gpu_registry.rs"]
mod registry;
use core::{ffi::c_void, mem::MaybeUninit, ptr};
use nv_rs_core::gpu::hbm_clock::HbmCoeff;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Barrier, Mutex,
};
static TEST_LOCK: Mutex<()> = Mutex::new(());
unsafe extern "C" {
    fn fixture_pci_create() -> *mut c_void;
    fn fixture_pci_close(pci: *mut c_void) -> i32;
    fn fixture_pci_set_dsn(pci: *mut c_void, dsn: u64);
    fn fixture_module_pins() -> u32;
}
struct Cleanup {
    gpu: *mut MaybeUninit<gpu::KernelGpu>,
    pci: *mut c_void,
    destroyed: Arc<AtomicUsize>,
    operation_held: AtomicBool,
}
unsafe extern "C" fn destroy(raw: *mut c_void) {
    unsafe {
        let owner = Box::from_raw(raw.cast::<Cleanup>());
        assert_eq!(fixture_pci_close(owner.pci), 0);
        drop(Box::from_raw(owner.gpu));
        owner.destroyed.fetch_add(1, Ordering::SeqCst);
    }
}
unsafe extern "C" fn retry(_: *mut c_void) {
    panic!("unexpected cleanup retry");
}
unsafe extern "C" fn lock(raw: *mut c_void) -> i32 {
    let owner = unsafe { &*raw.cast::<Cleanup>() };
    assert!(!owner.operation_held.swap(true, Ordering::AcqRel));
    0
}
unsafe extern "C" fn unlock(raw: *mut c_void) {
    let owner = unsafe { &*raw.cast::<Cleanup>() };
    assert!(owner.operation_held.swap(false, Ordering::AcqRel));
}
struct Prepared {
    raw: *mut gpu::KernelGpu,
    pci: *mut c_void,
    key: registry::Key,
    released: bool,
    destroyed: Arc<AtomicUsize>,
}
impl Prepared {
    fn new() -> Self {
        Self::new_for(0x1db5, 0x1400_00a1, 0x1400_0000)
    }
    fn new_for(device: u16, boot0: u32, boot42: u32) -> Self {
        unsafe {
            let pci = fixture_pci_create();
            assert!(!pci.is_null());
            let raw = Box::into_raw(Box::new(MaybeUninit::<gpu::KernelGpu>::uninit()));
            let destroyed = Arc::new(AtomicUsize::new(0));
            let cleanup = Box::into_raw(Box::new(Cleanup {
                gpu: raw,
                pci,
                destroyed: destroyed.clone(),
                operation_held: AtomicBool::new(false),
            }));
            let info = gpu::ProbeInfo {
                vendor: 0x10de,
                device,
                subvendor: 0x10de,
                subdevice: 0,
                boot0,
                boot1: 0,
                boot42,
            };
            assert_eq!(
                gpu::nv_rs_gpu_prepare_owned(
                    pci,
                    &info,
                    raw.cast(),
                    cleanup.cast(),
                    Some(destroy),
                    Some(retry),
                    Some(lock),
                    Some(unlock)
                ),
                0
            );
            assert_eq!(
                gpu::nv_rs_gpu_set_probe_identity(raw.cast(), 7, 26, 3, 5, 0),
                0
            );
            Self {
                raw: raw.cast(),
                pci,
                key: registry::Key::invalid(),
                released: false,
                destroyed,
            }
        }
    }
    fn publish(&mut self) -> i32 {
        let code =
            unsafe { registry::nv_rs_gpu_registry_publish(self.raw, self.pci, &mut self.key) };
        if code != 0 {
            assert_eq!(self.key, registry::Key::invalid());
        }
        code
    }
    fn remove(&mut self) {
        if !self.released {
            self.released = true;
            if self.key.generation() != 0 {
                assert_eq!(
                    unsafe { registry::nv_rs_gpu_registry_retire(self.raw, &self.key) },
                    0
                );
            }
            unsafe { gpu::nv_rs_gpu_release_driver(self.raw) };
        }
    }
}
impl Drop for Prepared {
    fn drop(&mut self) {
        self.remove();
    }
}
#[test]
fn gp100_hbm_requires_a_serial_and_preserves_the_baseline_across_reprobe() {
    let _lock = TEST_LOCK.lock().unwrap();
    let prepare = || Prepared::new_for(0x15f0, 0x1300_00a1, 0x1300_0000);
    let dsn = 0x1234_5678_9abc_def0;
    let baseline = HbmCoeff(0x0001_3502);
    let first = prepare();
    let lease = unsafe { gpu::GpuLease::acquire_pinned(first.raw) }.unwrap();
    let guard = unsafe { lease.lock_register_io() }.unwrap();
    assert_eq!(guard.refresh_gp100_hbm_baseline(), Ok(None));
    assert!(!guard.reserve_gp100_hbm_slot());
    unsafe { fixture_pci_set_dsn(first.pci, u64::MAX) };
    assert!(!guard.reserve_gp100_hbm_slot());

    unsafe { fixture_pci_set_dsn(first.pci, dsn) };
    assert!(guard.reserve_gp100_hbm_slot());
    lease.record_gp100_hbm_baseline(baseline);
    drop(guard);
    drop(lease);
    drop(first);

    let rebound = prepare();
    let lease = unsafe { gpu::GpuLease::acquire_pinned(rebound.raw) }.unwrap();
    let guard = unsafe { lease.lock_register_io() }.unwrap();
    assert_eq!(guard.refresh_gp100_hbm_baseline(), Err(-11));
    unsafe { fixture_pci_set_dsn(rebound.pci, dsn) };
    assert_eq!(guard.refresh_gp100_hbm_baseline(), Ok(Some(baseline)));
    lease.clear_gp100_hbm_baseline();
}
#[test]
fn generation_lookup_retirement_and_retained_gpu_lifetime() {
    let _lock = TEST_LOCK.lock().unwrap();
    assert!(registry::keys().iter().all(Option::is_none));
    let mut p = Prepared::new();
    assert_eq!(p.publish(), 0);
    assert_eq!(unsafe { fixture_module_pins() }, 0); // registry never pins an idle base
    let old = p.key;
    let lease = unsafe { registry::acquire(old) }.unwrap();
    let cloned = lease.try_clone().unwrap();
    assert!(lease.same_owner(&cloned));
    drop(cloned);
    let other = Prepared::new();
    let other_lease = unsafe { gpu::GpuLease::acquire_pinned(other.raw) }.unwrap();
    assert_eq!(lease.pci_identity(), other_lease.pci_identity());
    assert!(!lease.same_owner(&other_lease));
    drop(other_lease);
    drop(other);
    let pci_identity = lease.pci_identity().unwrap();
    assert_eq!(pci_identity.gpu_id(), 0x0007_1a03);
    assert_eq!(pci_identity.domain_bus_device(), 0x0000_0007_0000_1a03);
    assert_eq!(pci_identity.function, 5);
    assert!(!pci_identity.is_virtfn);
    assert_eq!(lease.boot().unwrap().boot42, 0x14000000);
    assert!(!lease.hardware_ready());
    assert_eq!(registry::key_for(&lease), Ok(old));
    let mut duplicate = registry::Key::invalid();
    assert_eq!(
        unsafe { registry::nv_rs_gpu_registry_publish(p.raw, p.pci, &mut duplicate) },
        -17
    );
    assert_eq!(duplicate, registry::Key::invalid());
    let mut retained_key = old;
    assert_eq!(
        unsafe { registry::nv_rs_gpu_registry_publish(p.raw, p.pci, &mut retained_key) },
        -17
    );
    assert_eq!(retained_key, old); // failure cannot erase retirement credentials
    p.remove();
    assert_eq!(p.destroyed.load(Ordering::SeqCst), 0);
    assert!(unsafe { registry::acquire(old) }.is_err());
    assert_eq!(lease.identity(), Err(-19));
    assert_eq!(lease.pci_identity(), Err(-19));
    assert_eq!(registry::key_for(&lease), Err(-19));
    assert!(registry::keys().iter().all(Option::is_none));
    drop(lease);
    assert_eq!(p.destroyed.load(Ordering::SeqCst), 1);
    let mut next = Prepared::new();
    assert_eq!(next.publish(), 0);
    assert_eq!(next.key.index(), old.index());
    assert_ne!(next.key.generation(), old.generation());
    assert!(unsafe { registry::acquire(old) }.is_err());
    assert_eq!(
        unsafe { registry::nv_rs_gpu_registry_retire(next.raw, &old) },
        -19
    );
    drop(unsafe { registry::acquire(next.key) }.unwrap());
    next.remove();
    assert_eq!(unsafe { fixture_module_pins() }, 0);
}
#[test]
fn probe_identity_is_write_once_and_rejects_truncated_fields() {
    let _lock = TEST_LOCK.lock().unwrap();
    let p = Prepared::new();
    unsafe {
        assert_eq!(
            gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 256, 0, 0, 0),
            -22
        );
        assert_eq!(
            gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 0, 32, 0, 0),
            -22
        );
        assert_eq!(gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 0, 0, 8, 0), -22);
        assert_eq!(gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 0, 0, 0, 2), -22);
        assert_eq!(gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 0, 0, 0, 0), -17);
        let lease = gpu::GpuLease::acquire_pinned(p.raw).unwrap();
        assert_eq!(gpu::nv_rs_gpu_set_probe_identity(p.raw, 0, 0, 0, 0, 0), -16);
        assert_eq!(lease.pci_identity().unwrap().gpu_id(), 0x0007_1a03);
    }
    // Original ID truncates only domain's high16 bits and ignores function.
    let identity = gpu::PciIdentity {
        domain: 0xabcd_1234,
        bus: 0xff,
        slot: 31,
        function: 7,
        is_virtfn: true,
    };
    assert_eq!(identity.gpu_id(), 0x1234_ff1f);
    assert_eq!(identity.domain_bus_device(), 0xabcd_1234_0000_ff1f);
}
#[test]
fn full_registry_rejects_without_consuming_driver_base() {
    let _lock = TEST_LOCK.lock().unwrap();
    let mut gpus = Vec::new();
    for _ in 0..registry::MAX_GPUS {
        let mut p = Prepared::new();
        assert_eq!(p.publish(), 0);
        gpus.push(p);
    }
    assert_eq!(
        registry::keys().iter().flatten().count(),
        registry::MAX_GPUS
    );
    assert_eq!(unsafe { fixture_module_pins() }, 0);
    let mut extra = Prepared::new();
    assert_eq!(extra.publish(), -28);
    assert_eq!(extra.destroyed.load(Ordering::SeqCst), 0);
    extra.remove();
    assert_eq!(extra.destroyed.load(Ordering::SeqCst), 1);
    drop(gpus);
    assert!(registry::keys().iter().all(Option::is_none));
}
#[test]
fn foreign_pci_and_invalid_output_are_rejected_without_publication() {
    let _lock = TEST_LOCK.lock().unwrap();
    let p = Prepared::new();
    let mut key = registry::Key::invalid();
    assert_eq!(
        unsafe {
            registry::nv_rs_gpu_registry_publish(p.raw, ptr::dangling_mut::<u8>().cast(), &mut key)
        },
        -18
    );
    let mut aligned = [0u64; 3];
    let unaligned = unsafe { aligned.as_mut_ptr().cast::<u8>().add(1).cast() };
    assert_eq!(
        unsafe { registry::nv_rs_gpu_registry_publish(p.raw, p.pci, unaligned) },
        -22
    );
    assert!(registry::keys().iter().all(Option::is_none));
    assert!(unsafe { registry::acquire(registry::Key::invalid()) }.is_err());
    assert_eq!(unsafe { fixture_module_pins() }, 0);
}
#[test]
fn acquired_worker_lease_outlives_unpublication_and_base_release() {
    let _lock = TEST_LOCK.lock().unwrap();
    let mut p = Prepared::new();
    assert_eq!(p.publish(), 0);
    let key = p.key;
    let acquired = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let (a, b) = (acquired.clone(), release.clone());
    let worker = std::thread::spawn(move || {
        let lease = unsafe { registry::acquire(key) }.unwrap();
        a.wait();
        b.wait();
        assert_eq!(lease.identity(), Err(-19));
        drop(lease);
    });
    acquired.wait();
    p.remove();
    assert_eq!(p.destroyed.load(Ordering::SeqCst), 0);
    assert!(unsafe { registry::acquire(key) }.is_err());
    release.wait();
    worker.join().unwrap();
    assert_eq!(p.destroyed.load(Ordering::SeqCst), 1);
    assert_eq!(unsafe { fixture_module_pins() }, 0);
}
