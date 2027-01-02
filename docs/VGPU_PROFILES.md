# SR-IOV vGPU profiles

A profile belongs to a VF on a specific PF. It describes the resources and guest-visible capabilities of one VFIO lease. Profiles are configured on the host while the VF is closed and stay fixed across software reset until the lease closes. All writes and the lease transition use the VF's mutex.

## Interface

> **Checkout status:** The `nvidia_rs_vfio_pci` VFIO variant module, its `vgpu_profile`/`vgpu_active_profile` sysfs attributes, and the `vgpu_vram_mb` module parameter are planned and not yet built by `kernel-open/Kbuild` in this checkout (`kernel-open/vfio_vgpu/` currently contains only header definitions). Until that module lands, `tools/vgpu_profiles.py` stops with `bind the PF to nvidia_rs and load the VFIO mediator first`.

Once integrated, the VFIO variant will expose `vgpu_profile` on the bound VF under `/sys/bus/pci/devices/<vf>/`. The attribute reads and writes three space-separated sizes in MiB, in the order below, followed by a generation UUID. The kernel applies the sizes and generation together after validation. VFIO open snapshots the tuple in the read-only `vgpu_active_profile` attribute. The PF locates each VF through its `virtfn<N>` link. Unbind clears the profile.

- `vram_mb` sets the framebuffer size in MiB. Zero selects the module `vgpu_vram_mb` default. A zero module default selects the VF's physical BAR1 size.
- `bar1_mb` caps the guest BAR1 aperture to a power of two in MiB. Zero selects the native size. The requested aperture must fit in the VF's physical BAR1.
- `plugin_heap_mb` reserves host-only framebuffer space. Zero selects the 64 MiB default. Explicit sizes must be at least 64 MiB.

`tools/vgpu_profiles.py` accepts a local JSON array in VF order. It configures the requested VFs and uses the VFIO guest harness to run the same workload in a VM per VF when `--cmd` is supplied. QEMU starts paused and the harness resumes it after verifying the opened VF's snapshot. Optional `device_id`, `sub_vendor_id`, and `sub_device_id` integers set the QEMU-visible PCI identity. For example, `profiles.json` can contain the following array.

```json
[
  {"vram_mb": 2048, "bar1_mb": 128},
  {"vram_mb": 4096, "plugin_heap_mb": 128},
  {"vram_mb": 1024}
]
```

```sh
sudo python3 tools/vgpu_profiles.py --pf 0000:01:00.0 profiles.json
```

The host kernel must enable `CONFIG_PCI_IOV=y` so `nvidia_rs` can enable and tear down VFs via its `sriov_configure` callback. Because `nv_rs_sriov_configure` is opt-in (see `SD-5223` in `docs/STOCK_DIVERGENCES.md`), build `nvidia_rs.ko` with `-DNV_RS_GPL_SRIOV=1` (for example via `KCFLAGS="-DNV_RS_GPL_SRIOV=1"`), otherwise writing `sriov_numvfs` fails on a default build. The PF must already be bound to `nvidia_rs`, and the planned `nvidia_rs_vfio_pci` variant module must be loaded once integrated. On GA10x PFs whose SR-IOV capability is hidden by default, load `nvidia_rs` with `sriov_bdfs=<bdf>` before PCI discovery (see `kernel-open/nvidia/sriov_reveal.c`) so Linux initializes SR-IOV on the PF; that reveal path requires an x86-64 kernel with `CONFIG_DYNAMIC_FTRACE_WITH_REGS`, `CONFIG_HAVE_DYNAMIC_FTRACE_WITH_ARGS`, and `ftrace_regs_set_instruction_pointer` (upstream in Linux 6.2 or backported; see `docs/KERNEL_COMPAT.md`), otherwise reveal initialization returns `-EOPNOTSUPP`. `nvidia_rs.ko` depends on `iommufd`, which `insmod` does not load, so run `modprobe iommufd` before inserting it from the build tree. After enabling VFs, rescan the PF's own bus through `/sys/class/pci_bus/<domain>:<bus>/rescan`, for example `/sys/class/pci_bus/0000:01/rescan` for the PF above. Rescanning the root port's device instead leaves the VF BARs unassigned. Each VF needs its own IOMMU group. Once the mediator module is integrated, guests will run a stock 620-series driver taking the guest vGPU path (the planned mediator in `src/nvidia/src/vgpu_mediator.rs` targets the 620.73.04 vGPU-GSP guest ABI). The harness loads the guest kernel modules from the host DKMS tree or `target/stock-620-kmods/`, and the guest mounts the host's `/usr` for its CUDA and NVML userspace. It refuses to start a guest when no 620-series kernel modules exist, but it does not compare the host's `libcuda.so.1` or `libnvidia-ml.so.1` versions against the selected modules; operators must verify matching host library versions explicitly before starting the guest. The VFIO guest harness defaults `--mediated-vf` runs to `--driver stock` and refuses `--driver rust`, because `nvidia_rs` would boot the VF as a bare PF. The tool leaves the VFs configured for repeated testing.

| Profile field | Validation and enforcement |
| --- | --- |
| VRAM and plugin heap reservation | VRAM is specified in MiB and must be a whole number of VMMU segments. Round the disjoint host-only plugin reservation to whole segments and keep it outside the guest framebuffer. |
| Channel count | Lease a contiguous hardware ChID interval shared across the VF's enabled runlists. Program the same interval in the runlists and use it for GSP allocation and USERMODE doorbell translation. The VF cannot use PF or other VF ChIDs. |
| BAR1 and aperture size | Cap the exposed BAR1 region and every read, write, and mapping consistently. Preserve the VF's PCI BAR shape, or use a mediated BAR for sizes the physical VF cannot represent. Match the guest static data and the hardware mapping. |
| Engine mask | Intersect the requested GR, CE, NVDEC and NVENC mask with hardware and firmware support. Use the resulting mask for guest enumeration and reject object allocation, scheduling and doorbells targeting disabled engines. |
| Scheduling | A timeslice and a scheduling mode describe best effort, equal share, or fixed share. Fixed share requires an admitted weight, with the per-PF scheduler enforcing the total budget. Scheduler changes apply under the PF resource lock. |
| Displays and resolution | Apply display count and mode bounds to a virtual display implementation. A compute-only VF has zero virtual displays. |
| Frame-rate limiter | Enforce this where the virtual graphics path can account for presented frames. |
| PCI identity | The VM launcher supplies guest device, subsystem vendor, and subsystem device IDs through QEMU VFIO properties. The physical VF's kernel IDs still govern matching and binding. |

Hardware-dependent settings require a backend that can enforce them. Unsupported values must fail admission. Reporting a smaller size or engine set in a guest query alone cannot implement a resource limit.

## Framebuffer and channel allocation

Track whole, disjoint physical VRAM intervals per PF. Each occupied interval includes the host-only plugin reservation and the guest VMMU span. Allocate from the highest fitting free interval so the unreserved lower range remains available to the PF. Free intervals can be represented by the gaps between active leases. Releasing a lease coalesces the neighboring gaps automatically. Lower the PF's `client_last` only when the new allocation enters the PF-visible range and the allocator confirms that the affected range is free. After teardown, raise `client_last` to the first surviving reservation, or to its original value when the last lease closes.

Validate the guest span against the PF's VMMU segment table geometry before programming any registers. Scrub framebuffer contents before mapping a range for a new tenant. Quiesce a VF and retire its firmware objects before revoking the VMMU span and invalidating translations. Keep the interval reserved if retirement cannot be confirmed. Allocation must also account for the guest DMA mappings and the host-reserved PDE rewrite before relying on concurrent guest isolation.

Discover the bound VF index and SR-IOV capacity from PCI. Admission also depends on the GFIDs representable by the VMMU table and runlist configuration, the available VRAM segments, and the ChID space common to the selected runlists. The software mediator lifetime is owned by the VFIO device. The shared PF state arbitrates overlapping resources, and firmware traffic still uses the PF's GSP queue lock.

Hosts and guests choose RM handles independently. In R580, GSP-RM allocates ordinary VF client roots from GFID-specific handle ranges. Child handles resolve within the owning client's resource map. VF-scoped dispatch must preserve the correspondence between guest clients and their firmware clients, including references embedded in requests and replies. An offline regression must exercise allocation, control, and free with identical guest handles on two VFs.

Stock CPU-RM registers a host vGPU before submitting the per-GFID plugin boot control. It supplies framebuffer segments, ChID offsets, and the plugin heap and buffer layout. It writes the GFID into subsequent device RPCs only after boot succeeds. Closing the last host vGPU reference shuts the plugin down and then requests firmware cleanup.

An SR-IOV PF boots GSP-RM as the stock host does: `RMSetSriovMode=1` sets the firmware's `bSriovEnabled` and plugin offload, `GSP_SET_SYSTEM_INFO` carries the VF capability, and the WPR heap is the fixed 581 MiB vGPU heap with 32 VF partitions. In the proposed host-mediator design (not yet wired into a kernel VFIO module in this checkout), profile admission reserves the host-only heap, publishes the VF's VMMU mapping and runlist, and forwards guest RM requests on the PF queue with GFID zero rather than using stock's registered host vGPU + GFID-tagged plugin RPCs; if this GFID-0 mediation is retained when wired into `nvidia_rs.ko`, it must be recorded as an `SD-<id>` entry in `docs/STOCK_DIVERGENCES.md`. For R580 stock reference comparisons, NVIDIA vGPU 19.6 pairs the R580.178.04 Linux guest driver with Virtual GPU Manager 580.178.05 ([NVIDIA vGPU release notes](https://docs.nvidia.com/vgpu/19.0/grid-vgpu-release-notes-generic-linux-kvm/release-notes.html#generic-linux-vgpu-software-driver-versions)), whereas the planned mediator guest harness above targets the 620.73.04 vGPU-GSP guest ABI.

## Evidence and qualification

The sysfs interface, opaque mediator ownership, allocator policy, and CLI are host-side design. The existing Ampere VMMU table, GFID encoding, runlist programming, and GSP-RM interfaces are the starting points for stock comparison. Profile controls involving firmware or hardware require 580.178.04 call graph and instruction analysis before changing their encoding or ordering. Audit GA106 support separately from data-center SKU behavior.

Before any hardware run (including single-VF CLI tests as well as concurrent multi-guest workloads), the following prerequisites are mandatory:
1. Pass the full validation gate (`KCFLAGS="-DNV_RS_GPL_SRIOV=1" sh tools/validate_all.sh`, `AGENTS.md` §1) on a clean tree before loading `nvidia_rs` and binding the PF, so the gate validates and preserves the SR-IOV-enabled module build.
2. Follow the `AGENTS.md` §2 hardware safety rules (driver health checks, per-command timeouts, no sysfs PCI resets, and disposable VFIO VMs).
3. Pass offline tests covering profile validation, rollback, detach/reuse, per-VF handle isolation, disjoint firmware client namespaces, and guest DMA/PDE confinement (with multi-VF contention/middle-VF reuse cases also required before concurrent multi-guest workloads).

Only after those prerequisites pass, start guests on hardware with distinct configured VRAM capacities and run `deviceQuery`, bandwidth, and matmul in parallel, check data confinement with independent per-guest patterns, and verify detach, reuse, and a changed profile on reattach. Keep module validation, GSP analysis, and live guest evidence attributable to the relevant software revision and evidence category (`AGENTS.md` §1).

## Current implementation status

`tools/vgpu_profiles.py` and `tools/vm/run_vfio_guest.py` implement profile parsing, VF configuration, and mediated guest launch orchestration for VRAM, BAR1, plugin reservation, and guest PCI identity; the `nvidia_rs_vfio_pci` kernel variant module and its `vgpu_profile`/`vgpu_active_profile` sysfs attributes are not yet built in this checkout (`kernel-open/vfio_vgpu/` currently contains only headers). In a historical, unattributed replacement hardware execution on GA106 (pre-split, not tied to a tagged revision; requires re-verification on a current checkout), submitting the GFID 1 plugin boot request without host vGPU registration stopped GSP-RM command consumption and required a GPU reset. Profile admission uses the mediator path. The bridge design has one lease per VF and the PF keeps segment reservations across uncertain teardown. The fixed firmware-side GFID and ChID limits still apply. Engine masks, scheduling, displays, and frame-rate limiting require the corresponding firmware or hardware support. Concurrent guests still require disjoint firmware client namespaces and validation of the guest DMA and PDE paths. Hardware qualification is pending.
