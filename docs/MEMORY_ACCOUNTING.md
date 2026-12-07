# VRAM memory accounting

How `nvidia_rs` accounts for video memory differs between the GSP-RM
(Turing/Ampere/Ada and newer) and legacy pre-GSP
(Maxwell/Pascal/Volta) paths. This document explains the three numbers operators see, where
they come from, and why reserved amounts differ from the stock NVIDIA
driver. No mechanism below changes physical VRAM: every reservation is
driver-internal accounting for page tables, runlists and kernel-side
pools, never a hardware reservation or protection mechanism.

## Terminology

- **Physical capacity** — the board's installed framebuffer size
  (e.g. 4 GiB on the RTX A400). NVML `memory.total` is the
  *reported available* capacity and may sit slightly below the
  installed size (4094 MiB on the A400). It is identical under the
  stock driver and `nvidia_rs` on the same board, **unless an
  effective `vram_limit_mb` / `vram_limit_mb_map` clamp is
  configured** or the board runs with ECC enabled: the clamp caps the
  reported totals (`RAM_SIZE` is published from the effective capped
  size on both the GSP and legacy paths), and ECC can make NVML
  report below the installed capacity as well. The comparisons below
  assume neither applies.
- **Driver reservations** — memory the driver keeps for itself
  (page tables, dummy pages, runlists, GSP-RM bookkeeping, the
  kernel-side pool). Reported as NVML `memory.reserved`.
- **Application-visible memory** — what CUDA reports as
  `totalGlobalMem` / `cudaMemGetInfo().total`. This equals
  `memory.total - memory.reserved` under both drivers, again for the
  reported (possibly clamped) totals.

## GSP-RM path (e.g. RTX A400, GA107)

The framebuffer size comes from GSP-RM's own static information
(`FB length`). `nvidia_rs` additionally carves a kernel-side pool from
the top of the client heap:

- `internal_bytes(heap)` = `clamp(heap / 32, 128 MiB, 512 MiB)`,
  aligned down (`kernel-open` counterpart of `src/nvidia/kernel/ga10x_mem.rs`).
  On the 4 GiB RTX A400 this is 128 MiB.
- The patched `FB_GET_INFO_V2` HEAP_SIZE index publishes the user
  video-memory extent with that pool excluded, and CUDA's
  `totalGlobalMem` tracks it.
- GSP-RM's own top-of-FB reserves can differ slightly between boots
  (WPR2 / fw-heap layout), offsetting part of the carve.

### Physical evidence (RTX A400, VM qualification, stock 580.196.07)

| | NVML total | NVML reserved | CUDA totalGlobalMem |
|---|---|---|---|
| stock | 4094 MiB | 328 MiB | 3766 MiB |
| nvdriver | 4094 MiB | 405 MiB | 3689 MiB |

The +77 MiB reserved delta decomposes as +128 MiB kernel-side pool
minus ~51 MiB less GSP-RM top reserve. Peak measured usage of the
kernel-side pool was ~11 MiB (llama.cpp-class workload).

## Legacy pre-GSP path (e.g. Tesla P100, GP100)

`legacy_vram_window(vram_bytes)` (`src/nvidia/src/mmu/vram.rs`)
applies to Maxwell and Pascal boards and reserves, for boards
>= 512 MiB:

- `min(total / 8, 512 MiB)` at the top, **including** a 48 MiB top
  guard inside that window, hosting the downward internal allocator
  (page tables, dummy page, runlists);
- the RM user video heap ends at `video_last` (below the reserved
  region); NVML reports the reserved window size correspondingly.

On the 16 GiB Tesla P100 this is a fixed 512 MiB window (16 GiB / 8
is clamped to 512 MiB). The stock driver's RM reserves 115 MiB for
the same purpose.

### Physical evidence (Tesla P100 PCIe 16 GB, VM qualification)

| | NVML total | NVML reserved |
|---|---|---|
| stock 580.196.07 | 16384 MiB | 115 MiB |
| nvdriver | 16384 MiB | 512 MiB |

Small `vram_limit_mb` / `vram_limit_mb_map` clamps scale the reserved
region proportionally inside the clamped limit; they never enlarge it.

Volta (GV100) uses a separate window, `gv100_vram_window`: a fixed
512 MiB reservation (with a 48 MiB top guard inside it) regardless of
board size, so the Maxwell/Pascal formula above must not be applied
to GV100 boards. Below a 1 GiB effective `vram_limit_mb` clamp the
GV100 window scales proportionally (a 512 MiB effective limit
reserves 160 MiB) instead of the fixed 512 MiB.

## Practical implications

- `cudaMemGetInfo` totals below the board size under `nvidia_rs` are
  reported reservations, not lost hardware; physical capacity is
  unchanged.
- The legacy P100 window is a fixed architectural reserve, the GSP
  carve is heap-proportional; both are driver-internal accounting.
- Operators comparing stock and `nvidia_rs` should compare
  `memory.total` (which matches when no effective VRAM clamp is
  configured) and treat the `memory.reserved` delta as the
  accounting difference documented above.
