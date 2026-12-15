# Semaphore Surface ABI evidence

## [A] 580.178.04 export metadata and closed-binary (`nv-kernel.o_binary`) analysis

[`rmapi-userspace.json`](../analysis/closed-driver-580/rmapi-userspace.json) records the
580.178.04 ELF class and method tables. Its `SemaphoreSurface` class record has external
ID `0x00da`, NVOC ID `0xeabc69`, a required 16-byte allocation block, and parent NVOC ID
`0x4b01b3` (Subdevice). The method rows agree with the entries in
[`control_table.rs`](../src/nvidia/src/rmapi/control_table.rs) and
[`parity_ledger_580.json`](parity_ledger_580.json).

| Control | Method | Export | Bytes |
| --- | --- | --- | ---: |
| `0x00da0001` | RefMemory | `_nv056210rm` | 8 |
| `0x00da0002` | BindChannel | `_nv056208rm` | 40 |
| `0x00da0003` | RegisterWaiter | `_nv056212rm` | 32 |
| `0x00da0004` | SetValue | `_nv056213rm` | 16 |
| `0x00da0005` | UnregisterWaiter | `_nv056216rm` | 24 |
| `0x00da0006` | UnbindChannel | `_nv056215rm` | 40 |
| `0x20801352` | GetSemaphoreSurfaceLayout | `_nv057746rm` | 32 |

### Layout and capability mask (`0x20801352`, `_nv057746rm`)

Disassembly of `_nv057746rm` (`0x4d3a80`) in 580.178.04 `nv-kernel.o_binary`:

- `+0x23..+0x34` (`0x4d3aa3..0x4d3ab4`): checks SLI (`_nv031447rm`), returning `0x56`
  (`NV_ERR_NOT_SUPPORTED`) when SLI is active.
- `+0x36..+0x58` (`0x4d3ab6..0x4d3ad8`, `+0x80` = `0x4d3b00`): initializes `caps = 0` at
  `+0x18`, sets bit 0 (`0x1`, `MONITORED_FENCE_SUPPORTED`) when
  `pMemoryManager->bMonitoredFenceSupported` (`+0xd00`) is non-zero, and sets bit 1
  (`0x2`, `64BIT_SEMAPHORES_SUPPORTED`) when `pMemoryManager->b64BitSemaphoresSupported`
  (`+0xd01`) is non-zero.
- `+0x5a..+0x72` (`0x4d3ada..0x4d3af2`): writes `maxSubmittedSemaphoreValueOffset = 0x18`,
  `monitoredFenceThresholdOffset = 0x10`, and `size = 0x20`.

On pre-Ampere GPUs (including GV100), both capability flags are false in 580.178.04,
producing `caps = 0`, matching [`ctrl_ext.rs`](../src/nvidia/src/rmapi/ctrl_ext.rs) and
[`gpu_tests.rs`](../src/nvidia/src/rmapi/gpu_tests.rs). On Ampere and later, both flags
are set, producing `caps = 3`, matching [`gpu.rs`](../src/nvidia/src/rmapi/gpu.rs).

### Slot count (`_nv056206rm`)

In `_nv056206rm` (`semsurfConstruct_IMPL`), `0x71613..0x7161d` invokes `0x20801352` to
populate the layout stride (`+0x50` = `0x20`), `0x7176e` (`divq 0x50(%r15)`) divides the
semaphore backing size by the layout stride into `slotCount` (`+0x90`), and
`0x71acb..0x71add` (`divq 0x50(%r15)` + `cmova`) takes the minimum when a separate
max-submitted backing is present. A 4 KiB backing yields **128 slots** (`4096 / 32`).

### Double `UNBIND_CHANNEL` (`0x00da0006`, `_nv056215rm`)

Disassembly of `_nv056215rm` (`0x726f0`, `semsurfCtrlCmdUnbindChannel_IMPL`) in 580.178.04
`nv-kernel.o_binary`:

- `+0x3b..+0x42` (`0x7272b..0x72732`): validates `hChannel` via `_nv000114rm`
  (`CliGetKernelChannel`) and returns its error on failure.
- `+0x44..+0x4d` (`0x72734..0x7273d`): `cmpl $0x8, 0x4(%rbx)` checks
  `numNotifyIndices <= 8`, returning `0x3b` (`NV_ERR_INVALID_PARAMETER`) if exceeded.
- `+0x4f..+0x59` (`0x7273f..0x72749`): looks up `hChannel` in `pSemSurf->boundChannelMap`
  (`+0x140`) via `_nv043255rm` (`mapFind`).
- `+0x61..+0x64` (`0x72751..0x72754`) -> `+0x80` (`0x72770`): when `mapFind` returns
  `NULL` (including on a second `UNBIND_CHANNEL` for an already-unbound channel), executes
  `mov $0x31, %eax` and returns **`NV_ERR_INVALID_OBJECT` (`0x31`)**.
- `+0x69` (`0x72759`): otherwise calls `_semsurfUnbindChannel` (`.text+0x71460`), which
  tears down all indices recorded on the binding node.

Our implementation in [`gpu.rs`](../src/nvidia/src/rmapi/gpu.rs) and regression test in
[`semsurf_tests.rs`](../src/nvidia/src/rmapi/semsurf_tests.rs) return and assert
`NV_ERR_INVALID_OBJECT` (`0x31`).

### Bind gating on interrupt support (`0x00da0002`, `_nv056208rm`)

Disassembly of `_nv056208rm` (`0x72200`, `semsurfCtrlCmdBindChannel_IMPL`) and its event
registration callee chain in 580.178.04 `nv-kernel.o_binary`:

- `+0x8f..+0x92` (`0x7228f..0x72292`): `test %r13d, %r13d; je 0x72305`. When
  `numNotifyIndices == 0`, the loop over notifier indices is skipped completely and no
  event object is allocated.
- `+0x230..+0x32a` (`0x72430..0x7252a`): for each new `(gpuIdx, notifyIndex)` not yet in
  `notifierMap`, `_semsurfRegisterCallback` (inlined) resolves the internal client and
  subdevice handles via `_nv043924rm` (`memmgrGetInternalClientHandles`, `+0x2af`) and
  allocates `NV01_EVENT_KERNEL_CALLBACK_EX` (`0x7e`, `+0x300`) via `pRmApi->Alloc`
  (`+0x321`) with `notifyIndex | 0x38000000` (`NV01_EVENT_NONSTALL_INTR |
  NV01_EVENT_WITHOUT_EVENT_DATA | NV01_EVENT_SUBDEVICE_SPECIFIC`, `+0x30e`). Any non-OK
  status aborts the bind (`+0x32a` -> `0x7267c`), rolls back prior notifier bindings, and
  is returned to the caller.
- Inside `NV01_EVENT_KERNEL_CALLBACK_EX` construction, `registerEventNotification`
  (`_nv053988rm` at `0x9ec40`) checks bit 27 (`NV01_EVENT_NONSTALL_INTR`, `+0xbc..+0xee`,
  `0x9ecfc..0x9ed2e`), calls `_nv026869rm` (`eventGetEngineTypeFromSubNotifyIndex`,
  `+0x19b` = `0x9eddb`), and inserts into
  `pGpu->engineNonstallIntrEventNotifications[rmEngineId]` (`+0x26e` = `0x9eeae`).
  Unmapped/unsupported non-stall notifiers return **`NV_ERR_NOT_SUPPORTED` (`0x56`)** at
  `_nv026869rm+0x5db` (`0x9e57b`).

### Dataless delivery (`0x00da0003`, `_nv056212rm` -> `_nv053988rm` -> `_nv052752rm`)

Disassembly of `_nv056212rm` (`0x72a40`, `semsurfCtrlCmdRegisterWaiter_IMPL`) and the
event notification path in 580.178.04 `nv-kernel.o_binary`:

- `_nv056212rm+0x544..+0x56b` (`0x72f84..0x72fab`): calls `_nv053988rm`
  (`registerEventNotification`) with `NotifyIndex = 0x10000000`
  (`NV_SEMAPHORE_SURFACE_WAIT_VALUE (0) | NV01_EVENT_WITHOUT_EVENT_DATA (0x10000000)`)
  and `NotifyType = 0x79` (`NV01_EVENT_WIN32_EVENT` for userspace) or `0x7e`
  (`NV01_EVENT_KERNEL_CALLBACK_EX` for kernel).
- `_nv053988rm+0x85..+0x9f` (`0x9ecc5..0x9ecdf`): extracts bit 28
  (`NV01_EVENT_WITHOUT_EVENT_DATA`), inverts it (`xor $0x1, %edx`), and stores `0`
  (`NV_FALSE`) in `EventNotify->bEventDataRequired` (offset `+0x1c`).
- On wakeup, `_semsurfNotifyCompleted` calls `osEventNotification` -> `postEvent`
  (`_nv052752rm`, `0xd5f210`), which passes `bEventDataRequired` (`0`) as `data_valid` to
  `nv_post_event` (`_nv052752rm+0x74` = `0xd5f284`).

## [A] MIT-licensed 620.85.02 source cross-check

- `ctrl/ctrl00da.h` defines the six control parameter blocks.
  `ctrl/ctrl2080/ctrl2080fb.h:2627–2657` assigns the first reply field to
  `maxSubmittedSemaphoreValueOffset`, the second to `monitoredFenceThresholdOffset`,
  and the third to `size`, followed by `caps`.
- `mem_mgr_ctrl.c:726–757` (`subdeviceCtrlCmdGbGetSemaphoreSurfaceLayout_IMPL`) assigns
  the same offsets (`24`, `16`, `32`). Unlike 580.178.04 `_nv057746rm` (which gates bit 0
  on `pMemoryManager->bMonitoredFenceSupported`), 620.85.02 sets
  `MONITORED_FENCE_SUPPORTED` unconditionally after the SLI check and gates
  `64BIT_SEMAPHORES_SUPPORTED` on `b64BitSemaphoresSupported` (`0x1` vs `0x3`).
- `sem_surf.c:780,811` matches the 580.178.04 `_nv056206rm` slot-count division and
  minimum calculation.
- `sem_surf.c:1244–1270` (`semsurfCtrlCmdUnbindChannel_IMPL`) validates the client
  channel, bounds `numNotifyIndices <= 8`, looks up `pChannelNode` in `boundChannelMap`,
  returns `NV_ERR_INVALID_OBJECT` when absent (`sem_surf.c:1267`), and removes the full
  recorded binding in `_semsurfUnbindChannel`.
- `sem_surf.c:1076–1241` (`semsurfCtrlCmdBindChannel_IMPL`) and `_semsurfRegisterCallback`
  (`sem_surf.c:459–502`) -> `event_api.c:188–195` -> `event_notification.c:646–651,685–746`
  match the 580.178.04 non-stall interrupt gating chain.
- `sem_surf.c:1587–1603` (`_semsurfAddWaiter`), `sem_surf.c:193–222`
  (`_semsurfNotifyCompleted`), `event_notification.c:813–819`, `os.c:1596,1634,1736`, and
  `kernel-open/nvidia/nv.c:2506–2510,4245–4295,4425–4467` (`nv_post_event`,
  `nvidia_poll`, `nv_get_event`) confirm Linux dataless delivery: when
  `data_valid == NV_FALSE`, `nv_post_event` skips `nvidia_event_t` allocation and FIFO
  enqueue, sets `nvlfp->dataless_event_pending = NV_TRUE`, and wakes `nvlfp->waitqueue`;
  `nvidia_poll` reports `POLLPRI | POLLIN` and clears `dataless_event_pending`, while
  `nv_get_event` only drains `event_data_head`.
- `sem_surf.c:1689–1710,1840–1887` resolves the userspace handle through
  `osGetAndRefEventFromUserHandle` for register and unregister. The kernel path uses
  the supplied kernel notification directly.
- `sem_surf.c:106–171,1280–1300,1740–1752` writes the requested native 64-bit value
  directly. The split path raises max-submitted by atomic max, then writes the requested
  low 32 bits. The waiter auto-update constraint in `_semsurfAddWaiter` is separate
  (`sem_surf.c:1385`).

## Host behavior and evidence limits

Host `SET_VALUE` writes the requested value for both widths, including repeated and
lower values. The split path atomically raises `maxSubmitted` as needed before
writing the low word. A failed low-word write triggers rollback of a provisional
`maxSubmitted` raise, with deferred recovery or poisoning if rollback fails.
Waiter auto-update evaluates each shared backing + index against a per-pass counter snapshot
and applies satisfied waiters in ascending `wait_val` order (tie-breaking by registration
order) using the same unconditional `_semsurfSetValue` store as stock `_semsurfEventCallback`
+ `_semsurfNotifyCompleted`.

After a successful userspace `SET_VALUE`, the driver scans the waiter slab under
the RMAPI lock for waiters on the addressed slot and its backing aliases. Waiter
admission is bounded to 128 per client and 512 globally.

Userspace waiter wakeups use the receiving file's coalesced dataless event bit
(`nv_rs_rmapi_file.events` bit 0 + `wait` queue), matching stock Linux
`NV01_EVENT_WITHOUT_EVENT_DATA` -> `nv_post_event(..., data_valid = NV_FALSE)` ->
`dataless_event_pending` without allocating per-wait FIFO records. When a bounced-backing
waiter encounters a classified permanent read or auto-update error (a failure mode that
does not arise in stock's direct kernel-VA mapping), the driver removes the waiter and
delivers the same coalesced dataless wakeup so userspace wakes cleanly rather than hanging
indefinitely.

The live GA10x backend checks the channel GPU's non-stall vectors and arms the
IRQ before accepting a non-empty notifier binding, returning `NV_ERR_NOT_SUPPORTED`
(`0x56`) when no usable route exists. Devices without a usable route can still allocate a
surface, use its counters, and bind a channel with `numNotifyIndices == 0`, matching
stock `_nv056208rm`.

This report records static binary and source evidence. Live host/guest tests used host
fixtures and emulated guests; stock hardware transcripts were outside the scope of this
run.
