# Semaphore Surface ABI evidence

## [A] 580.178.04 export metadata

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

The export records give handler identity and parameter size. The implementation of
`_nv057746rm` transcribed in [`ctrl_ext.rs`](../src/nvidia/src/rmapi/ctrl_ext.rs) writes
three 64-bit values `0x18`, `0x10`, and `0x20`, followed by a zero 32-bit capability mask
on GV100. The existing GV100 regression in
[`gpu_tests.rs`](../src/nvidia/src/rmapi/gpu_tests.rs) asserts that zero mask.
The local architecture policy retains `0` on pre-Ampere and `3` on Ampere and later.

## [A] MIT-licensed 620.85.02 source

- `ctrl/ctrl00da.h` defines the six control parameter blocks.
  `ctrl/ctrl2080/ctrl2080fb.h:2627–2657` assigns the first reply field to
  `maxSubmittedSemaphoreValueOffset`, the second to `monitoredFenceThresholdOffset`,
  and the third to `size`, followed by `caps`.
- `mem_mgr_ctrl.c:726–757` assigns those fields `24`, `16`, and `32`. It sets
  `MONITORED_FENCE_SUPPORTED` unconditionally after the SLI check and sets
  `64BIT_SEMAPHORES_SUPPORTED` when the memory manager advertises 64-bit support.
  This yields `0x1` without 64-bit support and `0x3` with it. The 620 capability rule
  differs from the checked-in GV100 result described above.
- `sem_surf.c:780,811` divides each backing's size by the layout stride and takes the
  minimum when a separate max-submitted backing is present. A 4 KiB backing has
  **128 slots** (`4096 / 32`). Closed-binary confirmation of the 580.178.04
  slot-count calculation is unavailable on this 620-only host.
- `sem_surf.c:1689–1710,1840–1887` resolves the userspace handle through
  `osGetAndRefEventFromUserHandle` for register and unregister. The kernel path uses
  the supplied kernel notification directly. The Linux port keys userspace lookup by
  client and OS event fd and retains the resolved event identity for delivery and
  removal.
- `sem_surf.c:1244–1270` validates the client channel, bounds the count at eight, and
  removes the surface's existing channel binding. The binding owns the indices used
  for teardown.
- `sem_surf.c:106–171,1280–1300,1740–1752` writes the requested native 64-bit value
  directly. The split path raises max-submitted by atomic max, then writes the requested
  low 32 bits. The waiter auto-update constraint in `_semsurfAddWaiter` is separate
  (`sem_surf.c:1385`).

## Host behavior and evidence limits

Host `SET_VALUE` writes the requested value for both widths, including repeated and
lower values. The split path atomically raises `maxSubmitted` as needed before
writing the low word. A failed low-word write triggers rollback of a provisional
`maxSubmitted` raise, with deferred recovery or poisoning if rollback fails.
Waiter auto-update retains its separate monotonic advancement.

After a successful userspace `SET_VALUE`, the driver scans the waiter slab under
the RMAPI lock for waiters on the addressed slot and its backing aliases. Waiter
admission is bounded to 128 per client and 512 globally.

Stock 580.178.04 Linux `nv_post_event` appends each allocated record to the
receiving file's FIFO. It uses an allocation-backed queue with no fixed record
cap. On allocation failure the post function drops the record and returns
void, so `osNotifyEvent` reports `NV_OK` for the OS-event path.

Terminal records in this driver use the receiving file's FIFO as well. The
driver reserves each record during waiter registration so it can deliver
accepted terminal results under allocation pressure. A failed reservation
returns `NV_ERR_NO_MEMORY` (0x51), the status stock `REGISTER_WAITER` uses
when it cannot allocate a listener.

In 580.178.04, the constructor (`_nv056206rm`) maps the backing and initializes
the shared callback. `BIND_CHANNEL` (`_nv056208rm`) allocates a subdevice
`NV01_EVENT_KERNEL_CALLBACK_EX` for each new notifier and propagates the event
status. A zero-index bind skips event allocation. The stock non-stall notifier
lookup returns `NV_ERR_NOT_SUPPORTED` (0x56) for unmapped indices.
`REGISTER_WAITER` (`_nv056212rm`) resolves the optional notification handle
and registers the waiter independently of binding the source interrupt.

The live GA10x backend checks the channel GPU's non-stall vectors and arms the
IRQ before accepting a notifier binding. Devices without a usable route can
allocate a surface, use its counters, and bind a channel without notifier indices.

This report records static evidence. The work used host fixtures and emulated
guests. Stock hardware transcripts were outside the scope of this run.
