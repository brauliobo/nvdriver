//! Pure MMU v2 (Pascal–Ampere 49-bit dual-PDE) GPU page-table mapping, demotion,
//! and unmapping helpers for GSP-RM SplitVAS and BAR1 setup.
//!
//! Uses only scalar `u64`/`u32`/`u8` operations (zero SIMD, zero `memcpy`/`memset`/`memmove`).

use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;
pub const APERTURE_VIDMEM: u64 = 0;
pub const APERTURE_SYSMEM_COHERENT: u64 = 2;
pub const KIND_PITCH: u8 = 0x00;
pub const KIND_GENERIC_MEMORY: u8 = 0x06;
pub const KIND_SMSKED_MESSAGE: u8 = 0x0f;

/// Backing access abstraction for 5-level MMU v2 page-table operations (PRAMIN in
/// kernel mode, or an in-memory mock table in unit tests).
pub trait V2TableHost {
    fn read32(&mut self, phys: u64) -> u32;
    fn write32(&mut self, phys: u64, val: u32);
    fn zero(&mut self, phys: u64, bytes: u64);
    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64>;
    fn sysmem_dma(&mut self, page_index: u64) -> Option<u64>;
    fn flush_and_invalidate(&mut self, pde3: u64);
}

#[inline(never)]
fn read64(host: &mut impl V2TableHost, phys: u64) -> u64 {
    u64::from(host.read32(phys)) | (u64::from(host.read32(phys + 4)) << 32)
}

#[inline(never)]
fn write64(host: &mut impl V2TableHost, phys: u64, val: u64) {
    host.write32(phys, val as u32);
    host.write32(phys + 4, (val >> 32) as u32);
}

/// Encodes an MMU v2 64-bit PTE (`gp100/dev_mmu.h` `NV_MMU_VER2_PTE_*`):
/// - bit 0: `VALID`
/// - bits 2:1: `APERTURE` (`0` = VIDMEM, `2` = SYSMEM_COHERENT)
/// - bit 3: `VOL`
/// - bit 6: `READ_ONLY`
/// - bits 53:8 / 35:8: `phys >> 12`
/// - bits 63:56: `KIND`
#[inline(never)]
pub const fn encode_v2_pte(
    phys: u64,
    aperture: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> u64 {
    let mut pte = ((pte_kind as u64) << 56) | ((phys >> 12) << 8) | ((aperture & 3) << 1) | 0x01;
    if volatile {
        pte |= 1 << 3;
    }
    if read_only {
        pte |= 1 << 6;
    }
    pte
}

#[inline(never)]
fn entry_phys(entry: u64) -> u64 {
    let aperture = (entry >> 1) & 3;
    let mask = if aperture == 0 {
        0x0fff_ffffu64
    } else {
        0x3fff_ffff_ffffu64
    };
    ((entry >> 8) & mask) << 12
}

#[inline(never)]
fn pte_meta(entry: u64) -> u64 {
    entry & ((0xffu64 << 56) | 0xffu64)
}

#[inline(never)]
fn walk_or_alloc_pde0(host: &mut impl V2TableHost, pde3: u64, va: u64) -> Option<u64> {
    let i3 = (va >> 47) & 0x3;
    let pde2 = read_or_alloc_pde(host, pde3 + i3 * 8, PAGE_4K)?;
    let i2 = (va >> 38) & 0x1ff;
    let pde1 = read_or_alloc_pde(host, pde2 + i2 * 8, PAGE_4K)?;
    let i1 = (va >> 29) & 0x1ff;
    read_or_alloc_pde(host, pde1 + i1 * 8, 0x2000)
}

#[inline(never)]
fn read_or_alloc_pde(host: &mut impl V2TableHost, entry_addr: u64, bytes: u64) -> Option<u64> {
    let existing = read64(host, entry_addr);
    if (existing & 0x6) == 2 {
        Some(entry_phys(existing))
    } else {
        let page = host.alloc_vram(bytes, PAGE_4K)?;
        host.zero(page, bytes);
        write64(host, entry_addr, ((page >> 12) << 8) | 2);
        Some(page)
    }
}

#[inline(never)]
fn walk_pde0_existing(host: &mut impl V2TableHost, pde3: u64, va: u64) -> Option<u64> {
    let i3 = (va >> 47) & 0x3;
    let e3 = read64(host, pde3 + i3 * 8);
    if (e3 & 0x6) != 2 {
        return None;
    }
    let pde2 = entry_phys(e3);
    let i2 = (va >> 38) & 0x1ff;
    let e2 = read64(host, pde2 + i2 * 8);
    if (e2 & 0x6) != 2 {
        return None;
    }
    let pde1 = entry_phys(e2);
    let i1 = (va >> 29) & 0x1ff;
    let e1 = read64(host, pde1 + i1 * 8);
    if (e1 & 0x6) != 2 {
        return None;
    }
    Some(entry_phys(e1))
}

#[inline(never)]
fn demote_2m_to_4k(host: &mut impl V2TableHost, slot_addr: u64, big_entry: u64) -> Option<u64> {
    let base_phys = entry_phys(big_entry);
    let meta = pte_meta(big_entry);
    let pte4k = host.alloc_vram(PAGE_4K, PAGE_4K)?;
    for k in 0..512u64 {
        let phys = base_phys + k * PAGE_4K;
        write64(host, pte4k + k * 8, meta | ((phys >> 12) << 8));
    }
    write64(host, slot_addr + 8, ((pte4k >> 12) << 8) | 2);
    write64(host, slot_addr, 0);
    Some(pte4k)
}

#[inline(never)]
fn demote_2m_to_64k(host: &mut impl V2TableHost, slot_addr: u64, big_entry: u64) -> Option<u64> {
    let base_phys = entry_phys(big_entry);
    let meta = pte_meta(big_entry);
    let pt_big = host.alloc_vram(PAGE_4K, PAGE_4K)?;
    host.zero(pt_big, PAGE_4K);
    for k in 0..32u64 {
        let phys = base_phys + k * PAGE_64K;
        write64(host, pt_big + k * 8, meta | ((phys >> 12) << 8));
    }
    write64(host, slot_addr, ((pt_big >> 12) << 8) | 2);
    Some(pt_big)
}

#[inline(never)]
fn ensure_slot_pte4k(host: &mut impl V2TableHost, slot_addr: u64) -> Option<u64> {
    let big = read64(host, slot_addr);
    if (big & 0x1) != 0 {
        return demote_2m_to_4k(host, slot_addr, big);
    }
    let small = read64(host, slot_addr + 8);
    if (small & 0x6) == 2 {
        Some(entry_phys(small))
    } else {
        let page = host.alloc_vram(PAGE_4K, PAGE_4K)?;
        host.zero(page, PAGE_4K);
        write64(host, slot_addr + 8, ((page >> 12) << 8) | 2);
        Some(page)
    }
}

#[inline(never)]
fn demote_64k_entry_to_4k(
    host: &mut impl V2TableHost,
    slot_addr: u64,
    pt_big: u64,
    big_idx: u64,
) -> Option<u64> {
    let pte64 = read64(host, pt_big + big_idx * 8);
    let pte4k = ensure_slot_pte4k(host, slot_addr)?;
    if (pte64 & 0x1) != 0 {
        let base_phys = entry_phys(pte64);
        let meta = pte_meta(pte64);
        let start = big_idx * 16;
        for k in 0..16u64 {
            let phys = base_phys + k * PAGE_4K;
            write64(host, pte4k + (start + k) * 8, meta | ((phys >> 12) << 8));
        }
        write64(host, pt_big + big_idx * 8, 0);
    }
    Some(pte4k)
}

/// Maps `[va_base, va_base + ceil_4k(size))` to contiguous VRAM starting at `vram_phys`
/// using the largest aligned MMU v2 page size (`2 MiB`, `64 KiB`, `4 KiB`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn map_vram_range(
    host: &mut impl V2TableHost,
    pde3: u64,
    va_base: u64,
    vram_phys: u64,
    size: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> NvStatus {
    if pde3 == 0 {
        return status::INVALID_STATE;
    }
    let page_count = size.div_ceil(PAGE_4K);
    if page_count == 0 {
        return NvStatus::OK;
    }
    let total_bytes = page_count * PAGE_4K;
    let mut off = 0u64;
    while off < total_bytes {
        let cur_va = va_base + off;
        let cur_phys = vram_phys + off;
        let rem = total_bytes - off;
        let Some(pde0) = walk_or_alloc_pde0(host, pde3, cur_va) else {
            return status::NO_MEMORY;
        };
        let i0 = (cur_va >> 21) & 0xff;
        let slot_addr = pde0 + i0 * 16;
        let big_entry = read64(host, slot_addr);
        let small_entry = read64(host, slot_addr + 8);

        if rem >= PAGE_2M
            && (cur_va & (PAGE_2M - 1)) == 0
            && (cur_phys & (PAGE_2M - 1)) == 0
            && (big_entry & 0x6) == 0
            && (small_entry & 0x6) == 0
        {
            let pte_2m = encode_v2_pte(cur_phys, APERTURE_VIDMEM, pte_kind, read_only, volatile);
            write64(host, slot_addr, pte_2m);
            off += PAGE_2M;
            continue;
        }

        if rem >= PAGE_64K && (cur_va & (PAGE_64K - 1)) == 0 && (cur_phys & (PAGE_64K - 1)) == 0 {
            let pt_big = if (big_entry & 0x1) != 0 {
                let Some(pb) = demote_2m_to_64k(host, slot_addr, big_entry) else {
                    return status::NO_MEMORY;
                };
                pb
            } else if (big_entry & 0x6) == 2 {
                entry_phys(big_entry)
            } else {
                let Some(pb) = host.alloc_vram(PAGE_4K, PAGE_4K) else {
                    return status::NO_MEMORY;
                };
                host.zero(pb, PAGE_4K);
                write64(host, slot_addr, ((pb >> 12) << 8) | 2);
                pb
            };
            let big_idx = (cur_va >> 16) & 0x1f;
            let count = (32 - big_idx).min(rem / PAGE_64K);
            if (small_entry & 0x6) == 2 {
                let pte4k = entry_phys(small_entry);
                let s_start = big_idx * 16;
                let s_end = (big_idx + count) * 16;
                for s in s_start..s_end {
                    write64(host, pte4k + s * 8, 0);
                }
            }
            for i in 0..count {
                let phys = cur_phys + i * PAGE_64K;
                let pte_64k = encode_v2_pte(phys, APERTURE_VIDMEM, pte_kind, read_only, volatile);
                write64(host, pt_big + (big_idx + i) * 8, pte_64k);
            }
            off += count * PAGE_64K;
            continue;
        }

        let has_pt_big = (big_entry & 0x6) == 2;
        if has_pt_big {
            let pt_big = entry_phys(big_entry);
            let big_idx = (cur_va >> 16) & 0x1f;
            if demote_64k_entry_to_4k(host, slot_addr, pt_big, big_idx).is_none() {
                return status::NO_MEMORY;
            }
        }
        let Some(pte4k) = ensure_slot_pte4k(host, slot_addr) else {
            return status::NO_MEMORY;
        };
        let pte_start = (cur_va >> 12) & 0x1ff;
        let rem_pages = rem / PAGE_4K;
        let mut chunk = (512 - pte_start).min(rem_pages);
        if has_pt_big
            || (((cur_va ^ cur_phys) & (PAGE_64K - 1)) == 0 && (pte_start & 15) != 0)
            || (((cur_va ^ cur_phys) & (PAGE_2M - 1)) == 0 && rem >= PAGE_2M)
        {
            chunk = chunk.min(16 - (pte_start & 15));
        }
        for i in 0..chunk {
            let phys = cur_phys + i * PAGE_4K;
            let pte = encode_v2_pte(phys, APERTURE_VIDMEM, pte_kind, read_only, volatile);
            write64(host, pte4k + (pte_start + i) * 8, pte);
        }
        off += chunk * PAGE_4K;
    }
    host.flush_and_invalidate(pde3);
    NvStatus::OK
}

/// Maps `page_count` 4 KiB coherent system-memory pages starting at `start_page` onto
/// `[va_base, va_base + page_count * 4096)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn map_sysmem_range(
    host: &mut impl V2TableHost,
    pde3: u64,
    va_base: u64,
    start_page: u64,
    page_count: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> NvStatus {
    if pde3 == 0 {
        return status::INVALID_STATE;
    }
    if page_count == 0 {
        return NvStatus::OK;
    }
    let mut idx = 0u64;
    while idx < page_count {
        let va = va_base + idx * PAGE_4K;
        let Some(pde0) = walk_or_alloc_pde0(host, pde3, va) else {
            return status::NO_MEMORY;
        };
        let i0 = (va >> 21) & 0xff;
        let slot_addr = pde0 + i0 * 16;
        let big_entry = read64(host, slot_addr);
        let has_pt_big = (big_entry & 0x6) == 2;
        if has_pt_big {
            let pt_big = entry_phys(big_entry);
            let big_idx = (va >> 16) & 0x1f;
            if demote_64k_entry_to_4k(host, slot_addr, pt_big, big_idx).is_none() {
                return status::NO_MEMORY;
            }
        }
        let Some(pte4k) = ensure_slot_pte4k(host, slot_addr) else {
            return status::NO_MEMORY;
        };
        let pte_start = (va >> 12) & 0x1ff;
        let mut chunk = (512 - pte_start).min(page_count - idx);
        if has_pt_big {
            chunk = chunk.min(16 - (pte_start & 15));
        }
        for i in 0..chunk {
            let Some(phys) = host.sysmem_dma(start_page + idx + i) else {
                return status::INVALID_ADDRESS;
            };
            let pte = encode_v2_pte(
                phys,
                APERTURE_SYSMEM_COHERENT,
                pte_kind,
                read_only,
                volatile,
            );
            write64(host, pte4k + (pte_start + i) * 8, pte);
        }
        idx += chunk;
    }
    host.flush_and_invalidate(pde3);
    NvStatus::OK
}

/// Unmaps `[va_base, va_base + ceil_4k(size))` across 2 MiB, 64 KiB, and 4 KiB PTEs,
/// splitting 2 MiB or 64 KiB entries when only part of a large/big page is unmapped.
#[inline(never)]
pub fn unmap_range(host: &mut impl V2TableHost, pde3: u64, va_base: u64, size: u64) -> NvStatus {
    if pde3 == 0 {
        return status::INVALID_STATE;
    }
    let page_count = size.div_ceil(PAGE_4K);
    if page_count == 0 {
        return NvStatus::OK;
    }
    let total_bytes = page_count * PAGE_4K;
    let mut off = 0u64;
    while off < total_bytes {
        let cur_va = va_base + off;
        let rem = total_bytes - off;
        let i0 = (cur_va >> 21) & 0xff;
        let Some(pde0) = walk_pde0_existing(host, pde3, cur_va) else {
            let skip = (PAGE_2M - (cur_va & (PAGE_2M - 1))).min(rem);
            off += skip;
            continue;
        };
        let slot_addr = pde0 + i0 * 16;
        let big_entry = read64(host, slot_addr);
        if (big_entry & 0x1) != 0 {
            if (cur_va & (PAGE_2M - 1)) == 0 && rem >= PAGE_2M {
                write64(host, slot_addr, 0);
                off += PAGE_2M;
                continue;
            }
            if demote_2m_to_4k(host, slot_addr, big_entry).is_none() {
                return status::NO_MEMORY;
            }
        }
        let big_entry = read64(host, slot_addr);
        let has_pt_big = (big_entry & 0x6) == 2;
        if has_pt_big {
            let pt_big = entry_phys(big_entry);
            let big_idx = (cur_va >> 16) & 0x1f;
            if (cur_va & (PAGE_64K - 1)) == 0 && rem >= PAGE_64K {
                let count = (32 - big_idx).min(rem / PAGE_64K);
                for i in 0..count {
                    write64(host, pt_big + (big_idx + i) * 8, 0);
                }
                let small_entry = read64(host, slot_addr + 8);
                if (small_entry & 0x6) == 2 {
                    let pte4k = entry_phys(small_entry);
                    for s in (big_idx * 16)..((big_idx + count) * 16) {
                        write64(host, pte4k + s * 8, 0);
                    }
                }
                off += count * PAGE_64K;
                continue;
            }
            if (read64(host, pt_big + big_idx * 8) & 0x1) != 0
                && demote_64k_entry_to_4k(host, slot_addr, pt_big, big_idx).is_none()
            {
                return status::NO_MEMORY;
            }
        }
        let pte_start = (cur_va >> 12) & 0x1ff;
        let mut chunk = (512 - pte_start).min(rem / PAGE_4K);
        if has_pt_big {
            chunk = chunk.min(16 - (pte_start & 15));
        }
        let small_entry = read64(host, slot_addr + 8);
        if (small_entry & 0x6) == 2 {
            let pte4k = entry_phys(small_entry);
            for i in 0..chunk {
                write64(host, pte4k + (pte_start + i) * 8, 0);
            }
        }
        off += chunk * PAGE_4K;
    }
    host.flush_and_invalidate(pde3);
    NvStatus::OK
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{collections::BTreeMap, vec::Vec};

    struct MockV2Host {
        vram: BTreeMap<u64, u32>,
        next_page: u64,
        sysmem_base: u64,
        flushes: Vec<u64>,
    }

    impl MockV2Host {
        fn new() -> Self {
            Self {
                vram: BTreeMap::new(),
                next_page: 0x1_0000_0000,
                sysmem_base: 0x8_0000_0000,
                flushes: Vec::new(),
            }
        }

        fn alloc_pdb(&mut self) -> u64 {
            let pdb = self.alloc_vram(PAGE_4K, PAGE_4K).unwrap();
            self.zero(pdb, PAGE_4K);
            pdb
        }

        fn read64_phys(&mut self, phys: u64) -> u64 {
            read64(self, phys)
        }

        /// Simulates hardware MMU v2 VA translation, returning `(pte, page_size)`.
        fn translate(&mut self, pde3: u64, va: u64) -> Option<(u64, u64)> {
            let e3 = self.read64_phys(pde3 + ((va >> 47) & 0x3) * 8);
            if (e3 & 0x6) != 2 {
                return None;
            }
            let e2 = self.read64_phys(entry_phys(e3) + ((va >> 38) & 0x1ff) * 8);
            if (e2 & 0x6) != 2 {
                return None;
            }
            let e1 = self.read64_phys(entry_phys(e2) + ((va >> 29) & 0x1ff) * 8);
            if (e1 & 0x6) != 2 {
                return None;
            }
            let pde0 = entry_phys(e1);
            let slot_addr = pde0 + ((va >> 21) & 0xff) * 16;
            let big = self.read64_phys(slot_addr);
            if (big & 0x1) != 0 {
                return Some((big, PAGE_2M));
            }
            if (big & 0x6) == 2 {
                let pte64 = self.read64_phys(entry_phys(big) + ((va >> 16) & 0x1f) * 8);
                if (pte64 & 0x1) != 0 {
                    return Some((pte64, PAGE_64K));
                }
            }
            let small = self.read64_phys(slot_addr + 8);
            if (small & 0x6) == 2 {
                let pte4 = self.read64_phys(entry_phys(small) + ((va >> 12) & 0x1ff) * 8);
                if (pte4 & 0x1) != 0 {
                    return Some((pte4, PAGE_4K));
                }
            }
            None
        }
    }

    impl V2TableHost for MockV2Host {
        fn read32(&mut self, phys: u64) -> u32 {
            *self.vram.get(&phys).unwrap_or(&0)
        }
        fn write32(&mut self, phys: u64, val: u32) {
            self.vram.insert(phys, val);
        }
        fn zero(&mut self, phys: u64, bytes: u64) {
            let mut off = 0;
            while off < bytes {
                self.vram.insert(phys + off, 0);
                off += 4;
            }
        }
        fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
            let align = align.max(PAGE_4K);
            let cur = self.next_page.checked_sub(bytes)? & !(align - 1);
            self.next_page = cur;
            Some(cur)
        }
        fn sysmem_dma(&mut self, page_index: u64) -> Option<u64> {
            Some(self.sysmem_base + page_index * PAGE_4K)
        }
        fn flush_and_invalidate(&mut self, pde3: u64) {
            self.flushes.push(pde3);
        }
    }

    #[test]
    fn encode_v2_pte_matches_dev_mmu_bits() {
        let pte = encode_v2_pte(
            0x1234_5000,
            APERTURE_VIDMEM,
            KIND_GENERIC_MEMORY,
            true,
            false,
        );
        assert_eq!(pte & 0x1, 1); // VALID
        assert_eq!((pte >> 1) & 3, 0); // VIDMEM
        assert_eq!((pte >> 3) & 1, 0); // VOL=0
        assert_eq!((pte >> 6) & 1, 1); // READ_ONLY
        assert_eq!(((pte >> 8) & 0x0fff_ffff) << 12, 0x1234_5000);
        assert_eq!((pte >> 56) & 0xff, u64::from(KIND_GENERIC_MEMORY));

        let sys_pte = encode_v2_pte(
            0x2a_bcde_0000,
            APERTURE_SYSMEM_COHERENT,
            KIND_GENERIC_MEMORY,
            false,
            true,
        );
        assert_eq!(sys_pte & 0x1, 1);
        assert_eq!((sys_pte >> 1) & 3, 2); // SYSTEM_COHERENT
        assert_eq!((sys_pte >> 3) & 1, 1); // VOL=1
        assert_eq!((sys_pte >> 6) & 1, 0); // writable
        assert_eq!(((sys_pte >> 8) & 0x3fff_ffff_ffff) << 12, 0x2a_bcde_0000);
        assert_eq!((sys_pte >> 56) & 0xff, u64::from(KIND_GENERIC_MEMORY));
    }

    #[test]
    fn vram_map_uses_2m_64k_4k_and_demotes_across_boundaries() {
        let mut host = MockV2Host::new();
        let pde3 = host.alloc_pdb();

        // Mixed 4K lead + 2*64K pre-align + 2*2M huge + 64K tail + 4K tail, all contiguous.
        let va = 0x2_0000_0000 - PAGE_4K - 2 * PAGE_64K;
        let pa = 0x0400_0000 - PAGE_4K - 2 * PAGE_64K;
        let len = PAGE_4K + PAGE_64K * 2 + PAGE_2M * 2 + PAGE_64K + PAGE_4K;
        assert_eq!(
            map_vram_range(
                &mut host,
                pde3,
                va,
                pa,
                len,
                KIND_GENERIC_MEMORY,
                false,
                false
            ),
            NvStatus::OK
        );

        let (p_lead, sz_lead) = host.translate(pde3, va).unwrap();
        assert_eq!(sz_lead, PAGE_4K);
        assert_eq!(entry_phys(p_lead), pa);
        assert_eq!((p_lead >> 56) as u8, KIND_GENERIC_MEMORY);

        let (p_64, sz_64) = host.translate(pde3, 0x1_fffe_0000).unwrap();
        assert_eq!(sz_64, PAGE_64K);
        assert_eq!(entry_phys(p_64), 0x03fe_0000);

        let (p_2m, sz_2m) = host.translate(pde3, 0x2_0020_0000).unwrap();
        assert_eq!(sz_2m, PAGE_2M);
        assert_eq!(entry_phys(p_2m), 0x0420_0000);

        let (p_tail64, sz_tail64) = host.translate(pde3, 0x2_0040_0000).unwrap();
        assert_eq!(sz_tail64, PAGE_64K);
        assert_eq!(entry_phys(p_tail64), 0x0440_0000);

        let (p_tail4k, sz_tail4k) = host.translate(pde3, 0x2_0041_0000).unwrap();
        assert_eq!(sz_tail4k, PAGE_4K);
        assert_eq!(entry_phys(p_tail4k), 0x0441_0000);

        // Overwrite a 64 KiB page inside the 2M mapping -> demotes 2M to 64K cleanly.
        assert_eq!(
            map_vram_range(
                &mut host,
                pde3,
                0x2_0024_0000,
                0x1800_0000,
                PAGE_64K,
                KIND_GENERIC_MEMORY,
                true,
                true,
            ),
            NvStatus::OK
        );
        let (p_adj, sz_adj) = host.translate(pde3, 0x2_0020_0000).unwrap();
        assert_eq!(sz_adj, PAGE_64K);
        assert_eq!(entry_phys(p_adj), 0x0420_0000);
        let (p_ovr, sz_ovr) = host.translate(pde3, 0x2_0024_0000).unwrap();
        assert_eq!(sz_ovr, PAGE_64K);
        assert_eq!(entry_phys(p_ovr), 0x1800_0000);
        assert_eq!((p_ovr >> 6) & 1, 1); // RO
        assert_eq!((p_ovr >> 3) & 1, 1); // VOL

        // Map a 3-page 4K range starting at 0x2_0020_e000, crossing 0x2_0021_0000 boundary
        // between two 64K big PTEs! Both 64K entries must demote cleanly to 4K without leaving
        // stale 64K entries in pt_big.
        assert_eq!(
            map_vram_range(
                &mut host,
                pde3,
                0x2_0020_e000,
                0x1900_0000,
                3 * PAGE_4K,
                KIND_SMSKED_MESSAGE,
                false,
                false,
            ),
            NvStatus::OK
        );
        for i in 0..3u64 {
            let (p, sz) = host.translate(pde3, 0x2_0020_e000 + i * PAGE_4K).unwrap();
            assert_eq!(sz, PAGE_4K);
            assert_eq!(entry_phys(p), 0x1900_0000 + i * PAGE_4K);
            assert_eq!((p >> 56) as u8, KIND_SMSKED_MESSAGE);
        }
        // Adjacent 4K page inside the second demoted 64K group keeps original backing!
        let (p_keep, sz_keep) = host.translate(pde3, 0x2_0021_1000).unwrap();
        assert_eq!(sz_keep, PAGE_4K);
        assert_eq!(entry_phys(p_keep), 0x0421_1000);
        assert_eq!((p_keep >> 56) as u8, KIND_GENERIC_MEMORY);

        // Partial 4K unmap crossing a 64K boundary between 0x2_0022_f000 and 0x2_0023_0000.
        assert_eq!(
            unmap_range(&mut host, pde3, 0x2_0022_f000, 2 * PAGE_4K),
            NvStatus::OK
        );
        assert!(host.translate(pde3, 0x2_0022_f000).is_none());
        assert!(host.translate(pde3, 0x2_0023_0000).is_none());
        let (p_after, sz_after) = host.translate(pde3, 0x2_0023_1000).unwrap();
        assert_eq!(sz_after, PAGE_4K);
        assert_eq!(entry_phys(p_after), 0x0423_1000);
        assert_eq!((p_after >> 56) as u8, KIND_GENERIC_MEMORY);
    }

    #[test]
    fn sysmem_map_demotes_existing_64k_across_boundary_and_unmap_clears() {
        let mut host = MockV2Host::new();
        let pde3 = host.alloc_pdb();

        assert_eq!(
            map_vram_range(
                &mut host,
                pde3,
                0x2_0000_0000,
                0x0500_0000,
                PAGE_2M,
                KIND_GENERIC_MEMORY,
                false,
                false,
            ),
            NvStatus::OK
        );
        // Unmap 4 KiB at 0x2_0000_f000 + 2*4K crossing 0x2_0001_0000 -> demotes 2M -> 4K.
        assert_eq!(
            map_sysmem_range(
                &mut host,
                pde3,
                0x2_0000_f000,
                10,
                3,
                KIND_GENERIC_MEMORY,
                true,
                true,
            ),
            NvStatus::OK
        );
        for i in 0..3u64 {
            let (p, sz) = host.translate(pde3, 0x2_0000_f000 + i * PAGE_4K).unwrap();
            assert_eq!(sz, PAGE_4K);
            assert_eq!((p >> 1) & 3, APERTURE_SYSMEM_COHERENT);
            assert_eq!((p >> 3) & 1, 1);
            assert_eq!((p >> 6) & 1, 1);
            assert_eq!(entry_phys(p), host.sysmem_base + (10 + i) * PAGE_4K);
        }
        assert_eq!(
            unmap_range(&mut host, pde3, 0x2_0000_0000, PAGE_2M),
            NvStatus::OK
        );
        assert!(host.translate(pde3, 0x2_0000_f000).is_none());
        assert!(host.translate(pde3, 0x2_0010_0000).is_none());
    }
}
