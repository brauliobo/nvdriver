#!/usr/bin/env python3
"""Extract signed GSP-RM boot ucode payloads from MIT-licensed NVIDIA open-gpu-kernel-modules
source (`--620-src`) or an unstripped open-gpu-kernel-modules `nv-kernel.o_binary` (`--rm-object`).

Packs the decompressed per-chip GSP RISC-V bootloader (`GspRmBoot`), SEC2 HS booter
load/unload (`BooterLoadUcode` / `BooterUnloadUcode`), and SEC2 generic bootloader
(`Sec2GenericBl`) into a compact binary container (`NVRSGB01`) loaded by `nvidia_rs.ko`
via `request_firmware`.

Only signed GPU ucode data payloads are copied; no x86_64 CPU code is extracted.
Licensing note: the source `g_bindata_*.c` tables in NVIDIA open-gpu-kernel-modules carry
NVIDIA's MIT copyright (`Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES`). If any
generated `*_boot.fw` pack is redistributed, preserve the MIT copyright and permission notice
(see `licenses/gsp-rm-boot-620-mit.txt`). Do not use `--rm-object` on proprietary closed-source
binaries if redistributing output.

Container layout (little endian, all section payloads 8-byte aligned):
  0x00  magic[8]      = b"NVRSGB01"
  0x08  version: u32  = 1
  0x0c  chip_id: u32  = 1=TU102, 2=TU116, 3=GA100, 4=GA102, 5=AD102
  0x10  count: u32    = number of section entries
  0x14  flags: u32    = 0
  0x18  sha256[32]    = SHA-256 over concatenated decompressed sections (or rm-object)
  0x38  entries[count], 16 bytes each:
          kind: u32   (1=BOOT_DESC_PROD, 2=BOOT_IMG_PROD,
                       3=BOOT_DESC_DBG,  4=BOOT_IMG_DBG,
                       10=LOAD_HDR_PROD, 11=LOAD_IMG_PROD, 12=LOAD_SIG_PROD,
                       13=LOAD_HDR_DBG,  14=LOAD_IMG_DBG,  15=LOAD_SIG_DBG,
                       16=LOAD_PATCH_LOC, 17=LOAD_PATCH_META, 18=LOAD_PATCH_SIG, 19=LOAD_NUM_SIGS,
                       20=UNLOAD_HDR_PROD, 21=UNLOAD_IMG_PROD, 22=UNLOAD_SIG_PROD,
                       23=UNLOAD_HDR_DBG,  24=UNLOAD_IMG_DBG,  25=UNLOAD_SIG_DBG,
                       26=UNLOAD_PATCH_LOC, 27=UNLOAD_PATCH_META, 28=UNLOAD_PATCH_SIG, 29=UNLOAD_NUM_SIGS,
                       30=SEC2_BL_DESC, 31=SEC2_BL_IMG)
          offset: u32
          size: u32
          reserved: u32
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_620_SRC = Path("/usr/src/nvidia-620.73.04")
DEFAULT_OBJECT = Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary")
MAGIC = b"NVRSGB01"

CHIPS = {
    "tu102": (1, "TU102"),
    "tu116": (2, "TU116"),
    "ga100": (3, "GA100"),
    "ga102": (4, "GA102"),
    "ad102": (5, "AD102"),
}

# (kind_id, archive_prefix, label_suffix)
SECTION_SPECS = [
    (1, "GspRmBoot", "UCODE_DESC_PROD"),
    (2, "GspRmBoot", "UCODE_IMAGE_PROD"),
    (3, "GspRmBoot", "UCODE_DESC_DBG"),
    (4, "GspRmBoot", "UCODE_IMAGE_DBG"),
    (10, "BooterLoadUcode", "HEADER_PROD"),
    (11, "BooterLoadUcode", "IMAGE_PROD"),
    (12, "BooterLoadUcode", "SIG_PROD"),
    (13, "BooterLoadUcode", "HEADER_DBG"),
    (14, "BooterLoadUcode", "IMAGE_DBG"),
    (15, "BooterLoadUcode", "SIG_DBG"),
    (16, "BooterLoadUcode", "PATCH_LOC"),
    (17, "BooterLoadUcode", "PATCH_META"),
    (18, "BooterLoadUcode", "PATCH_SIG"),
    (19, "BooterLoadUcode", "NUM_SIGS"),
    (20, "BooterUnloadUcode", "HEADER_PROD"),
    (21, "BooterUnloadUcode", "IMAGE_PROD"),
    (22, "BooterUnloadUcode", "SIG_PROD"),
    (23, "BooterUnloadUcode", "HEADER_DBG"),
    (24, "BooterUnloadUcode", "IMAGE_DBG"),
    (25, "BooterUnloadUcode", "SIG_DBG"),
    (26, "BooterUnloadUcode", "PATCH_LOC"),
    (27, "BooterUnloadUcode", "PATCH_META"),
    (28, "BooterUnloadUcode", "PATCH_SIG"),
    (29, "BooterUnloadUcode", "NUM_SIGS"),
]


def _decompress_bindata(raw: bytes, label: str, expected_len: int | None = None) -> bytes:
    # Patch metadata scalars (4B/12B) are stored uncompressed; larger images/headers/sigs use raw deflate.
    if label in ("PATCH_LOC", "PATCH_META", "PATCH_SIG", "NUM_SIGS"):
        return raw[:expected_len] if expected_len is not None else raw
    if expected_len is not None and len(raw) == expected_len:
        try:
            out = zlib.decompress(raw, -15)
            if len(out) == expected_len:
                return out
        except zlib.error:
            return raw
    for wbits in (-15, 15, 47):
        try:
            out = zlib.decompress(raw, wbits)
            if expected_len is None or len(out) == expected_len:
                return out
        except zlib.error:
            pass
    return raw[:expected_len] if expected_len is not None else raw


def _parse_c_bindata_file(path: Path) -> dict[str, bytes]:
    """Parse one `g_bindata_*.c` file into `{sym_label: decompressed_bytes}`."""
    text = path.read_text(encoding="utf-8")
    out: dict[str, bytes] = {}

    # Parse `NvU64 ..._data[] = { 0x...ULL, ... };` blocks.
    arr_re = re.compile(
        r"static\s+BINDATA_CONST\s+NV_DECLARE_ALIGNED\(NvU64,\s*8\)\s+(\w+_data)\[\]\s*=\s*\{(.*?)\};",
        re.DOTALL,
    )
    arrays: dict[str, bytes] = {}
    for m in arr_re.finditer(text):
        sym = m.group(1)
        words = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]+)ULL", m.group(2))]
        arrays[sym] = b"".join(struct.pack("<Q", w) for w in words)

    # Parse `RM_FLCN_BL_DESC ..._data = { ... };` (6 x u32 for Sec2GenericBl descriptor).
    bl_desc_re = re.compile(
        r"static\s+const\s+RM_FLCN_BL_DESC\s+(\w+_data)\s*=\s*\{(.*?)\};",
        re.DOTALL,
    )
    for m in bl_desc_re.finditer(text):
        sym = m.group(1)
        nums = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(2))]
        if len(nums) != 6:
            raise SystemExit(f"unexpected RM_FLCN_BL_DESC field count ({len(nums)}) in {path}")
        arrays[sym] = struct.pack("<6I", *nums)

    # Match each STORAGE_PVT_DEFN entry to get exact uncompressed/compressed sizes & flags.
    defn_re = re.compile(
        r"#if defined\(BINDATA_INCLUDE_STORAGE_PVT_DEFN\)\s*\{\s*"
        r"(?:sizeof\((\w+)\)|(\d+))\s*,\s*//\s*uncompressed[^\n]*\n\s*"
        r"(?:sizeof\((\w+)\)|(\d+))\s*,\s*//\s*compressed[^\n]*\n\s*"
        r"&?(\w+_data)\s*,[^\n]*\n\s*([^,\n]+),",
        re.DOTALL,
    )
    for m in defn_re.finditer(text):
        sym = m.group(5)
        raw = arrays.get(sym)
        if raw is None:
            raise SystemExit(f"missing array body for {sym} in {path}")
        uncomp_sz = int(m.group(2)) if m.group(2) is not None else len(raw)
        comp_sz = int(m.group(4)) if m.group(4) is not None else len(raw)
        flags_str = m.group(6)
        compressed = "BINDATA_FLAG_COMPRESSED" in flags_str
        chunk = raw[:comp_sz]
        if compressed:
            data = zlib.decompress(chunk, -15)
            if len(data) != uncomp_sz:
                raise SystemExit(
                    f"decompressed size mismatch for {sym}: got {len(data)}, expected {uncomp_sz}"
                )
        else:
            data = chunk[:uncomp_sz]
        out[sym] = data

    return out


def build_pack_from_620_src(src_root: Path, chip_key: str) -> tuple[bytes, bytes]:
    chip_id, chip_upper = CHIPS[chip_key]
    boot_chip = "TU102" if chip_key == "tu116" else chip_upper
    gen_dir = src_root / "src/nvidia/generated"
    if not gen_dir.is_dir():
        raise SystemExit(f"missing generated bindata dir: {gen_dir}")

    files = [
        gen_dir / f"g_bindata_kgspGetBinArchiveGspRmBoot_{boot_chip}.c",
        gen_dir / f"g_bindata_kgspGetBinArchiveBooterLoadUcode_{chip_upper}.c",
        gen_dir / f"g_bindata_kgspGetBinArchiveBooterUnloadUcode_{chip_upper}.c",
        gen_dir / "g_bindata_ksec2GetBinArchiveBlUcode_TU102.c",
    ]
    syms: dict[str, bytes] = {}
    for f in files:
        if not f.exists():
            raise SystemExit(f"missing bindata file: {f}")
        syms.update(_parse_c_bindata_file(f))

    sections: list[tuple[int, bytes]] = []
    for kind, archive, label in SECTION_SPECS:
        target = boot_chip if archive == "GspRmBoot" else chip_upper
        sym = f"kgspBinArchive{archive}_{target}_BINDATA_LABEL_{label}_data"
        if sym not in syms:
            # Turing uses non-PROD/DBG labels for GspRmBoot
            alt_label = label.replace("_PROD", "").replace("_DBG", "")
            alt_sym = f"kgspBinArchive{archive}_{target}_BINDATA_LABEL_{alt_label}_data"
            if alt_sym in syms:
                sym = alt_sym
            else:
                raise SystemExit(f"missing expected bindata symbol: {sym}")
        sections.append((kind, syms[sym]))

    # Include Sec2GenericBl (30 = SEC2_BL_DESC, 31 = SEC2_BL_IMG)
    bl_desc_sym = "ksec2BinArchiveBlUcode_TU102_BINDATA_LABEL_UCODE_DESC_data"
    bl_img_sym = "ksec2BinArchiveBlUcode_TU102_BINDATA_LABEL_UCODE_IMAGE_data"
    if bl_desc_sym not in syms or bl_img_sym not in syms:
        raise SystemExit(f"missing Sec2GenericBl bindata symbols ({bl_desc_sym}, {bl_img_sym})")
    sections.append((30, syms[bl_desc_sym]))
    sections.append((31, syms[bl_img_sym]))

    h = hashlib.sha256()
    for _, data in sections:
        h.update(data)
    return _assemble_pack(chip_id, sections, h.digest()), h.digest()


def _parse_elf_symbols(blob: bytes) -> dict[str, bytes]:
    if blob[:4] != b"\x7fELF" or blob[4] != 2 or blob[5] != 1:
        raise SystemExit("input is not a little-endian ELF64 object")
    (e_shoff,) = struct.unpack_from("<Q", blob, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)

    def sh(idx: int) -> tuple[int, ...]:
        return struct.unpack_from("<IIQQQQIIQQ", blob, e_shoff + idx * e_shentsize)

    shstr_off = sh(e_shstrndx)[4]
    secs: dict[int, tuple[str, int, int]] = {}
    for idx in range(e_shnum):
        s = sh(idx)
        end = blob.index(b"\0", shstr_off + s[0])
        secs[idx] = (blob[shstr_off + s[0] : end].decode("ascii", "replace"), s[4], s[5])

    sym_entry = next((v for v in secs.values() if v[0] == ".symtab"), None)
    str_entry = next((v for v in secs.values() if v[0] == ".strtab"), None)
    if sym_entry is None or str_entry is None:
        raise SystemExit("input object lacks .symtab/.strtab (must be unstripped open nv-kernel.o_binary)")

    _, sym_off, sym_sz = sym_entry
    _, str_off, _ = str_entry
    out: dict[str, bytes] = {}
    for off in range(sym_off, sym_off + sym_sz, 24):
        st_name, _info, _other, st_shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", blob, off)
        if st_name == 0 or st_shndx not in secs:
            continue
        end = blob.index(b"\0", str_off + st_name)
        name = blob[str_off + st_name : end].decode("ascii", "replace")
        if (name.startswith("kgspBinArchive") or name.startswith("ksec2BinArchive")) and name.endswith("_data"):
            _, sec_off, _ = secs[st_shndx]
            out[name] = blob[sec_off + st_val : sec_off + st_val + st_size]
    return out


def build_pack_from_object(blob: bytes, syms: dict[str, bytes], chip_key: str) -> bytes:
    chip_id, chip_upper = CHIPS[chip_key]
    boot_chip = "TU102" if chip_key == "tu116" else chip_upper
    sections: list[tuple[int, bytes]] = []
    for kind, archive, label in SECTION_SPECS:
        target = boot_chip if archive == "GspRmBoot" else chip_upper
        sym = f"kgspBinArchive{archive}_{target}_BINDATA_LABEL_{label}_data"
        if sym not in syms:
            raise SystemExit(f"missing expected bindata symbol: {sym}")
        sections.append((kind, _decompress_bindata(syms[sym], label)))

    bl_desc_sym = "ksec2BinArchiveBlUcode_TU102_BINDATA_LABEL_UCODE_DESC_data"
    bl_img_sym = "ksec2BinArchiveBlUcode_TU102_BINDATA_LABEL_UCODE_IMAGE_data"
    if bl_desc_sym in syms and bl_img_sym in syms:
        sections.append((30, syms[bl_desc_sym]))
        sections.append((31, _decompress_bindata(syms[bl_img_sym], "UCODE_IMAGE")))

    digest = hashlib.sha256(blob).digest()
    return _assemble_pack(chip_id, sections, digest)


def _assemble_pack(chip_id: int, sections: list[tuple[int, bytes]], digest: bytes) -> bytes:
    header_size = 0x38 + len(sections) * 16
    offset = (header_size + 7) & ~7
    table = bytearray()
    body = bytearray()
    for kind, data in sections:
        table += struct.pack("<IIII", kind, offset, len(data), 0)
        body += data
        pad = (-len(data)) & 7
        if pad:
            body += b"\x00" * pad
        offset += len(data) + pad

    hdr = struct.pack("<8sIIII", MAGIC, 1, chip_id, len(sections), 0) + digest
    pad_hdr = b"\x00" * (((header_size + 7) & ~7) - header_size)
    return bytes(hdr + table + pad_hdr + body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--620-src", dest="src_620", type=Path, default=None,
                    help="Path to NVIDIA 620.73.04 open-gpu-kernel-modules source root")
    ap.add_argument("--rm-object", type=Path, default=None,
                    help="Path to unstripped 580.178.04 nv-kernel.o_binary")
    ap.add_argument("--chip", choices=sorted(CHIPS), default="ga102")
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()

    if args.src_620 is not None:
        pack, src_sha = build_pack_from_620_src(args.src_620, args.chip)
        out_path = args.out or (ROOT / f"target/firmware/nvidia/nvdriver/{args.chip}_boot.fw")
        source_desc = f"620-src={args.src_620} payload_sha256={src_sha.hex()[:16]}..."
    elif args.rm_object is not None:
        blob = args.rm_object.read_bytes()
        syms = _parse_elf_symbols(blob)
        pack = build_pack_from_object(blob, syms, args.chip)
        out_path = args.out or (ROOT / f"target/firmware/nvidia-rs/580.178.04/{args.chip}_boot.fw")
        source_desc = f"rm-object={args.rm_object}"
    elif DEFAULT_620_SRC.is_dir():
        pack, src_sha = build_pack_from_620_src(DEFAULT_620_SRC, args.chip)
        out_path = args.out or (ROOT / f"target/firmware/nvidia/nvdriver/{args.chip}_boot.fw")
        source_desc = f"620-src={DEFAULT_620_SRC} payload_sha256={src_sha.hex()[:16]}..."
    else:
        blob = DEFAULT_OBJECT.read_bytes()
        syms = _parse_elf_symbols(blob)
        pack = build_pack_from_object(blob, syms, args.chip)
        out_path = args.out or (ROOT / f"target/firmware/nvidia-rs/580.178.04/{args.chip}_boot.fw")
        source_desc = f"rm-object={DEFAULT_OBJECT}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pack)
    print(
        f"wrote {out_path} ({len(pack)} bytes, {source_desc}, "
        f"pack_sha256={hashlib.sha256(pack).hexdigest()[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
