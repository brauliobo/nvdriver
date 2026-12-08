#!/usr/bin/env python3
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulated_qemu import qemu_command
from guest_results import validate_guest_results


def _decode_stream(chunk):
    if chunk is None:
        return ""
    if isinstance(chunk, bytes):
        return chunk.decode(errors="replace")
    return str(chunk)


def _parse_ram_mb(raw):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise SystemExit(f"invalid NV_RS_VM_RAM_MB={raw!r}: positive integer expected")
    if value <= 0:
        raise SystemExit(f"invalid NV_RS_VM_RAM_MB={raw!r}: positive integer expected")
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--iommu", action="store_true")
    options = parser.parse_args(argv)
    R = Path(__file__).resolve().parents[2]
    O = R / "target/vm"
    ram_mb = _parse_ram_mb(os.environ.get("NV_RS_VM_RAM_MB", "1024"))
    args = qemu_command() + [
        "-m", ram_mb,
        "-smp", "2",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-nic", "none",
        "-device", "edu,addr=01.0,dma_mask=4294967295",
        "-kernel", str(O / "vmlinuz"),
        "-initrd", str(O / "initramfs.cpio.gz"),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr ignore_loglevel",
    ]
    if options.iommu:
        args[args.index("-append") + 1] += " intel_iommu=on iommu.strict=1"
        args += ["-device", "intel-iommu,intremap=off,caching-mode=on"]
    suffix = "-iommu" if options.iommu else ""
    timeout = False
    validation_errors = []
    required_inputs = (O / "vmlinuz", O / "initramfs.cpio.gz", R / "target/vm-module/nv_rs_edu_test.ko")
    missing = [str(p.relative_to(R)) for p in required_inputs if not p.is_file()]
    if missing:
        out = ""
        code = None
        for rel in missing:
            validation_errors.append(f"missing EDU guest artifact: {rel}")
    else:
        try:
            p = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
            out = p.stdout + p.stderr
            code = p.returncode
        except subprocess.TimeoutExpired as e:
            timeout = True
            out = _decode_stream(e.stdout) + _decode_stream(e.stderr)
            code = None
        except OSError as e:
            out = ""
            code = None
            validation_errors.append(f"cannot launch EDU guest: {e}")

    reports = R / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"vm-adapter{suffix}-serial.log").write_text(out, encoding="utf-8")
    results = []
    for match in re.findall(r"NV_RS_VM_PASS ([^\r\n]*)", out):
        try:
            result = json.loads(match)
        except json.JSONDecodeError:
            validation_errors.append("unreadable EDU guest result")
            continue
        if not isinstance(result, dict):
            validation_errors.append("EDU guest result is not a JSON object")
            continue
        results.append(result)
    validation_errors.extend(validate_guest_results(results, out, options.iommu))

    input_hashes = {}
    for artifact in required_inputs:
        relative = str(artifact.relative_to(R))
        try:
            input_hashes[relative] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        except OSError as e:
            validation_errors.append(f"cannot hash EDU guest input {relative}: {e}")

    d = {
        "passed": not timeout and code == 0 and not validation_errors,
        "validation_errors": validation_errors,
        "exit_code": code,
        "timeout": timeout,
        "guest_results": results,
        "command": args,
        "scope": "Real Linux PCI/MMIO/coherent-DMA/IRQ adapters and Rust-backed unpublished GV100-format page tables and coherent instance blocks in QEMU EDU, not NVIDIA hardware or CUDA parity. Production adapter sources use guest-only EDU admission macro.",
        "inputs": input_hashes,
        "specification": "https://www.qemu.org/docs/master/specs/edu.html",
    }
    (reports / f"vm-adapter{suffix}-validation.json").write_text(json.dumps(d, indent=2) + "\n")
    print(json.dumps(d, indent=2))
    return 0 if d["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
