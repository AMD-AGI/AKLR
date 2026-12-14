"""A FlyDSL kernel compiled for its GPU with no GPU, before a card is asked for: does it compile, and what does it hold.

  fuse_kernel compile-check --entry FILE.py:FUNCTION [--arch gfx950] [--out DIR] [--wg-waves N]

FUNCTION() returns (launcher, args): the kernel's @flyc.jit launcher and the arguments it is traced with (pointers as
0, sizes as the call's, the stream as None). It runs in the framework's image without /dev/kfd or /dev/dri: the
target comes from FLYDSL_GPU_ARCH, `flyc.compile(launcher, *args, compile_only=True)` traces and compiles without a
device, and FLYDSL_DUMP_IR writes every IR stage and the final ISA under OUT. From the ISA's kernel descriptor and
metadata: VGPRs (architected, the accumulation offset, the allocation the hardware rounds to), SGPRs, LDS, scratch
and spills, the workgroup size, and the workgroups a CU holds by registers and by LDS, the smaller of the two its
residency. MiniMax-M3.1's c48 MoE front on vLLM 0.35's image (FlyDSL 0.5.3): a scf.if on an i32 caught at the first
compile (the condition wants an i1), and a loop unrolled at compile time found by its ISA (35,083 lines, 1,296 MFMAs)
and made a runtime loop (5,226 lines, 192), its VGPR allocation unchanged at 136: 3 workgroups a CU.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

# what one CU of the architecture holds: VGPRs a SIMD lane (the architected and accumulation files together),
# the allocation granule, the SIMDs, the LDS, the waves a SIMD runs at most
ARCH = {
    "gfx950": {"vgprs": 512, "granule": 8, "simds": 4, "lds": 160 * 1024, "waves": 8},
    "gfx942": {"vgprs": 512, "granule": 8, "simds": 4, "lds": 64 * 1024, "waves": 8},
}


@dataclass
class Resources:
    name: str
    next_free_vgpr: int
    accum_offset: int
    vgpr_count: int
    sgpr_count: int
    lds: int
    scratch: int
    vgpr_spill: int
    sgpr_spill: int
    wg_size: int
    isa_lines: int
    mfma: int


def _directive(text: str, key: str, default: int = 0) -> int:
    found = re.search(rf"^\s*\.{key}\s*:?\s+(\d+)", text, re.M)
    return int(found[1]) if found else default


def resources(isa: Path) -> Resources:
    """The kernel descriptor's and the metadata's numbers of a final ISA (.s)."""
    text = isa.read_text(errors="replace")
    name = re.search(r"^\s*\.amdhsa_kernel\s+(\S+)", text, re.M)
    return Resources(
        name=name[1] if name else isa.parent.name,
        next_free_vgpr=_directive(text, "amdhsa_next_free_vgpr"),
        accum_offset=_directive(text, "amdhsa_accum_offset"),
        vgpr_count=_directive(text, "vgpr_count"),
        sgpr_count=_directive(text, "sgpr_count"),
        lds=_directive(text, "amdhsa_group_segment_fixed_size"),
        scratch=_directive(text, "amdhsa_private_segment_fixed_size"),
        vgpr_spill=_directive(text, "vgpr_spill_count"),
        sgpr_spill=_directive(text, "sgpr_spill_count"),
        wg_size=_directive(text, "max_flat_workgroup_size", 256),
        isa_lines=text.count("\n"),
        mfma=len(re.findall(r"^\s*v_mfma", text, re.M)),
    )


def residency(r: Resources, arch: str = "gfx950", wg_waves: int = 0) -> dict:
    """Workgroups a CU holds: by registers (a wave's VGPRs rounded up to the granule, the waves a SIMD fits) and by
    LDS; the smaller is the residency. `wg_waves`, the waves a workgroup has (default: its size over 64)."""
    a = ARCH[arch]
    alloc = -(-max(r.next_free_vgpr, 1) // a["granule"]) * a["granule"]
    per_simd = min(a["vgprs"] // alloc, a["waves"])
    waves = wg_waves or max(1, -(-r.wg_size // 64))
    by_vgpr = per_simd * a["simds"] // waves
    by_lds = a["lds"] // r.lds if r.lds else by_vgpr
    return {
        "alloc": alloc,
        "waves_per_simd": per_simd,
        "wg_waves": waves,
        "by_vgpr": by_vgpr,
        "by_lds": by_lds,
        "wgs_per_cu": min(by_vgpr, by_lds),
    }


def render(r: Resources, res: dict, arch: str) -> str:
    return "\n".join(
        [
            f"{r.name} on {arch}: {r.isa_lines} ISA lines, {r.mfma} MFMAs",
            f"  VGPRs: {r.vgpr_count} architected (accumulation from {r.accum_offset}), next free {r.next_free_vgpr},"
            f" allocated {res['alloc']} a wave: {res['waves_per_simd']} waves a SIMD",
            f"  SGPRs {r.sgpr_count}; LDS {r.lds} B a workgroup; scratch {r.scratch} B; spills {r.vgpr_spill} VGPR / "
            f"{r.sgpr_spill} SGPR"
            + ("  (!) spills: registers to scratch" if r.vgpr_spill or r.sgpr_spill else ""),
            f"  workgroups a CU: {res['wgs_per_cu']} ({res['by_vgpr']} by VGPRs at {res['wg_waves']} waves a "
            f"workgroup, {res['by_lds']} by LDS)",
        ]
    )


def compile_only(entry: str, arch: str, out: Path) -> list[Path]:
    """Trace and compile `entry` (FILE.py:FUNCTION returning (launcher, args)) for `arch` with no device, the IR and
    the ISA dumped under `out`; the final ISA files. Raises what the compile raises."""
    os.environ["FLYDSL_GPU_ARCH"] = arch
    os.environ["FLYDSL_DUMP_IR"] = "1"
    os.environ["FLYDSL_DUMP_DIR"] = str(out)
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    path, function = entry.rsplit(":", 1)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    launcher, args = getattr(module, function)()
    import flydsl.compiler as flyc

    error = None
    for stream in (
        None,
        0,
    ):  # FlyDSL's stream argument: None where it takes one, 0 on a build that wants an int
        try:
            flyc.compile(launcher, *args, stream, compile_only=True)
            error = None
            break
        except TypeError as e:
            error = e
    if error is not None:
        raise error
    return sorted(out.rglob("*final_isa.s")) or sorted(out.rglob("*.s"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel compile-check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--entry", required=True, help="FILE.py:FUNCTION returning (launcher, args)")
    ap.add_argument("--arch", default="gfx950", choices=sorted(ARCH))
    ap.add_argument("--out", type=Path, default=Path("compile_check"))
    ap.add_argument("--wg-waves", type=int, default=0, help="waves a workgroup (default: its size over 64)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        isas = compile_only(args.entry, args.arch, args.out.resolve())
    except Exception:  # noqa: BLE001 -- the compile's own error is the finding
        traceback.print_exc()
        print(f"COMPILE_FAILED {args.entry} for {args.arch}: the trace above")
        return 1
    if not isas:
        print(f"COMPILE_FAILED: no ISA under {args.out}")
        return 1
    for isa in isas:
        r = resources(isa)
        print(render(r, residency(r, args.arch, args.wg_waves), args.arch) + f"\n  ({isa})")
    return 0
