"""flydsl/language/limits.md, section "Open limits", line 38 (evidence E13, E22):

"Two converts are inline asm. `fx.rocdl.cvt_pk_bf16_f32` (gfx950: f32 pair to packed bf16) and
`fx.rocdl.cvt_off_f32_i4` emit `llvm.inline_asm` until MLIR grows ROCDL ops for them (TODO, S3); LLVM cannot
constant-fold the asm or merge it with neighbouring instructions, but the wrappers are pure
(`has_side_effects=False`, S36), so an identical second call was still merged and an unused one deleted
(field, E22). For f32 -> bf16, `Vector.to(fx.BFloat16)` let LLVM select `v_cvt_pk_bf16_f32` itself (field, E13)."

E13: f32x4 .to(fx.BFloat16): 4 v_cvt_pk_bf16_f32 in the ISA, no inline asm.
E22: asm against .to: constant operands 2 v_mov_b32 + 1 convert against 1 v_mov_b32; two half-used converts packed
into a word 2 converts + v_and_b32 + v_lshl_or_b32 against 1; a duplicated and an unused asm call each left one
llvm.inline_asm after FlyDSL's MLIR passes.

Compile-level statement: each variant of convert_probe/probe.py is compiled (and run once, 64 threads, to compare
outputs bitwise) in its own process with FLYDSL_DUMP_IR; the points are instruction counts in the final ISA and
llvm.inline_asm counts in the first (02) and last (19) MLIR stage. No timing: the statement is about code, not time.
"""
import os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__language__limits__00_open_limits", "page": "flydsl/language/limits.md", "statements": [38]}
HERE = Path(__file__).resolve().parent
VARIANTS = ["const_asm", "const_to", "half_asm", "half_to", "single_asm", "dup_asm", "twice_to", "unused_asm",
            "vec4_to", "vec8_to", "vec8_asm", "i4_asm"]
COUNT = ["v_cvt_pk_bf16_f32", "v_cvt_off_f32_i4", "v_mov_b32", "v_and_b32", "v_lshl_or_b32", "v_lshlrev_b32",
         "v_or_b32"]


def _compile(variant, root):
    out = Path(root) / variant
    out.mkdir(parents=True)
    env = {**os.environ, "FLYDSL_RUNTIME_ENABLE_CACHE": "0"}
    subprocess.run([sys.executable, str(HERE / "convert_probe" / "probe.py"), variant, str(out)],
                   check=True, env=env, capture_output=True, timeout=300)
    stage = next((out / "dump").iterdir())
    isa = [l.split()[0] for l in (stage / "22_final_isa.s").read_text().splitlines()
           if l.startswith("\t") and not l.lstrip().startswith((".", ";"))]
    first = next(p for p in stage.iterdir() if p.name.startswith("02_")).read_text()
    last = next(p for p in stage.iterdir() if p.name.startswith("19_")).read_text()
    counts = {name: sum(1 for op in isa if op.startswith(name)) for name in COUNT}
    counts["valu_total"] = sum(1 for op in isa if op.startswith("v_"))
    counts["inline_asm_mlir02"] = first.count("llvm.inline_asm")
    counts["inline_asm_mlir19"] = last.count("llvm.inline_asm")
    import torch
    return counts, torch.load(out / "y.pt")


def run():
    points, got, ys = [], {}, {}
    with tempfile.TemporaryDirectory() as root:
        for v in VARIANTS:
            got[v], ys[v] = _compile(v, root)
        again, _ = _compile("single_asm", root + "/again")
    # control: the same variant compiled twice in fresh processes gives the same ISA
    points.append(kb.value({"op": "convert_probe", "variant": "single_asm", "count": "valu_total, recompiled"},
                           [float(again["valu_total"])], what="valu_total count (control)", unit="instructions",
                           claimed=float(got["single_asm"]["valu_total"]), tolerance_pct=0.0, control=True, line=38))
    for v in VARIANTS:
        for what, n in got[v].items():
            if n or what in ("v_cvt_pk_bf16_f32", "inline_asm_mlir19", "v_mov_b32"):
                original = v in ("const_asm", "const_to", "half_asm", "half_to", "dup_asm", "unused_asm", "vec4_to")
                claimed = {("vec4_to", "v_cvt_pk_bf16_f32"): 4, ("const_asm", "v_mov_b32"): 2,
                           ("const_to", "v_mov_b32"): 1, ("const_asm", "v_cvt_pk_bf16_f32"): 1,
                           ("half_asm", "v_cvt_pk_bf16_f32"): 2, ("half_to", "v_cvt_pk_bf16_f32"): 1,
                           ("dup_asm", "inline_asm_mlir19"): 1, ("unused_asm", "inline_asm_mlir19"): 1,
                           }.get((v, what))  # E13's "no inline asm" (0) is read from the point; kbcheck takes 0 as no claim
                points.append(kb.value({"op": "convert_probe", "variant": v, "count": what}, [float(n)],
                                       what=f"{what} count", unit="instructions", claimed=claimed,
                                       tolerance_pct=0.0, original=original, line=38))
    import torch
    same = {f"{a}=={b}": bool(torch.equal(ys[a], ys[b])) for a, b in
            [("const_asm", "const_to"), ("half_asm", "half_to"), ("single_asm", "half_to"),
             ("dup_asm", "twice_to"), ("unused_asm", "single_asm"), ("vec8_asm", "vec8_to")]}
    for pair, ok in same.items():
        points.append(kb.value({"op": "convert_probe", "outputs_bitwise_equal": pair}, [1.0 if ok else 0.0],
                               what="outputs bitwise equal (1=yes)", unit="bool", claimed=1.0, tolerance_pct=0.0,
                               line=38))
    finding = ("asm vs .to: const " + f"{got['const_asm']['v_mov_b32']} mov+{got['const_asm']['v_cvt_pk_bf16_f32']} cvt vs "
               f"{got['const_to']['v_mov_b32']} mov+{got['const_to']['v_cvt_pk_bf16_f32']} cvt; half-used pack "
               f"{got['half_asm']['v_cvt_pk_bf16_f32']} cvt/{got['half_asm']['valu_total']} VALU vs "
               f"{got['half_to']['v_cvt_pk_bf16_f32']} cvt/{got['half_to']['valu_total']} VALU; dup/unused asm leave "
               f"{got['dup_asm']['inline_asm_mlir19']}/{got['unused_asm']['inline_asm_mlir19']} inline_asm; f32x4 .to gives "
               f"{got['vec4_to']['v_cvt_pk_bf16_f32']} cvt, f32x8 {got['vec8_to']['v_cvt_pk_bf16_f32']}; outputs equal: {all(same.values())}")
    return {"points": points, "finding": finding}
