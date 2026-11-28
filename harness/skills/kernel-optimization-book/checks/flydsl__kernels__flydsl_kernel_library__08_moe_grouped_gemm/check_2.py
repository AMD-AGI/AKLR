"""flydsl/kernels/flydsl_kernel_library.md § MoE (grouped GEMM), line 207 (unmarked):
"| a16w4 / a16wi4 stage 2 | `TILE_N`, `TILE_K`, `xcd_swizzle`, `b_cache_mod`, `waves_per_eu`
(`moe_2stage_a16wmix/gemm2.py:304-317`) | always the atomic scatter (`moe_2stage_a16wmix/gemm2.py:37, 273`); the
name's `atomic`/`reduce` token is not read on this path (`moe_kernels.py:2018-2075`) |"

No delivered kernel runs this path (bf16 activations x fp4/int4 weights), so aiter's own builder is used: model_dim
2048, inter 512, 16 experts, top-4, 64 tokens, tile 32x256x256, on random bytes (only the compiled code is read).
Each build is compiled in a fresh process with FlyDSL's ISA dump on (isa_probe.py). Read per build: the atomic
instructions in the final ISA, LDS bytes, VGPRs. Two questions:
 1. does a `reduce` mode reach the a16wmix builder? aiter's compile_flydsl_moe_stage2 is called with mode='reduce'
    for int4 and fp4 weights and the epilog it hands compile_gemm2_a16w4_port is recorded (1 = reduce);
 2. does the `waves_per_eu` knob (set there as a rocdl.waves_per_eu value attribute on the kernel) change the code?
    w8 would cap VGPRs at 64 if it reached the compiler.
"""
import sys; sys.path.insert(0, "/exp")
import json, os, subprocess
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__08_moe_grouped_gemm",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [207]}
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"op": "fused_moe_stage2_a16wmix", "model_dim": 2048, "inter_dim": 512, "n_experts": 16, "topk": 4,
        "n_tokens": 64, "tile": "32x256x256"}


def probe(*args):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_probe.py"), "a16w2", *map(str, args)],
                         capture_output=True, text=True, timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("ISA_PROBE "):
            return json.loads(line[10:])
    raise RuntimeError(out.stdout[-2000:] + out.stderr[-3000:])


def run():
    points, notes = [], []
    for w_dtype in ("int4", "fp4"):
        seen = probe(w_dtype, "reduce", "none", "via_dispatch")["dispatch_passed"]
        notes.append(f"{w_dtype} mode=reduce -> builder epilog {seen}")
        place = {**BASE, "w_dtype": w_dtype, "mode": "reduce"}
        points.append(kb.value(place, [1.0 if seen["epilog"] == "reduce" else 0.0],
                               what="mode=reduce reaches the builder as epilog='reduce' (1) or not (0)",
                               unit="flag", claimed=None, line=207))
    for w_dtype, epilog, waves in (("int4", "atomic", "none"), ("int4", "reduce", "none"),
                                   ("int4", "atomic", 8), ("fp4", "atomic", "none"), ("fp4", "atomic", 8)):
        (name, f), = probe(w_dtype, epilog, waves).items()
        notes.append(f"{w_dtype} epilog={epilog} w={waves}: {name} {f}")
        place = {**BASE, "w_dtype": w_dtype, "epilog": epilog, "waves_per_eu": waves}
        points.append(kb.value(place, [float(f["atomics"])], what="atomic instructions in the stage-2 ISA",
                               unit="count", line=207))
        points.append(kb.value(place, [float(f["vgpr"])], what="stage-2 VGPRs per lane", unit="regs", line=207,
                               isa_md5=f["isa_md5"], lds=f["lds"]))
    return {"points": points, "notes": notes,
            "finding": "a16wmix stage 2: whether mode=reduce reaches the builder, atomics per epilog, and whether "
                       "waves_per_eu changes the compiled code"}
