"""hardware/gfx950/matrix_core.md, section 3 "Dependencies and wait states" (no evidence ids; unmarked statements).

line 177: "| XDL reads SrcC exactly the same as the 1st vDst | 2 | 0 | 0 | 0 |" -- an MFMA whose SrcC is exactly the
  previous MFMA's vDst (same pass count, offset and size) needs 2 waits after a 2-pass MFMA and 0 after 4/8/16-pass.
  The page derives from it: "K chain on one accumulator ... needs 0 for every atom in §1".
line 157: "`S_NOP n` covers n+1 ... so a wait of 18 or 20 takes two."

Measured here on a probe kernel (mfma_probe.py, one inline-asm block per kernel so the compiler inserts nothing):
  (1) correctness: a chain of 16 MFMAs per loop step on one accumulator with k waits between them, compared
      element by element with the same chain with 64 waits; launched 6 times (a hazard shows as a wrong and
      run-to-run varying result);
  (2) time: the 0-wait chain on one accumulator against the same MFMAs round robin over 4 accumulators (does
      the hardware stall the dependent chain even when no NOP is required?), 1 and 2 waves per SIMD.
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb

META = {"order": "hardware__gfx950__matrix_core__07_3_dependencies_and_wait_states",
        "page": "hardware/gfx950/matrix_core.md", "statements": [157, 177]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PASSES = {"4x4x4_f16": 2, "16x16x32_bf16": 4, "32x32x16_bf16": 8, "32x32x4_2b_f16": 16}
CORRECT = {  # waits tested on the exact-SrcC chain, per atom (the book's required count included)
    "4x4x4_f16": [0, 1, 2],
    "16x16x32_bf16": [0],
    "32x32x16_bf16": [0],
    "32x32x4_2b_f16": [0],
}
ITERS = {"4x4x4_f16": 4000, "16x16x32_bf16": 2000, "32x32x16_bf16": 1000, "32x32x4_2b_f16": 500}
REF_WAITS = 64
TAILS = {  # waits between the last MFMA of the chain and the VALU that reads its result (Table 38: 8 / 12 / 20)
    "16x16x32_bf16": [0, 4, 8],
    "32x32x16_bf16": [0, 12],
    "32x32x4_2b_f16": [0, "one:20", 20],  # "one:20" = a single s_nop 19, which the assembler encodes as is
}


def _wrong(probe, torch, variant, ref_variant, blocks=512, launches=6):
    ref_out = torch.zeros(blocks * 256, device="cuda")
    torch.cuda.synchronize()  # the zero fill must land before the probe writes
    probe.launcher(ref_variant, ref_out, blocks, 8)()
    torch.cuda.synchronize()
    bad = []
    for _ in range(launches):
        out = torch.zeros(blocks * 256, device="cuda")
        torch.cuda.synchronize()
        probe.launcher(variant, out, blocks, 8)()
        torch.cuda.synchronize()
        bad.append(float((out != ref_out).sum().item()) / out.numel())
    return bad


def run():
    import torch
    import mfma_probe as mp

    variants = set()
    for atom, waits in CORRECT.items():
        for w in waits + [REF_WAITS]:
            variants.add((atom, 1, w - 1))
        variants.add((atom, 4, -1))
    for atom, tails in TAILS.items():
        for t in tails + [REF_WAITS]:
            variants.add((atom, 1, -1, t))
    variants.add(("4x4x4_f16", 1, 1))  # 2 waits: the timed chain of the 2-pass atom (its required count)
    probe = mp.Probe(sorted(variants, key=str))
    points, notes = [], []

    # (1) correctness of the exact-SrcC chain
    blocks = 512
    for atom, waits in CORRECT.items():
        ref_out = torch.zeros(blocks * 256, device="cuda")
        torch.cuda.synchronize()  # the zero fill must land before the probe writes
        probe.launcher((atom, 1, REF_WAITS - 1), ref_out, blocks, 8)()
        torch.cuda.synchronize()
        ref = ref_out.clone()
        for w in waits:
            bad = []
            for _ in range(6):
                out = torch.zeros(blocks * 256, device="cuda")
                torch.cuda.synchronize()
                probe.launcher((atom, 1, w - 1), out, blocks, 8)()
                torch.cuda.synchronize()
                bad.append(float((out != ref).sum().item()) / out.numel())
            place = {"op": "mfma_probe", "atom": atom, "passes": PASSES[atom], "waits": w}
            points.append(kb.value(place, bad, what="fraction of outputs differing from the 64-wait chain",
                                   unit="fraction", line=177, original=False))
            notes.append(f"{atom} {w} waits: wrong fraction {max(bad):.3f}")

    # (1b) waits between the chain's last MFMA and a VALU read of its result
    for atom, tails in TAILS.items():
        for t in tails:
            bad = _wrong(probe, torch, (atom, 1, -1, t), (atom, 1, -1, REF_WAITS))
            place = {"op": "mfma_probe", "atom": atom, "passes": PASSES[atom], "valu_read_after_waits": str(t)}
            points.append(kb.value(place, bad, what="fraction of outputs differing from a 64-wait read",
                                   unit="fraction", line=157))
            notes.append(f"{atom} VALU read after {t} waits: wrong fraction {max(bad):.3f}")

    # (2) time: dependent chain on one accumulator vs 4 independent accumulators
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    for atom in PASSES:
        chain_w = 2 if PASSES[atom] == 2 else 0
        for waves in (1, 2):
            blocks = 256 * waves  # 256 CUs x 4 SIMDs: one 4-wave block per CU = 1 wave per SIMD
            o1 = torch.zeros(blocks * 256, device="cuda")
            o4 = torch.zeros(blocks * 256, device="cuda")
            arms = {"chain": probe.launcher((atom, 1, chain_w - 1), o1, blocks, ITERS[atom]),
                    "four": probe.launcher((atom, 4, -1), o4, blocks, ITERS[atom])}
            if atom == "16x16x32_bf16" and waves == 1:
                o4b = torch.zeros(blocks * 256, device="cuda")
                arms["four_again"] = probe.launcher((atom, 4, -1), o4b, blocks, ITERS[atom])
            t = kb.time_arms(task, arms)
            place = {"op": "mfma_probe", "atom": atom, "passes": PASSES[atom], "waves_per_simd": waves}
            points.append(kb.point(place, t["four"], t["chain"],
                                   labels=("4 accumulators round robin", f"one accumulator, chain, {chain_w} waits"),
                                   claim=None, line=177))
            if "four_again" in t:
                points.append(kb.point(place, t["four"], t["four_again"],
                                       labels=("4 accumulators round robin", "4 accumulators round robin (again)"),
                                       control=True, line=177))
    return {"points": points, "finding": "; ".join(notes)}
