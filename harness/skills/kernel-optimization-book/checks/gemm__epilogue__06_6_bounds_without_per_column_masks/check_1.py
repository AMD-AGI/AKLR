"""gemm/epilogue.md, section 6 "Bounds without per-column masks", line 298 (evidence E27):

  "When a store is bounded by selecting an out-of-range byte offset (one `v_cndmask` per offset), apply that select
   to the part of the offset that does not depend on the sub-tile, then add the sub-tile row delta. *(field, E27)*
   Otherwise `v_cndmask_b32` went from 14 to 64 in a grouped GEMM's fused epilogue."

E27's kernel (Turbo's MoE FC2 dgrad, `StoreCdSwiGLUQuadQuant`) is not on this machine. The relation is general, so
it is measured on a delivered FlyDSL bf16 GEMM (gemm_n7168_k512, `_build_whole`: each wave stores M_STEPS 16-row
sub-tiles, which differ only by a compile-time row delta). Two variants of its C store, each with a column bound
`col < N` against N held in an opaque SGPR (as a kernel serving any N sees it; a literal N is folded away whenever
the grid has more than one M block, because `bn = pid % N_BLOCKS` proves the bound):
  sub   - "select per sub-tile": offset = select(col < N, row_i * n + col, OOB) for each sub-tile i
  hoist - "select once, add row delta": base = select(col < N, row_0 * n + col, OOB); offset_i = base + i*16*n
Read per place: v_cndmask_b32 and instruction lines of the final ISA (FlyDSL dump, fresh compile cache), and the
kernel time on AKLR's ruler (16 paired rounds). M_STEPS 1, 2, 3 are the delivered table's configs; 4 and 8 are the
builder's own knobs (TILE_M 64 / 128 with one wave along M), set by overriding the variant's table.
"""
import os
import re
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__epilogue__06_6_bounds_without_per_column_masks", "page": "gemm/epilogue.md",
        "statements": [298]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k512/65d1e15ba917d093.json"
N, K = 7168, 512
# m -> (whole-builder args after m, M_STEPS, origin); None = the delivered table's entry
PLACES = {
    21: (None, 1, "delivered config 32x32 tile, 2x2 waves, unpaired stores"),
    35: (None, 2, "delivered config 32x64 tile, paired 16 B stores"),
    70: (None, 3, "delivered config 48x64 tile, ring 5"),
    64: ((512, 64, 64, 1, 2, True, 5), 4, "builder knob: 64x64 tile, 1 wave along M, ring 5"),
    128: ((512, 128, 64, 1, 2, True, 5), 8, "builder knob: 128x64 tile, 1 wave along M, ring 5"),
}
CONTROL_M = 70


def _load(name, m, cfg):
    mod = kb.load_dir(HERE / name)
    if cfg is not None:
        table = dict(mod._TABLE)
        table[(N, K, m)] = (mod._build_whole, cfg, "abc")
        mod._TABLE = types.MappingProxyType(table)
    return mod


def _isa_counts(dump_dir):
    files = list(Path(dump_dir).glob("gemm_n7168_whole*/*final_isa.s"))
    if not files:
        return None
    text = files[0].read_text()
    return len(re.findall(r"v_cndmask_b32", text)), text.count("\n\t")


def run():
    os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb_e27_cache_")
    dump_root = Path(tempfile.mkdtemp(prefix="kb_e27_isa_"))
    points, notes = [], []
    for m, (cfg, msteps, origin) in PLACES.items():
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms, isa = {}, {}
        for name in ("sub", "hoist"):
            os.environ["FLYDSL_DUMP_DIR"] = str(dump_root / f"{name}_{m}")
            mod = _load(name, m, cfg)
            acc = kb.accuracy(task, mod.run, case)["out"]
            # bf16 GEMM, the same MFMA chains as the delivered kernel: hold to its own SNR (exact here) or 40 dB
            assert acc["snr_db"] >= 40.0, (name, m, acc)
            arms[name] = mod.run
            isa[name] = _isa_counts(dump_root / f"{name}_{m}")
        place = {"op": "gemm", "n": N, "k": K, "m": m, "m_steps": msteps, "tile": origin}
        for name, label in (("sub", "column select per sub-tile"), ("hoist", "column select once + row delta")):
            if isa[name]:
                points.append(kb.value({**place, "arm": label}, [float(isa[name][0])], what="v_cndmask_b32 in ISA",
                                       unit="instructions", line=298))
                points.append(kb.value({**place, "arm": label}, [float(isa[name][1])], what="ISA instruction lines",
                                       unit="instructions", line=298))
        notes.append(f"m={m} M_STEPS={msteps} cndmask sub/hoist {isa['sub']}/{isa['hoist']} (cndmask, lines)")
        if m == CONTROL_M:
            arms["hoist (2nd label)"] = arms["hoist"]
        times = kb.time_kernels(task, case, arms)
        points.append(kb.point(place, times["hoist"], times["sub"],
                               labels=("column select once + row delta", "column select per sub-tile"),
                               claim=None, original=False, line=298))
        if m == CONTROL_M:
            points.append(kb.point(place, times["hoist"], times["hoist (2nd label)"],
                                   labels=("column select once + row delta", "same arm, second label"),
                                   control=True, line=298))
    return {"points": points,
            "finding": "per-sub-tile selects cost one v_cndmask per sub-tile store, the hoisted select one per "
                       "column; " + "; ".join(notes)}
