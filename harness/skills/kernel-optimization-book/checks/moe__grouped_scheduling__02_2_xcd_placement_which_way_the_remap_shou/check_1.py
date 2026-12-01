"""moe/grouped_scheduling.md line 83 (evidence E2, E3):
"M-split tiles (MoE expert GEMMs, forward, dgrad) read a private slab. Every M tile of group g streams B[g]. When
B[g] exceeds an XCD's 4 MB L2, race putting co-resident workgroups that share a B column block on the same XCD
(contiguous slices with a narrow band) against the identity order. (E2) fp8 NN dgrad, 8.7 MB slab: the shared-slice
recipe (identity XCD order) lost 5.7% at GROUP_M = 4; on the NT forward of the same projection it lost 2.3% at
GROUP_M = 2 and 5.4% at GROUP_M = 1. The slab size alone did not decide the sign: (E3) ... Treat K as part of the key."

The evidence's kernel (Turbo fp8 grouped GEMM, training) is not on this machine. The relation is measured on the
delivered FlyDSL MXFP4 fused MoE (forward, M-split expert GEMMs; model_dim 4096, 32 local of 257 experts, top-2,
inter 4096), whose large-M path (n_tokens > 4096, 128-row tiles) has both knobs of the statement:
`_chiplet_order` deals the logical tile order to the 8 XCDs in contiguous slices, and GROUP_M walks GROUP_M row tiles
of one expert under one B column block. Arms (variants/, written by make_variants.py; x8g4 is the delivered source):
  x8g4  8 contiguous XCD slices, GROUP_M 4  (delivered)
  x1g4  identity XCD order (hardware round-robin), GROUP_M 4
  x1g2  identity, GROUP_M 2
  x1g1  identity, GROUP_M 1
  x8g1  8 contiguous slices, GROUP_M 1
Places: tokens (row tiles per expert: ~4 at 65536, ~2 at 32768, ~1 at 16384), model_dim (K of stage 1, and B[g]),
inter_dim 512 (B[g] 2 MB gate_up / 1 MB down, under the 4 MB L2) against 4096 (16 MB / 8 MB).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou",
        "page": "moe/grouped_scheduling.md", "statements": [83]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
NAMES = {"x8g4": "8 contiguous XCD slices, GROUP_M 4 (delivered)", "x1g4": "identity XCD order, GROUP_M 4",
         "x1g2": "identity XCD order, GROUP_M 2", "x1g1": "identity XCD order, GROUP_M 1",
         "x8g1": "8 contiguous XCD slices, GROUP_M 1"}
# (model_dim, inter_dim) -> token counts
SHAPES = {(4096, 4096): [16384, 32768, 65536], (2048, 4096): [65536], (4096, 512): [16384, 65536]}


def run():
    import subprocess
    if not (HERE / "variants" / "x1g1" / "kernel.py").exists():
        subprocess.run([sys.executable, str(HERE / "make_variants.py")], check=True)
    arms = {n: kb.load_dir(HERE / "variants" / n) for n in NAMES}
    points, notes = [], []
    for (model_dim, inter_dim), tokens in SHAPES.items():
        axes = {"model_dim": model_dim, "model_blocks": model_dim // 32, "inter_dim": inter_dim,
                "inter_blocks": inter_dim // 32, "gate_up_rows": 2 * inter_dim}
        task = kb.Task(kb.schema_text(TEMPLATE, axes=axes, workloads=[{"n_tokens": t} for t in tokens]))
        slab = 2 * inter_dim * model_dim // 2 / 2**20
        for case in task.cases:
            n_tokens = int(case.split("n_tokens=")[1].split(",")[0])
            snr = {n: kb.accuracy(task, k.run, case)["out"]["snr_db"] for n, k in arms.items()}
            assert all(abs(s - snr["x8g4"]) < 0.5 for s in snr.values()), (case, snr)
            notes.append(f"{case} md{model_dim} id{inter_dim}: snr {snr['x8g4']:.1f} dB, all arms equal")
            original = (n_tokens, model_dim, inter_dim) == (65536, 4096, 4096)
            runs = {n: k.run for n, k in arms.items()}
            if original:
                runs["x8g4 again"] = arms["x8g4"].run
            t = kb.time_kernels(task, case, runs)
            place = {"op": "fused_moe", "n_tokens": n_tokens, "model_dim": model_dim, "inter_dim": inter_dim,
                     "n_experts": 32, "global_experts": 257, "topk": 2, "dtype": "mxfp4",
                     "B_gate_up_MiB": slab, "B_down_MiB": slab / 2}
            over_l2 = slab / 2 > 4
            for other in ("x1g4", "x1g2", "x1g1"):
                points.append(kb.point(place, t["x8g4"], t[other], labels=(NAMES["x8g4"], NAMES[other]),
                                       claim="a" if over_l2 else None, original=False, line=83))
            points.append(kb.point(place, t["x1g1"], t["x8g1"], labels=(NAMES["x1g1"], NAMES["x8g1"]),
                                   claim=None, original=False, line=83))
            if original:
                points.append(kb.point(place, t["x8g4"], t["x8g4 again"], labels=(NAMES["x8g4"], NAMES["x8g4"] + " again"),
                                       control=True, line=83))
    return {"points": points, "notes": notes,
            "finding": "identity XCD order loses to 8 contiguous slices only together with GROUP_M 4; with GROUP_M 1 "
                       "identity order ties or wins (see points)"}
