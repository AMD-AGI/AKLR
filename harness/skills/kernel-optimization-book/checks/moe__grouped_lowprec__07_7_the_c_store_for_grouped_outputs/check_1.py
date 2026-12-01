"""Cache-policy bits on the C store of a grouped MX kernel (moe/grouped_lowprec.md §7, lines 167-177).

  167 "*(field, E21)* 2-byte scalar stores with `sc0` (aux = 1): 8 of 8 MXFP8 NT cells 0.2-1.7% slower."
  170 "*(field, E23)* Whole-row folded stores (16 lanes x 8 B fill a 128 B line) with `nt` at G=32 thin groups:
       wgrad +2.1-2.4%, NT +0.88 points ... *(field, E39)* on the NT kernel it paid from G = 2 to 32 ...
       measure `nt` per kernel, NT and wgrad separately, rather than choosing it by G."
  157 "**The store is bytes, not VALU.** *(field, E19)* MXFP4 grouped NT: deleting the C-store epilogue saved 61%
       of the per-tile fixed cost ..." (only the store-deletion half is measured here)
  176 "*(field, E24)* `sc1` alone or added to `nt` cost 4-5% on six wgrad cells."
  177 "E8M0 scale stores are never non-temporal (`../gemm/epilogue.md` §5)."

The evidence is Primus-Turbo's MXFP4 grouped training GEMM, which is not on this machine. The relation (which
cache bits on a grouped MX kernel's C store pay) is measured here on the delivered SiTUv2 fused MoE with MXFP4
weights and MXFP8 activations (cd34c815: two grouped MX GEMMs over 896 experts, top-16, model dim 3584, inter 384),
whose two C stores carry `nt` as delivered:
  - stage 1 (gate/up GEMM + SiTUv2 + MXFP8 quant): `global_store_dwordx2 nt`, 8 B of fp8 per lane;
  - stage 2 (down GEMM, n_tokens > 1024: each route row written as MXFP8 for a reduction launch):
    `buffer_store_dwordx4 nt`, 16 B of fp8 per lane (whole rows), its E8M0 scales `buffer_store_dword` (no bit).
Variants (one bit changed each, under this folder; the final ISA was read to confirm each bit, outputs are
bit-identical to the delivered kernel's):
  s2_nostore (ablation for line 157: the stage-2 route and scale global stores deleted, every MFMA, conversion
  and LDS write kept, as the final ISA shows: 48 v_mfma, 66 v_cvt, 6 ds_write in both; output wrong, timed only),
  moe_c_nt (delivered copy), s1_temporal (stage-1 C store without nt), s2_temporal / s2_sc0 / s2_sc1 / s2_nt_sc1
  (stage-2 route C store with aux 0 / 1 / 16 / 18 instead of 2), scale_nt (stage-2 E8M0 scale store with nt).
The ruler is the whole op's call (sort, quant, stage 1, stage 2, reduction) as AKLR times it, cache flushed.
At n_tokens <= 1024 the kernel's stage 2 is the bf16-atomic form, which the stage-2 variants do not change: only
the stage-1 arm is read there.
"""
import json
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__07_7_the_c_store_for_grouped_outputs", "page": "moe/grouped_lowprec.md",
        "statements": [157, 167, 170, 176, 177]}

HERE = os.path.dirname(os.path.abspath(__file__))
T = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_act_quant8_gate_up_interleaved_"
     "model_dim3584_n_experts896_topk16_inter_dim384/cd34c815d08c302d.json")
TOKENS = [256, 1024, 2048, 4096, 9397, 16384, 32768]
SHAPE = {"model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384}


def moe_task(tokens):
    """kb.schema_text drops a workload's scalars; this op needs beta / linear_beta (the template's values)."""
    raw = json.loads(open(T).read())
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def run():
    task = moe_task(TOKENS)
    names = ["moe_c_nt", "s1_temporal", "s2_temporal", "s2_sc0", "s2_sc1", "s2_nt_sc1", "scale_nt", "s2_nostore"]
    k = {n: kb.load_dir(os.path.join(HERE, n)) for n in names}
    points, acc = [], {}
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        reduce_path = t > 1024
        arms = names if reduce_path else ["moe_c_nt", "s1_temporal"]
        ref = None
        for n in arms:
            if n == "s2_nostore":
                continue  # an ablation: its output is wrong by construction, timed only
            a = kb.accuracy(task, k[n].run, case)["out"]
            acc[f"{t}:{n}"] = round(a["snr_db"], 3)
            ref = a["snr_db"] if ref is None else ref
            assert abs(a["snr_db"] - ref) < 0.05 and a["nonfinite_match"], (case, n, a)
        runs = {n: k[n].run for n in arms}
        runs["moe_c_nt_again"] = k["moe_c_nt"].run
        times = kb.time_kernels(task, case, runs)
        P = lambda store: {"op": "fused_moe", "n_tokens": t, **SHAPE, "store": store}
        nt = times["moe_c_nt"]
        points.append(kb.point(P("control"), nt, times["moe_c_nt_again"],
                               labels=("delivered, nt C stores", "same kernel again"), control=True, line=170))
        points.append(kb.point(P("stage-1 C store, 8 B/lane fp8"), nt, times["s1_temporal"],
                               labels=("stage-1 C store nt", "stage-1 C store no cache bit"),
                               claim="a", line=170))
        if not reduce_path:
            continue
        points.append(kb.point(P("stage-2 route C store, 16 B/lane fp8 whole rows"), nt, times["s2_temporal"],
                               labels=("stage-2 C store nt", "stage-2 C store no cache bit"), claim="a", line=170))
        points.append(kb.point(P("stage-2 route C store, 16 B/lane fp8 whole rows"), times["s2_temporal"],
                               times["s2_sc0"], labels=("stage-2 C store no cache bit", "stage-2 C store sc0"),
                               claim="a", line=167))
        points.append(kb.point(P("stage-2 route C store, 16 B/lane fp8 whole rows"), nt, times["s2_sc1"],
                               labels=("stage-2 C store nt", "stage-2 C store sc1"), claim="a", line=176))
        points.append(kb.point(P("stage-2 route C store, 16 B/lane fp8 whole rows"), nt, times["s2_nt_sc1"],
                               labels=("stage-2 C store nt", "stage-2 C store nt sc1"), claim="a", line=176))
        points.append(kb.point(P("stage-2 E8M0 scale store, 4 B/lane"), nt, times["scale_nt"],
                               labels=("E8M0 scale store no cache bit", "E8M0 scale store nt"),
                               claim="a", line=177))
        points.append(kb.point(P("stage-2 route C store, 16 B/lane fp8 whole rows"), times["s2_nostore"], nt,
                               labels=("stage-2 global stores deleted (ablation)", "stage-2 C store nt"),
                               claim="a", line=157))
    gaps = {f"{p['place']['n_tokens']}:{p['labels'][1]}": round(p["gap_pct"], 2) for p in points}
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "gap of each one-bit variant against the delivered nt C stores (positive: variant slower): "
                       + json.dumps(gaps)}
