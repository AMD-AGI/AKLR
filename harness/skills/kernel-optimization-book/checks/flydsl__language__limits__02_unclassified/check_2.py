"""flydsl/language/limits.md, section "Unclassified", line 114 (E21), the effect half:

"... Build `vector.LoadOp(..., alignment=16)` yourself, or `fx.ptr_load` through a pointer type declared 16-byte
aligned. On two fused-MoE C-shuffle epilogues this cut `SQ_LDS_BANK_CONFLICT` 4.2x and 4.9x (field, E21)."
E21: fused MoE SiTUv2 (fp8 activations x MXFP4 weights, top-16, model dim 3584), stage 1 at n_tokens 9397, TP
(896 experts, inter 384) and EP8 (112 of 896 local, inter 3072).

Both places' delivered kernels are here. Arm 'alignment=16' (moe_situv2_align16/) is the TP kernel's own sources
with one change: the three `vector.load_op` reads of staged C in mfma_epilogues.c_shuffle_epilog carry the
fragment's byte size (16 for the f32 x 4 fragment) as alignment (vector.py's load_op gained the keyword). Read:
stage-1 ds_read2_b32 / ds_read_b128 counts of each arm (moe_isa.py, FlyDSL's dumps), outputs against the baseline,
and the time of the whole op at the TP place on AKLR's ruler. The counter itself (SQ_LDS_BANK_CONFLICT, rocprofv3)
is another ruler and is not read: if the two arms' ISA is byte-identical there is no bank-conflict change to read.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__language__limits__02_unclassified", "page": "flydsl/language/limits.md", "statements": [114]}
HERE = Path(__file__).resolve().parent
TP = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_act_quant8_gate_up_interleaved_"
      "model_dim3584_n_experts896_topk16_inter_dim384/cd34c815d08c302d.json")
EP = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_has_expert_mask_act_quant8_gate_up_"
      "interleaved_model_dim3584_n_experts112_topk16_inter_dim3072_global_experts896/14a9bad610d2bc7c.json")
ALIGN = HERE / "moe_situv2_align16"


def isa(T, arm):
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, str(HERE / "moe_isa.py"), T, arm, d], capture_output=True, text=True,
                           timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith("MOEISA ")]
    assert line, p.stderr[-2000:]
    return json.loads(line[0][7:])


def run():
    kb.take_gpu()
    pts, notes = [], []
    for name, T, arms in (("TP 896 experts inter 384", TP, ("delivered", str(ALIGN))), ("EP8 112 local inter 3072", EP, ("delivered",))):
        for arm in arms:
            r = isa(T, arm)
            label = "delivered (load_op, no alignment)" if arm == "delivered" else "alignment=16 on C-shuffle load_op"
            n_tok = int(r["case"].split("=")[1])
            place = {"op": "fused_moe", "n_tokens": n_tok, "place": name, "arm": label}
            pts.append(kb.value(place, [float(sum(k["ds_read2_b32"] for k in r["kernels"].values()))],
                                what="stage-1 ds_read2_b32 (all stage-1 kernels compiled)", unit="count", line=114,
                                original=True, kernels=r["kernels"]))
            pts.append(kb.value(place, [float(sum(k["ds_read_b128"] for k in r["kernels"].values()))],
                                what="stage-1 ds_read_b128", unit="count", line=114, original=True))
            notes.append(f"{name} {label}: snr {r['snr_db']:.1f} dB; " +
                         "; ".join(f"{k[:40]} b32x2 {v['ds_read2_b32']} b128 {v['ds_read_b128']} {v['sha']}"
                                   for k, v in r["kernels"].items()))
    task = kb.Task.of_file(TP)
    case = task.cases[0]
    d, a = kb.load_impl(TP), kb.load_dir(ALIGN)
    for lab, k in (("delivered", d), ("align16", a)):
        acc = kb.accuracy(task, k.run, case)["out"]
        assert acc["snr_db"] >= 25.0, (lab, acc)   # the delivered kernel reads 28.5 dB here
    t = kb.time_kernels(task, case, {"align16": a.run, "delivered": d.run, "delivered_again": d.run})
    n_tok = int(case.split("=")[1])
    place = {"op": "fused_moe", "n_tokens": n_tok, "model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384}
    pts.append(kb.point(place, t["align16"], t["delivered"],
                        labels=("alignment=16 on C-shuffle load_op", "delivered C-shuffle load_op (no alignment)"),
                        claim="a", original=True, line=114))
    pts.append(kb.point(place, t["delivered"], t["delivered_again"],
                        labels=("delivered", "delivered (same arm)"), control=True, line=114))
    notes.append("times us: " + ", ".join(f"{k} {sorted(v)[len(v)//2]:.1f}" for k, v in t.items()))
    return {"points": pts, "finding": " | ".join(notes)}
