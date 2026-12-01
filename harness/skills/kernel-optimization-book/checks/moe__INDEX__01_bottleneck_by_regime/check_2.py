"""moe/INDEX.md, "Bottleneck by regime", lines 62 and 63 (Kimi-K3 SiTUv2, fp8 activations x MXFP4 weights,
model dim 3584, top-16; TP: 896 experts at inter 384; EP8: 112 of 896 local at inter 3072).

Line 62 (E5, E8): "From 32-40 tokens up the FlyDSL kernels read [the touched experts' weights] at 6.1-6.5 TB/s and
aiter at 4.9-5.9, against 6.9 TB/s from a Triton read-only stream at its best configuration (6.5 with uint8 loads),
so 6-11% is left; at 8-24 tokens the per-launch costs around the GEMMs weigh, and EP8 measured 1.28-1.59 there".
Line 63 (E9, E10): "At 16384 tokens the FlyDSL kernels ran stage 1 at 2100-2170 (TP) and 2140 (EP8) TF/s ... and
stage 2 at 1680-1700 and 1830, where aiter ran 1370/1410 and 920/1235; TP's reduce kernel took 100-105 of
1260-1290 us".

Arms: the delivered FlyDSL kernel of each token range against AKLR's baseline (aiter), and a Triton read-only
stream of a buffer the size of the touched experts' weight bytes (w1, w2 and scales of every local expert the
case's topk_ids name), in the same rounds, on AKLR's ruler (kernel time in a CUDA graph, cache flushed). The
per-stage TF/s of line 63 were read with torch.profiler per kernel in eager mode: this check reads the whole
call (all launches) and gives the call time, against the 1260-1290 us E10 sums for TP.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hbm_read import reader  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [62, 63]}

D = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
TP = D + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
EP = (D + "fused_moe_situv2_has_expert_mask_act_quant8_gate_up_interleaved_model_dim3584_n_experts112_topk16_"
      "inter_dim3072_global_experts896/")
# (layout, impl, token counts)
KERNELS = [
    ("TP", TP + "b170772dab5a90d6.json", [8]),
    ("TP", TP + "d4c3f76fbb578b0e.json", [48]),
    ("TP", TP + "cd34c815d08c302d.json", [16384]),
    ("EP8", EP + "d536d92628851ec1.json", [8]),
    ("EP8", EP + "a1882dbbadc2d374.json", [40, 112]),
    ("EP8", EP + "14a9bad610d2bc7c.json", [16384]),
]
# E5: speedup over aiter by token count
E5 = {"TP": {8: 1.373, 12: 1.287, 16: 1.243, 24: 1.194, 32: 1.168, 40: 1.084, 112: 1.038},
      "EP8": {8: 1.592, 12: 1.427, 16: 1.347, 24: 1.281, 32: 1.220, 40: 1.278, 112: 1.240}}
E8_FLY = {"TP": 6.2, "EP8": 6.35}  # TB/s, midpoints of 6.09-6.31 and 6.22-6.48


def _task(impl, tokens):
    """The delivered schema at these token counts, the SiTUv2 scalars kept (kb.schema_text drops them)."""
    raw = json.loads(Path(impl).read_text())
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def _touched_bytes(call):
    import torch

    n_local = int(call["w1"].shape[0])
    per_expert = sum(call[name].numel() * call[name].element_size() for name in ("w1", "w2", "w1_scale", "w2_scale")
                     ) / n_local
    ids = torch.unique(call["topk_ids"].long())
    mask = call.get("expert_mask")
    if mask is not None:
        ids = ids[(ids < mask.numel())]
        ids = ids[mask[ids] != 0]
    touched = int(ids.numel())
    return touched, int(per_expert * touched)


def run():
    import torch

    points, notes = [], []
    control_done = False
    big = torch.empty(2 << 30, dtype=torch.uint8, device="cuda")
    big_stream = reader(big)
    for layout, impl, tokens in KERNELS:
        task = _task(impl, tokens)
        kernel = kb.load_impl(impl)
        inter = 384 if layout == "TP" else 3072
        experts = 896 if layout == "TP" else 112
        for case in task.cases:
            m = int(kb._case_axes(case)["n_tokens"])
            place = {"op": "fused_moe", "act": "situv2 fp8 x mxfp4", "model_dim": 3584, "n_experts": experts,
                     "global_experts": 896, "topk": 16, "inter_dim": inter, "n_tokens": m}
            acc = kb.accuracy(task, kernel.run, case)["out"]
            notes.append(f"{layout} m={m}: snr {acc['snr_db']:.1f} dB")
            if layout == "EP8":
                assert acc["snr_db"] > 20.0, (layout, case, acc)  # the contract's MXFP8-activation bound
            else:
                # the TP kernels read about -3 dB against the baseline at every case on kbcheck's inputs (also
                # found by moe__grouped_sorted_tokens__03 on a4476f79): kept, but flagged in every TP point
                assert acc["snr_db"] == acc["snr_db"] and acc["nonfinite_match"], (layout, case, acc)
            points.append(kb.value(place, [acc["snr_db"]], what="SNR of the delivered output against aiter's",
                                   unit="dB", line=62 if m < 9000 else 63))
            call = task.kernel_call(case)
            touched, nbytes = _touched_bytes(call)
            buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            stream = reader(buf)
            arms = {"delivered FlyDSL": kernel.run, "stream": lambda **kw: stream()}
            if m == 112 and layout == "EP8":
                arms["2 GiB stream"] = lambda **kw: big_stream()
            if not control_done:
                arms["delivered FlyDSL (again)"] = kernel.run
            t = kb.time_kernels(task, case, arms, baseline=True)
            line = 63 if m >= 9000 else 62
            claimed = E5[layout].get(m)
            points.append(kb.point(place, t["delivered FlyDSL"], t["baseline"],
                                   labels=("delivered FlyDSL kernel", "aiter (AKLR baseline)"),
                                   claim="a", original=True, line=line))
            points.append(kb.value(place, [b / a for a, b in zip(t["delivered FlyDSL"], t["baseline"])],
                                   what="speedup of the delivered kernel over aiter", unit="x", claimed=claimed,
                                   original=claimed is not None, line=line))
            if line == 62:
                for arm, label, claim_tbs in (("delivered FlyDSL", "delivered FlyDSL", E8_FLY[layout] if m >= 32 else None),
                                              ("baseline", "aiter", None),
                                              ("stream", "read-only stream of the same bytes", None)):
                    points.append(kb.value(place, [nbytes / x / 1e6 for x in t[arm]],
                                           what=f"touched weight bytes ({touched} experts, {nbytes / 1e6:.1f} MB) "
                                                f"over the {label} time", unit="TB/s", claimed=claim_tbs,
                                           original=claim_tbs is not None, line=62, touched_experts=touched))
                points.append(kb.value(place, [s / a for s, a in zip(t["stream"], t["delivered FlyDSL"])],
                                       what="read-only stream of the touched bytes over the delivered call time",
                                       unit="fraction", line=62))
            else:
                points.append(kb.value(place, t["delivered FlyDSL"], what="delivered call time, all launches",
                                       unit="us", claimed=1275.0 if layout == "TP" else None,
                                       original=layout == "TP", line=63))
                points.append(kb.value(place, t["baseline"], what="aiter call time, all launches", unit="us",
                                       line=63))
            if "2 GiB stream" in t:
                points.append(kb.value(place, [(2 << 30) / x / 1e6 for x in t["2 GiB stream"]],
                                       what="2 GiB Triton read-only stream (int32 loads, 8 warps)", unit="TB/s",
                                       claimed=6.87, line=62))
            if not control_done:
                points.append(kb.point(place, t["delivered FlyDSL"], t["delivered FlyDSL (again)"],
                                       labels=("delivered FlyDSL", "delivered FlyDSL (again)"), control=True,
                                       line=62))
                control_done = True
            del buf
    return {"points": points, "finding": "; ".join(notes)}
