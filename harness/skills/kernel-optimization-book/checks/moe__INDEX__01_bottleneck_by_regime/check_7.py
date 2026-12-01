"""moe/INDEX.md, "Bottleneck by regime", line 64 (E4): "m 64-4096 with 33 local experts ... One run of 2026-10 ...
read 1.030-1.609 over aiter at every m from 64". check_1 re-reads m 64, 512, 4096; this check the other E4 token
counts: 128, 256, 1024, 2048. Arms: the delivered kernel fa7e6f02 against AKLR's baseline (aiter), AKLR's ruler.
"""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [64]}
IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
        "topk9_inter_dim2048/fa7e6f02d24a4982.json")
E4 = {128: 1.147, 256: 1.109, 1024: 1.609, 2048: 1.081}


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": t} for t in E4]))
    kernel = kb.load_impl(IMPL)
    first = True
    for case in task.cases:
        m = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "model_dim": 6144, "n_experts": 33, "topk": 9, "inter_dim": 2048, "n_tokens": m}
        acc = kb.accuracy(task, kernel.run, case)["out"]
        assert acc["snr_db"] > 10.0, (case, acc)
        notes.append(f"m={m}: snr {acc['snr_db']:.1f} dB")
        arms = {"delivered FlyDSL": kernel.run}
        if first:
            arms["delivered FlyDSL (again)"] = kernel.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        points.append(kb.point(place, t["delivered FlyDSL"], t["baseline"],
                               labels=("delivered FlyDSL kernel", "aiter (AKLR baseline)"), claim="a", original=True,
                               line=64))
        points.append(kb.value(place, [b / a for a, b in zip(t["delivered FlyDSL"], t["baseline"])],
                               what="speedup of the delivered kernel over aiter", unit="x", claimed=E4[m],
                               original=True, line=64))
        if first:
            points.append(kb.point(place, t["delivered FlyDSL"], t["delivered FlyDSL (again)"],
                                   labels=("delivered FlyDSL", "delivered FlyDSL (again)"), control=True, line=64))
            first = False
    return {"points": points, "finding": "; ".join(notes)}
