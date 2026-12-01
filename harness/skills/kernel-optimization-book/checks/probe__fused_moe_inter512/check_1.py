"""Work order probe__fused_moe_inter512 (fused MoE, 513 experts, top-k 11, model dim 4096, inter dim 512, fp4 weights):
"the weights of every routed expert (about 1.7 GB at 256 tokens) are read once per call: the bound is the bytes,
and the best kernel reads 98-102% of it. Confirm it with probes: is 6.5 TB/s the rate these reads reach, and what
do the small launches around the two GEMM stages cost."

Arms (probe kernels in ./probes, see probes/probe_core.py): a DMA-into-LDS read of exactly the routed experts' w1,
w1_scale, w2, w2_scale (one workgroup of 4 waves per expert, or 16 per expert in two launches w1 | w2 as the two
GEMM stages read them), nothing computed; the call's fp4 MFMAs on register operands; an empty kernel of 2052
workgroups launched once or twice; the A/B kernel p4A (two launches, 16x256 expert blocks)."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402

META = {"order": "probe__fused_moe_inter512", "page": "probe", "statements": ["why"]}
HERE = Path(__file__).resolve().parent
MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11"
       "_inter_dim512/657d1f53cca5f5d9.json")
P4A = "/shared/ab_kernels/p4A"
TOKENS = [88, 256]


def run():
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": t} for t in TOKENS]))
    dma = kb.load_dir(HERE / "probes" / "dma")
    launch = kb.load_dir(HERE / "probes" / "launch")
    compute = kb.load_dir(HERE / "probes" / "compute")
    p4a = kb.load_dir(P4A)
    points = []
    for case in task.cases:
        t = int(case.split("n_tokens=")[1].split(",")[0])
        place = {"op": "fused_moe", "n_tokens": t, "model_dim": 4096, "n_experts": 513, "topk": 11, "inter_dim": 512}
        call = task.kernel_call(case)
        E = call["w1"].shape[0]
        used = int(torch.unique(call["topk_ids"]).numel())
        per = sum(call[k].numel() * call[k].element_size() for k in ("w1", "w1_scale", "w2", "w2_scale")) / E
        nbytes = used * per
        snr = kb.accuracy(task, p4a.run, case)["out"]["snr_db"]
        assert snr > 40, f"p4A at {case}: SNR {snr} dB"   # its own SNR here is 45 dB
        runs = {
            "p4A (2 launches, 16x256 expert blocks)": p4a.run,
            "p4A, second label": p4a.run,
            "dma read, 1 workgroup/expert, 1 launch": dma.runner(S=1, aux=2),
            "dma read, 16 workgroups/expert, 2 launches (w1 | w2)": dma.runner(S=16, aux=2, split=True),
            "dma read, 16 workgroups/expert, 1 launch": dma.runner(S=16, aux=2),
            "fp4 MFMAs of the call, register operands": compute.runner(S=4),
            "empty kernel, 2052 workgroups, 1 launch": launch.runner(G=2052),
            "empty kernel, 2052 workgroups, 2 launches": launch.runner(G=2052, kernels=2),
        }
        times = kb.time_arms(task, {k: (lambda r=r: r(**call)) for k, r in runs.items()})
        P, D1, D16s, D16 = ("p4A (2 launches, 16x256 expert blocks)", "dma read, 1 workgroup/expert, 1 launch",
                            "dma read, 16 workgroups/expert, 2 launches (w1 | w2)",
                            "dma read, 16 workgroups/expert, 1 launch")
        best_probe = [min(a, b) for a, b in zip(times[D1], times[D16s])]
        extra = {"routed_experts": used, "bytes": int(nbytes), "p4A_snr_db": round(snr, 1)}
        points.append(kb.point(place, times[P], times["p4A, second label"], labels=(P, "p4A, second label"),
                               control=True, **extra))
        points.append(kb.value(place, [nbytes / us / 1e6 for us in best_probe], unit="TB/s", claimed=6.5,
                               tolerance_pct=3, original=(t == 256),
                               what="read rate of the routed experts' bytes, best of the two dma read probes", **extra))
        points.append(kb.value(place, [100 * nbytes / 6.5e6 / us for us in times[P]], unit="%", claimed=100,
                               tolerance_pct=2, original=(t == 256),
                               what="p4A's attainment of the byte bound at 6.5 TB/s", **extra))
        points.append(kb.point(place, times[D16s], times[P], labels=(D16s, P), claim="tie", **extra))
        points.append(kb.point(place, times[D16], times[D16s], labels=(D16, D16s), claim=None, **extra))
        points.append(kb.point(place, times["fp4 MFMAs of the call, register operands"], times[D1],
                               labels=("fp4 MFMAs of the call, register operands", D1), claim="a", **extra))
        points.append(kb.point(place, times["empty kernel, 2052 workgroups, 1 launch"],
                               times["empty kernel, 2052 workgroups, 2 launches"],
                               labels=("empty kernel, 2052 workgroups, 1 launch",
                                       "empty kernel, 2052 workgroups, 2 launches"), claim="a", **extra))
        points.append(kb.value(place, [b - a for a, b in zip(times[D16], times[D16s])],
                               what="cost of splitting the dma read into the two stages' launches (us)", **extra))
    rates = [p["median"] for p in points if p.get("unit") == "TB/s"]
    return {"points": points,
            "finding": f"the routed experts' weights read at {min(rates):.2f}-{max(rates):.2f} TB/s in the dma "
                       f"probes; p4A's attainment of the 6.5 TB/s bound and the cost of a second launch are in the points"}
