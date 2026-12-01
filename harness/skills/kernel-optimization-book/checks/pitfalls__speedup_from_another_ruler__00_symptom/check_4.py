"""pitfalls/speedup_from_another_ruler.md, Symptom, lines 20 and 26 (E3, with E1/E2): "The descriptions give one
number per kernel, 1.0377x to 1.7498x; the lower-bound speedups of the 15 kernels' sizes run from 0.807x to 5.400x."
The description's ruler (AgentKernelArena) is not on this machine. This check measures how much two of the ways
another ruler can differ move the per-size speedup, on the same device code and the same baseline:
  * cache state: AKLR's graph timer as it is (1 GiB read flushing L2 and MALL before every call) against the same
    timer with that flush made a no-op (aklr.core.utils.testing.flush_l2_cache patched inside this process), so
    every call finds b and the scales warm in L2/MALL, as a graph replayed over one set of buffers does;
  * baseline call: for the row-major a_scale kernel, AKLR's baseline relays a_scale in the timed call
    (a_scale.T.contiguous().T); the other arm calls aiter's gemm_a8w8_blockscale_bpreshuffle on a_scale relaid
    beforehand, outside the timed call."""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__speedup_from_another_ruler__00_symptom", "page": "pitfalls/speedup_from_another_ruler.md",
        "statements": [20, 26]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl"
KERNELS = [
    ("b preshuffled, a_scale row-major", 512, 4096,
     GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_row_major_a_scale_n512_k4096/28f1ec94b60ce6b4.json", [1, 32, 256, 4096]),
    ("b preshuffled", 4096, 1024, GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k1024/ad38f325b185a922.json",
     [1, 128, 4096]),
    ("b preshuffled", 4096, 512, GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k512/a3a340bda94329c4.json",
     [1, 2048]),
]
BASE = "aiter gemm_a8w8_blockscale_bpreshuffle (AKLR baseline call)"
PRE = "aiter gemm_a8w8_blockscale_bpreshuffle, a_scale relaid before the timed call"


def run():
    import torch
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle

    import aklr.core.utils.testing as testing

    flush = testing.flush_l2_cache
    points, lines = [], []
    for layout, n, k, path, sizes in KERNELS:
        task = kb.Task(kb.schema_text(path, workloads=[{"m": m} for m in sizes]))
        kernel = kb.load_impl(path)
        label = f"delivered FlyDSL blockscale GEMM ({layout})"
        row_major = "row-major" in layout
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            kcall, bcall = task.kernel_call(case), task.api_call(case)
            arms = {label: lambda: kernel.run(**kcall),
                    BASE: lambda: task.contract.baseline.baseline(**bcall)}
            acc = kb.accuracy(task, kernel.run, case)
            snr = min(v.get("snr_db", -1e9) for v in acc.values())
            assert snr > 30, acc
            if row_major:
                pcall = task.api_call(case)
                relaid = pcall["a_scale"].T.contiguous().T
                pout = torch.empty_like(task.contract.baseline.baseline(**pcall)["out"])
                arms[PRE] = lambda: gemm_a8w8_blockscale_bpreshuffle(pcall["a"], pcall["b"], relaid, pcall["b_scale"],
                                                                     dtype=pcall.get("out_dtype"), out=pout)
                arms[PRE]()
                ref = task.contract.baseline.baseline(**pcall)["out"].double()
                err = (pout.double() - ref).abs().max().item()
                assert err == 0.0, f"pre-relaid baseline differs from the baseline: {err}"
            if m == sizes[0] and row_major:
                arms[label + " (again)"] = arms[label]
            for ruler in ("flushed", "warm"):
                testing.flush_l2_cache = flush if ruler == "flushed" else (lambda: None)
                try:
                    t = kb.time_arms(task, arms, rounds=16)
                finally:
                    testing.flush_l2_cache = flush
                t = {name: kb._at_case(v, case) for name, v in t.items()}
                place = {"op": "gemm_a8w8_blockwise_scaled", "layout": layout, "n": n, "k": k, "m": m,
                         "ruler": "AKLR graph timer, flush before each call" if ruler == "flushed"
                         else "AKLR graph timer, flush removed (warm L2/MALL)"}
                pt = kb.point(place, t[label], t[BASE], labels=(label, BASE), line=26, snr_db=snr)
                points.append(pt)
                lines.append(f"{n}x{k} m={m} {ruler}: {pt['ratio']:.3f}")
                if row_major:
                    pp = kb.point(place, t[label], t[PRE], labels=(label, PRE), line=26)
                    points.append(pp)
                    lines.append(f"{n}x{k} m={m} {ruler} pre-relaid: {pp['ratio']:.3f}")
                    if label + " (again)" in t and ruler == "flushed":
                        points.append(kb.point(place, t[label], t[label + " (again)"],
                                               labels=(label, label + " (again)"), control=True, line=26))
    return {"points": points, "finding": "speedup (baseline/kernel) per place and ruler: " + "; ".join(lines)}
