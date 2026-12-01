"""moe/grouped_correctness.md, section 9, line 139 (E12):
"Build a gate shape that forces the highest split: (field, E12) only a large-M SNR gate (M ~ 16384, chosen to force
the high-split branch) caught a missing entry; small-M benchmarks did not leave the low splits, and the determinism
gate passed the consistently truncated output."
E12's kernel (tensorwise fp8 grouped wgrad with a runtime split-K, Turbo fork) is not on this machine.

Measured on a model kept beside this check (wgrad_split.py, Triton): grouped bf16 wgrad dW[g] = X[g]^T dY[g], token
split chosen on the device, splits = min(8, next_pow2(ceil(M_g/2048))), chunk from a reciprocal table. Arms: the full
table; the table lacking 1/8 (0 there); the table lacking 1/8 with 1/16 or 1/4 in its place (a wrong fallback that
truncates half / one that over-covers). Axis: tokens per group M_g against the policy's split thresholds
(2048/4096/8192), total tokens, routing skew. Gates per place: SNR against fp32 torch, and two calls bitwise equal.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wgrad_split as w  # noqa: E402

META = {"order": "moe__grouped_correctness__09_9_runtime_splits_cover_every_split_the_p",
        "page": "moe/grouped_correctness.md", "statements": [139]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
H = I = 512
PLACES = {  # name: tokens per group
    "small bench, 8 x 512": [512] * 8,
    "8 x 2048": [2048] * 8,
    "8 x 8192 (4 splits, 65536 tokens)": [8192] * 8,
    "8 x 8193 (just over the 8-split threshold)": [8193] * 8,
    "2 x 16384 (the E12 gate)": [16384] * 2,
    "skewed, one group of 9000 (9700 tokens)": [100, 9000, 300, 300],
    "64 x 256 (many experts, few routes)": [256] * 64,
}


def run():
    import torch
    kb.take_gpu()
    torch.manual_seed(0)
    full = w.tables()["full"]
    arms = {"full table": full}
    for name, entry in (("table missing 1/8 (0)", 0.0), ("table missing 1/8, 1/16 in its place", 1 / 16),
                        ("table missing 1/8, 1/4 in its place", 0.25)):
        t = full.clone()
        t[8] = entry
        arms[name] = t
    points = []
    for label, sizes in PLACES.items():
        G = len(sizes)
        x = torch.randn(sum(sizes), H, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn(sum(sizes), I, device="cuda", dtype=torch.bfloat16)
        offs = torch.tensor([0] + torch.tensor(sizes).cumsum(0).tolist(), dtype=torch.int32, device="cuda")
        ref = w.reference(x, dy, sizes)
        place = {"op": "moe_grouped_wgrad", "groups": G, "max_tokens_per_group": max(sizes),
                 "tokens": sum(sizes), "h": H, "i": I, "routing": label}
        for arm, table in arms.items():
            with kb.quiet():
                o1 = w.wgrad(x, dy, offs, table, G, H, I)
                o2 = w.wgrad(x, dy, offs, table, G, H, I)
                torch.cuda.synchronize()
            points.append(kb.value({**place, "arm": arm}, [w.snr_db(o1, ref)], what="SNR dB vs fp32", unit="dB",
                                   line=139))
            points.append(kb.value({**place, "arm": arm}, [float(torch.equal(o1, o2))],
                                   what="determinism gate: 2 calls bitwise equal (1=pass)", unit="flag", line=139))
        del x, dy, ref
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    sizes = [2048] * 8
    x = torch.randn(sum(sizes), H, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(sum(sizes), I, device="cuda", dtype=torch.bfloat16)
    offs = torch.tensor([0] + torch.tensor(sizes).cumsum(0).tolist(), dtype=torch.int32, device="cuda")
    f = lambda: w.wgrad(x, dy, offs, full, 8, H, I)  # noqa: E731
    t = kb.time_arms(task, {"x": f, "y": f})
    points.append(kb.point({"op": "moe_grouped_wgrad", "groups": 8, "max_tokens_per_group": 2048, "h": H, "i": I},
                           t["x"], t["y"], labels=("grouped wgrad, full table", "grouped wgrad, full table (same)"),
                           control=True, line=139))
    return {"points": points, "finding": "a table missing the top split passes every SNR gate whose groups stay "
            "under the policy's top threshold (here 8192 tokens per group, whatever the total) and fails "
            "(SNR ~0 dB) as soon as one group crosses it; the determinism gate passes at every place"}
