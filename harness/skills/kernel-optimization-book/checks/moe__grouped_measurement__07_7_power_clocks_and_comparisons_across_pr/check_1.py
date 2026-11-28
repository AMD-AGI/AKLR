"""moe/grouped_measurement.md §7, line 166 (evidence E19, E22):

"Read power per pass before ranking cycle-saving levers. At >=99% of board power, part of a cycle saving is lost to
a lower clock (../gemm/attribution.md §4, whose 20% conversion case was the skewed worst cell of a grouped MXFP8 NT
kernel (field, E19)). (field, E22) Variable-K wgrad is no exception: a tensorwise-fp8 variable-K wgrad at gpt-oss
shapes (Triton and torch._scaled_grouped_mm, 1.4-1.7 PF/s) sat at the 1400 W cap with sclk at 1.89-2.0 GHz, so
cycle savings there are partly handed back as clock. Prefer levers that remove bytes or requests on capped passes
and skewed cells."

The statement is about a sustained-load ruler (a pass of back-to-back launches, power and sclk from sysfs), not
AKLR's flushed single-call graph ruler, so this check builds that ruler: inside one kb.quiet() block per segment
(pad stopped, card held), an arm is launched back to back for SEG seconds, in batches of 8 calls closed by a
synchronize; time per call is the batch's wall time / 8; power1_input, freq1_input (sclk) and temp2_input of the card's hwmon
are sampled every 20 ms by a thread. Each place starts with one unrecorded preheat segment; the first WARM seconds of every segment are dropped; the steady window's medians are one
reading. Arms alternate (A B A B A B), so segment i of A and of B are a pair.

Arms (both exist in torch 2.11 here): tensorwise fp8 variable-K wgrad = torch._scaled_grouped_mm with
2D x 2D operands and offs over K (per-group scales expanded to rows), and the same wgrad in bf16 = torch._grouped_mm.
The fp8 arm is the E22 kernel; fp8 vs bf16 is the "cycle saving" whose conversion to wall time is measured:
cycles per call = time x sclk, share reaching wall = (1 - t_a/t_b) / (1 - c_a/c_b).
"""
import os
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__07_7_power_clocks_and_comparisons_across_pr",
        "page": "moe/grouped_measurement.md", "statements": [166]}

SEG, WARM, BATCH, PAIRS = 7.0, 3.0, 8, 3
LINE = 166


def _hwmon():
    for d in sorted(Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*")):
        if (d / "power1_input").exists() and (d / "freq1_input").exists():
            return d
    raise RuntimeError("no hwmon with power1_input and freq1_input")


def _segment(torch, fn, hw):
    samples, stop = [], threading.Event()

    def sampler():
        p, f, c = hw / "power1_input", hw / "freq1_input", hw / "temp2_input"
        while not stop.is_set():
            samples.append((time.perf_counter(), int(p.read_text()) / 1e6, int(f.read_text()) / 1e6,
                            int(c.read_text()) / 1e3))
            time.sleep(0.02)

    calls = []
    with kb.quiet(timeout=60):
        th = threading.Thread(target=sampler, daemon=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        th.start()
        while True:
            s = time.perf_counter()
            for _ in range(BATCH):
                fn()
            torch.cuda.synchronize()
            e = time.perf_counter()
            calls.append((e, (e - s) / BATCH * 1e6))
            if e - t0 > SEG:
                break
        stop.set()
        th.join()
    steady = [us for t, us in calls if t - t0 > WARM]
    win = [(w, f, c) for t, w, f, c in samples if t - t0 > WARM]
    return (statistics.median(steady), statistics.median(x[0] for x in win), statistics.median(x[1] for x in win),
            statistics.median(x[2] for x in win))


def _wgrad(torch, G, T, N, K):
    """dW[g] (N x K) = dY_g^T (N x T) @ X_g (T x K): K-dim of the GEMM is the group's tokens (variable K)."""
    f8 = torch.float8_e4m3fn
    dyt = torch.randn(N, G * T, device="cuda").to(f8)               # row-major N x (G T)
    x = torch.randn(K, G * T, device="cuda").to(f8).t()             # (G T) x K, column-major
    sa = torch.ones(N * G, device="cuda")
    sb = torch.ones(K * G, device="cuda")
    offs = torch.arange(1, G + 1, device="cuda", dtype=torch.int32) * T
    dyt16, x16 = dyt.to(torch.bfloat16), x.to(torch.bfloat16)
    fp8 = lambda: torch._scaled_grouped_mm(dyt, x, sa, sb, offs=offs, out_dtype=torch.bfloat16)
    bf16 = lambda: torch._grouped_mm(dyt16, x16, offs=offs)
    # outputs: group 0 against an fp32 reference of the same (fp8-rounded) operands
    ref = dyt[:, :T].float() @ x[:T].float()
    for name, f in (("fp8", fp8), ("bf16", bf16)):
        o = f()[0].float()
        err = ((o - ref).norm() / ref.norm()).item()
        if not err < 1e-2:
            raise RuntimeError(f"{name} wgrad off: rel err {err}")
    return fp8, bf16


def run():
    import torch
    kb.take_gpu()
    hw = _hwmon()
    cap = int((hw / "power1_cap").read_text()) / 1e6
    points = []
    # (place, original): gate_up wgrad of gpt-oss-20b (hidden 2880, 2 x 2880 gate_up), 32 experts, 4096 tokens each
    places = [(dict(G=32, T=4096, N=5760, K=2880, proj="gate_up"), True),
              (dict(G=32, T=4096, N=2880, K=2880, proj="down"), False),
              (dict(G=32, T=1024, N=5760, K=2880, proj="gate_up"), False),
              (dict(G=32, T=256, N=5760, K=2880, proj="gate_up"), False),
              (dict(G=8, T=256, N=2880, K=2880, proj="down"), False)]
    for shape, original in places:
        fp8, bf16 = _wgrad(torch, shape["G"], shape["T"], shape["N"], shape["K"])
        flop = 2.0 * shape["G"] * shape["T"] * shape["N"] * shape["K"]
        arms = {"fp8": fp8, "bf16": bf16}
        if original:
            arms["fp8_again"] = fp8
        _segment(torch, fp8, hw)  # preheat: the first segment of a place starts from the pad's power state
        r = {k: [] for k in arms}
        for i in range(PAIRS):
            order = list(arms) if i % 2 == 0 else list(reversed(arms))
            for k in order:
                r[k].append(_segment(torch, arms[k], hw))
        place = {"op": "moe_grouped_wgrad_variable_k", **shape, "ruler": "sustained 6 s pass, sysfs power/sclk",
                 "cap_w": cap}
        us = {k: [x[0] for x in v] for k, v in r.items()}
        watts = {k: [x[1] for x in v] for k, v in r.items()}
        mhz = {k: [x[2] for x in v] for k, v in r.items()}
        temp = {k: [x[3] for x in v] for k, v in r.items()}
        for k in ("fp8", "bf16"):
            pl = {**place, "arm": f"{k} torch grouped_mm"}
            points.append(kb.value(pl, watts[k], what="board power, W", unit="W",
                                   claimed=1392.0 if (original and k == "fp8") else None, original=original, line=LINE))
            points.append(kb.value(pl, mhz[k], what="sclk, MHz", unit="MHz",
                                   claimed=1999.0 if (original and k == "fp8") else None, original=original, line=LINE))
            points.append(kb.value(pl, temp[k], what="temp2 (junction), C", unit="C", original=original, line=LINE))
            points.append(kb.value(pl, [flop / u / 1e6 for u in us[k]], what="throughput, TF/s", unit="TF/s",
                                   claimed=1411.1 if (original and k == "fp8") else None, original=original, line=LINE))
        points.append(kb.point(place, us["fp8"], us["bf16"], labels=("tensorwise fp8 _scaled_grouped_mm",
                                                                     "bf16 _grouped_mm"),
                               claim="a", original=original, line=LINE))
        # cycles per call = us x MHz; share of the fp8 cycle saving that reaches the wall
        share = []
        for i in range(PAIRS):
            rw = us["fp8"][i] / us["bf16"][i]
            rc = rw * mhz["fp8"][i] / mhz["bf16"][i]
            share.append((1 - rw) / (1 - rc) if abs(1 - rc) > 1e-3 else float("nan"))
        points.append(kb.value(place, share, what="share of the fp8 cycle saving reaching wall time (fp8 vs bf16)",
                               unit="ratio", original=original, line=LINE))
        if original:
            points.append(kb.point(place, us["fp8"], us["fp8_again"], labels=("tensorwise fp8 _scaled_grouped_mm",
                                                                             "same, second label"),
                                   control=True, original=original, line=LINE))
        del fp8, bf16, arms
        torch.cuda.empty_cache()
    return {"points": points,
            "finding": "sustained-pass board power, sclk and TF/s of variable-K fp8 and bf16 wgrad, and the share "
                       "of the fp8 cycle saving that reaches wall time"}
