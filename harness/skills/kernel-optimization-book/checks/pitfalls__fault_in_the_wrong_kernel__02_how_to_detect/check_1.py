"""pitfalls/fault_in_the_wrong_kernel.md, section "How to detect".

line 52: "Check that `AMD_SERIALIZE_KERNEL=3` serializes before reading its last launch as the culprit. In the
recorded environment it moved the crash later without lengthening the run (field, E4)."
E4 [2026-09, gfx950, server run with AMD_SERIALIZE_KERNEL=3] the fault came later than without it, and wall time
did not grow.

line 57: "Top-k ids drawn by `torch.topk` on random scores do not repeat within a token ...; ids from
`torch.randint` repeat, which reaches it."  (unmarked)

Ruler: line 52 is a statement about host wall clock, not kernel time. The check builds that ruler: a child process
(serialize_probe.py, beside this file) with AMD_SERIALIZE_KERNEL=3 or 0 times with time.perf_counter (a) the host
time spent inside one launch call of a ~1 ms kernel (torch.cuda._sleep), (b) a run of 20 launches each followed by
1 ms of host work, (c) 20 launches back to back then a sync. Each is done in eager mode and by replaying a CUDA
graph that holds the kernel (as a graph-captured decode step does). The children run one at a time while this
process holds the card (kb.take_gpu + kb.quiet), so the pad and the fill worker are off the GPU.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

HERE = Path(__file__).resolve().parent
META = {"order": "pitfalls__fault_in_the_wrong_kernel__02_how_to_detect",
        "page": "pitfalls/fault_in_the_wrong_kernel.md", "statements": [52, 57]}
ROUNDS = 6
METRICS = ("launch_us", "mixed_us", "gpu_bound_us")
WHAT = {"launch_us": "host time inside one launch call of a 1 ms kernel",
        "mixed_us": "20 launches each followed by 1 ms host work, then sync",
        "gpu_bound_us": "20 launches back to back, then sync"}


def child(serialize):
    env = dict(os.environ)
    env["AMD_SERIALIZE_KERNEL"] = serialize
    proc = subprocess.Popen([sys.executable, str(HERE / "serialize_probe.py")], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, env=env)
    line = proc.stdout.readline()
    assert line.strip() == "ready", line
    return proc


def finish(proc):
    proc.stdin.write("go\n"); proc.stdin.flush()
    out = json.loads(proc.stdout.readline())
    proc.wait(timeout=60)
    return out


def serialize_points():
    kb.take_gpu()
    arms = {"serialize 3": "3", "serialize 0": "0", "serialize 0 (control)": "0"}
    got = {label: [] for label in arms}
    for index in range(ROUNDS):
        order = random.Random(index).sample(list(arms), k=len(arms))
        for label in order:
            proc = child(arms[label])          # init outside the quiet block
            with kb.quiet():
                got[label].append(finish(proc))
    points = []
    for mode in ("eager", "graph"):
        for metric in METRICS:
            key = f"{mode}_{metric}"
            on = [r[key] for r in got["serialize 3"]]
            off = [r[key] for r in got["serialize 0"]]
            ctl = [r[key] for r in got["serialize 0 (control)"]]
            place = {"op": "host_wall_clock", "launch": mode, "metric": metric, "kernel_ms": 1.0, "launches": 20}
            # E4 says wall time did not grow; the page's instruction implies serialization blocks each launch
            claim = "tie" if metric != "launch_us" else None
            points.append(kb.point(place, off, on, labels=("AMD_SERIALIZE_KERNEL unset/0", "AMD_SERIALIZE_KERNEL=3"),
                                   claim=claim, original=(mode == "graph" and metric == "mixed_us"), line=52,
                                   what=WHAT[metric]))
            if metric == "launch_us":
                points.append(kb.value(dict(place, arm="serialize 3"), on, what=WHAT[metric], line=52))
                points.append(kb.value(dict(place, arm="serialize 0"), off, what=WHAT[metric], line=52))
            if mode == "eager" and metric == "mixed_us":
                points.append(kb.point(dict(place, control=True), off, ctl,
                                       labels=("serialize 0", "serialize 0 again"), control=True, line=52))
    return points


def repeat_points():
    """Fraction of tokens whose top-k expert ids contain a repeat, per generator."""
    points = []
    g = torch.Generator(device="cuda")
    for experts, k, tokens in ((256, 8, 4096), (257, 8, 4096), (64, 6, 4096), (128, 8, 64), (8, 2, 4096)):
        place = {"op": "moe_topk_ids", "experts": experts, "topk": k, "tokens": tokens}
        for name in ("torch.topk(randn)", "torch.randint"):
            fracs = []
            for seed in range(8):
                g.manual_seed(seed)
                if name == "torch.randint":
                    ids = torch.randint(0, experts, (tokens, k), device="cuda", generator=g)
                else:
                    ids = torch.topk(torch.randn(tokens, experts, device="cuda", generator=g), k, dim=-1).indices
                s = ids.sort(dim=-1).values
                fracs.append(float((s[:, 1:] == s[:, :-1]).any(dim=-1).float().mean()))
            expected = 0.0
            if name == "torch.randint":
                p = 1.0
                for i in range(k):
                    p *= (experts - i) / experts
                expected = 1.0 - p
            points.append(kb.value(dict(place, generator=name), fracs, what="fraction of tokens with a repeated id",
                                   claimed=expected if expected else None, unit="fraction", line=57))
    # ties in the scores (a padded row of equal scores) still give distinct indices
    s = torch.zeros(64, 256, device="cuda")
    ids = torch.topk(s, 8, dim=-1).indices.sort(dim=-1).values
    points.append(kb.value({"op": "moe_topk_ids", "experts": 256, "topk": 8, "tokens": 64,
                            "generator": "torch.topk(zeros)"},
                           [float((ids[:, 1:] == ids[:, :-1]).any(dim=-1).float().mean())],
                           what="fraction of tokens with a repeated id", unit="fraction", line=57))
    return points


def run():
    points = serialize_points() + repeat_points()
    return {"points": points, "finding": "AMD_SERIALIZE_KERNEL=3 blocks the host for the kernel's duration on an "
            "eager launch (mixed host/GPU run doubles) but not on a CUDA graph replay (launch returns in a few us, "
            "wall time unchanged); topk never repeats ids, randint repeats at 1-prod((E-i)/E)."}
