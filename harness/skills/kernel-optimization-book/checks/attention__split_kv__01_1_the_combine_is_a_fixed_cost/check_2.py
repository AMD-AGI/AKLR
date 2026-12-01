"""attention/split_kv.md, section 1 "The combine is a fixed cost", lines 59 and 52 (second half).

Line 59 (E4): "Too few combine workgroups: split the value dimension into disjoint column slices (bit-identical).
Gains fell monotonically with the unsliced CTA count (-9.7% at 224, -3.7% at 512, -0.6% at 1536) and never
changed sign. Each slice recomputes the split weights from the LSE column, so more slices lose where that
recomputation is scalar."
Line 52 (E58): "In a standalone combine reducing the LSE column first (two-pass weights), one wave was level with or
faster than 512 lanes doing the same, and at 96 heads and 32 partials took 19% less time than the 512-lane
online merge."

E4's FlyDSL combine (behind its producer) is not on this machine; the relation is measured on a standalone
Triton combine (combine.py): one program per (row-head) x column slice, D 512, bf16 partials, fp32 LSE, outputs
checked against a float64-free torch reference (SNR >= 40 dB, bf16 output). Places: unsliced CTA count
(rows x heads) 96 / 224 / 512 / 1536 / 6144 at 16 partials, and 224 / 1536 at 4 and 32 partials."""
import os, sys
sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kbcheck as kb
import torch
import combine as cb

META = {"order": "attention__split_kv__01_1_the_combine_is_a_fixed_cost", "page": "attention/split_kv.md",
        "statements": [59, 52]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SLICE_PLACES = [(96, 16), (224, 16), (512, 16), (1536, 16), (6144, 16), (224, 4), (224, 32), (1536, 32)]
WAVE_PLACES = [(16, 32), (96, 32), (96, 4), (128, 16), (96 * 16, 32)]   # (row-heads, partials)


def _checked(o, l, out, **kw):
    fn = cb.arm(o, l, out, **kw)
    fn(); torch.cuda.synchronize()
    s = cb.snr(out, cb.reference(o, l))
    assert s >= 40.0, (kw, s)
    return fn


def run():
    task = kb.Task.of_file(CLOCK)
    points, notes = [], []
    for ctas, P in SLICE_PLACES:
        o, l, out = cb.make(ctas, P)
        arms = {f"s{s}": _checked(o, l, out, slices=s, warps=1, merge="twopass") for s in (1, 2, 4, 8)}
        if (ctas, P) == (224, 16):
            arms["s1_again"] = arms["s1"]
        t = kb.time_arms(task, arms)
        place = {"op": "split_kv_combine", "unsliced_ctas": ctas, "partials": P, "D": 512, "lanes": 64,
                 "merge": "two-pass", "kernel": "Triton standalone"}
        for s in (2, 4, 8):
            points.append(kb.point(dict(place, slices=s), t["s1"], t[f"s{s}"],
                                   labels=("combine unsliced, one WG per row-head",
                                           f"combine {s} column slices, weights recomputed per slice"),
                                   claim="b" if ctas <= 512 else None, original=False, line=59))
        if "s1_again" in t:
            points.append(kb.point(place, t["s1"], t["s1_again"], labels=("unsliced", "unsliced again"),
                                   control=True, line=59))
    for rh, P in WAVE_PLACES:
        o, l, out = cb.make(rh, P)
        arms = {"tp_w1": _checked(o, l, out, warps=1, merge="twopass"),
                "tp_w8": _checked(o, l, out, warps=8, merge="twopass"),
                "on_w1": _checked(o, l, out, warps=1, merge="online"),
                "on_w8": _checked(o, l, out, warps=8, merge="online")}
        t = kb.time_arms(task, arms)
        place = {"op": "split_kv_combine", "row_heads": rh, "partials": P, "D": 512, "kernel": "Triton standalone"}
        points.append(kb.point(dict(place, merge="two-pass"), t["tp_w1"], t["tp_w8"],
                               labels=("two-pass combine, 1 wave (64 lanes)", "two-pass combine, 8 waves (512 lanes, column-split)"),
                               claim="a" if (rh, P) == (96, 32) else None, original=False, line=52))
        points.append(kb.point(dict(place, merge="online"), t["on_w1"], t["on_w8"],
                               labels=("online combine, 1 wave (64 lanes)", "online combine, 8 waves (512 lanes, column-split)"),
                               claim=None, original=False, line=52))
        points.append(kb.point(dict(place, merge="two-pass 1 wave vs online 512 lanes"), t["tp_w1"], t["on_w8"],
                               labels=("two-pass combine, 1 wave", "online combine, 8 waves (512 lanes)"),
                               claim="a" if (rh, P) == (96, 32) else None, original=(rh, P) == (96, 32), line=52))
    return {"points": points, "finding": "; ".join(notes)}
