"""flydsl/debug-flydsl-kernel.md, line 161 (section "Partition slot versus partition index", no evidence cited):

  "If the reduce kernel reads partial results from slots `0 .. grid_z-1` (**`part_z`**), each partition's
   output must be written to its slot, not to the absolute partition index: writing by absolute index scatters
   results outside the range the reducer looks at. Check which index your reduce kernel reads."

No delivered FlyDSL kernel names `part_z`; the relation is a general one of split-KV decode with a separate
reducer, so it is measured on the delivered Triton split-KV paged decode (paged_attention_decode, 16 Q / 2 KV
heads, head_dim 64, block 16), whose `_segment` writes partition s at slot s counted from the first live
partition (lo, the sliding-window start rounded to a tile) and whose `_merge` reads slots 0 .. n_act-1.

Arms (same inputs, same process):
  slot        the delivered kernel, unchanged (stores at slot s)
  abs         abs_index/: one change, stores at lo // (per_seg*TILE) + s (absolute partition index from token 0),
              scratch torch.empty as delivered
  abs_zeroed  abs_index_zeroed/: the same, scratch zero-filled (does the bug read as "all zeros"?)
Each is compared against aiter's baseline at the same sliding_window. Axes: batch (sets the partition span
per_seg*TILE, 64..512 tokens) and sliding_window (0, below one partition span, many spans) - the absolute index
equals the slot exactly when lo < one partition span.
"""
import sys; sys.path.insert(0, "/exp")
import math
import os

import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__09_partition_slot_versus_partition_index",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [161]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/"
            "paged_attention_decode_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/6070d2d9cef49ec6.json")
SCALE = 0.125
WINDOWS = (0, 32, 1024, 8192, 32768)  # 32768 >= every context (max_blocks*16): lo = 0 as at 0


def _compare(task, case, arms, window):
    """Per arm: SNR (dB) of its output against the baseline's at this window, the share of output rows that are
    exactly zero, and the count of non-finite values."""
    import torch
    out = {}
    with kb.card():
        api = dict(task.api_call(case)); api["scale"] = SCALE; api["sliding_window"] = window
        ref = task.contract.baseline.baseline(**api)
        ref = (ref["out"] if hasattr(ref, "keys") else ref).double()
        for label, run in arms.items():
            call = dict(task.kernel_call(case)); call["scale"] = SCALE; call["sliding_window"] = window
            call["out"].fill_(float("nan"))
            run(**call)
            torch.cuda.synchronize()
            got = call["out"].double()
            fin = torch.isfinite(got)
            noise = float(((got - ref)[fin] ** 2).sum()) + (math.inf if not bool(fin.all()) else 0.0)
            signal = float((ref * ref).sum())
            snr = math.inf if noise == 0 else -math.inf if not math.isfinite(noise) or signal == 0 else 10 * math.log10(signal / noise)
            zero_rows = float((got.abs().amax(-1) == 0).double().mean())
            out[label] = {"snr_db": snr, "zero_rows": zero_rows, "nonfinite": float((~fin).double().mean())}
    return out


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"batch": b, "n_blocks": 65536, "max_blocks": 2048}
                                                       for b in (1, 16, 64)], language="triton"))
    slot = kb.load_impl(TEMPLATE)
    absi = kb.load_dir(os.path.join(HERE, "abs_index"))
    absz = kb.load_dir(os.path.join(HERE, "abs_index_zeroed"))
    arms = {"slot index (delivered)": slot.run, "absolute partition index": absi.run,
            "absolute partition index, zeroed scratch": absz.run}
    worst = {}
    for case in task.cases:
        batch = int(case.split("batch=")[1].split(",")[0])
        for window in WINDOWS:
            res = _compare(task, case, arms, window)
            place = {"op": "paged_attention_decode", "batch": batch, "n_blocks": 65536, "max_blocks": 2048,
                     "sliding_window": window}
            for label, r in res.items():
                snr = r["snr_db"] if math.isfinite(r["snr_db"]) else (999.0 if r["snr_db"] > 0 else -999.0)
                points.append(kb.value(place, [snr], what=f"SNR dB vs baseline, {label}", unit="dB", line=161,
                                       original=False, zero_rows=r["zero_rows"], nonfinite=r["nonfinite"]))
                points.append(kb.value(place, [r["zero_rows"]], what=f"share of all-zero output rows, {label}",
                                       unit="fraction", line=161, original=False))
                points.append(kb.value(place, [r["nonfinite"]], what=f"share of non-finite outputs, {label}",
                                       unit="fraction", line=161, original=False))
                worst.setdefault(label, []).append((batch, window, round(snr, 1), r["zero_rows"], r["nonfinite"]))
    # the ruler's floor: the delivered kernel under two labels
    case = task.cases[0]
    def scaled(**kw):  # schema_text drops the workloads' scalars; scale is set as above
        kw["scale"] = SCALE
        return slot.run(**kw)
    t = kb.time_kernels(task, case, {"slot A": scaled, "slot B": scaled})
    points.append(kb.point({"op": "paged_attention_decode", "batch": 1, "n_blocks": 65536, "max_blocks": 2048},
                           t["slot A"], t["slot B"], labels=("slot A", "slot B"), control=True, line=161))
    print(worst)
    return {"points": points,
            "finding": "absolute-index stores are bit-identical to slot stores while the window start lo is below "
                       "one partition span (sliding_window 0 or short), and wrong (low SNR / garbage) once lo spans "
                       "partitions; with zeroed scratch the wrong output is not all zeros unless no slot the "
                       "reducer reads was written. Details per place in points: " + repr(worst)}
