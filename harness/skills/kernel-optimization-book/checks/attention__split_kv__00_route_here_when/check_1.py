"""attention/split_kv.md, "Route here when", line 37 (no evidence cited):
  "- You choose the number of splits, tiles per workgroup, or the combine's grid."

The line is a routing condition, not a relation. This check measures what makes the route worth having: whether
the split count (set through tiles per segment, everything else pinned) moves a split-KV decode's time, and
whether one fixed choice is best across batch sizes. Arm: the delivered Triton paged_attention_decode
(16 Q heads, 2 KV heads, head_dim 64, block 16, split-KV producer + merge kernel), with its tuned
tiles-per-segment table replaced by one value (2, 4, 8 or 16 tiles of 32 tokens); tile and warps stay the
delivered plan's. Fewer tiles per segment = more splits (num_seg = next_pow2(max(32, 32768 / (seg * 32))) at
max_blocks 2048: 512 / 256 / 128 / 64 programs per request).
"""
import json
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__split_kv__00_route_here_when", "page": "attention/split_kv.md", "statements": [37]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/"
            "paged_attention_decode_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/6070d2d9cef49ec6.json")
SEGS = (2, 4, 8, 16)
# the delivered table: (smallest batch, tile, tiles per segment, warps)
PLAN = ((1, 32, 2, 2), (8, 32, 4, 2), (16, 32, 8, 2), (24, 32, 8, 1), (44, 32, 12, 1), (56, 32, 16, 1))
BATCHES = (1, 8, 32, 64, 96)


def delivered_seg(batch):
    pick = PLAN[0]
    for row in PLAN:
        if row[0] <= batch:
            pick = row
    return pick[2]


def schema_with_scalars(workloads):
    """kb.schema_text keeps only a workload's axes; this op needs its scalars (scale 0.125, no window, no soft
    cap, as in the template), so the same steps with the scalars kept."""
    raw = json.loads(Path(TEMPLATE).read_text())
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in workloads]
    raw["kernel"] = {"language": "triton", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    points, notes = [], []
    task = kb.Task(schema_with_scalars([{"batch": b, "n_blocks": 65536, "max_blocks": 2048} for b in BATCHES]))
    delivered = kb.load_impl(TEMPLATE)
    arms = {s: kb.load_dir(HERE / f"seg{s}") for s in SEGS}
    for case, batch in zip(task.cases, BATCHES):
        ref = kb.accuracy(task, delivered.run, case)["out"]["snr_db"]
        ok = {}
        for s, k in arms.items():
            snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
            # bound: within 6 dB of the delivered kernel's own SNR at this case, and above 30 dB
            if snr >= min(ref - 6.0, 60.0) and snr >= 30.0:
                ok[s] = k
            else:
                notes.append(f"batch {batch}: seg{s} SNR {snr:.1f} dB against delivered {ref:.1f}: not timed")
        notes.append(f"batch {batch}: delivered SNR {ref:.1f} dB")
        kernels = {f"seg{s}": k.run for s, k in ok.items()}
        if batch == 8:
            kernels["seg4_again"] = ok[4].run
        times = kb.time_kernels(task, case, kernels)
        pick = delivered_seg(batch)
        pick = pick if pick in ok else min(ok, key=lambda s: abs(s - pick))
        place = {"op": "paged_attention_decode", "n_heads": 16, "n_kv_heads": 2, "head_dim": 64, "block_size": 16,
                 "batch": batch, "max_blocks": 2048, "n_blocks": 65536}
        label = lambda s: f"split-KV, {s} tiles of 32 tokens per split"
        for s in ok:
            if s == pick:
                continue
            points.append(kb.point(dict(place, other_seg_tiles=s), times[f"seg{pick}"], times[f"seg{s}"],
                                   labels=(label(pick) + " (delivered table's pick)", label(s)),
                                   claim=None, original=False, line=37))
        if batch == 8:
            points.append(kb.point(dict(place, control="seg4"), times["seg4"], times["seg4_again"],
                                   labels=(label(4), label(4) + " again"), control=True, line=37))
    return {"points": points, "notes": notes,
            "finding": "time of one split-KV decode against tiles per split (split count), per batch"}
