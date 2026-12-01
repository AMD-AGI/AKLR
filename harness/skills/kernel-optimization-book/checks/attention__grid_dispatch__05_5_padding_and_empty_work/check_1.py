"""attention/grid_dispatch.md, section 5, line 128 (E17):
"Skip empty segments on the host. A block-diagonal varlen pattern (context parallel) with most segments empty
launches workgroups that only exit. 64 segments with one non-empty: 0.740 -> 0.153 ms by launching only the
non-empty ones; the change takes that path only when at most 1/8 of the segments are non-empty."

The original kernel (Primus-Turbo's FlyDSL varlen backward) is not on this machine. The relation is general: measured
on aiter's CK varlen flash attention (bf16, 16 heads, head dim 128, causal), backward (dq/dk/dv + dq convert) and
forward. Arm 'launch all segments': cu_seqlens lists every segment, empty ones zero-length (max_seqlen sizes the grid
for each). Arm 'launch non-empty only': cu_seqlens compacted on the host. Same q/k/v/dO tensors; outputs compared.
Axes: segments, non-empty count (against the 1/8 gate), length of a non-empty segment (work against exit cost).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segs  # noqa: E402

META = {"order": "attention__grid_dispatch__05_5_padding_and_empty_work", "page": "attention/grid_dispatch.md",
        "statements": [128]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/unified_attention_max_q8_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/6a75fb72aaa797fc.json"

PLACES = [  # (pass, segments, non-empty, rows per non-empty segment)
    ("bwd", 64, 1, 1024), ("bwd", 64, 1, 8192), ("bwd", 64, 8, 1024), ("bwd", 64, 32, 1024), ("bwd", 8, 1, 1024),
    ("bwd", 64, 1, 256),
    ("fwd", 64, 1, 1024), ("fwd", 64, 8, 1024), ("fwd", 64, 32, 1024), ("fwd", 64, 63, 1024),
    ("fwd", 64, 1, 8192), ("bwd", 64, 63, 1024),
]


def run():
    task = kb.Task.of_file(CLOCK)
    points, notes = [], []
    for i, (pas, n_seg, n_ne, L) in enumerate(PLACES):
        arms = segs.make(n_seg, n_ne, L)
        for f in ("fwd", "bwd"):
            arms["all"][f](); arms["ne"][f]()
        s = [segs.snr(x, y) for x, y in zip(arms["all"]["out"](), arms["ne"]["out"]())]
        assert min(s) > 60, (pas, n_seg, n_ne, L, s)   # o, dk, dv bit-equal; dq (fp32 atomics) > 120 dB in probes
        timed = {"skip": arms["ne"][pas], "all": arms["all"][pas]}
        if i == 0:
            timed["skip_twin"] = arms["ne"][pas]
        t = kb.time_arms(task, timed)
        place = {"op": f"varlen_flash_attn_{pas}", "segments": n_seg, "non_empty": n_ne, "rows_per_segment": L,
                 "heads": 16, "head_dim": 128, "causal": True}
        points.append(kb.point(place, t["skip"], t["all"], line=128, claim="a", original=False,
                               labels=("launch non-empty segments only", "launch all segments, empty ones exit")))
        if i == 0:
            points.append(kb.point(place, t["skip"], t["skip_twin"], line=128, control=True,
                                   labels=("launch non-empty only", "launch non-empty only (twin)")))
        med = lambda x: sorted(x)[len(x) // 2]
        notes.append(f"{pas} {n_seg}/{n_ne}/{L}: skip {med(t['skip']):.1f} us, all {med(t['all']):.1f} us")
    return {"points": points, "finding": "; ".join(notes)}
