"""attention/grid_dispatch.md, section 9 "Bytes per score and GQA sharer merging", timing statements.

line 161 (E21): "For a kernel that streams K/V once per workgroup, K/V bytes per score are 4D / (NUM_WAVES x
ROWS_PER_WAVE): only the q rows one workgroup covers matter, not BLOCK_N or the number of heads it serves. 2 -> 4
heads per workgroup with block_m 128 -> 64 (to keep 8 waves) left sectors and ISA bit-identical."
line 164 (E22): "Extra K/V bytes can cost cycles rather than energy. Doubling them cost 3.69% wall ..."
line 168 (E23): "Two sharers per workgroup. Run the same q-tile index of two q-heads of one kv-head in an 8-wave
workgroup ... Forward at the power cap: 2.04% faster ..."
line 172 (E24, E25): "Precondition: the merge must leave more than one workgroup per CU ..."
line 176 (E26, E27, E28, E32, E38): "A 16-wave workgroup can lose two ways ... Four sharers in an 8-wave workgroup
(registers and waves per SIMD unchanged, 4 -> 2 workgroups per CU) won 4.0%; eight sharers in a 16-wave workgroup
were 1.1% slower than that."

The evidence kernels (gpt-oss D=64 training forward, Primus-Turbo hd64 forward, FlyDSL dualwave_swp) are not on
this machine. The relations are measured on a minimal Triton GQA causal forward (gqa.py) whose sharer count G, rows
per head BM and waves per workgroup are knobs, at the evidence's shape (B4 S8192 Hq64 Hkv8 D64 causal) and at:
non-causal (no diagonal geometry), D=128 (the merge leaves one workgroup per CU). This file: the small grids and D=128 non-causal.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import common

META = {"order": "attention__grid_dispatch__09_9_bytes_per_score_and_gqa_sharer_merging",
        "page": "attention/grid_dispatch.md", "statements": [161, 164, 168, 172, 176]}  # the small-grid and D=128 non-causal places

PLACES = [  # B, S, Hq, Hkv, D, causal, original
    (1, 2048, 64, 8, 64, 1, False),   # 1024 one-head workgroups: one wave of slots at 3 per CU; 512 merged
    (1, 1024, 8, 1, 64, 1, False),    # 64 one-head workgroups, fewer than the 256 CUs; 32 merged
    (4, 4096, 64, 8, 128, 0, False),  # D=128 non-causal: the merge leaves one workgroup per CU, no diagonal
]


def points_at(B, S, HQ, HKV, D, causal, original, merge_line):
    A = common.ARMS
    times, info = common.measure(B, S, HQ, HKV, D, causal)
    pl = common.place(B, S, HQ, HKV, D, causal)
    one4, two8, four8, one8, two4, four16, eight16, dup = list(A)

    def pt(a, b, line, claim, **kw):
        return kb.point(pl, times[a], times[b], labels=(a, b), claim=claim, original=original, line=line,
                        resources={a: info.get(a), b: info.get(b)}, **kw)
    pts = [pt(one4, common.CONTROL, 161, "tie", control=True),
           # equal q rows per workgroup and waves, heads vs rows split differently: the statement says only rows matter
           pt(two8, four8, 161, "tie"),
           pt(two8, one8, 161, "tie"),
           pt(one4, two4, 161, "tie"),
           # twice the K/V bytes per score, the math unchanged
           pt(one4, dup, 164, "a"),
           # the merge: same q-tile, two q-heads in an 8-wave workgroup against one head in a 4-wave one
           pt(two8, one4, merge_line, "a" if merge_line == 168 else "b"),
           # E25: an 8-wave workgroup by widening (no merge)
           pt(one4, one8, 172, "a" if merge_line == 172 else None),
           # 16-wave workgroups against the 8-wave ones with the same rows per head
           pt(two8, four16, 176, "a"),
           # E32: four sharers in 8 waves against two in 4 waves, and against eight in 16 waves
           pt(four8, two4, 176, "a"),
           pt(four8, eight16, 176, "a")]
    return pts


def run():
    points = []
    for B, S, HQ, HKV, D, causal, original in PLACES:
        # D=128: the merged 8-wave arm holds 248 VGPRs (2 waves per SIMD), one workgroup per CU: the precondition
        points += points_at(B, S, HQ, HKV, D, causal, original, 172 if (D == 128 or B * HQ * S // 128 < 256 * 3) else 168)
    return {"points": points,
            "finding": "Triton GQA forward: the same comparisons at small grids (64 and 1024 workgroups) and D=128 "
                       "non-causal"}
