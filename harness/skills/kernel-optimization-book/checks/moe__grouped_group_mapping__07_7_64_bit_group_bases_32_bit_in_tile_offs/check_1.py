"""moe/grouped_group_mapping.md, section 7 "64-bit group bases, 32-bit in-tile offsets".

line 214: "The group base is `m_start × row_stride`, a cumulative offset that outgrows int32 long before one group
does. (E14) At G = 256, 1536 rows per group and an 8192-wide output, `m_total × OUT_M` is 3.2e9 > 2^31, and the last
groups' gradients came out wrong with no error."
line 217: "Fold `m_start × stride` into the 64-bit base and bound the descriptor by the group's own span
`M_g × stride`, never by the cumulative `m_end × stride`."

E14's kernel (Turbo FlyDSL fp8 grouped wgrad) is not on this machine. The relation is general: a grouped reader
through a buffer descriptor (grouped_desc.hip beside this file) reads every row of every group of a 16-bit
[m_total, stride] tensor filled with a nonzero hash of (row, col) and counts per group the loads that did not
return that group's data, in three addressings:
  "int32 base"          one whole-tensor descriptor, offset (m_start*stride + r*stride + c)*2 in 32 bits
  "64-bit base, own span"   base x + m_start*stride (64-bit), num_records M_g*stride*2, offset (r*stride+c)*2
  "64-bit base, cumulative bound"  same base, num_records min(m_end*stride*2, 2^32-1)
It also reads row M_g of each group (a tile's overhang row past the group's end) and counts nonzero returns: a
bounded descriptor returns 0 there. Correctness readings: one per run (deterministic), no timing ruler involved.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import ctypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gd

META = {"order": "moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs",
        "page": "moe/grouped_group_mapping.md", "statements": [214, 217]}

# (label, group sizes, stride); original place first
PLACES = [
    ("uniform", [1536] * 256, 8192, True),     # E14: m_total*stride = 3.22e9 > 2^31
    ("uniform", [1536] * 128, 8192, False),    # 1.61e9 < 2^31
    ("uniform", [1536] * 170, 8192, False),    # m_end of last group 261120*8192 = 2.139e9 < 2^31
    ("uniform", [1536] * 171, 8192, False),    # last group straddles 2^31 (its last 512 rows)
    ("uniform", [32768] * 8, 8192, False),     # exactly 2^31 elements: last index 2^31-1 fits
    ("uniform", [1536] * 512, 4096, False),    # narrower output, same 3.2e9
    ("uniform", [64] * 4096, 8192, False),     # many small groups, 2.1e9 < 2^31 (4096*64*8192 = 2^31 exactly)
    ("mixed", [0, 3000, 1, 0, 70000, 2000, 0] + [1536] * 200 + [0], 8192, False),  # empty groups, 2.98e9
]


def predicted_bad_groups(sizes, stride, elem=2):
    """Groups holding a byte that a 32-bit offset under a 32-bit num_records cannot reach: the end of the load
    (offset + elem) past 2^32 - 1. For 16-bit elements that is every group holding element index 2^31 - 1 or
    beyond: the last element of an exactly 2^31-element tensor is already out of range (num_records caps at
    2^32 - 1)."""
    out, start = 0, 0
    for m in sizes:
        out += m > 0 and (start + m) * stride * elem > 2 ** 32 - 1
        start += m
    return out


def predicted_leaks(sizes):
    """Groups whose overhang row (row M_g) a cumulative m_end bound lets through: base past 0 (group 0's
    cumulative bound is its own span) and a next row that holds data."""
    out, start, total = 0, 0, sum(sizes)
    for m in sizes:
        out += start > 0 and start + m < total
        start += m
    return out


def run():
    import torch
    L = gd.lib()
    points = []
    for kind, sizes, stride, original in PLACES:
        G, m_total = len(sizes), sum(sizes)
        x = torch.zeros((m_total + 1) * stride, dtype=torch.int16, device="cuda")  # one zero row of padding
        assert L.launch_fill(x.data_ptr(), m_total, stride) == 0
        starts = torch.tensor([0] + list(torch.tensor(sizes).cumsum(0).tolist()), dtype=torch.int32, device="cuda")
        place = {"op": "grouped_gemm", "groups": G, "m_g": sizes[-2] if kind == "mixed" else sizes[0],
                 "group_sizes": kind, "m_total": m_total, "row_stride": stride, "elem_bytes": 2,
                 "m_total_x_stride": m_total * stride}
        for mode, arm in ((0, "int32 base, whole-tensor descriptor"), (1, "64-bit base, own-span bound"),
                          (2, "64-bit base, cumulative m_end bound")):
            bad = torch.zeros(G, dtype=torch.int64, device="cuda")
            leak = torch.zeros(G, dtype=torch.int64, device="cuda")
            assert L.launch_scan(x.data_ptr(), starts.data_ptr(), G, stride, mode, 64, bad.data_ptr(), leak.data_ptr()) == 0
            nbad = int((bad > 0).sum()); nleak = int((leak > 0).sum())
            first = int((bad > 0).nonzero()[0]) if nbad else -1
            pred = predicted_bad_groups(sizes, stride) if mode == 0 else 0
            points.append(kb.value(dict(place, arm=arm), [nbad], what="groups with wrong in-group loads",
                                   claimed=pred or None, unit="groups", original=original, line=214,
                                   first_bad_group=first, wrong_loads=int(bad.sum()), predicted=pred))
            if mode:
                points.append(kb.value(dict(place, arm=arm), [nleak],
                                       what="groups whose overhang row past M_g returned data (unbounded)",
                                       claimed=(predicted_leaks(sizes) or None) if mode == 2 else None,
                                       unit="groups", original=original, line=217))
        del x
        torch.cuda.empty_cache()
    return {"points": points, "finding": "see the per-place counts: int32 addressing corrupts exactly the groups "
            "past element 2^31; the folded 64-bit base with own-span bound reads every group right and bounds the "
            "overhang; a cumulative bound leaks the next group's rows into the overhang."}


if __name__ == "__main__":
    import json
    for p in run()["points"]:
        print(json.dumps({k: p[k] for k in ("place", "what", "median", "claimed")}))
