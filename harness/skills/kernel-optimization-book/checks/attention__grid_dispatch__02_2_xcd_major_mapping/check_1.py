"""attention/grid_dispatch.md, section 2 "XCD-major mapping", line 71 (evidence E33, E34, E36):

  "The same arithmetic sets the work per XCD; rows that share nothing want balance, not locality. A row-fastest
   (rows, splits) grid with rows % 8 == 0 runs every split of row r on block r's XCD; rows of unequal length then
   load the XCDs unequally. Rotate the row by the split index (row = (x + y) % rows): without it two split-KV
   decodes were 24% slower, on all 11 batch sizes. In a synthetic split-KV grid it paid reliably only past one
   resident wave of workgroups (median 1.17x ALU-bound, 1.05x memory-bound); with the whole grid resident it went
   either way (0.88-1.37x): measure it."

The original kernels (E33/E34: a 96-head fp8 MLA decode with a (rows, ns) producer; E36: a synthetic HIP kernel) are
not here: the delivered fp8 MLA decode of that shape (a41fafa05ca8a272) now runs one CTA per equal-step chunk, not a
(rows, splits) grid. The relation is measured on the delivered paged_attention_decode Triton kernel
(6070d2d9cef49ec6), whose split-KV producer `_segment` runs on grid (batch, num_seg), row (request) index fastest,
over context lengths uniform in [1, 32768]: arm "row = x" is the delivered kernel, arm "row = (x + y) % batch" is
the same source with that one line changed (pad_rot/kernel.py). Axes: batch % 8 (the statement's condition),
grid size (batch x num_seg: 2048 at batch 8, 4096 at 32 and 64), unequal against equal row lengths.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__02_2_xcd_major_mapping", "page": "attention/grid_dispatch.md",
        "statements": [71]}
HERE = Path(__file__).resolve().parent
DELIVERED = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/paged_attention_decode_kv_split_pages_n_heads16_"
             "n_kv_heads2_head_dim64_block_size16/6070d2d9cef49ec6.json")
PLAIN, ROT = "split-KV grid row-fastest, row = x", "split-KV grid row rotated, row = (x + y) % batch"
# batch, equal lengths (every context this many tokens; None: the task's lengths, uniform in [1, 32768])
PLACES = [(8, None), (16, None), (32, None), (64, None), (80, None), (64, 16384), (30, None), (44, None)]


def xcd_loads(lens, plan):
    """Key tiles each XCD (flat id % 8, x fastest) walks under each arm, from the kernel's own split (_split, window
    0): max over mean of the 8 loads, row = x and row = (x + y) % batch."""
    tile, seg_tiles, _ = plan(len(lens))
    short_tiles, short_segs, short_min = 2560 // tile, 32, 128 // tile
    num_seg = 1
    while num_seg < max(short_segs, -(-2048 * 16 // (seg_tiles * tile))):
        num_seg *= 2
    batch = len(lens)
    out = []
    for rotated in (False, True):
        load = [0] * 8
        for y in range(num_seg):
            for x in range(batch):
                row = (x + y) % batch if rotated else x
                n_tiles = -(-lens[row] // tile)
                per = seg_tiles if n_tiles > short_tiles else min(max(-(-n_tiles // short_segs), short_min), seg_tiles)
                load[(x + batch * y) % 8] += max(0, min(per, n_tiles - y * per))
        out.append(max(load) / (sum(load) / 8))
    return out


def run():
    import torch

    plain = kb.load_impl(DELIVERED)
    rot = kb.load_dir(HERE / "pad_rot")
    # the delivered schema's own workloads (schema_text would drop their scalars: scale, sliding_window)
    task = kb.Task.of_file(DELIVERED)
    points, notes = [], []
    for batch, equal in PLACES:
        case = [c for c in task.cases if c.startswith(f"batch={batch},")][0]
        call = task.kernel_call(case)
        if equal is not None:
            call["context_lens"].fill_(equal)
        if equal is None:
            acc = kb.accuracy(task, rot.run, case)["out"]
            ref = kb.accuracy(task, plain.run, case)["out"]
            assert acc["snr_db"] >= min(ref["snr_db"], 60) - 1, (batch, acc, ref)
            notes.append(f"b{batch}: rotated SNR {acc['snr_db']:.1f} dB, delivered {ref['snr_db']:.1f} dB")
        # the rotation is a bijection of the grid: both arms must write the same output bit for bit
        out_a = call["out"].clone()
        plain.run(**call); out_a.copy_(call["out"])
        rot.run(**call)
        torch.cuda.synchronize()
        assert torch.equal(out_a, call["out"]), f"rotated arm differs at batch {batch}"
        imb_plain, imb_rot = xcd_loads(call["context_lens"].tolist(), rot.plan)
        arms = {PLAIN: lambda: plain.run(**call), ROT: lambda: rot.run(**call)}
        if batch == 64 and equal is None:
            arms["row = x (control copy)"] = lambda: plain.run(**call)
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "paged_attention_decode", "n_heads": 16, "n_kv_heads": 2, "head_dim": 64,
                 "batch": batch, "batch_mod_8": batch % 8,
                 "context_lens": "uniform 1..32768" if equal is None else f"all {equal}"}
        # the statement claims the rotation wins where rows % 8 == 0 and the rows are unequal; it says nothing
        # where batch % 8 != 0 or where the rows are equal (there the mechanism it names is absent)
        claim = "a" if (batch % 8 == 0 and equal is None) else None
        points.append(kb.point(place, t[ROT], t[PLAIN], labels=(ROT, PLAIN), claim=claim, line=71,
                               xcd_load_max_over_mean_plain=round(imb_plain, 4),
                               xcd_load_max_over_mean_rotated=round(imb_rot, 4)))
        notes.append(f"b{batch}{'' if equal is None else ' equal'}: XCD key-tile load max/mean {imb_plain:.3f} "
                     f"plain, {imb_rot:.3f} rotated")
        if "row = x (control copy)" in t:
            points.append(kb.point(place, t[PLAIN], t["row = x (control copy)"],
                                   labels=(PLAIN, "row = x (control copy)"), control=True, line=71))
    return {"points": points, "finding": "rotation of the row by the split index on a row-fastest split-KV grid; "
            + "; ".join(notes)}
