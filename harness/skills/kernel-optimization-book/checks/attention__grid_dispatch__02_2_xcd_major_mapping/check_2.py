"""attention/grid_dispatch.md, section 2 "XCD-major mapping", lines 53, 60 and 66 (evidence E3, E4, E6, E7):

  53: "Give each XCD a whole (batch, kv-head) block, so the GQA workgroups that read the same K/V share one L2.
       (E3, E4) dq: L2 hit 86.5% -> 94.8%, misses -62%, wall within noise (+0.54% kept together with an LDS
       hand-over); on the dK/dV kernel +2.81% on the whole backward (its own time -2.2%)."
  60: "Use the remainder-spreading permutation. x*(G//8) + min(x, G%8) + bid//8 with x = bid % 8 is a bijection
       for any grid size G, so the num_kv_heads % 8 == 0 gate goes away. (E6) With 6 kv heads, falling back to the
       plain decode for head counts not divisible by 8 left 9.1% of a windowed dK/dV body on the table."
  66: "Compute what flat_id % 8 already is before changing anything. ... any XCD remap is the identity. (E7) An XCD
       regrouping by kv head on such a kernel read -0.19% ..."

The kernels of the evidence (a FlyDSL attention backward, Primus-Turbo's forward, gpt-oss's backward) are not on
this machine. The relation is measured on the delivered mla_decode_fwd_cprr kernel (0f365b7665693aaf,
decode_large.py), the one kernel here whose grid holds several workgroups reading the same keys: a request's 5 x 128
(query, head) pairs run as RPR = 5 CTAs of 128 heads that all read the request's keys, each request cut into
`split` even chunks. The delivered kernel remaps the block id with exactly the remainder-spreading permutation so an
XCD runs a contiguous run of the (request, chunk, row) order and the 5 sharers of a chunk sit on one XCD; arm
"plain block order" is the same source with the remap off (cprr_plain/, XMAP = False), where block b runs
((request * 5 + row) * split + chunk): its sharers are `split` ids apart, so on one XCD only when split % 8 == 0.

Places (batch -> split from the kernel's table, grid nblk = batch * 5 * split):
  batch 6  split 8  nblk 240: plain order already puts the 5 sharers on one XCD (line 66: the remap changes no
                              sharing; the statement predicts no difference)
  batch 8  split 6  nblk 240, batch 16 split 3 nblk 240: plain order spreads the sharers over 5 XCDs
  batch 10 split 5  nblk 250: 250 % 8 = 2, the place the remainder-spreading form exists for (line 60: the gated
                              kernel would fall back to the plain order here)
  batch 2  split 24 nblk 240, batch 12 split 4 nblk 240: as batch 8
  batch 24 split 2  nblk 240
  batch 48 split 1  nblk 240 and batch 96 split 1 nblk 480: one CTA a row; 480 CTAs is past one wave at 1 CTA a CU
Bytes of keys read (576 B a row, 7500 rows a request in the schema): 34 MiB at batch 8, 198 MiB at 48, 396 MiB at
96, against the 256 MiB MALL that lets sharers on different XCDs meet; batch 8 with 15000, 30000 and 60000 rows a
request (66, 132, 264 MiB) and batch 12 with 60000 (396 MiB) keep the grid and move only that.

Line 56 ("The fastest axis inside the block depends on the kernel ... Do not copy the order from another kernel.",
E5) is measured with a third arm, cprr_cfast/: the same contiguous per-XCD runs with the inner order swapped (chunk
fastest, the plain order cut into runs), which splits a chunk's sharers over two XCDs at batch 2, 6, 10 and 12 and
changes nothing at 8, 16, 24, 48, 96 (computed in sharers_together; the arm is timed only where it differs).
"""
import json
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__02_2_xcd_major_mapping", "page": "attention/grid_dispatch.md",
        "statements": [53, 56, 60, 66]}
HERE = Path(__file__).resolve().parent
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/mla_decode_fwd_cprr_query_length5_n_heads128/0f365b7665693aaf.json"
SPLIT = {2: 24, 6: 8, 8: 6, 10: 5, 12: 4, 16: 3, 24: 2, 48: 1, 96: 1}
# (batch, kv_indices entries a request): the schema's own 7500, and 60000 to put the same grid's keys past the MALL
PLACES = [(8, 7500), (2, 7500), (6, 7500), (10, 7500), (12, 7500), (16, 7500), (24, 7500), (48, 7500), (96, 7500),
          (8, 15000), (8, 30000), (8, 60000), (12, 60000)]
XM = "sharers on one XCD (remainder-spreading contiguous remap)"
PL = "plain block order (no XCD remap)"
CF = "same contiguous runs, inner order swapped (chunk fastest, sharers split apart)"


def sharers_together(batch, inner_rows_fastest):
    """Whether every chunk's 5 sharer CTAs land on one XCD under the contiguous remap with the given inner order."""
    split = SPLIT[batch]
    nblk = batch * 5 * split
    xcd_of = {}
    for bid in range(nblk):
        x = bid % 8
        xl = x * (nblk // 8) + min(x, nblk % 8) + bid // 8
        if inner_rows_fastest:
            u, j = divmod(xl, 5)
            q, c = divmod(u, split)
        else:
            qj, c = divmod(xl, split)
            q, j = divmod(qj, 5)
        xcd_of.setdefault((q, c), set()).add(x)
    return all(len(v) == 1 for v in xcd_of.values())


def task_for(batches):
    """The delivered schema at other batches, its workloads' scalars kept (schema_text would drop them)."""
    raw = json.loads(Path(DELIVERED).read_text())
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": {"batch": b, "n_slots": 16777216, "n_indices": per * b, "n_offsets": b + 1},
                         "scalars": dict(scalars)} for b, per in batches]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    # kb.schema_text's own steps, the workloads' scalars kept
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def run():
    import torch

    xmap = kb.load_impl(DELIVERED)
    plain = kb.load_dir(HERE / "cprr_plain")
    cfast = kb.load_dir(HERE / "cprr_cfast")
    task = task_for(PLACES)
    points, notes = [], []
    for batch, per in PLACES:
        case = [c for c in task.cases if c.startswith(f"batch={batch},") and f"n_indices={per * batch}," in c][0]
        # CF only where the swapped order splits a chunk's sharers: elsewhere it is the delivered placement
        with_cf = not sharers_together(batch, False)
        a = kb.accuracy(task, plain.run, case)
        f = kb.accuracy(task, cfast.run, case) if with_cf else a
        r = kb.accuracy(task, xmap.run, case)
        for name in a:
            assert a[name]["snr_db"] >= min(r[name]["snr_db"], 60) - 1, (batch, name, a, r)
            assert f[name]["snr_db"] >= min(r[name]["snr_db"], 60) - 1, (batch, name, f, r)
        notes.append(f"b{batch}: SNR o plain {a['o']['snr_db']:.1f} / remap {r['o']['snr_db']:.1f} dB")
        call = task.kernel_call(case)
        arms = {XM: lambda: xmap.run(**call), PL: lambda: plain.run(**call)}
        if with_cf:
            arms[CF] = lambda: cfast.run(**call)
        if (batch, per) == (8, 7500):
            arms[XM + " (control copy)"] = lambda: xmap.run(**call)
        t = kb.time_arms(task, arms, rounds=16)
        split = SPLIT[batch]
        nblk = batch * 5 * split
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch, "split": split,
                 "grid": nblk, "grid_mod_8": nblk % 8, "sharers_on_one_xcd_without_remap": split % 8 == 0,
                 "kv_rows_per_request": per, "kv_mib_read": round(batch * per * 576 / 2**20)}
        if split % 8 == 0:
            line, claim = 66, "tie"          # plain order already puts the sharers on one XCD
        elif nblk % 8:
            line, claim = 60, "a"            # only the remainder-spreading form is a bijection here
        else:
            line, claim = 53, "a"
        points.append(kb.point(place, t[XM], t[PL], labels=(XM, PL), claim=claim, line=line))
        # line 56: the fastest axis inside the block should be the one co-resident workgroups reuse (here the rows
        # of a chunk); where the swapped order still keeps every chunk's sharers on one XCD it changes nothing
        if with_cf:
            points.append(kb.point(place, t[XM], t[CF], labels=(XM + ", rows fastest", CF), claim="a", line=56))
        if (batch, per) == (8, 7500):
            points.append(kb.point(place, t[XM], t[XM + " (control copy)"], labels=(XM, XM + " (control copy)"),
                                   control=True, line=53))
        torch.cuda.synchronize()
    return {"points": points, "finding": "XCD-contiguous remap of a 5-sharer MLA verify grid against plain order; "
            + "; ".join(notes)}
