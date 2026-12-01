"""attention/split_kv.md, section 1 "The combine is a fixed cost", lines 45 and 52.

Line 45 (E1, E2, E3): "One graph node (an empty HIP kernel or a 1-element torch.add) cost 1.5-1.8 us. Priced by
repeated launches, the combine cost 1.88-2.19 us, of which its body was 0.13-0.53 us: 76-93% of the combine was
dispatch ... It was 13-16% of the attention call at the larger row counts and 46% at the smallest."
Line 52 (E42, E58): "Run the combine with one wave per workgroup ... unless each output merges many partials. With
a running-max (online) merge at 16-32 partials per (row, head), one 64-lane workgroup per (row, head) made the
whole call 10-32% slower than 512-lane workgroups whose waves split the partials; 1.5% slower at 11, level at 4."

Kernel: the delivered FlyDSL dense MLA decode (fp8 KV, 96 heads, query length 1, page 1; E42's op), a split-KV
producer of 256 chunks (rows <= 64) plus a combine of one workgroup per (row, head). Its combine knob CSL (waves
per workgroup; each wave a column slice whose lane groups take every CSL-th partial, online merge, fixed-tree
meet) is the arm: CSL 1 = one 64-lane wave doing the whole serial online merge, 4 = delivered (256 lanes),
8 = 512 lanes. Variants are text edits of the delivered source, one folder each (make: mla_csl*, mla_comb2/3 =
the combine launched 2/3 times, mla_nocomb = the combine not launched, timing only). Partials per row ~ 256/batch.
Two rulers: kbcheck's (sum of kernel times: the combine's body = comb2 - delivered) and wall.py (graph wall per
call: a combine's marginal cost with its dispatch = comb2 - delivered; a graph node = (3 adds - 1 add) / 2)."""
import os, sys, statistics
sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kbcheck as kb
import torch
from wall import wall_rounds

META = {"order": "attention__split_kv__01_1_the_combine_is_a_fixed_cost", "page": "attention/split_kv.md",
        "statements": [45, 52]}
MLA = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
       "cu_seqlens_k_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/5c322334b741571a.json")
BATCHES = [8, 16, 24, 60]          # ~32 / 16 / 11 / 4 partials per (row, head), E42's places
WALL_BATCHES = [8, 60]


def _place(batch, **kw):
    return {"op": "mla_decode", "batch": batch, "n_heads": 96, "query_length": 1, "kv": "fp8", "page_size": 1,
            "ctx": 23678, "partials_per_row": round(256 / batch), **kw}


def _diff(a, b):
    return [x - y for x, y in zip(a, b)]


def run():
    task = kb.Task.of_file(MLA)
    cases = {int(c.split("batch=")[1].split(",")[0]) if "batch=" in c else None: c for c in task.cases}
    k = {"csl4": kb.load_impl(MLA)}
    for name in ("csl1", "csl2", "csl8", "comb2", "comb3", "nocomb"):
        k[name] = kb.load_dir(os.path.join(HERE, "mla_" + name))
    points, notes = [], []
    for batch in BATCHES:
        case = cases[batch]
        acc = {n: kb.accuracy(task, k[n].run, case) for n in ("csl4", "csl1", "csl2", "csl8", "comb2")}
        ref = min(v["snr_db"] for v in acc["csl4"].values() if "snr_db" in v)
        for n, a in acc.items():
            snr = min(v["snr_db"] for v in a.values() if "snr_db" in v)
            assert snr >= ref - 3.0, (batch, n, snr, ref)   # held to the delivered kernel's own SNR - 3 dB
        notes.append(f"b{batch} SNR delivered {ref:.1f} dB, csl1 "
                     f"{min(v['snr_db'] for v in acc['csl1'].values() if 'snr_db' in v):.1f}")
        arms = {n: k[n].run for n in ("csl4", "csl1", "csl2", "csl8", "comb2", "nocomb")}
        if batch == 8:
            arms["csl4_again"] = k["csl4"].run
        t = kb.time_kernels(task, case, arms)
        pl = _place(batch, ruler="sum of kernel times")
        orig = batch in (8, 16, 24, 60)
        exp = "b" if batch <= 16 else ("tie" if batch == 60 else None)
        points.append(kb.point(dict(pl, combine_lanes="64 vs 256"), t["csl4"], t["csl1"],
                               labels=("combine 4 waves (256 lanes) split partials, online", "combine 1 wave (64 lanes), serial online"),
                               claim={"b": "a", "tie": "tie", None: None}[exp], original=orig, line=52))
        points.append(kb.point(dict(pl, combine_lanes="64 vs 512"), t["csl8"], t["csl1"],
                               labels=("combine 8 waves (512 lanes) split partials, online", "combine 1 wave (64 lanes), serial online"),
                               claim={"b": "a", "tie": "tie", None: None}[exp], original=orig, line=52))
        points.append(kb.point(dict(pl, combine_lanes="256 vs 512"), t["csl4"], t["csl8"],
                               labels=("combine 4 waves (256 lanes)", "combine 8 waves (512 lanes)"),
                               claim=None, original=False, line=52))
        if batch == 8:
            points.append(kb.point(pl, t["csl4"], t["csl4_again"], labels=("delivered", "delivered again"),
                                   control=True, line=52))
        body = _diff(t["comb2"], t["csl4"])
        points.append(kb.value(dict(pl, what="combine body"), body, what="combine kernel body, us (2 combines - 1)",
                               claimed=None, line=45))
        share = [100.0 * (a - b) / a for a, b in zip(t["csl4"], t["nocomb"])]
        points.append(kb.value(dict(pl, what="combine share"), share, unit="%",
                               what="combine share of the call's kernel time, % (1 - no-combine / delivered)",
                               claimed=14.5 if batch > 8 else None, line=45))
    # wall ruler: graph node and combine marginal cost with dispatch
    x = torch.zeros(1, device="cuda")
    def add1():
        x.add_(1.0)
    def add3():
        x.add_(1.0); x.add_(1.0); x.add_(1.0)
    w = wall_rounds({"add1": add1, "add3": add3})
    node = [(a - b) / 2 for a, b in zip(w["add3"], w["add1"])]
    points.append(kb.value({"op": "graph_node", "kernel": "1-element torch.add", "ruler": "graph wall"}, node,
                           what="wall per extra graph node, us", claimed=1.65, tolerance_pct=10.0, original=True,
                           line=45))
    points.append(kb.value({"op": "graph_node", "kernel": "1-element torch.add", "ruler": "sum of kernel times"},
                           kb.time_arms(task, {"add": add1})["add"], what="kernel time of the node, us",
                           claimed=None, line=45))
    for batch in WALL_BATCHES:
        call = task.kernel_call(cases[batch])
        arms = {n: (lambda r=k[n].run: r(**call)) for n in ("csl4", "comb2", "comb3", "nocomb")}
        w = wall_rounds(arms)
        pl = _place(batch, ruler="graph wall")
        marg = [(c - a) / 2 for a, c in zip(w["csl4"], w["comb3"])]
        points.append(kb.value(dict(pl, what="combine marginal"), marg,
                               what="wall per extra combine launch, us ((3 combines - 1)/2)", claimed=2.0,
                               tolerance_pct=10.0, original=True, line=45))
        points.append(kb.value(dict(pl, what="call wall"), w["csl4"], what="wall of the delivered call, us",
                               line=45))
        share = [100.0 * (a - b) / a for a, b in zip(w["csl4"], w["nocomb"])]
        points.append(kb.value(dict(pl, what="combine wall share"), share, unit="%",
                               what="combine share of the call's wall, % (1 - no-combine / delivered)",
                               claimed=14.5, line=45))
    return {"points": points, "finding": "; ".join(notes)}
