"""gemm/epilogue.md section 5, lines 277-278: "Never mark byte-granular scale stores (E8M0) non-temporal. They rely on
L2 merging the write masks. (E24) In the MXFP8 cast kernels that cost 15-40%."  E24 is Primus-Turbo's MXFP8 dual-cast
kernels (not on this machine); the relation is measured here on the delivered HIP MXFP8 per-group quant (8480caae,
hidden 7168): its E8M0 scale store is one byte from every other lane (scales[slot/2] = exponent).
Arms (e8m0/*.json, the delivered source with one store changed): scale_nt = __builtin_nontemporal_store on the 1 B
scale store; y_nt = nontemporal on the 16 B FP8 data store instead (the wide store, for contrast).
"""
import sys; sys.path.insert(0, "/exp"); import os
import kbcheck as kb

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [277, 278]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/quant/impls/hip/per_group_quant_mxfp8_hidden_size7168/8480caae0c25689c.json"


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": n} for n in (256, 1792, 16384, 65536)]))
    arms = {"default": kb.load_impl(T), "scale_nt": kb.load_impl(os.path.join(HERE, "e8m0", "scale_nt.json")),
            "y_nt": kb.load_impl(os.path.join(HERE, "e8m0", "y_nt.json"))}
    for case in task.cases:
        n = int(case.split("=")[1])
        for label, k in arms.items():
            acc = kb.accuracy(task, k.run, case)
            assert all(v.get("snr_db", -1) == float("inf") or v.get("snr_db", -1) > 30 for v in acc.values()), (case, label, acc)
        runs = {label: k.run for label, k in arms.items()}
        if n == 1792:
            runs["default_again"] = arms["default"].run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "quant_mxfp8", "hidden_size": 7168, "n_tokens": n, "kernel": "8480caae HIP",
                 "scale_bytes": n * 224}
        points.append(kb.point(dict(place), t["default"], t["scale_nt"],
                               labels=("E8M0 1 B scale store default", "E8M0 1 B scale store nontemporal"),
                               claim="a", original=False, line=277))
        points.append(kb.point(dict(place), t["default"], t["y_nt"],
                               labels=("16 B FP8 data store default", "16 B FP8 data store nontemporal"),
                               claim=None, original=False, line=277))
        if n == 1792:
            points.append(kb.point(dict(place), t["default"], t["default_again"], labels=("default", "default again"),
                                   control=True, line=277))
    return {"points": points, "notes": notes,
            "finding": "nontemporal on the byte-granular E8M0 scale store vs on the 16 B data store, delivered HIP "
                       "MXFP8 quant, hidden 7168"}
