"""cases/fp8_paged_mqa_logits.md, section Counter-signals.

L72 "Tuning numbers in the kernel's source comments (2-4%, 12%, 3-12% and others) were not measured with the ruler of
     § Result and are not reproduced here."
Two of those source comments, measured here on AKLR's ruler:
  (a) "128 bands is the measured knee on all three [batch 64, 128, 256] ... 64 and 256 bands still lose 3-12 %."
  (b) "_BAND_MIN_BLOCKS = 1024: Band mode only from this many pages a request: at 64 and 256 the slice path beats it
      (measured, b64 to b256: 0.77-0.88 of aiter in band mode, 0.93-1.06 sliced)."
Arms: the delivered kernel (db2a94175bd6e1d0), bands64/ and bands256/ (band_table set to 64 or 256 bands),
band_any_width/ (_BAND_MIN_BLOCKS = 1: the band path below 1024-page tables too), aiter's kernel. AKLR's timing
inputs (full contexts, pages uniform over the pool), pool 111,670 pages.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "cases__fp8_paged_mqa_logits__01_counter_signals", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [72]}
T = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
HERE = Path(__file__).resolve().parent
POOL = 111670


def place(b, w, **kw):
    return {"op": "fp8_paged_mqa_logits", "n_heads": 64, "batch": b, "n_pages": POOL, "max_blocks": w,
            "context": "full", **kw}


def run():
    k = kb.load_impl(T)
    v = {n: kb.load_dir(HERE / n) for n in ("bands64", "bands256", "band_any_width")}
    places = [(64, 4097), (256, 4097), (64, 512), (256, 512)]
    task = kb.Task(kb.schema_text(T, workloads=[{"batch": b, "n_pages": POOL, "max_blocks": w, "max_seq_len": 64 * w}
                                                for b, w in places]))
    base = task.contract.baseline.baseline
    points, acc = [], {}
    for b, w in places:
        case = kb.case_id({"batch": b, "n_pages": POOL, "max_blocks": w, "max_seq_len": 64 * w})
        names = ["bands64", "bands256"] if w >= 1024 else ["band_any_width"]
        for n, mod in [("delivered", k)] + [(n, v[n]) for n in names]:
            acc[f"{case} {n}"] = kb.accuracy(task, mod.run, case)["logits"]["snr_db"]
            assert acc[f"{case} {n}"] > 30, acc
        call = task.kernel_call(case)
        arms = {"delivered": lambda: k.run(**call), "aiter": lambda: base(**call)}
        for n in names:
            arms[n] = lambda m=v[n]: m.run(**call)
        if (b, w) == (64, 4097):
            arms["delivered (copy)"] = lambda: k.run(**call)
        t = kb.time_arms(task, arms)
        if w >= 1024:
            for n in names:
                points.append(kb.point(place(b, w), t["delivered"], t[n],
                                       labels=("sort prepass + 128-band body", f"sort prepass + {n[5:]}-band body"),
                                       claim="a", original=True, line=72, comment="128 bands is the knee"))
        else:
            points.append(kb.point(place(b, w), t["delivered"], t["band_any_width"],
                                   labels=("slice body (table < 1024 pages)", "sort prepass + 128-band body"),
                                   claim="a", original=True, line=72, comment="_BAND_MIN_BLOCKS"))
            points.append(kb.value(place(b, w, arm="band body"), [a / x for a, x in zip(t["aiter"], t["band_any_width"])],
                                   what="aiter / band-body time", claimed=0.825, unit="x", line=72, original=True))
            points.append(kb.value(place(b, w, arm="slice body"), [a / x for a, x in zip(t["aiter"], t["delivered"])],
                                   what="aiter / slice-body time", claimed=0.995, unit="x", line=72, original=True))
        points.append(kb.point(place(b, w), t["delivered"], t["aiter"],
                               labels=("delivered (band if table >= 1024 else slice)", "aiter deepgemm_fp8_paged_mqa_logits"),
                               line=72))
        if "delivered (copy)" in arms:
            points.append(kb.point(place(b, w), t["delivered"], t["delivered (copy)"],
                                   labels=("band body", "band body (copy)"), control=True, line=72))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "the band count and the 1024-page band threshold of the source comments, on AKLR's ruler"}
