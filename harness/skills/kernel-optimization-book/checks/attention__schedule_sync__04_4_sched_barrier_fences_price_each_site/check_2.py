"""attention/schedule_sync.md §4, line 101 (E44, E48):
"A source-level LDS read prefetch can collapse; count the reads in flight in the ISA. (E44) On one MLA decode LLVM
sank each read beside its MFMA (depth 4 in source, 2 in flight); `sched_barrier(0)` after each MFMA kept 5, same
VGPRs: +2.6% with `s_setprio(1)` over the run, 1.2-1.8% without. The fence is not a rule: (E48) in a HIP
micro-benchmark it made one of four source forms shallower and none significantly faster."

E44's place is the dense fp8 MLA decode, 96 heads, query_length 1, batch 8..112. The delivered FlyDSL kernel of
that op carries the fence: `rocdl.sched_barrier(0)` after each logits `v_mfma_f32_16x16x32_bf16`, with a QLA=3 deep
`kread` prefetch written in source, and no s_setprio. Arms, each its own folder beside this file:
  dec_base     delivered source unchanged (fence after each logits MFMA)
  dec_nofence  that one fence deleted (the other sched_barriers of the kernel untouched)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import json
import kbcheck as kb

META = {"order": "attention__schedule_sync__04_4_sched_barrier_fences_price_each_site",
        "page": "attention/schedule_sync.md", "statements": [101]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_"
            "has_cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
POOL = {"n_pages": 760149, "table_width": 112431}
PLACES = [dict(batch=b, **POOL) for b in (2, 8, 32, 64, 112)]
FENCE = "sched_barrier(0) after each logits MFMA, prefetch 3 in source (delivered)"
NOFENCE = "no fence after logits MFMAs, prefetch 3 in source"


def run():
    points, notes = [], []
    # kb.schema_text drops the workloads' scalars (head_dim_v, sm_scale, kv_scale) this contract needs: keep them
    raw = json.loads(Path(TEMPLATE).read_text())
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in PLACES]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    task = kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())
    base = kb.load_dir(HERE / "dec_base")
    nof = kb.load_dir(HERE / "dec_nofence")
    for case in task.cases:
        acc0 = kb.accuracy(task, base.run, case)
        acc = kb.accuracy(task, nof.run, case)
        notes.append(f"{case} snr nofence " + ",".join(f"{o}={acc[o]['snr_db']:.1f}" for o in acc)
                     + " base " + ",".join(f"{o}={acc0[o]['snr_db']:.1f}" for o in acc0))
        # bound: the variant must match the delivered kernel's own SNR against the baseline within 1 dB per output
        if not all(acc[o]["snr_db"] >= min(acc0[o]["snr_db"], 200) - 1.0 for o in acc0):
            continue
        times = kb.time_kernels(task, case, {FENCE: base.run, FENCE + " (copy)": base.run, NOFENCE: nof.run})
        place = {"op": "flash_mla_with_kvcache", "kv": "fp8_e4m3", "n_heads": 96, "query_length": 1,
                 "page_size": 1, "kernel": "flydsl dense MLA decode"}
        place.update({k: int(v) for k, v in (kv.split("=") for kv in case.split(","))})
        if case == task.cases[1]:
            points.append(kb.point(place, times[FENCE], times[FENCE + " (copy)"],
                                   labels=(FENCE, FENCE + " (copy)"), control=True, line=101))
        points.append(kb.point(place, times[FENCE], times[NOFENCE], labels=(FENCE, NOFENCE),
                               claim="a", original=place["batch"] in (8, 32, 112), line=101))
    return {"points": points, "notes": notes,
            "finding": "the delivered fp8 MLA decode with and without its sched_barrier(0) after each logits MFMA"}
