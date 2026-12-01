"""attention/schedule_sync.md §4, lines 91 (E9, E10, E11) and 96 (E12):
91: "Cluster-boundary fences do work. (E9) Removing the fence at the head of a memory cluster: -1.5% ...; (E10)
Deleting (not relaxing) the fence before the row-sum MFMAs inside a compute cluster cost 2.5% ... (E11) on the other
forward partial masks read -0.15 to -0.50%: price each site."
96: "A register fence inside a compute cluster may relax to `0x008`. (E12) Three such fences relaxed together: +3.1%
... all of it from the D=128 cell at 2 waves/SIMD ... noise at 3 (D=64)."

The forwards of E9-E12 (FlyDSL dualwave_swp bf16 attention, gpt-oss) are not on this machine, and the dualwave_swp
fp8 MLA prefill that is here has no fences but those around s_barrier (check_1). The delivered fp8 dense MLA decode
(96 heads, query_length 1) has both kinds, so the relations are measured there. Arms, each its own folder:
  dec_base     delivered
  dec_bnd_del  the two sched_barrier(0) between the PV compute cluster (pv_step) and the key conversion / gather
               memory cluster (conv_loop_part) of the main loop deleted (one per wave role)
  dec_bnd008   the same two fences relaxed to 0x008
  dec_lg008    the register fence after each logits MFMA (compute cluster, QLA=3 read prefetch) relaxed to 0x008
  dec_pv008    the register fence after each PV MFMA (compute cluster) relaxed to 0x008
"""
import sys; sys.path.insert(0, "/exp")
import json
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__04_4_sched_barrier_fences_price_each_site",
        "page": "attention/schedule_sync.md", "statements": [91, 96]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_"
            "has_cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
POOL = {"n_pages": 760149, "table_width": 112431}
PLACES = [dict(batch=b, **POOL) for b in (2, 8, 32, 112)]
BASE = "delivered fences (mask 0)"
ARMS = {"dec_bnd_del": ("compute/memory cluster-boundary fences deleted", 91),
        "dec_bnd008": ("compute/memory cluster-boundary fences relaxed to 0x008", 91),
        "dec_lg008": ("fence after each logits MFMA relaxed to 0x008", 96),
        "dec_pv008": ("fence after each PV MFMA relaxed to 0x008", 96)}


def task_of(places):
    # kb.schema_text drops the workloads' scalars (head_dim_v, sm_scale, kv_scale) this contract needs: keep them
    raw = json.loads(Path(TEMPLATE).read_text())
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in places]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def run():
    points, notes = [], []
    task = task_of(PLACES)
    base = kb.load_dir(HERE / "dec_base")
    arms = {n: kb.load_dir(HERE / n) for n in ARMS}
    for case in task.cases:
        acc0 = kb.accuracy(task, base.run, case)
        runs = {BASE: base.run, BASE + " (copy)": base.run}
        for n, k in arms.items():
            acc = kb.accuracy(task, k.run, case)
            notes.append(f"{case} {n} snr " + ",".join(f"{o}={acc[o]['snr_db']:.1f}" for o in acc)
                         + " base " + ",".join(f"{o}={acc0[o]['snr_db']:.1f}" for o in acc0))
            # bound: the delivered kernel's own SNR against the baseline, within 1 dB per output
            if all(acc[o]["snr_db"] >= min(acc0[o]["snr_db"], 200) - 1.0 for o in acc0):
                runs[ARMS[n][0]] = k.run
        times = kb.time_kernels(task, case, runs)
        place = {"op": "flash_mla_with_kvcache", "kv": "fp8_e4m3", "n_heads": 96, "query_length": 1,
                 "page_size": 1, "kernel": "flydsl dense MLA decode"}
        place.update({k: int(v) for k, v in (kv.split("=") for kv in case.split(","))})
        if case == task.cases[1]:
            points.append(kb.point(place, times[BASE], times[BASE + " (copy)"], labels=(BASE, BASE + " (copy)"),
                                   control=True, line=91))
        for n, (label, line) in ARMS.items():
            if label not in times:
                continue
            # 91 says a cluster-boundary fence pays (the delivered arm a is faster); 96 says the
            # register fence may relax to 0x008 (the relaxed arm a is faster)
            if line == 91:
                points.append(kb.point(place, times[BASE], times[label], labels=(BASE, label), claim="a",
                                       original=False, line=line))
            else:
                points.append(kb.point(place, times[label], times[BASE], labels=(label, BASE), claim="a",
                                       original=False, line=line))
    return {"points": points, "notes": notes,
            "finding": "cluster-boundary and in-cluster register sched_barrier fences of the fp8 MLA decode, "
                       "deleted or relaxed to 0x008, against the delivered mask-0 fences across batch"}
