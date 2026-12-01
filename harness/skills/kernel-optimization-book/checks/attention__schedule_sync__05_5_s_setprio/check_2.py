"""attention/schedule_sync.md §5 `s_setprio`, line 122:
"With producer waves feeding MFMA waves, raising the MFMA waves can cost; price it per kernel. (E45) On an MLA decode,
priority 2 on them (softmax, or QK and P.V) was 3-7% slower on every shape; on the producers, 1% faster to 3% slower.
(E50) In a HIP producer/consumer micro-benchmark the same priority on the MFMA waves was flat on three of four shapes
and 2.5-3.9% faster on one."

Measured on the delivered dense MLA decode over paged fp8 KV of E45's op (96 heads, page size 1, batch 8..112), as it
is now: one 8-wave workgroup per chunk, 3 logit waves (QK MFMA + softmax, P to LDS) and 5 value waves that convert
the next tile's fp8 keys to bf16 in LDS (the producers) and run P.V MFMA a step behind. The delivered source has no
s_setprio. Arms, each its own folder beside this file:
  dec_base   the delivered source, no s_setprio
  dec_sm2    logit (MFMA) waves at priority 2 over the softmax, 0 elsewhere
  dec_qk2    logit (MFMA) waves at priority 2 over the QK MFMA run, 0 elsewhere
  dec_prod2  value waves at priority 2 over the fp8 -> bf16 conversion and gather (the producer part), 0 elsewhere
"""
import json
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__05_5_s_setprio", "page": "attention/schedule_sync.md",
        "statements": [122]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
            "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
SC = {"head_dim_v": 512, "sm_scale": 0.07216878235340118, "kv_scale": 1.0}
# (batch, table_width): E45's b8 / b48 / b112 at the served cache, and b8 over a short cache (few steps per chunk)
PLACES = [(8, 112431), (48, 112431), (112, 112431), (8, 4096)]
ARMS = ["base", "sm2", "qk2", "prod2"]
NAMES = {
    "base": "no s_setprio (delivered)",
    "sm2": "prio 2 on MFMA (logit) waves over softmax",
    "qk2": "prio 2 on MFMA (logit) waves over QK",
    "prod2": "prio 2 on producer (convert) waves over conversion",
}


def _schema_text(workloads):
    """kb.schema_text with the op's scalars kept (it keeps axes only, and this op needs head_dim_v)."""
    raw = json.loads(open(TEMPLATE).read())
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(SC)} for w in workloads]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    points, notes = [], []
    kernels = {name: kb.load_dir(os.path.join(HERE, f"dec_{name}")) for name in ARMS}
    task = kb.Task(_schema_text([{"batch": b, "n_pages": 760149, "table_width": w} for b, w in PLACES]))
    for b, w in PLACES:
        case = kb.case_id({"batch": b, "n_pages": 760149, "table_width": w})  # task.cases is sorted
        assert case in task.cases, (case, task.cases)
        ref = None
        for name in ARMS:
            acc = kb.accuracy(task, kernels[name].run, case)
            snr = min(v.get("snr_db", -1e9) for v in acc.values())
            notes.append(f"b{b} w{w} {name} snr {snr:.1f} dB")
            ref = snr if ref is None else ref  # the delivered arm comes first: its SNR is the bound
            assert snr > 20 and snr >= ref - 1.0, f"{case} {name}: {acc}"
        runs = {name: kernels[name].run for name in ARMS}
        if (b, w) == (48, 112431):
            runs["base_again"] = kernels["base"].run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "mla_decode", "batch": b, "table_width": w, "n_pages": 760149, "n_heads": 96,
                 "query_length": 1, "page_size": 1, "kv": "fp8"}
        if "base_again" in t:
            points.append(kb.point(place, t["base"], t["base_again"], labels=(NAMES["base"], NAMES["base"] + " (again)"),
                                   control=True, line=122))
        for arm in ("sm2", "qk2"):
            points.append(kb.point(place, t["base"], t[arm], labels=(NAMES["base"], NAMES[arm]), claim="a", line=122,
                                   original=(w == 112431 and b in (8, 112))))
        points.append(kb.point(place, t["base"], t["prod2"], labels=(NAMES["base"], NAMES["prod2"]), claim=None,
                               line=122, original=(w == 112431 and b in (8, 112))))
    return {"points": points, "finding": "; ".join(notes)}
