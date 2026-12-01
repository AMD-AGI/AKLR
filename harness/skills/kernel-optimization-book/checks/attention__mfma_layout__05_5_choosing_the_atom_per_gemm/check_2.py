"""attention/mfma_layout.md §5, line 135 (evidence E22), second producer type:
"P·V with few query rows per head (an MLA decode producer): `16x16x32`, not `16x16x16bf16_1k` (half the MAC rate,
§1). There the switch alone, with the operand orientation unchanged, cut 5.7–7.4% of producer time in one producer
[whose waves run QK and P·V] and 13–26% in another whose P·V runs on dedicated value waves (E22)."

Arms: the delivered DeepSeek-V4 sparse fp8 MLA decode (64 heads, 128 + 1024 indices, page 256 / extra page 64;
dequantised to f16 in LDS), whose many.py waves run both QK and P·V (32-key chunks), as delivered with one
v_mfma_f32_16x16x32_f16 per (dim tile, head tile) in P·V (sp_x32/), and the same kernel with that MFMA replaced by
two v_mfma_f32_16x16x16f16 over the two k halves of each lane's 8 values (sp_k16/): same LDS reads, same operand
orientation. The f16 pair is the f16 form of the statement's bf16 pair (K=32 against the half-rate K=16 atom).
many.py serves batch * 64 / 64 > 8 groups, i.e. batch > 8; at batch <= 8 both arms run the identical few.py.
Axes: batch (groups against 256 CUs), pool size (n_pages: indices spread over L2/MALL).
Timed: the whole run (producer + combine), not the producer alone as in E22.
"""
import json
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__mfma_layout__05_5_choosing_the_atom_per_gemm", "page": "attention/mfma_layout.md",
        "statements": [135]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_extra_extra_idx_"
            "extra_lens_sinks_kv_cache_float8_e4m3fn_extra_kv_cache_float8_e4m3fn_padded_pages_query_length1_"
            "n_heads64_page_size256_n_indices128_extra_page_size64_n_extra_indices1024/b647749e7a066a56.json")
PLACES = [(16, 5145, 51442), (32, 5145, 51442), (64, 5229, 52289), (128, 5229, 52289), (16, 1501, 15005),
          (8, 5145, 51442)]
CONTROL = (64, 5229, 52289)
MIN_SNR = 40.0


def schema(workloads):
    """kb.schema_text drops the workloads' scalars (sm_scale, kv_scale), which this op needs."""
    raw = json.load(open(TEMPLATE))
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in workloads]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    p = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(p, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    task = kb.Task(schema([{"batch": b, "n_pages": n, "n_extra_pages": e} for b, n, e in PLACES]))
    x32 = kb.load_dir(os.path.join(HERE, "sp_x32"))
    k16 = kb.load_dir(os.path.join(HERE, "sp_k16"))
    points, notes = [], []
    for case in task.cases:
        axes = dict(kv.split("=") for kv in case.split(","))
        b, n, e = int(axes["batch"]), int(axes["n_pages"]), int(axes["n_extra_pages"])
        snrs = {}
        for label, k in (("x32", x32), ("k16", k16)):
            acc = kb.accuracy(task, k.run, case)
            snrs[label] = acc["output"]["snr_db"]
            notes.append(f"{case} {label} snr {snrs[label]:.1f}")
        if not snrs["k16"] >= min(MIN_SNR, snrs["x32"] - 1.0):
            raise RuntimeError(f"k16 wrong at {case}: {snrs}")
        arms = {"pv 16x16x32_f16": x32.run, "pv 2x16x16x16f16": k16.run}
        if (b, n, e) == CONTROL:
            arms["pv 16x16x32_f16 (control)"] = x32.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "mla", "contract": "flash_mla_with_kvcache sparse dsv4 fp8", "n_heads": 64,
                 "query_length": 1, "n_indices": 128, "n_extra_indices": 1024, "batch": b, "n_pages": n,
                 "n_extra_pages": e,
                 "structure": "waves run QK and P·V (many.py)" if b > 8 else "few.py: arms identical"}
        points.append(kb.point(place, t["pv 16x16x32_f16"], t["pv 2x16x16x16f16"],
                               labels=("pv 16x16x32_f16", "pv 2x16x16x16f16"), claim="a" if b > 8 else "tie",
                               original=False, line=135))
        if (b, n, e) == CONTROL:
            points.append(kb.point(place, t["pv 16x16x32_f16"], t["pv 16x16x32_f16 (control)"],
                                   labels=("pv 16x16x32_f16", "pv 16x16x32_f16 (control)"), control=True,
                                   line=135))
    return {"points": points, "finding": "P·V atom 16x16x32_f16 vs two 16x16x16f16 in the delivered sparse MLA "
                                         "decode (QK and P·V on the same waves); accuracy: " + "; ".join(notes)}
