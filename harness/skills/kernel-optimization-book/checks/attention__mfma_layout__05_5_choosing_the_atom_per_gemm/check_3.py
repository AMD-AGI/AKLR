"""attention/mfma_layout.md §5, line 135 (evidence E22), the low-work end of check_1 (same arms, tiny batch and context):
"P·V with few query rows per head (an MLA decode producer): `16x16x32`, not `16x16x16bf16_1k` (half the MAC rate,
§1). There the switch alone, with the operand orientation unchanged, cut 5.7–7.4% of producer time in one producer
and 13–26% in another whose P·V runs on dedicated value waves (E22)."
Also serves line 139 ("rank atoms on wall time ...") only as far as wall time is the ruler used here.

Arms: the delivered dense fp8 MLA decode (96 heads, q len 1, page size 1, cache_seqlens; P·V on 7 dedicated value
waves) as delivered, with one v_mfma_f32_16x16x32_bf16 per value tile and head tile (pv_x32/), and the same kernel
with that MFMA replaced by two v_mfma_f32_16x16x16bf16_1k over the two k halves of each lane's 8 values (pv_1k/):
same LDS reads, same operand orientation, same accumulators; ISA 156 x 16x16x16 + 72 x 16x16x32 (QK), 242 VGPR,
0 spill. Both arms give the same SNR against the baseline (61 / 57 dB on output).
Axes: batch (CTAs against 256 CUs: _rounds()), context length table_width (cache_seqlens uniform in [1, tw]:
steps per chunk, i.e. how much of the time is the MFMA loop rather than the conversion / combine).
Timed: the whole run (producer + combine kernel), not the producer alone as in E22.
"""
import json
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__mfma_layout__05_5_choosing_the_atom_per_gemm", "page": "attention/mfma_layout.md",
        "statements": [135]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
            "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
NP = 760149
PLACES = [(1, 64), (1, 512), (2, 128), (1, 2048), (16, 256)]
CONTROL = (1, 64)
MIN_SNR = 55.0  # the delivered kernel's own output SNR is 57-61 dB at these places


def schema(workloads):
    """kb.schema_text drops the workloads' scalars (head_dim_v, sm_scale, kv_scale), which this op needs."""
    raw = json.load(open(TEMPLATE))
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in workloads]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    p = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(p, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    task = kb.Task(schema([{"batch": b, "n_pages": NP, "table_width": tw} for b, tw in PLACES]))
    x32 = kb.load_dir(os.path.join(HERE, "pv_x32"))
    k1 = kb.load_dir(os.path.join(HERE, "pv_1k"))
    points, notes = [], []
    for case in task.cases:
        axes = dict(kv.split("=") for kv in case.split(","))
        b, tw = int(axes["batch"]), int(axes["table_width"])
        for label, k in (("x32", x32), ("1k", k1)):
            acc = kb.accuracy(task, k.run, case)
            snr = acc["output"]["snr_db"]
            notes.append(f"{case} {label} snr {snr:.1f}")
            if not snr >= MIN_SNR:
                raise RuntimeError(f"{label} wrong at {case}: {acc}")
        arms = {"pv 16x16x32": x32.run, "pv 2x16x16x16bf16_1k": k1.run}
        if (b, tw) == CONTROL:
            arms["pv 16x16x32 (control)"] = x32.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "mla", "contract": "flash_mla_with_kvcache dense fp8", "n_heads": 96, "query_length": 1,
                 "page_size": 1, "batch": b, "table_width": tw, "n_pages": NP,
                 "structure": "P·V on 7 dedicated value waves"}
        points.append(kb.point(place, t["pv 16x16x32"], t["pv 2x16x16x16bf16_1k"],
                               labels=("pv 16x16x32", "pv 2x16x16x16bf16_1k"), claim="a",
                               original=False, line=135))
        if (b, tw) == CONTROL:
            points.append(kb.point(place, t["pv 16x16x32"], t["pv 16x16x32 (control)"],
                                   labels=("pv 16x16x32", "pv 16x16x32 (control)"), control=True, line=135))
    return {"points": points, "finding": "P·V atom 16x16x32 vs two 16x16x16bf16_1k in the delivered dense fp8 MLA "
                                         "decode; accuracy: " + "; ".join(notes)}
