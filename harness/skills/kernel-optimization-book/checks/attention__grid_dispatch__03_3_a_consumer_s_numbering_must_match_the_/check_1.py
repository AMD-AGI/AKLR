"""attention/grid_dispatch.md line 89 (section 3, evidence E10):

"A kernel that reads another kernel's output should give the reads of one row to the XCD that wrote it. A split-KV
combine with a 1-D row-major grid (`row * blocks_per_row + b`) spread each row's reads over `min(blocks_per_row, 8)`
L2 domains, while the producer owned `split * seq + token`. A 2-D grid `(seq, blocks_per_row, 1)` makes the flat id
`b * seq + row`, the producer's form: 18.6% and 7.0% faster on two decode shapes, ~0.5% faster where the producer's
own traffic had already evicted the partials. It is a pure permutation."

E10's kernel (aiter's FlyDSL `mla_decode_combine` of a GLM-5.2 sparse-MLA decode) is not on this machine. The same
relation is measured on the delivered FlyDSL sparse-MLA decode (flash_mla_with_kvcache, 64 heads, dsv4 fp8, 128
sparse indices; with and without an 8256-index extra cache), whose producer grid is (rows, groups): flat id
`group * rows + row`, and whose combine grid is (heads=64, rows): flat id `row * 64 + head`, XCD = head % 8, so a
row's partials, all written on XCD row % 8 when rows % 8 == 0, are read on all 8 XCDs. The arm under test swaps
the combine grid to (rows, heads): flat id `head * rows + row`, the producer's form (a pure permutation; outputs
compared bit for bit).
"""
import sys; sys.path.insert(0, "/exp")
import json
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__03_3_a_consumer_s_numbering_must_match_the_",
        "page": "attention/grid_dispatch.md", "statements": [89]}

HERE = Path(__file__).resolve().parent
SPARSE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_sinks_kv_cache_"
          "float8_e4m3fn_padded_pages_query_length1_n_heads64_page_size256_n_indices128/30ca5406afa323e5.json")
EXTRA = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_extra_extra_idx_"
         "extra_lens_sinks_kv_cache_float8_e4m3fn_extra_kv_cache_float8_e4m3fn_padded_pages_query_length1_n_heads64_"
         "page_size256_n_indices128_extra_page_size2_n_extra_indices8256/09f5a6dd679e5878.json")
EXTRA512 = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_extra_extra_idx_"
            "extra_lens_sinks_kv_cache_float8_e4m3fn_extra_kv_cache_float8_e4m3fn_padded_pages_query_length1_n_heads64_"
            "page_size256_n_indices128_extra_page_size64_n_extra_indices512/e80a8786cd629998.json")
# (template, extra indices, rows). Axes: rows % 8 (== 0: every partial of a row was written on XCD row % 8, so the
# row-fast combine reads all of it locally; 14 and 60 do not), and the partial bytes against the 4 MiB L2 per XCD:
# 256 KiB per row without the extra cache (64 rows: 2 MiB per XCD, 256 rows: 8 MiB), 1.25 MiB per row slot space
# with 512 extra indices, ~16 MiB per row slot space with 8256 (past L2 at any batch).
PLACES = [(SPARSE, 0, 8), (SPARSE, 0, 14), (SPARSE, 0, 32), (SPARSE, 0, 60), (SPARSE, 0, 64), (SPARSE, 0, 128),
          (SPARSE, 0, 256), (EXTRA512, 512, 8), (EXTRA512, 512, 64), (EXTRA, 8256, 8), (EXTRA, 8256, 64)]
LABELS = ("combine grid (rows, heads), row-fast: producer's numbering", "combine grid (heads, rows), head-fast")


def schema(template, axes):
    """The template's own schema narrowed to one workload (kb.schema_text drops the workload's scalars, sm_scale
    and kv_scale, which this op needs): the template's first workload's scalars with these axes."""
    raw = json.loads(Path(template).read_text())
    raw["workloads"] = [{**raw["workloads"][0], "axes": dict(axes)}]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    import torch

    head_fast = kb.load_dir(HERE / "comb_head_fast")   # the delivered kernel.py, unchanged
    row_fast = kb.load_dir(HERE / "comb_row_fast")     # the same with the combine grid swapped
    points, notes = [], []
    for template, n_extra, rows in PLACES:
        pages = {"batch": rows, "n_pages": 11167}
        if n_extra:
            pages["n_extra_pages"] = 111670
        task = kb.Task(schema(template, pages))
        case = task.cases[0]
        acc = {lab: kb.accuracy(task, k.run, case) for lab, k in (("head_fast", head_fast), ("row_fast", row_fast))}
        snr = {lab: min(v["snr_db"] for v in a.values()) for lab, a in acc.items()}
        assert snr["row_fast"] >= min(snr["head_fast"], 30.0) - 0.5, (case, acc)
        call = task.kernel_call(case)
        head_fast.run(**call); ref = [call["output"].clone(), call["lse"].clone()]
        row_fast.run(**call); torch.cuda.synchronize()
        identical = torch.equal(ref[0], call["output"]) and torch.equal(ref[1], call["lse"])
        assert identical, f"{case}: the permuted combine is not bit-identical"
        notes.append(f"{case}: SNR head-fast {snr['head_fast']:.1f} dB, row-fast {snr['row_fast']:.1f} dB, bit-identical")
        times = kb.time_kernels(task, case, {"row": row_fast.run, "head": head_fast.run})
        place = {"op": "flash_mla_with_kvcache", "n_heads": 64, "n_indices": 128, "n_extra_indices": n_extra,
                 "batch": rows, "rows_mod_8": rows % 8,
                 "partial_slot_kib_per_row": head_fast._slots(128) * 64 + (head_fast._slots(n_extra) * 64 if n_extra else 0)}
        points.append(kb.point(place, times["row"], times["head"], labels=LABELS, claim="a", line=89))
        if template == SPARSE and rows == 8:
            ctl = kb.time_kernels(task, case, {"x": head_fast.run, "y": head_fast.run})
            points.append(kb.point(place, ctl["x"], ctl["y"], labels=("head-fast combine", "head-fast combine, again"),
                                   control=True, line=89))
    gaps = ", ".join(f"b{p['place']['batch']}/x{p['place']['n_extra_indices']}: {p['gap_pct']:+.1f}%"
                     for p in points if not p.get("control"))
    return {"points": points, "notes": notes,
            "finding": f"whole-call time of the head-fast combine over the row-fast one (positive: row-fast faster): {gaps}"}
