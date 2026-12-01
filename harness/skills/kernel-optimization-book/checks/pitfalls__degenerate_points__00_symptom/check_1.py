"""pitfalls/degenerate_points.md, Symptom, line 16 (E1, E2):
"A FlashMLA kernel for a bf16 KV cache, 8 query tokens and 96 heads was recorded at 1.25-2.56x over aiter's Gluon MLA
decode at its 11 benchmark sizes (E2), and timed 1.4-1.6x faster than it on a benchmark size's inputs at batch 4 and 8,
where every request holds 8 KV rows; at the same batch with 2.9K-7.3K KV rows per request it was 4.6-8.7x slower (E1)."

Arms: the delivered FlyDSL kernel (fixed-8-row fast path + serial 8-row-chunk slow path, f6f727be6a8dd6e8) against
the op's baseline (aiter mla_gluon). Axis: KV rows per request (8 = the benchmark's degenerate inputs, where the
cu_seqlens sampler has no spare rows; 16, 512, ~4.4K = realistic, the lengths drawn by the schema's cu_seqlens
sampler from table_width total) and batch.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import json

META = {"order": "pitfalls__degenerate_points__00_symptom", "page": "pitfalls/degenerate_points.md", "statements": [16]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_causal_bf16_lse_has_block_table_"
            "has_cu_seqlens_k_kv_cache_bfloat16_query_length8_n_heads96_page_size1/f6f727be6a8dd6e8.json")
SCALARS = {"head_dim_v": 512, "sm_scale": 0.07216878235340118, "kv_scale": 1.0}

# (batch, mean rows per request, pool pages): rows 8 with pool = 8*batch is the benchmark size itself
PLACES = [(1, 8, 8), (4, 8, 32), (8, 8, 64), (14, 8, 112),       # benchmark sizes (E2 / E1 first arm)
          (8, 8, 65536),                                          # 8 rows each, serving-size pool
          (8, 16, 65536), (8, 512, 65536),                        # realistic lengths, short
          (4, 4352, 65536), (8, 4352, 65536)]                     # E1 second arm: 512-8192 rows, mean ~4.4K


def workload(batch, rows, pages):
    return {"batch": batch, "n_pages": pages, "table_width": batch * rows, "n_offsets": batch + 1}


def schema_with_scalars(axes):
    """kb.schema_text, keeping the workload's scalars (head_dim_v, sm_scale, kv_scale), which it drops."""
    raw = json.loads(open(TEMPLATE).read())
    raw["workloads"] = [{"axes": dict(axes), "scalars": dict(SCALARS)}]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    at = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(at, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    points, notes = [], []
    kernel = kb.load_impl(TEMPLATE)
    for batch, rows, pages in PLACES:
        task = kb.Task(schema_with_scalars(workload(batch, rows, pages)))
        case = task.cases[0]
        call = task.kernel_call(case)
        lens = (call["cu_seqlens_k"][1:] - call["cu_seqlens_k"][:-1]).tolist()
        acc = kb.accuracy(task, kernel.run, case)
        notes.append(f"{case}: lengths {min(lens)}-{max(lens)}, accuracy {acc}")
        print(notes[-1], flush=True)
        arms = {"FlyDSL fixed-8-row fast path + serial slow path": kernel.run}
        if (batch, rows) == (4, 8):
            arms["same kernel, second label"] = kernel.run
        times = kb.time_kernels(task, case, arms, baseline=True)
        place = {"op": "mla", "batch": batch, "n_pages": pages, "table_width": batch * rows,
                 "n_offsets": batch + 1, "rows_per_request": rows, "rows_min": min(lens), "rows_max": max(lens)}
        k = times["FlyDSL fixed-8-row fast path + serial slow path"]
        # the statement: kernel faster at 8 rows (benchmark inputs), baseline faster at realistic lengths
        points.append(kb.point(place, k, times["baseline"],
                               labels=("FlyDSL fixed-8-row fast path + serial slow path", "aiter mla_gluon"),
                               claim="a" if rows == 8 else "b", original=(batch in (4, 8) and rows in (8, 4352) and pages != 65536 or rows == 4352),
                               line=16, accuracy=acc, lengths=lens))
        if "same kernel, second label" in times:
            points.append(kb.point(place, k, times["same kernel, second label"],
                                   labels=("FlyDSL kernel", "same kernel, second label"), control=True, line=16))
        print(points[-1], flush=True)
    return {"points": points, "notes": notes,
            "finding": "delivered FlyDSL MLA kernel vs aiter mla_gluon across KV rows per request (8 = benchmark inputs)"}
