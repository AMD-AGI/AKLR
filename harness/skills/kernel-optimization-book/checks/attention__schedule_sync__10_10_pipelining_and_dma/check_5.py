"""attention/schedule_sync.md, section 10 "Pipelining and DMA", line 216:

"A second LDS buffer hides latency; where it lost, the cost was throughput. ... (E38) on a dual-wave forward,
deepening the ring to drop one barrier lost 2.2% (LDS doubled, spills 4 -> 9; the deeper ring alone cost 1.65%)."

The kernels of E33-E38 (attention backward dQ / dK-dV kernels, a sparse-MLA dQ kernel, a gpt-oss forward) are not
on this machine. The part of the statement a kernel here can decide is "a deeper ring, by itself, costs": measured
on the delivered dense fp8 MLA decode producer (96 heads, query length 1, page size 1), whose three rotating bf16
key tiles and one barrier a step are the minimum for its schedule (value waves a step behind the logit waves; see
check_1 for two tiles). tiles4/ deepens the ring to four tiles with the same one barrier a step (LDS 110 -> 147 KiB,
still one CTA per CU; registers unchanged). Output checked equal to the delivered kernel's SNR before timing.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [216]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
            "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
NATURAL = {8: 1, 16: 1, 24: 2, 32: 2, 40: 1, 48: 2, 56: 2, 64: 2, 80: 3, 96: 4, 112: 4}
D3 = "3 rotating key tiles, 1 barrier a step (delivered)"
D4 = "4 rotating key tiles, 1 barrier a step"


def run():
    points = []
    task = kb.Task.of_file(TEMPLATE)
    cases = {int(c.split(",")[0].split("=")[1]): c for c in task.cases}
    delivered_dir = kb.unpack_impl(TEMPLATE)
    for batch in (8, 32, 64, 112):
        case = cases[batch]
        arms = {D3: kb.load_dir(delivered_dir).run, D4: kb.load_dir(HERE / "tiles4").run}
        if batch == 32:
            arms[D3 + ", copy"] = kb.load_dir(delivered_dir).run
        snrs = {label: kb.accuracy(task, fn, case)["output"]["snr_db"] for label, fn in arms.items()}
        if snrs[D4] < snrs[D3] - 0.5:
            raise RuntimeError(f"4 tiles at batch {batch}: SNR {snrs[D4]:.2f} under {snrs[D3]:.2f}")
        times = kb.time_kernels(task, case, arms)
        place = {"op": "mla_decode_fp8_dense", "n_heads": 96, "query_length": 1, "page_size": 1, "batch": batch,
                 "ctas": NATURAL[batch] * 256, "resident_ctas_per_cu": 1}
        points.append(kb.point(place, times[D3], times[D4], labels=(D3, D4), claim="a", line=216))
        if batch == 32:
            points.append(kb.point(place, times[D3], times[D3 + ", copy"], labels=(D3, D3 + ", copy"),
                                   control=True, line=216))
    return {"points": points, "finding": "a deeper LDS ring with no barrier removed on the dense fp8 MLA decode"}
