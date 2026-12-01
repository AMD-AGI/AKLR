"""attention/schedule_sync.md, section 10 "Pipelining and DMA", line 235:

"Non-temporal hints on attention operand streams did not pay. (E39) Q nt -0.95% (waves of one workgroup share Q
lines); dkdv Q/dO DMA nt -7.6% (E33) (reused across workgroups); O store nt +0.11% (noise). Before marking a
stream nt, ask whether lanes or waves of one workgroup share its lines."

The kernels of E39 (gpt-oss D=64 forward) and E33 (hd64 backward) are not on this machine. The relation is
measured on the delivered dense fp8 MLA decode producer (96 heads, query length 1, page size 1, batch 8-112):
each of its three global streams marked non-temporal in turn (`fx.generic_load/generic_store(...,
nontemporal=True)`, `nt` verified in the final ISA, registers unchanged at 242 VGPRs):
  - nt_q/:  the Q loads (bf16, one row's 96x576 read by every chunk CTA of that row: reused across workgroups);
  - nt_kv/: the fp8 key gathers (each key read by exactly one CTA; the 16-byte pieces of one key row spread over
            several threads and instructions of that CTA);
  - nt_po/: the bf16 partial-output stores (written once, read back by the combine kernel right after).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [235]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
            "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
NATURAL = {8: 1, 16: 1, 24: 2, 32: 2, 40: 1, 48: 2, 56: 2, 64: 2, 80: 3, 96: 4, 112: 4}
BATCHES = [8, 32, 64, 112]
D = "no nt (delivered)"
ARMS = {"Q loads nt": "nt_q", "key gathers nt": "nt_kv", "partial-output stores nt": "nt_po"}


def run():
    points = []
    task = kb.Task.of_file(TEMPLATE)
    cases = {int(c.split(",")[0].split("=")[1]): c for c in task.cases}
    delivered_dir = kb.unpack_impl(TEMPLATE)
    for batch in BATCHES:
        case = cases[batch]
        arms = {D: kb.load_dir(delivered_dir).run}
        for label, folder in ARMS.items():
            arms[label] = kb.load_dir(HERE / folder).run
        if batch == 32:
            arms[D + ", copy"] = kb.load_dir(delivered_dir).run
        snrs = {label: kb.accuracy(task, fn, case)["output"]["snr_db"] for label, fn in arms.items()}
        for label, snr in snrs.items():
            if snr < snrs[D] - 0.5:
                raise RuntimeError(f"{label} at batch {batch}: output SNR {snr:.2f} dB under the delivered {snrs[D]:.2f}")
        times = kb.time_kernels(task, case, arms)
        place = {"op": "mla_decode_fp8_dense", "n_heads": 96, "query_length": 1, "page_size": 1, "batch": batch,
                 "ctas": NATURAL[batch] * 256}
        for label in ARMS:
            # the statement: nt did not pay (no nt arm faster); E39's Q and O readings were under 1%
            points.append(kb.point({**place, "stream": label.replace(" nt", "")}, times[D], times[label],
                                   labels=(D, label), claim=None, line=235))
        if batch == 32:
            points.append(kb.point(place, times[D], times[D + ", copy"], labels=(D, D + ", copy"), control=True,
                                   line=235))
    return {"points": points, "finding": "non-temporal hints on the Q, key-gather and partial-output streams of the "
                                         "dense fp8 MLA decode producer"}
