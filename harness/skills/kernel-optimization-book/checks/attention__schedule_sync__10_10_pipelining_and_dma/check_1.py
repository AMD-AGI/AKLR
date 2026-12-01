"""attention/schedule_sync.md, section 10 "Pipelining and DMA".

Line 239: "Gather prefetch depth in a split-KV producer (few query rows per head): whether a prologue depth of 2
pays depends on the kernel and the grid; measure it per grid. (E40) ... 1.7-2.7% faster at 384-512 CTAs, 1.4%
slower at 256 (1 per CU) and 0.6-2.5% slower at 576-768; (E54) on a minimal HIP gather producer it was 1.0-5.6%
slower on every grid from 0.75 CTAs per CU up to one full resident round, faster only on some larger grids.
(E41) A steady-state depth >= 2 was 4.6-6.6% slower."

Line 226: "One barrier per iteration needs 2 buffers when every wave reads a buffer in the iteration after its
refill (...), 3 when some waves read it a step later." (E43: the dense fp8 MLA decode, 96 heads, page size 1,
batch 8-112, which is delivered here.)

The GLM-5.2 sparse-MLA producer of E40/E41 and the HIP probe of E54 are not on this machine. The relation is
measured on the delivered split-KV gather producer that is: the dense fp8 MLA decode (96 heads, query length 1,
page size 1: every key gathered through the block table; one CTA per CU resident, 110 KiB of LDS; grid = 1-4
rounds of 256 CTAs chosen by batch). Arms, all bit-identical in output:
  - "gather prologue 2 in flight, steady 1" (delivered): the first two steps' gathers issued before the first
    conversion waits; in the loop each step's gather is issued one step ahead of its conversion.
  - "gather prologue 1 in flight, steady 1" (prime1/): the second step's gather issued only after the first is
    converted (vmcnt(0) between).
  - "gather steady 2 in flight" (steady2/): two steps of gathered keys held in registers, each gather issued
    two steps ahead of its conversion.
  - tiles2/: two rotating LDS key tiles instead of three, one barrier a step: accuracy only (line 226).
The grid is varied two ways: by batch (the kernel's own round table) and by forcing the rounds: 1 at batch
112, and 4 and 8 at batch 8 (short chunks: the prologue is a larger share of each CTA's work).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [239, 226]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
            "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
# batch -> (forced rounds of 256 CTAs or None for the kernel's own table)
PLACES = [(8, None), (40, None), (32, None), (80, None), (112, None), (112, 1), (8, 4), (8, 8)]
NATURAL = {8: 1, 16: 1, 24: 2, 32: 2, 40: 1, 48: 2, 56: 2, 64: 2, 80: 3, 96: 4, 112: 4}
NCU = 256


def _load(folder, rounds):
    mod = kb.load_dir(folder)
    if rounds is not None:
        mod._rounds = lambda rows, r=rounds: r
    return mod


def run():
    points = []
    task = kb.Task.of_file(TEMPLATE)
    cases = {int(c.split(",")[0].split("=")[1]): c for c in task.cases}
    delivered_dir = kb.unpack_impl(TEMPLATE)
    snr_bound = {}
    for batch, forced in PLACES:
        case = cases[batch]
        rounds = forced or NATURAL[batch]
        arms = {
            "gather prologue 2 in flight, steady 1 (delivered)": _load(delivered_dir, forced).run,
            "gather prologue 1 in flight, steady 1": _load(HERE / "prime1", forced).run,
            "gather steady 2 in flight": _load(HERE / "steady2", forced).run,
        }
        if (batch, forced) == (32, None):
            arms["gather prologue 2 in flight, steady 1 (delivered), copy"] = _load(delivered_dir, forced).run
        snrs = {}
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)
            snrs[label] = acc["output"]["snr_db"]
        bound = snrs["gather prologue 2 in flight, steady 1 (delivered)"]
        snr_bound[batch] = bound
        for label, snr in snrs.items():
            if snr < bound - 0.5:
                raise RuntimeError(f"{label} at batch {batch}: output SNR {snr:.2f} dB under the delivered {bound:.2f}")
        times = kb.time_kernels(task, case, arms)
        place = {"op": "mla_decode_fp8_dense", "n_heads": 96, "query_length": 1, "page_size": 1, "batch": batch,
                 "ctas": rounds * NCU, "ctas_per_cu": rounds, "resident_ctas_per_cu": 1,
                 "grid": "forced" if forced else "kernel's own"}
        d = "gather prologue 2 in flight, steady 1 (delivered)"
        # line 239, E54: prologue depth 2 slower within one resident round (1 CTA per CU here), faster beyond it;
        # E40: slower at 1 per CU, faster at 1.5-2 per CU, slower at 2.25-3 per CU
        claim_prime = "a" if rounds == 1 else ("b" if rounds == 2 else None)
        points.append(kb.point(place, times["gather prologue 1 in flight, steady 1"], times[d],
                               labels=("gather prologue 1 in flight, steady 1", d), claim=claim_prime, line=239))
        # E41: steady-state depth 2 slower than 1
        points.append(kb.point(place, times[d], times["gather steady 2 in flight"],
                               labels=(d, "gather steady 2 in flight"), claim="a", line=239))
        if (batch, forced) == (32, None):
            points.append(kb.point(place, times[d], times[d + ", copy"], labels=(d, d + ", copy"),
                                   control=True, line=239))
    # line 226: two rotating tiles with the value waves one step behind the logit waves
    for batch in (8, 112):
        case = cases[batch]
        place = {"op": "mla_decode_fp8_dense", "n_heads": 96, "query_length": 1, "page_size": 1, "batch": batch}
        for label, folder in (("3 rotating LDS key tiles, 1 barrier a step (delivered)", delivered_dir),
                              ("2 rotating LDS key tiles, 1 barrier a step", HERE / "tiles2")):
            acc = kb.accuracy(task, kb.load_dir(folder).run, case)
            points.append(kb.value({**place, "arm": label}, [acc["output"]["snr_db"]], what="output SNR against baseline",
                                   unit="dB", line=226, original=True))
            points.append(kb.value({**place, "arm": label}, [acc["lse"]["snr_db"]], what="lse SNR against baseline",
                                   unit="dB", line=226, original=True))
    return {"points": points,
            "finding": "gather prefetch depth on the delivered dense fp8 MLA decode producer, per grid; "
                       "two rotating tiles break the output when the value waves run a step behind"}
