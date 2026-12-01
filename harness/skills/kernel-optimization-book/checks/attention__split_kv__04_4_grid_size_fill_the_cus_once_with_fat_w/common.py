"""Shared by the checks of this order: the task at a batch, the arms, an SNR gate, one paired timing of all arms."""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
SRC = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_cache_"
       "seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
NCU = 256
_ROUNDS = ((16, 1), (32, 2), (40, 1), (64, 2), (80, 3))


def delivered_rounds(rows):
    return next((r for top, r in _ROUNDS if rows <= top), 4)


def task():
    """The delivered kernel's own workloads (batch 8..112, its scalars; schema_text would drop the scalars)."""
    return kb.Task.of_file(SRC)


def case_of(t, batch):
    return next(c for c in t.cases if c.split(",")[0] == f"batch={batch}")


def arm(name):
    return kb.load_impl(SRC) if name == "delivered" else kb.load_dir(HERE / name)


def gated(t, case, names):
    """The arms whose output passes against the baseline; prints every arm's accuracy. The bound: the arm's output
    SNR within 3 dB of the delivered kernel's own at this case (57 dB here), its lse SNR above 120 dB, non-finite
    entries where the baseline has them."""
    kernels, ref = {}, None
    for n in names:
        k = arm(n)
        acc = kb.accuracy(t, k.run, case)
        snr, lse = acc["output"]["snr_db"], acc["lse"]["snr_db"]
        print(case, n, "output %.1f dB, lse %.1f dB" % (snr, lse), flush=True)
        if n == "delivered":
            ref = snr
        if acc["output"]["nonfinite_match"] and acc["lse"]["nonfinite_match"] and lse > 120 and snr >= ref - 3.0:
            kernels[n] = k.run
        else:
            print("DROPPED", case, n, flush=True)
    return kernels


def place(batch, **extra):
    return {"op": "flash_mla_with_kvcache", "kv": "fp8", "n_heads": 96, "query_length": 1, "page_size": 1,
            "batch": batch, "cache_seqlens": "uniform 1..112431", "num_cu": NCU, **extra}
