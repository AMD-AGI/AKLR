"""Shared arms of this order's checks: the two A/B kernels of p2 (copied here from /shared/ab_kernels) and
variants of p2B made by setting its module constants after loading (each load is its own module, so its own
functools caches and its own FlyDSL kernel names).

  p2B, request-major forced:  PAGE_MAJOR_MIN_BATCH = 10**9  (one single-wave workgroup a run of one request's pages,
                              the request's query in registers: the case page's design)
  p2B, page-major forced:     PAGE_MAJOR_MIN_BATCH = 1      (a workgroup owns a range of physical pages and serves
                              every reference to them)
  p2B, page-major, queries from global memory: LDS_BYTES = 0 at compile time, so neither the early, late nor
                              hybrid LDS staging is chosen (cap 1536 references a workgroup instead of 3072)
"""
import math
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOGITS = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/"
          "2abcc1688769e0b3.json")
SNR_MIN_DB = 30.0  # the case page's accuracy bound (SQNR 30 dB); the kernels read 40+ dB where checked


def p2A():
    return kb.load_dir(os.path.join(HERE, "p2A"))


def p2B(**consts):
    module = kb.load_dir(os.path.join(HERE, "p2B"))
    for name, value in consts.items():
        assert hasattr(module, name), name
        setattr(module, name, value)
    return module


def request_major():
    return p2B(PAGE_MAJOR_MIN_BATCH=10**9)


def page_major():
    return p2B(PAGE_MAJOR_MIN_BATCH=1)


def page_major_global_q():
    return p2B(PAGE_MAJOR_MIN_BATCH=1, LDS_BYTES=0)


def task(batch, n_pages, max_blocks=4845):
    return kb.Task(kb.schema_text(LOGITS, workloads=[{"batch": batch, "n_pages": n_pages, "max_blocks": max_blocks,
                                                      "max_seq_len": 64 * max_blocks}]))


def sharing(batch, n_pages, max_blocks=4845):
    """Expected page references / distinct pages of a call whose tables are uniform over the pool (with
    replacement, as AKLR draws them), and the distinct pages' bytes."""
    refs = batch * max_blocks
    distinct = n_pages * (1.0 - math.exp(-refs / n_pages))
    return round(refs / distinct, 3), round(distinct * 8448 / 2**20, 1)


def place(batch, n_pages, max_blocks=4845):
    ratio, mib = sharing(batch, n_pages, max_blocks)
    return {"op": "fp8_paged_mqa_logits", "n_heads": 32, "page_size": 64, "batch": batch, "n_pages": n_pages,
            "max_blocks": max_blocks, "refs_per_distinct_page": ratio, "distinct_page_MiB": mib,
            "pool_MiB": round(n_pages * 8448 / 2**20)}


def checked(t, arms):
    """Every arm's output against the baseline's before it is timed; raises below SNR_MIN_DB."""
    case = t.cases[0]
    snrs = {}
    for label, module in arms.items():
        report = kb.accuracy(t, module.run, case)["logits"]
        snr = report.get("snr_db", -math.inf)
        if not (snr >= SNR_MIN_DB):
            raise RuntimeError(f"{label} at {case}: {report}")
        snrs[label] = round(snr, 1) if math.isfinite(snr) else "inf"
    return case, snrs
