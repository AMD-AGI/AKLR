"""flydsl/attention.md line 121 (lds §8 Addresses, unmarked):
"An offset is a runtime value as soon as one of its terms is a runtime value while the kernel is traced;
`fx.block_idx` is always a runtime value. In the card's case (E18 there) the d-tile index had been taken from
`block_idx.z`; the fix computes it in a helper that returns a Python int on the path where it is static
(`if const_expr(<no D split>)`), so only the variant that needs the runtime index pays for runtime offsets."

The relation measured: what a runtime `block_idx.z` term in the LDS read offsets costs against the same offsets as
Python ints. Kernel: the bf16 LDS-ring GEMM of /shared/ab_kernels/p1A (N 896, K 7168, ring path at m >= 4), every
MFMA operand read from LDS with `ds_read_b128`. The card's attention kernel is not on this machine. Arms (each a
copy of p1A's kernel.py, one edit in the ring builder `_build_sr`; grid z is 1, so the term is 0 and the output
is unchanged):
  static   - p1A as delivered: slot and fragment offsets are Python ints (immediate offsets)
  rt_read  - `block_idx.z * (R*LB)` added to every read's offset (runtime GEP per read)
  rt_base  - the same term added once to the A/B base pointers, reads keep their int offsets
  rt_xor   - every read offset XORed with the runtime term after the constant (attention/lds.md §8's bad order)
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__attention__05_lds_8_addresses", "page": "flydsl/attention.md", "statements": [121]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [8, 64, 128, 256]
ARMS = {"rt_read": "runtime block_idx.z term in every LDS read offset",
        "rt_base": "runtime block_idx.z term folded once into the LDS base pointer",
        "rt_xor": "LDS read offset XORed with runtime block_idx.z term after the constant"}
STATIC = "LDS read offsets as Python ints (immediate)"


def run():
    points = []
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": m} for m in MS]))
    ks = {v: kb.load_dir(os.path.join(HERE, v)) for v in ["static", *ARMS]}
    for case in task.cases:
        m = int(case.split("=")[1])
        ref = kb.accuracy(task, ks["static"].run, case)["out"]["snr_db"]
        for v, k in ks.items():
            snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
            assert snr >= ref - 1.0 and snr > 40, (case, v, snr, ref)
        fns = {v: k.run for v, k in ks.items()}
        fns["static_again"] = ks["static"].run
        t = kb.time_kernels(task, case, fns)
        place = {"op": "gemm", "n": 896, "k": 7168, "m": m, "kernel": "p1A LDS ring (bf16 MFMA 16x16x32)"}
        for v, label in ARMS.items():
            # the statement implies the runtime-offset arm pays: claim 'b' (the static arm) is faster
            points.append(kb.point(dict(place, variant=v), t[v], t["static"], labels=(label, STATIC),
                                   claim="b", original=False, line=121))
        if m == 64:
            points.append(kb.point(dict(place, variant="control"), t["static_again"], t["static"],
                                   labels=(STATIC + " (again)", STATIC), control=True, line=121))
    return {"points": points,
            "finding": "a runtime block_idx.z term in the LDS read offsets of an LDS-ring GEMM, added (per read or "
                       "in the base) or XORed, against Python-int offsets"}
