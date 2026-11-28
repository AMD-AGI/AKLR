"""flydsl/kernels/flydsl_kernel_library.md, "Split-K: how each family reduces", lines 91 and 92 (evidence E1):

  91 HGEMM: split 0 writes zero (or the bias) into C ... every split rounds its partial to the output dtype and adds
     it into C with a bf16x2 `atomicrmw fadd` ... "not bitwise reproducible at split-K >= 3, or at split-K 2 with a
     bias. Measured at M x N x K = 16 x 2048 x 6144: 400 of 400 repeats differed from the first at split-K 2 with a
     bias and at 3, 4 and 8; none at split-K 1, or 2 without a bias (E1). At other shapes such cells differed in
     323-400 of 400 and one in none, so a clean run proves nothing."
  92 small-M HGEMM: "the same, measured the same way (E1)."

E1: aiter flydsl_hgemm at aiter dbd8bf5, bf16, K=6144, N=400 repeats per cell, each output compared bitwise with
the first call's.

Arms (no timing; the ruler is bytes of the output over REPEATS launches on the same inputs):
  * "carried HGEMM": aiter dbd8bf5's splitk_hgemm.py (the file line 91 cites), carried verbatim by the delivered
    kernel gemm_n3584_k512/243648f4674e3d98 and copied to carried_hgemm/; split 0 preloads C with zero or the bias,
    every split adds its bf16-rounded partial with packed bf16 atomic fadd.
  * "served aiter": aiter.ops.flydsl.gemm_kernels.flydsl_hgemm of the aiter this stack imports (ft policy, gfx950
    kernel gemm_a16w16_gfx950.py), which also reduces split-K with packed atomics but adds the bias into the first
    K slice's fp32 accumulator instead of preloading C with it.
small_m_hgemm.py (line 92's kernel) exists in no repository on this machine and is not measured.
Reading per place: how many of REPEATS launches differ bitwise from the first (E1's metric), plus distinct outputs.
Every arm's output is checked against an fp32 reference (SNR dB, held to >= 30 dB; split 1 reads ~55 dB).
"""
import math
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__03_split_k_how_each_family_reduces",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [91, 92]}
HERE = os.path.dirname(os.path.abspath(__file__))
REPEATS = 400
MIN_SNR = 30.0
SERVED_CFG = dict(block_m=32, block_n=64, block_k=64, m_waves=1, n_waves=2)
# (arm, m, n, k, split, bias)
PLACES = [
    ("carried", 16, 2048, 6144, 1, False), ("carried", 16, 2048, 6144, 2, False),
    ("carried", 16, 2048, 6144, 2, True), ("carried", 16, 2048, 6144, 3, False),
    ("carried", 16, 2048, 6144, 4, False), ("carried", 16, 2048, 6144, 8, False),
    ("carried", 1, 2048, 6144, 2, True), ("carried", 1, 2048, 6144, 3, False),
    ("carried", 16, 512, 6144, 3, False), ("carried", 16, 512, 6144, 8, False),
    ("carried", 16, 16384, 6144, 3, False), ("carried", 16, 16384, 6144, 4, False),
    ("carried", 64, 2048, 6144, 3, False),
    ("served", 16, 2048, 6144, 1, False), ("served", 16, 2048, 6144, 2, False),
    ("served", 16, 2048, 6144, 2, True), ("served", 16, 2048, 6144, 3, False),
    ("served", 16, 2048, 6144, 8, False), ("served", 1, 2048, 6144, 3, False),
    ("served", 16, 2048, 6144, 4, False), ("served", 16, 16384, 6144, 3, False),
]


def repeat_bytes(launch, out):
    import torch
    first, distinct, differing = None, set(), 0
    with kb.card():
        for i in range(REPEATS):
            if i % 50 == 0:  # one quiet block per 50 launches
                block = kb.quiet(); block.__enter__()
            out.fill_(float("nan"))
            launch()
            bits = out.view(torch.int16).clone()
            if i % 50 == 49:
                torch.cuda.synchronize(); block.__exit__(None, None, None)
            distinct.add(hash(bits.cpu().numpy().tobytes()))
            if first is None:
                first = bits
            elif not torch.equal(bits, first):
                differing += 1
    return differing, len(distinct)


def run():
    import torch
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm
    carried = kb.load_dir(os.path.join(HERE, "carried_hgemm"))
    points, notes = [], []
    for arm, m, n, k, split, has_bias in PLACES:
        g = torch.Generator(device="cuda").manual_seed(1000 * m + n + split)
        a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
        b = torch.randn(n, k, generator=g, device="cuda").to(torch.bfloat16)
        bias = torch.randn(n, generator=g, device="cuda").to(torch.bfloat16) if has_bias else None
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        if arm == "carried":
            fn = carried.make(split, has_bias=has_bias)
            launch = lambda: fn(a=a, b=b, bias=bias, out=out)
        else:
            launch = lambda: flydsl_hgemm(a, b, out=out, bias=bias, split_k=split, **SERVED_CFG)
        launch(); torch.cuda.synchronize()
        ref = a.float() @ b.float().T + (bias.float() if has_bias else 0)
        noise = float(((out.float() - ref) ** 2).sum()); sig = float((ref ** 2).sum())
        snr = 10 * math.log10(sig / noise) if noise else float("inf")
        assert snr >= MIN_SNR, f"{arm} m{m} n{n} S{split} bias{has_bias}: SNR {snr:.1f} dB"
        differing, n_distinct = repeat_bytes(launch, out)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "split_k": split, "bias": has_bias,
                 "arm": "carried splitk_hgemm (aiter dbd8bf5), C preloaded with zero/bias, bf16x2 atomic fadd"
                 if arm == "carried" else "served aiter flydsl_hgemm ft, bias in first K slice, packed atomic"}
        original = arm == "carried" and m == 16 and n == 2048
        claimed = 0 if (split == 1 or (split == 2 and not has_bias)) else REPEATS - 1  # E1's "400 of 400": every repeat after the first
        points.append(kb.value(place, [differing], what=f"launches of {REPEATS} differing bitwise from the first",
                               unit="launches", claimed=(claimed or None) if original else None, line=91,
                               statement_says=claimed if original else None,
                               original=original, control=(split == 1), snr_db=snr, distinct=n_distinct))
        points.append(kb.value(place, [n_distinct], what=f"distinct outputs over {REPEATS} launches",
                               unit="outputs", line=91, original=original, control=(split == 1), snr_db=snr))
        notes.append(f"{arm} m{m} n{n} k{k} S{split} bias{int(has_bias)}: {differing}/{REPEATS} differ, "
                     f"{n_distinct} distinct, snr {snr:.1f} dB")
        print(notes[-1], flush=True)
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    print(run()["finding"])
