"""Statement 4 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on the
page), second half: "... what the time above the bound is (tiles fewer than CUs, the launch, the A ring, the store)
and which change removes most of it." No evidence ids.

p3A (the best kernel at m 512-2048, check_1) with its table knobs, against the same builder with one mechanism
taken out or one structure changed, at N 3072, K 1024: the store not overlapped with the last K step (EARLY 0,
EPF 0), no K-start rotation across XCDs (KROT 0), a three-deep ring instead of four (m 512), and K split in two
over a tile twice as large (SPLIT 2: 128 tiles x 2 halves = 256 workgroups, the halves summed through an fp32
workspace), the change that gives each CU's output the same work with twice the MFMA per loaded element."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [4]}
C = c.A_CFG
VARIANTS = {
    512: {"store not overlapped (EARLY 0, EPF 0)": {**C[512], "EARLY": 0, "EPF": 0},
          "no K-start rotation (KROT 0)": {**C[512], "KROT": 0, "KROT_MODE": 0},
          "ring 3 deep instead of 4": {**C[512], "RING": 3},
          "split-K 2 on 128x96 tiles, fp32 workspace": dict(BM=128, BN=96, GROUP_N=8, WM=4, WN=1, SPLIT=2,
                                                             ONE_TILE=True)},
    1024: {"store not overlapped (EARLY 0, EPF 0)": {**C[1024], "EARLY": 0, "EPF": 0},
           "no K-start rotation (KROT 0)": {**C[1024], "KROT": 0, "KROT_MODE": 0},
           "split-K 2 on 128x192 tiles, fp32 workspace": dict(BM=128, BN=192, GROUP_N=8, SPLIT=2, ONE_TILE=True)},
    2048: {"store not overlapped (EARLY 0, EPF 0)": {**C[2048], "EARLY": 0, "EPF": 0},
           "no K-start rotation (KROT 0)": {**C[2048], "KROT": 0, "KROT_MODE": 0}},
}


def run():
    points = []
    for m, variants in VARIANTS.items():
        table = "p3A table %dx%d (ring, KROT, store under last step)" % (C[m]["BM"], C[m]["BN"])
        arms = {table: c.a_run(C[m])}
        arms.update({"p3A " + name: c.a_run(cfg) for name, cfg in variants.items()})
        c.race(points, {"op": "gemm", "n": 3072, "k": 1024, "m": m}, table, arms, line=4, claim=None)
    ctl = c.a_run(C[512])
    c.compare(points, {"op": "gemm", "n": 3072, "k": 1024, "m": 512}, {"p3A": ctl, "p3A (again)": ctl},
              labels=("p3A", "p3A (again)"), claim=None, line=4, control=True)
    return {"points": points, "finding": "what each mechanism of p3A is worth at m 512-2048, and split-K 2"}
