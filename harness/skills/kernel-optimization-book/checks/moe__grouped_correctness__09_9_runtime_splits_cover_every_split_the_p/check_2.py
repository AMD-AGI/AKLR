"""moe/grouped_correctness.md, section 9, line 142 (E13):
"Gate a split hand-off on a grid larger than one dispatch round: (field, E13) racy dense variants reported error 0
on grids that fit the device at once (../gemm/small_m.md §4)."
E13: racy split-K variants reported err 0.00000 on the fully co-resident grids (1,32 / 1,128 / 48,32) (dense bf16
small-M split-K GEMM, aiter fork base 5a11152e2) -- that fork's kernels are not on this machine.

Measured on a model kernel kept beside this check (racy.py, Triton): bf16 split-K GEMM, fp32 C, with a hand-off
that assumes residency -- the split that dispatches last stores its partial plainly and raises a flag; the others
poll the flag with a cap and then atomically add. The correct arm atomically adds every split into a zeroed C.
Axis: workgroups in the grid against how many fit on the device at once (256 CUs x workgroups per CU, which the
tile size sets: 64x64 and 128x128 tiles here). Per place: the racy arm's max |err| / max |ref| over 3 calls, whether
the 3 calls were bitwise identical (a determinism gate), and the correct arm's error. Every call runs inside
kb.quiet() so that the pad's kernels hold no CUs (they would change residency).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import racy  # noqa: E402

META = {"order": "moe__grouped_correctness__09_9_runtime_splits_cover_every_split_the_p",
        "page": "moe/grouped_correctness.md", "statements": [142]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (M, N, K, splits, tile): grid = ceil(M/tile) * ceil(N/tile) * splits
PLACES = [(1, 2048, 8192, 32, 64), (64, 1024, 8192, 8, 64), (64, 8192, 8192, 8, 64), (64, 10240, 8192, 8, 64),
          (64, 12288, 8192, 8, 64), (64, 32768, 8192, 8, 64), (1024, 16384, 4096, 4, 64),
          (128, 4096, 8192, 8, 128), (128, 8192, 8192, 8, 128), (128, 16384, 8192, 8, 128),
          (128, 32768, 8192, 8, 128)]


def run():
    import torch
    kb.take_gpu()
    torch.manual_seed(0)
    points = []
    for M, N, K, S, T in PLACES:
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        ref = a.float() @ b.float()
        g = racy.Gemm(M, N, K, S, BM=T, BN=T, BK=64)
        place = {"op": "gemm", "m": M, "n": N, "k": K, "split_k": S, "tile": T, "grid": g.grid,
                 "grid_per_cu": round(g.grid / 256, 2)}
        outs, errs, safe = [], [], []
        for _ in range(3):
            with kb.quiet():
                c = g(a, b, safe=False)
                torch.cuda.synchronize()
            outs.append(c)
            errs.append(((c - ref).abs().max() / ref.abs().max()).item())
            with kb.quiet():
                c = g(a, b, safe=True)
                torch.cuda.synchronize()
            safe.append(((c - ref).abs().max() / ref.abs().max()).item())
        same = float(all(torch.equal(outs[0], o) for o in outs[1:]))
        points.append(kb.value(place, errs, what="racy hand-off: max|err|/max|ref|", unit="rel", line=142))
        points.append(kb.value(place, safe, what="atomic-add arm: max|err|/max|ref|", unit="rel", line=142))
        points.append(kb.value(place, [same], what="racy hand-off: 3 calls bitwise identical (1=yes)", unit="flag",
                               line=142))
        del a, b, ref, g, outs
    # the ruler's control: the atomic-add arm timed under two labels
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    a = torch.randn(64, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    g = racy.Gemm(64, 8192, 8192, 8)
    t = kb.time_arms(task, {"x": lambda: g(a, b, safe=True), "y": lambda: g(a, b, safe=True)})
    points.append(kb.point({"op": "gemm", "m": 64, "n": 8192, "k": 8192, "split_k": 8, "tile": 64}, t["x"], t["y"],
                           labels=("atomic-add split-K", "atomic-add split-K (same)"), control=True, line=142))
    return {"points": points, "finding": "the racy hand-off is exact (error equal to the correct arm's) while the "
            "grid fits on the device at once and wrong by 66-94% beyond, with bitwise-identical repeats on both sides"}
