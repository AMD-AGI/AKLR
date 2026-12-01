"""gemm/wait_free_fold.md, section "When it applies", line 189 (unmarked):
"The result stays bitwise reproducible if the fold adds in a fixed order (split index), never in arrival order."

Both halves on the N 6144 x K 16384 split-K kernel (delivered gemm_n6144_k16384, same tiles and splits):
  fixed order: the delivered last-arrival fold, which adds the planes in split index order
  arrival order: atomic_k16384, each split atomically adds (fp32 atomic add, agent scope) its partial into one
                 zeroed fp32 plane, so the additions happen in the order the splits arrive; then a copy to bf16
Readings: elements of the bf16 output that differ bitwise from call 1, over 19 repeat calls on the same inputs
(no timing: these are counts, not times).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__03_when_it_applies", "page": "gemm/wait_free_fold.md", "statements": [189]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
SNR_MIN = 70.0


def _diffs(kernel, m, k, calls=20):
    import torch
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn((6144, k), device="cuda", dtype=torch.bfloat16, generator=g)
    outs = []
    for _ in range(calls):
        o = torch.empty((m, 6144), device="cuda", dtype=torch.bfloat16)
        kernel.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=o)
        outs.append(o)
    torch.cuda.synchronize()
    return [float((o.view(torch.int16) != outs[0].view(torch.int16)).sum().item()) for o in outs[1:]]


def run():
    points = []
    ms = (32, 64, 128)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 16384}, workloads=[{"m": m} for m in ms]))
    arms = {"fixed split-index order (last-arrival fold)": kb.load_dir(HERE / "fold_k16384"),
            "arrival order (fp32 atomic add per split)": kb.load_dir(HERE / "atomic_k16384")}
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, ker in arms.items():
            acc = kb.accuracy(task, ker.run, case)["out"]
            assert acc["snr_db"] >= SNR_MIN and acc["nonfinite_match"], (case, label, acc)
            points.append(kb.value({"op": "gemm", "n": 6144, "k": 16384, "m": m, "arm": label}, _diffs(ker, m, 16384),
                                   what="output elements differing bitwise from call 1, 19 repeat calls",
                                   claimed=None, unit="elements", line=189))
    return {"points": points, "finding": "bitwise repeatability, fixed-order fold vs arrival-order atomic adds"}
