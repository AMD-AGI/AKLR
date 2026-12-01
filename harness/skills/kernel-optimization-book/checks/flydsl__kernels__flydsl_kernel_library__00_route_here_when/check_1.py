"""flydsl/kernels/flydsl_kernel_library.md, § Route here when, line 50 (no evidence cited):
"You are about to write a FlyDSL GEMM and should first check whether aiter has one for the dtype."

The line is a routing instruction; what it implies an author would act on is that aiter's FlyDSL GEMM for the
dtype is a starting point worth having. Measured here for bf16: aiter's flydsl_hgemm called directly (one fixed
config per m range, aiter_hgemm/kernel.py) against the op's baseline (aiter gemm_a16w16 with its tuned table)
and, at N 1024 x K 7168, against the delivered FlyDSL kernel for that shape. Axes: m (1..4096: tiles against
256 CUs), N x K (B of 14 MiB at 1024 x 7168 and 28 MiB at 7168 x 2048, both past the 4 MiB L2)."""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__00_route_here_when",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [50]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
AITER = "aiter flydsl_hgemm at its tuned row config (atomic split-K per row)"
BASE = "baseline gemm_a16w16 (tuned table)"
DELIV = "delivered FlyDSL n1024 k7168 (GEMV / wave-split-K MFMA)"


def _m(case):
    return int(dict(kv.split("=") for kv in case.split(","))["m"])


def run():
    points = []
    aiter = kb.load_dir(HERE / "aiter_hgemm")
    delivered = kb.load_impl(TEMPLATE)
    for n, k, ms in ((1024, 7168, (1, 16, 128, 512)), (4096, 4096, (1, 128)), (7168, 2048, (1, 4096))):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = _m(case)
            arms = {"aiter": aiter.run}
            with_delivered = n == 1024 and k == 7168 and m <= 128    # the delivered kernel's own workloads
            if with_delivered:
                arms["delivered"] = delivered.run
            for label, fn in arms.items():
                acc = kb.accuracy(task, fn, case)
                assert acc["out"]["snr_db"] >= 40, (label, case, acc)   # both read 47 dB or more against the baseline
            if n == 4096 and m == 128:
                arms["aiter_again"] = aiter.run
            t = kb.time_kernels(task, case, arms, baseline=True)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            points.append(kb.point(place, t["aiter"], t["baseline"], labels=(AITER, BASE), claim=None,
                                   original=False, line=50))
            if with_delivered:
                points.append(kb.point(place, t["aiter"], t["delivered"], labels=(AITER, DELIV), claim=None,
                                       original=False, line=50))
            if "aiter_again" in t:
                points.append(kb.point(place, t["aiter"], t["aiter_again"], labels=(AITER, AITER + " (again)"),
                                       control=True, line=50))
    return {"points": points, "finding": "At every (n, k, m) where aiter's tuned table has a gfx950 flydsl row, "
            "the baseline is that FlyDSL HGEMM (direct call ties it); the delivered FlyDSL kernel at N 1024 x K 7168 "
            "beats it at m 1 and 16 and loses at m 128; past aiter's flydsl rows (N 7168 x K 2048, m 4096) the "
            "nearest row's config is far slower than the baseline's non-FlyDSL kernel."}
