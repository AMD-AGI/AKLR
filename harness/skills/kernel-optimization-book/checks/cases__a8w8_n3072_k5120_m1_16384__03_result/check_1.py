"""cases/a8w8_n3072_k5120_m1_16384.md, section "Result", the table at line 160 and the two sentences under it:
 both kernels of the page are faster than the baseline function at every m measured;
 the first kernel (k_nobook) is the faster of the two at m 1, 256, 4096 and 16384, the second (k_book) at m 1024
 and 2048; at m 8 and 64 they are 1.5-2.0% apart and the page states no winner;
 aiter's own FlyDSL 8-wave kernel, through aiter's adapter, is slower than the baseline up to m 1024 and faster
 from m 2048 (the tuned table has no row for N 3072 x K 5120, so the baseline is not that kernel).
Arms, each at every listed m on the same tensors: the two kernels, aiter's 8-wave kernel through
`aiter.ops.flydsl.gemm_a8w8_blockscale` where it accepts the call, and the op's baseline (on tensors of its own, as
the library's bench times it). Fp8 block-scaled GEMM, N 3072, K 5120, B in the 16x16 shuffle."""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "cases__a8w8_n3072_k5120_m1_16384__03_result", "page": "cases/a8w8_n3072_k5120_m1_16384.md",
        "statements": [160]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
            "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k4096/78e6bbcadf087b68.json")
AXES = {"n": 3072, "k": 5120}
MS = [1, 8, 64, 256, 1024, 2048, 4096, 16384]
OP = "gemm_a8w8_blockwise_scaled"


def aiter_8wave():
    """aiter's own kernel behind its adapter, as a kernel `run`; None when this aiter has none for a shuffled B."""
    try:
        from aiter.ops.flydsl import gemm_a8w8_blockscale as adapter
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import kernels_by_name
    except ImportError:
        return None, None
    name = next((n for n, k in sorted(kernels_by_name.items()) if k.preshuffle_b), None)
    if name is None:
        return None, None

    def run(*, a, b, a_scale, b_scale, out, **_):
        adapter.run_gemm_a8w8_blockscale(a, b, a_scale, b_scale, out, name, preshuffle_b=True)

    return run, adapter


def run():
    book, nobook = kb.load_dir(HERE / "k_book"), kb.load_dir(HERE / "k_nobook")
    eight, adapter = aiter_8wave()
    task = kb.Task(kb.schema_text(TEMPLATE, axes=AXES, workloads=[{"m": m} for m in MS]))
    points, notes = [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        place = {"op": OP, **AXES, "m": m, "b": "16x16 shuffled"}
        arms = {"book": book.run, "nobook": nobook.run}
        for label, kernel in (("book", book.run), ("nobook", nobook.run)):
            notes.append(f"m={m} {label} accuracy {kb.accuracy(task, kernel, case)}")
        call = task.kernel_call(case)
        if eight is not None and adapter.is_supported(call["a"], call["b"], call["out"], True):
            try:
                notes.append(f"m={m} aiter 8-wave accuracy {kb.accuracy(task, eight, case)}")
                arms["aiter_8wave"] = eight
            except Exception as error:  # the adapter refuses a layout: recorded, the arm is left out
                notes.append(f"m={m} aiter 8-wave not timed: {type(error).__name__}: {str(error)[:160]}")
        if m == MS[0]:
            arms["book_again"] = book.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        points.append(kb.point(place, t["book"], t["baseline"], claim="a", original=True, line=160,
                               labels=("the page's second kernel: split-K at small m, its own LDS-pipelined tiles at m 256-1024, a "
                                       "port of aiter's 8-wave kernel from m 2048", "aiter baseline function")))
        points.append(kb.point(place, t["nobook"], t["baseline"], claim="a", original=True, line=160,
                               labels=("the page's first kernel: split-K to m 1024 and a port of aiter's 8-wave kernel "
                                       "above", "aiter baseline function")))
        # at m 8 and 64 the two are 1.5-2.0% apart, the edge of what the ruler separates: the page states no winner
        claim = {1: "b", 8: None, 64: None, 256: "b", 1024: "a", 2048: "a", 4096: "b", 16384: "b"}[m]
        points.append(kb.point(place, t["book"], t["nobook"], claim=claim, original=True, line=160,
                               labels=("the page's second kernel (k_book)", "the page's first kernel (k_nobook)")))
        if "aiter_8wave" in t:
            points.append(kb.point(place, t["aiter_8wave"], t["baseline"], claim="a" if m >= 2048 else "b",
                                   original=True, line=160,
                                   labels=("aiter's FlyDSL 8-wave kernel through aiter's adapter",
                                           "aiter baseline function")))
        if "book_again" in t:
            points.append(kb.point(place, t["book"], t["book_again"], labels=("the page's second kernel", "the same again"),
                                   control=True, line=160))
        for label, what in (("book", "the page's second kernel"), ("nobook", "the page's first kernel"),
                            ("baseline", "aiter baseline function")):
            points.append(kb.value(place, t[label], what=f"{what}, time", line=160))
        notes.append(f"m={m} us: " + ", ".join(f"{label} {sorted(v)[len(v) // 2]:.2f}" for label, v in t.items()))
    return {"points": points, "finding": "; ".join(n for n in notes if " us: " in n), "notes": notes}

