"""flydsl/flydsl_repo_tests.md, section 7, line 226 (no evidence cited):
"`checkAllclose(a, b, rtol=1e-2, atol=1e-2, tol_err_ratio=0.05)` returns the fraction of elements outside
`torch.isclose` (0 when all pass); `tol_err_ratio` only picks the log message. `verify_output(...)` passes when under
5% of the elements mismatch, **or** when 1 - 2Sxy / S(x^2 + y^2) <= 2e-3, so a few wrong tiles pass it"

FlyDSL's tests/test_common.py is not on this machine; aiter's `aiter.test_common.checkAllclose` (installed; the page
says FlyDSL's file is copied from aiter) is exercised here. `verify_output` is in no file on this machine: its
acceptance rule is taken as the page states it, and applied to a real bf16 GEMM output (aiter's baseline at
n=1024, k=7168, m=128) with 1, 4 and 16 of its 16x16 output tiles overwritten with garbage.
No timing: the points are values (fractions), not readings of the GPU's clock.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__11_7_how_flydsl_measures", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [226]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def _verify_output_as_page_says(c_out, c_ref, atol=1e-2, rtol=1e-2, logits_diff_threshold=2e-3):
    import torch
    x, y = c_out.double(), c_ref.double()
    mismatch = 1.0 - torch.isclose(x, y, atol=atol, rtol=rtol).double().mean().item()
    diff = 1.0 - 2.0 * (x * y).sum().item() / (x * x + y * y).sum().item()
    return (mismatch < 0.05) or (diff <= logits_diff_threshold), mismatch, diff


def run():
    import torch
    from aiter.test_common import checkAllclose
    points, notes = [], []
    torch.manual_seed(0)
    # checkAllclose: the returned value at two tol_err_ratio settings, on a pair with 3% of elements off
    a = torch.randn(1000, 1000)
    b = a.clone()
    idx = torch.randperm(a.numel())[:30000]
    b.view(-1)[idx] += 1.0
    for tol in (0.05, 0.01, 0.5):
        got = checkAllclose(a, b, tol_err_ratio=tol, printLog=True)
        points.append(kb.value({"op": "checkAllclose", "mismatch_true": 0.03, "tol_err_ratio": tol}, [float(got)],
                               what="returned fraction", claimed=0.03, unit="fraction", line=226))
    points.append(kb.value({"op": "checkAllclose", "mismatch_true": 0.0}, [float(checkAllclose(a, a.clone()))],
                           what="returned value when all close", claimed=None, unit="fraction", line=226))
    # verify_output's rule, as the page gives it, on a GEMM output with wrong 16x16 tiles
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 128}]))
    with kb.card():
        ref = task.contract.baseline.baseline(**task.api_call(task.cases[0]))["out"].float().cpu()
    tiles = [(r, c) for r in range(0, 128, 16) for c in range(0, 1024, 16)]
    for wrong in (1, 4, 16, 64):
        bad = ref.clone()
        for r, c in tiles[:: max(1, len(tiles) // wrong)][:wrong]:
            bad[r:r + 16, c:c + 16] = torch.randn(16, 16) * 100.0
        passed, mismatch, diff = _verify_output_as_page_says(bad, ref)
        notes.append(f"{wrong} of {len(tiles)} tiles wrong: mismatch {mismatch:.4f}, diff {diff:.3g}, passes={passed}")
        points.append(kb.value({"op": "verify_output (page's rule)", "n": 1024, "k": 7168, "m": 128,
                                "wrong_tiles": wrong, "tiles": len(tiles)}, [1.0 if passed else 0.0],
                               what="passes (1) or fails (0)", claimed=1.0 if mismatch < 0.05 else None,
                               unit="bool", line=226))
    return {"points": points, "finding": "; ".join(notes)}
