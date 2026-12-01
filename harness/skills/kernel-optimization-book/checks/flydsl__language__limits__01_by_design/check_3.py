"""flydsl/language/limits.md, section "By design", line 51 (E1, E2), the workaround it gives:
"Workaround: `with fx.fastmath("contract")` (or "fast") around hot math, or flyc.compile[{"fastmath": ...}]."
The page measures instruction counts only (check_1 reproduces them). This check times what the workaround buys:
an elementwise f32x4 kernel (fastmath/kern.py) doing R rounds of exp2 (default against fastmath="fast") or of
mul+add (default against fastmath("contract")), 32 Mi f32 in and out (128 MiB each, read from HBM), R = 1, 8, 64:
R = 1 is bound by memory, R = 64 by the VALU.
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fastmath"))
META = {"order": "flydsl__language__limits__01_by_design", "page": "flydsl/language/limits.md", "statements": [51]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N = 32 * 1024 * 1024
LABELS = {"exp2_default": "exp2 rounds, default fx.exp2 (range reduction)", "exp2_fast": "exp2 rounds, fastmath fast",
          "fma_default": "mul+add rounds, default (v_pk_mul + v_pk_add)", "fma_contract": "mul+add rounds, fastmath contract (v_pk_fma)"}


def run():
    import torch
    import kern
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    nblk = N // 4 // kern.BLOCK
    a = (torch.rand(N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) * 2 - 1)
    points, notes = [], []
    for slow, fast in (("exp2_default", "exp2_fast"), ("fma_default", "fma_contract")):
        for R in (1, 8, 64):
            fns = {}
            for mode in (slow, fast):
                f = kern.build(mode, R)
                o = torch.empty(N, device="cuda")
                with kb.card():
                    f(a, o, nblk, torch.cuda.current_stream()); torch.cuda.synchronize()
                ref = kern.reference(a, mode, R)
                err = float(((o.double() - ref).abs() / ref.abs().clamp_min(1e-3)).max())
                notes.append(f"{mode} R={R}: max rel error against float64 torch {err:.2e}")
                points.append(kb.value({"op": "elementwise_f32x4", "n": N, "rounds": R, "variant": LABELS[mode],
                                        "what": "max rel err"}, [err], what=f"max rel error ({LABELS[mode]})",
                                       unit="ratio", line=51))
                fns[mode] = (lambda f=f, o=o: f(a, o, nblk, torch.cuda.current_stream()))
            arms = {"slow": fns[slow], "fast": fns[fast]}
            control = slow == "exp2_default" and R == 64
            if control:
                arms["slow_again"] = fns[slow]
            t = kb.time_arms(task, arms, rounds=16)
            place = {"op": "elementwise_f32x4", "n": N, "rounds": R, "math": slow.split("_")[0]}
            points.append(kb.point(place, t["fast"], t["slow"], labels=(LABELS[fast], LABELS[slow]), claim="a",
                                   line=51))
            if control:
                points.append(kb.point(place, t["slow"], t["slow_again"], labels=(LABELS[slow], LABELS[slow] + " (same arm)"),
                                       control=True, line=51))
    return {"points": points, "finding": " | ".join(notes)}
