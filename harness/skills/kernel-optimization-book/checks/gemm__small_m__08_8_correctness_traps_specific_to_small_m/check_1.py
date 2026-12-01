"""gemm/small_m.md line 466, section 8 (no evidence cited):
"- **N tail:** a store vector must be wholly in or out of N (keep `n % 8 == 0` for 16 B bf16 stores), and every
launch-shape calculation must use `ceil(N / tile_n)`."

Arms, all built from the m <= 16 kernel of the delivered Triton GEMM gemm_n6144_k2048/8307d207feb8e734
(tailprobe/kernel.py, 32-column N tiles):
  floor grid, no N predicate   as delivered: n // 32 workgroups
  ceil grid, element predicate ceil(n / 32) workgroups, each column stored when < N
  ceil grid, 16 B vector predicate on its first column (a vector straddling N is stored whole)
  ceil grid, 16 B vector predicate on the whole vector (a vector straddling N is dropped)
Accuracy (SNR in dB against the baseline, or against an fp32 torch product where the gemm contract does not admit
the shape: its domain requires n % 8 == 0 for bf16) is the reading; the timing points price the element predicate
and the ceil grid at a shape where N is a multiple of the tile.
"""
import sys; sys.path.insert(0, "/exp")
import math
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__small_m__08_8_correctness_traps_specific_to_small_m", "page": "gemm/small_m.md",
        "statements": [466]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n6144_k2048/8307d207feb8e734.json"
ARMS = {"floor grid, no N predicate": ("floor", "none"), "ceil grid, element N predicate": ("ceil", "elem"),
        "ceil grid, 16 B vector stored if it starts < N": ("ceil", "vec_start"),
        "ceil grid, 16 B vector stored if wholly < N": ("ceil", "vec_whole")}


def arm(grid, store):
    module = kb.load_dir(HERE / "tailprobe")
    module.CFG.update(grid=grid, store=store, probe="none")
    return module


def snr(got, ref):
    d = got.double() - ref.double()
    noise = float((d * d).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((ref.double() ** 2).sum()) / noise)


def run():
    import torch
    points, notes = [], []
    modules = {label: arm(*cfg) for label, cfg in ARMS.items()}
    # inside the contract (n % 8 == 0): n a multiple of the 32-column tile, and not
    for n in (6144, 6136, 2056):
        for m in (1, 16):
            task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": 2048}, workloads=[{"m": m}],
                                          language="triton"))
            case = task.cases[0]
            for label, module in modules.items():
                try:
                    s = kb.accuracy(task, module.run, case)["out"]["snr_db"]
                except Exception as error:  # noqa: BLE001
                    s, notes = -math.inf, notes + [f"n={n} m={m} {label}: {error}"]
                points.append(kb.value({"op": "gemm", "n": n, "k": 2048, "m": m, "n_mod_32": n % 32,
                                        "n_mod_8": n % 8, "arm": label}, [max(min(s, 999.0), -999.0)],
                                       what="SNR", unit="dB", line=466, original=False))
    # outside the contract (n % 8 != 0): fp32 torch product as the reference, a sentinel past the buffer's end
    for n in (6140, 6142):
        for m in (1, 4, 16):
            torch.manual_seed(0)
            a = torch.randn(m, 2048, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")
            ref = a.float() @ b.float().T
            for label, module in modules.items():
                if label.startswith("floor"):
                    continue
                big = torch.full((m * n + 64,), 1024.0, dtype=torch.bfloat16, device="cuda")
                out = big[: m * n].view(m, n)
                module.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                torch.cuda.synchronize()
                past = int((big[m * n:] != 1024.0).sum())
                wrong = int(((out.float() - ref).abs() > 1.0).any(0).sum())
                points.append(kb.value({"op": "gemm", "n": n, "k": 2048, "m": m, "n_mod_32": n % 32,
                                        "n_mod_8": n % 8, "arm": label}, [min(snr(out.float(), ref), 999.0)],
                                       what="SNR vs fp32", unit="dB", line=466, original=False,
                                       columns_wrong=wrong, elements_written_past_buffer=past))
                notes.append(f"n={n} m={m} {label}: {wrong} columns wrong, {past} elements past the buffer")
    # the price of doing it right where it is not needed: n a multiple of the tile, the delivered shape
    for m in (1, 16):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 2048}, workloads=[{"m": m}],
                                      language="triton"))
        case = task.cases[0]
        f, e = modules["floor grid, no N predicate"], modules["ceil grid, element N predicate"]
        t = kb.time_kernels(task, case, {"floor": f.run, "floor again": f.run, "ceil": e.run})
        place = {"op": "gemm", "n": 6144, "k": 2048, "m": m}
        points.append(kb.point(place, t["floor"], t["ceil"], line=466, original=True,
                               labels=("floor grid, no N predicate", "ceil grid, element N predicate")))
        if m == 1:
            points.append(kb.point(place, t["floor"], t["floor again"], line=466, control=True,
                                   labels=("floor grid, no N predicate", "the same again")))
    return {"points": points, "finding": "; ".join(notes)}
