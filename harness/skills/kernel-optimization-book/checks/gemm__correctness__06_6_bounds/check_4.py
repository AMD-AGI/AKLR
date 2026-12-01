"""gemm/correctness.md §6 "Bounds", line 188 (E13), the store half:

"Bound ragged edges with the descriptor's `num_records`: out-of-range loads return zero and stores are dropped at no
instruction cost. (E13) On a MoE scale-scatter kernel the descriptor bound cost nothing measurable (MoE operator score
1.13583 against 1.13511 unbounded); a software predicate in its store loop has been timed only with debug
instrumentation in place, so its own cost is not known."

E13's kernel (GLM-5.2 TP4/EP4 MoE scale scatter) is not on this machine. The cost the page calls unknown, a software
predicate around each store against the descriptor dropping it, is measured on a probe of the same structure
(store_guard/kernel.py): each thread stores 8 int32 rows one 256 B line apart, validity per lane (divergent).
Arms: store_if (branch per store) and store_desc (offset 0x7FFFFFFF for an invalid row, descriptor bounded by the
table size). Axes: n_blocks of 256 threads (1, 64, 256, 2048) and valid rows (8 of 8, 4 of 8). Each arm's table
is checked after one call: valid rows hold their value, invalid rows keep the fill (-1), exactly.
Branch and instruction counts from FlyDSL's final ISA (subprocess, private cache).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__06_6_bounds", "page": "gemm/correctness.md", "statements": [188]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ROWS, LINE_DW, BLOCK = 8, 64, 256
PLACES = [(1, 8), (1, 4), (64, 8), (64, 4), (256, 8), (256, 4), (2048, 8), (2048, 4)]
GUARDS = ["store_if", "store_desc"]

ISA_SCRIPT = r"""
import sys, torch
sys.path.insert(0, sys.argv[1])
import flydsl.expr as fx
import kernel as K
t = torch.zeros(256 * 8 * 64, dtype=torch.int32, device="cuda")
for g in sys.argv[2:]:
    K.build(g)(t.data_ptr(), 8, 1, t.numel() * 4, fx.Stream(torch.cuda.current_stream()))
torch.cuda.synchronize()
"""


def isa_counts():
    out = {}
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": f"{d}/dump",
               "FLYDSL_RUNTIME_CACHE_DIR": f"{d}/cache"}
        subprocess.run([sys.executable, "-c", ISA_SCRIPT, str(HERE / "store_guard"), *GUARDS], env=env,
                       check=True, capture_output=True)
        for g in GUARDS:
            text = next(Path(d, "dump").glob(f"store_guard_{g}/*final_isa*.s")).read_text()
            lines = [l.strip() for l in text.splitlines()]
            out[g] = {"execz": sum(l.startswith("s_cbranch_execz") for l in lines),
                      "stores": sum(l.startswith("buffer_store") for l in lines),
                      "instructions": sum(bool(l) and (l[:2] in ("s_", "v_") or l.startswith("buffer_"))
                                          for l in lines)}
    return out


def run():
    import torch
    import flydsl.expr as fx
    sys.path.insert(0, str(HERE / "store_guard"))
    import kernel as K

    kb.take_gpu()
    points = []
    isa = isa_counts()
    for g, c in isa.items():
        for what, n in c.items():
            points.append(kb.value({"op": "store_guard_probe", "guard": g, "rows": ROWS, "count": what},
                                   [float(n)], what=f"{what} in final ISA", unit=None, line=188))
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    launch = {g: K.build(g) for g in GUARDS}
    nmax = max(n for n, _ in PLACES)
    table = torch.full((nmax * BLOCK * ROWS * LINE_DW,), -1, dtype=torch.int32, device="cuda")
    tbytes = table.numel() * 4
    finding = []
    for nb, kv in PLACES:
        nt = nb * BLOCK
        gg = torch.arange(nt, device="cuda")[:, None]
        jj = torch.arange(ROWS, device="cuda")[None, :]
        valid = ((gg * 7 + jj * 3) & 7) < kv
        want = torch.where(valid, (gg * ROWS + jj).to(torch.int32), torch.full_like(valid, -1, dtype=torch.int32))
        arms = {}
        for g in GUARDS:
            # the stream is taken at each call: the ruler captures the call on a stream of its own
            fn = (lambda g=g: launch[g](table.data_ptr(), kv, nb, tbytes, fx.Stream(torch.cuda.current_stream())))
            table.fill_(-1)
            fn()
            torch.cuda.synchronize()
            got = table[: nt * ROWS * LINE_DW].view(nt, ROWS, LINE_DW)
            bad = int((got[:, :, 0] != want).sum()) + int((got[:, :, 1:] != -1).sum())
            assert bad == 0, f"{g} n_blocks={nb} kv={kv}: {bad} wrong"
            arms[g] = fn
        if (nb, kv) == (256, 4):
            arms["store_desc (copy)"] = arms["store_desc"]
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "store_guard_probe", "n_blocks": nb, "valid_rows_of_8": kv, "rows": ROWS}
        points.append(kb.point(place, t["store_desc"], t["store_if"],
                               labels=("store dropped by descriptor (offset past bound)", "store under if per row"),
                               line=188))
        if "store_desc (copy)" in t:
            points.append(kb.point(place, t["store_desc"], t["store_desc (copy)"],
                                   labels=("store dropped by descriptor (offset past bound)",
                                           "store dropped by descriptor (copy)"), control=True, line=188))
        med = {g: sorted(v)[len(v) // 2] for g, v in t.items()}
        finding.append(f"nb={nb} kv={kv}: " + ", ".join(f"{g} {m:.2f}" for g, m in med.items()))
    return {"points": points, "finding": "; ".join(finding), "isa": isa}
