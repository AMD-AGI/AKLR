"""gemm/correctness.md §6 "Bounds", lines 197 (E17, E18, E29) and 188 (E13).

197: "Guard a load by its offset, not by `if`. Each `if`-guarded load gets its own branch and, depending on how the
guarded values are written, an `s_waitcnt vmcnt(0)`, so the loads run one at a time (E17, E29); on a MoE sort kernel
8 such row loads took 14.3-18.3 us, 9.2-10.5 with an offset past the bound (E18). In FlyDSL 0.3.2, values assigned
inside the branches and used only after the last one left a single wait and ran as fast as the offset guard (E29)."
188: "Bound ragged edges with the descriptor's `num_records`: out-of-range loads return zero and stores are dropped
at no instruction cost (E13)."

E18's kernel (a fused MoE sort + quant kernel) and E29's probe kernels are not on this machine. The relation is
general, so it is measured on probe kernels of the same structure (guard/kernel.py): each thread gathers 8 int32
rows, one 256 B line apart (every load its own line, from HBM after the flush), validity per lane (divergent).
Arms: if_inside (value used in each branch), if_after (value assigned in the branch, summed after the last),
offset (invalid row -> byte offset 0x7FFFFFFF under a descriptor bounded by the table size), and for 188 the
unguarded loads under a descriptor bounded by the table size vs num_records = 0xFFFFFFFF.
Axes: waves in flight (n_blocks of 256 threads: 1 = one CU's latency alone, 16 and 64 = some CUs, 256 = one block per CU,
2048 = 8 blocks per CU, latency hidden by other waves), valid rows (8 of 8, 4 of 8).
ISA counts are read from FlyDSL's final ISA in a subprocess (FLYDSL_DEBUG_DUMP_ASM, private cache).
Every arm's output is compared with a torch reference (exact int32) before it is timed.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__06_6_bounds", "page": "gemm/correctness.md", "statements": [197, 188]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ROWS, LINE_DW, BLOCK = 8, 64, 256
PLACES = [(1, 8), (1, 4), (16, 8), (16, 4), (64, 8), (64, 4), (256, 8), (256, 4), (2048, 8), (2048, 4)]
GUARDS = ["if_inside", "if_after", "offset", "plain_real", "plain_max"]

ISA_SCRIPT = r"""
import sys, json, torch
sys.path.insert(0, sys.argv[1])
import flydsl.expr as fx
import kernel as K
t = torch.zeros(256 * 8 * 64, dtype=torch.int32, device="cuda"); o = torch.zeros(256, dtype=torch.int32, device="cuda")
for g in sys.argv[2:]:
    K.build(g)(t.data_ptr(), o.data_ptr(), 8, 1, t.numel() * 4, fx.Stream(torch.cuda.current_stream()))
torch.cuda.synchronize()
"""


def isa_counts():
    out = {}
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": f"{d}/dump",
               "FLYDSL_RUNTIME_CACHE_DIR": f"{d}/cache"}
        subprocess.run([sys.executable, "-c", ISA_SCRIPT, str(HERE / "guard"), *GUARDS], env=env, check=True,
                       capture_output=True)
        for g in GUARDS:
            text = next(Path(d, "dump").glob(f"guard_probe_{g}_{ROWS}/*final_isa*.s")).read_text()
            lines = [l.strip() for l in text.splitlines()]
            out[g] = {"vmcnt0": sum(l.startswith("s_waitcnt") and "vmcnt(0)" in l for l in lines),
                      "execz": sum(l.startswith("s_cbranch_execz") for l in lines),
                      "loads": sum(l.startswith("buffer_load_dword") for l in lines),
                      "instructions": sum(bool(l) and (l[:2] in ("s_", "v_") or l.startswith("buffer_"))
                                          for l in lines)}
    return out


def run():
    import torch
    import flydsl.expr as fx
    sys.path.insert(0, str(HERE / "guard"))
    import kernel as K

    kb.take_gpu()
    points = []
    isa = isa_counts()
    for g, c in isa.items():
        for what, n in c.items():
            claimed = None
            if what == "vmcnt0":
                claimed = {"if_inside": 8, "if_after": 1}.get(g)
            if what == "execz" and g in ("if_inside", "if_after"):
                claimed = 8
            points.append(kb.value({"op": "guard_probe", "guard": g, "rows": ROWS, "count": what}, [float(n)],
                                   what=f"{what} in final ISA", claimed=claimed, unit=None, tolerance_pct=0.0,
                                   line=197 if g not in ("plain_real", "plain_max") else 188))

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    launch = {g: K.build(g, ROWS) for g in GUARDS}
    nmax = max(n for n, _ in PLACES)
    table = torch.randint(0, 1 << 20, (nmax * BLOCK * ROWS * LINE_DW,), dtype=torch.int32, device="cuda")
    out = torch.zeros(nmax * BLOCK, dtype=torch.int32, device="cuda")
    tbytes = table.numel() * 4
    finding = []
    for nb, kv in PLACES:
        nt = nb * BLOCK
        rows = table[: nt * ROWS * LINE_DW].view(nt, ROWS, LINE_DW)[:, :, 0].long()
        gg = torch.arange(nt, device="cuda")[:, None]
        jj = torch.arange(ROWS, device="cuda")[None, :]
        ref = (rows * ((((gg * 7 + jj * 3) & 7) < kv))).sum(1).to(torch.int32)
        guards = [g for g in GUARDS if kv == ROWS or not g.startswith("plain")]
        arms = {}
        for g in guards:
            # the stream is taken at each call: the ruler captures the call on a stream of its own
            fn = (lambda g=g: launch[g](table.data_ptr(), out.data_ptr(), kv, nb, tbytes,
                                        fx.Stream(torch.cuda.current_stream())))
            out.fill_(-1)
            fn()
            torch.cuda.synchronize()
            bad = int((out[:nt] != ref).sum())
            assert bad == 0, f"{g} n_blocks={nb} kv={kv}: {bad} wrong"
            arms[g] = fn
        if (nb, kv) == (256, 4):
            arms["offset (copy)"] = arms["offset"]
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "guard_probe", "n_blocks": nb, "valid_rows_of_8": kv, "rows": ROWS}
        points.append(kb.point(place, t["offset"], t["if_inside"],
                               labels=("offset past bound", "if per row, value used inside"),
                               claim="a", original=(nb == 1), line=197))
        points.append(kb.point(place, t["if_after"], t["offset"],
                               labels=("if per row, value used after last if", "offset past bound"),
                               claim="tie", original=(nb == 1), line=197))
        if kv == ROWS:
            points.append(kb.point(place, t["plain_real"], t["plain_max"],
                                   labels=("no guard, num_records = table size", "no guard, num_records = max"),
                                   claim="tie", line=188))
        if "offset (copy)" in t:
            points.append(kb.point(place, t["offset"], t["offset (copy)"], labels=("offset past bound",
                                   "offset past bound (copy)"), control=True, line=197))
        med = {g: sorted(v)[len(v) // 2] for g, v in t.items()}
        finding.append(f"nb={nb} kv={kv}: " + ", ".join(f"{g} {m:.2f}" for g, m in med.items()))
    return {"points": points, "finding": "; ".join(finding), "isa": isa}
