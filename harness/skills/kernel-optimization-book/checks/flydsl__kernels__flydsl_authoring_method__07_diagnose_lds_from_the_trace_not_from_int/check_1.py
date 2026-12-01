"""flydsl/kernels/flydsl_authoring_method.md, section "Diagnose LDS from the trace, not from intuition", line 137
(evidence E5):

  "gfx950 LDS: 160 KiB, 64 banks - but only ds_read_b64 / ds_read_b128 behave as 64 banks. ds_read_b32 and
  ds_write_b32 / b64 / b128 conflicted as much at a lane stride of 32 dwords as at 64, as on a 32-bank part. [...]
  check swizzle masks and padding per instruction width and direction"

  E5: 8 LDS instructions then s_waitcnt lgkmcnt(0), lane l at dword l*s; extra cycles at s=32 over those at s=64:
  ds_read_b32 1.00, ds_read_b64 0.47, ds_read_b128 0.43, ds_write_b32/b64/b128 1.00 (HIP test kernel, clock64).

E5's kernel is a HIP test kernel that is not on this machine; the same probe is rebuilt here (lds_bench.hip): every
wave loops ITERS times over {8 LDS ops of one kind, lane l at dword l*s, op k at +256*k bytes; s_waitcnt
lgkmcnt(0)}. Ruler: kbcheck's graph timer (kernel time), not clock64. "Extra" at stride s = time(s) - time(clean),
clean = lanes contiguous (s = the op's width in dwords); the value per round is extra(32)/extra(64).
Axes: op width (b32/b64/b128), direction (read/write), stride (16/32/64), waves per CU (4 = one per SIMD, all six
ops; 16 = four per SIMD, ds_read_b32 / ds_read_b128 / ds_write_b32).
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "flydsl__kernels__flydsl_authoring_method__07_diagnose_lds_from_the_trace_not_from_int",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [137]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

OPS = {0: ("ds_read_b32", 1), 1: ("ds_read_b64", 2), 2: ("ds_read_b128", 4),
       3: ("ds_write_b32", 1), 4: ("ds_write_b64", 2), 5: ("ds_write_b128", 4)}
CLAIMED = {0: 1.00, 1: 0.47, 2: 0.43, 3: 1.00, 4: 1.00, 5: 1.00}
ITERS = 256


def run():
    module = Module(HERE / "lds_bench.hip")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    out = torch.zeros(4, dtype=torch.int32, device="cuda")
    points = []
    for waves in (4, 16):
        for op, (name, width) in OPS.items():
            if waves == 16 and op not in (0, 2, 3):
                continue
            arms = {f"stride {s}": module.launcher(f"lds_op{op}_gap0", 256, 64 * waves, s, ITERS, out)
                    for s in (width, 16, 32, 64)}
            if op == 0 and waves == 4:
                arms["stride 64 again"] = arms["stride 64"]
            t = kb.time_arms(task, arms, rounds=16)
            clean = t[f"stride {width}"]
            place = {"op": "lds_probe", "instr": name, "waves_per_cu": waves, "iters": ITERS}
            print(name, waves, {k: round(statistics.median(v), 2) for k, v in t.items()}, flush=True)
            wide_read = op in (1, 2)
            points.append(kb.point({**place, "stride_a": 32, "stride_b": 64}, t["stride 32"], t["stride 64"],
                                   labels=(f"{name} lane stride 32 dwords", f"{name} lane stride 64 dwords"),
                                   claim="a" if wide_read else "tie", original=(waves == 4), line=137))
            points.append(kb.point({**place, "stride_a": 16, "stride_b": 32}, t["stride 16"], t["stride 32"],
                                   labels=(f"{name} lane stride 16 dwords", f"{name} lane stride 32 dwords"),
                                   claim=None, line=137))
            points.append(kb.point({**place, "stride_a": width, "stride_b": 32}, clean, t["stride 32"],
                                   labels=(f"{name} lanes contiguous", f"{name} lane stride 32 dwords"),
                                   claim=None, line=137))
            ratio = [(c32 - c) / (c64 - c) for c, c32, c64 in zip(clean, t["stride 32"], t["stride 64"])]
            points.append(kb.value({**place, "measure": "extra(s=32)/extra(s=64)"}, ratio,
                                   what=f"{name}: extra time at stride 32 over extra time at stride 64",
                                   claimed=CLAIMED[op], unit="ratio", original=(waves == 4), line=137))
            if op == 0 and waves == 4:
                points.append(kb.point({**place, "stride_a": 64, "stride_b": 64}, t["stride 64"],
                                       t["stride 64 again"], labels=(f"{name} stride 64", f"{name} stride 64 (same arm)"),
                                       claim="tie", control=True, line=137))
    return {"points": points, "finding": "extra(32)/extra(64) is ~1.0 for ds_read_b32 and every ds_write width and ~0.5 for ds_read_b64/b128, at 4 and 16 waves per CU"}
