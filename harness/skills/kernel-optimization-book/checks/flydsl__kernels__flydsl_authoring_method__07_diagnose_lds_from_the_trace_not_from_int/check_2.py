"""flydsl/kernels/flydsl_authoring_method.md, section "Diagnose LDS from the trace, not from intuition", line 131
(evidence E4) and line 165 (no evidence):

  131: "A bank conflict can make the lgkmcnt wait after the LDS ops the top hotspot, and moving independent work
  before it then did nothing (field, E4): check the ds_* rows before treating a wait spike as latency."
  E4: 32 independent v_add_u32 moved between 8 conflicting or clean ds_write_b32 and the wait: time 1.00x with
  the conflict, 0.91x without (HIP test kernel). [The stall-share half of E4, 61% of the added stall on the wait
  from a rocprofv3 ATT trace, is a profiler counter and is not read here.]
  165: "Do not insert work that depends on the just-written value, or extra LDS traffic competing for the same
  bottleneck."

E4's kernel is not on this machine; the probe is rebuilt (lds_bench.hip): every wave loops ITERS times over
{8 LDS ops (ds_write_b32 or ds_read_b32), lane l at dword l*s; GAP; s_waitcnt lgkmcnt(0); GAP'}. Arms:
  "32 adds before the wait" (GAP = 32 independent v_add_u32) vs "32 adds after the wait" (GAP' = the same);
  "8 clean ds_read_b32 before the wait" vs "after the wait (own wait)" (line 165's extra LDS traffic).
s = 1 is clean, s = 64 puts all 64 lanes on one bank. Waves per CU 4 (one per SIMD, as a latency-bound loop) and
16 (four per SIMD: other waves can fill the wait; ds_write_b32 only). Ruler: kbcheck's graph timer.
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
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [131, 165]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 256
OPS = {3: "ds_write_b32", 0: "ds_read_b32"}


def run():
    module = Module(HERE / "lds_bench.hip")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    out = torch.zeros(4, dtype=torch.int32, device="cuda")
    points = []
    for waves in (4, 16):
        for op, name in OPS.items():
            for stride in (1, 64):
                if waves == 16 and op == 0:
                    continue
                lau = lambda gap: module.launcher(f"lds_op{op}_gap{gap}", 256, 64 * waves, stride, ITERS, out)
                arms = {"alu before": lau(1), "alu after": lau(2), "lds before": lau(3), "lds after": lau(4)}
                if waves == 4 and op == 3 and stride == 64:
                    arms["alu after again"] = arms["alu after"]
                t = kb.time_arms(task, arms, rounds=16)
                print(name, waves, stride, {k: round(statistics.median(v), 2) for k, v in t.items()}, flush=True)
                place = {"op": "lds_probe", "instr": name, "lane_stride_dwords": stride, "waves_per_cu": waves,
                         "iters": ITERS}
                original = waves == 4 and op == 3
                points.append(kb.point(
                    {**place, "moved": "32 v_add_u32"}, t["alu before"], t["alu after"],
                    labels=(f"8 {name} (stride {stride}), 32 independent adds, then the wait",
                            f"8 {name} (stride {stride}), the wait, then 32 adds"),
                    claim=("tie" if stride == 64 else "a") if op == 3 else None, original=original, line=131))
                points.append(kb.point(
                    {**place, "moved": "8 clean ds_read_b32"}, t["lds before"], t["lds after"],
                    labels=(f"8 {name} (stride {stride}), 8 clean ds_read_b32, then one wait",
                            f"8 {name} (stride {stride}), wait, 8 clean ds_read_b32, wait"),
                    claim="tie" if stride == 64 else None, line=165))
                if "alu after again" in arms:
                    points.append(kb.point({**place, "moved": "control"}, t["alu after"], t["alu after again"],
                                           labels=("adds after the wait", "adds after the wait (same arm)"),
                                           claim="tie", control=True, line=131))
    return {"points": points, "finding": "see verdict lines"}
