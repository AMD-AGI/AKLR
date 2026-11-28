"""pitfalls/nograph_trace_inflates_collectives.md, section "Fix or workaround" (unmarked statements, no evidence ids):

line 54: "With graphs off, most of the difference between the sum and median x calls is expected to be host launch
jitter (inferred), which a deployment with graphs does not pay. Drop it only after a step timed with graphs on, or
each call's minimum over the ranks, shows the skew is on the host side ..."
line 58: "Before working on the allreduce, time it alone at the deployment's size and GPU count
(`op_tests/multigpu_tests/test_custom_allreduce.py`, `test_fused_ar_rms.py` in the baseline aiter). Work on it only
when that time, not the trace's sum, is large."

Both relations are about the wait of one rank for the others inside aiter's custom allreduce, which needs at least
two GPUs. This check measures no GPU time: it records what decides whether the relations can be measured on this
machine (visible GPU count against the smallest world size aiter's CustomAllreduce accepts) and whether the two
tests line 58 points to exist in the baseline aiter source checkout and offer a graph-captured timing.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__nograph_trace_inflates_collectives__03_fix_or_workaround",
        "page": "pitfalls/nograph_trace_inflates_collectives.md", "statements": [54, 58]}

AITER_SRC = Path("/sgl-workspace/aiter")          # the baseline aiter's source checkout (op_tests live only there)


def _min_world_size() -> int:
    import importlib.util
    root = Path(importlib.util.find_spec("aiter").origin).parent
    text = (root / "dist" / "device_communicators" / "custom_all_reduce.py").read_text()
    sizes = re.search(r"_SUPPORTED_WORLD_SIZES: ClassVar\[list\[Any\]\] = \[([^\]]*)\]", text).group(1)
    assert "if world_size == 1:" in text   # CustomAllreduce returns without initialising on one GPU
    return min(int(s) for s in sizes.split(","))


def run():
    import torch
    points = []
    gpus = torch.cuda.device_count()
    need = _min_world_size()
    for line in (54, 58):
        points.append(kb.value({"op": "custom_allreduce", "what": "visible GPUs"}, [float(gpus)],
                               what="GPUs visible to this process", claimed=float(need), unit="count",
                               tolerance_pct=0.0, original=True, line=line))
    tests = AITER_SRC / "op_tests" / "multigpu_tests"
    for name in ("test_custom_allreduce.py", "test_fused_ar_rms.py"):
        path = tests / name
        text = path.read_text() if path.exists() else ""
        points.append(kb.value({"op": "custom_allreduce", "test": name}, [1.0 if text else 0.0],
                               what="test file present in baseline aiter source", claimed=1.0, unit="count",
                               tolerance_pct=0.0, line=58))
        points.append(kb.value({"op": "custom_allreduce", "test": name}, [1.0 if "withGraph" in text else 0.0],
                               what="test offers a CUDA-graph timing (withGraph)", claimed=1.0, unit="count",
                               tolerance_pct=0.0, line=58))
    # control: the same count read twice
    points.append(kb.value({"op": "custom_allreduce", "what": "visible GPUs, control"},
                           [float(torch.cuda.device_count())], what="GPUs visible to this process",
                           claimed=float(gpus), unit="count", tolerance_pct=0.0, control=True, line=54))
    return {"points": points,
            "finding": f"{gpus} GPU(s) visible; aiter's CustomAllreduce needs at least {need} (world_size 1 "
                       f"returns before initialising), so neither the cross-rank wait nor a standalone allreduce "
                       f"time can be measured here."}
