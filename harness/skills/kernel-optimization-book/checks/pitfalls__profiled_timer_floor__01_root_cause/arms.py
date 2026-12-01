"""The arms both rulers time: an empty kernel, a 256-workgroup spin kernel of a given loop count, the delivered
bmm N 128 x K 512 and aiter's baseline at batch 12, m = 8."""
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

BMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/bmm_n128_k512/cb9c0ab24296486c.json"
MS = [8, 64, 112]
SPINS = [0, 150, 300, 500, 700, 900, 1200, 1800, 3500, 5000]


@triton.jit
def _spin(out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.arange(0, BLOCK).to(tl.float32) + pid
    for _ in range(n):
        x = x * 1.000001 + 0.5
    tl.store(out + pid * BLOCK + tl.arange(0, BLOCK), x)


def bmm_task():
    return kb.Task(kb.schema_text(BMM, workloads=[{"batch": 12, "m": m} for m in MS]))


def make_arms(task):
    """{label: function of no arguments}; the same tensors are reused by every call."""
    arms = {}
    empty = torch.zeros(1, device="cuda")
    arms["empty kernel (1-element zero_)"] = lambda: empty.zero_()
    out = torch.empty(256 * 256, device="cuda")
    for n in SPINS:
        arms[f"spin {n}"] = lambda n=n: _spin[(256,)](out, n, BLOCK=256)
    bmm = kb.load_impl(BMM)
    function = task.contract.baseline.baseline
    for case, m in zip(task.cases, MS):
        call, api_call = task.kernel_call(case), task.api_call(case)
        arms[f"bmm delivered (flydsl) m={m}"] = lambda call=call: bmm.run(**call)
        arms[f"bmm aiter baseline m={m}"] = lambda api_call=api_call: function(**api_call)
    return arms
