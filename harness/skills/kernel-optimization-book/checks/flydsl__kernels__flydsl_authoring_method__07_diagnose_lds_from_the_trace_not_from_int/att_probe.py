"""Launches of the E4 probe for a rocprofv3 ATT trace (run under `kbcheck.py hold -- rocprofv3 --att ...`):
8 ds_write_b32 then s_waitcnt lgkmcnt(0) then 32 adds, lane stride 1 (clean) and 64 (one bank), one wave per SIMD."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from hipmod import Module

module = Module(Path(__file__).resolve().parent / "lds_bench.hip")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
for stride in (1, 64):
    module.launcher(f"lds_op3_gap2", 256, 256, stride, 32, out)()
    torch.cuda.synchronize()
