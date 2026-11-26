"""Run under rocprofv3 by check_2.py: one call of each atom at the 128x128 tile (n 6144, k 1536, m 4096)."""
import os, sys
os.environ["KBCHECK_NO_TRACER"] = "1"
sys.path.insert(0, "/exp")
from pathlib import Path
import torch
import kbcheck as kb

mod = kb.load_dir(Path(__file__).resolve().parent)
m, n, k = (int(x) for x in sys.argv[1:4])
row = (128, 128, 64, 4, 2, 2)
a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
for mf in (False, True):
    run = mod.make_run(row, MFMA32=mf)
    run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)  # compile + warm
    torch.cuda.synchronize()
    print("ATOM", 32 if mf else 16, flush=True)
    run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
    torch.cuda.synchronize()
