"""Run one arm once at one shape (for rocprofv3 counter collection by check_2.py). argv: arm m n k"""
import sys
from pathlib import Path
import importlib.util, torch
arm, m, n, k = sys.argv[1], *map(int, sys.argv[2:5])
p = Path(__file__).resolve().parent / "arms" / arm / "kernel.py"
pkg = importlib.util.spec_from_file_location("arms_" + arm, p, submodule_search_locations=[])
mod = importlib.util.module_from_spec(pkg); pkg.loader.exec_module(mod)
a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda"); b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
mod.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
torch.cuda.synchronize()
ref = a.float() @ b.float().t()
print("relerr", ((out.float() - ref).norm() / ref.norm()).item())
