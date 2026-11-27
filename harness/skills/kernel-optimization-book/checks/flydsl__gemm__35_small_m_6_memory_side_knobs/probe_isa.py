"""Build one kernel variant in this process with its ISA dumped, print the kernel descriptor fields as JSON.
usage: probe_isa.py gemv <m> <n> <k> <preload> <dyn|static>     (gemv/kernel.py beside this file)
       probe_isa.py p1a  <m> <n> <k> <preload>                  (p1A_kernel.py: pointer args from from_c_void_p at m>=4)
Run it with FLYDSL_DEBUG_DUMP_ASM=1, FLYDSL_DUMP_DIR and FLYDSL_RUNTIME_CACHE_DIR set to a fresh directory."""
import importlib.util, json, os, re, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
which, m, n, k, preload = sys.argv[1], *map(int, sys.argv[2:6])
a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
if which == "gemv":
    spec = importlib.util.spec_from_file_location("gemv_kernel", HERE / "gemv" / "kernel.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.launch(a, b, out, preload=preload, form=sys.argv[6])
else:
    spec = importlib.util.spec_from_file_location("p1a_kernel", HERE / "p1A_kernel.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod._COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": preload}} if preload else {}
    mod.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
torch.cuda.synchronize()
err = (out.float() - a.float() @ b.float().T).abs().max().item()
res = []
for f in sorted(Path(os.environ["FLYDSL_DUMP_DIR"]).rglob("*final_isa.s")):
    s = f.read_text()
    body = s.split(".Lfunc_end")[0]
    lines = [l.strip() for l in body.splitlines()]
    first_dma = next((i for i, l in enumerate(lines) if l.startswith(("buffer_load", "global_load"))), None)
    meta = s.split("amdhsa.kernels:")[-1]
    args = re.findall(r"\.size:\s+(\d+)\s*\n\s*\.value_kind:\s+(\w+)", meta)
    g = lambda key: int(re.search(rf"\.amdhsa_{key}\s+(\d+)", s).group(1))
    res.append({"kernel": f.parent.name, "preload_length": g("user_sgpr_kernarg_preload_length"),
                "kernarg_size": g("kernarg_size"), "user_sgpr_count": g("user_sgpr_count"),
                "s_load_before_first_dma": sum(1 for l in lines[:first_dma] if l.startswith("s_load")),
                "first_dma_line": first_dma, "args": [f"{kind}:{size}" for size, kind in args]})
print("PROBE " + json.dumps({"max_abs_err": err, "kernels": res}))
