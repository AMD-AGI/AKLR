import os, sys, json
os.environ["KBCHECK_NO_TRACER"] = "1"
sys.path.insert(0, "/exp")
import kbcheck as kb, torch
path, n, k, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
kern = kb.load_dir(path) if os.path.isdir(path) else kb.load_impl(path)
a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16); b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
kern.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out); torch.cuda.synchronize()
