"""Child of check_1.py: what a timing race and a cold library GEMM meet inside torch.cuda.graph capture. Prints one
JSON line {probe: [1.0 if it raised else 0.0, error]}. Each probe in a fresh process state where it matters."""
import json, subprocess, sys

PROBES = {
    "event": """
x = torch.randn(1024, 1024, device="cuda"); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); x.add_(1.0); e.record(); e.synchronize(); s.elapsed_time(e)
""",
    "library": """
a = torch.randn(64, 7168, device="cuda", dtype=torch.bfloat16); b = torch.randn(1024, 7168, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    torch.nn.functional.linear(a, b)
g.replay(); torch.cuda.synchronize()
""",
    "library_warm": """
a = torch.randn(64, 7168, device="cuda", dtype=torch.bfloat16); b = torch.randn(1024, 7168, device="cuda", dtype=torch.bfloat16)
torch.nn.functional.linear(a, b); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    torch.nn.functional.linear(a, b)
g.replay(); torch.cuda.synchronize()
""",
}
WRAP = """
import torch, json
try:
{body}
    print(json.dumps([0.0, ""]))
except Exception as error:
    print(json.dumps([1.0, type(error).__name__ + ": " + str(error).splitlines()[0][:160]]))
"""
out = {}
for name, body in PROBES.items():
    code = WRAP.format(body="\n".join("    " + line for line in body.strip().splitlines()))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    lines = [l for l in r.stdout.splitlines() if l.startswith("[")]
    out[name] = json.loads(lines[-1]) if lines else [1.0, f"process died rc={r.returncode}: " + (r.stderr.strip().splitlines() or [""])[-1][:160]]
print(json.dumps(out))
