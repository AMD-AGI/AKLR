"""Another tenant for check_3: while the flag file exists, keep the GPU busy about DUTY of the time with bf16
4096^3 GEMMs (bursts of ~9 ms, then a gap); idle otherwise. Exits when its parent is gone or after 600 s.
Plain torch: no kbcheck, no AKLR tracer, no BUSY/QUIET files."""
import os, sys, time
import torch

flag, duty = sys.argv[1], float(sys.argv[2])
parent, born = os.getppid(), time.time()
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
burst_ms = 9.0
gap_s = burst_ms * (1.0 - duty) / duty / 1000.0
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
per = 1
print("ready", flush=True)
while os.getppid() == parent and time.time() - born < 600:
    if not os.path.exists(flag):
        time.sleep(0.01)
        continue
    e0.record()
    for _ in range(per):
        torch.matmul(a, b)
    e1.record()
    e1.synchronize()
    ms = e0.elapsed_time(e1)
    per = max(1, int(per * burst_ms / max(ms, 1e-3)))
    time.sleep(gap_s)
