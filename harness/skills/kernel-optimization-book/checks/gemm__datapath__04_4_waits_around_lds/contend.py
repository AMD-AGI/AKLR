"""Back-to-back bf16 8192 x 8192 x 8192 matmuls on a stream of their own, until killed (the E37 contention)."""
import torch

x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
y = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    z = x @ y
    torch.cuda.synchronize()
    print("READY", flush=True)
    while True:
        for _ in range(8):
            z = x @ y
        s.synchronize()
