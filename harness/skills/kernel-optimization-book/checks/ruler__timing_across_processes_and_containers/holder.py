"""Holds what the pad of a lane holds (a 4096 x 4096 bf16 pair) and issues no GPU work after it: cause (c)."""
import sys
import time

import torch

a = torch.ones(4096, 4096, dtype=torch.bfloat16, device="cuda")
b = torch.ones_like(a)
torch.cuda.synchronize()
print("ready", flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 1800)
