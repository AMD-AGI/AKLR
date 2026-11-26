"""Runs one arm of gqa.py N times (for rocprofv3 counter collection): pmc_arm.py B S HQ HKV D causal G BM W DUP N"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gqa

B, S, HQ, HKV, D, causal, G, BM, W, DUP, N = (int(x) for x in sys.argv[1:12])
t = gqa.make(B, S, HQ, HKV, D)
f = gqa.arm(t, G, BM, W, DUP, causal=causal)
f()
torch.cuda.synchronize()
for _ in range(N):
    f()
torch.cuda.synchronize()
