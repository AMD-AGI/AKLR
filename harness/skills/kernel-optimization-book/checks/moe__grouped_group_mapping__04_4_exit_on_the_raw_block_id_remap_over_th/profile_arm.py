"""Launch one arm of grouped_order.py a fixed number of times (for rocprofv3 counter collection).
usage: profile_arm.py <G> <len per group> <N> <K> <order>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import grouped_order as go

G, L, N, K, order = (int(x) for x in sys.argv[1:6])
p = go.Problem([L] * G, N, K)
for _ in range(12):
    p.launch(order)
torch.cuda.synchronize()
