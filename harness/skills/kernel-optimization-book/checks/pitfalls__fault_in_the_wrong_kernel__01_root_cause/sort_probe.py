"""Canary probe of the baseline aiter FlyDSL MoE sorting (aiter.ops.flydsl.moe_sorting.flydsl_moe_sorting_fwd):
every output is the head of a larger int32/fp32 allocation whose tail holds poison words; after the call the probe
counts poison words changed. Inputs as a padded graph batch leaves them: topk_ids has `capacity` rows, the device
token count `n_local` is smaller, and ids come from torch.randint (they repeat within a token) or are distinct
per token (torch.topk of random scores)."""
import torch

POISON_I = 0x7EADBEEF
TAIL = 4096


def _guarded(n, dtype, device):
    whole = torch.empty(n + TAIL, dtype=dtype, device=device)
    if dtype == torch.int32:
        whole.fill_(POISON_I)
    else:
        whole.view(torch.int32).fill_(POISON_I)
    return whole, whole[:n]


def probe(capacity, n_local, experts=257, topk=9, unit=32, model_dim=64, repeat=True, seed=0):
    from aiter.ops.flydsl.moe_sorting import flydsl_moe_sorting_fwd
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    if repeat:
        ids = torch.randint(0, experts, (capacity, topk), generator=g, device=dev, dtype=torch.int32)
    else:
        ids = torch.rand(capacity, experts, generator=g, device=dev).topk(topk, dim=1).indices.to(torch.int32)
    w = torch.rand(capacity, topk, generator=g, device=dev)
    padded = capacity * topk + experts * unit - topk
    blocks = (padded + unit - 1) // unit
    padded = blocks * unit
    outs = {
        "sorted_ids": _guarded(padded, torch.int32, dev),
        "sorted_weights": _guarded(padded, torch.float32, dev),
        "sorted_expert_ids": _guarded(blocks, torch.int32, dev),
        "num_valid_ids": _guarded(2, torch.int32, dev),
        "moe_buf": _guarded(capacity * model_dim, torch.float32, dev),
    }
    moe_buf = outs["moe_buf"][1].view(capacity, model_dim)
    local = torch.tensor([n_local], dtype=torch.int32, device=dev)
    flydsl_moe_sorting_fwd(ids, w, outs["sorted_ids"][1], outs["sorted_weights"][1],
                           outs["sorted_expert_ids"][1], outs["num_valid_ids"][1], moe_buf,
                           experts, unit, None, local)
    torch.cuda.synchronize()
    changed = {}
    for name, (whole, head) in outs.items():
        tail = whole.view(torch.int32)[head.numel():]
        changed[name] = int((tail != POISON_I).sum().item())
    changed["num_valid_ids_value"] = int(outs["num_valid_ids"][1][0].item())
    return changed


if __name__ == "__main__":
    for cap in (48, 84, 128, 256):
        for rep in (True, False):
            print(cap, rep, probe(cap, cap - 5, repeat=rep))
