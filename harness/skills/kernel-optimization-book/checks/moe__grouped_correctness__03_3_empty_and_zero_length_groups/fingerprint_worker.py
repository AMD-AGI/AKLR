"""One process of the fingerprint experiment of check_2: 24 grouped-GEMM cells with empty groups and padding, each
written into an output the way a harness allocates it, and three fingerprints per cell. Prints one JSON line.

Each cell: G groups (a share of them empty), M_g tokens per group, the grouped GEMM out[s:e, :N] = x[s:e] @ w[g]
in bf16 (torch matmul per group, deterministic), into an output of [M_pad, N_pad] where M_pad rounds the token
total up to the tile (256) and N_pad rounds N up to 256. Rows past the last group offset and columns past N are
never written. Fingerprints: the whole buffer of a torch.empty output ("empty_full"), the region the contract
writes ("empty_written": rows < last offset, columns < N), and the whole buffer of a zero-prefilled output
("prefilled_full").

argv[1] is what ran on the card before each cell, in the same process: "clean" (nothing but the cell's own
inputs), "atomic" (a float scatter-add whose summation order varies run to run, like a split-K or a wgrad
reduction elsewhere in the same test binary, into a scratch that is freed before the output is allocated).
Run with PYTORCH_NO_CUDA_MEMORY_CACHING=1 to give every tensor fresh device memory instead of a recycled block."""
import hashlib, json, sys
import torch

def cells():
    out = []
    for i, (G, N, K) in enumerate([(8, 512, 256), (32, 768, 512), (16, 1024, 256), (64, 384, 512)] * 6):
        out.append((i, G, N, K))
    return out

def main():
    torch.manual_seed(0)
    dev = "cuda"
    res = {}
    for i, G, N, K in cells():
        gen = torch.Generator(device="cpu").manual_seed(1000 + i)
        sizes = torch.randint(1, 200, (G,), generator=gen)
        empty = torch.randperm(G, generator=gen)[: max(1, G * (i % 3 + 1) // 8)]
        sizes[empty] = 0
        offsets = torch.cumsum(sizes, 0)
        total = int(offsets[-1])
        m_pad = (total + 255) // 256 * 256 + 256
        n_pad = (N + 255) // 256 * 256 + 128
        x = torch.randn(total, K, device=dev).to(torch.bfloat16)
        w = torch.randn(G, K, N, device=dev).to(torch.bfloat16)
        if sys.argv[1] == "atomic":
            scratch = torch.zeros(m_pad * n_pad // 2, device=dev)
            idx = torch.randint(0, scratch.numel(), (4 * scratch.numel(),), device=dev) // 64
            scratch.index_add_(0, idx, torch.randn(idx.numel(), device=dev))
            torch.cuda.synchronize()
            del scratch, idx
        prints = {}
        for name, alloc in (("empty", torch.empty), ("prefilled", torch.zeros)):
            y = alloc(m_pad, n_pad, dtype=torch.bfloat16, device=dev)
            start = 0
            for g in range(G):
                end = int(offsets[g])
                if end > start:
                    y[start:end, :N] = x[start:end] @ w[g]
                start = end
            torch.cuda.synchronize()
            prints[name + "_full"] = hashlib.sha1(y.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
            if name == "empty":
                mask = torch.ones_like(y, dtype=torch.bool); mask[:total, :N] = False
                prints["unwritten_nonzero"] = int((y.view(torch.int16)[mask] != 0).sum())
                prints["empty_written"] = hashlib.sha1(y[:total, :N].contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
            del y
        res[i] = prints
        del x, w
    print(json.dumps(res))

if __name__ == "__main__":
    main()
