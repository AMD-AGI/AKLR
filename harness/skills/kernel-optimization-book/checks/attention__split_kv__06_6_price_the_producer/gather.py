"""A plain Triton gather of KV rows by top-k index, the bound E27/E28 build: each program reads its share of a token's
top-k rows (W int32 words of each, rows STRIDE words apart, -1 read as row 0 like the FlyDSL kernel) and folds them
into one sum per column, so the only traffic is the rows' bytes."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather(pool, idx, out, STRIDE: tl.constexpr, W: tl.constexpr, WP: tl.constexpr, TOPK: tl.constexpr,
            BK: tl.constexpr, KB: tl.constexpr):
    t = tl.program_id(0)
    s = tl.program_id(1)
    cols = tl.arange(0, WP)
    cm = cols < W
    acc = tl.zeros([WP], dtype=tl.int32)
    for k0 in range(0, BK, KB):
        ks = tl.load(idx + t * TOPK + s * BK + k0 + tl.arange(0, KB))
        ks = tl.where(ks < 0, 0, ks)
        rows = tl.load(pool + ks.to(tl.int64)[:, None] * STRIDE + cols[None, :], mask=cm[None, :], other=0)
        acc += tl.sum(rows, axis=0)
    tl.store(out + (t * (TOPK // BK) + s) * WP + cols, acc)


def make(pool_i32, idx, *, words, splits=16, kb_=16, num_warps=4):
    """A no-argument closure gathering idx's rows from pool_i32 (rows x stride int32 words), `words` of each."""
    stride = pool_i32.shape[1]
    n, topk = idx.shape
    wp = triton.next_power_of_2(words)
    out = torch.empty((n * splits * wp,), dtype=torch.int32, device=idx.device)
    grid = (n, splits)

    def go():
        _gather[grid](pool_i32, idx, out, STRIDE=stride, W=words, WP=wp, TOPK=topk, BK=topk // splits, KB=kb_,
                      num_warps=num_warps)
    return go, out
