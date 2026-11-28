"""A read-only streaming kernel (Triton): every program sums its contiguous slice of int32 words and writes one word,
so its time is the time to read the buffer from HBM. The reference for 'the HBM rate' on this ruler."""
import torch
import triton
import triton.language as tl


@triton.jit
def _read(x, out, n_words, PER: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * PER
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(0, PER, BLOCK):
        offs = base + i + tl.arange(0, BLOCK)
        acc += tl.load(x + offs, mask=offs < n_words, other=0, cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))


def reader(t, per=None, block=4096, warps=8):
    """A no-argument function that reads every byte of tensor ``t`` once. ``per`` (int32 words per program)
    defaults to 65536 for buffers of 512 MiB and up and otherwise to what gives at least 2048 programs (a buffer
    of tens of MB split in 256 KiB programs fills a third of the CUs and reads at half the rate)."""
    words = t.view(torch.uint8).reshape(-1)
    words = words[: words.numel() // 4 * 4].view(torch.int32)
    n = words.numel()
    if per is None:
        per = 65536 if n * 4 >= (512 << 20) else max(block, triton.cdiv(triton.cdiv(n, 2048), block) * block)
    grid = (triton.cdiv(n, per),)
    out = torch.empty(grid[0], dtype=torch.int32, device=t.device)
    return lambda: _read[grid](words, out, n, PER=per, BLOCK=block, num_warps=warps)
