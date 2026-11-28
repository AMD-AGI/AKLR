"""A 256-workgroup spin kernel whose length is set by a runtime loop count, and an empty kernel."""
import torch
import triton
import triton.language as tl


@triton.jit
def _spin(out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.arange(0, BLOCK).to(tl.float32) + pid
    for _ in range(n):
        x = x * 0.999999 + 0.5
    tl.store(out + pid * BLOCK + tl.arange(0, BLOCK), x)


class Spin:
    def __init__(self, grid=256):
        self.grid = grid
        self.out = torch.empty(256 * 256, dtype=torch.float32, device="cuda")
        self.one = torch.empty(1, dtype=torch.float32, device="cuda")

    def spin(self, n, grid=256):
        _spin[(grid,)](self.out, n, BLOCK=256)

    def empty(self):
        self.one.zero_()

    def arm(self, n):
        return self.empty if n == 0 else (lambda: self.spin(n, self.grid))
