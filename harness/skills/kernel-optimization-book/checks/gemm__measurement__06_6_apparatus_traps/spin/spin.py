"""A one-wave Triton kernel that spins on s_memrealtime (100 MHz) for `ticks` ticks, and one that adds 1 to a
device counter (to count how many times a graph actually ran it)."""
import triton
import triton.language as tl


@triton.jit
def _now():
    return tl.inline_asm_elementwise("s_memrealtime $0\n s_waitcnt lgkmcnt(0)", "=s", [], dtype=tl.int64,
                                     is_pure=False, pack=1)


@triton.jit
def spin_kernel(out_ptr, ticks):
    start = _now()
    t = start
    while t - start < ticks:
        t = _now()
    tl.store(out_ptr, t - start)


@triton.jit
def count_kernel(ctr_ptr):
    tl.atomic_add(ctr_ptr, 1)


def spin(out, us):
    spin_kernel[(1,)](out, int(round(us * 100)), num_warps=1)


def count(ctr):
    count_kernel[(1,)](ctr, num_warps=1)
