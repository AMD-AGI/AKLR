"""Row-wise fp8 e4m3 cast of a bf16 matrix (one scale per row, amax / 448), two structures with the same arithmetic:
  one_read: the whole row (<= 8192 elements) is loaded once, amax and cast from registers;
  two_read: a first loop over 1024-element chunks finds amax, a second loop loads every chunk again and casts it
            (the second global read per row that E35 deleted)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _one_read(x_ptr, q_ptr, s_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * N + offs, mask=offs < N, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
    scale = amax / 448.0
    tl.store(q_ptr + row * N + offs, (x / scale).to(q_ptr.dtype.element_ty), mask=offs < N)
    tl.store(s_ptr + row, scale)


@triton.jit
def _two_read(x_ptr, q_ptr, s_ptr, N: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, CHUNK)
    m = tl.zeros([CHUNK], dtype=tl.float32)
    for c in range(0, N, CHUNK):
        x = tl.load(x_ptr + row * N + c + offs, mask=c + offs < N, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.abs(x))
    amax = tl.maximum(tl.max(m, axis=0), 1e-12)
    scale = amax / 448.0
    for c in range(0, N, CHUNK):
        x = tl.load(x_ptr + row * N + c + offs, mask=c + offs < N, other=0.0).to(tl.float32)
        tl.store(q_ptr + row * N + c + offs, (x / scale).to(q_ptr.dtype.element_ty), mask=c + offs < N)
    tl.store(s_ptr + row, scale)


def one_read(x, q, s):
    _one_read[(x.shape[0],)](x, q, s, N=x.shape[1], BLOCK=triton.next_power_of_2(x.shape[1]), num_warps=8)


def two_read(x, q, s):
    _two_read[(x.shape[0],)](x, q, s, N=x.shape[1], CHUNK=1024, num_warps=4)
