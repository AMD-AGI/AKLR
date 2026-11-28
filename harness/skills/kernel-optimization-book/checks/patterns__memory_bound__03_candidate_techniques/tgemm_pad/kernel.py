"""A bf16 NT GEMM in Triton (out = a @ b.T, b (n, k)), one tile per workgroup, row-major tile order, with two knobs:

  stages  Triton's num_stages: 1 = no prefetch, 2 = the next K tile's loads issued before this tile's MFMAs.
  pad     placeholder registers: an empty inline-asm statement after the K loop that clobbers v0..v{pad-1}, so the
          kernel's VGPR count is at least `pad` without any extra work in the loop (pad 0: no statement). It moves
          the kernel across an occupancy tier on purpose, as E7's placeholder registers did.
The output is the same for every knob setting (same K order).
"""
import triton
import triton.language as tl

LAST = {}


@triton.jit
def _gemm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PAD: tl.constexpr,
          CONS: tl.constexpr):
    tn = tl.cdiv(N, BN)
    pid = tl.program_id(0)
    pm = pid // tn
    pn = pid % tn
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None].to(tl.int64) * K + rk[None, :]
    b_ptr = B + rn[:, None].to(tl.int64) * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptr, mask=(rm[:, None] < M), other=0.0)
        b = tl.load(b_ptr, mask=(rn[:, None] < N), other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptr += BK
        b_ptr += BK
    if PAD > 0:
        acc = tl.inline_asm_elementwise("; pad", CONS, [acc], dtype=tl.float32, is_pure=False, pack=1)
    c_ptr = C + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def gemm(a, b, out, *, bm=128, bn=128, bk=32, warps=4, stages=2, pad=0):
    m, k = a.shape
    n = b.shape[0]
    assert k % bk == 0
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    cons = "=v,0,~{v%d}" % (pad - 1) if pad else ""
    h = _gemm[grid](a, b, out, m, n, k, bm, bn, bk, pad, cons, num_warps=warps, num_stages=stages,
                    matrix_instr_nonkdim=16, kpack=1)
    LAST[(bm, bn, bk, warps, stages, pad)] = h
    return out


def regs(**knobs):
    """(vgpr, agpr, waves per SIMD) of the last compile with these knobs, read from its AMDGCN metadata."""
    import re
    key = (knobs.get("bm", 128), knobs.get("bn", 128), knobs.get("bk", 32), knobs.get("warps", 4),
           knobs.get("stages", 2), knobs.get("pad", 0))
    asm = LAST[key].asm["amdgcn"]
    v = int(re.search(r"\.vgpr_count:\s+(\d+)", asm).group(1))
    ag = int(re.search(r"\.agpr_count:\s+(\d+)", asm).group(1))
    spill = int(re.search(r"\.vgpr_spill_count:\s+(\d+)", asm).group(1))
    return v, ag, spill


def run(*, a, b, trans_b, bias, out_dtype, out, **knobs):
    if not trans_b or bias is not None:
        raise NotImplementedError("NT bf16 GEMM without bias only")
    return gemm(a, b, out, **knobs)
