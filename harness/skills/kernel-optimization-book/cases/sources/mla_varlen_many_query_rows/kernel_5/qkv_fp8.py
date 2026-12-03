"""q, k and v rounded to float8_e4m3fn (scale 1) in one launch per 2**18 tokens: each workgroup converts the rows
of a few consecutive tokens of all three tensors."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import rocdl as _rocdl_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import rocdl
from flydsl.expr.typing import T

_VEC = 8  # bf16 per 16-byte load
# (tokens, threads) per workgroup: smaller workgroups up to _SMALL_ROWS tokens, to spread few tokens more
# evenly over the CUs
_SMALL, _LARGE, _SMALL_ROWS = (4, 128), (8, 256), 4096


def _rsrc(ptr, nbytes):
    """Buffer resource whose accesses past nbytes read 0 and drop stores."""
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, nbytes))


def _to_fp8(val):
    """Eight bf16 rounded to e4m3fn (v_cvt_scalef32_pk_fp8_bf16, scale 1), as two dwords."""
    v = fx.Vector(val)
    one = fx.Float32(1.0).ir_value()
    words = []
    for w in range(2):
        word = fx.arith.unwrap(fx.constant_vector(0, T.vec(2, T.i16)))
        for half in range(2):
            pair = fx.arith.unwrap(v.shuffle(v, [4 * w + 2 * half, 4 * w + 2 * half + 1]))
            word = _rocdl_d.cvt_scalef32_pk_fp8_bf16(T.vec(2, T.i16), word, pair, one, bool(half))
        words.append(fx.Vector(word))
    return fx.arith.unwrap(words[0].shuffle(words[1], [0, 1, 2, 3]).bitcast(fx.Int32))


def _build(widths, rows, threads):
    @flyc.kernel(known_block_size=[threads, 1, 1])
    def qkv_to_fp8(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, QF: fx.Pointer, KF: fx.Pointer, VF: fx.Pointer, N: fx.Int32
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        for src, dst, w in zip((Q, K, V), (QF, KF, VF), widths):
            size = N * fx.Int32(w)
            src_rsrc = _rsrc(src, size * fx.Int32(2))
            dst_rsrc = _rsrc(dst, size)
            base = bid * (rows * w)
            offs = [base + (i * threads + tid) * _VEC for i in range(rows * w // (_VEC * threads))]
            vals = [rocdl.raw_ptr_buffer_load(T.bf16x8, src_rsrc, off * 2, 0) for off in offs]
            for off, val in zip(offs, vals):
                rocdl.raw_ptr_buffer_store(_to_fp8(val), dst_rsrc, off.ir_value(), fx.Int32(0).ir_value())

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        QF: fx.Pointer,
        KF: fx.Pointer,
        VF: fx.Pointer,
        N: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        qkv_to_fp8(Q, K, V, QF, KF, VF, N).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _ptr(t, dtype):
    return from_c_void_p(dtype, t.data_ptr(), assumed_align=16)


# tokens one launch converts: its byte offsets and buffer sizes stay within int32 (2**18 rows of 12 x 192 bf16 are
# 1.2 GB)
_CHUNK_ROWS = 1 << 18


@functools.cache
def _launch(small, widths):
    """One build per workgroup shape and row widths; the token count is passed at each launch, so a length first
    seen while serving does not compile."""
    rows, threads = _SMALL if small else _LARGE
    assert all((rows * w) % (_VEC * threads) == 0 for w in widths)
    return _build(widths, rows, threads), rows


def launcher(n, qk_width, v_width, device):
    """``call(q, k, v, qf, kf, vf)`` for ``n`` tokens of q and k rows of ``qk_width`` values and v rows of
    ``v_width``, at most ``_CHUNK_ROWS`` tokens a launch."""
    launch, rows = _launch(n <= _SMALL_ROWS, (qk_width, qk_width, v_width))

    def call(q, k, v, qf, kf, vf):
        stream = fx.Stream(torch.cuda.current_stream(q.device))
        for r0 in range(0, n, _CHUNK_ROWS):
            r1 = min(r0 + _CHUNK_ROWS, n)
            launch(
                _ptr(q[r0:r1], fx.BFloat16), _ptr(k[r0:r1], fx.BFloat16), _ptr(v[r0:r1], fx.BFloat16),
                _ptr(qf[r0:r1], fx.Float8E4M3FN), _ptr(kf[r0:r1], fx.Float8E4M3FN), _ptr(vf[r0:r1], fx.Float8E4M3FN),
                r1 - r0, -(-(r1 - r0) // rows), stream,
            )  # fmt: skip

    return call
