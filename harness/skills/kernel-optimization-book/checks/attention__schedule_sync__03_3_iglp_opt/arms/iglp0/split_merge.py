"""Merge of the fp8 prefill's split key walks: each split query tile's output rows are the LSE-weighted mean
of its pieces' fp32 partial outputs, merged in piece order, rounded to bf16.

The tiles come as descriptor rows at each launch, one build per most pieces a tile has, so a sequence length
first seen while serving does not compile. Split tile s has the row [out_base, n_rows, n_splits, p_0 .. p_{MS-1}]
with out_base = its first row * H, n_rows = its rows * H and p_j = the first partial row of piece j * H (padded
with p_0). Row x of the tile (x = local row * H + h) merges partial rows p_j + x by their natural-log lse, in j
order, into out_base + x."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import T

_LOG2E = math.log2(math.e)
_VEC = 4  # fp32 values per lane: one 16-byte load
_THREADS = 256
_DESC_HEAD = 3


def _view(ptr, dtype, shape, stride):
    return fx.rocdl.make_buffer_tensor(fx.make_view(fx.recast_iter(dtype, ptr), fx.make_layout(shape, stride)))


@functools.cache
def _compile(max_splits: int, v_dim: int):
    ms, stride = max_splits, _DESC_HEAD + max_splits
    lanes = v_dim // _VEC
    rows_per_block = _THREADS // lanes

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def merge_split_rows(
        part: fx.Pointer,  # f32 [P, v_dim] (P = partial rows * H)
        lse: fx.Pointer,  # f32 [P]
        desc: fx.Pointer,  # i32 [n_tiles, stride]
        out: fx.Pointer,  # bf16 [R, v_dim]
        n_part: fx.Int32,
        n_out: fx.Int32,
        n_tiles: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        by = fx.block_idx.y
        x = bx * fx.Int32(rows_per_block) + tid // fx.Int32(lanes)
        lane = tid % fx.Int32(lanes)

        g_desc = _view(desc, fx.Int32, (n_tiles * fx.Int32(stride),), (1,))
        g_part = _view(part, fx.Float32, (n_part, v_dim), (v_dim, 1))
        g_lse = _view(lse, fx.Float32, (n_part,), (1,))
        g_out = _view(out, fx.BFloat16, (n_out, v_dim), (v_dim, 1))

        base = by * fx.Int32(stride)
        out_base = g_desc[base]
        n_rows = g_desc[base + fx.Int32(1)]
        n_splits = g_desc[base + fx.Int32(2)]
        # the grid is as wide as the widest tile: a row past this tile's stores nothing
        if x < n_rows:
            reg_layout = fx.make_layout(_VEC, 1)
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            lses, parts = [], []
            for j in fx.range_constexpr(ms):
                prow = g_desc[base + fx.Int32(_DESC_HEAD + j)] + x
                l = g_lse[prow]
                if j >= 1:  # a tile of fewer pieces pads with its first: weigh the copies 0
                    l = (fx.Int32(j) < n_splits).select(l, neg_inf)
                lses.append(l)
                tiled = fx.logical_divide(fx.slice(g_part, (prow, None)), reg_layout)
                frag = fx.make_rmem_tensor(reg_layout, fx.Float32)
                fx.copy_atom_call(atom, fx.slice(tiled, (None, lane)), frag)
                parts.append(frag.load())

            m = lses[0]
            for j in fx.range_constexpr(1, ms):
                m = m.maximumf(lses[j])
            zero = fx.Float32(0.0)
            m = (m > neg_inf).select(m, zero)
            acc = [zero for _ in fx.range_constexpr(_VEC)]
            den = zero
            for j in fx.range_constexpr(ms):
                w = fx.Float32(fx.rocdl.exp2(T.f32, ((lses[j] - m) * _LOG2E).ir_value()))
                den = den + w
                v = parts[j]
                acc = [acc[i] + w * v[i] for i in fx.range_constexpr(_VEC)]
            inv = fx.Float32((den > zero).select(fx.rocdl.rcp(T.f32, den.ir_value()), zero))

            res = fx.make_rmem_tensor(reg_layout, fx.BFloat16)
            res.store(
                fx.Vector.from_elements([(acc[i] * inv).to(fx.BFloat16) for i in fx.range_constexpr(_VEC)],
                                        dtype=fx.BFloat16)
            )  # fmt: skip
            out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
            out_tiled = fx.logical_divide(fx.slice(g_out, (out_base + x, None)), reg_layout)
            fx.copy_atom_call(out_atom, res, fx.slice(out_tiled, (None, lane)))

    @flyc.jit
    def launch(
        part: fx.Pointer, lse: fx.Pointer, desc: fx.Pointer, out: fx.Pointer,
        n_part: fx.Int32, n_out: fx.Int32, n_tiles: fx.Int32, n_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):  # fmt: skip
        merge_split_rows(part, lse, desc, out, n_part, n_out, n_tiles).launch(
            grid=(n_blocks, n_tiles, 1), block=(_THREADS, 1, 1), stream=stream
        )

    return launch, rows_per_block


def descriptors(tiles, n_heads, slot_rows, device):
    """For split tiles ``((first row, rows, (slot, ...)), ...)``, where slot ``s`` holds rows ``[s * slot_rows,
    s * slot_rows + rows)`` of the partial buffers: the descriptor rows on the device, the most pieces a tile has
    and the most rows."""
    ms = max(len(slots) for _, _, slots in tiles)
    desc = []
    for r0, rows, slots in tiles:
        ps = [s * slot_rows * n_heads for s in slots]
        desc += [r0 * n_heads, rows * n_heads, len(slots)] + ps + [ps[0]] * (ms - len(ps))
    return torch.tensor(desc, dtype=torch.int32, device=device), ms, max(rows for _, rows, _ in tiles)


def merge(split, n_heads, v_dim, partial_rows, out_rows, partial_out, partial_lse, out):
    """Merge the split tiles ``split`` (``descriptors``' result) of the partial buffers into ``out``."""
    desc, ms, max_rows = split
    launch, rows_per_block = _compile(ms, v_dim)
    ptr = lambda t, d: flyc.from_c_void_p(d, t.data_ptr())  # noqa: E731
    launch(
        ptr(partial_out, fx.Float32), ptr(partial_lse, fx.Float32), ptr(desc, fx.Int32), ptr(out, fx.BFloat16),
        partial_rows * n_heads, out_rows * n_heads, desc.numel() // (_DESC_HEAD + ms),
        -(-max_rows * n_heads // rows_per_block), fx.Stream(torch.cuda.current_stream(out.device)),
    )  # fmt: skip
