# SPDX-License-Identifier: Apache-2.0
"""Prefetch a kernel's code into its XCD's L2 at entry.

A launch's code meets its I-cache misses in an L2 the previous layer's weights
streamed through; one wave of a CTA an XCD reads the code from its pc on, a dword
an L2 line, so the other CTAs' misses there hit the L2. Adapted from ROCm/ATOM
(atom/mono/device/code_warm.py)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aklr.plugins.sglang.monokernels.common.ops import rsrc

L2_LINE = 128
# the pc and ``_etext - pc`` (lld's end of the code object's text) in one asm
_CODE_TAIL_ASM = ".hidden _etext\ns_getpc_b64 $0\ns_mov_b32 $1, _etext@rel32@lo+4"


def _code_tail():
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64, T.i32]),
        [],
        _CODE_TAIL_ASM,
        "=s,=s",
        has_side_effects=True,
    )
    return (
        fx.Int64(llvm.extractvalue(T.i64, pair, [0])),
        fx.Int32(llvm.extractvalue(T.i32, pair, [1])),
    )


def warm_code(lane, span):
    """The code from here on, ``span`` bytes at most, read into this XCD's L2. The
    buffer ends at the text's end, so the lanes past it load nothing. The wave waits
    for its loads: run it on a CTA's wave with nothing to do for that long."""
    pc, tail = _code_tail()
    base = pc & fx.Int64(-L2_LINE)
    lo = fx.Vector.from_elements([pc], fx.Int64).bitcast(fx.Int32)[0] & (L2_LINE - 1)
    r = rsrc(base, fx.Int64(tail + lo))
    words = L2_LINE // 4
    acc = None
    for k in range_constexpr(-(-span // (64 * L2_LINE))):
        v = fx.Int32(
            bo.buffer_load(r, lane * words + k * 64 * words, vec_width=1, dtype=T.i32)
        )
        acc = v if acc is None else acc | v
    llvm.inline_asm(None, [acc.ir_value()], "; code warm $0", "v", has_side_effects=True)
