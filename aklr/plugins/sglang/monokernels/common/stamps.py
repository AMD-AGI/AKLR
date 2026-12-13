# SPDX-License-Identifier: Apache-2.0
"""A timeline build's stage marks (debug only).

Thread 0 of each CTA stores the 100 MHz clock at mark k into its CTA's row of a
[CTA][TL_POINTS] int64 scratch region; a build without the region records nothing.
Adapted from ROCm/ATOM (atom/mono/device/stamps.py), which keeps the row in LDS
until the launch ends: here each mark is a global store, a small skew on the waits
after it."""

import os as _os
import zlib as _zlib

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, rocdl

from aklr.plugins.sglang.monokernels.common.ops import clock

_SF = _os.environ.get("SGLANG_AMD_MONO_SFENCE", "")  # TMP-SF
SF_ALL = _SF == "all"  # TMP-SF
SF_PTS = frozenset(int(p) for p in _SF.split(",") if p.strip().isdigit())  # TMP-SF
SF_TAG = _zlib.crc32(_SF.encode()) % 100000 if _SF else 0  # TMP-SF
SF_MODE = int(_os.environ.get("SGLANG_AMD_MONO_SFENCE_MODE", "0"))  # TMP-SF

TL_POINTS = 96  # TMP-TL 48; marks a CTA row: K2's attention 0 .., its FFN 16 .., K1's 32 ..
TL_SLOTS = int(_os.environ.get("SGLANG_AMD_MONO_TL_SLOTS", "1"))  # TMP-TL: a launch's rows by epoch
TL_EP = TL_POINTS - 1  # TMP-TL: the slot's epoch


def timeline_row(scratch, offset: int, bid, ep=None):
    """The address of CTA ``bid``'s row of the timeline at byte ``offset`` of ``scratch``."""
    row = fx.Int64(bid)
    if const_expr(TL_SLOTS > 1 and ep is not None):  # TMP-TL
        row = row + fx.Int64(ep % TL_SLOTS) * fx.Int64(256)
    return scratch + fx.Int64(offset) + row * fx.Int64(TL_POINTS * 8)


@flyc.jit
def stamp(c, point: int):
    """Mark ``point`` on this CTA's row (``c["tl"]``), if the build has one."""
    if const_expr(c.get("tl") is not None):  # noqa: SIM102
        if c["tid"] == 0:
            at = c["tl"] + fx.Int64(point * 8)
            ptr = fx.inttoptr(
                fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
            )
            fx.generic_store(ptr, clock())
    elif const_expr(SF_ALL or point in SF_PTS):  # TMP-SF
        if const_expr(SF_MODE == 1):
            if c["tid"] == 0:
                llvm.inline_asm(None, [], "; sf", "", has_side_effects=True)
        elif const_expr(SF_MODE == 2):
            rocdl.sched_barrier(0)
        else:
            llvm.inline_asm(None, [], "; sf", "", has_side_effects=True)


@flyc.jit
def stamp_val(c, point: int, val):  # TMP-TL
    """Store ``val()`` (an Int32) at ``point`` instead of the clock."""
    if const_expr(c.get("tl") is not None):
        v = val()
        if c["tid"] == 0:
            at = c["tl"] + fx.Int64(point * 8)
            ptr = fx.inttoptr(
                fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
            )
            fx.generic_store(ptr, fx.Int64(v))


def stamp_dep(c, point: int, vals=()):  # TMP-TL
    """Mark ``point`` once ``vals`` (scalar values, e.g. kernarg reloads) are in registers."""
    if const_expr(c.get("tl") is not None):
        for v in vals:
            llvm.inline_asm(None, [v.ir_value()], "; dep $0", "s", has_side_effects=True)
        stamp(c, point)


@flyc.jit
def stamp_wave(c, lo: int, hi: int):  # TMP-TL
    """Mark lane 0 of each wave: waves 0..3 at ``lo`` + wave, 4..7 at ``hi`` + wave - 4."""
    if const_expr(c.get("tl") is not None):
        tid = c["tid"]
        if tid % 64 == 0:
            w = tid // 64
            point = (w < 4).select(fx.Int32(lo) + w, fx.Int32(hi - 4) + w)
            at = c["tl"] + fx.Int64(point) * fx.Int64(8)
            ptr = fx.inttoptr(
                fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
            )
            fx.generic_store(ptr, clock())


@flyc.jit
def stamp_w01(c, p0: int, p1: int, w1: int = 1):  # TMP-TL
    """Mark lane 0 of wave 0 at ``p0`` and of wave ``w1`` at ``p1``."""
    if const_expr(c.get("tl") is not None):
        tid = c["tid"]
        if (tid == 0) | (tid == 64 * w1):
            point = (tid == 0).select(fx.Int32(p0), fx.Int32(p1))
            at = c["tl"] + fx.Int64(point) * fx.Int64(8)
            ptr = fx.inttoptr(
                fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, at
            )
            fx.generic_store(ptr, clock())
