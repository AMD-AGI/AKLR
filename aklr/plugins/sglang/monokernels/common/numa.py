# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which copy of a dual region (``plan.dual_layout``) a CTA polls.

MI355X spreads a page over two I/O dies, 8 KiB runs in turn, so half the CTAs of a
plain hand-off poll memory homed on the far die and pay a longer round trip. A dual
region is written to both its copies and polled on the near one; which copy that is per
XCD is not arithmetic, so a ping-pong probe times it once per scratch buffer and leaves
the answer in a word the kernels read (``copy_word``).

The word holds 8 bits a page, bit x the copy XCD x polls; 0 everywhere is always
correct (both copies hold the same value), only slower, and is what a probe that does
not settle returns.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int32, Int64, T

from aklr.plugins.sglang.monokernels.common.epoch import kernel_symbol
from aklr.plugins.sglang.monokernels.common.ops import CM_DEV, clock, rsrc
from aklr.plugins.sglang.monokernels.common.plan import BLOCKS, NUMA_PAGE, NUMA_RUN

XCDS = 8
TRIPS = 24  # round trips timed in one run
SPIN_MAX = 1 << 18  # polls before a probe gives up (the asked XCD has no CTA)
GAP = 0.08  # the relative round-trip gap that places a pair on one die
THREADS = 64
_STREAM = fx.Stream(None)


# ---------------------------------------------------------------- device
def xcc_id():
    """This CTA's XCD."""
    v = llvm.InlineAsmOp(
        T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s", has_side_effects=True
    )
    return fx.Int32(v.result) & (XCDS - 1)


def local_copy(word, page: int, xcc):
    """The word offset into a dual region of the copy XCD ``xcc`` polls on page
    ``page`` of the area, given the probe's ``word`` (a traced kernel input: no build
    depends on a measurement)."""
    return ((fx.Int32(word) >> (fx.Int32(8 * page) + xcc)) & 1) * (NUMA_RUN // 4)


# ---------------------------------------------------------------- probe
def _build_probe():
    name = kernel_symbol("mono_numa_probe", t=TRIPS)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def probe(buf: Int64, out: Int64, xp: Int32, xc: Int32, w0: Int32, salt: Int32):
        """CTAs on XCD ``xp`` and ``xc`` trade tagged 16-byte puts in the run at word
        ``w0``: the first writes word 0 and waits at word 512, the second echoes it.
        ``out[0]``: the ticks of ``TRIPS`` round trips."""
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        x = xcc_id()
        lead = (bid < 8) & (x == xp)
        echo = (bid >= 8) & (bid < 16) & (x == xc)
        if (lead | echo) & (tid == 0):
            rb = rsrc(buf)
            mine = lead.select(fx.Int32(0), fx.Int32(512))
            theirs = lead.select(fx.Int32(512), fx.Int32(0))
            t0 = clock()
            i = fx.Int32(0)
            while i < TRIPS:
                tag = salt + i + 1
                quad = fx.Vector.from_elements([tag, tag, tag, tag], fx.Int32)
                if lead:
                    bo.buffer_store(quad, rb, w0 + mine, cache_modifier=CM_DEV)
                v = _load4(rb, w0 + theirs)
                s = fx.Int32(0)
                while ((v[0] != tag) | (v[3] != tag)) & (s < SPIN_MAX):
                    rocdl.s_sleep(1)
                    v = _load4(rb, w0 + theirs)
                    s = s + 1
                if echo:
                    bo.buffer_store(quad, rb, w0 + mine, cache_modifier=CM_DEV)
                i = i + 1
            if lead:
                bo.buffer_store(fx.Int32(clock() - t0), rsrc(out), 0)
        gpu.barrier()

    @flyc.jit
    def launch(
        buf: Int64, out: Int64, xp: Int32, xc: Int32, w0: Int32, salt: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        probe(buf, out, xp, xc, w0, salt).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


def _load4(r, w):
    return fx.Vector(
        bo.buffer_load(r, w, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
    )


_PROBE: list = [None, 0]


def _round_trip(page: torch.Tensor, runs, xp: int, xc: int) -> torch.Tensor:
    """Microseconds a round trip between XCDs ``xp`` and ``xc`` in each run of
    ``runs`` (run indices into the zeroed int32 ``page``); fresh tags every call."""
    if _PROBE[0] is None:
        _PROBE[0] = _build_probe()
    out = torch.zeros(len(runs), dtype=torch.int32, device=page.device)
    for j, run in enumerate(runs):
        _PROBE[1] = (_PROBE[1] + 1) & 0xFFFF
        _run_compiled(
            _PROBE[0], page.data_ptr(), out[j].data_ptr(), xp, xc,
            run * (NUMA_RUN // 4), _PROBE[1] << 12,
            torch.cuda.current_stream(page.device),
        )  # fmt: skip
    torch.cuda.synchronize(page.device)
    return out.float().cpu() * 0.01 / TRIPS


def _die_of_xcd(page: torch.Tensor, reps: int) -> tuple[int, list]:
    """Each XCD's copy on page 0 as a bitmask, and one strong probe pair per die.

    A pair on one die sees a round trip in the near run clearly faster than in the far
    one; its sign says which parity is near. Summing those signed gaps over every pair
    an XCD takes part in votes it onto a die."""
    gaps = torch.zeros(XCDS, XCDS)
    for xp in range(XCDS):
        for xc in range(XCDS):
            t = torch.stack([_round_trip(page, [0, 1], xp, xc) for _ in range(reps)])
            t = t.min(0).values
            gaps[xp, xc] = float((t[1] - t[0]) / t.min())  # > 0: run 0 is the near one
    strong = gaps * (gaps.abs() > GAP)
    vote = strong.sum(1) + strong.sum(0)
    word = sum(int(vote[x] < 0) << x for x in range(XCDS))
    dies = [[x for x in range(XCDS) if (word >> x) & 1 == c] for c in (0, 1)]
    if any(len(d) != XCDS // 2 for d in dies):
        return -1, []
    pairs = [
        max(((a, b) for a in d for b in d if a != b), key=lambda ab: abs(gaps[ab]))
        for d in dies
    ]
    return word, pairs


def _page_flipped(page: torch.Tensor, pairs, reps: int, nruns: int = 4):
    """Whether this page's even runs are homed opposite to page 0's, or None when the
    two pairs do not agree on every one of its first ``nruns`` runs."""
    near = []
    for run in range(nruns):
        t = [
            torch.stack([_round_trip(page, [run], *ab) for _ in range(reps)]).min()
            for ab in pairs
        ]
        near.append(int(t[0] < t[1]))
    even = [1 - run % 2 for run in range(nruns)]
    if near == even:
        return False
    if near == [1 - e for e in even]:
        return True
    return None


def copy_word(scratch: torch.Tensor, start: int, area: int, reps: int = 3) -> int:
    """The copy word of the dual area of ``area`` bytes at byte ``start`` of
    ``scratch`` (both page aligned). Returns 0 where the probe does not settle: every
    CTA then polls copy 0, which is correct and only loses the gain."""
    if (scratch.data_ptr() + start) % NUMA_PAGE:
        raise ValueError(f"dual area at 0x{scratch.data_ptr() + start:x} is not aligned")

    def page_at(p):
        off = start + p * NUMA_PAGE
        n = min(area - p * NUMA_PAGE, NUMA_PAGE)
        return scratch[off : off + n].view(torch.int32)

    word, pairs = _die_of_xcd(page_at(0), reps)
    page_at(0).zero_()
    if word < 0:
        return 0
    out = word
    for p in range(1, -(-area // NUMA_PAGE)):
        pg = page_at(p)
        flip = _page_flipped(pg, pairs, reps, min(4, pg.numel() * 4 // NUMA_RUN))
        pg.zero_()
        if flip is not None:
            out |= (word ^ (0xFF if flip else 0)) << (8 * p)
    return out
