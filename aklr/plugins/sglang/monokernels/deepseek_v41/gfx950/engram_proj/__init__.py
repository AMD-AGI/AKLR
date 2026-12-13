# SPDX-License-Identifier: Apache-2.0
"""Every Engram layer's wkv projection of a step in one launch (``engram_proj.hip``): each rank its rows of
the fp8 weight times the staged bf16 rows, its output columns put straight to every rank's exchange buffer,
in place of the MXFP8 quant, the GEMM, the all-gather and the diagonal copy (spec.py ``_engram_kv``)."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
MAX_TP = 8
MAX_CTAS = 1024
MAX_T = 16
K = 6144
# engram_proj.hip's buffer: flags [MAX_TP][MAX_CTAS] u32, then kv [layers][T][tp * n] bf16
HEADER = MAX_TP * MAX_CTAS * 4
DEADLINE_S = 60.0
# SGLANG_AMD_MONO_DSV41_ENGRAM_PROJ=0: the quant, GEMM, all-gather and diagonal launches;
# SGLANG_AMD_MONO_DSV41_ENGRAM_PROJ_RG: a CTA's 16-column groups (1, 2, 4 or 5; 4: 200 CTAs on MI355X's 256 CUs
# measured fastest, ahead of an even 256-CTA split whose runs the compiler pipelines worse)
ENV = "SGLANG_AMD_MONO_DSV41_ENGRAM_PROJ"


@functools.cache
def ops():
    """``torch.ops`` of ``engram_proj.hip``, built at first use."""
    from aklr.plugins.sglang.monokernels.common.hip_ext import load

    src = os.environ.get("TMP_EG_SRC")  # TMP-EG
    if src:  # TMP-EG
        return load("aklr_dsv41_engram_proj_" + Path(src).stem, {"engram_proj.hip": Path(src).read_text()}, "gfx950")
    return load("aklr_dsv41_engram_proj", {"engram_proj.hip": (_HERE / "engram_proj.hip").read_text()}, "gfx950")


def usable(device: torch.device, size: int) -> bool:
    """Whether the one launch serves a TP group of ``size`` ranks on ``device``."""
    if os.environ.get(ENV, "1") == "0" or not 1 < size <= MAX_TP:
        return False
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx950"


def pick_rg(n: int) -> int:
    rg = int(os.environ.get(ENV + "_RG", "4"))
    for r in (rg, 4, 2, 1):
        if r in (1, 2, 4, 5) and n % (16 * r) == 0:
            return r
    return 1


class EngramProj:
    """One TP group's exchange for ``layers`` Engram layers of ``n`` columns a rank (collective: every rank
    builds it together, ``group`` the gloo group)."""

    def __init__(self, group, rank: int, size: int, device: torch.device, layers: int, n: int):
        from aklr.plugins.sglang.monokernels.common.peer import PeerBuffer

        self.rank, self.size, self.layers, self.n = rank, size, layers, n
        self.rg = pick_rg(n)
        self.dbg = int(os.environ.get('TMP_EG_DBG', '0'))  # TMP-EG
        self.ops = ops()
        nbytes = HEADER + 2 * layers * MAX_T * size * n
        self._buffer = PeerBuffer(nbytes, group, rank, size, device)
        self._buffer.bytes.zero_()
        self.peers = self._buffer.addresses.cpu()
        self.calls = torch.zeros(1, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        torch.distributed.barrier(group=group)

    def takes(self, x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor) -> bool:
        L, T, k = x.shape
        return (
            x.dtype == torch.bfloat16
            and x.is_contiguous()
            and L == self.layers
            and 1 <= T <= MAX_T
            and k == K
            and tuple(w.shape) == (L * self.n, K)
            and w.is_contiguous()
            and ws.is_contiguous()
            and L * self.n // (16 * self.rg) <= MAX_CTAS
        )

    def __call__(self, x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, shuffled: bool) -> torch.Tensor:
        """kv [layers, T, size * n] bf16: every rank's columns of each layer's projection of ``x``
        [layers, T, K] (a view of the exchange buffer, valid until the next call)."""
        L, T, _ = x.shape
        self.ops.engram_proj(x, w, ws, bool(shuffled), self.calls, self.peers, self.rank, self.rg, DEADLINE_S, self.dbg)
        cols = self.size * self.n
        kv = self._buffer.bytes[HEADER : HEADER + 2 * L * T * cols].view(torch.bfloat16)
        return kv.view(L, T, cols)
