# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host runner and buffers of the mono decode launches."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import msgspec
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from aklr.plugins.sglang.monokernels.common import guard
from aklr.plugins.sglang.monokernels.common.numa import copy_word
from aklr.plugins.sglang.monokernels.common.plan import BLOCKS, NUMA_PAGE
from aklr.plugins.sglang.monokernels.common.precompile import compile_only

from .attention.index_query import DIM as IQ_DIM
from .attention.index_query import HEADS as IQ_HEADS
from .attention.index_query import fused as iq_fused
from .attention.plan import DATA, HEAD_DIM, KEYS, Q_RANK, TOPK, WINDOW, Dims
from .layer import PRO as LAYER_PRO  # TMP-PRO
from .layer import SLICES
from .layer import (
    EPOCH_WORDS,
    HIDDEN,
    MAX_TOKENS,
    MonoBuild,
    build_mono_ffn,
    build_mono_k1,
    NO_COMP,
    build_mono_k2,
    build_mono_layer,
    comp_fits,
    ilayer_fits,
    iw_split_fits,
    sx8_fits,
    layer_fits,
    parse_delay,
    peer_half_bytes,
    sent_offsets,
    scratch_bytes,
    scratch_layout,
    scratch_plan,
)
from .stages.dims import Dims as MoeDims
from .stages.moe_shape import EXPERTS
from .stages.moe_shape import TOPK as ROUTE_TOPK
from .token_par import TOKEN_PAR_FROM, token_par

# the index split pays from TP4: at TP2 a bs8 step's indexer sheds ~90 us and the exchange
# costs ~65
INDEX_SPLIT_MIN_TP = 4


def _log():
    import logging

    return logging.getLogger(__name__)


def _report_index_check(exchange, rank: int, every_s: float = 60.0) -> None:
    """Log the index split check's counts every ``every_s`` (rank 0, and any rank with a
    mismatch) from a daemon thread that reads host memory only."""
    import logging
    import threading
    import time

    log = logging.getLogger(__name__)

    def loop():
        while True:
            time.sleep(every_s)
            own, peers, seen = exchange.checked()
            if rank == 0 or own or peers:
                log.info(
                    "DSV4.1 index split check (rank %d): %d own + %d peers' / %d 16 B "
                    "vectors differ",
                    rank, own, peers, seen,
                )  # fmt: skip

    threading.Thread(target=loop, name="index-split-check", daemon=True).start()

__all__ = [
    "BLOCKS",
    "MAX_TOKENS",
    "DSV41MonoRunner",
    "K1Weights",
    "K2Weights",
    "FFNWeights",
]

HC = 4
# below this many rows an ug task takes one FP4 group (``route_at``)
FINE_UG_ROWS = int(os.environ.get("SGLANG_AMD_MONO_FINE_UG_ROWS", "7"))  # TMP-UG
RECORD = DATA + 8  # a token's KV record: 576 B of data, then 8 B of scales
_LOG2E = 1.4426950408889634
# a wait's deadline until the framework sets one from its watchdog timeout
DEFAULT_DEADLINE_S = 60.0


def _ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _check_tensors(owner, tag: str, want: dict) -> None:
    """Raise unless each named tensor has the expected shape and dtype and is contiguous."""
    for name, (shape, dtype) in want.items():
        t = getattr(owner, name)
        if not (
            tuple(t.shape) == shape
            and t.dtype == dtype
            and t.is_contiguous()
            and t.is_cuda
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dtype}"
            )


def check_rows(tag: str, rows: int, device, want: dict) -> None:
    """Raise unless each (tensor, row size, dtype) is ``rows`` contiguous rows on ``device``."""
    for name, (t, size, dtype) in want.items():
        if not (
            t.dtype == dtype
            and t.numel() == rows * size
            and t.is_contiguous()
            and t.device == device
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype} {t.device}, want {rows} x {size} {dtype}"
            )


# SWA cache slots as SGLang's backends hand them out; the kernels read the low word
SLOT_DTYPES = (torch.int32, torch.int64)


def slot_words(slot: torch.Tensor) -> int:
    """A slot's stride in int32 words."""
    return slot.element_size() // 4


def check_cache(tag: str, cache: torch.Tensor, block: int) -> None:
    """Raise unless ``cache`` is uint8 [pages, page bytes] with ``block`` records a page."""
    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.stride(1) == 1
        and cache.stride(0) >= block * RECORD
    ):
        raise RuntimeError(
            f"{tag}: {cache.dtype} {tuple(cache.shape)} {cache.stride()}, "
            f"want uint8 pages of {block} x {RECORD} B"
        )


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"DSv4.1 mono decode: {what} first reached inside a CUDA graph capture"
        )


class FFNWeights(msgspec.Struct):
    """One layer's FFN-launch tensors on this rank, in SGLang's loaded layout."""

    hc_ffn_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_ffn_scale: torch.Tensor  # [3] f32
    hc_ffn_base: torch.Tensor  # [24] f32
    ffn_norm: torch.Tensor  # [5120] bf16
    gate_w: torch.Tensor  # [384, 5120] bf16
    bias: torch.Tensor  # [384] f32 (e_score_correction_bias)
    w13: torch.Tensor  # [384, 2 inter, 2560] fp4x2, aiter (16, 16) shuffle
    w13_s: torch.Tensor  # its scales, aiter shuffle_scale order
    w2: torch.Tensor  # [384, 5120, inter / 2] fp4x2
    w2_s: torch.Tensor
    sgu: torch.Tensor  # shared gate_up [2 inter, 5120] e4m3, row-major
    sgu_s: torch.Tensor  # [2 inter / 32, 160] E8M0
    sw2: torch.Tensor  # shared down [5120, inter] e4m3
    sw2_s: torch.Tensor

    def check(self, tp: int, experts: int = EXPERTS) -> None:
        """Raise unless the MoE tensors have SGLang's loaded layout."""
        d, fp4, e4m3, u8 = (
            MoeDims(tp),
            torch.float4_e2m1fn_x2,
            torch.float8_e4m3fn,
            torch.uint8,
        )
        want = {
            "gate_w": ((experts, HIDDEN), torch.bfloat16),
            "bias": ((experts,), torch.float32),
            "w13": ((experts, 2 * d.inter, HIDDEN // 2), fp4),
            "w13_s": ((experts * 2 * d.inter, HIDDEN // 32), u8),
            "w2": ((experts, HIDDEN, d.inter // 2), fp4),
            "w2_s": ((experts * HIDDEN, d.down_scale_cols), u8),
            "sgu": ((2 * d.sh_inter, HIDDEN), e4m3),
            "sgu_s": ((2 * d.sh_inter // 32, HIDDEN // 32), u8),
            "sw2": ((HIDDEN, d.sh_inter), e4m3),
            "sw2_s": ((HIDDEN // 32, d.sh_inter // 32), u8),
        }
        _check_tensors(self, "MoE", want)


class K1Weights(msgspec.Struct):
    """One layer's attention-seam and attention-front tensors on this rank, as K1 reads them."""

    hc_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_scale: torch.Tensor  # [3] f32
    hc_base: torch.Tensor  # [24] f32
    norm: torch.Tensor  # [5120] input_layernorm
    wqkv: torch.Tensor  # [1792, 5120] e4m3, row-major: wq_a then wkv_a
    wqkv_s: torch.Tensor  # [56, 160] E8M0 (32 x 32 blocks)
    q_norm: torch.Tensor  # [1280] bf16
    kv_norm: torch.Tensor  # [512] bf16
    wqb: torch.Tensor  # [heads * 512, 1280] e4m3, row-major
    wqb_s: torch.Tensor  # [heads * 16, 40] E8M0
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin
    # an index source's indexer (replicated), for K1's index query; None without one
    iq_w: torch.Tensor | None = None  # wq_b [4096, 1280] e4m3
    iq_ws: torch.Tensor | None = None  # its E8M0 blocks [128, 40]
    iw_w: torch.Tensor | None = None  # weights_proj [32, 5120] bf16
    iw_scale: float = 0.0

    def check(self, d: Dims) -> None:
        """Raise unless the attention-front tensors have K1's layout."""
        e4m3, u8, f32, bf = (
            torch.float8_e4m3fn,
            torch.uint8,
            torch.float32,
            torch.bfloat16,
        )
        want = {
            "hc_fn": ((24, HC * HIDDEN), f32),
            "hc_scale": ((3,), f32),
            "hc_base": ((24,), f32),
            "wqkv": ((1792, HIDDEN), e4m3),
            "wqkv_s": ((1792 // 32, HIDDEN // 32), u8),
            "q_norm": ((1280,), bf),
            "kv_norm": ((512,), bf),
            "wqb": ((d.heads * HEAD_DIM, 1280), e4m3),
            "wqb_s": ((d.heads * HEAD_DIM // 32, 1280 // 32), u8),
        }
        if self.iq_w is not None:
            want |= {
                "iq_w": ((IQ_HEADS * IQ_DIM, 1280), e4m3),
                "iq_ws": ((IQ_HEADS * IQ_DIM // 32, 1280 // 32), u8),
                "iw_w": ((IQ_HEADS, HIDDEN), bf),
            }
        _check_tensors(self, "K1", want)
        if not (
            self.norm.shape == (HIDDEN,)
            and self.norm.is_contiguous()
            and self.norm.is_cuda
        ):
            raise RuntimeError(f"K1 norm: {tuple(self.norm.shape)}")
        cs = self.cos_sin
        if not (
            cs.dtype == f32
            and cs.dim() == 2
            and cs.shape[1] == 64
            and cs.is_contiguous()
        ):
            raise RuntimeError(
                f"K1 cos_sin: {tuple(cs.shape)} {cs.dtype}, want [positions, 64] f32"
            )


class K2Weights(msgspec.Struct):
    """One layer's attention-back tensors on this rank, as K2 reads them."""

    woa: torch.Tensor  # [G * 1024, 4096] e4m3, row-major
    woa_s: torch.Tensor  # [G * 32, 128] E8M0 (32 x 32 blocks)
    wob: torch.Tensor  # [5120, G * 1024] e4m3, row-major
    wob_s: torch.Tensor  # [160, G * 32] E8M0
    sink: torch.Tensor  # [heads] f32, this rank's
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin

    def check(self, d: Dims) -> None:
        """Raise unless the attention-back tensors have K2's layout."""
        g, e4m3, u8 = d.groups, torch.float8_e4m3fn, torch.uint8
        want = {
            "woa": ((g * 1024, d.group_k), e4m3),
            "woa_s": ((g * 32, d.group_k // 32), u8),
            "wob": ((HIDDEN, g * 1024), e4m3),
            "wob_s": ((HIDDEN // 32, g * 32), u8),
            "sink": ((d.heads,), torch.float32),
        }
        _check_tensors(self, "K2", want)
        cs = self.cos_sin
        if not (cs.dtype == torch.float32 and cs.dim() == 2 and cs.shape[1] == 64):
            raise RuntimeError(f"K2 cos_sin: {tuple(cs.shape)} {cs.dtype}")


def _tl_probe(r):  # TMP-TL
    import time  # TMP-TL

    out = os.environ["TL_OUT"]  # TMP-TL
    tag = f"r{r.rank}_{'d' if r.route['experts'] != EXPERTS else 't'}"  # TMP-TL
    while not os.path.exists(out + ".go"):  # TMP-TL
        time.sleep(2)  # TMP-TL
    torch.cuda.set_device(r.device)  # TMP-TL
    ws = os.environ.get("TL_W")  # TMP-TL: widths to save (all)
    if os.environ.get("TL_R", str(r.rank)) != str(r.rank):  # TMP-TL: the ranks to save
        return
    for k in range(int(os.environ.get("TL_N", "40"))):  # TMP-TL
        for w in [w for w in r._scratch if not ws or str(w) in ws.split(",")]:  # TMP-TL
            torch.save(r.timeline(w).cpu(), f"{out}/{tag}_w{w}_{k}.pt")  # TMP-TL
        time.sleep(0.3)  # TMP-TL


class DSV41MonoRunner:
    """The mono decode runner of one TP rank (``group``: gloo, for the peer handle exchange).

    The route and window are the target's by default; the DSpark draft's runner has its
    own (128 experts, top-3, a FP4 group an ug task, and a window of 128 plus the block's
    keys)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        group,
        device: torch.device | str = "cuda",
        experts: int = EXPERTS,
        topk: int = ROUTE_TOPK,
        ug_groups: int | None = None,
        swa_width: int = WINDOW,
        shuffled: bool = False,
    ):
        _ensure_writable_flydsl_cache()
        from aklr.plugins.sglang.monokernels.common.peer import PeerBuffer

        self.tp, self.rank = tp, rank
        self.route = dict(experts=experts, topk=topk, swa_width=swa_width)
        if ug_groups not in (None, 1, 2):
            raise ValueError(
                f"ug_groups is the FP4 groups an ug task takes, 1 or 2 (None: by "
                f"width), got {ug_groups}"
            )
        self.ug_groups = ug_groups
        self.timeline_on = os.environ.get("SGLANG_AMD_MONO_TIMELINE") == "1"
        self.token_par_on = os.environ.get("SGLANG_AMD_MONO_TOKEN_PAR", "1") == "1"
        # timing only: an index source's K1 spins some CTAs (``layer.parse_delay``)
        self.k1_delay = parse_delay(os.environ.get("SGLANG_AMD_MONO_DSV41_K1_DELAY", ""))
        # a KV source's ratio-2 compressor in K1 (``attention.compressor``), where it fits
        self.comp_on = (
            os.environ.get("SGLANG_AMD_MONO_DSV41_FUSED_COMPRESSOR", "1") == "1"
        )  # aklr: on by default
        # ... token parallel too (default 0: SGLang's after K1 there; its finish and pushes
        # cost K1 ~13 us a layer at TP2 48 rows, more than SGLang's compressor chain)
        self.comp_tok_par = (
            os.environ.get("SGLANG_AMD_MONO_DSV41_FUSED_COMPRESSOR_TOK_PAR", "0") == "1"
        )
        # the index head weights split over CTAs (``index_query.run_iw_split``) on every
        # index source; on the compressor's layers with it regardless
        self.iw_split_on = os.environ.get("SGLANG_AMD_MONO_DSV41_IW_SPLIT", "1") == "1"  # aklr: on by default
        # aklr: an index source without a compressor as one launch (``layer(isel=)``)
        self.ilayer_on = os.environ.get("SGLANG_AMD_MONO_DSV41_ILAYER", "1") == "1"
        # K2 leaves its MoE's TP partials in the peer buffer where the next launch is a
        # folding K1, which sums them in its slices (``k2(defer_red=)``); aklr: on by default
        self.red_fold_on = os.environ.get("SGLANG_AMD_MONO_DSV41_RED_FOLD", "1") == "1"
        # aklr, SGLANG_AMD_MONO_DSV41_LAYER_F0 (ROCm/ATOM's f0 layers): a layer with no post
        # owed (the first, past an Engram write, a draft's first stage) as one launch too
        self.f0_on = os.environ.get("SGLANG_AMD_MONO_DSV41_LAYER_F0", "1") == "1"
        # the sublayers' TP partials as sentinel words, not tagged pairs (``MonoBuild.sent``)
        self.sent_on = os.environ.get("SGLANG_AMD_MONO_DSV41_SENT", "1") == "1"
        # the slices hand wqkv_a its MXFP8 input directly, no norm stage (``MonoBuild.sx8``)
        self.sx8_on = os.environ.get("SGLANG_AMD_MONO_DSV41_SX8", "1") == "1"
        # (rows, x's address) of the K2 that left its partials for the next K1
        self._red_deferred = None
        # aklr, SGLANG_AMD_MONO_DSV41_SHARD: fused layers' seams on this rank's columns
        # (``MonoBuild.shard_a`` / ``shard_f``); a sharded FFN seam's partials are owed to
        # the next launch's sharded attention seam
        # ("2": the fused index sources' too; "3": the FFN seams alone, their R_new
        # gathered to every rank for the next launch's unsharded attention seam)
        shard = os.environ.get("SGLANG_AMD_MONO_DSV41_SHARD", "2")
        self.shard_on, self.shard_idx = shard in ("1", "2", "3"), shard == "2"
        self.shard_gather = shard == "3"
        self._shard_pending = False
        # the index sources' rows split by request across ranks (``index_rows``): "1", or
        # "emulate" (timing only: a rank scores its own rows and exchanges nothing)
        self.index_split = os.environ.get("SGLANG_AMD_MONO_DSV41_INDEX_SPLIT", "0")
        if self.index_split not in ("0", "1", "emulate"):
            raise ValueError(
                f"SGLANG_AMD_MONO_DSV41_INDEX_SPLIT is 0, 1 or emulate, got {self.index_split}"
            )
        # K1 / K2 read wqkv, wq_b and wo_b in aiter's (16, 16) preshuffle
        self.shuffled = shuffled
        self.d = Dims(tp)
        dev = torch.device(device)
        if dev.index is None:
            dev = torch.device(dev.type, torch.cuda.current_device())
        self.device = dev
        self._scratch: dict[int, torch.Tensor] = {}
        # [epoch, the guard block (deadline, error words), a mark per CTA, the MoE's counters]
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
        self.set_deadline(DEFAULT_DEADLINE_S)
        self.q = torch.zeros(
            MAX_TOKENS, self.d.heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
        )
        # K1's outputs: the attention seam's residual and mixes
        self.res_mid = torch.zeros(
            MAX_TOKENS, HC, HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.post_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.comb_a = torch.zeros(MAX_TOKENS, HC, HC, dtype=torch.float32, device=dev)
        self.pre_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        # K2's key table, by K1 (by K2 on an index source): a slot a key, (kv_len, ntopk) a token
        self.kt = torch.zeros(MAX_TOKENS * KEYS, dtype=torch.int32, device=dev)
        self.klen = torch.zeros(2 * MAX_TOKENS, dtype=torch.int32, device=dev)
        # a window-only layer's top-k: none (K1 reads the table, ntopk is 0)
        self.no_topk = torch.zeros(MAX_TOKENS, TOPK, dtype=torch.int32, device=dev)
        self.no_topk_lens = torch.zeros(MAX_TOKENS, dtype=torch.int32, device=dev)
        # the first layer's incoming pre mix: copy 0 of the broadcast embedding
        self.first_pre = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.first_pre[:, 0] = 1.0
        # an index source's K1 outputs, its compressor and indexer's inputs
        self.normed = torch.zeros(MAX_TOKENS, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.qr = torch.zeros(MAX_TOKENS, Q_RANK, dtype=torch.bfloat16, device=dev)
        # K1's index query (``index_query``) in SGLang's index_q_rope_pack_weights_flydsl layout
        self.iq = torch.zeros(
            MAX_TOKENS, IQ_HEADS, IQ_DIM // 2, dtype=torch.int8, device=dev
        )
        self.iqs = torch.zeros(MAX_TOKENS, 1, 4, 16, 4, dtype=torch.uint8, device=dev)
        self.iw = torch.zeros(MAX_TOKENS, IQ_HEADS, dtype=torch.bfloat16, device=dev)
        # the record an absent key reads: zero data and scales, masked anyway
        self.zero_rec = torch.zeros(1024, dtype=torch.uint8, device=dev)
        self.qk_scale = (
            torch.tensor([HEAD_DIM**-0.5 * _LOG2E], dtype=torch.float32)
            .view(torch.int32)
            .item()
        )
        # two parity halves, then the guard's flags: rank r's failed wait sets word r on every rank
        half = peer_half_bytes(tp)
        self.peer = PeerBuffer(2 * half + guard.FLAG_BYTES, group, rank, tp, dev)
        self.peer.bytes.zero_()
        # every sentinel word starts unwritten (``MonoBuild.sent``)
        so = sent_offsets(tp)
        for h in (0, half):
            self.peer.bytes[h + so["sattn"] : h + half].fill_(0xFF)
        # the index sources' rows from their owner ranks (``index_rows``), collective
        self.index_exchange = None
        # SGLANG_AMD_MONO_DSV41_INDEX_SPLIT_CHECK=1: a replicated selection beside the split
        # one (``k2i_check``), compared row by row in the exchange
        # ("full": the split path scores every row too, isolating the reference and the exchange)
        self.index_check_mode = os.environ.get("SGLANG_AMD_MONO_DSV41_INDEX_SPLIT_CHECK", "0")
        self.index_check = self.index_check_mode in ("1", "full")
        self.k2i_check = None
        if self.index_split == "1" and tp >= INDEX_SPLIT_MIN_TP:
            from .index_exchange import IndexExchange

            self.index_exchange = IndexExchange(
                group, rank, tp, dev, DEFAULT_DEADLINE_S, check=self.index_check
            )
        self._kernels: dict = {}
        # the index sources' indexer (``enable_k2i``): the target's runner only
        self.k2i = None
        if os.environ.get("TL_OUT"):  # TMP-TL
            import threading  # TMP-TL

            threading.Thread(target=_tl_probe, args=(self,), daemon=True).start()  # TMP-TL

    def enable_k2i(self, bound_max: int):
        """K2i's buffers and builds, for column bounds up to ``bound_max`` (the
        server's longest context: a ratio-1 source's compressed length)."""
        from .indexer.runner import K2iRunner

        no_capture("the K2i buffers")
        self.k2i = K2iRunner(device=self.device, bound_max=bound_max)
        if self.index_exchange is not None and self.index_check:
            self.k2i_check = K2iRunner(device=self.device, bound_max=bound_max)
            i32 = dict(dtype=torch.int32, device=self.device)
            self.index_ref = (
                torch.empty(MAX_TOKENS, 512, **i32),
                torch.empty(MAX_TOKENS, 512, **i32),
            )
            _report_index_check(self.index_exchange, self.rank)
        return self.k2i

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline (below the server's watchdog timeout)."""
        ticks = guard.deadline_ticks(seconds)
        exchange = getattr(self, "index_exchange", None)  # None before __init__ builds it
        if exchange is not None:
            exchange.deadline_s = seconds
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def scratch(self, tokens: int) -> torch.Tensor:
        """Return this width's scratch, allocated before graph capture.

        It starts on a page boundary, so that the dual regions' two copies land one on
        each I/O die; a probe measures which copy each XCD then polls and leaves the
        answer in the NUMAW word the launches read (``common.numa``)."""
        buf = self._scratch.get(tokens)
        if buf is None:
            no_capture(f"step width {tokens}")
            layout, pages = scratch_plan(
                tokens, self.tp, self.timeline_on, **self.route_at(tokens)
            )
            nbytes = max(o + n for o, n in layout.values())
            raw = torch.zeros(nbytes + NUMA_PAGE, dtype=torch.uint8, device=self.device)
            pad = -raw.data_ptr() % NUMA_PAGE
            buf = raw[pad : pad + nbytes]
            if pages:
                at, area = layout["dual"]
                word = copy_word(buf, at, area)
                off = layout["numaw"][0]
                signed = word - (1 << 32) if word >= 1 << 31 else word
                buf[off : off + 4].view(torch.int32)[0] = signed
                _log().debug("DSv4.1 mono: width %d NUMA copy word 0x%x", tokens, word)
            self._scratch[tokens] = buf
        return buf

    def route_at(self, tokens: int) -> dict:
        """The route every launch and the scratch of this width share.

        Below ``FINE_UG_ROWS`` rows an ug task takes one FP4 group, so twice the tasks
        end closer together (ROCm/ATOM's fine ug); the draft fixes its own."""
        ug = self.ug_groups
        if ug is None:
            ug = 1 if tokens < FINE_UG_ROWS else 2
        return {**self.route, "ug_groups": ug}

    def timeline(self, tokens: int) -> torch.Tensor:
        """The last launch's stage marks at this width: int64 [BLOCKS, TL_POINTS],
        100 MHz ticks (SGLANG_AMD_MONO_TIMELINE=1 builds only)."""
        from aklr.plugins.sglang.monokernels.common.stamps import TL_POINTS, TL_SLOTS

        lay = scratch_layout(tokens, self.tp, True, **self.route_at(tokens))
        off, n = lay["timeline"]
        return (
            self.scratch(tokens)[off : off + n]
            .view(torch.int64)
            .view(BLOCKS * TL_SLOTS, TL_POINTS)
        )

    def tok_par(self, tokens: int) -> bool:
        """Whether a target step of this width runs token parallel (``token_par``)."""
        return self.token_par_on and token_par(tokens, self.tp)

    @staticmethod
    def supports(tokens: int) -> bool:
        return 1 <= tokens <= MAX_TOKENS

    def index_ranges(self, tokens: int, per_req: int) -> list[tuple[int, int]] | None:
        """Every rank's rows [lo, hi) of an index source's top-k when they split by
        request (whole requests a rank, so a request's rows share one key load), or None."""
        if (
            self.index_split == "0"
            or self.tp < INDEX_SPLIT_MIN_TP
            or tokens < TOKEN_PAR_FROM
        ):
            return None
        nreq = tokens // per_req
        if nreq * per_req != tokens or nreq < self.tp:
            return None
        return [
            (q * nreq // self.tp * per_req, (q + 1) * nreq // self.tp * per_req)
            for q in range(self.tp)
        ]

    def index_rows(self, tokens: int, per_req: int) -> tuple[int, int] | None:
        """This rank's rows of ``index_ranges``, or None."""
        ranges = self.index_ranges(tokens, per_req)
        return None if ranges is None else ranges[self.rank]

    def comp_ok(self, tokens: int, per_req: int, tok_par: bool, iq: bool) -> bool:
        """Whether an index source's K1 at this width runs the compressor of steps of
        ``per_req`` rows a request (``attention.compressor``): its CTAs fit, and token
        parallel a rank's rows are whole requests."""
        iq = iq and self.iq_fused(tokens, tok_par)
        own = tokens // self.tp if tok_par else tokens
        return (
            self.comp_on
            and per_req > 0
            and (self.comp_tok_par or not tok_par)
            and own % per_req == 0
            and comp_fits(tokens, self.tp, tok_par, iq)
        )

    def iq_fused(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether an index source's K1 at this width computes its index query
        (``index_query``); else SGLang's chain does, after K1."""
        return iq_fused(tokens, tok_par)

    def k1_kernel(
        self,
        tokens: int,
        fold: bool = True,
        index: bool = False,
        iq: bool = False,
        tok_par: bool = False,
        comp: int = 0,
        comp_k: bool = False,
        pend_peer: bool = False,
        comp_r: int = 2,
    ):
        """K1 at this width; it writes K2's key table unless the layer is an index
        source (whose top-k comes after K1). ``iq``: the index query too, where
        ``iq_fused``; ``comp``: a KV source's compressor, ``comp`` rows a request
        (``comp_k``: and its index keys; ``comp_r``: its compress ratio); ``pend_peer``:
        the owed x from the previous K2's MoE partials (``k2(defer_red=)``)."""
        iq = iq and self.iq_fused(tokens, tok_par)
        iw_split = bool(
            iq
            and (self.iw_split_on or comp)
            and iw_split_fits(tokens, self.tp, tok_par)
        )
        comp_r = comp_r if comp else 2
        sx8 = self.sx8_on and not index and not tok_par and sx8_fits(tokens)
        key = (tokens, "k1", fold, index, iq, tok_par, comp, comp_k, iw_split, pend_peer, comp_r, sx8)
        if key not in self._kernels:
            no_capture(f"K1 width {tokens}")
            self._kernels[key] = build_mono_k1(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=not index,
                    fold=fold,
                    index=index,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    tok_par=tok_par,
                    iq=iq,
                    comp=comp,
                    comp_k=comp_k,
                    comp_r=comp_r,
                    iw_split=iw_split,
                    pend_peer=pend_peer,
                    sent=self.sent_ok(tok_par),
                    sx8=sx8,
                    **(self.k1_delay if index else {}),
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def precompile(
        self,
        tokens: int,
        k1=(),
        k2=(),
        ffn: bool = False,
        k2i: bool = False,
        tok_par: bool = False,
        k2i_page8: bool = False,
        layer=(),
        red_fold: bool = False,
        ksel: int = 0,
        ilayer: bool = False,
        ilayer_comp=(),
    ) -> None:
        """Allocate this width's scratch and compile its launches without running them.

        K1 for each (fold, index, iq[, comp, comp_k[, comp_r]]) in ``k1``, K2 for each
        (compressed, index) in ``k2``, the fused layer for each compressed in ``layer``
        (``layer_ok`` first), the FFN launch, and K2i (``enable_k2i`` first)."""
        self.scratch(tokens)
        kernels = [
            self.k1_kernel(
                tokens, *v[:3], tok_par=tok_par, comp=v[3] if len(v) > 3 else 0,
                comp_k=len(v) > 4 and v[4], comp_r=v[5] if len(v) > 5 else 2,
            )
            for v in sorted(k1)
            if len(v) < 4
            or (self.comp_ok(tokens, v[3], tok_par, v[2]) and not (tok_par and v[5:] == (1,)))
        ]  # fmt: skip
        kernels += [self.k2_kernel(tokens, *v, tok_par=tok_par) for v in sorted(k2)]
        if ksel and not tok_par:  # aklr: an index source's K2 selecting its top-k
            kernels += [
                self.k2_kernel(tokens, v[0], True, False, dr, ksel, k2i_page8)
                for v in sorted(k2)
                if v[1]
                for dr in (False, True)
                if not dr or (red_fold and self.red_fold_ok(tokens, tok_par))
            ]  # fmt: skip
        if red_fold and self.red_fold_ok(tokens, tok_par):
            # ``k2(defer_red=)`` and the folding K1 after it
            kernels += [
                self.k1_kernel(
                    tokens, *v[:3], comp=v[3] if len(v) > 3 else 0,
                    comp_k=len(v) > 4 and v[4], pend_peer=True,
                    comp_r=v[5] if len(v) > 5 else 2,
                )
                for v in sorted(k1)
                if v[0] and (len(v) < 4 or self.comp_ok(tokens, v[3], tok_par, v[2]))
            ]  # fmt: skip
            kernels += [self.k2_kernel(tokens, *v, defer_red=True) for v in sorted(k2)]
        kernels += [self.layer_kernel(tokens, c) for c in sorted(layer)]
        if layer and self.f0_on:
            # aklr: the fused layers with no post owed (``layer(x=None)``)
            kernels += [
                self.layer_kernel(tokens, c, False, dr, fold=False)
                for c in sorted(layer)
                for dr in (False, True)
                if not dr or (red_fold and self.red_fold_ok(tokens, tok_par))
            ]
        if layer and red_fold and self.red_fold_ok(tokens, tok_par):
            kernels += [
                self.layer_kernel(tokens, c, pp, dr)
                for c in sorted(layer)
                for pp, dr in ((True, True), (True, False), (False, True))
            ]
        if ilayer and ksel == 2 and not tok_par and self.ilayer_ok(tokens):
            # aklr: an index source without a compressor as one launch (``layer(isel=)``)
            combos = [(False, False)]
            if red_fold and self.red_fold_ok(tokens, tok_par):
                combos += [(True, True), (True, False), (False, True)]
            kernels += [
                self.layer_kernel(tokens, True, pp, dr, True, k2i_page8) for pp, dr in combos
            ]
            # aklr: with its compressor, for each (comp, comp_k, comp_r) in ``ilayer_comp``
            kernels += [
                self.layer_kernel(tokens, True, pp, dr, True, k2i_page8, comp=n, comp_k=ck, comp_r=cr)
                for n, ck, cr in sorted(ilayer_comp)
                if self.comp_ok(tokens, n, False, True)
                and self.ilayer_ok(tokens, (n, ck, None, cr))
                for pp, dr in combos
            ]  # fmt: skip
        if ffn:
            kernels.append(self.ffn_kernel(tokens))
        if k2i:
            kernels.append(self.k2i.kernel(tokens))
        if k2i_page8:  # aklr: for an index plane of 8-slot pages
            kernels.append(self.k2i.kernel(tokens, True))
        for launch in kernels:
            compile_only(launch)

    def ffn_kernel(self, tokens: int):
        key = (tokens, "ffn")
        if key not in self._kernels:
            no_capture(f"FFN launch width {tokens}")
            self._kernels[key] = build_mono_ffn(
                MonoBuild(
                    tokens,
                    self.tp,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    sent=self.sent_ok(False),
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def sent_ok(self, tok_par: bool) -> bool:
        """Whether a launch's TP partials are sentinel words (``MonoBuild.sent``)."""
        return self.sent_on and self.tp > 1 and not tok_par

    def shard_ok(self, tokens: int) -> bool:
        """aklr: whether fused layers of this width may shard their seams (``layer(shard_f=)``)."""
        return (
            self.shard_on
            and self.tp > 1
            and SLICES % self.tp == 0
            and self.sent_ok(False)
            and self.red_fold_ok(tokens)
            and self.sx8_on
            and sx8_fits(tokens)
            and not LAYER_PRO
        )

    def _no_shard(self, what: str) -> None:
        if self._shard_pending:
            self._shard_pending = False
            raise RuntimeError(f"DSv4.1 mono: {what} after a sharded FFN seam")

    def red_fold_ok(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether K2 may leave its MoE partials to the next K1 (``k2(defer_red=)``)."""
        return self.red_fold_on and self.tp > 1 and not tok_par

    def k2_kernel(
        self,
        tokens: int,
        compressed: bool = True,
        index: bool = False,
        tok_par=False,
        defer_red: bool = False,
        ksel: int = 0,
        kp8: bool = False,
    ):
        key = (tokens, "k2", compressed, index, tok_par, defer_red, ksel, kp8)
        if key not in self._kernels:
            no_capture(f"K2 width {tokens}")
            self._kernels[key] = build_mono_k2(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=True,
                    index=index,
                    compressed=compressed,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    tok_par=tok_par,
                    defer_red=defer_red,
                    sent=self.sent_ok(tok_par),
                    ksel=ksel if index else 0,
                    kp8=kp8 and bool(ksel) and index,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def _layer_build(
        self, tokens: int, compressed: bool, pend_peer=False, defer_red=False,
        index: bool = False, kp8: bool = False, shard_a: bool = False, shard_f: bool = False,
        shard_g: bool = False, resg_in: bool = False, fold: bool = True, comp: int = 0,
        comp_k: bool = False, comp_r: int = 2,
    ) -> MonoBuild:  # fmt: skip
        """``index`` (aklr): an index source (``ilayer_fits``), its top-k scored and
        selected in the launch (``ksel`` 2; ``kp8``: 8-slot pages); ``comp``, ``comp_k``,
        ``comp_r``: its compressor in the launch, as ``k1_kernel``'s."""
        extra = (
            dict(
                index=True, iq=True, ksel=2, kp8=kp8, comp=comp, comp_k=comp_k, comp_r=comp_r,
                iw_split=iw_split_fits(tokens, self.tp, False),
                # TMP-ISX8: the slices hand wqkv_a its input in the fused index layer too
                sx8=self.sx8_on and sx8_fits(tokens)
                and os.environ.get("SGLANG_AMD_MONO_DSV41_ISX8", "1") == "1",
            )  # fmt: skip
            if index
            else dict(sx8=self.sx8_on and sx8_fits(tokens))
        )
        return MonoBuild(
            tokens,
            self.tp,
            compressed=compressed,
            shuffled=self.shuffled,
            fault_site=self.fault_site,
            fault_after=self.fault_after,
            timeline=self.timeline_on,
            fused=True,
            fold=fold,
            pend_peer=pend_peer,
            defer_red=defer_red,
            sent=self.sent_ok(False),
            shard_a=shard_a,
            shard_f=shard_f,
            shard_g=shard_g,
            resg_in=resg_in,
            **extra,
            **self.route_at(tokens),
        )

    def layer_ok(self, tokens: int) -> bool:
        """Whether a layer without an indexer runs as one launch at this width
        (``layer``, ``build_mono_layer``)."""
        return self.supports(tokens) and layer_fits(self._layer_build(tokens, True))

    def ilayer_ok(self, tokens: int, cfuse: tuple | None = None) -> bool:
        """aklr: whether an index source runs as one launch at this width, its top-k
        selected in it (``layer(isel=)``, ``ilayer_fits``); ``cfuse``: with its
        compressor, ``k1(comp=)``'s tuple."""
        per_req, comp_k, _, comp_r = (0, False, None, 2) if cfuse is None else cfuse
        return (
            self.ilayer_on
            and self.supports(tokens)
            and self.iq_fused(tokens)
            and self.iw_split_on
            and ilayer_fits(
                self._layer_build(
                    tokens, True, index=True, comp=per_req, comp_k=comp_k, comp_r=comp_r
                )
            )
        )

    def layer_kernel(
        self, tokens: int, compressed: bool = True, pend_peer=False, defer_red=False,
        index: bool = False, kp8: bool = False, shard_a: bool = False, shard_f: bool = False,
        shard_g: bool = False, resg_in: bool = False, fold: bool = True, comp: int = 0,
        comp_k: bool = False, comp_r: int = 2,
    ):  # fmt: skip
        """``pend_peer``: its owed x from the previous launch's MoE partials;
        ``defer_red``: its own MoE's partials left to the next launch (RED_FOLD);
        ``index``, ``kp8``, ``shard_a``, ``shard_f``, ``shard_g``, ``resg_in``, ``comp``,
        ``comp_k``, ``comp_r``: ``_layer_build``'s; ``fold`` False (aklr, ``f0_on``): no
        post owed."""
        key = (
            tokens, "layer", compressed, pend_peer, defer_red, index, kp8, shard_a, shard_f,
            shard_g, resg_in, fold, comp, comp_k, comp_r,
        )  # fmt: skip
        if key not in self._kernels:
            no_capture(f"fused layer width {tokens}")
            self._kernels[key] = build_mono_layer(
                self._layer_build(
                    tokens, compressed, pend_peer, defer_red, index, kp8, shard_a, shard_f,
                    shard_g, resg_in, fold, comp, comp_k, comp_r,
                )  # fmt: skip
            )
        return self._kernels[key]

    @staticmethod
    def _outs(M: int, residual: torch.Tensor) -> tuple:
        dev = residual.device
        return (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.empty_like(residual),
            torch.empty(M, HC, 1, dtype=torch.float32, device=dev),
            torch.empty(M, HC, HC, dtype=torch.float32, device=dev),
            torch.empty(M, HC, dtype=torch.float32, device=dev),
        )

    def ffn(
        self,
        w: FFNWeights,
        part: torch.Tensor,  # [M, 5120] bf16: this rank's unreduced wo_b output
        residual: torch.Tensor,  # [M, 4, 5120] bf16, after the attention seam
        post_mix: torch.Tensor,  # [M, 4, 1] f32, the attention seam's
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        pre_mix: torch.Tensor,  # [M, 4] f32
        outs: tuple | None = None,
    ):
        """Run the FFN launch: attention TP reduce, FFN seam, MoE and all-reduce."""
        M = part.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "part": (part, HIDDEN, bf),
                "residual": (residual, HC * HIDDEN, bf),
                "post": (post_mix, HC, f32),
                "comb": (res_mix, HC * HC, f32),
                "pre": (pre_mix, HC, f32),
            },
        )
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        _run_compiled(
            self.ffn_kernel(M),
            part.data_ptr(),
            residual.data_ptr(),
            post_mix.data_ptr(),
            res_mix.data_ptr(),
            pre_mix.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            torch.cuda.current_stream(),
        )
        return outs

    def k1(
        self,
        w: K1Weights,
        x: torch.Tensor | None,  # [M, 5120] bf16: the prior layer's pending MoE output
        residual: torch.Tensor,  # [M, 4, 5120] bf16: its pending residual
        post: torch.Tensor | None,  # [M, 4, 1] f32: its pending FFN post mix
        comb: torch.Tensor | None,  # [M, 4, 4] f32
        pre: torch.Tensor,  # [M, 4] f32: the incoming pre mix (its FFN pre mix)
        pos: torch.Tensor,  # [>= M] int64 positions
        slot: torch.Tensor,  # [>= M] int32 or int64 SWA cache slots
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        keys: tuple,  # int32 [>= M, ...]: window slots, window lengths, top-k slots, top-k lengths
        index: bool = False,
        tok_par: bool = False,
        aux: torch.Tensor | None = None,  # [>= M, 5120] bf16, any row stride: a capture
        comp: tuple | None = None,  # (rows a request, owns_k, ``layer.COMP_ARGS*``, ratio)
    ):
        """Run K1: the pending post, this layer's attention seam and the attention front.

        It writes the step's SWA KV records and K2's key table, and returns (q, residual,
        post, comb, pre) as views of the runner's buffers. ``x`` None: the residual
        arrives settled, with no post to fold in (the first layer, after an Engram
        write). ``index``: an index source, whose top-k comes after K1, so K1 writes
        ``normed`` and ``qr`` for the indexer and leaves the key table to K2.
        ``tok_par`` (``token_par``): the residual, post, comb and pre rows in and out
        are this rank's alone. ``aux`` receives the residual streams' mean for DSpark."""
        M = residual.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        bf, f32 = torch.bfloat16, torch.float32
        fold = x is not None
        self._no_shard("K1")
        pend_peer = self._take_deferred(x, M)
        want = {
            "residual": (residual, HC * HIDDEN, bf),
            "pre": (pre, HC, f32),
        }
        if fold:
            want |= {
                "x": (x, HIDDEN, bf),
                "post": (post, HC, f32),
                "comb": (comb, HC * HC, f32),
            }
        check_rows("K1", M, self.device, want)
        if aux is not None and not (
            aux.dtype == bf
            and aux.shape[0] >= M
            and aux.shape[-1] == HIDDEN
            and aux.stride(-1) == 1
            and aux.stride(0) % 8 == 0
            and aux.device == self.device
        ):
            raise RuntimeError(f"K1 aux: {tuple(aux.shape)} {aux.stride()} {aux.dtype}")
        if not fold:  # unread: the seam takes the residual as it is
            x = post = comb = residual
        for name, t, dtypes in (
            ("positions", pos, (torch.int64,)),
            ("slots", slot, SLOT_DTYPES),
        ):
            if not (t.dtype in dtypes and t.numel() >= M and t.is_contiguous()):
                raise RuntimeError(f"K1 {name}: {tuple(t.shape)} {t.dtype}")
        check_cache("K1 SWA cache", swa, swa_block)
        for name, t, width in zip(
            ("window slots", "window lengths", "top-k slots", "top-k lengths"),
            keys,
            ((self.route["swa_width"],), None, (TOPK,), None),
        ):
            if not (
                t is not None
                and t.dtype == torch.int32
                and t.is_contiguous()
                and t.shape[0] >= M
                and (width is None or tuple(t.shape[1:]) == width)
            ):
                raise RuntimeError(
                    f"K1 {name}: "
                    + ("None" if t is None else f"{tuple(t.shape)} {t.dtype}")
                )
        swa_idx, swa_lens, topk, topk_lens = (t.data_ptr() for t in keys)
        iq = w.iq_w is not None and self.iq_fused(M, tok_par)
        iqa = (
            (w.iq_w.data_ptr(), w.iq_ws.data_ptr(), w.iw_w.data_ptr())
            if iq
            else (0, 0, 0)
        )
        iw_bits = struct.unpack("<i", struct.pack("<f", w.iw_scale))[0]
        per_req, comp_k, comp_args, comp_r = (0, False, NO_COMP, 2) if comp is None else comp
        _run_compiled(
            self.k1_kernel(M, fold, index, iq, tok_par, per_req, comp_k, pend_peer, comp_r),
            residual.data_ptr(),
            x.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            w.hc_fn.data_ptr(),
            w.hc_scale.data_ptr(),
            w.hc_base.data_ptr(),
            w.norm.data_ptr(),
            self.res_mid.data_ptr(),
            0 if aux is None else aux.data_ptr(),
            HIDDEN if aux is None else aux.stride(0),
            self.post_a.data_ptr(),
            self.comb_a.data_ptr(),
            self.pre_a.data_ptr(),
            w.wqkv.data_ptr(),
            w.wqkv_s.data_ptr(),
            w.q_norm.data_ptr(),
            w.kv_norm.data_ptr(),
            w.wqb.data_ptr(),
            w.wqb_s.data_ptr(),
            w.cos_sin.data_ptr(),
            pos.data_ptr(),
            slot.data_ptr(),
            slot_words(slot),
            swa.data_ptr(),
            swa.stride(0),
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            self.q.data_ptr(),
            self.normed.data_ptr(),
            self.qr.data_ptr(),
            *iqa,
            iw_bits,
            w.cos_sin.shape[0],
            self.iq.data_ptr(),
            self.iqs.data_ptr(),
            self.iw.data_ptr(),
            *comp_args,
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            torch.cuda.current_stream(),
        )
        return (
            self.q[:M],
            self.res_mid[:M],
            self.post_a[:M],
            self.comb_a[:M],
            self.pre_a[:M],
        )

    def k2(
        self,
        aw: K2Weights,
        w: FFNWeights,
        rows: int,
        pos: torch.Tensor,  # [>= rows] int64, K1's positions
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        comp: torch.Tensor | None,  # its compressed cache, the same layout
        comp_block: int,
        outs: tuple | None = None,
        slot: torch.Tensor | None = None,  # an index source's: K1's slots and keys
        keys: tuple | None = None,
        index: bool = False,
        tok_par: bool = False,
        defer_red: bool = False,
        isel: dict | None = None,
    ):
        """Run K2 on K1's outputs: attention back, TP reduce, FFN seam, MoE and all-reduce.

        ``comp`` None: a window-only layer. ``index``: an index source; K2 first builds
        the key table from ``keys``, whose top-k the indexer selected after K1.
        ``defer_red`` (where ``red_fold_ok``): the MoE's TP partials stay in the peer
        buffer, ``out`` is not written, and the next launch must be K1 (or the fused
        layer) folding this ``out`` (it sums the partials itself). ``isel`` (aklr, an
        index source, ``spec._select``): K2 selects the top-512 itself from K2i's logits
        (``ksel`` 1) or scores them first (2), into ``raw_out`` and ``keys``' page indices."""
        M = rows
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        if self._red_deferred is not None:
            raise RuntimeError("DSv4.1 mono: a K2 left its MoE partials to no K1")
        self._no_shard("K2")
        defer_red = defer_red and self.red_fold_ok(M, tok_par)
        residual = self.res_mid[:M]
        post, comb, pre = self.post_a[:M], self.comb_a[:M], self.pre_a[:M]
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "K2",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        check_cache("K2 SWA cache", swa, swa_block)
        compressed = comp is not None
        if compressed:
            check_cache("K2 compressed cache", comp, comp_block)
        else:  # unread: the window's keys only
            comp, comp_block = swa, swa_block
        if not (pos.dtype == torch.int64 and pos.numel() >= M and pos.is_contiguous()):
            raise RuntimeError(f"K2 positions: {tuple(pos.shape)} {pos.dtype}")
        if index:
            if slot is None or keys is None:
                raise RuntimeError("K2 of an index source needs K1's slots and keys")
            table = (slot, *keys)
        else:  # unread
            table = (self.klen, self.klen, self.klen, self.no_topk, self.no_topk_lens)
        slot_ptr, *key_ptrs = (t.data_ptr() for t in table)
        if isel is None:
            ksel, kp8 = 0, False
            z = self.klen.data_ptr()
            iargs = (z, 0, z, z, 0, z, z, z, z, z, z, z, 0)
        else:
            ksel, kp8 = isel["ksel"], isel["page8"]
            iargs = tuple(
                v.data_ptr() if isinstance(v, torch.Tensor) else int(v)
                for v in (
                    isel["ilog"], isel["lstride"], isel["bounds"], isel["itab"],
                    isel["itab_stride"], isel["raw_out"], *isel["query"],
                    isel["payload"], isel["scale"], isel["ibatch"], isel["itab_len"],
                )
            )  # fmt: skip
        _run_compiled(
            self.k2_kernel(M, compressed, index, tok_par, defer_red, ksel, kp8),
            self.q.data_ptr(),
            swa.data_ptr(),
            swa.stride(0),
            swa_block,
            comp.data_ptr(),
            comp.stride(0),
            comp_block,
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            slot_ptr,
            slot_words(table[0]),
            *key_ptrs,
            pos.data_ptr(),
            aw.sink.data_ptr(),
            self.qk_scale,
            aw.cos_sin.data_ptr(),
            aw.woa.data_ptr(),
            aw.woa_s.data_ptr(),
            aw.wob.data_ptr(),
            aw.wob_s.data_ptr(),
            self.zero_rec.data_ptr(),
            residual.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            *iargs,
            torch.cuda.current_stream(),
        )
        if defer_red:
            self._red_deferred = (M, out.data_ptr())
        return outs

    def _take_deferred(self, x: torch.Tensor | None, rows: int) -> bool:
        """Whether K1's owed ``x`` is the deferred K2's ``out`` (``k2(defer_red=)``),
        clearing the deferral; a K1 with no post owed starts a new chain."""
        got, self._red_deferred = self._red_deferred, None
        if got is None or x is None:
            return False
        if got != (rows, x.data_ptr()):
            raise RuntimeError("DSv4.1 mono: K1 folds another x than the deferred K2's")
        return True

    def layer(
        self,
        k1w: K1Weights,
        aw: K2Weights,
        w: FFNWeights,
        x: torch.Tensor | None,
        residual: torch.Tensor,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        pre: torch.Tensor,
        pos: torch.Tensor,
        slot: torch.Tensor,
        swa: torch.Tensor,
        swa_block: int,
        keys: tuple,
        comp: torch.Tensor | None,
        comp_block: int,
        outs: tuple | None = None,
        defer_red: bool = False,
        aux: torch.Tensor | None = None,
        isel: dict | None = None,
        shard_f: bool = False,
        cfuse: tuple | None = None,
    ):
        """K1 and K2 of a layer without an indexer as one launch (``layer_ok``), on
        ``k1``'s inputs; returns ``k2``'s (x, residual, post, comb, pre). As ``k1``,
        it sums a deferred launch's MoE partials itself; ``defer_red``: as ``k2``'s;
        ``aux``: as ``k1``'s, a DSpark capture. ``isel`` (aklr, ``ilayer_ok``): an index
        source without a compressor, ``k2``'s ``isel`` of ``ksel`` 2: the launch scores
        and selects its top-k past its K1 part; ``cfuse`` (aklr, ``k1(comp=)``'s tuple): its
        compressor in its K1 part as well. ``shard_f`` (aklr, where ``shard_ok``): its
        FFN seam on this rank's columns, the next launch a fused layer without an indexer
        (``spec._shard_next``) whose attention seam takes the rest."""
        M = residual.shape[0]
        index = isel is not None
        owed, self._shard_pending = self._shard_pending, False
        shard_a, resg_in = owed and not self.shard_gather, owed and self.shard_gather
        if not (self.ilayer_ok(M, cfuse) and isel["ksel"] == 2 if index else self.layer_ok(M)):
            raise RuntimeError(f"DSv4.1 mono fused layer: {M} rows")
        if cfuse is not None and not index:
            raise RuntimeError("DSv4.1 mono fused layer: a compressor without an indexer")
        per_req, comp_k, comp_args, comp_r = (0, False, NO_COMP, 2) if cfuse is None else cfuse
        bf, f32 = torch.bfloat16, torch.float32
        fold = x is not None
        if not (fold or self.f0_on):
            raise RuntimeError("the fused layer folds the pending post")
        pend_peer = self._take_deferred(x, M)
        defer_red = defer_red and self.red_fold_ok(M)
        if owed and (
            (index and not self.shard_idx) or aux is not None or not pend_peer or not fold
        ):
            raise RuntimeError("DSv4.1 mono: a sharded FFN seam before an unsharded layer")
        shard_f = shard_f and defer_red and (not index or self.shard_idx) and self.shard_ok(M)
        shard_g = shard_f and self.shard_gather
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        want = {
            "residual": (residual, HC * HIDDEN, bf),
            "pre": (pre, HC, f32),
            "out": (out, HIDDEN, bf),
            "res_out": (res_out, HC * HIDDEN, bf),
            "post_out": (post_out, HC, f32),
            "comb_out": (comb_out, HC * HC, f32),
            "pre_out": (pre_out, HC, f32),
        }
        if fold:
            want |= {
                "x": (x, HIDDEN, bf),
                "post": (post, HC, f32),
                "comb": (comb, HC * HC, f32),
            }
        check_rows("fused layer", M, self.device, want)
        if not fold:  # unread: the seam takes the residual as it is
            x = post = comb = residual
        for name, t, dtypes in (
            ("positions", pos, (torch.int64,)),
            ("slots", slot, SLOT_DTYPES),
        ):
            if not (t.dtype in dtypes and t.numel() >= M and t.is_contiguous()):
                raise RuntimeError(f"fused layer {name}: {tuple(t.shape)} {t.dtype}")
        if aux is not None and not (
            aux.dtype == bf
            and aux.shape[0] >= M
            and aux.shape[-1] == HIDDEN
            and aux.stride(-1) == 1
            and aux.stride(0) % 8 == 0
            and aux.device == self.device
        ):
            raise RuntimeError(
                f"fused layer aux: {tuple(aux.shape)} {aux.stride()} {aux.dtype}"
            )
        check_cache("fused layer SWA cache", swa, swa_block)
        compressed = comp is not None
        if compressed:
            check_cache("fused layer compressed cache", comp, comp_block)
        else:  # unread: the window's keys only
            comp, comp_block = swa, swa_block
        for name, t, width in zip(
            ("window slots", "window lengths", "top-k slots", "top-k lengths"),
            keys,
            ((self.route["swa_width"],), None, (TOPK,), None),
        ):
            if not (
                t is not None
                and t.dtype == torch.int32
                and t.is_contiguous()
                and t.shape[0] >= M
                and (width is None or tuple(t.shape[1:]) == width)
            ):
                raise RuntimeError(
                    f"fused layer {name}: "
                    + ("None" if t is None else f"{tuple(t.shape)} {t.dtype}")
                )
        swa_idx, swa_lens, topk, topk_lens = (t.data_ptr() for t in keys)
        z = self.klen.data_ptr()
        if index:
            if k1w.iq_w is None:
                raise RuntimeError("the fused index layer needs the index query's weights")
            kp8 = isel["page8"]
            iargs = (
                self.normed.data_ptr(), k1w.iq_w.data_ptr(), k1w.iq_ws.data_ptr(),
                k1w.iw_w.data_ptr(), struct.unpack("<i", struct.pack("<f", k1w.iw_scale))[0],
                k1w.cos_sin.shape[0], self.iq.data_ptr(), self.iqs.data_ptr(),
                self.iw.data_ptr(),
            ) + tuple(
                v.data_ptr() if isinstance(v, torch.Tensor) else int(v)
                for v in (
                    isel["ilog"], isel["lstride"], isel["bounds"], isel["itab"],
                    isel["itab_stride"], isel["raw_out"], *isel["query"],
                    isel["payload"], isel["scale"], isel["ibatch"], isel["itab_len"],
                )
            )  # fmt: skip
        else:
            kp8 = False
            iargs = (z, z, z, z, 0, 0, z, z, z) + (z, 0, z, z, 0, z, z, z, z, z, z, z, 0)
        _run_compiled(
            self.layer_kernel(
                M, compressed, pend_peer, defer_red, index, kp8, shard_a, shard_f, shard_g,
                resg_in, fold, per_req, comp_k, comp_r,
            ),
            residual.data_ptr(),
            x.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            k1w.hc_fn.data_ptr(),
            k1w.hc_scale.data_ptr(),
            k1w.hc_base.data_ptr(),
            k1w.norm.data_ptr(),
            self.res_mid.data_ptr(),
            0 if aux is None else aux.data_ptr(),
            HIDDEN if aux is None else aux.stride(0),
            self.post_a.data_ptr(),
            self.comb_a.data_ptr(),
            self.pre_a.data_ptr(),
            k1w.wqkv.data_ptr(),
            k1w.wqkv_s.data_ptr(),
            k1w.q_norm.data_ptr(),
            k1w.kv_norm.data_ptr(),
            k1w.wqb.data_ptr(),
            k1w.wqb_s.data_ptr(),
            k1w.cos_sin.data_ptr(),
            pos.data_ptr(),
            slot.data_ptr(),
            slot_words(slot),
            swa.data_ptr(),
            swa.stride(0),
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            comp.data_ptr(),
            comp.stride(0),
            comp_block,
            aw.sink.data_ptr(),
            self.qk_scale,
            aw.woa.data_ptr(),
            aw.woa_s.data_ptr(),
            aw.wob.data_ptr(),
            aw.wob_s.data_ptr(),
            self.zero_rec.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            *iargs,
            *comp_args,
            torch.cuda.current_stream(),
        )
        if defer_red:
            self._red_deferred = (M, out.data_ptr())
        self._shard_pending = shard_f
        return outs
