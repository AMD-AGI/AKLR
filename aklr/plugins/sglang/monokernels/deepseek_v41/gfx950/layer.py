# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build K1 (attention seam and front), K2 (attention back, seam, MoE and TP
all-reduces) and the FFN launch (seam, MoE and TP all-reduce)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from aklr.plugins.sglang.monokernels.common import guard
from aklr.plugins.sglang.monokernels.common.epoch import (
    EPOCH_MARKS,
    epoch_begin,
    epoch_end,
    gstore,
    kernel_symbol,
)
from aklr.plugins.sglang.monokernels.common.mx import clamp_fp8
from aklr.plugins.sglang.monokernels.common.ops import (
    CM_DEV,
    KernArgs,
    ld_i32,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    peer_bases,
    rsrc,
    uniform,
    xshfl,
)
from aklr.plugins.sglang.monokernels.common.numa import local_copy, xcc_id
from aklr.plugins.sglang.monokernels.common.select import select_row, select_words, select_zero
from aklr.plugins.sglang.monokernels.common.plan import (
    BLOCKS,
    NUMA_PAGE,
    THREADS,
    WAVES,
    dual_fits,
    dual_layout,
    first_task,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from aklr.plugins.sglang.monokernels.common.stamps import TL_POINTS, stamp, timeline_row
from aklr.plugins.sglang.monokernels.common.sync import (
    Mailbox,
    dreg,
    preg,
    publish,
    put_sent,
    sent_word,
    sreg,
)

from .attention.device import Dual
from .indexer import index_plan as ip
from .indexer.score_fp4 import IQT_ROW as _IQT_ROW_S, ROWS_LDS_WORDS, one_piece_ctas, stage_iscore4

from .attention import back as mb_back
from .attention import compressor
from .attention import front as mb_front
from .attention import index_query
from .attention.plan import (
    WINDOW,
    WQKV_TASKS,
    Dims,
    back_scratch,
    front_scratch,
    token_tiles,
    wqkv_split,
)
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.gemv import plus
from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape
from .token_par import (
    chunk_pairs,
    half_pair,
    own_view,
    peer_layout,
    peer_offsets,
)

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
MAX_TOKENS = 48
LDS_BYTES = 160 * 1024  # a gfx950 CU's
HIDDEN = seam.HIDDEN
X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
SLICES = seam.SLICES
# K1 and the MoE share the MXFP8 x region (plain words in both); other names get one region each
SHARED_REGIONS = ("x8", "x8s")
COUNTER_WORDS = 2 * 256  # the MoE's ug queue and down counts, a word a slot
COUNTERS = ("ugq", "dq")
# the hand-offs a step's critical path polls, kept in two copies so that no CTA polls
# across the I/O dies (``common.plan.dual_layout``); each is only put and polled, never
# read or written as plain words, so both copies always hold the same value
DUAL_PAGES = 4  # pages of the dual area the copy word covers (8 bits a page)
DUAL_REGIONS = (
    "lin", "pmix", "qkvp", "qx8", "qx8s", "qrdy", "xrdy", "iqrdy", "srdy", "xo8",
    "xo8s", "x8b", "x8bs", "krdy", "logit", "route", "smid", "ugf", "x8rdy", "xrdy_moe",
    "cprdy", "iwr", "lssq", "x8p", "x8sp",
)  # fmt: skip
# epoch buffer words: the epoch, one mark per CTA, then the MoE counters on their own lines
EPOCH_COUNTERS = -(-(EPOCH_MARKS + BLOCKS) // 64) * 64
EPOCH_WORDS = EPOCH_COUNTERS + COUNTER_WORDS


class MonoBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    kt: bool = False  # K1 also writes K2's key table
    # K1 folds the owed post into the residual; off on the first layer and after an Engram write
    fold: bool = True
    # an index source: K1 hands normed and qr to SGLang's indexer, K2 builds the key table
    index: bool = False
    # K2's keys include top-k compressed rows (compress ratio 1 or 2), not only the window
    compressed: bool = True
    # SGLANG_AMD_MONO_FAULT_INJECT: the wait to stall at (0: none) after fault_after launches
    fault_site: int = 0
    fault_after: int = 0
    # the route and window: the target's, or the DSpark draft's (``DSV41MonoRunner``)
    experts: int = EXPERTS
    topk: int = TOPK
    ug_groups: int = 2
    swa_width: int = WINDOW
    # SGLANG_AMD_MONO_TIMELINE: each CTA marks its stages in a scratch timeline
    timeline: bool = False
    # token parallel (``token_par``): each rank's seam, norm and qkv on its own rows
    tok_par: bool = False
    # K1 also computes an index source's index query, where ``index_query.fused``
    iq: bool = False
    # wqkv, wq_b and wo_b in SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE's (16, 16) layout; wo_a row-major
    shuffled: bool = False
    # SGLANG_AMD_MONO_DSV41_K1_DELAY (timing only): K1's CTAs delay_base .. + delay_n busy
    # for delay_us at slot 1 (q's wait, past the gates) or 2 (past wq_b, before the index quant)
    delay_slot: int = 0
    delay_us: int = 0
    delay_base: int = 0
    delay_n: int = 0
    # SGLANG_AMD_MONO_DSV41_FUSED_COMPRESSOR: an index source's ratio-2 compressor in K1
    # (``attention.compressor``) on steps of ``comp`` rows a request (0: SGLang's, after K1)
    comp: int = 0
    comp_k: bool = False  # and its index keys, where the layer owns them
    comp_r: int = 2  # its compress ratio (1: ``wkv`` and flash_c1_decode_kernel's rows)
    # SGLANG_AMD_MONO_DSV41_IW_SPLIT: the index head weights a (tile, split) a CTA, summed
    # in the tail (``index_query.run_iw_split``), not a tile's every split on one CTA
    iw_split: bool = False
    # aklr: K1 and K2 of a layer without an indexer as one
    # launch (``build_mono_layer``)
    fused: bool = False
    # aklr: K2 leaves its MoE's TP partials in the peer FFN
    # region (no reduce into ``out``) and the next layer's K1 sums them in its slices
    defer_red: bool = False  # K2: no MoE reduce
    pend_peer: bool = False  # K1: the owed post's x from the previous K2's partials
    # aklr: the sublayers' TP partials (wo_b's, the MoE down's) as
    # sentinel words in the peer buffer's SATTN / SFFN (``sent_offsets``), not tagged
    # pairs: half the bytes over XGMI, each word re-armed by its reader
    sent: bool = False
    # aklr (ROCm/ATOM's slice_x8): K1's slices hand wqkv_a the
    # normed input's MXFP8 themselves, x w without the rstd (q_norm and kv_norm cancel
    # it), as tagged words: no norm stage, no XRDY flags (``sx8_fits``)
    sx8: bool = False
    # aklr: 2, an index source's K2 scores its top-k (``score_fp4``, on the index plane's
    # ``kp8`` layout) and selects it (``common.select``) itself on a one-piece FULL step,
    # so no K2i and no top-k launch runs
    ksel: int = 0
    kp8: bool = False
    # aklr (ROCm/ATOM's sharded seams): the fused layer's
    # attention seam (``shard_a``) / FFN seam (``shard_f``) computes this rank's SLICES / tp
    # slices only and puts their hand-offs to every rank (``shard_layout``); the sublayer
    # partials of a sharded seam's columns go to their owner alone, so ``shard_f`` holds
    # the next launch to ``shard_a`` (its residual columns are its owner's alone)
    shard_a: bool = False
    shard_f: bool = False


# K1's compressor arguments (``attention.compressor``), 0 where the launch has none
COMP_ARGS64 = (
    "comp_w", "comp_nw", "comp_freqs", "comp_req", "comp_loc", "comp_iloc", "comp_ring",
    "comp_pool", "comp_pool_stride", "comp_wk", "comp_kn", "comp_ipay", "comp_iscale",
)  # fmt: skip
COMP_ARGS32 = ("comp_loc_words", "comp_ring_size", "comp_block", "comp_eps", "comp_keps")
NO_COMP = (0,) * (len(COMP_ARGS64) + len(COMP_ARGS32))


def parse_delay(spec: str) -> dict:
    """``slot:us:base:n`` -> MonoBuild's delay fields ("" or "0": none)."""
    if spec in ("", "0"):
        return {}
    slot, us, base, n = (int(v) for v in spec.split(":"))
    if slot not in (1, 2) or us < 0 or not 0 <= base < BLOCKS or not 0 < n <= BLOCKS:
        raise ValueError(f"K1 delay is slot(1|2):us:base:n, got {spec!r}")
    return dict(delay_slot=slot, delay_us=us, delay_base=base, delay_n=n)


ROUTE = ("experts", "topk", "ug_groups", "swa_width")


def route_of(key: MonoBuild) -> dict:
    return {f: getattr(key, f) for f in ROUTE}


# the fused index layer's scoring CTAs from this one on (past K1's slice, gate, norm and
# key-table CTAs, whose front ends late)
SC0 = 144
IWD0_SX8 = 112
# the fused index layer's compressor (``ilayer_fits``): its GEMM tasks from CTA CG0 on, its
# rows' finish on the head weights' last CTAs, the GEMM's weights issued behind the wqkv's
CG0 = 176


def cfin0(s: int) -> int:
    """The fused index layer's first compressor finish CTA (a row each)."""
    return IWD0_SX8 + index_query.HEADS - s


# the fused index layer's compressor arguments (K2's ``comp`` names taken: prefixed)
CX_ARGS = {"cx_" + n[len("comp_") :]: n for n in COMP_ARGS64 + COMP_ARGS32}


def _fv2(key) -> bool:
    """aklr shard v2 (ROCm/ATOM's) FFN seam: (slice, destination rank) tasks, on a launch
    whose attention seam's are (the CTA's R_new slice in its LDS)."""
    return bool(key.shard_a and key.shard_f)


# the FFN's arguments: a launch re-reads them from its kernarg segment where the FFN starts
FFN_ARGS = (
    "res_in",
    "post_in",
    "comb_in",
    "pre_in",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "ffn_w",
    "res_out",
    "post_out",
    "comb_out",
    "pre_out",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


# K1: the gate's seam arguments, and the qkv and wq_b stages' front arguments, re-read where they start
K1_GATE = ("res_in", "post_in", "comb_in", "pre_in", "hc_fn", "hc_scale", "hc_base", "post_out", "comb_out", "pre_out")
K1_RELOAD = frozenset(
    (
        "qn_w",
        "kvn_w",
        "wqb",
        "wqb_s",
        "cos_sin",
        "pos",
        "slot",
        "slot_words",
        "swa",
        "swa_stride",
        "swa_block",
        "swa_idx",
        "swa_lens",
        "topk",
        "topk_lens",
        "kt",
        "klen",
        "q",
        "qr_out",
        "normed_out",
        "iq_w",
        "iq_ws",
        "iw_w",
        "num_pos",
        "iq_out",
        "iqs_out",
        "iw_out",
    )
)


# the fused layer's FFN arguments: K1's outputs are its seam's inputs
LAYER_FFN = {
    "res_in": "res_out",
    "post_in": "post_out",
    "comb_in": "comb_out",
    "pre_in": "pre_out",
    "hc_fn": "ffn_hc_fn",
    "hc_scale": "ffn_hc_scale",
    "hc_base": "ffn_hc_base",
    "res_out": "ffn_res_out",
    "post_out": "ffn_post_out",
    "comb_out": "ffn_comb_out",
    "pre_out": "ffn_pre_out",
}


def _early_args(ka, res_in, comb_in, post_in, hc_fn):
    return vars(ka("res_in", "comb_in", "post_in", "hc_fn"))


def _variant(key: MonoBuild) -> dict:
    """A kernel name's route parameters, where they are not the target's."""
    base = MonoBuild(key.tokens, key.tp)
    short = {"experts": "e", "topk": "k", "ug_groups": "u", "swa_width": "w"}
    out = {short[f]: v for f, v in route_of(key).items() if v != getattr(base, f)}
    return (
        out
        | ({"tl": 1} if key.timeline else {})
        | ({"p": 1} if key.tok_par else {})
        | ({"sh": 1} if key.shuffled else {})
        | ({"c": key.comp} if key.comp else {})
        | ({"ck": 1} if key.comp_k else {})
        | ({"cr": key.comp_r} if key.comp and key.comp_r != 2 else {})
        | ({"is": 1} if key.iw_split else {})
        | ({"fu": 1} if key.fused else {})
        | ({"dr": 1} if key.defer_red else {})
        | ({"pp": 1} if key.pend_peer else {})
        | ({"sn": 1} if key.sent else {})
        | ({"ks": key.ksel} if key.ksel else {})
        | ({"p8": 1} if key.kp8 else {})
        | ({"x8": 1} if key.sx8 else {})
        | (
            {"sd": int(key.shard_a) + 2 * int(key.shard_f)}
            if key.shard_a or key.shard_f
            else {}
        )
        | (
            {"dl": f"{key.delay_slot}x{key.delay_us}x{key.delay_base}x{key.delay_n}"}
            if key.delay_slot
            else {}
        )
    )


def _moe_key(key: MonoBuild) -> MoeBuild:
    # token parallel, a rank's seam holds its own rows only: the router waits for the norm
    return MoeBuild(
        key.tokens,
        key.tp,
        key.experts,
        key.topk,
        key.ug_groups,
        after_seam=not key.tok_par,
    )


def _front_key(key: MonoBuild):
    return mb_front.FrontBuild(
        key.tokens, key.tp, key.kt, key.swa_width, shuffled=key.shuffled
    )


def _back_key(key: MonoBuild):
    # 0: the window only (compress ratio 0); 1: also top-k compressed rows
    return mb_back.BackBuild(
        key.tokens, key.tp, 1 if key.compressed else 0, shuffled=key.shuffled
    )


def scratch_plan(s: int, tp: int, timeline: bool = False, **route) -> tuple[dict, dict]:
    """Each scratch region of width s -> (byte offset, bytes), without overlap, and the
    page of the dual area each dual region lies on (``DUAL_REGIONS``)."""
    d = Dims(tp)
    out: dict = {}
    off = 0

    def place(regions):
        nonlocal off
        base = off
        for name, (o, n) in regions.items():
            assert name not in out or name in SHARED_REGIONS, name
            out[name] = (base + o, n)
        off = max(off, base + max(o + n for o, n in regions.values()))
        off = -(-off // 256) * 256

    place(front_scratch(s, d))
    place(seam.scratch_layout(s))
    place(back_scratch(s, d, start=0))
    regions = moe.scratch_layout(_moe_key(MonoBuild(s, tp, **route))).items()
    mr = {n: v for n, v in regions if n not in COUNTERS}
    lo = min(o for o, _ in mr.values())
    place({n: (o - lo, n_) for n, (o, n_) in mr.items()})
    place({"normed": (0, s * HIDDEN * 2), "xrdy_moe": (s * HIDDEN * 2 + 256, s * 8)})
    place({"krdy": (0, s * 8)})  # an index source's key table, a flag a token
    # the fused index layer's top-k page indices as tagged pairs (``_select_topk``)
    place({"ktag": (0, s * ip.TOPK * 8)})
    place({"isf": (0, BLOCKS * 8)})  # ``MonoBuild.ksel`` 2: a scoring CTA's logits, a flag
    # the fused index layer's: its index query's tasks and head weight pairs done, a flag each
    place({"iqd": (0, index_query.iqd_flags(s) * 8)})
    place({"iqt": (0, s * index_query.IQT_ROW * 8)})  # tagged query rows
    place({"cdone": (0, s * 8)})  # the fused index layer's compressor rows, a flag a row
    place(compressor.comp_scratch(s))
    place(index_query.iw_scratch(s))
    # the fused layer's hand-offs from its K1 part to its K2 part (``build_mono_layer``)
    place({"qp": (0, s * d.q_rows * 4)})
    place({"kvrow": (0, s * mb_back.KV_ROW * 4)})
    place({"kvrdy": (0, s * 8), "gmix": (256, s * seam.GMIX * 8)})
    if timeline:
        place({"timeline": (0, BLOCKS * TL_POINTS * 8)})
    place({"numaw": (0, 4)})  # the dual area's copy word, measured once (``common.numa``)
    items = [(n, out[n][1]) for n in DUAL_REGIONS if n in out and dual_fits(out[n][1])]
    start = -(-off // NUMA_PAGE) * NUMA_PAGE
    table, area = dual_layout(items, start)
    # the copy word holds 8 bits a page: a region past the fourth stays single
    table = tuple(item for item in table if item[2] < DUAL_PAGES)
    area = min(area, DUAL_PAGES * NUMA_PAGE)
    pages = {}
    for name, at, page in table:
        out[name] = (at, out[name][1])
        pages[name] = page
    if table:
        out["dual"] = (start, area)
    return out, pages


def scratch_layout(s: int, tp: int, timeline: bool = False, **route) -> dict:
    """Return each scratch region of width s -> (byte offset, bytes), without overlap."""
    return scratch_plan(s, tp, timeline, **route)[0]


def scratch_bytes(
    s: int = MAX_TOKENS, tp: int = 2, timeline: bool = False, **route
) -> int:
    return max(o + n for o, n in scratch_layout(s, tp, timeline, **route).values())


def dual_copies(scratch, layout: dict, pages: dict) -> dict:
    """This CTA's copy word offset of each dual region: the area's copy word, measured
    at startup, says which copy of each of its pages lies on this CTA's I/O die."""
    if not pages:
        return {}
    word = uniform(
        fx.Int32(
            bo.buffer_load(
                rsrc(scratch), layout["numaw"][0] // 4, vec_width=1, dtype=T.i32
            )
        )
    )
    xcc = xcc_id()
    per_page = {p: local_copy(word, p, xcc) for p in sorted(set(pages.values()))}
    return {region: per_page[p] for region, p in pages.items()}


def bind_regions(ctx, scratch, layout, copies, regions, addr=False):
    """Bind ``regions`` of ``layout`` into ``ctx``: a dual one wrapped so that a put
    writes both copies and a poll reads this CTA's (``addr``: as a ``sync.Addr``, for
    the regions the shared mailbox handles; else as a raw address or ``Dual``)."""
    for region in regions:
        off = layout[region][0]
        if region in copies:
            ctx[region] = (
                dreg(scratch, off, region, copies[region])
                if addr
                else Dual(scratch + fx.Int64(off), copies[region])
            )
        else:
            ctx[region] = sreg(scratch, off, region) if addr else scratch + fx.Int64(off)


def shard_layout(s: int, tp: int) -> dict[str, tuple[int, int]]:
    """aklr (``MonoBuild.shard_a`` / ``shard_f``): the column-sharded seams' peer regions,
    past ``peer_layout``'s, 8 B a (word, tag) pair. A rank computes its own slices only
    and puts each hand-off to every rank: SX8P / SX8SP wqkv_a's MXFP8 input, APMIX the
    attention seam's mix partials, FLIN / FPMIX / FLSSQ the FFN seam's, RESG the attention
    seam's R_new slices for an unsharded FFN seam after it, ALIN / ALSSQ an index
    source's attention seam's LIN / LSSQ (its head weights' norm)."""
    base = -(-max(o + n for o, n in peer_layout(s, tp).values()) // 128) * 128
    regs = pair_layout(
        [
            ("sx8p", s * X_WORDS),
            ("sx8sp", s * X_GROUPS),
            ("apmix", SLICES * s * seam.PART),
            ("flin", s * HIDDEN // 2),
            ("fpmix", SLICES * s * seam.PART),
            ("flssq", s * SLICES),
            ("resg", SLICES * s * seam.HC * seam.COLS // 2),
            ("alin", s * HIDDEN // 2),
            ("alssq", s * SLICES),
        ],
        align=128,
    )
    return {k: (base + o, n) for k, (o, n) in regs.items()}


class Fan:
    """aklr shard: a peer region put to every rank's copy (``dsts``) and polled in this
    rank's own (``own``)."""

    __slots__ = ("own", "dsts")

    def __init__(self, own, dsts):
        self.own, self.dsts = own, dsts


class FanBox:
    """A ``sync.Mailbox`` whose puts to a ``Fan`` go to each of its ranks, and whose polls
    of a ``Fan`` read this rank's copy."""

    def __init__(self, mb):
        self.mb, self.tag = mb, mb.tag

    @staticmethod
    def _each(a):
        return a.dsts if isinstance(a, Fan) else [a]

    def put(self, a, i, v):
        for d in self._each(a):
            self.mb.put(d, i, v)

    def put_bf(self, a, i, vs):
        for d in self._each(a):
            self.mb.put_bf(d, i, vs)

    def put_words(self, a, i, words):
        for d in self._each(a):
            self.mb.put_words(d, i, words)

    def poll(self, specs, *args, **kw):
        own = [((a.own if isinstance(a, Fan) else a), i, n) for a, i, n in specs]
        return self.mb.poll(own, *args, **kw)


def fan(own, bases, off, region):
    return Fan(preg(own, off, region), [preg(b, off, region) for b in bases])


def fan1(own, base, off, region):
    """aklr shard v2: a ``Fan`` put to one rank's copy (``base``, a traced choice)."""
    return Fan(preg(own, off, region), [preg(base, off, region)])


def fan_ctx(ca, mb):
    """Route ``ca``'s puts and polls through a ``FanBox`` of ``mb``."""
    fb = FanBox(mb)
    ca["put"], ca["put_bf"], ca["put_words"], ca["poll"] = (
        fb.put, fb.put_bf, fb.put_words, fb.poll,
    )  # fmt: skip
    return fb


def _tagged_half_bytes(tp: int) -> int:
    return max(o + n for o, n in shard_layout(MAX_TOKENS, tp).values())


def sent_region_bytes(tp: int) -> int:
    """A sentinel partials region's bytes: ``[source rank][row][hidden / 2]`` words."""
    return -(-tp * MAX_TOKENS * HIDDEN // 2 * 4 // 128) * 128


def sent_offsets(tp: int) -> dict[str, int]:
    """SATTN and SFFN (``MonoBuild.sent``): past every width's tagged regions, at the
    same offsets at every width, so that only sentinel words ever land there."""
    base = -(-_tagged_half_bytes(tp) // 128) * 128
    return {"sattn": base, "sffn": base + sent_region_bytes(tp)}


def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions (``token_par.peer_layout``, then ``sent_offsets``)."""
    return sent_offsets(tp)["sffn"] + sent_region_bytes(tp)


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


# ---------------------------------------------------------------- K1


@flyc.jit
def store_x8(c, t, col, ys, live):
    """Store the seam's norm output at ``col`` as MXFP8 X8 / X8S for the front."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = moe.vllm_mx_code(butterfly(amax, (1, 2), fx.max))
    mul = ((254 - code) << 23).bitcast(fx.Float32)
    w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
    w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
    if live:
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["x8"]),
            t * X_WORDS + col // 4,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % 4 == 0:
            bo.buffer_store(
                code, rsrc(c["x8s"]), t * X_GROUPS + col // 32, cache_modifier=CM_DEV
            )


@flyc.jit
def publish_x8(c, t):
    """Token t's two XRDY flags (one a wqkv K half) once its X8 / X8S landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] < 2:
        c["mb"].put(c["xrdy"], 2 * t + c["tid"], fx.Int32(1))
    gpu.barrier()


@flyc.jit
def spin_ctas(bid, base, n, us):
    """Timing only: CTAs base .. base + n stay busy for ``us`` microseconds."""
    if first_task(bid, base) < n:
        t0 = guard.clock()
        while (guard.clock() - t0) < fx.Int64(us * (guard.CLOCK_HZ // 1_000_000)):
            rocdl.s_sleep(1)
    gpu.barrier()


def k1_ctas(s: int, tp: int, tok_par: bool, iq: bool) -> dict:
    """K1's first CTAs of the norms, gates, head weights, qkv and the compressor's rows."""
    # token parallel: the seam, wqkv and qkv on this rank's rows
    own_n = s // tp if tok_par else s
    # the norms past the slices' CTAs (the wqkv waits on them), and past a split wqkv's
    NORM0 = 2 * WQKV_TASKS if wqkv_split(s, own_n) else SLICES
    GATE0 = NORM0 + own_n
    IW0 = (GATE0 + own_n) % BLOCKS  # the head weights' CTAs, past the gates'
    iw = 2 * -(-own_n // 16) if iq else 0
    QKV0 = IW0 + iw if GATE0 + 2 * own_n + iw <= BLOCKS else 0
    # ``iw_split``: the split head weights just below the norms' CTAs, summed past the
    # compressor's rows
    iws = 2 * -(-own_n // 16) * index_query.IW_SPLITS
    return dict(
        own_n=own_n, NORM0=NORM0, GATE0=GATE0, IW0=IW0, iw=iw, QKV0=QKV0,
        FIN0=QKV0 + own_n, IWS0=NORM0 - iws, RED0=QKV0 + 2 * own_n,
    )  # fmt: skip


# ``MonoBuild.sx8``'s K1 CTAs (ROCm/ATOM's slice_x8 layout): the wqkv units from CTA
# W0 on (its q tasks past the slices', its kv tasks wrapping onto the first slices'),
# the gates, q_norms, kv_norms and key table on slice CTAs, one a token
SX8 = dict(W0=SLICES, GATE0=16, Q0=32, K0=64, KT0=96, H0=112)


def sx8_fits(s: int) -> bool:
    """Whether an s-row K1 has ``MonoBuild.sx8``'s layout: one token tile, the gates'
    and norms' CTAs a token each."""
    return len(token_tiles(s)) == 1 and s <= SX8["Q0"] - SX8["GATE0"]


@flyc.jit
def sx8_put(c, t, task, l, ys):
    """``MonoBuild.sx8``: a slice lane's pair (lane l of token t's 16 over task's 32
    columns) as vLLM's MXFP8 to X8P / X8SP (``store_x8``'s layout), tagged words."""
    amax = butterfly(fx.max(abs(ys[0]), abs(ys[1])), (1, 2, 4, 8), fx.max)
    code = moe.vllm_mx_code(amax)
    mul = ((254 - code) << 23).bitcast(fx.Float32)
    q0 = clamp_fp8(ys[0] * mul)
    q1 = clamp_fp8(ys[1] * mul)
    word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
    nxt = xshfl(word, 2)
    if l % 4 == 0:
        c["mb"].put_words(c["x8p"], t * X_WORDS + task * 8 + l // 2, [word, nxt])
    if l == 0:
        c["mb"].put(c["x8sp"], t * X_GROUPS + task, code)


def iw_split_fits(s: int, tp: int, tok_par: bool) -> bool:
    """Whether an s-row index source's K1 has the split head weights' CTAs."""
    if not index_query.fused(s, tok_par):
        return False
    k = k1_ctas(s, tp, tok_par, True)
    return k["QKV0"] > 0 and k["RED0"] < BLOCKS and k["IWS0"] >= compressor.GEMM_TASKS


def comp_fits(s: int, tp: int, tok_par: bool, iq: bool | None = None) -> bool:
    """Whether an s-row index source's K1 (``iq``: with its index query; None: where
    fused) has the compressor's CTAs: its GEMM's on CTAs 0 .., its rows' past the qkv
    CTAs."""
    k = k1_ctas(s, tp, tok_par, index_query.fused(s, tok_par) if iq is None else iq)
    return (
        k["GATE0"] + k["own_n"] <= BLOCKS
        and k["QKV0"] > 0
        and compressor.GEMM_TASKS <= k["FIN0"] < BLOCKS
    )


def build_mono_k1(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout, pages = scratch_plan(s, tp, key.timeline, **route_of(key))
    fkey = _front_key(key)
    FrontLds = mb_front.front_lds(s, Dims(tp))
    ctas = k1_ctas(s, tp, key.tok_par, key.iq)
    own_n, NORM0, GATE0 = ctas["own_n"], ctas["NORM0"], ctas["GATE0"]
    assert GATE0 + own_n <= BLOCKS
    sx8 = key.sx8
    if sx8:
        assert not (key.index or key.tok_par or key.iq or key.comp or key.iw_split), key
        assert sx8_fits(s), key
        GATE0 = SX8["GATE0"]

    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, s * seam.KT, 16]
        fl: fx.Array[fx.Float32, seam.MIX * seam.KT, 16]
        # ``pend_peer``: the summed MoE partials of the slice's columns
        pl: fx.Array[fx.Float32, (s if key.pend_peer else 1) * seam.COLS, 16]

    @fx.union
    class K1Lds:
        seam: SeamLds
        front: FrontLds  # type: ignore[valid-type]

    # the index query here (``index_query``) only where it is reproduced
    assert not key.iq or (key.index and index_query.fused(s, key.tok_par)), key
    IW0, QKV0 = ctas["IW0"], ctas["QKV0"]
    # the compressor's GEMM on CTAs 0 .., its rows' finish on the CTAs past the qkv's
    FIN0 = ctas["FIN0"]
    NFIN = BLOCKS - FIN0
    # token parallel: the other ranks' compressor rows past the window copies' CTAs
    COMP_FROM0 = 2 * MAX_TOKENS
    assert not key.comp or (key.index and comp_fits(s, tp, key.tok_par, key.iq)), key
    assert not key.comp or not key.tok_par or own_n % key.comp == 0, key
    assert key.comp_r in (1, 2) and not (key.comp_r == 1 and (key.tok_par or key.comp != 1)), key
    assert not key.iw_split or (key.iq and iw_split_fits(s, tp, key.tok_par)), key
    IWS0, RED0 = ctas["IWS0"], ctas["RED0"]
    name = kernel_symbol(
        "dsv41_mono_k1",
        s=s,
        tp=tp,
        kt=key.kt,
        f=key.fold,
        i=key.index,
        **({"q": 1} if key.iq else {}),
        **_variant(key),
    )
    keyed = key_tuple(key, SOURCES)
    half = peer_half_bytes(tp)
    ka = KernArgs()  # bound to k1 below

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        comp_w: Int64,
        comp_nw: Int64,
        comp_freqs: Int64,
        comp_req: Int64,
        comp_loc: Int64,
        comp_iloc: Int64,
        comp_ring: Int64,
        comp_pool: Int64,
        comp_pool_stride: Int64,
        comp_wk: Int64,
        comp_kn: Int64,
        comp_ipay: Int64,
        comp_iscale: Int64,
        comp_loc_words: Int32,
        comp_ring_size: Int32,
        comp_block: Int32,
        comp_eps: Int32,
        comp_keps: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            lds = fx.SharedAllocator().allocate(K1Lds)
            sl = lds.seam.peek()
            ep = _epoch(epoch)
            tag = (ep << 1) + 1
            fargs = {
                "x": 0,
                "x_stride": 0,
                "wqkv": wqkv,
                "wqkv_s": wqkv_s,
                "qn_w": qn_w,
                "kvn_w": kvn_w,
                "wqb": wqb,
                "wqb_s": wqb_s,
                "cos_sin": cos_sin,
                "pos": pos,
                "slot": slot,
                "slot_words": slot_words,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
                "kt": kt,
                "klen": klen,
                "q": q,
                "qr_out": qr_out,
                "normed_out": normed_out,
                "iq_w": iq_w,
                "iq_ws": iq_ws,
                "iw_w": iw_w,
                "iw_scale": iw_scale.bitcast(fx.Float32),
                "num_pos": num_pos,
                "iq_out": iq_out,
                "iqs_out": iqs_out,
                "iw_out": iw_out,
            }
            if const_expr(key.comp):
                fargs |= {
                    "comp_w": comp_w,
                    "comp_nw": comp_nw,
                    "comp_freqs": comp_freqs,
                    "comp_req": comp_req,
                    "comp_loc": comp_loc,
                    "comp_iloc": comp_iloc,
                    "comp_ring": comp_ring,
                    "comp_pool": comp_pool,
                    "comp_pool_stride": comp_pool_stride,
                    "comp_wk": comp_wk,
                    "comp_kn": comp_kn,
                    "comp_ipay": comp_ipay,
                    "comp_iscale": comp_iscale,
                    "comp_loc_words": comp_loc_words,
                    "comp_ring_size": comp_ring_size,
                    "comp_block": comp_block,
                    "comp_eps": comp_eps.bitcast(fx.Float32),
                    "comp_keps": comp_keps.bitcast(fx.Float32),
                }
            flayout = {n: layout[n] for n in front_scratch(s, Dims(tp))}
            copies = dual_copies(scratch, layout, pages)
            c = mb_front.front_context(
                fkey, lds.front.peek(), fargs, scratch, tag, flayout, copies
            )
            if const_expr(key.comp):
                bind_regions(c, scratch, layout, copies, ("cpart", "cprdy"))
                c["comp_r"] = key.comp_r
            if const_expr(key.iw_split):
                bind_regions(c, scratch, layout, copies, ("iwp", "iwr"))
            c["index"] = key.index
            if const_expr(key.iq):
                c["iq_chains"] = index_query.iq_chains(s)
            if const_expr(not key.tok_par):
                c["ka"] = ka
                c["ka_names"] = [n for n in fargs if n in K1_RELOAD]
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
            amb = Mailbox(tag)
            tid = fx.thread_idx.x
            ca = {
                "S": s,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rl": sl.rl.ptr,
                "fl": sl.fl.ptr,
                "red": sl.red.ptr,
                "put": amb.put,
                "put_bf": amb.put_bf,
                "put_words": amb.put_words,
                "poll": amb.poll,
                "args": {
                    "res_in": res_in,
                    "pend": pend,
                    "post_in": post_in,
                    "comb_in": comb_in,
                    "pre_in": pre_in,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "norm_w": attn_w,
                    "res_out": res_out,
                    "post_out": post_out,
                    "comb_out": comb_out,
                    "pre_out": pre_out,
                    # DSpark's capture of this layer: its streams' mean (0: none), rows
                    # ``aux_stride`` elements apart (a column block of the packed captures)
                    "aux_out": aux_out,
                    "aux_stride": aux_stride,
                },
                "d": StageDims(tp),
                # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
                "sgl": True,
                "fold": key.fold,
                # before own_view moves the row arguments
                "aux_on": aux_out != 0,
            }
            bind_regions(ca, scratch, layout, copies, ("lin", "pmix", "lssq"), addr=True)
            if const_expr(sx8):
                ca["sx8_put"] = lambda t, task, l, ys: sx8_put(c, t, task, l, ys)
            if const_expr(key.pend_peer):
                assert key.fold and not key.tok_par, key
                # the previous launch pair's K2 (epoch ep - 1): its half of the peer
                # buffer, its tag, and its MoE's partials left in the FFN region
                ppar = fx.Int64((ep + 1) & 1) * fx.Int64(half)
                ca["pend_lds"] = sl.pl.ptr
                ca["pend_src"] = preg(sym + ppar, peer_offsets(s, tp)["ffn"], "ffn")
                ca["pend_poll"] = Mailbox(ep << 1).poll
                if const_expr(key.sent):
                    ca["pend_src"] = preg(sym + ppar, sent_offsets(tp)["sffn"], "sffn")
                    ca["pend_sent"] = True
            t0 = 0
            if const_expr(key.tok_par):
                t0 = rank * own_n
                ca = own_view(ca, t0, own_n)
                ca["rank"] = rank
                par = fx.Int64(ep & 1) * fx.Int64(half)
                bases = [b + par for b in peer_bases(peers, tp)]
                pl = peer_offsets(s, tp)
                mb_front.token_par_context(c, own_n, t0, rank, bases, sym + par, pl)
                if const_expr(key.comp):
                    regions = ("crg", "cpg", "cig")
                    c["comp_dsts"] = {r: [preg(b, pl[r], r) for b in bases] for r in regions}
                    c["comp_srcs"] = {r: preg(sym + par, pl[r], r) for r in regions}

            def seam_slice():
                stamp(c, 32)
                for task in range(first_task(bid, 0), SLICES, BLOCKS):
                    if const_expr(key.pend_peer):
                        # the slice's own loads go out ahead of the wait on the partials
                        pre = seam.slice_prefetch(ca, task)
                        seam.stage_reduce_pend(ca, task)
                        seam.stage_slice(ca, task, pre)
                    else:
                        seam.stage_slice(ca, task)
                gpu.barrier()
                stamp(c, 33)

            def store(t, col, ys, live):
                store_x8(c, t, col, ys, live)
                if const_expr(key.index):
                    # the normed input, SGLang's compressor and indexer's input
                    store_normed(normed_out, plus(t0, t), col, ys, live)
                    if const_expr(key.tok_par):
                        push_bf_row(ca, bases, pl["nbg"], plus(t0, t), col, ys, live)

            def seam_norm():
                for t in range(first_task(bid, NORM0), own_n, BLOCKS):
                    seam.stage_norm(ca, t, store)
                    publish_x8(c, t)
                gpu.barrier()
                stamp(c, 34)

            def seam_gate():
                # only K2 reads the mixes, so they fill q's wait; the gate's LDS aliases the front's
                gpu.barrier()
                if const_expr(not key.tok_par):
                    _kg = vars(ka(*K1_GATE))
                    ca["args"] = ca["args"] | _kg
                for t in range(first_task(bid, GATE0), own_n, BLOCKS):
                    seam.stage_gate(ca, t)
                if const_expr(key.iq):
                    # the head weights fill the same wait: the wqkv's LDS is free by now
                    if const_expr(key.iw_split):
                        index_query.run_iw_split(c, c["args"], own_n, IWS0, t0)
                    else:
                        index_query.run_iw(
                            c, c["args"], own_n, IW0, c["xl"], t0, iw_push()
                        )
                if const_expr(key.comp):
                    # read past this launch only: the GEMM fills q's wait too
                    compressor.run_gemm(c, c["args"], own_n, t0, 0, early["comp_w"])
                    # the rows' wk operands in flight through wq_b
                    early["wk"] = (
                        compressor.wk_weights(c, c["args"], FIN0, NFIN)
                        if key.comp_k
                        else None
                    )
                    if const_expr(key.tok_par):
                        # the tail waits on the gathers: the rows (and their pushes)
                        # here, where the CTAs past the qkv's wait on q longest
                        finish()
                if const_expr(key.delay_slot == 1):
                    spin_ctas(bid, key.delay_base, key.delay_n, key.delay_us)

            def iw_push():
                """Token parallel: a head pair on to the other ranks' IWG."""
                cp = {"put_bf": amb.put_bf, "rank": rank, "d": ca["d"]}
                return (
                    (
                        lambda row, h, w0, w1: push_head_pair(
                            cp, bases, pl["iwg"], row, h, [w0, w1]
                        )
                    )
                    if key.tok_par
                    else None
                )

            def finish():
                compressor.run_finish(
                    c, c["args"], own_n, t0, FIN0, NFIN, key.comp, early["wk"]
                )

            def tail():
                if const_expr(key.iw_split):
                    index_query.run_iw_reduce(
                        c, c["args"], own_n, RED0, BLOCKS - RED0, t0, iw_push()
                    )
                if const_expr(key.comp and not key.tok_par):
                    # past their wq_b, which every CTA runs: the rows wait on the GEMM
                    finish()
                if const_expr(key.delay_slot == 2):
                    spin_ctas(bid, key.delay_base, key.delay_n, key.delay_us)

            early = {}

            def prefetch(seen):
                if const_expr(seen is None):
                    early["w"] = compressor.gemm_weights(c, c["args"], 0)
                else:
                    rows = None
                    if const_expr(seen):
                        rows = compressor.gemm_rows(c, c["args"], 0, own_n, t0)
                    early["comp_w"] = (early["w"], rows)

            mb_front.run_front(
                c,
                fkey,
                bid,
                x8_given=True,
                before_wqkv=seam_slice,
                after_wqkv=None if sx8 else seam_norm,
                before_wqb=seam_gate,
                after_wqb=tail
                if key.comp or key.iw_split or key.delay_slot == 2
                else None,
                sx8=SX8 if sx8 else None,
                prefetch=prefetch if key.comp else None,
                # past the slices, norms and gates where the grid has room: a slice CTA
                # issues its weights after its slice, and the norms' publish (vmcnt(0))
                # waited for them to land
                qkv_first=QKV0,
            )
            if const_expr(key.tok_par):
                # K1's outputs hold every row: copy in the rows the other ranks computed
                own = sym + par
                for t in range(first_task(bid, 0), s, BLOCKS):
                    if t // own_n != rank:
                        mb_front.record_from(c, preg(own, pl["kg"], "kg"), t)
                        if const_expr(key.index):
                            gather_row(ca, preg(own, pl["nbg"], "nbg"), t, normed_out)
                            mb_front.qr_from(c, preg(own, pl["qrg"], "qrg"), t)
                        if const_expr(key.iq):
                            index_query.iw_from(c, preg(own, pl["iwg"], "iwg"), t)
                if const_expr(key.comp):
                    # the other ranks' compressor rows, on CTAs past the copies above
                    for t in range(first_task(bid, COMP_FROM0), s, BLOCKS):
                        if t // own_n != rank:
                            compressor.comp_from(c, c["args"], t, key.comp_k)
            stamp(c, 40)

    @flyc.jit
    def launch(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        comp_w: Int64,
        comp_nw: Int64,
        comp_freqs: Int64,
        comp_req: Int64,
        comp_loc: Int64,
        comp_iloc: Int64,
        comp_ring: Int64,
        comp_pool: Int64,
        comp_pool_stride: Int64,
        comp_wk: Int64,
        comp_kn: Int64,
        comp_ipay: Int64,
        comp_iscale: Int64,
        comp_loc_words: Int32,
        comp_ring_size: Int32,
        comp_block: Int32,
        comp_eps: Int32,
        comp_keps: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            res_in,
            pend,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            attn_w,
            res_out,
            aux_out,
            aux_stride,
            post_out,
            comb_out,
            pre_out,
            wqkv,
            wqkv_s,
            qn_w,
            kvn_w,
            wqb,
            wqb_s,
            cos_sin,
            pos,
            slot,
            slot_words,
            swa,
            swa_stride,
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            kt,
            klen,
            q,
            normed_out,
            qr_out,
            iq_w,
            iq_ws,
            iw_w,
            iw_scale,
            num_pos,
            iq_out,
            iqs_out,
            iw_out,
            comp_w,
            comp_nw,
            comp_freqs,
            comp_req,
            comp_loc,
            comp_iloc,
            comp_ring,
            comp_pool,
            comp_pool_stride,
            comp_wk,
            comp_kn,
            comp_ipay,
            comp_iscale,
            comp_loc_words,
            comp_ring_size,
            comp_block,
            comp_eps,
            comp_keps,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ka.bind(k1)
    return launch


# ---------------------------------------------------------------- the FFN launch


@flyc.jit
def store_normed(normed, t, col, ys, live):
    """Store the FFN seam's norm output as the MoE input row (bf16, device scope), the 8
    values in one 16 B store: as 8 stores of 2 B they held the norm's publish back."""
    words = [
        fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for i in range(4)
    ]
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(normed),
            (t * HIDDEN + col) // 2,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def push_attn_pair(c, bases, own, s, t, col, vs, sent=None, span=None):
    """Push this rank's wo_b partial pair of row t at ``col`` to every rank's ATTN region.

    The pairs are ``seam.stage_push``'s; token parallel (``own`` rows a rank), only the
    row's owner gets it, at its row there. ``sent``: SATTN's offset (``MonoBuild.sent``),
    the pair as one sentinel word there; ``span`` (``MonoBuild.shard_f``): the columns a
    rank's seam owns, the pair to its column's owner alone."""
    if const_expr(sent is not None):
        w = sent_word(bf16_pair(vs[0], vs[1]).bitcast(fx.Int32))
        at = seam.attn_region_pair(c["rank"], t, s, col)
        for p in range_constexpr(len(bases)):
            if const_expr(span is None):
                put_sent(preg(bases[p], sent, "sattn"), at, w)
            else:
                if col // span == p:
                    put_sent(preg(bases[p], sent, "sattn"), at, w)
    else:
        for p in range_constexpr(len(bases)):
            dst = preg(bases[p], 0, "attn")
            if const_expr(own is None):
                c["put_bf"](dst, 2 * seam.attn_region_pair(c["rank"], t, s, col), vs)
            else:
                if t // own == p:
                    pair = seam.attn_region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, vs)


@flyc.jit
def push_head_pair(c, bases, off, t, h, vs):
    """Row t's index head weights h, h + 1 to every other rank's IWG."""
    for p in range_constexpr(c["d"].tp):
        if c["rank"] != p:
            c["put_bf"](preg(bases[p], off, "iwg"), t * index_query.HEADS + h, vs)


@flyc.jit
def push_bf_row(c, bases, off, t, col, ys, live):
    """Row t's 8 bf16 values at ``col`` to every other rank's peer region ``off``."""
    if live:
        for p in range_constexpr(c["d"].tp):
            if c["rank"] != p:
                dst = preg(bases[p], off, "gather")
                for h in range_constexpr(2):
                    at = t * HIDDEN + 2 * half_pair(HIDDEN // 2, col // 8, h)
                    c["put_bf"](dst, at, ys[4 * h : 4 * h + 4])


@flyc.jit
def gather_row(c, src, t, dst):
    """Row t of a bf16 [row][HIDDEN] peer region ``src`` -> ``dst`` (device scope)."""
    tid = c["tid"]
    for k in range_constexpr(-(-(HIDDEN // 4) // THREADS)):
        q = tid + THREADS * k
        if q < HIDDEN // 4:
            (w,) = c["poll"]([(src, t * (HIDDEN // 2) + 2 * q, 2)])
            bo.buffer_store(
                fx.Vector.from_elements([w[0], w[1]], fx.Int32),
                rsrc(dst),
                t * (HIDDEN // 2) + chunk_pairs(HIDDEN // 2, q),
                cache_modifier=CM_DEV,
            )


def _seam_lds(s):
    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, s * seam.KT, 16]
        fl: fx.Array[fx.Float32, seam.MIX * seam.KT, 16]
        pl: fx.Array[fx.Float32, s * seam.COLS, 16]

    return SeamLds


def _spre_lds(s, gmix=False):
    @fx.struct
    class SlicePre:
        res: fx.Array[fx.Float32, s * seam.HC * seam.COLS, 16]
        comb: fx.Array[fx.Float32, s * seam.HC * seam.HC, 16]
        post: fx.Array[fx.Float32, s * seam.HC, 16]
        if gmix:
            pre: fx.Array[fx.Float32, s * seam.HC, 16]

    @fx.struct
    class SlicePreLds:
        pre: SlicePre

    return SlicePreLds


def _spre_view(alloc, s, pre=False):
    """LDS (apart from the stages' union) for ``seam.slice_early``'s rows, comb, post
    (``pre``: and the pre mix, the fused layer's ``seam.slice_gmix``)."""
    v = alloc.allocate(_spre_lds(s, pre)).pre.peek()
    out = {"res": v.res.ptr, "comb": v.comb.ptr, "post": v.post.ptr}
    return out | ({"pre": v.pre.ptr} if pre else {})


def _spre_fits(union, s, pre=False) -> bool:
    """Whether a launch's stage union and ``_spre_view``'s LDS fit a CU's (TP2's wider
    per-rank stages leave no room for both at the larger widths)."""
    return union.__dsl_size_of__() + _spre_lds(s, pre).__dsl_size_of__() <= LDS_BYTES


@flyc.jit
def run_ffn(
    key: MonoBuild,
    lds,
    a: dict,
    amb,
    bases,
    own,
    rank,
    ep,
    part=None,
    early=None,
    copies=None,
    pend_rearm=None,
):
    """Run the FFN seam, the MoE, its all-reduce into ``a["out"]``, and the epoch update.
    ``early``: the slice inputs ``seam.slice_early`` loaded (LDS pointers, mix weights);
    ``copies``: the launch's ``dual_copies``, read at its start (a read here waits on
    every store still in flight, the attention's pushes to the peers among them)."""
    s, tp = key.tokens, key.tp
    layout, pages = scratch_plan(s, tp, key.timeline, **route_of(key))
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    # token parallel: the seam, norm and gates on this rank's rows
    own_n = s // tp if const_expr(key.tok_par) else s
    GATE0 = SLICES
    NORM0 = SLICES + own_n
    GATHER0 = NORM0 + own_n  # the other ranks' MoE input rows (token parallel)
    assert not key.tok_par or GATHER0 + s <= BLOCKS
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    rpre = None
    # the router's gate rows in flight through the seam
    rpre = moe.router_prefetch(a["gate_w"], rs, bid, tid % 64, tid // 64)
    sl = lds.seam.peek()
    scratch = a["scratch"]
    seam_args = (
        "res_in",
        "post_in",
        "comb_in",
        "pre_in",
        "hc_fn",
        "hc_scale",
        "hc_base",
        "res_out",
        "post_out",
        "comb_out",
        "pre_out",
    )
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "red": sl.red.ptr,
        "pend_lds": sl.pl.ptr,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": own,
        "args": {n: a[n] for n in seam_args} | {"norm_w": a["ffn_w"]},
        "d": StageDims(tp),
        # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
        "sgl": True,
    }
    if const_expr(key.sent):
        assert not key.tok_par, key
        ca["sattn"] = sent_offsets(tp)["sattn"]
    if const_expr(early is not None):
        assert not key.tok_par and BLOCKS >= SLICES
        ca["spre"] = early[0]
    if const_expr(key.timeline):
        ca["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
    stamp(ca, 16)
    t0 = 0
    if const_expr(key.tok_par):
        t0 = rank * own_n
        ca = own_view(ca, t0, own_n)
        xg = peer_offsets(s, tp)["xg"]
    normed = scratch + fx.Int64(layout["normed"][0])
    if const_expr(copies is None):
        copies = dual_copies(scratch, layout, pages)
    bind_regions(ca, scratch, layout, copies, ("lin", "pmix", "lssq"), addr=True)
    spr = SLICES // tp
    if const_expr(key.shard_f):
        # this rank's slices only, their hand-offs put to every rank (``shard_layout``)
        assert key.sent and key.defer_red and early is not None and not key.tok_par, key
        so = shard_layout(s, tp)
        fmk = lambda r: fan(own, bases, so[r][0], r)
        if const_expr(_fv2(key)):
            # a task a (slice, destination rank), as the attention seam's: CTA bid's to
            # rank bid / spr; the slice's attention partials left armed for the next launch
            fdst = fx.min(bid, spr * tp - 1) // spr
            fbase = bases[0]
            for p in range_constexpr(1, tp):
                fbase = (fdst == p).select(bases[p], fbase)
            fmk = lambda r: fan1(own, fbase, so[r][0], r)
            ca["sattn_keep"] = True
        for region in ("lin", "pmix", "lssq"):
            ca[region] = fmk("f" + region)
        fan_ctx(ca, amb)
    mlayout = {n: layout[n] for n in moe.scratch_layout(mkey) if n not in COUNTERS}
    mlayout["xrdy"] = layout["xrdy_moe"]
    mcopies = {n: copies[n] for n in mlayout if n in copies}
    if "xrdy_moe" in copies:
        mcopies["xrdy"] = copies["xrdy_moe"]
    margs = moe.moe_args(
        normed,
        a["gate_w"],
        a["bias"],
        a["w13"],
        a["w13_s"],
        a["w2"],
        a["w2_s"],
        a["sgu"],
        a["sgu_s"],
        a["sw2"],
        a["sw2_s"],
        a["out"],
    )
    cb = moe.moe_context(
        s, rs, lds.moe.peek(), amb, bases, mlayout, scratch, margs, rank, own, mcopies
    )
    cb["tag"] = ep & 255
    if const_expr(key.sent):
        cb["sffn"] = sent_offsets(tp)["sffn"]
    if const_expr(rs.router_reads_seam):
        # the router normalizes its own K part from the slices' LIN (``moe.router_x_normed``)
        assert rs.router0 == NORM0 + own_n
        lin, lssq = ca["lin"], ca["lssq"]
        if const_expr(key.shard_f):
            lin, lssq = lin.own, lssq.own
        cb["dot_norm"] = {"lin": lin, "lssq": lssq, "w": a["ffn_w"]}
    if const_expr(key.shard_f):
        # the down partials of a column to its owner alone (the next launch's slice)
        cb["shard_span"] = HIDDEN // tp
    if const_expr(key.timeline):
        cb["tl"] = ca["tl"]
    for i, region in enumerate(COUNTERS):
        cb[region] = sreg(a["epoch"], 4 * (EPOCH_COUNTERS + i * moe.TAGS), region)
    if const_expr(key.tok_par):
        # the down sums reduce-scattered: each rank sums its own rows into ``out``
        cb["own"] = own_n
        out_own = a["out"] + fx.Int64(t0) * fx.Int64(HIDDEN * 2)
        cb["own_view"] = {**cb, "S": own_n, "args": {**margs, "out": out_own}}
    if const_expr(key.shard_f):
        funits = spr * tp if _fv2(key) else spr
        for k in range(first_task(bid, 0), funits, BLOCKS):
            task = rank * spr + k % spr
            seam.stage_reduce(ca, task)
            if const_expr(pend_rearm is not None):
                # every rank's wo_b partials in: the seam A tasks read the slice's words
                # (and, v2, the previous launch's seam F tasks its attention partials)
                pend_rearm(task, (k >= rank * spr) & (k < rank * spr + spr) if _fv2(key) else task < SLICES)
            seam.stage_slice(ca, task, early[1])
    else:
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            # the slice's own loads go out ahead of the wait on the ranks' partials
            if const_expr(early is not None):
                pre = early[1]
            else:
                pre = seam.slice_prefetch(ca, task)
            if const_expr(part is not None):
                seam.stage_push(ca, task, part)
            seam.stage_reduce(ca, task)
            if const_expr(pend_rearm is not None):
                pend_rearm(task, (task >= rank * spr) & (task < rank * spr + spr))
            seam.stage_slice(ca, task, pre)
    stamp(ca, 17)

    def store(t, col, ys, live):
        store_normed(normed, plus(t0, t), col, ys, live)
        if const_expr(not key.tok_par):
            moe.xq_norm_put(cb, plus(t0, t), col, ys, live)
        if const_expr(key.tok_par):
            # the row for every other rank's MoE (``gather_row``)
            push_bf_row(ca, bases, xg, plus(t0, t), col, ys, live)

    for t in range(first_task(bid, NORM0), own_n, BLOCKS):
        seam.stage_norm(ca, t, store)
        publish(cb["put"], cb["xrdy"], plus(t0, t), 1, tid == 0)
        if const_expr(not key.tok_par):
            if tid == 1:
                cb["put"](cb["x8rdy"], plus(t0, t), 1)
    if const_expr(key.tok_par):
        for t in range(first_task(bid, GATHER0), s, BLOCKS):
            if t // own_n != rank:
                gather_row(ca, preg(own, xg, "xg"), t, normed)
                publish(cb["put"], cb["xrdy"], t, 1, tid == 0)
    gpu.barrier()
    stamp(ca, 18)

    def gates():
        # only the next launch reads the mixes; later MoE stages reload the LDS the gate clobbers
        gpu.barrier()
        for t in range(first_task(bid, GATE0), own_n, BLOCKS):
            seam.stage_gate(ca, t)
        stamp(ca, 23)

    moe.run_moe(
        cb,
        mkey,
        bid,
        before_ug=gates,
        reduce=not key.defer_red,
        router_pre=rpre,
        ug_late=((GATE0, own_n),),
    )
    stamp(ca, 27)

    def reset():
        # the MoE counter slot 128 launch pairs ahead: its last use is long done
        slot = (ep + 128) & 255
        for region in COUNTERS:
            gstore(cb[region].value + fx.Int64(slot * 4), fx.Int32(0), words=1)

    epoch_end({"bid": bid, "tid": tid}, a["epoch"], ep, reset)


def build_mono_ffn(key: MonoBuild):
    """Build the FFN launch: push this rank's wo_b partial, then ``run_ffn``."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    assert not key.tok_par, "the FFN launch's partials arrive whole"
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s)

    @fx.union
    class FfnLds:
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]

    name = kernel_symbol("dsv41_mono_ffn", s=s, tp=tp, **_variant(key))
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kffn(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            lds = fx.SharedAllocator().allocate(FfnLds)
            ep = _epoch(epoch)
            par = fx.Int64(ep & 1) * fx.Int64(half)
            bases = [b + par for b in peer_bases(peers, tp)]
            epoch_begin({"bid": fx.block_idx.x, "tid": fx.thread_idx.x}, epoch, ep)
            a = dict(
                res_in=res_in,
                post_in=post_in,
                comb_in=comb_in,
                pre_in=pre_in,
                hc_fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                ffn_w=ffn_w,
                res_out=res_out,
                post_out=post_out,
                comb_out=comb_out,
                pre_out=pre_out,
                gate_w=gate_w,
                bias=bias,
                w13=w13,
                w13_s=w13_s,
                w2=w2,
                w2_s=w2_s,
                sgu=sgu,
                sgu_s=sgu_s,
                sw2=sw2,
                sw2_s=sw2_s,
                out=out,
                scratch=scratch,
                epoch=epoch,
            )
            amb = Mailbox((ep << 1) + 2)
            run_ffn(key, lds, a, amb, bases, sym + par, rank, ep, part=part)

    @flyc.jit
    def launch(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kffn(
            part,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- K2


# ``MonoBuild.ksel``: a row's columns at most, in registers (SGLang's one-block top-k's)
SEL_PER = 32
# a row's pages at most (64 columns a page)
ITP_PAGES = SEL_PER * THREADS // 64


def itab_prefetch(ia, t, tid):
    """Token t's row bound and thread tid's page table entry, loaded ahead of the select."""
    e = ld_i32(ia.itab, t * ia.itab_stride + fx.min(tid, fx.min(ia.itab_stride, fx.Int32(ITP_PAGES)) - 1))
    return ld_i32(ia.ibound, t), e


@flyc.jit
def _select_topk(c, ia, sel_lds, t, cm=0, zeroed=False, ktag=None, itp=None):
    """Token t's top-512 of its ``ilog`` row (``common.select``) into SGLang's sparse raw and
    page indices, as ``topk_transform_paged`` writes them (-1 past the row's columns):
    -> thread k's page index, for ``stage_kt``. ``ktag``: the page indices also put as
    tagged pairs there, first (the fused layer's split polls them). ``itp``: the row's
    bound and its page table row in LDS, ``itab_prefetch``'s."""
    tid = c["tid"]
    nb = itp[1] if const_expr(itp is not None) else ld_i32(ia.ibound, t)
    n = fx.min(uniform(nb), fx.Int32(SEL_PER * THREADS))
    row = ia.ilog + fx.Int64(t * ia.lstride) * fx.Int64(4)
    col = select_row(sel_lds, tid, row, n, ip.TOPK, SEL_PER, zeroed)
    won = col >= 0
    if const_expr(itp is not None):
        entry = fx.ptr_load(itp[0] + (fx.max(col, 0) >> 6))
    else:
        entry = ld_i32(ia.itab, t * ia.itab_stride + (fx.max(col, 0) >> 6))
    page = won.select(entry * 64 + (col & 63), fx.Int32(-1))
    if const_expr(ktag is not None):
        c["mb"].put_words(ktag, t * ip.TOPK + tid, [page])
    # ``cm``: the fused index layer's split reads the page indices in this launch
    bo.buffer_store(col, rsrc(ia.raw_out), t * ip.TOPK + tid, cache_modifier=cm)
    bo.buffer_store(page, rsrc(ia.topk), t * ip.TOPK + tid, cache_modifier=cm)
    return page


def build_mono_k2(key: MonoBuild):
    """Build K2: the attention back on K1's q, its wo_b partial pushed to every rank,
    then ``run_ffn``."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout, pages = scratch_plan(s, tp, key.timeline, **route_of(key))
    bkey = _back_key(key)
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    back_m = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = back_m["split"], back_m["gemv"]
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s)

    @fx.struct
    class SelLds:  # ``MonoBuild.ksel``: the scorer's rows, the top-k's radix passes
        rows: fx.Array[fx.Int32, ROWS_LDS_WORDS, 16]
        sel: fx.Array[fx.Int32, select_words(ip.TOPK), 16]

    @fx.union
    class K2Lds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]
        if key.ksel:
            isel: SelLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2", s=s, tp=tp, c=key.compressed, i=key.index, **_variant(key)
    )
    keyed = key_tuple(key, SOURCES)
    ka = KernArgs()  # bound to k2 below

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        ilog: Int64,
        lstride: Int32,
        ibound: Int64,
        itab: Int64,
        itab_stride: Int32,
        raw_out: Int64,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        ibatch: Int64,
        itab_len: Int32,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            alloc = fx.SharedAllocator()
            lds = alloc.allocate(K2Lds)
            ep = _epoch(epoch)
            tag = (ep << 1) + 2
            par = fx.Int64(ep & 1) * fx.Int64(half)
            bases = [b + par for b in peer_bases(peers, tp)]
            own = sym + par
            bargs = {
                "q": q,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "comp": comp,
                "comp_stride": comp_stride,
                "comp_block": comp_block,
                "kt": kt,
                "klen": klen,
                "pos": pos,
                "sink": sink,
                "qk_scale": qk_scale,
                "cos_sin": cos_sin,
                "woa": woa,
                "woa_s": woa_s,
                "wob": wob,
                "wob_s": wob_s,
                "zrec": zrec,
            }
            blayout = {n: layout[n] for n in back_scratch(s, Dims(tp))}
            views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
            copies = dual_copies(scratch, layout, pages)
            c = mb_back.back_context(
                bkey, views, bargs, scratch, tag, blayout, copies
            )
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
            c["ka"] = ka
            amb = Mailbox(tag)

            cp = {"put_bf": amb.put_bf, "rank": rank}
            sattn = sent_offsets(tp)["sattn"] if key.sent else None
            c["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
                cp, bases, s // tp if key.tok_par else None, s, t, col, [v0, v1], sattn
            )
            isel = None
            if const_expr(key.index and key.ksel):
                # aklr: the step's top-k here, not in K2i's and SGLang's launches: CTAs
                # 0 .. nsc score the one piece's chunks (``ksel`` 2), each flagging ISF; the
                # last s CTAs select a token each from the logits (``_select_topk``)
                bind_regions(c, scratch, layout, copies, ("isf",))
                sl = lds.isel.peek()
                nsc = None
                if const_expr(key.ksel == 2):
                    ia = ka(
                        "ilog", "lstride", "ibound", "itab", "itab_stride", "iq", "iqs", "iw",
                        "plane", "pscale", "ibatch", "itab_len",
                    )  # fmt: skip
                    ic = {
                        "tid": c["tid"],
                        "lane": c["tid"] % 64,
                        "wave": c["tid"] // 64,
                        "rows_lds": sl.rows.ptr,
                        "page8": key.kp8,
                        "args": vars(ia) | {"ishift": fx.Int32(3)},
                    }
                    need, nsc = one_piece_ctas(ic, s)
                    if bid < nsc:
                        stage_iscore4(
                            ic, fx.Int32(0), fx.Int32(s), bid * need // nsc,
                            (bid + 1) * need // nsc, ip.WALK_ROWS,
                        )  # fmt: skip
                        mb_back.publish(c, c["isf"], bid)
                isel = (sl.sel.ptr, nsc)
            # the FFN seam's slice inputs wait on nothing: loaded under the attention
            ce, early = None, None
            if const_expr(
                not key.tok_par and seam.early_fits(s) and _spre_fits(K2Lds, s)
            ):
                ce = {
                    "tid": fx.thread_idx.x,
                    "S": s,
                    "args": _early_args(ka, res_in, comb_in, post_in, hc_fn),
                    "spre": _spre_view(alloc, s),
                }
                early = seam.slice_early(ce, fx.min(bid, SLICES - 1), bid < SLICES)
            epoch_begin({"bid": bid, "tid": fx.thread_idx.x}, epoch, ep)
            if const_expr(key.index):
                # the indexer's top-k came after K1; each split task waits on its token's krdy
                bind_regions(c, scratch, layout, copies, ("krdy",))
                ckt = {
                    "S": s,
                    "tid": c["tid"],
                    "dev": True,
                    "args": {
                        "slot": slot,
                        "slot_words": slot_words,
                        "swa_idx": swa_idx,
                        "swa_lens": swa_lens,
                        "topk": topk,
                        "topk_lens": topk_lens,
                        "kt": kt,
                        "klen": klen,
                    },
                }
                for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
                    if const_expr(isel is None):
                        mb_front.stage_kt(ckt, t)
                    else:
                        ia = ka("ilog", "lstride", "ibound", "itab", "itab_stride", "raw_out", "topk")
                        if const_expr(key.ksel == 2):
                            # the scoring CTAs' count again (their every ISF flag)
                            nsc = one_piece_ctas({"args": vars(ia)}, s)[1]
                            mb_back.await_flags(c, c["isf"], nsc, lambda u: u)
                        mb_front.stage_kt(ckt, t, _select_topk(c, ia, isel[0], t))
                    mb_back.publish(c, c["krdy"], t)
            mb_back.run_back(c, bkey, bid)
            if const_expr(early is not None):
                seam.slice_early_store(ce, early)
            gpu.barrier()
            a = vars(ka(*FFN_ARGS)) | {"scratch": scratch, "epoch": epoch}
            if const_expr(early is not None):
                early = (ce["spre"], early[3])
            run_ffn(
                key, lds, a, amb, bases, own, rank, ep, early=early, copies=copies
            )

    @flyc.jit
    def launch(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        ilog: Int64,
        lstride: Int32,
        ibound: Int64,
        itab: Int64,
        itab_stride: Int32,
        raw_out: Int64,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        ibatch: Int64,
        itab_len: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            q,
            swa,
            swa_stride,
            swa_block,
            comp,
            comp_stride,
            comp_block,
            kt,
            klen,
            slot,
            slot_words,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            pos,
            sink,
            qk_scale,
            cos_sin,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            ilog,
            lstride,
            ibound,
            itab,
            itab_stride,
            raw_out,
            iq,
            iqs,
            iw,
            plane,
            pscale,
            ibatch,
            itab_len,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ka.bind(k2)
    return launch
# ---------------------------------------------------------------- the fused layer


def layer_fits(key: MonoBuild) -> bool:
    """Whether a layer's K1 and K2 run as one launch (``build_mono_layer``)."""
    s = key.tokens
    return (
        not (key.index or key.tok_par or key.iq or key.comp or key.iw_split or key.kt)
        and key.delay_slot == 0
        and seam.early_fits(s)
        and k1_ctas(s, key.tp, False, False)["GATE0"] + s <= BLOCKS
        and SLICES + 2 * s <= BLOCKS
        and _layer_lds_fits(key)
    )


def ilayer_fits(key: MonoBuild) -> bool:
    """aklr: whether an index source without a compressor (its plane and compressed rows an
    earlier layer's) runs as one launch: its K1 part's index query and head weights (split),
    then its top-k scored and selected in the launch (``ksel`` 2), then its K2 part."""
    s, tp = key.tokens, key.tp
    if not (key.index and key.iq and key.iw_split and key.ksel == 2):
        return False
    if key.tok_par or key.kt or key.delay_slot:
        return False
    if key.sx8 and not sx8_fits(s):
        return False
    # aklr: its compressor in the launch (sx8's layout: the GEMM and finish CTAs in q's wait)
    if key.comp and not (
        key.sx8 and key.comp_r in (1, 2) and s <= 64 and cfin0(s) + s <= BLOCKS
    ):
        return False
    k = k1_ctas(s, tp, False, True)
    return (
        iw_split_fits(s, tp, False)
        and seam.early_fits(s)
        and k["GATE0"] + s <= BLOCKS
        and SLICES + 2 * s <= BLOCKS
        and _layer_lds_fits(key)
    )


def _layer_lds(key: MonoBuild, rs=None):
    """The fused layer's stage union (``build_mono_layer``)."""
    s, dims = key.tokens, Dims(key.tp)
    rs = rs or route_shape(_moe_key(key))
    back_m = mb_back.back_lds_members(s, dims)
    SplitLds, GemvLds = back_m["split"], back_m["gemv"]
    FrontLds = mb_front.front_lds(s, dims)
    MoeLds = moe.moe_smem(s, rs)
    SeamLds = _seam_lds(s)  # K1's seam members, and the FFN seam's pending rows

    @fx.struct
    class SelLds:  # an index source's: the scorer's rows, the top-k's radix passes
        # q's rows (front's qxl / qxsl) kept for the late wq_b
        keep: fx.Array[fx.Int32, mb_front.front_q_words(s, dims), 16]
        rows: fx.Array[fx.Int32, ROWS_LDS_WORDS, 16]
        sel: fx.Array[fx.Int32, select_words(ip.TOPK), 16]
        # the select's page table row
        pg: fx.Array[fx.Int32, ITP_PAGES, 16]

    @fx.union
    class LayerLds:
        seam: SeamLds  # type: ignore[valid-type]
        front: FrontLds  # type: ignore[valid-type]
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]
        if key.index:
            isel: SelLds  # type: ignore[valid-type]

    return LayerLds


@functools.cache
def _layer_lds_fits(key: MonoBuild) -> bool:
    return _spre_fits(_layer_lds(key), key.tokens, pre=True)


@flyc.jit
def copy_lds(tid, src, dst, n4):
    """``n4`` 16-byte vectors of f32 LDS from ``src`` to ``dst``, one a thread."""
    if tid < n4:
        v = fx.ptr_load(src + 4 * tid, result_type=fx.Vector.make_type(4, fx.Float32))
        fx.ptr_store(v, dst + 4 * tid)


def build_mono_layer(key: MonoBuild):
    """Build K1 and K2 of a layer without an indexer as one launch. Every CTA runs its
    K1 stages (tag 2 ep + 1), then its K2 stages (tag 2 ep + 2); the hand-offs a
    kernel boundary made are tagged mailboxes instead: wq_b puts q as pairs (QP), the
    qkv CTAs each token's window record (KVROW, then a KVRDY flag), the gates their
    mixes (GMIX); the attention computes K1's key table itself and reads the keys of
    this step's rows from KVROW, the FFN seam takes K1's rows from its own slice's LDS.
    Every CTA's K1 stages wait on no K2 stage, and every CTA is resident: no deadlock."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    idx = key.index
    assert key.fused and (ilayer_fits(key) if idx else layer_fits(key)), key
    layout, pages = scratch_plan(s, tp, key.timeline, **route_of(key))
    fkey = _front_key(key)
    bkey = _back_key(key)
    ctas = k1_ctas(s, tp, False, idx)
    NORM0, GATE0, QKV0 = ctas["NORM0"], ctas["GATE0"], ctas["QKV0"]
    # aklr: ``run_iw_direct``'s CTAs: wqkv CTAs idle from their GEMV to q (no norm,
    # gate, qkv or iquant task)
    IWD0 = 64
    sx8 = key.sx8
    if sx8:
        assert sx8_fits(s), key
        GATE0 = SX8["GATE0"]
        # aklr: an index source's norm (for its head weights only) and head weights on
        # slice CTAs past the gates', norms' and key table's
        INORM0, IWD0 = 40, IWD0_SX8
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    if key.shard_a or key.shard_f:
        # aklr shard: the sx8 slices' hand-offs, the sentinel partials
        assert sx8 and key.sent and not key.tok_par, key
        assert SLICES % tp == 0 and HIDDEN // tp % seam.COLS == 0, key
        assert not key.shard_a or key.pend_peer, key
        assert not key.shard_f or key.defer_red, key
    LayerLds = _layer_lds(key, rs)
    half = peer_half_bytes(tp)

    name = kernel_symbol(
        "dsv41_mono_layer", s=s, tp=tp, c=key.compressed, f=key.fold,
        **({"i": 1} if idx else {}),
        **{("cp" if k == "c" else k): v for k, v in _variant(key).items()},
    )  # fmt: skip
    keyed = key_tuple(key, SOURCES)
    ka = KernArgs()  # bound to layer below

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def klayer(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        sink: Int64,
        qk_scale: Int32,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        ffn_hc_fn: Int64,
        ffn_hc_scale: Int64,
        ffn_hc_base: Int64,
        ffn_w: Int64,
        ffn_res_out: Int64,
        ffn_post_out: Int64,
        ffn_comb_out: Int64,
        ffn_pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        normed_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        ilog: Int64,
        lstride: Int32,
        ibound: Int64,
        itab: Int64,
        itab_stride: Int32,
        raw_out: Int64,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        ibatch: Int64,
        itab_len: Int32,
        cx_w: Int64,
        cx_nw: Int64,
        cx_freqs: Int64,
        cx_req: Int64,
        cx_loc: Int64,
        cx_iloc: Int64,
        cx_ring: Int64,
        cx_pool: Int64,
        cx_pool_stride: Int64,
        cx_wk: Int64,
        cx_kn: Int64,
        cx_ipay: Int64,
        cx_iscale: Int64,
        cx_loc_words: Int32,
        cx_ring_size: Int32,
        cx_block: Int32,
        cx_eps: Int32,
        cx_keps: Int32,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            alloc = fx.SharedAllocator()
            lds = alloc.allocate(LayerLds)
            spre = _spre_view(alloc, s, pre=True)
            sl = lds.seam.peek()
            ep = _epoch(epoch)
            # K2's placement rotated so the split CTAs are K1's free ones
            xcd = mb_back.attn_xcd(bkey)
            fatt = mb_front.FATT if (
                not fkey.kt and xcd is not None and xcd[1] == 1
                and sx8 and not idx
            ) else 0
            rbid = bid
            if const_expr(fatt > 0):
                assert fatt % mb_back.XCDS == 0
                rbid = (bid + (BLOCKS - fatt)) % BLOCKS
            tag1 = (ep << 1) + 1
            tag2 = (ep << 1) + 2
            epoch_begin({"bid": bid, "tid": tid}, epoch, ep)
            par = fx.Int64(ep & 1) * fx.Int64(half)
            bases = [b + par for b in peer_bases(peers, tp)]
            own = sym + par
            copies = dual_copies(scratch, layout, pages)
            qp_at = layout["qp"][0]
            kvrow = scratch + fx.Int64(layout["kvrow"][0])
            kvrdy = scratch + fx.Int64(layout["kvrdy"][0])
            gmix = sreg(scratch, layout["gmix"][0], "gmix")
            tl = (
                timeline_row(scratch, layout["timeline"][0], bid)
                if key.timeline
                else None
            )

            # ---- K1: the attention seam and front
            fargs = {
                "x": 0,
                "x_stride": 0,
                "wqkv": wqkv,
                "wqkv_s": wqkv_s,
                "qn_w": qn_w,
                "kvn_w": kvn_w,
                "wqb": wqb,
                "wqb_s": wqb_s,
                "cos_sin": cos_sin,
                "pos": pos,
                "slot": slot,
                "slot_words": slot_words,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
                "kt": 0,
                "klen": 0,
                "q": 0,
                "qr_out": 0,
                "normed_out": 0,
                "iq_w": 0,
                "iq_ws": 0,
                "iw_w": 0,
                "iw_scale": 0,
                "num_pos": 0,
                "iq_out": 0,
                "iqs_out": 0,
                "iw_out": 0,
            }
            if const_expr(idx):
                # an index source's index query and head weights, as K1's (``iq``, ``iw_split``)
                fargs = fargs | {
                    "normed_out": normed_out,
                    "iq_w": iq_w,
                    "iq_ws": iq_ws,
                    "iw_w": iw_w,
                    "iw_scale": iw_scale.bitcast(fx.Float32),
                    "num_pos": num_pos,
                    "iq_out": iq_out,
                    "iqs_out": iqs_out,
                    "iw_out": iw_out,
                }
            flayout = {n: layout[n] for n in front_scratch(s, Dims(tp))}
            c = mb_front.front_context(
                fkey, lds.front.peek(), fargs, scratch, tag1, flayout, copies
            )
            # the index query is scored in this launch: SGLang's indexer reads no qr
            c["index"] = False
            if const_expr(idx):
                bind_regions(c, scratch, layout, copies, ("iwp", "iwr", "iqd"))
                if const_expr(index_query.iq_inplace(s)):
                    bind_regions(c, scratch, layout, copies, ("iqt",))
                c["iq_chains"] = index_query.iq_chains(s)
            if const_expr(key.comp):
                # its own CTAs read the finish's rows: CDONE, a flag a row, stores at device scope
                bind_regions(c, scratch, layout, copies, ("cpart", "cprdy", "cdone"))
                c["comp_r"] = key.comp_r
                c["comp_dev"] = True
            c["qp"] = scratch + fx.Int64(qp_at)
            c["kvrow"] = kvrow
            c["kvrdy"] = kvrdy
            c["ka"] = ka
            c["ka_names"] = [n for n in fargs if n in K1_RELOAD and not isinstance(fargs[n], int)]
            if const_expr(key.timeline):
                c["tl"] = tl
            if const_expr(fatt > 0):
                c["fatt"] = (fatt, mb_back.back_plan(bkey)[0])
            fpre = None
            if const_expr(not idx):
                # the split's key entry: its chain of dependent loads under the K1 stages
                fpre = mb_back.fused_pre(
                    {
                        "d": Dims(tp),
                        "S": s,
                        "nchunk": mb_back.back_plan(bkey)[0],
                        "lane": tid % 64,
                        "wave": tid // 64,
                        "fused": {"sw": key.swa_width},
                        "args": {
                            "slot": slot,
                            "slot_words": slot_words,
                            "swa_idx": swa_idx,
                            "swa_lens": swa_lens,
                            "topk": topk,
                            "topk_lens": topk_lens,
                        },
                    },
                    bkey,
                    rbid,
                )
            amb1 = Mailbox(tag1)
            ca = {
                "S": s,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rl": sl.rl.ptr,
                "fl": sl.fl.ptr,
                "red": sl.red.ptr,
                "put": amb1.put,
                "put_bf": amb1.put_bf,
                "put_words": amb1.put_words,
                "poll": amb1.poll,
                "args": {
                    "res_in": res_in,
                    "pend": pend,
                    "post_in": post_in,
                    "comb_in": comb_in,
                    "pre_in": pre_in,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "norm_w": attn_w,
                    "res_out": res_out,
                    "post_out": post_out,
                    "comb_out": comb_out,
                    "pre_out": pre_out,
                    "aux_out": aux_out,
                    "aux_stride": aux_stride,
                },
                "d": StageDims(tp),
                "sgl": True,
                "fold": key.fold,
                "aux_on": aux_out != 0,
                "gmix": gmix,
            }
            bind_regions(ca, scratch, layout, copies, ("lin", "pmix", "lssq"), addr=True)
            if const_expr(sx8):
                ca["sx8_put"] = lambda t, task, l, ys: sx8_put(c, t, task, l, ys)
                if const_expr(idx):
                    ca["sx8_lin"] = True
            spr = SLICES // tp
            so = shard_layout(s, tp)
            resg = fan(own, bases, so["resg"][0], "resg")
            resg_n4 = s * seam.KT // 4  # a slice's R_new, 16-byte vectors (two pairs)
            fb = FanBox(amb1)
            resg_put = resg
            spu = spr  # the sharded seam's tasks
            if const_expr(key.shard_a):
                # this rank's slices: their mixes and wqkv_a's input to every rank
                mk = lambda r: fan(own, bases, so[r][0], r)
                # a task a (slice, destination rank): CTA bid's to rank bid / spr
                spu = spr * tp
                dst = fx.min(bid, spu - 1) // spr
                dbase = bases[0]
                for p in range_constexpr(1, tp):
                    dbase = (dst == p).select(bases[p], dbase)
                mk = lambda r: fan1(own, dbase, so[r][0], r)
                resg_put = mk("resg")
                ca["pend_keep"] = True
                ca["pmix"] = mk("apmix")
                if const_expr(idx):
                    ca["lin"] = mk("alin")
                    ca["lssq"] = mk("alssq")
                fan_ctx(ca, amb1)
                x8 = {
                    "mb": fb,
                    "x8p": mk("sx8p"),
                    "x8sp": mk("sx8sp"),
                }
                ca["sx8_put"] = lambda t, task, l, ys: sx8_put(x8, t, task, l, ys)
                c["x8p"], c["x8sp"] = x8["x8p"].own, x8["x8sp"].own
                c["sx8_mb"] = amb1
            if const_expr(key.pend_peer):
                # the previous launch's FFN (epoch ep - 1, as ``build_mono_k1``'s)
                ppar = fx.Int64((ep + 1) & 1) * fx.Int64(half)
                ca["pend_lds"] = sl.pl.ptr
                ca["pend_src"] = preg(sym + ppar, peer_offsets(s, tp)["ffn"], "ffn")
                ca["pend_poll"] = Mailbox(ep << 1).poll
                if const_expr(key.sent):
                    ca["pend_src"] = preg(sym + ppar, sent_offsets(tp)["sffn"], "sffn")
                    ca["pend_sent"] = True

            def push_resg(task):
                # aklr shard: an unsharded FFN seam's R_new rows of this slice, every rank's
                # (read before the dynamic branch: a method on an object inside one carries it)
                put, rl = fb.put_bf, ca["rl"]
                for k in range_constexpr(-(-resg_n4 // THREADS)):
                    i = tid + THREADS * k
                    if i < resg_n4:
                        vs = [fx.ptr_load(rl + (4 * i + j)) for j in range(4)]
                        put(resg_put, task * (s * seam.KT) + 4 * i, vs)

            def seam_slice_shard():
                # aklr shard: this rank's SLICES / tp slices, on CTAs 0 ..
                for k in range(first_task(bid, 0), spu, BLOCKS):
                    task = rank * spr + k % spr
                    pre = seam.slice_prefetch(ca, task)
                    seam.stage_reduce_pend(ca, task)
                    seam.stage_slice(ca, task, pre)
                    if const_expr(key.shard_f):
                        copy_lds(tid, ca["rl"], spre["res"], s * seam.KT // 4)
                    else:
                        push_resg(task)

            def seam_slice():
                stamp(c, 32)
                if const_expr(key.shard_a):
                    seam_slice_shard()
                else:
                    seam_slice_all()
                gpu.barrier()
                seam_slice_end()

            def seam_slice_all():
                for task0 in range(first_task(bid, 0), SLICES, BLOCKS):
                    task = task0
                    if const_expr(key.shard_f):
                        # the FFN seam's task (rank SLICES / tp + bid) is this CTA's
                        task = (task0 + rank * spr) % SLICES
                    if const_expr(key.pend_peer):
                        pre = seam.slice_prefetch(ca, task)
                        seam.stage_reduce_pend(ca, task)
                        seam.stage_slice(ca, task, pre)
                    else:
                        seam.stage_slice(ca, task)
                    # R_new of the slice's columns: the FFN seam's slice task is this one
                    copy_lds(tid, ca["rl"], spre["res"], s * seam.KT // 4)

            def seam_slice_end():
                stamp(c, 33)

            def store(t, col, ys, live):
                store_x8(c, t, col, ys, live)
                if const_expr(idx):
                    store_normed(normed_out, t, col, ys, live)

            def seam_norm():
                for t in range(first_task(bid, NORM0), s, BLOCKS):
                    seam.stage_norm(ca, t, store)
                    publish_x8(c, t)
                gpu.barrier()
                stamp(c, 34)

            def seam_norm_iw():
                # aklr: sx8's slices feed wqkv_a; the norm here is the head weights' only
                for t in range(first_task(bid, INORM0), s, BLOCKS):
                    seam.stage_norm(
                        ca, t, lambda t_, col, ys, live: store_normed(normed_out, t_, col, ys, live)
                    )
                    publish_x8(c, t)
                gpu.barrier()
                stamp(c, 34)

            def seam_gate():
                gpu.barrier()
                _kg = vars(ka(*K1_GATE))
                ca["args"] = ca["args"] | _kg
                if const_expr(fatt > 0):
                    for t in range(mb_front.fatt_role(bid, c["fatt"], s, 0), s, BLOCKS):
                        seam.stage_gate(ca, t)
                else:
                    for t in range(first_task(bid, GATE0), s, BLOCKS):
                        seam.stage_gate(ca, t)

            def seam_iw():
                # aklr: the head weights a head a CTA, in q's wait (``run_iw_direct``); the
                # mixes past the index query (only the K2 part's FFN seam reads them)
                gpu.barrier()
                index_query.run_iw_direct(c, c["args"], s, IWD0, xrdy=sx8)
                if const_expr(key.comp):
                    seam_comp()

            cearly = {}

            def comp_args():
                # the compressor's arguments read where it runs
                g = vars(ka(*CX_ARGS))
                out = {CX_ARGS[n]: v for n, v in g.items()}
                for n in ("comp_eps", "comp_keps"):
                    out[n] = out[n].bitcast(fx.Float32)
                return c["args"] | out

            def cprefetch(seen):
                # the GEMM's weights land through the wqkv (sx8: called with None only)
                if const_expr(seen is None):
                    cearly["w"] = compressor.gemm_weights(
                        c, {"comp_w": ka("cx_w").cx_w}, CG0
                    )

            def seam_comp():
                # aklr (ROCm/ATOM's in-launch compressor): the GEMM on CTAs CG0 .., then
                # each row's finish on a CTA of its own, its CDONE flag, all in q's wait;
                # only the K2 part's scorers (the index keys) and attention (the pool,
                # past the select) read the rows
                ca_ = comp_args()
                w = cearly["w"]
                compressor.run_gemm(c, ca_, s, 0, CG0, (w, None))
                f0 = cfin0(s)
                wks = compressor.wk_weights(c, ca_, f0, s) if key.comp_k else None
                compressor.run_finish(c, ca_, s, 0, f0, s, key.comp, wks)
                for t in range(first_task(bid, f0), s, BLOCKS):
                    mb_front.publish(c, c["cdone"], t)

            mb_front.run_front(
                c,
                fkey,
                bid,
                x8_given=True,
                before_wqkv=seam_slice,
                after_wqkv=(seam_norm_iw if idx else None) if sx8 else seam_norm,
                before_wqb=seam_iw if idx else seam_gate,
                qkv_first=QKV0,
                sx8=SX8 if sx8 else None,
                iq_first=idx,
                prefetch=cprefetch if key.comp else None,
            )
            stamp(c, 40)
            gpu.barrier()

            # ---- K2: the attention back, its wo_b partial pushed to every rank, the FFN
            bargs = {
                "q": 0,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "comp": comp,
                "comp_stride": comp_stride,
                "comp_block": comp_block,
                "kt": 0,
                "klen": 0,
                "slot": slot,
                "slot_words": slot_words,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
                "pos": pos,
                "sink": sink,
                "qk_scale": qk_scale,
                "cos_sin": cos_sin,
                "woa": woa,
                "woa_s": woa_s,
                "wob": wob,
                "wob_s": wob_s,
                "zrec": zrec,
            }
            # read here: none held through the K1 stages
            _kg = vars(ka(*[n for n in bargs if not isinstance(bargs[n], int)]))
            bargs = bargs | _kg
            blayout = {n: layout[n] for n in back_scratch(s, Dims(tp))}
            views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
            cb = mb_back.back_context(bkey, views, bargs, scratch, tag2, blayout, copies)
            cb["ka"] = ka
            cb["fused"] = {
                "sw": key.swa_width,
                "mb": mb_back.Mailbox(tag1),
                "smb": amb1,
                "qp": sreg(scratch, qp_at, "qp"),
                "kvrow": kvrow,
                "kvrdy": kvrdy,
            }
            if const_expr(not idx):
                cb["fused"]["pre"] = fpre
            if const_expr(idx):
                # the step's top-k, its query from the K1 part (IQD): CTAs 0 .. nsc score
                # the one piece's chunks, each flagging ISF; the last s CTAs select a token
                # each (``_select_topk``), flagging KRDY, on which the split's tasks wait
                bind_regions(cb, scratch, layout, copies, ("isf", "krdy", "ktag"))
                isl = lds.isel.peek()
                ia = ka(
                    "ilog", "lstride", "ibound", "itab", "itab_stride", "iq", "iqs", "iw",
                    "plane", "pscale", "ibatch", "itab_len",
                )  # fmt: skip
                ic = {
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "rows_lds": isl.rows.ptr,
                    "page8": key.kp8,
                    "dev": True,
                    "args": vars(ia) | {"ishift": fx.Int32(3)},
                }
                if const_expr("iqt" in c):
                    assert index_query.IQT_ROW == _IQT_ROW_S
                    ic["iqt"], ic["iqt_tag"] = c["iqt"], c["mb"].tag
                need, nsc = one_piece_ctas(ic, s)
                wqb_late = c.get("wqb_late")
                def iqd_wait():
                    # the K1 part's flags: its (tag 2 ep + 1) mailbox
                    mb_back.await_flags(c, c["iqd"], index_query.iqd_flags(s), lambda u: u)

                sbid = (bid + (BLOCKS - SC0) % BLOCKS) % BLOCKS
                if sbid < nsc:
                    if const_expr(key.comp):
                        # its keys past the step's least bound less s: maybe the step's own
                        lo = ld_i32(ia.ibound, 0)
                        for r in range_constexpr(1, s):
                            lo = fx.min(lo, ld_i32(ia.ibound, r))
                        if (sbid + 1) * need // nsc * ip.CHUNK > lo - s:
                            mb_back.await_flags(c, c["cdone"], s, lambda u: u)
                    # the chunks' first keys in flight through the wait
                    stage_iscore4(
                        ic, fx.Int32(0), fx.Int32(s), sbid * need // nsc,
                        (sbid + 1) * need // nsc, ip.WALK_ROWS, iqd_wait,
                    )  # fmt: skip
                    # the select polls the logits
                    mb_back.publish(cb, cb["isf"], sbid)
                # wq_b and the gate past the scoring (the select CTAs': before theirs)
                wqb_late()
                seam_gate()
                for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
                    ja = ka("ilog", "lstride", "ibound", "itab", "itab_stride", "raw_out", "topk")
                    nsc2 = one_piece_ctas({"args": vars(ja)}, s)[1]
                    ibn, ient = itab_prefetch(ja, t, tid)
                    select_zero(isl.sel.ptr, tid, ip.TOPK)
                    mb_back.await_flags(cb, cb["isf"], nsc2, lambda u: u)
                    # the select's barriers order it
                    if tid < ITP_PAGES:
                        fx.ptr_store(ient, isl.pg.ptr + tid)
                    _select_topk(
                        cb, ja, isl.sel.ptr, t, CM_DEV, True, cb["ktag"], (isl.pg.ptr, ibn)
                    )
                    mb_back.publish(cb, cb["krdy"], t)
                cb["fused"]["ktag"] = cb["ktag"]
            if const_expr(key.timeline):
                cb["tl"] = tl
            amb = Mailbox(tag2)
            cp = {"put_bf": amb.put_bf, "rank": rank}
            sattn = sent_offsets(tp)["sattn"] if key.sent else None
            span = HIDDEN // tp if key.shard_f else None
            cb["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
                cp, bases, None, s, t, col, [v0, v1], sattn, span
            )
            # the FFN seam's slice inputs: K1's mixes (GMIX) and the mix weights, past
            # the attention (its rows, R_new, are in ``spre`` since K1's slice)
            ce = {
                "tid": tid,
                "S": s,
                "args": {"hc_fn": ka("ffn_hc_fn").ffn_hc_fn},
                "spre": spre,
                "gmix": gmix,
                "poll": amb1.poll,
            }
            got = {}

            def poll_resg():
                # aklr shard: the attention seam's R_new of this CTA's slice, its owner's
                poll, rown, sres = amb1.poll, resg.own, spre["res"]
                for k in range_constexpr(-(-resg_n4 // THREADS)):
                    i = tid + THREADS * k
                    if (i < resg_n4) & (bid < SLICES):
                        at = fx.min(bid, SLICES - 1) * (s * seam.KT // 2) + 2 * i
                        (w,) = poll([(rown, at, 2)])
                        v = [f(w[j]) for j in range(2) for f in (bf_lo, bf_hi)]
                        fx.ptr_store(fx.Vector.from_elements(v, fx.Float32), sres + 4 * i)

            def mid():
                if const_expr(key.shard_f):
                    fu = spr * tp if _fv2(key) else spr
                    seam.slice_gmix(ce, s, bid < fu)
                    got["fn"] = seam.slice_fn_early(
                        ce, rank * spr + fx.min(bid, fu - 1) % spr, bid < fu
                    )
                else:
                    seam.slice_gmix(ce, s, bid < SLICES)
                    got["fn"] = seam.slice_fn_early(
                        ce, fx.min(bid, SLICES - 1), bid < SLICES
                    )
                if const_expr(key.shard_a and not key.shard_f):
                    poll_resg()

            mb_back.run_back(cb, bkey, rbid, mid=mid)
            gpu.barrier()
            fa = vars(ka(*[LAYER_FFN.get(n, n) for n in FFN_ARGS]))
            a = {n: fa[LAYER_FFN.get(n, n)] for n in FFN_ARGS} | {"scratch": scratch, "epoch": epoch}

            def rearm_v2(task, live):
                seam.rearm_pend(ca, task, live)
                # the previous launch's FFN seam tasks' attention partials (a v1
                # seam's readers re-armed them: again, harmlessly)
                pp = fx.Int64((ep + 1) & 1) * fx.Int64(half)
                prev = preg(sym + pp, sent_offsets(tp)["sattn"], "sattn")
                seam.rearm_pend({**ca, "pend_src": prev}, task, live)

            run_ffn(
                key,
                lds,
                a,
                amb,
                bases,
                own,
                rank,
                ep,
                early=(spre, got["fn"]),
                copies=copies,
                pend_rearm=(
                    (lambda task, live: rearm_v2(task, live))
                    if key.shard_a and key.pend_peer and key.sent
                    else None
                ),
            )

    @flyc.jit
    def launch(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        sink: Int64,
        qk_scale: Int32,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        ffn_hc_fn: Int64,
        ffn_hc_scale: Int64,
        ffn_hc_base: Int64,
        ffn_w: Int64,
        ffn_res_out: Int64,
        ffn_post_out: Int64,
        ffn_comb_out: Int64,
        ffn_pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        normed_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        ilog: Int64,
        lstride: Int32,
        ibound: Int64,
        itab: Int64,
        itab_stride: Int32,
        raw_out: Int64,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        ibatch: Int64,
        itab_len: Int32,
        cx_w: Int64,
        cx_nw: Int64,
        cx_freqs: Int64,
        cx_req: Int64,
        cx_loc: Int64,
        cx_iloc: Int64,
        cx_ring: Int64,
        cx_pool: Int64,
        cx_pool_stride: Int64,
        cx_wk: Int64,
        cx_kn: Int64,
        cx_ipay: Int64,
        cx_iscale: Int64,
        cx_loc_words: Int32,
        cx_ring_size: Int32,
        cx_block: Int32,
        cx_eps: Int32,
        cx_keps: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        klayer(
            res_in,
            pend,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            attn_w,
            res_out,
            aux_out,
            aux_stride,
            post_out,
            comb_out,
            pre_out,
            wqkv,
            wqkv_s,
            qn_w,
            kvn_w,
            wqb,
            wqb_s,
            cos_sin,
            pos,
            slot,
            slot_words,
            swa,
            swa_stride,
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            comp,
            comp_stride,
            comp_block,
            sink,
            qk_scale,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            ffn_hc_fn,
            ffn_hc_scale,
            ffn_hc_base,
            ffn_w,
            ffn_res_out,
            ffn_post_out,
            ffn_comb_out,
            ffn_pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            normed_out,
            iq_w,
            iq_ws,
            iw_w,
            iw_scale,
            num_pos,
            iq_out,
            iqs_out,
            iw_out,
            ilog,
            lstride,
            ibound,
            itab,
            itab_stride,
            raw_out,
            iq,
            iqs,
            iw,
            plane,
            pscale,
            ibatch,
            itab_len,
            cx_w,
            cx_nw,
            cx_freqs,
            cx_req,
            cx_loc,
            cx_iloc,
            cx_ring,
            cx_pool,
            cx_pool_stride,
            cx_wk,
            cx_kn,
            cx_ipay,
            cx_iscale,
            cx_loc_words,
            cx_ring_size,
            cx_block,
            cx_eps,
            cx_keps,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ka.bind(klayer)
    return launch
