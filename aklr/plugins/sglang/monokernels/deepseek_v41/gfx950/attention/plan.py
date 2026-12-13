# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1 and K2 attention geometry and scratch layout."""

import msgspec

HIDDEN = 5120
Q_RANK = 1280
KV_DIM = 512
QKV_ROWS = Q_RANK + KV_DIM  # 1792
HEAD_DIM = 512
NOPE = 448
ROPE = 64
HALF = ROPE // 2
N_HEADS = 64
O_GROUPS = 8
O_RANK = 1024
WINDOW = 128
TOPK = 512
EPS = 1e-20

ROWS = 16  # GEMV rows a task
TILE = 16  # tokens a GEMV pass (an MFMA's N)
HEAD_TILE = 16  # heads an attention MFMA takes
WOA_ROWS = 32  # a wo_a task's rows: one MX group of its output

# KV record (V4 fp8_ds_mla): 576 B rows (448 e4m3, 64 bf16), then 8 B of scales a token
DATA = 576

PAIR = 8  # a mailbox (value, tag) pair
KEYS = TOPK + WINDOW  # a token's attention keys at most


BLOCKS = 256  # CTAs a launch (``common.plan.BLOCKS``)
WAVES = 8  # waves a CTA


def cdiv(a, b):
    return -(-a // b)


def head_groups(d, s: int) -> int:
    """Wave groups a split unit's head tiles are spread over: two (a tile each)
    while the units fit the grid, else one (a wave's keys dequantized once for
    every head tile)."""
    return 2 if d.head_tiles == 2 and s * cdiv(KEYS, 64) <= BLOCKS else 1


def key_tiles(d, s: int) -> int:
    """16-key tiles a split unit: the waves of a head group that load keys.

    Half of them where the units still fit the grid. A CU alone reaches only its
    share of peak HBM read (measured: 29 GB/s a CU, 2.5 us for a 128-key unit's
    73 KB), so the stage costs what one unit reads, not how many units run:
    halving the keys a unit takes puts twice the CTAs on a token and the stage
    takes half as long. The group's other waves still run the PV, which reads the
    keys back from LDS."""
    full = WAVES // head_groups(d, s)
    half = full // 2
    return half if half >= 1 and s * cdiv(KEYS, 16 * half) <= BLOCKS else full


def chunk_keys(d, s: int) -> int:
    """A split unit's keys: a 16-key tile a loading wave."""
    return 16 * key_tiles(d, s)


def round_up(a, b):
    return cdiv(a, b) * b


class Dims(msgspec.Struct, frozen=True):
    tp: int

    def __post_init__(self):
        assert self.tp in (2, 4), self.tp

    @property
    def heads(self) -> int:
        return N_HEADS // self.tp

    @property
    def head_tiles(self) -> int:
        return self.heads // HEAD_TILE

    @property
    def groups(self) -> int:
        return O_GROUPS // self.tp

    @property
    def group_k(self) -> int:
        """wo_a's K a group: its eight heads' outputs."""
        return self.heads // self.groups * HEAD_DIM  # 4096

    @property
    def o_rows(self) -> int:
        return self.groups * O_RANK

    @property
    def q_rows(self) -> int:
        return self.heads * HEAD_DIM

    @property
    def wqb_tasks(self) -> int:
        return self.q_rows // ROWS

    @property
    def woa_tasks(self) -> int:
        return self.o_rows // WOA_ROWS

    @property
    def wob_tasks(self) -> int:
        return HIDDEN // ROWS  # 320


WQKV_TASKS = QKV_ROWS // ROWS  # 112
WQKV_KPARTS = 2  # X8's K halves (a flag each); an LDS window of the wqkv GEMV


def wqkv_order(s):
    """Return SGLang's wqkv_a K order at width s as (chains, halves, sum order)."""
    if s <= 32:
        w = 16 if s <= 4 else 8
        return w, False, tuple(range(w))
    assert s <= 64
    return 5, True, (0, 4, 1, 2, 3)


def wqkv_split(s, own):
    """Whether K1 runs each wqkv row tile's chains on two CTAs: SGLang's order of an even
    chain count, and room past their 224 of 256 CTAs for the norms, gates, qkv and key table."""
    waves, halves, _ = wqkv_order(s)
    return not halves and waves % 2 == 0 and 2 * WQKV_TASKS + 4 * own < 256


def token_tiles(s):
    return [(t0, min(TILE, s - t0)) for t0 in range(0, s, TILE)]


def tile_rows(s):
    return min(s, TILE)


def byte_layout(items, start=0, align=256):
    out, off = {}, start
    for name, nbytes in items:
        off = round_up(off, align)
        out[name] = (off, nbytes)
        off += nbytes
    return out


def front_scratch(s: int, d: Dims) -> dict:
    """Return K1's scratch regions -> (byte offset, bytes)."""
    return byte_layout(
        [
            ("x8", s * HIDDEN),  # e4m3 words (S > 16: quantized once, shared)
            ("x8s", s * HIDDEN // 32 * 4),  # an i32 code a group
            ("xrdy", WQKV_KPARTS * s * PAIR),  # a flag a (token, K half)
            ("qkvp", WQKV_KPARTS * s * QKV_ROWS * PAIR),
            # tagged words: e4m3 words, then an i32 code a group
            ("qx8", s * Q_RANK // 4 * PAIR),
            ("qx8s", s * Q_RANK // 32 * PAIR),
            # ``MonoBuild.sx8``: the slices' X8 rows as tagged words, then their codes
            ("x8p", s * HIDDEN // 4 * PAIR),
            ("x8sp", s * HIDDEN // 32 * PAIR),
            # an index source's ``index_query``: bf16 IQ, a flag a (token tile, 16-column task)
            ("iq", s * 4096 * 2),
            ("iqrdy", cdiv(s, 16) * 256 * PAIR),
        ]
    )


def back_scratch(s: int, d: Dims, start: int = 0) -> dict:
    """Return K2's scratch regions past ``start`` -> (byte offset, bytes)."""
    nchunk = cdiv(KEYS, chunk_keys(d, s))
    return byte_layout(
        [
            # bf16 partials (sized for a tagged word of two each), then the (max, sum) f32
            # (sized for two tagged words)
            ("part", s * nchunk * d.heads * HEAD_DIM // 2 * PAIR),
            ("pstat", s * nchunk * d.heads * 2 * PAIR),
            ("srdy", s * nchunk * PAIR),
            # the attention output's MXFP8 as tagged words (ROCm/ATOM's XO), then its codes
            ("xo8", s * d.q_rows // 4 * PAIR),
            ("xo8s", s * d.q_rows // 32 * PAIR),
            # wo_a's MXFP8 output as tagged words (a word of four codes, a scale word)
            ("x8b", s * d.o_rows // 4 * PAIR),
            ("x8bs", s * d.o_rows // 32 * PAIR),
        ],
        start=start,
    )
