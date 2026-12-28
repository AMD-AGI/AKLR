# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator import DistReference, Reference, SNRCriterion, ToleranceCriterion
from aklr.core.operator.criteria import BF16_SNR, EqualCriterion
from aklr.core.operator.reference import Correctness

BLOCK = 128  # tokens of a block
D = 128  # columns of a head
KEPT = 16  # blocks a row attends to
CODES = BLOCK * D // 2  # bytes of a head's codes in a block
SCALES = BLOCK * D // 16  # bytes of their scales
GROUP = 32  # the columns an MXFP8 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)
E4M3_MAX = 448.0
E4M3_MAX_BYTE = 0x7E  # its byte
E2M1_MAX = 6.0
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the magnitude of the low 3 bits of a code
# The scores of two blocks tie within this share of the row's largest: the sum of 128 products the FP8 dot
# instructions make is up to 2 ** -14 of it off.
TIE = 2.0**-12
MOVED_BYTES = 256  # of a cache, that a reciprocal square root rounded another way may change


class MiniMaxM3Nvfp4IndexTopkReference(Reference):
    """The scores a request at a time in float64."""

    # of ties: check says which blocks are right
    criteria = {"topk_ids": {torch.int32: EqualCriterion()}}

    def run(
        self,
        index_q: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_len: int,
        init_blocks: int,
        local_blocks: int,
    ) -> torch.Tensor:
        scores = _scores(
            index_q, index_cache, index_block_table, seq_lens, query_len, init_blocks, local_blocks
        )
        return _picked(scores)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Blocks whose scores tie may be in another order, or one in the other's place."""
        names = (
            "index_q",
            "index_cache",
            "index_block_table",
            "seq_lens",
            "query_len",
            "init_blocks",
            "local_blocks",
        )
        scores = _scores(*(expected[name] for name in names))
        return super().check(actual, expected | {"topk_ids": _as_right(actual, expected, scores)})


class MiniMaxM3Nvfp4IndexTopkCpReference(MiniMaxM3Nvfp4IndexTopkReference, DistReference):
    """MiniMaxM3Nvfp4IndexTopkReference's answer for the rank's own head."""


class MiniMaxM3Nvfp4AttentionFrontReference(Reference):
    """The norms and the rotation in float32, the caches written a row at a time, then the scores."""

    criteria = {
        "q": {torch.bfloat16: BF16_SNR},
        "topk_ids": {torch.int32: EqualCriterion()},
        # check says which bytes may be a code off
        "kv_cache": {torch.uint8: EqualCriterion()},
        "index_cache": {torch.uint8: EqualCriterion()},
    }

    def run(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        index_slot_mapping: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        num_heads: int,
        num_index_heads: int,
        query_len: int,
        init_blocks: int,
        local_blocks: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_heads = kv_cache.shape[1] // 2
        q, k, v, index_q, index_k = (
            qkv.float().unflatten(-1, (-1, D)).split([num_heads, kv_heads, kv_heads, num_index_heads, 1], 1)
        )
        cos, sin = cos_sin_cache[positions].float().unsqueeze(1).chunk(2, dim=-1)
        q = _normed_and_rotated(q, q_norm_weight, cos, sin, eps)
        k = _normed_and_rotated(k, k_norm_weight, cos, sin, eps)
        index_k = _normed_and_rotated(index_k, index_k_norm_weight, cos, sin, eps)
        _put_kv(kv_cache, slot_mapping, _nvfp4(k, k_scale), _nvfp4(v, v_scale))
        _put_index_key(index_cache, index_slot_mapping, _nvfp4(index_k[:, 0], torch.ones_like(k_scale)))
        scores = _scores(
            _index_queries(index_q, index_q_norm_weight, cos, sin, eps),
            index_cache,
            index_block_table,
            seq_lens,
            query_len,
            init_blocks,
            local_blocks,
        )
        return q.to(qkv.dtype), _picked(scores)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The blocks as in vllm.minimax_m3_nvfp4_index_topk@1. A few bytes the call writes to the caches may
        be a code off, where a reciprocal square root rounded another way moves a value over a boundary.
        """
        heads = expected["qkv"].float().unflatten(-1, (-1, D))
        cos, sin = expected["cos_sin_cache"][expected["positions"]].float().unsqueeze(1).chunk(2, dim=-1)
        index_q = heads[:, -1 - expected["num_index_heads"] : -1]
        scores = _scores(
            _index_queries(index_q, expected["index_q_norm_weight"], cos, sin, expected["eps"]),
            expected["index_cache"],
            expected["index_block_table"],
            expected["seq_lens"],
            expected["query_len"],
            expected["init_blocks"],
            expected["local_blocks"],
        )
        right = {"topk_ids": _as_right(actual, expected, scores)}
        for name, written in _written(expected).items():
            if _is_within_a_code(actual[name], expected[name], *written):
                right[name] = actual[name]
        return super().check(actual, expected | right)


@dataclass(frozen=True, kw_only=True)
class WorstRowSNRCriterion(SNRCriterion):
    """The SNR of the row furthest off: over all the rows, one wrong row of many would pass."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        measure = super().measure
        rows = [measure(*pair) for pair in zip(actual, expected, strict=True)]
        return torch.tensor(rows).min().item()  # NaN if any is


class MiniMaxM3Nvfp4SparseDecodeReference(Reference):
    """The attention a row at a time in float32, rounded to bf16 and then to MXFP8."""

    # out_q by the values it stands for: a row is 32 dB or more
    criteria = {
        "out_q": {torch.float32: WorstRowSNRCriterion(min_db=25)},
        "out_scale": {torch.uint8: ToleranceCriterion(atol=1, rtol=0)},
    }

    def run(
        self,
        q: torch.Tensor,
        topk_ids: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        query_len: int,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, kv_heads = q.shape[0], topk_ids.shape[0]
        out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        token = torch.arange(BLOCK, device=q.device)
        for row in range(rows):
            request = row // query_len
            position = int(seq_lens[request]) - query_len + row % query_len
            for head, queries in enumerate(q[row].float().chunk(kv_heads)):
                blocks = topk_ids[head, row]
                blocks = blocks[(blocks >= 0) & (blocks * BLOCK <= position)].long()
                if not len(blocks):
                    continue
                held = kv_cache[block_table[request, blocks].long()].flatten(1)
                keys = _cached_keys(held, kv_heads, head).flatten(0, 1) * k_scale
                values = _cached_values(held, kv_heads, head).flatten(0, 1) * v_scale
                hidden = (blocks[:, None] * BLOCK + token).flatten() > position
                scores = (queries @ keys.T * sm_scale).masked_fill(hidden, -torch.inf)
                share = q.shape[1] // kv_heads
                out[row, head * share : (head + 1) * share] = scores.softmax(-1) @ values
        return _mxfp8(out.flatten(1).to(q.dtype).float())

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """out_q is judged by the values it stands for with out_scale: a group whose largest value is where
        the scale goes up may have the next scale, and its codes with it.
        """
        return super().check(
            actual | {"out_q": _mxfp8_values(actual["out_q"], actual["out_scale"])},
            expected | {"out_q": _mxfp8_values(expected["out_q"], expected["out_scale"])},
        )


def _scores(
    index_q: torch.Tensor,
    index_cache: torch.Tensor,
    index_block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_len: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor:
    """The float32 scores [index heads, rows, the longest request's blocks], inf and the largest float for the
    blocks every row picks, -inf for those a row does not see.
    """
    rows, heads = index_q.shape[:2]
    lengths = seq_lens.tolist()
    most = max(1, -(-max(lengths) // BLOCK))
    scores = torch.full((heads, rows, most), -torch.inf, device=index_q.device)
    queries = index_q.double()
    for request, length in enumerate(lengths):
        blocks = -(-length // BLOCK)
        if not blocks:
            continue
        held = index_cache[index_block_table[request, :blocks].long()].flatten(1)
        keys = _values(held[:, :CODES], held[:, CODES:].unflatten(-1, (BLOCK, 8))).double().flatten(0, 1)
        for row in range(request * query_len, (request + 1) * query_len):
            seen = length - query_len + row % query_len + 1
            if seen <= 0:
                continue
            dots = (queries[row] @ keys.T).float()
            dots[:, seen:] = -torch.inf
            last = -(-seen // BLOCK)
            row_scores = dots.unflatten(-1, (blocks, BLOCK)).amax(-1)[:, :last]
            row_scores[:, :init_blocks] = torch.inf
            row_scores[:, max(last - local_blocks, 0) :] = torch.finfo(torch.float32).max
            scores[:, row, :last] = row_scores
    return scores


def _picked(scores: torch.Tensor) -> torch.Tensor:
    """Each row's 16 blocks of the highest scores, a tie to the later block, -1 past the blocks it sees."""
    last = scores.shape[-1] - 1
    ordered = scores.flip(-1).sort(dim=-1, descending=True, stable=True)
    blocks = (last - ordered.indices).where(ordered.values > -torch.inf, -1)[..., :KEPT]
    return torch.nn.functional.pad(blocks, (0, KEPT - blocks.shape[-1]), value=-1).int()


def _as_right(actual: dict[str, Any], expected: dict[str, Any], scores: torch.Tensor) -> torch.Tensor:
    """The kernel's blocks where each scores as the reference's in its place does, else the reference's."""
    mine, right = actual["topk_ids"], expected["topk_ids"]
    if (mine.shape, mine.dtype) != (right.shape, right.dtype) or not torch.equal(mine < 0, right < 0):
        return right
    ordered = mine.sort(-1).values
    if (mine >= scores.shape[-1]).any() or ((ordered.diff(dim=-1) == 0) & (ordered[..., 1:] >= 0)).any():
        return right
    largest = scores.where(scores.abs() < 1e29, 0).abs().amax(-1, keepdim=True)
    picked = right >= 0
    gap = scores.gather(-1, mine.clamp(min=0).long()) - scores.gather(-1, right.clamp(min=0).long())
    # inf - inf, of a block every row picks in its place, is no gap
    is_tie = (gap.abs() <= TIE * largest) | (mine == right) | ~picked
    return mine if is_tie.all() else right


def _values(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The float32 values [blocks, tokens, columns] of NVFP4: codes [blocks, bytes], a token after another,
    the even column in the low half of a byte, and e4m3 scales [blocks, tokens, groups].
    """
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(len(codes), BLOCK, D)
    return _of_codes(nibbles, scales)


def _of_codes(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    magnitude = torch.tensor(E2M1, device=codes.device)[(codes & 7).long()]
    scale = scales.contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    values = magnitude.where(codes < 8, -magnitude) * scale
    return values.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _cached_keys(held: torch.Tensor, kv_heads: int, head: int) -> torch.Tensor:
    """A head's keys [blocks, tokens, columns] of KV blocks of bytes."""
    scales = held[:, kv_heads * CODES + head * SCALES :][:, :SCALES]
    return _values(held[:, head * CODES :][:, :CODES], scales[:, _key_scale_offsets(held.device)])


def _cached_values(held: torch.Tensor, kv_heads: int, head: int) -> torch.Tensor:
    """A head's values, likewise: 8 tokens are 4 bytes a column, a half of a byte each."""
    held = held[:, kv_heads * (CODES + SCALES) :]
    codes = held[:, head * CODES :][:, :CODES].view(-1, BLOCK // 8, D, 4)
    codes = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2)  # [blocks, eights, columns, 8]
    scales = held[:, kv_heads * CODES + head * SCALES :][:, :SCALES].view(-1, D // 16, BLOCK)
    return _of_codes(codes.transpose(-1, -2).flatten(1, 2), scales.transpose(-1, -2))


def _key_scale_offsets(device: torch.device) -> torch.Tensor:
    """[tokens, groups]: where a key's scales are among its head's."""
    token = torch.arange(BLOCK, device=device)[:, None]
    group = torch.arange(D // 16, device=device)[None]
    lane = token % 32
    column = lane // 8 * 4 + lane % 4
    return (((token // 32 * 4 + group // 2) * 16 + column) * 2 + lane % 8 // 4) * 2 + group % 2


def _put_kv(
    cache: torch.Tensor,
    slots: torch.Tensor,
    keys: tuple[torch.Tensor, torch.Tensor],
    values: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Writes the codes [rows, heads, columns] and scales [rows, heads, groups] of each row to its slot."""
    kv_heads = keys[0].shape[1]
    for row, slot in enumerate(slots.tolist()):
        if slot >= 0:
            block = cache[slot // BLOCK].view(-1)
            for head in range(kv_heads):
                _put_key(block, kv_heads, head, slot % BLOCK, keys[0][row, head], keys[1][row, head])
                _put_value(block, kv_heads, head, slot % BLOCK, values[0][row, head], values[1][row, head])


def _put_index_key(cache: torch.Tensor, slots: torch.Tensor, keys: tuple[torch.Tensor, torch.Tensor]) -> None:
    """Likewise, of the index's one head: codes [rows, columns] and scales [rows, groups]."""
    codes, scales = keys
    for row, slot in enumerate(slots.tolist()):
        if slot >= 0:
            block, token = cache[slot // BLOCK].view(-1), slot % BLOCK
            block[64 * token : 64 * (token + 1)] = codes[row, 0::2] | codes[row, 1::2] << 4
            block[CODES + 8 * token : CODES + 8 * (token + 1)] = scales[row]


def _written(call: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """For each cache, the bits of its bytes the call writes codes to, and those it writes scales to."""
    kv_cache, index_cache = call["kv_cache"], call["index_cache"]
    rows, kv_heads = len(call["slot_mapping"]), kv_cache.shape[1] // 2

    def ones(is_code: bool, *heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        codes = kv_cache.new_full((rows, *heads, D), 0xF if is_code else 0)
        return codes, kv_cache.new_full((rows, *heads, D // 16), 0 if is_code else 0xFF)

    kv, index = [], []
    for is_code in (True, False):
        kv.append(torch.zeros_like(kv_cache))
        _put_kv(kv[-1], call["slot_mapping"], ones(is_code, kv_heads), ones(is_code, kv_heads))
        index.append(torch.zeros_like(index_cache))
        _put_index_key(index[-1], call["index_slot_mapping"], ones(is_code))
    return {"kv_cache": (kv[0], kv[1]), "index_cache": (index[0], index[1])}


def _put_key(
    block: torch.Tensor, kv_heads: int, head: int, token: int, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    start = head * CODES + 64 * token
    block[start : start + 64] = codes[0::2] | codes[1::2] << 4
    block[kv_heads * CODES + head * SCALES + _key_scale_offsets(block.device)[token]] = scales


def _put_value(
    block: torch.Tensor, kv_heads: int, head: int, token: int, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    side = block[kv_heads * (CODES + SCALES) :]
    held = side[head * CODES :][:CODES].view(BLOCK // 8, D, 4)[token // 8, :, token % 8 // 2]
    held.copy_(held & 0x0F | codes << 4 if token % 2 else held & 0xF0 | codes)
    side[kv_heads * CODES + head * SCALES :][:SCALES].view(D // 16, BLOCK)[:, token] = scales


def _normed_and_rotated(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """[rows, heads, columns] in float32, rounded to bf16."""
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    half = cos.shape[-1]
    first, second, rest = x.split([half, half, x.shape[-1] - 2 * half], dim=-1)
    turned = torch.cat([first * cos - second * sin, second * cos + first * sin, rest], dim=-1)
    return turned.to(torch.bfloat16).float()


def _index_queries(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    turned = _normed_and_rotated(x, weight, cos, sin, eps)
    return turned.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)


def _nvfp4(x: torch.Tensor, cache_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The e2m1 codes [..., columns], a byte each, and the e4m3 scales [..., groups] of float32 rows."""
    groups = x.unflatten(-1, (-1, 16))
    scale = (groups.abs().amax(-1) / E2M1_MAX / cache_scale).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    inverse = (1.0 / (cache_scale * scale.float())).where(scale.float() != 0, 0.0)
    scaled = (groups * inverse.unsqueeze(-1)).clamp(-E2M1_MAX, E2M1_MAX).flatten(-2)
    magnitude = scaled.abs()
    # e2m1's steps: 0.5 below 2, 1 below 4, 2 above; torch.round takes a half to the even, the even code's
    code = torch.where(
        magnitude < 2,
        (magnitude * 2).round(),
        torch.where(magnitude < 4, magnitude.round() + 2, (magnitude / 2).round() + 4),
    )
    return (code + 8 * (scaled < 0)).to(torch.uint8), scale.view(torch.uint8)


def _is_within_a_code(
    actual: torch.Tensor, expected: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> bool:
    """Whether at most MOVED_BYTES bytes differ, each only in the bits of codes or scales, by one code in
    either half or by one scale.
    """
    if actual.shape != expected.shape:
        return False
    differ = actual != expected
    if int(differ.sum()) > MOVED_BYTES:
        return False
    mine, right = actual[differ].int(), expected[differ].int()
    if ((mine ^ right) & ~(codes[differ] | scales[differ]).int()).any():
        return False
    halves = ((_ordered(mine >> shift & 0xF) - _ordered(right >> shift & 0xF)).abs() for shift in (0, 4))
    is_next_code = torch.stack([gap <= 1 for gap in halves]).all(0)
    is_next_scale = ((mine - right).abs() <= 1) & (mine <= E4M3_MAX_BYTE)
    return bool(is_next_scale.where(scales[differ] > 0, is_next_code).all())


def _ordered(code: torch.Tensor) -> torch.Tensor:
    """e2m1 codes as integers in the order of their values, both zeros 0."""
    return code.where(code < 8, 8 - code)


def _mxfp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 rows in MXFP8 as vLLM quantizes them: the scale of 32 columns is 2 ** (e - 8), 2 ** e their
    largest magnitude rounded up from 1.75 * 2 ** e, else down, as an e8m0 byte e - 8 + 127.
    """
    groups = rows.unflatten(-1, (-1, GROUP))
    largest = groups.abs().amax(-1)
    mantissa, exponent = torch.frexp(largest)  # mantissa in [0.5, 1)
    exponent = exponent - 1 + (mantissa >= 0.875).int()
    scale = (exponent - 8 + E8M0_BIAS).clamp(0, 254).where(largest > 0, 0)
    codes = torch.ldexp(groups, (E8M0_BIAS - scale).unsqueeze(-1)).flatten(-2)
    return codes.to(torch.float8_e4m3fn), scale.to(torch.uint8)


def _mxfp8_values(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values of MXFP8 rows, 2 ** (scale - 127) the scale of 32 columns. Codes of another dtype
    than e4m3 come back in float64, which no criterion here takes.
    """
    if codes.dtype != torch.float8_e4m3fn:
        return codes.double()
    groups = codes.float().unflatten(-1, (-1, GROUP))
    return torch.ldexp(groups, scale.int().unsqueeze(-1) - E8M0_BIAS).flatten(-2)
