# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of Qwen3.8-Flash-Next's decoder layers, and the constants their baseline, initializer and
operators share. A layer is a mix of the streams, its attention (gdn or qsa), the write-back, another mix, the
experts (moe) and the last write-back (layer).
"""

from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import EqualCriterion, Reference, SNRCriterion
from aklr.core.operator.reference import Correctness

EPS = 1e-6  # every norm's
STREAMS = 4  # residual streams (hc_count)
VERIFY_ROWS = 4  # rows of a request in a step that selects: the token and its 3 drafts
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
MROPE_SECTION = (11, 11, 10)  # of the rotary frequencies, by the axis of the position; interleaved
BLOCK_TOKENS, TOP_BLOCKS = 4, 512  # tokens a block of the index, and the blocks a row attends
SCALING = 1 / 16  # the attention's: 256 ** -0.5
ROUTED = 10  # routed experts a row
MX_GROUP = 32  # the values of a row an MXFP4 scale is for
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # e2m1's magnitudes by code; a code's bit 3 is its sign
KEPT_WIDTH = 640  # an expert's intermediate size; past it the 768 sglang may store are padding


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def mixed(c: dict[str, Any], block: str, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(the block's input, the gates [rows, 4] its output is written back with), block "attn" or "mlp", in
    fp32. sglang rounds the normalized streams to bf16 on the way and a kernel at a point of its own; here
    nothing is.
    """
    normed = streams.unflatten(1, (STREAMS, -1))
    normed = normed * (normed.square().mean(-1, keepdim=True) + EPS).rsqrt()
    normed = normed.flatten(1) * (1 + c[f"{block}_norm_weight"].float())
    low = torch.nn.functional.silu(normed @ c[f"{block}_down_weight"].float().T / STREAMS)
    gated = torch.sigmoid(low @ c[f"{block}_up_weight"].float().T) * normed
    gates = 2 * torch.sigmoid(normed @ c[f"{block}_inject_weight"].float().T / STREAMS)
    return gated.unflatten(1, (STREAMS, -1)).mean(1), gates


def written_back(streams: torch.Tensor, gates: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    return streams + (output[:, None] * gates[:, :, None]).flatten(1)


def unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [n, k] row by row, of one held as aiter's shuffle_weight leaves it: in tiles of 16 x 16, a
    row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    return weight.reshape(n // TILE, k // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(n, k)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in bf16, of x [rows, k] taken in fp8 at a scale a row and an fp8 weight [n, k], row by
    row, at a scale a row [n, 1].
    """
    # In fp64 first: torch divides an fp32 tensor by a number as a product with its inverse, a bit off
    # triton's quotient, and a code half way between two then falls on the other side.
    largest = x.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    scale = (largest.double() / FP8_MAX).float()
    codes = (x * scale.reciprocal()).to(FP8).double()
    return bf16(codes @ weight.double().T * scale.double() * weight_scale.double().T)


def gdn(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """The gated delta net on the mixed input, in fp64 but where sglang rounds, a token of every request at a
    time. The output of padding is 0.
    """
    channels, history = c["conv_state"].shape[1:]
    v_heads, value_dim, key_dim = c["ssm_state"].shape[1:]
    requests, tokens = len(c["cache_indices"]), c["ssm_window"].shape[1]
    qkvz = fp8_linear(x, unshuffled(c["qkvz_weight"]), c["qkvz_scale"])
    b, a = fp8_linear(x, c["ba_weight"], c["ba_scale"]).double().unflatten(0, (requests, tokens)).chunk(2, -1)

    live = (c["cache_indices"] >= 0).nonzero().flatten()
    slots, lines = c["cache_indices"][live].long(), c["window_indices"][live].long()
    projected = qkvz[:, :channels].unflatten(0, (requests, tokens))[live].transpose(1, 2)
    seen = torch.cat((c["conv_state"][slots].float(), projected), dim=2)  # [requests, channels, tokens]
    c["conv_window"][lines] = seen[..., 1:].to(torch.bfloat16)
    convolved = (seen.unfold(2, history + 1, 1) * c["conv_weight"][:, None].float()).sum(-1)
    convolved = bf16(torch.nn.functional.silu(convolved)).double().transpose(1, 2)
    qk_width = (channels - v_heads * value_dim) // 2
    q, k, v = convolved.split((qk_width, qk_width, v_heads * value_dim), dim=-1)
    q, k = _of_value_heads(q, v_heads, key_dim), _of_value_heads(k, v_heads, key_dim)
    v = v.unflatten(-1, (v_heads, value_dim))
    g = -torch.exp(c["a_log"].double()) * torch.nn.functional.softplus(a[live] + c["dt_bias"].double())
    beta = b[live].sigmoid()

    core = torch.zeros(requests, tokens, v_heads, value_dim, dtype=torch.float64)
    state = c["ssm_state"][slots].double()
    for t in range(tokens):
        state = state * torch.exp(g[:, t])[..., None, None]
        d = beta[:, t, :, None] * (v[:, t] - (state @ k[:, t, ..., None])[..., 0])
        state = state + d[..., None] * k[:, t, :, None]
        c["ssm_window"][lines, t] = state.to(c["ssm_window"].dtype)
        core[live, t] = bf16((state @ q[:, t, ..., None])[..., 0] * key_dim**-0.5).double()
    core = core.flatten(0, 1)
    z = qkvz[:, channels:].double().sigmoid().view_as(core)
    normed = core * (core.square().mean(-1, keepdim=True) + EPS).rsqrt() * c["head_norm_weight"].double()
    return fp8_linear(bf16(normed * z).flatten(1), unshuffled(c["o_weight"]), c["o_scale"])


def _of_value_heads(x: torch.Tensor, v_heads: int, width: int) -> torch.Tensor:
    """The queries or keys [..., heads * width] over their l2 norms, each value head's own: [..., v_heads,
    width].
    """
    x = x.unflatten(-1, (-1, width))
    x = x * (x.square().sum(-1, keepdim=True) + EPS).rsqrt()
    return x.repeat_interleave(v_heads // x.shape[-2], dim=-2)


def qsa(c: dict[str, Any], x: torch.Tensor, blocks: torch.Tensor | None) -> torch.Tensor:
    """The sparse attention on the mixed input, over the blocks each row attends or, None, over the layer's
    token_indices, in fp32, rounded where sglang rounds: to bf16 after each linear, each norm, each rotation,
    the attention and its product with the gate. The rows' keys and values are written first.
    """
    kv_heads, head = c["key_cache"].shape[1:]
    projected = fp8_linear(x, unshuffled(c["qkv_weight"]), c["qkv_scale"])
    of_kv = kv_heads * head
    query_gate, key, value = projected.split((projected.shape[1] - 2 * of_kv, of_kv, of_kv), dim=1)
    query, gate = query_gate.reshape(len(x), -1, 2, head).unbind(2)
    rotation = _rotation(c["positions"].T, c["cos_sin_cache"])
    query = _rotated(_normalized(query, c["q_norm_weight"]), *rotation, _exact)
    key = _rotated(_normalized(key.unflatten(1, (kv_heads, head)), c["k_norm_weight"]), *rotation, _exact)
    live = _live_rows(c)
    slots = c["out_cache_loc"][live]
    c["key_cache"][slots] = key[live].to(c["key_cache"].dtype)
    c["value_cache"][slots] = value[live].unflatten(1, (kv_heads, head)).to(c["value_cache"].dtype)

    length = c["sequence_lengths"].long()[:, None]
    tokens = c["token_indices"].long() if blocks is None else _tokens_of(blocks.long(), length)
    attended = (tokens >= 0) & (tokens < length)
    slots = c["req_to_token"][c["row_requests"].long()[:, None], tokens * attended].long() * attended
    groups = query.unflatten(1, (kv_heads, -1))  # the query heads of a KV head
    scores = torch.einsum("rghd,rtgd->rght", groups, c["key_cache"][slots].float()) * SCALING
    weights = scores.masked_fill(~attended[:, None, None], -torch.inf).softmax(-1)
    out = bf16(torch.einsum("rght,rtgd->rghd", weights, c["value_cache"][slots].float())).flatten(1, 2)
    return fp8_linear(bf16(out * gate.sigmoid()).flatten(1), unshuffled(c["o_weight"]), c["o_scale"])


def _live_rows(c: dict[str, Any]) -> torch.Tensor:
    """Which rows of a sparse attention layer's step are a request's, not a graph's padding."""
    return c["out_cache_loc"] != 0


def _tokens_of(blocks: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """The tokens of the rows' blocks [rows, 512], then those of the last, incomplete block of contexts of
    length [rows, 1]: -1 or one past the context where there is none.
    """
    of_a_block = torch.arange(BLOCK_TOKENS)
    selected = torch.where(blocks[:, :, None] >= 0, blocks[:, :, None] * BLOCK_TOKENS + of_a_block, -1)
    return torch.cat((selected.flatten(1), length // BLOCK_TOKENS * BLOCK_TOKENS + of_a_block[:-1]), dim=1)


def index_query(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """The rows' index queries [rows, 4, 128], in fp32, after their index keys are written: each as projected
    to the ring, then of each block a row completes the mean of its tokens', normalized and rotated, to the
    index. sglang's rotations round the cosines, the sines and each product to bf16 here.
    """
    width = c["index_keys"].shape[-1]
    projected = fp8_linear(x, unshuffled(c["index_qk_weight"]), c["index_qk_scale"]).unflatten(1, (-1, width))
    live = _live_rows(c)
    waiting = c["index_ring_slots"][live]
    c["index_ring"][waiting] = projected[live, -1:].to(torch.bfloat16)
    c["index_ring_positions"][waiting] = c["positions"].T[live]
    completed = c["index_write_slots"] != 0
    group = c["index_group_slots"][completed].long()
    key = _normalized(bf16(c["index_ring"][group].float().mean(1)), c["index_k_norm_weight"])
    key = _rotated(key, *_rotation(c["index_ring_positions"][group[:, 0]], c["cos_sin_cache"]), bf16)
    c["index_keys"].flatten(0, 1)[c["index_write_slots"][completed].long()] = key.to(torch.bfloat16)
    query = _normalized(projected[:, :-1], c["index_q_norm_weight"])
    return _rotated(query, *_rotation(c["positions"].T, c["cos_sin_cache"]), bf16)


def context_blocks(c: dict[str, Any], row: int) -> torch.Tensor:
    """The places among the index's keys, all its pages' in order, of the whole blocks of a row's context."""
    page = c["index_keys"].shape[1]
    block = torch.arange(int(c["block_counts"][row]))
    return c["page_table"][row][block // page].long() * page + block % page


def block_scores(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """What blocks of the keys [blocks, 128] score by a row's query [4, 128]."""
    return (query @ keys.T).relu().sum(0)


def top_blocks(c: dict[str, Any], query: torch.Tensor) -> torch.Tensor:
    """Each row's 512 blocks of the highest scores, the lower block first among equals, then -1."""
    keys = c["index_keys"].flatten(0, 2)
    blocks = torch.full((len(query), TOP_BLOCKS), -1, dtype=torch.int32)
    for row in range(len(query)):
        scores = block_scores(query[row], keys[context_blocks(c, row)].float())
        taken = scores.sort(descending=True, stable=True).indices[:TOP_BLOCKS]
        blocks[row, : len(taken)] = taken.int()
    return blocks


def _normalized(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return bf16(x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * (weight.float() + 1))


def _rotation(positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines and sines [rows, 1, frequencies] of rows at positions [rows, 3]: frequency i goes by the
    height where i % 3 is 1 and by the width where it is 2, for as long as the axis has frequencies left, else
    by the time.
    """
    frequency = torch.arange(cos_sin_cache.shape[1] // 2)
    axis = torch.zeros_like(frequency)
    for which in (1, 2):
        axis[(frequency % 3 == which) & (frequency < 3 * MROPE_SECTION[which])] = which
    of = positions[:, axis]
    return cos_sin_cache[of, frequency][:, None], cos_sin_cache[of, frequency + len(frequency)][:, None]


def _exact(x: torch.Tensor) -> torch.Tensor:
    return x


def _rotated(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, each: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """x [rows, heads, d] rotated on its first values, NeoX: value i with value i + half. each rounds cos, sin
    and the products, or does not.
    """
    half = cos.shape[-1]
    a, b, rest = x.split((half, half, x.shape[-1] - 2 * half), dim=-1)
    cos, sin = each(cos), each(sin)
    first, second = each(a * cos) - each(b * sin), each(b * cos) + each(a * sin)
    return torch.cat((bf16(first), bf16(second), rest), dim=-1)


def moe(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """The experts on the mixed input, in fp32 but where sglang rounds: a row's experts and their weights are
    routes'; an expert is down(silu(gate(x)) * up(x)) of its MXFP4 weights, each of its two linears taking its
    input as aiter quantizes it (mxfp4). What an expert is padded with is left out, as sglang has aiter leave
    it out: with padding silu(gate(x)) * up(x) is rounded to bf16 before it is quantized and without it is
    not, as aiter's kernels for each of the two do.
    """
    padded = c["w13_weight"].shape[1] // 2 > KEPT_WIDTH
    ids, weights = routes(c, x)
    output = torch.zeros_like(x)
    for expert in ids.unique().tolist():
        rows, at = (ids == expert).nonzero(as_tuple=True)
        gate_up = _mxfp4_values(c["w13_weight"][expert], c["w13_scale"][expert])
        gate, up = (mxfp4(x[rows]) @ gate_up.T).chunk(2, dim=-1)
        product = (torch.nn.functional.silu(gate) * up)[:, :KEPT_WIDTH]
        down = _mxfp4_values(c["w2_weight"][expert], c["w2_scale"][expert])[:, :KEPT_WIDTH]
        value = mxfp4(bf16(product) if padded else product) @ down.T
        output.index_add_(0, rows, weights[rows, at, None] * value)
    return bf16(output)


def routes(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's experts [rows, 11] and their weights: first the 10 of the largest logits in bf16, the lower
    index first among equals, weighed by the softmax of these; then the shared expert, the slot after the
    routed ones, weighed by the sigmoid of its own logit.
    """
    logits = bf16(x @ c["gate_weight"].float().T)
    ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :ROUTED]
    weights = logits.gather(-1, ids).softmax(dim=-1)
    shared_weight = (x @ c["shared_expert_gate_weight"].float().T).sigmoid()
    shared = torch.full_like(ids[:, :1], logits.shape[1])
    return torch.cat((ids, shared), dim=-1), torch.cat((weights, shared_weight), dim=-1)


def _mxfp4_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An expert's MXFP4 weight [n, k] in fp32, of its bytes [n, k / 2] and scale bytes as sglang holds them
    for aiter: two codes a byte, the lower four bits first, in shuffle_weight's tiles; a scale 2 ** (byte -
    127) per 32 values of a row, in e8m0_shuffle's order, the columns rounded up to 8.
    """
    n, row_bytes = weight.shape
    packed = unshuffled(weight)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(FP4_VALUES + tuple(-value for value in FP4_VALUES))[codes]
    groups = scale.shape[1]
    scale = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(n, groups)
    scale = scale[:, : 2 * row_bytes // MX_GROUP]
    return values * torch.exp2(scale.float() - 127).repeat_interleave(MX_GROUP, dim=1)


def mxfp4(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes an MXFP4 linear's input: each 32 columns of a row at a scale of a power of two,
    the least no smaller than their largest magnitude / 6, the values rounded to e2m1's, to even at a tie. The
    checkpoint names another rule for the scale, which sglang does not read.
    """
    groups = x.unflatten(-1, (-1, MX_GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / 6)
    scale = torch.exp2(exponent - (mantissa == 0.5).int())  # 2 ** ceil(log2(amax / 6)); 1 for a group of 0s
    magnitude = groups.abs() / scale
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return (torch.round(magnitude / step) * step * scale).copysign(groups).flatten(-2)


def layer(c: dict[str, Any], attention: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """layer_out, of the layer whose attention on its mixed input attention computes; what a block takes in
    and the streams are bf16.
    """
    streams = c["hidden_states"].float()
    x, gates = mixed(c, "attn", streams)
    streams = bf16(written_back(streams, gates, attention(bf16(x))))
    x, gates = mixed(c, "mlp", streams)
    return written_back(streams, gates, moe(c, bf16(x))).to(torch.bfloat16)


# sglang's own code, on 24 to 72 steps of each kind of workload the initializer makes, is from the reference
# in what a layer adds 30 dB or more, mostly 33 to 40, and with an fp8 KV cache and a context of a few tokens
# 28, most of it from the output projection's fp8 input; a layer with the 11th expert for the 10th or with
# experts on unquantized inputs is 26 at the most
ADDED = SNRCriterion(min_db=27)
# and in what it writes 41 or more in bf16 and fp32, past the first mix and an fp8 linear, 31 or more in fp8
WRITTEN = SNRCriterion(min_db=40)
WRITTEN_FP8 = SNRCriterion(min_db=28)


class _LayerReference(Reference):
    """What the three kinds are judged by. layer_out is held to an SNR of what the layer adds to the streams,
    layer_out - hidden_states: the streams are handed through as they are, and with them in the measure an
    error reads the smaller the larger they are. The rows of a graph's padding are not judged. Of a pool only
    what the step writes is measured, and the rest has to hold what it held.
    """

    # of layer_out - hidden_states, in fp32 (check); under bf16 for a layer_out that is not as defined, which
    # check leaves as it is, to be told wrong by its shape or dtype
    criteria = {"layer_out": {torch.float32: ADDED, torch.bfloat16: ADDED}}

    def _live(self, c: dict[str, Any]) -> torch.Tensor:
        """Which rows are a request's, not a graph's padding."""
        raise NotImplementedError

    def _written(self, c: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Of each pool the step writes, the places it is judged at and those anything may stand at."""
        raise NotImplementedError

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but by the class's rules."""
        live, written = self._live(expected), self._written(expected)
        failures = {}
        for name, (judged, free) in written.items():
            kept = torch.ones(len(expected[name]), dtype=torch.bool)
            kept[judged] = kept[free] = False
            if not torch.equal(actual[name][kept], expected[name][kept]):
                failures[name] = "written where the step does not write"

        def measured(values: dict[str, Any]) -> dict[str, Any]:
            at = {name: values[name][judged] for name, (judged, _) in written.items()}
            out, streams = values["layer_out"], expected["hidden_states"]
            if (out.shape, out.dtype, out.device) == (streams.shape, streams.dtype, streams.device):
                out = out[live].float() - streams[live].float()
            return values | at | {"layer_out": out}

        found = super().check(measured(actual), measured(expected))
        return Correctness(metrics=found.metrics, failures=failures | found.failures)


class Qwen38GdnLayerReference(_LayerReference):
    """Of a GDN layer (gdn)."""

    criteria = _LayerReference.criteria | {
        "conv_state": {torch.bfloat16: EqualCriterion()},  # by check's rule, of the slots not the step's
        "conv_window": {torch.bfloat16: WRITTEN},
        "ssm_window": {torch.float32: WRITTEN, torch.bfloat16: WRITTEN},
    }

    def run(self, **c: Any) -> torch.Tensor:
        return layer(c, lambda x: gdn(c, x))

    def _live(self, c: dict[str, Any]) -> torch.Tensor:
        return (c["cache_indices"] >= 0).repeat_interleave(c["ssm_window"].shape[1])

    def _written(self, c: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        live, lines = c["cache_indices"] >= 0, c["window_indices"].long()
        return {
            "conv_state": (lines[:0], c["cache_indices"][live].long()),
            "conv_window": (lines[live], lines[~live]),
            "ssm_window": (lines[live], lines[~live]),
        }


class Qwen38QsaLayerReference(_LayerReference):
    """Of a sparse attention layer on a selection it is given (qsa)."""

    criteria = _LayerReference.criteria | {
        "key_cache": {torch.bfloat16: WRITTEN, FP8: WRITTEN_FP8},
        "value_cache": {torch.bfloat16: WRITTEN, FP8: WRITTEN_FP8},
    }

    def run(self, **c: Any) -> Any:
        return layer(c, lambda x: qsa(c, x, None))

    def _live(self, c: dict[str, Any]) -> torch.Tensor:
        return _live_rows(c)

    def _written(self, c: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        # slot 0 is nobody's: a graph's padding writes there
        written = (c["out_cache_loc"][_live_rows(c)], torch.zeros(1, dtype=torch.int64))
        return {"key_cache": written, "value_cache": written}


class Qwen38QsaIndexLayerReference(Qwen38QsaLayerReference):
    """Of a sparse attention layer that selects its blocks (index_query, top_blocks), then attends them. The
    blocks of a row are judged as a set: any order, before any -1.
    """

    criteria = Qwen38QsaLayerReference.criteria | {
        "blocks": {torch.int32: EqualCriterion()},
        "index_ring": {torch.bfloat16: WRITTEN},
        "index_ring_positions": {torch.int64: EqualCriterion()},
        "index_keys": {torch.bfloat16: WRITTEN},
    }

    def run(self, **c: Any) -> tuple[torch.Tensor, torch.Tensor]:
        x, _ = mixed(c, "attn", c["hidden_states"].float())
        blocks = top_blocks(c, index_query(c, bf16(x)))
        return layer(c, lambda x: qsa(c, x, blocks)), blocks

    def _written(self, c: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        # the ring's first places and the index's first block are nobody's too
        ring = (c["index_ring_slots"][_live_rows(c)], torch.arange(BLOCK_TOKENS))
        blocks = c["index_write_slots"].long()
        return super()._written(c) | {
            "index_ring": ring,
            "index_ring_positions": ring,
            "index_keys": (blocks[blocks != 0], torch.zeros(1, dtype=torch.int64)),
        }

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        live, want = _live_rows(expected), expected["blocks"]

        def measured(values: dict[str, Any]) -> dict[str, Any]:
            blocks = values["blocks"]
            if (blocks.shape, blocks.dtype, blocks.device) == (want.shape, want.dtype, want.device):
                blocks = torch.where(blocks >= 0, blocks.sort(descending=True).values, -1)[live]
            # a page's blocks one after another: a block's place is the slot it is written at
            return values | {"blocks": blocks, "index_keys": values["index_keys"].flatten(0, 1)}

        return super().check(measured(actual), measured(expected))
