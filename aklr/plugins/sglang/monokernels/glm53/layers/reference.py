# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of GLM-5.3's three kinds of decoder layer, and the constants their baseline, initializer
and operators share. A layer is the attention, then an MLP: the indexer before the attention where the layer
selects its own KV (index_scores, top_slots), the experts or the dense MLP after it (moe, dense_mlp).
"""

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion, SNRCriterion, ToleranceCriterion
from aklr.core.operator.reference import Correctness

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128  # an fp8 weight's scale is per 128 x 128 block, an fp8 GEMM's input per 128 values of a row
TILE = 16  # aiter's shuffle of an fp8 weight, and an index page's layout
SHUFFLED = "is_shuffled"  # the mark aiter's shuffle_weight leaves on a weight
# the fp8 linears a layer may have, by the name of their weight (<name>_weight) and scale: sglang holds their
# weights shuffled and marked
FP8_LINEARS = ("qkv_a", "q_b", "o", "wq_b", "wk", "gate_up", "down", "w13", "w2")
EPS = 1e-5  # the RMSNorms'
INDEX_EPS = 1e-6  # k_norm's
SM_SCALE = 0.0625  # the attention's: (192 + 64) ** -0.5
ROPE_DIM = 64  # the last 64 values of a query head and of a KV entry, the first 64 of an index key or head
INDEX_DIM = 128
INDEX_PAGE = 64  # keys a page of the index cache
INDEX_TOPK = 2048
VERIFY_ROWS = 4  # rows of one request in a step: MTP's verify, the token and its 3 drafts
ROUTED = 8  # routed experts a row
ROUTED_SCALE = 2.5  # routed_scaling_factor
KEY_AMAX_FLOOR, QUERY_AMAX_FLOOR = 1e-4, 1e-10  # of the amax an index key's and an index head's scale is from
# index scores this close, as a share of the row's largest |score|, two right kernels may order either way
SWAP_WIDTH = 2**-4


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return bf16(x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * weight.float())


def unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """An fp8 weight [n, k] as aiter's shuffle_weight leaves it, in 16 x 16 tiles, row-major again,
    in fp32.
    """
    n, k = weight.shape
    return weight.view(n // TILE, k // (2 * TILE), 2, TILE, TILE).permute(0, 3, 1, 2, 4).reshape(n, k).float()


def fp8_groups(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes an fp8 GEMM's input: each 128 values of a row (the last group may be shorter) in
    E4M3 at its amax / 448, in fp32. The scale is amax times 1 / 448 and a value is multiplied by 1 / scale,
    as aiter's quant kernel has them on gfx950: bf16 values often fall half way between two of E4M3, and
    a division rounds some of those the other way.
    """
    parts = []
    for group in x.split(BLOCK, dim=-1):
        scale = group.abs().amax(-1, keepdim=True).clamp(min=1e-10) * (1.0 / FP8_MAX)
        parts.append((group * (1.0 / scale)).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale)
    return torch.cat(parts, dim=-1)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x weight^T in fp32: weight fp8 [n, k], shuffled, its scale per 128 x 128 block; x quantized as
    fp8_groups.
    """
    n, k = weight.shape
    blocks = scale.float().repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    return fp8_groups(x) @ (unshuffled(weight) * blocks).T


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Each pair (2i, 2i + 1) of x turned by cos[i], sin[i]."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def power_of_two_scales(v: torch.Tensor, floor: float) -> torch.Tensor:
    """Each row's fp8 scale: 2 ** ceil(log2(max(amax, floor) / 448)), exact."""
    ratio = v.abs().amax(-1).clamp(min=floor) / FP8_MAX
    mantissa, exponent = torch.frexp(ratio)
    # ratio = mantissa * 2 ** exponent, mantissa in [0.5, 1): a power of two has mantissa 0.5
    return torch.ldexp(torch.ones_like(ratio), exponent - (mantissa == 0.5).to(exponent.dtype))


def key_columns(slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(page [n, 1], value bytes [n, 128], scale bytes [n, 4]) of each slot's key in the index cache: a page
    holds its 64 keys' E4M3 values in 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16], then
    their fp32 scales.
    """
    slots = slots.long()
    page, key = slots // INDEX_PAGE, slots % INDEX_PAGE
    d = torch.arange(INDEX_DIM, device=slots.device)
    values = (key // TILE * (TILE * INDEX_DIM) + key % TILE * TILE)[:, None] + (
        d // TILE * (TILE * TILE) + d % TILE
    )[None, :]
    scales = (INDEX_PAGE * INDEX_DIM + key * 4)[:, None] + torch.arange(4, device=slots.device)[None, :]
    return page[:, None], values, scales


def cached_keys(cache: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 values [n, 128] in fp32, scales [n]) of the keys the index cache holds at slots."""
    page, values, scales = key_columns(slots)
    return cache[page, values].view(FP8).float(), cache[page, scales].contiguous().view(torch.float32)[:, 0]


def dequantized_keys(cache: torch.Tensor) -> torch.Tensor:
    """Every key the index cache holds, [slots, 128] in fp32: its E4M3 values times its scale."""
    keys, scales = cached_keys(cache, torch.arange(cache.shape[0] * INDEX_PAGE, device=cache.device))
    return keys * scales[:, None]


def qkv_a(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, q_lora, latent, k_pe): the normalized stream, then qkv_a's three parts,
    the first two normalized.
    """
    x = rms_norm(c["hidden_states"].float(), c["input_norm_weight"])
    q_lora_rank, kv_lora_rank = c["q_a_norm_weight"].shape[0], c["kv_a_norm_weight"].shape[0]
    q_a, latent, k_pe = bf16(fp8_linear(x, c["qkv_a_weight"], c["qkv_a_scale"])).split(
        [q_lora_rank, kv_lora_rank, ROPE_DIM], dim=-1
    )
    return x, rms_norm(q_a, c["q_a_norm_weight"]), rms_norm(latent, c["kv_a_norm_weight"]), k_pe


def turns(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each [rows, 32]: the rotary tables' rows of the rows' positions."""
    positions = c["positions"].long()
    return c["cos_cache"][positions].flatten(1).float(), c["sin_cache"][positions].flatten(1).float()


def index_form(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Index keys or query heads [..., 128] as sglang compares them: the first 64 values turned, then the
    orthonormal Hadamard transform of all of them in Sylvester order, each rounded to bf16.
    """
    v = torch.cat((bf16(rope(v[..., :ROPE_DIM], cos, sin)), v[..., ROPE_DIM:]), dim=-1)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = v.unflatten(-1, (-1, 2, stride)).unbind(-2)
        v = torch.stack((a + b, a - b), dim=-2).flatten(-3)
    return bf16(v * INDEX_DIM**-0.5)


def index_scores(
    c: dict[str, Any], x: torch.Tensor, q_lora: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(scores, slots), each [rows, positions]: every row's key written to index_k_cache at its slot, then
    each row's index score of the key at each position, -inf from its seq_lens on, and that key's slot. As
    sglang's gfx950 fused indexer computes them: k_norm in fp32, rounded to bf16, index_form, a power-of-two
    scale.
    """
    cos, sin = turns(c)
    cache = c["index_k_cache"]

    k = bf16(fp8_linear(x, c["wk_weight"], c["wk_scale"]))
    centered = k - k.mean(-1, keepdim=True)
    k = centered * (centered.square().mean(-1, keepdim=True) + INDEX_EPS).rsqrt()
    k = bf16(k * c["k_norm_weight"].float() + c["k_norm_bias"].float())
    k = index_form(k, cos, sin)
    k_scale = power_of_two_scales(k, KEY_AMAX_FLOOR)
    page, value_columns, scale_columns = key_columns(c["out_cache_loc"])
    cache[page, value_columns] = (k / k_scale[:, None]).to(FP8).view(torch.uint8)
    cache[page, scale_columns] = k_scale.contiguous().view(torch.uint8).view(-1, 4)

    heads = c["weights_proj_weight"].shape[0]
    q = bf16(fp8_linear(q_lora, c["wq_b_weight"], c["wq_b_scale"])).unflatten(-1, (heads, INDEX_DIM))
    q = index_form(q, cos[:, None], sin[:, None])
    q_scale = power_of_two_scales(q, QUERY_AMAX_FLOOR)
    q = (q / q_scale[..., None]).to(FP8).float()
    gates = bf16(bf16(x @ c["weights_proj_weight"].float().T) * heads**-0.5) * q_scale * INDEX_DIM**-0.5

    seq_lens = c["seq_lens"].long()
    at = torch.arange(-(-int(seq_lens.max()) // INDEX_PAGE) * INDEX_PAGE, device=x.device)
    slots = c["page_table"].long()[:, at // INDEX_PAGE] * INDEX_PAGE + at % INDEX_PAGE
    keys, key_scales = cached_keys(cache, slots.flatten())
    keys, key_scales = keys.view(*slots.shape, INDEX_DIM), key_scales.view(slots.shape)
    scores = torch.einsum("th,thp->tp", gates, torch.einsum("thd,tpd->thp", q, keys).relu()) * key_scales
    return scores.masked_fill(at >= seq_lens[:, None], -torch.inf), slots


def top_slots(scores: torch.Tensor, slots: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """Each row's INDEX_TOPK best positions as slots; of a row with no more positions than that all of
    them in order, then -1.
    """
    top = torch.full((len(slots), INDEX_TOPK), -1, dtype=torch.int32, device=slots.device)
    for r, n in enumerate(seq_lens.tolist()):
        if n > INDEX_TOPK:
            taken = scores[r, :n].topk(INDEX_TOPK).indices
        else:
            taken = torch.arange(n, device=slots.device)
        top[r, : len(taken)] = slots[r, taken].to(top.dtype)
    return top


def group_sum(own: torch.Tensor) -> torch.Tensor:
    """The ranks' tensors summed in rank order, in fp32."""
    of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(of_ranks, own)
    return torch.stack(of_ranks).sum(dim=0)


def attention(
    c: dict[str, Any], q_lora: torch.Tensor, latent: torch.Tensor, k_pe: torch.Tensor, top: torch.Tensor
) -> torch.Tensor:
    """This rank's attention output on the slots top, before the group's sum: each row's KV entry written,
    then MLA over the entries listed, the query and the entries in E4M3 as sglang holds them, the sums in
    fp32.
    """
    heads, nope_dim, kv_lora_rank = c["w_kc"].shape
    cos, sin = turns(c)
    q = bf16(fp8_linear(q_lora, c["q_b_weight"], c["q_b_scale"])).unflatten(-1, (heads, -1))
    q_nope, q_pe = q.split([nope_dim, ROPE_DIM], dim=-1)
    w_scale = c["w_scale"].float()

    pool = c["kv_cache"]
    pool[c["out_cache_loc"].long(), 0] = torch.cat([latent, rope(k_pe, cos, sin)], dim=-1).to(pool.dtype)
    absorbed = torch.einsum("thn,hnc->thc", fp8_groups(q_nope), c["w_kc"].float() * w_scale)
    query = torch.cat([absorbed, rope(q_pe, cos[:, None], sin[:, None])], dim=-1)
    query = query.to(pool.dtype).float()  # sglang hands the query on in the pool's dtype

    read = pool[top.long().clamp(min=0), 0].float()  # [rows, topk, 576]
    scores = torch.einsum("thc,tkc->thk", query, read) * SM_SCALE
    # a row that reads no slot gets 0
    weights = scores.masked_fill((top < 0)[:, None], -torch.inf).softmax(-1).nan_to_num(0.0)
    out = bf16(torch.einsum("thk,tkr->thr", weights, read[..., :kv_lora_rank]))
    out = bf16(torch.einsum("thr,hrv->thv", fp8_groups(out), c["w_vc"].float() * w_scale)).flatten(1)
    return bf16(fp8_linear(out, c["o_weight"], c["o_scale"]))


def routes(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(experts [rows, 9], weights alike): each row's ROUTED experts by sigmoid score plus correction_bias,
    the lower index first among equals, weighed by their scores over the scores' sum times ROUTED_SCALE;
    then the shared expert, the last, at weight 1. The router's logits are bf16.
    """
    scores = bf16(x @ c["router_weight"].float().T).sigmoid()
    biased = scores + c["correction_bias"].float()
    ids = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :ROUTED]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(-1, keepdim=True) * ROUTED_SCALE
    shared = torch.full_like(ids[:, :1], c["router_weight"].shape[0])
    return torch.cat([ids, shared], dim=-1), torch.cat([weights, torch.ones_like(weights[:, :1])], dim=-1)


def moe(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's MoE output on x, before the group's sum: each row's experts (routes), an expert
    down(silu(gate) * up), gate and up the halves of its gate_up's output, both linears fp8 ones.
    """
    ids, weights = routes(c, x)
    out = torch.zeros_like(x)
    for e in ids.unique().tolist():
        rows, at = (ids == e).nonzero(as_tuple=True)
        gate, up = fp8_linear(x[rows], c["w13_weight"][e], c["w13_scale"][e]).chunk(2, dim=-1)
        act = bf16(torch.nn.functional.silu(gate) * up)
        down = fp8_linear(act, c["w2_weight"][e], c["w2_scale"][e])
        out.index_add_(0, rows, weights[rows, at, None] * down)
    return bf16(out)


def dense_mlp(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's dense MLP output on x, before the group's sum: down(silu(gate) * up), gate and up the
    halves of gate_up's output, each of the three a tensor sglang holds in bf16.
    """
    gate, up = bf16(fp8_linear(x, c["gate_up_weight"], c["gate_up_scale"])).chunk(2, dim=-1)
    act = bf16(torch.nn.functional.silu(gate) * up)
    return bf16(fp8_linear(act, c["down_weight"], c["down_scale"]))


def layer(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(layer_out, the KV slots each row attended to) of any of the three kinds, by the inputs it is given:
    the slots are topk_indices where the layer is handed them, else the indexer's; the MLP is the experts
    where the layer has them, else the dense one.
    """
    x, q_lora, latent, k_pe = qkv_a(c)
    if "topk_indices" in c:
        top = c["topk_indices"]
    else:
        scores, slots = index_scores(c, x, q_lora)
        top = top_slots(scores, slots, c["seq_lens"])
    stream = bf16(c["hidden_states"].float() + group_sum(attention(c, q_lora, latent, k_pe, top)))
    mlp = moe if "w13_weight" in c else dense_mlp
    out = stream + group_sum(mlp(c, rms_norm(stream, c["post_norm_weight"])))
    return out.to(torch.bfloat16), top


class _LayerReference(DistReference):
    """A layer by its math, each tensor sglang holds in bf16 rounded to bf16, each fp8 GEMM's input
    quantized as aiter quantizes it, the sums in fp32: input norm; qkv_a; the KV entry written and MLA over
    the row's slots; the group's sum added to the stream; the MLP on the normalized stream; the group's sum
    added.

    A kernel sums in another order, so a KV entry is held to an E4M3 step or two, and layer_out to an SNR
    of what the layer adds to the stream (check). The layer rounds to E4M3, 3 bits of mantissa, some eight
    times on the way, and each rounding turns a last-bit difference before it into a whole step for some
    values: sglang's own code is 23 to 32 dB from this reference in what its layer adds (measured on
    MI355X, 8 ranks, contexts of 5 to 4000 keys), its stages one by one 32 dB at the least.
    """

    ADDED = SNRCriterion(min_db=20)
    criteria = {
        # of layer_out - hidden_states, in fp32 (check); under bf16 for a layer_out that is not as defined,
        # which check leaves as it is, to be told wrong by its shape or dtype
        "layer_out": {torch.float32: ADDED, torch.bfloat16: ADDED},
        # an E4M3 value is 3 bits of mantissa: a step is up to 1/8 of it
        "kv_cache": {FP8: ToleranceCriterion(atol=2**-4, rtol=0.25)},
    }

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but layer_out is compared as what the layer adds to the stream, layer_out -
        hidden_states: the stream is handed through as it is, and with it in the measure the same error
        reads as 38 dB where the layer adds a fifth of the stream and as 28 dB where it adds as much as
        the stream, a context of a few keys.
        """
        out, got = expected["layer_out"], actual["layer_out"]
        as_defined = isinstance(got, torch.Tensor) and (got.shape, got.dtype, got.device) == (
            out.shape,
            out.dtype,
            out.device,
        )
        if not as_defined:
            return super().check(actual, expected)
        stream = expected["hidden_states"].float()
        return super().check(
            actual | {"layer_out": got.float() - stream}, expected | {"layer_out": out.float() - stream}
        )


class _IndexLayerReference(_LayerReference):
    """As _LayerReference, of a layer that selects its own KV: before MLA, the indexer's key written and
    the row's top 2048 positions chosen.

    An index key is held as a KV entry is, to an E4M3 step or two, and topk_indices to check's rule.
    """

    criteria = _LayerReference.criteria | {
        "topk_indices": {torch.int32: EqualCriterion()},
        # compared as check decodes it, each key's values times its scale: a key stored at twice the scale
        # holds half the values
        "index_k_cache": {torch.float32: ToleranceCriterion(atol=2**-4, rtol=0.25)},
    }

    def run(self, **c: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return layer(c)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but: index_k_cache is compared decoded (dequantized_keys), so a key stored
        at another power of two as its scale stands for the same key; and a row of topk_indices the
        reference fills (no -1) may list its slots in any order, and may take, in place of a slot whose
        index score is within SWAP_WIDTH of the row's 2048th, a slot left out that is as near: two kernels'
        projections summed in another order may order those either way. A row the reference does not fill
        is its slots in order, then -1, exactly.

        Where every row of the kernel's topk_indices is right by that rule, layer_out is compared with the
        layer on the kernel's own slots, not the reference's: the slots near a row's 2048th score are
        either's to take, and a row that attends a few other entries adds another output (measured: a row
        12 dB from the reference's, 26 dB from the layer on its own slots).
        """
        got_top, top = actual["topk_indices"], expected["topk_indices"]
        on_its_own: dict[str, Any] = {}
        if isinstance(got_top, torch.Tensor) and got_top.shape == top.shape and got_top.dtype == top.dtype:
            stood = []
            x, q_lora, _, _ = qkv_a(expected)
            scores, slots = index_scores(expected, x, q_lora)  # writes what expected holds already
            by_slot = torch.full(
                (len(slots), expected["index_k_cache"].shape[0] * INDEX_PAGE), -torch.inf, device=top.device
            )
            by_slot.scatter_(1, slots, scores)
            got_top, top = got_top.clone(), top.clone()
            for r in (top >= 0).all(dim=-1).nonzero().flatten().tolist():
                row, taken, got = by_slot[r], top[r].long(), got_top[r].long()
                kth = row[taken].min()
                width = SWAP_WIDTH * row[row.isfinite()].abs().max()
                sure = taken[row[taken] > kth + width]
                stands_for = (
                    (got >= 0).all()
                    and (got < row.numel()).all()
                    and got.unique().numel() == got.numel()
                    and (row[got.clamp(0, row.numel() - 1)] >= kth - width).all()
                    and torch.isin(sure, got).all()
                )
                stood.append(bool(stands_for))
                top[r] = top[r].sort().values
                got_top[r] = top[r] if stands_for else got_top[r].sort().values
            # the rows the reference does not fill are compared as they are: got_top is the same as top
            # there, and elsewhere, when every row is right
            if stood and all(stood) and torch.equal(got_top, top):
                on_its_own = {"layer_out": layer(expected | {"topk_indices": actual["topk_indices"]})[0]}
        decoded = {"index_k_cache": dequantized_keys(expected["index_k_cache"]), "topk_indices": top}
        decoded |= on_its_own
        got_cache = actual["index_k_cache"]
        if isinstance(got_cache, torch.Tensor) and got_cache.shape == expected["index_k_cache"].shape:
            got_cache = dequantized_keys(got_cache)
        return super().check(
            actual | {"index_k_cache": got_cache, "topk_indices": got_top}, expected | decoded
        )


class Glm53DenseIndexLayerReference(_IndexLayerReference):
    """Of a layer with the indexer and the dense MLP."""


class Glm53MoeIndexLayerReference(_IndexLayerReference):
    """Of a layer with the indexer and the experts."""


class Glm53MoeLayerReference(_LayerReference):
    """Of a layer with the experts that attends to the slots it is handed (topk_indices)."""

    def run(self, **c: Any) -> torch.Tensor:
        return layer(c)[0]
