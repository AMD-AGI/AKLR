# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Reference of GLM-5.3's three kinds of decoder layer, and the constants this package shares.

A layer is the attention, then an MLP. A layer that selects its own KV runs the indexer first
(index_scores, top_positions). The MLP is the experts (moe) or the dense one (dense_mlp).
"""

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion, SNRCriterion, ToleranceCriterion
from aklr.core.operator.reference import Correctness

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128  # an fp8 weight's scale is per 128 x 128 block, an fp8 GEMM's input per 128 values of a row
TILE = 16  # aiter's shuffle of an expert's fp8 weight, and an index block's layout
SHUFFLED = "is_shuffled"  # the mark aiter's shuffle_weight leaves on a weight
EXPERT_WEIGHTS = ("w13_weight", "w2_weight")  # the weights vLLM holds shuffled and marked
ROW_PADDING = 256  # bytes vLLM leaves after each row of an fp8 linear's weight
EPS = 1e-5  # the RMSNorms'
INDEX_EPS = 1e-6  # k_norm's
SM_SCALE = 0.0625  # the attention's: (192 + 64) ** -0.5
ROPE_DIM = 64  # the last 64 values of a query head and of a KV entry, the first 64 of an index key or head
INDEX_DIM = 128
BLOCK_SLOTS = 64  # slots of a block of the KV cache and of the index cache
INDEX_TOPK = 2048
ROUTED = 8  # routed experts a row
ROUTED_SCALE = 2.5  # routed_scaling_factor
AMAX_FLOOR = 1e-4  # of the amax an index key's and an index head's scale is from
# Two right kernels may order index scores this close either way. A share of the row's largest |score|.
# A sum in another order moves an E4M3 value by a step (6 to 12% of it), and a head's dot product by percents.
SWAP_WIDTH = 2**-4
KV_CACHE_DTYPE = "fp8_e4m3"  # vLLM's name for the KV cache's dtype (--kv-cache-dtype)
ROPE_BASE = 8000000.0  # GLM-5.3's rope_theta
# Where vLLM's DeepseekV32DecoderLayer holds each weight of a call, and the rotary table.
HELD = {
    "input_norm_weight": "input_layernorm.weight",
    "qkv_a_weight": "self_attn.fused_qkv_a_proj.weight",
    "qkv_a_scale": "self_attn.fused_qkv_a_proj.weight_scale_inv",
    "q_a_norm_weight": "self_attn.q_a_layernorm.weight",
    "kv_a_norm_weight": "self_attn.kv_a_layernorm.weight",
    "q_b_weight": "self_attn.q_b_proj.weight",
    "q_b_scale": "self_attn.q_b_proj.weight_scale_inv",
    "w_uk_t": "self_attn.W_UK_T",
    "w_uv": "self_attn.W_UV",
    "o_weight": "self_attn.o_proj.weight",
    "o_scale": "self_attn.o_proj.weight_scale_inv",
    "post_norm_weight": "post_attention_layernorm.weight",
    "wq_b_weight": "self_attn.indexer.wq_b.weight",
    "wq_b_scale": "self_attn.indexer.wq_b.weight_scale_inv",
    "wk_weights_proj_weight": "self_attn.indexer.wk_weights_proj.weight",
    "k_norm_weight": "self_attn.indexer.k_norm.weight",
    "k_norm_bias": "self_attn.indexer.k_norm.bias",
    "gate_up_weight": "mlp.gate_up_proj.weight",
    "gate_up_scale": "mlp.gate_up_proj.weight_scale_inv",
    "down_weight": "mlp.down_proj.weight",
    "down_scale": "mlp.down_proj.weight_scale_inv",
    "router_weight": "mlp.gate.weight",
    "correction_bias": "mlp.gate.e_score_correction_bias",
    "w13_weight": "mlp.experts.routed_experts.w13_weight",
    "w13_scale": "mlp.experts.routed_experts.w13_weight_scale_inv",
    "w2_weight": "mlp.experts.routed_experts.w2_weight",
    "w2_scale": "mlp.experts.routed_experts.w2_weight_scale_inv",
    "cos_sin_cache": "self_attn.rotary_emb.cos_sin_cache",
}


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """RMSNorm(x) in fp32, not rounded."""
    return x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * weight.float()


def unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """An fp8 weight [n, k] as aiter's shuffle_weight leaves it, in 16 x 16 tiles, row-major again,
    in fp32.
    """
    n, k = weight.shape
    return weight.view(n // TILE, k // (2 * TILE), 2, TILE, TILE).permute(0, 3, 1, 2, 4).reshape(n, k).float()


def fp8_groups(x: torch.Tensor) -> torch.Tensor:
    """x as an fp8 GEMM's input is quantized: each 128 values of a row (the last group may be shorter) in
    E4M3 at its amax / 448, in fp32.
    """
    parts = []
    for group in x.split(BLOCK, dim=-1):
        scale = group.abs().amax(-1, keepdim=True).clamp(min=1e-10) * (1.0 / FP8_MAX)
        parts.append((group * (1.0 / scale)).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale)
    return torch.cat(parts, dim=-1)


def fp8_linear(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, shuffled: bool = False
) -> torch.Tensor:
    """x weight^T in fp32: weight fp8 [n, k], row-major or, an expert's, shuffled, its scale per 128 x 128
    block; x quantized as fp8_groups.
    """
    n, k = weight.shape
    blocks = scale.float().repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    return fp8_groups(x) @ ((unshuffled(weight) if shuffled else weight.float()) * blocks).T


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
    """(block [n, 1], value bytes [n, 128], scale bytes [n, 4]) of each slot's key in the index cache: a
    block holds its 64 keys' E4M3 values in 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16],
    then their fp32 scales.
    """
    slots = slots.long()
    block, key = slots // BLOCK_SLOTS, slots % BLOCK_SLOTS
    d = torch.arange(INDEX_DIM, device=slots.device)
    values = (key // TILE * (TILE * INDEX_DIM) + key % TILE * TILE)[:, None] + (
        d // TILE * (TILE * TILE) + d % TILE
    )[None, :]
    scales = (BLOCK_SLOTS * INDEX_DIM + key * 4)[:, None] + torch.arange(4, device=slots.device)[None, :]
    return block[:, None], values, scales


def cached_keys(cache: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 values [n, 128] in fp32, scales [n]) of the keys the index cache holds at slots."""
    block, values, scales = key_columns(slots)
    of_block = cache.flatten(1)
    keys, key_scales = of_block[block, values].view(FP8).float(), of_block[block, scales].contiguous()
    return keys, key_scales.view(torch.float32)[:, 0]


def dequantized_keys(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The keys the index cache holds at slots, [n, 128] in fp32: their E4M3 values times their scales."""
    keys, scales = cached_keys(cache, slots)
    return keys * scales[:, None]


def slots_of(block_table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The slot of each row's request's entry at each of its positions [rows, n]."""
    blocks = block_table.long().gather(1, positions // BLOCK_SLOTS)
    return blocks * BLOCK_SLOTS + positions % BLOCK_SLOTS


def qkv_a(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, q_lora, latent, k_pe): the normalized stream, then qkv_a's three parts, the first two
    normalized. The normalized latent is not rounded to bf16: vLLM writes it from fp32 straight to E4M3.
    """
    x = bf16(rms_norm(c["hidden_states"].float(), c["input_norm_weight"]))
    q_lora_rank, kv_lora_rank = c["q_a_norm_weight"].shape[0], c["kv_a_norm_weight"].shape[0]
    q_a, latent, k_pe = bf16(fp8_linear(x, c["qkv_a_weight"], c["qkv_a_scale"])).split(
        [q_lora_rank, kv_lora_rank, ROPE_DIM], dim=-1
    )
    return x, bf16(rms_norm(q_a, c["q_a_norm_weight"])), rms_norm(latent, c["kv_a_norm_weight"]), k_pe


def turns(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each [rows, 32]: the rotary table's rows of the rows' positions."""
    cos, sin = c["cos_sin_cache"][c["positions"].long()].float().chunk(2, dim=-1)
    return cos, sin


def index_scores(c: dict[str, Any], x: torch.Tensor, q_lora: torch.Tensor) -> torch.Tensor:
    """Index scores [rows, positions]: each row against the key at each position of its request.

    First writes each row's key into index_k_cache at its slot; a padding row writes none. Positions from
    a row's seq_lens on score -inf. Computed as vLLM's fused_norm_rope, fused_q and paged MQA logits do:
    wk and weights_proj are one bf16 GEMM, k_norm and the rotation of the first 64 values are fp32, and a
    key and each head of the query get a power-of-two scale.
    """
    cos, sin = turns(c)
    cache = c["index_k_cache"].flatten(1)

    wk, weights_proj = (
        c["wk_weights_proj_weight"]
        .float()
        .split([INDEX_DIM, c["wk_weights_proj_weight"].shape[0] - INDEX_DIM])
    )
    k = bf16(x @ wk.T)
    centered = k - k.mean(-1, keepdim=True)
    k = centered * (centered.square().mean(-1, keepdim=True) + INDEX_EPS).rsqrt()
    k = k * c["k_norm_weight"].float() + c["k_norm_bias"].float()
    k = torch.cat((rope(k[:, :ROPE_DIM], cos, sin), k[:, ROPE_DIM:]), dim=-1)
    k_scale = power_of_two_scales(k, AMAX_FLOOR)
    written = c["slot_mapping"] >= 0  # a padding row writes nothing
    block, value_columns, scale_columns = key_columns(c["slot_mapping"][written])
    cache[block, value_columns] = (k / k_scale[:, None]).to(FP8).view(torch.uint8)[written]
    cache[block, scale_columns] = k_scale.contiguous().view(torch.uint8).view(-1, 4)[written]

    heads = weights_proj.shape[0]
    q = bf16(fp8_linear(q_lora, c["wq_b_weight"], c["wq_b_scale"])).unflatten(-1, (heads, INDEX_DIM))
    q = torch.cat((rope(q[..., :ROPE_DIM], cos[:, None], sin[:, None]), q[..., ROPE_DIM:]), dim=-1)
    q_scale = power_of_two_scales(q, AMAX_FLOOR)
    q = (q / q_scale[..., None]).to(FP8).float()
    # a factor at a time, in fp32, as vLLM's fused_q multiplies them
    gates = bf16(x @ weights_proj.T) * q_scale * INDEX_DIM**-0.5 * heads**-0.5

    seq_lens = c["seq_lens"].long()
    at = torch.arange(-(-int(seq_lens.max()) // BLOCK_SLOTS) * BLOCK_SLOTS, device=x.device)
    slots = slots_of(c["block_table"], at.expand(len(seq_lens), -1))
    keys, key_scales = cached_keys(c["index_k_cache"], slots.flatten())
    keys, key_scales = keys.view(*slots.shape, INDEX_DIM), key_scales.view(slots.shape)
    scores = torch.einsum("th,thp->tp", gates, torch.einsum("thd,tpd->thp", q, keys).relu()) * key_scales
    return scores.masked_fill(at >= seq_lens[:, None], -torch.inf)


def top_positions(scores: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """Each row's INDEX_TOPK best positions; of a row with no more positions than that all of them in
    order, then -1.
    """
    top = torch.full((len(scores), INDEX_TOPK), -1, dtype=torch.int32, device=scores.device)
    for r, n in enumerate(seq_lens.tolist()):
        if n > INDEX_TOPK:
            taken = scores[r, :n].topk(INDEX_TOPK).indices
        else:
            taken = torch.arange(n, device=scores.device)
        top[r, : len(taken)] = taken.to(top.dtype)
    return top


def group_sum(own: torch.Tensor) -> torch.Tensor:
    """The ranks' tensors summed in rank order, in fp32."""
    of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(of_ranks, own)
    return torch.stack(of_ranks).sum(dim=0)


def attention(
    c: dict[str, Any], q_lora: torch.Tensor, latent: torch.Tensor, k_pe: torch.Tensor, top: torch.Tensor
) -> torch.Tensor:
    """This rank's attention output on the positions top, before the group's sum.

    First writes each row's KV entry; a padding row writes none. Then MLA over the entries listed: the
    query and the entries in E4M3 as vLLM holds them, the absorbing products in bf16, the sums in fp32.
    """
    heads, nope_dim, kv_lora_rank = c["w_uk_t"].shape
    cos, sin = turns(c)
    q = bf16(fp8_linear(q_lora, c["q_b_weight"], c["q_b_scale"])).unflatten(-1, (heads, -1))
    q_nope, q_pe = q.split([nope_dim, ROPE_DIM], dim=-1)

    pool = c["kv_cache"].flatten(0, 1)
    entries = torch.cat([latent, rope(k_pe, cos, sin)], dim=-1)
    written = c["slot_mapping"] >= 0  # a padding row writes nothing
    pool[c["slot_mapping"][written].long()] = entries.to(FP8).view(torch.uint8)[written]
    absorbed = bf16(torch.einsum("thn,hnc->thc", q_nope, c["w_uk_t"].float()))
    query = torch.cat([absorbed, rope(q_pe, cos[:, None], sin[:, None])], dim=-1)
    query = query.to(FP8).float()  # vLLM hands the query on in E4M3

    read = pool[slots_of(c["block_table"], top.long().clamp(min=0))].view(FP8).float()  # [rows, topk, 576]
    scores = torch.einsum("thc,tkc->thk", query, read) * SM_SCALE
    # a row that reads no entry gets 0
    weights = scores.masked_fill((top < 0)[:, None], -torch.inf).softmax(-1).nan_to_num(0.0)
    out = bf16(torch.einsum("thk,tkr->thr", weights, read[..., :kv_lora_rank]))
    out = bf16(torch.einsum("thr,hrv->thv", out, c["w_uv"].float())).flatten(1)
    return bf16(fp8_linear(out, c["o_weight"], c["o_scale"]))


def routes(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(experts [rows, 9], weights alike): each row's ROUTED experts by sigmoid score plus correction_bias,
    the lower index first among equals, weighed by their scores over the scores' sum times ROUTED_SCALE;
    then the shared expert, the last, at weight 1. The router's logits are fp32, as vLLM has them for GLM.
    """
    scores = (x @ c["router_weight"].float().T).sigmoid()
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
        gate, up = fp8_linear(x[rows], c["w13_weight"][e], c["w13_scale"][e], shuffled=True).chunk(2, dim=-1)
        act = bf16(torch.nn.functional.silu(gate) * up)
        down = fp8_linear(act, c["w2_weight"][e], c["w2_scale"][e], shuffled=True)
        out.index_add_(0, rows, weights[rows, at, None] * down)
    return bf16(out)


def dense_mlp(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's dense MLP output on x, before the group's sum: down(silu(gate) * up), gate and up the
    halves of gate_up's output, each of the three a tensor vLLM holds in bf16.
    """
    gate, up = bf16(fp8_linear(x, c["gate_up_weight"], c["gate_up_scale"])).chunk(2, dim=-1)
    act = bf16(torch.nn.functional.silu(gate) * up)
    return bf16(fp8_linear(act, c["down_weight"], c["down_scale"]))


def layer(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(layer_out, the positions each row attended to) of any of the three kinds, by the inputs it is
    given: the positions are topk_indices where the layer is handed them, else the indexer's; the MLP is
    the experts where the layer has them, else the dense one.
    """
    x, q_lora, latent, k_pe = qkv_a(c)
    if "topk_indices" in c:
        top = c["topk_indices"]
    else:
        top = top_positions(index_scores(c, x, q_lora), c["seq_lens"])
    stream = bf16(c["hidden_states"].float() + group_sum(attention(c, q_lora, latent, k_pe, top)))
    mlp = moe if "w13_weight" in c else dense_mlp
    out = stream + group_sum(mlp(c, bf16(rms_norm(stream, c["post_norm_weight"]))))
    return out.to(torch.bfloat16), top


class _LayerReference(DistReference):
    """A layer by its math: a tensor vLLM holds in bf16 is rounded to bf16, an fp8 GEMM's input is
    quantized as vLLM quantizes it, and the sums are fp32.

    A kernel sums in another order, so its outputs are compared within a tolerance (check).
    """

    # The layer rounds to E4M3, 3 bits of mantissa, several times. Each rounding turns a last-bit
    # difference before it into a whole step for some values.
    ADDED = SNRCriterion(min_db=20)
    criteria = {
        # Of layer_out - hidden_states, in fp32 (check). The bf16 entry is for a layer_out of the wrong
        # shape or dtype, which check passes on as it is.
        "layer_out": {torch.float32: ADDED, torch.bfloat16: ADDED},
        # Of the decoded E4M3 values (check). A value has 3 bits of mantissa: a step is up to 1/8 of it.
        "kv_cache": {torch.float32: ToleranceCriterion(atol=2**-4, rtol=0.25)},
    }

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, with three differences (the reasons: ../README.md).

        kv_cache is compared as decoded values, at the slots where the two caches differ in bytes
        (_slots_apart).

        layer_out is compared as what the layer adds to the stream, layer_out - hidden_states. A row with
        no position in its top-k, a padding row of a step filled up, is left out: its output is not defined.

        The cache's storage outside the cache is to be left as it was (_written_beside). A padding row's
        slot, -1, is just before the cache.
        """
        out, got = expected["layer_out"], actual["layer_out"]
        cache, got_cache = expected["kv_cache"], actual["kv_cache"]
        decoded: dict[str, Any] = {}
        got_decoded: dict[str, Any] = {}
        if _as_defined(got_cache, cache):
            apart = _slots_apart(got_cache, cache)
            decoded["kv_cache"] = cache.flatten(0, 1)[apart].view(FP8).float()
            got_decoded["kv_cache"] = got_cache.flatten(0, 1)[apart].view(FP8).float()
        else:  # told wrong by its shape or dtype
            decoded["kv_cache"] = cache.view(FP8).float()
        if _as_defined(got, out):
            stream = expected["hidden_states"].float()
            attends = (expected["topk_indices"] >= 0).any(dim=-1)
            decoded["layer_out"] = (out.float() - stream)[attends]
            got_decoded["layer_out"] = (got.float() - stream)[attends]
        found = super().check(actual | got_decoded, expected | decoded)
        _written_beside(found, "kv_cache", actual, expected)
        return found


def _as_defined(got: Any, expected: torch.Tensor) -> bool:
    return isinstance(got, torch.Tensor) and (got.shape, got.dtype, got.device) == (
        expected.shape,
        expected.dtype,
        expected.device,
    )


def _slots_apart(got: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """The slots at which two caches of one shape differ in bytes. Only these are decoded and compared: a
    server's cache is GiBs, and all of it decoded to fp32 would be tens of GiBs a check.
    """
    return (got != expected).flatten(0, 1).any(dim=-1).nonzero().flatten()


def _beside(cache: torch.Tensor) -> torch.Tensor:
    """The bytes of a cache's storage outside the cache. The Initializer leaves a block on either side."""
    whole = torch.empty(0, dtype=torch.uint8, device=cache.device).set_(cache.untyped_storage())
    first = cache.storage_offset() * cache.element_size()
    return torch.cat([whole[:first], whole[first + cache.nbytes :]])


def _written_beside(found: Correctness, name: str, actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Adds a failure for the cache `name` if a call wrote bytes of its storage outside the cache. Checked
    only where the two caches lie alike in storages of one size.
    """
    got, right = actual[name], expected[name]
    alike = _as_defined(got, right) and got.is_contiguous() and right.is_contiguous()
    if not alike or (got.storage_offset(), got.untyped_storage().nbytes()) != (
        right.storage_offset(),
        right.untyped_storage().nbytes(),
    ):
        return
    written = int((_beside(got) != _beside(right)).sum())
    if written:
        told = f"{written} bytes beside the cache, in its storage, are written"
        found.failures[name] = "; ".join(filter(None, [found.failures.get(name), told]))


class _IndexLayerReference(_LayerReference):
    """A layer that selects its own KV: before MLA, the indexer writes its key and picks the row's top
    2048 positions.
    """

    criteria = _LayerReference.criteria | {
        "topk_indices": {torch.int32: EqualCriterion()},  # after check's rule for a full row
        # Of each key's values times its scale (check): a key stored at twice the scale holds half the
        # values. An index key is held as a KV entry is, to an E4M3 step or two.
        "index_k_cache": {torch.float32: ToleranceCriterion(atol=2**-4, rtol=0.25)},
    }

    def run(self, **c: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return layer(c)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As _LayerReference.check, with three differences.

        index_k_cache is compared as decoded keys (dequantized_keys), at the slots where the two caches
        differ in bytes. A key stored at another power-of-two scale then counts as the same key.

        A full row of topk_indices (no -1) may list its positions in any order. In place of a position
        whose score is within SWAP_WIDTH of the row's 2048th, it may take a position left out that is as
        near: two kernels may order those either way. A row that is not full is to match exactly.

        If every row of the kernel's topk_indices passes that rule, layer_out is compared with the layer on
        the kernel's own positions: a row that attends a few other entries has another output.
        """
        got_top, top = actual["topk_indices"], expected["topk_indices"]
        on_its_own: dict[str, Any] = {}
        if isinstance(got_top, torch.Tensor) and got_top.shape == top.shape and got_top.dtype == top.dtype:
            stood = []
            x, q_lora, _, _ = qkv_a(expected)
            scores = index_scores(expected, x, q_lora)  # writes what expected holds already
            got_top, top = got_top.clone(), top.clone()
            for r in (top >= 0).all(dim=-1).nonzero().flatten().tolist():
                row, taken, got = scores[r], top[r].long(), got_top[r].long()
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
            # Rows that are not full are compared as they are. Full rows are now equal where they pass.
            if stood and all(stood) and torch.equal(got_top, top):
                on_its_own = {"layer_out": layer(expected | {"topk_indices": actual["topk_indices"]})[0]}
        cache, got_cache = expected["index_k_cache"], actual["index_k_cache"]
        if _as_defined(got_cache, cache):
            apart = _slots_apart(got_cache, cache)
            cache, got_cache = dequantized_keys(cache, apart), dequantized_keys(got_cache, apart)
        else:  # told wrong by its shape or dtype
            cache = dequantized_keys(cache, torch.arange(cache.shape[0] * BLOCK_SLOTS, device=cache.device))
        decoded = {"index_k_cache": cache, "topk_indices": top} | on_its_own
        found = super().check(
            actual | {"index_k_cache": got_cache, "topk_indices": got_top}, expected | decoded
        )
        _written_beside(found, "index_k_cache", actual, expected)
        return found


class Glm53DenseIndexLayerReference(_IndexLayerReference):
    """Of a layer with the indexer and the dense MLP."""


class Glm53MoeIndexLayerReference(_IndexLayerReference):
    """Of a layer with the indexer and the experts."""


class Glm53MoeLayerReference(_LayerReference):
    """Of a layer with the experts that attends to the positions it is handed (topk_indices)."""

    def run(self, **c: Any) -> torch.Tensor:
        return layer(c)[0]
