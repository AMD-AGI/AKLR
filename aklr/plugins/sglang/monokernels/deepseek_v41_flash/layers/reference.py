# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of DeepSeek-V4.1-Flash's five kinds of decoder layer, and the constants their operators,
baseline and initializer share. A layer (run_layer) is the attention, then the MoE, each between two halves of
a hyper-connection (mixes, added). The kinds differ in what comes before the attention: the compressed KV and
its index written (compress), the entries to attend selected (index_query, index_scores, best).

Each step rounds where sglang 1.0.0 rounds in a step of at most 16 rows on gfx950, and sums in fp32. The one
exception is the MoE's sum over a row's experts: aiter adds them in bf16 in whatever order they are done, so
its result differs from run to run; here they are summed in fp32 and rounded once.
"""

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion, SNRCriterion
from aklr.core.operator.criteria import FP32_TOLERANCE
from aklr.core.operator.reference import Correctness

FP8, BF16, U8 = torch.float8_e4m3fn, torch.bfloat16, torch.uint8
FP8_MAX, FP4_MAX = 448.0, 6.0
STREAMS = 4
RECORD_BYTES = 584  # of a KV entry: 448 fp8 values, 64 bf16 ones, then a scale code per 64 of the fp8 ones
SCALE_BYTES = 8  # of these, the scale codes: 7, and a byte of padding
ROPE_DIM = 64  # the last values of a query head, a KV entry, an index key or an index head: those turned
INDEX_DIM = 128
INDEX_TOPK = 512  # compressed entries a row attends
CANDIDATE_BLOCKS = 2048  # blocks of positions the layers after the candidate source select within
BLOCK_POSITIONS = 8
O_GROUP_ROWS = 1024  # wo_a's outputs of a group
ROUTED = 384  # experts of the model's router; the draft model's has 128
# an expert's intermediate values, all ranks'; what a rank's weights hold past its share is padding
EXPERT_WIDTH = 2304
MX_GROUP = 32  # the values, or the rows and columns of an fp8 weight, a scale is for
TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # e2m1's by code; a code's bit 3 is the sign
EPS = 1e-20  # the RMSNorms'
MIX_EPS = 1e-6
SINKHORN_ROUNDS = 20
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 1.5
SCORED_AT_ONCE = 2**16  # index keys


# ---- Number formats ----


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(BF16).float()


def power_of_two(x: torch.Tensor) -> torch.Tensor:
    """The least power of two that is no less than x > 0, exact."""
    mantissa, exponent = torch.frexp(x)  # mantissa in [0.5, 1)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).int())


def code_scale(codes: torch.Tensor) -> torch.Tensor:
    return torch.exp2(codes.float() - 127)


def scale_code(scale: torch.Tensor) -> torch.Tensor:
    return (torch.log2(scale) + 127).to(U8)


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """x as an fp8 linear takes it, in fp32: E4M3 at a power of two for each 32 values of a row."""
    groups = x.unflatten(-1, (-1, MX_GROUP))
    scale = power_of_two(groups.abs().amax(-1, keepdim=True).clamp(min=1e-10) / FP8_MAX)
    return ((groups / scale).to(FP8).float() * scale).flatten(-2)


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """x to the nearest value of E2M1, to the even code at a tie, the largest where it is past it."""
    magnitude = x.abs().clamp(max=FP4_MAX)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return (magnitude / step).round() * step * x.sign()


def fp4_values(packed: torch.Tensor) -> torch.Tensor:
    """The E2M1 values [..., 2 k] of bytes [..., k], the lower four bits first."""
    table = torch.tensor(FP4_VALUES + tuple(-value for value in FP4_VALUES), device=packed.device)
    return table[torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()]


def pack_fp4(values: torch.Tensor) -> torch.Tensor:
    """fp4_values' inverse."""
    table = torch.tensor(FP4_VALUES, device=values.device)
    codes = torch.searchsorted(table, values.abs().contiguous()) + 8 * (values < 0)
    return (codes[..., ::2] | codes[..., 1::2] << 4).to(U8)


# ---- Linears, norms, rotations ----


def unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [n, bytes] row by row, of one in the 16 x 16 tiles of aiter's shuffle_weight."""
    n, k = weight.shape
    return weight.view(n // TILE, k // TILE, TILE, TILE).transpose(1, 2).reshape(n, k)


def fp8_linear(c: dict[str, Any], name: str, x: torch.Tensor) -> torch.Tensor:
    """x by the fp8 weight <name>_weight, whose <name>_codes are per 32 x 32 block, in bf16."""
    weight = unshuffled(c[f"{name}_weight"]) if c["shuffled"] else c[f"{name}_weight"]
    scale = code_scale(c[f"{name}_codes"]).repeat_interleave(MX_GROUP, 0).repeat_interleave(MX_GROUP, 1)
    return bf16(mxfp8(x) @ (weight.float() * scale).T)


def normed(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * weight.float()


def turns_at(c: dict[str, Any], positions: torch.Tensor) -> torch.Tensor:
    """The rotary table's row of each position, as complex numbers."""
    return torch.view_as_complex(c["freqs_cis"][positions])


def rotated(x: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """x [rows, ..., d] in bf16, its last ROPE_DIM values turned, each pair of neighbours as a complex number,
    by its row's of turns [rows, pairs].
    """
    kept, pairs = x[..., :-ROPE_DIM], x[..., -ROPE_DIM:].unflatten(-1, (-1, 2)).contiguous()
    turns = turns.view(len(turns), *[1] * (x.dim() - 2), -1)
    turned = torch.view_as_real(torch.view_as_complex(pairs) * turns).flatten(-2)
    return bf16(torch.cat((kept, turned), dim=-1))


# ---- Hyper-connections ----


def group_sum(own: torch.Tensor) -> torch.Tensor:
    """The ranks' tensors summed in rank order, in bf16."""
    of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(of_ranks, own)
    return bf16(torch.stack(of_ranks).sum(dim=0))


def added(
    output: torch.Tensor, streams: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """The streams [rows, 4, d] with a sublayer's output added, in bf16."""
    return bf16(post[:, :, None] * output[:, None] + torch.einsum("rji,rjd->rid", comb, streams))


def entering(c: dict[str, Any]) -> torch.Tensor:
    """The streams the layer is given, with the output of the layer before added."""
    return added(group_sum(c["mlp_out"].float()), c["residual"].float(), c["post"], c["comb"])


def mixes(
    c: dict[str, Any], block: str, streams: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(pre, post, comb) the hyper-connection of block, "attn" or "mlp", makes of the streams: comb, whose
    rows a softmax makes, is brought to columns and rows that sum to 1 by Sinkhorn's rounds, columns last.
    """
    flat, widths = streams.flatten(1), (STREAMS, STREAMS, STREAMS * STREAMS)
    raw = (flat @ c[f"{block}_mix_weight"].T) * (flat.square().mean(-1, keepdim=True) + EPS).rsqrt()
    scale = c[f"{block}_mix_scale"].repeat_interleave(torch.tensor(widths, device=raw.device))
    pre, post, comb = (raw * scale + c[f"{block}_mix_bias"]).split(widths, dim=1)
    comb = comb.unflatten(1, (STREAMS, STREAMS)).softmax(-1) + MIX_EPS
    comb = comb / (comb.sum(1, keepdim=True) + MIX_EPS)
    for _ in range(SINKHORN_ROUNDS - 1):
        comb = comb / (comb.sum(2, keepdim=True) + MIX_EPS)
        comb = comb / (comb.sum(1, keepdim=True) + MIX_EPS)
    return pre.sigmoid() + MIX_EPS, 2 * post.sigmoid(), comb


def sublayer_input(streams: torch.Tensor, pre: torch.Tensor, norm_weight: torch.Tensor) -> torch.Tensor:
    return bf16(normed(combined(streams, pre), norm_weight))


def combined(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return bf16((pre[:, :, None] * streams).sum(1))


# ---- The KV caches ----


def entry_bytes(cache: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(page [..., 1], bytes [..., RECORD_BYTES]) of the entries at slots: a page holds its entries' values,
    then their scale codes.
    """
    entries, values = cache.shape[1] // RECORD_BYTES, RECORD_BYTES - SCALE_BYTES
    page, entry = slots.long() // entries, slots.long()[..., None] % entries
    at = torch.arange(RECORD_BYTES, device=slots.device)
    return page[..., None], torch.where(
        at < values, entry * values + at, entries * values + entry * SCALE_BYTES + at - values
    )


def read_entries(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The KV entries [..., 512] at slots, in fp32."""
    fp8, rope, codes = cache.view(U8)[entry_bytes(cache, slots)].split((448, 128, SCALE_BYTES), dim=-1)
    scale = code_scale(codes[..., :-1]).repeat_interleave(64, dim=-1)
    return torch.cat(
        (fp8.contiguous().view(FP8).float() * scale, rope.contiguous().view(BF16).float()), dim=-1
    )


def write_entries(cache: torch.Tensor, slots: torch.Tensor, entries: torch.Tensor) -> None:
    groups = entries[:, :-ROPE_DIM].unflatten(-1, (-1, 64))
    scale = power_of_two(groups.abs().amax(-1, keepdim=True).clamp(min=1e-4) / FP8_MAX)
    fp8 = (groups / scale).to(FP8).flatten(1).view(U8)
    rope = entries[:, -ROPE_DIM:].to(BF16).contiguous().view(U8)
    codes = torch.nn.functional.pad(scale_code(scale)[..., 0], (0, 1))
    cache.view(U8)[entry_bytes(cache, slots)] = torch.cat((fp8, rope, codes), dim=-1)


def write_window(c: dict[str, Any], x: torch.Tensor) -> None:
    """Each row's KV entry to its slot of window_cache."""
    entry = normed(fp8_linear(c, "kv", x), c["kv_norm_weight"])
    kept, pairs = entry.split((entry.shape[1] - ROPE_DIM, ROPE_DIM), dim=1)
    turned = rotated(pairs, turns_at(c, c["positions"]))
    # the values not turned are quantized as they are, not from bf16
    write_entries(c["window_cache"], c["window_out_slots"], torch.cat((kept, turned), dim=1))


def compress(c: dict[str, Any], x: torch.Tensor) -> None:
    """The rows' compressed entries to kv_cache and their index keys to index_keys: of each token, or where
    the layer has pending_pairs of each pair of tokens, by the row of the second; the first is kept there.
    """
    live, positions = c["token_slots"] > 0, c["positions"]
    pooled = x @ c["compress_weight"].float().T
    writes, ratio = live, 1
    if "pending_pairs" in c:
        ratio = 2
        ring, first_place = c["pending_pairs"], c["row_requests"] * c["ring_size"]
        before = torch.roll(pooled, 1, 0)
        starts = torch.arange(len(x), device=x.device) % c["rows_per_request"] == 0
        before[starts] = ring[first_place + (positions - 1) % c["ring_size"]][starts]
        waits, writes = live & (positions % 2 == 0), live & (positions % 2 == 1)
        ring[(first_place + positions % c["ring_size"])[waits]] = pooled[waits]
        values, scores = torch.stack((before, pooled)).chunk(2, dim=-1)
        pooled = (values * scores.softmax(0)).sum(0)
    if not writes.any():
        return
    latent = bf16(normed(bf16(pooled), c["compress_norm_weight"]))[writes]
    turns = turns_at(c, positions[writes] // ratio * ratio)

    # in fp4 with an E4M3 scale for each 16 values, then stored as the window's entries are
    groups = rotated(latent, turns).unflatten(1, (-1, 16))
    scale = (groups.abs().amax(-1, keepdim=True) / FP4_MAX).clamp(2.0**-9, FP8_MAX).to(FP8).float()
    entries = (round_fp4(groups / scale) * scale).flatten(1)
    write_entries(c["kv_cache"], c["token_slots"][writes] // ratio, entries)

    keys = bf16(normed(bf16(latent @ c["index_k_weight"].float().T), c["index_k_norm_weight"]))
    values, scale = index_fp4(rotated(keys, turns))
    slots = c["index_out_slots"][writes]
    kept = slots > 0
    page, key, code = key_places(c, slots[kept])
    c["index_keys"].view(U8)[:, 0][page, :, key] = pack_fp4(values[kept])
    c["index_key_codes"][:, 0][page, :, code] = scale_code(scale[kept])


# ---- The index ----


def index_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E2M1 values [..., 4, 32], scales [..., 4]) of index keys or query heads [..., 128]: rounded at the
    power of two their largest needs, then at the one the largest of what this gives needs, no less than
    1e-4.
    """
    groups = x.unflatten(-1, (-1, MX_GROUP))
    scale = power_of_two(groups.abs().amax(-1, keepdim=True).clamp(min=FP4_MAX * 2.0**-126) / FP4_MAX)
    groups = round_fp4(groups / scale) * scale
    scale = power_of_two((groups.abs().amax(-1, keepdim=True) / FP4_MAX).clamp(min=1e-4))
    return round_fp4(groups / scale), scale[..., 0]


def key_places(c: dict[str, Any], slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(page, key of the page, place of its scale codes among the page's) of the index's slots."""
    page_keys = c["index_keys"].shape[3]
    page, key = slots.long() // page_keys, slots.long() % page_keys
    return page, key, key % TILE * (page_keys // TILE) + key // TILE


def read_keys(c: dict[str, Any], slots: torch.Tensor) -> torch.Tensor:
    """The index keys [slots, 128] at slots, in fp32."""
    page, key, code = key_places(c, slots)
    values = fp4_values(c["index_keys"].view(U8)[:, 0][page, :, key])
    return (values * code_scale(c["index_key_codes"][:, 0][page, :, code])[..., None]).flatten(1)


def index_query(
    c: dict[str, Any], x: torch.Tensor, projected: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(each row's query heads [rows, heads, 128], the heads' weights [rows, heads]), in fp32; projected is x
    as q_a takes it (projection_input).
    """
    heads = fp8_linear(c, "index_q", query_latent(c, projected)).unflatten(1, (-1, INDEX_DIM))
    values, scale = index_fp4(rotated(heads, turns_at(c, c["positions"])))
    weights = bf16(x @ c["index_head_weight"].float().T)
    return (values * scale[..., None]).flatten(2), bf16(weights * c["index_head_scale"])


def index_scores(
    c: dict[str, Any], query: tuple[torch.Tensor, torch.Tensor], row: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(the score of each compressed entry of the row's context, -inf where the row may not select it;
    the entries' slots). A head's product with a key counts where it is positive.
    """
    heads, weights = query[0][row], query[1][row]
    page_keys, length = c["index_keys"].shape[3], int(c["compressed_lens"][row])
    at = torch.arange(length, device=heads.device)
    slots = c["page_table"][row].long()[at // page_keys] * page_keys + at % page_keys
    parts = [weights @ (heads @ read_keys(c, part).T).relu() for part in slots.split(SCORED_AT_ONCE)]
    scores = torch.cat(parts)
    if "candidate_blocks" in c and length > CANDIDATE_BLOCKS * BLOCK_POSITIONS:
        outside = torch.ones_like(at, dtype=torch.bool)
        blocks = c["candidate_blocks"][row].long()[:, None] * BLOCK_POSITIONS
        within = (blocks + torch.arange(BLOCK_POSITIONS, device=at.device)).flatten()
        outside[within[within < length]] = False
        scores = scores.masked_fill(outside, -torch.inf)
    return scores, slots


def block_scores(scores: torch.Tensor) -> torch.Tensor:
    """The score of each block of 8 positions, its best entry's."""
    missing = -len(scores) % BLOCK_POSITIONS
    blocks = torch.nn.functional.pad(scores, (0, missing), value=-torch.inf)
    return blocks.view(-1, BLOCK_POSITIONS).amax(1)


def best(scores: torch.Tensor, count: int) -> torch.Tensor:
    """The places of the count best scores, or all in order where there are no more."""
    if len(scores) <= count:
        return torch.arange(len(scores), device=scores.device)
    return scores.topk(count).indices


def best_blocks(scores: torch.Tensor) -> torch.Tensor:
    """The blocks a candidate source leaves a row: the one that holds its newest entry, whatever it scores,
    and the best of the others.
    """
    of_blocks = block_scores(scores)
    newest = torch.arange(len(of_blocks), device=scores.device)[-1:]
    return torch.cat((best(of_blocks[:-1], CANDIDATE_BLOCKS - 1), newest))


# ---- The attention and the MoE ----


def query_latent(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    return bf16(normed(fp8_linear(c, "q_a", x), c["q_norm_weight"]))


def attention(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's part of the attention's output on x: each head over the entries its row lists and the
    sink, whose value is 0.
    """
    turns = turns_at(c, c["positions"])
    query = fp8_linear(c, "q_b", query_latent(c, x)).unflatten(1, (-1, c["kv_norm_weight"].shape[0]))
    query, heads = rotated(query, turns), c["q_b_weight"].shape[0] // c["kv_norm_weight"].shape[0]
    lists = [(c["window_cache"], c["window_slots"], c["window_lens"])]
    if "kv_cache" in c:
        lists.append((c["kv_cache"], c["topk_slots"], c["topk_lens"]))
    entries, listed = [], []
    for cache, slots, lens in lists:
        listed.append((slots >= 0) & (torch.arange(slots.shape[1], device=x.device) < lens[:, None]))
        entries.append(read_entries(cache, slots.clamp(min=0)))
    values = torch.cat(entries, dim=1).nan_to_num()  # what is not listed may hold anything
    scores = torch.einsum("rhd,red->rhe", query, values) * values.shape[-1] ** -0.5
    scores = scores.masked_fill(~torch.cat(listed, dim=1)[:, None], -torch.inf)
    sink = c["attn_sink"].view(-1, heads)[dist.get_rank()].expand(len(x), heads)
    weights = torch.cat((scores, sink[:, :, None]), dim=-1).softmax(-1)[..., :-1]
    out = bf16(torch.einsum("rhe,red->rhd", weights, values))
    groups = rotated(out, turns.conj()).flatten(1).unflatten(1, (-1, c["o_a_weight"].shape[1]))
    out = torch.einsum("rgd,god->rgo", groups, c["o_a_weight"].float().unflatten(0, (-1, O_GROUP_ROWS)))
    return fp8_linear(c, "o_b", bf16(out).flatten(1))


def routes(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(each routed expert's score [rows, routed], the experts by score plus correction_bias, best first).
    sglang keeps the router's logits in fp32 for the model's experts, and in bf16 for the draft model's.
    """
    logits = x @ c["router_weight"].float().T
    scores = torch.nn.functional.softplus(logits if logits.shape[1] == ROUTED else bf16(logits)).sqrt()
    biased = scores + c["correction_bias"].float()
    return scores, torch.sort(biased, descending=True, stable=True).indices


def moe(c: dict[str, Any], x: torch.Tensor, scores: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """This rank's part of the MoE's output on x: each row's routed experts [rows, routed_per_row] weighed by
    their scores, and the shared expert, the last, at weight 1. An expert is
    down(silu(min(gate, 10)) * clamp(up, -10, 10)).
    """
    count, width = c["w13_weight"].shape[0], EXPERT_WIDTH // dist.get_world_size()
    weights = scores.gather(1, experts)
    weights = weights / weights.sum(1, keepdim=True) * ROUTED_SCALE
    experts = torch.nn.functional.pad(experts, (0, 1), value=count - 1)
    weights = torch.nn.functional.pad(weights, (0, 1), value=1.0)
    out = torch.zeros_like(x)
    for expert in experts.unique().tolist():
        rows, at = (experts == expert).nonzero(as_tuple=True)
        gate, up = (mxfp8(x[rows]) @ expert_weight(c, "w13", expert).T).chunk(2, dim=1)
        gate, up = gate[:, :width].clamp(max=SWIGLU_LIMIT), up[:, :width].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        value = mxfp8(bf16(torch.nn.functional.silu(gate) * up)) @ expert_weight(c, "w2", expert)[:, :width].T
        out.index_add_(0, rows, weights[rows, at, None] * value)
    return bf16(out)


def expert_weight(c: dict[str, Any], name: str, expert: int) -> torch.Tensor:
    """An expert's weight <name>_weight in fp32, row by row. aiter keeps it in shuffle_weight's tiles and its
    scales in shuffle_scale's order, the columns rounded up to 8; of w13 two halves, the gate's rows and the
    up's, take turns by 16 rows.
    """
    packed = c[f"{name}_weight"].view(U8)[expert]
    n, codes = len(packed), c[f"{name}_codes"]
    tiles = unshuffled(packed).unflatten(0, (-1, 2, TILE))
    scale = codes[expert * n : (expert + 1) * n].view(n // 32, -1, 4, TILE, 2, 2).permute(0, 5, 3, 1, 4, 2)
    scale = scale.flatten(3)[..., : packed.shape[1] * 2 // MX_GROUP]
    if name == "w13":
        tiles, scale = tiles.transpose(0, 1), scale.transpose(0, 1)
    return fp4_values(tiles.flatten(0, 2)) * code_scale(scale.flatten(0, 2)).repeat_interleave(MX_GROUP, 1)


# ---- The layer ----


def run_layer(c: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """The outputs in order, of any of the kinds, by the inputs it is given; what the layer writes of these
    is written.
    """
    streams = entering(c)
    if len(c.get("captured", ())):
        c["captured"].copy_(streams.mean(1))
    x = sublayer_input(streams, c["pre"], c["input_norm_weight"])
    write_window(c, x)
    if "compress_weight" in c:
        compress(c, x)
    is_candidate_source = "compress_weight" in c and "pending_pairs" not in c
    blocks = torch.full((len(x), CANDIDATE_BLOCKS), -1, dtype=torch.int32, device=x.device)
    if "index_keys" in c:
        query = index_query(c, x, x)
        c["topk_slots"].fill_(-1)
        for row in range(len(x)):
            scores, slots = index_scores(c, query, row)
            taken = slots[best(scores, INDEX_TOPK)]
            c["topk_slots"][row, : len(taken)] = taken.int()
            if is_candidate_source:
                taken = best_blocks(scores)
                blocks[row, : len(taken)] = taken.int()

    pre, post, comb = mixes(c, "attn", streams)
    streams = added(group_sum(attention(c, x)), streams, post, comb)
    x = sublayer_input(streams, pre, c["post_norm_weight"])
    scores, experts = routes(c, x)
    mlp_out = moe(c, x, scores, experts[:, : c["routed_per_row"]])
    pre, post, comb = mixes(c, "mlp", streams)
    outputs = (mlp_out.to(BF16), streams.to(BF16), post, comb, pre)
    return (*outputs, blocks) if is_candidate_source else outputs


# ---- What a right kernel may differ in ----

# index scores this close, as a share of the row's largest, two right kernels may order either way: sglang's
# own are up to 0.04 of it from the reference's, by a step in an fp4 value or two of the query
SWAP_WIDTH = 2**-4
# and the experts' scores this close, as a share of the score: about what rounding the logits to bf16 moves
ROUTE_WIDTH = 2**-8

# The SNRs are under the least sglang's own functions gave, the first number, on MI355X over 1900 steps of the
# initializer's, and above what a fault gives, the second.
ADDED = SNRCriterion(min_db=29)  # 32; 16 to 30 where the attention leaves out the row's own entry
MLP_OUT = SNRCriterion(min_db=30)  # 35; 27 with the experts' inputs not quantized
WINDOW_ENTRIES = SNRCriterion(min_db=35)  # 41; 28 with one row's entry a tenth too small
# One fp4 value a step off, 4 for 6 at the most, leaves 24 dB in one compressed entry and 18 in one index key;
# in the steps measured, which write 1 to 16 of them, 36 and 28. Turned by a neighbour's position: 19 and 11.
COMPRESSED_ENTRIES = SNRCriterion(min_db=23)
INDEX_KEYS = SNRCriterion(min_db=17)
UNQUANTIZED = SNRCriterion(min_db=60)  # 75


def selects(taken: torch.Tensor, names: torch.Tensor, scores: torch.Tensor, count: int) -> bool:
    """Whether taken lists the count names of the best scores in any order, or all where there are no more,
    and then -1; a name may stand for another that scores within SWAP_WIDTH of the last one selected.
    """
    count = min(count, len(names))
    taken, rest = taken[:count].long(), taken[count:]
    if (rest != -1).any() or len(taken.unique()) < count or not torch.isin(taken, names).all():
        return False
    if count == len(names):
        return True
    last = scores.topk(count).values[-1]
    width = SWAP_WIDTH * scores[scores.isfinite()].abs().max()
    sure = names[scores > last + width]
    return bool((scores[torch.isin(names, taken)] >= last - width).all() and torch.isin(sure, taken).all())


def projection_input(
    c: dict[str, Any], streams: torch.Tensor, x: torch.Tensor, window_cache: torch.Tensor
) -> torch.Tensor:
    """What the kernel gave q_a and kv, by the entries it wrote to its window_cache: x, the attention's input,
    as sglang does, or x without its norm's division. The norms after q_a and kv divide by the same factor,
    so without the rounding to fp8 between them the two are one; with it they are 28 dB from each other and
    each 31 from the product not rounded (measured on the model's weights).
    """
    undivided = bf16(combined(streams, c["pre"]) * c["input_norm_weight"].float())
    slots = c["window_out_slots"][c["window_out_slots"] != 0]

    def distance(projected: torch.Tensor) -> torch.Tensor:
        write_window(c, projected)
        return (read_entries(c["window_cache"], slots) - read_entries(window_cache, slots)).square().sum()

    return min((undivided, x), key=distance)


def judge_selections(
    c: dict[str, Any], got: dict[str, Any], x: torch.Tensor, projected: torch.Tensor
) -> torch.Tensor:
    """The entries the attention is to be judged on: each row's as the kernel selected them where it may, else
    the reference's. In got, a row that may stand becomes the reference's.
    """
    query = index_query(c, x, projected)
    attended = c["topk_slots"].clone()
    for row in (c["window_out_slots"] != 0).nonzero().flatten().tolist():
        scores, slots = index_scores(c, query, row)
        if selects(got["topk_slots"][row], slots, scores, INDEX_TOPK):
            attended[row] = got["topk_slots"][row]
            got["topk_slots"][row] = c["topk_slots"][row]
        if "candidate_blocks_new" in c:
            blocks, of_blocks = got["candidate_blocks_new"][row], block_scores(scores)
            names = torch.arange(len(of_blocks), device=x.device)
            others = blocks[blocks != names[-1]], names[:-1], of_blocks[:-1], CANDIDATE_BLOCKS - 1
            # not defined where every block is one
            if len(names) <= CANDIDATE_BLOCKS or (len(others[0]) < len(blocks) and selects(*others)):
                blocks.copy_(c["candidate_blocks_new"][row])
    return attended


def nearest_mlp_out(c: dict[str, Any], x: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    """moe's output on x; of a row whose last expert and the next score within ROUTE_WIDTH, that with either,
    the nearer to got.
    """
    scores, experts = routes(c, x)
    count = c["routed_per_row"]
    out = moe(c, x, scores, experts[:, :count])
    last, following = (scores + c["correction_bias"].float()).gather(1, experts[:, count - 1 : count + 1]).T
    near = last - following <= ROUTE_WIDTH * last.abs()
    if near.any():
        others = torch.cat((experts[:, : count - 1], experts[:, count : count + 1]), dim=1)
        swapped, got = moe(c, x[near], scores[near], others[near]), got[near].float()
        nearer = (swapped - got).square().sum(1) < (out[near] - got).square().sum(1)
        out[near] = torch.where(nearer[:, None], swapped, out[near])
    return out.to(BF16)


def written_places(c: dict[str, Any]) -> dict[str, tuple[torch.Tensor, ...]]:
    """By the name of what the layer writes of its caches, the index of the bytes the rows write, those of
    slot 0 among them, where the rows a graph is padded with write.
    """
    places: dict[str, tuple[torch.Tensor, ...]] = {
        "window_cache": entry_bytes(c["window_cache"], c["window_out_slots"])
    }
    if "compress_weight" not in c:
        return places
    completes, slots = c["token_slots"] > 0, c["token_slots"]
    if "pending_pairs" in c:
        odd, size = c["positions"] % 2 == 1, c["ring_size"]
        waits = completes & ~odd
        places["pending_pairs"] = ((c["row_requests"] * size + c["positions"] % size)[waits],)
        completes, slots = completes & odd, slots // 2
    places["kv_cache"] = entry_bytes(c["kv_cache"], slots[completes])
    page, key, code = key_places(c, c["index_out_slots"][c["index_out_slots"] > 0])
    group = torch.arange(c["index_keys"].shape[2], device=page.device)
    page, zero = page[:, None], torch.zeros_like(page)[:, None]
    places["index_keys"] = (page, zero, group, key[:, None])
    places["index_key_codes"] = (page, zero, group, code[:, None])
    return places


def written_values(c: dict[str, Any], values: dict[str, Any]) -> dict[str, torch.Tensor]:
    """What the rows of c wrote of the caches in values, in fp32: the same value may stand at one scale or
    another.
    """
    live = c["window_out_slots"] != 0
    written = {"window_cache": read_entries(values["window_cache"], c["window_out_slots"][live])}
    if "compress_weight" in c:
        ratio = 2 if "pending_pairs" in c else 1
        slots = c["token_slots"][live & (c["positions"] % ratio == ratio - 1)] // ratio
        written["kv_cache"] = read_entries(values["kv_cache"], slots)
        written["index_keys"] = read_keys(values, c["index_out_slots"][c["index_out_slots"] > 0])
    if "pending_pairs" in c:
        written["pending_pairs"] = values["pending_pairs"][written_places(c)["pending_pairs"]]
    return written


class _LayerReference(DistReference):
    """What the five kinds are judged by. The rows a graph is padded with are not judged.

    A layer rounds to fp8 some eight times on the way, and a last-bit difference before a rounding is a whole
    step after it, so each part is judged on what the kernel itself made before it: the attention on the
    entries the kernel selected, the MoE and its hyper-connection on the kernel's own streams. Where two
    orders of the same math round differently, a kernel may have either (projection_input).
    """

    criteria: dict[str, dict[torch.dtype, Any]] = {
        "mlp_out_new": {BF16: MLP_OUT},
        "residual_new": {torch.float32: ADDED},  # what the attention adds to the streams (check)
        "post_new": {torch.float32: FP32_TOLERANCE},
        "comb_new": {torch.float32: FP32_TOLERANCE},
        "pre_new": {torch.float32: FP32_TOLERANCE},
        "window_cache": {torch.float32: WINDOW_ENTRIES},  # written_values
    }

    def run(self, **c: Any) -> tuple[torch.Tensor, ...]:
        return run_layer(c)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but by the class's rules. Every rank has to call it at once, whatever its
        kernel returned: a tensor of another form than the reference's is told wrong and the reference's
        stands in for it.
        """
        c, failures = expected | {"window_cache": expected["window_cache"].clone()}, {}
        got: dict[str, Any] = {}
        for name in self.criteria:
            given, right = _form(actual[name]), _form(c[name])
            if given != right:
                failures[name] = f"{given}, expected {right}"
            source = actual if given == right else c
            got[name] = source[name].clone()

        streams = entering(c)
        x = sublayer_input(streams, c["pre"], c["input_norm_weight"])
        projected = projection_input(c, streams, x, got["window_cache"])
        write_window(c, projected)

        want = {name: c[name] for name in self.criteria}
        written = written_values(c, got), written_values(c, c)
        for name, places in written_places(c).items():
            held, right = _bytes(got[name]), _bytes(c[name])
            held[places] = right[places]
            if not torch.equal(held, right):
                failures[name] = "written where the step does not write"
        got |= written[0]
        want |= written[1]

        attended = c
        if "index_keys" in c:
            attended = c | {"topk_slots": judge_selections(c, got, x, projected)}
        pre, post, comb = mixes(c, "attn", streams)
        output = group_sum(attention(attended, projected))
        carried = added(torch.zeros_like(output), streams, post, comb)
        own = got["residual_new"].float()
        got["residual_new"] = own - carried
        want["residual_new"] = added(output, streams, post, comb) - carried

        x = sublayer_input(own, pre, c["post_norm_weight"])
        want["mlp_out_new"] = nearest_mlp_out(c, x, got["mlp_out_new"])
        want["pre_new"], want["post_new"], want["comb_new"] = mixes(c, "mlp", own)

        live = c["window_out_slots"] != 0
        for name in self.criteria.keys() - written[0].keys() - {"index_key_codes"}:
            if len(got[name]):  # captured may have no rows
                got[name], want[name] = got[name][live], want[name][live]
        found = super().check(got, want)
        return Correctness(metrics=found.metrics, failures=found.failures | failures)


def _form(value: Any) -> str:
    if not isinstance(value, torch.Tensor):
        return type(value).__name__
    return f"{tuple(value.shape)}, {value.dtype}, {value.device}"


def _bytes(t: torch.Tensor) -> torch.Tensor:
    """t as it can be indexed and compared: torch does neither with fp4."""
    return t if t.dtype == torch.float32 else t.view(U8)


class _IndexLayerReference(_LayerReference):
    """Of a layer that selects the entries it attends: topk_slots by judge_selections' rule."""

    criteria = _LayerReference.criteria | {"topk_slots": {torch.int32: EqualCriterion()}}


class _SourceLayerReference(_IndexLayerReference):
    """Of a layer that writes the compressed KV and its index before it selects."""

    criteria = _IndexLayerReference.criteria | {
        "kv_cache": {torch.float32: COMPRESSED_ENTRIES},
        "index_keys": {torch.float32: INDEX_KEYS},  # with their scales
        "index_key_codes": {U8: EqualCriterion()},  # of the keys the step does not write
    }


class DeepseekV41WindowLayerReference(_LayerReference):
    """Of a layer that attends its window alone."""


class DeepseekV41SparseLayerReference(_LayerReference):
    """Of a layer that attends a selection given it."""

    criteria = _LayerReference.criteria | {"captured": {BF16: UNQUANTIZED}}


class DeepseekV41IndexLayerReference(_IndexLayerReference):
    """Of a layer that selects within the candidate source's blocks."""


class DeepseekV41PairSourceLayerReference(_SourceLayerReference):
    """Of a layer that writes an entry for two tokens."""

    criteria = _SourceLayerReference.criteria | {"pending_pairs": {torch.float32: UNQUANTIZED}}


class DeepseekV41CandidateSourceLayerReference(_SourceLayerReference):
    """Of the layer that writes an entry a token and leaves the blocks to select within."""

    criteria = _SourceLayerReference.criteria | {"candidate_blocks_new": {torch.int32: EqualCriterion()}}
