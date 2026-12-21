# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Tensor, Workload
from aklr.plugins.sglang.monokernels.kimi_k3.moe.reference import (
    E8M0_BIAS,
    E8M0_ONE,
    LANE_BYTES,
    LANE_ROWS,
    LANES,
    MX_BLOCK,
    ROUTED,
    SCALE_PAD,
    SHUFFLED,
)

EXPERTS_AT_ONCE = 32
FAVOURED, BIAS = 32, 0.5  # experts the correction bias lifts, and by how much
LIFTED = ROUTED // 4  # of the favoured experts, a row's routed ones
# the logits of a row's routed experts the bias leaves alone, of those it lifts and of the favoured it does
# not route to; the others' are 0, a score of 0.5
ROUTE_LOGITS, LIFTED_LOGITS, HELD_OUT = (1.0, 2.5), (-2.2, -1.2), -4.0
# an MXFP4 block's scale is the least that holds its values, down by 0 to GAIN_STEPS - 1 powers of two
GAIN_STEPS = 3
# the score the attention-residual read gives the prefix and each bank row is drawn in this span, about
READ_SCORES = (-1.0, 2.0)
PART_SIZE = 0.5  # of each of the three parts the layer's end adds to a stream of size 1
SITU_SIZE = 0.6  # SiTU's output's size on unit normal gate and up, about
# the bounds between the e2m1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


class KimiK3MoeInitializer(Initializer):
    """A group for each step of the workload's traces (_steps), shaped as sglang's tensors are.

    A trace is of a model's layers, files beside this one: its first line what it is of, then a line per
    kind of layer, [n_blocks, new_block], the bank's rows the layer reads and whether it started a block,
    in which case it has no prefix.

        {"model": "Kimi-K3", "layers": "..."}
        [1, false]
        [2, true]

    The same on every rank, drawn from the seed alone: the prefix, the bank, the norms, the read's
    projection, the router and its bias, the latent down and up projections. Each rank's own: core, o_proj
    and the shared and routed experts, its shard of them. The weights are the same in every group.

    The shared experts' gate_up, the router's and the latent down projection's weights are views of one
    tensor, one under another, as sglang merges them.

    The prefix and every bank row are normal but for their part in the span of the router's rows and the
    read's score weight, which gives each row of the step its logits and each of them a read score of its
    own draw (READ_SCORES); o_proj's output has no part in that span, so its score is 0 and it routes
    nowhere. The logits are drawn under what the read's mix multiplies them by (_read_gain).

    A row routes to 16 experts of its own draw: 12 the bias leaves alone, their scores over the others' 0.5
    (ROUTE_LOGITS), and LIFTED of the FAVOURED ones the bias lifts by BIAS, their scores under 0.5 and
    severalfold under the 12's (LIFTED_LOGITS), which only the bias routes to. The 16th biased score is
    0.05 or more over the 17th.

    The experts' weights are normal at fan_in ** -0.5 in MXFP4, each 32 columns of a row at the least
    power of two that holds them, those scales then drawn apart (GAIN_STEPS), and shuffled as aiter's
    shuffle_weight and shuffle_scale leave gate-up interleaved experts, the scales' rows padded with 1.
    The other weights are sized so the attention, the shared experts and the routed experts each add about
    half the stream's size to it.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        names = self.definition.inputs
        axes = {axis.name for arg in names.values() if isinstance(arg, Tensor) for axis in arg.shape}
        n = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        if axes - n.keys():
            raise NotImplementedError(f"a workload that fixes no size of {sorted(axes - n.keys())}")
        # the weights first, then the steps in turn: every tensor is drawn in this order from the two
        # generators, and another order gives a seed other groups
        draws = _Draws(seed)
        weights, span = _weights(n, draws)
        favoured = weights["correction_bias"] > 0
        groups = []
        for n_blocks, new_block in _steps(workload, n["bank_rows"]):
            group = _step_inputs(n, draws, span, favoured, n_blocks, new_block) | weights
            groups.append({name: group[name] for name in names})
        return groups


class _Draws:
    """The two generators a rank draws its tensors from, both on its device, and the draws made of them:
    shared is seeded alike on every rank, and so draws the same values on each; own is seeded by the rank.
    """

    def __init__(self, seed: int) -> None:
        self.device = torch.get_default_device()
        self.ranks = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        self.shared = torch.Generator(device=self.device).manual_seed(seed)  # the same on every rank
        self.own = torch.Generator(device=self.device).manual_seed(seed + 1 + rank)

    def normal(self, *shape: int, of: torch.Generator) -> torch.Tensor:
        return torch.randn(*shape, generator=of, device=self.device)

    def between(self, span: tuple[float, float], *shape: int) -> torch.Tensor:
        """Uniform in span, the same on every rank."""
        least, most = span
        return least + (most - least) * torch.rand(*shape, generator=self.shared, device=self.device)

    def norm_weight(self, size: int) -> torch.Tensor:
        return (1 + 0.1 * self.normal(size, of=self.shared)).to(torch.bfloat16)

    def mxfp4_weights(self, count: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(bytes [count, rows, cols / 2], scales [count, rows, cols / 32]) of count experts' weights of
        this rank, row-major.
        """
        weight = self.normal(count, rows, cols, of=self.own) * cols**-0.5
        blocks = weight.view(count, rows, -1, MX_BLOCK)
        # the largest e2m1 magnitude is 6 = 1.5 * 2 ** 2
        exponent = torch.frexp(blocks.abs().amax(-1)).exponent - 3
        exponent -= torch.randint(
            GAIN_STEPS, exponent.shape, generator=self.own, device=self.device, dtype=exponent.dtype
        )
        scaled = blocks / torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)[..., None]
        bounds = torch.tensor(E2M1_BOUNDS, device=self.device)
        codes = torch.bucketize(scaled.abs(), bounds).to(torch.uint8) | ((scaled < 0).to(torch.uint8) << 3)
        codes = codes.view(count, rows, cols // 2, 2)
        return codes[..., 0] | (codes[..., 1] << 4), (exponent + E8M0_BIAS).to(torch.uint8)


def _weights(
    n: dict[str, int], draws: _Draws
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """(weights, span): a layer's weights, the same in every group, and _span's of them; n are the sizes of
    the axes.
    """
    d_model, d_latent, routed = n["d_model"], n["d_latent"], n["routed"]
    shared_rows, d_shared = n["shared_gate_up_rows"], n["d_shared_inter"]
    gate_up_rows, d_inter = n["gate_up_rows"], 2 * n["inter_bytes"]
    if 2 * n["latent_bytes"] != d_latent or gate_up_rows != 2 * d_inter:
        raise ValueError(f"{n}: the experts' weights are not of the latent and intermediate sizes")
    weights: dict[str, torch.Tensor] = {}
    weights["res_proj_weight"] = (draws.normal(n["one"], d_model, of=draws.shared) * d_model**-0.5).to(
        torch.bfloat16
    )
    weights["res_norm_weight"] = draws.norm_weight(d_model)
    weights["post_norm_weight"] = draws.norm_weight(d_model)
    # sglang's _front_w: the three weights the MoE reads its input through, one under another
    front = torch.empty(shared_rows + routed + d_latent, d_model, dtype=torch.bfloat16, device=draws.device)
    front[shared_rows:] = draws.normal(routed + d_latent, d_model, of=draws.shared) * d_model**-0.5
    front[:shared_rows] = draws.normal(shared_rows, d_model, of=draws.own) * d_model**-0.5
    weights["shared_gate_up_weight"] = front[:shared_rows]
    weights["router_weight"] = front[shared_rows : shared_rows + routed]
    weights["latent_down_weight"] = front[shared_rows + routed :]
    favoured = torch.randperm(routed, generator=draws.shared, device=draws.device)[:FAVOURED]
    weights["correction_bias"] = torch.zeros(routed, device=draws.device).index_fill_(0, favoured, BIAS)
    weights["latent_norm_weight"] = draws.norm_weight(d_latent)
    weights["latent_up_weight"] = (
        draws.normal(d_model, d_latent, of=draws.shared) * (PART_SIZE * d_latent**-0.5)
    ).to(torch.bfloat16)
    span, onto = _span(weights)
    o_gain = PART_SIZE * (n["o_cols"] * draws.ranks) ** -0.5
    o_weight = draws.normal(d_model, n["o_cols"], of=draws.own) * o_gain
    weights["o_weight"] = (o_weight - onto.T @ (span @ o_weight)).to(torch.bfloat16)
    weights["shared_down_weight"] = (
        draws.normal(d_model, d_shared, of=draws.own)
        * (PART_SIZE / SITU_SIZE * (d_shared * draws.ranks) ** -0.5)
    ).to(torch.bfloat16)
    w13 = [draws.mxfp4_weights(some, gate_up_rows, d_latent) for some in _counts(routed)]
    w2 = [draws.mxfp4_weights(some, d_latent, d_inter) for some in _counts(routed)]
    weights["w13_weight"] = _marked(torch.cat([_shuffled(weight, True) for weight, _ in w13]))
    weights["w13_scale"] = torch.cat([_shuffled_scale(scale, True) for _, scale in w13])
    weights["w2_weight"] = _marked(torch.cat([_shuffled(weight, False) for weight, _ in w2]))
    weights["w2_scale"] = torch.cat([_shuffled_scale(scale, False) for _, scale in w2])
    return weights, (span, onto)


def _span(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """(span, onto): the router's rows as the read's mix meets them, past post_norm's weight, then the
    read's score weight; and what turns a row's products with them into the row that has them.
    """
    router = weights["router_weight"].float() * weights["post_norm_weight"].float()
    score = weights["res_proj_weight"].float() * weights["res_norm_weight"].float()
    span = torch.cat([router, score])
    return span, torch.linalg.solve(span @ span.T, span)


def _step_inputs(
    n: dict[str, int],
    draws: _Draws,
    span: tuple[torch.Tensor, torch.Tensor],
    favoured: torch.Tensor,
    n_blocks: int,
    new_block: bool,
) -> dict[str, Any]:
    """What a step gives the layer's end: the attention's output of this rank, the prefix (none where the
    layer started a block), the bank, and how many of its rows the layer reads. span is _span's, favoured
    the experts the bias lifts.
    """
    rows, routed, device = n["rows"], n["routed"], draws.device
    of_span, onto = span
    # a row's routed experts: the first of its own order of the favoured, and of the others
    order = torch.rand(rows, routed, generator=draws.shared, device=device)
    lifted = order.masked_fill(~favoured, 2).argsort(dim=1)[:, :LIFTED]
    others = order.masked_fill(favoured, 2).argsort(dim=1)[:, : ROUTED - LIFTED]
    logits = torch.where(favoured, HELD_OUT, 0.0).repeat(rows, 1)
    logits.scatter_(1, lifted, draws.between(LIFTED_LOGITS, rows, LIFTED))
    logits.scatter_(1, others, draws.between(ROUTE_LOGITS, rows, ROUTED - LIFTED))
    # the prefix, then the bank's rows: each of size 1 about, so its product with the score weight its score
    held = 1 + n["bank_rows"]
    scores = draws.between(READ_SCORES, rows, held, 1)
    logits /= _read_gain(scores[..., 0], n_blocks, new_block)
    wanted = torch.cat([logits[:, None].expand(rows, held, routed), scores], dim=-1)
    stream = draws.normal(rows, held, n["d_model"], of=draws.shared)
    stream = (stream - (stream @ of_span.T - wanted) @ onto).to(torch.bfloat16)
    return {
        "core": draws.normal(rows, n["o_cols"], of=draws.own).to(torch.bfloat16),
        "prefix": None if new_block else stream[:, 0].contiguous(),
        "bank": stream[:, 1:].contiguous(),
        "n_blocks": n_blocks,
    }


def _read_gain(scores: torch.Tensor, n_blocks: int, new_block: bool) -> torch.Tensor:
    """What the read multiplies a row's logits by, [rows, 1], about: it mixes the bank's first n_blocks rows
    and the stream by the softmax of their scores, each about normal of its own, the stream with o_proj's
    output of PART_SIZE on it and, of a layer that started a block, nothing else; its RMSNorm then sizes the
    mix 1. scores are the prefix's, then the bank rows'.
    """
    square = PART_SIZE**2 + (0.0 if new_block else 1.0)  # the stream's mean square
    of_stream = scores[:, :1] * (0.0 if new_block else square**-0.5)
    mix = torch.softmax(torch.cat([scores[:, 1 : 1 + n_blocks], of_stream], dim=1), dim=1)
    kept = 1 - mix[:, -1:] if new_block else 1.0  # of the logits: o_proj's output has none
    return kept * (mix[:, :-1].square().sum(1, keepdim=True) + square * mix[:, -1:].square()).rsqrt()


def _counts(experts: int) -> list[int]:
    """experts in EXPERTS_AT_ONCE's: an fp32 draft of every expert at once would not fit beside the rest."""
    return [min(EXPERTS_AT_ONCE, experts - at) for at in range(0, experts, EXPERTS_AT_ONCE)]


def _shuffled(weight: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """Row-major MXFP4 bytes [e, n, k / 2] as aiter's shuffle_weight leaves gate-up interleaved experts: in
    tiles of 16 rows by 64 bytes, a tile's bytes in 4 lanes of 16 rows of 16 bytes; of a gate_up weight,
    whose rows are the gate's then the up's, the gate's tile of rows, then the up's.
    """
    e, n, width = weight.shape
    across = width // (LANES * LANE_BYTES)
    if gate_up:
        tiles = weight.view(e, 2, n // (2 * LANE_ROWS), LANE_ROWS, across, LANES, LANE_BYTES)
        return tiles.permute(0, 2, 1, 4, 5, 3, 6).reshape(e, n, width)
    tiles = weight.view(e, n // LANE_ROWS, LANE_ROWS, across, LANES, LANE_BYTES)
    return tiles.permute(0, 1, 3, 4, 2, 5).reshape(e, n, width)


def _shuffled_scale(scale: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """Row-major scales [e, n, k / 32] as aiter's shuffle_scale leaves gate-up interleaved experts',
    [e * n, k / 32 padded with 1 to a multiple of 8]: in tiles of 32 rows by 8 scales, a tile's
    [scale % 4, row % 16, scale // 4, pair], the pair the tile's two halves of 16 rows, or, of a gate_up
    weight, the gate's and the up's 16 rows.
    """
    e, n, width = scale.shape
    padded = scale.new_full((e, n, -(-width // SCALE_PAD) * SCALE_PAD), E8M0_ONE)
    padded[..., :width] = scale
    across = padded.shape[-1] // SCALE_PAD
    if gate_up:
        tiles = padded.view(e, 2, n // (2 * LANE_ROWS), LANE_ROWS, across, 2, 4)
        return tiles.permute(0, 2, 4, 6, 3, 5, 1).reshape(e * n, -1)
    tiles = padded.view(e, n // (2 * LANE_ROWS), 2, LANE_ROWS, across, 2, 4)
    return tiles.permute(0, 1, 4, 6, 3, 5, 2).reshape(e * n, -1)


def _marked(weight: torch.Tensor) -> torch.Tensor:
    """A shuffled weight with the mark aiter's shuffle_weight leaves on it, which sglang's calls read."""
    setattr(weight, SHUFFLED, True)
    return weight


def _steps(workload: Workload, bank_rows: int) -> list[tuple[int, bool]]:
    """The steps the workload is made at, each (n_blocks, new_block): every step of its traces, files beside
    this one. Raises ValueError for a step no layer has: its n_blocks not 1 to the bank's rows.
    """
    if not workload.traces:
        raise NotImplementedError("which rows of the bank a layer reads, and its prefix, is in a trace")
    steps: list[tuple[int, bool]] = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *its_steps = (json.loads(line) for line in lines if line.strip())
        steps += [(int(n_blocks), bool(new_block)) for n_blocks, new_block in its_steps]
    for rows_read, _ in steps:
        if not 1 <= rows_read <= bank_rows:
            raise ValueError(f"n_blocks {rows_read}: a layer reads 1 to {bank_rows} rows of the bank")
    return steps
