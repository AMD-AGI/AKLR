# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of a Kimi-K3 MoE layer from its attention's output on, and the constants its baseline,
initializer and operator share.
"""

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import FP8_E4M3_SNR
from aklr.core.operator.reference import Correctness

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
EPS = 1e-5  # every RMSNorm's
ROUTED = 16  # routed experts a row
BETA, LINEAR_BETA = 4.0, 25.0  # SiTU's: the gate's and the up's soft caps
MX_BLOCK = 32  # values an MXFP4 or MXFP8 scale is for
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)
E8M0_ONE = 0x7F
SCALE_PAD = 8  # aiter pads a row's scales with 1 to a multiple of this
LANE_ROWS, LANE_BYTES = 16, 16  # aiter's tile: 16 rows of 16 bytes, 4 such side by side
LANES = 4
SHUFFLED = "is_shuffled"  # the mark aiter's shuffle_weight leaves on a weight
# an fp4 e2m1 code's value: 3 bits of magnitude, then the sign
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def rstd(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm's factor of each row of x."""
    return (x.square().mean(-1, keepdim=True) + EPS).rsqrt()


def situ(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SiTU: the gate soft-capped at BETA times its sigmoid, times the up soft-capped at LINEAR_BETA."""
    return BETA * torch.tanh(gate / BETA) * torch.sigmoid(gate) * LINEAR_BETA * torch.tanh(up / LINEAR_BETA)


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes an MXFP4 GEMM's input to MXFP8: each 32 values of a row in E4M3 at the least
    power of two not under their amax / 448, in fp32.
    """
    blocks = x.unflatten(-1, (-1, MX_BLOCK))
    mantissa, exponent = torch.frexp(blocks.abs().amax(-1, keepdim=True) * (1.0 / FP8_MAX))
    # amax / 448 = mantissa * 2 ** exponent, mantissa in [0.5, 1): a power of two has mantissa 0.5
    scale = torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).to(exponent.dtype))
    return ((blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale).flatten(-2)


def fp4_values(packed: torch.Tensor) -> torch.Tensor:
    """The values of fp4 e2m1 codes packed two a byte, the low half first: [..., k / 2] bytes to [..., k]
    fp32.
    """
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    magnitude = torch.tensor(E2M1, device=packed.device)[codes & 7]
    return torch.where(codes >= 8, -magnitude, magnitude)


def expert_weights(c: dict[str, Any], expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate_up [2 * d_inter, d_latent], down [d_latent, d_inter]) of one routed expert, row-major in fp32:
    its MXFP4 weights as sglang holds them after aiter's shuffle_weight and shuffle_scale of gate-up
    interleaved experts, each e2m1 value times its row's scale for its 32 columns. gate_up's rows are the
    gate's, then the up's.
    """
    w13, w2 = c["w13_weight"], c["w2_weight"]
    experts, gate_up_rows, latent_bytes = w13.shape
    d_latent, inter_bytes = w2.shape[1:]
    halves, k13 = gate_up_rows // (2 * LANE_ROWS), latent_bytes // (LANES * LANE_BYTES)
    tiles, k2 = d_latent // LANE_ROWS, inter_bytes // (LANES * LANE_BYTES)
    # w13: [row tile, gate or up, byte tile, lane, row, byte]; w2: [row tile, byte tile, lane, row, byte]
    gate_up = w13[expert].view(halves, 2, k13, LANES, LANE_ROWS, LANE_BYTES).permute(1, 0, 4, 2, 3, 5)
    down = w2[expert].view(tiles, k2, LANES, LANE_ROWS, LANE_BYTES).permute(0, 3, 1, 2, 4)
    # scales, 8 a tile: [row tile, scale tile, scale % 4, row, scale // 4, pair], the pair a row tile's two
    # halves of 16 rows in w2, the gate and the up in w13
    s13, s2 = c["w13_scale"].shape[1] // SCALE_PAD, c["w2_scale"].shape[1] // SCALE_PAD
    gate_up_scale = c["w13_scale"].view(experts, halves, s13, 4, LANE_ROWS, 2, 2)[expert]
    gate_up_scale = gate_up_scale.permute(5, 0, 3, 1, 4, 2).reshape(gate_up_rows, -1)
    down_scale = c["w2_scale"].view(experts, tiles // 2, s2, 4, LANE_ROWS, 2, 2)[expert]
    down_scale = down_scale.permute(0, 5, 3, 1, 4, 2).reshape(d_latent, -1)
    return (
        _scaled(fp4_values(gate_up.reshape(gate_up_rows, latent_bytes)), gate_up_scale),
        _scaled(fp4_values(down.reshape(d_latent, inter_bytes)), down_scale),
    )


def _scaled(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """values [n, k] times their e8m0 scales [n, at least k / 32], one for each 32 columns of a row."""
    exponent = scales[:, : values.shape[1] // MX_BLOCK].int() - E8M0_BIAS
    factor = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)
    return values * factor.repeat_interleave(MX_BLOCK, dim=1)


def group_sum(own: torch.Tensor) -> torch.Tensor:
    """The ranks' tensors summed in rank order, in fp32."""
    of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(of_ranks, own)
    return torch.stack(of_ranks).sum(dim=0)


def stream_and_read(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(p, x): the stream with the attention's output on it, and the MoE's input, the attention-residual
    read of the bank's first n_blocks rows and p, normalized by post_attention_layernorm.
    """
    attention = bf16(group_sum(bf16(c["core"].float() @ c["o_weight"].float().T)))
    p = attention if c["prefix"] is None else bf16(c["prefix"].float() + attention)
    rows = torch.cat([c["bank"][:, : c["n_blocks"]].float(), p[:, None]], dim=1)
    score_weight = c["res_proj_weight"].float().view(-1) * c["res_norm_weight"].float()
    scores = (rows @ score_weight) * rstd(rows).squeeze(-1)
    mix = (torch.softmax(scores, dim=-1)[..., None] * rows).sum(dim=1)
    return p, bf16(mix * rstd(mix) * c["post_norm_weight"].float())


def routes(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(experts [rows, 16], weights alike): each row's ROUTED experts by sigmoid score plus correction_bias,
    the lower index first among equals, weighed by their scores over the scores' sum. The logits are fp32.
    """
    scores = (x @ c["router_weight"].float().T).sigmoid()
    biased = scores + c["correction_bias"].float()
    ids = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :ROUTED]
    weights = scores.gather(-1, ids)
    return ids, weights / weights.sum(-1, keepdim=True)


def routed_experts(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's part of the routed experts' weighted sum in the latent space, before the group's sum: an
    expert down(situ(gate(z), up(z))) on the latent input z = latent_down(x) in bf16, its weights MXFP4,
    each of its two linears' inputs in MXFP8.
    """
    ids, weights = routes(c, x)
    z = mxfp8(bf16(x @ c["latent_down_weight"].float().T))
    out = torch.zeros_like(z)
    for e in ids.unique().tolist():
        rows, at = (ids == e).nonzero(as_tuple=True)
        gate_up, down = expert_weights(c, e)
        gate, up = (z[rows] @ gate_up.T).chunk(2, dim=-1)
        out.index_add_(0, rows, weights[rows, at, None] * (mxfp8(situ(gate, up)) @ down.T))
    return bf16(out)


def shared_experts(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's part of the shared experts' output, before the group's sum: down(situ(gate, up)), gate
    and up the halves of gate_up's fp32 output, the activation in bf16.
    """
    gate, up = (x @ c["shared_gate_up_weight"].float().T).chunk(2, dim=-1)
    return bf16(bf16(situ(gate, up)) @ c["shared_down_weight"].float().T)


def layer(c: dict[str, Any]) -> torch.Tensor:
    """layer_out: the stream leaving the layer."""
    p, x = stream_and_read(c)
    latent = bf16(group_sum(routed_experts(c, x)))
    shared = bf16(group_sum(shared_experts(c, x)))
    weighed = bf16(latent * c["latent_norm_weight"].float())
    up = bf16(rstd(latent) * (weighed @ c["latent_up_weight"].float().T))
    return (up + shared + p).to(torch.bfloat16)


class KimiK3MoeReference(DistReference):
    """The layer's end by its math, each tensor sglang holds in bf16 rounded to bf16, the routed experts'
    inputs quantized as aiter quantizes them, the sums in fp32: o_proj and the group's sum onto the stream;
    the attention-residual read; the router and its top 16; the latent down projection; the shared and the
    routed experts; the group's sums; the latent RMSNorm and up projection, the projection's input rounded
    before the row's 1/rms as sglang's k3_latent_tail rounds it; the final sum.

    layer_out is held to an SNR of what the layer's end adds to the stream it is given (check). The routed
    experts round to E4M3 twice on the way, so the floor is that of an fp8 computation: sglang's own code
    is 38 to 39 dB from this reference in what its layer's end adds (measured on MI355X, 8 ranks, 8 rows,
    each of the 15 kinds of layer).
    """

    ADDED = FP8_E4M3_SNR
    criteria = {
        # of layer_out - prefix, in fp32 (check); under bf16 for a layer_out that is not as defined, or of
        # a layer that started a block, whose prefix is empty
        "layer_out": {torch.float32: ADDED, torch.bfloat16: ADDED},
    }

    def run(self, **c: Any) -> torch.Tensor:
        return layer(c)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but layer_out is compared as what the layer's end adds to the stream,
        layer_out - prefix: the prefix is handed through as it is, and with it in the measure the same
        error reads the smaller the larger the prefix is.
        """
        out, got, prefix = expected["layer_out"], actual["layer_out"], expected["prefix"]
        as_defined = isinstance(got, torch.Tensor) and (got.shape, got.dtype, got.device) == (
            out.shape,
            out.dtype,
            out.device,
        )
        if prefix is None or not as_defined:
            return super().check(actual, expected)
        stream = prefix.float()
        return super().check(
            actual | {"layer_out": got.float() - stream}, expected | {"layer_out": out.float() - stream}
        )
