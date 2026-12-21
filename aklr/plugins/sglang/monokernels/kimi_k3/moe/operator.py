# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The end of a Kimi-K3 MoE layer, from its attention's output to the stream it leaves: one operator for the
model's 92 MoE layers, whichever their attention (KDA or MLA).
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.kimi_k3.moe.baseline import KimiK3MoeBaseline
from aklr.plugins.sglang.monokernels.kimi_k3.moe.initializer import KimiK3MoeInitializer
from aklr.plugins.sglang.monokernels.kimi_k3.moe.reference import SHUFFLED, KimiK3MoeReference

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
UINT8 = (torch.uint8,)

rows = Axis(name="rows", description="tokens of the step, a row each")
d_model = Axis(name="d_model", description="values of the stream's row: 7168")
o_cols = Axis(name="o_cols", description="o_proj's inputs: this rank's heads' outputs")
bank_rows = Axis(name="bank_rows", description="rows of the bank a token has, one a block of 12 layers: 8")
one = Axis(name="one", description="1, as sglang shapes the tensor")
routed = Axis(name="routed", description="routed experts: 896")
d_latent = Axis(name="d_latent", description="values of the latent space the routed experts work in: 3584")
shared_gate_up_rows = Axis(
    name="shared_gate_up_rows", description="the shared experts' gate and up outputs on this rank"
)
d_shared_inter = Axis(
    name="d_shared_inter", description="the shared experts' intermediate size on this rank: 768 of 6144"
)
gate_up_rows = Axis(
    name="gate_up_rows", description="a routed expert's gate and up outputs on this rank: 2 * 384 of 3072"
)
latent_bytes = Axis(name="latent_bytes", description="bytes of d_latent fp4 values: d_latent / 2")
inter_bytes = Axis(
    name="inter_bytes", description="bytes of a routed expert's intermediate fp4 values on this rank: 192"
)
w13_scale_rows = Axis(name="w13_scale_rows", description="routed * gate_up_rows")
latent_scales = Axis(name="latent_scales", description="scales of a w13 row, one for 32 values: 112")
w2_scale_rows = Axis(name="w2_scale_rows", description="routed * d_latent")
inter_scales = Axis(
    name="inter_scales", description="scales of a w2 row, one for 32 values, padded with 1 to 8s: 16"
)


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


def _own(what: str) -> str:
    return f"{what}; this rank's shard"


def _norm(axis: Axis, of: str) -> Tensor:
    return Tensor(shape=(axis,), dtypes=BF16, description=_every(f"{of}'s weight"))


LAYOUT = (
    ", as aiter's shuffle_weight leaves a gate-up interleaved expert's (marked is_shuffled): in tiles of 16"
    " rows by 64 bytes, a tile's bytes [byte // 16, row, byte % 16]"
)
SCALE_LAYOUT = (
    ", an e8m0 byte for each 32 values of a row, as aiter's shuffle_scale leaves them: in tiles of 32 rows by"
    " 8 scales, a tile's [scale % 4, row % 16, scale // 4, "
)

# the inputs in the order of the function, the tensors sglang's own, as it holds them; prefix, which a layer
# that starts a block leaves out, is the last: an input that may be left out follows those that may not
INPUTS: dict[str, Tensor | Scalar] = {
    "core": Tensor(
        shape=(rows, o_cols),
        dtypes=BF16,
        description=_own("the attention's output before o_proj, this rank's heads'"),
    ),
    "bank": Tensor(
        shape=(rows, bank_rows, d_model),
        dtypes=BF16,
        description=_every(
            "each token's bank: the embedding, then the sum of each block of layers' outputs, n_blocks rows"
            " so far; the rows past them unset"
        ),
    ),
    "n_blocks": Scalar(type=int, description="rows of the bank that are set: 1 to bank_rows"),
    "o_weight": Tensor(shape=(d_model, o_cols), dtypes=BF16, description=_own("o_proj's weight")),
    "res_proj_weight": Tensor(
        shape=(one, d_model),
        dtypes=BF16,
        description=_every("the projection that scores a row of the MLP-side read (mlp_res_proj)"),
    ),
    "res_norm_weight": _norm(d_model, "the RMSNorm before that projection (mlp_res_norm)"),
    "post_norm_weight": _norm(d_model, "post_attention_layernorm"),
    "router_weight": Tensor(shape=(routed, d_model), dtypes=BF16, description=_every("the router's weight")),
    "correction_bias": Tensor(
        shape=(routed,), dtypes=FP32, description=_every("added to an expert's score to rank it")
    ),
    "latent_down_weight": Tensor(
        shape=(d_latent, d_model),
        dtypes=BF16,
        description=_every("the projection into the latent space (routed_expert_down_proj)"),
    ),
    "shared_gate_up_weight": Tensor(
        shape=(shared_gate_up_rows, d_model),
        dtypes=BF16,
        description=_own("the shared experts' gate_up weight, the gate's rows then the up's"),
    ),
    "shared_down_weight": Tensor(
        shape=(d_model, d_shared_inter), dtypes=BF16, description=_own("the shared experts' down weight")
    ),
    "w13_weight": Tensor(
        shape=(routed, gate_up_rows, latent_bytes),
        dtypes=UINT8,
        description=_own(
            "the routed experts' gate_up weights in MXFP4, two e2m1 values a byte, the low half first"
            + LAYOUT
            + ", the gate's 16 rows then the up's"
        ),
    ),
    "w13_scale": Tensor(
        shape=(w13_scale_rows, latent_scales),
        dtypes=UINT8,
        description=_own("w13_weight's scales" + SCALE_LAYOUT + "gate or up]"),
    ),
    "w2_weight": Tensor(
        shape=(routed, d_latent, inter_bytes),
        dtypes=UINT8,
        description=_own("the routed experts' down weights in MXFP4, as w13_weight" + LAYOUT),
    ),
    "w2_scale": Tensor(
        shape=(w2_scale_rows, inter_scales),
        dtypes=UINT8,
        description=_own("w2_weight's scales" + SCALE_LAYOUT + "row // 16 % 2]"),
    ),
    "latent_norm_weight": _norm(d_latent, "the RMSNorm after the routed experts (routed_expert_norm)"),
    "latent_up_weight": Tensor(
        shape=(d_model, d_latent),
        dtypes=BF16,
        description=_every("the projection out of the latent space (routed_expert_up_proj)"),
    ),
    "prefix": Tensor(
        shape=(rows, d_model),
        dtypes=BF16,
        optional=True,
        description=_every(
            "the stream the layer's MLP side is given, without the attention's output: the sum of this"
            " block's layers' outputs so far; None where the layer started a block, which has none yet"
        ),
    ),
}

LAYER_OUT = Tensor(
    shape=(rows, d_model),
    dtypes=BF16,
    mutable=True,
    description=_every(
        "the stream leaving the layer, the next layer's prefix: p and the MoE's output, the sum of this"
        " block's layers' outputs with this layer's"
    ),
)

DESCRIPTION = (
    "The end of one of Kimi-K3's MoE layers in a decode or verify step, run on every rank of a TP group at"
    " once, from its attention's output core on: a = the group's sum of core @ o_weight^T, in bf16; the"
    " stream p = prefix + a in bf16, or a where prefix is None. The MLP-side attention-residual read: of"
    " bank's first n_blocks rows and p, a row r scored (r . (res_norm_weight * res_proj_weight)) *"
    " rsqrt(mean(r^2) + eps), the rows mixed by the softmax of their scores, and x = RMSNorm(mix) *"
    " post_norm_weight in bf16; the bank is not written. The router: scores = sigmoid(x @ router_weight^T)"
    " in fp32, a row's 16 experts those of the highest score + correction_bias, the lower index first among"
    " equals, weighed by their scores over the scores' sum. The routed experts, in a latent space: z = x @"
    " latent_down_weight^T in bf16; an expert's output w2(situ(gate, up)), gate and up the halves of w13(z),"
    " its weights MXFP4 and the inputs of both its linears quantized to MXFP8 (each 32 values of a row in"
    " E4M3 at the least power of two not under their amax / 448); this rank's sum of a row's experts'"
    " outputs by their weights in bf16. The shared experts: shared_down(situ(gate, up)), gate and up the"
    " halves of x @ shared_gate_up_weight^T in fp32, the activation in bf16. situ(g, u) = 4 tanh(g / 4)"
    " sigmoid(g) * 25 tanh(u / 25). Then latent and shared, the group's sums of the ranks' routed and shared"
    " outputs in bf16; n = latent * latent_norm_weight in bf16, up = (n @ latent_up_weight^T) *"
    " rsqrt(mean(latent^2) + eps) in bf16, the latent's RMSNorm with the projection's input rounded before"
    " the row's factor, and layer_out = up + shared + p, summed in fp32, in bf16. Every RMSNorm's eps is"
    " 1e-5. An input is either the same on every rank or this rank's shard of a weight split across the"
    " group, as each says; layer_out is the same on every rank."
)


class KimiK3Moe(DistOperator):
    """The end of a Kimi-K3 MoE layer, from its attention's output on."""

    name = "sglang.kimi_k3_moe@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(description=DESCRIPTION, inputs=INPUTS, outputs={"layer_out": LAYER_OUT})
    reference = KimiK3MoeReference
    baseline = KimiK3MoeBaseline
    initializer = KimiK3MoeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled, the scales are of the weights' rows
        and n_blocks is 1 to the bank's rows.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        weights = [call["w13_weight"], call["w2_weight"]]
        return (
            all(getattr(weight, SHUFFLED, False) is True for weight in weights)
            and sizes["one"] == 1
            and sizes["w13_scale_rows"] == sizes["routed"] * sizes["gate_up_rows"]
            and sizes["w2_scale_rows"] == sizes["routed"] * sizes["d_latent"]
            and 1 <= call["n_blocks"] <= sizes["bank_rows"]
        )
