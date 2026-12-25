# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.sglang.models.glm53.moe.operator import (
    BF16,
    GATE_INPUTS,
    OUTPUTS,
    ROUTING_SCALARS,
    U8,
    g,
    i_bytes,
    i_groups,
    k,
    k_bytes,
    k_groups,
    m,
)
from aklr.plugins.sglang.models.glm53.moe_ep.baseline import Glm53MoEEpBaseline
from aklr.plugins.sglang.models.glm53.moe_ep.initializer import (
    Glm53MoEEpPrefillInitializer,
    Glm53MoEEpVerifyInitializer,
)
from aklr.plugins.sglang.models.glm53.moe_ep.reference import Glm53MoEEpReference
from aklr.plugins.sglang.models.glm53.moe_ep.window import PREFILL_ROWS, VERIFY_ROWS

ranks = Axis(name="ranks", description="GPUs")
rank_experts = Axis(name="rank_experts", description="routed experts of a GPU: n / ranks")
one = Axis(name="one", description="1")

HIDDEN_STATES: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="this GPU's rows")
}
EXPERTS: dict[str, Tensor | Scalar] = {
    f"{prefix}{name}": Tensor(shape=(*slots, *shape), dtypes=U8, description=f"{whose} {what}, shuffled")
    for prefix, whose, slots in (
        ("", "this GPU's routed experts'", (rank_experts,)),
        ("shared_", "the shared expert's", ()),
    )
    for name, shape, what in (
        ("w13_weight", (g, k_bytes), "gate and up: bytes of two MXFP4 values"),
        ("w13_weight_scale", (g, k_groups), "gate and up's e8m0 scales, one for 32 values of a row"),
        ("w2_weight", (k, i_bytes), "down: bytes of two MXFP4 values"),
        ("w2_weight_scale", (k, i_groups), "down's e8m0 scales, one for 32 values of a row"),
    )
}
WINDOWS: dict[str, Tensor | Scalar] = {
    "windows": Tensor(
        shape=(ranks,),
        dtypes=(torch.int64,),
        description="on the host: the addresses of the GPUs' windows, from window.open_windows",
    ),
    "rank": Scalar(type=int, description="this GPU's number"),
}
AFTER_ROWS = (
    {name: arg for name, arg in GATE_INPUTS.items() if name != "hidden_states"}
    | EXPERTS
    | ROUTING_SCALARS
    | WINDOWS
)
MOE = (
    "output = the forward_deepep of sglang's DeepseekV2MoE on gfx950 with Quark's MXFP4 experts,"
    " data-parallel attention and expert parallelism over MoRI. All GPUs call it at once, each with rows of"
    " its own. The gate's logits, hidden_states @ gate_weight.T, are bf16. A row goes to the top_k experts"
    " with the highest sigmoid of its logit plus e_score_correction_bias. Their weights are these sigmoids,"
    " without the bias, over their sum, times routed_scaling_factor; the shared expert's weight is 1. An"
    " expert is down(silu(gate(x)) * up(x)), float32 between the two products. The input of each product is"
    " quantized to MXFP4, 32 values of a row at a scale: for a routed expert by the rule of aiter's fused"
    " MoE, for the shared one by that of aiter's dynamic_mxfp4_quant. output is the weighted sum. GPU r has"
    " the routed experts r * rank_experts to (r + 1) * rank_experts - 1. sglang holds the shared expert's"
    " weights row by row; here they are shuffled like the routed ones"
)


class _Glm53MoEEp(DistOperator):
    requires = {"sglang": "==1.0.0"}
    reference = Glm53MoEEpReference
    baseline = Glm53MoEEpBaseline

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the weights are marked as shuffled, and the sizes fit one another."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        weights = [call[name] for name in EXPERTS if name.endswith("_weight")]
        return (
            all(getattr(weight, "is_shuffled", False) is True for weight in weights)
            and sizes["n"] == sizes["rank_experts"] * sizes["ranks"]
            and sizes["g"] == 4 * sizes["i_bytes"]
            and sizes["k"] == 2 * sizes["k_bytes"] == 32 * sizes["k_groups"]
            and sizes["i_bytes"] == 16 * sizes["i_groups"]
        )


class Glm53MoEEpVerify(_Glm53MoEEp):
    """The MoE of a GLM-5.3 decoder layer with expert parallelism, the exchange between the GPUs included, in
    a step that runs in a CUDA graph: verify, decode and the draft model's.
    """

    name = "sglang.glm53_moe_ep_verify@1"
    definition = Definition(
        description=f"{MOE}. The step runs in a CUDA graph, captured for the same m on all GPUs",
        inputs=HIDDEN_STATES
        | {
            "num_tokens": Tensor(
                shape=(one,),
                dtypes=(torch.int32,),
                description="how many rows are tokens, the first ones: 0 to m. The other rows of the output"
                " may hold anything",
            )
        }
        | AFTER_ROWS,
        outputs=OUTPUTS,
    )
    initializer = Glm53MoEEpVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As _Glm53MoEEp's, and the windows have room for m rows."""
        return super().supports(call) and len(call["hidden_states"]) <= VERIFY_ROWS


class Glm53MoEEpPrefill(_Glm53MoEEp):
    """As Glm53MoEEpVerify, in a step without a CUDA graph: a prefill. Its workloads leave m open from 0 to
    PREFILL_ROWS: the GPUs of a call differ in m, and all must choose the same kernel.
    """

    name = "sglang.glm53_moe_ep_prefill@1"
    definition = Definition(
        description=f"{MOE}. Each GPU has an m of its own, which may be 0",
        inputs=HIDDEN_STATES
        | {
            "num_tokens_by_rank": Tensor(
                shape=(ranks,), dtypes=(torch.int64,), description="on the host: every GPU's m"
            )
        }
        | AFTER_ROWS,
        outputs=OUTPUTS,
    )
    initializer = Glm53MoEEpPrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As _Glm53MoEEp's, and the windows have room for every GPU's rows."""
        rows = call["num_tokens_by_rank"].tolist()
        return (
            super().supports(call)
            and rows[call["rank"]] == len(call["hidden_states"])
            and max(rows) <= PREFILL_ROWS
        )

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As DistOperator's, with every GPU's m, which the kernel reads on the host: a graph captured with
        some is not one for others.
        """
        by_rank = tuple(call["num_tokens_by_rank"].tolist())
        return super().fingerprint(call | {"num_tokens_by_rank": by_rank})
