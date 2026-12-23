# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The chunked prefill of Qwen's gated delta net in vLLM (ChunkGatedDeltaRule, in
vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py), which QwenGatedDeltaNetAttention runs for
the prefill rows of a batch: Qwen3-Next, Qwen3.5, and the models built on that layer.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.qwen_gdn_linear_attn.baseline import ChunkGatedDeltaRuleBaseline
from aklr.plugins.vllm.custom_ops.qwen_gdn_linear_attn.initializer import ChunkGatedDeltaRuleInitializer
from aklr.plugins.vllm.custom_ops.qwen_gdn_linear_attn.reference import ChunkGatedDeltaRuleReference

ACTIVATIONS = (torch.bfloat16, torch.float16)
STATES = (torch.bfloat16, torch.float16, torch.float32)
GATES = (torch.float32,)
INDICES = (torch.int32, torch.int64)
MAX_HEAD_K_DIM = 256  # what FLA's state kernel takes (chunk_delta_h.py)

b = Axis(name="b", description="the batch of FLA's layout: 1, the sequences packed along t")
t = Axis(name="t", description="the prefill tokens of all sequences")
hk = Axis(name="hk", description="this rank's key heads, which q and k have")
dk = Axis(name="dk", description="the key head dim")
hv = Axis(name="hv", description="this rank's value heads, a multiple of hk")
dv = Axis(name="dv", description="the value head dim")
n = Axis(name="n", description="the sequences")
bounds = Axis(name="bounds", description="n + 1: the sequences' bounds")
chunks = Axis(name="chunks", description="the 64-token chunks of all sequences")
pair = Axis(name="pair", description="2: a chunk's sequence, and its place in it")


class ChunkGatedDeltaRule(Operator):
    """vLLM's ChunkGatedDeltaRule on the tensors of a prefill: the gated delta rule over each sequence,
    from its initial state.
    """

    name = "vllm.chunk_gated_delta_rule@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "For each sequence of cu_seqlens and each value head h, from S = initial_state[n, h] (dv by"
            " dk), at each token: S = exp(g) * S; S += beta * (v - S @ k) outer k; o = S @ q * dk**-0.5,"
            " with q and k of key head h // (hv / hk), each l2-normalized first where"
            " use_qk_l2norm_in_kernel; final_state = the last S of each sequence in float32, where"
            " output_final_state, else None. The forward of vLLM's ChunkGatedDeltaRule as ROCm runs it by"
            " default, forward_native (FLA's chunked Triton kernels, 64 tokens a chunk), its outputs new"
            " tensors and its inputs left as they were. chunk_indices and chunk_offsets are those vLLM's"
            " metadata builder makes from cu_seqlens (FLA's prepare_chunk_indices and"
            " prepare_chunk_offsets), which a kernel may use or make again. Left to vLLM: a call without"
            " cu_seqlens, the chunk metadata or an initial state; a batch other than 1; g or beta of"
            " another dtype than float32; core_attn_out, which only vLLM's own callers could pass and none"
            " does; and aiter_prefill_metadata, AITER's metadata object, which vLLM passes with the"
            " aiter_flydsl prefill backend (VLLM_ROCM_USE_AITER=1 on MI300 and MI355) and an operator"
            " cannot take. Both are moved last"
        ),
        inputs={
            "q": Tensor(shape=(b, t, hk, dk), dtypes=ACTIVATIONS, description="the queries"),
            "k": Tensor(shape=(b, t, hk, dk), dtypes=ACTIVATIONS, description="the keys"),
            "v": Tensor(shape=(b, t, hv, dv), dtypes=ACTIVATIONS, description="the values"),
            "g": Tensor(shape=(b, t, hv), dtypes=GATES, description="the decay of each token, in log space"),
            "beta": Tensor(shape=(b, t, hv), dtypes=GATES, description="the write strength of each token"),
            "initial_state": Tensor(
                shape=(n, hv, dv, dk),
                dtypes=STATES,
                description="each sequence's state before its tokens; 0 for a sequence with none cached",
            ),
            "output_final_state": Scalar(type=bool, description="whether final_state is returned"),
            "cu_seqlens": Tensor(shape=(bounds,), dtypes=INDICES, description="the sequences' bounds in t"),
            "chunk_indices": Tensor(
                shape=(chunks, pair), dtypes=INDICES, description="each chunk's sequence, and its index there"
            ),
            "chunk_offsets": Tensor(
                shape=(bounds,), dtypes=INDICES, description="the chunks before each sequence, and in all"
            ),
            "use_qk_l2norm_in_kernel": Scalar(
                type=bool, description="whether q and k are l2-normalized here"
            ),
            "core_attn_out": Tensor(
                shape=(t, hv, dv),
                dtypes=ACTIVATIONS,
                optional=True,
                description="a buffer for o; only None is taken",
            ),
            "aiter_prefill_metadata": Scalar(
                type=type(None),
                values=(None,),
                optional=True,
                description="AITER's prefill metadata object; only None is taken",
            ),
        },
        outputs={
            "o": Tensor(shape=(b, t, hv, dv), dtypes=ACTIVATIONS, description="the output", mutable=True),
            "final_state": Tensor(
                shape=(n, hv, dv, dk),
                dtypes=(torch.float32,),
                optional=True,
                mutable=True,
                description="each sequence's last state; None without output_final_state",
            ),
        },
    )

    reference = ChunkGatedDeltaRuleReference
    baseline = ChunkGatedDeltaRuleBaseline
    initializer = ChunkGatedDeltaRuleInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for one batch row of sequences, q, k and v of one dtype, value heads a multiple
        of the key heads, a key head dim FLA takes, bounds for each sequence and no core_attn_out.
        """
        if not super().supports(call) or call["core_attn_out"] is not None:
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["b"] == 1
            and call["q"].dtype == call["k"].dtype == call["v"].dtype
            and sizes["hv"] % sizes["hk"] == 0
            and sizes["dk"] <= MAX_HEAD_K_DIM
            and sizes["bounds"] == sizes["n"] + 1
            and sizes["pair"] == 2
        )

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, with whether there is an aiter_prefill_metadata in its place: the object may not
        be hashable, and supports reads only that.
        """
        return super().fingerprint(call | {"aiter_prefill_metadata": call["aiter_prefill_metadata"] is None})

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """o of v's shape in q's dtype; final_state of initial_state's shape in float32, where returned."""
        outputs = {"o": torch.empty(call["v"].shape, dtype=call["q"].dtype, device="meta")}
        if call["output_final_state"]:
            state = call["initial_state"]
            outputs["final_state"] = torch.empty(state.shape, dtype=torch.float32, device="meta")
        return outputs
