# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.kda.baseline import (
    KimiK3KDACoreBaseline,
    KimiK3KDAPreBaseline,
    KimiK3KDAPrefillBaseline,
    KimiK3KDAPreFp8Baseline,
    KimiK3KDAVerifyBaseline,
    KimiK3KDAWindowsBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.kda.initializer import (
    KimiK3KDACoreInitializer,
    KimiK3KDAPrefillInitializer,
    KimiK3KDAPreFp8Initializer,
    KimiK3KDAPreInitializer,
    KimiK3KDAVerifyInitializer,
    KimiK3KDAWindowsInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.kda.reference import (
    KimiK3KDACoreReference,
    KimiK3KDAPrefillReference,
    KimiK3KDAPreFp8Reference,
    KimiK3KDAPreReference,
    KimiK3KDAVerifyReference,
    KimiK3KDAWindowsReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens, request by request")
requests = Axis(name="requests", description="requests, each of m / requests tokens")
heads = Axis(name="heads", description="this GPU's KDA heads")
d = Axis(name="d", description="head_dim: the keys, and the values, of a head")
projection = Axis(name="projection", description="heads * d")
qkv = Axis(name="qkv", description="3 * heads * d: the q, k and v channels")
columns = Axis(name="columns", description="columns of the input projection's rows")
taps = Axis(name="taps", description="the short convolution's width")
slots = Axis(name="slots", description="slots of the state pool")
slot_rows = Axis(name="slot_rows", description="a slot's rows of d bf16 words")
h = Axis(name="h", description="hidden size")
b = Axis(name="b", description="blocks the residual has room for")
unit = Axis(name="unit", description="1")
bounds = Axis(name="bounds", description="the requests' starts and the end of the last")


class KimiK3KDACore(Operator):
    """Kimi-K3's KDA between its input projection and o_proj, in a step that verifies drafts alone."""

    name = "vllm.kimi_k3_kda_core@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "projected is in_proj_qkvgfab's output: the q, k and v channels, then every head's output"
            " gate, f_a of d columns, a beta per head, and padding. g = f_a @ f_b_weight.T, rounded to"
            " bf16. states holds the two states of a slot, one after the other, in rows of d bf16"
            " words: its convolution inputs, a row of qkv channels a token (the two before its last"
            " step's tokens, then theirs), then each head's recurrent state S[value, key] in float32."
            " A request's tokens are the one after its accepted token, then its drafts; n ="
            " num_accepted_tokens is the count its last step accepted, and its start slot that of its"
            " token n - 1. The convolution's history is the three inputs n - 1 to n + 1 of its first"
            " token's slot. A request whose start slot is 0 (vLLM's padding) returns zeros and writes"
            " nothing. x = silu(the sum of a channel's four inputs * conv_weight), in float32, split"
            " into q, k and v; q and k are l2-normalized with 1e-6 under the root and q is multiplied"
            " by d ** -0.5. Token by token from the start slot's state: S = S * exp(gate) along the"
            " keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S += (sigmoid(beta) * (v"
            " - S @ k)) outer k; o = S @ q, and S is written to the token's slot. The first token's"
            " slot takes the last two of the history and the tokens' own inputs. out = o *"
            " rsqrt(mean(o ** 2) + norm_eps) * norm_weight * sigmoid(the output gate), rounded to"
            " bf16. Other slots keep their values. This is vLLM's f_b_proj and"
            " rocm_aiter_ops.kda_fused_recurrent_spec_decode in KimiK3DeltaAttention.forward"
            " (vllm/models/kimi_k3/amd/kda.py)"
        ),
        inputs={
            "projected": Tensor(
                shape=(m, columns), dtypes=(torch.bfloat16,), description="in_proj_qkvgfab's output"
            ),
            "f_b_weight": Tensor(
                shape=(projection, d), dtypes=(torch.bfloat16,), description="f_b_proj.weight"
            ),
            "states": Tensor(
                shape=(slots, slot_rows, d),
                dtypes=(torch.bfloat16,),
                description="the layer's slots of the state pool, any distance apart",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(qkv, taps),
                dtypes=(torch.float32,),
                description="conv1d.weight, the oldest input's first",
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "norm_weight": Tensor(shape=(d,), dtypes=(torch.bfloat16,), description="o_norm.weight"),
            "state_indices": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
            ),
            "num_accepted_tokens": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
            "norm_eps": Scalar(type=float, description="o_norm.eps"),
        },
        outputs={
            "out": Tensor(
                shape=(m, projection), dtypes=(torch.bfloat16,), description="o_proj's input", mutable=True
            ),
        },
    )

    reference = KimiK3KDACoreReference
    baseline = KimiK3KDACoreBaseline
    initializer = KimiK3KDACoreInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor starts at 16 bytes and is contiguous."""
        held = [
            call[name]
            for name in (
                "f_b_weight",
                *{
                    "states": Tensor(
                        shape=(slots, slot_rows, d),
                        dtypes=(torch.bfloat16,),
                        description="the layer's slots of the state pool, any distance apart",
                        mutable=True,
                    ),
                    "conv_weight": Tensor(
                        shape=(qkv, taps),
                        dtypes=(torch.float32,),
                        description="conv1d.weight, the oldest input's first",
                    ),
                    "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
                    "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
                    "norm_weight": Tensor(shape=(d,), dtypes=(torch.bfloat16,), description="o_norm.weight"),
                    "state_indices": Tensor(
                        shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
                    ),
                    "num_accepted_tokens": Tensor(
                        shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
                    ),
                    "lower_bound": Scalar(type=float, description="gate_lower_bound"),
                    "norm_eps": Scalar(type=float, description="o_norm.eps"),
                },
            )
            if isinstance(call[name], torch.Tensor)
        ]
        strided = (call["projected"], call["states"])
        return (
            super().supports(call)
            and all(tensor.is_contiguous() for tensor in held if tensor is not call["states"])
            and _are_apart(8, *strided)
            and all(tensor.data_ptr() % 16 == 0 for tensor in (*held, *strided))
        )


class KimiK3KDAVerify(Operator):
    """The same step after f_b_proj, for a state pool AITER's fused kernel does not take: Kimi-K3.1's."""

    name = "vllm.kimi_k3_kda_verify@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "states holds the two states of a slot, one after the other, in rows of d bf16 words: its"
            " convolution inputs, a row of qkv channels a token (the two before its last step's"
            " tokens, then theirs), then each head's recurrent state S[value, key] in float32. A"
            " request's tokens are the one after its accepted token, then its drafts; n ="
            " num_accepted_tokens is the count its last step accepted, and its start slot that of its"
            " token n - 1. The convolution's history is the three inputs n - 1 to n + 1 of its first"
            " token's slot. Slot 0 is vLLM's null block, no request's: what a window of it returns and"
            " leaves there is unspecified. x = silu(the sum of a channel's four inputs * conv_weight),"
            " in float32, split into q, k and v; q and k are l2-normalized with 1e-6 under the root"
            " and q is multiplied by d ** -0.5. Token by token from the start slot's state: S = S *"
            " exp(gate) along the keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S +="
            " (sigmoid(beta) * (v - S @ k)) outer k; o = S @ q, and S is written to the token's slot."
            " The first token's slot takes the last two of the history and the tokens' own inputs. out"
            " = o * rsqrt(mean(o ** 2) + norm_eps) * norm_weight * sigmoid(the output gate), rounded"
            " to bf16. Other slots keep their values. This is what vLLM's"
            " KimiK3DeltaAttention._forward (vllm/models/kimi_k3/amd/kda.py) runs for a step that"
            " verifies drafts alone where the recurrent states are no whole number of rows apart:"
            " causal_conv1d_update, fused_recurrent_kda and o_norm"
        ),
        inputs={
            "mixed_qkv": Tensor(
                shape=(m, qkv), dtypes=(torch.bfloat16,), description="the projected q, k and v"
            ),
            "g": Tensor(shape=(m, projection), dtypes=(torch.bfloat16,), description="f_b_proj's output"),
            "beta": Tensor(shape=(m, heads), dtypes=(torch.bfloat16,), description="the raw write strength"),
            "output_gate": Tensor(
                shape=(m, projection), dtypes=(torch.bfloat16,), description="the raw output gate"
            ),
            "core_attn_out": Tensor(
                shape=(m, projection),
                dtypes=(torch.bfloat16,),
                description="where out is written",
                mutable=True,
            ),
            "states": Tensor(
                shape=(slots, slot_rows, d),
                dtypes=(torch.bfloat16,),
                description="the layer's slots of the state pool, any distance apart",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(qkv, taps),
                dtypes=(torch.float32,),
                description="conv1d.weight, the oldest input's first",
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "norm_weight": Tensor(shape=(d,), dtypes=(torch.bfloat16,), description="o_norm.weight"),
            "state_indices": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
            ),
            "num_accepted_tokens": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
            "norm_eps": Scalar(type=float, description="o_norm.eps"),
        },
        outputs={},
    )

    reference = KimiK3KDAVerifyReference
    baseline = KimiK3KDAVerifyBaseline
    initializer = KimiK3KDAVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous."""
        return super().supports(call) and is_dense(call, mixed_qkv=1, g=1, beta=1, output_gate=1, states=1)


class KimiK3KDAPre(Operator):
    """A KDA layer of Kimi-K3 up to o_proj, in a step that verifies drafts alone."""

    name = "vllm.kimi_k3_kda_pre@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix + delta rounded to bf16, which prefix then holds; with write_block, blocks[:,"
            " num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p scores sum(r *"
            " res_norm_weight * res_qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. x = mix * rsqrt(mean(mix ** 2) + eps) *"
            " input_norm_weight, in float32 up to its rounding to bf16. projected = x @ in_weight.T,"
            " rounded to bf16. Its columns are the q, k and v channels, then every head's output gate,"
            " f_a of d columns, a beta per head, and padding. g = f_a @ f_b_weight.T, rounded to bf16."
            " states holds the two states of a slot, one after the other, in rows of d bf16 words: its"
            " convolution inputs, a row of qkv channels a token (the two before its last step's"
            " tokens, then theirs), then each head's recurrent state S[value, key] in float32. A"
            " request's tokens are the one after its accepted token, then its drafts; n ="
            " num_accepted_tokens is the count its last step accepted, and its start slot that of its"
            " token n - 1. The convolution's history is the three inputs n - 1 to n + 1 of its first"
            " token's slot. A request whose slots are 0 (vLLM's padding) returns zeros and writes"
            " nothing. x = silu(the sum of a channel's four inputs * conv_weight), in float32, split"
            " into q, k and v; q and k are l2-normalized with 1e-6 under the root and q is multiplied"
            " by d ** -0.5. Token by token from the start slot's state: S = S * exp(gate) along the"
            " keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S += (sigmoid(beta) * (v"
            " - S @ k)) outer k; o = S @ q, and S is written to the token's slot. The first token's"
            " slot takes the last two of the history and the tokens' own inputs. out = o *"
            " rsqrt(mean(o ** 2) + norm_eps) * norm_weight * sigmoid(the output gate), rounded to"
            " bf16. Other slots keep their values. This is vLLM's attn_res, then its"
            " KimiK3DeltaAttention.forward up to o_proj (vllm/models/kimi_k3/amd/kda.py)"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "res_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="self_attention_res_norm.weight: the score norm's",
            ),
            "res_qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="self_attention_res_proj's one row"
            ),
            "input_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="input_layernorm.weight"
            ),
            "in_weight": Tensor(
                shape=(columns, h), dtypes=(torch.bfloat16,), description="in_proj_qkvgfab.weight"
            ),
            "f_b_weight": Tensor(
                shape=(projection, d), dtypes=(torch.bfloat16,), description="f_b_proj.weight"
            ),
            "states": Tensor(
                shape=(slots, slot_rows, d),
                dtypes=(torch.bfloat16,),
                description="the layer's slots of the state pool, any distance apart",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(qkv, taps),
                dtypes=(torch.float32,),
                description="conv1d.weight, the oldest input's first",
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "norm_weight": Tensor(shape=(d,), dtypes=(torch.bfloat16,), description="o_norm.weight"),
            "state_indices": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
            ),
            "num_accepted_tokens": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
            "norm_eps": Scalar(type=float, description="o_norm.eps"),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the variance_epsilon of the residual's two norms"),
        },
        outputs={
            "out": Tensor(
                shape=(m, projection), dtypes=(torch.bfloat16,), description="o_proj's input", mutable=True
            ),
        },
    )

    reference = KimiK3KDAPreReference
    baseline = KimiK3KDAPreBaseline
    initializer = KimiK3KDAPreInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room, the slots lie as the kernels read them, and the rest is contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call, blocks=2, states=1)


class KimiK3KDAPreFp8(Operator):
    """KimiK3KDAPre with an input projection that vLLM quantizes to FP8 at loading (fp8_per_channel)."""

    name = "vllm.kimi_k3_kda_pre_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix + delta rounded to bf16, which prefix then holds; with write_block, blocks[:,"
            " num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p scores sum(r *"
            " res_norm_weight * res_qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. x = mix * rsqrt(mean(mix ** 2) + eps) *"
            " input_norm_weight, in float32 up to its rounding to bf16. x is quantized a row at a time"
            " in float32: s = max(max |x|, 1e-10) * (1 / 448), codes = x * (1 / s) clamped to +-448"
            " and rounded to e4m3. projected = (codes @ in_weight.T, summed in float32) * s *"
            " in_scale, rounded to bf16. Its columns are the q, k and v channels, then every head's"
            " output gate, f_a of d columns, a beta per head, and padding. g = f_a @ f_b_weight.T,"
            " rounded to bf16. states holds the two states of a slot, one after the other, in rows of"
            " d bf16 words: its convolution inputs, a row of qkv channels a token (the two before its"
            " last step's tokens, then theirs), then each head's recurrent state S[value, key] in"
            " float32. A request's tokens are the one after its accepted token, then its drafts; n ="
            " num_accepted_tokens is the count its last step accepted, and its start slot that of its"
            " token n - 1. The convolution's history is the three inputs n - 1 to n + 1 of its first"
            " token's slot. A request whose slots are 0 (vLLM's padding) returns zeros and writes"
            " nothing. x = silu(the sum of a channel's four inputs * conv_weight), in float32, split"
            " into q, k and v; q and k are l2-normalized with 1e-6 under the root and q is multiplied"
            " by d ** -0.5. Token by token from the start slot's state: S = S * exp(gate) along the"
            " keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S += (sigmoid(beta) * (v"
            " - S @ k)) outer k; o = S @ q, and S is written to the token's slot. The first token's"
            " slot takes the last two of the history and the tokens' own inputs. out = o *"
            " rsqrt(mean(o ** 2) + norm_eps) * norm_weight * sigmoid(the output gate), rounded to"
            " bf16. Other slots keep their values. This is vLLM's attn_res with its FP8 output, then"
            " its KimiK3DeltaAttention.forward up to o_proj, the projection AITER's"
            " gemm_a8w8_bpreshuffle (vllm/models/kimi_k3/amd/kda.py)"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "res_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="self_attention_res_norm.weight: the score norm's",
            ),
            "res_qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="self_attention_res_proj's one row"
            ),
            "input_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="input_layernorm.weight"
            ),
            "in_weight": Tensor(
                shape=(columns, h),
                dtypes=(torch.float8_e4m3fn,),
                description="in_proj_qkvgfab.weight as AITER's shuffle_weight leaves it: in tiles of 16 x 16,"
                " a row of tiles after another, each tile row by row",
            ),
            "in_scale": Tensor(
                shape=(columns, unit), dtypes=(torch.float32,), description="in_proj_qkvgfab.weight_scale"
            ),
            "f_b_weight": Tensor(
                shape=(projection, d), dtypes=(torch.bfloat16,), description="f_b_proj.weight"
            ),
            "states": Tensor(
                shape=(slots, slot_rows, d),
                dtypes=(torch.bfloat16,),
                description="the layer's slots of the state pool, any distance apart",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(qkv, taps),
                dtypes=(torch.float32,),
                description="conv1d.weight, the oldest input's first",
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "norm_weight": Tensor(shape=(d,), dtypes=(torch.bfloat16,), description="o_norm.weight"),
            "state_indices": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
            ),
            "num_accepted_tokens": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
            "norm_eps": Scalar(type=float, description="o_norm.eps"),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the variance_epsilon of the residual's two norms"),
        },
        outputs={
            "out": Tensor(
                shape=(m, projection), dtypes=(torch.bfloat16,), description="o_proj's input", mutable=True
            ),
        },
    )

    reference = KimiK3KDAPreFp8Reference
    baseline = KimiK3KDAPreFp8Baseline
    initializer = KimiK3KDAPreFp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room, the slots lie as the kernels read them, and the rest is contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call, blocks=2, states=1)


def _are_apart(step: int, *tensors: torch.Tensor) -> bool:
    """Whether each tensor is contiguous but for the distance between its rows, a multiple of step values."""
    return all(tensor[:1].is_contiguous() and tensor.stride(0) % step == 0 for tensor in tensors)


def _has_room(call: dict[str, Any]) -> bool:
    return bool(0 <= call["num_blocks"] <= call["blocks"].shape[1] - call["write_block"])


class KimiK3KDAWindows(Operator):
    """The recurrence alone, over the drafts to verify in a step that also has prefills."""

    name = "vllm.kimi_k3_kda_windows@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "q, k and v are what the short convolution gives, and each head's recurrent state"
            " S[value, key] is d rows of a slot of recurrent. q and k are l2-normalized with 1e-6"
            " under the root and q is multiplied by d ** -0.5. Token by token: S = S * exp(gate) along"
            " the keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S += (sigmoid(beta)"
            " * (v - S @ k)) outer k; out = S @ q, rounded to bf16. A request has m / requests tokens,"
            " 16 at the most: the one after its accepted token, then its drafts. It starts from the"
            " state of its token num_accepted_tokens - 1, and each token's S is written to its slot. A"
            " request whose start slot is 0 (vLLM's padding) returns zeros and writes nothing, and"
            " nothing is written to slot 0. This is vLLM's fused_recurrent_kda with"
            " num_accepted_tokens (vllm/models/kimi_k3/amd/ops/third_party/kda)"
        ),
        inputs={
            "convolved": Tensor(shape=(m, qkv), dtypes=(torch.bfloat16,), description="q, then k, then v"),
            "g": Tensor(shape=(m, projection), dtypes=(torch.bfloat16,), description="f_b_proj's output"),
            "beta": Tensor(shape=(m, heads), dtypes=(torch.bfloat16,), description="the raw write strength"),
            "recurrent": Tensor(
                shape=(slots, projection, d),
                dtypes=(torch.float32,),
                description="the layer's recurrent states in the state pool, their slots any distance apart",
                mutable=True,
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "state_indices": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="each token's slot, request by request"
            ),
            "num_accepted_tokens": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="1 to m / requests"
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
        },
        outputs={
            "out": Tensor(shape=(m, projection), dtypes=(torch.bfloat16,), description="S @ q", mutable=True),
        },
    )

    reference = KimiK3KDAWindowsReference
    baseline = KimiK3KDAWindowsBaseline
    initializer = KimiK3KDAWindowsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every request has as many rows, MAX_WINDOW at the most, and the tensors are contiguous."""
        rows, requests = len(call["convolved"]), len(call["num_accepted_tokens"])
        return (
            super().supports(call)
            and 0 < requests <= rows <= 16 * requests
            and rows % requests == 0
            and is_dense(call, convolved=1, g=1, beta=1, recurrent=1)
        )


class KimiK3KDAPrefill(Operator):
    """The recurrence alone, over the prompts of a step."""

    name = "vllm.kimi_k3_kda_prefill@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "q, k and v are what the short convolution gives, and each head's recurrent state"
            " S[value, key] is d rows of a slot of recurrent. q and k are l2-normalized with 1e-6"
            " under the root and q is multiplied by d ** -0.5. Token by token: S = S * exp(gate) along"
            " the keys, gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S += (sigmoid(beta)"
            " * (v - S @ k)) outer k; out = S @ q, rounded to bf16. Request r has the tokens starts[r]"
            " to starts[r + 1]. It starts from its slot's state where has_initial_state, else from 0,"
            " and leaves its last S there. Where its checkpoint_offsets is a positive multiple of 64"
            " below its length and its checkpoint_indices is positive, S after that many tokens is"
            " written to that slot too. This is vLLM's chunk_kda_prefill"
            " (vllm/models/kimi_k3/amd/ops/kda_prefill.py)"
        ),
        inputs={
            "q": Tensor(shape=(m, heads, d), dtypes=(torch.bfloat16,), description="each head's query"),
            "k": Tensor(shape=(m, heads, d), dtypes=(torch.bfloat16,), description="each head's key"),
            "v": Tensor(shape=(m, heads, d), dtypes=(torch.bfloat16,), description="each head's value"),
            "g": Tensor(shape=(m, heads, d), dtypes=(torch.bfloat16,), description="f_b_proj's output"),
            "beta": Tensor(shape=(m, heads), dtypes=(torch.bfloat16,), description="the raw write strength"),
            "recurrent": Tensor(
                shape=(slots, projection, d),
                dtypes=(torch.float32,),
                description="the layer's recurrent states in the state pool, their slots any distance apart",
                mutable=True,
            ),
            "a_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="A_log"),
            "dt_bias": Tensor(shape=(projection,), dtypes=(torch.float32,), description="dt_bias"),
            "state_indices": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="each request's slot"
            ),
            "has_initial_state": Tensor(
                shape=(requests,), dtypes=(torch.bool,), description="whether its slot has a state of it"
            ),
            "starts": Tensor(
                shape=(bounds,),
                dtypes=(torch.int32,),
                description="each request's first token, then the last one's end",
            ),
            "lower_bound": Scalar(type=float, description="gate_lower_bound"),
            "out": Tensor(shape=(m, heads, d), dtypes=(torch.bfloat16,), description="S @ q", mutable=True),
            "checkpoint_offsets": Tensor(
                shape=(requests,),
                dtypes=(torch.int32,),
                description="tokens before the state to keep, 0 for none",
                optional=True,
            ),
            "checkpoint_indices": Tensor(
                shape=(requests,), dtypes=(torch.int32,), description="the slot to keep it in", optional=True
            ),
        },
        outputs={},
    )

    reference = KimiK3KDAPrefillReference
    baseline = KimiK3KDAPrefillBaseline
    initializer = KimiK3KDAPrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous, but for the distance between the slots."""
        return (
            super().supports(call)
            and is_dense(call, q=3, k=3, v=3, g=3, beta=2, recurrent=1)
            and _are_apart(4, call["recurrent"])
            and call["recurrent"].data_ptr() % 16 == 0
        )
