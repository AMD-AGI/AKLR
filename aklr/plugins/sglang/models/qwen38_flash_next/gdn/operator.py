# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.baseline import (
    Qwen38GdnPrefillBaseline,
    Qwen38GdnVerifyBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.initializer import (
    Qwen38GdnPrefillInitializer,
    Qwen38GdnVerifyInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.reference import (
    Qwen38GdnPrefillReference,
    Qwen38GdnVerifyReference,
)

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
FP8 = (torch.float8_e4m3fn,)
INT32 = (torch.int32,)

m = Axis(name="m", description="tokens")
hidden = Axis(name="hidden", description="hidden size")
projected = Axis(name="projected", description="columns of in_proj_qkvz's output: channels, then value_width")
gates = Axis(name="gates", description="columns of in_proj_ba's output: b of each value head, then a")
channels = Axis(name="channels", description="channels convolved: the queries', the keys', the values'")
value_width = Axis(name="value_width", description="v_heads * value_dim, what out_proj takes")
v_heads = Axis(name="v_heads", description="value heads")
k_heads = Axis(name="k_heads", description="query and key heads, a divisor of v_heads")
value_dim = Axis(name="value_dim", description="width of a value head")
key_dim = Axis(name="key_dim", description="width of a query or key head")
taps = Axis(name="taps", description="the convolution's width")
history = Axis(name="history", description="taps - 1, the tokens a convolution state holds")
slots = Axis(name="slots", description="slots of the state pools")
requests = Axis(name="requests", description="requests verified, padding among them")
ring_rows = Axis(name="ring_rows", description="rows of the rings, of their cursors and of the windows")
ring_len = Axis(name="ring_len", description="records a ring holds, a power of two")
window = Axis(name="window", description="history - 1 tokens, then those of a request in the step")
sequences = Axis(name="sequences", description="sequences prefilled")
starts = Axis(name="starts", description="sequences + 1")
one = Axis(name="one", description="1")

HIDDEN_STATES = Tensor(shape=(m, hidden), dtypes=BF16, description="a row a token")
OUTPUT = Tensor(shape=(m, hidden), dtypes=BF16, description="a row a token", mutable=True)
EPS = Scalar(type=float, description="norm.eps")
# what the layer holds, the same in both operators
WEIGHTS: dict[str, Tensor | Scalar] = {
    "qkvz_weight": Tensor(
        shape=(projected, hidden),
        dtypes=FP8,
        description="in_proj_qkvz.weight.t(), shuffled in 16 x 16 tiles (aiter's shuffle_weight)",
    ),
    "qkvz_scale": Tensor(
        shape=(projected, one),
        dtypes=F32,
        description="in_proj_qkvz.weight_scale: an output column's values over its codes",
    ),
    "ba_weight": Tensor(
        shape=(gates, hidden), dtypes=FP8, description="in_proj_ba.weight.t(), row by row: not shuffled"
    ),
    "ba_scale": Tensor(
        shape=(gates, one),
        dtypes=F32,
        description="in_proj_ba.weight_scale: an output column's values over its codes",
    ),
    "conv_weight": Tensor(shape=(channels, taps), dtypes=BF16, description="attn.conv_weights"),
    "a_log": Tensor(shape=(v_heads,), dtypes=F32, description="A_log"),
    "dt_bias": Tensor(shape=(v_heads,), dtypes=BF16, description="dt_bias"),
    "norm_weight": Tensor(shape=(value_dim,), dtypes=BF16, description="norm.weight"),
    "out_weight": Tensor(
        shape=(hidden, value_width),
        dtypes=FP8,
        description="out_proj.weight.t(), shuffled in 16 x 16 tiles (aiter's shuffle_weight)",
    ),
    "out_scale": Tensor(
        shape=(hidden, one),
        dtypes=F32,
        description="out_proj.weight_scale: an output column's values over its codes",
    ),
}
CONV_STATE = Tensor(
    shape=(slots, channels, history),
    dtypes=BF16,
    description="the convolution states: the last tokens' projected queries, keys and values, oldest first",
    mutable=True,
)
RING_V = (ring_rows, v_heads, ring_len, value_dim)
RING_K = (ring_rows, k_heads, ring_len, key_dim)

# How both operators compute a layer, but for where their states are.
LAYER = (
    "A linear takes a row x of bf16 as its fp8 codes at a scale, s = max(|x|, 1e-10) / 448, and gives"
    " codes(x / s) @ codes(weight).T * s * weight_scale in bf16. in_proj_qkvz gives the queries, keys,"
    " values and the output's gate z, in_proj_ba the gates b and a. The queries, keys and values are"
    " convolved over a request's tokens channel by channel with conv_weight, the oldest first, then silu'd"
    " to bf16. With q and k over their l2 norms (1e-6 added under the root), beta = sigmoid(b), g ="
    " -exp(a_log) softplus(a + dt_bias), a value head's [value, key] state S becomes exp(g) S + d k^T at"
    " each token, d = beta (v - exp(g) S k), and its output is S q / sqrt(key_dim) of the new S, in bf16."
    " An output head is divided by its root mean square (eps added under the root), times norm_weight and"
    " sigmoid(z), in bf16; out_proj takes the heads together"
)


class Qwen38GdnVerify(Operator):
    """The GDN of a Qwen3.8-Flash-Next decoder layer in a verify step of speculative decoding with sglang's
    ReplaySSM rings: Qwen3_5GatedDeltaNet.forward from the input projections to the output projection.
    """

    name = "sglang.qwen38_gdn_verify@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = sglang's Qwen3_5GatedDeltaNet.forward in a target verify, as a Qwen3.8-Flash-Next"
            " server on one AMD GPU builds the layer: Quark's fp8 linears with a scale per token and per"
            f" output column, a bf16 state pool, --enable-linear-replayssm-spec. {LAYER}. Here each product"
            " of the convolution is rounded to bf16 too. The rows are window - (history - 1) tokens a"
            " request, request after request. Request i, of state slot cache_indices[i] and ring row r ="
            " replay_indices[i], starts from the slot's convolution state and from its checkpoint advanced"
            " by the write_pos[r] records of its ring from position cache_base[r] on, a record a token's g,"
            " d and k, d and k each the sum of two bf16 parts. The checkpoint stays; its tokens' records"
            " are written after those of the ring, modulo ring_len, those past ring_len records left out;"
            " the convolution state becomes that after its last token, and row window_indices[i] of"
            " conv_window its last history - 1 tokens before the step and those of the step, projected. A"
            " request of slot -1 is padding: it changes nothing and its output is 0"
        ),
        inputs={"hidden_states": HIDDEN_STATES}
        | WEIGHTS
        | {
            "conv_state": CONV_STATE,
            "delta_state": Tensor(
                shape=(slots, v_heads, value_dim, key_dim), dtypes=BF16, description="the checkpoints"
            ),
            "conv_window": Tensor(
                shape=(ring_rows, channels, window),
                dtypes=BF16,
                description="the buffer under intermediate_conv_window's overlapping windows, one a token",
                mutable=True,
            ),
            "ring_d": Tensor(shape=RING_V, dtypes=BF16, description="replayssm_d: d", mutable=True),
            "ring_d_low": Tensor(
                shape=RING_V, dtypes=BF16, description="replayssm_rawv: what ring_d leaves of d", mutable=True
            ),
            "ring_k": Tensor(shape=RING_K, dtypes=BF16, description="replayssm_k: k", mutable=True),
            "ring_k_low": Tensor(
                shape=RING_K, dtypes=BF16, description="replayssm_rawk: what ring_k leaves of k", mutable=True
            ),
            "ring_g": Tensor(
                shape=(ring_rows, v_heads, ring_len), dtypes=F32, description="replayssm_g: g", mutable=True
            ),
            "write_pos": Tensor(shape=(ring_rows,), dtypes=INT32, description="records in each ring"),
            "cache_base": Tensor(
                shape=(ring_rows,), dtypes=INT32, description="where each ring's first record is"
            ),
            "cache_indices": Tensor(
                shape=(requests,), dtypes=INT32, description="each request's slot; -1 for padding"
            ),
            "replay_indices": Tensor(
                shape=(requests,), dtypes=INT32, description="each request's ring row; -1 for padding"
            ),
            "window_indices": Tensor(
                shape=(requests,), dtypes=INT32, description="each request's row of conv_window"
            ),
            "eps": EPS,
        },
        outputs={"output": OUTPUT},
    )

    reference = Qwen38GdnVerifyReference
    baseline = Qwen38GdnVerifyBaseline
    initializer = Qwen38GdnVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes are those of one layer and of the requests' tokens, and the pools,
        rings and windows are contiguous.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            _one_layer(sizes, sizes["k_heads"])
            and _contiguous(call)
            and sizes["m"] == sizes["requests"] * (sizes["window"] - sizes["history"] + 1)
            and sizes["ring_len"] & (sizes["ring_len"] - 1) == 0
        )


class Qwen38GdnPrefill(Operator):
    """The GDN of a Qwen3.8-Flash-Next decoder layer in a prefill: Qwen3_5GatedDeltaNet.forward from the input
    projections to the output projection, with the snapshots sglang takes for its prefix cache.
    """

    name = "sglang.qwen38_gdn_prefill@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = sglang's Qwen3_5GatedDeltaNet.forward in a prefill, as a Qwen3.8-Flash-Next server on"
            " one AMD GPU builds the layer: Quark's fp8 linears with a scale per token and per output"
            f" column, a bf16 state pool. {LAYER}. Here q, k and beta are rounded to bf16 as well. Sequence"
            " i is the tokens from cu_seqlens[i] to cu_seqlens[i + 1]; the tokens are all of the"
            " sequences', and no sequence is empty. It starts from the states of slot cache_indices[i]"
            " where has_prefix[i], else from zero states, and leaves in the slot those after its last"
            " token. Where snapshot_tokens[i] is not negative, slot snapshot_slots[i] becomes the states"
            " after so many of the sequence's tokens, a multiple of 64 and at least 64: what sglang's"
            " _track_mamba_state_extend and the convolution states written beside it keep for the prefix"
            " cache. No two slots written are the same"
        ),
        inputs={"hidden_states": HIDDEN_STATES}
        | WEIGHTS
        | {
            "conv_state": CONV_STATE,
            "delta_state": Tensor(
                shape=(slots, v_heads, value_dim, key_dim),
                dtypes=BF16,
                description="the recurrent states",
                mutable=True,
            ),
            "cache_indices": Tensor(shape=(sequences,), dtypes=INT32, description="each sequence's slot"),
            "cu_seqlens": Tensor(
                shape=(starts,), dtypes=INT32, description="where each sequence starts, then m"
            ),
            "has_prefix": Tensor(
                shape=(sequences,),
                dtypes=(torch.bool,),
                description="whether a sequence starts from its slot's states",
            ),
            "eps": EPS,
            "snapshot_slots": Tensor(
                shape=(sequences,),
                dtypes=INT32,
                description="the slot each snapshot is written to",
                optional=True,
            ),
            "snapshot_tokens": Tensor(
                shape=(sequences,),
                dtypes=INT32,
                description="the tokens of a sequence its snapshot is taken after; negative for none",
                optional=True,
            ),
        },
        outputs={"output": OUTPUT},
    )

    reference = Qwen38GdnPrefillReference
    baseline = Qwen38GdnPrefillBaseline
    initializer = Qwen38GdnPrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes are those of one layer, the pools are contiguous, and the two
        snapshot tensors are both given or neither.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        k_heads = (sizes["channels"] - sizes["value_width"]) // (2 * sizes["key_dim"])
        return (
            _one_layer(sizes, k_heads)
            and _contiguous(call)
            and sizes["starts"] == sizes["sequences"] + 1
            and (call["snapshot_slots"] is None) == (call["snapshot_tokens"] is None)
        )


def _one_layer(sizes: dict[str, int], k_heads: int) -> bool:
    """Whether the sizes are those of one layer."""
    value_width = sizes["v_heads"] * sizes["value_dim"]
    return (
        sizes["one"] == 1
        and k_heads > 0
        and sizes["v_heads"] % k_heads == 0
        and sizes["value_width"] == value_width
        and sizes["channels"] == 2 * k_heads * sizes["key_dim"] + value_width
        and sizes["projected"] == sizes["channels"] + value_width
        and sizes["gates"] == 2 * sizes["v_heads"]
        and sizes["taps"] == sizes["history"] + 1
    )


def _contiguous(call: dict[str, Any]) -> bool:
    return all(value.is_contiguous() for value in call.values() if isinstance(value, torch.Tensor))
