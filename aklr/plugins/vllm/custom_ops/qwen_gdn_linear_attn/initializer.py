# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch
from torch.nn import functional

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

CHUNK = 64  # FLA_CHUNK_SIZE, which vLLM's chunk metadata is made with
STATE_STD = 0.05  # test_rocm_prefill_numerics_and_output_layout's initial state


def sequence_lengths(tokens: int, sequences: int, chunks: int) -> list[int]:
    """Lengths of sequences that sum to tokens and take chunks 64-token chunks: the chunks spread evenly
    over the sequences, the first ones one more, and the tokens likewise, each sequence filling its last
    chunk in part or in full. Raises ValueError where no lengths do.
    """
    counts = [chunks // sequences + (index < chunks % sequences) for index in range(sequences)]
    least = [CHUNK * (count - 1) + 1 for count in counts]
    room = [CHUNK * count - low for count, low in zip(counts, least, strict=True)]
    extra = tokens - sum(least)
    if min(counts) < 1 or not 0 <= extra <= sum(room):
        raise ValueError(f"{sequences} sequences of {tokens} tokens cannot take {chunks} chunks of {CHUNK}")
    lengths = []
    for index, (low, space) in enumerate(zip(least, room, strict=True)):
        share = min(space, math.ceil(extra / (sequences - index)))
        lengths.append(low + share)
        extra -= share
    return lengths


class ChunkGatedDeltaRuleInitializer(Initializer):
    """A prefill as vLLM makes one, for a workload fixed in full. The sequences' lengths from
    sequence_lengths; cu_seqlens, chunk_indices and chunk_offsets from them as vLLM's metadata builder
    makes them. q and k l2-normalized, as fused_post_conv_prep gives them, unless the kernel is to do it;
    v N(0, 1); g and beta in float32 from a and b drawn N(0, 1) in q's dtype and FLA's synthetic A_log and
    dt_bias, as the layer's gating computes them; an initial state N(0, STATE_STD) for the even sequences,
    whose tokens continue a cached state, and 0 for the odd ones, which start one, as
    gather_initial_states gives it. No core_attn_out and no aiter_prefill_metadata.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces or not all(isinstance(value, FixedValue) for value in workload.axes.values()):
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        lengths = sequence_lengths(sizes["t"], sizes["n"], sizes["chunks"])
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)

        def normal(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator)

        activations = dtypes["q"]
        q = normal(1, sizes["t"], sizes["hk"], sizes["dk"]).to(activations)
        k = normal(1, sizes["t"], sizes["hk"], sizes["dk"]).to(activations)
        if not scalars["use_qk_l2norm_in_kernel"]:
            q, k = functional.normalize(q, p=2, dim=-1), functional.normalize(k, p=2, dim=-1)
        v = normal(1, sizes["t"], sizes["hv"], sizes["dv"]).to(activations)
        a = normal(1, sizes["t"], sizes["hv"]).to(activations)
        b = normal(1, sizes["t"], sizes["hv"]).to(activations)
        # FLA's GatedDeltaNet synthetic A_log and dt_bias
        a_log = torch.log(torch.rand(sizes["hv"], generator=generator) * 16)
        low, high = math.log(0.001), math.log(0.1)
        dt = torch.exp(torch.rand(sizes["hv"], generator=generator) * (high - low) + low).clamp(min=1e-4)
        dt_bias = dt + torch.log(-torch.expm1(-dt))
        g = -a_log.exp() * functional.softplus(a.float() + dt_bias)
        beta = torch.sigmoid(b.float())
        initial_state = normal(sizes["n"], sizes["hv"], sizes["dv"], sizes["dk"]) * STATE_STD
        initial_state[1::2] = 0
        bounds = torch.tensor([0, *lengths]).cumsum(0)
        counts = [-(-length // CHUNK) for length in lengths]
        within = torch.cat([torch.arange(count) for count in counts])
        chunk_indices = torch.stack([within.eq(0).cumsum(0) - 1, within], 1)
        chunk_offsets = torch.tensor([0, *counts]).cumsum(0)
        return [
            {
                "q": q,
                "k": k,
                "v": v,
                "g": g.to(dtypes["g"]),
                "beta": beta.to(dtypes["beta"]),
                "initial_state": initial_state.to(dtypes["initial_state"]),
                "cu_seqlens": bounds.to(dtypes["cu_seqlens"]),
                "chunk_indices": chunk_indices.to(dtypes["chunk_indices"]),
                "chunk_offsets": chunk_offsets.to(dtypes["chunk_offsets"]),
                "core_attn_out": None,
            }
            | scalars
        ]
