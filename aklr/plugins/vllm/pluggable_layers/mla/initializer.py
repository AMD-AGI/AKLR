# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload
from aklr.plugins.vllm.pluggable_layers.mla.reference import rms_norm, rotate

# initializer_range of DeepSeek-V2-Lite's and GLM-4.7-Flash's config.json, for the projections
WEIGHT_STD = 0.02
# The spread of a norm's weight around 1: synthetic, no checkpoint's statistics were measured
NORM_WEIGHT_STD = 0.1
ROPE_BASE = 10000.0
# The cache's tokens are projected this many at a time
CHUNK = 16384


class MultiHeadLatentAttentionInitializer(Initializer):
    """A decode step of a token a request, for a workload fixed in full. Synthetic values, real structure:

    - Each request's context, 1 to max_blocks * block_slots tokens, its token the last. Its blocks are
      distinct blocks of the cache, in shuffled order; its position its context's length - 1, its slot that
      position's in its blocks.
    - The projections N(0, WEIGHT_STD), the norms' weights N(1, NORM_WEIGHT_STD), hidden_states N(0, 1)
      as an RMS-normed layer input is, all in bf16.
    - cos_sin_cache a RoPE table of base ROPE_BASE in the workload's dtype, in place of a YaRN table.
    - Every cache entry is the layer's own latent and rotated key of a token N(0, 1), at the position its
      slot holds in its request (0 in blocks no request holds), rounded to bf16 as vLLM stores it.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces or not all(isinstance(value, FixedValue) for value in workload.axes.values()):
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        table_value = workload.inputs["cos_sin_cache"]
        assert isinstance(table_value, TensorValue) and table_value.dtype is not None
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)

        def normal(*shape: int, std: float = 1.0, mean: float = 0.0) -> torch.Tensor:
            values = torch.randn(shape, generator=generator, device=device) * std + mean
            return values.to(torch.bfloat16)

        rows, block_slots, width = sizes["tokens"], sizes["block_slots"], sizes["max_blocks"]
        hidden, kv_lora_rank, rotary = sizes["hidden"], sizes["kv_lora"], sizes["rope"]
        has_q_lora = workload.inputs["q_a_norm_weight"] != TensorValue(dtype=None)
        q_lora_rank = sizes["q_lora"] if has_q_lora else 0
        assert sizes["blocks"] >= rows * width, "each request holds blocks of its own"

        seq_lens = torch.randint(1, width * block_slots + 1, (rows,), generator=generator, device=device)
        order = torch.randperm(sizes["blocks"], generator=generator, device=device)
        block_table = order[: rows * width].view(rows, width)
        positions = seq_lens - 1
        slot_mapping = block_table.gather(1, (positions // block_slots).unsqueeze(1)).squeeze(1)
        slot_mapping = slot_mapping * block_slots + positions % block_slots

        a_weight = normal(sizes["a_rows"], hidden, std=WEIGHT_STD)
        kv_a_norm_weight = normal(kv_lora_rank, std=NORM_WEIGHT_STD, mean=1.0)
        exponents = torch.arange(0, rotary, 2, dtype=torch.float, device=device) / rotary
        angles = torch.outer(
            torch.arange(sizes["cache_positions"], dtype=torch.float, device=device), ROPE_BASE**-exponents
        )
        cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(table_value.dtype)

        held_position = torch.zeros(sizes["blocks"], block_slots, dtype=torch.long, device=device)
        held_position[block_table] = torch.arange(width * block_slots, device=device).view(width, block_slots)
        held_position = held_position.flatten()
        latent_weight = a_weight[q_lora_rank:].float()
        entries = []
        for start in range(0, held_position.shape[0], CHUNK):
            held = held_position[start : start + CHUNK]
            latent = normal(held.shape[0], hidden).float() @ latent_weight.T
            cos, sin = cos_sin_cache[held].float().chunk(2, dim=-1)
            kv_c = rms_norm(latent[:, :kv_lora_rank], kv_a_norm_weight, scalars["eps"])
            entries.append(
                torch.cat((kv_c, rotate(latent[:, kv_lora_rank:], cos, sin, scalars["is_neox_style"])), -1)
            )
        kv_cache = torch.cat(entries).to(torch.bfloat16).view(sizes["blocks"], block_slots, sizes["latent"])

        inputs = {
            "positions": positions,
            "hidden_states": normal(rows, hidden),
            "a_weight": a_weight,
            "q_a_norm_weight": normal(q_lora_rank, std=NORM_WEIGHT_STD, mean=1.0) if has_q_lora else None,
            "q_weight": normal(sizes["q_rows"], sizes["q_in"], std=WEIGHT_STD),
            "kv_a_norm_weight": kv_a_norm_weight,
            "kv_b_weight": normal(sizes["kv_b_rows"], kv_lora_rank, std=WEIGHT_STD),
            "o_weight": normal(hidden, sizes["o_in"], std=WEIGHT_STD),
            "cos_sin_cache": cos_sin_cache,
            "kv_cache": kv_cache,
            "slot_mapping": slot_mapping,
            "block_table": block_table.to(torch.int32),
            "seq_lens": seq_lens.to(torch.int32),
        }
        return [inputs | scalars]
