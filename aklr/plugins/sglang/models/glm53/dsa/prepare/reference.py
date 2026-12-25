# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.plugins.sglang.models.glm53.criteria import RowSNRCriterion
from aklr.plugins.sglang.models.glm53.dsa.layout import (
    FP8,
    INDEX_DIM,
    ROPE,
    bf16,
    fp8_at_power_of_two,
    fp8_linear,
    index_keys,
    index_views,
    quantized,
    write_index_keys,
)

# an FP8 value has 3 bits of mantissa: a rounding before it that goes the other way moves it a whole step
IN_FP8 = RowSNRCriterion(min_db=22, min_row_db=22)
IN_BF16 = RowSNRCriterion(min_db=30, min_row_db=30)


class Glm53DsaPrepareReference(Reference):
    """The queries and the rows' KV entries, in fp32, rounded where sglang rounds."""

    criteria = {"query": {FP8: IN_FP8}, "kv_cache": {FP8: IN_FP8}}

    def run(self, **inputs: Any) -> Any:
        return _query(**inputs)[0]

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Of a cache, what the step's rows wrote. Every other slot has to hold what it held before, except
        slot 0: the rows that pad a graph write it all at once, and nobody reads it.
        """
        slots = expected["out_cache_loc"]
        slots = slots[slots > 0]
        actual, expected = dict(actual), dict(expected)
        overwritten = {}
        for name, entries in {"kv_cache": lambda cache, at: cache[at], "index_k_cache": index_keys}.items():
            if name not in expected:
                continue
            differs = _differing_slots(name, actual[name], expected[name])
            differs[slots] = differs[0] = False
            if differs.any():
                overwritten[name] = "a slot that is not the step's was written"
            actual[name], expected[name] = entries(actual[name], slots), entries(expected[name], slots)
        found = super().check(actual, expected)
        return Correctness(metrics=found.metrics, failures=found.failures | overwritten)


class Glm53DsaPrepareIndexReference(Glm53DsaPrepareReference):
    """As Glm53DsaPrepareReference, and the index's queries, gates and keys."""

    # queries and keys as check has them, in fp32
    criteria = Glm53DsaPrepareReference.criteria | {
        "index_query": {torch.float32: IN_FP8},
        "index_gates": {torch.float32: IN_BF16},
        "index_k_cache": {torch.float32: IN_FP8},
    }

    def run(self, **inputs: Any) -> Any:
        query, q_lora = _query(**inputs)
        return query, *_index(q_lora=q_lora, **inputs)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Glm53DsaPrepareReference's, of keys with their scales applied. An index query's scale is in its
        gate, and one last bit may decide between two powers of two: codes and gate at half or twice the
        expected scale are the same query.
        """
        for name in ("index_query", "index_gates"):
            got, expects = ((tuple(x.shape), x.dtype) for x in (actual[name], expected[name]))
            if got != expects:
                return Correctness(metrics={}, failures={name: f"{got}, expected {expects}"})
        query, want = actual["index_query"], expected["index_query"]
        largest, expected_largest = (q.float().abs().amax(2).clamp(min=2**-10) for q in (query, want))
        factor = (largest / expected_largest).log2().round().exp2().clamp(0.5, 2)
        at_expected_scale = {
            "index_query": query.float() / factor[..., None],
            "index_gates": actual["index_gates"] * factor,
        }
        return super().check(actual | at_expected_scale, expected | {"index_query": want.float()})


def _query(
    hidden_states: torch.Tensor,
    qkv_a_proj_weight: torch.Tensor,
    qkv_a_proj_weight_scale_inv: torch.Tensor,
    q_a_layernorm_weight: torch.Tensor,
    kv_a_layernorm_weight: torch.Tensor,
    rms_norm_eps: float,
    q_b_proj_weight: torch.Tensor,
    q_b_proj_weight_scale_inv: torch.Tensor,
    w_kc: torch.Tensor,
    w_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_cache: torch.Tensor,
    **_: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The queries [rows, heads, 576] in FP8 and q_lora [rows, 2048], which the index is made from too. Writes
    the rows' KV entries.
    """
    q_a, latent, k_rope = bf16(
        fp8_linear(hidden_states, qkv_a_proj_weight, qkv_a_proj_weight_scale_inv)
    ).split((len(q_a_layernorm_weight), len(kv_a_layernorm_weight), ROPE), dim=1)
    q_lora = _rms_norm(q_a, q_a_layernorm_weight, rms_norm_eps)
    latent = _rms_norm(latent, kv_a_layernorm_weight, rms_norm_eps)
    cos, sin = cos_cache[positions].float().flatten(1), sin_cache[positions].float().flatten(1)
    kv_cache[out_cache_loc, 0] = torch.cat((latent, _rotated(k_rope, cos, sin)), dim=1).to(FP8)

    heads, nope = w_kc.shape[:2]
    q = bf16(fp8_linear(q_lora, q_b_proj_weight, q_b_proj_weight_scale_inv)).unflatten(1, (heads, -1))
    absorbed = torch.einsum("rhn,hnl->rhl", quantized(q[..., :nope]), w_kc.float() * w_scale)
    q_rope = _rotated(q[..., nope:], cos[:, None], sin[:, None])
    return torch.cat((absorbed, q_rope), dim=2).to(FP8), q_lora


def _index(
    hidden_states: torch.Tensor,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    wq_b_weight: torch.Tensor,
    wq_b_weight_scale_inv: torch.Tensor,
    wk_weight: torch.Tensor,
    wk_weight_scale_inv: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    k_norm_eps: float,
    index_k_cache: torch.Tensor,
    **_: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The index's queries [rows, 32, 128] in FP8 and their gates [rows, 32]. Writes the rows' index keys."""
    cos, sin = cos_cache[positions].float().flatten(1), sin_cache[positions].float().flatten(1)
    key = bf16(fp8_linear(hidden_states, wk_weight, wk_weight_scale_inv))
    key = key - key.mean(1, keepdim=True)
    key = key * (key.square().mean(1, keepdim=True) + k_norm_eps).rsqrt()
    key = bf16(key * k_norm_weight.float() + k_norm_bias.float())
    write_index_keys(index_k_cache, out_cache_loc, *fp8_at_power_of_two(_transformed(key, cos, sin)))

    heads = len(weights_proj_weight)
    q = bf16(fp8_linear(q_lora, wq_b_weight, wq_b_weight_scale_inv)).unflatten(1, (heads, INDEX_DIM))
    query, scales = fp8_at_power_of_two(_transformed(q, cos[:, None], sin[:, None]))
    gates = bf16(bf16(hidden_states.float() @ weights_proj_weight.float().T) * heads**-0.5)
    return query, gates * scales * INDEX_DIM**-0.5


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return bf16(x * (x.square().mean(1, keepdim=True) + eps).rsqrt() * weight.float())


def _rotated(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x, each pair (2i, 2i + 1) of its last axis turned by angle i."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def _transformed(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """An index query or key [..., 128], rotated on its first 64 values, through a Hadamard transform."""
    x = torch.cat((bf16(_rotated(x[..., :ROPE], cos, sin)), x[..., ROPE:]), dim=-1)
    for bit in range(INDEX_DIM.bit_length() - 1):
        a, b = x.unflatten(-1, (-1, 2, 1 << bit)).unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2).flatten(-3)
    return bf16(x * INDEX_DIM**-0.5)


def _differing_slots(name: str, one: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Which slots two caches have different bytes at [slots]."""
    if name == "kv_cache":
        return (one.view(torch.uint8) != other.view(torch.uint8)).flatten(1).any(1)
    (values, scales), (other_values, other_scales) = index_views(one), index_views(other)
    keys = (values.view(torch.uint8) != other_values.view(torch.uint8)).any(4).any(2)
    return (keys.flatten(1) | (scales.view(torch.int32) != other_scales.view(torch.int32))).flatten()
