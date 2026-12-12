# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1-Pro image (0.0.0+kk31.020490a) runs for these steps of a DSA layer's multi-stream decode
where amd_kernels' prologue does not take the step, on the row this op takes, a launch each: aiter's ``rms_norm``
of the q and of the kv columns (``q_a_layernorm``, ``kv_a_layernorm``), ``concat_and_cache_mla`` of the normalized kv
and k_pe (the fp8_ds_mla insert), and ``F.layer_norm`` of the key columns with the bf16 weight and bias
(``k_index_norm``). The head weights are a view of their columns: in vLLM they are a tensor of their own already.
(vLLM computes the key and head-weight columns there with two more GEMMs, ``wk_index`` and ``wv_index``, although
the extended qkv_a projection already holds them: those are no part of this op.)

All of them are vLLM's and aiter's own: there is no copy that runs without that image, and the baseline raises where
it is missing."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3DsaPrologueBaseline"]

_KV_LORA_RANK, _ROPE_DIM, _KEY_DIM = 512, 64, 128
# concat_and_cache_mla's scale operand (vLLM's k_scale: 1.0), by device
_UNIT: dict = {}


class KimiK3DsaPrologueBaseline(OpBaseline):
    def baseline(
        self,
        *,
        qkv,
        q_norm_weight,
        kv_norm_weight,
        key_norm_weight,
        key_norm_bias,
        kv_cache,
        kv_slots,
        storage="row_major",
        eps=1e-5,
        q_c=None,
        kv_c=None,
        index_key=None,
        index_weights=None,
    ):
        """vLLM's q_c, kv_c and index key, which it allocates, and the head-weight columns; the cache is written in
        place, as in vLLM."""
        import torch
        import torch.nn.functional as F

        try:
            from aiter import rms_norm
            from vllm import _custom_ops as ops
        except ImportError as e:
            raise NotImplementedError("the DSA prologue's stock kernels need vLLM's Kimi-K3.1 image") from e
        if qkv.device not in _UNIT:
            _UNIT[qkv.device] = torch.ones(1, dtype=torch.float32, device=qkv.device)
        q_lora = q_norm_weight.shape[0]
        kv_end = q_lora + _KV_LORA_RANK
        key_at = kv_end + _ROPE_DIM
        head_at = key_at + _KEY_DIM
        q = rms_norm(qkv[:, :q_lora], q_norm_weight, eps)
        kv = rms_norm(qkv[:, q_lora:kv_end], kv_norm_weight, eps)
        n_kv = min(qkv.shape[0], kv_slots.shape[0])
        ops.concat_and_cache_mla(
            kv[:n_kv], qkv[:n_kv, kv_end:key_at], kv_cache, kv_slots[:n_kv], "fp8_ds_mla", _UNIT[qkv.device]
        )
        key = F.layer_norm(qkv[:, key_at:head_at], (_KEY_DIM,), key_norm_weight, key_norm_bias, eps)
        outputs = {"q_c": q, "kv_c": kv, "index_key": key, "index_weights": qkv[:, head_at:]}
        # a caller's buffers hold the result too (the bench passes none)
        for name, given in (
            ("q_c", q_c),
            ("kv_c", kv_c),
            ("index_key", index_key),
            ("index_weights", index_weights),
        ):
            if given is not None:
                given.copy_(outputs[name])
                outputs[name] = given
        return outputs
