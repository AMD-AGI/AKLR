# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: vLLM's head of a DSA layer composed of the references of the ops vLLM runs
there, in its order. The attention residual (``kimi_k3_attn_res``) gives the layer's input x and leaves the prefix
and the bank; the extended qkv_a projection and the output gate's projection of x are each a float32 product
rounded once to bf16, as a linear's GEMM hands it on; the prologue (``kimi_k3_dsa_prologue``) takes the first's
row for the two RMS norms, the KV record and the index key's LayerNorm.

A kernel sums a projection's 7168 products in an order of its own and rounds x from sums of its own, so what it
hands the prologue's stages is a bf16 step from the reference's in some elements, and where a sum cancels that
is many steps of the small value: its outputs are held as signals (the contract's bounds). A KV record is then
no longer the reference's within a code's step (a latent value next to zero is stored at whatever the kernel's
own sum left of it), so the cache is held in three parts (``check``): every byte outside the rows' records as it
was; the records' RoPE part, the projection's own columns, as a signal; and every record, bit for bit, vLLM's
record of the kernel's own kv_c row, whose distance from the reference's the contract bounds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import KimiK3AttnResReference
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.reference import (
    KV_LORA_RANK,
    TILE,
    KimiK3DsaPrologueReference,
    fp8_ds_mla_records,
)

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["KimiK3DsaPreReference"]

# a record's bytes before its RoPE part: the latent's codes and its tiles' scales
_ROPE_AT = KV_LORA_RANK + 4 * (KV_LORA_RANK // TILE)


class KimiK3DsaPreReference(OpReference):
    def reference(
        self,
        *,
        prefix,
        delta,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkv_weight,
        gate_weight,
        q_norm_weight,
        kv_norm_weight,
        key_norm_weight,
        key_norm_bias,
        kv_cache,
        kv_slots,
        n_blocks,
        write_bank,
        eps,
        **_,
    ):
        """q_c, kv_c, index_key, index_weights and gate, then the prefix, the bank and kv_cache as the call
        leaves them; for ``check``, kv_written, the records it writes, and kv_rows, the row each of them is
        of."""
        import torch

        seam = KimiK3AttnResReference().reference(
            prefix=prefix,
            addend=delta,
            bank=bank,
            score_norm_weight=res_norm_weight,
            score_proj_weight=res_proj_weight,
            norm_weight=in_norm_weight,
            n_valid_rows=n_blocks,
            write_bank=write_bank,
            score_eps=eps,
            norm_eps=eps,
        )
        x = seam["out"].float()
        head = KimiK3DsaPrologueReference().reference(
            qkv=rounded_to_bfloat16(x @ qkv_weight.float().T).to(prefix.dtype),
            q_norm_weight=q_norm_weight,
            kv_norm_weight=kv_norm_weight,
            key_norm_weight=key_norm_weight,
            key_norm_bias=key_norm_bias,
            kv_cache=kv_cache,
            kv_slots=kv_slots,
            eps=eps,
        )
        written = head["kv_written"]
        n_kv = min(prefix.shape[0], kv_slots.shape[0])
        slots = kv_slots[:n_kv].long()
        stored = (slots >= 0) & (slots < written.numel())
        kv_rows = torch.full(written.shape, -1, dtype=torch.long, device=prefix.device)
        kv_rows.view(-1)[slots[stored]] = torch.arange(n_kv, device=prefix.device)[stored]
        return {
            "q_c": head["q_c"],
            "kv_c": head["kv_c"],
            "index_key": head["index_key"],
            "index_weights": head["index_weights"],
            # as it is: vLLM's combine takes its sigmoid
            "gate": rounded_to_bfloat16(x @ gate_weight.float().T).to(prefix.dtype),
            "prefix": seam["prefix"],
            "bank": seam["bank"],
            "kv_cache": head["kv_cache"],
            "kv_written": written,
            "kv_rows": kv_rows,
        }

    def check(self, outputs, expected, schema):
        """The outputs, the prefix and the bank under their bounds, and the cache (``_kv_cache_failure``) with
        its bound on the records' RoPE part."""
        failures = {}
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            bound = spec.error_bounds[0][1]
            if name == "kv_cache":
                detail = _kv_cache_failure(outputs, expected, bound)
            else:
                is_passed, why = bound.compare(outputs[name], expected[name])
                detail = None if is_passed else why
            if detail:
                failures[name] = detail
        return failures


def _kv_cache_failure(outputs, expected, bound) -> str | None:
    """Why the cache is not the call's: a byte outside the rows' records changed; the records' RoPE part, the
    projection's k_pe columns of the kernel's own sums, is past ``bound`` of the reference's as bf16 values; or
    a record is not vLLM's fp8_ds_mla record of the kernel's own kv_c row and RoPE part, bit for bit (the
    scales' division is the CPU's: on a GPU torch divides by a rounded reciprocal, a scale off where a tile's
    largest value is 448 times a power of two)."""
    import torch

    cache, reference, written = outputs["kv_cache"], expected["kv_cache"], expected["kv_written"]
    if not torch.equal(cache[~written], reference[~written]):
        return "a byte outside the rows' records changed"
    records = cache[written]
    if not records.shape[0]:
        return None
    rope, wanted = (t[written][:, _ROPE_AT:].contiguous().view(torch.bfloat16) for t in (cache, reference))
    is_passed, why = bound.compare(rope, wanted)
    if not is_passed:
        return f"the records' k_pe: {why}"
    own_rows: Tensor = outputs["kv_c"][expected["kv_rows"][written]]
    own = fp8_ds_mla_records(own_rows.cpu(), rope.cpu())
    unequal = int((own != records.cpu()).any(dim=1).sum())
    if unequal:
        return f"{unequal} of {records.shape[0]} records are not vLLM's record of the kernel's own kv_c row"
    return None
