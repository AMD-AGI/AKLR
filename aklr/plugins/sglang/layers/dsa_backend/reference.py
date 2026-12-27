# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: the fp8 queries and KV rows decoded
exactly, nothing rounded in between (the kernels' bf16 and fp8 steps are theirs)."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.topk.reference import AnyOrderInFullRowsReference

__all__ = [
    "KV_ROW_BYTES",
    "ROPE_DIM",
    "DsaKvStoreFp8Reference",
    "DsaSparseMlaReference",
    "DsaTopkTransformReference",
]

# The RoPE part of a query head and of a KV row: the DSA models' (sglang's kernel takes a
# power of 2)
ROPE_DIM = 64
# an fp8_ds_mla KV row: 512 fp8 values, a float32 scale per 128 of them, the RoPE part in bf16
KV_ROW_BYTES = 512 + 4 * 4 + 2 * ROPE_DIM
# tokens a step: a chunk gathers [tokens, topk, kv_dim] rows
_CHUNK_TOKENS = 16


class DsaSparseMlaReference(OpReference):
    def reference(self, *, q, kv_cache, topk_indices, sm_scale, rope_dim=ROPE_DIM, **_):
        """Decode or prefill: each head's softmax over the scores q . row * sm_scale of the
        rows its token's top-k slots name (-1: none, never a weight), weighing the rows'
        latent parts, all of a row but its last rope_dim values; 0 for a token that reads no row."""
        latent = q.shape[-1] - rope_dim
        q = q.float()
        # gathered as bytes: the fp8 rows decode only where a token reads them
        pool = kv_cache.view(torch.uint8)
        slots = topk_indices.long()
        output = q.new_zeros((*q.shape[:2], latent))
        for start in range(0, q.shape[0], _CHUNK_TOKENS):
            chunk = slice(start, start + _CHUNK_TOKENS)
            picked = slots[chunk]
            rows = pool[picked.clamp(min=0)].view(kv_cache.dtype).float()
            scores = torch.einsum("thc,tkc->thk", q[chunk], rows) * sm_scale
            scores = scores.masked_fill((picked < 0)[:, None], -torch.inf)
            # a token that reads no row gets 0
            weights = scores.softmax(-1).nan_to_num(0.0)
            output[chunk] = torch.einsum("thk,tkr->thr", weights, rows[..., :latent])
        return {"output": output.to(torch.bfloat16)}


class DsaTopkTransformReference(AnyOrderInFullRowsReference):
    def reference(self, *, score, lengths, page_table_size_1, cu_seqlens_q, out_page_indices, **_):
        """Each row's top-k positions, or all of them in order for a short row, through its
        sequence's page table."""
        topk = out_page_indices.shape[-1]
        width = min(topk, score.shape[-1])
        lengths = lengths.long().unsqueeze(-1)
        positions = torch.arange(score.shape[-1], device=score.device)
        # float32 compares exactly: the scores rank as stored.
        ranked = score.masked_fill(positions >= lengths, -torch.inf).argsort(
            dim=-1, descending=True, stable=True
        )[:, :width]
        selected = torch.where(lengths <= topk, positions[:width], ranked)
        is_selected = positions[:width] < lengths
        rows = torch.arange(score.shape[0], device=score.device)
        sequences = torch.searchsorted(cu_seqlens_q[1:].long(), rows, right=True)
        slots = page_table_size_1[
            sequences[:, None], selected.clamp(max=page_table_size_1.shape[1] - 1)
        ].long()
        out = torch.nn.functional.pad(torch.where(is_selected, slots, -1), (0, topk - width), value=-1)
        return {"out_page_indices": out.to(out_page_indices.dtype)}


class DsaKvStoreFp8Reference(OpReference):
    def reference(self, *, k_nope, k_rope, loc, kv_buffer, rank=0, cp_world_size=8, **_):
        """Nothing, and kv_buffer with this rank's tokens' rows stored. Rounding points: each 128-value tile
        of k_nope to fp8 at its power-of-two scale (the smallest at or above max(amax / 448, 1e-4))."""
        n_tokens = k_nope.shape[0]
        tiles = k_nope.reshape(n_tokens, -1, 128).float()
        mantissa, exponent = torch.frexp((tiles.abs().amax(dim=-1) / 448.0).clamp(min=1e-4))
        # frexp's mantissa is in [0.5, 1): a power of two is 0.5 * 2^exponent and stays put
        scale = torch.ldexp(torch.ones_like(mantissa), torch.where(mantissa == 0.5, exponent - 1, exponent))
        values = (tiles / scale[..., None]).clamp(-448.0, 448.0).reshape(n_tokens, -1).to(torch.float8_e4m3fn)
        rows = torch.cat(
            [
                values.view(torch.uint8),
                scale.float().contiguous().view(torch.uint8).reshape(n_tokens, -1),
                k_rope.reshape(n_tokens, -1).contiguous().view(torch.uint8).reshape(n_tokens, -1),
            ],
            dim=-1,
        )
        stored = kv_buffer.clone()
        own = (loc != 0) & (loc % cp_world_size == rank)
        stored_rows = torch.div(loc[own], cp_world_size, rounding_mode="floor")
        stored[stored_rows] = rows[own]
        return {
            "no_values": torch.zeros(0, device=kv_buffer.device),
            "kv_buffer": stored,
            "stored_rows": stored_rows,
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check``, whose bound lets a byte land a code off (an fp8 value at a rounding tie), and
        every byte but the stored rows' fp8 values exact: their scales, their RoPE part and the rows no token of
        this rank stores."""
        failures = super().check(outputs, expected, schema)
        got, want = outputs["kv_buffer"], expected["kv_buffer"]
        is_exact = torch.ones_like(got, dtype=torch.bool)
        is_exact[expected["stored_rows"], :512] = False
        if not torch.equal(got[is_exact], want[is_exact]):
            failures = {
                **failures,
                "kv_buffer": "a scale, a RoPE byte or a row this rank does not store differs",
            }
        return failures
