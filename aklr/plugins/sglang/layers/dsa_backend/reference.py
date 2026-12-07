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
    "DsaDcpDecodeAbsorbPrepReference",
    "DsaDcpDecodePrepReference",
    "DsaDcpGlobalTopkAbsorbPrepReference",
    "DsaKvStoreFp8Reference",
    "DsaSparseMlaReference",
    "DsaTopkTransformReference",
    "kv_bytes_failure",
]

# The RoPE part of a query head and of a KV row: the DSA models' (sglang's kernel takes a
# power of 2)
ROPE_DIM = 64
# an fp8_ds_mla KV row: 512 fp8 values, a float32 scale per 128 of them, the RoPE part in bf16
KV_ROW_BYTES = 512 + 4 * 4 + 2 * ROPE_DIM
# its fp8 values: the row's first bytes
_KV_FP8_BYTES = 512
# tokens a step: a chunk gathers [tokens, topk, kv_dim] rows
_CHUNK_TOKENS = 16


class DsaSparseMlaReference(OpReference):
    def reference(self, *, q, kv_cache, topk_indices, sm_scale, **_):
        """Decode or prefill: each head's softmax over the scores q . row * sm_scale of the
        rows its token's top-k slots name (-1: none, never a weight), weighing the rows'
        latent parts; 0 for a token that reads no row."""
        latent = q.shape[-1] - ROPE_DIM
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


def _localized(slots, cp_world_size, rank):
    """(local_slots, lengths) of ``slots``: each row's slots of this rank (slot >= 0, slot % cp_world_size ==
    rank) as local rows slot // cp_world_size at its front, in order, -1 after, and their count."""
    own = (slots >= 0) & (slots % cp_world_size == rank)
    lengths = own.sum(dim=-1, dtype=torch.int32)
    # owned slots first, in order (a stable sort of the not-owned flag), then -1
    order = (~own).to(torch.int8).argsort(dim=-1, stable=True)
    picked = slots.gather(-1, order)
    kept = torch.arange(slots.shape[-1], device=slots.device) < lengths[:, None]
    local = torch.where(kept, torch.div(picked, cp_world_size, rounding_mode="floor"), -1).to(torch.int32)
    return local, lengths


class DsaDcpDecodePrepReference(OpReference):
    def reference(self, *, slots, q_nope, q_rope, rank=0, cp_world_size=8, **_):
        """local_slots, lengths, q_fp8, q_scale and q_rope_out. Rounding points: each 32-value block of
        q_nope to fp8 at 2^-e, e from the float32 amax."""
        local, lengths = _localized(slots, cp_world_size, rank)
        rows, d = slots.shape[0], q_nope.shape[-1]
        heads = q_nope.shape[0] // rows
        blocks = q_nope.float().reshape(rows, heads, d // 32, 32)
        amax = blocks.abs().amax(dim=-1)
        e = torch.ceil(torch.log2(amax.clamp(min=1e-30) / 448.0)).clamp(-127.0, 127.0)
        q = (blocks * torch.exp2(-e)[..., None]).reshape(rows, heads, d).to(torch.float8_e4m3fn)
        return {
            "local_slots": local,
            "lengths": lengths,
            "q_fp8": q,
            "q_scale": (e + 127.0).to(torch.uint8),
            "q_rope_out": q_rope.reshape(rows, heads, -1).contiguous(),
        }


class DsaDcpDecodeAbsorbPrepReference(DsaDcpDecodePrepReference):
    def reference(self, *, slots, q_nope, w_kc, q_rope, rank=0, cp_world_size=8, **_):
        """DsaDcpDecodePrepReference's outputs for the absorbed queries. Rounding points: each head's
        q_nope . w_kc^T, a float32 product, to bf16; then the prep's."""
        heads = w_kc.shape[0]
        q = q_nope.reshape(-1, heads, q_nope.shape[-1]).float()
        absorbed = torch.einsum("rhk,hnk->rhn", q, w_kc.float()).to(q_nope.dtype)
        return super().reference(
            slots=slots,
            q_nope=absorbed.reshape(-1, 1, absorbed.shape[-1]),
            q_rope=q_rope,
            rank=rank,
            cp_world_size=cp_world_size,
        )


def kv_bytes_failure(kv_buffer, expected, written_rows):
    """Why ``kv_buffer`` is not ``expected``, the reference's, byte for byte outside the fp8 values of its
    rows ``written_rows``; None when it is. The contract's bound of one code is for an fp8 value at a rounding
    tie. Declared on the whole byte buffer, it would also pass a scale byte or a RoPE byte of a written row,
    or any byte of a row not written, one off: those are held exactly here."""
    exact = torch.ones_like(expected, dtype=torch.bool)
    exact[written_rows, :_KV_FP8_BYTES] = False
    differ = (kv_buffer != expected) & exact
    if not bool(differ.any()):
        return None
    row, byte = (int(i) for i in differ.nonzero()[0])
    return (
        f"{int(differ.sum())} bytes outside the written rows' fp8 values differ, the first at "
        f"({row}, {byte}): {int(kv_buffer[row, byte]):#04x}, expected {int(expected[row, byte]):#04x}"
    )


class DsaKvStoreFp8Reference(OpReference):
    def reference(self, *, k_nope, k_rope, loc, kv_buffer, rank=0, cp_world_size=8, **_):
        """Nothing, kv_buffer with this rank's tokens' rows stored, and those rows, for check. Rounding
        points: each 128-value tile of k_nope to fp8 at its power-of-two scale (the smallest at or above
        max(amax / 448, 1e-4))."""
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
        written = torch.div(loc[own], cp_world_size, rounding_mode="floor")
        stored[written] = rows[own]
        return {
            "no_values": torch.zeros(0, device=kv_buffer.device),
            "kv_buffer": stored,
            "written_rows": written,
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check``, and kv_buffer byte for byte outside the fp8 values of the rows written
        (``kv_bytes_failure``)."""
        failures = super().check(outputs, expected, schema)
        why = kv_bytes_failure(outputs["kv_buffer"], expected["kv_buffer"], expected["written_rows"])
        if why is not None:
            failures.setdefault("kv_buffer", why)
        return failures


class DsaDcpGlobalTopkAbsorbPrepReference(OpReference):
    def reference(
        self, *, gathered, positions, global_lens, page_table, q_nope, w_kc, q_rope, span=512, rank=0, **_
    ):
        """out: each row's highest candidates by their float32 bits ordered as numbers (sglang's key: -0 under
        +0), of equal ones at the cut the first in sglang's order (candidate c = rank * topk + entry by c % 1024,
        then c // 1024: its 1024-thread block's), their slots as this rank maps its own; then
        DsaDcpDecodeAbsorbPrepReference's outputs with out as the slots; and the group's ranks and this rank
        (``shard``), for check."""
        rows, topk = positions.shape
        world = gathered.shape[0] // max(rows, 1)
        device = gathered.device
        bits = gathered.view(world, rows, topk).transpose(0, 1).reshape(rows, -1).view(torch.int32).long()
        keys = torch.where(bits < 0, -1 - bits, bits + 2**31)
        ranks = torch.arange(world, device=device)[:, None]
        counts = ((global_lens.long()[:, None, None] + world - 1 - ranks[None]) // world).clamp(max=topk)
        valid = (torch.arange(topk, device=device)[None, None, :] < counts).reshape(rows, -1)
        threads = 1024
        order = torch.arange(world * topk // threads, device=device)[None, :] * threads
        order = (order + torch.arange(threads, device=device)[:, None]).reshape(-1)
        ranked = (
            keys[:, order].masked_fill(~valid[:, order], -1).argsort(dim=-1, descending=True, stable=True)
        )
        chosen = order[ranked[:, :topk]]
        taken = torch.arange(topk, device=device) < valid.sum(-1, keepdim=True)
        p = positions.long().gather(1, chosen % topk)
        page = (p // span).clamp(0, page_table.shape[1] - 1)
        slots = page_table.long().gather(1, page) * span + p % span
        out = torch.where(taken & (chosen // topk == rank), slots, -1).to(torch.int32)
        prep = DsaDcpDecodeAbsorbPrepReference().reference(
            slots=out, q_nope=q_nope, w_kc=w_kc, q_rope=q_rope, rank=rank, cp_world_size=world
        )
        return {"out": out, **prep, "shard": torch.tensor([world, rank])}

    def check(self, outputs, expected, schema):
        """``OpReference.check`` on out's and local_slots' rows sorted: their order is the kernel's. Sorted
        rows pass slots compacted in another order than out's, so local_slots and lengths are also held, value
        for value, to the compaction of the kernel's own out in its order (``_localized``)."""
        ordered = ("out", "local_slots")
        failures = super().check(
            {**outputs, **{n: outputs[n].sort(dim=-1).values for n in ordered}},
            {**expected, **{n: expected[n].sort(dim=-1).values for n in ordered}},
            schema,
        )
        world, rank = (int(v) for v in expected["shard"])
        for name, wanted in zip(("local_slots", "lengths"), _localized(outputs["out"], world, rank)):
            differing = int((outputs[name] != wanted).sum())
            if differing:
                failures.setdefault(
                    name, f"{differing} of {wanted.numel()} values are not the compaction of the kernel's out"
                )
        return failures
