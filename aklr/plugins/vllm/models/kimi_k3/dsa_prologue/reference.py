# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA decode prologue from the rules of the calls vLLM makes for it, in torch: the two RMS norms in float32 with
one rounding to bf16, the kv row's fp8_ds_mla record as ``concat_and_cache_mla`` stores it, the index key's
LayerNorm in float32 with one rounding to bf16, and the head-weight columns as they are. A kernel's sums, in its own
order, round a norm's value to the other neighbouring bf16 value where the sum lies at a tie; ``check`` states how
far the records may follow."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.contract.reference import OpReference
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import HEAD_DIM

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "FP8_LARGEST",
    "KV_LORA_RANK",
    "RECORD_BYTES",
    "ROPE_DIM",
    "SCALE_FLOOR",
    "TILE",
    "KimiK3DsaPrologueReference",
    "fp8_ds_mla_records",
]

# A DSA layer's latent row and RoPE part, and the fp8_ds_mla record of a token: the latent's e4m3 codes, a float32
# scale per 128-column tile, then the RoPE part in bf16
KV_LORA_RANK = 512
ROPE_DIM = 64
TILE = 128
RECORD_BYTES = KV_LORA_RANK + 4 * (KV_LORA_RANK // TILE) + 2 * ROPE_DIM
# e4m3's largest value, which a tile's largest magnitude is scaled to at most; the scale's floor before its
# power-of-two round-up (vLLM's concat_and_cache_ds_mla_kernel)
FP8_LARGEST = 448.0
SCALE_FLOOR = 1e-4

# the fraction of the records' scales, and of the bytes under an equal scale, that are the reference's, at least: a
# norm's value one bf16 step off moves a code only at a rounding boundary, and a scale only at a power of two
_EQUAL_FRACTION = 0.99


def _power_of_two_at_least(x: Tensor) -> Tensor:
    """The smallest power of two not below each positive float32 of ``x``."""
    import torch

    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)
    return (exponent << 23).view(torch.float32)


def fp8_ds_mla_records(latent: Tensor, rope: Tensor) -> Tensor:
    """The fp8_ds_mla records [n, 656] uint8 of ``latent`` [n, 512] and ``rope`` [n, 64], both bf16, as vLLM's
    ``concat_and_cache_ds_mla_kernel`` stores them: per 128-column tile the scale 2^ceil(log2(max(amax / 448, 1e-4)))
    in float32 and the e4m3 codes of value / scale (to nearest, ties to even), then the four scales, then ``rope``."""
    import torch

    tiles = latent.float().unflatten(-1, (-1, TILE))
    scale = _power_of_two_at_least(torch.clamp(tiles.abs().amax(dim=-1) / FP8_LARGEST, min=SCALE_FLOOR))
    codes = (tiles / scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
    n = latent.shape[0]
    return torch.cat(
        [codes, scale.view(torch.uint8).view(n, -1), rope.contiguous().view(torch.uint8).view(n, -1)], dim=1
    )


class KimiK3DsaPrologueReference(OpReference):
    def reference(
        self,
        *,
        qkv,
        q_norm_weight,
        kv_norm_weight,
        key_norm_weight,
        key_norm_bias,
        kv_cache,
        kv_slots,
        eps,
        **_,
    ):
        """q_c, kv_c, index_key and index_weights, and kv_cache as the call leaves it; kv_written, the records it
        writes, for ``check``."""
        import torch

        n_rows = qkv.shape[0]
        q_lora = q_norm_weight.shape[0]
        kv_end = q_lora + KV_LORA_RANK
        key_at = kv_end + ROPE_DIM
        x = qkv.float()

        def rms_norm(rows, weight):
            return (rows * (rows.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.float()).to(
                qkv.dtype
            )

        q_c = rms_norm(x[:, :q_lora], q_norm_weight)
        kv_c = rms_norm(x[:, q_lora:kv_end], kv_norm_weight)
        # F.layer_norm of a bf16 row: float32 statistics, bf16 weight and bias, one rounding
        centered = x[:, key_at : key_at + HEAD_DIM]
        centered = centered - centered.mean(dim=-1, keepdim=True)
        rstd = (centered.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
        index_key = (key_norm_weight.float() * (rstd * centered) + key_norm_bias.float()).to(qkv.dtype)

        # .clone(): the call's cache is not written
        blocks = kv_cache.clone(memory_format=torch.contiguous_format)
        n_kv = min(n_rows, kv_slots.shape[0])
        slots = kv_slots[:n_kv].long()
        stored = (slots >= 0) & (slots < blocks.shape[0] * blocks.shape[1])
        blocks.view(-1, RECORD_BYTES)[slots[stored]] = fp8_ds_mla_records(
            kv_c[:n_kv][stored], qkv[:n_kv, kv_end:key_at][stored]
        )
        kv_written = torch.zeros(blocks.shape[:2], dtype=torch.bool, device=qkv.device)
        kv_written.view(-1)[slots[stored]] = True
        return {
            "q_c": q_c,
            "kv_c": kv_c,
            "index_key": index_key,
            "index_weights": qkv[:, key_at + HEAD_DIM :].clone(memory_format=torch.contiguous_format),
            "kv_cache": blocks,
            "kv_written": kv_written,
        }

    def check(self, outputs, expected, schema):
        """The outputs under their bounds; the cache's records as values in the reference's scales (a record whose
        tile scale is one power of two off the reference's holds the same values at that step), with every byte
        outside the records as it was, k_pe's bytes the reference's, and nearly all bytes of the records equal."""
        failures = {}
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            bound = spec.error_bounds[0][1]
            if name == "kv_cache":
                detail = _kv_cache_failure(outputs[name], expected, bound)
            else:
                is_passed, why = bound.compare(outputs[name], expected[name])
                detail = None if is_passed else why
            if detail:
                failures[name] = detail
        return failures


def _scale_failure(actual: Tensor, expected: Tensor, what: str) -> str | None:
    """Why scales (float32, powers of two) are not the reference's: one more than a step off, or more of them off
    than one in a hundred (one, of fewer than a hundred)."""
    off = actual != expected
    if bool((off & (actual != 2 * expected) & (2 * actual != expected)).any()):
        return f"a {what} scale is more than one power of two off the reference's"
    if int(off.sum()) > max(1, int((1 - _EQUAL_FRACTION) * off.numel())):
        return f"{int(off.sum())} of {off.numel()} {what} scales are not the reference's"
    return None


def _unequal_failure(actual: Tensor, expected: Tensor, same_scale: Tensor, what: str) -> str | None:
    """Why the bytes [.., units, bytes] of the units at the reference's scale are not nearly all the reference's."""
    equal = (actual == expected)[same_scale]
    fraction = equal.float().mean().item() if equal.numel() else 1.0
    if fraction < _EQUAL_FRACTION:
        return f"{fraction:.4f} of the {what} bytes at the reference's scales are the reference's"
    return None


def _kv_cache_failure(cache: Tensor, expected, bound) -> str | None:
    import torch

    reference, written = expected["kv_cache"], expected["kv_written"]
    if not torch.equal(cache[~written], reference[~written]):
        return "a byte outside the rows' records changed"
    records, wanted = cache[written], reference[written]
    if not records.shape[0]:
        return None
    codes_end = KV_LORA_RANK
    scales_end = codes_end + 4 * (KV_LORA_RANK // TILE)
    if not torch.equal(records[:, scales_end:], wanted[:, scales_end:]):
        return "a record's k_pe bytes are not the row's"
    scales = [r[:, codes_end:scales_end].contiguous().view(torch.float32) for r in (records, wanted)]
    if (why := _scale_failure(scales[0], scales[1], "tile")) is not None:
        return why
    codes = [r[:, :codes_end].contiguous() for r in (records, wanted)]
    tiles = [c.unflatten(1, (-1, TILE)) for c in codes]
    if (why := _unequal_failure(tiles[0], tiles[1], scales[0] == scales[1], "code")) is not None:
        return why
    values = [c.view(torch.float8_e4m3fn).float().unflatten(1, (-1, TILE)) for c in codes]
    restated = values[0] * (scales[0] / scales[1])[..., None]
    is_passed, why = bound.compare(restated, values[1])
    return None if is_passed else f"values in the reference's tile scales: {why}"
