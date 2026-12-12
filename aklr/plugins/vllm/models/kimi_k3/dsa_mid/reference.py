# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The middle of a DSA layer's attention under DCP from the math.

The query: each rank's q = bf16(q_c @ q_b_weight^T), its 12 heads of 128 q_nope and 64 q_pe columns; head h of the
group is rank h // 12's head h % 12, and its latent query on every rank is [bf16(q_nope @ W_UK[h]) | q_pe], with
the calling rank's W_UK. The index: the calling rank's index query bf16(q_c @ wq_weight^T), 32 heads of 128 values,
quantized to MXFP4 as vLLM's ``_quantize`` does, and its scores and top-k keys, ``kimi_k3_fp4_indexer_decode``'s
reference on that query. Both projections are summed in float64 and rounded once.

A kernel sums a projection's 1536 products in float32, in an order of its own (an MFMA's 32 products a step, the
steps in some grouping: no product more than 128 additions deep), so its sum lies within ``PROJECTION_TOLERANCE``
times the sum of the products' magnitudes of the exact one, and can round to another bf16 value than the exact sum
does: the next one for a value of ordinary size, a few steps away for a value near zero. That value can take
another E2M1 code, or another scale for its whole group of 32, and the scores of every key of the row then move by
far more than a float32 sum's rounding: no bound on the scores against the reference's scores holds every such row
and still tells a wrong kernel. So the op returns the
MXFP4 query it scored, and ``check`` holds the outputs in two steps: the returned query is one that a projection
within the tolerance quantizes to (each group's scale within those of the magnitudes the group can have, each
value's code within those of the values it can have at that scale), and the scores and the top-k are
``kimi_k3_fp4_indexer_decode``'s of the returned query, under that op's own check. The latent query is held
element by element the same way: within what a q within the tolerance and a second sum of 128 products can round
to."""

from __future__ import annotations

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import KIMI_K3_FP4_INDEXER_DECODE
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import (
    HEAD_DIM,
    MXFP4_GROUP,
    SCALE_FLOOR,
    mxfp4_quantized,
)

__all__ = [
    "INDEX_HEADS",
    "KV_LORA_RANK",
    "LOCAL_HEADS",
    "NOPE_DIM",
    "PROJECTION_TOLERANCE",
    "Q_LORA_RANK",
    "ROPE_DIM",
    "W_UK_TILES",
    "KimiK3DsaMidReference",
    "pack_w_uk",
    "unpack_w_uk",
]

LOCAL_HEADS = 12  # a rank's heads of the DCP group's
Q_LORA_RANK = 1536
NOPE_DIM = 128
ROPE_DIM = 64
KV_LORA_RANK = 512
INDEX_HEADS = 32
# amd_kernels' packed W_UK of a head: [64 latent columns, tile of 16 of them, K step of 32, 8 of the step's K, row
# of the tile, the 8 K]
W_UK_TILES = (KV_LORA_RANK // 64, 4, NOPE_DIM // 32, 4, 16, 8)
# a float32 sum of a projection's products against their exact sum: within this of the sum of their magnitudes
# where no product is more than 128 additions deep (2^-24 of it an addition), as in any sum of MFMA steps of 32
# products over the K's 48: a step's 31, the steps' 47 in one chain at most
PROJECTION_TOLERANCE = 2.0**-17
# the W_UK product's 128 products, the same
_ABSORB_TOLERANCE = 2.0**-17
_GROUPS = HEAD_DIM // MXFP4_GROUP
# E2M1's magnitudes by code, and where codes 1..7 begin: the midpoints, a tie to the even code
_CODE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_CODE_STEPS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)


def pack_w_uk(w_uk_t: torch.Tensor) -> torch.Tensor:
    """W_UK transposed, [heads, 128, 512], as amd_kernels packs it for its query gather (``pack_w_uk``):
    [heads, *W_UK_TILES], element [h, c, t, s, k, r, e] the weight of q_nope column 32 s + 8 k + e and latent column
    64 c + 32 (t // 2) + 8 (r // 4) + 4 (t % 2) + r % 4."""
    heads = w_uk_t.shape[0]
    w = w_uk_t.transpose(1, 2).reshape(heads, KV_LORA_RANK // 64, 2, 4, 2, 4, NOPE_DIM)
    w = w.permute(0, 1, 2, 4, 3, 5, 6).reshape(heads, KV_LORA_RANK // 64, 4, 16, NOPE_DIM // 32, 4, 8)
    return w.permute(0, 1, 2, 4, 5, 3, 6).contiguous()


def unpack_w_uk(packed: torch.Tensor) -> torch.Tensor:
    """``pack_w_uk`` undone: [heads, 128, 512]."""
    heads = packed.shape[0]
    w = packed.reshape(heads, KV_LORA_RANK // 64, 2, 2, NOPE_DIM // 32, 4, 4, 4, 8)
    return w.permute(0, 4, 5, 8, 1, 2, 6, 3, 7).reshape(heads, NOPE_DIM, KV_LORA_RANK)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded to bf16, in float64."""
    return x.float().to(torch.bfloat16).double()


def _projected(x: torch.Tensor, weight: torch.Tensor, tolerance: float):
    """(bf16(x @ weight^T), the least and the largest bf16 a float32 sum within ``tolerance`` rounds to), each in
    float64."""
    x, weight = x.double(), weight.double()
    exact = x @ weight.T
    slack = tolerance * (x.abs() @ weight.abs().T)
    return _bf16(exact), _bf16(exact - slack), _bf16(exact + slack)


def _exponent(amax: torch.Tensor) -> torch.Tensor:
    """The E8M0 byte of a group whose largest magnitude is ``amax`` (vLLM's ``_quantize``)."""
    scale = torch.clamp(amax.float() / 6.0, min=SCALE_FLOOR)
    bits = scale.view(torch.int32)
    return (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(max=254)


def _coded(x: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """The E2M1 values (signed, in units of the scale) ``x`` takes at the scale byte ``exponent``."""
    scaled = x.float() / (exponent << 23).view(torch.float32)
    magnitude = scaled.abs()
    code = torch.zeros_like(magnitude, dtype=torch.long)
    for step, inclusive in _CODE_STEPS:
        code += (magnitude >= step) if inclusive else (magnitude > step)
    values = torch.tensor(_CODE_VALUES, dtype=torch.float32, device=x.device)[code]
    return torch.where(scaled < 0, -values, values)


def _decoded(payload: torch.Tensor):
    """(the E2M1 values of ``payload`` [..., n / 2] bytes, signed, in units of their scale, [..., n]; whether a
    nibble is the code 8, a negative zero no quantization writes)."""
    nibbles = torch.stack([payload & 15, payload >> 4], dim=-1).flatten(-2).long()
    values = torch.tensor(_CODE_VALUES, dtype=torch.float32, device=payload.device)[nibbles & 7]
    return torch.where(nibbles >= 8, -values, values), nibbles == 8


class KimiK3DsaMidReference(DistOpReference):
    def reference(self, calls, rank):
        """q_lat, q_payload, q_scales, indices and scores of ``rank``'s call, and cache as it leaves it. For
        ``check``: q_lat_lo and q_lat_hi, the least and the largest value of each element of q_lat; index_lo and
        index_hi, the same of the index query before its quantization; and the index's operands (``index_*``)."""
        call = calls[rank]
        rows = call["q_c"].shape[0]
        w_uk_t = unpack_w_uk(call["w_uk"]).double()
        heads = w_uk_t.shape[0]
        q_lat, q_lat_lo, q_lat_hi = (
            torch.empty(rows, heads, KV_LORA_RANK + ROPE_DIM, dtype=torch.float64, device=w_uk_t.device)
            for _ in range(3)
        )
        for source, peer in enumerate(calls):
            own = slice(source * LOCAL_HEADS, (source + 1) * LOCAL_HEADS)
            q, lo, hi = (
                t.view(rows, LOCAL_HEADS, NOPE_DIM + ROPE_DIM)
                for t in _projected(peer["q_c"], peer["q_b_weight"], PROJECTION_TOLERANCE)
            )
            weight = w_uk_t[own]
            latent = torch.einsum("thp,hpl->thl", q[..., :NOPE_DIM], weight)
            # what the kernel's q_nope can be off by, through W_UK, and its own sum's rounding
            off = torch.maximum(hi - q, q - lo)[..., :NOPE_DIM]
            largest = torch.maximum(hi.abs(), lo.abs())[..., :NOPE_DIM]
            slack = torch.einsum("thp,hpl->thl", off + _ABSORB_TOLERANCE * largest, weight.abs())
            for out, nope, pe in (
                (q_lat, latent, q),
                (q_lat_lo, latent - slack, lo),
                (q_lat_hi, latent + slack, hi),
            ):
                out[:, own, :KV_LORA_RANK] = _bf16(nope)
                out[:, own, KV_LORA_RANK:] = pe[..., NOPE_DIM:]
        index_q, index_lo, index_hi = (
            t.view(rows, INDEX_HEADS, HEAD_DIM).float()
            for t in _projected(call["q_c"], call["wq_weight"], PROJECTION_TOLERANCE)
        )
        operands = {
            name: call[name] for name in ("keys", "slots", "weights", "cache", "block_table", "row_ends")
        }
        operands |= {"indices": call["indices"], "weight_scale": call["weight_scale"]}
        index = KIMI_K3_FP4_INDEXER_DECODE.reference.reference(q=index_q.to(torch.bfloat16), **operands)
        payload, scales = mxfp4_quantized(index_q)  # [rows, heads, 64], [rows, heads, 4]
        return {
            "q_lat": q_lat.float().to(torch.bfloat16),
            "q_payload": payload,
            "q_scales": scales.transpose(1, 2).to(torch.int32),
            "indices": index["indices"],
            "scores": index["scores"],
            "cache": index["cache"],
            "q_lat_lo": q_lat_lo.float(),
            "q_lat_hi": q_lat_hi.float(),
            "index_lo": index_lo,
            "index_hi": index_hi,
            **{f"index_{name}": value for name, value in operands.items()},
        }

    def check(self, outputs, expected, schema):
        """The contract's bound on q_lat, and each of its elements within the values it can round to; q_payload
        and q_scales a quantization of an index query within the projection's tolerance of the reference's (a
        scale byte among those of the magnitudes its group can have, a value's code among those of the values it
        can have at that scale, no negative zero); indices, scores and cache ``kimi_k3_fp4_indexer_decode``'s of
        the returned query, under that op's check."""
        failures = {}
        bound = schema.tensors()["q_lat"].error_bounds[0][1]
        is_within, detail = bound.compare(outputs["q_lat"], expected["q_lat"])
        got = outputs["q_lat"].float()
        outside = (got < expected["q_lat_lo"]) | (got > expected["q_lat_hi"]) | ~got.isfinite()
        if not is_within:
            failures["q_lat"] = detail
        elif bool(outside.any()):
            row, head, column = (int(i) for i in outside.nonzero()[0])
            failures["q_lat"] = (
                f"{int(outside.sum())} elements outside what the projections can round to, the first [{row}, "
                f"{head}, {column}]: {float(got[row, head, column]):.6g}, not within "
                f"{float(expected['q_lat_lo'][row, head, column]):.6g} .. "
                f"{float(expected['q_lat_hi'][row, head, column]):.6g}"
            )
        query = self._returned_query(outputs, expected, failures)
        if query is None:
            return failures
        operands = {
            name.removeprefix("index_"): expected[name] for name in expected if name.startswith("index_")
        }
        operands = {name: value for name, value in operands.items() if name not in ("lo", "hi")}
        index = KIMI_K3_FP4_INDEXER_DECODE.reference
        produced = {name: outputs[name] for name in ("indices", "scores", "cache")}
        return failures | index.check(
            produced, index.reference(q=query, **operands), KIMI_K3_FP4_INDEXER_DECODE
        )

    @staticmethod
    def _returned_query(outputs, expected, failures):
        """A bf16 index query that quantizes to the returned q_payload and q_scales, [rows, heads, 128]; None,
        with why in ``failures``, where they are no quantization of a query within the projection's tolerance."""
        payload, scales = outputs["q_payload"], outputs["q_scales"]
        rows, heads = payload.shape[:2]
        lo = expected["index_lo"].unflatten(-1, (_GROUPS, MXFP4_GROUP))  # [rows, heads, groups, 32]
        hi = expected["index_hi"].unflatten(-1, (_GROUPS, MXFP4_GROUP))
        exponent = scales.transpose(1, 2).long()  # [rows, heads, groups]
        # the largest magnitude a group can have: at least the largest of its values' least magnitudes
        least = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
        largest = torch.maximum(lo.abs(), hi.abs())
        wrong = (exponent < _exponent(least.amax(-1))) | (exponent > _exponent(largest.amax(-1)))
        if bool(wrong.any()):
            row, head, group = (int(i) for i in wrong.nonzero()[0])
            failures["q_scales"] = (
                f"{int(wrong.sum())} scales no magnitude of their group has, the first [{row}, {group}, {head}]: "
                f"{int(exponent[row, head, group])}"
            )
            return None
        values, negative_zero = _decoded(payload)
        values = values.unflatten(-1, (_GROUPS, MXFP4_GROUP))
        byte = exponent.to(torch.int32)[..., None]
        wrong = (values < _coded(lo, byte)) | (values > _coded(hi, byte))
        wrong |= negative_zero.unflatten(-1, (_GROUPS, MXFP4_GROUP))
        if bool(wrong.any()):
            row, head, group, value = (int(i) for i in wrong.nonzero()[0])
            failures["q_payload"] = (
                f"{int(wrong.sum())} codes no value of their place has at the group's scale, the first row {row}, "
                f"head {head}, value {group * MXFP4_GROUP + value}: {float(values[row, head, group, value]):g} "
                f"scales, the reference's value within {float(lo[row, head, group, value]):.6g} .. "
                f"{float(hi[row, head, group, value]):.6g}"
            )
            return None
        # the codes' values at their scales; a group whose largest code is 3 scales would take the scale below:
        # its first such value a bf16 unit up (still code 3)
        scale = (byte << 23).view(torch.float32)
        query = values * scale
        top = values.abs().amax(-1, keepdim=True)
        first = (values.abs() == top).long().argmax(-1, keepdim=True)
        nudged = query.gather(-1, first) * (1 + 2.0**-7)
        query = query.scatter(-1, first, torch.where(top == 3, nudged, query.gather(-1, first)))
        query = query.flatten(-2).to(torch.bfloat16)
        again, scales_again = mxfp4_quantized(query.float())
        if not (
            torch.equal(again, payload) and torch.equal(scales_again.transpose(1, 2).long(), scales.long())
        ):
            failures["q_payload"] = "the returned values and scales are no query's quantization"
            return None
        return query
