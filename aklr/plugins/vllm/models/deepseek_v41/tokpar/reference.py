# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contracts say, in torch: deepseek_v41_mono_layer's reference (``mono_layer/reference.py``) on every row,
each rank's outputs then compared on its own rows alone, the rest of them left as the reference has them; the row
gather's rows each from its owner's call."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import (
    HC,
    HIDDEN,
    Q_RANK,
    MonoLayerReference,
    _attention,
    _bf,
    _front,
    _key_table,
    _moe,
    _pool_failure,
    _seam,
    _wq_b,
)

__all__ = [
    "HC",
    "HIDDEN",
    "MAX_ROWS",
    "MIN_ROWS",
    "Q_RANK",
    "SLABS",
    "RowGatherReference",
    "TokparBackReference",
    "TokparFrontReference",
    "TokparLayerReference",
    "own_rows",
]

MIN_ROWS = 12  # the kernels' token-parallel launch: three rows a rank at least
MAX_ROWS = 48  # vLLM's mono decode's widest step
SLABS = 4  # the row gather's tensors: the step's hidden state and the DSpark draft's three captures
_OWN = "own_rows"  # an expected entry: (first, end) of the rank's rows


def own_rows(n_tokens: int, tp_size: int, rank: int) -> slice:
    """Rank ``rank``'s rows of a token-parallel call of ``n_tokens`` rows: a quarter at TP4, in rank order."""
    span = n_tokens // tp_size
    return slice(rank * span, (rank + 1) * span)


def _owned(outputs, expected, names):
    """``outputs`` with each of ``names`` the expected tensor but on the rank's rows (``expected[_OWN]``)."""
    lo, hi = expected[_OWN].tolist()
    merged = dict(outputs)
    for name in names:
        tensor = expected[name].clone()
        tensor[lo:hi] = outputs[name][lo:hi]
        merged[name] = tensor
    return merged


def _span(calls, rank):
    rows = own_rows(calls[rank]["positions"].shape[0], len(calls), rank)
    return torch.tensor([rows.start, rows.stop])


_LAYER_OUTS = ("out", "residual_out", "post_out", "comb_out", "pre_out")


class TokparLayerReference(MonoLayerReference):
    """deepseek_v41_mono_layer's reference, wqkv_a's input the MXFP8 of the normed input (vLLM's K1 past one token
    tile); a rank's outputs (and its capture) checked on its own rows."""

    normed_x8 = True

    def reference(self, calls, rank):
        return {**super().reference(calls, rank), _OWN: _span(calls, rank)}

    def check(self, outputs, expected, schema):
        names = _LAYER_OUTS + (("aux",) if "aux" in outputs else ())
        return super().check(_owned(outputs, expected, names), expected, schema)


class TokparFrontReference(DistOpReference):
    """deepseek_v41_mono_layer's attention seam and front up to q_norm (its reference's ``_front``, wqkv_a's input the
    MXFP8 of the normed input) on every row: the SWA records, normed and qr every row's, the seam's streams and mixes
    checked on the rank's rows."""

    def reference(self, calls, rank):
        (streams, post, comb, pre, normed, _), _, cache, qr = _front(calls, rank, normed_x8=True)
        return {
            "residual_mid": streams.bfloat16(),
            "post_mid": post,
            "comb_mid": comb,
            "pre_mid": pre,
            "normed": normed.bfloat16(),
            "qr": qr.bfloat16(),
            "swa_cache": cache,
            "written_slots": calls[rank]["slots"],
            _OWN: _span(calls, rank),
        }

    def check(self, outputs, expected, schema):
        merged = _owned(outputs, expected, ("residual_mid", "post_mid", "comb_mid", "pre_mid"))
        failures = super().check({**merged, "swa_cache": expected["swa_cache"]}, expected, schema)
        pool = _pool_failure(outputs["swa_cache"], expected["swa_cache"], expected["written_slots"])
        if pool is not None:
            failures["swa_cache"] = pool
        return failures


class TokparBackReference(DistOpReference):
    """deepseek_v41_mono_layer's wq_b, attention, its sum, FFN seam and MoE on the front's hand-offs: every rank's
    heads on its q (its wq_b on qr) over the keys of its call's top-k and window, summed in rank order; the FFN seam
    folds the sum into the hand-off streams by their post and comb; the MoE's outputs summed in rank order. Checked on
    the rank's rows, a row of a near-tie route as deepseek_v41_mono_layer's check takes it."""

    def reference(self, calls, rank):
        call = calls[rank]
        device = call["residual_mid"].device
        attention = _bf(
            sum(
                _attention(c, _wq_b(c, c["qr"].float()), c["swa_cache"], _key_table(c)).to(device)
                for c in calls
            )
        )
        parts = [(call["residual_mid"], call["post_mid"], call["comb_mid"], call["pre_mid"], slice(None))]
        streams, post, comb, pre, normed, _ = _seam(call, "ffn_", parts, attention, True)
        moes = [_moe(c, normed) for c in calls]
        return {
            "out": _bf(sum(o.to(device) for o, _ in moes)).bfloat16(),
            "residual_out": streams.bfloat16(),
            "post_out": post.unsqueeze(-1),
            "comb_out": comb,
            "pre_out": pre,
            "unsure_rows": torch.stack([u.to(device) for _, u in moes]).any(0),
            _OWN: _span(calls, rank),
        }

    def check(self, outputs, expected, schema):
        unsure = expected["unsure_rows"]
        merged = _owned(outputs, expected, _LAYER_OUTS)
        if not torch.isfinite(merged["out"][unsure].float()).all():
            return {"out": "a row of a near-tie route is not finite"}
        merged["out"] = torch.where(unsure[:, None], expected["out"], merged["out"])
        return super().check(merged, expected, schema)


class RowGatherReference(DistOpReference):
    """Each row of each tensor from the call of the rank that owns it."""

    def reference(self, calls, rank):
        device = calls[rank]["hidden"].device
        n_tokens, tp = calls[rank]["hidden"].shape[0], len(calls)
        rows = torch.empty(SLABS, n_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
        for owner, call in enumerate(calls):
            span = own_rows(n_tokens, tp, owner)
            for slab, name in enumerate(("hidden", "aux_0", "aux_1", "aux_2")):
                rows[slab, span] = call[name][span].to(device)
        return {"rows": rows}
