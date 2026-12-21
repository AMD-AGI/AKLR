# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of a Kimi-K3 MLA layer's attention on one rank in a target-verify step, from the stream
entering the layer to o_proj's input, and the constants its baseline and initializer share.
"""

from typing import Any

import torch

from aklr.core.operator import EqualCriterion, Reference, SNRCriterion
from aklr.core.operator.criteria import FP8_E4M3_SNR
from aklr.core.operator.reference import Correctness

EPS = 1e-5  # every RMSNorm's
FP8 = torch.float8_e4m3fn  # what a byte of the KV cache is on gfx950
PADDING_ENTRY = 0  # the KV cache's entry no request holds: sglang's padding rows write it
COMPARED_AT_ONCE = 1 << 20  # entries of the KV cache compared at a time: a whole pool's mask is GBs


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def rstd(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm's factor of each row of x."""
    return (x.square().mean(-1, keepdim=True) + EPS).rsqrt()


def sizes(c: dict[str, Any]) -> dict[str, int]:
    """The sizes the tensors' shapes tell: the heads of this rank and the parts of a query and of an entry."""
    heads, d_nope, kv_rank = c["w_kc"].shape
    return {
        "heads": heads,
        "d_nope": d_nope,
        "kv_rank": kv_rank,
        "q_rank": c["q_a_norm_weight"].shape[0],
        "d_rope": c["kv_cache"].shape[-1] - kv_rank,
        "requests": c["kv_indptr"].shape[0] - 1,
    }


def read(c: dict[str, Any]) -> torch.Tensor:
    """x: the attention-side attention-residual read of the bank's first n_blocks rows and the stream,
    normalized by input_layernorm, in bf16.
    """
    prefix = c["prefix"].float()
    rows = torch.cat([c["bank"][:, : c["n_blocks"]].float(), prefix[:, None]], dim=1)
    score_weight = c["res_proj_weight"].float().view(-1) * c["res_norm_weight"].float()
    scores = (rows @ score_weight) * rstd(rows).squeeze(-1)
    mix = (torch.softmax(scores, dim=-1)[..., None] * rows).sum(dim=1)
    return bf16(mix * rstd(mix) * c["in_norm_weight"].float())


def latents(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(q [rows, heads, kv_rank + d_rope], entries [rows, kv_rank + d_rope]), each in bf16: a token's query
    of each head, its first part absorbed by w_kc, and the entry the token adds to the KV cache, before its
    cast to fp8.
    """
    n = sizes(c)
    q_a, kv_a, k_rope = bf16(x @ c["qkv_a_weight"].float().T).split(
        [n["q_rank"], n["kv_rank"], n["d_rope"]], dim=-1
    )
    q_a = bf16(q_a * rstd(q_a) * c["q_a_norm_weight"].float())
    k_nope = bf16(kv_a * rstd(kv_a) * c["kv_a_norm_weight"].float())
    q = bf16(q_a @ c["q_b_weight"].float().T).unflatten(-1, (n["heads"], n["d_nope"] + n["d_rope"]))
    q_nope, q_rope = q.split([n["d_nope"], n["d_rope"]], dim=-1)
    absorbed = bf16(torch.einsum("rhn,hnk->rhk", q_nope, c["w_kc"].float()))
    return torch.cat([absorbed, q_rope], dim=-1), torch.cat([k_nope, k_rope], dim=-1)


def write(c: dict[str, Any], entries: torch.Tensor) -> None:
    """The tokens' entries, cast to fp8, written to the KV cache at out_cache_loc."""
    stored = entries.to(torch.bfloat16).to(FP8).view(torch.uint8)
    c["kv_cache"][c["out_cache_loc"].long()] = stored[:, None]


def attend(c: dict[str, Any], q: torch.Tensor) -> torch.Tensor:
    """o [rows, heads, kv_rank] in bf16: each token's attention over its request's entries, those of the
    request's tokens up to it included and those of the tokens after it not.
    """
    n = sizes(c)
    steps = q.shape[0] // n["requests"]
    scale = (n["d_nope"] + n["d_rope"]) ** -0.5
    out = []
    for request, its_q in enumerate(q.split(steps)):
        first, last = (int(i) for i in c["kv_indptr"][request : request + 2])
        listed = c["kv_indices"][first:last].long()
        keys = c["kv_cache"][listed, 0].view(FP8).float()
        scores = torch.einsum("rhd,kd->rhk", its_q, keys) * scale
        seen = last - first - steps + 1 + torch.arange(steps, device=q.device)  # entries a token sees
        hidden = torch.arange(last - first, device=q.device) >= seen[:, None]
        scores = scores.masked_fill(hidden[:, None], float("-inf"))
        out.append(torch.softmax(scores, dim=-1) @ keys[:, : n["kv_rank"]])
    return bf16(torch.cat(out))


def gated(c: dict[str, Any], x: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    """core [rows, heads * d_v] in bf16: o absorbed by w_vc, times the sigmoid of the output gate of x."""
    values = bf16(torch.einsum("rhk,hkv->rhv", o, c["w_vc"].float())).flatten(1)
    gate = bf16(torch.sigmoid(bf16(x @ c["g_weight"].float().T)))
    return (values * gate).to(torch.bfloat16)


class KimiK3MlaReference(Reference):
    """The attention of a Kimi-K3 MLA layer on one rank in a target-verify step, by its mathematics: in fp32,
    each tensor sglang holds in bf16 rounded to bf16, the KV cache's entries as the fp8 they are stored in.

    The queries meet the entries as the bf16 they are. sglang's own code on gfx950 casts them to fp8 before
    its launch (AiterAttnBackend._mla_decode_fwd_with_head_pad), and its core is not the same from run to
    run: it is 25.7 to 31 dB from this reference in core and 34 to 38 dB in the entries it writes (measured
    on MI355X on the initializer's inputs, 20 seeds and repeats, requests of 16 to 500 thousand entries).
    The entries a step writes are compared as the values their bytes stand for.
    """

    criteria = {
        "core": {torch.bfloat16: SNRCriterion(min_db=22)},
        # of the entries the step writes, as the values they stand for (check); under uint8 for a kv_cache
        # that is not as defined, which check leaves as it is, to be told wrong by its shape or dtype
        "kv_cache": {torch.float32: FP8_E4M3_SNR, torch.uint8: EqualCriterion()},
    }

    def run(self, **c: Any) -> torch.Tensor:
        x = read(c)
        q, entries = latents(c, x)
        write(c, entries)
        return gated(c, x, attend(c, q))

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but the KV cache is compared over the entries the step writes, as the values
        they stand for, and fails where any other entry is not, byte for byte, as it was: over a whole pool
        the entries no step writes would hide an error in the few it does. The padding entry is not
        compared: it holds anything, and sglang zeroes it before its launch, which reads it at no weight.
        """
        actual, expected = dict(actual), dict(expected)
        changed: dict[str, str] = {}
        got, want = actual["kv_cache"], expected["kv_cache"]
        if isinstance(got, torch.Tensor) and (got.shape, got.dtype, got.device) == (
            want.shape,
            want.dtype,
            want.device,
        ):
            written = expected["out_cache_loc"].long()
            differs = torch.cat(
                [
                    (g != w).flatten(1).any(1)
                    for g, w in zip(got.split(COMPARED_AT_ONCE), want.split(COMPARED_AT_ONCE), strict=True)
                ]
            )
            differs[written] = False
            differs[PADDING_ENTRY] = False
            if count := int(differs.sum()):
                changed["kv_cache"] = f"{count} entries the step does not write changed"
            actual["kv_cache"] = got[written].view(FP8).float()
            expected["kv_cache"] = want[written].view(FP8).float()
        found = super().check(actual, expected)
        return Correctness(metrics=found.metrics, failures=found.failures | changed)
