# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The right answer of a Kimi-K3 KDA layer's attention on one rank in a target-verify step, from the stream
entering the layer to o_proj's input, and the constants its baseline shares.
"""

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness

EPS = 1e-5  # every RMSNorm's
L2_EPS = 1e-6  # of the l2 norm of a head's q and k
LOWER_BOUND = -5.0  # the forget gate's: the checkpoint's gate_lower_bound
# what a step reads and must not write, each with the integer its entries are compared as: the stream, the
# bank and the committed state
KEPT = {"prefix": torch.int16, "bank": torch.int16, "conv_state": torch.int16, "ssm_state": torch.int32}
# the pools a step writes part of, each with the integer its entries are compared as where it does not write
WRITTEN_POOLS = {
    "conv_window": torch.int16,
    "ring_k": torch.int16,
    "ring_v": torch.int16,
    "ring_g": torch.int32,
    "ring_beta": torch.int32,
}


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(torch.bfloat16).float()


def rstd(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm's factor of each row of x."""
    return (x.square().mean(-1, keepdim=True) + EPS).rsqrt()


def l2_normalized(x: torch.Tensor) -> torch.Tensor:
    return x * (x.square().sum(-1, keepdim=True) + L2_EPS).rsqrt()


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


def projections(
    c: dict[str, Any], x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(mixed [rows, 3 * d_proj], gate [rows, heads, d_head], a [rows, heads, d_head], b [rows, heads]): the
    in-projection's q, k and v, its output gate, the forget gate's up-projection of its f_a, and its b, each
    in bf16. The in-projection's last rows are padding.
    """
    heads, d_head = c["a_log"].shape[2], c["fb_weight"].shape[1]
    d_proj = heads * d_head
    sizes = [3 * d_proj, d_proj, d_head, heads]
    out = bf16(x @ c["in_proj_weight"].float().T)
    mixed, gate, f_a, b = out[:, : sum(sizes)].split(sizes, dim=-1)
    a = bf16(f_a @ c["fb_weight"].float().T)
    return mixed, gate.unflatten(-1, (heads, d_head)), a.unflatten(-1, (heads, d_head)), b


def chain(c: dict[str, Any], mixed: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The delta rule's outputs [rows, heads, d_head] in bf16: each request's tokens in order, from its slot's
    convolution state and memory. Writes the request's line of conv_window and its slot's rows of the rings.
    A negative slot or line, which torch would count from the end, raises.
    """
    heads, d_head = a.shape[1:]
    steps, taps = c["conv_window"].shape[1], c["conv_weight"].shape[1]
    rate = c["a_log"].float().view(heads, 1).exp()
    g = LOWER_BOUND * torch.sigmoid(rate * (a + c["dt_bias"].float().view(heads, d_head)))
    beta = torch.sigmoid(b)
    out = torch.empty_like(a)
    slots, lines = c["cache_indices"].tolist(), c["window_indices"].tolist()
    if min(slots + lines) < 0:
        raise ValueError(
            f"slots {slots}, lines {lines}: the reference computes no request with a negative one"
        )
    for r, (slot, line) in enumerate(zip(slots, lines, strict=True)):
        tokens = slice(r * steps, (r + 1) * steps)
        inputs = torch.cat([c["conv_state"][slot].float(), mixed[tokens]])  # the oldest first
        c["conv_window"][line] = inputs.unfold(0, taps - 1, 1)[1:].transpose(-1, -2)
        convolved = bf16(
            torch.nn.functional.silu((inputs.unfold(0, taps, 1) * c["conv_weight"].float()).sum(-1))
        )
        q, k, v = convolved.view(steps, 3, heads, d_head).unbind(1)
        c["ring_k"][slot, :, :steps] = k.transpose(0, 1)
        c["ring_v"][slot, :, :steps] = v.transpose(0, 1)
        c["ring_g"][slot, :, :steps] = g[tokens].transpose(0, 1)
        c["ring_beta"][slot, :, :steps] = beta[tokens].T
        q, k = l2_normalized(q) * d_head**-0.5, l2_normalized(k)
        memory = c["ssm_state"][slot].float()  # [heads, value, key]
        for t in range(steps):
            at = r * steps + t
            memory = memory * torch.exp(g[at])[:, None, :]
            update = (v[t] - (memory * k[t][:, None, :]).sum(-1)) * beta[at][:, None]
            memory = memory + update[..., None] * k[t][:, None, :]
            out[at] = (memory * q[t][:, None, :]).sum(-1)
    return bf16(out)


def attention(c: dict[str, Any]) -> torch.Tensor:
    """core: the attention's output of this rank's heads, o_proj's input."""
    mixed, gate, a, b = projections(c, read(c))
    out = chain(c, mixed, a, b)
    return (out * rstd(out) * c["o_norm_weight"].float() * torch.sigmoid(gate)).flatten(1).to(torch.bfloat16)


def written(c: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Which entries of each of WRITTEN_POOLS a step writes: each request's line of conv_window, and rows 0
    to steps - 1 of its slot of each ring.
    """
    steps = c["conv_window"].shape[1]
    slots, lines = c["cache_indices"].long(), c["window_indices"].long()
    masks = {}
    for name in WRITTEN_POOLS:
        masks[name] = torch.zeros(c[name].shape, dtype=torch.bool, device=c[name].device)
        if name == "conv_window":
            masks[name][lines] = True
        else:
            masks[name][slots, :, :steps] = True
    return masks


class KimiK3KdaReference(Reference):
    """The attention by its math, each tensor sglang holds in bf16 rounded to bf16, the sums in fp32: the
    attention-residual read; the in-projection; the forget gate's up-projection; the causal convolution over
    each request's tokens; the gated delta rule from the committed memory; the gated output norm.

    A kernel sums in another order, and lands a value next to a rounding midpoint on the other neighbour, so
    core and what a step writes to the pools are held to an SNR, the floor of a bf16 computation. The
    stream, the bank and the committed state are read only: each of KEPT must be as it was, though no
    criterion names an input that is not mutable, and so must every entry of a pool the step does not write
    (check).
    """

    criteria = {
        "core": {torch.bfloat16: BF16_SNR},
        # over the entries the step writes (check)
        "conv_window": {torch.bfloat16: BF16_SNR},
        "ring_k": {torch.bfloat16: BF16_SNR},
        "ring_v": {torch.bfloat16: BF16_SNR},
        "ring_g": {torch.float32: BF16_SNR},
        "ring_beta": {torch.float32: BF16_SNR},
    }

    def run(self, **c: Any) -> torch.Tensor:
        return attention(c)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but each of WRITTEN_POOLS is compared over the entries the step writes
        (written), and fails where any other entry is not, bit for bit, as it was: over a whole pool the
        entries no step writes would hide an error in the few it does. Each of KEPT fails where it is not,
        bit for bit, as it was.
        """
        actual, expected = dict(actual), dict(expected)
        changed: dict[str, str] = {}
        for name, words in KEPT.items():
            got, want = actual[name], expected[name]
            if got.shape != want.shape or got.dtype != want.dtype:
                changed[name] = f"{tuple(got.shape)} of {got.dtype}: another tensor than the one read"
            elif count := int((got.contiguous().view(words) != want.contiguous().view(words)).sum()):
                changed[name] = f"{count} entries of an input the step must not write changed"
        for name, mask in written(expected).items():
            got, want = actual[name], expected[name]
            if not isinstance(got, torch.Tensor) or (got.shape, got.dtype, got.device) != (
                want.shape,
                want.dtype,
                want.device,
            ):
                continue  # told wrong by its shape or dtype
            words = WRITTEN_POOLS[name]
            count = int((got[~mask].view(words) != want[~mask].view(words)).sum())
            if count:
                changed[name] = f"{count} entries the step does not write changed"
            actual[name], expected[name] = got[mask], want[mask]
        found = super().check(actual, expected)
        return Correctness(metrics=found.metrics, failures=found.failures | changed)
