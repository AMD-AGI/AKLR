# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import SNRCriterion

TILE = 16  # the rows and columns of a tile of aiter's shuffle_weight
FP8_DTYPE = torch.float8_e4m3fn
NORM_EPS = 1e-6  # added to a query's or key's sum of squares
BF16 = torch.bfloat16

# A projection is an fp32 sum rounded to bf16, and the sum's order turns one in some thousand values to the
# next bf16 one: about 80 dB in the tensors written straight from it.
PROJECTED = SNRCriterion(min_db=60)
# One a on the next bf16 value moves a g by up to 2 percent, which counts where that g is the largest:
# sglang's is 57 dB from this at the least of 300 draws.
DECAY = SNRCriterion(min_db=45)
# Of a d or k in two bf16 parts, their sum (check): sglang's is 60 dB from this at the least of 14000 draws,
# and one without its low part 56 at the most.
IN_TWO_PARTS = SNRCriterion(min_db=58)


class Qwen38GdnVerifyReference(Reference):
    """The layer in torch, in fp64 but where sglang rounds, a token of every request at a time. sglang's
    convolution rounds each tap's product to bf16, so this does: a record's low parts hang on it.
    """

    criteria = {
        "output": {BF16: SNRCriterion(min_db=30)},
        "conv_state": {BF16: PROJECTED},
        "conv_window": {BF16: PROJECTED},
        "ring_d": {BF16: SNRCriterion(min_db=50)},
        "ring_k": {BF16: SNRCriterion(min_db=50)},
        "ring_g": {torch.float32: DECAY},
        "ring_d_low": {torch.float32: IN_TWO_PARTS},
        "ring_k_low": {torch.float32: IN_TWO_PARTS},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        qkvz_weight: torch.Tensor,
        qkvz_scale: torch.Tensor,
        ba_weight: torch.Tensor,
        ba_scale: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        out_scale: torch.Tensor,
        conv_state: torch.Tensor,
        delta_state: torch.Tensor,
        conv_window: torch.Tensor,
        ring_d: torch.Tensor,
        ring_d_low: torch.Tensor,
        ring_k: torch.Tensor,
        ring_k_low: torch.Tensor,
        ring_g: torch.Tensor,
        write_pos: torch.Tensor,
        cache_base: torch.Tensor,
        cache_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        window_indices: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        channels, history = conv_state.shape[1:]
        v_heads, value_dim, key_dim = delta_state.shape[1:]
        k_heads, ring_len = ring_k.shape[1:3]
        steps = hidden_states.shape[0] // cache_indices.shape[0]
        qkvz = _fp8_linear(hidden_states, _unshuffled(qkvz_weight), qkvz_scale)
        ba = _fp8_linear(hidden_states, ba_weight, ba_scale)
        core = torch.zeros(*cache_indices.shape, steps, v_heads, value_dim, dtype=BF16)

        live = (cache_indices >= 0).nonzero().flatten()
        slots, rows = cache_indices[live].long(), replay_indices[live].long()
        projected = qkvz[:, :channels].unflatten(0, (-1, steps))[live].transpose(1, 2)
        tokens = torch.cat((conv_state[slots], projected), dim=2)  # [requests, channels, history + steps]
        conv_state[slots] = tokens[..., -history:]
        conv_window[window_indices[live].long()] = tokens[..., 1:]
        products = (tokens.unfold(2, history + 1, 1).float() * conv_weight[:, None].float()).to(BF16)
        convolved = torch.nn.functional.silu(products.double().sum(-1)).to(BF16).double()
        q, k, v = _heads(convolved.transpose(1, 2), k_heads, v_heads, key_dim, value_dim)
        q, k = _normalized(q), _normalized(k)
        b, a = ba.unflatten(0, (-1, steps))[live].double().chunk(2, dim=-1)
        g, beta = _log_decay(a, a_log, dt_bias), b.sigmoid()

        state = delta_state[slots].double()
        first, count = cache_base[rows].long(), write_pos[rows].long()
        for record in range(int(count.max()) if len(live) else 0):
            held = (record < count)[:, None]
            at = (first + record) % ring_len
            d = ring_d[rows, :, at].double() + ring_d_low[rows, :, at].double()
            key = ring_k[rows, :, at].double() + ring_k_low[rows, :, at].double()
            decay = torch.where(held, ring_g[rows, :, at].double(), 0.0)
            state = _advanced(state, decay, torch.where(held[..., None], d, 0.0), key)
        for step in range(steps):
            decayed = state * torch.exp(g[:, step])[..., None, None]
            d = beta[:, step, :, None] * (v[:, step] - _through(decayed, k[:, step]))
            state = _advanced(state, g[:, step], d, k[:, step])
            core[live, step] = (_through(state, q[:, step]) * key_dim**-0.5).to(BF16)
            stored = count + step < ring_len
            at_rings = (rows[stored], slice(None), (first + count + step)[stored] % ring_len)
            for high, low, value in ((ring_d, ring_d_low, d), (ring_k, ring_k_low, k[:, step])):
                value = value[stored].float()
                high[at_rings] = value.to(BF16)
                low[at_rings] = (value - value.to(BF16).float()).to(BF16)
            ring_g[at_rings] = g[stored, step].float()
        return _projected_out(core.flatten(0, 1), qkvz[:, channels:], norm_weight, eps, out_weight, out_scale)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but a low part is compared added to its high part, the number a later step
        reads, in the records this step writes. On its own it is a rounding error: another one where the
        number differs in its last bits.
        """
        ring_len = expected["ring_g"].shape[2]
        steps = expected["output"].shape[0] // expected["cache_indices"].shape[0]
        rows = expected["replay_indices"][expected["cache_indices"] >= 0].long()
        records = expected["write_pos"][rows, None] + torch.arange(steps, device=rows.device)
        at = (expected["cache_base"][rows, None] + records) % ring_len
        stored = records < ring_len
        written = (rows[:, None].expand_as(at)[stored], slice(None), at[stored])

        def whole(values: dict[str, Any]) -> dict[str, Any]:
            sums = {
                f"{name}_low": values[name][written].float() + values[f"{name}_low"][written].float()
                for name in ("ring_d", "ring_k")
            }
            return values | sums

        return super().check(whole(actual), whole(expected))


class Qwen38GdnPrefillReference(Reference):
    """The layer in torch, in fp64 but where sglang rounds, a token of every sequence at a time."""

    criteria = {
        "output": {BF16: SNRCriterion(min_db=30)},
        "conv_state": {BF16: PROJECTED},
        "delta_state": {BF16: SNRCriterion(min_db=40)},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        qkvz_weight: torch.Tensor,
        qkvz_scale: torch.Tensor,
        ba_weight: torch.Tensor,
        ba_scale: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        out_scale: torch.Tensor,
        conv_state: torch.Tensor,
        delta_state: torch.Tensor,
        cache_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        has_prefix: torch.Tensor,
        eps: float,
        snapshot_slots: torch.Tensor | None = None,
        snapshot_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        channels, history = conv_state.shape[1:]
        v_heads, value_dim, key_dim = delta_state.shape[1:]
        k_heads = (channels - v_heads * value_dim) // (2 * key_dim)
        qkvz = _fp8_linear(hidden_states, _unshuffled(qkvz_weight), qkvz_scale)
        b, a = _fp8_linear(hidden_states, ba_weight, ba_scale).double().chunk(2, dim=-1)
        g, beta = _log_decay(a, a_log, dt_bias), b.sigmoid().to(BF16).double()
        core = torch.empty(hidden_states.shape[0], v_heads, value_dim, dtype=BF16)

        slots, starts = cache_indices.long(), cu_seqlens[:-1].long()
        lengths = cu_seqlens.diff().tolist()
        prefix = has_prefix.nonzero().flatten()
        before = torch.zeros(len(lengths), channels, history, dtype=BF16)
        before[prefix] = conv_state[slots[prefix]]
        state = torch.zeros(len(lengths), v_heads, value_dim, key_dim, dtype=torch.float64)
        state[prefix] = delta_state[slots[prefix]].double()
        # what is stored: a sequence's states, after so many of its tokens, in a slot
        stores = list(zip(range(len(lengths)), lengths, slots.tolist(), strict=True))
        if snapshot_slots is not None and snapshot_tokens is not None:
            taken = zip(range(len(lengths)), snapshot_tokens.tolist(), snapshot_slots.tolist(), strict=True)
            stores += [store for store in taken if store[1] >= 0]

        convolved = torch.empty(hidden_states.shape[0], channels, dtype=torch.float64)
        for index, length in enumerate(lengths):
            begin = int(starts[index])
            tokens = torch.cat((before[index], qkvz[begin : begin + length, :channels].T), dim=1)
            summed = torch.einsum("cti,ci->tc", tokens.unfold(1, history + 1, 1).float(), conv_weight.float())
            convolved[begin : begin + length] = torch.nn.functional.silu(summed).to(BF16).double()
            for of, after, slot in stores:
                if of == index:
                    conv_state[slot] = tokens[:, after : after + history]
        q, k, v = _heads(convolved, k_heads, v_heads, key_dim, value_dim)
        q, k = _normalized(q).to(BF16).double(), _normalized(k).to(BF16).double()

        order = torch.tensor(sorted(range(len(lengths)), key=lambda index: -lengths[index]))
        for token in range(max(lengths)):
            going = order[: sum(length > token for length in lengths)]
            at = starts[going] + token
            decayed = state[going] * torch.exp(g[at])[..., None, None]
            d = beta[at][..., None] * (v[at] - _through(decayed, k[at]))
            state[going] = decayed + d[..., None] * _of_value_heads(k[at], v_heads)[..., None, :]
            core[at] = (_through(state[going], q[at]) * key_dim**-0.5).to(BF16)
            for index, after, slot in stores:
                if after == token + 1:
                    delta_state[slot] = state[index].to(BF16)
        return _projected_out(core, qkvz[:, channels:], norm_weight, eps, out_weight, out_scale)


def _unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [n, k] row by row, of one held as aiter's shuffle_weight leaves it: in tiles of 16 x 16, a
    row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    return weight.reshape(n // TILE, k // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(n, k)


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in bf16, of a bf16 x [m, k] taken in fp8 at a scale a row and an fp8 weight [n, k] at a
    scale a row [n, 1].
    """
    x = x.float()
    # In fp64 first: torch divides an fp32 tensor by a number as a product with its inverse, a bit off
    # triton's quotient, and a code half way between two then falls on the other side.
    largest = x.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    scale = (largest.double() / torch.finfo(FP8_DTYPE).max).float()
    codes = (x * scale.reciprocal()).to(FP8_DTYPE)
    return (codes.double() @ weight.double().T * scale.double() * weight_scale.double().T).to(BF16)


def _heads(
    convolved: torch.Tensor, k_heads: int, v_heads: int, key_dim: int, value_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The queries, keys [..., k_heads, key_dim] and values [..., v_heads, value_dim] of the channels."""
    q, k, v = convolved.split([k_heads * key_dim, k_heads * key_dim, v_heads * value_dim], dim=-1)
    return (
        q.unflatten(-1, (k_heads, key_dim)),
        k.unflatten(-1, (k_heads, key_dim)),
        v.unflatten(-1, (v_heads, value_dim)),
    )


def _normalized(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + NORM_EPS)


def _log_decay(a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    return -torch.exp(a_log.double()) * torch.nn.functional.softplus(a + dt_bias.double())


def _of_value_heads(x: torch.Tensor, v_heads: int) -> torch.Tensor:
    """Each value head's own of the queries or keys [..., k_heads, key_dim]."""
    return x.repeat_interleave(v_heads // x.shape[-2], dim=-2)


def _through(state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """state @ x of each value head: [..., v_heads, value_dim]."""
    return (state @ _of_value_heads(x, state.shape[-3])[..., None]).squeeze(-1)


def _advanced(state: torch.Tensor, g: torch.Tensor, d: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """The states after a token: exp(g) state + d k^T."""
    key = _of_value_heads(k, state.shape[-3])
    return state * torch.exp(g)[..., None, None] + d[..., None] * key[..., None, :]


def _projected_out(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_weight: torch.Tensor,
    out_scale: torch.Tensor,
) -> torch.Tensor:
    """The output of the heads' outputs [m, v_heads, value_dim] and the gate's rows."""
    core = core.double()
    normed = core / torch.sqrt(core.square().mean(-1, keepdim=True) + eps) * norm_weight.double()
    gated = (normed * z.double().sigmoid().view_as(core)).to(BF16)
    return _fp8_linear(gated.flatten(1), _unshuffled(out_weight), out_scale)
