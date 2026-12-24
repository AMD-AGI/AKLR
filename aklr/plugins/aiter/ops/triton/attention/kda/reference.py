# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from itertools import pairwise
from typing import Any

import torch

from aklr.core.operator import Correctness, Reference, SNRCriterion
from aklr.core.operator.criteria import Criterion, EqualCriterion

# of every tensor but the states: a value is read as fp32, an index as int32, whatever it is kept in
REAL = (
    *(torch.bfloat16, torch.float16, torch.float32, torch.float64),
    *(torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2, torch.float8_e5m2fnuz),
    *(torch.int8, torch.int16, torch.int32, torch.int64),
    *(torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.bool),
)
# aiter's own tests take an error of 0.5% of the reference's root mean square: 46 dB
KDA_SNR = SNRCriterion(min_db=46)
OUTPUT: dict[torch.dtype, Criterion] = dict.fromkeys(REAL, KDA_SNR)
COPIED: dict[torch.dtype, Criterion] = dict.fromkeys(REAL, EqualCriterion())
COPIED[torch.float64] = SNRCriterion(min_db=120)  # an input may go through fp32 on its way: 1e-7 of it
STATE: dict[torch.dtype, Criterion] = dict.fromkeys((torch.float32, torch.bfloat16), KDA_SNR)
NORM_EPS = 1e-6  # of q's and k's norms


def _refuse_records(cache_state_updates: bool) -> None:
    if cache_state_updates:
        raise NotImplementedError(
            "fused_recurrent_kda has no reference with cache_state_updates: a workload writes false for it"
        )


def _decays(
    gates: torch.Tensor, slope: torch.Tensor | None, bias: torch.Tensor | None, lower_bound: float | None
) -> torch.Tensor:
    """What a state is times before each token, [tokens, heads, k_dim]."""
    if slope is None:
        raise ValueError("the gate needs A_log")
    steepness = slope.float().exp().view(-1, 1)
    if bias is not None:
        gates = gates + bias.float().view(gates.shape[1:])
    if lower_bound is None:
        return (-steepness * torch.nn.functional.softplus(gates)).exp()
    return (lower_bound * (steepness * gates).sigmoid()).exp()


def _normalized(rows: torch.Tensor) -> torch.Tensor:
    return rows * (rows.square().sum(-1, keepdim=True) + NORM_EPS).rsqrt()


def _read_places(slots: list[int], slot: int, guarded: bool, speculative: bool) -> list[int | None]:
    """The slot each token's state goes to. That of a padded token goes where the last one's went, or with
    speculative decoding nowhere.
    """
    places: list[int | None] = []
    for own in slots:
        if own > 0 or not guarded:
            slot = own
            places.append(own)
        else:
            places.append(None if speculative else slot)
    return places


def _norm_factors(out_gate: torch.Tensor | None, norm_weight: torch.Tensor | None) -> torch.Tensor | None:
    """What each token's output is times past its norm, [tokens, heads of v, v_dim]; None without a norm."""
    if out_gate is None or norm_weight is None:
        return None
    return norm_weight.reshape(-1).float() * out_gate.flatten(0, 1).float().sigmoid()


def _convolve(
    line: torch.Tensor,
    weight: torch.Tensor,
    parts: tuple[torch.Tensor, ...],
    kept: int,
    speculative: bool,
) -> tuple[torch.Tensor, ...]:
    """A sequence's q, k and v through the convolution and silu, its line of the state left with the last
    inputs, or with speculative decoding with all of them after what a window from the first looks back on.
    The first token's window starts at column kept.
    """
    if weight.dim() == 3:
        weight = weight.transpose(1, 2).flatten(0, 1)
    weight = weight.float()  # [channels, taps]
    past = weight.shape[1] - 1
    inputs = torch.cat([part.flatten(1) for part in parts], dim=1).T
    window = torch.cat((line[:, kept : kept + past], inputs.to(line.dtype)), dim=1)
    before = window.float().unfold(1, past + 1, 1)[..., :past]  # [channels, tokens, inputs before each]
    rows = torch.nn.functional.silu((before * weight[:, None, :past]).sum(-1) + inputs * weight[:, past:]).T
    left = window[:, 1 if speculative else window.shape[1] - past :]
    line[:, : left.shape[1]] = left
    split = rows.split([part[0].numel() for part in parts], dim=1)
    return tuple(own.reshape(part.shape) for own, part in zip(split, parts, strict=True))


def _step(
    state: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    strength: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The state [heads of v, v_dim, k_dim] after a token, and the token's output."""
    shared = value.shape[0] // query.shape[0]  # heads of v to a head of q
    query, key = (row.repeat_interleave(shared, dim=0)[..., None] for row in (query, key))
    state = state * decay[:, None]
    error = strength * (value - (state @ key).squeeze(-1))
    state = state + error[..., None] * key.transpose(1, 2)
    return state, (state @ query).squeeze(-1)


def _turned(state: torch.Tensor, v_first: bool) -> torch.Tensor:
    return state if v_first else state.transpose(1, 2)


def _read_sequences(shape: torch.Size, cu_seqlens: torch.Tensor | None) -> list[tuple[int, int]]:
    """Each sequence's first token and end, of the tokens of every batch back to back."""
    offsets = (
        [shape[1] * i for i in range(shape[0] + 1)] if cu_seqlens is None else cu_seqlens.long().tolist()
    )
    return list(pairwise(offsets))


def _keep(
    tensors: dict[str, Any], expected: dict[str, Any], written: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """The tensors with what is not written at zero. One of a wrong shape is left as it is."""
    kept = {
        name: tensors[name].where(mask, 0)
        for name, mask in written.items()
        if isinstance(tensors[name], torch.Tensor)
        and expected[name] is not None
        and tensors[name].shape == expected[name].shape
    }
    return tensors | kept


class FusedRecurrentKdaReference(Reference):
    """The recurrence from its definition, sequence by sequence and token by token, in float32. It does not
    store cache_state_updates' records: how a slot holds them is the kernel's own.
    """

    criteria = {
        "initial_state": STATE,
        "out": OUTPUT,
        "state_out": STATE,
        "conv_state": COPIED,  # inputs, moved
        "final_state": STATE,
    }

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        scale: float | None = None,
        output_final_state: bool = True,
        inplace_final_state: bool = True,
        state_v_first: bool | None = None,
        cu_seqlens: torch.Tensor | None = None,
        ssm_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        lower_bound: float | None = None,
        out: torch.Tensor | None = None,
        state_out: torch.Tensor | None = None,
        cache_state_updates: bool = False,
        pad_slot_guard: bool = False,
        config: object = None,
        conv_state: torch.Tensor | None = None,
        conv_weight: torch.Tensor | None = None,
        out_gate: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _refuse_records(cache_state_updates)
        (value_heads, columns), width = v.shape[2:], q.shape[3]
        out = torch.zeros_like(v) if out is None else out
        written = out.view(-1, value_heads, columns)
        rows = [tensor.flatten(0, 1).float() for tensor in (q, k, v)]
        gates = g.flatten(0, 1).float()
        decays = _decays(gates, A_log, dt_bias, lower_bound) if use_gate_in_kernel else gates.exp()
        strengths = beta.reshape(gates.shape[0], value_heads, -1).float()
        if use_beta_sigmoid_in_kernel:
            strengths = strengths.sigmoid() * (2 if allow_neg_eigval else 1)
        norm = _norm_factors(out_gate, norm_weight)
        v_first = state_v_first is None or state_v_first
        sequences = _read_sequences(q.shape, cu_seqlens)
        final = initial_state if inplace_final_state else state_out if output_final_state else None
        if final is None and output_final_state:
            shape = (value_heads, columns, width) if v_first else (value_heads, width, columns)
            dtype = torch.float32 if initial_state is None else initial_state.dtype
            final = torch.zeros(len(sequences), *shape, dtype=dtype, device=q.device)
        speculative = num_accepted_tokens is not None
        accepted = (
            [1] * len(sequences) if num_accepted_tokens is None else num_accepted_tokens.long().tolist()
        )
        table = None
        if ssm_state_indices is not None:
            table = ssm_state_indices.reshape(ssm_state_indices.shape[0], -1).long().tolist()
        for sequence, (start, end) in enumerate(sequences):
            if start == end:
                continue
            slots = [sequence] if table is None else table[sequence]
            kept = max(accepted[sequence] - 1, 0)  # tokens of the last step before the last one kept
            slot = slots[kept]
            if pad_slot_guard and slot <= 0:
                written[start:end] = 0
                continue
            parts = tuple(row[start:end] for row in rows)
            if conv_state is not None and conv_weight is not None:
                parts = _convolve(conv_state[slots[0]], conv_weight, parts, kept, speculative)
            query, key, value = parts
            if use_qk_l2norm_in_kernel:
                query, key = _normalized(query), _normalized(key)
            query = query * (width**-0.5 if scale is None else scale)
            state = torch.zeros(value_heads, columns, width, device=q.device)
            if initial_state is not None:
                state = _turned(initial_state[slot], v_first).float()
            if table is None:
                places = [None] * (end - start - 1) + [sequence]
            elif inplace_final_state:
                places = _read_places(slots[: end - start], slot, pad_slot_guard, speculative)
            else:
                places = list(range(start, end))
            for token, (at, place) in enumerate(zip(range(start, end), places, strict=True)):
                state, result = _step(
                    state, query[token], key[token], value[token], decays[at], strengths[at]
                )
                if norm is not None:
                    result = result * (result.square().mean(-1, keepdim=True) + norm_eps).rsqrt() * norm[at]
                written[at] = result.to(out.dtype)
                if final is not None and place is not None:
                    final[place] = _turned(state, v_first).to(final.dtype)
        return out, final

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, without what no token writes: rows of a new out past the sequences, and the new
        state of a sequence of none.
        """
        q, cu_seqlens = expected["q"], expected["cu_seqlens"]
        if cu_seqlens is None:
            return super().check(actual, expected)
        cu_seqlens = cu_seqlens.long()
        lengths = cu_seqlens.diff()
        rows = torch.arange(q.shape[1], device=q.device)
        inside = (rows >= cu_seqlens[0]) & (rows < cu_seqlens[-1])
        written = {"out": inside[None, :, None, None]}
        if expected["state_out"] is None and not expected["inplace_final_state"]:
            written["final_state"] = (lengths > 0)[:, None, None, None]
        return super().check(_keep(actual, expected, written), _keep(expected, expected, written))


class FusedRecurrentKdaPackedDecodeReference(Reference):
    """FusedRecurrentKdaReference's of a token a sequence, with every step in the kernel."""

    criteria = {"initial_state": STATE, "conv_state": COPIED, "out": OUTPUT}

    def run(
        self,
        mixed_qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor | None,
        lower_bound: float | None,
        initial_state: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        out_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out: torch.Tensor,
        config: object = None,
    ) -> torch.Tensor:
        _, heads, columns = g.shape
        width = heads * columns
        q, k, v = (
            part.unflatten(1, (1, heads, columns)) for part in mixed_qkv[:, : 3 * width].split(width, dim=1)
        )
        FusedRecurrentKdaReference().run(
            q,
            k,
            v,
            g.unsqueeze(1),
            beta.unsqueeze(1),
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            ssm_state_indices=ssm_state_indices,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            lower_bound=lower_bound,
            out=out.unsqueeze(1),
            pad_slot_guard=True,
            conv_state=conv_state,
            conv_weight=conv_weight,
            out_gate=out_gate.unsqueeze(1),
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        return out
