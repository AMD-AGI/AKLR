# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

_CHUNK = 256  # queries computed at once: their scores over long sequences are large


def _check_sizes(
    queries: list[tuple[int, int]],
    keys: list[tuple[int, int]],
    heads_k: int,
    bias: torch.Tensor | None,
    slopes: torch.Tensor | None,
    descales: tuple[torch.Tensor | None, ...],
) -> None:
    """Raises where bias, slopes or a descale has no value for some query, key, sequence or head. The call has
    no right answer then, and broadcasting would make one up. queries and keys are as _read_sequences has
    them: the rows the sequences take count, not those of q or a max_seqlen_k above the longest.
    """
    rows = max((start + length for start, length in queries if length), default=0)
    longest = max((length for _, length in keys), default=0)
    if bias is not None and (bias.shape[0] < rows or bias.shape[1] < longest):
        raise ValueError(f"bias is {tuple(bias.shape)}, and the sequences take {(rows, longest)} of it")
    if slopes is not None and slopes.shape[0] != 1 and slopes.shape[0] < len(queries):
        raise ValueError(f"alibi_slopes has {slopes.shape[0]} rows, neither 1 nor {len(queries)} or more")
    per_head = (len(queries), heads_k)
    for descale in descales:
        if descale is not None and descale.numel() != 1 and tuple(descale.shape) != per_head:
            raise ValueError(f"a descale is {tuple(descale.shape)}, neither one value nor {per_head}")


def _read_sequences(offsets: torch.Tensor, padded: torch.Tensor | None) -> list[tuple[int, int]]:
    """The first row of each sequence, and its length."""
    real = offsets.tolist()
    starts = real if padded is None else padded.tolist()
    return [(starts[i], real[i + 1] - real[i]) for i in range(len(real) - 1)]


def _dequantize(
    tokens: torch.Tensor, descale: torch.Tensor | None, sequence: int, shared: int
) -> torch.Tensor:
    """A sequence's q, k or v in float32 as (heads, tokens, values), each descale for shared heads."""
    values = tokens.transpose(0, 1).float()
    if descale is None:
        return values
    if descale.numel() == 1:
        return values * descale.float().flatten()
    return values * descale[sequence].float().repeat_interleave(shared)[:, None, None]


def _make_visibility_mask(
    row: torch.Tensor,
    column: torch.Tensor,
    n: int,
    m: int,
    max_seqlen_k: int,
    causal: bool,
    window_size: tuple[int, ...],
) -> torch.Tensor:
    """Whether query row of n sees key column of m: the window is aligned to the last query and key."""
    left, right = (-1 if size >= max_seqlen_k else size for size in window_size[:2])
    sink = window_size[2] if len(window_size) > 2 and window_size[2] < max_seqlen_k else 0
    if causal:
        right = 0
    elif left < 0 and right < 0:
        return torch.ones(row.shape[0], m, dtype=torch.bool, device=row.device)
    before = m - 1 if left < 0 else left
    after = n - 1 if right < 0 else right
    own = row + m - n
    in_sink = (column < sink) & (row < m) & (before < m - 1)
    return (column <= own + after) & ((column >= own - before) | in_sink)


def _zero_unwritten_rows(tensors: dict[str, Any], written: torch.Tensor) -> dict[str, Any]:
    """The tensors with the unwritten rows of out and lse at zero. One of a wrong shape is left as it is."""
    kept = {}
    for name, dim, mask in (("out", 0, written[:, None, None]), ("lse", 1, written)):
        tensor = tensors[name]
        if isinstance(tensor, torch.Tensor) and tensor.dim() > dim and tensor.shape[dim] == len(written):
            kept[name] = tensor.where(mask, 0)
    return tensors | kept


class FlashAttnVarlenReference(Reference):
    """Attention in float32, sequence by sequence. It does not compute dropout or its mask, which are random,
    nor a paged k and v: the Definition reads their blocks as rows, without the size of a block.
    """

    criteria = {
        "out": {
            torch.bfloat16: BF16_TOLERANCE,
            torch.float16: FP16_TOLERANCE,
            torch.float32: FP32_TOLERANCE,
        },
        "lse": {torch.float32: FP32_TOLERANCE},
        "S_dmask": {},
    }

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int | None = 0,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = 0.0,
        causal: bool = False,
        window_size: tuple[int, ...] = (-1, -1, 0),
        bias: torch.Tensor | None = None,
        alibi_slopes: torch.Tensor | None = None,
        deterministic: bool = False,
        return_lse: bool = False,
        return_attn_probs: bool = False,
        how_v3_bf16_cvt: int | None = 1,
        block_table: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        cu_seqlens_q_padded: torch.Tensor | None = None,
        cu_seqlens_k_padded: torch.Tensor | None = None,
        sink_ptr: torch.Tensor | None = None,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if dropout_p or return_attn_probs or block_table is not None:
            raise NotImplementedError(
                "flash_attn_varlen has no reference with dropout_p, return_attn_probs or block_table:"
                " a workload writes 0, false and no tensor for them"
            )
        rows, heads, d_qk = q.shape
        queries = _read_sequences(cu_seqlens_q, cu_seqlens_q_padded)
        keys = _read_sequences(cu_seqlens_k, cu_seqlens_k_padded)
        _check_sizes(queries, keys, k.shape[1], bias, alibi_slopes, (q_descale, k_descale, v_descale))
        shared = heads // k.shape[1]  # query heads to a head of k
        if out is None:
            dtype = q.dtype if q.dtype in self.criteria["out"] else torch.bfloat16
            out = torch.zeros(rows, heads, v.shape[2], dtype=dtype, device=q.device)
        lse = torch.full((heads, rows), -torch.inf, device=q.device)
        scale = d_qk**-0.5 if softmax_scale is None else softmax_scale
        # a sink of -inf is none
        sink = torch.full((heads,), -torch.inf, device=q.device) if sink_ptr is None else sink_ptr.float()
        for sequence, ((q_start, n), (k_start, m)) in enumerate(zip(queries, keys, strict=True)):
            query = _dequantize(q[q_start : q_start + n], q_descale, sequence, shared)
            key = _dequantize(k[k_start : k_start + m], k_descale, sequence, 1)
            value = _dequantize(v[k_start : k_start + m], v_descale, sequence, 1)
            key, value = (t.repeat_interleave(shared, dim=0) for t in (key, value))
            column = torch.arange(m, device=q.device)
            for first in range(0, n, _CHUNK):
                row = torch.arange(first, min(first + _CHUNK, n), device=q.device)[:, None]
                target = slice(q_start + first, q_start + first + row.shape[0])
                scores = query[:, first : first + _CHUNK] @ key.transpose(1, 2) * scale
                if logits_soft_cap and logits_soft_cap > 0:
                    scores = logits_soft_cap * torch.tanh(scores / logits_soft_cap)
                if bias is not None:
                    scores = scores + bias[target, :m].float()
                if alibi_slopes is not None:
                    slopes = alibi_slopes[sequence if alibi_slopes.shape[0] > 1 else 0].float()
                    scores = scores - slopes[:, None, None] * (row + m - n - column).abs()
                seen = _make_visibility_mask(row, column, n, m, max_seqlen_k, causal, window_size)
                scores = scores.masked_fill(~seen, -torch.inf)
                scores = torch.cat((scores, sink[:, None, None].expand(-1, row.shape[0], 1)), dim=-1)
                total = scores.logsumexp(dim=-1)
                weights = scores.softmax(dim=-1)[..., :m]
                weights = weights.masked_fill(total[..., None] == -torch.inf, 0)
                out[target] = (weights @ value).transpose(0, 1).to(out.dtype)
                lse[:, target] = total
        if max_seqlen_k == 0:  # as aiter has it for a batch without keys, a sink or not
            lse.fill_(torch.inf)
        return (out, lse) if return_lse else out

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, without the rows of padding, which are not written."""
        q = expected["q"]
        written = torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
        for start, length in _read_sequences(expected["cu_seqlens_q"], expected["cu_seqlens_q_padded"]):
            written[start : start + length] = True
        return super().check(_zero_unwritten_rows(actual, written), _zero_unwritten_rows(expected, written))
