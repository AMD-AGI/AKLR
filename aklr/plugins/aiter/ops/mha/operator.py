# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.mha.baseline import FlashAttnVarlenBaseline
from aklr.plugins.aiter.ops.mha.initializer import FlashAttnVarlenInitializer
from aklr.plugins.aiter.ops.mha.reference import FlashAttnVarlenReference

FLOATS = (torch.bfloat16, torch.float16, torch.float32)
FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)
QKV_DTYPE = (*FLOATS, *FP8)
SCALES_DTYPE = (torch.float32,)  # of slopes, sinks and descales
FP32 = (torch.float32,)
INT32 = (torch.int32,)

q_rows = Axis(name="q_rows", description="rows of q: query tokens of every sequence, and padding")
k_rows = Axis(name="k_rows", description="rows of k and v: key tokens of every sequence, and padding")
k_columns = Axis(name="k_columns", description="keys of the longest sequence")
heads = Axis(name="heads", description="query heads")
heads_k = Axis(name="heads_k", description="key and value heads, each read by heads / heads_k query heads")
d_qk = Axis(name="d_qk", description="values of a head of q and of k")
d_v = Axis(name="d_v", description="values of a head of v, and of the output")
n_offsets = Axis(name="n_offsets", description="sequences + 1")
bias_rows = Axis(name="bias_rows", description="rows of bias: one a row of q, and any after them")
bias_columns = Axis(name="bias_columns", description="keys a row of bias has room for")
alibi_rows = Axis(name="alibi_rows", description="rows of slopes: 1, or one a sequence and any after them")
q_scale_rows = Axis(name="q_scale_rows", description="sequences with a q_descale of their own, or 1")
q_scale_heads = Axis(name="q_scale_heads", description="heads_k where q_descale is per head, or 1")
k_scale_rows = Axis(name="k_scale_rows", description="sequences with a k_descale of their own, or 1")
k_scale_heads = Axis(name="k_scale_heads", description="heads_k where k_descale is per head, or 1")
v_scale_rows = Axis(name="v_scale_rows", description="sequences with a v_descale of their own, or 1")
v_scale_heads = Axis(name="v_scale_heads", description="heads_k where v_descale is per head, or 1")
table_rows = Axis(name="table_rows", description="sequences of block_table")
table_columns = Axis(name="table_columns", description="blocks of a sequence in block_table")


def _offsets(description: str, optional: bool = False) -> Tensor:
    return Tensor(shape=(n_offsets,), dtypes=INT32, description=description, optional=optional)


def _descale(name: str, rows: Axis, columns: Axis) -> Tensor:
    return Tensor(
        shape=(rows, columns),
        dtypes=SCALES_DTYPE,
        description=f"factor of {name}'s fp8 values: one, or one a sequence and head of k",
        optional=True,
    )


def _out_dtype(q: torch.Tensor) -> torch.dtype:
    return q.dtype if q.dtype in FLOATS else torch.bfloat16


def _join_blocks(blocks: torch.Tensor) -> torch.Tensor:
    """The tokens of all the blocks as rows. With a gap between blocks no view has them so, and one of the
    same shape, all rows the first, stands for them: a bound tensor's values are not read.
    """
    if blocks.numel() == 0 or 1 in blocks.shape[:2] or blocks.stride(0) == blocks.shape[1] * blocks.stride(1):
        return blocks.flatten(0, 1)
    return blocks[0, :1].expand(blocks.shape[0] * blocks.shape[1], -1, -1)


def _has_bias(call: dict[str, Any]) -> bool:
    """No bias, or one of the dtype aiter reads it as, q's or fp32 for fp8, and no slopes beside it."""
    q, bias = call["q"], call["bias"]
    if bias is None:
        return True
    return bias.dtype == (q.dtype if q.dtype in FLOATS else torch.float32) and call["alibi_slopes"] is None


def _has_descales(call: dict[str, Any]) -> bool:
    """None, or with fp8 all three, each of one value or of one a sequence and head of k."""
    descales = [call[name] for name in ("q_descale", "k_descale", "v_descale")]
    if all(descale is None for descale in descales):
        return True
    shapes = ((1, 1), (call["cu_seqlens_q"].shape[0] - 1, call["k"].shape[1]))
    return call["q"].dtype in FP8 and all(
        descale is not None and descale.shape in shapes for descale in descales
    )


def _has_blocks(call: dict[str, Any]) -> bool:
    """No block_table, or one with a row a sequence, and no padded offsets beside it."""
    if call["block_table"] is None:
        return True
    sequences = call["cu_seqlens_q"].shape[0] - 1
    padded = call["cu_seqlens_q_padded"] is not None or call["cu_seqlens_k_padded"] is not None
    return call["block_table"].shape[0] == sequences and not padded


def _needs_grad(call: dict[str, Any]) -> bool:
    tensors = [call[name] for name in ("q", "k", "v")]
    return torch.is_grad_enabled() and any(
        isinstance(tensor, torch.Tensor) and tensor.requires_grad for tensor in tensors
    )


class _FlashAttnVarlenDefinition(Definition):
    """Reads slopes of one axis and a descale of one value as a table of one row, a sink_ptr of a column as
    one axis, and a paged k and v as the rows of all their blocks. Each is a view; the scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        slopes = call["alibi_slopes"]
        if isinstance(slopes, torch.Tensor) and slopes.dim() == 1:
            call["alibi_slopes"] = slopes.unsqueeze(0)
        sink = call["sink_ptr"]
        if isinstance(sink, torch.Tensor) and sink.dim() > 1 and sink.numel() == sink.shape[0]:
            call["sink_ptr"] = sink.flatten()
        for name in ("q_descale", "k_descale", "v_descale"):
            if isinstance(call[name], torch.Tensor) and call[name].numel() == 1:
                call[name] = call[name].reshape(1, 1)
        for name in ("k", "v"):
            blocks = call[name]
            if call["block_table"] is not None and isinstance(blocks, torch.Tensor) and blocks.dim() == 4:
                call[name] = _join_blocks(blocks)
        return call


@aiter_op(target="flash_attn_varlen", op_version=1, version=">=0.1.30", path="aiter/ops/mha.py")
class FlashAttnVarlen(Operator):
    """aiter's attention over sequences of any lengths, back to back."""

    name = "aiter.flash_attn_varlen@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _FlashAttnVarlenDefinition(
        description=(
            "out = softmax(s) @ v per sequence and head, s = q @ k.T * softmax_scale, capped as"
            " cap * tanh(s / cap) by a logits_soft_cap above 0, then plus bias or the ALiBi bias."
            " sink_ptr adds a score per head that has no value. A query that sees no key gives zeros."
            " lse is the log of the sum of exp(s), the sink's among them."
            " With a block_table, k and v are blocks of tokens, [blocks, tokens, heads_k, values], and key t"
            " of sequence s is token t % tokens of block block_table[s, t // tokens]."
            " A kernel gets the tensors with the axes the caller passed them with: a paged k and v have"
            " four, alibi_slopes may have one, sink_ptr may be a column, and a descale of one value may have"
            " any"
        ),
        inputs={
            "q": Tensor(shape=(q_rows, heads, d_qk), dtypes=QKV_DTYPE, description="queries"),
            "k": Tensor(shape=(k_rows, heads_k, d_qk), dtypes=QKV_DTYPE, description="keys"),
            "v": Tensor(shape=(k_rows, heads_k, d_v), dtypes=QKV_DTYPE, description="values"),
            "cu_seqlens_q": _offsets("where each sequence's queries start, and the end"),
            "cu_seqlens_k": _offsets("where each sequence's keys start, and the end"),
            "max_seqlen_q": Scalar(type=int, description="queries of the longest sequence"),
            "max_seqlen_k": Scalar(type=int, description="keys of the longest sequence"),
            "min_seqlen_q": Scalar(
                type=int, description="a hint to aiter's kernels", optional=True, default=0
            ),
            "dropout_p": Scalar(
                type=float,
                description="probability of dropping a weight; no reference is above 0, the result being"
                " random, so a workload writes 0",
                optional=True,
                default=0.0,
            ),
            "softmax_scale": Scalar(
                type=float, description="factor of the scores; None is d_qk ** -0.5", optional=True
            ),
            "logits_soft_cap": Scalar(
                type=float, description="bound of the scores; 0 is none", optional=True, default=0.0
            ),
            "causal": Scalar(
                type=bool,
                description="query i of n sees keys up to i + m - n of m, whatever window_size's right",
                optional=True,
                default=False,
            ),
            "window_size": Scalar(
                type=tuple,
                description="(left, right) or (left, right, sink): the keys a query sees before and after"
                " its own, -1 for all, and the first keys that stay in sight",
                optional=True,
                default=(-1, -1, 0),
            ),
            "bias": Tensor(
                shape=(bias_rows, bias_columns),
                dtypes=FLOATS,
                description="added to the scores of every head, after the soft cap; its rows are q's, and its"
                " dtype too, or fp32 for fp8",
                optional=True,
            ),
            "alibi_slopes": Tensor(
                shape=(alibi_rows, heads),
                dtypes=SCALES_DTYPE,
                description="-slope * |i + m - n - j| is added to the score of query i of n, key j of m",
                optional=True,
            ),
            "deterministic": Scalar(
                type=bool, description="of the backward pass", optional=True, default=False
            ),
            "return_lse": Scalar(type=bool, description="whether lse is made", optional=True, default=False),
            "return_attn_probs": Scalar(
                type=bool,
                description="whether S_dmask is returned; there is no reference for it, so a workload writes"
                " false",
                optional=True,
                default=False,
            ),
            "how_v3_bf16_cvt": Scalar(
                type=int, description="a hint to aiter's kernels", optional=True, default=1
            ),
            "block_table": Tensor(
                shape=(table_rows, table_columns),
                dtypes=INT32,
                description="the blocks of each sequence's keys in a paged k and v; there is no reference"
                " with one, so a workload writes it as not passed",
                optional=True,
            ),
            "out": Tensor(
                shape=(q_rows, heads, d_v),
                dtypes=FLOATS,
                description="the output, written and returned; None makes one",
                optional=True,
                mutable=True,
            ),
            "cu_seqlens_q_padded": _offsets(
                "the rows where each sequence's queries start, where rows of padding follow them", True
            ),
            "cu_seqlens_k_padded": _offsets("as cu_seqlens_q_padded, of k and v", True),
            "sink_ptr": Tensor(
                shape=(heads,), dtypes=SCALES_DTYPE, description="score of each head's sink", optional=True
            ),
            "q_descale": _descale("q", q_scale_rows, q_scale_heads),
            "k_descale": _descale("k", k_scale_rows, k_scale_heads),
            "v_descale": _descale("v", v_scale_rows, v_scale_heads),
        },
        outputs={
            "out": Tensor(
                shape=(q_rows, heads, d_v),
                dtypes=FLOATS,
                description="of q's dtype, bf16 for fp8; rows of padding are not written",
                mutable=True,
            ),
            "lse": Tensor(
                shape=(heads, q_rows),
                dtypes=FP32,
                description="log-sum-exp of the scores, -inf where there is none, but inf everywhere where"
                " max_seqlen_k is 0; with return_lse",
                optional=True,
                mutable=True,
            ),
            "S_dmask": Tensor(
                shape=(heads, q_rows, k_columns),
                dtypes=(torch.uint8,),
                description="which weights dropout kept; with return_attn_probs, and empty without dropout",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = FlashAttnVarlenReference
    baseline = FlashAttnVarlenBaseline
    initializer = FlashAttnVarlenInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        window = call["window_size"]
        hashable = {"window_size": tuple(window) if isinstance(window, list) else window}
        return (_needs_grad(call), *super().fingerprint(call | hashable))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: q, k and v have one dtype, out and bias the ones it gives,
        heads_k divides heads, the window has a left and a right, the descales come together and with fp8,
        bias and slopes do not come together, block_table has a row a sequence and comes without padding, and
        no gradient is asked for.
        """
        if not super().supports(call) or _needs_grad(call):
            return False
        q, k, v, out, window = (call[name] for name in ("q", "k", "v", "out", "window_size"))
        return (
            q.dtype == k.dtype == v.dtype
            and (out is None or out.dtype == _out_dtype(q))
            and k.shape[1] > 0
            and q.shape[1] % k.shape[1] == 0
            and window is not None
            and len(window) >= 2
            and _has_bias(call)
            and _has_descales(call)
            and _has_blocks(call)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """lse is among them with return_lse only, and S_dmask, which has no reference, never."""
        q, v = call["q"], call["v"]
        rows, n_heads, _ = q.shape
        outputs = {"out": torch.empty(rows, n_heads, v.shape[2], dtype=_out_dtype(q), device="meta")}
        if call["return_lse"]:
            outputs["lse"] = torch.empty(n_heads, rows, dtype=torch.float32, device="meta")
        return outputs
