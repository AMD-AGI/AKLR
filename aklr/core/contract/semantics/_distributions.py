# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI
# Applies to BoundedCuSeqlensDistribution additions.

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pydantic import Field, TypeAdapter

from aklr.core.contract import expr

from ._dtypes import DTYPE_TRAITS, DType, to_float32, torch_dtypes
from ._frozen_model import FrozenModel

if TYPE_CHECKING:
    import torch
    from torch import Tensor


class Distribution(FrozenModel):
    """One item of a tensor input's ``distribution``: the values a kernel may assume."""

    kind: str
    # expression fields in declaration order (op.py unpacks ``lo, hi`` by position)
    expr_fields: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def accepts_dtype(self, dtype: str) -> bool:
        """Whether this kind is defined for ``dtype``, its decided parameters in range."""

    @abstractmethod
    def sample(
        self,
        shape: Sequence[int],
        dtype: str,
        generator: torch.Generator | None,
    ) -> Tensor:
        """A ``dtype`` tensor of ``shape`` (dtype storage shape) drawn with
        ``generator``."""

    @abstractmethod
    def contains(self, tensor: Tensor, dtype: str) -> bool:
        """Whether every value of ``tensor`` (row-major layout) lies in these values."""

    def constant_value(self, field_name: str) -> int | float | None:
        """The value of the expr field ``field_name`` when it reads no symbol, else
        None."""
        value = getattr(self, field_name)
        if not isinstance(value, str):
            return value
        closure, symbols = expr.compile(value)
        return None if symbols else closure({})


class FiniteDistribution(Distribution):
    """Any finite value of the dtype: never NaN or Inf, but maybe +-max, -0, a subnormal
    or int8's -128. A cast float is drawn as float32 N(0, 1), then converted; an int8,
    uint8, bool or fp4, every code finite, as uniform storage words."""

    kind: Literal["finite"] = "finite"

    def accepts_dtype(self, dtype):
        traits = DTYPE_TRAITS[dtype]
        if traits.is_integral or traits.decoding["kind"] == "nibble_table":
            return traits.bits <= 8
        return traits.decoding["kind"] == "cast"

    def sample(self, shape, dtype, generator):
        import torch

        traits, storage_dtype = DTYPE_TRAITS[dtype], torch_dtypes(dtype)[0]
        if dtype == "bool":  # torch.iinfo rejects bool; its only codes are 0 and 1
            return torch.randint(0, 2, shape, generator=generator).bool()
        if traits.is_integral:
            limits = torch.iinfo(storage_dtype)
            return torch.randint(
                limits.min,
                limits.max + 1,
                shape,
                generator=generator,
                dtype=storage_dtype,
            )
        if traits.decoding["kind"] == "nibble_table":
            words = torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8)
            return words.view(storage_dtype)
        return torch.randn(shape, generator=generator).to(storage_dtype)

    def contains(self, tensor, dtype):
        return bool(to_float32(tensor, dtype).isfinite().all())


class LogUniformDistribution(Distribution):
    """Any finite positive value; drawn log-uniform, as 2**U[log2_lo, log2_hi]."""

    kind: Literal["log_uniform"] = "log_uniform"
    log2_lo: str | int | float
    log2_hi: str | int | float
    expr_fields = ("log2_lo", "log2_hi")

    def accepts_dtype(self, dtype):
        """2**log2_lo..2**log2_hi within the dtype's positive finite values
        (subnormals included), or float32's, where they are drawn, if it is wider."""
        import torch

        traits = DTYPE_TRAITS[dtype]
        if traits.is_integral or traits.decoding["kind"] not in (
            "cast",
            "power_of_two",
        ):
            return False
        limits = torch.finfo(torch_dtypes(dtype)[0])
        if limits.bits > 32:
            limits = torch.finfo(torch.float32)
        lo = self.constant_value("log2_lo")
        hi = self.constant_value("log2_hi")
        smallest = limits.tiny * limits.eps  # a subnormal where the dtype has them
        return (lo is None or lo >= math.log2(smallest)) and (hi is None or hi <= math.log2(limits.max))

    def sample(self, shape, dtype, generator):
        import torch

        decoding, storage_dtype = DTYPE_TRAITS[dtype].decoding, torch_dtypes(dtype)[0]
        lo, hi = self.log2_lo, self.log2_hi
        if decoding["kind"] == "power_of_two":
            if lo != int(lo) or hi != int(hi):
                raise ValueError(f"e8m0 exponents [{lo}, {hi}] are not integers")
            bias = decoding["exponent_bias"]
            codes = torch.randint(int(lo) + bias, int(hi) + bias + 1, shape, generator=generator)
            return codes.to(torch.uint8).view(storage_dtype)
        exponents = lo + (hi - lo) * torch.rand(shape, generator=generator)
        return torch.exp2(exponents).to(storage_dtype)

    def contains(self, tensor, dtype):
        decoded = to_float32(tensor, dtype)
        return bool((decoded.isfinite() & (decoded > 0)).all())


class IntRangeDistribution(Distribution):
    """Integers in [lo, hi]; with ``distinct``, distinct along the last dim.
    Drawn uniformly; distinct ones as the top indices of a row of unique integer keys."""

    kind: Literal["int_range"] = "int_range"
    lo: str | int
    hi: str | int
    distinct: bool = False
    expr_fields = ("lo", "hi")

    def accepts_dtype(self, dtype):
        import torch

        if not DTYPE_TRAITS[dtype].is_integral:
            return False
        storage_dtype = torch_dtypes(dtype)[0]
        if storage_dtype == torch.bool:  # torch.iinfo rejects bool
            smallest, largest = 0, 1
        else:
            limits = torch.iinfo(storage_dtype)
            smallest, largest = limits.min, limits.max
        lo, hi = self.constant_value("lo"), self.constant_value("hi")
        return (lo is None or lo >= smallest) and (hi is None or hi <= largest)

    def sample(self, shape, dtype, generator):
        import torch

        storage_dtype = torch_dtypes(dtype)[0]
        span = self.hi - self.lo + 1
        if self.distinct:
            rows, n = math.prod(shape[:-1]), shape[-1]
            # float draws tie, and a GPU topk orders tied draws differently call to call:
            # the column in a key's low digits leaves no two keys of a row equal
            draws = torch.randint(0, 2**62 // span, (rows, span), generator=generator)
            keys = draws.mul_(span).add_(torch.arange(span))
            index = (keys.topk(n, dim=-1).indices + self.lo).reshape(shape)
        elif storage_dtype.itemsize == 1 and self.lo == 0 and 256 % span == 0:
            # a multi-GB byte pool: masked random bytes, not an int64 draw per value
            n = math.prod(shape)
            limits = torch.iinfo(torch.int64)
            words = torch.randint(limits.min, limits.max, (-(-n // 8),), generator=generator)
            codes = words.view(torch.uint8)[:n].bitwise_and_(span - 1)
            return codes.reshape(shape).view(storage_dtype)
        else:
            index = torch.randint(self.lo, self.hi + 1, shape, generator=generator)
        return index.to(storage_dtype)

    def contains(self, tensor, dtype):
        if not bool(((tensor >= self.lo) & (tensor <= self.hi)).all()):
            return False
        if not self.distinct:
            return True
        ordered = tensor.sort(dim=-1).values
        return bool((ordered[..., 1:] != ordered[..., :-1]).all())


# rows per step of CausalTopkDistribution.sample
_CAUSAL_TOPK_ROWS = 256


class CausalTopkDistribution(Distribution):
    """Top-k KV slots of a causal sequence's tokens: distinct slots in [0, hi], -1 for none.
    Drawn as one new sequence: a row names every position it sees, in order, while they fit,
    else k of them in a random order. Bit-exact per seed (distinct keys, stable sort)."""

    kind: Literal["causal_topk"] = "causal_topk"
    hi: str | int
    prefix: int = 0
    expr_fields = ("hi",)

    def accepts_dtype(self, dtype):
        import torch

        if not DTYPE_TRAITS[dtype].is_integral or torch_dtypes(dtype)[0] == torch.bool:
            return False
        limits = torch.iinfo(torch_dtypes(dtype)[0])
        hi = self.constant_value("hi")
        return limits.min <= -1 and (hi is None or hi <= limits.max)

    def sample(self, shape, dtype, generator):
        import torch

        *batch, rows, k = shape
        positions = self.prefix + rows
        if positions > self.hi + 1:
            raise ValueError(f"{positions} positions hold no run of slots in [0, {self.hi}]")
        base = int(torch.randint(self.hi + 2 - positions, (), generator=generator))
        keys = torch.randperm(positions, generator=generator)
        out = torch.full((math.prod(batch), rows, k), -1, dtype=torch.int64)
        for start in range(0, rows, _CAUSAL_TOPK_ROWS):
            seen = torch.arange(start, min(rows, start + _CAUSAL_TOPK_ROWS)) + self.prefix + 1
            width = min(int(seen[-1]), k)
            column = torch.arange(int(seen[-1]))
            scores = torch.where(column < seen[:, None], keys[: int(seen[-1])], -1)
            picked = scores.topk(width, dim=-1).indices
            order = torch.rand(picked.shape, generator=generator).argsort(dim=-1, stable=True)
            picked = picked.gather(-1, order)
            # rows that fit: all positions, in order
            in_order = torch.where(column[:width] < seen[:, None], column[:width], -1)
            picked = torch.where((seen <= k)[:, None], in_order, picked)
            out[:, start : start + seen.numel(), :width] = torch.where(picked >= 0, picked + base, -1)
        return out.reshape(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        if not bool(((tensor >= -1) & (tensor <= self.hi)).all()):
            return False
        ordered = tensor.sort(dim=-1).values
        return bool(((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] < 0)).all())


# rows per step of SparseTopkDistribution.sample, and the least entries its rows are drawn from
_SPARSE_TOPK_ROWS = 256
_SPARSE_TOPK_SPAN = 4096
# every _SHORT_ROW_PERIOD-th row drawn (63, 127, ...) is a short context's: VisibleLengthDistribution draws its
# length, 0 .. _SHORT_LENGTHS - 1 in turn, and SparseTopkDistribution starts it with the entries below that
_SHORT_ROW_PERIOD = 64
_SHORT_LENGTHS = 8


class SparseTopkDistribution(Distribution):
    """Top-k positions or blocks of sparse attention rows: any of [0, hi] in any order and number,
    -1 for none. Drawn as long contexts' rows: distinct entries of one run in the lower half of
    [0, hi] (the whole run, then -1, where it is shorter than a row), which any visible length of
    the upper half makes valid; every 64th row (63, 127, ...) starts with the entries 0 to 7 in a
    drawn order, some of which a short visible length makes valid. Then, past a row's first entry,
    by row % 4: 1, two entries become -1; 2, two become ``hi``; 3, two repeat the first entry.
    Bit-exact per seed (distinct keys)."""

    kind: Literal["sparse_topk"] = "sparse_topk"
    hi: str | int
    expr_fields = ("hi",)

    def accepts_dtype(self, dtype):
        import torch

        if not DTYPE_TRAITS[dtype].is_integral or torch_dtypes(dtype)[0] == torch.bool:
            return False
        limits = torch.iinfo(torch_dtypes(dtype)[0])
        hi = self.constant_value("hi")
        return limits.min <= -1 and (hi is None or hi <= limits.max)

    def sample(self, shape, dtype, generator):
        import torch

        *batch, rows, k = shape
        half = max(1, (self.hi + 1) // 2)
        span = min(half, max(2 * k, _SPARSE_TOPK_SPAN))
        width = min(k, span)
        base = int(torch.randint(half - span + 1, (), generator=generator))
        out = torch.full((math.prod(batch), rows, k), -1, dtype=torch.int64)
        column = torch.arange(span)
        for start in range(0, rows, _SPARSE_TOPK_ROWS):
            stop = min(rows, start + _SPARSE_TOPK_ROWS)
            # float draws tie, and a GPU topk orders tied draws differently call to call:
            # the column in a key's low digits leaves no two keys of a row equal
            draws = torch.randint(0, 2**62 // span, (out.shape[0], stop - start, span), generator=generator)
            keys = draws.mul_(span).add_(column)
            out[:, start:stop, :width] = keys.topk(width, dim=-1).indices + base
        first = min(_SHORT_LENGTHS, k, self.hi + 1)
        order = torch.randint(0, 2**62 // first, (out.shape[0], rows, first), generator=generator)
        order = order.mul_(first).add_(torch.arange(first)).topk(first, dim=-1).indices
        is_short = torch.arange(rows) % _SHORT_ROW_PERIOD == _SHORT_ROW_PERIOD - 1
        out[..., :first] = torch.where(is_short[:, None], order, out[..., :first])
        marks = min(2, width - 1)
        if marks:
            # two columns past the first, apart: 1 + c and 1 + (c + 1 + d) % (width - 1), d < width - 2
            c = torch.randint(0, width - 1, (out.shape[0], rows), generator=generator)
            d = torch.randint(0, max(1, width - 2), (out.shape[0], rows), generator=generator)
            columns = torch.stack((1 + c, 1 + (c + 1 + d) % (width - 1)), dim=-1)[..., :marks]
            mark = (torch.arange(rows) % 4)[:, None]
            repeated = out[..., :1].expand(-1, -1, marks)
            marked = torch.where(mark == 1, -1, torch.where(mark == 2, self.hi, repeated))
            out.scatter_(-1, columns, torch.where(mark == 0, out.gather(-1, columns), marked))
        return out.reshape(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        return bool(((tensor >= -1) & (tensor <= self.hi)).all())


class BlockTopkDistribution(Distribution):
    """Each decode row's selected KV blocks of a context of at most ``hi + 1`` blocks, as a radix
    top-k leaves them: distinct blocks of [0, hi] in any order, then -1 for none. Drawn as long
    contexts' rows: distinct blocks of the lower half of [0, hi], which any visible length of the
    upper half makes valid, as many as the row holds, but every fourth row from row 1 fewer of
    them (a context of fewer blocks); every 64th row (63, 127, ...), a short context's
    (VisibleLengthDistribution draws it 0, 1, ..., 7 positions in turn), selects block 0 where
    that length is not 0, else none. Bit-exact per seed (distinct keys)."""

    kind: Literal["block_topk"] = "block_topk"
    hi: str | int
    expr_fields = ("hi",)

    def accepts_dtype(self, dtype):
        return SparseTopkDistribution(hi=self.hi).accepts_dtype(dtype)

    def sample(self, shape, dtype, generator):
        import torch

        *batch, rows, k = shape
        half = max(1, (self.hi + 1) // 2)
        span = min(half, max(2 * k, _SPARSE_TOPK_SPAN))
        width = min(k, span)
        base = int(torch.randint(half - span + 1, (), generator=generator))
        out = torch.full((math.prod(batch), rows, k), -1, dtype=torch.int64)
        column = torch.arange(span)
        for start in range(0, rows, _SPARSE_TOPK_ROWS):
            stop = min(rows, start + _SPARSE_TOPK_ROWS)
            # float draws tie, and a GPU topk orders tied draws differently call to call:
            # the column in a key's low digits leaves no two keys of a row equal
            draws = torch.randint(0, 2**62 // span, (out.shape[0], stop - start, span), generator=generator)
            keys = draws.mul_(span).add_(column)
            out[:, start:stop, :width] = keys.topk(width, dim=-1).indices + base
        row = torch.arange(rows)
        held = torch.full((out.shape[0], rows), width)
        if width > 1:
            fewer = torch.randint(1, width, (out.shape[0], rows), generator=generator)
            held = torch.where(row % 4 == 1, fewer, held)
        is_short = row % _SHORT_ROW_PERIOD == _SHORT_ROW_PERIOD - 1
        short = (row // _SHORT_ROW_PERIOD % _SHORT_LENGTHS > 0).long()
        held = torch.where(is_short, short, held)
        out[..., 0] = torch.where(is_short, 0, out[..., 0])
        out = torch.where(torch.arange(k) < held[..., None], out, -1)
        return out.reshape(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        if not bool(((tensor >= -1) & (tensor <= self.hi)).all()):
            return False
        selected = tensor >= 0
        # no block after a -1: a row's selected blocks come first
        if bool((selected[..., 1:] & ~selected[..., :-1]).any()):
            return False
        ordered = tensor.sort(dim=-1).values
        return bool(((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] < 0)).all())


class VisibleLengthDistribution(Distribution):
    """Each row's visible length of a context of at most ``hi`` positions: any of [0, hi]. Drawn as
    long contexts', uniform in the upper half [hi - hi // 2, hi], but every 64th row (63, 127, ...)
    short: 0, 1, ..., 7 in turn, never past ``hi``."""

    kind: Literal["visible_length"] = "visible_length"
    hi: str | int
    expr_fields = ("hi",)

    def accepts_dtype(self, dtype):
        import torch

        if not DTYPE_TRAITS[dtype].is_integral or torch_dtypes(dtype)[0] == torch.bool:
            return False
        hi = self.constant_value("hi")
        return hi is None or hi <= torch.iinfo(torch_dtypes(dtype)[0]).max

    def sample(self, shape, dtype, generator):
        import torch

        lengths = torch.randint(self.hi - self.hi // 2, self.hi + 1, shape, generator=generator)
        row = torch.arange(shape[-1])
        short = (row // _SHORT_ROW_PERIOD % _SHORT_LENGTHS).clamp(max=self.hi)
        lengths = torch.where(row % _SHORT_ROW_PERIOD == _SHORT_ROW_PERIOD - 1, short, lengths)
        return lengths.to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        return bool(((tensor >= 0) & (tensor <= self.hi)).all())


class ExpertMaskDistribution(Distribution):
    """One expert-parallel rank's mask: 1 for ``local_experts`` experts, 0 elsewhere;
    drawn as one block at a random multiple of ``local_experts``, as sglang assigns."""

    kind: Literal["expert_mask"] = "expert_mask"
    local_experts: str | int
    expr_fields = ("local_experts",)

    def accepts_dtype(self, dtype):
        return DTYPE_TRAITS[dtype].is_integral

    def sample(self, shape, dtype, generator):
        import torch

        n = self.local_experts
        rank = int(torch.randint(shape[-1] // n, (), generator=generator))
        mask = torch.zeros(shape, dtype=torch_dtypes(dtype)[0])
        mask[..., rank * n : (rank + 1) * n] = 1
        return mask

    def contains(self, tensor, dtype):
        """Exactly ``local_experts`` ones, anywhere: more would index past them."""
        is_binary = bool(((tensor == 0) | (tensor == 1)).all())
        return is_binary and int(tensor.sum()) == self.local_experts


class CuSeqlensDistribution(Distribution):
    """Varlen cumulative sequence lengths: 0..``total``, each sequence at least
    ``min_seqlen`` rows; the spare rows are split by weights exp(N(0, 1) clipped to +-2).
    """

    kind: Literal["cu_seqlens"] = "cu_seqlens"
    min_seqlen: str | int
    total: str | int
    # (lo, hi) order for op.py's check: min_seqlen <= total
    expr_fields = ("min_seqlen", "total")

    def accepts_dtype(self, dtype):
        return dtype == DType.INT32  # as the offsets kernels read

    def sample(self, shape, dtype, generator):
        import torch

        parts = shape[-1] - 1
        spare = self.total - parts * self.min_seqlen
        if spare < 0:
            raise ValueError(f"{self.total} rows hold no {parts} parts of {self.min_seqlen}")
        # rounding is monotone, so the ends stay ordered; at most spare, the last one pinned
        weights = torch.randn(parts, generator=generator)
        shares = weights.clamp(-2, 2).exp().cumsum(0)
        ends = (shares / shares[-1:] * spare).floor().long().clamp(max=spare)
        ends[-1:] = spare
        ends += self.min_seqlen * torch.arange(1, parts + 1)
        offsets = torch.cat((ends.new_zeros(1), ends))
        return offsets.expand(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        steps = tensor.diff(dim=-1)
        return bool(
            (tensor[..., 0] == 0).all()
            & (tensor[..., -1] == self.total).all()
            & (steps >= self.min_seqlen).all()
        )


class BoundedCuSeqlensDistribution(Distribution):
    """Positive sequence partitions whose actual maximum is ``max_seqlen``, so that dispatch
    reads no device metadata for it."""

    kind: Literal["bounded_cu_seqlens"] = "bounded_cu_seqlens"
    total: str | int
    max_seqlen: str | int
    expr_fields = ("total", "max_seqlen")

    def accepts_dtype(self, dtype):
        return dtype == DType.INT32

    def sample(self, shape, dtype, generator):
        import torch

        parts = shape[-1] - 1
        total, maximum = self.total, self.max_seqlen
        if parts < 1 or maximum < 1:
            raise ValueError("invalid bounded sequence partition")
        lengths = [maximum]
        remaining = total - maximum
        count = parts - 1
        if not count <= remaining <= count * maximum:
            raise ValueError("sequence bounds cannot partition the token count")
        for left in range(count, 0, -1):
            lo = max(1, remaining - (left - 1) * maximum)
            hi = min(maximum, remaining - left + 1)
            length = int(torch.randint(lo, hi + 1, (), generator=generator))
            lengths.append(length)
            remaining -= length
        order = torch.randperm(parts, generator=generator).tolist()
        lengths = [lengths[i] for i in order]
        offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0)
        return offsets.expand(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        steps = tensor.diff(dim=-1)
        return bool(
            (tensor[..., 0] == 0).all()
            & (tensor[..., -1] == self.total).all()
            & (steps >= 1).all()
            & (steps <= self.max_seqlen).all()
            & (steps.max(dim=-1).values == self.max_seqlen).all()
        )


class LecunNormalDistribution(Distribution):
    """Any finite value; drawn as float32 LeCun normal N(0, 1 / fan_in), untruncated
    (unlike JAX's), then converted."""

    kind: Literal["lecun_normal"] = "lecun_normal"
    fan_in: str | int
    expr_fields = ("fan_in",)

    def accepts_dtype(self, dtype):
        traits = DTYPE_TRAITS[dtype]
        return not traits.is_integral and traits.decoding["kind"] == "cast"

    def sample(self, shape, dtype, generator):
        import torch

        draws = torch.randn(shape, generator=generator) / math.sqrt(self.fan_in)
        return draws.to(torch_dtypes(dtype)[0])

    # every decoded value is finite; fan_in does not bound it
    contains = FiniteDistribution.contains


class PermutationDistribution(Distribution):
    """Any finite value; drawn as a permutation of 0..n-1 divided by n per last-dim row
    (no ties; exact in float32 up to n = 2**24)."""

    kind: Literal["permutation"] = "permutation"

    def accepts_dtype(self, dtype):
        return dtype == DType.FLOAT32

    def sample(self, shape, dtype, generator):
        import torch

        n = shape[-1]
        draws = torch.rand((math.prod(shape[:-1]), n), generator=generator)
        permutations = draws.argsort(dim=-1).reshape(shape)
        return (permutations.float() / n).to(torch_dtypes(dtype)[0])

    # every decoded value is finite; rows need not be permutations
    contains = FiniteDistribution.contains


class TopkStaticPlanDistribution(Distribution):
    """sglang ``plan_topk_v2`` at threshold 2**31 - 1, for any lengths: zeros but the
    first element, ``2**31 - 1``."""

    kind: Literal["topk_static_plan"] = "topk_static_plan"

    def accepts_dtype(self, dtype):
        return dtype == DType.INT32

    def sample(self, shape, dtype, generator):
        import torch

        plan = torch.zeros(shape, dtype=torch_dtypes(dtype)[0])
        plan.view(-1)[:1] = 2**31 - 1
        return plan

    def contains(self, tensor, dtype):
        plan = self.sample(tensor.shape, dtype, None)
        return bool(tensor.equal(plan.to(tensor.device)))


class SharedPageRowsDistribution(Distribution):
    """A paged table: integers in [lo, hi] (a row's columns past its length are stale and
    unread, so they may repeat). Drawn as runs of ``group`` copies of one row (speculative
    decoding's draft tokens of a request share its page-table row), each run the first
    entries of a random permutation, so distinct along the last dim; the last run may be
    shorter."""

    kind: Literal["shared_page_rows"] = "shared_page_rows"
    lo: str | int
    hi: str | int
    group: int = 1
    expr_fields = ("lo", "hi")

    def accepts_dtype(self, dtype):
        return dtype == DType.INT32

    def sample(self, shape, dtype, generator):
        import torch

        rows, n = shape[0], math.prod(shape[1:])
        span = self.hi - self.lo + 1
        if n > span:
            raise ValueError(f"{n} distinct values a row from [{self.lo}, {self.hi}]")
        out = torch.empty((rows, n), dtype=torch.int64)
        for start in range(0, rows, self.group):
            row = torch.randperm(span, generator=generator)[:n] + self.lo
            out[start : start + self.group] = row
        return out.reshape(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        return bool(((tensor >= self.lo) & (tensor <= self.hi)).all())


class LeadingFiniteDistribution(Distribution):
    """Any finite value in the first ``filled`` entries along ``dim``, zeros in the rest: a
    tensor padded for a kernel that takes a multiple of entries (query heads padded to 8).
    Drawn as FiniteDistribution's cast float, the padding zeroed."""

    kind: Literal["leading_finite"] = "leading_finite"
    filled: str | int
    dim: int
    expr_fields = ("filled",)

    def accepts_dtype(self, dtype):
        traits = DTYPE_TRAITS[dtype]
        return not traits.is_integral and traits.decoding["kind"] == "cast"

    def sample(self, shape, dtype, generator):
        size = shape[self.dim]
        if not 0 <= self.filled <= size:
            raise ValueError(f"{self.filled} filled entries of {size}")
        values = FiniteDistribution().sample(shape, dtype, generator)
        values.narrow(self.dim, self.filled, size - self.filled).zero_()
        return values

    def contains(self, tensor, dtype):
        size = tensor.shape[self.dim]
        if not 0 <= self.filled <= size:
            return False
        decoded = to_float32(tensor, dtype)
        padding = decoded.narrow(self.dim, self.filled, size - self.filled)
        return bool(decoded.isfinite().all() & (padding == 0).all())


class DrawnIntRangeDistribution(Distribution):
    """Integers in [lo, hi]; drawn uniformly in [draw_lo, draw_hi], the part of the range a
    benchmark times (a context's long rows, where every length up to the table's is valid)."""

    kind: Literal["drawn_int_range"] = "drawn_int_range"
    lo: str | int
    hi: str | int
    draw_lo: str | int
    draw_hi: str | int
    expr_fields = ("lo", "hi", "draw_lo", "draw_hi")

    def accepts_dtype(self, dtype):
        return IntRangeDistribution(lo=self.lo, hi=self.hi).accepts_dtype(dtype)

    def sample(self, shape, dtype, generator):
        import torch

        if not self.lo <= self.draw_lo <= self.draw_hi <= self.hi:
            raise ValueError(
                f"the drawn range [{self.draw_lo}, {self.draw_hi}] is not in [{self.lo}, {self.hi}]"
            )
        drawn = torch.randint(self.draw_lo, self.draw_hi + 1, shape, generator=generator)
        return drawn.to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        return bool(((tensor >= self.lo) & (tensor <= self.hi)).all())


class PackedRequestRowsDistribution(Distribution):
    """One field of a packed prefill batch's rows, the new tokens of requests whose
    compressed keys (one per ``ratio`` tokens) lie packed in request order among ``keys``:
    ``row_starts`` a row's request's first key, ``row_ends`` the end of the keys its position
    completes, ``positions`` its token's index in its sequence, ``seq_lens`` its sequence's
    length. Any value of the field's range: starts and ends in [0, keys], positions below
    and lengths up to ``ratio * keys + ratio - 1``. Drawn the same for every field of a
    shape, without the generator, so the tensors of a call agree: a new prompt of rows // 8
    tokens, then the last tokens of a sequence holding the other keys (rows past its tokens
    are one-token requests)."""

    kind: Literal["packed_request_rows"] = "packed_request_rows"
    field: Literal["row_starts", "row_ends", "positions", "seq_lens"]
    keys: str | int
    ratio: int = 4
    expr_fields = ("keys",)

    def accepts_dtype(self, dtype):
        return dtype in (DType.INT32, DType.INT64)

    def _hi(self) -> int:
        tokens = self.ratio * self.keys + self.ratio - 1
        return {"row_starts": self.keys, "row_ends": self.keys, "positions": tokens - 1, "seq_lens": tokens}[
            self.field
        ]

    def sample(self, shape, dtype, generator):
        import torch

        (rows,) = shape
        ratio = self.ratio
        # a new prompt, when it and the sequence after it each keep a row and the sequence a key
        prompt = rows // 8
        if not prompt or prompt // ratio >= self.keys:
            prompt = 0
        # (rows, keys, sequence length) a request: the prompt, the sequence of the other keys, then the rows that
        # sequence cannot hold as one-token requests, which have no key
        long_keys = self.keys - prompt // ratio
        long_length = ratio * long_keys + ratio - 1
        long_rows = min(rows - prompt, long_length)
        requests = [(prompt, prompt // ratio, prompt), (long_rows, long_keys, long_length)]
        requests += [(1, 0, 1)] * (rows - prompt - long_rows)
        fields, first_key = [], 0
        for new_tokens, request_keys, length in requests:
            positions = torch.arange(length - new_tokens, length)
            ends = first_key + ((positions + 1) // ratio).clamp(max=request_keys)
            fields.append(
                {
                    "row_starts": torch.full_like(positions, first_key),
                    "row_ends": ends,
                    "positions": positions,
                    "seq_lens": torch.full_like(positions, length),
                }[self.field]
            )
            first_key += request_keys
        return torch.cat(fields).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        return bool(((tensor >= 0) & (tensor <= self._hi())).all())


class PrefillBatchDistribution(Distribution):
    """One field of a prefill batch of requests over a KV cache: ``cu_seqlens`` where each
    request's new tokens start, then ``tokens``; ``prefix_lens`` its tokens cached before them;
    ``seq_lens`` the two summed. Any batch whose sequences hold at most ``context`` tokens, each
    request one new token or more. Drawn the same for every field of a shape, without the
    generator, so the tensors of a call agree: the tokens split evenly among the requests (the
    first ones a token more), the first request a chunk of a ``context``-token sequence (its
    prefix cached), the others new prompts."""

    kind: Literal["prefill_batch"] = "prefill_batch"
    field: Literal["cu_seqlens", "seq_lens", "prefix_lens"]
    tokens: str | int
    context: str | int
    expr_fields = ("tokens", "context")

    def accepts_dtype(self, dtype):
        return dtype in (DType.INT32, DType.INT64)

    def sample(self, shape, dtype, generator):
        import torch

        batch = shape[-1] - 1 if self.field == "cu_seqlens" else shape[-1]
        tokens, context = self.tokens, self.context
        if not 1 <= batch <= tokens or -(-tokens // batch) > context:
            raise ValueError(f"a {context}-token context cannot hold {tokens} new tokens of {batch} requests")
        new = torch.full((batch,), tokens // batch)
        new[: tokens % batch] += 1
        prefix = torch.zeros(batch, dtype=torch.int64)
        prefix[0] = context - new[0]
        values = {
            "cu_seqlens": torch.cat((new.new_zeros(1), new.cumsum(0))),
            "seq_lens": prefix + new,
            "prefix_lens": prefix,
        }[self.field]
        return values.expand(shape).to(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        if self.field == "cu_seqlens":
            steps = tensor.diff(dim=-1)
            return bool(
                (tensor[..., 0] == 0).all() & (tensor[..., -1] == self.tokens).all() & (steps >= 1).all()
            )
        lo, hi = (1, self.context) if self.field == "seq_lens" else (0, self.context - 1)
        return bool(((tensor >= lo) & (tensor <= hi)).all())


_PAGE = 64  # KV slots a page (SGLang's --page-size)


class VerifyBatchDistribution(Distribution):
    """One field of a speculative verify (or draft) step over paged requests: ``requests``
    requests of ``steps`` rows each, row t request t // steps's token t % steps.

    ``req_pool_indices`` each request's distinct request slot of ``slots``, ``seq_lens`` its
    context's length (its first row's position), ``positions`` each row's position (one axis, or
    three equal MRoPE axes), ``out_cache_loc`` each row's KV slot, ``req_to_token`` each request
    slot's KV slot per position (pages of 64 consecutive slots of a ``kv_slots`` pool),
    ``cache_slots`` each request slot's state slot, distinct among the requests' and of
    ``cache_slots``, and ``rope_positions`` each request slot's ring of ``ring`` rows: row
    p % ring the last position p before its context's end, its three axes equal. Any values in
    range: request and state slots, lengths, positions and KV slots of the pools' sizes.
    Drawn the same for every field of a shape, without the generator, so the tensors of a call
    agree: requests whose contexts end at most ``context`` - ``steps`` - 1 tokens in, as many as
    the pool's pages hold, at different 4-token group phases (the phase of a request moves with
    the context's pages: workloads of contexts of 1, 2 and 3 pages past a multiple of 4 cover all
    four), each in pages of its own spread over the pool; request and state slots a fixed
    permutation of the pools'."""

    kind: Literal["verify_batch"] = "verify_batch"
    field: Literal[
        "req_pool_indices",
        "seq_lens",
        "positions",
        "out_cache_loc",
        "req_to_token",
        "cache_slots",
        "rope_positions",
    ]
    requests: str | int
    steps: str | int
    context: str | int
    kv_slots: str | int
    slots: str | int = 8
    cache_slots: str | int = 1
    ring: str | int = 4
    expr_fields = ("requests", "steps", "context", "kv_slots", "slots", "cache_slots", "ring")

    def accepts_dtype(self, dtype):
        return dtype in (DType.INT32, DType.INT64)

    def _span(self) -> int:
        """Positions a request's pages cover: its context, or the pool's share of it."""
        return min(self.context, self.kv_slots // _PAGE // max(self.requests, 1) * _PAGE)

    def _seq_lens(self) -> list[int]:
        phase = (self.context // _PAGE) % 4
        lens = [self._span() - self.steps - 1 - 3 * r - phase for r in range(self.requests)]
        if not lens or lens[-1] < 0:
            raise ValueError(
                f"{self.requests} requests of {self.steps} rows in a {self.context}-token context "
                f"of a {self.kv_slots}-slot pool"
            )
        return lens

    @staticmethod
    def _choose(n: int, k: int, what: str) -> list[int]:
        """``k`` distinct values of ``range(n)``, the first ``k`` of a fixed permutation, 0 last (SGLang's padding
        request takes request slot 0)."""
        import torch

        if n < k:
            raise ValueError(f"{k} requests of {n} {what}")
        order = torch.randperm(n, generator=torch.Generator().manual_seed(n), device="cpu").tolist()
        return sorted(order, key=lambda v: v == 0)[:k]

    def _req_slots(self) -> list[int]:
        return self._choose(self.slots, self.requests, "request slots")

    def _pages(self, device):
        """Each request's pages, in position order: a fixed permutation of the pool's pages (drawn on ``device``,
        the one the call's generator draws on)."""
        import torch

        per = -(-self._span() // _PAGE)
        n = self.kv_slots // _PAGE
        order = torch.randperm(n, generator=torch.Generator(device=device).manual_seed(n), device=device)
        return order[: self.requests * per].reshape(self.requests, per).cpu()

    def sample(self, shape, dtype, generator):
        import torch

        storage_dtype = torch_dtypes(dtype)[0]
        lens, steps = self._seq_lens(), self.steps
        requests = range(self.requests)
        req = self._req_slots()
        if self.field == "req_pool_indices":
            out = torch.tensor(req, device="cpu")
        elif self.field == "seq_lens":
            out = torch.tensor(lens, device="cpu")
        elif self.field == "positions":
            rows = torch.tensor([lens[r] + j for r in requests for j in range(steps)], device="cpu")
            out = rows.expand(shape).clone() if len(shape) == 2 else rows
        elif self.field in ("out_cache_loc", "req_to_token"):
            pages = self._pages("cpu" if generator is None else generator.device)
            positions = torch.arange(self.context, device="cpu").clamp_max(pages.shape[1] * _PAGE - 1)
            slots = pages[:, positions // _PAGE] * _PAGE + positions % _PAGE
            if self.field == "out_cache_loc":
                out = torch.stack([slots[r, lens[r] : lens[r] + steps] for r in requests]).flatten()
            else:
                out = torch.zeros(shape, dtype=torch.int64, device="cpu")
                out[req] = slots
        elif self.field == "cache_slots":
            out = torch.zeros(shape, dtype=torch.int64, device="cpu")
            out[req] = torch.tensor(
                self._choose(self.cache_slots, self.requests, "state slots"), device="cpu"
            )
        else:  # rope_positions
            ring = self.ring
            out = torch.zeros(shape, dtype=torch.int64, device="cpu")
            for r in requests:
                last = lens[r] - 1
                held = torch.tensor([max(last - (last - q) % ring, 0) for q in range(ring)], device="cpu")
                out[req[r] * ring : req[r] * ring + ring] = held[:, None]
        if tuple(out.shape) != tuple(shape):
            raise ValueError(f"{self.field} of shape {tuple(out.shape)}, not {tuple(shape)}")
        # built on the host, returned where the generator draws (the call's device)
        return out.to(storage_dtype).to("cpu" if generator is None else generator.device)

    def contains(self, tensor, dtype):
        """Values in the pools' ranges; the requests' slots also distinct."""
        hi = {
            "req_pool_indices": self.slots - 1,
            "seq_lens": self.context,
            "positions": self.context,
            "out_cache_loc": self.kv_slots - 1,
            "req_to_token": self.kv_slots - 1,
            "cache_slots": self.cache_slots - 1,
            "rope_positions": self.context,
        }[self.field]
        ok = bool(((tensor >= 0) & (tensor <= hi)).all())
        if self.field == "req_pool_indices":
            ok &= tensor.unique().numel() == tensor.numel()
        return ok


class SparsePrefillBatchDistribution(Distribution):
    """One field of a block-sparse prefill batch over paged requests: ``requests`` requests whose
    new rows, ``rows`` in all, lie packed in request order, each query row picking up to its
    ``topk_idx`` width of the ``block``-token key blocks of its request's context.

    ``slot_ids`` each request's row of ``req_to_token``, distinct, of ``slots``; ``cu_seqlens``
    where each request's rows start, then ``rows``; ``prefix_lens`` the tokens each request had
    cached before; ``seq_lens`` its context, prefix and new rows; ``req_to_token`` each request
    row's KV slot per position (pages of 64 consecutive slots of a ``kv_slots`` pool);
    ``topk_idx`` each query row's blocks (one list per KV head, the shape's first dimension), its
    valid entries first, distinct, in any order, then -1. Any values in range. Drawn the same for
    every field of a shape, without the generator, so the tensors of a call agree: the rows split
    evenly (the first requests one more), the last request after a prefix of a quarter of its rows
    and 3 more (no prefix where the context cannot hold it, nor in a ``fresh`` batch, whose
    requests are all new), each request in pages of its own
    spread over the pool; a row picks every block up to its own when they fit, else its own, the
    first and the one before its own, then the best by a score of its request's blocks plus noise
    of the row's own, as an indexer's top-k would, in a shuffled order."""

    kind: Literal["sparse_prefill_batch"] = "sparse_prefill_batch"
    field: Literal["slot_ids", "cu_seqlens", "seq_lens", "prefix_lens", "req_to_token", "topk_idx"]
    requests: str | int
    rows: str | int
    context: str | int
    kv_slots: str | int
    slots: str | int
    block: int = 128
    fresh: bool = False
    expr_fields = ("requests", "rows", "context", "kv_slots", "slots")

    def accepts_dtype(self, dtype):
        return dtype in (DType.INT32, DType.INT64)

    def _lengths(self) -> tuple[list[int], list[int]]:
        """Each request's new rows and prefix."""
        if not 1 <= self.requests <= self.rows:
            raise ValueError(f"{self.rows} rows of {self.requests} requests")
        base, extra = divmod(self.rows, self.requests)
        lengths = [base + (r < extra) for r in range(self.requests)]
        prefix = 0 if self.fresh else max(min(lengths[-1] // 4 + 3, self.context - lengths[-1]), 0)
        prefixes = [0] * (self.requests - 1) + [prefix]
        if max(lengths) > self.context:
            raise ValueError(f"a request of {max(lengths)} rows in a {self.context}-token context")
        return lengths, prefixes

    def _pages(self, contexts: list[int]) -> list:
        """Each request's pages, in position order: the first of a fixed permutation of the pool's."""
        import torch

        per = [-(-c // _PAGE) for c in contexts]
        n = self.kv_slots // _PAGE
        if sum(per) > n:
            raise ValueError(f"contexts of {sum(per)} pages in a pool of {n}")
        order = torch.randperm(n, generator=torch.Generator().manual_seed(n), device="cpu")
        return list(order[: sum(per)].split(per))

    def _topk(self, width: int, lengths: list[int], prefixes: list[int]):
        import torch

        generator = torch.Generator().manual_seed(self.rows * 1009 + self.requests)
        chunks = []
        for length, prefix in zip(lengths, prefixes):
            blocks = -(-(prefix + length) // self.block)
            columns = torch.arange(blocks, device="cpu")
            score = torch.randn(blocks, generator=generator, device="cpu")
            for start in range(0, length, 512):
                own = (
                    torch.arange(prefix + start, prefix + min(start + 512, length), device="cpu")
                    // self.block
                )
                own = own[:, None]
                noisy = score + 0.5 * torch.randn(own.shape[0], blocks, generator=generator, device="cpu")
                noisy = torch.where(columns <= own, noisy, -3e9)
                for priority, picked in (
                    (1e9, columns == own - 1),
                    (2e9, columns == 0),
                    (3e9, columns == own),
                ):
                    noisy = torch.where(picked, priority, noisy)
                top, picked = noisy.topk(min(width, blocks), dim=-1)
                picked = torch.where(top > -1e9, picked, -1)
                order = torch.where(
                    picked >= 0, torch.rand(picked.shape, generator=generator, device="cpu"), 2.0
                ).argsort(-1)
                row = torch.full((own.shape[0], width), -1, dtype=torch.int64, device="cpu")
                row[:, : picked.shape[1]] = picked.gather(-1, order)
                chunks.append(row)
        return torch.cat(chunks)

    def sample(self, shape, dtype, generator):
        import torch

        lengths, prefixes = self._lengths()
        contexts = [p + n for p, n in zip(prefixes, lengths)]
        slots = torch.randperm(self.slots, generator=torch.Generator().manual_seed(self.slots), device="cpu")
        slots = slots[: self.requests]
        if slots.numel() < self.requests:
            raise ValueError(f"{self.requests} requests of {self.slots} request rows")
        if self.field == "slot_ids":
            out = slots
        elif self.field == "cu_seqlens":
            out = torch.tensor([0, *lengths], device="cpu").cumsum(0)
        elif self.field == "seq_lens":
            out = torch.tensor(contexts, device="cpu")
        elif self.field == "prefix_lens":
            out = torch.tensor(prefixes, device="cpu")
        elif self.field == "req_to_token":
            out = torch.zeros(shape, dtype=torch.int64, device="cpu")
            for slot, context, pages in zip(slots.tolist(), contexts, self._pages(contexts)):
                out[slot, :context] = (pages[:, None] * _PAGE + torch.arange(_PAGE, device="cpu")).flatten()[
                    :context
                ]
        else:  # topk_idx
            out = self._topk(shape[-1], lengths, prefixes).expand(shape)
        if tuple(out.shape) != tuple(shape):
            raise ValueError(f"{self.field} of shape {tuple(out.shape)}, not {tuple(shape)}")
        # built on the host, returned where the generator draws (the call's device)
        return out.to(torch_dtypes(dtype)[0]).to("cpu" if generator is None else generator.device)

    def contains(self, tensor, dtype):
        """Values in the pools' ranges; the requests' rows distinct, the offsets rising to ``rows``, a row's
        blocks distinct and before its -1s."""
        if self.field == "cu_seqlens":
            return bool((tensor[0] == 0) & (tensor[-1] == self.rows) & (tensor.diff() > 0).all())
        if self.field == "topk_idx":
            return BlockTopkDistribution(hi=(self.context - 1) // self.block).contains(tensor, dtype)
        lo, hi = {
            "slot_ids": (0, self.slots - 1),
            "seq_lens": (1, self.context),
            "prefix_lens": (0, self.context - 1),
            "req_to_token": (0, self.kv_slots - 1),
        }[self.field]
        ok = bool(((tensor >= lo) & (tensor <= hi)).all())
        if self.field == "slot_ids":
            ok &= tensor.unique().numel() == tensor.numel()
        return ok


# A DeepSeek-V4 fp8 kv cache token, in bytes: payload, codes, scale slot, exponents
_PAYLOAD_BYTES, _CODES, _SCALE_BYTES, _EXPONENTS = 576, 448, 8, 7


def _kv_cache_pages(shape: Sequence[int]) -> tuple[int, int]:
    if tuple(shape[-2:]) != (1, _PAYLOAD_BYTES + _SCALE_BYTES):
        raise ValueError(f"a kv cache of shape {tuple(shape)} is not (..., 1, 584)")
    return math.prod(shape[:-3]), shape[-3]


# Payload pages drawn per pool, then tiled: a prime, so no power-of-two page offset
# lands on a copy, and every slot's scale bytes are drawn afresh anyway.
_DISTINCT_PAGES = 251


class Deepseekv4Fp8KvCacheDistribution(Distribution):
    """Pages of a DeepSeek-V4 fp8 kv cache whose decoded values are all normal. The
    codes and rope values of ``_DISTINCT_PAGES`` pages repeat across the pool; each
    slot's exponent bytes are drawn on their own."""

    kind: Literal["deepseekv4_fp8_kv_cache"] = "deepseekv4_fp8_kv_cache"

    def accepts_dtype(self, dtype):
        return dtype in (DType.UINT8, DType.FLOAT8_E4M3FN)

    def sample(self, shape, dtype, generator):
        import torch

        pages, page_size = _kv_cache_pages(shape)
        distinct = min(pages, _DISTINCT_PAGES)
        values = torch.randn((distinct, page_size, 512), generator=generator)
        codes = values[..., :_CODES].clamp(-448, 448).to(torch.float8_e4m3fn)
        rope = values[..., _CODES:].to(torch.bfloat16)
        payloads = torch.cat((codes.view(torch.uint8), rope.view(torch.uint8)), dim=-1)
        page_bytes = page_size * (_PAYLOAD_BYTES + _SCALE_BYTES)
        payload_bytes = page_size * _PAYLOAD_BYTES
        raw = torch.empty((pages, page_bytes), dtype=torch.uint8)
        tile = payloads.flatten(1)
        for start in range(0, pages, distinct):
            stop = min(start + distinct, pages)
            raw[start:stop, :payload_bytes] = tile[: stop - start]
        slots = raw[:, payload_bytes:].view(pages, page_size, _SCALE_BYTES)
        slots[..., :_EXPONENTS] = torch.randint(
            124,
            128,
            (pages, page_size, _EXPONENTS),
            generator=generator,
            dtype=torch.uint8,
        )
        slots[..., _EXPONENTS:] = 0
        return raw.reshape(shape).view(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        """Exponent bytes in [8, 246] (any code then assembles a normal bfloat16) and
        finite rope values."""
        import torch

        pages, page_size = _kv_cache_pages(tensor.shape)
        raw = tensor.view(torch.uint8).reshape(pages, -1)
        payloads = raw[:, : page_size * _PAYLOAD_BYTES].reshape(pages, page_size, -1)
        slots = raw[:, page_size * _PAYLOAD_BYTES :].reshape(pages, page_size, -1)
        exponents = slots[..., :_EXPONENTS]
        rope = payloads[..., _CODES:].contiguous().view(torch.bfloat16)
        is_normal = ((exponents >= 8) & (exponents <= 246)).all()
        return bool(is_normal & rope.isfinite().all())


# sglang's DSA index-K cache on aiter's preshuffled kernels: a page of 64 keys, their 128 fp8
# values in 16 x 16 tiles (16 keys by 16 dims), then their fp32 scales
_INDEX_PAGE, _INDEX_DIM = 64, 128


def _index_k_pages(shape: Sequence[int]) -> int:
    if len(shape) != 2 or shape[1] != _INDEX_PAGE * (_INDEX_DIM + 4):
        raise ValueError(f"an index-K cache of shape {tuple(shape)} is not (pages, 8448)")
    return shape[0]


class DsaIndexKCacheDistribution(Distribution):
    """Pages of sglang's DSA index-K cache as aiter's preshuffled kernels hold them, values
    finite and each key's scale a power of two, as the indexer's ue8m0 quant makes them.
    """

    kind: Literal["dsa_index_k_cache"] = "dsa_index_k_cache"

    def accepts_dtype(self, dtype):
        return dtype in (DType.UINT8, DType.FLOAT8_E4M3FN)

    def sample(self, shape, dtype, generator):
        import torch

        pages = _index_k_pages(shape)
        values = torch.randn((pages, _INDEX_PAGE, _INDEX_DIM), generator=generator) * 64
        codes = values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        # [page, key // 16, dim // 16, key % 16, dim % 16]
        tiles = codes.reshape(pages, 4, 16, 8, 16).permute(0, 1, 3, 2, 4)
        exponents = torch.randint(117, 128, (pages, _INDEX_PAGE), generator=generator, dtype=torch.int32)
        scales = (exponents << 23).view(torch.uint8)
        raw = torch.cat((tiles.reshape(pages, -1), scales), dim=-1)
        return raw.view(torch_dtypes(dtype)[0])

    def contains(self, tensor, dtype):
        """Scales positive powers of two, values fp8 codes other than NaN."""
        import torch

        _index_k_pages(tensor.shape)
        raw = tensor.view(torch.uint8)
        codes = raw[:, : _INDEX_PAGE * _INDEX_DIM]
        bits = raw[:, _INDEX_PAGE * _INDEX_DIM :].contiguous().view(torch.int32)
        exponents = bits >> 23
        is_power = (bits & 0x7FFFFF == 0) & (exponents > 0) & (exponents < 255)
        return bool(is_power.all() & ((codes & 0x7F) != 0x7F).all())


class Mxfp8NopeRowsDistribution(Distribution):
    """448 E4M3FN codes, fourteen E8M0 bytes, then padding to 512 bytes.

    A row is the NoPE operand of DeepSeek-V4's split-precision CSR prefill.
    Payload patterns repeat over large pools; each row has independent scales.
    """

    kind: Literal["mxfp8_nope_rows"] = "mxfp8_nope_rows"

    def accepts_dtype(self, dtype):
        return dtype == DType.UINT8

    def sample(self, shape, dtype, generator):
        import torch

        if shape[-1] != 512:
            raise ValueError("an MXFP8 NoPE row occupies 512 bytes")
        rows = math.prod(shape[:-1])
        distinct = min(rows, _DISTINCT_PAGES)
        codes = torch.randn((distinct, 448), generator=generator).to(torch.float8_e4m3fn)
        raw = torch.zeros((rows, 512), dtype=torch.uint8)
        for start in range(0, rows, distinct):
            count = min(distinct, rows - start)
            raw[start : start + count, :448] = codes[:count].view(torch.uint8)
        raw[:, 448:462] = torch.randint(124, 128, (rows, 14), generator=generator, dtype=torch.uint8)
        return raw.reshape(shape)

    def contains(self, tensor, dtype):
        if tensor.shape[-1] != 512:
            return False
        raw = tensor.reshape(-1, 512)
        codes, exponents = raw[:, :448], raw[:, 448:462]
        return bool(((codes & 0x7F) != 0x7F).all() & ((exponents >= 8) & (exponents <= 246)).all())


DistributionUnion = Annotated[
    FiniteDistribution
    | LogUniformDistribution
    | IntRangeDistribution
    | CausalTopkDistribution
    | SparseTopkDistribution
    | BlockTopkDistribution
    | VisibleLengthDistribution
    | ExpertMaskDistribution
    | CuSeqlensDistribution
    | BoundedCuSeqlensDistribution
    | LecunNormalDistribution
    | PermutationDistribution
    | TopkStaticPlanDistribution
    | Deepseekv4Fp8KvCacheDistribution
    | Mxfp8NopeRowsDistribution
    | DsaIndexKCacheDistribution
    | SharedPageRowsDistribution
    | LeadingFiniteDistribution
    | DrawnIntRangeDistribution
    | PackedRequestRowsDistribution
    | PrefillBatchDistribution
    | VerifyBatchDistribution
    | SparsePrefillBatchDistribution,
    Field(discriminator="kind"),
]
_DISTRIBUTION_ADAPTER = TypeAdapter(DistributionUnion)


def contains(distribution: Mapping[str, Any], tensor: Tensor, dtype: str) -> bool:
    """Whether every value of ``tensor`` (row-major layout) lies in ``distribution``."""
    return _DISTRIBUTION_ADAPTER.validate_python(distribution).contains(tensor, dtype)
