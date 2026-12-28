# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.attention.kda.baseline import (
    FusedRecurrentKdaBaseline,
    FusedRecurrentKdaPackedDecodeBaseline,
)
from aklr.plugins.aiter.ops.triton.attention.kda.initializer import (
    FusedRecurrentKdaInitializer,
    FusedRecurrentKdaPackedDecodeInitializer,
)
from aklr.plugins.aiter.ops.triton.attention.kda.reference import (
    REAL,
    FusedRecurrentKdaPackedDecodeReference,
    FusedRecurrentKdaReference,
)

STATE = (torch.float32, torch.bfloat16)

batch = Axis(name="batch", description="sequences of n_tokens tokens each; 1 with cu_seqlens")
n_tokens = Axis(name="n_tokens", description="tokens of a sequence, or of all of them with cu_seqlens")
heads = Axis(name="heads", description="heads of q and k")
k_dim = Axis(name="k_dim", description="values of a query or key")
v_heads = Axis(name="v_heads", description="heads of v, a multiple of heads")
v_dim = Axis(name="v_dim", description="values of a value")
beta_values = Axis(name="beta_values", description="write strengths of a token: a head of v's, or a value's")
bias_values = Axis(name="bias_values", description="v_heads * k_dim")

n_slots = Axis(name="n_slots", description="slots of the state")
state_rows = Axis(name="state_rows", description="v_dim, or k_dim where state_v_first is False")
state_columns = Axis(name="state_columns", description="k_dim, or v_dim where state_v_first is False")
out_slots = Axis(name="out_slots", description="slots of state_out")
final_slots = Axis(name="final_slots", description="slots of the state returned")
n_offsets = Axis(name="n_offsets", description="sequences + 1")
index_rows = Axis(name="index_rows", description="rows of ssm_state_indices, one a sequence")
index_columns = Axis(name="index_columns", description="state slots of a sequence, one a token")
accepted_rows = Axis(name="accepted_rows", description="values of num_accepted_tokens, one a sequence")

conv_slots = Axis(name="conv_slots", description="slots of the convolution state")
channels = Axis(name="channels", description="3 * heads * k_dim: q's, k's, then v's")
conv_columns = Axis(name="conv_columns", description="inputs of a channel the convolution state holds")
conv_parts = Axis(name="conv_parts", description="3: q, k and v")
taps = Axis(name="taps", description="taps of the convolution")
part_channels = Axis(name="part_channels", description="heads * k_dim")

n_rows = Axis(name="n_rows", description="sequences, a token each: the rows of g")
row_values = Axis(name="row_values", description="values of a row of mixed_qkv: 3 * heads * k_dim or more")


def _restride(tensor: torch.Tensor, shape: tuple[int, ...], stride: tuple[int, ...]) -> torch.Tensor:
    """The tensor's memory from its first value on, read in that shape; the tensor as it is where its storage
    ends before that.
    """
    try:
        return tensor.as_strided(shape, stride)
    except RuntimeError:
        return tensor


def _keeps_state_out(call: dict[str, Any]) -> bool:
    """Whether the final state goes to state_out, where it is given."""
    return bool(call["output_final_state"]) and not call["inplace_final_state"]


def _state_shape(call: dict[str, Any]) -> tuple[int, ...]:
    """The last two axes of a state."""
    shape = (call["v"].shape[3], call["q"].shape[3])
    return shape if call["state_v_first"] in (None, True) else shape[::-1]


def _has_tokens(call: dict[str, Any]) -> bool:
    """The tokens, their layout and the sequences they are of."""
    batches, tokens, n_heads, _ = call["q"].shape
    value_heads, columns = call["v"].shape[2:]
    rows = [call[name] for name in ("q", "k", "v", "g", "out", "out_gate") if call[name] is not None]
    return (
        n_heads > 0
        and value_heads % n_heads == 0
        and call["beta"].shape[2] in (value_heads, value_heads * columns)
        and all(_is_dense(row, 2) for row in rows)
        and _is_dense(call["beta"], 1)
        and (batches <= 1 or all(row.stride(0) == tokens * row.stride(1) for row in (*rows, call["beta"])))
        and (call["cu_seqlens"] is None or batches == 1)
        and _are_contiguous(call, ("cu_seqlens", "num_accepted_tokens"))
    )


def _has_gate(call: dict[str, Any]) -> bool:
    slope, bias = call["A_log"], call["dt_bias"]
    if call["allow_neg_eigval"] and not call["use_beta_sigmoid_in_kernel"]:
        return False
    if not call["use_gate_in_kernel"]:
        return slope is None and bias is None and call["lower_bound"] is None
    width = call["g"].shape[2] * call["g"].shape[3]
    return (
        slope is not None
        and (bias is None or bias.shape[0] == width)
        and _are_contiguous(call, ("A_log", "dt_bias"))
    )


def _has_states(call: dict[str, Any]) -> bool:
    """Where the states come from and go to."""
    initial, given, indices = (call[name] for name in ("initial_state", "state_out", "ssm_state_indices"))
    inplace = call["inplace_final_state"]
    given = given if _keeps_state_out(call) else None
    if any(state is not None and state.shape[2:] != _state_shape(call) for state in (initial, given)):
        return False
    if not all(state is None or _is_dense(state, 3) for state in (initial, given)):
        return False
    if inplace and initial is None:
        return False
    if call["cache_state_updates"] and (indices is None or not inplace):
        return False
    if given is not None and initial is not None and given.dtype != initial.dtype:
        return False
    if indices is None:
        slots = _count_sequences(call)
        return (
            call["num_accepted_tokens"] is None
            and not call["pad_slot_guard"]
            and (call["cu_seqlens"] is None or initial is None or initial.shape[0] == slots)
        )
    return _is_dense(indices, 1) and (
        not _keeps_state_out(call) or (given is not None and given.shape[0] >= call["q"].shape[:2].numel())
    )


def _has_convolution(call: dict[str, Any]) -> bool:
    """The convolution's shapes. Its state holds a window's past, and with speculative decoding also the
    inputs of a step, any of which may be the last one kept.
    """
    state, weight = call["conv_state"], call["conv_weight"]
    if state is None:
        return True
    if weight is None:
        return False
    width = call["q"].shape[2] * call["q"].shape[3]
    inputs = 1 if call["num_accepted_tokens"] is None else call["ssm_state_indices"].shape[1]
    return (
        (weight.shape[0], weight.shape[2], state.shape[1]) == (3, width, 3 * width)
        and call["v"].shape[2] * call["v"].shape[3] == width
        and state.shape[2] >= weight.shape[1] - 2 + inputs
    )


def _has_norm(call: dict[str, Any]) -> bool:
    return call["out_gate"] is None or (
        call["norm_weight"] is not None and _are_contiguous(call, ("norm_weight",))
    )


def _count_sequences(call: dict[str, Any]) -> int:
    return call["q"].shape[0] if call["cu_seqlens"] is None else call["cu_seqlens"].shape[0] - 1


def _are_contiguous(call: dict[str, Any], names: tuple[str, ...]) -> bool:
    return all(call[name] is None or call[name].is_contiguous() for name in names)


def _is_dense(tensor: torch.Tensor, axes: int) -> bool:
    """Whether the tensor's last axes lie in memory without gaps, in order."""
    expected = 1
    for size, stride in zip(reversed(tensor.shape[-axes:]), reversed(tensor.stride()[-axes:]), strict=True):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


class _KdaDefinition(Definition):
    """Reads the parameters of the gate and the norm and num_accepted_tokens as one axis, a conv_weight of two
    axes as one of three, and of the axes of conv_state past the third the first entry. Each is a view; the
    scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("A_log", "dt_bias", "norm_weight", "num_accepted_tokens"):
            values = call.get(name)
            if isinstance(values, torch.Tensor) and values.is_contiguous():
                call[name] = values.reshape(-1)
        weight, state = call["conv_weight"], call["conv_state"]
        if isinstance(weight, torch.Tensor) and weight.dim() == 2 and weight.shape[0] % 3 == 0:
            call["conv_weight"] = weight.unflatten(0, (3, -1)).transpose(1, 2)
        if isinstance(state, torch.Tensor) and state.dim() > 3:
            call["conv_state"] = _restride(state, state.shape[:3], state.stride()[:3])
        return call


class _RecurrentKdaDefinition(_KdaDefinition):
    """Also reads the two axes of a beta a value has as one, the first values of a cu_seqlens of more axes, a
    flat state index as a column, and of the axes between a table's first and last the first entry. A tensor
    that nothing reads and that the Definition does not have is one without data that it has.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        beta, indices, q = call["beta"], call["ssm_state_indices"], call["q"]
        offsets = call["cu_seqlens"]
        if isinstance(beta, torch.Tensor) and beta.dim() == 4 and _is_dense(beta, 2):
            call["beta"] = beta.flatten(2)
        if isinstance(offsets, torch.Tensor) and offsets.dim() > 1 and offsets.is_contiguous():
            call["cu_seqlens"] = _restride(offsets, offsets.shape[:1], (1,))
        if isinstance(indices, torch.Tensor) and indices.dim() > 2:
            shape, stride = indices.shape, indices.stride()
            call["ssm_state_indices"] = _restride(indices, (shape[0], shape[-1]), (stride[0], stride[-1]))
        flat = isinstance(indices, torch.Tensor) and indices.dim() == 1 and isinstance(q, torch.Tensor)
        if flat and q.shape[:2].numel() == _count_sequences(call):  # a token a sequence
            call["ssm_state_indices"] = indices.unsqueeze(1)
        return call | self._replace_unread(call)

    def _replace_unread(self, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """What stands for the tensors of a call that its switches leave unread, where they are of another
        shape or dtype than the Definition has.
        """
        q, v = call["q"], call["v"]
        if not all(isinstance(tensor, torch.Tensor) and tensor.dim() == 4 for tensor in (q, v)):
            return {}
        shapes: dict[str, tuple[int, ...]] = {}
        given, norm, weight = (call[name] for name in ("state_out", "norm_weight", "conv_weight"))
        if not _keeps_state_out(call) and isinstance(given, torch.Tensor):
            state = (v.shape[2], *_state_shape(call))
            shapes["state_out"] = given.shape if given.shape[1:] == state else (1, *state)
        if call["out_gate"] is None and isinstance(norm, torch.Tensor):
            shapes["norm_weight"] = v.shape[3:]
        if call["conv_state"] is None and isinstance(weight, torch.Tensor):
            shapes["conv_weight"] = weight.shape if weight.dim() == 3 else (3, 1, q.shape[2:].numel())
        replaced = {}
        for name, shape in shapes.items():
            tensor, arg = call[name], self.inputs[name]
            known = isinstance(arg, Tensor) and tensor.dtype in arg.dtypes
            if tensor.shape != shape or not known:
                dtype = tensor.dtype if known else torch.float32
                replaced[name] = torch.empty(shape, dtype=dtype, device="meta")
        return replaced


class _PackedDecodeDefinition(_KdaDefinition):
    """Also reads as many rows as g has, a stride apart, of the others: of mixed_qkv the values that lie next
    to each other from a row's start, of a table of state indices the first one. The axes of a beta a value
    has are read as one.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        gate = call["g"]
        if not isinstance(gate, torch.Tensor) or gate.dim() != 3:
            return call
        rows, values = gate.shape[0], 3 * gate.shape[1:].numel()
        for name in ("beta", "out_gate", "out"):
            tensor = call[name]
            if isinstance(tensor, torch.Tensor) and tensor.dim() > 0 and tensor.shape[0] != rows:
                call[name] = _restride(tensor, (rows, *tensor.shape[1:]), tensor.stride())
        mixed, beta, indices = call["mixed_qkv"], call["beta"], call["ssm_state_indices"]
        if isinstance(mixed, torch.Tensor) and mixed.dim() > 0:
            plain = mixed.dim() == 2 and mixed.shape[0] == rows and mixed.shape[1] >= values
            if not plain or mixed.stride(1) != 1:
                call["mixed_qkv"] = _restride(mixed, (rows, values), (mixed.stride(0), 1))
        if isinstance(beta, torch.Tensor) and beta.dim() == 3 and _is_dense(beta, 2):
            call["beta"] = beta.flatten(1)
        if isinstance(indices, torch.Tensor) and indices.dim() > 0 and _is_dense(indices, 1):
            step = indices.stride(0) if indices.dim() > 1 else 1
            if indices.shape != (rows,):
                call["ssm_state_indices"] = _restride(indices, (rows,), (step,))
        return call


@aiter_op(
    target="fused_recurrent_kda",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/triton/attention/kda.py",
)
class FusedRecurrentKda(Operator):
    """aiter's Kimi Delta Attention, token by token."""

    name = "aiter.fused_recurrent_kda@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _RecurrentKdaDefinition(
        description=(
            "Per sequence and head of v, over its tokens: S = S * a, S += beta * (v - S @ k) outer k, o = S @"
            " (q * scale), S being [v_dim, k_dim] and from the sequence's slot of initial_state, or zeros."
            " Before it, by its switches: with conv_state, q, k and v are the silu of a causal depthwise"
            " convolution of theirs, its state left with the last inputs; q and k are over their norms; a is"
            " exp(g), or with the gate exp(-exp(A_log) * softplus(g + dt_bias)), with a lower_bound"
            " exp(lower_bound * sigmoid(exp(A_log) * (g + dt_bias))); beta is its sigmoid, times 2 for"
            " negative eigenvalues. After it, with out_gate, o is over its root mean square, times"
            " norm_weight and the sigmoid of out_gate. With ssm_state_indices S is stored after every token"
            " t, in slot ssm_state_indices[s, t] or row t of state_out, else after the last, in slot s."
            " Returns o, which is out where it is given, and the final state: initial_state, state_out or a"
            " new tensor. A kernel gets the tensors with the axes and dtypes the caller passed them with, and"
            " may get ones that it is not to read, of any shape and dtype: state_out where no final state"
            " goes there, norm_weight without out_gate and conv_weight without conv_state"
        ),
        inputs={
            "q": Tensor(shape=(batch, n_tokens, heads, k_dim), dtypes=REAL, description="queries"),
            "k": Tensor(shape=(batch, n_tokens, heads, k_dim), dtypes=REAL, description="keys"),
            "v": Tensor(shape=(batch, n_tokens, v_heads, v_dim), dtypes=REAL, description="values"),
            "g": Tensor(
                shape=(batch, n_tokens, v_heads, k_dim), dtypes=REAL, description="log of the decay, or raw"
            ),
            "beta": Tensor(
                shape=(batch, n_tokens, beta_values),
                dtypes=REAL,
                description="write strength of each head, or of each value of a head",
            ),
            "A_log": Tensor(
                shape=(v_heads,), dtypes=REAL, description="log slope of the gate", optional=True
            ),
            "dt_bias": Tensor(
                shape=(bias_values,), dtypes=REAL, description="added to g in the gate", optional=True
            ),
            "initial_state": Tensor(
                shape=(n_slots, v_heads, state_rows, state_columns),
                dtypes=STATE,
                description="the states S; written with inplace_final_state",
                optional=True,
                mutable=True,
            ),
            "scale": Scalar(
                type=float, description="factor of q; None is k_dim ** -0.5", optional=True, default=None
            ),
            "output_final_state": Scalar(
                type=bool, description="whether the final state is returned", optional=True, default=True
            ),
            "inplace_final_state": Scalar(
                type=bool, description="whether initial_state takes it", optional=True, default=True
            ),
            "state_v_first": Scalar(
                type=bool,
                description="whether a state is [v_dim, k_dim], as None says too, or [k_dim, v_dim]",
                optional=True,
                default=None,
            ),
            "cu_seqlens": Tensor(
                shape=(n_offsets,),
                dtypes=REAL,
                description="sequence s is tokens cu_seqlens[s]:cu_seqlens[s + 1]; None is a sequence a"
                " batch",
                optional=True,
            ),
            "ssm_state_indices": Tensor(
                shape=(index_rows, index_columns),
                dtypes=REAL,
                description="the slot each token's state goes to; the first is also the one a sequence"
                " starts from. None is slot s for sequence s",
                optional=True,
            ),
            "num_accepted_tokens": Tensor(
                shape=(accepted_rows,),
                dtypes=REAL,
                description="speculative decoding: how many tokens of the last step each sequence keeps. It"
                " starts from the slot of the last of them, and the convolution from as many inputs on",
                optional=True,
            ),
            "use_qk_l2norm_in_kernel": Scalar(
                type=bool, description="whether q and k are normalized", optional=True, default=False
            ),
            "use_gate_in_kernel": Scalar(
                type=bool, description="whether g goes through the gate", optional=True, default=False
            ),
            "use_beta_sigmoid_in_kernel": Scalar(
                type=bool, description="whether beta goes through a sigmoid", optional=True, default=False
            ),
            "allow_neg_eigval": Scalar(
                type=bool, description="whether that is times 2", optional=True, default=False
            ),
            "lower_bound": Scalar(
                type=float, description="bound of the log of the decay", optional=True, default=None
            ),
            "out": Tensor(
                shape=(batch, n_tokens, v_heads, v_dim),
                dtypes=REAL,
                description="where o goes; None is a new tensor of v's dtype",
                optional=True,
                mutable=True,
            ),
            "state_out": Tensor(
                shape=(out_slots, v_heads, state_rows, state_columns),
                dtypes=STATE,
                description="where the final state goes without inplace_final_state",
                optional=True,
                mutable=True,
            ),
            "cache_state_updates": Scalar(
                type=bool,
                description="whether only a sequence's first token stores its state, and each later one, in"
                " its slot, the decay, key and error that update it. How a slot holds them is the kernel's"
                " own, so there is no reference with it: a workload writes false",
                optional=True,
                default=False,
            ),
            "pad_slot_guard": Scalar(
                type=bool,
                description="whether a slot of 0 or less is padding: a sequence that starts from one has"
                " zeros for its output and changes no state",
                optional=True,
                default=False,
            ),
            # an object of the caller's; int because torch.compile takes only types of torch's schemas
            "config": Scalar(
                type=int,
                description="how aiter's kernel is tuned; it does not set the result",
                optional=True,
                default=None,
            ),
            "conv_state": Tensor(
                shape=(conv_slots, channels, conv_columns),
                dtypes=REAL,
                description="the last inputs of each channel, oldest first; read and written",
                optional=True,
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(conv_parts, taps, part_channels),
                dtypes=REAL,
                description="taps of each channel, the oldest input's first",
                optional=True,
            ),
            "out_gate": Tensor(
                shape=(batch, n_tokens, v_heads, v_dim),
                dtypes=REAL,
                description="gate of the output, before its sigmoid",
                optional=True,
            ),
            "norm_weight": Tensor(
                shape=(v_dim,), dtypes=REAL, description="weight of the output's norm", optional=True
            ),
            "norm_eps": Scalar(
                type=float, description="added to the mean square", optional=True, default=1e-5
            ),
        },
        outputs={
            "out": Tensor(
                shape=(batch, n_tokens, v_heads, v_dim), dtypes=REAL, description="o", mutable=True
            ),
            "final_state": Tensor(
                shape=(final_slots, v_heads, state_rows, state_columns),
                dtypes=STATE,
                description="the states after; None with neither output_final_state nor inplace_final_state",
                optional=True,
                mutable=True,
            ),
        },
    )
    reference = FusedRecurrentKdaReference
    baseline = FusedRecurrentKdaBaseline
    initializer = FusedRecurrentKdaInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # a dict is not hashable; kept, as a workload tells one from None
        return super().fingerprint(call | {"config": repr(call["config"])})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the shapes and layouts agree as aiter asks, and what a switch
        needs is given.
        """
        return (
            super().supports(call)
            and _has_tokens(call)
            and _has_gate(call)
            and _has_states(call)
            and _has_convolution(call)
            and _has_norm(call)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """final_state is among them where there is one."""
        given, initial = call["v"] if call["out"] is None else call["out"], call["initial_state"]
        outputs = {"out": torch.empty(given.shape, dtype=given.dtype, device="meta")}
        final = initial if call["inplace_final_state"] else call["state_out"]
        if final is not None and (call["inplace_final_state"] or call["output_final_state"]):
            outputs["final_state"] = torch.empty(final.shape, dtype=final.dtype, device="meta")
        elif call["output_final_state"]:
            shape = (_count_sequences(call), call["v"].shape[2], *_state_shape(call))
            dtype = torch.float32 if initial is None else initial.dtype
            outputs["final_state"] = torch.empty(shape, dtype=dtype, device="meta")
        return outputs


@aiter_op(
    target="fused_recurrent_kda_packed_decode",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/triton/attention/kda.py",
)
class FusedRecurrentKdaPackedDecode(Operator):
    """aiter's Kimi Delta Attention of a decode step, q, k and v in one row."""

    name = "aiter.fused_recurrent_kda_packed_decode@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _PackedDecodeDefinition(
        description=(
            "A token of Kimi Delta Attention per sequence, all of it in one kernel. q, k and v are the silu"
            " of a causal depthwise convolution of a row of mixed_qkv, q and k then over their norms; S = S"
            " * a, S += sigmoid(beta) * (v - S @ k) outer k, o = S @ q * k_dim ** -0.5, S the sequence's"
            " slot of initial_state, a being exp(-exp(A_log) * softplus(g + dt_bias)), or with a lower_bound"
            " exp(lower_bound * sigmoid(exp(A_log) * (g + dt_bias))). out is o over its root mean square,"
            " times norm_weight and the sigmoid of out_gate. S and the last inputs of the convolution are"
            " stored back. A sequence whose slot is 0 or less is padding: zeros, and no state changed."
            " Returns out. A kernel gets the tensors with the axes and dtypes the caller passed them with."
            " The sequences are the rows of g: of mixed_qkv, beta, ssm_state_indices, out_gate and out as"
            " many rows are read or written, a stride apart, whatever their first axis says"
        ),
        inputs={
            "mixed_qkv": Tensor(
                shape=(n_rows, row_values),
                dtypes=REAL,
                description="q, then k, then v, before convolution: 3 * heads * k_dim values next to each"
                " other in memory from each row's start, whatever the axes and strides past the first",
            ),
            "g": Tensor(shape=(n_rows, heads, k_dim), dtypes=REAL, description="the gate, raw"),
            "beta": Tensor(
                shape=(n_rows, beta_values),
                dtypes=REAL,
                description="write strength of each head, or of each value of a head, raw",
            ),
            "A_log": Tensor(shape=(heads,), dtypes=REAL, description="log slope of the gate"),
            "dt_bias": Tensor(
                shape=(bias_values,), dtypes=REAL, description="added to g in the gate", optional=True
            ),
            "lower_bound": Scalar(
                type=float, description="bound of the log of the decay", optional=True, default=None
            ),
            "initial_state": Tensor(
                shape=(n_slots, heads, k_dim, k_dim),
                dtypes=STATE,
                description="the states S, [v, k]; read and written",
                mutable=True,
            ),
            "ssm_state_indices": Tensor(
                shape=(n_rows,),
                dtypes=REAL,
                description="slot of each sequence, in both states; of a table of them, its first column",
            ),
            "conv_state": Tensor(
                shape=(conv_slots, channels, conv_columns),
                dtypes=REAL,
                description="the last inputs of each channel, oldest first; read and written",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(conv_parts, taps, part_channels),
                dtypes=REAL,
                description="taps of each channel, the oldest input's first",
            ),
            "out_gate": Tensor(
                shape=(n_rows, heads, k_dim),
                dtypes=REAL,
                description="gate of the output, before its sigmoid",
            ),
            "norm_weight": Tensor(shape=(k_dim,), dtypes=REAL, description="weight of the output's norm"),
            "norm_eps": Scalar(type=float, description="added to the mean square"),
            "out": Tensor(
                shape=(n_rows, heads, k_dim), dtypes=REAL, description="the output, written", mutable=True
            ),
            # an object of the caller's; int because torch.compile takes only types of torch's schemas
            "config": Scalar(
                type=int,
                description="how aiter's kernel is tuned; it does not set the result",
                optional=True,
                default=None,
            ),
        },
        outputs={"out": Tensor(shape=(n_rows, heads, k_dim), dtypes=REAL, description="out", mutable=True)},
    )
    reference = FusedRecurrentKdaPackedDecodeReference
    baseline = FusedRecurrentKdaPackedDecodeBaseline
    initializer = FusedRecurrentKdaPackedDecodeInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # a dict is not hashable; kept, as a workload tells one from None
        return super().fingerprint(call | {"config": repr(call["config"])})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the shapes and layouts agree as aiter asks."""
        if not super().supports(call):
            return False
        _, n_heads, columns = call["g"].shape
        bias, weight, state = call["dt_bias"], call["conv_weight"], call["conv_state"]
        width = n_heads * columns
        return (
            call["mixed_qkv"].shape[1] >= 3 * width
            and call["beta"].shape[1] in (n_heads, width)
            and (bias is None or bias.shape[0] == width)
            and (weight.shape[0], weight.shape[2], state.shape[1]) == (3, width, 3 * width)
            and state.shape[2] >= weight.shape[1] - 1
            and _is_dense(call["beta"], 1)
            and all(_is_dense(call[name], 2) for name in ("g", "out_gate", "out"))
            and _is_dense(call["initial_state"], 3)
            and _are_contiguous(call, ("A_log", "dt_bias", "norm_weight"))
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty(call["out"].shape, dtype=call["out"].dtype, device="meta")}
