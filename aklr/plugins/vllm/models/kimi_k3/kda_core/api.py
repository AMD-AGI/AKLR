# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.kda_core.contract import KIMI_K3_KDA_CORE, MAX_VERIFY
from aklr.plugins.vllm.models.kimi_k3.layer_post.api import pooled_states

__all__ = ["kimi_k3_kda_core"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# the op's answer for a step's Point (None: it serves), by (device, rows, requests, window, heads, a slot's rows):
# asked before the in-projection runs, on a stand-in for its rows, so that a declined step runs it once (vLLM's own
# path runs it). The answers the layer's own tensors give (_UNKEPT: their strides and addresses, OUT_OF_CONTRACT) or
# a capture gives (NOT_WARMED) are not kept: another layer, or a later call, is asked again
_SERVES: dict[tuple, FallbackReason | None] = {}
_UNKEPT = (FallbackReason.OUT_OF_CONTRACT, FallbackReason.NOT_WARMED)
_TAPS = 4  # Kimi-K3's short_conv_kernel_size: the contract's width
# the kernel reads a slot's states 16 bytes at a time and takes the slots' pitch, in bf16 words, as an int32
_SLOT_ALIGN, _MAX_PITCH = 16, 2**31 - 1


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr kda_core route falls back: %s", reason)


@api(KIMI_K3_KDA_CORE)
def kimi_k3_kda_core(
    projected,
    fb_weight,
    conv_weight,
    states,  # the requests' convolution inputs and the tokens' recurrent states written in place
    a_log,
    dt_bias,
    onorm_weight,
    state_indices,
    num_accepted_tokens,
    storage="row_major",
    eps=1e-5,
    lower_bound=-5.0,
    core=None,
): ...


@functools.cache
def _kda_class() -> type:
    from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention

    return KimiK3DeltaAttention


def _rows(hidden_states) -> int:
    """Rows of the attention input: a tensor, or vLLM's QuantizedActivation (fp8 rows, scales, original shape)."""
    shape = getattr(hidden_states, "orig_shape", None)
    return int(shape[0] if shape is not None else hidden_states.shape[0])


def _verify_step(attn, n_tokens):
    """(metadata, requests, window) of a pure speculative verify step of uniform windows on aiter's fused decode,
    every row a window's (vLLM's GDN metadata), else the reason it is not one."""
    from vllm import envs
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    m = metadata.get(attn.prefix) if isinstance(metadata, dict) else None
    if m is None:
        return "no KDA metadata"
    if m.num_prefills or m.num_decodes or not m.num_spec_decodes or m.spec_sequence_masks is None:
        return f"not a pure verify step ({m.num_prefills} prefills, {m.num_decodes} decodes)"
    slots, accepted, n_seqs = m.spec_state_indices_tensor, m.num_accepted_tokens, m.num_spec_decodes
    if slots is None or slots.dim() != 2 or accepted is None or accepted.dim() != 1:
        return "no window slots or accepted counts"
    window = slots.shape[1]
    recurrent = attn.kv_cache[1]
    checks = (
        ("aiter's fused decode off", not attn.use_aiter_decode),
        # vLLM 0.35.0 runs its own Triton path instead where aiter cannot address the states' slots: their pitch is
        # no whole number of rows (the packed DSA block row) and aiter does not declare supports_unaligned_state_stride
        (
            "aiter's fused decode skipped for the states' pitch",
            not getattr(attn, "aiter_supports_strided_state", False)
            and recurrent.stride(0) % recurrent.shape[-1] != 0,
        ),
        ("slot dtypes", (slots.dtype, accepted.dtype) != (torch.int32,) * 2),
        (
            "fewer slot rows or accepted counts than requests",
            slots.shape[0] < n_seqs or accepted.shape[0] < n_seqs,
        ),
        ("slot rows not dense", slots.stride(1) != 1),
        ("window", not 1 <= window <= MAX_VERIFY),
        ("windows not uniform", getattr(m, "uniform_spec_sequence_length", window) != window),
        ("rows not the windows'", n_tokens != n_seqs * window or m.num_actual_tokens != n_tokens),
        ("breakable graphs", bool(getattr(envs, "VLLM_USE_BREAKABLE_CUDAGRAPH", False))),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        return (f"out of contract ({', '.join(failed)}): {n_tokens} rows, {n_seqs} requests, slots "
                f"{tuple(slots.shape)}/{slots.stride()} {slots.dtype}")  # fmt: skip
    return m, n_seqs, window


def _layer(attn, window):
    """The layer's state pool as the op takes it (``pooled_states``), else why its weights or caches are outside
    the contract as vLLM holds them."""
    heads, dim = attn.local_num_heads, attn.head_dim
    width = heads * dim
    conv_weight, f_b, norm = attn.conv1d.weight, attn.f_b_proj, attn.o_norm
    checks = (
        ("head_dim", dim != 128),
        ("conv width", attn.conv_size != _TAPS or conv_weight.shape != (3 * width, 1, _TAPS)),
        ("conv weight", conv_weight.dtype != torch.float32 or not conv_weight.is_contiguous()),
        ("biases", attn.conv1d.bias is not None or getattr(f_b, "bias", None) is not None),
        ("f_b weight", f_b.weight.dtype != torch.bfloat16 or f_b.weight.shape != (width, dim)
         or not f_b.weight.is_contiguous()),
        ("lower bound", attn.gate_lower_bound is None),
        ("A_log, dt_bias", attn.A_log.shape != (heads,) or attn.A_log.dtype != torch.float32
         or attn.dt_bias.numel() != width or attn.dt_bias.dtype != torch.float32 or not attn.dt_bias.is_contiguous()),
        ("o_norm", getattr(norm, "activation", "sigmoid") != "sigmoid" or getattr(norm, "bias", None) is not None
         or norm.weight.dtype != torch.bfloat16 or norm.weight.shape != (dim,)),
    )  # fmt: skip
    failed = [name for name, bad in checks if bad]
    if failed:
        return f"layer out of contract ({', '.join(failed)})"
    states = pooled_states(*attn.kv_cache)
    if isinstance(states, str):
        return states
    if states.shape[1] != heads * (3 * (window + 2) + 2 * dim):
        return f"a slot of {states.shape[1]} rows: not a convolution state of {window + 2} inputs and {heads} heads"
    pitch = states.stride(0)
    if pitch * states.element_size() % _SLOT_ALIGN or pitch > _MAX_PITCH:
        return (f"slots {pitch} bf16 words apart: the kernel takes slots {_SLOT_ALIGN} bytes aligned, fewer than "
                "2**31 words apart")  # fmt: skip
    return states


def _dense(indices):
    """indices as a dense tensor: itself, a fresh copy outside a graph capture, None inside one (vLLM's graphs pass
    dense ones; its eager steps view a column block of the block table)."""
    if indices.is_contiguous():
        return indices
    if torch.cuda.is_current_stream_capturing():
        return None
    return torch.empty_like(indices, memory_format=torch.contiguous_format).copy_(indices)


def _op_args(attn, projected, states, slots, accepted):
    """The op's operands: the in-projection's rows, the layer's weights and its state pool as kda.py holds them."""
    return dict(
        projected=projected,
        fb_weight=attn.f_b_proj.weight,
        conv_weight=attn.conv1d.weight.view(-1, _TAPS),
        states=states,
        a_log=attn.A_log,
        dt_bias=attn.dt_bias.view(attn.local_num_heads, attn.head_dim),
        onorm_weight=attn.o_norm.weight,
        state_indices=slots,
        num_accepted_tokens=accepted,
        storage="strided_rows",
        eps=float(attn.o_norm.eps),
        lower_bound=float(attn.gate_lower_bound),
    )


def _proj_width(attn) -> int:
    """Columns of the in-projection's rows: q, k, v and g, f_a, beta, then vLLM's padding to 16."""
    return (
        4 * attn.local_num_heads * attn.head_dim + attn.head_dim + attn.local_num_heads + attn.in_proj_padding
    )


def _serve_reason(attn, states, n_tokens, n_seqs, window, slots, accepted) -> FallbackReason | None:
    """None if the op serves this step's shape, else its reason: asked on a stand-in for the in-projection's rows,
    once a Point where the answer is the Point's (the dtypes are the route's checks')."""
    device = attn.A_log.device
    key = (device, n_tokens, n_seqs, window, attn.local_num_heads, states.shape[1])
    if key in _SERVES:
        return _SERVES[key]
    dtype = attn.f_b_proj.weight.dtype  # the model's: the in-projection's rows and the output are
    stand_in = torch.empty((n_tokens, _proj_width(attn)), dtype=dtype, device=device)
    core = torch.empty((n_tokens, attn.local_num_heads * attn.head_dim), dtype=dtype, device=device)
    reason = kimi_k3_kda_core.fallback_reason(**_op_args(attn, stand_in, states, slots, accepted), core=core)
    if reason not in _UNKEPT:
        _SERVES[key] = reason
    return reason


@vllm_route(
    # the decoder layer calls the attention module (``_run_self_attn``), and kimi_k3_layer_post's steps call it
    # with o_proj handing its input back (``_to_o_proj``): the hook's check of the caller passes on ``forward(`` in
    # ``KimiDecoderLayer.forward``'s source, as latent_moe_front's route on ``KimiMoE.forward`` does
    "vllm.models.kimi_k3.amd.linear.KimiDecoderLayer.forward",
    "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention.forward",
    versions=("0.35.0", "0.36.0"),
)
def _forward(self, hidden_states, positions):
    """A KDA layer's attention in a pure speculative verify step: vLLM's in-projection, then the op in place of
    f_b's GEMM (and its copy of f_a) and aiter's fused convolution, recurrence and gated norm, then vLLM's o_proj
    (its GEMM and all-reduce). Every other call (prefills, mixed and plain decode steps, ragged windows, a layer or
    cache outside the contract, a shape the op does not serve) goes back to vLLM before anything runs; one the op
    declines after the in-projection (it said it would serve) goes back too, and vLLM runs the in-projection
    again."""
    if not isinstance(self, _kda_class()):
        return FallbackReason.OUT_OF_CONTRACT
    attn = self
    n_tokens = _rows(hidden_states)
    step = _verify_step(attn, n_tokens)
    if isinstance(step, str):
        _once(step)
        return FallbackReason.OUT_OF_CONTRACT
    m, n_seqs, window = step
    states = _layer(attn, window)
    if isinstance(states, str):
        _once(states)
        return FallbackReason.OUT_OF_CONTRACT
    slots = _dense(m.spec_state_indices_tensor[:n_seqs])
    accepted = _dense(m.num_accepted_tokens[:n_seqs])
    if slots is None or accepted is None:
        _once("strided window slots or accepted counts inside a graph capture")
        return FallbackReason.OUT_OF_CONTRACT
    slots = slots.view(-1)
    if (reason := _serve_reason(attn, states, n_tokens, n_seqs, window, slots, accepted)) is not None:
        _once(f"{reason.value}: {n_seqs} requests of {window}")
        return reason
    if "entered" not in _SEEN:
        _SEEN.add("entered")
        _LOGGER.warning("aklr kda_core route reached")
    proj = attn.in_proj_qkvgfab(hidden_states)[0]
    core = torch.empty((n_tokens, attn.local_num_heads * attn.head_dim), dtype=proj.dtype, device=proj.device)
    result = kimi_k3_kda_core(**_op_args(attn, proj, states, slots, accepted), core=core)
    if isinstance(result, FallbackReason):
        _once(f"{result.value} after the in-projection: {n_seqs} requests of {window}, rows {tuple(proj.shape)}/"
              f"{proj.stride()} {proj.dtype}")  # fmt: skip
        return result
    return attn.o_proj(result)[0]
