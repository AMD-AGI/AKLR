# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA layer after its projections on vLLM 0.35.0 (KimiK3DeltaAttention._forward) to AKLR's
kimi_k3_kda_spec_fused: which steps the route hands the op, with what, which go back to vLLM (to its own _forward, its
own eager break), and that a breakable CUDA graph's replay of a step the route took decides again from its own
step."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.kda_spec_fused import api

CALLEE = "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention._forward"
(KDA_FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

HEADS, DIM, WINDOW, CONV_ROWS, SLOTS = 2, 128, 3, 6, 16
CHANNELS = 3 * HEADS * DIM
# a slot's words: its convolution state (CONV_ROWS positions of CHANNELS bf16), then its float32 recurrent states
SLOT_WORDS = CONV_ROWS * CHANNELS + 2 * HEADS * DIM * DIM
PROJ_ROW = CHANNELS + HEADS * DIM + HEADS + 6


def kda_layer():
    """vLLM's KDA module as _forward reads it: its two states views of one pool of SLOTS slots."""
    pool = torch.zeros(SLOTS * SLOT_WORDS, dtype=torch.bfloat16)
    conv = pool.as_strided((SLOTS, CONV_ROWS, CHANNELS), (SLOT_WORDS, CHANNELS, 1))
    recurrent = pool.view(torch.float32).as_strided(
        (SLOTS, HEADS, DIM, DIM), (SLOT_WORDS // 2, DIM * DIM, DIM, 1), CONV_ROWS * CHANNELS // 2
    )
    return SimpleNamespace(
        prefix="model.layers.1.self_attn",
        kv_cache=(conv, recurrent),
        local_num_heads=HEADS,
        head_dim=DIM,
        gate_lower_bound=-5.0,
        conv1d=SimpleNamespace(weight=torch.zeros(CHANNELS, 1, 4)),
        A_log=torch.zeros(HEADS),
        dt_bias=torch.zeros(HEADS * DIM),
        o_norm=SimpleNamespace(weight=torch.ones(DIM, dtype=torch.bfloat16), eps=1e-5),
    )


def spec_step(n_seqs=2, **changes):
    """The metadata of a speculative-only step of n_seqs windows of WINDOW tokens, staged as vLLM's FULL graphs
    stage it (dense [n_seqs, WINDOW] slots)."""
    n = n_seqs * WINDOW
    fields = dict(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=n_seqs,
        spec_sequence_masks=torch.ones(n_seqs, dtype=torch.bool),
        uniform_spec_sequence_length=WINDOW,
        num_actual_tokens=n,
        spec_state_indices_tensor=torch.arange(1, n + 1, dtype=torch.int32).view(n_seqs, WINDOW),
        num_accepted_tokens=torch.ones(n_seqs, dtype=torch.int32),
    )
    return SimpleNamespace(**(fields | changes))


def forward_args(n):
    """_forward's tensors after the projections: q|k|v, beta and the output gate columns of one projection row."""
    proj = torch.zeros(n, PROJ_ROW, dtype=torch.bfloat16)
    mixed_qkv = proj[:, :CHANNELS]
    g2 = proj[:, CHANNELS : CHANNELS + HEADS * DIM].unflatten(-1, (HEADS, DIM))
    beta = proj[:, CHANNELS + HEADS * DIM : CHANNELS + HEADS * DIM + HEADS].unsqueeze(0)
    g1 = torch.zeros(1, n, HEADS, DIM, dtype=torch.bfloat16)
    core_attn_out = torch.empty(1, n, HEADS, DIM, dtype=torch.bfloat16)
    return mixed_qkv, g1, g2, beta, core_attn_out


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's forward context, its eager-break decorator (recording each break's call for a replay, as a breakable
    capture does), its own _forward and the op, as the route imports them."""
    fake = SimpleNamespace(metadata={}, breaks=[], vllm_calls=[], op_calls=[], reason=None)

    def eager_break_during_capture(fn):
        def wrapper(*args):
            fake.breaks.append((fn, args))
            return fn(*args)

        return wrapper

    def op(**operands):
        fake.op_calls.append(operands)
        return fake.reason

    context = types.ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(attn_metadata=fake.metadata)
    breakable = types.ModuleType("vllm.compilation.breakable_cudagraph")
    breakable.eager_break_during_capture = eager_break_during_capture
    for module in (types.ModuleType("vllm"), types.ModuleType("vllm.compilation"), context, breakable):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(api, "original", lambda route: lambda *args: fake.vllm_calls.append(args))
    monkeypatch.setattr(api, "kimi_k3_kda_spec_fused", op)
    return fake


def test_a_uniform_speculative_step_hands_the_op_vllms_tensors(vllm):
    layer = kda_layer()
    vllm.metadata[layer.prefix] = metadata = spec_step()
    mixed_qkv, g1, g2, beta, core_attn_out = args = forward_args(2 * WINDOW)
    assert KDA_FORWARD(layer, *args) is None
    assert vllm.vllm_calls == []
    (operands,) = vllm.op_calls
    states = operands["states"]
    assert states.shape == (SLOTS, SLOT_WORDS // DIM, DIM)
    assert states.data_ptr() == layer.kv_cache[0].data_ptr()
    assert operands["out"].data_ptr() == core_attn_out.data_ptr() and operands["out"].shape == (6, HEADS, DIM)
    assert operands["mixed_qkv"].data_ptr() == mixed_qkv.data_ptr()
    assert (
        operands["out_gate"].data_ptr() == g2.data_ptr()
        and operands["raw_beta"].data_ptr() == beta.data_ptr()
    )
    assert operands["raw_g"].data_ptr() == g1.data_ptr() and operands["conv_weight"].shape == (CHANNELS, 4)
    assert torch.equal(operands["state_indices"], metadata.spec_state_indices_tensor.view(-1))
    assert operands["num_accepted_tokens"].data_ptr() == metadata.num_accepted_tokens.data_ptr()
    assert (operands["storage"], operands["lower_bound"], operands["norm_eps"]) == (
        "strided_rows",
        -5.0,
        1e-5,
    )


@pytest.mark.parametrize(
    "step",
    [
        None,
        spec_step(num_prefills=1),
        spec_step(num_decodes=1),
        spec_step(spec_sequence_masks=None),
        spec_step(uniform_spec_sequence_length=None),
        # token padding: more rows than the windows
        spec_step(num_actual_tokens=2 * WINDOW + 1),
        # windows narrower than the staged slots' rows
        spec_step(spec_state_indices_tensor=torch.arange(1, 9, dtype=torch.int32).view(2, 4)),
    ],
    ids=[
        "no_metadata",
        "prefill",
        "plain_decode",
        "no_speculation",
        "ragged_windows",
        "token_padding",
        "strided",
    ],
)
def test_a_step_that_is_not_the_ops_is_vllms(vllm, step):
    layer = kda_layer()
    if step is not None:
        vllm.metadata[layer.prefix] = step
    assert KDA_FORWARD(layer, *forward_args(2 * WINDOW + 1)) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op_calls == [] and vllm.breaks == []


@pytest.mark.parametrize("change", ["no_gate_lower_bound", "states_of_two_pools"])
def test_a_layer_outside_the_contract_is_vllms(vllm, change):
    layer = kda_layer()
    if change == "no_gate_lower_bound":
        layer.gate_lower_bound = None
    else:
        conv, recurrent = layer.kv_cache
        layer.kv_cache = (conv, recurrent.clone())
    vllm.metadata[layer.prefix] = spec_step()
    assert KDA_FORWARD(layer, *forward_args(2 * WINDOW)) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op_calls == [] and vllm.breaks == []


def test_a_step_the_dispatcher_declines_is_vllms(vllm):
    layer = kda_layer()
    vllm.metadata[layer.prefix] = spec_step()
    vllm.reason = FallbackReason.NO_WORKLOAD
    args = forward_args(2 * WINDOW)
    assert KDA_FORWARD(layer, *args) is None
    assert len(vllm.op_calls) == 1 and vllm.vllm_calls == [(layer, *args)]


def test_a_breakable_graphs_replay_decides_from_its_own_step(vllm):
    """The 336-token PIECEWISE capture of the daily recipe runs a dummy of uniform windows; its replays are other
    steps padded to its tokens. The eager break holds the call's own tensors (vLLM weak-references each), and its
    replay hands a step that is not the op's to vLLM."""
    layer = kda_layer()
    vllm.metadata[layer.prefix] = spec_step()
    args = forward_args(2 * WINDOW)
    KDA_FORWARD(layer, *args)
    ((fn, recorded),) = vllm.breaks
    assert recorded == (layer, *args) and len(vllm.op_calls) == 1
    vllm.metadata[layer.prefix] = spec_step(num_prefills=1)
    fn(*recorded)
    assert len(vllm.op_calls) == 1 and vllm.vllm_calls == [(layer, *args)]
