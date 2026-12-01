# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of Kimi-K3's KDA prefill on sglang's Triton backend (TritonKDAKernel.extend): how the KDA backend's
calls map onto the ops and which calls stay with sglang, on stand-ins of sglang 0.5.22 and 0.5.23 (whose extend
takes the same parameters)."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.kda_triton import api

TARGET = "sglang.srt.layers.attention.linear.kernels.kda_triton.TritonKDAKernel.extend"
(EXTEND,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

HEADS, DIM, SLOTS = 2, 128, 5
# a row of sglang's [f_a | b] projection at this head count (f_a, b, the pad to 8): beta is a column slice of it
BFA = DIM + HEADS + 6

# sglang 0.5.22's and 0.5.23's TritonKDAKernel.extend (srt/layers/attention/linear/kernels/kda_triton.py)
P, K, V = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
    inspect.Parameter.VAR_KEYWORD,
)
EMPTY = inspect.Parameter.empty
SGLANG_EXTEND = [
    *[(n, P, EMPTY) for n in ("self", "q", "k", "v", "g", "beta")],
    *[(n, K, EMPTY) for n in ("ssm_states", "cache_indices", "query_start_loc")],
    ("A_log", K, None),
    ("dt_bias", K, None),
    ("lower_bound", K, None),
    ("beta_is_raw", K, False),
    ("return_intermediate_states", K, False),
    ("kwargs", V, EMPTY),
]


def parameters(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def test_the_route_takes_sglangs_parameters():
    assert parameters(EXTEND) == SGLANG_EXTEND


@pytest.fixture(autouse=True)
def no_capture_and_no_hip_prefill(monkeypatch):
    """A CPU torch: no graph capture; and sglang without its own HIP prefill (0.5.22's kda_triton module)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, TARGET.rpartition(".")[0].rpartition(".")[0], ModuleType("kda_triton"))


def randn(gen, *shape, scale=1.0):
    return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)


def layer_operands(gen, n):
    """What the KDA backend hands the kernel for n tokens: q, k and v [1, n, heads, dim] split from the convolution's
    output rows, beta [1, n, heads] a column slice of the [f_a | b] projection, the layer's A_log [1, 1, heads, 1] and
    dt_bias, and the state pool [slots, heads, v, k]."""
    conv = randn(gen, n, 3 * HEADS * DIM)
    q, k, v = (x.unflatten(-1, (HEADS, DIM)).unsqueeze(0) for x in conv.split(HEADS * DIM, dim=-1))
    bfa = randn(gen, n, BFA)
    return conv, dict(
        q=q,
        k=k,
        v=v,
        b=bfa[:, DIM : DIM + HEADS].unsqueeze(0),
        A_log=torch.rand(1, 1, HEADS, 1, generator=gen).add(1).log(),
        dt_bias=torch.randn(HEADS * DIM, generator=gen),
        ssm_states=torch.randn(SLOTS, HEADS, DIM, DIM, generator=gen),
        lower_bound=-5.0,
    )


class Op:
    """An op as the route sees it: takes every call (``reason`` None) or declines it, and returns the output rows
    [tokens, heads, dim] of its qkv."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return torch.zeros(args[0].shape[0], HEADS, DIM, dtype=torch.bfloat16)


def unasked():
    return lambda *args, **kwargs: pytest.fail("the op ran")


# ---- prefill


def prefill_call(seqlens, indices, **kwargs):
    """A forward_extend call: the gate [1, n, heads, dim], raw beta, the lengths on the host."""
    gen = torch.Generator().manual_seed(1)
    n = sum(seqlens)
    conv, call = layer_operands(gen, n)
    bounds = [0]
    for length in seqlens:
        bounds.append(bounds[-1] + length)
    call.update(
        g=randn(gen, 1, n, HEADS, DIM, scale=DIM**-0.5),
        beta=call.pop("b"),
        cache_indices=torch.tensor(indices, dtype=torch.int32),
        query_start_loc=torch.tensor(bounds, dtype=torch.int32),
        beta_is_raw=True,
        extend_seq_lens_cpu=list(seqlens),
        extend_prefix_lens=torch.zeros(len(seqlens), dtype=torch.int64),
        layer_id=3,
        is_spec_decode=False,
        return_intermediate_states=False,
        track_ssm_h_src=None,
        track_state=None,
        track_chunk_idx=None,
        state_checkpoint_cu_starts=None,
        num_state_checkpoints=None,
        state_checkpoint_every_n_tokens=None,
        state_checkpoint_indices=None,
        track_ssm_h_batch_src=None,
    )
    call.update(kwargs)
    return conv, call


# operands the KDA backend hands over otherwise than the op takes them
OPERAND_CHANGES = {
    "unpacked": lambda c: c.update(q=c["q"].clone(), k=c["k"].clone(), v=c["v"].clone()),
    "fp16": lambda c: c.update(q=c["q"].half(), k=c["k"].half(), v=c["v"].half()),
    "gate_strided": lambda c: c.update(g=c["g"].transpose(2, 3).contiguous().transpose(2, 3)),
    "beta_fp32": lambda c: c.update(beta=c["beta"].float()),
    "bf16_state": lambda c: c.update(ssm_states=c["ssm_states"].to(torch.bfloat16)),
    "state_k_major": lambda c: c.update(ssm_states=c["ssm_states"].transpose(-1, -2)),
    # rows of beta 2**29 elements apart: the 8th past the kernels' int32 element offsets
    "beta_past_int32": lambda c: c.update(
        beta=torch.empty_strided(c["beta"].shape, (2**32, 2**29, 1), dtype=torch.bfloat16, device="meta")
    ),
}


@pytest.fixture
def prefill_ops(monkeypatch):
    plain, track = Op(), Op()
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", plain)
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_track", track)
    return plain, track


@pytest.mark.parametrize("indices", [[2, 0], [4, -1]], ids=["slots", "padded_row"])
def test_a_prefill_runs_the_op_on_the_views_of_sglangs_operands(prefill_ops, indices):
    conv, call = prefill_call((5, 3), indices)
    pool = call["ssm_states"]
    out = EXTEND(None, **call)
    assert out.shape == (1, 8, HEADS, DIM) and out.dtype == torch.bfloat16
    plain, track = prefill_ops
    ((args, kwargs),) = plain.calls
    assert not track.calls
    qkv, raw_g, raw_beta, a_log, g_bias, state_cache, state_indices, cu_seqlens = args
    assert qkv.data_ptr() == conv.data_ptr() and qkv.shape == (8, 3 * HEADS, DIM)
    assert raw_g.data_ptr() == call["g"].data_ptr() and raw_g.shape == (8, HEADS, DIM)
    assert raw_beta.data_ptr() == call["beta"].data_ptr() and raw_beta.shape == (8, HEADS, 1)
    assert raw_beta.stride(0) == BFA
    assert state_cache.data_ptr() == pool.data_ptr() and state_cache.shape == (SLOTS, HEADS * DIM, DIM)
    assert a_log.shape == (HEADS,) and g_bias.shape == (HEADS, DIM)
    assert state_indices is call["cache_indices"] and cu_seqlens is call["query_start_loc"]
    assert kwargs == {"storage": "strided_beta", "scale": DIM**-0.5, "lower_bound": -5.0}


def test_a_prefill_with_snapshots_hands_track_state_to_the_track_op(prefill_ops):
    chunks = torch.tensor([1, -1], dtype=torch.int32)
    _, call = prefill_call(
        (70, 66),
        [2, 3],
        return_intermediate_states=True,
        track_state=torch.zeros(2, HEADS, DIM, DIM),
        track_chunk_idx=chunks,
        track_ssm_h_src=torch.tensor([0]),
    )
    out, h = EXTEND(None, **call)
    assert h is None  # the backend reads track_state, never h, when it passes one
    assert out.shape == (1, 136, HEADS, DIM)
    plain, track = prefill_ops
    ((args, kwargs),) = track.calls
    assert not plain.calls
    assert args[7] is call["query_start_loc"] and args[8] is chunks
    assert args[9].data_ptr() == call["track_state"].data_ptr() and args[9].shape == (2, HEADS * DIM, DIM)
    assert kwargs == {"storage": "strided_beta", "scale": DIM**-0.5, "lower_bound": -5.0}


def test_aligned_only_tracking_serves_the_plain_prefill(prefill_ops):
    """Every tracked row chunk-aligned: the backend reads the final state from the pool, no snapshot, no h."""
    _, call = prefill_call((5, 3), [2, 0], return_intermediate_states=True, track_ssm_h_src=torch.tensor([]))
    out, h = EXTEND(None, **call)
    assert h is None and out.shape == (1, 8, HEADS, DIM)
    plain, track = prefill_ops
    assert len(plain.calls) == 1 and not track.calls


@pytest.mark.parametrize(
    "change",
    [
        {"lower_bound": None},
        {"A_log": None},
        {"beta_is_raw": False},
        {"is_spec_decode": True},
        {"chunk_indices": torch.zeros(1, 2, dtype=torch.int32)},  # a breakable prefill graph's padded tables
        {"return_intermediate_states": True, "track_ssm_h_src": torch.tensor([3])},  # wants h
        {"return_intermediate_states": True},  # wants h: sglang's track_ssm_h_src unknown
        {"track_state": torch.zeros(2, HEADS, DIM, DIM)},  # a snapshot without its chunks
        {"extend_seq_lens_cpu": None},
        {"extend_seq_lens_cpu": [5, 4]},  # rows past the sequences
        {"cache_indices": torch.tensor([2, 0])},  # int64
        {"query_start_loc": torch.tensor([0, 8], dtype=torch.int32)},
        "unpacked",
        "fp16",
        "gate_strided",
        "beta_fp32",
        "bf16_state",
        "state_k_major",
        "beta_past_int32",
    ],
    ids=[
        "no_lower_bound",
        "no_A_log",
        "beta_activated",
        "spec_decode",
        "graph_tables",
        "wants_h",
        "wants_h_unknown",
        "snapshot_without_chunks",
        "no_lengths",
        "padded_rows",
        "int64_slots",
        "offsets",
        "unpacked",
        "fp16",
        "gate_strided",
        "beta_fp32",
        "bf16_state",
        "state_k_major",
        "beta_past_int32",
    ],  # fmt: skip
)
def test_other_prefills_stay_with_sglang(monkeypatch, change):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", unasked())
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_track", unasked())
    _, call = prefill_call((5, 3), [2, 0])
    if isinstance(change, str):
        OPERAND_CHANGES[change](call)
    else:
        call.update(change)
    assert EXTEND(None, **call) is FallbackReason.OUT_OF_CONTRACT


def test_a_dense_beta_is_row_major(prefill_ops):
    _, call = prefill_call((5, 3), [2, 0])
    call["beta"] = call["beta"].contiguous()
    EXTEND(None, **call)
    assert prefill_ops[0].calls[0][1]["storage"] == "row_major"


def test_a_prefill_in_a_graph_capture_stays_with_sglang(monkeypatch):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", unasked())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _, call = prefill_call((5, 3), [2, 0])
    call["q"] = SimpleNamespace(device=torch.device("cuda"))  # a capture happens on the device
    assert EXTEND(None, **call) is FallbackReason.OUT_OF_CONTRACT


def test_a_declined_prefill_goes_back_to_sglang(monkeypatch):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", Op(reason=FallbackReason.NO_WORKLOAD))
    _, call = prefill_call((5, 3), [2, 0])
    assert EXTEND(None, **call) is FallbackReason.NO_WORKLOAD
