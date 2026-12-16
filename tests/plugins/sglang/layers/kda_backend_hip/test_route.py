# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's gfx950 chain verify (kda_verify_gfx950): the sglang versions it is installed on, and which
op a call goes to: kda_chain_verify_ring in ReplaySSM ring mode, kda_chain_verify_snapshots in the per-step snapshot
mode (sglang's default), with what."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.kda_backend_hip import api

TARGET = "sglang.kernels.ops.attention.linear.kda_verify_gfx950.kda_verify_gfx950"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)


# 0.5.24.dev809 is Kimi-K3.1's model image; 1.0.0 the release, whose kda_verify_gfx950 takes the same parameters
# (GLM-5.3-Flash's KDA layers under --enable-linear-replayssm-spec)
@pytest.mark.parametrize("installed", ["0.5.24.dev809", "1.0.0"])
def test_the_route_is_installed_on(installed):
    assert hook.sglang_version_matches(installed, DECLARED.versions)


@pytest.mark.parametrize("installed", ["0.5.23", "0.5.24", "1.0.1"])
def test_the_route_is_not_installed_on(installed):
    assert not hook.sglang_version_matches(installed, DECLARED.versions)


REQUESTS, STEPS, HEADS, SLOTS, LINES, DIM = 2, 3, 2, 5, 4, 128


class Op:
    """An op's api: takes every call, records it."""

    def __init__(self):
        self.calls = []

    def fallback_reason(self, **call):
        return None

    def __call__(self, **call):
        self.calls.append(call)
        return torch.ones(REQUESTS * STEPS, HEADS, DIM, dtype=torch.bfloat16)


@pytest.fixture
def ops(monkeypatch):
    ring, snapshots = Op(), Op()
    monkeypatch.setattr(api, "kda_chain_verify_ring", ring)
    monkeypatch.setattr(api, "kda_chain_verify_snapshots", snapshots)
    return ring, snapshots


def _call(**changed):
    """kda_verify_gfx950's arguments as sglang's kda_chain_verify_gfx950 passes them in snapshot mode: the pools'
    last two dims swapped, a snapshot buffer of a step more than the chain."""
    conv_dim, tokens = 3 * HEADS * DIM, REQUESTS * STEPS
    call = {
        "mixed_qkv": torch.zeros(tokens, conv_dim, dtype=torch.bfloat16),
        "conv_weight": torch.zeros(conv_dim, 4),
        "conv_state": torch.zeros(SLOTS, 3, conv_dim, dtype=torch.bfloat16).transpose(-1, -2),
        "intermediate_conv_window": torch.zeros(LINES, STEPS, 3, conv_dim, dtype=torch.bfloat16).transpose(
            -1, -2
        ),
        "intermediate_state_indices": torch.arange(REQUESTS, dtype=torch.int32),
        "a": torch.zeros(tokens, HEADS * DIM, dtype=torch.bfloat16),
        "b": torch.zeros(tokens, HEADS, dtype=torch.bfloat16),
        "A_log": torch.zeros(HEADS),
        "dt_bias": torch.zeros(HEADS * DIM),
        "ssm_states": torch.zeros(SLOTS, HEADS, DIM, DIM),
        "cache_indices": torch.arange(REQUESTS, dtype=torch.int32),
        "intermediate_states_buffer": torch.zeros(LINES, STEPS + 1, HEADS, DIM, DIM),
        "scale": DIM**-0.5,
        "T": STEPS,
        "num_q_heads": HEADS,
        "num_v_heads": HEADS,
        "head_k_dim": DIM,
        "head_v_dim": DIM,
        "lower_bound": -5.0,
    }
    return call | changed


def test_a_snapshot_verify_goes_to_the_snapshot_op_on_the_buffers_first_steps(ops):
    ring, snapshots = ops
    call = _call()
    out = DECLARED.route(**call)
    assert out.shape == (1, REQUESTS * STEPS, HEADS, DIM)
    assert not ring.calls
    (arguments,) = snapshots.calls
    assert not any(name.startswith("ring_") for name in arguments)
    taken, buffer = arguments["state_snapshots"], call["intermediate_states_buffer"]
    assert taken.shape == (LINES, STEPS, HEADS, DIM, DIM)
    assert taken.data_ptr() == buffer.data_ptr() and taken.stride() == buffer.stride()
    assert arguments["conv_state"].shape == (SLOTS, 3, 3 * HEADS * DIM)
    assert arguments["conv_window"].shape == (LINES, STEPS, 3, 3 * HEADS * DIM)
    assert arguments["lower_bound"] == -5.0 and "softplus_beta" not in arguments


def _fused(lead=0, spare=6):
    """The convolution input and beta as sglang's fused projection hands them: column ranges of one wider output
    (beta's heads and ``spare`` more columns after the convolution's: rows 8 elements apart more, as GLM-5.3-Flash's
    16 heads and 256 gate columns are), which starts ``lead`` elements into its allocation."""
    conv_dim, tokens = 3 * HEADS * DIM, REQUESTS * STEPS
    width = conv_dim + HEADS + spare
    wide = torch.zeros(lead + tokens * width, dtype=torch.bfloat16)[lead:].view(tokens, width)
    return wide[:, :conv_dim], wide[:, conv_dim : conv_dim + HEADS]


def test_a_snapshot_verify_takes_the_fused_projections_rows_where_they_are(ops):
    _, snapshots = ops
    mixed_qkv, b = _fused()
    DECLARED.route(**_call(mixed_qkv=mixed_qkv, b=b))
    (arguments,) = snapshots.calls
    assert arguments["storage"] == "strided_rows"
    for name, given in (("mixed_qkv", mixed_qkv), ("b", b)):
        assert not given.is_contiguous()
        assert arguments[name].data_ptr() == given.data_ptr() and arguments[name].stride() == given.stride()


def test_a_snapshot_verify_copies_a_gate_input_that_is_not_dense(ops):
    _, snapshots = ops
    a = torch.zeros(REQUESTS * STEPS, 2 * HEADS * DIM, dtype=torch.bfloat16)[:, : HEADS * DIM]
    DECLARED.route(**_call(a=a))
    (arguments,) = snapshots.calls
    assert arguments["a"].is_contiguous() and arguments["a"].data_ptr() != a.data_ptr()


@pytest.mark.parametrize(
    "placed",
    [{"lead": 1}, {"lead": 4}, {"spare": 5}],
    ids=["2 bytes into a 16-byte word", "8 bytes into one", "rows 14 bytes more than a row apart"],
)
def test_a_snapshot_verify_copies_convolution_rows_that_do_not_each_start_a_16_byte_word(ops, placed):
    """The kernel loads 8 channels a 16-byte word, as sglang's does, which copies such rows too."""
    _, snapshots = ops
    mixed_qkv, b = _fused(**placed)
    DECLARED.route(**_call(mixed_qkv=mixed_qkv, b=b))
    (arguments,) = snapshots.calls
    assert arguments["mixed_qkv"].is_contiguous() and arguments["mixed_qkv"].data_ptr() % 16 == 0
    assert arguments["b"].data_ptr() == b.data_ptr()


def test_a_ring_verify_goes_to_the_ring_op(ops):
    ring, snapshots = ops
    rows = torch.zeros(SLOTS, HEADS, 4, DIM, dtype=torch.bfloat16)
    DECLARED.route(
        **_call(
            intermediate_states_buffer=None,
            cache_ring=True,
            replayssm_rawv=rows,
            replayssm_rawk=rows.clone(),
            replayssm_g=rows.float(),
            replayssm_beta=torch.zeros(SLOTS, HEADS, 4),
        )
    )
    assert not snapshots.calls
    (arguments,) = ring.calls
    assert arguments["ring_v"] is rows and "state_snapshots" not in arguments
    assert "storage" not in arguments


@pytest.mark.parametrize(
    "changed",
    [
        {"intermediate_states_buffer": torch.zeros(LINES, STEPS + 1, HEADS, DIM, DIM, dtype=torch.float64)},
        {"intermediate_states_buffer": torch.zeros(LINES, STEPS - 1, HEADS, DIM, DIM)},
        {"intermediate_states_buffer": torch.zeros(LINES, STEPS, HEADS + 1, DIM, DIM)},
        {"cache_ring": True},
        {"use_qk_l2norm_in_kernel": False},
    ],
    ids=[
        "float64 snapshots",
        "fewer steps than the chain",
        "another head count",
        "a ring besides",
        "no l2 norm",
    ],
)
def test_a_snapshot_verify_the_op_does_not_describe_stays_on_sglang(ops, changed):
    ring, snapshots = ops
    assert DECLARED.route(**_call(**changed)) is FallbackReason.OUT_OF_CONTRACT
    assert not ring.calls and not snapshots.calls
