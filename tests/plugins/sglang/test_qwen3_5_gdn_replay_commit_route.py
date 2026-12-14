# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's ReplaySSM commit (commit_gdn_replayssm_circular, 0.5.23 and 1.0.0), on stand-ins: the
commit op folds all layers' rings into their checkpoints, handed sglang's pools, rows and cursors as they are, and
sglang's own cursor reset runs after it; a commit without the rings' low parts or the mamba track slots, another
padding index, or rings or cursors that are not their own arrays (1.0.0's unified memory) stays on sglang."""

import sys
from types import ModuleType

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen3_5 import api

MODULE = "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode"
(COMMIT,) = (
    declared.route
    for declared in hook.routes()
    if declared.target == f"{MODULE}.commit_gdn_replayssm_circular"
)
LAYERS, SLOTS, ROWS, HEADS, KEY_HEADS, DIM, L = 2, 9, 5, 4, 2, 128, 16


def test_the_commit_route_is_declared_for_0_5_23_and_1_0_0():
    """0.5.22 has no gdn_replayssm_spec_decode module; 1.0.0 keeps the commit's parameters."""
    (declared,) = (d for d in hook.routes() if d.route is COMMIT)
    assert declared.versions == ("0.5.23", "1.0.0")


class Op:
    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class Finish:
    """The cursor-reset kernel's launcher: records its grid and arguments."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append((grid, args, kwargs))


@pytest.fixture
def finish(monkeypatch):
    kernel = Finish()
    stand_in = ModuleType(MODULE)
    # sglang's cursor reset after its fold, which the route launches as sglang does
    stand_in.__dict__.update({"_finish_gdn_replayssm_circular_fold_kernel": kernel})
    monkeypatch.setitem(sys.modules, MODULE, stand_in)
    return kernel


def commit_call(**changes):
    call = {
        "checkpoint_state": torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, dtype=torch.bfloat16),
        "d_cache": torch.zeros(LAYERS, ROWS, HEADS, L, DIM, dtype=torch.bfloat16),
        "k_cache": torch.zeros(LAYERS, ROWS, KEY_HEADS, L, DIM, dtype=torch.bfloat16),
        "g_cache": torch.zeros(LAYERS, ROWS, HEADS, L),
        "d_residual_cache": torch.zeros(LAYERS, ROWS, HEADS, L, DIM, dtype=torch.bfloat16),
        "k_residual_cache": torch.zeros(LAYERS, ROWS, KEY_HEADS, L, DIM, dtype=torch.bfloat16),
        "state_batch_indices": torch.tensor([4, -1, 2], dtype=torch.int32),
        # 1.0.0's ring rows (int32); 0.5.23 hands the request rows (int64)
        "replay_indices": torch.tensor([3, 1, 0], dtype=torch.int32),
        "write_pos": torch.tensor([1, 2, 3, 4, 0], dtype=torch.int32),
        "cache_base": torch.zeros(ROWS, dtype=torch.int32),
        "is_flush": torch.ones(ROWS, dtype=torch.int8),
        "accept_lens": torch.tensor([4, 1, 2], dtype=torch.int32),
        "mamba_track_indices": torch.tensor([6, 7, 8]),
        "mamba_steps_to_track": torch.tensor([-1, -1, 0], dtype=torch.int32),
        "null_block_id": -1,
    }
    call.update(changes)
    return call


@pytest.mark.parametrize("rows", [torch.int32, torch.int64], ids=["ring_rows_1_0_0", "request_rows_0_5_23"])
def test_the_commit_op_folds_then_sglang_resets_the_cursors(finish, monkeypatch, rows):
    """The commit op takes sglang's pools, rows and cursors as they are; sglang's cursor reset follows it
    over the same rows."""
    op = Op(torch.zeros(3, dtype=torch.int32))
    monkeypatch.setattr(api, "gdn_replay_commit", op)
    call = commit_call(replay_indices=torch.tensor([3, 1, 0], dtype=rows))
    assert COMMIT(**call) is None
    (taken,) = op.calls
    for name, given in (
        ("checkpoint", "checkpoint_state"),
        ("ring_d", "d_cache"),
        ("ring_d_lo", "d_residual_cache"),
        ("ring_k", "k_cache"),
        ("ring_k_lo", "k_residual_cache"),
        ("ring_g", "g_cache"),
        ("state_indices", "state_batch_indices"),
        ("replay_indices", "replay_indices"),
        ("write_pos", "write_pos"),
        ("cache_base", "cache_base"),
        ("is_flush", "is_flush"),
        ("accept_lens", "accept_lens"),
        ("track_indices", "mamba_track_indices"),
        ("track_steps", "mamba_steps_to_track"),
    ):
        assert taken[name] is call[given], name
    ((grid, args, kwargs),) = finish.launches
    assert grid == (1,)
    assert args[:5] == tuple(
        call[n] for n in ("write_pos", "cache_base", "is_flush", "state_batch_indices", "replay_indices")
    )
    assert (
        args[5] == 3
        and kwargs["MAX_CACHE_LEN"] == L
        and kwargs["BLOCK"] == 4
        and kwargs["NULL_BLOCK_ID"] == -1
    )


def test_a_declined_commit_resets_nothing(finish, monkeypatch):
    """When the op declines, its reason goes back to sglang and the cursors are left to sglang's commit."""
    monkeypatch.setattr(api, "gdn_replay_commit", Op(FallbackReason.NO_WORKLOAD))
    assert COMMIT(**commit_call()) is FallbackReason.NO_WORKLOAD
    assert not finish.launches


@pytest.mark.parametrize(
    "case", ["no_low_parts", "no_track", "null_block", "strided_ring", "cursors_in_one_entry"]
)
def test_other_commits_stay_on_sglang(finish, monkeypatch, case):
    """Rings without the BF16 low parts, no mamba track slots, another padding index, a ring view that is not
    contiguous, or cursors a whole entry apart (sglang 1.0.0's unified memory keeps a ring row's cursors in one
    entry, and its kernels take their strides): sglang's commit runs, the op not called."""
    op = Op(torch.zeros(3, dtype=torch.int32))
    monkeypatch.setattr(api, "gdn_replay_commit", op)
    changes = {
        "no_low_parts": {"d_residual_cache": None, "k_residual_cache": None},
        "no_track": {"mamba_track_indices": None, "mamba_steps_to_track": None},
        "null_block": {"null_block_id": 0},
        "strided_ring": {"g_cache": torch.zeros(LAYERS, ROWS, HEADS, 2 * L)[..., :L]},
        "cursors_in_one_entry": {"write_pos": torch.zeros(ROWS, 3, dtype=torch.int32)[:, 0]},
    }[case]
    assert COMMIT(**commit_call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not finish.launches
