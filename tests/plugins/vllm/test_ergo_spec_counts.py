# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A verify step's drafted and verified counts in one launch (CPU): the kernel, under Triton's interpreter, gives
vLLM's integers for every request; a step without a speculator or draft tokens, a call outside the route's
contract and a route turned off are vLLM's own."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import spec_counts

(ROUTE,) = (declared.route for declared in hook.routes() if declared.route.__module__ == spec_counts.__name__)


def test_the_kernel_counts_as_vllm_does():
    # the interpreter is chosen when the kernel is defined, so in a process of its own
    script = textwrap.dedent(
        """
        import torch
        from aklr.plugins.vllm.models.ergo.spec_counts import _counts_kernel

        torch.manual_seed(0)
        slots, n_spec, bonus = 9, 6, 1
        draft = torch.randint(0, 50, (slots, n_spec), dtype=torch.int64)
        draft[torch.rand(slots, n_spec) < 0.3] = -1
        idx = torch.tensor([3, 0, -1, 7, 3], dtype=torch.int64)
        cu = torch.tensor([0, 7, 9, 16, 17, 24], dtype=torch.int32)
        drafted, verified = torch.empty(5, dtype=torch.int64), torch.empty(5, dtype=torch.int64)
        _counts_kernel[(5,)](draft, draft.stride(0), slots, idx, cu, bonus, drafted, verified, N_SPEC=n_spec, BLOCK=8)
        # vLLM's GPUModelRunner._get_num_drafted_and_verified
        theirs_drafted = (draft[idx] != -1).sum(dim=-1)
        theirs_verified = torch.minimum(cu.diff() - bonus, theirs_drafted)
        assert torch.equal(drafted, theirs_drafted) and torch.equal(verified, theirs_verified), (drafted, verified)
        """
    )
    environment = dict(os.environ, TRITON_INTERPRET="1")
    done = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("turned off", FallbackReason.DISABLED),
        ("no speculator", FallbackReason.OUT_OF_CONTRACT),
        ("no draft tokens", FallbackReason.OUT_OF_CONTRACT),
        ("draft slots on the CPU", FallbackReason.OUT_OF_CONTRACT),
    ],
)
def test_otherwise_vllms_own(monkeypatch, case, reason):
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", spec_counts.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    runner = SimpleNamespace(
        speculator=None if case == "no speculator" else object(),
        req_states=SimpleNamespace(draft_tokens=torch.zeros(4, 6, dtype=torch.int64)),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    batch = SimpleNamespace(
        num_draft_tokens_per_req=None if case == "no draft tokens" else torch.ones(2),
        idx_mapping=torch.arange(2),
        cu_num_logits=torch.tensor([0, 7, 14], dtype=torch.int32),
    )
    assert ROUTE(runner, batch) is reason
    env.reset_cache("AKLR_DISABLE")
