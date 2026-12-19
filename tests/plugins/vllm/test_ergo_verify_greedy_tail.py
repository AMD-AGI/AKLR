# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's greedy verify around vLLM's rejection kernel (CPU, Triton's interpreter): the candidates split into the
scores and tokens the kernel reads, and the token after a request's accepted drafts with its count, are torch's
contiguous / long and argmax / gather / index / scatter_ / add bit for bit: a request rejected at its first draft,
at one between, or accepting them all; the first of tied scores, the first NaN, rows of -inf."""

import os
import subprocess
import sys
import textwrap


def test_greedy_verify_is_torchs_around_the_rejection_kernel():
    # the interpreter is chosen when the kernels are defined, so in a process of its own
    script = textwrap.dedent(
        """
        import sys, types
        import torch
        import triton

        # vLLM's modules greedy_verify imports: its Triton, and a rejection kernel that accepts a planned number
        # of drafts a request (vLLM's writes the accepted drafts and the rejected or bonus row's token; the plan's
        # count is all a later step reads), recording the scores and tokens it is handed
        seen = {}

        class Rejection:
            def __getitem__(self, grid):
                def launch(sampled, stride, num_sampled, *args, **kwargs):
                    seen["block_max"], seen["block_token"] = args[2].clone(), args[4].clone()
                    sampled.fill_(-1)
                    for r, k in enumerate(PLAN):
                        sampled[r, :k] = 1000 + torch.arange(k)
                    num_sampled.copy_(torch.tensor(PLAN, dtype=torch.int32))
                return launch

        utils = types.ModuleType("vllm.triton_utils")
        utils.triton = triton
        rs = types.ModuleType("vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils")
        rs._rejection_kernel = Rejection()
        for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.spec_decode"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["vllm.triton_utils"], sys.modules[rs.__name__] = utils, rs
        from aklr.plugins.vllm.models.ergo.verify_greedy.api import greedy_verify

        def torchs(candidates, cu, plan, steps):
            # greedy_verify before the two launches, around the same planned rejection
            block_max = candidates[..., 0].contiguous()
            block_token = candidates[..., 1].long()
            sampled = torch.full((len(plan), steps + 1), -1, dtype=torch.int64)
            for r, k in enumerate(plan):
                sampled[r, :k] = 1000 + torch.arange(k)
            num_sampled = torch.tensor(plan, dtype=torch.int32)
            token = block_token.gather(1, block_max.argmax(dim=1, keepdim=True))[:, 0]
            after = num_sampled.long()
            sampled.scatter_(1, after[:, None], token[cu[: len(plan)].long() + after][:, None])
            num_sampled += 1
            return block_max, block_token, sampled, num_sampled

        torch.manual_seed(0)
        steps, blocks = 6, 16
        # four requests of 6 drafts (7 rows) and one of 2 (3 rows): rejected at the first, between, all accepted
        cu = torch.tensor([0, 7, 14, 21, 28, 31], dtype=torch.int32)
        n_rows = int(cu[-1])
        for PLAN in ([0, 3, 6, 6, 2], [6, 0, 1, 5, 0], [2, 6, 0, 6, 1]):
            scores = torch.randn(n_rows, blocks)
            scores[3, [2, 9]] = scores[3].max() + 1  # tied: the first
            scores[10, [4, 12]] = float("nan")  # the first NaN
            scores[14] = float("-inf")  # all -inf: the first block
            scores[29, 5] = float("nan")
            tokens = torch.randint(0, 262144, (n_rows, blocks)).float()
            candidates = torch.stack((scores, tokens), dim=-1)  # [rows, blocks, (score, token)]
            draft = torch.zeros(n_rows, dtype=torch.int64)
            want_max, want_token, want_sampled, want_num = torchs(candidates, cu, PLAN, steps)
            sampled, num_sampled = greedy_verify(
                candidates, draft, None, cu, None, None, None, None, None, steps
            )
            # bit for bit (the NaNs too)
            assert torch.equal(seen["block_max"].view(torch.int32), want_max.view(torch.int32))
            assert seen["block_max"].is_contiguous()
            assert torch.equal(seen["block_token"], want_token) and seen["block_token"].dtype == torch.int64
            assert torch.equal(sampled, want_sampled), (PLAN, sampled, want_sampled)
            assert torch.equal(num_sampled, want_num) and num_sampled.dtype == torch.int32
        print("TAIL_OK")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, TRITON_INTERPRET="1"),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and "TAIL_OK" in done.stdout, done.stderr[-3000:]
