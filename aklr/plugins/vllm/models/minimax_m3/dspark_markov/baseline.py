# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs for one position of DSparkSpeculator._sample_markov_chain past its bias GEMM: its own
statements, on a speculator made without ``__init__``."""

from types import SimpleNamespace

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3DsparkMarkovStepBaseline"]

# a position's cache column as vLLM hands it (``self._step_cols[step]``, a 0-dim view of a persistent arange): one
# arange a device and length, made on the first call, which the bench makes before it times
_STEP_COLS: dict = {}


def _step_cols(n_spec, device):
    import torch

    key = (str(device), n_spec)
    if key not in _STEP_COLS:
        _STEP_COLS[key] = torch.arange(n_spec, dtype=torch.int32, device=device)
    return _STEP_COLS[key]


class MinimaxM3DsparkMarkovStepBaseline(OpBaseline):
    # the framework's own path, not a stand-in: a candidate is checked against it too (the harness's forge driver)
    framework_call = True

    def baseline(
        self,
        *,
        base_logits,
        bias,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        markov_w1,
        draft_logits,
        out_tokens,
        step,
        embed=None,
    ):
        """vLLM's code for the stretch, copied from _sample_markov_chain's loop at position ``step`` with the bias
        fused (``_fuse_markov_bias``): ``_sample_logits`` (``sample_pos - 1``, the request-state column made
        contiguous, ``_gumbel_sample_kernel``, ``_gumbel_combine_kernel``), the token into ``out_tokens``, then the
        next position's Markov embedding (``markov_w1(prev)``, an nn.Embedding). Nothing reimplemented, nothing
        added. It is timed inside a CUDA graph: capturable."""
        import torch.nn.functional as F

        try:
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
        except ImportError as e:
            raise NotImplementedError(f"baseline unavailable: vLLM 0.35's DSpark speculator ({e})") from e
        owner = DSparkSpeculator.__new__(DSparkSpeculator)
        owner.acceptance_estimator = None
        owner.draft_watermarker = None
        owner._d2t_scatter_index = None
        owner.draft_logits = SimpleNamespace(values=draft_logits, row_mapping=None)
        owner.temperature = temperature
        owner.seeds = seeds
        owner._step_cols = _step_cols(base_logits.shape[1], base_logits.device)
        owner.use_fp64_gumbel = False
        draft_sampled_i = DSparkSpeculator._sample_logits(
            owner, base_logits[:, step], idx_map[:, step], sample_pos[:, step], step, bias
        )
        out_tokens[:, step] = draft_sampled_i
        return {"embed": F.embedding(draft_sampled_i, markov_w1)}
