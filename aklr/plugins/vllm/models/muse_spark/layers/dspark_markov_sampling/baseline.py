# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import math
import statistics
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance


class MuseSparkDSparkMarkovSamplingBaseline(DistBaseline):
    """vLLM's MuseSparkFusedMarkov.sample, what a server on gfx950 samples the draft with, on a speculator and
    a draft that hold what it reads of them. The draft's base logits are the call's, gathered over the ranks
    by vLLM's TP group as compute_draft_logits gathers them. setup makes the group as a server makes its own.
    """

    group: Any = None  # vLLM's GroupCoordinator of the ranks
    samplers: dict[tuple[int, ...], Any] = {}  # MuseSparkFusedMarkov by the sizes its scratch is made for

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.distributed.parallel_state import init_model_parallel_group

            ranks = list(range(dist.get_world_size()))
            cls.group = init_model_parallel_group(
                [ranks], torch.cuda.current_device(), "nccl", group_name="tp"
            )

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None
        cls.samplers = {}

    def run(
        self,
        logits: torch.Tensor,
        embed_weight: torch.Tensor,
        proj_weight: torch.Tensor,
        prev: torch.Tensor,
        slots: torch.Tensor,
        positions: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        cache: torch.Tensor,
        multiplier: float,
        soft_cap: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.models.muse_spark.amd.ops.fused_markov_sampling import MuseSparkFusedMarkov
        from vllm.utils.system_utils import set_env_var

        cls = type(self)
        reqs, rounds, n_cols = logits.shape
        rows = torch.arange(reqs * rounds, device=logits.device)
        tokens = torch.empty_like(positions)
        spec = SimpleNamespace(
            num_speculative_steps=rounds,
            max_num_reqs=temperature.shape[0],
            sample_indices=rows,
            # repeated, not expanded: vLLM's kernel reads a request's rounds as contiguous
            sample_idx_mapping=slots.repeat_interleave(rounds),
            sample_pos=positions.reshape(-1),
            draft_tokens=tokens,
            input_buffers=SimpleNamespace(input_ids=prev),
            _anchor_idx=rows,
            temperature=temperature,
            seeds=seeds,
            draft_logits=SimpleNamespace(values=cache, row_mapping=None),
            use_fp64_gumbel=False,
            draft_watermarker=None,
            use_confidence_head=False,
            use_acceptance_estimator=False,
            _draft_topk=None,
        )
        sizes = (temperature.shape[0], *embed_weight.shape)
        if sizes not in cls.samplers:
            cls.samplers[sizes] = MuseSparkFusedMarkov(_Draft())
        sampler = cls.samplers[sizes]
        sampler.model.hold(cls.group, embed_weight, proj_weight, multiplier, soft_cap)
        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            # a server's default device: vLLM computes a scale on it, which a graph's capture may not on a GPU
            stack.enter_context(torch.device("cpu"))
            if not sampler.sample(spec, reqs, logits.view(reqs * rounds, n_cols)):
                raise RuntimeError(f"vLLM's MuseSparkFusedMarkov does not sample: {sampler.why_not(spec)}")
        return tokens

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but the graph is captured as a server captures its own, inside its group's
        graph_capture: one captured outside it faults when replayed.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


class _Draft:
    """What MuseSparkFusedMarkov reads of vLLM's MuseSparkDSparkForCausalLM, on a call's weights."""

    d2t_is_identity = True
    has_recurrent_markov_head = False

    def hold(
        self, group: Any, embed_weight: torch.Tensor, proj_weight: torch.Tensor, multiplier: float, cap: float
    ) -> None:
        """Takes a call's weights and scales in place of the last call's."""
        self.group = group
        self.output_multiplier, self.output_soft_cap_temp = multiplier, cap
        self.model = SimpleNamespace(
            markov_head=SimpleNamespace(
                markov_w1=SimpleNamespace(weight=embed_weight),
                markov_w2=SimpleNamespace(weight=proj_weight, org_vocab_size=proj_weight.shape[0]),
            )
        )

    def compute_draft_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The gather that ends vLLM's: the hidden states given are this rank's logits already."""
        return self.group.all_gather(logits, -1)  # type: ignore[no-any-return]  # vLLM's group is Any

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """DSparkMarkovHead.embed: nn.Embedding's lookup."""
        return torch.nn.functional.embedding(token_ids, self.model.markov_head.markov_w1.weight)

    def markov_bias(self, embed: torch.Tensor) -> torch.Tensor:
        """DSparkMarkovHead.bias: the unquantized GEMM of a ParallelLMHead without tensor parallelism."""
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

        weight = self.model.markov_head.markov_w2.weight
        return dispatch_unquantized_gemm()(None, embed, weight, None)  # type: ignore[no-any-return]  # vLLM's

    def apply_output_logit_transform(self, logits: torch.Tensor) -> torch.Tensor:
        """Only looked for: MuseSparkFusedMarkov runs the transform in its own kernel."""
        raise NotImplementedError
