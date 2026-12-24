# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sequential sampling of Muse Spark's DSpark draft, served by AKLR in the servers it is written for."""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.models.muse_spark.amd.ops.fused_markov_sampling import MuseSparkFusedMarkov

from aklr.core.logger import logger
from aklr.core.runtime import select
from aklr.plugins.vllm.models.muse_spark.layers.dspark_markov_sampling import operator


class AklrMuseSparkFusedMarkov(MuseSparkFusedMarkov):  # type: ignore[misc]  # vLLM's class
    """vLLM's sampler of the draft, a step's rounds served by AKLR: the kernel picked for the count of
    requests, on every rank the same one, else vLLM's own sample.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model)
        self._runs: dict[int, Callable[..., torch.Tensor] | None] = {}  # by the count of requests

    def sample(self, spec: Any, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        """vLLM's MuseSparkFusedMarkov.sample. A kernel takes this rank's logits, so it is picked before they
        are computed: vLLM's own sample computes and gathers the whole vocabulary's.
        """
        run = self._kernel(spec, num_reqs)
        if run is None:
            return super().sample(spec, num_reqs, head_hidden)  # type: ignore[no-any-return]  # vLLM's
        hidden = head_hidden[spec.sample_indices[: num_reqs * spec.num_speculative_steps]]
        logits = self.model.compute_draft_logits_local(hidden.to(self.model.lm_head.params_dtype))
        spec.draft_tokens[:num_reqs] = run(*self._inputs(spec, num_reqs, logits))
        return True

    def _kernel(self, spec: Any, num_reqs: int) -> Callable[..., torch.Tensor] | None:
        """The kernel of every rank for this count of requests, None where vLLM is to sample. Every rank
        calls this at once.
        """
        if num_reqs in self._runs:
            return self._runs[num_reqs]
        if torch.cuda.is_current_stream_capturing():  # a kernel not run before is not compiled
            return None
        reason = self.why_not(spec) or self._why_not_sharded(spec)
        choice = None
        if reason is None:
            head = self.model.lm_head
            rows = num_reqs * spec.num_speculative_steps
            logits = torch.empty(
                (rows, head.num_embeddings_per_partition),
                dtype=head.params_dtype,
                device=spec.temperature.device,
            )
            # WORKAROUND: select, where a block's call is otherwise a dispatcher's. A dispatcher hands its
            # fallback the operator's inputs, and vLLM's sample takes the speculator instead. To be a
            # dispatcher once that can call a fallback with arguments of its own.
            choice = select(operator.MuseSparkDSparkMarkovSampling, self._inputs(spec, num_reqs, logits), {})
        # WORKAROUND: select picks for this rank alone, and a kernel waits for the other ranks: one rank on
        # vLLM's sample, or on another kernel, would hang them all. So the ranks compare their picks here. To
        # go once select does this for a DistOperator.
        of_ranks: list[str | None] = [None] * get_tp_group().world_size
        mine = choice.kernel.code_hash() if choice else None
        dist.all_gather_object(of_ranks, mine, group=get_tp_group().cpu_group)
        if len(set(of_ranks)) > 1:
            logger.warning(
                "%s: vLLM samples steps of %d requests, the ranks picked different kernels: %s",
                type(self).__name__,
                num_reqs,
                of_ranks,
            )
            choice = None
        elif choice is None:
            why = reason or "no qualified kernel"
            logger.info("%s: vLLM samples steps of %d requests: %s", type(self).__name__, num_reqs, why)
        self._runs[num_reqs] = choice.run if choice else None
        return self._runs[num_reqs]

    def _inputs(self, spec: Any, num_reqs: int, logits: torch.Tensor) -> tuple[Any, ...]:
        """The operator's inputs, from what vLLM's sample reads of the speculator and the draft."""
        rounds = spec.num_speculative_steps
        rows = num_reqs * rounds
        head = self.model.model.markov_head
        return (
            logits.view(num_reqs, rounds, -1),
            head.markov_w1.weight,
            head.markov_w2.weight,
            spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]],
            # a request's rounds share its slot
            spec.sample_idx_mapping[:rows].view(num_reqs, rounds)[:, 0].to(torch.int64).contiguous(),
            spec.sample_pos[:rows].view(num_reqs, rounds),
            spec.temperature,
            spec.seeds,
            spec.draft_logits.values,
            float(self.model.output_multiplier),
            float(self.model.output_soft_cap_temp),
        )

    def _why_not_sharded(self, spec: Any) -> str | None:
        """Why the operator does not state this speculator's sampling, beyond vLLM's why_not."""
        head = self.model.lm_head
        if spec.draft_logits is None:
            return "greedy drafts"
        if spec.draft_logits.row_mapping is not None:
            return "a batch-sharded cache of the draft's logits"
        if spec.use_fp64_gumbel:
            return "fp64 Gumbel noise"
        if head.num_embeddings_per_partition * get_tp_group().world_size != head.org_vocab_size:
            return "a draft vocabulary padded over the ranks"
        return None

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a draft in a server of this config, such as "tensor
        parallel is off". With any, the draft is built with vLLM's MuseSparkFusedMarkov. vllm_config is the
        draft's: the server's, with the draft's model_config.
        """
        parallel = vllm_config.parallel_config
        reasons = []
        if parallel.tensor_parallel_size == 1:
            reasons.append("tensor parallel is off")
        # a kernel's ranks are those of torch.distributed's default group
        if parallel.pipeline_parallel_size != 1:
            reasons.append("pipeline parallel is on")
        if parallel.data_parallel_size != 1:
            reasons.append("data parallel is on")
        if vllm_config.model_config.hf_config.output_soft_cap_temp is None:
            reasons.append("the draft's logits have no soft cap")
        if vllm_config.model_config.dtype != torch.bfloat16:
            reasons.append(f"the draft's dtype is {vllm_config.model_config.dtype}, not bf16")
        return reasons
