# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs: the shards' all-gather (``LogitsProcessor._gather_logits``: the ranks' columns side by side,
rank order), then ``rejection_sample`` (``v1/worker/gpu/spec_decode/rejection_sampler_utils.py``) on the whole
vocabulary, with the batch's index tensors as ``gather_draft_sampled`` and the input batch give them for a step of
n_spec + 1 rows a request. The all-gather runs on torch.distributed's default group (validation's ranks: NCCL for
the devices' tensors); its bytes are vLLM's all-gather's."""

from types import SimpleNamespace

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["VocabShardedRejectionSampleBaseline"]


class VocabShardedRejectionSampleBaseline(DistOpBaseline):
    # the framework's own path, not a stand-in: a candidate is checked against it too
    framework_call = True

    def profile(self, fn):
        """Milliseconds of one call of ``fn``, eager, every rank starting each call together, the slowest rank's
        median: vLLM samples outside its CUDA graphs (``GPUModelRunner.sample`` runs eagerly after the step's
        forward), and both sides' collectives (the all-gather, the op's exchanges) run on the stream as there."""
        import statistics

        import torch
        import torch.distributed as dist

        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        times = []
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(30):
            dist.barrier()
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        slowest = torch.tensor([statistics.median(times)], dtype=torch.float64)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        return float(slowest.item())

    def baseline(
        self,
        *,
        logits_local,
        draft_logits,
        draft_sampled,
        pos,
        idx_mapping,
        temperature,
        seeds,
        synthetic_rates,
        tp_size=4,
        synthetic=1,
        sampled=None,
        num_sampled=None,
    ):
        """vLLM's sampled and num_sampled after its all-gather."""
        import torch
        import torch.distributed as dist

        try:
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
        except ImportError as e:
            raise NotImplementedError(f"baseline unavailable: vLLM 0.35's rejection sampler ({e})") from e
        group = dist.group.WORLD
        logits_local = logits_local.flatten(0, 1)
        draft_sampled, pos = draft_sampled.flatten(), pos.flatten()
        rows, shard = logits_local.shape
        gathered = torch.empty(tp_size, rows, shard, dtype=logits_local.dtype, device=logits_local.device)
        dist.all_gather_into_tensor(gathered, logits_local.contiguous(), group=group)
        target = gathered.permute(1, 0, 2).reshape(rows, tp_size * shard)
        n_reqs = idx_mapping.shape[0]
        k = synthetic_rates.shape[0]
        device = logits_local.device
        cu_num_logits = torch.arange(n_reqs + 1, dtype=torch.int32, device=device) * (k + 1)
        expanded_idx_mapping = idx_mapping.repeat_interleave(k + 1)
        expanded_local_pos = torch.arange(k + 1, dtype=torch.int32, device=device).repeat(n_reqs)
        out, count = rejection_sample(
            target,
            SimpleNamespace(values=draft_logits, row_mapping=None),
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            seeds,
            k,
            synthetic_rates if int(synthetic) == 1 else None,
        )
        result = {"sampled": out, "num_sampled": count}
        for name, given in (("sampled", sampled), ("num_sampled", num_sampled)):
            if given is not None:
                result[name] = given.copy_(result[name])
        return result
