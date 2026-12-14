# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's sampling route (``GPUModelRunner.sample``) on a stand-in runner: the plain verification step goes to
vocab_sharded_rejection_sample with the lm_head's columns left on their rank (``skip_gather=True``); every step vLLM's
own path must take instead is declined before anything launches."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.vocab_sharded_rejection import api

N_REQS, K, SHARD, TP, HIDDEN, MAX_REQS = 8, 7, 16, 4, 12, 96
ROWS = N_REQS * (K + 1)
CALLEE = "vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample"


class _Op:
    """The op's stand-in: its serving verdict and the calls it took."""

    def __init__(self, serving=None):
        self.verdict, self.calls = serving, []

    def serving(self, probe, **call):
        return self.verdict or SimpleNamespace(misc={"module_name": "g3_stand_in.kernel"})

    def __call__(self, logits_local, **call):
        self.calls.append(dict(call, logits_local=logits_local))
        call["sampled"].fill_(5)
        call["num_sampled"].fill_(K + 1)
        return {"sampled": call["sampled"], "num_sampled": call["num_sampled"]}


def _runner(log, **changes):
    """A runner as MiniMax-M3.1's daily recipe makes it at c8: draft tokens, a synthetic rejection sampler, a
    replicated draft cache, an lm_head of four vocabulary shards."""

    def processor(lm_head, hidden, skip_gather=False):
        log.append(("lm_head", skip_gather, tuple(hidden.shape)))
        return torch.zeros(hidden.shape[0], SHARD, dtype=torch.bfloat16)

    processor = SimpleNamespace(
        __call__=processor,
        logits_as_input=False,
        soft_cap=None,
        scale=1.0,
        head_dtype=None,
        org_vocab_size=TP * SHARD,
    )
    lm_head = SimpleNamespace(
        tp_size=TP, weight=torch.zeros(SHARD, HIDDEN), shard_indices=SimpleNamespace(num_org_vocab_padding=0)
    )
    sampler = SimpleNamespace(
        compute_nans=False,
        return_sampling_mask=False,
        use_fp64_gumbel=False,
        trace_replay_state=None,
        get_logprobs_dims=lambda reqs: None,
        needs_logits_processing=np.zeros(MAX_REQS, dtype=bool),
        may_mask_logits=np.zeros(MAX_REQS, dtype=bool),
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=torch.ones(MAX_REQS)),
            seeds=SimpleNamespace(gpu=torch.zeros(MAX_REQS, dtype=torch.int64)),
        ),
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(MAX_REQS, dtype=torch.int32))),
    )
    rs = SimpleNamespace(
        use_block_verification=False,
        fly_window_size=0,
        watermark_key=None,
        enable_adaptive_verification=False,
        sampler=sampler,
        num_speculative_steps=K,
        synthetic_conditional_rates=torch.full((K,), 0.5),
    )
    model = SimpleNamespace(lm_head=lm_head, logits_processor=processor)
    runner = SimpleNamespace(
        batch_sharder=None,
        masked_token_ids=None,
        rejection_sampler=rs,
        speculator=SimpleNamespace(
            draft_logits=SimpleNamespace(values=torch.zeros(MAX_REQS, K, TP * SHARD), row_mapping=None)
        ),
        model=model,
    )
    for path, value in changes.items():
        target = runner
        *parents, name = path.split(".")
        for p in parents:
            target = getattr(target, p)
        setattr(target, name, value)
    # SimpleNamespace does not dispatch __call__: the processor a callable object
    runner.model.logits_processor = _Callable(runner.model.logits_processor)
    return runner


class _Callable:
    def __init__(self, ns):
        self.__dict__.update({k: v for k, v in vars(ns).items() if k != "__call__"})
        self._call = vars(ns)["__call__"]

    def __call__(self, *args, **kwargs):
        return self._call(*args, **kwargs)


def _batch(rows=ROWS, n_reqs=N_REQS):
    per = rows // n_reqs
    return SimpleNamespace(
        num_reqs=n_reqs,
        num_draft_tokens=n_reqs * K,
        idx_mapping=torch.arange(n_reqs, dtype=torch.int64),
        idx_mapping_np=np.arange(n_reqs),
        logits_indices=torch.arange(rows),
        cu_num_logits_np=np.arange(n_reqs + 1) * per,
        input_ids=torch.zeros(rows, dtype=torch.int32),
        positions=torch.zeros(rows, dtype=torch.int64),
        expanded_idx_mapping=torch.arange(n_reqs).repeat_interleave(per),
        expanded_local_pos=torch.arange(per).repeat(n_reqs),
        seq_lens=torch.zeros(n_reqs, dtype=torch.int32),
        cu_num_logits=torch.arange(n_reqs + 1, dtype=torch.int32) * per,
    )


@pytest.fixture
def op(monkeypatch):
    """The op's stand-in, and vLLM's few functions the route imports as plain stand-ins (no vLLM on the CPU)."""
    stand_in = _Op()
    monkeypatch.setattr(api, "vocab_sharded_rejection_sample", stand_in)
    # the kernel's runtime the route sets up over vLLM's tensor-parallel group, and that group
    monkeypatch.setitem(
        sys.modules, "g3_stand_in.runtime", SimpleNamespace(GROUPS={}, setup=lambda device, group: None)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_tp_group=lambda: SimpleNamespace(device_group=None)),
    )
    rows = SimpleNamespace(
        gather_draft_sampled=lambda ids, pos, idx, *rest: (ids[idx], pos[idx]),
        get_max_chunk_logits=lambda vocab: 4096,
    )
    for name, module in {
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler": rows,
        "vllm.v1.worker.gpu.input_batch": SimpleNamespace(
            get_num_sampled_and_rejected=lambda num_sampled, *rest: (num_sampled, num_sampled * 0)
        ),
        "vllm.v1.worker.gpu.sample.output": SimpleNamespace(SamplerOutput=lambda **kw: SimpleNamespace(**kw)),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return stand_in


def _route():
    (route,) = [r for r in hook.routes() if r.callee == CALLEE]
    return route


def test_the_route_is_on_the_targets_sample_for_vllm_0_35():
    route = _route()
    assert route.caller == "vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample_tokens"
    assert route.versions == ("0.35.0",)


def test_the_plain_verification_step_takes_the_shards_without_the_gather(op):
    log = []
    runner = _runner(log)
    out, num_sampled, num_rejected = _route().route(runner, torch.zeros(ROWS, HIDDEN), _batch(), None)
    # the lm_head's columns on their rank (vLLM's GEMM before its all-gather), handed to the op per request
    assert log == [("lm_head", True, (ROWS, HIDDEN))]
    (call,) = op.calls
    assert tuple(call["logits_local"].shape) == (N_REQS, K + 1, SHARD)
    assert call["tp_size"] == TP and call["synthetic"] == 1
    assert call["draft_logits"] is runner.speculator.draft_logits.values
    assert out.sampled_token_ids.eq(5).all() and num_sampled.eq(K + 1).all()


@pytest.mark.parametrize(
    "change",
    [
        {"batch_sharder": object()},
        {"masked_token_ids": torch.zeros(1)},
        {"rejection_sampler.use_block_verification": True},
        {"rejection_sampler.fly_window_size": 4},
        {"rejection_sampler.watermark_key": 7},
        {"rejection_sampler.enable_adaptive_verification": True},
        {"rejection_sampler.sampler.compute_nans": True},
        {"rejection_sampler.sampler.use_fp64_gumbel": True},
        {"rejection_sampler.sampler.get_logprobs_dims": lambda reqs: (1, 2)},
        {"rejection_sampler.sampler.needs_logits_processing": np.ones(MAX_REQS, dtype=bool)},
        {"speculator.draft_logits.row_mapping": torch.zeros(1)},
        {"model.lm_head.shard_indices.num_org_vocab_padding": 8},
    ],
)
def test_a_step_vllms_own_path_must_take_is_declined_before_anything_launches(op, change):
    log = []
    result = _route().route(_runner(log, **change), torch.zeros(ROWS, HIDDEN), _batch(), None)
    assert result is FallbackReason.OUT_OF_CONTRACT
    assert log == [] and op.calls == []


def test_a_grammar_is_declined(op):
    log = []
    route = _route().route
    assert (
        route(_runner(log), torch.zeros(ROWS, HIDDEN), _batch(), object()) is FallbackReason.OUT_OF_CONTRACT
    )
    assert log == [] and op.calls == []


def test_one_request_c1s_step_is_taken(op):
    log = []
    one = K + 1  # c1: one request's rows
    _route().route(_runner(log), torch.zeros(one, HIDDEN), _batch(one, 1), None)
    (call,) = op.calls
    assert tuple(call["logits_local"].shape) == (1, K + 1, SHARD)
