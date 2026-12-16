# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The verify tail of a greedy DSpark step on vLLM under TP (CPU): vLLM gathers every rank's logits columns on every
rank and verifies the drafts on the whole vocabulary, then counts the drafted and verified drafts and updates the
request state. The routes serve such a step with deepseek_v41_greedy_verify on this rank's columns
(GPUModelRunner.sample), hand its counts to _get_num_drafted_and_verified and skip the post_update it ran in
postprocess_sampled. Any other step, and a runner, head or verdict any rank does not take, is vLLM's.

The routes keep a runner's verdict for as long as the runner lives: every test here has a runner of its own."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41.greedy_verify import api

RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
ROUTES = {
    declared.callee: declared for declared in hook.routes() if declared.route.__module__ == api.__name__
}
SAMPLE = ROUTES[f"{RUNNER}.sample"].route
COUNTS = ROUTES[f"{RUNNER}._get_num_drafted_and_verified"].route
POSTPROCESS = ROUTES[f"{RUNNER}.postprocess_sampled"].route

TP, REQS, STEPS, COLS, SLOTS, HIDDEN, MAX_LEN = 4, 2, 3, 16, 8, 4, 64
VOCAB = TP * COLS
ROWS = REQS * (STEPS + 1)
BF16 = torch.bfloat16


class Sampler(SimpleNamespace):
    """vLLM's Sampler."""


class RejectionSampler(SimpleNamespace):
    """vLLM's RejectionSampler."""


class SamplerOutput(SimpleNamespace):
    """vLLM's SamplerOutput."""


class Runner(SimpleNamespace):
    """vLLM's GPUModelRunner as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


class Op:
    """The op as the routes see it: dispatch's verdict (``reason``: None when it serves) and the calls, each
    answering fresh outputs."""

    def __init__(self):
        self.reason, self.declines, self.asked, self.calls = None, None, [], []

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.reason or SimpleNamespace(misc={"module_name": "kernels.greedy_verify.kernel"})

    def __call__(self, *args, **kwargs):
        if self.declines is not None:
            return self.declines
        self.calls.append((args, kwargs))
        return (
            torch.full((REQS, STEPS + 1), 7, dtype=torch.int64),
            torch.full((REQS,), 2, dtype=torch.int32),
            torch.full((REQS,), 2, dtype=torch.int32),
            torch.full((REQS,), 3, dtype=torch.int64),
            torch.full((REQS,), 3, dtype=torch.int64),
        )


class Runtime(types.ModuleType):
    """The serving kernel's runtime: ``setup`` makes the group over the TP group's CPU group (``group``: what it
    returns, None where the ranks agreed it cannot), recording each call."""

    def __init__(self):
        super().__init__("kernels.greedy_verify.runtime")
        self.group, self.setups = object(), []

    def setup(self, cpu_group, rank, world, device):
        self.setups.append((cpu_group, rank, world, device))
        return self.group


@pytest.fixture
def op(monkeypatch):
    fake = Op()
    fake.runtime = Runtime()
    monkeypatch.setattr(api, "deepseek_v41_greedy_verify", fake)
    monkeypatch.setitem(sys.modules, fake.runtime.__name__, fake.runtime)
    return fake


@pytest.fixture
def tp(monkeypatch):
    """vLLM's TP group of four, the default group, as the routes read it; this rank's index settable. Its CPU group
    is this rank alone until ``peers`` sets one."""
    tp_group = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None)
    modules = {
        "vllm.distributed": {"get_tp_group": lambda: tp_group},
        "vllm.v1.worker.gpu.sample.output": {"SamplerOutput": SamplerOutput},
        "vllm.v1.worker.gpu.sample.sampler": {"Sampler": Sampler},
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler": {
            "RejectionSampler": RejectionSampler,
            # vLLM's: rows of float32 logits in 1 GiB
            "get_max_chunk_logits": lambda vocab_size: max(1, 2**30 // (vocab_size * 4)),
        },
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: tp_group.rank_in_group)
    return tp_group


@pytest.fixture
def peers(monkeypatch, tp):
    """The TP group's CPU group as torch.distributed reaches it: an all-gather of objects puts this rank's object in
    its own place and the next one of the list returned in every other rank's."""
    tp.cpu_group, said = object(), []

    def all_gather_object(gathered, obj, group=None):
        assert group is tp.cpu_group
        gathered[:] = [said.pop(0)] * len(gathered)
        gathered[tp.rank_in_group] = obj

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return said


def runner(tp, **changed):
    """vLLM's GPUModelRunner of DeepSeek-V4.1 with a DSpark draft of STEPS tokens at synthetic acceptance rates, as
    the routes read it: the LM head gives this rank its COLS columns of the vocabulary (each row's hidden state's
    first value in every column) and records the rows it was given."""
    heads = []

    def compute_logits_local(hidden):
        heads.append(hidden)
        return hidden[:, :1].expand(hidden.shape[0], COLS).contiguous()

    model = SimpleNamespace(
        lm_head=SimpleNamespace(
            tp_size=TP,
            org_vocab_size=VOCAB,
            num_embeddings_per_partition=COLS,
            shard_indices=SimpleNamespace(org_vocab_start_index=tp.rank_in_group * COLS),
            weight=torch.zeros(COLS, HIDDEN, dtype=BF16),
        ),
        logits_processor=SimpleNamespace(
            scale=1.0, soft_cap=None, logits_as_input=False, org_vocab_size=VOCAB, head_dtype=None
        ),
        compute_logits_local=compute_logits_local,
        heads=heads,
    )
    sampler = Sampler(
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        needs_logits_processing=np.zeros(SLOTS, dtype=bool),
        get_logprobs_dims=lambda idx_mapping_np: None,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(SLOTS, dtype=np.float32)),
            seeds=SimpleNamespace(gpu=torch.arange(SLOTS, dtype=torch.int64)),
        ),
        penalties_state=SimpleNamespace(output_bin_counts=torch.zeros(SLOTS, VOCAB, dtype=torch.int32)),
    )
    postprocessed = []
    spec = Runner(
        model=model,
        sampler=sampler,
        rejection_sampler=RejectionSampler(
            watermark_key=None,
            fly_window_size=0,
            enable_adaptive_verification=False,
            num_speculative_steps=STEPS,
            synthetic_conditional_rates=torch.full((STEPS,), 0.5),
        ),
        speculator=object(),
        req_states=SimpleNamespace(
            prefill_len=SimpleNamespace(gpu=torch.zeros(SLOTS, dtype=torch.int32)),
            draft_tokens=torch.zeros(SLOTS, STEPS, dtype=torch.int64),
            num_computed_tokens=SimpleNamespace(gpu=torch.zeros(SLOTS, dtype=torch.int32)),
            last_sampled_tokens=torch.zeros(SLOTS, 1, dtype=torch.int64),
            all_token_ids=SimpleNamespace(gpu=torch.zeros(SLOTS, MAX_LEN, dtype=torch.int32)),
            total_len=SimpleNamespace(gpu=torch.zeros(SLOTS, dtype=torch.int32)),
        ),
        model_state=SimpleNamespace(
            num_new_sampled_tokens_per_step=1,
            postprocess_state=lambda *args: postprocessed.append(args),
            postprocessed=postprocessed,
        ),
        vocab_size=VOCAB,
        lora_config=None,
        batch_sharder=None,
        masked_token_ids=None,
        pcp_manager=None,
        pp_handler=None,
        aux_output_connector=None,
        adaptive_verification=None,
    )
    vars(spec).update(changed)
    return spec


def batch(**changed):
    """A decode step of REQS requests of STEPS drafts each, in slots 5 and 2: every token a logits row."""
    cu = np.arange(REQS + 1, dtype=np.int32) * (STEPS + 1)
    step = SimpleNamespace(
        num_reqs=REQS,
        num_draft_tokens=REQS * STEPS,
        num_draft_tokens_per_req=np.full(REQS, STEPS),
        has_prefill=False,
        num_tokens=ROWS,
        idx_mapping=torch.tensor([5, 2]),
        idx_mapping_np=np.array([5, 2]),
        cu_num_logits=torch.from_numpy(cu),
        cu_num_logits_np=cu,
        query_start_loc=torch.from_numpy(cu),
        query_start_loc_np=cu.copy(),
        logits_indices=torch.arange(ROWS),
        input_ids=torch.arange(ROWS + 2, dtype=torch.int32),
        positions=torch.arange(ROWS + 2) + 100,
        seq_lens=torch.full((REQS,), 104, dtype=torch.int32),
    )
    vars(step).update(changed)
    return step


def hidden():
    """The target's hidden states of the step (two padding rows), each row's index in its first value."""
    return torch.arange(ROWS + 2, dtype=torch.float32)[:, None].expand(ROWS + 2, HIDDEN).to(BF16)


@pytest.mark.parametrize("rank", [0, 3])
def test_a_greedy_step_is_the_op_on_this_ranks_columns(op, tp, rank):
    tp.rank_in_group = rank
    spec, step, x = runner(tp), batch(), hidden()
    out, num_sampled, num_rejected = SAMPLE(spec, x, step, None)
    (args, kwargs), state = op.calls[0], spec.req_states
    # every token a logits row: the head takes the step's rows as they are
    assert len(spec.model.heads) == 1 and torch.equal(spec.model.heads[0], x[:ROWS])
    assert torch.equal(args[0], x[:ROWS, :1].expand(ROWS, COLS))
    assert args[1:8] == (
        step.idx_mapping,
        step.cu_num_logits,
        step.logits_indices,
        step.input_ids,
        step.positions,
        step.seq_lens,
        step.query_start_loc,
    )
    assert args[8:] == (
        state.prefill_len.gpu,
        spec.sampler.sampling_states.seeds.gpu,
        state.draft_tokens,
        state.num_computed_tokens.gpu,
        state.last_sampled_tokens,
        spec.sampler.penalties_state.output_bin_counts,
        state.all_token_ids.gpu,
        state.total_len.gpu,
    )
    assert kwargs == {"tp_size": TP, "rates": spec.rejection_sampler.synthetic_conditional_rates}
    # the verdict was asked once, before the head ran, of a stand-in of the logits' shape and dtype
    ((asked, _),) = op.asked
    assert asked[0].shape == (ROWS, COLS) and asked[0].dtype == BF16 and asked[1:] == args[1:]
    assert out.sampled_token_ids.shape == (REQS, STEPS + 1)
    assert out.num_sampled is num_sampled and out.num_rejected is num_rejected
    assert out.logprobs_tensors is None and out.num_nans is None and out.sampling_mask_tensors is None
    # the op's counts are the step's
    drafted, verified = COUNTS(spec, step)
    assert torch.equal(drafted, torch.full((REQS,), 3)) and torch.equal(verified, torch.full((REQS,), 3))
    # the op ran post_update: postprocess_sampled runs the model state's part alone
    assert (
        POSTPROCESS(
            spec, step.idx_mapping, out.sampled_token_ids, num_sampled, num_rejected, step.query_start_loc
        )
        is None
    )
    ((idx_mapping, sampled, computed),) = spec.model_state.postprocessed
    assert (
        idx_mapping is step.idx_mapping
        and sampled is num_sampled
        and computed is state.num_computed_tokens.gpu
    )
    # and once: a second call is vLLM's
    assert (
        POSTPROCESS(spec, step.idx_mapping, out.sampled_token_ids, num_sampled, num_rejected)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert COUNTS(spec, step) is FallbackReason.OUT_OF_CONTRACT


def test_a_multimodal_models_head_is_its_language_models(op, tp):
    """DeepSeek-V4.1's checkpoints with a vision tower: the model hands compute_logits_local to its language model,
    which holds the LM head."""
    spec = runner(tp)
    language_model = spec.model
    spec.model = SimpleNamespace(
        language_model=language_model, compute_logits_local=language_model.compute_logits_local
    )
    SAMPLE(spec, hidden(), batch(), None)
    assert len(op.calls) == 1 and len(language_model.heads) == 1


def test_the_first_served_step_sets_the_kernels_group_up_over_the_tp_group(op, tp, peers):
    """The kernel's ranks exchange their rows' bests through peer memory its runtime maps over vLLM's TP group: set
    up once, at the first step every rank serves, before the op runs; later steps ask neither again."""
    tp.rank_in_group = 2
    spec, x = runner(tp), hidden()
    # the runner's agreement, then the verdict's
    peers.extend([True, None])
    SAMPLE(spec, x, batch(), None)
    assert op.runtime.setups == [(tp.cpu_group, 2, TP, x.device)] and len(op.calls) == 1
    SAMPLE(spec, x, batch(), None)
    assert len(op.runtime.setups) == 1 and len(op.asked) == 1 and len(op.calls) == 2 and peers == []


def test_where_the_group_cannot_be_set_up_every_step_is_vllms(op, tp):
    """The runtime's setup agrees over the TP group: None on every rank where any rank cannot take part."""
    spec = runner(tp)
    op.runtime.group = None
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    assert len(op.runtime.setups) == 1 and op.calls == [] and spec.model.heads == []
    assert COUNTS(spec, batch()) is FallbackReason.OUT_OF_CONTRACT


def test_rows_that_are_not_every_token_of_the_step_are_the_logits_indices(op, tp):
    spec, x = runner(tp), hidden()
    # a request of 4 drafts of which the last 3 are verified, then one of 3 drafts
    query = np.array([0, 5, 9], dtype=np.int32)
    indices = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    step = batch(
        query_start_loc=torch.from_numpy(query),
        query_start_loc_np=query,
        logits_indices=indices,
        num_tokens=9,
    )
    SAMPLE(spec, x, step, None)
    assert torch.equal(spec.model.heads[0], x[indices])


def test_drafts_verified_against_the_tokens_have_no_rates(op, tp):
    spec = runner(tp)
    spec.rejection_sampler.synthetic_conditional_rates = None
    SAMPLE(spec, hidden(), batch(), None)
    assert op.calls[0][1] == {"tp_size": TP, "rates": None}


def greedy_but(slot, **sampler):
    def change(spec, step):
        for name, value in sampler.items():
            getattr(spec.sampler, name)[slot] = value

    return change


STEPS_OUT_OF_CONTRACT = {
    "no_drafts": lambda spec, step: setattr(step, "num_draft_tokens", 0),
    "no_draft_counts": lambda spec, step: setattr(step, "num_draft_tokens_per_req", None),
    "no_requests": lambda spec, step: setattr(step, "num_reqs", 0),
    "no_speculator": lambda spec, step: setattr(spec, "speculator", None),
    "prefill_rows": lambda spec, step: setattr(step, "has_prefill", True),
    "a_sampled_request": lambda spec, step: spec.sampler.sampling_states.temperature.np.__setitem__(2, 0.7),
    "processed_logits": greedy_but(5, needs_logits_processing=True),
    "logprobs": lambda spec, step: setattr(spec.sampler, "get_logprobs_dims", lambda idx_mapping_np: (5, 0)),
}


@pytest.mark.parametrize("case", STEPS_OUT_OF_CONTRACT)
def test_a_step_out_of_contract_is_vllms(op, tp, case):
    spec, step = runner(tp), batch()
    STEPS_OUT_OF_CONTRACT[case](spec, step)
    assert SAMPLE(spec, hidden(), step, None) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == [] and spec.model.heads == []
    assert COUNTS(spec, step) is FallbackReason.OUT_OF_CONTRACT


def test_a_structured_output_step_is_vllms(op, tp):
    spec, step = runner(tp), batch()
    assert SAMPLE(spec, hidden(), step, object()) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_more_rows_than_one_verify_chunk_is_vllms(op, tp, monkeypatch):
    spec, step = runner(tp), batch()
    module = sys.modules["vllm.v1.worker.gpu.spec_decode.rejection_sampler"]
    monkeypatch.setattr(module, "get_max_chunk_logits", lambda vocab_size: ROWS - 1)
    assert SAMPLE(spec, hidden(), step, None) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def head(name, value):
    return lambda spec: setattr(spec.model.lm_head, name, value)


def processor(name, value):
    return lambda spec: setattr(spec.model.logits_processor, name, value)


def rejection(name, value):
    return lambda spec: setattr(spec.rejection_sampler, name, value)


def sampler(name, value):
    return lambda spec: setattr(spec.sampler, name, value)


RUNNERS_OUT_OF_CONTRACT = {
    "watermark": rejection("watermark_key", 7),
    "fly": rejection("fly_window_size", 2),
    "adaptive_verification": rejection("enable_adaptive_verification", True),
    "rates_of_other_steps": rejection("synthetic_conditional_rates", torch.ones(STEPS + 1)),
    "verifying_other_steps": rejection("num_speculative_steps", STEPS + 1),
    "a_custom_rejection_sampler": lambda spec: setattr(
        spec, "rejection_sampler", type("Custom", (RejectionSampler,), {})(**vars(spec.rejection_sampler))
    ),
    "a_custom_sampler": lambda spec: setattr(
        spec, "sampler", type("Custom", (Sampler,), {})(**vars(spec.sampler))
    ),
    "nan_counts": sampler("compute_nans", True),
    "sampling_masks": sampler("return_sampling_mask", True),
    "trace_replay": sampler("trace_replay_state", object()),
    "adaptive_verification_manager": lambda spec: setattr(spec, "adaptive_verification", object()),
    "batch_sharded_sampling": lambda spec: setattr(spec, "batch_sharder", object()),
    "masked_tokens": lambda spec: setattr(spec, "masked_token_ids", torch.tensor([3])),
    "pcp": lambda spec: setattr(spec, "pcp_manager", object()),
    "pp": lambda spec: setattr(spec, "pp_handler", object()),
    "aux_outputs": lambda spec: setattr(spec, "aux_output_connector", object()),
    "lora": lambda spec: setattr(spec, "lora_config", object()),
    "two_bonus_tokens": lambda spec: setattr(spec.model_state, "num_new_sampled_tokens_per_step", 2),
    "no_local_logits": lambda spec: delattr(spec.model, "compute_logits_local"),
    "soft_cap": processor("soft_cap", 30.0),
    "scale": processor("scale", 0.5),
    "logits_as_input": processor("logits_as_input", True),
    "an_fp32_head": processor("head_dtype", torch.float32),
    "a_head_split_over_other_ranks": head("tp_size", 2),
    "columns_of_another_rank": head("shard_indices", SimpleNamespace(org_vocab_start_index=2 * COLS)),
    # each rank's columns twice as many: the vocabulary on two of the four ranks
    "a_vocabulary_on_fewer_ranks": lambda spec: vars(spec.model.lm_head).update(
        num_embeddings_per_partition=2 * COLS, shard_indices=SimpleNamespace(org_vocab_start_index=2 * COLS)
    ),
    "counts_of_another_vocabulary": lambda spec: setattr(
        spec.sampler.penalties_state, "output_bin_counts", torch.zeros(SLOTS, VOCAB - 8, dtype=torch.int32)
    ),
}


@pytest.mark.parametrize("case", RUNNERS_OUT_OF_CONTRACT)
def test_a_runner_out_of_contract_is_vllms(op, tp, case):
    tp.rank_in_group = 1
    spec = runner(tp)
    RUNNERS_OUT_OF_CONTRACT[case](spec)
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == []


def test_a_tp_group_that_is_not_the_default_group_is_vllms(op, tp, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2 * TP)
    assert SAMPLE(runner(tp), hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_a_runner_another_rank_does_not_take_is_vllms_on_every_rank(op, tp, peers):
    spec = runner(tp)
    peers.append(False)
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    # agreed once for the runner
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and peers == []


def test_where_the_dispatcher_declines_no_rank_runs_the_head_and_the_verdict_stays(op, tp):
    spec = runner(tp)
    op.reason = FallbackReason.NO_WORKLOAD
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.NO_WORKLOAD
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.NO_WORKLOAD
    assert len(op.asked) == 1 and spec.model.heads == [] and op.calls == []


def test_where_another_rank_declines_every_rank_falls_back(op, tp, peers):
    tp.rank_in_group = 2
    spec = runner(tp)
    peers.extend([True, FallbackReason.NOT_MEASURED.value])
    assert SAMPLE(spec, hidden(), batch(), None) is FallbackReason.NOT_MEASURED
    assert spec.model.heads == [] and op.calls == [] and peers == []


def test_a_dispatcher_that_declines_after_the_ranks_agreed_raises(op, tp):
    spec = runner(tp)
    SAMPLE(spec, hidden(), batch(), None)
    op.declines = FallbackReason.NOT_QUALIFIED
    with pytest.raises(RuntimeError, match="deepseek_v41_greedy_verify@1.0"):
        SAMPLE(spec, hidden(), batch(), None)


def test_the_counts_and_post_update_of_a_step_the_op_did_not_serve_are_vllms(op, tp):
    spec, step = runner(tp), batch()
    out, num_sampled, num_rejected = SAMPLE(spec, hidden(), step, None)
    # another step's batch, another step's tokens
    assert COUNTS(spec, batch()) is FallbackReason.OUT_OF_CONTRACT
    other = out.sampled_token_ids.clone()
    assert (
        POSTPROCESS(spec, step.idx_mapping, other, num_sampled, num_rejected)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert spec.model_state.postprocessed == []
    # a step vLLM serves forgets the one before
    out, num_sampled, num_rejected = SAMPLE(spec, hidden(), step, None)
    spec.speculator = None
    assert SAMPLE(spec, hidden(), step, None) is FallbackReason.OUT_OF_CONTRACT
    assert COUNTS(spec, step) is FallbackReason.OUT_OF_CONTRACT
    assert (
        POSTPROCESS(spec, step.idx_mapping, out.sampled_token_ids, num_sampled, num_rejected)
        is FallbackReason.OUT_OF_CONTRACT
    )


def test_the_routes_are_installed_together_from_sample_tokens():
    declared = list(ROUTES.values())
    assert len(declared) == 3
    assert {d.caller for d in declared} == {f"{RUNNER}.sample_tokens"}
    assert len({d.group for d in declared}) == 1 and declared[0].group is not None
    assert {d.versions for d in declared} == {("0.35.0",)}
