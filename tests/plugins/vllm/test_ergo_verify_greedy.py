# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's greedy verify on vLLM under TP (CPU): vLLM gathers every verify row's whole logits on every rank;
the route keeps each rank on its own columns for a step whose requests are all greedy. Any other step, and
a row count whose first call the ranks did not agree on, is vLLM's sample. The route keeps a runner's
verdict by its row count for as long as the runner lives: every test here has a runner of its own. vLLM marks
every request of Ergo's tokenizer as one whose logits its sampler processes (Ergo's strict thinking); the
admission routes tell apart the requests strict thinking cannot act on."""

import logging
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo.verify_greedy import api

ROUTES = {declared.callee: declared.route for declared in hook.routes()}
SAMPLE = ROUTES["vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample"]
ADMIT = ROUTES["vllm.v1.worker.gpu.states.RequestState.add_request"]
ADD = ROUTES["vllm.v1.worker.gpu.sample.sampler.Sampler.add_request"]

TP, COLS, REQS, ROWS = 8, 16, 2, 14
CTRL1 = 7  # the token a prompt that opens a thinking block ends with


class Keyed(SimpleNamespace):
    """A vLLM object as the routes read it (the runner, its sampler, its request state), hashed by identity
    and weakly referenced, as the routes' tables key it."""

    __hash__ = object.__hash__


class ErgoStrictThinkingLogitsProcessor:
    """Ergo's strict thinking as the sampler asks it: it answers that it processes every request."""

    start_id = CTRL1

    def add_request(self, req_idx, sampling_params):
        return True


class Penalties:
    def add_request(self, req_idx, sampling_params):
        return sampling_params.penalized


def vllms_admit(requests, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens):
    """vLLM's RequestState.add_request on what the routes read."""
    slot = requests.free_indices.pop()
    requests.req_id_to_index[req_id] = slot
    requests.index_to_req_id[slot] = req_id


def vllms_add_request(sampler, req_idx, sampling_params):
    """vLLM's Sampler.add_request on what the routes read: every processor's answer taken in."""
    may_mask = False
    for processor in sampler.logits_processors:
        may_mask |= processor.add_request(req_idx, sampling_params)
    sampler.needs_logits_processing[req_idx] = may_mask
    sampler.may_mask_logits[req_idx] = may_mask


def runner(temperature=0.0, logprobs=None, block_verification=False):
    sampler = Keyed(
        compute_nans=False,
        trace_replay_state=None,
        return_sampling_mask=False,
        logits_processors=[Penalties(), ErgoStrictThinkingLogitsProcessor()],
        needs_logits_processing=np.zeros(REQS, dtype=bool),
        may_mask_logits=np.zeros(REQS, dtype=bool),
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.array([0.0, temperature]), gpu=None),
            seeds=SimpleNamespace(gpu=None),
            draft_temperature=SimpleNamespace(gpu=None),
        ),
        get_logprobs_dims=lambda idx: logprobs,
        req_states=Keyed(
            prefill_len=SimpleNamespace(gpu=None),
            req_id_to_index={},
            index_to_req_id={},
            free_indices=[*range(REQS)],
        ),
    )
    rejection = SimpleNamespace(
        use_block_verification=block_verification,
        fly_window_size=0,
        watermark_key=None,
        enable_adaptive_verification=False,
        synthetic_conditional_rates=None,
        num_speculative_steps=6,
    )
    head = SimpleNamespace(
        tp_size=TP,
        org_vocab_size=TP * COLS,
        num_embeddings_per_partition=COLS,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
    )
    model = SimpleNamespace(
        lm_head=head,
        compute_logits_local=lambda hidden: torch.zeros(hidden.shape[0], COLS),
        logits_processor=SimpleNamespace(head_dtype=torch.float32),
    )
    return Keyed(
        sampler=sampler,
        rejection_sampler=rejection,
        model=model,
        speculator=object(),
        batch_sharder=None,
        masked_token_ids=None,
    )


HIDDEN = torch.zeros(ROWS, 4, dtype=torch.bfloat16)
# a verify step of two requests, six drafts each; the rest of its fields only pass through to vLLM's functions
BATCH = SimpleNamespace(
    num_reqs=REQS,
    num_draft_tokens=12,
    idx_mapping_np=np.arange(REQS),
    logits_indices=torch.arange(ROWS),
    **dict.fromkeys(
        (
            "input_ids",
            "positions",
            "expanded_idx_mapping",
            "expanded_local_pos",
            "cu_num_logits",
            "idx_mapping",
            "seq_lens",
        )
    ),
)


@pytest.fixture
def ranks(monkeypatch):
    """One rank of TP8 whose collectives return its own answer, and the vLLM functions the route calls: its
    sample (``theirs``) and, past the op, its rejection kernel as greedy_verify launches it (``ours``), each
    answering two tokens a request of ``tokens``."""
    calls = SimpleNamespace(
        theirs=0,
        ours=0,
        best=0,
        reason=None,
        tokens=(torch.ones(REQS, 7), torch.ones(REQS, 7)),
    )
    tp = SimpleNamespace(
        world_size=TP,
        rank_in_group=0,
        cpu_group=None,
        device_communicator=None,
        all_gather=lambda x, dim: x.repeat(1, TP),
    )
    two = torch.full((REQS,), 2, dtype=torch.int32)
    modules = {
        "vllm.distributed": dict(get_tp_group=lambda: tp),
        "vllm.v1.worker.gpu.input_batch": dict(get_num_sampled_and_rejected=lambda num, *a: (num, num)),
        "vllm.v1.worker.gpu.sample.output": dict(SamplerOutput=lambda **k: SimpleNamespace(**k)),
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler": dict(
            gather_draft_sampled=lambda *a: (None, None)
        ),
    }
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.sample",
        "vllm.v1.worker.gpu.spec_decode",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(api.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(api.dist, "all_gather_object", lambda out, obj, group: out.__setitem__(0, obj))
    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: False)

    class Best:
        def fallback_reason(self, *args, **kwargs):
            return calls.reason

        def __call__(self, logits, first_token):
            calls.best += 1
            return torch.zeros(logits.shape[0], 2, 2)

    def theirs(*args):
        calls.theirs += 1
        return SimpleNamespace(sampled_token_ids=calls.tokens[0]), two, two

    def ours(*args):
        calls.ours += 1
        return calls.tokens[1], two.clone()

    monkeypatch.setattr(api, "ergo_verify_best", Best())
    monkeypatch.setattr(
        api,
        "original",
        {SAMPLE: theirs, ADMIT: vllms_admit, ADD: vllms_add_request}.get,
    )
    monkeypatch.setattr(api, "greedy_verify", ours)
    return calls


@pytest.mark.parametrize(
    "step",
    [dict(temperature=0.7), dict(logprobs=(5, 0)), dict(block_verification=True)],
    ids=["a sampled request", "logprobs", "block verification"],
)
def test_a_step_not_all_greedy_or_keeping_logits_is_vllms(ranks, step):
    assert SAMPLE(runner(**step), HIDDEN, BATCH, None) is FallbackReason.OUT_OF_CONTRACT
    assert (ranks.theirs, ranks.ours) == (0, 0)


def test_a_row_count_the_ranks_agreed_on_is_served_after_its_first_call(ranks):
    r = runner()
    first = SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours) == (1, 1)
    assert first[0].sampled_token_ids is ranks.tokens[0]
    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours) == (1, 2)


def test_a_row_count_whose_tokens_differed_stays_vllms(ranks):
    ranks.tokens = (torch.ones(REQS, 7), torch.zeros(REQS, 7))
    r = runner()
    SAMPLE(r, HIDDEN, BATCH, None)
    assert SAMPLE(r, HIDDEN, BATCH, None) is FallbackReason.INACCURATE
    assert (ranks.theirs, ranks.ours) == (1, 1)


def test_a_row_count_a_dispatcher_declines_stays_vllms_without_launching(ranks):
    ranks.reason = FallbackReason.NO_WORKLOAD
    r = runner()
    SAMPLE(r, HIDDEN, BATCH, None)
    assert SAMPLE(r, HIDDEN, BATCH, None) is FallbackReason.NO_WORKLOAD
    assert (ranks.theirs, ranks.ours) == (1, 0)


def admit(r, prompts, penalized=False):
    """The runner's add_requests through the admission routes, request i with prompts[i]."""
    for i, prompt in enumerate(prompts):
        ADMIT(r.sampler.req_states, f"req{i}", len(prompt), prompt, 0, 16)
        ADD(r.sampler, r.sampler.req_states.req_id_to_index[f"req{i}"], SimpleNamespace(penalized=penalized))


def test_a_greedy_step_of_requests_that_do_not_reason_is_served_under_strict_thinking(ranks):
    r = runner()
    admit(r, [[1, 2, 3], [4, 5, 6]])
    # the sampler's marks are vLLM's: strict thinking processes every request
    assert r.sampler.needs_logits_processing.all() and r.sampler.may_mask_logits.all()
    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours) == (1, 1)


@pytest.mark.parametrize("case", ["a request that reasons", "a penalty", "a slot admitted past the routes"])
def test_a_step_strict_thinking_or_another_processor_acts_on_is_vllms(ranks, case):
    r = runner()
    admit(
        r,
        [[1, 2, 3], [4, 5, CTRL1 if case == "a request that reasons" else 6]],
        penalized=case == "a penalty",
    )
    if case == "a slot admitted past the routes":
        requests = r.sampler.req_states
        slot = requests.req_id_to_index.pop("req1")
        requests.free_indices.append(slot)
        vllms_admit(requests, "req2", 3, [4, 5, CTRL1], 0, 16)
        vllms_add_request(r.sampler, slot, SimpleNamespace(penalized=False))
    assert SAMPLE(r, HIDDEN, BATCH, None) is FallbackReason.OUT_OF_CONTRACT
    assert (ranks.theirs, ranks.ours) == (0, 0)


def test_nonfinite_hidden_dummy_defers_without_ban_and_recovers(ranks, caplog):
    """Under d4a98e004, a non-finite dummy launched ergo_verify_best before _agrees
    and permanently set verdicts[ROWS] = INACCURATE when torch.equal returned False.
    With the guard, it defers without launching or banning and recovers once finite."""
    ranks.tokens = (torch.ones(REQS, 7), torch.zeros(REQS, 7))
    r = runner()
    bad_hidden = HIDDEN.clone()
    bad_hidden[0, 0] = float("nan")

    with caplog.at_level(logging.INFO, logger=api.__name__):
        first = SAMPLE(r, bad_hidden, BATCH, None)
    assert first[0].sampled_token_ids is ranks.tokens[0]
    assert (ranks.theirs, ranks.ours, ranks.best) == (1, 0, 0)
    assert any(rec.levelno == logging.WARNING and "non-finite" in rec.message for rec in caplog.records)
    assert not any("greedy verify served" in rec.message for rec in caplog.records)

    # Next eager call carries finite inputs and matching tokens -> verifies, logs served, and serves.
    ranks.tokens = (torch.ones(REQS, 7), torch.ones(REQS, 7))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=api.__name__):
        second = SAMPLE(r, HIDDEN, BATCH, None)
    assert second[0].sampled_token_ids is ranks.tokens[0]
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 1, 1)
    assert any(
        rec.levelno == logging.WARNING and "greedy verify served" in rec.message for rec in caplog.records
    )

    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 2, 2)


def test_nonfinite_local_logits_dummy_defers_without_ban_and_recovers(ranks, caplog):
    ranks.tokens = (torch.ones(REQS, 7), torch.zeros(REQS, 7))
    r = runner()
    logits_calls = {"n": 0}

    def _compute(hidden):
        logits_calls["n"] += 1
        out = torch.zeros(hidden.shape[0], COLS)
        if logits_calls["n"] == 1:
            out[0, 3] = float("inf")
        return out

    r.model.compute_logits_local = _compute

    with caplog.at_level(logging.INFO, logger=api.__name__):
        SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (1, 0, 0)
    assert any(rec.levelno == logging.WARNING and "non-finite" in rec.message for rec in caplog.records)
    assert not any("greedy verify served" in rec.message for rec in caplog.records)

    ranks.tokens = (torch.ones(REQS, 7), torch.ones(REQS, 7))
    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 1, 1)
    assert logits_calls["n"] == 2  # reused precomputed local logits inside _verify

    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 2, 2)


def test_remote_rank_nonfinite_defers_uniformly_without_ban(ranks, monkeypatch, caplog):
    monkeypatch.setattr(api.dist, "get_world_size", lambda group: 2)

    def _gather_with_bad_peer(out, obj, group):
        out[0] = obj
        out[1] = False if isinstance(obj, bool) else obj

    monkeypatch.setattr(api.dist, "all_gather_object", _gather_with_bad_peer)
    r = runner()
    logits_calls = {"n": 0}
    r.model.compute_logits_local = lambda hidden: (
        logits_calls.__setitem__("n", logits_calls["n"] + 1) or torch.zeros(hidden.shape[0], COLS)
    )

    with caplog.at_level(logging.INFO, logger=api.__name__):
        SAMPLE(r, HIDDEN, BATCH, None)
    assert logits_calls["n"] == 0
    assert (ranks.theirs, ranks.ours, ranks.best) == (1, 0, 0)
    assert any(rec.levelno == logging.WARNING and "some TP rank" in rec.message for rec in caplog.records)

    # Once every rank reports finite inputs, admission runs and serves normally.
    def _gather_all_ok(out, obj, group):
        out[0] = obj
        out[1] = obj

    monkeypatch.setattr(api.dist, "all_gather_object", _gather_all_ok)
    ranks.tokens = (torch.ones(REQS, 7), torch.ones(REQS, 7))
    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 1, 1)
    SAMPLE(r, HIDDEN, BATCH, None)
    assert (ranks.theirs, ranks.ours, ranks.best) == (2, 2, 2)


def test_capture_not_warmed_warns_without_item(ranks, monkeypatch, caplog):
    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: True)

    def _forbid_item(self):
        raise AssertionError("torch.Tensor.item() is forbidden inside CUDA graph capture")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    r = runner()
    with caplog.at_level(logging.INFO, logger=api.__name__):
        out = SAMPLE(r, HIDDEN, BATCH, None)
    assert out is FallbackReason.NOT_WARMED
    assert (ranks.theirs, ranks.ours, ranks.best) == (0, 0, 0)
    assert any(rec.levelno == logging.WARNING and "not_warmed" in rec.message for rec in caplog.records)


def test_served_warning_not_logged_when_agrees_fails(ranks, caplog):
    ranks.tokens = (torch.ones(REQS, 7), torch.zeros(REQS, 7))
    r = runner()
    with caplog.at_level(logging.INFO, logger=api.__name__):
        SAMPLE(r, HIDDEN, BATCH, None)
    assert any(rec.levelno == logging.WARNING and "inaccurate" in rec.message for rec in caplog.records)
    assert not any("greedy verify served" in rec.message for rec in caplog.records)

    # Permanent INACCURATE verdict: even after matching tokens return, _sample returns INACCURATE directly.
    ranks.tokens = (torch.ones(REQS, 7), torch.ones(REQS, 7))
    second = SAMPLE(r, HIDDEN, BATCH, None)
    assert second is FallbackReason.INACCURATE
    assert (ranks.theirs, ranks.ours, ranks.best) == (1, 1, 1)
