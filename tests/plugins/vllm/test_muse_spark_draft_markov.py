# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sequential sampling of Muse Spark's DSpark draft on vLLM under TP (CPU): vLLM gathers the draft's base logits
of the whole vocabulary on every rank and every rank runs every Markov round on all of it. The route keeps each
rank on its own columns: a round is muse_spark_draft_markov_round on them and an all-gather of the ranks' bests,
and after the last round an all-gather of the biased logits and muse_spark_draft_markov_finish. Any other draft,
and a request count whose first call the ranks did not agree on, is vLLM's _sample_sequential. vLLM 0.35.0's draft
runs a round as one launch of its own (its fused Markov sampling), on the whole vocabulary still: the route
takes its place the same way.

The route keeps a speculator's verdict by its request count for as long as the speculator lives: every test
here has a speculator of its own."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.draft_markov import api

CALLEE = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential"
(SAMPLE_SEQUENTIAL,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, REQS, ROUNDS, COLS, RANK, SLOTS, HIDDEN = 8, 2, 3, 16, 16, 8, 4
VOCAB = TP * COLS
BF16 = torch.bfloat16


class Ops:
    """The two ops as the route sees them: dispatch's question (``reason``: None when they serve) and the calls.
    A round answers a best that names its round and its first column; the finish writes ``tokens`` to out."""

    def __init__(self):
        self.reason, self.rounds, self.finishes, self.tokens, self.flat = None, [], [], None, False

    def fallback_reason(self, *args, **kwargs):
        return self.reason

    def round(self, *args, **kwargs):
        if self.reason is not None:
            return self.reason
        self.rounds.append((args, kwargs))
        # the round's biased logits: the column's index, or with ``flat`` the same in every column
        args[8][:, kwargs["round_idx"]] = torch.arange(COLS) * (not self.flat)
        best = torch.full((REQS, 2, 2), -torch.inf)
        best[:, 0, 0] = kwargs["round_idx"]
        best[:, 0, 1] = kwargs["first_token"]
        return best

    def finish(self, *args, **kwargs):
        if self.reason is not None:
            return self.reason
        self.finishes.append((args, kwargs))
        kwargs["out"].copy_(self.tokens)
        return kwargs["out"]


@pytest.fixture
def ops(monkeypatch):
    fake = Ops()
    for name, call in (
        ("muse_spark_draft_markov_round", fake.round),
        ("muse_spark_draft_markov_finish", fake.finish),
    ):
        call = staticmethod(call)
        entry = type(name, (), {"__call__": call, "fallback_reason": staticmethod(fake.fallback_reason)})()
        monkeypatch.setattr(api, name, entry)
    return fake


@pytest.fixture
def ranks(monkeypatch):
    """vLLM's TP group of 8 as the route reads it, this rank's index settable: its all-gather along the last dim
    puts the shard it is given in every rank's place (``gathered`` keeps the shards). No graph is being captured,
    the ranks' verdicts are this rank's. vLLM's own _sample_sequential writes ``vllms`` to the draft tokens
    (``own`` counts its calls)."""
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, gathered=[], own=[], vllms=None)

    def all_gather(x, dim=-1):
        assert dim == -1
        tp.gathered.append(x)
        return x.repeat(1, TP)

    tp.all_gather = all_gather
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def vllms_own(self, num_reqs, head_hidden):
        tp.own.append(num_reqs)
        self.draft_tokens[:num_reqs] = tp.vllms

    monkeypatch.setattr(api, "original", lambda route: vllms_own)
    return tp


@pytest.fixture
def peers(monkeypatch, ranks):
    """The TP group's CPU group as torch.distributed reaches it: an all-gather of objects puts this rank's object
    in its own place and the next one of the list returned in every other rank's."""
    ranks.cpu_group, said = object(), []

    def all_gather_object(gathered, obj, group=None):
        assert group is ranks.cpu_group
        gathered[:] = [said.pop(0)] * len(gathered)
        gathered[ranks.rank_in_group] = obj

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return said


class Speculator(SimpleNamespace):
    """vLLM's DSparkSpeculator as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


def speculator(tp, **changed):
    """vLLM's DSparkSpeculator with Muse Spark's draft, as the route reads it: REQS requests of ROUNDS draft
    positions, the request r in slot 5 - r; the draft LM head gives this rank its COLS columns."""
    markov = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=torch.zeros(VOCAB, RANK, dtype=BF16)),
        markov_w2=SimpleNamespace(
            weight=torch.arange(VOCAB, dtype=torch.float32)[:, None].expand(VOCAB, RANK).to(BF16)
        ),
    )
    lm_head = SimpleNamespace(
        tp_size=TP,
        org_vocab_size=VOCAB,
        num_embeddings_per_partition=COLS,
        shard_indices=SimpleNamespace(org_vocab_start_index=tp.rank_in_group * COLS, num_org_elements=COLS),
    )
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=markov),
        lm_head=lm_head,
        output_logit_transform_params=lambda: (0.25, 20.0),
        compute_draft_logits_local=lambda hidden: hidden[:, :1].expand(hidden.shape[0], COLS).contiguous(),
    )
    spec = Speculator(
        model=model,
        num_speculative_steps=ROUNDS,
        sample_indices=torch.arange(REQS * ROUNDS),
        sample_idx_mapping=torch.tensor([5, 4]).repeat_interleave(ROUNDS),
        sample_pos=torch.arange(REQS * ROUNDS) + 100,
        input_buffers=SimpleNamespace(input_ids=torch.arange(REQS * ROUNDS, dtype=torch.int32)),
        draft_logits=SimpleNamespace(values=torch.zeros(SLOTS, ROUNDS, VOCAB), row_mapping=None),
        draft_tokens=torch.zeros(SLOTS, ROUNDS, dtype=torch.int64),
        temperature=torch.zeros(SLOTS),
        seeds=torch.zeros(SLOTS, dtype=torch.int64),
        use_confidence_head=False,
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _anchor_idx=torch.arange(SLOTS) * ROUNDS,
        # Muse Spark's released draft: every draft token mapped to the same target token
        _d2t_scatter_index=torch.arange(VOCAB),
        _draft_topk=None,
        vocab_size=VOCAB,
    )
    vars(spec).update(changed)
    return spec


def hidden():
    return torch.arange(REQS * ROUNDS, dtype=torch.float32)[:, None].expand(REQS * ROUNDS, HIDDEN).to(BF16)


class MuseSparkFusedMarkov:
    """vLLM 0.35.0's fused Markov sampling as the route knows it: the draft's ``sample_sequential`` hook is this
    class's ``sample`` of vLLM's module. The route reaches it through vLLM's _sample_sequential alone."""

    def sample(self, spec, num_reqs, head_hidden):
        raise AssertionError("the route calls vLLM's _sample_sequential, not the draft's hook")


MuseSparkFusedMarkov.sample.__module__ = "vllm.models.muse_spark.amd.ops.fused_markov_sampling"


def speculator_035(tp, **changed):
    """The speculator with vLLM 0.35.0's Muse Spark draft: the output transform's multiplier and soft cap are
    the model's attributes beside ``apply_output_logit_transform``, the fused Markov sampling is its
    ``sample_sequential`` hook, and the LM head names the dtype it is given its hidden states in."""
    spec = speculator(tp, **changed)
    model = spec.model
    del model.output_logit_transform_params
    model.output_multiplier, model.output_soft_cap_temp = 0.25, 20.0
    model.apply_output_logit_transform = lambda logits: logits
    model.sample_sequential = MuseSparkFusedMarkov().sample
    model.lm_head.params_dtype = BF16
    return spec


def agreed(tp, ops, spec):
    """The first call of REQS requests, on which vLLM's own tokens are the ops'."""
    ops.tokens = tp.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    ops.rounds.clear(), ops.finishes.clear(), tp.gathered.clear()


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_a_rank_runs_every_round_on_its_columns_and_the_ranks_exchange_the_bests(ops, ranks, rank):
    ranks.rank_in_group = rank
    spec = speculator(ranks)
    agreed(ranks, ops, spec)
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS) + 7
    x = hidden()
    assert SAMPLE_SEQUENTIAL(spec, REQS, x) is None
    assert ranks.own == [REQS]
    assert torch.equal(spec.draft_tokens[:REQS], ops.tokens)
    assert len(ops.rounds) == ROUNDS and len(ops.finishes) == 1
    markov = spec.model.model.markov_head
    for round_idx, (args, kwargs) in enumerate(ops.rounds):
        logits, embed, proj, prev, slots, positions, temperature, seeds, biased, picked = args
        assert logits.shape == (REQS, ROUNDS, COLS) and torch.equal(
            logits[:, :, 0], x[:, 0].view(REQS, ROUNDS)
        )
        assert embed is markov.markov_w1.weight
        # this rank's rows of the projection, a view of vLLM's weight
        assert torch.equal(proj, markov.markov_w2.weight[rank * COLS : (rank + 1) * COLS])
        assert proj.data_ptr() == markov.markov_w2.weight[rank * COLS].data_ptr()
        assert prev.tolist() == [0, ROUNDS] and slots.tolist() == [5, 4] and slots.is_contiguous()
        assert torch.equal(positions, spec.sample_pos.view(REQS, ROUNDS))
        assert temperature is spec.temperature and seeds is spec.seeds
        assert biased.shape == logits.shape and picked.shape == (REQS, ROUNDS)
        assert kwargs["round_idx"] == round_idx and kwargs["first_token"] == rank * COLS
        assert (kwargs["multiplier"], kwargs["soft_cap"]) == (0.25, 20.0)
        if round_idx == 0:
            assert kwargs["candidates"] is None
        else:
            # every rank's bests of the round before, side by side
            assert kwargs["candidates"].shape == (REQS, 2 * TP, 2)
            assert kwargs["candidates"][:, ::2, 0].eq(round_idx - 1).all()
    ((args, kwargs),) = ops.finishes
    gathered, slots, candidates, cache, picked = args
    assert gathered.shape == (REQS, ROUNDS, VOCAB) and slots.tolist() == [5, 4]
    assert candidates.shape == (REQS, 2 * TP, 2) and candidates[:, ::2, 0].eq(ROUNDS - 1).all()
    assert cache is spec.draft_logits.values and picked is ops.rounds[0][0][9]
    # a round's bests are gathered as whole 16-byte packs, the biased logits a row a draft position
    assert [tuple(shard.shape) for shard in ranks.gathered] == [(REQS, 4)] * ROUNDS + [(REQS * ROUNDS, COLS)]


def test_the_first_call_of_a_request_count_is_checked_against_vllms_loop_once(ops, ranks):
    spec = speculator(ranks)
    ops.tokens = ranks.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    for _ in range(3):
        assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert ranks.own == [REQS] and len(ops.finishes) == 3


def test_where_the_tokens_differ_from_vllms_the_request_count_stays_on_vllms_loop(ops, ranks):
    spec = speculator(ranks)
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    ranks.vllms = ops.tokens + 1
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    # vLLM's loop ran last: its tokens stand
    assert torch.equal(spec.draft_tokens[:REQS], ranks.vllms)
    ops.rounds.clear()
    assert isinstance(SAMPLE_SEQUENTIAL(spec, REQS, hidden()), FallbackReason)
    assert ops.rounds == []


def test_tokens_that_differ_where_their_logits_tie_are_the_bias_sums_rounding(ops, ranks):
    """Two float32 sums of one bias can round to neighbouring bf16 values: where two tokens' scores are that
    close, the ranks' kernels and vLLM's GEMM may pick either."""
    spec = speculator(ranks)
    ops.flat = True
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    ranks.vllms = ops.tokens + 1
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    ops.rounds.clear()
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert len(ops.rounds) == ROUNDS and ranks.own == [REQS]


def test_a_first_call_inside_a_graph_capture_is_vllms(ops, ranks, monkeypatch):
    """The draft-to-target map is known from an eager call at another request count."""
    spec = speculator(ranks)
    agreed(ranks, ops, spec)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    assert SAMPLE_SEQUENTIAL(spec, 1, hidden()) is FallbackReason.NOT_WARMED
    assert ops.rounds == [] and ranks.own == [REQS]


def test_where_an_op_declines_at_the_first_call_no_rank_launches_and_vllms_loop_runs(ops, ranks):
    spec = speculator(ranks)
    ops.reason, ranks.vllms = FallbackReason.NOT_MEASURED, torch.ones(REQS, ROUNDS, dtype=torch.int64)
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert ops.rounds == [] and ranks.gathered == [] and ranks.own == [REQS]
    # the request count stays vLLM's, for the reason the dispatcher gave
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.NOT_MEASURED
    assert ops.rounds == [] and ranks.own == [REQS]


def test_an_op_that_declines_after_the_ranks_agreed_raises(ops, ranks):
    spec = speculator(ranks)
    agreed(ranks, ops, spec)
    ops.reason = FallbackReason.NO_WORKLOAD
    with pytest.raises(RuntimeError, match="cannot fall back alone"):
        SAMPLE_SEQUENTIAL(spec, REQS, hidden())


@pytest.mark.parametrize(
    "own", [None, FallbackReason.NO_WORKLOAD], ids=["this_rank_serves", "this_rank_declines"]
)
def test_where_a_lower_rank_declines_a_first_call_no_rank_launches_and_its_reason_stands(
    ops, ranks, peers, own
):
    ranks.rank_in_group = 3
    spec = speculator(ranks)
    ops.reason, ranks.vllms = own, torch.ones(REQS, ROUNDS, dtype=torch.int64)
    peers.append(FallbackReason.NOT_MEASURED.value)

    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert ops.rounds == [] and ranks.gathered == [] and ranks.own == [REQS]
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.NOT_MEASURED
    assert ops.rounds == [] and ranks.own == [REQS] and peers == []


@pytest.mark.parametrize(
    ("peers_agree", "verdict", "rounds"),
    [(True, None, ROUNDS), (False, FallbackReason.INACCURATE, 0)],
    ids=["every_rank_agrees", "a_peers_tokens_differ"],
)
def test_a_request_count_serves_only_where_every_ranks_tokens_were_vllms(
    ops, ranks, peers, peers_agree, verdict, rounds
):
    spec = speculator(ranks)
    ops.tokens = ranks.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    # every dispatcher serves; then whether each rank's tokens agreed
    peers.extend([None, peers_agree])

    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert len(ops.rounds) == ROUNDS and ranks.own == [REQS] and peers == []
    ops.rounds.clear()
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is verdict
    assert len(ops.rounds) == rounds and ranks.own == [REQS]


@pytest.mark.parametrize(
    "changed",
    [
        {"use_confidence_head": True},
        {"use_fp64_gumbel": True},
        {"acceptance_estimator": object()},
        {"draft_watermarker": object()},
        {"draft_logits": None},
        {
            "draft_logits": SimpleNamespace(
                values=torch.zeros(1, ROUNDS, VOCAB), row_mapping=torch.zeros(SLOTS)
            )
        },
        {"_d2t_scatter_index": None},
        {"_d2t_scatter_index": torch.arange(VOCAB) + 1},
        {"_d2t_scatter_index": torch.arange(VOCAB // 2)},
        {"_draft_topk": 4},
    ],
    ids=[
        "confidence_head",
        "fp64_noise",
        "acceptance_estimator",
        "watermark",
        "greedy_drafts_keep_no_logits",
        "batch_sharded_cache",
        "no_map_so_vllm_samples_from_float32_logits",
        "draft_tokens_mapped_to_other_target_tokens",
        "reduced_draft_vocabulary",
        "top_k_markov_sampling",
    ],
)
def test_what_no_contract_states_goes_back_to_vllm(ops, ranks, changed):
    spec = speculator(ranks, **changed)
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.rounds == [] and ranks.own == []


def test_a_draft_to_target_map_first_met_inside_a_graph_capture_is_vllms(ops, ranks, monkeypatch):
    """Whether the map is the identity is read from the device once, which a capture must not record."""
    spec = speculator(ranks)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.NOT_WARMED
    assert ops.rounds == [] and ranks.own == []


@pytest.mark.parametrize(
    "case",
    [
        "no_transform",
        "no_soft_cap",
        "recurrent_head",
        "own_sequential",
        "own_markov_chain",
        "no_local_logits",
    ],
)
def test_another_draft_model_goes_back_to_vllm(ops, ranks, case):
    """``own_markov_chain``: vLLM 0.35.0's loop hands a draft's ``sample_markov_chain`` the Markov rounds first."""
    spec = speculator(ranks)
    model = spec.model
    if case == "no_transform":
        del model.output_logit_transform_params
    elif case == "no_soft_cap":
        model.output_logit_transform_params = lambda: (1.0, None)
    elif case == "recurrent_head":
        model.has_recurrent_markov_head = True
    elif case == "own_sequential":
        model.sample_sequential = lambda *args: True
    elif case == "own_markov_chain":
        model.sample_markov_chain = lambda *args, **kwargs: None
    else:
        del model.compute_draft_logits_local
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.rounds == [] and ranks.own == []


def test_vllm_0_35s_draft_with_its_fused_markov_sampling_takes_the_sharded_rounds(ops, ranks):
    spec = speculator_035(ranks)
    agreed(ranks, ops, spec)
    # the first call ran the rounds and then vLLM's own sampling, whose tokens they were checked against
    assert ranks.own == [REQS]
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS) + 7
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is None
    assert ranks.own == [REQS] and torch.equal(spec.draft_tokens[:REQS], ops.tokens)
    assert len(ops.rounds) == ROUNDS and len(ops.finishes) == 1
    for _, kwargs in (*ops.rounds, *ops.finishes):
        assert (kwargs["multiplier"], kwargs["soft_cap"]) == (0.25, 20.0)


def test_vllm_0_35s_draft_gets_its_hidden_states_in_the_lm_heads_dtype(ops, ranks):
    spec = speculator_035(ranks)
    given = []

    def local_logits(hidden_states):
        given.append(hidden_states.dtype)
        return hidden_states[:, :1].expand(hidden_states.shape[0], COLS).contiguous()

    spec.model.compute_draft_logits_local = local_logits
    spec.model.lm_head.params_dtype = torch.float32
    agreed(ranks, ops, spec)
    assert given == [torch.float32]


@pytest.mark.parametrize("case", ["no_soft_cap", "no_multiplier", "no_transform", "another_hook"])
def test_another_draft_model_of_vllm_0_35_goes_back_to_vllm(ops, ranks, case):
    spec = speculator_035(ranks)
    model = spec.model
    if case == "no_soft_cap":
        model.output_soft_cap_temp = None
    elif case == "no_multiplier":
        del model.output_multiplier
    elif case == "no_transform":
        del model.apply_output_logit_transform
    else:
        # --monokernel's rounds are a function of another module
        model.sample_sequential = lambda *args: True
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.rounds == [] and ranks.own == []


@pytest.mark.parametrize("rank", [0, TP - 1])
def test_a_vocabulary_padded_on_the_last_rank_goes_back_to_vllm_on_every_rank(ops, ranks, rank):
    """vLLM pads the head's columns past the vocabulary, so only the last rank holds fewer of them."""
    ranks.rank_in_group = rank
    spec = speculator(ranks)
    head = spec.model.lm_head
    head.org_vocab_size = VOCAB - 1
    head.shard_indices.num_org_elements = COLS - (rank == TP - 1)
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.rounds == [] and ranks.own == []


@pytest.mark.parametrize("case", ["one_rank", "head_not_sharded"])
def test_a_vocabulary_that_is_not_split_over_the_ranks_goes_back_to_vllm(ops, ranks, case):
    if case == "one_rank":
        ranks.world_size = 1
    spec = speculator(ranks)
    if case == "head_not_sharded":
        spec.model.lm_head.tp_size = 1
    assert SAMPLE_SEQUENTIAL(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.rounds == [] and ranks.own == []
