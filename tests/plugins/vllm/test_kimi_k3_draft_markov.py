# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sequential sampling of Kimi-K3's and K3.1's DSpark drafts on vLLM under TP (CPU): the route on the draft's
loading gives vLLM's draft of these models a ``sample_sequential`` that runs the Markov rounds on the kimi_k3 ops,
on each rank's own columns. The stand-in speculator samples as vLLM 0.35.0's does: it asks the draft's
``sample_sequential`` first and runs its own loop where that answers False.

The route keeps a speculator's verdict by its request count for as long as the speculator lives: every test here
has a speculator of its own."""

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.aside import standing_aside
from aklr.plugins.vllm.models.kimi_k3.kimi_draft_markov import api

LOAD = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator.load_draft_model"
(LOAD_DRAFT,) = (declared.route for declared in hook.routes() if declared.callee == LOAD)
TP, REQS, ROUNDS, COLS, RANK, SLOTS, HIDDEN = 8, 2, 3, 16, 16, 8, 4
VOCAB = TP * COLS
BF16 = torch.bfloat16


class Ops:
    """The two ops as the draft's sampling sees them: dispatch's question (``reason``: None when they serve) and
    the calls. A round answers a best that names its round and its first column; the finish writes ``tokens`` to
    out."""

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
        ("kimi_k3_draft_markov_round", fake.round),
        ("kimi_k3_draft_markov_finish", fake.finish),
    ):
        methods = {"__call__": staticmethod(call), "fallback_reason": staticmethod(fake.fallback_reason)}
        monkeypatch.setattr(api, name, type(name, (), methods)())
    return fake


@pytest.fixture
def ranks(monkeypatch):
    """vLLM's TP group of 8 as the sampling reads it, this rank's index settable: its all-gather along the last dim
    puts the shard it is given in every rank's place (``gathered`` keeps the shards). The ranks' verdicts are this
    rank's. No graph is being captured unless ``capturing``, and vLLM's batch-sharded sampling is off unless
    ``sharded``. vLLM's own loop writes ``vllms`` to the draft tokens (``own`` counts its calls)."""
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, gathered=[], own=[], vllms=None)
    tp.capturing = tp.sharded = False

    def all_gather(x, dim=-1):
        assert dim == -1
        tp.gathered.append(x)
        return x.repeat(1, TP)

    tp.all_gather = all_gather
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    batch_shard = types.ModuleType("vllm.v1.worker.gpu.sample.batch_shard")
    batch_shard.batch_sharded_sampling_enabled = lambda vllm_config, target_model: tp.sharded
    for module in (types.ModuleType("vllm"), distributed, batch_shard):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: tp.capturing)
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


class LogitsProcessor:
    """vLLM's LogitsProcessor over an LM head: this rank's columns with ``skip_gather``."""

    scale, soft_cap = 1.0, None

    def __call__(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        assert skip_gather and embedding_bias is None and lm_head.num_embeddings_per_partition == COLS
        return hidden_states[:, :1].expand(hidden_states.shape[0], COLS).contiguous()


class K3Draft:
    """vLLM 0.35.0's K3DSparkForCausalLM as the route reads it: the draft logits are its logits processor over the
    LM head."""

    def __init__(self, model, lm_head):
        self.model, self.lm_head = model, lm_head
        self.logits_processor = LogitsProcessor()


K3Draft.__module__, K3Draft.__qualname__ = "vllm.models.kimi_k3.nvidia.dspark_mla", "K3DSparkForCausalLM"


def k3_draft(tp):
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
        params_dtype=BF16,
        shard_indices=SimpleNamespace(org_vocab_start_index=tp.rank_in_group * COLS),
    )
    return K3Draft(SimpleNamespace(markov_head=markov), lm_head)


class Speculator(SimpleNamespace):
    """vLLM's DSparkSpeculator: a key (hashed by identity, weakly referenced) that samples as vLLM 0.35.0's does."""

    __hash__ = object.__hash__

    def _sample_sequential(self, num_reqs, head_hidden):
        sample = getattr(self.model, "sample_sequential", None)
        if sample is not None and sample(self, num_reqs, head_hidden):
            return
        self.tp.own.append(num_reqs)
        self.draft_tokens[:num_reqs] = self.tp.vllms


def speculator(tp, **changed):
    """vLLM's DSparkSpeculator with Kimi-K3's draft: REQS requests of ROUNDS draft positions, the request r in slot
    5 - r; the draft LM head gives this rank its COLS columns."""
    spec = Speculator(
        tp=tp,
        vllm_config=object(),
        model=k3_draft(tp),
        num_speculative_steps=ROUNDS,
        sample_indices=torch.arange(REQS * ROUNDS),
        sample_idx_mapping=torch.tensor([5, 4]).repeat_interleave(ROUNDS),
        sample_pos=torch.arange(REQS * ROUNDS) + 100,
        input_buffers=SimpleNamespace(input_ids=torch.arange(REQS * ROUNDS, dtype=torch.int32)),
        draft_logits=SimpleNamespace(values=torch.zeros(SLOTS, ROUNDS, VOCAB)),
        draft_tokens=torch.zeros(SLOTS, ROUNDS, dtype=torch.int64),
        temperature=torch.zeros(SLOTS),
        seeds=torch.zeros(SLOTS, dtype=torch.int64),
        use_confidence_head=False,
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _anchor_idx=torch.arange(SLOTS) * ROUNDS,
        vocab_size=VOCAB,
    )
    vars(spec).update(changed)
    return spec


@pytest.fixture
def load(monkeypatch, ranks):
    """A speculator whose draft the route has loaded: vLLM's own load_draft_model returns ``spec.model``."""

    def loaded(draft=None, **changed):
        spec = speculator(ranks, **changed)
        if draft is not None:
            spec.model = draft
        monkeypatch.setattr(api, "original", lambda route: lambda self, target_model, names: spec.model)
        assert LOAD_DRAFT(spec, object(), set()) is spec.model
        return spec

    return loaded


def hidden():
    return torch.arange(REQS * ROUNDS, dtype=torch.float32)[:, None].expand(REQS * ROUNDS, HIDDEN).to(BF16)


def sample(spec, num_reqs=REQS, head_hidden=None):
    """The draft's ``sample_sequential`` as vLLM's _sample_sequential asks it."""
    return spec.model.sample_sequential(spec, num_reqs, hidden() if head_hidden is None else head_hidden)


def agreed(tp, ops, spec):
    """The first call of REQS requests, on which vLLM's own tokens are the ops'."""
    ops.tokens = tp.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    assert sample(spec) is True
    ops.rounds.clear(), ops.finishes.clear(), tp.gathered.clear(), tp.own.clear()


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_a_rank_runs_every_round_on_its_columns_and_the_ranks_exchange_the_bests(load, ops, ranks, rank):
    ranks.rank_in_group = rank
    spec = load()
    agreed(ranks, ops, spec)
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS) + 7
    x = hidden()
    assert sample(spec, head_hidden=x) is True
    assert ranks.own == [] and torch.equal(spec.draft_tokens[:REQS], ops.tokens)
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
        # no output transform: the ops take none of its scalars
        assert set(kwargs) == {"candidates", "round_idx", "first_token"}
        assert kwargs["round_idx"] == round_idx and kwargs["first_token"] == rank * COLS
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
    assert set(kwargs) == {"out"}
    # a round's bests are gathered as whole 16-byte packs, the biased logits a row a draft position
    assert [tuple(shard.shape) for shard in ranks.gathered] == [(REQS, 4)] * ROUNDS + [(REQS * ROUNDS, COLS)]


def test_the_first_call_of_a_request_count_is_checked_against_vllms_loop_once(load, ops, ranks, caplog):
    spec = load()
    ops.tokens = ranks.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    for _ in range(3):
        assert sample(spec) is True
    assert ranks.own == [REQS] and len(ops.finishes) == 3
    assert caplog.text.count(f"aklr sharded draft rounds serve {REQS} requests") == 1


def test_where_the_tokens_differ_from_vllms_the_request_count_stays_on_vllms_loop(load, ops, ranks, caplog):
    spec = load()
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    ranks.vllms = ops.tokens + 1
    assert sample(spec) is True
    # vLLM's loop ran last: its tokens stand
    assert torch.equal(spec.draft_tokens[:REQS], ranks.vllms)
    ops.rounds.clear()
    assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == [REQS]
    reason = FallbackReason.INACCURATE.value
    assert f"aklr sharded draft rounds stay vLLM's at {REQS} requests: {reason}" in caplog.text


def test_tokens_that_differ_where_their_logits_tie_are_the_bias_sums_rounding(load, ops, ranks):
    """Two float32 sums of one bias can round to neighbouring bf16 values: where two tokens' scores are that
    close, the ranks' kernels and vLLM's GEMM may pick either."""
    spec = load()
    ops.flat = True
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    ranks.vllms = ops.tokens + 1
    assert sample(spec) is True
    ops.rounds.clear()
    assert sample(spec) is True
    assert len(ops.rounds) == ROUNDS and ranks.own == [REQS]


def test_a_first_call_inside_a_graph_capture_is_vllms(load, ops, ranks):
    spec = load()
    ranks.capturing = True
    assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == []
    ranks.capturing = False
    agreed(ranks, ops, spec)
    # agreed on eagerly, a capture records the rounds
    ranks.capturing = True
    assert sample(spec) is True
    assert len(ops.rounds) == ROUNDS and ranks.own == []
    ops.rounds.clear()
    assert sample(spec, num_reqs=1) is False
    assert ops.rounds == []


def test_a_thread_standing_aside_keeps_vllms_loop(load, ops, ranks):
    spec = load()
    agreed(ranks, ops, spec)
    with standing_aside():
        assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == []


def test_where_an_op_declines_at_the_first_call_no_rank_launches_and_vllms_loop_runs(load, ops, ranks):
    spec = load()
    ops.reason, ranks.vllms = FallbackReason.NOT_MEASURED, torch.ones(REQS, ROUNDS, dtype=torch.int64)
    assert sample(spec) is True
    assert ops.rounds == [] and ranks.gathered == [] and ranks.own == [REQS]
    # the request count stays vLLM's
    assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == [REQS]


def test_an_op_that_declines_after_the_ranks_agreed_raises(load, ops, ranks):
    spec = load()
    agreed(ranks, ops, spec)
    ops.reason = FallbackReason.NO_WORKLOAD
    with pytest.raises(RuntimeError, match="cannot fall back alone"):
        sample(spec)


@pytest.mark.parametrize(
    "own", [None, FallbackReason.NO_WORKLOAD], ids=["this_rank_serves", "this_rank_declines"]
)
def test_where_a_lower_rank_declines_a_first_call_no_rank_launches_and_its_reason_stands(
    load, ops, ranks, peers, caplog, own
):
    ranks.rank_in_group = 3
    spec = load()
    ops.reason, ranks.vllms = own, torch.ones(REQS, ROUNDS, dtype=torch.int64)
    peers.append(FallbackReason.NOT_MEASURED.value)

    assert sample(spec) is True
    assert ops.rounds == [] and ranks.gathered == [] and ranks.own == [REQS]
    assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == [REQS] and peers == []
    # rank 0 alone logs a verdict
    assert "stay vLLM's at" not in caplog.text


@pytest.mark.parametrize(
    ("peers_agree", "served", "rounds"),
    [(True, True, ROUNDS), (False, False, 0)],
    ids=["every_rank_agrees", "a_peers_tokens_differ"],
)
def test_a_request_count_serves_only_where_every_ranks_tokens_were_vllms(
    load, ops, ranks, peers, peers_agree, served, rounds
):
    spec = load()
    ops.tokens = ranks.vllms = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    # every dispatcher serves; then whether each rank's tokens agreed
    peers.extend([None, peers_agree])

    assert sample(spec) is True
    assert len(ops.rounds) == ROUNDS and ranks.own == [REQS] and peers == []
    ops.rounds.clear()
    assert sample(spec) is served
    assert len(ops.rounds) == rounds and ranks.own == [REQS]


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"use_confidence_head": True}, "the confidence head"),
        ({"acceptance_estimator": object()}, "the acceptance estimator"),
        ({"draft_watermarker": object()}, "the draft watermark"),
        ({"use_fp64_gumbel": True}, "fp64 Gumbel sampling"),
        ({"draft_logits": None}, "no draft logits cache"),
        ({"vocab_size": VOCAB * 2}, "the draft's vocabulary is not the LM head's"),
    ],
    ids=["confidence_head", "acceptance_estimator", "watermark", "fp64_noise", "greedy", "vocabulary"],
)
def test_a_step_the_rounds_do_not_state_stays_vllms_and_says_why_once(load, ops, ranks, caplog, changed, why):
    spec = load(**changed)
    for _ in range(2):
        assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == []
    assert caplog.text.count(f"aklr sharded draft rounds stay vLLM's: {why}") == 1


@pytest.mark.parametrize(("name", "value"), [("scale", 2.0), ("soft_cap", 30.0)])
def test_a_draft_that_transforms_its_logits_stays_vllms(load, ops, caplog, name, value):
    spec = load()
    setattr(spec.model.logits_processor, name, value)
    assert sample(spec) is False
    assert ops.rounds == [] and "stay vLLM's: a logit scale or soft cap" in caplog.text


@pytest.mark.parametrize("case", ["one_rank", "head_not_sharded", "padded", "markov_rows"])
def test_a_vocabulary_that_is_not_split_over_the_ranks_stays_vllms(load, ops, ranks, caplog, case):
    spec = load()
    head, markov = spec.model.lm_head, spec.model.model.markov_head
    if case == "one_rank":
        # one rank holds the whole vocabulary: only the group's size says there is nothing to split
        ranks.world_size = head.tp_size = 1
        head.org_vocab_size = spec.vocab_size = COLS
        markov.markov_w2.weight = markov.markov_w2.weight[:COLS]
    elif case == "head_not_sharded":
        head.tp_size = 1
    elif case == "padded":
        # vLLM pads the head's columns past the vocabulary: the same verdict on every rank
        head.org_vocab_size = VOCAB - 1
    elif case == "markov_rows":
        markov.markov_w2.weight = markov.markov_w2.weight[:-1]
    assert sample(spec) is False
    assert ops.rounds == [] and ranks.own == []
    assert "not one vocabulary split over the TP ranks" in caplog.text


def test_the_draft_gets_its_hidden_states_in_the_lm_heads_dtype(load, ops, ranks):
    spec = load()
    given = []

    def processor(lm_head, hidden_states, skip_gather=False):
        given.append(hidden_states.dtype)
        return hidden_states[:, :1].expand(hidden_states.shape[0], COLS).contiguous().to(BF16)

    processor.scale, processor.soft_cap = 1.0, None
    spec.model.logits_processor = processor
    spec.model.lm_head.params_dtype = torch.float32
    agreed(ranks, ops, spec)
    assert given == [torch.float32]


def test_two_speculators_keep_their_own_verdicts(load, ops, ranks):
    first = load()
    agreed(ranks, ops, first)
    second = load()
    ops.tokens = torch.arange(REQS * ROUNDS).view(REQS, ROUNDS)
    ranks.vllms = ops.tokens + 1
    assert sample(second) is True and ranks.own == [REQS]
    assert sample(second) is False
    assert sample(first) is True


def test_another_draft_model_is_loaded_as_vllm_made_it(load, ranks):
    class Specialized(K3Draft):
        pass

    model = k3_draft(ranks)
    draft = Specialized(model.model, model.lm_head)
    load(draft)
    assert not hasattr(draft, "sample_sequential")


def test_a_draft_with_a_sampling_of_its_own_keeps_it(load, ranks):
    def its_own(speculator, num_reqs, head_hidden):
        return True

    draft = k3_draft(ranks)
    draft.sample_sequential = its_own
    load(draft)
    assert draft.sample_sequential is its_own


def test_under_batch_sharded_sampling_the_draft_stays_as_vllm_made_it(load, ranks, caplog):
    """vLLM takes no draft with a sampling of its own there."""
    ranks.sharded = True
    spec = load()
    assert not hasattr(spec.model, "sample_sequential")
    assert "stay vLLM's: batch-sharded sampling is enabled" in caplog.text


def test_the_stand_in_has_nothing_vllms_draft_lacks():
    """The route's reading of vLLM 0.35.0's draft class: it has no sampling of its own, its attributes are set by
    its constructor, and its logits processor leaves the ranks' columns ungathered."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.logits_processor import LogitsProcessor as Processor
    from vllm.models.kimi_k3.nvidia.dspark_mla import K3DSparkForCausalLM

    assert (K3Draft.__module__, K3Draft.__qualname__) == (
        K3DSparkForCausalLM.__module__,
        K3DSparkForCausalLM.__qualname__,
    )
    constructor = inspect.getsource(K3DSparkForCausalLM.__init__)
    assert all(f"self.{name}" in constructor for name in ("model", "lm_head", "logits_processor"))
    assert K3DSparkForCausalLM.draft_id_to_target_id is None
    for absent in (
        "sample_sequential",
        "sample_markov_chain",
        "apply_output_logit_transform",
        "has_recurrent_markov_head",
    ):
        assert not hasattr(K3DSparkForCausalLM, absent)
    assert {"skip_gather", "embedding_bias"} <= set(inspect.signature(Processor.forward).parameters)


def test_the_route_is_a_call_of_vllms_loading():
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    assert list(inspect.signature(LOAD_DRAFT).parameters) == list(
        inspect.signature(DSparkSpeculator.load_draft_model).parameters
    )
    assert "self.load_draft_model(" in inspect.getsource(DraftModelSpeculator.load_model)
    assert 'getattr(self.model, "sample_sequential"' in inspect.getsource(DSparkSpeculator)


@pytest.mark.parametrize(
    ("has_candidates", "round_idx"),
    [(False, ROUNDS), (True, ROUNDS), (True, 0)],
    ids=["past the last round", "past the last round with candidates", "no round before the candidates"],
)
def test_a_committed_round_kernel_refuses_a_round_outside_the_drafts_before_a_launch(
    builder_registry, has_candidates, round_idx
):
    """round_idx indexes positions, logits and biased, and with candidates picked at the round before: a round
    outside them is refused by the kernel's entry, with no launch (there is no GPU here to take one)."""
    contracts = ContractRegistry.default()
    contract = contracts.get("kimi_k3_draft_markov_round@1.0")
    schemas, errors = contracts.read_schemas(
        contract.op_package, skipped_contract_ids=frozenset(), measured_dir=None
    )
    assert not errors
    rounds = [
        builder_registry.build(schema)
        for _, schema in schemas
        if schema.contract_id == contract.contract_id
        and schema.attrs["has_candidates"].values == (has_candidates,)
    ]
    assert rounds
    logits = torch.zeros(REQS, ROUNDS, COLS, dtype=BF16)
    for run in rounds:
        with pytest.raises(ValueError, match="round_idx"):
            run(
                logits=logits,
                embed_weight=torch.zeros(VOCAB, RANK, dtype=BF16),
                proj_weight=torch.zeros(COLS, RANK, dtype=BF16),
                prev=torch.zeros(REQS, dtype=torch.int32),
                slots=torch.zeros(REQS, dtype=torch.int64),
                positions=torch.ones(REQS, ROUNDS, dtype=torch.int64),
                temperature=torch.zeros(SLOTS),
                seeds=torch.zeros(SLOTS, dtype=torch.int64),
                biased=torch.zeros_like(logits),
                picked=torch.zeros(REQS, ROUNDS, dtype=torch.int64),
                candidates=torch.zeros(REQS, 2, 2) if has_candidates else None,
                round_idx=round_idx,
                first_token=0,
                best=torch.zeros(REQS, 2, 2),
            )
